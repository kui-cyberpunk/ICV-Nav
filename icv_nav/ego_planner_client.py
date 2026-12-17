"""Windows-to-WSL client for the local EGO-Planner ROS bridge."""
from __future__ import annotations

import base64
from concurrent.futures import CancelledError
from dataclasses import dataclass
import ipaddress
import json
import os
from pathlib import Path
import secrets
import shlex
import shutil
import socket
import subprocess
from threading import Event
import time
from typing import Any
import zlib

import numpy as np

from .geometry import depth_cloud_world
from .types import Observation


# When the Windows console closes, EOF tells WSL to stop only this roslaunch process.
_WSL_SUPERVISOR = """
import os, select, signal, subprocess, sys
child = subprocess.Popen(sys.argv[1:], stdin=subprocess.DEVNULL, start_new_session=True)
try:
    while child.poll() is None:
        if select.select([sys.stdin], [], [], 0.25)[0] and not os.read(0, 1):
            break
finally:
    if child.poll() is None:
        os.killpg(child.pid, signal.SIGINT)
        try:
            child.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
sys.exit(child.returncode)
"""


class EGOBridgeError(RuntimeError):
    """The ROS bridge could not be reached or returned a transport error."""


class EGOPlannerRejected(RuntimeError):
    """EGO-Planner did not return a feasible local path point."""


class EGOTrackingPending(EGOPlannerRejected):
    """No fresh trajectory command has arrived for the current tracking goal."""


class EGONoLocalCloud(EGOPlannerRejected):
    """The current observation contains no depth points in EGO's local range."""


@dataclass
class EGOPlan:
    waypoint_ned: tuple[float, float, float]
    trajectory_id: int
    step_distance_m: float
    point_count: int
    commands_seen: int


def ned_to_enu_position(position) -> np.ndarray:
    """Convert AirSim NED [north,east,down] to ROS ENU [east,north,up]."""
    x, y, z = np.asarray(position, dtype=np.float64).reshape(3)
    return np.array([y, x, -z], dtype=np.float64)


def enu_to_ned_position(position) -> np.ndarray:
    """Convert ROS ENU [east,north,up] to AirSim NED [north,east,down]."""
    east, north, up = np.asarray(position, dtype=np.float64).reshape(3)
    return np.array([north, east, -up], dtype=np.float64)


def _quat_to_matrix(q_xyzw) -> np.ndarray:
    q = np.asarray(q_xyzw, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.eye(3)
    x, y, z, w = q / norm
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


def _matrix_to_quat_xyzw(matrix) -> tuple[float, float, float, float]:
    m = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    trace = float(np.trace(m))
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        q = [((m[2, 1] - m[1, 2]) / s), ((m[0, 2] - m[2, 0]) / s),
             ((m[1, 0] - m[0, 1]) / s), 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s,
             (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s,
             (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s,
             0.25 * s, (m[1, 0] - m[0, 1]) / s]
    q = np.asarray(q, dtype=np.float64)
    q /= max(float(np.linalg.norm(q)), 1e-12)
    return tuple(float(x) for x in q)


def airsim_frd_ned_to_ros_flu_enu(orientation_xyzw) -> tuple[float, float, float, float]:
    """Convert AirSim FRD/NED body orientation to ROS FLU/ENU orientation."""
    world_ned_to_enu = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
    body_frd_to_flu = np.diag([1., -1., -1.])
    rotation_ros = world_ned_to_enu @ _quat_to_matrix(orientation_xyzw) @ body_frd_to_flu
    return _matrix_to_quat_xyzw(rotation_ros)


class EGOPlannerClient:
    """Send current RGB-D geometry to WSL ROS and receive one EGO path point."""

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.distro = str(cfg.get("wsl_distro", "Ubuntu-20.04"))
        self.host_setting = str(cfg.get("host", "auto"))
        self.host = self.host_setting
        self.port = int(cfg.get("port", 8765))
        self.autostart = bool(cfg.get("auto_start", True))
        self.token = str(cfg.get("auth_token") or os.getenv("UAV_EGO_BRIDGE_TOKEN") or secrets.token_hex(24))
        self._owns_process = False
        self._process: subprocess.Popen | None = None
        self._log_handle = None
        self._log_path = Path(cfg.get(
            "log_path", "runs/ego-bridge.log"
        ))
        self._connected = False
        self._info: dict[str, Any] = {}

    @staticmethod
    def _wsl_exe(configured: str | None = None) -> str:
        if configured and configured.lower() != "auto":
            return configured
        found = shutil.which("wsl.exe")
        if found:
            return found
        fallback = Path(r"C:\Program Files\WSL\wsl.exe")
        if fallback.is_file():
            return str(fallback)
        return "wsl.exe"

    def _discover_host(self) -> str:
        if self.host_setting.lower() != "auto":
            return self.host_setting
        exe = self._wsl_exe(self.cfg.get("wsl_exe"))
        try:
            result = subprocess.run(
                [exe, "-d", self.distro, "-u", "root", "--", "hostname", "-I"],
                check=True, capture_output=True, text=True, timeout=15,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise EGOBridgeError(f"Could not read the IP address of WSL distribution {self.distro}: {exc}") from exc
        for item in result.stdout.split():
            try:
                address = ipaddress.ip_address(item)
            except ValueError:
                continue
            if address.version == 4 and not address.is_loopback:
                return str(address)
        raise EGOBridgeError(f"WSL {self.distro} returned no usable IPv4 address: {result.stdout!r}")

    def _request(self, payload: dict[str, Any], timeout_s: float = 3.0) -> dict[str, Any]:
        if self.host == "auto":
            self.host = self._discover_host()
        data = dict(payload)
        data["token"] = self.token
        try:
            with socket.create_connection((self.host, self.port), timeout=timeout_s) as sock:
                sock.settimeout(timeout_s)
                sock.sendall((json.dumps(data, separators=(",", ":")) + "\n").encode("utf-8"))
                with sock.makefile("rb") as stream:
                    response = stream.readline(96 * 1024 * 1024)
            if not response:
                raise EGOBridgeError("The WSL EGO bridge closed the connection early.")
            return json.loads(response.decode("utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise EGOBridgeError(f"Could not reach the WSL EGO bridge at {self.host}:{self.port}: {exc}") from exc

    def connect(self, *, cancel_event: Event | None = None) -> None:
        """Connect to a running bridge or start the project's ROS launch in WSL."""
        cancel_event = cancel_event or Event()
        self.host = self._discover_host() if self.host_setting.lower() == "auto" else self.host_setting
        if cancel_event.is_set():
            raise CancelledError()
        try:
            reply = self._request({"op": "ping"})
            if not reply.get("ok"):
                raise ValueError(str(reply.get("error", "bridge ping rejected")))
            self._connected = True
            self._info = {"protocol": reply.get("protocol", 1), "host": self.host, "port": self.port, "started_by_loop": False}
            return
        except ValueError as exc:
            raise EGOBridgeError(f"The service on the EGO port rejected the handshake: {exc}. Close the navigation session using that port first.") from exc
        except EGOBridgeError as first_error:
            if not self.autostart:
                raise EGOBridgeError(f"EGO is offline and auto_start is disabled: {first_error}") from first_error

        if cancel_event.is_set():
            raise CancelledError()
        self.token = secrets.token_hex(24)
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_handle = self._log_path.open("ab", buffering=0)
        exe = self._wsl_exe(self.cfg.get("wsl_exe"))
        launch = (
            "source /opt/ros/noetic/setup.bash && "
            "source /opt/uav/ego_ws/devel/setup.bash && "
            f"exec python3 -c {shlex.quote(_WSL_SUPERVISOR)} roslaunch uav_vln_ego_bridge ego_uav.launch "
            f"bridge_port:={self.port} bridge_token:={self.token} "
            f"bridge_bind_address:={self.host}"
        )
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        if self.cfg.get("rolling_cloud_map", False):
            launch += " rolling_cloud_map:=true"
        for param in ("map_size_x", "map_size_y", "map_size_z", "virtual_ceiling"):
            if param in self.cfg:
                launch += f" {param}:={float(self.cfg[param])}"
        try:
            self._process = subprocess.Popen(
                [exe, "-d", self.distro, "-u", "root", "--", "bash", "-lc", launch],
                stdin=subprocess.PIPE, stdout=self._log_handle, stderr=subprocess.STDOUT,
                creationflags=creationflags,
            )
        except OSError as exc:
            self._close_log()
            raise EGOBridgeError(f"Could not start EGO-Planner in WSL: {exc}") from exc
        self._owns_process = True
        deadline = time.monotonic() + float(self.cfg.get("startup_timeout_s", 60))
        last_error = "Service not ready"
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                break
            try:
                self.host = self._discover_host() if self.host_setting.lower() == "auto" else self.host_setting
                reply = self._request({"op": "ping"}, timeout_s=1.0)
                if reply.get("ok"):
                    self._connected = True
                    self._info = {"host": self.host, "port": self.port, "started_by_loop": True,
                                  "wsl_distro": self.distro, "log_path": str(self._log_path)}
                    return
                last_error = str(reply.get("error"))
            except EGOBridgeError as exc:
                last_error = str(exc)
            if cancel_event.wait(0.5):
                raise CancelledError()
        self.close()
        raise EGOBridgeError(
            f"EGO bridge handshake failed: {last_error}. See {self._log_path} for the startup log."
        )

    def plan(self, observation: Observation, target_ned,
             horizontal_fov_deg: float, pointcloud_stride: int = 8, *,
             tracking_id: str | None = None, velocity_ned=None,
             request_timeout_s: float | None = None,
             max_depth_m: float = 80.0) -> EGOPlan:
        if not self._connected:
            raise EGOBridgeError("The EGO bridge client is not connected.")
        # Pass the valid depth range to EGO and let its local map select the relevant points.
        max_range = min(max_depth_m, float(self.cfg.get("max_range_m", max_depth_m)))
        points_ned = depth_cloud_world(
            observation.depth_m, observation.camera_position, observation.camera_orientation,
            horizontal_fov_deg, stride=max(1, int(pointcloud_stride)), max_depth_m=max_range,
        )
        if not len(points_ned):
            raise EGONoLocalCloud(f"No valid RGB-D points within {max_range:g} m")
        # Point projection above is in AirSim NED; ROS expects ENU x=east,y=north,z=up.
        points_enu = np.ascontiguousarray(points_ned[:, [1, 0, 2]], dtype=np.float32)
        points_enu[:, 2] *= -1.0
        cloud_payload = base64.b64encode(zlib.compress(points_enu.tobytes(), level=1)).decode("ascii")
        pos_enu = ned_to_enu_position(observation.pose.position)
        target_enu = ned_to_enu_position(target_ned)
        quat_enu = airsim_frd_ned_to_ros_flu_enu(observation.pose.orientation)
        request_id = secrets.token_hex(8)
        plan_timeout = float(request_timeout_s if request_timeout_s is not None
                             else self.cfg.get("request_timeout_s", 12.0))
        payload = {
            "op": "plan", "request_id": request_id,
            "position_enu": pos_enu.tolist(), "orientation_xyzw": list(quat_enu),
            "target_enu": target_enu.tolist(), "cloud_zlib_b64": cloud_payload,
            "timeout_s": plan_timeout,
            "min_lookahead_m": float(self.cfg.get("min_lookahead_m", 3.0)),
            "max_step_m": float(self.cfg.get("max_step_m", 5.0)),
        }
        timeout = plan_timeout + 5.0
        if tracking_id is not None:
            payload.update(op="track", tracking_id=tracking_id,
                           velocity_enu=ned_to_enu_position(velocity_ned).tolist())
            timeout = 7.0  # The first connection can take up to 5 seconds to establish ROS subscriptions.
        reply = self._request(payload, timeout_s=timeout)
        if not reply.get("ok"):
            if tracking_id and (reply.get("status") == "tracking_pending"
                                or reply.get("error") == "Waiting for a fresh EGO trajectory setpoint"):
                raise EGOTrackingPending("Waiting for a fresh EGO trajectory setpoint")
            raise EGOPlannerRejected(str(reply.get("error", "EGO planner rejected the goal")))
        waypoint_ned = enu_to_ned_position(reply["waypoint_enu"])
        return EGOPlan(
            tuple(float(v) for v in waypoint_ned), int(reply["trajectory_id"]),
            float(reply.get("step_distance_m", np.linalg.norm(waypoint_ned - observation.pose.position))),
            int(reply["point_count"]),
            int(reply.get("position_commands_seen", 0)),
        )

    @property
    def info(self) -> dict[str, Any]:
        return dict(self._info)

    def close(self) -> None:
        if self._owns_process and self._process is not None:
            if self._process.stdin is not None:
                self._process.stdin.close()
            try:
                self._process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self._process.terminate()
                self._process.wait(timeout=5)
            self._process = None
            self._owns_process = False
        self._connected = False
        self._close_log()

    def _close_log(self) -> None:
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None
