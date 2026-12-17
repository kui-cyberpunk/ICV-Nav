"""AirVLN scene access, RGB-D capture and pose updates."""
from __future__ import annotations

from typing import Any
import socket
import time
import numpy as np

from .types import Observation, PoseState


class AirVLNBackend:
    """Manage an AirVLN scene and its AirSim RPC client."""

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.server_host = str(cfg.get("server_host", "127.0.0.1"))
        self.server_port = int(cfg.get("server_port", 30000))
        self.scene_id = int(cfg.get("scene_id", 1))
        self.vehicle_name = str(cfg.get("vehicle_name", "Drone_1"))
        self.camera_name = str(cfg.get("camera_name", "front_0"))
        self.rpc = None
        self.client = None
        self.airsim = None
        self.airvl_city = None
        self._last_rgb = np.empty((0, 0, 3), dtype=np.uint8)

    # The manager returns the AirSim port after starting the requested scene.
    def open(self) -> None:
        try:
            import airsim
            import msgpackrpc
        except ImportError as exc:
            raise RuntimeError("Install the AirSim and msgpackrpc clients before starting AirVLN.") from exc
        self.airsim = airsim
        try:
            self.rpc = msgpackrpc.Client(
                msgpackrpc.Address(self.server_host, self.server_port), timeout=180
            )
            if not self.rpc.call("ping"):
                raise RuntimeError("The AirVLN scene manager failed its connection check.")
            opened = self.rpc.call("reopen_scenes", self.server_host, [self.scene_id])
        except Exception as exc:
            raise RuntimeError(
                f"Could not open AirVLN scene {self.scene_id}. Start the simulator service first. "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        if not opened or not opened[0] or not opened[1] or not opened[1][1]:
            raise RuntimeError(f"AirVLN could not open scene {self.scene_id}: {opened}")
        ip = opened[1][0]
        if isinstance(ip, bytes):
            ip = ip.decode("utf-8")
        port = int(opened[1][1][0])
        # Wait for the scene to expose its RPC port.
        deadline = time.monotonic() + float(self.cfg.get("scene_connect_timeout_s", 90))
        last_error: OSError | None = None
        while time.monotonic() < deadline:
            try:
                with socket.create_connection((ip, port), timeout=1.0):
                    break
            except OSError as exc:
                last_error = exc
                time.sleep(1.0)
        else:
            raise RuntimeError(
                f"AirVLN scene {self.scene_id} timed out opening the API at {ip}:{port}. "
                f"Last error: {last_error}"
            )
        self.client = airsim.VehicleClient(ip=ip, port=port, timeout_value=60)
        self.client.confirmConnection()

    # Do not obscure the original exception with a cleanup failure.
    def close(self) -> None:
        if self.rpc is not None:
            try:
                self.rpc.call("close_scenes", self.server_host)
            except Exception:
                pass
            try:
                self.rpc.close()
            except Exception:
                pass
            self.rpc = None
        if self.client is not None:
            try:
                self.client.close()
            except Exception:
                pass
            self.client = None

    def _pose_state(self, raw=None) -> PoseState:
        if raw is None:
            raw = self.client.simGetVehiclePose(vehicle_name=self.vehicle_name)
        p, q = raw.position, raw.orientation
        return PoseState(
            (float(p.x_val), float(p.y_val), float(p.z_val)),
            (float(q.x_val), float(q.y_val), float(q.z_val), float(q.w_val)),
        )

    # Dataset initialization allows placement across colliders.
    def reset(self, start_pose: PoseState) -> None:
        if self.client is None:
            raise RuntimeError("AirVLN is not connected.")
        p = self.airsim.Vector3r(*start_pose.position)
        q = self.airsim.Quaternionr(*start_pose.orientation)
        self.client.simSetVehiclePose(self.airsim.Pose(p, q), ignore_collision=True,
                                      vehicle_name=self.vehicle_name)
        time.sleep(float(self.cfg.get("reset_settle_s", 0.25)))

    def _observation(self, depth_response, rgb_response=None) -> Observation:
        depth_h, depth_w = int(depth_response.height), int(depth_response.width)
        depth = self.airsim.list_to_2d_float_array(
            depth_response.image_data_float, depth_w, depth_h
        ).astype(np.float32)
        rgb_fresh = rgb_response is not None
        if rgb_fresh:
            h, w = int(rgb_response.height), int(rgb_response.width)
            rgb_raw = np.frombuffer(rgb_response.image_data_uint8, dtype=np.uint8)
            if rgb_raw.size == h * w * 4:
                rgb = rgb_raw.reshape(h, w, 4)[:, :, :3].copy()
            elif rgb_raw.size == h * w * 3:
                rgb = rgb_raw.reshape(h, w, 3).copy()
            else:
                raise RuntimeError(f"RGB length {rgb_raw.size} does not match image size {w}x{h}.")
            if self.cfg.get("scene_bgr", False):
                rgb = rgb[:, :, ::-1].copy()
            self._last_rgb = rgb
        else:
            rgb = self._last_rgb

        cp = getattr(depth_response, "camera_position", None)
        cq = getattr(depth_response, "camera_orientation", None)
        if cp is None or cq is None:
            camera_info = self.client.simGetCameraInfo(self.camera_name, vehicle_name=self.vehicle_name)
            cp, cq = camera_info.pose.position, camera_info.pose.orientation
        camera_position = (float(cp.x_val), float(cp.y_val), float(cp.z_val))
        camera_orientation = (float(cq.x_val), float(cq.y_val), float(cq.z_val), float(cq.w_val))
        pose = self._pose_state()
        return Observation(rgb, depth, pose, camera_position, camera_orientation, time.time(), rgb_fresh)

    # Capture RGB, metric planar depth and the camera and vehicle poses.
    def observe(self) -> Observation:
        if self.client is None:
            raise RuntimeError("AirVLN is not connected.")
        # Scene returns color bytes and DepthPlanar returns floating-point meters.
        requests = [
            self.airsim.ImageRequest(self.camera_name, self.airsim.ImageType.Scene,
                                     pixels_as_float=False, compress=False),
            self.airsim.ImageRequest(self.camera_name, self.airsim.ImageType.DepthPlanar,
                                     pixels_as_float=True, compress=False),
        ]
        try:
            responses = self.client.simGetImages(requests, vehicle_name=self.vehicle_name)
        except Exception as exc:
            raise RuntimeError(
                "The AirSim RGB-D request failed. Rendering may have stalled or the scene may have exited. "
                "Check the simulator [scene] log. "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        if len(responses) != 2:
            raise RuntimeError(f"AirVLN returned {len(responses)} images. Expected one RGB and one depth image.")
        rgb_response, depth_response = responses
        return self._observation(depth_response, rgb_response)

    # Capture depth for EGO on every control cycle and RGB only for model calls.
    def observe_depth(self) -> Observation:
        if self.client is None:
            raise RuntimeError("AirSim is not connected.")
        request = self.airsim.ImageRequest(
            self.camera_name, self.airsim.ImageType.DepthPlanar,
            pixels_as_float=True, compress=False,
        )
        try:
            responses = self.client.simGetImages([request], vehicle_name=self.vehicle_name)
        except Exception as exc:
            raise RuntimeError(
                "The AirSim depth request failed. Rendering may have stalled or the scene may have exited. "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        if len(responses) != 1:
            raise RuntimeError(f"AirSim returned {len(responses)} depth images. Expected one.")
        return self._observation(responses[0])

    def move_one_setpoint(self, target: PoseState) -> tuple[bool, dict[str, Any]]:
        """Check the new pose and restore the previous one if the move fails."""
        if self.client is None:
            raise RuntimeError("AirVLN is not connected.")
        previous = self._pose_state()
        p = self.airsim.Vector3r(*target.position)
        q = self.airsim.Quaternionr(*target.orientation)
        self.client.simSetVehiclePose(self.airsim.Pose(p, q), ignore_collision=False,
                                      vehicle_name=self.vehicle_name)
        time.sleep(float(self.cfg.get("action_settle_s", 0.15)))
        collision = self.client.simGetCollisionInfo(vehicle_name=self.vehicle_name)
        actual = self._pose_state()
        moved = float(np.linalg.norm(np.asarray(actual.position) - np.asarray(target.position))) < float(self.cfg.get("pose_tolerance_m", 0.6))
        collided = bool(getattr(collision, "has_collided", False)) or not moved
        if collided:
            old_p = self.airsim.Vector3r(*previous.position)
            old_q = self.airsim.Quaternionr(*previous.orientation)
            self.client.simSetVehiclePose(self.airsim.Pose(old_p, old_q), ignore_collision=True,
                                          vehicle_name=self.vehicle_name)
            return False, {
                "collision": bool(getattr(collision, "has_collided", False)),
                "moved_to_target": moved,
                "collision_object": str(getattr(collision, "object_name", "")),
                "actual_position": list(actual.position),
            }
        return True, {"collision": False, "moved_to_target": True, "actual_position": list(actual.position)}
