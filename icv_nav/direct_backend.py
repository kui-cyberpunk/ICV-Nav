"""Direct simulator backend for Cosys-AirSim in Unreal and AirSim in CityEnviron."""
from __future__ import annotations

import importlib
import json
import math
from pathlib import Path
import socket
import sys
import time
import threading
import warnings

import numpy as np

from .backend import AirVLNBackend
from .geometry import rotate_vector
from .types import PoseState


class TakeoffCollision(RuntimeError):
    """A new collision occurred during takeoff."""


class AirSimDirectBackend(AirVLNBackend):
    """Use the shared observation format and fly with simulator controls."""

    physical_flight = True

    def __init__(self, cfg):
        super().__init__(cfg)
        self.vehicle_name = str(cfg.get("vehicle_name", "SimpleFlight"))
        self.camera_name = str(cfg.get("camera_name", "0"))
        self._control = False
        self.velocity_control = cfg.get("control_method", "position") == "velocity"
        self.profile_name = str(cfg.get("name", "Unreal scene"))
        self.client_module = str(cfg.get("client_module", "cosysairsim"))
        if self.client_module not in {"airsim", "cosysairsim"}:
            raise ValueError("client_module must be airsim or cosysairsim")
        self.connection_info = {}
        self._track_thread = None
        self._track_stop = threading.Event()
        self._track_sample = None
        self._track_failure = None
        self._track_collision = None
        self._track_interval = None
        self._track_count = 0
        self._image_resolution_checked = False

    def open(self):
        host = str(self.cfg.get("host", "127.0.0.1"))
        port = int(self.cfg.get("port", 41451))
        try:
            with socket.create_connection((host, port), timeout=3):
                pass
        except OSError as exc:
            raise RuntimeError(
                f"Could not connect to {self.profile_name} at {host}:{port}. "
                + str(self.cfg.get("start_hint", "Start the scene and leave it running and unpaused."))
            ) from exc
        source = Path(self.cfg["client_source"])
        if not (source / self.client_module).is_dir():
            raise RuntimeError(f"Cannot find the {self.client_module} client at {source}")
        if str(source) not in sys.path:
            sys.path.insert(0, str(source))
        self.airsim = importlib.import_module(self.client_module)
        if Path(self.airsim.__file__).resolve().parent != (source / self.client_module).resolve():
            raise RuntimeError("A client from another directory is loaded. Check client_source and restart Python.")
        self.client = self.airsim.MultirotorClient(ip=host, port=port, timeout_value=30)
        if not self.client.ping():
            raise RuntimeError(f"{self.profile_name} did not respond to ping")
        if self.vehicle_name not in self.client.listVehicles():
            raise RuntimeError(f"Vehicle {self.vehicle_name} was not found. Check the scene configuration.")
        if self.client.simIsPause():
            raise RuntimeError("Resume the paused simulation before continuing.")
        settings = json.loads(self.client.getSettingsString())
        version = settings.get("SettingsVersion")
        expected_version = self.cfg.get("expected_settings_version")
        # Some compiled plugins return an empty settings object when using defaults.
        # Only a known version mismatch indicates an incompatible configuration.
        if expected_version is not None and version is not None and version != expected_version:
            raise RuntimeError(
                f"Scene SettingsVersion={version}, expected {expected_version}. "
                "The wrong scene may be running or the simulator may have skipped settings.json."
            )
        camera = self.client.simGetCameraInfo(self.camera_name, vehicle_name=self.vehicle_name)
        expected = float(self.cfg.get("horizontal_fov_deg", 90))
        if abs(float(camera.fov) - expected) > 0.5:
            raise RuntimeError(f"Camera FOV {camera.fov} differs from projection FOV {expected}")
        self.connection_info = {
            "profile": self.profile_name, "backend": "direct",
            "client_module": self.client_module, "client_source": str(source),
            "host": host, "port": port, "vehicle": self.vehicle_name,
            "camera": self.camera_name, "camera_fov_deg": float(camera.fov),
            "settings_version": version,
            "settings_version_check": "unavailable" if version is None else "matched",
        }

    def reset(self, start_pose):
        raise RuntimeError("Direct mode does not accept AerialVLN start poses. Use interactive mode.")

    def observe(self):
        """Read RGB-D and warn once if the scene resolution differs from the profile."""
        self._last_observation_at = time.monotonic()
        observation = super().observe()
        width = int(observation.rgb.shape[1])
        height = int(observation.rgb.shape[0])
        self.connection_info["rgb_size_wh"] = [width, height]
        self.connection_info["depth_size_wh"] = [
            int(observation.depth_m.shape[1]), int(observation.depth_m.shape[0])
        ]
        if not self._image_resolution_checked:
            expected_width = int(self.cfg.get("expected_image_width", 0) or 0)
            expected_height = int(self.cfg.get("expected_image_height", 0) or 0)
            if expected_width > 0 and expected_height > 0 and (width, height) != (expected_width, expected_height):
                warnings.warn(
                    f"RGB-D resolution is {width}x{height}, expected {expected_width}x{expected_height}. "
                    "Check the camera resolution in UAV/AirSim/Config/settings.json. "
                    "Stop Play in Editor and restart Unreal before trying again.",
                    UserWarning,
                )
            self._image_resolution_checked = True
        return observation

    @staticmethod
    def heading(pose):
        x, y, z, w = pose.orientation
        return math.degrees(math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z)))

    def observe_heading(self, heading):
        """Turn in place and verify the heading before accepting the new observation."""
        heading = (heading + 180) % 360 - 180
        self.client.hoverAsync(vehicle_name=self.vehicle_name).get()
        try:
            self.client.rotateToYawAsync(heading, timeout_sec=12, margin=3,
                                         vehicle_name=self.vehicle_name).get()
        finally:
            # Cancel any unfinished turn on timeout or observation failure.
            cancel = getattr(self.client, "cancelLastTask", None)
            if cancel is not None:
                cancel()
            self.client.hoverAsync(vehicle_name=self.vehicle_name).get()
        obs = self.observe()
        error = (self.heading(obs.pose) - heading + 180) % 360 - 180
        if abs(error) > 5 or not obs.rgb.any():
            raise RuntimeError("Search stopped because the turn was incomplete or the image was empty.")
        return obs

    def observe_crown(self, obs, crown):
        """Aim the camera at a world-space canopy point without moving its mount."""
        air = self.airsim
        body = air.Quaternionr(*obs.pose.orientation)
        inverse = body.inverse()
        if getattr(self, "_camera_mount", None) is None:
            offset = rotate_vector(tuple(inverse), np.asarray(obs.camera_position)-obs.pose.position)
            self._camera_mount = air.Pose(air.Vector3r(*map(float,offset)),
                                          inverse * air.Quaternionr(*obs.camera_orientation))
        n,e,d = np.asarray(crown) - obs.camera_position
        pitch = math.atan2(-d, math.hypot(n,e))
        yaw = math.atan2(e,n)
        heading = air.Quaternionr(0., 0., math.sin(yaw/2), math.cos(yaw/2))
        tilt = air.Quaternionr(0., math.sin(pitch/2), 0., math.cos(pitch/2))
        rotation = inverse * heading * tilt
        self.client.simSetCameraPose(self.camera_name, air.Pose(self._camera_mount.position, rotation),
                                     vehicle_name=self.vehicle_name)
        return self.observe()

    def restore_camera(self):
        mount = getattr(self, "_camera_mount", None)
        if mount is not None:
            self.client.simSetCameraPose(self.camera_name, mount, vehicle_name=self.vehicle_name)
            self._camera_mount = None

    def prepare_navigation(self):
        """Take control only for navigation. Observation checks never call this method."""
        if self.client.isApiControlEnabled(vehicle_name=self.vehicle_name):
            raise RuntimeError("Another client controls this vehicle. Stop other keyboard or navigation clients first.")
        self.client.enableApiControl(True, vehicle_name=self.vehicle_name)
        self._control = True
        if not self.client.armDisarm(True, vehicle_name=self.vehicle_name):
            raise RuntimeError("Failed to arm the vehicle.")
        start = self._pose_state()
        height = self.cfg.get("takeoff_height_m")
        require_minimum_height = height is not None
        if height is None and self.velocity_control:
            height = 2.0
        if height is not None:
            height = float(height)
            if not math.isfinite(height) or height <= 0:
                raise ValueError("Takeoff height must be positive and finite.")
            print(f"Taking off to at least {height:g} m above the start.", flush=True)
            # NED z increases downward. Account for the controller tolerance at the target height.
            margin = float(self.cfg.get("pose_tolerance_m", 0.4)) + 0.1 if require_minimum_height else 0.0
            target = PoseState(
                (start.position[0], start.position[1], start.position[2] - height - margin),
                start.orientation,
            )
            ok, info = self._move_velocity(target)
            if info["collision"]:
                raise TakeoffCollision(f"New collision during takeoff: {info['collision_object']}. Climb stopped.")
            if not ok:
                raise RuntimeError("Takeoff did not reach the requested height.")
        else:
            state = self.client.getMultirotorState(vehicle_name=self.vehicle_name)
            if state.landed_state == self.airsim.LandedState.Landed:
                if not self.client.takeoffAsync(timeout_sec=20, vehicle_name=self.vehicle_name).get():
                    raise RuntimeError("Takeoff failed.")
        self.client.hoverAsync(vehicle_name=self.vehicle_name).get()
        if require_minimum_height and start.position[2] - self._pose_state().position[2] < height:
            raise RuntimeError("The measured hover height is below the requested takeoff height.")
        return start.position

    def move_one_setpoint(self, target: PoseState, *, max_distance_m=None, timeout_s=None):
        """Fly a short segment, checking position and new collisions without resetting the pose."""
        if not self._control:
            raise RuntimeError("Call prepare_navigation to take control first.")
        start = self._pose_state()
        xyz = np.asarray(target.position, dtype=float)
        distance = float(np.linalg.norm(xyz - np.asarray(start.position)))
        distance_limit = float(max_distance_m if max_distance_m is not None
                                else self.cfg.get("max_command_distance_m", 2.5))
        if not np.all(np.isfinite(xyz)) or distance > distance_limit:
            raise ValueError("Invalid waypoint or direct mode step limit exceeded.")
        if self.velocity_control:
            return self._move_velocity(target, timeout_s=timeout_s)
        before = self.client.simGetCollisionInfo(vehicle_name=self.vehicle_name)
        # Keep the planner heading and use world NED coordinates in meters.
        q = target.orientation
        yaw = math.degrees(math.atan2(2*(q[3]*q[2]+q[0]*q[1]), 1-2*(q[1]**2+q[2]**2)))
        timeout = float(timeout_s if timeout_s is not None else self.cfg.get("move_timeout_s", 15))
        self.client.moveToPositionAsync(
            *map(float, xyz), velocity=float(self.cfg.get("speed_m_s", 1)),
            timeout_sec=timeout, yaw_mode=self.airsim.YawMode(False, yaw),
            vehicle_name=self.vehicle_name,
        )
        collided = False
        collision = before
        deadline = time.monotonic() + timeout
        try:
            while time.monotonic() < deadline:
                collision = self.client.simGetCollisionInfo(vehicle_name=self.vehicle_name)
                collided = bool(collision.has_collided) and collision.time_stamp > before.time_stamp
                actual = self._pose_state()
                error = float(np.linalg.norm(np.asarray(actual.position) - xyz))
                if collided or error <= float(self.cfg.get("pose_tolerance_m", 0.4)):
                    break
                time.sleep(0.1)
        finally:
            self.client.hoverAsync(vehicle_name=self.vehicle_name).get()
        actual = self._pose_state()
        moved = float(np.linalg.norm(np.asarray(actual.position) - xyz)) <= float(self.cfg.get("pose_tolerance_m", 0.4))
        return moved and not collided, {
            "collision": collided, "moved_to_target": moved,
            "collision_object": str(collision.object_name) if collided else "",
            "actual_position": list(actual.position),
            "control_mode": "physical_flight", "rolled_back": False,
        }

    def tracking_velocity(self):
        state = self.client.getMultirotorState(vehicle_name=self.vehicle_name)
        velocity = state.kinematics_estimated.linear_velocity
        return velocity.x_val, velocity.y_val, velocity.z_val

    def observe_depth(self):
        captured = time.monotonic()
        observation = super().observe_depth()
        self._last_observation_at = captured
        return observation

    def _track_worker(self, collision_stamp):
        """Use a dedicated RPC client for velocity control while the main thread processes observations."""
        client = None
        last_sent = None
        moving = False
        try:
            client = self.airsim.MultirotorClient(ip=self.cfg.get("host", "127.0.0.1"),
                port=int(self.cfg.get("port", 41451)), timeout_value=3)
            while not self._track_stop.is_set():
                collision = client.simGetCollisionInfo(vehicle_name=self.vehicle_name)
                if collision.has_collided and collision.time_stamp > collision_stamp:
                    self._track_collision = str(collision.object_name)
                    break
                target, deadline, arrival_circle = self._track_sample
                raw = client.simGetVehiclePose(vehicle_name=self.vehicle_name)
                position = self._pose_state(raw).position
                # Stop velocity commands using the measured position without waiting for the next depth frame.
                if arrival_circle is not None:
                    center, radius = arrival_circle
                    if math.dist(position[:2], center) <= radius:
                        if moving:
                            client.hoverAsync(vehicle_name=self.vehicle_name).get()
                            moving = False
                            last_sent = None
                        self._track_stop.wait(.10)
                        continue
                delta = np.asarray(target) - position
                now = time.monotonic()
                duration = min(.25, deadline - now)
                if duration <= .02:
                    if moving:
                        client.hoverAsync(vehicle_name=self.vehicle_name).get()
                        moving = False
                        last_sent = None
                elif not self._track_stop.is_set():
                    error = float(np.linalg.norm(delta))
                    speed = min(float(self._track_speed_limit_m_s), 2*error, error/duration)
                    velocity = delta * (speed / max(error, 1e-6))
                    client.moveByVelocityAsync(*map(float, velocity), duration, vehicle_name=self.vehicle_name)
                    moving = True
                    self._track_interval = now-last_sent if last_sent is not None else None
                    last_sent = now
                    self._track_count += 1
                self._track_stop.wait(.10)
        except Exception as exc:
            self._track_failure = exc
        finally:
            if client is not None:
                try:
                    if moving:
                        client.hoverAsync(vehicle_name=self.vehicle_name).get()
                except Exception as exc:
                    self._track_failure = exc
                finally:
                    client.client.close()

    def stop_tracking(self):
        if self._track_thread is None:
            return
        self._track_stop.set()
        self._track_thread.join()
        self._track_thread = None
        if self._track_failure is not None:
            raise RuntimeError(f"Trajectory control thread failed: {self._track_failure}") from self._track_failure
        if self._track_collision is not None:
            raise RuntimeError(f"Trajectory tracking collision: {self._track_collision}")

    def follow_track_sample(self, target: PoseState, *, arrival_circle=None):
        if not self._control:
            raise RuntimeError("The simulator vehicle is not under API control.")
        now = time.monotonic()
        # Check the age of both the trajectory and its input observation before extrapolating.
        deadline = min(now + 1., getattr(self, "_last_observation_at", now) + 1.2)
        self._track_speed_limit_m_s = float(self.cfg.get(
            "coarse_speed_m_s", self.cfg.get("speed_m_s", 1)))
        self._track_sample = (tuple(target.position), deadline, arrival_circle)
        if self._track_thread is None:
            stamp = self.client.simGetCollisionInfo(vehicle_name=self.vehicle_name).time_stamp
            self._track_failure = self._track_collision = self._track_interval = None
            self._track_count = 0
            self._track_stop.clear()
            self._track_thread = threading.Thread(target=self._track_worker, args=(stamp,), daemon=True)
            self._track_thread.start()
        if self._track_failure is not None:
            self.stop_tracking()
        collision = self._track_collision
        if collision is not None:
            # The worker has stopped sending velocity commands. Let the main loop record the collision.
            self._track_stop.set()
            self._track_thread.join()
            self._track_thread = None
        return collision is None, {
            "collision": collision is not None, "collision_object": collision or "",
            "actual_position": list(self._pose_state().position),
            "control_mode": "ego_stream_tracking", "command_interval_s": self._track_interval,
            "control_commands_sent": self._track_count, "sample_valid_for_s": max(0., deadline-now),
            "rolled_back": False,
        }

    def hold_at_goal(self, target, radius_m, duration_s, *, top_z=None):
        """Hold position and measure target error throughout the hover interval."""
        self.stop_tracking()
        before = self.client.simGetCollisionInfo(vehicle_name=self.vehicle_name)
        self.client.hoverAsync(vehicle_name=self.vehicle_name).get()
        started = time.monotonic()
        max_horizontal = max_vertical = 0.0
        while True:
            position = self._pose_state().position
            error = np.asarray(position) - np.asarray(target)
            max_horizontal = max(max_horizontal, float(np.linalg.norm(error[:2])))
            max_vertical = max(max_vertical, abs(float(error[2])))
            collision = self.client.simGetCollisionInfo(vehicle_name=self.vehicle_name)
            collided = bool(collision.has_collided and collision.time_stamp > before.time_stamp)
            elapsed = time.monotonic() - started
            within_goal = bool(np.isfinite(error).all() and np.linalg.norm(error) <= radius_m)
            if top_z is not None and position[2] >= top_z:
                within_goal = False
            if collided or not within_goal or elapsed >= duration_s:
                success = within_goal and not collided and elapsed >= duration_s
                return success, {
                    "status": "hover_completed" if success else "hover_interrupted",
                    "requested_hover_s": duration_s, "hover_elapsed_s": elapsed,
                    "max_horizontal_error_m": max_horizontal,
                    "max_vertical_error_m": max_vertical,
                    "actual_position": list(position), "collision": collided,
                }
            time.sleep(min(0.2, max(0.0, duration_s - elapsed)))

    def _move_velocity(self, target, check_collision=True, timeout_s=None):
        """Correct velocity every 0.2 s with the existing collision, timeout and step checks."""
        xyz = np.asarray(target.position, dtype=float)
        before = self.client.simGetCollisionInfo(vehicle_name=self.vehicle_name)
        collision = before
        collided = False
        timeout = float(timeout_s if timeout_s is not None else self.cfg.get("move_timeout_s", 15))
        deadline = time.monotonic() + timeout
        tolerance = float(self.cfg.get("pose_tolerance_m", .4))
        try:
            while time.monotonic() < deadline:
                actual = self._pose_state()
                delta = xyz - np.asarray(actual.position)
                error = float(np.linalg.norm(delta))
                collision = self.client.simGetCollisionInfo(vehicle_name=self.vehicle_name)
                collided = check_collision and bool(collision.has_collided) and collision.time_stamp > before.time_stamp
                if collided or error <= tolerance:
                    break
                velocity = delta / max(error, 1e-6) * min(float(self.cfg.get("speed_m_s", 1)), error)
                self.client.moveByVelocityAsync(*map(float, velocity), .2,
                    vehicle_name=self.vehicle_name).get()
        finally:
            # Clear the previous velocity command.
            self.client.moveByVelocityAsync(0, 0, 0, .5, vehicle_name=self.vehicle_name).get()
        actual = self._pose_state()
        moved = float(np.linalg.norm(np.asarray(actual.position) - xyz)) <= tolerance
        return moved and not collided, {
            "collision": bool(collided), "moved_to_target": moved,
            "collision_object": str(collision.object_name) if collided else "",
            "actual_position": list(actual.position),
            "control_mode": "physical_velocity_feedback", "rolled_back": False,
        }

    def close(self):
        if self.client is None:
            return
        had_control = self._control
        try:
            if self._control:
                try:
                    self.stop_tracking()
                except RuntimeError as exc:
                    warnings.warn(str(exc))
                try:
                    cancel = getattr(self.client, "cancelLastTask", None)
                    if cancel is not None:
                        cancel()
                    self.client.hoverAsync(vehicle_name=self.vehicle_name).get()
                except Exception as exc:
                    warnings.warn(f"Could not stop the last control command: {exc}")
                print("Navigation ended. Attempting to land...", flush=True)
                self.client.landAsync(timeout_sec=20, vehicle_name=self.vehicle_name).get()
                state = self.client.getMultirotorState(vehicle_name=self.vehicle_name)
                if state.landed_state == self.airsim.LandedState.Landed:
                    self.client.armDisarm(False, vehicle_name=self.vehicle_name)
                    self.client.enableApiControl(False, vehicle_name=self.vehicle_name)
                    self._control = False
                elif self.cfg.get("reset_after_experiment"):
                    print("The simulator did not confirm landing. Resetting the experiment scene.", flush=True)
                else:
                    raise RuntimeError("Landing was not confirmed. Motors have not been forcibly disarmed.")
        except Exception as exc:
            warnings.warn(f"Cleanup failed. Leave the simulator running and check the vehicle. {exc}")
        finally:
            # Legacy SimpleFlight can still report Flying after touchdown in CityEnviron.
            # Reset only after evaluation and the landing attempt in the dedicated experiment profile.
            try:
                try:
                    self.restore_camera()
                    if self.cfg.get("reset_after_experiment") and had_control:
                        self.client.reset()
                        self._control = False
                        print("CityEnviron has reset. You can select the next task.", flush=True)
                finally:
                    self.client.client.close()
            except Exception as exc:
                warnings.warn(f"Could not close the client connection: {exc}")
            self.client = None



def create_backend(cfg):
    """Use one direct backend for both scenes, accepting ue as a legacy alias."""
    kind = cfg.get("backend", "airvln")
    if kind in {"direct", "ue"}:
        return AirSimDirectBackend(cfg)
    if kind == "airvln":
        return AirVLNBackend(cfg)
    raise ValueError(f"Unknown simulator backend: {kind}")
