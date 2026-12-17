"""UE/Cosys-AirSim与CityEnviron/原版AirSim共用的直连后端。"""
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
    """起飞中检测到新的碰撞事件。"""


class AirSimDirectBackend(AirVLNBackend):
    """复用观测数据格式，用真实仿真飞行取代瞬移式位姿设置。"""

    physical_flight = True

    def __init__(self, cfg):
        super().__init__(cfg)
        self.vehicle_name = str(cfg.get("vehicle_name", "SimpleFlight"))
        self.camera_name = str(cfg.get("camera_name", "0"))
        self._control = False
        self.velocity_control = cfg.get("control_method", "position") == "velocity"
        self.profile_name = str(cfg.get("name", "UE场景"))
        self.client_module = str(cfg.get("client_module", "cosysairsim"))
        if self.client_module not in {"airsim", "cosysairsim"}:
            raise ValueError("client_module只支持airsim或cosysairsim")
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
                f"未连接到{self.profile_name}（{host}:{port}）："
                + str(self.cfg.get("start_hint", "请先启动场景，保持运行且未暂停。"))
            ) from exc
        source = Path(self.cfg["client_source"])
        if not (source / self.client_module).is_dir():
            raise RuntimeError(f"找不到{self.client_module}客户端：{source}")
        if str(source) not in sys.path:
            sys.path.insert(0, str(source))
        self.airsim = importlib.import_module(self.client_module)
        if Path(self.airsim.__file__).resolve().parent != (source / self.client_module).resolve():
            raise RuntimeError("已加载的客户端来自其他目录，请重启Python并核对client_source")
        self.client = self.airsim.MultirotorClient(ip=host, port=port, timeout_value=30)
        if not self.client.ping():
            raise RuntimeError(f"{self.profile_name}接口没有响应ping")
        if self.vehicle_name not in self.client.listVehicles():
            raise RuntimeError(f"找不到无人机 {self.vehicle_name}，请检查场景配置")
        if self.client.simIsPause():
            raise RuntimeError("仿真已暂停，请取消暂停后重试")
        settings = json.loads(self.client.getSettingsString())
        version = settings.get("SettingsVersion")
        expected_version = self.cfg.get("expected_settings_version")
        # 某些已编译插件在使用默认配置时返回{}，不能把未知版本误判为不兼容。
        # 已知冲突仍拦截；未知时记录缺失，不伪称版本已验证。
        if expected_version is not None and version is not None and version != expected_version:
            raise RuntimeError(
                f"当前场景SettingsVersion={version}，配置要求{expected_version}；"
                "可能连错场景或启动时没有加载指定settings.json。"
            )
        camera = self.client.simGetCameraInfo(self.camera_name, vehicle_name=self.vehicle_name)
        expected = float(self.cfg.get("horizontal_fov_deg", 90))
        if abs(float(camera.fov) - expected) > 0.5:
            raise RuntimeError(f"相机FOV={camera.fov}，与投影配置{expected}不一致")
        self.connection_info = {
            "profile": self.profile_name, "backend": "direct",
            "client_module": self.client_module, "client_source": str(source),
            "host": host, "port": port, "vehicle": self.vehicle_name,
            "camera": self.camera_name, "camera_fov_deg": float(camera.fov),
            "settings_version": version,
            "settings_version_check": "unavailable" if version is None else "matched",
        }

    def reset(self, start_pose):
        raise RuntimeError("直连模式不接受AerialVLN任务起点；请使用interactive自由指令")

    def observe(self):
        """读取 RGB-D，并在场景没有采用期望分辨率时给出一次明确提示。"""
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
                    f"UE 当前 RGB-D 为 {width}×{height}，配置期望 {expected_width}×{expected_height}；"
                    "本次运行仍未加载 UAV\\AirSim\\Config\\settings.json 中的相机分辨率，"
                    "请停止 PIE 并重启 UE 编辑器后再运行。",
                    UserWarning,
                )
            self._image_resolution_checked = True
        return observation

    @staticmethod
    def heading(pose):
        x, y, z, w = pose.orientation
        return math.degrees(math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z)))

    def observe_heading(self, heading):
        """在仿真中原地转向，检查到达方位后才接受该方向的 RGB-D。"""
        heading = (heading + 180) % 360 - 180
        self.client.hoverAsync(vehicle_name=self.vehicle_name).get()
        try:
            self.client.rotateToYawAsync(heading, timeout_sec=12, margin=3,
                                         vehicle_name=self.vehicle_name).get()
        finally:
            # 超时、取图或后续视觉处理出错时，也停止未完成的转向任务。
            cancel = getattr(self.client, "cancelLastTask", None)
            if cancel is not None:
                cancel()
            self.client.hoverAsync(vehicle_name=self.vehicle_name).get()
        obs = self.observe()
        error = (self.heading(obs.pose) - heading + 180) % 360 - 180
        if abs(error) > 5 or not obs.rgb.any():
            raise RuntimeError("转向未到位或图像为空，停止本次搜索")
        return obs

    def observe_crown(self, obs, crown):
        """保留相机安装位置，只转动相机对准世界坐标中的树冠。"""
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
        """仅开始导航时接管和起飞；纯观测检查不会调用本方法。"""
        if self.client.isApiControlEnabled(vehicle_name=self.vehicle_name):
            raise RuntimeError("无人机已由其他程序接管，请先停止键盘控制或其他导航程序")
        self.client.enableApiControl(True, vehicle_name=self.vehicle_name)
        self._control = True
        if not self.client.armDisarm(True, vehicle_name=self.vehicle_name):
            raise RuntimeError("无人机解锁失败")
        start = self._pose_state()
        height = self.cfg.get("takeoff_height_m")
        require_minimum_height = height is not None
        if height is None and self.velocity_control:
            height = 2.0
        if height is not None:
            height = float(height)
            if not math.isfinite(height) or height <= 0:
                raise ValueError("起飞高度必须是正的有限数")
            print(f"正在起飞至起点上方至少 {height:g} 米", flush=True)
            # NED 的 z 向下。目标加少量余量，达到控制容差内时仍高于最低要求。
            margin = float(self.cfg.get("pose_tolerance_m", 0.4)) + 0.1 if require_minimum_height else 0.0
            target = PoseState(
                (start.position[0], start.position[1], start.position[2] - height - margin),
                start.orientation,
            )
            ok, info = self._move_velocity(target)
            if info["collision"]:
                raise TakeoffCollision(f"起飞中发生新碰撞：{info['collision_object']}，已停止爬升")
            if not ok:
                raise RuntimeError("起飞未达到目标高度")
        else:
            state = self.client.getMultirotorState(vehicle_name=self.vehicle_name)
            if state.landed_state == self.airsim.LandedState.Landed:
                if not self.client.takeoffAsync(timeout_sec=20, vehicle_name=self.vehicle_name).get():
                    raise RuntimeError("起飞没有成功完成")
        self.client.hoverAsync(vehicle_name=self.vehicle_name).get()
        if require_minimum_height and start.position[2] - self._pose_state().position[2] < height:
            raise RuntimeError("悬停后的实测高度低于起飞要求")
        return start.position

    def move_one_setpoint(self, target: PoseState, *, max_distance_m=None, timeout_s=None):
        """短距离飞向航点，同时检查新碰撞和位置；不瞬移、不回滚。"""
        if not self._control:
            raise RuntimeError("尚未调用prepare_navigation接管无人机")
        start = self._pose_state()
        xyz = np.asarray(target.position, dtype=float)
        distance = float(np.linalg.norm(xyz - np.asarray(start.position)))
        distance_limit = float(max_distance_m if max_distance_m is not None
                                else self.cfg.get("max_command_distance_m", 2.5))
        if not np.all(np.isfinite(xyz)) or distance > distance_limit:
            raise ValueError("航点无效或超过直连模式的单步距离上限")
        if self.velocity_control:
            return self._move_velocity(target, timeout_s=timeout_s)
        before = self.client.simGetCollisionInfo(vehicle_name=self.vehicle_name)
        # 保持规划器给出的机头朝向，使用NED米制世界坐标。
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
        """独立 RPC 客户端只负责短时速度控制，主线程独立取图、建图、写日志。"""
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
                # 在控制线程按实测位置停发速度，不必等下一张深度图。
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
            raise RuntimeError(f"轨迹控制线程失败：{self._track_failure}") from self._track_failure
        if self._track_collision is not None:
            raise RuntimeError(f"轨迹跟踪发生碰撞：{self._track_collision}")

    def follow_track_sample(self, target: PoseState, *, arrival_circle=None):
        if not self._control:
            raise RuntimeError("尚未接管仿真无人机")
        now = time.monotonic()
        # 同时限制轨迹回复与输入 RGB-D 的年龄，不沿过期指令外推。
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
            # 返回碰撞给主循环记账，工作线程已停止发速度。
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
        """用 AirSim 定点悬停并检查整个保持期间的目标误差。"""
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
        """每0.2秒按真实位姿修正速度；保留碰撞检查、超时和短步限制。"""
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
            # 零速度使无人机停住，避免继续执行最后一条速度指令。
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
                    warnings.warn(f"停止末尾控制指令失败：{exc}")
                print("结束导航，正在尝试降落……", flush=True)
                self.client.landAsync(timeout_sec=20, vehicle_name=self.vehicle_name).get()
                state = self.client.getMultirotorState(vehicle_name=self.vehicle_name)
                if state.landed_state == self.airsim.LandedState.Landed:
                    self.client.armDisarm(False, vehicle_name=self.vehicle_name)
                    self.client.enableApiControl(False, vehicle_name=self.vehicle_name)
                    self._control = False
                elif self.cfg.get("reset_after_experiment"):
                    print("模拟器未确认落地，将复位本次实验场景。", flush=True)
                else:
                    raise RuntimeError("尚未确认落地，没有强行锁定电机")
        except Exception as exc:
            warnings.warn(f"收尾失败，请保持场景运行并检查无人机：{exc}")
        finally:
            # CityEnviron 旧版 SimpleFlight 触地后仍可能报告 Flying，导致下一题无法接管。
            # 仅专用实验配置在终点评测、尝试降落之后复位，纯观测和摆放起点不能复位。
            try:
                try:
                    self.restore_camera()
                    if self.cfg.get("reset_after_experiment") and had_control:
                        self.client.reset()
                        self._control = False
                        print("CityEnviron 已复位，下一趟可直接选题。", flush=True)
                finally:
                    self.client.client.close()
            except Exception as exc:
                warnings.warn(f"关闭客户端连接失败：{exc}")
            self.client = None



def create_backend(cfg):
    """两套直连场景使用同一个类；ue保留为旧配置的兼容别名。"""
    kind = cfg.get("backend", "airvln")
    if kind in {"direct", "ue"}:
        return AirSimDirectBackend(cfg)
    if kind == "airvln":
        return AirVLNBackend(cfg)
    raise ValueError(f"未知仿真后端：{kind}")
