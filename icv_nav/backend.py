# 仿真接口。负责打开场景、采集彩色图和深度图、读取位姿及执行一个短位姿步。
from __future__ import annotations

from typing import Any
import socket
import time
import numpy as np

from .types import Observation, PoseState


# AirVLN 仿真连接器。
class AirVLNBackend:
    """AirVLN 仿真连接器。"""

    # 保存配置并初始化当前对象的状态，供后续方法使用。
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

    # 先连接管理端口 30000，请求启动场景，再连接返回的 AirSim 端口（通常为 30001）。
    def open(self) -> None:
        try:
            import airsim
            import msgpackrpc
        except ImportError as exc:
            raise RuntimeError("缺少 AirSim/msgpackrpc 客户端，请执行 scripts/setup_wsl.sh") from exc
        self.airsim = airsim
        try:
            # 连接管理服务，管理服务负责启动打包场景。
            self.rpc = msgpackrpc.Client(
                msgpackrpc.Address(self.server_host, self.server_port), timeout=180
            )
            if not self.rpc.call("ping"):
                raise RuntimeError("AirVLN 管理服务连通性检查失败")
            # 请求打开指定场景，返回值包含成功标志以及场景 IP 和端口。
            opened = self.rpc.call("reopen_scenes", self.server_host, [self.scene_id])
        except Exception as exc:
            raise RuntimeError(
                f"无法打开 AirVLN 场景 {self.scene_id}；请先启动仿真服务。"
                f"详细原因为 {type(exc).__name__}: {exc}"
            ) from exc
        if not opened or not opened[0] or not opened[1] or not opened[1][1]:
            raise RuntimeError(f"AirVLN 服务未能打开场景 {self.scene_id}: {opened}")
        ip = opened[1][0]
        if isinstance(ip, bytes):
            ip = ip.decode("utf-8")
        port = int(opened[1][1][0])
        # 场景启动需要时间，在截止时间内轮询 TCP 端口。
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
                f"AirVLN 场景 {self.scene_id} 未能打开 API 端口 {ip}:{port} "
                f"，等待超时，最近一次错误为 {last_error}"
            )
        self.client = airsim.VehicleClient(ip=ip, port=port, timeout_value=60)
        self.client.confirmConnection()

    # 关闭场景和 RPC 客户端。清理错误会被忽略，避免掩盖原先的运行异常。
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

    # 把 AirSim 返回的位置和四元数转换成项目统一的 PoseState。
    def _pose_state(self, raw=None) -> PoseState:
        if raw is None:
            raw = self.client.simGetVehiclePose(vehicle_name=self.vehicle_name)
        p, q = raw.position, raw.orientation
        return PoseState(
            (float(p.x_val), float(p.y_val), float(p.z_val)),
            (float(q.x_val), float(q.y_val), float(q.z_val), float(q.w_val)),
        )

    # 按数据集起点放置无人机，并等待场景稳定。起点放置允许穿过碰撞体。
    def reset(self, start_pose: PoseState) -> None:
        if self.client is None:
            raise RuntimeError("AirVLN 仿真接口尚未连接")
        p = self.airsim.Vector3r(*start_pose.position)
        q = self.airsim.Quaternionr(*start_pose.orientation)
        # 将无人机放到任务规定的起点，这一步属于任务重置。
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
                raise RuntimeError(f"RGB 数据长度 {rgb_raw.size} 与图像尺寸 {w}x{h} 不符")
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

    # 请求 RGB 和米制平面深度，整理数组、相机位姿和无人机位姿，返回 Observation。
    def observe(self) -> Observation:
        if self.client is None:
            raise RuntimeError("AirVLN 仿真接口尚未连接")
        # Scene 请求彩色字节，DepthPlanar 请求浮点米制深度。
        requests = [
            self.airsim.ImageRequest(self.camera_name, self.airsim.ImageType.Scene,
                                     pixels_as_float=False, compress=False),
            self.airsim.ImageRequest(self.camera_name, self.airsim.ImageType.DepthPlanar,
                                     pixels_as_float=True, compress=False),
        ]
        # 等待仿真渲染返回彩色图和深度图。
        try:
            responses = self.client.simGetImages(requests, vehicle_name=self.vehicle_name)
        except Exception as exc:
            raise RuntimeError(
                "AirSim 已连接，但彩色图/深度图请求失败；场景可能在图像渲染阶段卡住或退出。"
                "请查看仿真窗口里的 [scene] 日志。"
                f"底层错误：{type(exc).__name__}: {exc}"
            ) from exc
        if len(responses) != 2:
            raise RuntimeError(f"AirVLN 返回了 {len(responses)} 张图像，预期为彩色图和深度图各一张")
        rgb_response, depth_response = responses
        return self._observation(depth_response, rgb_response)

    # EGO 每个控制周期只需深度；RGB 留给需要模型识别的周期采集。
    def observe_depth(self) -> Observation:
        if self.client is None:
            raise RuntimeError("AirSim 仿真接口尚未连接")
        request = self.airsim.ImageRequest(
            self.camera_name, self.airsim.ImageType.DepthPlanar,
            pixels_as_float=True, compress=False,
        )
        try:
            responses = self.client.simGetImages([request], vehicle_name=self.vehicle_name)
        except Exception as exc:
            raise RuntimeError(
                "AirSim 深度图请求失败；场景可能在图像渲染阶段卡住或退出。"
                f"底层错误：{type(exc).__name__}: {exc}"
            ) from exc
        if len(responses) != 1:
            raise RuntimeError(f"AirSim 返回了 {len(responses)} 张深度图，预期为 1 张")
        return self._observation(responses[0])

    # 执行一个短位姿步。读取碰撞与实际位置，失败时回滚到执行前的位置。
    def move_one_setpoint(self, target: PoseState) -> tuple[bool, dict[str, Any]]:
        """执行一个短位姿步。读取碰撞与实际位置，失败时回滚到执行前的位置。"""
        if self.client is None:
            raise RuntimeError("AirVLN 仿真接口尚未连接")
        # 保存执行前位姿，以便碰撞或未到位时回滚。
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
