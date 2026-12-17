# 局部安全检查。用候选像素附近的深度限制短步距离，生成下一次位姿目标。
from __future__ import annotations

from typing import Any
import math
import numpy as np

from .geometry import camera_ray, quat_xyzw, rotate_vector, world_to_pixel
from .types import Observation, PoseState, SafeMotion, WaypointDecision


# 基于深度的短程直线规划器，尚未实现完整机体碰撞检测。
class SafeLocalPlanner:
    """基于深度的短程直线规划器，尚未实现完整机体碰撞检测。"""

    # 保存配置并初始化当前对象的状态，供后续方法使用。
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg

    def plan_to_world(self, observation, current, goal_position, max_step_m=None, *, min_step_m=None, near_camera_prefix_m=0.0):
        """对固定世界目标检查当前深度走廊；默认短步，也可用于一次粗飞直达。"""
        start = np.asarray(current.position, dtype=float)
        delta = np.asarray(goal_position, dtype=float) - start
        length = float(np.linalg.norm(delta))
        if not np.isfinite(delta).all() or length < 1e-6:
            return SafeMotion(False, None, [], 0, "目标无效或已到达")
        step_limit = float(max_step_m if max_step_m is not None else self.cfg.get("max_step_m", 2))
        delta *= min(1, step_limit / length)
        vertical = float(self.cfg.get("max_vertical_step_m", 1))
        if abs(delta[2]) > vertical:
            delta *= vertical / abs(delta[2])
        min_step = float(self.cfg.get("min_step_m", .5) if min_step_m is None else min_step_m)
        if np.linalg.norm(delta) < min_step:
            return SafeMotion(False, None, [], 0, "几何短步小于最小步长")
        depth = np.asarray(observation.depth_m)
        if depth.ndim != 2 or depth.size == 0:
            return SafeMotion(False, None, [], 0, "深度图缺失或格式错误")
        h, w = depth.shape
        min_depth = float(self.cfg.get("min_valid_depth_m", .5))
        max_depth = float(self.cfg.get("max_depth_m", 80.0))
        if not (0 < min_depth < max_depth):
            return SafeMotion(False, None, [], 0, "深度有效范围配置无效")
        radius_m = float(self.cfg.get("body_radius_m", .35))
        fov = float(self.cfg.get("horizontal_fov_deg", 90))
        focal = w / (2 * math.tan(math.radians(fov)/2))
        count = max(2, int(math.ceil(np.linalg.norm(delta)/.5)))
        trajectory = [tuple(start + delta*i/count) for i in range(1,count+1)]
        clearance = float("inf")
        last_pixel = None
        for i, point in enumerate(trajectory):
            projected = world_to_pixel(point, observation, fov)
            # 相机在机头前方，起始点可能位于相机后；只跳过紧邻机身的起始采样。
            if projected is None:
                if i < count-1 and np.linalg.norm(np.asarray(point)-start) <= .6:
                    continue
                return SafeMotion(False, None, [], 0, "轨迹超出相机前向可观测区域，需要新视角")
            u, v, forward = projected
            footprint = max(2, int(math.ceil(focal*radius_m/max(forward, .5))))
            iu, iv = int(round(u)), int(round(v))
            if not (1 <= iu < w-1 and 1 <= iv < h-1):
                # 连续跟踪时只略过相机紧邻机身的不可见起始段，末端仍须可见。
                if i < count - 1 and np.linalg.norm(np.asarray(point) - start) <= near_camera_prefix_m:
                    continue
                return SafeMotion(False, None, [], 0, "轨迹中心超出当前视野，需要新视角")
            # 近机身投影会覆盖图像边缘；只检查当前可见部分，不冒称完整机体覆盖。
            patch = depth[max(0,iv-footprint):min(h,iv+footprint+1), max(0,iu-footprint):min(w,iu+footprint+1)]
            # 与像素航点规划使用同一深度有效范围，不能把量程外数值视为空旷空间。
            valid = patch[np.isfinite(patch) & (patch >= min_depth) & (patch <= max_depth)]
            if valid.size < max(5, .6*patch.size):
                return SafeMotion(False, None, [], 0, "轨迹走廊的有效深度不足")
            obstacle = float(np.quantile(valid,.15))
            clearance = min(clearance, obstacle-forward)
            if obstacle < forward + float(self.cfg.get("clearance_margin_m", 1.5)):
                return SafeMotion(False, None, [], max(0,clearance), "当前深度显示轨迹被遮挡或安全余量不足")
            last_pixel = (iu,iv)
        target = PoseState(tuple(start+delta), tuple(current.orientation))
        return SafeMotion(True, target, trajectory, clearance if math.isfinite(clearance) else 0,
                          "固定世界目标的深度走廊检查通过", last_pixel)

    # 检查候选像素周围深度，预留障碍间距，限制水平和垂向步长，生成短直线目标。
    def plan(self, observation: Observation, current: PoseState, decision: WaypointDecision) -> SafeMotion:
        depth = np.asarray(observation.depth_m, dtype=np.float32)
        if depth.ndim != 2 or depth.size == 0:
            return SafeMotion(False, None, [], 0.0, "深度图缺失或格式错误")
        h, w = depth.shape
        # 把模型输出的 0～1 图像坐标转为像素位置。
        u = int(round(decision.u_norm * (w - 1)))
        v = int(round(decision.v_norm * (h - 1)))
        radius = int(self.cfg.get("depth_patch_radius_px", 7))
        min_depth = float(self.cfg.get("min_valid_depth_m", 0.5))
        max_depth = float(self.cfg.get("max_depth_m", 80.0))
        clearance_margin = float(self.cfg.get("clearance_margin_m", 1.5))
        min_step = float(self.cfg.get("min_step_m", 0.5))
        max_step = float(self.cfg.get("max_step_m", 4.0))
        max_vertical = float(self.cfg.get("max_vertical_step_m", 1.0))
        fov = float(self.cfg.get("horizontal_fov_deg", 90.0))

        # 检查目标像素附近的深度窗口，减少单个无效像素的影响。
        patch = depth[max(0, v-radius):min(h, v+radius+1), max(0, u-radius):min(w, u+radius+1)]
        valid = patch[np.isfinite(patch) & (patch >= min_depth) & (patch <= max_depth)]
        if valid.size < int(self.cfg.get("min_valid_depth_pixels", 5)):
            return SafeMotion(False, None, [], 0.0, "候选航点周围的有效深度像素不足", (u, v))

        # DepthPlanar 表示投影平面深度，乘以射线长度转换为沿射线距离。
        # 使用邻域深度的低分位数估计障碍距离，再扣除安全余量。
        ray_cam, ray_norm = camera_ray(u, v, w, h, fov)
        # 使用 15% 分位深度估计附近障碍距离，减少较远像素的影响。
        clearance_m = float(np.quantile(valid.astype(np.float64), 0.15) * ray_norm)
        available_m = clearance_m - clearance_margin
        # 实际步长取模型建议、配置上限、可用深度距离中的最小值。
        travel_m = min(decision.lookahead_m, max_step, available_m)
        if travel_m < min_step:
            return SafeMotion(False, None, [], max(clearance_m, 0.0),
                              f"附近障碍限制了移动，可用距离 {available_m:.2f} 米，小于最小步长 {min_step:.2f} 米", (u, v))

        # 将图像射线方向旋转到世界坐标系。
        direction_world = rotate_vector(observation.camera_orientation, ray_cam)
        direction_world /= max(float(np.linalg.norm(direction_world)), 1e-9)
        delta = direction_world * travel_m
        if abs(float(delta[2])) > max_vertical:
            scale = max_vertical / abs(float(delta[2]))
            delta *= scale
            travel_m *= scale
        if travel_m < min_step:
            return SafeMotion(False, None, [], clearance_m, "限制垂直移动后，剩余安全步长不足", (u, v))

        start = np.asarray(current.position, dtype=np.float64)
        target_xyz = start + delta
        step_resolution = max(0.1, float(self.cfg.get("trajectory_sample_m", 0.75)))
        n = max(1, int(math.ceil(float(np.linalg.norm(delta)) / step_resolution)))
        # 生成直线轨迹预览；执行端实际只设置本步末端位姿。
        trajectory = [tuple((start + delta * (i / n)).tolist()) for i in range(1, n + 1)]
        target = PoseState(tuple(target_xyz.tolist()), quat_xyzw(current.orientation))
        return SafeMotion(True, target, trajectory, clearance_m,
                          f"短程规划放行，步长 {travel_m:.2f} 米，估计障碍距离 {clearance_m:.2f} 米", (u, v))
