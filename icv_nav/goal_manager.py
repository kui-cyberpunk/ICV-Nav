"""语义低频、几何高频：固定世界目标，按事件失效；不缓存旧图像的安全结论。

算法参考：Fly0的目标定位/执行分离、GeoNav的条件触发、VLNontheFly的目标保持。
本文件为适配现有AirSim接口的新实现，未复制原仓库代码。
"""
from dataclasses import dataclass, asdict
import time
import numpy as np

from .geometry import camera_ray, rotate_vector, pixel_to_world, distance


@dataclass
class LockedGoal:
    position: tuple
    subgoal_index: int
    kind: str
    label: str
    acquired_step: int
    acquired_at: float
    source_position: tuple
    anchor_position: tuple | None = None
    success_radius_m: float | None = None


def crown_point(observation, data, fov, max_depth, *, coarse=False):
    """粗估允许框贴边，但锚点深度窗口必须完整；近距验收保留更严格的边缘余量。"""
    bbox = np.asarray(data["bbox_norm"], dtype=float)
    anchor = np.asarray(data["anchor_uv"], dtype=float)
    valid_flags = data.get("target_visible") is True and data.get("top_visible") is True
    if not valid_flags or bbox.shape != (4,) or anchor.shape != (2,):
        raise ValueError("顶部没有明确可见证据")
    if not np.isfinite(bbox).all() or not np.isfinite(anchor).all():
        raise ValueError("定位坐标非有限数")
    x0, y0, x1, y1 = bbox
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1) or (not coarse and y0 <= .02):
        raise ValueError("目标顶部截断，无法定位顶部")
    if not (x0 <= anchor[0] <= x1 and y0 <= anchor[1] <= y0 + .25 * (y1-y0)):
        raise ValueError("锚点不在框内顶部区域")
    h, w = observation.depth_m.shape
    u, v = anchor * [w-1, h-1]
    iu, iv = int(round(u)), int(round(v))
    if iu < 2 or iv < 2 or iu+2 >= w or iv+2 >= h:
        raise ValueError("顶部锚点太靠近图像边缘")
    patch = observation.depth_m[max(0,iv-2):iv+3, max(0,iu-2):iu+3]
    good = patch[np.isfinite(patch) & (patch > .25) & (patch < max_depth)]
    if good.size < max(5, .6 * patch.size):
        raise ValueError("顶部深度不足，不能用天空深度代替")
    z = float(np.median(good))
    if float(np.quantile(good,.9)-np.quantile(good,.1)) > .3 * z:
        raise ValueError("顶部深度混合，定位不稳定")
    return pixel_to_world(u, v, z, observation, fov)


class GoalManager:
    def __init__(self, cfg=None):
        self.cfg = cfg or {}
        self.active = None
        self.identity_anchors = {}
        self.last_reason = "no_goal"

    def invalidate(self, reason):
        self.active = None
        self.last_reason = reason

    def reached(self, observation, subgoal_index):
        g = self.active
        tolerance = float(self.cfg.get("goal_tolerance_m", .75))
        if g and g.kind == "visible_top_estimate":
            if g.anchor_position is None or observation.pose.position[2] >= g.anchor_position[2]:
                return False  # NED 向下为正，机体必须已高于确认的顶部。
            tolerance = float(g.success_radius_m or self.cfg.get("above_object_success_radius_m", tolerance))
        return bool(g and g.subgoal_index == subgoal_index and
                    distance(g.position, observation.pose.position) <= tolerance)

    def reuse(self, observation, subgoal_index, step):
        g = self.active
        if not g or g.subgoal_index != subgoal_index:
            self.last_reason = "new_subgoal"
            return None
        if self.reached(observation, subgoal_index):
            self.last_reason = "geometric_goal_reached"
            return None
        expired = (step - g.acquired_step >= int(self.cfg.get("max_goal_steps", 3)) or
                   time.monotonic() - g.acquired_at > float(self.cfg.get("max_goal_age_s", 30)))
        if expired:
            self.last_reason = "goal_expired"
            return None
        self.last_reason = "reuse_world_goal"
        return g

    def acquire(self, observation, decision, subgoal, subgoal_index, step, *, reference_xy=None):
        # 置信度只用于模型在多个候选之间排序，不作为绝对拒绝门槛。
        # 是否能锁定三维目标仍由可见性、深度有效性和几何一致性决定。
        fov = float(self.cfg.get("horizontal_fov_deg", 90))
        if subgoal.goal_type == "above_object":
            data = decision.grounding or {}
            try:
                anchor_world = crown_point(observation, data, fov, self.cfg.get("max_depth_m", 80))
                if reference_xy is not None:
                    offset = distance(anchor_world[:2], reference_xy[:2])
                    if offset > float(self.cfg.get("tree_identity_tolerance_m", 5.0)):
                        raise ValueError(f"顶部与已锁定目标水平相差 {offset:.1f} 米，身份待复核")
                x0,y0,x1,y1 = data["bbox_norm"]
                h,w = observation.depth_m.shape
                target = anchor_world.copy()
                clearance = subgoal.clearance_m
                source = "instruction"
                if clearance is None and self.cfg.get("level_overhead_approach"):
                    # NED 向下为正；已经高于顶部时尽量沿用当前高度。
                    clearance = max(float(self.cfg.get("minimum_overhead_clearance_m", 1.0)),
                                    float(anchor_world[2] - observation.pose.position[2]))
                    source = "current_altitude_or_minimum_clearance"
                elif clearance is None:
                    # 可见底部与顶部投影到同一世界坐标系，NED 中底部 z 较大。
                    clearance = float(self.cfg.get("default_tree_clearance_m", 2.0))
                    source = "fallback"
                    base = np.asarray(data.get("base_uv"), dtype=float)
                    if (base.shape == (2,) and np.isfinite(base).all() and y1 < .99
                            and x0 <= base[0] <= x1 and y1-.25*(y1-y0) <= base[1] <= y1):
                        bu,bv = base * [w-1,h-1]
                        bx,by = round(bu),round(bv)
                        patch = observation.depth_m[max(0,by-2):by+3,max(0,bx-2):bx+3]
                        valid = patch[np.isfinite(patch) & (patch > .25) & (patch < self.cfg.get("max_depth_m",80))]
                        if valid.size >= max(5,.6*patch.size):
                            depth = float(np.median(valid))
                            if np.quantile(valid,.9)-np.quantile(valid,.1) <= .3*depth:
                                bottom = pixel_to_world(bu,bv,depth,observation,fov)
                                height = float(bottom[2]-anchor_world[2])
                                if height > 0:
                                    clearance, source = float(np.clip(height,1,5)), "estimated_height"
                target[2] -= clearance
                data["applied_clearance_m"] = clearance
                data["clearance_source"] = source
                success_radius = float(
                    self.cfg.get("explicit_height_success_radius_m", self.cfg.get("goal_tolerance_m", .75))
                    if subgoal.clearance_m is not None or subgoal.hover_duration_s is not None
                    else self.cfg.get("above_object_success_radius_m", 10.0)
                )
                g = LockedGoal(tuple(target), subgoal_index, "visible_top_estimate", subgoal.label,
                               step, time.monotonic(), observation.pose.position, tuple(anchor_world),
                               success_radius)
                # 刷新同一子目标时不允许无声地换成另一棵远处的树。
                old_anchor = self.identity_anchors.get(subgoal_index)
                if old_anchor is not None and distance(old_anchor, g.anchor_position) > 3:
                    raise ValueError("重定位与已锁定目标差异超过3米，需要重新确认身份")
                self.identity_anchors.setdefault(subgoal_index, g.anchor_position)
            except (KeyError, TypeError, ValueError) as exc:
                self.last_reason = "grounding_rejected: " + str(exc)
                return None
        else:
            h, w = observation.depth_m.shape
            ray, _ = camera_ray(decision.u_norm*(w-1), decision.v_norm*(h-1), w, h, fov)
            target = np.asarray(observation.pose.position) + rotate_vector(observation.camera_orientation, ray) * decision.lookahead_m
            g = LockedGoal(tuple(target), subgoal_index, "local_waypoint", decision.landmark_label,
                           step, time.monotonic(), observation.pose.position)
        self.active = g
        self.last_reason = "goal_acquired"
        return g

    def summary(self):
        return {"goal": asdict(self.active) if self.active else None, "event": self.last_reason,
                "note": "顶部位置是RGB-D估计，不是仿真真值；不提供跨视角身份保证。"}
