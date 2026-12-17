"""Keep a world target between semantic decisions while checking geometry on fresh observations.

This AirSim implementation draws on the separation of grounding and motion in Fly0,
event triggers in GeoNav and target persistence in VLNontheFly.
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
    """Allow edge boxes during coarse localization but require a full depth patch at the anchor."""
    bbox = np.asarray(data["bbox_norm"], dtype=float)
    anchor = np.asarray(data["anchor_uv"], dtype=float)
    valid_flags = data.get("target_visible") is True and data.get("top_visible") is True
    if not valid_flags or bbox.shape != (4,) or anchor.shape != (2,):
        raise ValueError("The top is not clearly visible")
    if not np.isfinite(bbox).all() or not np.isfinite(anchor).all():
        raise ValueError("Grounding coordinates must be finite")
    x0, y0, x1, y1 = bbox
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1) or (not coarse and y0 <= .02):
        raise ValueError("The object top is truncated or the bounding box is invalid")
    if not (x0 <= anchor[0] <= x1 and y0 <= anchor[1] <= y0 + .25 * (y1-y0)):
        raise ValueError("The anchor must lie within the top quarter of the box")
    h, w = observation.depth_m.shape
    u, v = anchor * [w-1, h-1]
    iu, iv = int(round(u)), int(round(v))
    if iu < 2 or iv < 2 or iu+2 >= w or iv+2 >= h:
        raise ValueError("The top anchor is too close to the image edge")
    patch = observation.depth_m[max(0,iv-2):iv+3, max(0,iu-2):iu+3]
    good = patch[np.isfinite(patch) & (patch > .25) & (patch < max_depth)]
    if good.size < max(5, .6 * patch.size):
        raise ValueError("There is insufficient depth at the top to exclude sky pixels")
    z = float(np.median(good))
    if float(np.quantile(good,.9)-np.quantile(good,.1)) > .3 * z:
        raise ValueError("Mixed depths make the top estimate unreliable")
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
                return False  # Down is positive in NED. The drone must be above the top.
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
        # Confidence ranks candidates. Visibility, depth and geometry determine
        # whether we can lock a 3D target.
        fov = float(self.cfg.get("horizontal_fov_deg", 90))
        if subgoal.goal_type == "above_object":
            data = decision.grounding or {}
            try:
                anchor_world = crown_point(observation, data, fov, self.cfg.get("max_depth_m", 80))
                if reference_xy is not None:
                    offset = distance(anchor_world[:2], reference_xy[:2])
                    if offset > float(self.cfg.get("tree_identity_tolerance_m", 5.0)):
                        raise ValueError(f"Top estimate is {offset:.1f} m from the locked target horizontally. Recheck identity.")
                x0,y0,x1,y1 = data["bbox_norm"]
                h,w = observation.depth_m.shape
                target = anchor_world.copy()
                clearance = subgoal.clearance_m
                source = "instruction"
                if clearance is None and self.cfg.get("level_overhead_approach"):
                    # Maintain altitude if already above the object with adequate clearance.
                    clearance = max(float(self.cfg.get("minimum_overhead_clearance_m", 1.0)),
                                    float(anchor_world[2] - observation.pose.position[2]))
                    source = "current_altitude_or_minimum_clearance"
                elif clearance is None:
                    # A visible base has a larger NED z than the top.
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
                # Require a new identity check if a refreshed anchor is far from the original.
                old_anchor = self.identity_anchors.get(subgoal_index)
                if old_anchor is not None and distance(old_anchor, g.anchor_position) > 3:
                    raise ValueError("The new anchor is more than 3 m from the locked target. Recheck identity.")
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
                "note": "The top is an RGB-D estimate. Verify target identity across views."}
