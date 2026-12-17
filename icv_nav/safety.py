"""Depth checks for short local segments and world-space approach targets."""
from __future__ import annotations

from typing import Any
import math
import numpy as np

from .geometry import camera_ray, quat_xyzw, rotate_vector, world_to_pixel
from .types import Observation, PoseState, SafeMotion, WaypointDecision


class SafeLocalPlanner:
    """Check a straight segment using visible depth without modeling the full airframe."""

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg

    def plan_to_world(self, observation, current, goal_position, max_step_m=None, *, min_step_m=None, near_camera_prefix_m=0.0):
        """Check the depth corridor to a fixed target for a short step or a full coarse segment."""
        start = np.asarray(current.position, dtype=float)
        delta = np.asarray(goal_position, dtype=float) - start
        length = float(np.linalg.norm(delta))
        if not np.isfinite(delta).all() or length < 1e-6:
            return SafeMotion(False, None, [], 0, "Invalid target or target already reached")
        step_limit = float(max_step_m if max_step_m is not None else self.cfg.get("max_step_m", 2))
        delta *= min(1, step_limit / length)
        vertical = float(self.cfg.get("max_vertical_step_m", 1))
        if abs(delta[2]) > vertical:
            delta *= vertical / abs(delta[2])
        min_step = float(self.cfg.get("min_step_m", .5) if min_step_m is None else min_step_m)
        if np.linalg.norm(delta) < min_step:
            return SafeMotion(False, None, [], 0, "Geometric step is below the minimum distance")
        depth = np.asarray(observation.depth_m)
        if depth.ndim != 2 or depth.size == 0:
            return SafeMotion(False, None, [], 0, "Missing or invalid depth image")
        h, w = depth.shape
        min_depth = float(self.cfg.get("min_valid_depth_m", .5))
        max_depth = float(self.cfg.get("max_depth_m", 80.0))
        if not (0 < min_depth < max_depth):
            return SafeMotion(False, None, [], 0, "Invalid depth range")
        radius_m = float(self.cfg.get("body_radius_m", .35))
        fov = float(self.cfg.get("horizontal_fov_deg", 90))
        focal = w / (2 * math.tan(math.radians(fov)/2))
        count = max(2, int(math.ceil(np.linalg.norm(delta)/.5)))
        trajectory = [tuple(start + delta*i/count) for i in range(1,count+1)]
        clearance = float("inf")
        last_pixel = None
        for i, point in enumerate(trajectory):
            projected = world_to_pixel(point, observation, fov)
            # A forward-mounted camera may not see the very start of the segment.
            if projected is None:
                if i < count-1 and np.linalg.norm(np.asarray(point)-start) <= .6:
                    continue
                return SafeMotion(False, None, [], 0, "Trajectory extends behind the camera, new view required")
            u, v, forward = projected
            footprint = max(2, int(math.ceil(focal*radius_m/max(forward, .5))))
            iu, iv = int(round(u)), int(round(v))
            if not (1 <= iu < w-1 and 1 <= iv < h-1):
                # During tracking, skip only the blind region beside the vehicle. The endpoint must be visible.
                if i < count - 1 and np.linalg.norm(np.asarray(point) - start) <= near_camera_prefix_m:
                    continue
                return SafeMotion(False, None, [], 0, "Trajectory center outside the field of view, new view required")
            # Check only the visible portion of the near-body footprint.
            patch = depth[max(0,iv-footprint):min(h,iv+footprint+1), max(0,iu-footprint):min(w,iu+footprint+1)]
            # Out-of-range pixels do not establish free space.
            valid = patch[np.isfinite(patch) & (patch >= min_depth) & (patch <= max_depth)]
            if valid.size < max(5, .6*patch.size):
                return SafeMotion(False, None, [], 0, "Insufficient valid depth in the trajectory corridor")
            obstacle = float(np.quantile(valid,.15))
            clearance = min(clearance, obstacle-forward)
            if obstacle < forward + float(self.cfg.get("clearance_margin_m", 1.5)):
                return SafeMotion(False, None, [], max(0,clearance), "Depth indicates an obstruction or insufficient clearance")
            last_pixel = (iu,iv)
        target = PoseState(tuple(start+delta), tuple(current.orientation))
        return SafeMotion(True, target, trajectory, clearance if math.isfinite(clearance) else 0,
                          "Fixed target depth check passed", last_pixel)

    # Limit the step using local depth, clearance and horizontal and vertical bounds.
    def plan(self, observation: Observation, current: PoseState, decision: WaypointDecision) -> SafeMotion:
        depth = np.asarray(observation.depth_m, dtype=np.float32)
        if depth.ndim != 2 or depth.size == 0:
            return SafeMotion(False, None, [], 0.0, "Missing or invalid depth image")
        h, w = depth.shape
        # Convert normalized model coordinates to image pixels.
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

        # Use a patch to reduce the influence of invalid pixels.
        patch = depth[max(0, v-radius):min(h, v+radius+1), max(0, u-radius):min(w, u+radius+1)]
        valid = patch[np.isfinite(patch) & (patch >= min_depth) & (patch <= max_depth)]
        if valid.size < int(self.cfg.get("min_valid_depth_pixels", 5)):
            return SafeMotion(False, None, [], 0.0, "Too few valid depth pixels around the proposed waypoint", (u, v))

        # Scale planar depth by ray length to obtain range along the ray.
        ray_cam, ray_norm = camera_ray(u, v, w, h, fov)
        # The 15th percentile favors nearer obstacles.
        clearance_m = float(np.quantile(valid.astype(np.float64), 0.15) * ray_norm)
        available_m = clearance_m - clearance_margin
        # Choose the shortest of requested, configured and available distances.
        travel_m = min(decision.lookahead_m, max_step, available_m)
        if travel_m < min_step:
            return SafeMotion(False, None, [], max(clearance_m, 0.0),
                              f"Obstacle limits travel to {available_m:.2f} m, below the minimum of {min_step:.2f} m", (u, v))

        direction_world = rotate_vector(observation.camera_orientation, ray_cam)
        direction_world /= max(float(np.linalg.norm(direction_world)), 1e-9)
        delta = direction_world * travel_m
        if abs(float(delta[2])) > max_vertical:
            scale = max_vertical / abs(float(delta[2]))
            delta *= scale
            travel_m *= scale
        if travel_m < min_step:
            return SafeMotion(False, None, [], clearance_m, "Insufficient travel distance after limiting vertical motion", (u, v))

        start = np.asarray(current.position, dtype=np.float64)
        target_xyz = start + delta
        step_resolution = max(0.1, float(self.cfg.get("trajectory_sample_m", 0.75)))
        n = max(1, int(math.ceil(float(np.linalg.norm(delta)) / step_resolution)))
        # Preview the straight segment and command its endpoint.
        trajectory = [tuple((start + delta * (i / n)).tolist()) for i in range(1, n + 1)]
        target = PoseState(tuple(target_xyz.tolist()), quat_xyzw(current.orientation))
        return SafeMotion(True, target, trajectory, clearance_m,
                          f"Local plan accepted, step {travel_m:.2f} m, estimated obstacle range {clearance_m:.2f} m", (u, v))
