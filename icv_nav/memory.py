"""Build a local XY occupancy grid and connect confirmed landmarks along the route."""
from __future__ import annotations

from collections import defaultdict
from typing import Any
import math
import numpy as np

from .geometry import depth_cloud_world, distance
from .types import Observation


class MultiScaleMemory:
    """Store observed surfaces, a landmark graph and the recent trajectory."""

    def __init__(self, cfg: dict[str, Any]):
        self.resolution_m = float(cfg.get("grid_resolution_m", 2.0))
        self.stride = int(cfg.get("pointcloud_stride", 24))
        self.max_depth_m = float(cfg.get("max_depth_m", 80.0))
        self.horizontal_fov_deg = float(cfg.get("horizontal_fov_deg", 90.0))
        self.max_cells = int(cfg.get("max_occupied_cells", 12000))
        self.step = 0
        self.observations = 0
        self.cells: dict[str, dict[str, Any]] = {}
        self.landmarks: list[dict[str, Any]] = []
        self.edges: list[list[str]] = []
        self.trajectory: list[list[float]] = []
        self.pointcloud_samples = 0

    # Update map cells from the current view and record the pose.
    def update(self, observation: Observation) -> None:
        self.observations += 1
        self.step += 1
        pos = [float(v) for v in observation.pose.position]
        self.trajectory.append(pos)
        if len(self.trajectory) > 5000:
            self.trajectory = self.trajectory[-5000:]
        # Project sparse depth samples into world coordinates.
        points = depth_cloud_world(
            observation.depth_m,
            observation.camera_position,
            observation.camera_orientation,
            horizontal_fov_deg=self.horizontal_fov_deg,
            stride=self.stride,
            max_depth_m=self.max_depth_m,
        )
        self.pointcloud_samples += int(len(points))
        # Accumulate the NED height range and hit count in each horizontal cell.
        for p in points:
            ix = math.floor(float(p[0]) / self.resolution_m)
            iy = math.floor(float(p[1]) / self.resolution_m)
            key = f"{ix},{iy}"
            row = self.cells.get(key)
            if row is None:
                if len(self.cells) >= self.max_cells:
                    # Evict the least recently observed cell when the grid is full.
                    oldest = min(self.cells, key=lambda k: self.cells[k]["last_step"])
                    self.cells.pop(oldest, None)
                row = {"ix": ix, "iy": iy, "hits": 0, "z_min": float(p[2]), "z_max": float(p[2]), "last_step": self.step}
                self.cells[key] = row
            row["hits"] += 1
            row["z_min"] = min(row["z_min"], float(p[2]))
            row["z_max"] = max(row["z_max"], float(p[2]))
            row["last_step"] = self.step

    # Connect each new landmark to its predecessor in route order.
    def add_confirmed_landmark(self, label: str, position, subgoal_index: int) -> str:
        clean = str(label).strip()[:160] or f"subgoal_{subgoal_index + 1}"
        node_id = f"L{len(self.landmarks) + 1:04d}"
        node = {"id": node_id, "label": clean, "position": [float(x) for x in position],
                "subgoal_index": int(subgoal_index), "step": self.step}
        self.landmarks.append(node)
        if len(self.landmarks) > 1:
            self.edges.append([self.landmarks[-2]["id"], node_id])
        return node_id

    # Bound the spatial summary sent to the visual planner.
    def summary(self, current_position, radius_m: float = 80.0) -> dict[str, Any]:
        current = np.asarray(current_position, dtype=np.float64)
        local_cells = []
        for row in self.cells.values():
            center = np.array([(row["ix"] + 0.5) * self.resolution_m,
                               (row["iy"] + 0.5) * self.resolution_m, current[2]])
            if np.linalg.norm(center[:2] - current[:2]) <= radius_m:
                local_cells.append({"xy_cell": [row["ix"], row["iy"]], "hits": row["hits"],
                                    "z_range": [round(row["z_min"], 1), round(row["z_max"], 1)]})
        # Give priority to nearby landmarks.
        local_landmarks = sorted(
            self.landmarks,
            key=lambda n: distance(n["position"][:2], current[:2]),
        )[:12]
        return {
            "coordinate_frame": "AirSim NED (north, east, down) with coarse XY occupancy cells",
            "grid_resolution_m": self.resolution_m,
            "observations": self.observations,
            "known_occupied_xy_cells": len(self.cells),
            "local_occupied_cells": local_cells[:80],
            "confirmed_landmarks": local_landmarks,
            "route_edges": self.edges[-20:],
            "recent_positions": self.trajectory[-8:],
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "coordinate_frame": "AirSim NED",
            "grid_resolution_m": self.resolution_m,
            "observations": self.observations,
            "pointcloud_samples_total": self.pointcloud_samples,
            "occupied_xy_cells": list(self.cells.values()),
            "landmarks": self.landmarks,
            "route_edges": self.edges,
            "trajectory": self.trajectory,
        }
