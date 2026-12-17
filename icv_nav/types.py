"""Shared navigation data types for sensing, planning and motion."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class PoseState:
    """World position in meters and AirSim orientation as an xyzw quaternion."""

    position: tuple[float, float, float]
    orientation: tuple[float, float, float, float]

    def as_dict(self) -> dict[str, Any]:
        return {"position": list(self.position), "orientation_xyzw": list(self.orientation)}


@dataclass
class Episode:
    """A navigation task with its start pose and evaluation references."""

    scene_id: int
    task_index: int  # Zero-based index within the dataset.
    task_id: str
    instruction: str
    start_pose: PoseState
    end_pose: PoseState  # For evaluation only.
    reference_path: list[tuple[float, float, float]] = field(default_factory=list)
    reference_length_m: float = 0.0
    reference_landmarks: list[str] = field(default_factory=list)


@dataclass
class Observation:
    """RGB, planar depth and camera pose at capture time."""

    rgb: np.ndarray  # Height x width x 3.
    depth_m: np.ndarray
    pose: PoseState
    camera_position: tuple[float, float, float]
    camera_orientation: tuple[float, float, float, float]  # xyzw
    timestamp: float  # Seconds.
    # EGO may refresh depth between visual decisions while reusing the previous RGB frame.
    rgb_fresh: bool = True


@dataclass
class Subgoal:
    """One route objective with spatial constraints and a visual completion cue."""

    label: str
    spatial_constraint: str = ""
    completion_cue: str = ""
    goal_type: str = "visual"
    clearance_m: float | None = None
    search_direction: str = "unspecified"
    heading_deg: float | None = None
    heading_reference: str = "relative"
    hover_duration_s: float | None = None
    arrival_radius_m: float | None = None


@dataclass
class WaypointDecision:
    """A proposed image waypoint with normalized coordinates and confidence."""

    u_norm: float
    v_norm: float
    lookahead_m: float
    subgoal_reached: bool
    finished: bool  # The loop checks route progress independently of this signal.
    landmark_label: str
    confidence: float
    reason: str
    grounding: dict[str, Any] | None = None


@dataclass
class SafeMotion:
    """Local planning result with a trajectory preview and clearance estimate."""

    accepted: bool
    target: PoseState | None
    trajectory: list[tuple[float, float, float]]
    clearance_m: float | None
    reason: str
    pixel_uv: tuple[int, int] | None = None
