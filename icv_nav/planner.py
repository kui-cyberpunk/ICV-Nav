"""Decompose instructions and choose image waypoints from observations, memory and feedback."""
from __future__ import annotations

from typing import Any
import json
import math
from pathlib import Path

import numpy as np

from .llm import OpenAICompatibleVLM
from .types import Observation, Subgoal, WaypointDecision


class RoutePlanner:
    """Plan ordered subgoals and request visual waypoint decisions."""
    def __init__(self, vlm: OpenAICompatibleVLM, max_subgoals: int = 8, cache_dir=None):
        self.vlm = vlm
        self.max_subgoals = int(max_subgoals)
        self.cache_dir = Path(cache_dir) if cache_dir else None

    def decompose(self, instruction: str, *, allow_motion=False) -> tuple[list[Subgoal], dict[str, Any]]:
        prompt = f"""Convert the drone instruction into 1 to {self.max_subgoals} ordered subgoals.
Preserve the requested order, ordinal words, direction and spatial relationships. Use only stated map facts.
Each subgoal represents one destination or action. Keep identification, centering, inspection, approach
and hover together when they serve the same destination. Do not add visibility or centering requirements.
Use the following goal types:
- near_object for finding an object or stopping near it. Set arrival_radius_m only for an explicit
  final horizontal radius. "Stop within 5 m horizontally" means 5. "Stop nearby" means null.
  "The tree more than 20 m behind you" describes which tree to select, so the radius stays null.
- above_object for reaching an object's top or hovering above it, including a treetop, car roof or
  umbrella canopy. "Fly 5 m above the first tree" is a single above_object subgoal with clearance_m=5.
  Set clearance_m to null unless the user specifies vertical clearance above the top. Never substitute
  object height, horizontal distance or a bearing. Set hover_duration_s only for explicit timed hovering
  above an object, converting minutes to seconds. Otherwise return null.
- visual for other destinations that require a camera view.
Use clockwise-positive heading_deg. With heading_reference="relative", use the initial heading as
the origin. Straight ahead is 0, front right 45, right 90, rear right 135, directly behind 180,
rear left -135, left -90 and front left -45. Explicit angles take precedence, e.g. 30 degrees left
is -30. For compass bearings or absolute headings use heading_reference="north" with north 0 and east 90.
Use null for an unspecified search bearing or a relation only between objects.
Return only one JSON object with English text and this schema:
{{"subgoals":[{{"label":"short target name","spatial_constraint":"required spatial relation","completion_cue":"visual evidence of arrival","goal_type":"visual","arrival_radius_m":null,"clearance_m":null,"hover_duration_s":null,"heading_deg":null,"heading_reference":"relative"}}]}}
Instruction: {instruction}
"""
        if allow_motion:
            prompt += """Two additional goal types are available for simulator commands.
- motion for body-relative translation, relative turns, takeoff or hovering without a visual target.
  Use a single lowercase action as the label. Examples include "fly forward 10 m", "fly down 2 m",
  "turn left 135 degrees", "turn right 180 degrees", "take off" and "hover".
  Normalize number words and informal requests. "Hi, move forward about ten meters" means "fly forward 10 m".
  A U-turn or an unspecified half turn means "turn right 180 degrees". Keep absolute headings absolute.
- clarify for ambiguous or incomplete actions. Put a short question in the label. For "please turn",
  ask for direction and angle. For "turn 90 degrees", ask only for the direction.
Combine a clarification with the pending request and return only outstanding actions. Respect a cancellation
or replacement instruction. Keep mixed commands in order. Finding or facing an object needs a visual goal.
Never invent a visual target for a pure motion command.
"""
        # Cache text decomposition by model and full prompt. Visual decisions always use fresh observations.
        cache_file = self.cache_dir / "routes.json" if self.cache_dir else None
        cache = {}
        cache_key = json.dumps([getattr(self.vlm, "model", ""), prompt], ensure_ascii=False)
        if cache_file and cache_file.exists():
            try:
                cache = json.loads(cache_file.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                cache = {}
        if cache_key in cache:
            data, usage = cache[cache_key], {"cache_hit": True, "purpose": "route_decomposition"}
        else:
            data, usage = self.vlm.ask_json(prompt, purpose="route_decomposition")
        raw = data.get("subgoals")
        if not isinstance(raw, list) or not raw:
            raise ValueError("The model did not return an ordered list of subgoals")
        subgoals: list[Subgoal] = []
        for item in raw[: self.max_subgoals]:
            if not isinstance(item, dict) or not str(item.get("label", "")).strip():
                continue
            if "goal_type" not in item:
                raise ValueError("Subgoal is missing goal_type")
            subgoals.append(Subgoal(
                search_direction=str(item.get("search_direction","unspecified")),
                label=str(item["label"]).strip(),
                spatial_constraint=str(item.get("spatial_constraint", "")).strip(),
                completion_cue=str(item.get("completion_cue", "")).strip(),
                goal_type=str(item["goal_type"]),
                arrival_radius_m=float(item["arrival_radius_m"]) if item.get("arrival_radius_m") is not None else None,
                clearance_m=float(item["clearance_m"]) if item.get("clearance_m") is not None else None,
                hover_duration_s=float(item["hover_duration_s"]) if item.get("hover_duration_s") is not None else None,
                heading_deg=float(item["heading_deg"]) if item.get("heading_deg") is not None else None,
                heading_reference=str(item.get("heading_reference","relative")),
            ))
            goal = subgoals[-1]
            if goal.search_direction not in {"front","right","back","left","unspecified"}:
                raise ValueError("Invalid search direction")
            if goal.heading_reference not in {"relative","north"} or (goal.heading_deg is not None and not math.isfinite(goal.heading_deg)):
                raise ValueError("Invalid heading or reference frame")
            if allow_motion and goal.goal_type in {"motion", "clarify"}:
                from .motion import split_motion
                if goal.goal_type == "motion" and goal.label not in {"take off", "hover"}:
                    action = split_motion(goal.label)
                    if (not action or action[2] or action[1] is None or not math.isfinite(action[1])
                            or action[1] <= 0 or (action[0].startswith("turn_") and action[1] > 360)):
                        goal.goal_type = "clarify"
                        goal.label = "Which direction and distance should I move, or which way and how far should I turn?"
                continue
            if goal.goal_type not in {"visual", "near_object", "above_object"}:
                raise ValueError("Invalid subgoal type or height")
            if goal.goal_type == "above_object" and goal.clearance_m is not None and not (0 < goal.clearance_m <= 50):
                raise ValueError("Clearance above the object must be greater than 0 and at most 50 m")
            if goal.hover_duration_s is not None and (goal.goal_type != "above_object"
                    or not math.isfinite(goal.hover_duration_s) or goal.hover_duration_s <= 0):
                raise ValueError("Timed hovering requires an above_object goal and a positive duration")
        if not subgoals:
            raise ValueError("Subgoals are empty or malformed")
        if cache_file and not usage.get("cache_hit"):
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache[cache_key] = data
            cache_file.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
        return subgoals, usage

    def decide(
        self,
        instruction: str,
        subgoal: Subgoal,
        subgoal_index: int,
        subgoal_count: int,
        memory_summary: dict[str, Any],
        feedback: str,
        observation: Observation,
        current_pose: list[float],
        max_lookahead_m: float,
        search_views=None,
        history_bev=None,
    ) -> tuple[WaypointDecision, dict[str, Any]]:
        prompt = f"""Choose a visual waypoint for the current drone navigation subgoal.
Route: {instruction}
Subgoal {subgoal_index + 1} of {subgoal_count}: {subgoal.label}
Goal type: {subgoal.goal_type}
Clearance above the top: {str(subgoal.clearance_m) + " m" if subgoal.clearance_m is not None else "estimate from object height"}
Spatial constraints: {subgoal.spatial_constraint or "unspecified"}
Completion cue: {subgoal.completion_cue or "visually confirm the named target or area"}
AirSim position [north, east, down]: {json.dumps(current_pose)}
Map from previous observations: {json.dumps(memory_summary, ensure_ascii=False)}
Last execution feedback: {feedback or "none"}

Treat candidate_tree_ned as a rough estimate from a previous view. Keep the intended instance and
provide a fresh observation for RGB-D localization whenever it is visible, especially at a distant review point.
Left and right in the instruction refer to the initial search. The target may now be straight ahead.
Pick a visible, traversable point that helps reach the goal. Avoid nearby obstacle surfaces.
Choose the most likely candidate. Confidence ranks candidates without a fixed cutoff. Break close ties
using the requested bearing and ordinal or distance. Return a lone recognizable candidate even when
uncertain so the planner can check depth. When uncertain, choose a shorter or more conservative visible move.
Maximum lookahead: {max_lookahead_m:.1f} m. Normalize image coordinates to [0,1] with (0,0) at the upper left.

Return one JSON object with English labels and reasons:
{{"u_norm":0.5,"v_norm":0.5,"lookahead_m":3.0,"subgoal_reached":false,"finished":false,"landmark_label":"short landmark name","confidence":0.0,"reason":"brief visual evidence"}}
For above_object and near_object include a grounding object:
{{"target_visible":true,"top_visible":true,"bbox_norm":[0.2,0.2,0.6,0.8],"anchor_uv":[0.4,0.22]}}
Place anchor_uv on the visible top surface. Avoid sky pixels. If the target is identifiable but the top
is hidden, give a box around the visible portion, target_visible=true and top_visible=false. Report the
need for a different view instead of repeatedly approaching the ground in front of a tree. The object
can be off-center. Use target_visible=false if you cannot identify it. Confidence measures target identity.
If no clearance was requested, include base_uv at the visible contact point with the ground. Use null
for an occluded, clipped or uncertain base.
Set subgoal_reached=true only if the scene supports the completion cue. For above_object, also require
geometric arrival evidence from memory. Proximity alone is insufficient. Set finished=true only after
completing every subgoal.
"""
        images = observation.rgb
        if search_views:
            labels = list(search_views)
            prompt += f"""The current camera views in order are {json.dumps(labels)}.
Include matched_view with the selected view label. Pick the most confident candidate across all views,
using the instructed direction and ordinal to break ties. Keep visible candidates even at low confidence.
Return matched_view="none" only if no candidate is recognizable in any view. For pure movement,
select traversable ground or open space. Report pixels, boxes and arrival evidence in the chosen view only.
"""
            images = [view.rgb for view in search_views.values()]
        if history_bev is not None:
            prompt += """The last image is the historical map with north up and east right. The white box
marks the start, blue dots the path, yellow the tree estimate, green the coarse waypoint and red the current
position. Use the map to verify identity. Mark top pixels only in a current camera view.
"""
            images = [*(images if isinstance(images, list) else [images]), history_bev]
        if subgoal.goal_type == "near_object":
            prompt += """Include body_uv in grounding, inside the visible object. Fit each box to one
instance, keeping objects at different distances separate. Choose umbrella fabric, a trunk or dense
foliage, or the shaft of a thin pole. Avoid gaps, ground and background. Use structure to distinguish
similar objects such as a drinking fountain with a basin and a flat sign.
"""
        if memory_summary.get("compare_instances"):
            prompt += """List every distinct matching instance in the chosen camera view in a candidates
array. Each item needs label, bbox_norm, body_uv (a normalized point inside the visible surface) and
confidence. Retain candidates at different bearings and ranges for geometric comparison.
"""
        data, usage = self.vlm.ask_json(prompt, images, purpose="visual_decision")
        if memory_summary.get("compare_instances"):
            usage["candidates"] = data.get("candidates", [])
        if search_views:
            selected = data.get("matched_view")
            if selected not in [*search_views, "none"]:
                raise ValueError("The model returned a missing or invalid matched_view. Stopping motion.")
            if subgoal.goal_type in {"above_object", "near_object"} and (data.get("grounding") or {}).get("target_visible") is not True:
                selected = "none"
            usage["matched_view"] = selected
        try:
            u = float(data.get("u_norm", 0.5))
            v = float(data.get("v_norm", 0.5))
            lookahead = float(data.get("lookahead_m", min(2.0, max_lookahead_m)))
            confidence = float(data.get("confidence", 0.0))
        except (TypeError, ValueError) as exc:
            raise ValueError("Waypoint fields must be numeric") from exc
        if not all(math.isfinite(x) for x in (u, v, lookahead, confidence)):
            raise ValueError("Waypoint fields must be finite")
        # Clip coordinates, lookahead and confidence to their allowed ranges.
        decision = WaypointDecision(
            u_norm=float(np.clip(u, 0.0, 1.0)),
            v_norm=float(np.clip(v, 0.0, 1.0)),
            lookahead_m=float(np.clip(lookahead, 0.25, max_lookahead_m)),
            subgoal_reached=data.get("subgoal_reached") is True,
            finished=data.get("finished") is True,
            landmark_label=str(data.get("landmark_label", subgoal.label))[:160],
            confidence=float(np.clip(confidence, 0.0, 1.0)),
            reason=str(data.get("reason", ""))[:500],
            grounding=data.get("grounding") if isinstance(data.get("grounding"), dict) else None,
        )
        return decision, usage
