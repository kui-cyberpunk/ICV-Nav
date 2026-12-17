# Navigation loop for perception, memory, model decisions, planning and flight logging.
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4
from typing import Any
from datetime import datetime, timezone
import json
import os
import math
import re
import time
import csv
import faulthandler

import numpy as np

from .direct_backend import AirSimDirectBackend, TakeoffCollision, create_backend
from .config import PROJECT_ROOT
from .experiment_sheet import experiment_stage
from .geometry import distance, pixel_to_world, world_to_pixel
from .llm import OpenAICompatibleVLM, ModelBudgetExceeded
from .goal_manager import GoalManager, LockedGoal, crown_point
from .instance_selection import (approach_in_circle, blind_lock_review, in_near_blind_zone,
                                 prioritize_memory, rank_candidates, verify_with_instruction_gate)
from .bev import approximate_top, coarse_tree, hint_supports_depth, observation_point, save_bev
from .ego_planner_client import EGOBridgeError, EGOTrackingPending, EGONoLocalCloud, EGOPlannerClient, EGOPlannerRejected
from .memory import MultiScaleMemory
from .planner import RoutePlanner
from .safety import SafeLocalPlanner
from .types import Episode, PoseState, WaypointDecision, SafeMotion, Subgoal


from .motion import split_motion


def candidate_approach(obs, grounding, fov, planner, max_step):
    """Find a visible segment along the target ray without changing the arrival test."""
    box = np.asarray(grounding.get("bbox_norm"), dtype=float)
    if (grounding.get("target_visible") is not True or box.shape != (4,)
            or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)):
        return None
    h, w = obs.depth_m.shape
    u, v = .5 * (box[:2] + box[2:]) * (w-1, h-1)
    ray = pixel_to_world(u, v, 1., obs, fov) - np.asarray(obs.camera_position)
    horizontal = np.linalg.norm(ray[:2])
    if horizontal < .1:
        return None
    start = np.asarray(obs.pose.position)
    for length in dict.fromkeys((max_step, min(2., max_step))):
        xy = start[:2] + ray[:2] * length / horizontal
        # NED Z increases downward. Test descending, level and ascending approaches.
        for slope in (.5, .25, 0., -.25, -.5):
            motion = planner.plan_to_world(obs, obs.pose, (*xy, start[2]+length*slope),
                                           max_step_m=length*math.hypot(1., slope),
                                           near_camera_prefix_m=.6)
            if motion.accepted:
                return motion.target.position
    return None


def relative_destination(position, heading, direction, meters):
    if not math.isfinite(meters) or meters <= 0:
        raise ValueError("Travel distance must be positive")
    x, y, z = position
    if direction in {"up", "down"}:
        return (x, y, z + (-meters if direction == "up" else meters))
    yaw = math.radians(heading + {"forward": 0, "backward": 180, "left": -90, "right": 90}[direction])
    return x + meters * math.cos(yaw), y + meters * math.sin(yaw), z


def fly_relative_motion(backend, ego, obs, target, cfg, trajectory):
    """Track one fixed world target for the entire command."""
    meters = distance(obs.pose.position, target)
    tracking_id = uuid4().hex
    deadline = time.monotonic() + max(30., meters * 4)
    try:
        while time.monotonic() < deadline:
            if distance(obs.pose.position, target) <= float(cfg["simulator"].get("pose_tolerance_m", .4)):
                return
            try:
                plan = ego.plan(obs, target, cfg["simulator"].get("horizontal_fov_deg", 90),
                                pointcloud_stride=cfg.get("map", {}).get("pointcloud_stride", 8),
                                tracking_id=tracking_id, velocity_ned=backend.tracking_velocity())
            except EGOTrackingPending:
                time.sleep(.15)
            else:
                ok, info = backend.follow_track_sample(PoseState(plan.waypoint_ned, obs.pose.orientation))
                if not ok:
                    raise TakeoffCollision(f"Collision during relative motion: {info}")
            obs = backend.observe()
            trajectory.append(list(obs.pose.position))
        raise TimeoutError("Relative motion did not reach the requested position")
    finally:
        backend.stop_tracking()
        backend.client.hoverAsync(vehicle_name=backend.vehicle_name).get()


def execute_motion(direction, amount, backend, ego_client, obs, cfg, trajectory):
    sim_cfg = cfg["simulator"]
    start_position = list(obs.pose.position)
    heading = backend.heading(obs.pose)
    if direction in {"turn_left", "turn_right"}:
        if not math.isfinite(amount) or amount > 360:
            raise ValueError("A single turn must be between 0 and 360 degrees")
        sign = -1 if direction == "turn_left" else 1
        label = f"{direction.replace('_', ' ')} {amount:g} degrees"
        kind = "turn"
        print(label, flush=True)
        # Keep each turn below 180 degrees so the heading controller follows the requested direction.
        count = max(1, math.ceil(amount / 150))
        for part in range(1, count + 1):
            obs = backend.observe_heading(heading + sign * amount * part / count)
        execution = {"status": "turn_completed", "start_yaw_deg": heading,
                     "actual_yaw_deg": backend.heading(obs.pose)}
    else:
        meters = amount if amount is not None else float(
            sim_cfg.get("takeoff_height_m", 5) if direction == "up" else 5)
        target = relative_destination(start_position, heading, direction, meters)
        label = f"fly {direction} {meters:g} m"
        kind = "climb" if direction == "up" else "relative_move"
        print(f"{label}. EGO will track the destination without model calls.", flush=True)
        fly_relative_motion(backend, ego_client, obs, target, cfg, trajectory)
        obs = backend.observe()
        execution = {"status": kind + "_completed", "target_ned": list(target)}
    trajectory.append(list(obs.pose.position))
    execution.update(start_position=start_position, actual_position=list(obs.pose.position))
    return obs, Subgoal(label, goal_type=kind), execution


def _write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _save_crown_diagnostic(observation, grounding: dict[str, Any], rgb_path: Path,
                           max_depth_m: float) -> dict[str, Any] | None:
    """Save the model's treetop anchor and its raw 5x5 depth neighborhood."""
    anchor = np.asarray(grounding.get("anchor_uv"), dtype=float)
    if anchor.shape != (2,) or not np.isfinite(anchor).all():
        return None

    depth = np.asarray(observation.depth_m, dtype=float)
    if depth.ndim != 2 or not depth.size:
        return None
    dh, dw = depth.shape
    u_norm, v_norm = (float(anchor[0]), float(anchor[1]))
    center_u = int(round(u_norm * (dw - 1)))
    center_v = int(round(v_norm * (dh - 1)))

    # Pad image edges with null to keep the depth patch at 5x5.
    matrix: list[list[float | None]] = []
    finite_valid: list[float] = []
    for row in range(center_v - 2, center_v + 3):
        values: list[float | None] = []
        for col in range(center_u - 2, center_u + 3):
            if 0 <= row < dh and 0 <= col < dw:
                value = float(depth[row, col])
                if math.isfinite(value):
                    values.append(value)
                    if 0.25 < value < max_depth_m:
                        finite_valid.append(value)
                else:
                    values.append(None)
            else:
                values.append(None)
        matrix.append(values)

    from PIL import Image, ImageDraw
    rgb_image = Image.fromarray(observation.rgb).convert("RGB")
    draw = ImageDraw.Draw(rgb_image)
    rh, rw = np.asarray(observation.rgb).shape[:2]
    px = int(round(u_norm * (rw - 1)))
    py = int(round(v_norm * (rh - 1)))

    bbox = grounding.get("bbox_norm")
    bbox_pixels = None
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        try:
            x0, y0, x1, y1 = [float(x) for x in bbox]
            if all(math.isfinite(x) for x in (x0, y0, x1, y1)):
                bbox_pixels = [round(x0 * (rw - 1)), round(y0 * (rh - 1)),
                               round(x1 * (rw - 1)), round(y1 * (rh - 1))]
                draw.rectangle(bbox_pixels, outline=(0, 255, 255), width=3)
        except (TypeError, ValueError):
            bbox_pixels = None

    # Scale the depth patch to RGB coordinates and draw it around the anchor.
    rx = rw / dw
    ry = rh / dh
    patch_box = [
        max(0, round((center_u - 2) * rx)), max(0, round((center_v - 2) * ry)),
        min(rw - 1, round((center_u + 2) * rx)), min(rh - 1, round((center_v + 2) * ry)),
    ]
    draw.rectangle(patch_box, outline=(80, 255, 80), width=2)
    draw.ellipse((px - 8, py - 8, px + 8, py + 8), outline=(255, 30, 30), fill=(255, 235, 0), width=3)
    draw.line((px - 15, py, px + 15, py), fill=(255, 30, 30), width=3)
    draw.line((px, py - 15, px, py + 15), fill=(255, 30, 30), width=3)
    label = f"MODEL TOP  RGB=({px},{py})"
    label_top = max(0, rh - 23)
    label_right = min(rw - 1, 12 + len(label) * 7)
    draw.rectangle((6, label_top, label_right, rh - 5), fill=(0, 0, 0))
    draw.text((10, label_top + 3), label, fill=(255, 240, 0))

    annotated_path = rgb_path.with_name(rgb_path.stem + "_model_top.png")
    csv_path = rgb_path.with_name(rgb_path.stem + "_depth_5x5.csv")
    json_path = rgb_path.with_name(rgb_path.stem + "_crown_diagnostic.json")
    rgb_image.save(annotated_path)
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        for values in matrix:
            writer.writerow(["" if value is None else f"{value:.6f}" for value in values])

    metrics = {
        "valid_count": len(finite_valid),
        "valid_median_m": float(np.median(finite_valid)) if finite_valid else None,
        "valid_q10_m": float(np.quantile(finite_valid, 0.1)) if finite_valid else None,
        "valid_q90_m": float(np.quantile(finite_valid, 0.9)) if finite_valid else None,
        "valid_q90_q10_spread_m": (
            float(np.quantile(finite_valid, 0.9) - np.quantile(finite_valid, 0.1))
            if finite_valid else None
        ),
        "valid_depth_range_m": [0.25, float(max_depth_m)],
    }
    metadata = {
        "rgb_path": str(rgb_path),
        "annotated_rgb_path": str(annotated_path),
        "depth_csv_path": str(csv_path),
        "anchor_uv_normalized": [u_norm, v_norm],
        "anchor_pixel_rgb_xy": [px, py],
        "anchor_pixel_depth_uv": [center_u, center_v],
        "rgb_size_wh": [rw, rh],
        "depth_size_wh": [dw, dh],
        "bbox_norm": grounding.get("bbox_norm"),
        "bbox_pixel_rgb_xyxy": bbox_pixels,
        "depth_patch_origin_uv": [center_u - 2, center_v - 2],
        "depth_patch_m": matrix,
        "depth_patch_metrics": metrics,
        "legend": {"cyan_box": "Tree bounding box from the model", "red_yellow_cross": "Model treetop anchor",
                   "green_box": "5x5 depth sample window"},
    }
    _write_json(json_path, metadata)
    metadata["metadata_json_path"] = str(json_path)
    return metadata


# Free flight starts at the simulator spawn point without a reference endpoint.
def run_instruction(cfg: dict[str, Any], scene_id: int, instruction: str,
                    max_steps: int = 5, config_path: str | None = None, *,
                    ego_client: EGOPlannerClient | None = None) -> Path:
    clean_instruction = instruction.strip()
    if not clean_instruction:
        raise ValueError("The route instruction cannot be empty")
    return _run_navigation(
        cfg=cfg,
        scene_id=scene_id,
        instruction=clean_instruction,
        episode=None,
        max_steps=max_steps,
        config_path=config_path,
        ego_client=ego_client,
    )


def run_flight_session(cfg, scene_id, instruction, max_steps, config_path=None, ego_client=None):
    """Keep one simulator connection and model budget per session. Log commands separately."""
    sim_cfg = dict(cfg["simulator"], scene_id=scene_id)
    backend = create_backend(sim_cfg)
    owns_ego = ego_client is None
    ego = ego_client or EGOPlannerClient(cfg["planner"])
    remaining_budget = int(cfg.get("vlm", {}).get("max_requests", max_steps + 1))
    last_output = None
    pending_exports = []
    pending_question = ""
    try:
        if owns_ego:
            print("Connecting to EGO-Planner before takeoff...", flush=True)
            ego.connect()
        else:
            print("EGO-Planner is already connected.", flush=True)
        backend.open()
        takeoff_ned = backend.prepare_navigation()
        print("Takeoff altitude reached. Hovering.", flush=True)
        while True:
            command = instruction.strip().rstrip(".! ").strip()
            if command.casefold() in {"land", "end", "exit", "quit", "!quit"}:
                return last_output
            if command:
                if pending_question:
                    command = pending_question + "\nUser reply or new instruction: " + command
                    pending_question = ""
                command_cfg = dict(cfg, sheet_exports=pending_exports,
                                   vlm=dict(cfg.get("vlm", {}), max_requests=remaining_budget))
                last_output = _run_navigation(command_cfg, scene_id, command, None, max_steps,
                                              config_path, session=(backend, ego))
                result = json.loads(last_output.read_text(encoding="utf8"))
                remaining_budget -= result["vlm"]["request_attempts"]
                if result["termination"] == "needs_clarification":
                    index = result["subgoals_confirmed"]
                    unresolved = [g["label"] for g in result["subgoals"][index:]]
                    context = result["instruction"] if index == 0 else "Handle only the remaining tasks"
                    pending_question = f"Clarify this instruction: {context}. Pending tasks: {unresolved}. Do not repeat completed actions."

                print(f"Command log: {last_output}. Remaining model requests: {remaining_budget}.", flush=True)
                backend.stop_tracking()
                backend.client.hoverAsync(vehicle_name=backend.vehicle_name).get()
                backend.restore_camera()
                if pending_exports:
                    from .experiment_sheet import export_result
                    record_endpoint(last_output, backend, takeoff_ned)
                    export_result(pending_exports.pop())
                if result["collision_count"] or os.getenv("UAV_EXPERIMENT_STAGE"):
                    return last_output
            try:
                instruction = input("Hovering. Enter the next instruction or 'land' to finish: ")
                from .experiment_sheet import select_task
                instruction, sheet_task = select_task(instruction, sim_cfg.get("name"))
                cfg = dict(cfg, sheet_task=sheet_task, sheet_start=time.monotonic())
            except (EOFError, KeyboardInterrupt):
                return last_output
    finally:
        try:
            for record in pending_exports:
                record_endpoint(record, backend, takeoff_ned)
            backend.close()
        finally:
            if owns_ego:
                ego.close()
            for record in pending_exports:
                from .experiment_sheet import export_result
                export_result(record)


def _endpoint_pose(backend, takeoff_ned):
    return {
        "takeoff_ned_m": list(takeoff_ned),
        "end_ned_m": list(backend._pose_state().position),
    }


def record_endpoint(path, backend, takeoff_ned):
    """Sample the vehicle before landing, including when a command raised an error."""
    try:
        result = json.loads(path.read_text(encoding="utf8"))
        result["evaluation_pose"] = _endpoint_pose(backend, takeoff_ned)
        _write_json(path, result)
    except Exception as exc:
        print(f"Failed to record the pre-landing position. Verify horizontal error manually: {exc}", flush=True)


# Only dataset routes have a reference endpoint for benchmark scoring.
def _run_navigation(cfg: dict[str, Any], scene_id: int, instruction: str,
                    episode: Episode | None, max_steps: int | None,
                    config_path: str | None, session=None, ego_client: EGOPlannerClient | None = None) -> Path:
    run_cfg = cfg["run"]
    max_steps = int(max_steps if max_steps is not None else run_cfg.get("max_steps", 80))
    sim_cfg = dict(cfg["simulator"])
    sim_cfg["scene_id"] = scene_id
    backend = session[0] if session else create_backend(sim_cfg)
    planner_cfg = cfg.get("planner", {})
    planner_kind = str(planner_cfg.get("backend", "depth")).lower()
    if planner_kind not in {"depth", "ego"}:
        raise ValueError(f"Unknown local planner: {planner_kind}")
    ego_only = planner_kind == "ego" and planner_cfg.get("obstacle_avoidance") == "ego_only"
    navigation_cfg = cfg.get("navigation", {})
    event_driven = bool(navigation_cfg.get("event_driven", False))
    owns_ego = planner_kind == "ego" and session is None and ego_client is None
    if planner_kind == "ego":
        if not getattr(backend, "physical_flight", False):
            raise ValueError("EGO-Planner requires a direct UE or CityEnviron backend")
        if not event_driven:
            raise ValueError("EGO-Planner requires event_driven goal management for fixed 3D targets")
        if session is not None:
            ego_client = session[1]
        elif owns_ego:
            ego_client = EGOPlannerClient(planner_cfg)
    else:
        ego_client = None
    scene_tag = (
        re.sub(r"[^a-zA-Z0-9_-]+", "_", str(sim_cfg.get("name", "direct"))).lower()
        if getattr(backend, "physical_flight", False) else f"scene{scene_id}"
    )
    memory = MultiScaleMemory(cfg.get("map", {}))
    local_planner = SafeLocalPlanner(cfg.get("safety", {}))
    goal_manager = GoalManager({**navigation_cfg, "horizontal_fov_deg": sim_cfg.get("horizontal_fov_deg",90)})
    method = os.environ.get("UAV_INSTANCE_METHOD", "current")
    if method not in {"current", "A", "B", "C", "D", "D+"}:
        raise ValueError("UAV_INSTANCE_METHOD must be current, A, B, C, D or D+")
    review_instances = method in {"C", "D", "D+"}
    near_approach_enabled = os.environ.get("UAV_NEAR_APPROACH", "1") != "0"
    sheet_stage = experiment_stage(sim_cfg.get("name")) if episode is None else None
    write_sheet = bool(cfg.get("sheet_task")) or sheet_stage == "cross"
    experiment_fields = {
        "instance_method": method,
        "experiment_stage": sheet_stage,
        "task_version": os.getenv("UAV_TASK_VERSION", "V4") if cfg.get("sheet_task") else None,
        "near_approach_enabled": near_approach_enabled,
        "instance_pipeline_active": ego_only and method != "current",
        "sheet_task": cfg.get("sheet_task"),
    }
    standalone_pose = None
    reviewed_instances = set()
    instance_reviews = []
    search_headings = {}
    oriented_subgoals = set()
    reused_steps = 0
    tree_regions = {}
    hint_supported = {}
    takeoff_sector_candidates = {}
    coarse_crowns = {}
    initial_views = {}
    crown_aim_points = {}
    coarse_waypoints = {}
    elevated_view = ego_only and navigation_cfg.get("tree_observation_clearance_m") is not None
    coarse_sent = set()
    navigation_round = 0
    fine_started = set()
    fine_observation_ready = set()
    progress_range = float("inf")
    progress_time = 0.0
    fine_view_attempts = {}
    pending_camera_aim = {}
    recentered_subgoals = set()
    navigation_radius_hits = set()
    tracking_ids = {}
    aimed_subgoal = None
    tracking_wait_start = None
    review_radius = {}
    climbing_reviews = set()
    coarse_camera_aims = {}
    last_corridor_review = {}
    far_reviewed = set()
    far_relocalized = set()
    target_depth_limit = float(navigation_cfg.get("max_depth_m", memory.max_depth_m))
    far_range = float(navigation_cfg.get("far_review_range_m", 40))
    level_approach = navigation_cfg.get("level_overhead_approach", False)
    approach_goals = {}  # Only local waypoints change during obstacle avoidance.
    steps: list[dict[str, Any]] = []
    trajectory: list[list[float]] = []
    feedback = ""
    subgoal_index = 0
    blocked_streak = 0
    collision_count = 0
    route_completed = False
    termination = "max_steps"
    started = time.monotonic()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    model_cfg = cfg.get("vlm", {})
    vlm: OpenAICompatibleVLM | None = None
    route_usage: dict[str, Any] = {}
    subgoals = []
    interactive = episode is None
    failure = None
    frames_dir = Path(cfg.get("results_dir", PROJECT_ROOT / "runs")) / f"{scene_tag}_frames_{stamp}"
    progress_path = frames_dir / "progress.log"
    out_dir = Path(cfg.get("results_dir", PROJECT_ROOT / "runs"))
    output_name = (
        f"scene{scene_id}_task{episode.task_index}_{stamp}.json"
        if episode is not None
        else f"{scene_tag}_interactive_{stamp}.json"
    )
    output = out_dir / output_name
    last_progress = "Initializing navigation"

    stack_log = None

    def stop_stack_watch():
        nonlocal stack_log
        if stack_log is not None:
            faulthandler.cancel_dump_traceback_later()
            stack_log.close()
            stack_log = None

    def failure_details():
        if failure is None:
            return None
        message = str(failure)
        if isinstance(failure, KeyboardInterrupt) and not message:
            message = "User interrupted navigation with Ctrl+C"
        return {"type": type(failure).__name__, "message": message}

    def watch_after_model():
        nonlocal stack_log
        if not interactive or progress_path is None:
            return
        stop_stack_watch()
        try:
            stack_log = (frames_dir / "waiting_stack.log").open("a", encoding="utf-8")
            print(datetime.now().isoformat(), "Thread dump after a delay of at least 15 s following a model response", file=stack_log, flush=True)
            faulthandler.dump_traceback_later(15, repeat=True, file=stack_log)
        except (OSError, RuntimeError):
            stop_stack_watch()

    def checkpoint():
        _write_json(output, {
            "schema_version": 1,
            "project": "UAV-VLN-ClosedLoop",
            "record_status": (
                "interrupted" if isinstance(failure, KeyboardInterrupt)
                else "failed" if failure else "running"
            ),
            "termination": termination if termination != "max_steps" else "in_progress",
            "mode": "dataset" if episode is not None else "interactive",
            "task_id": (
                episode.task_id if episode is not None
                else f"interactive_{scene_tag}_{stamp}"
            ),
            "scene_id": None if getattr(backend, "physical_flight", False) else scene_id,
            "scene_name": sim_cfg.get("name"),
            **experiment_fields,
            "instance_reviews": instance_reviews,
            "simulator_connection": getattr(backend, "connection_info", {}),
            "local_planner": {
                "backend": planner_kind,
                "ego_bridge": ego_client.info if ego_client is not None else None,
            },
            "instruction": instruction,
            "last_progress": last_progress,
            "frames_dir": str(frames_dir),
            "progress_log_path": str(progress_path),
            "subgoals": [
                {
                    "label": goal.label,
                    "spatial_constraint": goal.spatial_constraint,
                    "completion_cue": goal.completion_cue,
                    "heading_deg": goal.heading_deg,
                    "heading_reference": goal.heading_reference,
                    "goal_type": goal.goal_type,
                    "requested_clearance_m": goal.clearance_m,
                    "requested_hover_s": goal.hover_duration_s,
                }
                for goal in subgoals
            ],
            "subgoals_confirmed": subgoal_index,
            "route_completed": route_completed,
            "collision_count": collision_count,
            "navigation_rounds": navigation_round,
            "steps_executed": len(steps),
            "current_position_ned": trajectory[-1] if trajectory else None,
            "trajectory_ned": trajectory,
            "steps": steps,
            "error": failure_details(),
            "vlm": {
                "model": vlm.model if vlm is not None else None,
                "calls": vlm.calls if vlm is not None else 0,
                "request_attempts": getattr(vlm, "attempts", 0),
                "request_events": getattr(vlm, "events", []),
                "max_requests": getattr(vlm, "max_requests", None),
                "prompt_tokens_reported": vlm.prompt_tokens if vlm is not None else 0,
                "completion_tokens_reported": vlm.completion_tokens if vlm is not None else 0,
                "route_decomposition_usage": route_usage,
            },
            "elapsed_s": round(time.monotonic() - started, 3),
            "config_path": config_path or cfg.get("_config_path"),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })

    def record_step(step):
        list.append(steps, step)
        checkpoint()

    def progress(message, announce=True):
        nonlocal progress_path, last_progress
        line = f"[{datetime.now().isoformat(sep=' ', timespec='milliseconds')}] {message}"
        last_progress = message
        if interactive and progress_path is not None:
            try:
                progress_path.parent.mkdir(parents=True, exist_ok=True)
                # Flush each event so stalled runs retain the last stage.
                with progress_path.open("a", encoding="utf-8") as log:
                    log.write(line + "\n")
            except OSError:
                print(f"Cannot write {progress_path}. Progress will appear in this window.", flush=True)
                progress_path = None
        checkpoint()
        if interactive and (announce or progress_path is None):
            print(line, flush=True)

    @contextmanager
    def stage(label, announce=True):
        tick = time.monotonic()
        progress(f"{label} - started", announce)
        try:
            yield
        except BaseException as exc:
            progress(f"{label} - {type(exc).__name__} ({time.monotonic() - tick:.1f} s)", announce)
            raise
        else:
            if label.startswith("Model API request"):
                watch_after_model()
            progress(f"{label} - completed ({time.monotonic() - tick:.1f} s)", announce)

    def observe_heading(heading):
        with stage(f"Turn to {heading % 360:.1f} degrees and capture RGB-D"):
            return backend.observe_heading(heading)

    if interactive:
        progress(f"Progress log: {progress_path}. Saving the flight record to {output}")

    try:
        if owns_ego:
            print("Connecting to EGO-Planner before takeoff...", flush=True)
            with stage("Connect to EGO-Planner"):
                ego_client.connect()
        # Open the scene and connect to AirSim.
        if session is None:
            backend.open()
        # Dataset runs start at an annotated pose. Free flight keeps the scene's spawn pose.
        if episode is not None:
            backend.reset(episode.start_pose)
        early_takeoff = (
            interactive and sim_cfg.get("takeoff_before_planning", False)
            and hasattr(backend, "prepare_navigation")
        )
        if early_takeoff and session is None:
            trajectory.append(list(backend.prepare_navigation()))
            print("Takeoff altitude reached. Hovering while preparing navigation.", flush=True)
        # Capture an image before initializing the model so an unavailable camera costs no requests.
        with stage("Capture initial RGB-D"):
            obs = backend.observe()
        initial_pose = obs.pose
        if not obs.rgb.any():
            raise RuntimeError("The RGB image is black. Stopping navigation before calling the model.")
        trajectory.append(list(obs.pose.position))
        remaining = instruction
        if early_takeoff:
            takeoff = re.fullmatch(
                r"(?:please\s+)?(?:first[,\s]+)?take\s*off(?:\s+(?:and\s+)?hover)?"
                r"\s*(?:[,.;!]\s*|(?=(?:and|then|next)\b)|$)(.*)",
                remaining.rstrip(".! "), re.I)
            if takeoff:
                remaining = re.sub(r"^(?:and\s+)?(?:(?:then|next)\b[,\s]*)?", "", takeoff[1], flags=re.I).strip()
                subgoals.append(Subgoal("Take off and hover", goal_type="takeoff"))
                subgoal_index += 1
                record_step({"subgoal_index": 0, "execution": {"status": "takeoff_confirmed",
                              "actual_position": list(obs.pose.position)}})
        if early_takeoff and ego_client is not None and session is None:
            while (command := split_motion(remaining)) is not None:
                direction, amount, rest = command
                obs, goal, execution = execute_motion(direction, amount, backend, ego_client, obs, cfg, trajectory)
                subgoals.append(goal)
                record_step({"subgoal_index": subgoal_index, "execution": execution})
                subgoal_index += 1
                remaining = rest
                if not remaining and session is None:
                    try:
                        while not remaining:
                            remaining = input("Hovering. Enter the next instruction or 'land': ").strip()
                    except (EOFError, KeyboardInterrupt):
                        remaining = "land"
                    if remaining.rstrip(".! ").casefold() in {"land", "end", "exit", "quit", "!quit"}:
                        remaining = ""
                        break
                    instruction += ". " + remaining
        if remaining and session and int(model_cfg.get("max_requests", 0)) <= 0:
            raise ModelBudgetExceeded("The session has used all available model requests")
        if remaining:
            vlm = OpenAICompatibleVLM(
                model=model_cfg.get("model"),
                timeout_s=float(model_cfg.get("timeout_s", 90)),
                max_requests=int(model_cfg.get("max_requests", max_steps + 1)),
            )
            vlm.request_progress = stage
            route_planner = RoutePlanner(
                vlm, max_subgoals=int(model_cfg.get("max_subgoals", 8)),
                cache_dir=(PROJECT_ROOT / "cache" / "route_plans") if navigation_cfg.get("cache_routes",False) else None,
            )
            # Decompose the route once and handle its subgoals in order.
            visual_goals, route_usage = route_planner.decompose(remaining, allow_motion=True) if early_takeoff and ego_client is not None else route_planner.decompose(remaining)
            # Keep the original ordinal wording for single-target trials.
            if experiment_fields["task_version"] in {"V4", "CityV1"}:
                for goal in visual_goals:
                    goal.spatial_constraint = remaining
            subgoals.extend(visual_goals)
        if any(goal.hover_duration_s is not None for goal in subgoals):
            if not event_driven or not hasattr(backend, "hold_at_goal"):
                raise ValueError("Timed hovering requires a direct simulator backend with pose feedback")
        if interactive:
            labels = ", ".join(goal.label for goal in subgoals)
            print(f"Route has {len(subgoals)} subgoal(s): {labels}", flush=True)

        # Backends without early takeoff take control here and refresh the airborne view.
        if not early_takeoff and hasattr(backend, "prepare_navigation"):
            backend.prepare_navigation()
            obs = backend.observe()
            trajectory.append(list(obs.pose.position))

        # Count local control frames separately. A coarse leg uses one navigation round.
        step_idx = -1
        while subgoal_index < len(subgoals) and (navigation_round < max_steps or subgoal_index in approach_goals):
            goal = subgoals[subgoal_index]
            if goal.goal_type == "near_object":
                phase_radius = goal.arrival_radius_m if goal.arrival_radius_m is not None else 10.0
            else:
                phase_radius = float(navigation_cfg.get("tree_fine_range_m", 20.0))
            step_idx += 1
            if aimed_subgoal is not None and aimed_subgoal != subgoal_index:
                backend.restore_camera()
                aimed_subgoal = None
            if step_idx:
                # Refresh observations after each motion.
                with stage(f"Capture RGB-D frame {step_idx}", announce=False):
                    obs = (backend.observe_depth() if subgoal_index in approach_goals and hasattr(backend, "observe_depth") else backend.observe())
            approach = approach_goals.get(subgoal_index)
            if approach is not None:
                bearing_only = approach.kind == "bearing_approach"
                reference = approach.position if bearing_only else tree_regions[subgoal_index]
                tree_range = distance(reference[:2], obs.pose.position[:2])
                reached_view = tree_range <= phase_radius
                direct_goal = approach.kind == "visible_top_estimate"
                if bearing_only:
                    reached_view = tree_range <= 1.0
                elif direct_goal:
                    goal_manager.active = approach
                    reached_view = goal_manager.reached(obs, subgoal_index)
                elif subgoal_index in review_radius:
                    reached_view = tree_range <= review_radius[subgoal_index]
                climbing_review = subgoal_index in climbing_reviews
                if climbing_review:
                    reached_view = distance(approach.position, obs.pose.position) <= 1.0
                fine_leg = approach.kind == "fine_memory_approach"
                if fine_leg:
                    now = time.monotonic()
                    if tree_range < progress_range - 0.25:
                        progress_range, progress_time = tree_range, now
                    inside_circle = tree_range <= 5.0
                    repeated_blocks = blocked_streak >= int(run_cfg.get("max_blocked_replans", 5))
                    stalled_nearby = tree_range <= 6.0 and (now - progress_time >= 4.0 or repeated_blocks)
                    reached_view = inside_circle or stalled_nearby
                if reached_view:
                    review_at = review_radius.pop(subgoal_index, 0.)
                    climbing_reviews.discard(subgoal_index)
                    if review_at == far_range and not climbing_review:
                        far_reviewed.add(subgoal_index)
                    if not bearing_only and tree_range <= phase_radius:
                        navigation_radius_hits.add(subgoal_index)
                    if subgoal_index in tracking_ids:
                        backend.stop_tracking()
                        tracking_ids.pop(subgoal_index)
                    if elevated_view and not (direct_goal or bearing_only) and hasattr(backend, "observe_heading"):
                        tree = tree_regions[subgoal_index]
                        yaw = math.degrees(math.atan2(tree[1]-obs.pose.position[1], tree[0]-obs.pose.position[0]))
                        obs = observe_heading(yaw)
                    tracking_wait_start = None
                    del approach_goals[subgoal_index]
                    if not bearing_only and review_at != far_range and (not climbing_review or tree_range <= phase_radius):
                        fine_started.add(subgoal_index)
                    if fine_leg:
                        fine_observation_ready.add(subgoal_index)
                        fine_view_attempts[subgoal_index] = 0
                        why = "Entered the 5 m observation radius" if inside_circle else "Approach blocked or no significant progress for 4 s"
                        feedback = f"{why}. Hovering at a horizontal distance of {tree_range:.1f} m. Locate the treetop again."
                        blocked_streak = 0
                        if interactive:
                            print(feedback, flush=True)
                    if not direct_goal:
                        goal_manager.invalidate("entered_review_range")
                    approach = None
                elif time.monotonic() - approach.acquired_at >= float(navigation_cfg.get("tree_coarse_timeout_s", 100)):
                    termination = "fine_approach_timeout" if fine_leg else "coarse_approach_timeout"
                    break
            if approach is None:
                if not obs.rgb_fresh:
                    obs = backend.observe()
                if navigation_round >= max_steps and not goal_manager.reached(obs, subgoal_index):
                    break
                if navigation_round < max_steps:
                    navigation_round += 1
            if not obs.rgb.any():
                raise RuntimeError("The current RGB image is black. Stopping execution and model calls.")
            # Incorporate new depth points and the current pose into online memory.
            memory.update(obs)
            if subgoal_index >= len(subgoals):
                route_completed = True
                termination = "all_subgoals_confirmed"
                break
            current_subgoal = subgoals[subgoal_index]
            if current_subgoal.goal_type == "clarify":
                feedback = current_subgoal.label
                print(f"Clarification needed: {feedback}", flush=True)
                termination = "needs_clarification"
                break
            if current_subgoal.goal_type == "motion":
                if current_subgoal.label.casefold() in {"hover", "take off"}:
                    backend.stop_tracking()
                    backend.client.hoverAsync(vehicle_name=backend.vehicle_name).get()
                    execution = {"status": "hover_confirmed", "actual_position": list(obs.pose.position)}
                else:
                    direction, amount, _ = split_motion(current_subgoal.label)
                    obs, _, execution = execute_motion(direction, amount, backend, ego_client, obs, cfg, trajectory)
                record_step({"subgoal_index": subgoal_index, "execution": execution})
                subgoal_index += 1
                goal_manager.invalidate("subgoal_changed")
                continue
            # Save the frame seen by the model for later inspection of selection and arrival decisions.
            from PIL import Image
            frame_path = frames_dir / f"step_{step_idx:03d}.png"
            frame_path.parent.mkdir(parents=True, exist_ok=True)
            if obs.rgb_fresh:
                Image.fromarray(obs.rgb).save(frame_path)
            if obs.rgb_fresh:
                progress(f"Saved RGB image {frame_path.name}", announce=False)
            # Provide the image, subgoal, history and feedback to the visual waypoint selector.
            cached_goal = goal_manager.reuse(obs, subgoal_index, step_idx) if event_driven else None
            if approach is not None:
                cached_goal = approach
                goal_manager.active = approach
            # Use the success radius assigned to the localized top anchor.
            if (event_driven and current_subgoal.goal_type == "above_object"
                    and goal_manager.active is not None and goal_manager.active.kind == "visible_top_estimate"
                    and goal_manager.reached(obs, subgoal_index)):
                target_position = list(goal_manager.active.position)
                goal_error = distance(obs.pose.position, target_position)
                success_radius = float(
                    goal_manager.active.success_radius_m
                    or navigation_cfg.get("above_object_success_radius_m", navigation_cfg.get("goal_tolerance_m", .75))
                )
                arrival_usage = {"model_requested": False, "purpose": "geometric_success_radius"}
                arrival_review = {}
                if navigation_cfg.get("visual_arrival_review", False):
                    anchor = goal_manager.active.anchor_position
                    if hasattr(backend, "observe_crown"):
                        obs = backend.observe_crown(obs, anchor)
                        aimed_subgoal = subgoal_index
                        memory.update(obs)
                        Image.fromarray(obs.rgb).save(frame_path)
                    if not goal_manager.reached(obs, subgoal_index):
                        continue
                    goal_error = distance(obs.pose.position, target_position)
                    bev_path = frame_path.with_name(frame_path.stem + "_bev.png")
                    map_rgb = save_bev(bev_path, memory, obs, tree_regions.get(subgoal_index),
                                       coarse_waypoints.get(subgoal_index), start=trajectory[0])
                    horizontal = distance(obs.pose.position[:2], target_position[:2])
                    above = anchor[2]-obs.pose.position[2]
                    prompt = (f"Review the navigation task '{current_subgoal.label}'. The first image shows the current onboard view. "
                              "The second is an online overhead map. White box = start, blue line = path, yellow dot = target tree, green dot = coarse waypoint, red circle = vehicle. "
                              f"Horizontal distance to the refined goal is {horizontal:.2f} m. The 3D error is {goal_error:.2f} m. "
                              f"The allowed radius is {success_radius:.2f} m. The vehicle is {above:.2f} m above the estimated treetop. "
                              'Identify the target from the images and use geometry to assess arrival at the hover point. Return JSON with a boolean "arrived" and a string "reason".')
                    review, arrival_usage = vlm.ask_json(prompt, [obs.rgb, map_rgb], purpose="arrival_review")
                    arrival_usage["model_requested"] = True
                    arrival_review = {"bev_path": str(bev_path), "horizontal_error_m": horizontal,
                                      "above_top_m": above, "visual_review": review}
                    if review.get("arrived") is not True:
                        feedback = "Arrival unconfirmed. Locate the same target again. Reason: " + str(review.get("reason", "Unconfirmed"))
                        record_step({"navigation_round": navigation_round, "step": step_idx,
                                      "rgb_path": str(frame_path) if obs.rgb_fresh else None, **arrival_review, "vlm_usage": arrival_usage,
                                      "execution": {"status": "arrival_unconfirmed"}})
                        goal_manager.invalidate("arrival_unconfirmed")
                        continue
                hover_ok, hover_info = True, {}
                if current_subgoal.hover_duration_s is not None:
                    if interactive:
                        print(f"Starting a {current_subgoal.hover_duration_s:g} s hover", flush=True)
                    hover_ok, hover_info = backend.hold_at_goal(
                        target_position, success_radius, current_subgoal.hover_duration_s,
                        top_z=goal_manager.active.anchor_position[2],
                    )
                    collision_count += int(hover_info["collision"])
                if hover_ok:
                    memory.add_confirmed_landmark(
                        current_subgoal.label, obs.pose.position, subgoal_index
                    )
                record_step({
                    "navigation_round": navigation_round,
                    "step": step_idx,
                    "rgb_path": str(frame_path) if obs.rgb_fresh else None,
                    "pose_before": obs.pose.as_dict(),
                    "subgoal_index": subgoal_index,
                    "subgoal": current_subgoal.label,
                    "decision": {
                        "subgoal_reached": hover_ok,
                        "confidence": None,
                        "reason": (
                            "Completed the requested hover" if hover_ok else "The hover did not meet the requested conditions"
                        ) if hover_info else ("Geometric and visual arrival checks passed" if arrival_review else "Entered the geometric success radius"),
                    },
                    "vlm_usage": arrival_usage,
                    **arrival_review,
                    "target_state": goal_manager.summary(),
                    "execution": {
                        "status": "within_success_radius",
                        "position": list(obs.pose.position),
                        "target_position": target_position,
                        "distance_to_goal_m": goal_error,
                        "success_radius_m": success_radius,
                        **hover_info,
                    },
                })
                if not hover_ok:
                    termination = "hover_interrupted"
                    break
                subgoal_index += 1
                goal_manager.invalidate("subgoal_changed")
                feedback = f"Entered the {success_radius:.1f} m target radius."
                if interactive:
                    print(f"Entered the {success_radius:.1f} m target radius.", flush=True)
                if subgoal_index >= len(subgoals):
                    route_completed = True
                    termination = "success_within_goal_radius"
                    break
                continue
            summary = memory.summary(obs.pose.position)
            if subgoal_index in tree_regions:
                summary["candidate_tree_ned"] = tree_regions[subgoal_index]
                target_range = distance(tree_regions[subgoal_index][:2], obs.pose.position[:2])
                fine_range = phase_radius
                summary["target_range_m"] = target_range
                summary["approach_phase"] = "coarse approach" if target_range > fine_range else "fine localization"
                if subgoal_index in far_reviewed and subgoal_index not in far_relocalized:
                    summary["approach_phase"] = "40 m relocalization"
                    summary["observation_task"] = (
                        "The drone is at the long-range review point. candidate_tree_ned is a temporary estimate from a previous view. "
                        "Use current RGB-D to locate the same target again and update its coordinates. Do not treat the old position as ground truth. "
                        "Directions such as front-left specify only the initial search bearing."
                    )
                else:
                    summary["observation_task"] = (
                        "Use candidate_tree_ned as an approximate location from the previous view. Preserve target identity. "
                        "Update its position using current RGB-D when visible. Front-left specifies only the initial search bearing. "
                        f"Use coarse approach beyond {fine_range:g} m, then fine localization. Report a top anchor only if you can see the top."
                    )
            if event_driven:
                summary["locked_target"] = goal_manager.summary()
                summary["geometric_goal_reached"] = goal_manager.reached(obs,subgoal_index)
            fresh_obs = None
            if cached_goal is not None:
                reused_steps += 1
                decision = WaypointDecision(.5,.5,0,False,False,cached_goal.label,1,
                                            "Tracking the locked world target without a model call")
                usage = {"model_requested":False,"purpose":"geometric_execution"}
            else:
                if subgoal_index in coarse_camera_aims:
                    with stage("Hover, adjust the camera and verify the approach direction"):
                        obs = backend.observe_crown(obs, coarse_camera_aims.pop(subgoal_index))
                    aimed_subgoal = subgoal_index
                    memory.update(obs)
                    Image.fromarray(obs.rgb).save(frame_path)
                aim_point = coarse_crowns.get(subgoal_index, crown_aim_points.get(subgoal_index))
                if (elevated_view and current_subgoal.goal_type == "above_object"
                        and subgoal_index in fine_started and hasattr(backend, "observe_crown")):
                    # Adjust camera pitch while hovering and review the same target without lateral flight.
                    aim = list(aim_point or tree_regions[subgoal_index])
                    attempt = fine_view_attempts.get(subgoal_index, 0)
                    if subgoal_index in pending_camera_aim:
                        # Aim the camera at the previous 3D crown estimate while holding the vehicle in place.
                        aim = pending_camera_aim.pop(subgoal_index)
                        recentered_subgoals.add(subgoal_index)
                    else:
                        aim[2] += (0., -2., 2.)[attempt % 3]
                    fine_view_attempts[subgoal_index] = attempt + 1
                    with stage("Aim the camera and capture RGB-D for fine localization"):
                        obs = backend.observe_crown(obs, aim)
                    memory.update(obs)
                    Image.fromarray(obs.rgb).save(frame_path)
                    aimed_subgoal = subgoal_index
                scan_enabled = bool(navigation_cfg.get("directional_search", False)) and event_driven and interactive and hasattr(backend, "observe_heading")
                views = None
                if scan_enabled:
                    heading = backend.heading(obs.pose)
                    reference = search_headings.setdefault(subgoal_index, heading)
                    direction = current_subgoal.search_direction
                    offsets = {"front": 0, "right": 90, "back": 180, "left": -90}
                    angle = current_subgoal.heading_deg
                    directed = angle is not None or direction != "unspecified"
                    if directed and subgoal_index not in oriented_subgoals:
                        bearing = angle if angle is not None else offsets[direction]
                        desired = bearing if current_subgoal.heading_reference == "north" else reference + bearing
                        print(f"Search bearing {bearing:+.1f} degrees, reference {current_subgoal.heading_reference}, target heading {desired % 360:.1f} degrees", flush=True)
                        if abs((desired - heading + 180) % 360 - 180) > 2:
                            obs = observe_heading(desired)
                            memory.update(obs)
                        oriented_subgoals.add(subgoal_index)
                    if directed:
                        summary["direction_context"] = "The vehicle has turned to the requested bearing. Directions refer to the takeoff heading. Do not apply them again in the new image to pick another object."
                    Image.fromarray(obs.rgb).save(frame_path)
                    views = {"current": obs}

                fine_bev = None
                if subgoal_index in fine_started:
                    summary["approach_phase"] = "fine localization"
                    summary["initial_target_view_pose_ned"] = initial_views.get(subgoal_index)
                    summary["current_view_pose_ned"] = obs.pose.as_dict()
                    fine_bev = save_bev(frame_path.with_stem(frame_path.stem + "_fine_input_bev"),
                                        memory, obs, tree_regions[subgoal_index],
                                        coarse_waypoints.get(subgoal_index), start=trajectory[0])

                compare_instances = (current_subgoal.goal_type == "near_object" and method in {"B", "C", "D", "D+"}
                                     and (subgoal_index not in tree_regions or
                                          (review_instances and subgoal_index not in reviewed_instances)))
                if compare_instances:
                    summary["compare_instances"] = True
                    if subgoal_index in tree_regions:
                        summary["observation_task"] = (
                            "List all currently visible candidates of the same class. You may correct the initial selection. Use the takeoff heading as the bearing reference."
                        )

                def decide_view(views):
                    return route_planner.decide(
                        instruction=instruction, subgoal=current_subgoal, subgoal_index=subgoal_index,
                        subgoal_count=len(subgoals), memory_summary=summary, feedback=feedback,
                        observation=obs, current_pose=list(obs.pose.position),
                        max_lookahead_m=float(navigation_cfg.get("semantic_horizon_m",6)) if event_driven else float(cfg.get("safety", {}).get("max_step_m",4)),
                        **({"history_bev": fine_bev} if fine_bev is not None else {}),
                        **({"search_views": views} if views else {}),
                    )

                with stage("Get and validate a visual decision", announce=False):
                    decision, usage = decide_view(views)
                blind_zone = (method == "D+" and current_subgoal.goal_type == "near_object"
                              and subgoal_index in tree_regions and in_near_blind_zone(
                                  obs, tree_regions[subgoal_index], phase_radius, memory.horizontal_fov_deg))
                blind_lock = blind_zone and hint_supported.get(subgoal_index, False)
                if scan_enabled and usage["matched_view"] == "none" and subgoal_index not in fine_started and not blind_lock:
                    if directed:
                        print("No matching target in the requested direction. Search ended.", flush=True)
                        termination = "target_not_visible_in_requested_direction"
                        break
                    if vlm.attempts >= vlm.max_requests:
                        raise ModelBudgetExceeded("Insufficient requests left for a panoramic search")
                    print("No matching target ahead. Looking right, behind and left while hovering.", flush=True)
                    front = backend.heading(obs.pose)
                    views = {}
                    for name in ("right", "back", "left"):
                        view = observe_heading(front + offsets[name])
                        memory.update(view)
                        views[name] = view
                        Image.fromarray(view.rgb).save(frame_path.with_stem(frame_path.stem + "_" + name))
                    decision, usage = decide_view(views)
                    selected = usage["matched_view"]
                    if selected == "none":
                        observe_heading(front)
                        print("No matching target in the panoramic search. Ending this task.", flush=True)
                        termination = "target_not_visible_after_scan"
                        break
                    # Project the selected RGB-D frame, then recheck current depth after turning back.
                    obs = views[selected]
                    fresh_obs = observe_heading(front + offsets[selected])
                    memory.update(fresh_obs)
                    Image.fromarray(obs.rgb).save(frame_path)  # The panorama search chose a different image.
                usage["model_requested"] = True
            progress("Waypoint proposed. Starting geometric localization.", announce=False)
            if interactive:
                print(
                    f"Navigation round {navigation_round}/{max_steps}. Goal: {current_subgoal.label}. "
                    f"{'Controller' if cached_goal is not None else 'Model'} (confidence score {decision.confidence:.2f}): {decision.reason}",
                    flush=True,
                )

            step_row: dict[str, Any] = {
                "navigation_round": navigation_round,
                "near_approach_enabled": near_approach_enabled,
                "step": step_idx,
                "rgb_path": str(frame_path) if obs.rgb_fresh else None,
                "pose_before": obs.pose.as_dict(),
                "subgoal_index": subgoal_index,
                "subgoal": current_subgoal.label,
                "decision": {
                    "u_norm": decision.u_norm,
                    "v_norm": decision.v_norm,
                    "lookahead_m": decision.lookahead_m,
                    "subgoal_reached": decision.subgoal_reached,
                    "finished": decision.finished,
                    "landmark_label": decision.landmark_label,
                    "confidence": decision.confidence,
                    "reason": decision.reason,
                    "grounding": decision.grounding,
                },
                "vlm_usage": usage,
            }
            if (current_subgoal.goal_type == "above_object" and decision.grounding):
                try:
                    diagnostic = _save_crown_diagnostic(
                        obs, decision.grounding, frame_path,
                        float(navigation_cfg.get("max_depth_m", memory.max_depth_m)),
                    )
                    if diagnostic is not None:
                        step_row["decision"]["crown_diagnostic"] = diagnostic
                except Exception as diagnostic_error:
                    # Diagnostic failures are logged without changing flight decisions.
                    step_row["decision"]["crown_diagnostic_error"] = (
                        f"{type(diagnostic_error).__name__}: {diagnostic_error}"
                    )

            # Confidence ranks candidates. Ordinary visual goals advance on explicit confirmation.
            # An above_object goal also requires geometric confirmation in 3D.
            nearby = ego_only and current_subgoal.goal_type == "near_object"
            local_foreground = method == "D+" and subgoal_index in tree_regions
            near_candidate = (coarse_tree(obs, decision, memory.horizontal_fov_deg, target_depth_limit, nearby=True,
                                          foreground_refine=near_approach_enabled, local_foreground=local_foreground)
                              if nearby and cached_goal is None else None)
            if nearby:
                step_row["arrival_radius_m"] = phase_radius
            if nearby and method != "current" and cached_goal is None:
                previous = tree_regions.get(subgoal_index)
                audit = {
                    "method": method, "previous_ned": previous,
                    "camera_ned_m": list(obs.camera_position),
                    "camera_xyzw": list(obs.camera_orientation),
                    "horizontal_fov_deg": memory.horizontal_fov_deg,
                    "depth_size_wh": list(obs.depth_m.shape[::-1]),
                    "rgb_size_wh": list(obs.rgb.shape[1::-1]),
                    "timestamp": obs.timestamp,
                    "depth_method": "foreground_v4" if near_approach_enabled else "center_median",
                }
                step_row["instance_selection"] = audit
                if local_foreground:
                    audit["depth_method"] = "foreground_v4_loose_5x5"
                    audit["previous_hint_supported"] = hint_supported.get(subgoal_index, False)
                    audit["near_blind_zone"] = blind_zone
                depth_file = frame_path.with_suffix(".depth.npy")
                np.save(depth_file, obs.depth_m)
                audit["depth_path"] = str(depth_file)
                held = None
                tolerance = float(navigation_cfg.get("tree_identity_tolerance_m", 5.0))
                if compare_instances:
                    ranked = rank_candidates(usage.get("candidates", []), obs, trajectory[0],
                                             AirSimDirectBackend.heading(initial_pose), current_subgoal,
                                             memory.horizontal_fov_deg, target_depth_limit,
                                             sector_deg=navigation_cfg.get("sector_deg", 15.0),
                                             sector_margin_deg=navigation_cfg.get("sector_margin_deg", 8.0),
                                             foreground_refine=near_approach_enabled,
                                             local_foreground=local_foreground,
                                             prior_sector_candidates=(takeoff_sector_candidates.get(subgoal_index)
                                                                      if previous is not None else None),
                                             identity_tolerance_m=tolerance,
                                             raw_instruction=instruction)
                    if previous is None and ranked:
                        takeoff_sector_candidates.setdefault(
                            subgoal_index, [c for c in ranked if c.get("in_bearing_sector")])
                    if previous is not None:
                        review = {"step": step_idx, "subgoal_index": subgoal_index,
                                  "previous_ned": previous, "candidate_count": len(ranked),
                                  "identity_tolerance_m": tolerance}
                        instance_reviews.append(review)
                        audit["review"] = True
                    if blind_lock:
                        held = blind_lock_review(ranked, previous, obs.pose.position, phase_radius, tolerance)
                    if not ranked and not held:
                        audit["ranked"] = ranked
                        termination = "no_measurable_candidate"
                        record_step(step_row)
                        break
                    if previous is not None:
                        if method in {"D", "D+"}:
                            if held:
                                gate_info = held
                            else:
                                ranked, gate_info = verify_with_instruction_gate(
                                    ranked, previous, tolerance,
                                    wording=f"{instruction} {current_subgoal.spatial_constraint} {current_subgoal.label}",
                                    bearing_margin_deg=navigation_cfg.get("bearing_margin_deg", 6.0),
                                    distance_margin_deg_or_m=navigation_cfg.get("distance_margin_m", 2.5))
                            review.update(gate_info)
                            audit["gate_info"] = gate_info
                            basis = gate_info["review_decision"]
                        else:
                            ranked = prioritize_memory(ranked, previous, tolerance)
                            review["selected_ned"] = ranked[0]["ned"]
                            review["memory_matched"] = ranked[0]["memory_offset_m"] <= tolerance
                            basis = "Matched the stored position" if review["memory_matched"] else "No memory match. Ranked by instruction."
                        review["shift_xy_m"] = 0.0 if held else ranked[0]["memory_offset_m"]
                        print(f"Method {method} review: {basis}. Position change: {review['shift_xy_m']:.2f} m", flush=True)
                        reviewed_instances.add(subgoal_index)
                        fine_started.discard(subgoal_index)
                    audit["ranked"] = ranked
                    near_candidate = np.asarray(previous if held else ranked[0]["ned"])
                elif previous is not None and (near_candidate is None or
                        distance(previous[:2], near_candidate[:2]) > tolerance):
                    if blind_lock:
                        candidates = [] if near_candidate is None else [{"ned": near_candidate.tolist()}]
                        held = blind_lock_review(candidates, previous, obs.pose.position, phase_radius, tolerance)
                    if not held:
                        audit["rejected_ned"] = None if near_candidate is None else near_candidate.tolist()
                        termination = "locked_instance_unconfirmed"
                        record_step(step_row)
                        break
                    audit["gate_info"] = held
                    near_candidate = np.asarray(previous)
                if held:
                    # The previous point is out of view. Check arrival against the current pose without adding distant detections as evidence.
                    audit["retained_ned"] = previous
                    audit["rejected_ned"] = held["top_before_gate_ned"]
                elif near_candidate is not None:
                    tree_regions[subgoal_index] = near_candidate.tolist()
                    audit["selected_ned"] = near_candidate.tolist()
                    # Recover the exact depth sample, including the foreground fallback.
                    pixel = world_to_pixel(near_candidate, obs, memory.horizontal_fov_deg)
                    if pixel is not None:
                        height, width = obs.depth_m.shape
                        audit["sample_uv"] = [pixel[0] / (width - 1), pixel[1] / (height - 1)]
                        audit["sample_depth_planar_m"] = float(pixel[2])
                        if method == "D+":
                            chosen = ranked[0] if compare_instances else (decision.grounding or {})
                            hint_supported[subgoal_index] = hint_supports_depth(
                                obs, chosen.get("body_uv"), pixel[2], target_depth_limit)
                            audit["hint_supported"] = hint_supported[subgoal_index]
                    initial_views.setdefault(subgoal_index, obs.pose.as_dict())
            nearby_reached = False
            flight_position = obs.pose.position
            if near_candidate is not None:
                # Project with the capture pose and test arrival with the pose at model response time.
                if hasattr(backend, "_pose_state"):
                    flight_position = backend._pose_state().position
                    step_row["arrival_check_ned"] = list(flight_position)
                previous = tree_regions.get(subgoal_index, near_candidate)
                nearby_reached = (distance(previous[:2], near_candidate[:2])
                                  <= float(navigation_cfg.get("tree_identity_tolerance_m", 5.))
                                  and distance(near_candidate[:2], flight_position[:2])
                                  <= phase_radius)
            if nearby_reached and review_instances and subgoal_index not in reviewed_instances:
                # Recheck with fresh RGB-D if the first frame is already within the goal radius.
                step_row["execution"] = {"status": "awaiting_instance_review"}
                record_step(step_row)
                goal_manager.invalidate("awaiting_instance_review")
                continue
            geometric_ok = not (event_driven and current_subgoal.goal_type == "above_object") and not nearby
            if nearby_reached or (decision.subgoal_reached and geometric_ok):
                memory.add_confirmed_landmark(
                    decision.landmark_label or current_subgoal.label,
                    flight_position,
                    subgoal_index,
                )
                step_row["execution"] = {
                    "status": "subgoal_confirmed",
                    "position": list(flight_position),
                }
                subgoal_index += 1
                goal_manager.invalidate("subgoal_changed")
                blocked_streak = 0
                feedback = f"Subgoal confirmed at the current observation point. Next subgoal index: {subgoal_index}."
                record_step(step_row)
                if interactive:
                    print(f"Confirmed subgoal: {current_subgoal.label}", flush=True)
                if subgoal_index >= len(subgoals):
                    route_completed = True
                    termination = "all_subgoals_confirmed"
                    break
                continue
            # Constrain the proposed waypoint using local depth.
            coarse_single_flight = False
            stream_tracking = False
            if event_driven:
                tree_task = current_subgoal.goal_type == "above_object" or nearby
                target_words = f"{instruction} {current_subgoal.label}"
                tree_top_task = (
                    current_subgoal.goal_type == "above_object"
                    and re.search(r"\b(?:trees?|treetops?|pine|conifer|canop(?:y|ies)|crowns?)\b", target_words, re.I) is not None
                )
                tree_phase = None
                tree_range = None
                locked = cached_goal
                # If memory now contains a distant tree estimate, replace a short bearing step
                # with a fixed world waypoint for the appropriate approach range.
                if (locked is not None and locked.kind == "bearing_approach"
                        and current_subgoal.goal_type == "above_object"
                        and subgoal_index in tree_regions):
                    remembered_range = distance(
                        tree_regions[subgoal_index][:2], obs.pose.position[:2]
                    )
                    remembered_fine_range = phase_radius
                    if remembered_range > remembered_fine_range and subgoal_index not in fine_started:
                        goal_manager.invalidate("replace_short_bearing_with_coarse_tree_goal")
                        locked = None
                if locked is None:
                    candidate = (coarse_tree(obs, decision, memory.horizontal_fov_deg, target_depth_limit,
                                             foreground_refine=near_approach_enabled)
                                 if tree_task and not nearby else near_candidate)
                    region = tree_regions.get(subgoal_index)
                    identity_tolerance = float(navigation_cfg.get("tree_identity_tolerance_m", 5.0))
                    if tree_task:
                        far_relocalizing = (
                            subgoal_index in far_reviewed
                            and subgoal_index not in far_relocalized
                        )
                        # Use the initial estimate only until fresh RGB-D is available at the 40 m review point.
                        if region is None and candidate is not None:
                            region = candidate.tolist()
                            tree_regions[subgoal_index] = region
                            initial_views[subgoal_index] = obs.pose.as_dict()
                            if interactive:
                                print(f"Locked the RGB-D target in world coordinates (north, east, down): {region}", flush=True)
                        if far_relocalizing:
                            coarse_crowns.pop(subgoal_index, None)
                            crown_aim_points.pop(subgoal_index, None)
                            if candidate is not None:
                                region = candidate.tolist()
                                tree_regions[subgoal_index] = region
                                far_relocalized.add(subgoal_index)
                                goal_manager.identity_anchors.pop(subgoal_index, None)
                                step_row["far_relocalized_tree_ned"] = region
                                candidate_matches = True
                                progress(f"Updated the coarse target with current RGB-D during the 40 m review: {region}")
                            else:
                                candidate_matches = False
                        else:
                            candidate_matches = bool(
                                candidate is not None and region is not None
                                and distance(candidate[:2], region[:2]) <= identity_tolerance
                            )
                            if candidate_matches and subgoal_index in far_reviewed:
                                region = candidate.tolist()
                                tree_regions[subgoal_index] = region
                        identity_reference = region
                        current_crown = None
                        if elevated_view and not nearby and candidate_matches:
                            try:
                                crown = crown_point(obs, decision.grounding or {}, memory.horizontal_fov_deg,
                                                    target_depth_limit, coarse=True)
                            except (ValueError, KeyError, TypeError):
                                crown = None
                            if crown is not None and distance(crown[:2], region[:2]) <= identity_tolerance:
                                current_crown = crown.tolist()
                                if subgoal_index not in coarse_crowns or subgoal_index in fine_started:
                                    coarse_crowns[subgoal_index] = current_crown
                                    if interactive:
                                        print(f"Estimated treetop height relative to the vehicle: {obs.pose.position[2]-crown[2]:.1f} m", flush=True)
                        fixed_candidate = region if region is not None else candidate
                        if fixed_candidate is not None:
                            tree_range = distance(fixed_candidate[:2], flight_position[:2])
                            fine_range = phase_radius
                            coarse_phase = tree_range > fine_range and (nearby or subgoal_index not in fine_started)
                            tree_phase = "coarse approach (EGO temporary waypoint)" if coarse_phase else "fine localization"
                            if not coarse_phase and tree_range <= fine_range:
                                navigation_radius_hits.add(subgoal_index)
                            if not nearby and not coarse_phase:
                                locked = goal_manager.acquire(
                                    obs, decision, current_subgoal, subgoal_index, step_idx, reference_xy=identity_reference
                                )
                                verdict = "Top waypoint accepted" if locked else goal_manager.last_reason
                                step_row["top_localization"] = verdict
                                progress(verdict)
                            if locked is not None and locked.kind == "visible_top_estimate":
                                wording = instruction if len(subgoals) == 1 else current_subgoal.label
                                if re.search(r"\b(?:(?:directly|right|straight)\s+(?:above|over)|overhead|tree\s*top|roof(?:top)?|top)\b", wording, re.I) or current_subgoal.hover_duration_s is not None:
                                    locked.success_radius_m = min(locked.success_radius_m, float(navigation_cfg.get("overhead_stop_tolerance_m", 1.0)))
                            if ego_only and locked is not None and locked.kind == "visible_top_estimate":
                                approach_goals[subgoal_index] = locked
                                tree_phase = "Top localized. Track the final goal directly."
                            # If depth is uncertain during the coarse leg, use the stored coarse waypoint.
                            # A five-meter bearing step would bypass the 10 m and 40 m stages.
                            if (locked is None and elevated_view and level_approach and not nearby
                                    and not coarse_phase):
                                view = candidate_approach(obs, decision.grounding or {}, memory.horizontal_fov_deg,
                                                          local_planner, float(cfg.get("safety", {}).get("max_step_m", 5)))
                                if view is not None:
                                    locked = LockedGoal(tuple(view), subgoal_index, "bearing_approach",
                                                        current_subgoal.label, step_idx, time.monotonic(), obs.pose.position)
                                    approach_goals[subgoal_index] = locked
                                    goal_manager.active = locked
                                    step_row["candidate_approach_ned"] = list(view)
                                    tree_phase = "Approach the best candidate briefly, then review"
                                    progress(f"{tree_phase}. Altitude change: {obs.pose.position[2]-view[2]:+.1f} m")
                            if locked is None:
                                standoff = float(navigation_cfg.get(
                                    "tree_coarse_standoff_m" if coarse_phase else "tree_fine_standoff_m",
                                    20.0 if coarse_phase else 10.0,
                                ))
                                coarse_over_limit = False
                                crown = coarse_crowns.get(subgoal_index)
                                # Memory supplies the approach bearing. Confirm the treetop using nearby RGB-D.
                                here = obs.pose.position
                                memory_target = current_crown if current_crown is not None else crown
                                if memory_target is None:
                                    memory_target = fixed_candidate
                                if tree_range > 5.0:
                                    memory_target = fixed_candidate
                                delta_n = memory_target[0] - here[0]
                                delta_e = memory_target[1] - here[1]
                                remaining = math.hypot(delta_n, delta_e)
                                memory_step = False
                                if coarse_phase and ego_client is not None:
                                    # Give EGO one 3D waypoint for the observation radius and track it continuously.
                                    start = flight_position
                                    radius = (far_range if tree_range > far_range and subgoal_index not in far_reviewed
                                              else fine_range)
                                    # Surface points are closer than the object center. The 1 m stopping margin leaves the requested acceptance radius unchanged.
                                    final_approach = nearby and radius == fine_range
                                    stop_radius = (radius - min(1., radius/2)
                                                   if final_approach and near_approach_enabled else radius)
                                    review_radius[subgoal_index] = stop_radius
                                    standoff = max(0., stop_radius - 1.)
                                    horizontal_range = max(tree_range, 1e-6)
                                    fraction = max(0.0, (tree_range - standoff) / horizontal_range)
                                    target_z = start[2]
                                    if elevated_view:
                                        if crown is not None:
                                            crown_aim_points[subgoal_index] = tuple(crown)
                                        if tree_top_task and radius == fine_range:
                                            clearance = current_subgoal.clearance_m
                                            if clearance is None:
                                                clearance = float(navigation_cfg["tree_observation_clearance_m"])
                                            if current_crown is not None:
                                                target_z = min(start[2], current_crown[2] - clearance)
                                            else:
                                                target_z = start[2] - float(navigation_cfg["tree_observation_clearance_m"])
                                    view = tuple(start[i] + fraction * (fixed_candidate[i] - start[i])
                                                 for i in (0, 1)) + (target_z,)
                                    if final_approach and near_approach_enabled:
                                        view, detail = approach_in_circle(
                                            obs, start, fixed_candidate, standoff, memory.horizontal_fov_deg,
                                            cfg.get("safety", {}))
                                        step_row["near_approach"] = dict(
                                            detail, stop_radius_m=stop_radius, requested_radius_m=radius)
                                    tree_phase = f"Localization pending. Approach to {radius:g} m"
                                    if (not (ego_client is not None
                                             and planner_cfg.get("continuous_coarse_tracking", False))
                                            and elevated_view and level_approach
                                            and not nearby and current_subgoal.clearance_m is None):
                                        # Without EGO, check short segments against a single depth frame.
                                        # EGO tracks the fixed 40 m or 10 m endpoint continuously.
                                        # Splitting each stage into short segments would interrupt this tracking.
                                        corridor = local_planner.plan_to_world(obs, obs.pose, view, max_step_m=math.inf,
                                                                              near_camera_prefix_m=0.6)
                                        step_row["level_corridor"] = corridor.reason
                                        if not corridor.accepted:
                                            delta = np.asarray(view[:2]) - start[:2]
                                            span = np.linalg.norm(delta)
                                            stride = min(span, float(cfg.get("safety", {}).get("max_step_m", 5)))
                                            view = None
                                            for length in dict.fromkeys((stride, min(2., stride))):
                                                if length <= 0:
                                                    continue
                                                xy = np.asarray(start[:2]) + delta * length / span
                                                for slope in (-.5, -.25, 0., .25, .5, .75):
                                                    end = (*xy, start[2] - length * slope)
                                                    segment = local_planner.plan_to_world(
                                                        obs, obs.pose, end, max_step_m=math.inf, near_camera_prefix_m=.6)
                                                    if segment.accepted:
                                                        view = segment.target.position
                                                        climbing_reviews.add(subgoal_index)
                                                        tree_phase = "Review after a short level flight" if slope == 0 else ("Review after descending forward" if slope < 0 else "Review after climbing forward")
                                                        break
                                                if view is not None:
                                                    break
                                            if view is None:
                                                review_radius.pop(subgoal_index, None)
                                                feedback = "No confirmed level, descending or climbing corridor in this view. Hover and review."
                                                previous = last_corridor_review.get(subgoal_index)
                                                if previous is not None and distance(previous, start) < 1.0:
                                                    termination = "no_observed_approach_after_review"
                                                    feedback = "No clear segment after changing the view. Ending this command. " + corridor.reason
                                                    step_row["execution"] = {"status": termination, "reason": feedback}
                                                    record_step(step_row)
                                                    progress(feedback)
                                                    break
                                                last_corridor_review[subgoal_index] = tuple(start)
                                                if hasattr(backend, "observe_crown"):
                                                    aim = list(fixed_candidate)
                                                    aim[2] -= min(5., tree_range * .2)
                                                    coarse_camera_aims[subgoal_index] = aim
                                                step_row["execution"] = {"status": "stationary_corridor_review", "reason": feedback}
                                                record_step(step_row)
                                                progress(feedback)
                                                continue
                                elif (not ego_only and elevated_view and tree_range > 5.0 and remaining > 1.0
                                      and subgoal_index not in fine_observation_ready
                                      and not (current_crown is not None and subgoal_index not in recentered_subgoals
                                               and decision.grounding["bbox_norm"][1] <= .02
                                               and hasattr(backend, "observe_crown"))):
                                    fine_started.add(subgoal_index)
                                    # Put the waypoint just inside the circle. Switch to observation within 5 m horizontally.
                                    stride = remaining - 4.0
                                    top = current_crown or coarse_crowns.get(subgoal_index) or crown_aim_points.get(subgoal_index)
                                    clearance = current_subgoal.clearance_m
                                    if clearance is None:
                                        clearance = float(navigation_cfg.get("tree_observation_clearance_m", 5.0))
                                    target_z = min(here[2], top[2] - clearance) if top is not None else here[2]
                                    if (level_approach and current_subgoal.clearance_m is None
                                            and not tree_top_task):
                                        target_z = here[2]
                                    view = (here[0] + stride * delta_n / remaining,
                                            here[1] + stride * delta_e / remaining, target_z)
                                    memory_step = True
                                    tree_phase = "Fine localization while approaching the 3D observation waypoint"
                                    step_row["memory_approach"] = {
                                        "target_ned": list(memory_target), "waypoint_ned": list(view),
                                        "horizontal_before_m": remaining,
                                    }
                                elif elevated_view:
                                    fine_started.add(subgoal_index)
                                    feedback = "Adjust the camera while hovering to review the treetop. " + goal_manager.last_reason
                                    step_row["execution"] = {"status": "stationary_crown_review", "reason": feedback}
                                    if (current_crown is not None and decision.grounding["bbox_norm"][1] <= .02
                                            and subgoal_index not in recentered_subgoals
                                            and hasattr(backend, "observe_crown")
                                            and navigation_round < max_steps and vlm.attempts < vlm.max_requests):
                                        pending_camera_aim[subgoal_index] = current_crown
                                        step_row["execution"]["next_camera_aim_ned"] = current_crown
                                    record_step(step_row)
                                    if fine_view_attempts.get(subgoal_index, 0) >= 3 and subgoal_index not in pending_camera_aim:
                                        termination = "crown_unconfirmed_after_camera_scan"
                                        break
                                    continue
                                elif coarse_phase:
                                    # Set one temporary waypoint for each stage at 40 m and 10 m. EGO handles tracking and avoidance.
                                    coarse_single_flight = True
                                    coarse_limit = float(navigation_cfg.get("tree_coarse_max_flight_m", 80.0))
                                    coarse_distance = max(0.0, tree_range - standoff)
                                    if subgoal_index in coarse_sent:
                                        view = None
                                        coarse_over_limit = True
                                        goal_manager.last_reason = "The coarse approach finished outside the fine localization range"
                                    elif coarse_distance <= coarse_limit:
                                        view = observation_point(
                                            memory, obs, fixed_candidate, local_planner,
                                            standoff_m=standoff, max_step_m=coarse_distance,
                                            single_shot=True,
                                        )
                                    else:
                                        view = None
                                        coarse_over_limit = True
                                        goal_manager.last_reason = (
                                            f"Coarse flight distance {coarse_distance:.1f} m exceeds the limit of {coarse_limit:.1f} m"
                                        )
                                elif ego_only:
                                    # EGO chooses the approach path to the requested observation point.
                                    start = obs.pose.position
                                    dx = fixed_candidate[0] - start[0]
                                    dy = fixed_candidate[1] - start[1]
                                    if tree_range > standoff:
                                        fraction = (tree_range - standoff) / tree_range
                                        view = (start[0]+fraction*dx, start[1]+fraction*dy, start[2])
                                    elif tree_range > 0.25:
                                        goal_manager.last_reason = "Review the target from the current position"
                                        view = None
                                    else:
                                        view = None
                                else:
                                    view = observation_point(
                                        memory, obs, fixed_candidate, local_planner, standoff_m=standoff
                                    )
                                if view is not None:
                                    goal_kind = "coarse_direct" if coarse_phase else "observation_point"
                                    if memory_step:
                                        goal_kind = "fine_memory_approach"
                                    if coarse_phase and ego_client is not None:
                                        goal_kind = "ego_approach"
                                    locked = LockedGoal(view, subgoal_index, goal_kind,
                                        current_subgoal.label, step_idx, time.monotonic(), obs.pose.position)
                                    if goal_kind == "ego_approach":
                                        coarse_waypoints[subgoal_index] = view
                                        approach_goals[subgoal_index] = locked
                                        if interactive:
                                            print(f"Locked coarse 3D waypoint (north, east, down in m): {view}", flush=True)
                                    elif memory_step:
                                        progress_range, progress_time = tree_range, time.monotonic()
                                        approach_goals[subgoal_index] = locked
                                        if interactive:
                                            print(f"Locked fine observation waypoint {view}. Horizontal approach {stride:.1f} m, climb {here[2]-target_z:.1f} m", flush=True)
                                    goal_manager.active = locked
                                    goal_manager.last_reason = (
                                        f"Temporary waypoint for {tree_phase}. Tree distance {tree_range:.1f} m. "
                                        f"Approaching the {standoff:.0f} m observation radius"
                                    )
                                elif coarse_over_limit:
                                    pass
                                elif coarse_phase:
                                    goal_manager.last_reason = "The direct path to the observation circle failed the depth check"
                                elif candidate_matches:
                                    # Retry a precise top anchor or a visible short step if no observation waypoint is available.
                                    goal_manager.last_reason = "No observation point near the locked tree passed the depth check"
                                else:
                                    goal_manager.last_reason = "The locked tree is hard to see. Keep it for the next observation."
                        elif ego_only and (decision.grounding or {}).get("target_visible") is True:
                            # Without reliable range, move briefly along the bearing and keep that waypoint separate from the object.
                            view = candidate_approach(obs, decision.grounding, memory.horizontal_fov_deg,
                                                      local_planner, float(cfg.get("safety", {}).get("max_step_m", 5)))
                            if view is not None:
                                locked = LockedGoal(tuple(view), subgoal_index, "bearing_approach", current_subgoal.label,
                                                    step_idx, time.monotonic(), obs.pose.position)
                                approach_goals[subgoal_index] = locked
                                goal_manager.active = locked
                                tree_phase = "Bearing only. Review after a short approach."
                    else:
                        locked = goal_manager.acquire(
                            obs, decision, current_subgoal, subgoal_index, step_idx
                        )
                if current_subgoal.goal_type == "above_object":
                    bev_path = frame_path.with_name(frame_path.stem + "_bev.png")
                    save_bev(bev_path, memory, obs, tree_regions.get(subgoal_index),
                             coarse_waypoints.get(subgoal_index) or (locked.position if locked and locked.kind in {"observation_point", "coarse_direct", "ego_approach"} else None),
                             start=trajectory[0])
                    step_row["bev_path"] = str(bev_path)
                    if tree_range is None and subgoal_index in tree_regions:
                        tree_range = distance(tree_regions[subgoal_index][:2], obs.pose.position[:2])
                        tree_phase = (f"Approaching the {review_radius[subgoal_index]:g} m review radius"
                                      if subgoal_index in review_radius else "Tracking the target")
                    if locked is not None and locked.kind == "visible_top_estimate":
                        tree_phase = "Locked the 3D treetop position. EGO is tracking the final goal."
                    elif (locked is not None and locked.kind == "ego_approach"
                          and subgoal_index in review_radius):
                        tree_phase = f"Approaching the {review_radius[subgoal_index]:g} m review radius"
                        if nearby and review_radius[subgoal_index] < phase_radius:
                            tree_phase = (f"Approaching the {phase_radius:g} m target radius. "
                                          f"Stopping reference: {review_radius[subgoal_index]:g} m")
                    elif locked is not None and locked.kind == "bearing_approach":
                        tree_phase = "Short approach along the bearing. No reliable 3D treetop position yet."
                    elif (tree_range is not None
                          and tree_range <= phase_radius):
                        tree_phase = "Close-range localization"
                    elif tree_range is not None and tree_range > phase_radius:
                        tree_phase = "Coarse approach to a temporary waypoint"
                    step_row["tree_phase"] = tree_phase or "Not localized"
                    step_row["tree_target_range_m"] = tree_range
                target_state = goal_manager.summary()
                if tree_task and subgoal_index in tree_regions:
                    target_state["candidate_tree_ned"] = tree_regions[subgoal_index]
                    target_state["target_range_m"] = tree_range
                    target_state["approach_phase"] = tree_phase
                    target_state["coarse_crown_ned"] = coarse_crowns.get(subgoal_index)
                step_row["target_state"] = target_state
                if interactive and tree_task and tree_range is not None:
                    if locked and locked.kind == "visible_top_estimate":
                        mode = "EGO tracking the localized treetop"
                    elif locked and locked.kind == "ego_approach":
                        mode = ("EGO continuously tracking the coarse waypoint" if planner_cfg.get("continuous_coarse_tracking", False)
                                else "EGO tracking the coarse waypoint in segments")
                    elif locked and locked.kind == "bearing_approach":
                        mode = "EGO tracking a short bearing step"
                    elif coarse_single_flight:
                        mode = "Direct approach to the observation circle"
                    elif tree_range <= phase_radius:
                        mode = "Close-range localization"
                    else:
                        mode = "Waiting for a coarse waypoint"
                    print(f"{tree_phase} | Estimated horizontal distance {tree_range:.1f} m | {mode}", flush=True)
                stream_tracking = bool(
                    locked and locked.kind in {"ego_approach", "fine_memory_approach", "visible_top_estimate", "bearing_approach"}
                    and planner_cfg.get("continuous_coarse_tracking", False)
                    and hasattr(backend, "follow_track_sample")
                )
                if fresh_obs is not None:
                    obs = fresh_obs
                used_anchor_approach = False
                ego_record = None
                if locked:
                    if locked.kind == "coarse_direct":
                        # Check one direct coarse leg. EGO handles fine planning during the approach.
                        coarse_distance = distance(obs.pose.position, locked.position)
                        motion = local_planner.plan_to_world(
                            obs, obs.pose, locked.position, max_step_m=coarse_distance
                        )
                        ego_record = {
                            "status": "skipped_for_single_coarse_flight",
                            "reason": "Current RGB-D covers the full coarse corridor. EGO handles the fine approach.",
                        }
                    elif ego_client is not None:
                        try:
                            tracking_options = {}
                            if stream_tracking:
                                if subgoal_index not in tracking_ids:
                                    tracking_ids[subgoal_index] = uuid4().hex
                                tracking_options = {
                                    "tracking_id": tracking_ids[subgoal_index],
                                    "velocity_ned": backend.tracking_velocity(),
                                }
                            if stream_tracking and not cached_goal:
                                # A visual decision can take seconds. Refresh pose and depth before planning.
                                with stage("Refresh pose and RGB-D before planning"):
                                    obs = backend.observe()
                            ego_destination = locked.position
                            stop_stack_watch()
                            with stage(f"Wait for EGO trajectory (frame {step_idx})", announce=not cached_goal):
                                ego_plan = ego_client.plan(
                                    obs, ego_destination, memory.horizontal_fov_deg,
                                    pointcloud_stride=int(cfg.get("map", {}).get("pointcloud_stride", 8)),
                                    max_depth_m=memory.max_depth_m,
                                    request_timeout_s=3.0 if locked.kind == "observation_point" else None,
                                    **tracking_options,
                                )
                            tracking_wait_start = None
                            ego_target = PoseState(ego_plan.waypoint_ned, tuple(obs.pose.orientation))
                            if ego_only:
                                valid = all(math.isfinite(v) for v in ego_target.position)
                                motion = SafeMotion(
                                    valid, ego_target if valid else None,
                                    [ego_target.position] if valid else [], None,
                                    "Following the EGO trajectory setpoint" if valid else "EGO returned non-finite coordinates",
                                )
                            elif stream_tracking:
                                # Check the current trajectory corridor for one velocity control cycle.
                                motion = local_planner.plan_to_world(
                                    obs, obs.pose, ego_target.position,
                                    max_step_m=float("inf"), min_step_m=0.05, near_camera_prefix_m=0.4,
                                )
                                if not motion.accepted and "new view required" in motion.reason:
                                    here = obs.pose.position
                                    north, east = ego_target.position[0] - here[0], ego_target.position[1] - here[1]
                                    if math.hypot(north, east) >= 0.3:
                                        heading = math.degrees(math.atan2(east, north))
                                        turn = (heading - backend.heading(obs.pose) + 180) % 360 - 180
                                        if abs(turn) >= 15:
                                            backend.stop_tracking()
                                            obs = observe_heading(heading)
                                            memory.update(obs)
                                            # Submit the updated pose on the next iteration for a fresh EGO setpoint.
                                            motion = SafeMotion(False, None, [], 0, "Turn complete. Waiting for a setpoint from the new view.")
                            else:
                                motion = local_planner.plan_to_world(obs, obs.pose, ego_target.position)
                            ego_record = {
                                "status": "track_sample_received" if stream_tracking else "waypoint_received",
                                "trajectory_id": ego_plan.trajectory_id,
                                "waypoint_ned": list(ego_plan.waypoint_ned),
                                "step_distance_m": ego_plan.step_distance_m,
                                "point_count": ego_plan.point_count,
                                "position_commands_seen": ego_plan.commands_seen,
                            }
                            if motion.accepted and not ego_only:
                                motion = SafeMotion(
                                    True, motion.target, motion.trajectory, motion.clearance_m,
                                    f"EGO-Planner waypoint depth check passed. {motion.reason}",
                                    motion.pixel_uv,
                                )
                        except EGOTrackingPending as exc:
                            backend.stop_tracking()
                            now = time.monotonic()
                            if tracking_wait_start is None:
                                tracking_wait_start = now
                            waited = now - tracking_wait_start
                            step_row["execution"] = {"status": "waiting_for_ego", "wait_s": waited}
                            record_step(step_row)
                            if interactive:
                                print(f"Hovering while waiting for an EGO trajectory ({waited:.1f} s)", flush=True)
                            if waited >= float(planner_cfg.get("tracking_wait_timeout_s", 12)):
                                termination = "ego_tracking_wait_timeout"
                                break
                            time.sleep(0.2)
                            continue
                        except EGOPlannerRejected as exc:
                            tracking_wait_start = None
                            ego_record = {"status": "rejected", "reason": str(exc)}
                            motion = SafeMotion(False, None, [], 0.0,
                                                f"EGO-Planner could not produce a usable local waypoint: {exc}")
                            open_view = isinstance(exc, EGONoLocalCloud) and locked.kind in {
                                "ego_approach", "observation_point"
                            }
                            observation_timeout = (
                                locked.kind == "observation_point"
                                and "fresh feasible trajectory waypoint before timeout" in str(exc)
                            )
                            if not ego_only and (open_view or observation_timeout):
                                # Use the original bearing only if this frame confirms the full short corridor.
                                fallback = local_planner.plan_to_world(
                                    obs, obs.pose, locked.position,
                                    max_step_m=1.0 if open_view else None,
                                    near_camera_prefix_m=0.4 if stream_tracking else 0.0,
                                )
                                ego_record["observation_fallback"] = fallback.reason
                                if fallback.accepted:
                                    motion = SafeMotion(
                                        True, fallback.target, fallback.trajectory, fallback.clearance_m,
                                        "Waiting for EGO. A short step toward the observation point passed the depth check.",
                                        fallback.pixel_uv,
                                    )
                    else:
                        motion = local_planner.plan_to_world(obs,obs.pose,locked.position)
                    # If the treetop is off-screen, try the visible crown anchor under the same depth checks.
                    if (ego_client is None and not motion.accepted and locked.kind == "visible_top_estimate"
                            and locked.anchor_position is not None
                            and "new view required" in motion.reason):
                        anchor_motion = local_planner.plan_to_world(
                            obs, obs.pose, locked.anchor_position
                        )
                        if anchor_motion.accepted:
                            motion = anchor_motion
                            used_anchor_approach = True
                        else:
                            motion = SafeMotion(
                                False, None, [], anchor_motion.clearance_m,
                                f"No safe approach to the treetop or visible crown anchor: {anchor_motion.reason}",
                                anchor_motion.pixel_uv,
                            )
                else:
                    ego_record = None
                    # Try a short visual waypoint when the visible object lacks a locked 3D anchor.
                    # Require the same local depth check at each step.
                    visible_target = bool(
                        current_subgoal.goal_type == "above_object"
                        and decision.grounding
                        and decision.grounding.get("target_visible") is True
                    )
                    if visible_target and not coarse_single_flight and not ego_only:
                        # With no RGB-D point for the tree, propose a short step along its bearing
                        # subject to the planner's travel, vertical movement and clearance constraints.
                        tree_step = float(navigation_cfg.get("tree_step_m", 5.0))
                        max_step = float(cfg.get("safety", {}).get("max_step_m", tree_step))
                        decision.lookahead_m = min(max_step, max(decision.lookahead_m, tree_step))
                        step_row["decision"]["lookahead_m"] = decision.lookahead_m
                        motion = local_planner.plan(obs, obs.pose, decision)
                        if motion.accepted:
                            goal_manager.last_reason = "Target visible without a 3D anchor. Take a short safe step for a new view."
                        else:
                            goal_manager.last_reason = f"Target visible, but the short visual waypoint failed the safety check: {motion.reason}"
                    else:
                        motion = SafeMotion(False,None,[],0,goal_manager.last_reason)
                    step_row["target_state"] = goal_manager.summary()
                step_row["local_planner"] = {"backend": planner_kind, "ego": ego_record}
            else:
                used_anchor_approach = False
                motion = local_planner.plan(obs, obs.pose, decision)
            step_row["safe_plan"] = {
                "accepted": motion.accepted,
                "reason": motion.reason,
                "used_visible_anchor_approach": used_anchor_approach,
                "clearance_m": motion.clearance_m,
                "pixel_uv": motion.pixel_uv,
                "trajectory_preview": [list(p) for p in motion.trajectory],
            }
            if interactive:
                print(
                    f"{'EGO planning' if ego_only else 'Depth safety check'}: {'passed' if motion.accepted else 'blocked'}. "
                    f"{motion.reason}",
                    flush=True,
                )
            # Feed a rejection back to the next decision.
            if not motion.accepted or motion.target is None:
                if stream_tracking:
                    backend.stop_tracking()
                    time.sleep(0.2)
                goal_manager.invalidate("safety_rejection")
                blocked_streak += 1
                feedback = f"Safety check rejected the candidate waypoint. Reason: {motion.reason}. Choose another visible direction or obtain a new observation."
                step_row["execution"] = {
                    "status": "blocked",
                    "blocked_streak": blocked_streak,
                }
                record_step(step_row)
                if coarse_single_flight:
                    termination = "coarse_flight_safety_rejected"
                    break
                if event_driven and locked is None:
                    termination = "needs_grounding"
                    break
                if subgoal_index not in approach_goals and event_driven and ("new view" in motion.reason or "truncated" in motion.reason):
                    termination = "needs_new_view"
                    break
                if blocked_streak >= int(run_cfg.get("max_blocked_replans", 5)):
                    if event_driven and locked is not None and locked.kind == "fine_memory_approach" and tree_range <= 6.0:
                        continue  # Use the next measured pose to switch to close-range observation.
                    termination = "repeated_safety_rejection"
                    break
                continue

            # Send one pose target and check displacement and collision reports.
            if stream_tracking:
                if nearby and locked.kind == "ego_approach":
                    circle = (tuple(tree_regions[subgoal_index][:2]), review_radius[subgoal_index])
                    ok, exec_info = backend.follow_track_sample(motion.target, arrival_circle=circle)
                    step_row["tracking_circle"] = {"center_ne": circle[0], "radius_m": circle[1]}
                else:
                    ok, exec_info = backend.follow_track_sample(motion.target)
            elif (event_driven and coarse_single_flight
                    and getattr(backend, "physical_flight", False)):
                coarse_sent.add(subgoal_index)
                ok, exec_info = backend.move_one_setpoint(
                    motion.target,
                    max_distance_m=float(navigation_cfg.get("tree_coarse_max_flight_m", 80.0)),
                    timeout_s=float(navigation_cfg.get("tree_coarse_timeout_s", 100.0)),
                )
            else:
                ok, exec_info = backend.move_one_setpoint(motion.target)
            if ok:
                if coarse_single_flight:
                    goal_manager.invalidate("coarse_flight_finished")
                blocked_streak = 0
                actual = exec_info.get("actual_position", list(motion.target.position))
                trajectory.append([float(x) for x in actual])
                feedback = f"Executed a short step. New position: {actual}. Choose the next step from the new observation."
                if "memory_approach" in step_row:
                    record = step_row["memory_approach"]
                    after = distance(actual[:2], record["target_ned"][:2])
                    record["horizontal_after_m"] = after
                    feedback = (f"Horizontal distance to the stored target changed from {record['horizontal_before_m']:.2f} m "
                                f"to {after:.2f} m. Check the treetop from the new view.")
                    if interactive:
                        print(feedback, flush=True)
                step_row["execution"] = {
                    "status": "tracking_sample_executed" if stream_tracking else "moved_one_setpoint",
                    **exec_info,
                }
                if interactive:
                    print(f"Vehicle moved to {actual}", flush=True)
            else:
                goal_manager.invalidate("execution_failed")
                if getattr(backend, "physical_flight", False) and "actual_position" in exec_info:
                    trajectory.append([float(x) for x in exec_info["actual_position"]])
                collision_count += int(bool(exec_info.get("collision")))
                blocked_streak += 1
                feedback = ("The vehicle missed the waypoint or collided. The actual position was recorded. Choose another waypoint."
                            if getattr(backend, "physical_flight", False) else
                            "The simulator rejected the move or reported a collision. The previous pose was restored. Choose a shorter move.")
                step_row["execution"] = {
                    "status": "collision_or_rejected",
                    **exec_info,
                    "collision_count": collision_count,
                }
                if interactive:
                    print(feedback, flush=True)
            record_step(step_row)
            if subgoal_index in approach_goals and not ok:
                termination = "coarse_execution_failed"
                break
            if coarse_single_flight and not ok:
                # Record incomplete coarse approaches instead of repeating a long flight command.
                termination = "coarse_flight_failed"
                break

        if subgoal_index >= len(subgoals):
            route_completed = True
            if termination == "max_steps":
                termination = "all_subgoals_confirmed"
    except TakeoffCollision as exc:
        collision_count += 1
        termination = "takeoff_collision"
        failure = exc
    except ModelBudgetExceeded as exc:
        termination = "model_budget_exhausted"
        failure = exc
    except KeyboardInterrupt as exc:
        termination = "interrupted"
        failure = exc
        progress("Received Ctrl+C. Saving the interrupted flight.")
    except Exception as exc:
        termination = "error"
        failure = exc
    # Release the scene connection even if image capture or a model call fails.
    finally:
        stop_stack_watch()
        progress(f"Navigation ended with status {termination}", announce=False)
        if session is None:
            if sheet_stage == "cross" and trajectory and getattr(backend, "physical_flight", False):
                try:
                    standalone_pose = _endpoint_pose(backend, trajectory[0])
                except Exception as exc:
                    print(f"Failed to record the pre-landing position. Verify horizontal error manually: {exc}", flush=True)
            try:
                with stage("Close navigation connection", announce=False):
                    backend.close()
                    if owns_ego:
                        ego_client.close()
            except KeyboardInterrupt as exc:
                if failure is None:
                    termination = "interrupted_during_cleanup"
                    failure = exc
                progress("Received Ctrl+C while closing the connection")
            except Exception as exc:
                if failure is None:
                    termination = "cleanup_error"
                    failure = exc
                progress(f"Failed to close connection: {type(exc).__name__}: {exc}")

    if interactive:
        print(
            f"{'Command ended' if session else 'Interactive navigation ended'}. Completed {subgoal_index}/{len(subgoals)} subgoals. "
            f"Navigation rounds: {navigation_round}. Steps logged: {len(steps)}. Collisions: {collision_count}.",
            flush=True,
        )
    final_position = trajectory[-1] if trajectory else None
    # Only dataset episodes have reference endpoints for scoring.
    nav_error = distance(final_position, episode.end_pose.position) if episode and final_position else None
    success_threshold = float(cfg.get("evaluation", {}).get("success_distance_m", 20.0))
    endpoint_success = (
        nav_error < success_threshold if nav_error is not None else None
    )
    travelled = sum(distance(a, b) for a, b in zip(trajectory, trajectory[1:]))
    ref_len = float(episode.reference_length_m) if episode else None
    spl = (
        (ref_len / max(ref_len, travelled))
        if episode is not None and endpoint_success and ref_len > 0
        else (0.0 if episode is not None else None)
    )
    # Summarize route progress, trajectory, safety, model usage and step logs.
    result = {
        "schema_version": 1,
        "project": "UAV-VLN-ClosedLoop",
        "record_status": (
            "interrupted" if isinstance(failure, KeyboardInterrupt)
            else "failed" if failure else "finished"
        ),
        "mode": "dataset" if episode is not None else "interactive",
        "task_id": (
            episode.task_id if episode is not None
            else f"interactive_{scene_tag}_{stamp}"
        ),
        "scene_id": None if getattr(backend, "physical_flight", False) else scene_id,
        "scene_name": sim_cfg.get("name"),
        **experiment_fields,
        "sheet_elapsed_s": round(time.monotonic() - cfg.get("sheet_start", started), 3) if write_sheet else None,
        "instance_reviews": instance_reviews,
            "simulator_connection": getattr(backend, "connection_info", {}),
        "local_planner": {"backend": planner_kind,
                          "ego_bridge": ego_client.info if ego_client is not None else None},
        "task_index": episode.task_index if episode is not None else None,
        "instruction": instruction,
        "subgoals": [
            {
                "label": goal.label,
                "spatial_constraint": goal.spatial_constraint,
                "completion_cue": goal.completion_cue,
                "heading_deg": goal.heading_deg, "heading_reference": goal.heading_reference,
                "goal_type": goal.goal_type,
                "requested_clearance_m": goal.clearance_m,
                "requested_hover_s": goal.hover_duration_s,
            }
            for goal in subgoals
        ],
        "subgoals_confirmed": subgoal_index,
        "route_completed": route_completed,
        "endpoint_success": endpoint_success,
        "success_threshold_m": success_threshold if episode is not None else None,
        "navigation_error_m": nav_error,
        "travelled_distance_m": travelled,
        "reference_path_length_m": ref_len,
        "spl": spl,
        "collision_count": collision_count,
        "navigation_rounds": navigation_round,
        "steps_executed": len(steps),
        "termination": termination,
        "error": failure_details(),
        "elapsed_s": round(time.monotonic() - started, 3),
        "last_progress": last_progress,
        "frames_dir": str(frames_dir),
        "progress_log_path": str(progress_path),
        "vlm": {
            "model": vlm.model if vlm is not None else None,
            "calls": vlm.calls if vlm is not None else 0,
            "request_attempts": getattr(vlm,"attempts",0),
            "request_events": getattr(vlm,"events",[]),
            "max_requests": getattr(vlm,"max_requests",None),
            "prompt_tokens_reported": vlm.prompt_tokens if vlm is not None else 0,
            "completion_tokens_reported": (
                vlm.completion_tokens if vlm is not None else 0
            ),
            "route_decomposition_usage": route_usage,
        },
        "trajectory_ned": trajectory,
        "steps": steps,
        "subgoals_within_navigation_radius": sorted(navigation_radius_hits),
        "navigation_policy": {"event_driven":event_driven,"model_skipped_steps":reused_steps,
                              "target_state":goal_manager.summary()},
        "online_memory": memory.as_dict(),
        "evaluation_note": (
            "Free flight has no reference endpoint. Success rate and SPL are unavailable."
            if episode is None
            else "Reference coordinates are used only for evaluation. The model receives the instruction and online observations."
        ),
        "control_note": (
            (f"{sim_cfg.get('name', 'Direct scene')} uses EGO-Planner waypoints, RGB-D corridor checks and single-waypoint AirSim control. "
             "The loop refreshes observations at each step and attempts to land at shutdown. The trajectory ends before landing.")
            if ego_client is not None else
            f"{sim_cfg.get('name', 'Direct scene')} uses simulated flight physics. Landing is attempted after trajectory recording ends."
            if getattr(backend, "physical_flight", False) else
            "AirVLN ComputerVision mode sets the simulated pose directly."
        ),
        "config_path": config_path or cfg.get("_config_path"),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    if standalone_pose is not None:
        result["evaluation_pose"] = standalone_pose
    _write_json(output, result)
    if write_sheet:
        if "sheet_exports" in cfg:
            cfg["sheet_exports"].append(output)
        else:
            from .experiment_sheet import export_result
            export_result(output)
    if isinstance(failure, KeyboardInterrupt):
        print(f"Navigation interrupted. Saved the flight record to {output}", flush=True)
        return output
    if failure and not isinstance(failure,ModelBudgetExceeded):
        print(f"Failure record saved to {output}", flush=True)
        raise failure
    return output
