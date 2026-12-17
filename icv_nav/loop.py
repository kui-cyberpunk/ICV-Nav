# 导航主循环：取图、更新记忆、模型决策、安全检查、短步执行并保存结果。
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
    """沿模型所选物体的视线寻找可见短段；候选位置不会成为成功判据。"""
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
        # NED 的 Z 向下为正。先平飞，再尝试从遮挡下方接近。
        for slope in (.5, .25, 0., -.25, -.5):
            motion = planner.plan_to_world(obs, obs.pose, (*xy, start[2]+length*slope),
                                           max_step_m=length*math.hypot(1., slope),
                                           near_camera_prefix_m=.6)
            if motion.accepted:
                return motion.target.position
    return None


def relative_destination(position, heading, direction, meters):
    if not math.isfinite(meters) or meters <= 0:
        raise ValueError("移动距离必须为正数")
    x, y, z = position
    if direction in {"上", "下"}:
        return (x, y, z + (-meters if direction == "上" else meters))
    yaw = math.radians(heading + {"前":0, "后":180, "左":-90, "右":90}[direction])
    return x + meters * math.cos(yaw), y + meters * math.sin(yaw), z


def fly_relative_motion(backend, ego, obs, target, cfg, trajectory):
    """同一指令始终跟踪一个世界目标。"""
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
                    raise TakeoffCollision(f"定距移动途中发生碰撞：{info}")
            obs = backend.observe()
            trajectory.append(list(obs.pose.position))
        raise TimeoutError("定距移动未到达指定位置")
    finally:
        backend.stop_tracking()
        backend.client.hoverAsync(vehicle_name=backend.vehicle_name).get()


def execute_motion(direction, amount, backend, ego_client, obs, cfg, trajectory):
    sim_cfg = cfg["simulator"]
    start_position = list(obs.pose.position)
    heading = backend.heading(obs.pose)
    if direction in {"左转", "右转"}:
        if not math.isfinite(amount) or amount > 360:
            raise ValueError("单条转向指令支持 0～360 度")
        sign = -1 if direction == "左转" else 1
        label = f"原地{direction} {amount:g} 度"
        kind = "turn"
        print(label, flush=True)
        # 每段小于半圈，避免绝对航向控制器在大角度时选择相反的短弧。
        count = max(1, math.ceil(amount / 150))
        for part in range(1, count + 1):
            obs = backend.observe_heading(heading + sign * amount * part / count)
        execution = {"status": "turn_completed", "start_yaw_deg": heading,
                     "actual_yaw_deg": backend.heading(obs.pose)}
    else:
        meters = amount if amount is not None else float(
            sim_cfg.get("takeoff_height_m", 5) if direction == "上" else 5)
        target = relative_destination(start_position, heading, direction, meters)
        label = f"向{direction}飞 {meters:g} 米"
        kind = "climb" if direction == "上" else "relative_move"
        print(f"{label}，EGO 连续跟踪固定终点，不调用模型。", flush=True)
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
    """保存模型树顶锚点的可视化，以及其中心 5×5 原始深度窗口。"""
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

    # 固定输出 5×5；图像边缘以 null 补齐，避免把裁切窗口误看成完整窗口。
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

    # 画出中心锚点和所取 5×5 窗口的位置；窗口在 RGB 上按分辨率比例映射。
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
        "legend": {"cyan_box": "模型提供的树木框", "red_yellow_cross": "模型树顶锚点",
                   "green_box": "深度图中取值的 5×5 像素窗口"},
    }
    _write_json(json_path, metadata)
    metadata["metadata_json_path"] = str(json_path)
    return metadata


# 运行用户输入的自由路线；从场景当前生成的起点开始，不借用数据集终点。
def run_instruction(cfg: dict[str, Any], scene_id: int, instruction: str,
                    max_steps: int = 5, config_path: str | None = None, *,
                    ego_client: EGOPlannerClient | None = None) -> Path:
    clean_instruction = instruction.strip()
    if not clean_instruction:
        raise ValueError("路线指令不能为空")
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
    """交互窗口持有仿真连接。每条指令单独记日志，整个会话共用请求预算。"""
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
            print("起飞前正在连接 EGO-Planner……", flush=True)
            ego.connect()
        else:
            print("EGO-Planner 已提前连接。", flush=True)
        backend.open()
        takeoff_ned = backend.prepare_navigation()
        print("已达到起飞高度，进入悬停。", flush=True)
        while True:
            command = instruction.strip().rstrip("。！! ").strip()
            if command in {"降落", "结束", "退出", "!quit"}:
                return last_output
            if command:
                if pending_question:
                    command = pending_question + "\n用户本次答复或新指令：" + command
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
                    context = result["instruction"] if index == 0 else "只处理以下剩余事项"
                    pending_question = f"待澄清指令：{context}。尚待处理：{unresolved}。已完成动作无需重做。"

                print(f"本条记录：{last_output}，会话剩余模型请求 {remaining_budget} 次。", flush=True)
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
                instruction = input("已悬停，请输入下一条指令（输入 降落 结束）：")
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
        print(f"未能记录降落前实测位置，水平误差请人工核实：{exc}", flush=True)


# 共用数据集和自由路线的闭环；自由路线不生成虚假的基准成功率。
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
        raise ValueError(f"未知局部规划器：{planner_kind}")
    ego_only = planner_kind == "ego" and planner_cfg.get("obstacle_avoidance") == "ego_only"
    navigation_cfg = cfg.get("navigation", {})
    event_driven = bool(navigation_cfg.get("event_driven", False))
    owns_ego = planner_kind == "ego" and session is None and ego_client is None
    if planner_kind == "ego":
        if not getattr(backend, "physical_flight", False):
            raise ValueError("EGO-Planner 接入仅支持当前 UE/CityEnviron 直连后端")
        if not event_driven:
            raise ValueError("EGO-Planner 当前需要 event_driven 目标管理，以获得固定三维世界目标")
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
    approach_goals = {}  # 同一子目标的固定观察点，绕障只更新局部航点。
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
    last_progress = "运行初始化"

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
            message = "用户按 Ctrl+C 中断导航"
        return {"type": type(failure).__name__, "message": message}

    def watch_after_model():
        nonlocal stack_log
        if not interactive or progress_path is None:
            return
        stop_stack_watch()
        try:
            stack_log = (frames_dir / "waiting_stack.log").open("a", encoding="utf-8")
            print(datetime.now().isoformat(), "模型返回后等待超过 15 秒时记录线程位置", file=stack_log, flush=True)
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
                # 每条记录单独写入，方便在阻塞时查看最后到达的阶段。
                with progress_path.open("a", encoding="utf-8") as log:
                    log.write(line + "\n")
            except OSError:
                print(f"无法写入进度日志，后续进度显示在窗口：{progress_path}", flush=True)
                progress_path = None
        checkpoint()
        if interactive and (announce or progress_path is None):
            print(line, flush=True)

    @contextmanager
    def stage(label, announce=True):
        tick = time.monotonic()
        progress(f"{label} · 开始", announce)
        try:
            yield
        except BaseException as exc:
            progress(f"{label} · {type(exc).__name__}（{time.monotonic() - tick:.1f} 秒）", announce)
            raise
        else:
            if label.startswith("等待模型 API"):
                watch_after_model()
            progress(f"{label} · 完成（{time.monotonic() - tick:.1f} 秒）", announce)

    def observe_heading(heading):
        with stage(f"转向 {heading % 360:.1f}° 并采集 RGB-D"):
            return backend.observe_heading(heading)

    if interactive:
        progress(f"本条指令进度日志位于 {progress_path}；运行记录已开始写入 {output}")

    try:
        if owns_ego:
            print('起飞前正在连接 EGO-Planner……', flush=True)
            with stage('连接 EGO-Planner'):
                ego_client.connect()
        # 启动场景并建立 AirSim 连接。
        if session is None:
            backend.open()
        # 数据集评测从标注起点开始；自由路线保留场景生成时的当前位置。
        if episode is not None:
            backend.reset(episode.start_pose)
        early_takeoff = (
            interactive and sim_cfg.get("takeoff_before_planning", False)
            and hasattr(backend, "prepare_navigation")
        )
        if early_takeoff and session is None:
            trajectory.append(list(backend.prepare_navigation()))
            print("已达到起飞高度，悬停中，正在准备导航", flush=True)
        # 首帧取图成功后才初始化模型，避免相机不可用时产生模型请求。
        with stage('采集初始 RGB-D'):
            obs = backend.observe()
        initial_pose = obs.pose
        if not obs.rgb.any():
            raise RuntimeError("RGB为纯黑，停止导航；不调用模型")
        trajectory.append(list(obs.pose.position))
        remaining = instruction
        if early_takeoff:
            takeoff = re.fullmatch(
                r"(?:请)?(?:先)?起飞(?:并悬停|后悬停|悬停)?(?:[，,。；;]\s*|(?=然后|接着|再)|$)(.*)",
                remaining.rstrip("。！! "), re.I)
            if takeoff:
                remaining = re.sub(r"^(?:然后|接着)?再?\s*", "", takeoff[1]).strip()
                subgoals.append(Subgoal("起飞悬停", goal_type="takeoff"))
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
                            remaining = input("已悬停，请输入下一条指令（或输入 降落）：").strip()
                    except (EOFError, KeyboardInterrupt):
                        remaining = "降落"
                    if remaining in {"降落", "结束", "退出", "!quit"}:
                        remaining = ""
                        break
                    instruction += "；" + remaining
        if remaining and session and int(model_cfg.get("max_requests", 0)) <= 0:
            raise ModelBudgetExceeded("会话模型请求额度已用完")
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
            # 整条路线只拆解一次，随后按顺序处理子目标。
            visual_goals, route_usage = route_planner.decompose(remaining, allow_motion=True) if early_takeoff and ego_client is not None else route_planner.decompose(remaining)
            # 单目标实验保留原句的距离序数，避免拆解时丢掉“第二”。
            if experiment_fields["task_version"] in {"V4", "CityV1"}:
                for goal in visual_goals:
                    goal.spatial_constraint = remaining
            subgoals.extend(visual_goals)
        if any(goal.hover_duration_s is not None for goal in subgoals):
            if not event_driven or not hasattr(backend, "hold_at_goal"):
                raise ValueError("定时悬停需要支持位姿反馈的直连仿真后端")
        if interactive:
            labels = "、".join(goal.label for goal in subgoals)
            print(f"路线拆成 {len(subgoals)} 个子目标：{labels}", flush=True)

        # 未启用提前起飞的后端按原流程接管，再刷新空中观测。
        if not early_takeoff and hasattr(backend, "prepare_navigation"):
            backend.prepare_navigation()
            obs = backend.observe()
            trajectory.append(list(obs.pose.position))

        # 局部控制帧单独编号；同一粗飞目标只占一个导航轮次。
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
                # 获取下一轮观测；每个已执行短步后都重新看图。
                with stage(f'采集第 {step_idx} 帧 RGB-D', announce=False):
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
                        why = "已进入5米观察圈" if inside_circle else "近处接近受阻或连续4秒没有明显进展"
                        feedback = f"{why}，切换为悬停观察，当前水平距离 {tree_range:.1f} 米，请重新定位树顶。"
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
                raise RuntimeError("当前RGB为纯黑，停止执行与模型调用")
            # 把本轮深度点和位置写入在线记忆。
            memory.update(obs)
            if subgoal_index >= len(subgoals):
                route_completed = True
                termination = "all_subgoals_confirmed"
                break
            current_subgoal = subgoals[subgoal_index]
            if current_subgoal.goal_type == "clarify":
                feedback = current_subgoal.label
                print(f"需要补充指令：{feedback}", flush=True)
                termination = "needs_clarification"
                break
            if current_subgoal.goal_type == "motion":
                if current_subgoal.label in {"悬停", "起飞"}:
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
            # 保存模型实际看到的帧，便于核对目标选择与到达判断。
            from PIL import Image
            frame_path = frames_dir / f"step_{step_idx:03d}.png"
            frame_path.parent.mkdir(parents=True, exist_ok=True)
            if obs.rgb_fresh:
                Image.fromarray(obs.rgb).save(frame_path)
            if obs.rgb_fresh:
                progress(f'已保存 RGB 图像 {frame_path.name}', announce=False)
            # 将 RGB、子目标、历史摘要和反馈交给模型选择图像航点。
            cached_goal = goal_manager.reuse(obs, subgoal_index, step_idx) if event_driven else None
            if approach is not None:
                cached_goal = approach
                goal_manager.active = approach
            # 已获得顶部锚点后，按该目标自己的成功半径执行几何完成判断。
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
                    prompt = (f"复核导航任务 {current_subgoal.label}。第一张是当前机载图像，第二张是在线俯视图，"
                              "白框起点，蓝轨迹，黄点目标树，绿点粗飞观察点，红圈当前位置。"
                              f"到精定位目标的水平距离 {horizontal:.2f} 米，三维误差 {goal_error:.2f} 米，"
                              f"容许半径 {success_radius:.2f} 米，机体高于估计树顶 {above:.2f} 米。"
                              '结合图像辨认目标、结合几何判断是否到达悬停位置。返回 {"arrived":true或false,"reason":"依据"}。')
                    review, arrival_usage = vlm.ask_json(prompt, [obs.rgb, map_rgb], purpose="arrival_review")
                    arrival_usage["model_requested"] = True
                    arrival_review = {"bev_path": str(bev_path), "horizontal_error_m": horizontal,
                                      "above_top_m": above, "visual_review": review}
                    if review.get("arrived") is not True:
                        feedback = "到达复核未通过，重新定位同一目标：" + str(review.get("reason", "未确认"))
                        record_step({"navigation_round": navigation_round, "step": step_idx,
                                      "rgb_path": str(frame_path) if obs.rgb_fresh else None, **arrival_review, "vlm_usage": arrival_usage,
                                      "execution": {"status": "arrival_unconfirmed"}})
                        goal_manager.invalidate("arrival_unconfirmed")
                        continue
                hover_ok, hover_info = True, {}
                if current_subgoal.hover_duration_s is not None:
                    if interactive:
                        print(f"开始定点悬停 {current_subgoal.hover_duration_s:g} 秒", flush=True)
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
                            "已完成指定悬停" if hover_ok else "悬停未达到验收要求"
                        ) if hover_info else ("几何和视觉到达复核通过" if arrival_review else "已进入几何成功半径"),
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
                feedback = f"已进入目标{success_radius:.1f}米成功半径。"
                if interactive:
                    print(f"已进入目标 {success_radius:.1f} 米成功半径。", flush=True)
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
                summary["approach_phase"] = "粗飞行" if target_range > fine_range else "精定位"
                if subgoal_index in far_reviewed and subgoal_index not in far_relocalized:
                    summary["approach_phase"] = "40米重新定位"
                    summary["observation_task"] = (
                        "当前位于远距离复核点。candidate_tree_ned只是前一视角的临时粗估，"
                        "请结合当前RGB-D重新定位同一目标并更新位置；不要把旧坐标当作固定真值。"
                        "左前方等方向只决定首次搜索方位。"
                    )
                else:
                    summary["observation_task"] = (
                        "candidate_tree_ned是上一视角的粗略位置参考，不是固定真值；保持指令目标身份，"
                        "目标在当前图像中可见时用当前RGB-D更新位置。左前方只决定首次搜索方位。"
                        f"距目标超过{fine_range:g}米时粗飞，进入范围后精定位；能看清物体顶面才给顶部锚点。"
                    )
            if event_driven:
                summary["locked_target"] = goal_manager.summary()
                summary["geometric_goal_reached"] = goal_manager.reached(obs,subgoal_index)
            fresh_obs = None
            if cached_goal is not None:
                reused_steps += 1
                decision = WaypointDecision(.5,.5,0,False,False,cached_goal.label,1,
                                            "保持已锁定世界目标；本步不调用模型")
                usage = {"model_requested":False,"purpose":"geometric_execution"}
            else:
                if subgoal_index in coarse_camera_aims:
                    with stage("悬停调整相机并复核接近方向"):
                        obs = backend.observe_crown(obs, coarse_camera_aims.pop(subgoal_index))
                    aimed_subgoal = subgoal_index
                    memory.update(obs)
                    Image.fromarray(obs.rgb).save(frame_path)
                aim_point = coarse_crowns.get(subgoal_index, crown_aim_points.get(subgoal_index))
                if (elevated_view and current_subgoal.goal_type == "above_object"
                        and subgoal_index in fine_started and hasattr(backend, "observe_crown")):
                    # 在同一悬停点改变相机俯仰，复核同一目标，不生成侧向飞行命令。
                    aim = list(aim_point or tree_regions[subgoal_index])
                    attempt = fine_view_attempts.get(subgoal_index, 0)
                    if subgoal_index in pending_camera_aim:
                        # 用上一帧树冠像素的三维位置对准相机，不移动机体。
                        aim = pending_camera_aim.pop(subgoal_index)
                        recentered_subgoals.add(subgoal_index)
                    else:
                        aim[2] += (0., -2., 2.)[attempt % 3]
                    fine_view_attempts[subgoal_index] = attempt + 1
                    with stage('调整相机并采集精定位 RGB-D'):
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
                        print(f"搜索方位：{bearing:+.1f}°，参考系 {current_subgoal.heading_reference}，目标航向 {desired % 360:.1f}°", flush=True)
                        if abs((desired - heading + 180) % 360 - 180) > 2:
                            obs = observe_heading(desired)
                            memory.update(obs)
                        oriented_subgoals.add(subgoal_index)
                    if directed:
                        summary["direction_context"] = "已按指令方位完成转向。起飞时的右侧等方位已用于搜索，勿在新图中再次按同一方位挑选另一物体。"
                    Image.fromarray(obs.rgb).save(frame_path)
                    views = {"current": obs}

                fine_bev = None
                if subgoal_index in fine_started:
                    summary["approach_phase"] = "精定位"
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
                            "重新列出当前可见的同类候选，允许更正首次选择。方位相对起飞时机头。"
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

                with stage("获取并校验视觉决策", announce=False):
                    decision, usage = decide_view(views)
                blind_zone = (method == "D+" and current_subgoal.goal_type == "near_object"
                              and subgoal_index in tree_regions and in_near_blind_zone(
                                  obs, tree_regions[subgoal_index], phase_radius, memory.horizontal_fov_deg))
                blind_lock = blind_zone and hint_supported.get(subgoal_index, False)
                if scan_enabled and usage["matched_view"] == "none" and subgoal_index not in fine_started and not blind_lock:
                    if directed:
                        print("指定方向没有找到符合指令的目标，本轮搜索结束。", flush=True)
                        termination = "target_not_visible_in_requested_direction"
                        break
                    if vlm.attempts >= vlm.max_requests:
                        raise ModelBudgetExceeded("剩余请求不足以识别环视图像")
                    print("前方没有匹配目标，正在原地观察右、后、左三个方向。", flush=True)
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
                        print("环视仍未找到符合指令的目标，结束本次任务。", flush=True)
                        termination = "target_not_visible_after_scan"
                        break
                    # 目标定位使用模型所选的原始 RGB-D；飞行前再用回转后的实时深度复核。
                    obs = views[selected]
                    fresh_obs = observe_heading(front + offsets[selected])
                    memory.update(fresh_obs)
                    Image.fromarray(obs.rgb).save(frame_path)  # 环视选中的是另一张图
                usage["model_requested"] = True
            progress("已取得航点建议，准备几何定位", announce=False)
            if interactive:
                print(
                    f"导航第 {navigation_round}/{max_steps} 轮；当前目标：{current_subgoal.label}；"
                    f"{'代码执行' if cached_goal is not None else '模型建议'}（置信度排序分={decision.confidence:.2f}）：{decision.reason}",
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
                    # 诊断文件失败不能改变飞行决策；把原因留在运行记录里。
                    step_row["decision"]["crown_diagnostic_error"] = (
                        f"{type(diagnostic_error).__name__}: {diagnostic_error}"
                    )

            # 置信度不做绝对门槛；普通视觉子目标按模型明确的完成信号推进。
            # above_object 仍必须通过三维几何成功半径判据。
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
                            basis = "匹配历史位置" if review["memory_matched"] else "无历史匹配，按指令排序"
                        review["shift_xy_m"] = 0.0 if held else ranked[0]["memory_offset_m"]
                        print(f"方法 {method} 复核：{basis}，位置偏差 {review['shift_xy_m']:.2f} 米", flush=True)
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
                    # 旧点没有出现在本帧，不把远候选框写成新证据。到达仍由实时机体位置判断。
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
                # 目标投影使用拍照时的相机，判断到达则用模型返回时的机体位置。
                if hasattr(backend, "_pose_state"):
                    flight_position = backend._pose_state().position
                    step_row["arrival_check_ned"] = list(flight_position)
                previous = tree_regions.get(subgoal_index, near_candidate)
                nearby_reached = (distance(previous[:2], near_candidate[:2])
                                  <= float(navigation_cfg.get("tree_identity_tolerance_m", 5.))
                                  and distance(near_candidate[:2], flight_position[:2])
                                  <= phase_radius)
            if nearby_reached and review_instances and subgoal_index not in reviewed_instances:
                # 首帧就在验收范围内时，下一轮用新 RGB-D 复核后再确认。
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
                feedback = f"已在当前观测位置确认子目标，下一个子目标序号为 {subgoal_index}。"
                record_step(step_row)
                if interactive:
                    print(f"已确认子目标：{current_subgoal.label}", flush=True)
                if subgoal_index >= len(subgoals):
                    route_completed = True
                    termination = "all_subgoals_confirmed"
                    break
                continue
            # 用局部深度约束模型提出的航点。
            coarse_single_flight = False
            stream_tracking = False
            if event_driven:
                tree_task = current_subgoal.goal_type == "above_object" or nearby
                target_words = f"{instruction} {current_subgoal.label}"
                tree_top_task = (
                    current_subgoal.goal_type == "above_object"
                    and any(word in target_words for word in ("树", "乔木", "树冠"))
                )
                tree_phase = None
                tree_range = None
                locked = cached_goal
                # 若旧的短方位点仍在跟踪、但记忆中已有远处树的粗坐标，
                # 丢弃短点，重新按粗飞距离档生成固定世界航点。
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
                        # 首次位置只用于远距离接近；到40米复核时用新RGB-D更新同一目标的位置。
                        if region is None and candidate is not None:
                            region = candidate.tolist()
                            tree_regions[subgoal_index] = region
                            initial_views[subgoal_index] = obs.pose.as_dict()
                            if interactive:
                                print(f"已根据 RGB-D 锁定目标的世界坐标（北、东、下）{region}", flush=True)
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
                                progress(f"40米复核已用当前RGB-D更新目标粗坐标：{region}")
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
                                        print(f"记录树顶粗估：相对机体高 {obs.pose.position[2]-crown[2]:.1f} 米", flush=True)
                        fixed_candidate = region if region is not None else candidate
                        if fixed_candidate is not None:
                            tree_range = distance(fixed_candidate[:2], flight_position[:2])
                            fine_range = phase_radius
                            coarse_phase = tree_range > fine_range and (nearby or subgoal_index not in fine_started)
                            tree_phase = "粗飞行（EGO跟踪临时航点）" if coarse_phase else "精定位"
                            if not coarse_phase and tree_range <= fine_range:
                                navigation_radius_hits.add(subgoal_index)
                            if not nearby and not coarse_phase:
                                locked = goal_manager.acquire(
                                    obs, decision, current_subgoal, subgoal_index, step_idx, reference_xy=identity_reference
                                )
                                verdict = "顶部航点已接受" if locked else goal_manager.last_reason
                                step_row["top_localization"] = verdict
                                progress(verdict)
                            if locked is not None and locked.kind == "visible_top_estimate":
                                wording = instruction if len(subgoals) == 1 else current_subgoal.label
                                if any(term in wording for term in ("正上方", "树顶", "车顶", "伞顶", "顶端")) or current_subgoal.hover_duration_s is not None:
                                    locked.success_radius_m = min(locked.success_radius_m, float(navigation_cfg.get("overhead_stop_tolerance_m", 1.0)))
                            if ego_only and locked is not None and locked.kind == "visible_top_estimate":
                                approach_goals[subgoal_index] = locked
                                tree_phase = "顶部定位通过，直接跟踪最终目标"
                            # 有粗定位树坐标且仍在粗飞阶段时，深度不可靠就直接走粗航点；
                            # 不要退化成五米方位点，否则会绕过 10/40 米分档。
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
                                    tree_phase = "按当前最可信候选短程接近后复核"
                                    progress(f"{tree_phase}，高度变化 {obs.pose.position[2]-view[2]:+.1f} 米")
                            if locked is None:
                                standoff = float(navigation_cfg.get(
                                    "tree_coarse_standoff_m" if coarse_phase else "tree_fine_standoff_m",
                                    20.0 if coarse_phase else 10.0,
                                ))
                                coarse_over_limit = False
                                crown = coarse_crowns.get(subgoal_index)
                                # 记忆中的树提供接近方向，最终树顶仍需近距 RGB-D 确认。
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
                                    # 为本段观察圈生成一个三维航点，由 EGO 连续跟踪。
                                    start = flight_position
                                    radius = (far_range if tree_range > far_range and subgoal_index not in far_reviewed
                                              else fine_range)
                                    # 表面点比物体中心更近。用原有的 1m 余量控制停机，验收仍用指令半径。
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
                                    tree_phase = f"定位待复核，接近到 {radius:g} 米"
                                    if (not (ego_client is not None
                                             and planner_cfg.get("continuous_coarse_tracking", False))
                                            and elevated_view and level_approach
                                            and not nearby and current_subgoal.clearance_m is None):
                                        # 没有 EGO 时才用单帧 RGB-D 把不可见整段拆成短段；
                                        # EGO 模式应接收固定的 40/10 米阶段终点，并连续局部规划，
                                        # 否则这里会把每个阶段再次切成约 5 米的小航点。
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
                                                        tree_phase = "短程平飞后复核" if slope == 0 else ("斜前下方接近后复核" if slope < 0 else "斜前上方接近后复核")
                                                        break
                                                if view is not None:
                                                    break
                                            if view is None:
                                                review_radius.pop(subgoal_index, None)
                                                feedback = "当前视角无法确认平飞、斜下或斜上走廊，悬停复核"
                                                previous = last_corridor_review.get(subgoal_index)
                                                if previous is not None and distance(previous, start) < 1.0:
                                                    termination = "no_observed_approach_after_review"
                                                    feedback = "换视角后仍无可确认的短段，结束本条指令：" + corridor.reason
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
                                    # 航点略放到圈内，实测水平距离进入5米就切换观察。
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
                                    tree_phase = "精定位（向三维观察航点接近）"
                                    step_row["memory_approach"] = {
                                        "target_ned": list(memory_target), "waypoint_ned": list(view),
                                        "horizontal_before_m": remaining,
                                    }
                                elif elevated_view:
                                    fine_started.add(subgoal_index)
                                    feedback = "悬停换相机视角复核树顶；" + goal_manager.last_reason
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
                                    # 按40米/10米阶段生成一次临时粗飞航点，由EGO连续跟踪与避障。
                                    coarse_single_flight = True
                                    coarse_limit = float(navigation_cfg.get("tree_coarse_max_flight_m", 80.0))
                                    coarse_distance = max(0.0, tree_range - standoff)
                                    if subgoal_index in coarse_sent:
                                        view = None
                                        coarse_over_limit = True
                                        goal_manager.last_reason = "该目标已执行过一次粗飞，当前位置仍在精飞范围外"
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
                                            f"单次粗飞距离{coarse_distance:.1f}米超过上限{coarse_limit:.1f}米"
                                        )
                                elif ego_only:
                                    # 只提出观察位置，交给 EGO 决定接近或侧移的路径。
                                    start = obs.pose.position
                                    dx = fixed_candidate[0] - start[0]
                                    dy = fixed_candidate[1] - start[1]
                                    if tree_range > standoff:
                                        fraction = (tree_range - standoff) / tree_range
                                        view = (start[0]+fraction*dx, start[1]+fraction*dy, start[2])
                                    elif tree_range > 0.25:
                                        goal_manager.last_reason = "需要在当前位置复核目标"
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
                                            print(f"锁定粗飞三维航点（北、东、下，米）：{view}", flush=True)
                                    elif memory_step:
                                        progress_range, progress_time = tree_range, time.monotonic()
                                        approach_goals[subgoal_index] = locked
                                        if interactive:
                                            print(f"锁定精飞观察航点 {view}，计划水平接近 {stride:.1f} 米、爬升 {here[2]-target_z:.1f} 米", flush=True)
                                    goal_manager.active = locked
                                    goal_manager.last_reason = (
                                        f"临时粗飞目标{tree_phase}：距树约{tree_range:.1f}米，"
                                        f"朝{standoff:.0f}米观察圈飞行"
                                    )
                                elif coarse_over_limit:
                                    pass
                                elif coarse_phase:
                                    goal_manager.last_reason = "单次粗飞直达观察圈未通过整段深度检查"
                                elif candidate_matches:
                                    # 有目标深度但观察点不可用时，稍后再试精确顶部锚点/视觉安全短步。
                                    goal_manager.last_reason = "固定树目标附近暂未找到通过深度检查的观察点"
                                else:
                                    goal_manager.last_reason = "暂时看不清固定树目标，保留原目标等待新观测"
                        elif ego_only and (decision.grounding or {}).get("target_visible") is True:
                            # 没有可用的物体距离时，只沿目标视线短程接近，不把临时点写成物体位置。
                            view = candidate_approach(obs, decision.grounding, memory.horizontal_fov_deg,
                                                      local_planner, float(cfg.get("safety", {}).get("max_step_m", 5)))
                            if view is not None:
                                locked = LockedGoal(tuple(view), subgoal_index, "bearing_approach", current_subgoal.label,
                                                    step_idx, time.monotonic(), obs.pose.position)
                                approach_goals[subgoal_index] = locked
                                goal_manager.active = locked
                                tree_phase = "仅有方位，短程接近后复核"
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
                        tree_phase = (f"粗飞至 {review_radius[subgoal_index]:g} 米复核"
                                      if subgoal_index in review_radius else "跟踪目标")
                    if locked is not None and locked.kind == "visible_top_estimate":
                        tree_phase = "树顶三维点已锁定，EGO 跟踪最终目标"
                    elif (locked is not None and locked.kind == "ego_approach"
                          and subgoal_index in review_radius):
                        tree_phase = f"粗飞至 {review_radius[subgoal_index]:g} 米复核"
                        if nearby and review_radius[subgoal_index] < phase_radius:
                            tree_phase = (f"接近目标，要求 {phase_radius:g} 米内，"
                                          f"停稳参考距离 {review_radius[subgoal_index]:g} 米")
                    elif locked is not None and locked.kind == "bearing_approach":
                        tree_phase = "仅按方位短程接近，尚无可靠树顶三维点"
                    elif (tree_range is not None
                          and tree_range <= phase_radius):
                        tree_phase = "近距精定位"
                    elif tree_range is not None and tree_range > phase_radius:
                        tree_phase = "粗飞阶段，跟踪临时航点"
                    step_row["tree_phase"] = tree_phase or "未定位"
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
                        mode = "EGO 跟踪已定位树顶"
                    elif locked and locked.kind == "ego_approach":
                        mode = ("EGO 连续跟踪粗飞航点" if planner_cfg.get("continuous_coarse_tracking", False)
                                else "EGO 分段跟踪粗飞航点")
                    elif locked and locked.kind == "bearing_approach":
                        mode = "EGO 跟踪方位短程点"
                    elif coarse_single_flight:
                        mode = "一次直达观察圈"
                    elif tree_range <= phase_radius:
                        mode = "近距精定位"
                    else:
                        mode = "粗飞目标待生成"
                    print(f"{tree_phase}，估计水平距离 {tree_range:.1f} 米，{mode}", flush=True)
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
                        # 远距粗飞只执行一个直线世界航点；EGO细程规划从20米内开始。
                        coarse_distance = distance(obs.pose.position, locked.position)
                        motion = local_planner.plan_to_world(
                            obs, obs.pose, locked.position, max_step_m=coarse_distance
                        )
                        ego_record = {
                            "status": "skipped_for_single_coarse_flight",
                            "reason": "整段由当前RGB-D深度走廊复核；EGO用于20米内精飞",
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
                                # 首次视觉决策可能耗时数秒，规划前刷新实测位姿和深度。
                                with stage("规划前刷新位姿与 RGB-D"):
                                    obs = backend.observe()
                            ego_destination = locked.position
                            stop_stack_watch()
                            with stage(f'等待 EGO 返回轨迹（第 {step_idx} 帧）', announce=not cached_goal):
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
                                    "执行 EGO 轨迹设定点" if valid else "EGO 返回非有限坐标",
                                )
                            elif stream_tracking:
                                # 检查当前轨迹设定点所在走廊，速度命令仅覆盖一个短控制周期。
                                motion = local_planner.plan_to_world(
                                    obs, obs.pose, ego_target.position,
                                    max_step_m=float("inf"), min_step_m=0.05, near_camera_prefix_m=0.4,
                                )
                                if not motion.accepted and "需要新视角" in motion.reason:
                                    here = obs.pose.position
                                    north, east = ego_target.position[0] - here[0], ego_target.position[1] - here[1]
                                    if math.hypot(north, east) >= 0.3:
                                        heading = math.degrees(math.atan2(east, north))
                                        turn = (heading - backend.heading(obs.pose) + 180) % 360 - 180
                                        if abs(turn) >= 15:
                                            backend.stop_tracking()
                                            obs = observe_heading(heading)
                                            memory.update(obs)
                                            # 转向后下一轮提交新位姿，由 EGO 刷新设定点。
                                            motion = SafeMotion(False, None, [], 0, "已转向，等待新视角下的轨迹设定点")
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
                                    f"EGO-Planner轨迹航点经本地深度复核通过；{motion.reason}",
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
                                print(f"悬停等待 EGO 轨迹，已等待 {waited:.1f} 秒", flush=True)
                            if waited >= float(planner_cfg.get("tracking_wait_timeout_s", 12)):
                                termination = "ego_tracking_wait_timeout"
                                break
                            time.sleep(0.2)
                            continue
                        except EGOPlannerRejected as exc:
                            tracking_wait_start = None
                            ego_record = {"status": "rejected", "reason": str(exc)}
                            motion = SafeMotion(False, None, [], 0.0,
                                                f"EGO-Planner 未生成可执行局部航点：{exc}")
                            open_view = isinstance(exc, EGONoLocalCloud) and locked.kind in {
                                "ego_approach", "observation_point"
                            }
                            observation_timeout = (
                                locked.kind == "observation_point"
                                and "fresh feasible trajectory waypoint before timeout" in str(exc)
                            )
                            if not ego_only and (open_view or observation_timeout):
                                # 只在当前帧能验证整条短走廊时使用原观察点方向。
                                fallback = local_planner.plan_to_world(
                                    obs, obs.pose, locked.position,
                                    max_step_m=1.0 if open_view else None,
                                    near_camera_prefix_m=0.4 if stream_tracking else 0.0,
                                )
                                ego_record["observation_fallback"] = fallback.reason
                                if fallback.accepted:
                                    motion = SafeMotion(
                                        True, fallback.target, fallback.trajectory, fallback.clearance_m,
                                        "EGO 暂无航点，朝固定观察点的短步通过当前深度复核",
                                        fallback.pixel_uv,
                                    )
                    else:
                        motion = local_planner.plan_to_world(obs,obs.pose,locked.position)
                    # 最终树顶点在当前画面外时，尝试朝模型定位的可见树冠锚点接近；仍须通过同一深度安全检查。
                    if (ego_client is None and not motion.accepted and locked.kind == "visible_top_estimate"
                            and locked.anchor_position is not None
                            and "需要新视角" in motion.reason):
                        anchor_motion = local_planner.plan_to_world(
                            obs, obs.pose, locked.anchor_position
                        )
                        if anchor_motion.accepted:
                            motion = anchor_motion
                            used_anchor_approach = True
                        else:
                            motion = SafeMotion(
                                False, None, [], anchor_motion.clearance_m,
                                f"树顶目标和可见树冠锚点都无法安全接近：{anchor_motion.reason}",
                                anchor_motion.pixel_uv,
                            )
                else:
                    ego_record = None
                    # 目标已被看见但三维锚点暂时未锁定时，尝试模型指出的短视觉航点；
                    # 每一步仍经过本地深度安全检查，失败时不会强行移动。
                    visible_target = bool(
                        current_subgoal.goal_type == "above_object"
                        and decision.grounding
                        and decision.grounding.get("target_visible") is True
                    )
                    if visible_target and not coarse_single_flight and not ego_only:
                        # 没有可用RGB-D树点时，仍按约5米提出可见目标方向短步，
                        # 但不越过安全规划器的步长、垂直位移和障碍检查。
                        tree_step = float(navigation_cfg.get("tree_step_m", 5.0))
                        max_step = float(cfg.get("safety", {}).get("max_step_m", tree_step))
                        decision.lookahead_m = min(max_step, max(decision.lookahead_m, tree_step))
                        step_row["decision"]["lookahead_m"] = decision.lookahead_m
                        motion = local_planner.plan(obs, obs.pose, decision)
                        if motion.accepted:
                            goal_manager.last_reason = "目标可见但三维锚点未锁定；安全短步获取新视角"
                        else:
                            goal_manager.last_reason = f"目标可见但短视觉航点未通过安全检查：{motion.reason}"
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
                    f"{'EGO 规划' if ego_only else '深度安全检查'}：{'通过' if motion.accepted else '拦截'}；"
                    f"{motion.reason}",
                    flush=True,
                )
            # 被安全检查拒绝时，反馈原因并等待下一轮重新决策。
            if not motion.accepted or motion.target is None:
                if stream_tracking:
                    backend.stop_tracking()
                    time.sleep(0.2)
                goal_manager.invalidate("safety_rejection")
                blocked_streak += 1
                feedback = f"安全检查拒绝候选航点，原因为 {motion.reason}。请选择其他可见方向或获取新观测。"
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
                if subgoal_index not in approach_goals and event_driven and ("新视角" in motion.reason or "截断" in motion.reason):
                    termination = "needs_new_view"
                    break
                if blocked_streak >= int(run_cfg.get("max_blocked_replans", 5)):
                    if event_driven and locked is not None and locked.kind == "fine_memory_approach" and tree_range <= 6.0:
                        continue  # 下一帧按实测位置切换为近处观察。
                    termination = "repeated_safety_rejection"
                    break
                continue

            # 向仿真器发送一个位姿目标，检查实际位移和碰撞结果。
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
                feedback = f"已执行一个短位姿步，新位置为 {actual}。请根据新观测选择下一步。"
                if "memory_approach" in step_row:
                    record = step_row["memory_approach"]
                    after = distance(actual[:2], record["target_ned"][:2])
                    record["horizontal_after_m"] = after
                    feedback = (f"到记忆目标的水平距离从 {record['horizontal_before_m']:.2f} 米变为 "
                                f"{after:.2f} 米，请用新视角复核树顶。")
                    if interactive:
                        print(feedback, flush=True)
                step_row["execution"] = {
                    "status": "tracking_sample_executed" if stream_tracking else "moved_one_setpoint",
                    **exec_info,
                }
                if interactive:
                    print(f"无人机已移动到：{actual}", flush=True)
            else:
                goal_manager.invalidate("execution_failed")
                if getattr(backend, "physical_flight", False) and "actual_position" in exec_info:
                    trajectory.append([float(x) for x in exec_info["actual_position"]])
                collision_count += int(bool(exec_info.get("collision")))
                blocked_streak += 1
                feedback = ("本步未到位或发生碰撞；当前实际位置已记录。请选择其他航点。"
                            if getattr(backend, "physical_flight", False) else
                            "仿真器拒绝移动或报告碰撞，已回滚位置。请选择更短距离或其他航点。")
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
                # 粗飞命令只允许一次；未到点时停止并记录，避免自动重复长距离飞行。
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
        progress("收到 Ctrl+C，正在保存中断记录")
    except Exception as exc:
        termination = "error"
        failure = exc
    # 即使取图或模型调用抛错，也尝试释放场景连接。
    finally:
        stop_stack_watch()
        progress(f'导航结束，终止状态 {termination}', announce=False)
        if session is None:
            if sheet_stage == "cross" and trajectory and getattr(backend, "physical_flight", False):
                try:
                    standalone_pose = _endpoint_pose(backend, trajectory[0])
                except Exception as exc:
                    print(f"未能记录降落前实测位置，水平误差请人工核实：{exc}", flush=True)
            try:
                with stage('关闭导航连接', announce=False):
                    backend.close()
                    if owns_ego:
                        ego_client.close()
            except KeyboardInterrupt as exc:
                if failure is None:
                    termination = "interrupted_during_cleanup"
                    failure = exc
                progress("关闭连接时收到 Ctrl+C")
            except Exception as exc:
                if failure is None:
                    termination = "cleanup_error"
                    failure = exc
                progress(f"关闭导航连接失败：{type(exc).__name__}: {exc}")

    if interactive:
        print(
            f"{'本条指令结束' if session else '交互导航结束'}：子目标完成 {subgoal_index}/{len(subgoals)}，"
            f"导航轮数 {navigation_round}，逐步记录 {len(steps)}，碰撞计数 {collision_count}。",
            flush=True,
        )
    final_position = trajectory[-1] if trajectory else None
    # 只有数据集路线有参考终点；自由路线不伪造基准终点指标。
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
    # 汇总路线进度、轨迹、安全状态、模型用量和逐步日志。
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
            "自由路线没有数据集终点，不计算终点成功率和 SPL。"
            if episode is None
            else "终点坐标仅用于评测，模型提示词只接收指令和在线观测。"
        ),
        "control_note": (
            (f"{sim_cfg.get('name', '直连场景')}使用 EGO-Planner 局部轨迹点、原 RGB-D 深度走廊复核和 AirSim 单航点控制；"
             "loop 每步重新观测；结束时尝试降落，轨迹截至降落前。")
            if ego_client is not None else
            f"{sim_cfg.get('name', '直连场景')}物理飞行，结束时尝试降落；轨迹截至降落前。"
            if getattr(backend, "physical_flight", False) else
            "使用 AirVLN ComputerVision 模式的位姿设定接口，结果属于仿真实验。"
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
        print(f"导航已中断；中断记录已保存到 {output}", flush=True)
        return output
    if failure and not isinstance(failure,ModelBudgetExceeded):
        print(f"失败记录已保存到 {output}",flush=True)
        raise failure
    return output
