"""Evaluate a completed flight against the annotated target and return a JSON row."""
import csv
import json
import math
from pathlib import Path
import re
import sys

from selection_evidence import evaluate

ROOT = Path(__file__).resolve().parents[1]
DOWNTOWN = "UE-DowntownWest"


def downtown_task(task, instruction):
    catalog = ROOT / "data/downtownwest_v4.md"
    text = catalog.read_text(encoding="utf-8-sig")
    row = next(line for line in text.splitlines() if line.startswith(f"|{task:02d}|"))
    _, start, _, command, actor, _, kind = row.strip("|").split("|")
    if command.strip().rstrip(".! ") != instruction.strip().rstrip(".! "):
        raise ValueError("DowntownWest instruction does not match the task number.")
    starts = dict(re.findall(r"([A-Z])=\(([^)]+)\)", text))
    xyz = [float(n) for n in starts[start].split(",")]
    return start, xyz, actor, {"N": 10, "C": 5}[kind]


def city_task(task, instruction):
    path = ROOT / "configs/cityenviron_truth.json"
    truth = json.loads(path.read_text(encoding="utf-8-sig"))
    row = next((r for r in truth["tasks"] if int(r["id"]) == task), None)
    if not row or row["cmd"].strip().rstrip(".! ") != instruction.strip().rstrip(".! "):
        raise ValueError("CityEnviron instruction does not match the task number.")
    return row, (path, {a["actor"]: a for a in truth["actors"]})


def stop_reason(run):
    if run["record_status"] == "interrupted":
        return "interrupted"
    error = run.get("error") or {}
    if error.get("type") in {"EGOBridgeError", "ConnectionError", "TimeoutError"} or (
        error.get("type") == "VLMError" and
        re.search(r"APIConnectionError|APITimeoutError", error.get("message", ""))
    ):
        return "infrastructure_failure"
    return "completed" if run.get("route_completed") else "navigation_failure"


def last_review(run):
    reviews = run.get("instance_reviews") or []
    review = reviews[-1] if reviews else {}
    decision = review.get("review_decision")
    matched = review.get("memory_matched")
    offset = review.get("memory_offset_m")
    if run["instance_method"] == "C" and reviews:
        if matched is not None:
            decision = "blind_memory_keep" if matched else "blind_memory_unmatched"
        step = next((s for s in run["steps"] if s["step"] == review["step"]), {})
        ranked = step.get("instance_selection", {}).get("ranked", [])
        # In method C, an unmatched selection can differ from the closest candidate to the previous point.
        offset = min((math.dist(c["ned"][:2], review["previous_ned"][:2]) for c in ranked),
                     default=None)
    return dict(reviews=len(reviews), decision=decision,
                matched={True: "yes", False: "no", None: None}[matched],
                offset_m=offset, shift_m=review.get("shift_xy_m"),
                bearing_gap=review.get("bearing_gap_deg"), distance_gap=review.get("distance_gap_m"),
                candidates=review.get("candidate_count"))


def extract(path):
    path = Path(path).resolve()
    run = json.loads(path.read_text(encoding="utf-8-sig"))
    method = run.get("instance_method")
    if method not in {"A", "B", "C", "D", "D+"} or run.get("record_status") not in {"finished", "failed", "interrupted"}:
        raise ValueError("Select a finished, failed or interrupted experiment log.")
    scene, instruction = run["scene_name"], run["instruction"]
    near = run.get("near_approach_enabled")
    if near is None:
        near = next((s["near_approach_enabled"] for s in run["steps"] if "near_approach_enabled" in s), None)
    stage = "formal" if scene == DOWNTOWN else "cross"
    task = int(run["sheet_task"]) if run.get("sheet_task") else None
    version = run.get("task_version")
    start = xyz = actor = radius = error = north = east = None
    city_bounds = None
    if scene == DOWNTOWN:
        if task is None or version != "V4" or run.get("experiment_stage") != "formal":
            raise ValueError("Select a DowntownWest V4 experiment log.")
        start, xyz, actor, radius = downtown_task(task, instruction)
    elif scene == "CityEnviron" and version == "CityV1":
        if method not in {"A", "D"} or (method == "D" and near is False):
            raise ValueError("Select a CityEnviron A or D flight.")
        entry, city_bounds = city_task(task, instruction)
        start, actor, radius = entry["start"], entry["actor"], entry["radius"]
    pose = run.get("evaluation_pose")
    if pose:
        takeoff, end = pose["takeoff_ned_m"], pose["end_ned_m"]
        north, east = end[0] - takeoff[0], end[1] - takeoff[1]
        if city_bounds:
            # Both positions already use CityEnviron world NED. Do not subtract the start again.
            center = city_bounds[1][actor]
            error = math.dist(end[:2], [center["x"], center["y"]])
        elif actor:
            with (ROOT / "configs/downtownwest_centers.csv").open(encoding="utf-8-sig") as f:
                center = next(c for c in csv.DictReader(f) if c["actor"] == actor)
            error = math.hypot(north - (float(center["x_cm"]) - xyz[0]) / 100,
                               east - (float(center["y_cm"]) - xyz[1]) / 100)

    folder = path.with_suffix(".evidence")
    evidence_file = folder / "selection.json"
    if evidence_file.exists():
        evidence = json.loads(evidence_file.read_text(encoding="utf-8-sig"))
    else:
        folder.mkdir(exist_ok=True)
        evidence = evaluate(run, xyz, actor, folder, city_bounds=city_bounds)
        evidence_file.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")

    vlm = run.get("vlm") or {}
    events = vlm.get("request_events")
    def count(purpose):
        return sum(e["purpose"] == purpose for e in events) if events is not None else None

    stamp = re.search(r"(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})(?:_\d+)?$", path.stem)
    collisions = run.get("collision_count")
    # A tracking exception can precede the step counter. Preserve the log and avoid counting twice.
    if city_bounds and (run.get("error") or {}).get("message", "").startswith("Trajectory tracking collision: "):
        collisions = max(1, collisions or 0)
    row = dict(stage=stage, task=task, task_version=version, method=method, near=near, scene=scene,
               instance_pipeline_active=run.get("instance_pipeline_active"),
               instruction=instruction, start=start, actor=actor, radius=radius, error_m=error,
               collisions=collisions,
               reported={True: "completed", False: "incomplete", None: None}[run.get("route_completed")],
               reason=stop_reason(run), vision=count("visual_decision"), route=count("route_decomposition"),
               requests=vlm.get("request_attempts", len(events) if events is not None else None),
               elapsed_s=run["sheet_elapsed_s"] if run.get("sheet_elapsed_s") is not None else run.get("elapsed_s"),
               length_m=run.get("travelled_distance_m"), path=str(path), run_id=path.stem,
               timestamp=stamp.expand(r"\1-\2-\3 \4:\5:\6") if stamp else None,
               end_n=north, end_e=east, termination=run.get("termination"), **last_review(run))
    for prefix, name in (("first", "first"), ("last", "final")):
        item = evidence.get(name, {})
        label = item.get("actor") if actor else None
        row[prefix + "_actor"] = label
        row[prefix] = ("correct" if label == actor else "incorrect") if label else "unverified"
        row[prefix + "_error"] = item.get("offset_m") if actor else None
        row[prefix + "_image"] = item.get("image")
    return row


if __name__ == "__main__":
    print(json.dumps(extract(sys.argv[1]), ensure_ascii=False))
