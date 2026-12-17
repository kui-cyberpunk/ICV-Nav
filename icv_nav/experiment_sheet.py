"""Resolve a benchmark instruction locally. Only its text goes to the navigator."""
import json
import os
import subprocess
import sys

from .config import PROJECT_ROOT


def experiment_stage(scene_name):
    method = os.getenv("UAV_INSTANCE_METHOD")
    if scene_name == "CityEnviron":
        if os.getenv("UAV_TASK_VERSION") == "CityV1" and method in {"A", "D"}:
            return "cross"
    elif scene_name in {None, "UE-DowntownWest"} and method in {"A", "B", "C", "D", "D+"}:
        return "formal"


def is_city_experiment(scene_name):
    return experiment_stage(scene_name) == "cross"


def _task_rows(filename):
    """Both catalogs start each task row with its numeric ID, start, yaw and instruction."""
    catalog = PROJECT_ROOT / "data" / filename
    for line in catalog.read_text(encoding="utf-8-sig").splitlines():
        if line.startswith("|"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if cells[0].isdigit():
                yield cells


def city_tasks():
    return {
        key: dict(id=key, cmd=cmd, start=start, yaw=int(yaw), ned=json.loads(ned))
        for key, start, yaw, cmd, ned in _task_rows("cityenviron_v1.md")
    }


def select_task(text, scene_name=None):
    stage = experiment_stage(scene_name)
    if not stage:
        return text, None
    if stage == "cross":
        tasks = city_tasks()
        key = text.strip().zfill(2)
        while key not in tasks:
            key = input("Enter a CityEnviron task number (01-12): ").strip().zfill(2)
        task = tasks[key]
        print(f"CityEnviron task {key} (start {task['start']}, yaw {task['yaw']:g} deg) | {task['cmd']}")
        return task["cmd"], key
    tasks = {row[0]: row[3] for row in _task_rows("downtownwest_v4.md")}
    key = text.strip().zfill(2)
    if key in tasks:
        print(f"DowntownWest V4 task {key} | {tasks[key]}")
        return tasks[key], key
    normalize = lambda s: s.strip().rstrip(".!").strip()
    matches = [key for key, command in tasks.items() if normalize(command) == normalize(text)]
    if len(matches) == 1:
        return text, matches[0]
    if matches:
        while True:
            key = input(f"Multiple starts match. Enter a task number ({' / '.join(matches)}): ").strip().zfill(2)
            if key in matches:
                return text, key
    return text, None


def export_result(path):
    """Save the post-flight assessment separately from the raw flight record."""
    script = PROJECT_ROOT / "scripts" / "experiment_row.py"
    result = subprocess.run([sys.executable, "-X", "utf8", str(script), str(path.resolve())],
                            stdout=subprocess.PIPE, check=False)
    if result.returncode:
        print(f"Evaluation failed. Flight record saved at {path}", flush=True)
        return
    out = path.with_suffix(".evidence") / "evaluation.json"
    out.write_bytes(result.stdout)
    print(f"Evaluation saved at {out}", flush=True)
