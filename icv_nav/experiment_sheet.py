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


def city_tasks():
    catalog = PROJECT_ROOT / "configs/cityenviron_tasks.json"
    return {task["id"]: task for task in json.loads(catalog.read_text(encoding="utf-8-sig"))["tasks"]}


def select_task(text, scene_name=None):
    stage = experiment_stage(scene_name)
    if not stage:
        return text, None
    if stage == "cross":
        tasks = city_tasks()
        key = text.strip().zfill(2)
        while key not in tasks:
            key = input("请按 CityEnviron 任务表输入编号 01–12：").strip().zfill(2)
        task = tasks[key]
        print(f"CityEnviron 任务 {key}（起点 {task['start']}，Yaw {task['yaw']:g}°）：{task['cmd']}")
        return task["cmd"], key
    catalog = PROJECT_ROOT / "data/DowntownWest_20条导航任务_V4.md"
    rows = catalog.read_text(encoding="utf-8-sig").splitlines()
    tasks = {}
    for row in rows:
        cells = row.strip("|").split("|")
        if len(cells) == 7 and cells[0].isdigit():
            tasks[cells[0]] = cells[3]
    key = text.strip().zfill(2)
    if key in tasks:
        print(f"V4 实验任务 {key}：{tasks[key]}")
        return tasks[key], key
    normalize = lambda s: s.strip().rstrip("。.!！").strip()
    matches = [key for key, command in tasks.items() if normalize(command) == normalize(text)]
    if len(matches) == 1:
        return text, matches[0]
    if matches:
        while True:
            key = input(f"这条指令对应多个起点，请输入任务编号（{' / '.join(matches)}）：").strip().zfill(2)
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
