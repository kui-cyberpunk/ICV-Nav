"""Check public post-flight scoring with a local synthetic record."""
import json
from icv_nav import experiment_sheet


def test_downtownwest_json_export(tmp_path, monkeypatch):
    monkeypatch.setenv("UAV_INSTANCE_METHOD", "D")
    monkeypatch.setenv("UAV_TASK_VERSION", "V4")
    command, task = experiment_sheet.select_task("01", "UE-DowntownWest")
    path = tmp_path / "flight.json"
    path.write_text(json.dumps(dict(
        scene_name="UE-DowntownWest", experiment_stage="formal", instance_method="D",
        task_version="V4", sheet_task=task, instruction=command, near_approach_enabled=True,
        steps=[], record_status="finished", collision_count=0,
        evaluation_pose=dict(takeoff_ned_m=[0, 0, 0], end_ned_m=[0, 0, -3])
    )), encoding="utf-8")
    raw = path.read_bytes()
    experiment_sheet.export_result(path)
    row = json.loads((tmp_path / "flight.evidence/evaluation.json").read_text("utf-8"))
    assert (row["task"], row["method"], row["stage"]) == (1, "D", "formal")
    assert row["error_m"] > 0
    assert path.read_bytes() == raw
