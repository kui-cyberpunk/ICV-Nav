"""Exercise CityEnviron task selection, start poses and single-flight sessions with mock clients."""
import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from icv_nav import cli, experiment_sheet, loop


@pytest.fixture
def city(tmp_path, monkeypatch):
    monkeypatch.setenv("UAV_TASK_VERSION", "CityV1")
    monkeypatch.setenv("UAV_INSTANCE_METHOD", "D")
    monkeypatch.setenv("UAV_EXPERIMENT_STAGE", "cross")
    monkeypatch.setattr(experiment_sheet, "PROJECT_ROOT", tmp_path)
    cmd = "Fly to the second streetlight straight ahead, counting from the takeoff point, and stop nearby."
    (tmp_path / "data").mkdir()
    (tmp_path / "data/cityenviron.md").write_text(
        "| ID | Start | Yaw | Instruction | Start NED (m) |\n"
        "| --- | --- | ---: | --- | --- |\n"
        f"| 01 | A | 0 | {cmd} | [5, 10, 0] |\n"
        f"| 12 | F | 20 | {cmd} | [15, 20, 0] |\n", encoding="utf-8")
    cfg = dict(simulator=dict(name="CityEnviron", takeoff_before_planning=True, takeoff_height_m=3),
               planner=dict(backend="ego"), results_dir=tmp_path)
    monkeypatch.setattr(sys, "argv", ["cli", "interactive", "--max-steps", "10"])
    monkeypatch.setattr(cli, "load_config", lambda _: cfg)
    monkeypatch.setattr(cli, "dotenv_values", lambda _: {})
    monkeypatch.setattr(cli, "EGOPlannerClient", MagicMock())
    place = MagicMock(return_value={"yaw": 20, "ned": [15, 20, 0]})
    monkeypatch.setitem(sys.modules, "icv_nav.city_setup", SimpleNamespace(place_start=place))
    return SimpleNamespace(cfg=cfg, place=place, cmd=cmd)


def test_city_number_selects_one_start_for_identical_commands(city, monkeypatch):
    select = experiment_sheet.select_task
    assert select("1", "CityEnviron") == (city.cmd, "01")
    monkeypatch.setattr("builtins.input", MagicMock(side_effect=["13", "12"]))
    assert select(city.cmd, "CityEnviron") == (city.cmd, "12")
    monkeypatch.setenv("UAV_TASK_VERSION", "V4")
    assert select(city.cmd, "CityEnviron") == (city.cmd, None)
    monkeypatch.setenv("UAV_TASK_VERSION", "CityV1")
    monkeypatch.delenv("UAV_INSTANCE_METHOD")
    assert select("take off", "CityEnviron") == ("take off", None)


@pytest.mark.parametrize("method,answer", [("A", "y"), ("D", "y"), ("D", "yes")])
def test_city_placement_precedes_session_and_no_second_prompt(city, method, answer, monkeypatch, tmp_path):
    monkeypatch.setenv("UAV_INSTANCE_METHOD", method)
    prompts = MagicMock(side_effect=["12", answer])
    monkeypatch.setattr("builtins.input", prompts)
    backend = MagicMock()
    backend.prepare_navigation.return_value = [15, 20, 0]
    backend._pose_state.return_value.position = [20, 22, -3]
    monkeypatch.setattr(loop, "create_backend", lambda _: backend)
    result = tmp_path / "flight.json"
    export = MagicMock()
    monkeypatch.setattr(experiment_sheet, "export_result", export)

    def navigate(cfg, scene, command, episode, steps, config, session):
        city.place.assert_called_once_with(city.cfg["simulator"], "12")
        assert cfg["sheet_task"] == "12" and steps == 10
        assert command == city.cmd.removesuffix(".")
        assert "ned" not in cfg and "yaw" not in cfg
        result.write_text(json.dumps(dict(vlm={"request_attempts": 0}, termination="finished",
                                          collision_count=0)), encoding="utf-8")
        cfg["sheet_exports"].append(result)
        return result

    monkeypatch.setattr(loop, "_run_navigation", navigate)
    assert cli.main() == 0
    assert prompts.call_count == 2 and "01-12" in prompts.call_args_list[0].args[0]
    backend.reset.assert_not_called()
    backend.prepare_navigation.assert_called_once()
    backend.close.assert_called_once()
    export.assert_called_once_with(result)
    assert json.loads(result.read_text(encoding="utf-8"))["evaluation_pose"]["end_ned_m"] == [20, 22, -3]
    log = next(tmp_path.glob("interactive_session*.jsonl"))
    entries = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    events = [e["event"] for e in entries]
    idx = events.index("city_start_verified")
    assert events.index("ego_connected") < idx < events.index("navigation_started")
    assert entries[idx]["pose"] == city.place.return_value


def test_city_cancel_does_not_reposition(city, monkeypatch):
    monkeypatch.setattr("builtins.input", MagicMock(side_effect=["01", "n"]))
    run = MagicMock()
    monkeypatch.setattr(cli, "run_flight_session", run)
    assert cli.main() == 0
    city.place.assert_not_called()
    run.assert_not_called()
