"""Check CityEnviron start poses, image decoding and task geometry offline."""
import json
import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from icv_nav import city_setup
from icv_nav.config import PROJECT_ROOT, load_config
from icv_nav.direct_backend import AirSimDirectBackend
from icv_nav.experiment_sheet import city_tasks
from icv_nav.types import PoseState


def test_city_catalog_and_independent_geometry():
    tasks = city_tasks()
    assert list(tasks) == [f"{i:02d}" for i in range(1, 13)]
    truth = json.loads((PROJECT_ROOT / "configs/cityenviron_truth.json").read_text(encoding="utf8"))
    actors = {a["actor"]: a for a in truth["actors"]}
    assert len(truth["tasks"]) == 12
    for i, row in enumerate(truth["tasks"]):
        t = tasks[row["id"]]
        assert set(t) == {"id", "cmd", "start", "ned", "yaw"}
        assert t["start"] == row["start"] == "ABCDEF"[i // 2]
        assert t["cmd"] == row["cmd"] and t["yaw"] % 10 == 0
        if i % 2:
            prev = tasks[f"{i:02d}"]
            assert t["ned"] == prev["ned"] and t["yaw"] == prev["yaw"]
        target = actors[row["actor"]]
        candidates = []
        for a in actors.values():
            if a["category"] == target["category"]:
                n, e = a["x"] - t["ned"][0], a["y"] - t["ned"][1]
                delta = (math.degrees(math.atan2(e,n)) - t["yaw"] + 180) % 360 - 180
                if abs(delta) <= 15:
                    candidates.append((math.hypot(n, e), a["actor"]))
        dist, selected = sorted(candidates)[1 if i < 6 and i % 2 else 0]
        assert selected == row["actor"] and 10 < dist <= 45
        assert row["radius"] == (5 if i >= 6 and i % 2 else 10)
        assert (row["radius"] == 5) == ("5 m" in t["cmd"])


def test_place_start_before_flight(monkeypatch):
    fake = MagicMock()
    fake.client.isApiControlEnabled.return_value = False
    fake.airsim.LandedState.Landed = 0
    fake.client.getMultirotorState.return_value.landed_state = 0
    cfg = load_config(PROJECT_ROOT / "configs/cityenviron_ego.yaml")["simulator"]
    t = city_tasks()["06"]
    fake._pose_state.return_value = PoseState(tuple(t["ned"]), (0., 0., 0., 1.))
    fake.heading.return_value = t["yaw"] + 360
    monkeypatch.setattr(city_setup, "create_backend", lambda _: fake)
    monkeypatch.setattr(city_setup.time, "sleep", lambda _: None)
    pose = city_setup.place_start(cfg, "06")
    assert pose["ned"] == t["ned"] and pose["start"] == t["start"]
    fake.client.simSetVehiclePose.assert_called_once()
    fake.client.reset.assert_called_once()
    fake.prepare_navigation.assert_not_called()
    fake.heading.return_value += 40
    with pytest.raises(RuntimeError, match="pose error"):
        city_setup.place_start(cfg, "06")
    fake.client.simListSceneObjects.return_value = []
    with pytest.raises(RuntimeError, match="not reset"):
        city_setup.place_start(cfg, "06")
    assert fake.client.reset.call_count == 2


@pytest.mark.parametrize("bgr,expected", [(False,[5,10,30]), (True,[30,10,5])])
def test_scene_order_and_cached_rgb(bgr, expected):
    b = AirSimDirectBackend({"scene_bgr": bgr})
    b.airsim = MagicMock()
    b.airsim.list_to_2d_float_array.return_value = np.ones((1,1))
    b._pose_state = lambda: PoseState((0,0,0),(0,0,0,1))
    depth = MagicMock(height=1, width=1)
    rgb = SimpleNamespace(height=1, width=1, image_data_uint8=bytes([5,10,30]))
    assert b._observation(depth,rgb).rgb[0,0].tolist() == expected
    assert b._observation(depth).rgb[0,0].tolist() == expected


@pytest.mark.parametrize("control,reset", [(False,True), (True,False), (True,True)])
def test_reset_only_for_city_experiment_owner(control, reset):
    b = AirSimDirectBackend({"reset_after_experiment": reset})
    client = b.client = MagicMock()
    b.airsim = MagicMock()
    b._control = control
    client.getMultirotorState.return_value.landed_state = b.airsim.LandedState.Landed
    b.close()
    assert client.reset.call_count == int(control and reset)
    assert client.landAsync.call_count == int(control)
