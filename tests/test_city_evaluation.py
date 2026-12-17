"""Evaluate synthetic transfer logs and object annotations in temporary directories."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    import experiment_row


class CityEvaluationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        project = patch.object(experiment_row, "ROOT", root)
        project.start()
        self.addCleanup(project.stop)
        self.truth = root / "configs/cityenviron_truth.json"
        self.truth.parent.mkdir()
        self.truth.write_text(json.dumps({
            "tasks": [dict(id="04", start="B", cmd="Find the second light.", actor="lamp2", radius=5)],
            "actors": [dict(actor=name, category="streetlight", x=x, y=-23, z=-4,
                            ex=.4, ey=.4, ez=2) for name, x in (("lamp1", 30), ("lamp2", 45))],
        }), encoding="utf-8")
        self.path = root / "cityenviron_interactive_20261216_120130_843201.json"
        self.run = dict(scene_name="CityEnviron", task_version="CityV1", sheet_task="04",
                        instruction="Find the second light", instance_method="D", near_approach_enabled=True,
                        evaluation_pose=dict(takeoff_ned_m=[20, -21, 1], end_ned_m=[42, -19, -2]),
                        steps=[], collision_count=0, record_status="finished", route_completed=True)

    def extract(self):
        self.path.write_text(json.dumps(self.run), encoding="utf-8")
        return experiment_row.extract(self.path)

    def test_world_ned_and_corrected_selection(self):
        image = self.path.with_suffix(".png")
        Image.new("RGB", (32, 32)).save(image)
        self.run["steps"] = [
            dict(step=i, rgb_path=str(image), decision={},
                 instance_selection=dict(selected_ned=[x, -23, -4], sample_uv=[.5, .5]))
            for i, x in enumerate((30, 45.25))]
        row = self.extract()
        self.assertEqual((row["stage"], row["task"], row["start"], row["actor"]),
                         ("cross", 4, "B", "lamp2"))
        self.assertEqual((row["end_n"], row["end_e"], row["error_m"], row["radius"]), (22, 2, 5, 5))
        self.assertEqual((row["first"], row["last"], row["first_error"], row["last_error"]),
                         ("incorrect", "correct", 15, .25))
        self.assertEqual(row["first_actor"], "lamp1")
        self.assertTrue(Path(row["last_image"]).is_file())
        ev = json.loads((self.path.with_suffix(".evidence") / "selection.json").read_text(encoding="utf-8"))
        self.assertEqual(ev["bounds_sha256"], hashlib.sha256(self.truth.read_bytes()).hexdigest())
        self.assertEqual(ev["evaluation_start_ned_m"], [20, -21, 1])
        self.assertEqual(self.extract(), row)

    def test_tracking_error_does_not_double_count(self):
        self.run.update(instance_method="A", near_approach_enabled=False, record_status="failed",
                        route_completed=False, error={"message": "Trajectory tracking collision: lamp2"})
        self.assertEqual(self.extract()["collisions"], 1)
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8"))["collision_count"], 0)
        self.run["collision_count"] = 2
        self.assertEqual(self.extract()["collisions"], 2)

    def test_interrupted_without_endpoint(self):
        self.run.pop("evaluation_pose")
        self.run.update(record_status="interrupted", route_completed=False)
        row = self.extract()
        self.assertEqual((row["reason"], row["error_m"], row["last"]), ("interrupted", None, "unverified"))

    def test_wrong_instruction_rejected(self):
        self.run["instruction"] = "Find the first light"
        with self.assertRaisesRegex(ValueError, "instruction does not match the task"):
            self.extract()

    def test_unversioned_city_flight_has_no_benchmark_target(self):
        self.run.pop("task_version")
        self.run.pop("sheet_task")
        self.run["error"] = {"message": "Trajectory tracking collision: lamp1"}
        row = self.extract()
        self.assertEqual((row["actor"], row["error_m"], row["collisions"]), (None, None, 0))
