"""Verify that task selection and post-flight evaluation share the DowntownWest catalog."""
import os
import sys
import unittest
from unittest.mock import patch

from icv_nav import experiment_sheet

with patch.object(sys, "path", [str(experiment_sheet.PROJECT_ROOT / "scripts"), *sys.path]):
    import experiment_row


class TaskCatalogTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, UAV_INSTANCE_METHOD="D", UAV_TASK_VERSION="V4")
        env.start()
        self.addCleanup(env.stop)

    def test_downtownwest_routes_and_postflight_use_the_same_catalog(self):
        for task in range(1, 21):
            with self.subTest(task=task):
                command, number = experiment_sheet.select_task(str(task))
                self.assertEqual(number, f"{task:02d}")
                start, xyz, actor, radius = experiment_row.downtown_task(task, command)
                self.assertEqual(start, "ABCDEFGHIJ"[(task - 1) // 2])
                self.assertEqual(len(xyz), 3)
                self.assertTrue(actor)
                self.assertEqual(radius, 5 if "5 m" in command else 10)

    def test_distance_words_and_order(self):
        from icv_nav.instance_selection import _DISTANCE_WORD, rank_projected_candidates

        choices = [dict(distance_m=d, bearing_error_deg=0) for d in (41, 12, 28)]
        for phrase, expected in (("nearest", 12), ("first", 12), ("second", 28), ("farthest", 41)):
            command = f"Fly to the {phrase} wooden bench straight ahead, counting from the takeoff point, and stop nearby."
            with self.subTest(phrase=phrase):
                self.assertIsNotNone(_DISTANCE_WORD.search(command))
                self.assertEqual(rank_projected_candidates(choices, command)[0]["distance_m"], expected)

    def test_last_task_has_correct_target_and_start(self):
        command, _ = experiment_sheet.select_task("20")
        self.assertEqual(experiment_row.downtown_task(20, command),
                         ("J", [5500, 8000, 138], "light_streetlight_complete12", 5))

    def test_both_catalogs_preserve_visual_intent_and_ordinal(self):
        from icv_nav.instance_selection import rank_projected_candidates
        from icv_nav.motion import split_motion

        # The farther object is closer to the optical axis.
        choices = [dict(distance_m=30, bearing_error_deg=2), dict(distance_m=15, bearing_error_deg=8)]
        city = experiment_sheet.city_tasks()
        for suite, count, second_tasks in (
            ("V4", 20, {2, 6, 8, 10, 12, 16, 18}),
            ("CityV1", 12, {2, 4, 6}),
        ):
            for task in range(1, count + 1):
                with self.subTest(suite=suite, task=task):
                    key = f"{task:02d}"
                    if suite == "V4":
                        command = experiment_sheet.select_task(key)[0]
                    else:
                        command = city[key]["cmd"]
                        truth, _ = experiment_row.city_task(task, command.removesuffix("."))
                        self.assertEqual(truth["cmd"], command)
                    self.assertIsNone(split_motion(command))
                    ranked = rank_projected_candidates(choices, command)
                    self.assertEqual(ranked[0]["distance_m"], 30 if task in second_tasks else 15)

    def test_number_and_text_use_bundled_catalog(self):
        command = "Fly to the first recycling bin straight ahead, counting from the takeoff point, and stop nearby"
        self.assertEqual(experiment_sheet.select_task("05"), (command + ".", "05"))
        self.assertEqual(experiment_sheet.select_task(command), (command, "05"))
        self.assertEqual(experiment_sheet.select_task("Find a tree."), ("Find a tree.", None))

    def test_postflight_checks_command_against_task_number(self):
        command, _ = experiment_sheet.select_task("5")
        self.assertEqual(experiment_row.downtown_task(5, command)[2], "prop_recycle_bin7")
        with self.assertRaises(ValueError):
            experiment_row.downtown_task(6, command)
