"""任务菜单与飞行后验收统一使用仓库中的 V4 任务表。"""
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

    def test_v4_routes_and_postflight_use_the_same_catalog(self):
        for task in range(1, 21):
            with self.subTest(task=task):
                command, number = experiment_sheet.select_task(str(task))
                self.assertEqual(number, f"{task:02d}")
                start, xyz, actor, radius = experiment_row.downtown_task(task, command)
                self.assertEqual(start, "ABCDEFGHIJ"[(task - 1) // 2])
                self.assertEqual(len(xyz), 3)
                self.assertTrue(actor)
                self.assertEqual(radius, 5 if "5 米" in command else 10)

    def test_distance_words_and_order(self):
        from icv_nav.instance_selection import _DISTANCE_WORD, rank_projected_candidates

        choices = [dict(distance_m=d, bearing_error_deg=0) for d in (41, 12, 28)]
        for phrase, expected in (("最近的", 12), ("第一张", 12), ("由近到远第二张", 28), ("最远的", 41)):
            command = f"飞向起飞时机头正前方{phrase}木长椅，到它附近停下。"
            with self.subTest(phrase=phrase):
                self.assertIsNotNone(_DISTANCE_WORD.search(command))
                self.assertEqual(rank_projected_candidates(choices, command)[0]["distance_m"], expected)

    def test_last_task_has_correct_target_and_start(self):
        command, _ = experiment_sheet.select_task("20")
        self.assertEqual(experiment_row.downtown_task(20, command),
                         ("J", [5500, 8000, 138], "light_streetlight_complete12", 5))

    def test_number_and_text_use_bundled_catalog(self):
        command = "飞向起飞时机头正前方离起点最近的第一个垃圾回收箱，到它附近停下"
        self.assertEqual(experiment_sheet.select_task("05"), (command + "。", "05"))
        self.assertEqual(experiment_sheet.select_task(command), (command, "05"))
        self.assertEqual(experiment_sheet.select_task("找树。"), ("找树。", None))

    def test_postflight_checks_command_against_task_number(self):
        command, _ = experiment_sheet.select_task("5")
        self.assertEqual(experiment_row.downtown_task(5, command)[2], "prop_recycle_bin7")
        with self.assertRaises(ValueError):
            experiment_row.downtown_task(6, command)
