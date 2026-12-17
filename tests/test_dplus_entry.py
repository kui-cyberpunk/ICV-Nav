"""Check the Windows menus and D+ result routing without live flights."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from icv_nav import experiment_sheet

ROOT = experiment_sheet.PROJECT_ROOT
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    import experiment_row


class DPlusEntryTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Batch menus require the Windows command shell")
    def test_downtownwest_and_city_menus_keep_each_group_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "run_experiment.bat").write_bytes(
                b"@echo STUB %UAV_TASK_VERSION% %UAV_INSTANCE_METHOD% "
                b"%UAV_EXPERIMENT_STAGE% %UAV_NEAR_APPROACH% %1\r\n"
            )
            menus = [
                ("run_downtownwest.bat", "V4", "ue_ego", {
                    "A": "A formal 0", "B": "B formal 0", "C": "C formal 0",
                    "D-0": "D formal 0", "D": "D formal 1", "D+": "D+ formal 1",
                    "d+": "D+ formal 1", "P": None, "R": None,
                }),
                ("run_cityenviron.bat", "CityV1", "cityenviron_ego", {
                    "A": "A cross 0", "d": "D cross 1", "D-0": None, "R": None,
                }),
            ]
            for name, version, config, groups in menus:
                shutil.copyfile(ROOT / "scripts" / name, folder / "menu.bat")
                for choice, expected in groups.items():
                    with self.subTest(menu=name, choice=choice):
                        result = subprocess.run(
                            ["cmd.exe", "/d", "/c", "menu.bat"], cwd=folder, input=choice + "\n",
                            encoding="utf-8", capture_output=True,
                        )
                        self.assertNotIn(version, result.stdout.partition("STUB")[0])
                        self.assertEqual(result.stderr, "")
                        if expected is None:
                            self.assertEqual(result.returncode, 2)
                            self.assertNotIn("STUB", result.stdout)
                        else:
                            self.assertEqual(result.returncode, 0)
                            self.assertIn(f"STUB {version} {expected} {config}", result.stdout.splitlines())

    def test_downtownwest_dplus_selection_and_formal_export(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(experiment_sheet, "PROJECT_ROOT", Path(tmp) / "project"), \
                patch.object(experiment_row, "ROOT", Path(tmp) / "project"), \
                patch.dict(os.environ, UAV_INSTANCE_METHOD="D+", UAV_EXPERIMENT_STAGE="formal",
                           UAV_NEAR_APPROACH="1", UAV_TASK_VERSION="V4"):
            catalog = Path(tmp) / "project/data/downtownwest.md"
            catalog.parent.mkdir(parents=True)
            catalog.write_text("I=(0,0,138)\n|17|I|0|Find the first bench.|bench|20|C|\n", encoding="utf-8")
            scene = "UE-DowntownWest"
            stage = experiment_sheet.experiment_stage(scene)
            self.assertEqual(stage, "formal")
            command, number = experiment_sheet.select_task("17", scene)
            self.assertEqual((command, number), ("Find the first bench.", "17"))
            record = Path(tmp) / "example.json"
            record.write_text(json.dumps(dict(
                scene_name=scene, experiment_stage=stage, instance_method="D+", task_version="V4",
                sheet_task=number, instruction=command, near_approach_enabled=True, steps=[],
                record_status="finished",
            )), encoding="utf-8")
            row = experiment_row.extract(record)
            self.assertEqual((row["stage"], row["task_version"], row["method"], row["near"],
                              row["task"], row["actor"], row["radius"]),
                             ("formal", "V4", "D+", True, 17, "bench", 5))
