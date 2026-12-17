"""Verify automatic experiment shutdown and interactive free flight using mocks."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from icv_nav import loop


class ExperimentExitTests(unittest.TestCase):
    def test_experiment_exports_then_closes_and_free_flight_waits(self):
        for stage in ("formal", "cross", ""):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as tmp:
                result = Path(tmp) / "record.json"
                result.write_text(json.dumps({"vlm": {"request_attempts": 2},
                                              "termination": "finished", "collision_count": 0}))
                events = []
                backend = MagicMock()
                backend.close.side_effect = lambda: events.append("close")

                def navigate(cfg, *args, **kwargs):
                    if stage:
                        cfg["sheet_exports"].append(result)
                    return result

                with patch.dict(os.environ, UAV_EXPERIMENT_STAGE=stage, UAV_INSTANCE_METHOD="D" if stage else ""), \
                        patch.object(loop, "create_backend", return_value=backend), \
                        patch.object(loop, "_run_navigation", side_effect=navigate), \
                        patch.object(loop, "record_endpoint", side_effect=lambda *args: events.append("endpoint")), \
                        patch("icv_nav.experiment_sheet.export_result", side_effect=lambda path: events.append("export")), \
                        patch("builtins.input", return_value="land") as ask:
                    output = loop.run_flight_session({"simulator": {}}, 11, "Fly near the tree", 10, ego_client=MagicMock())
                self.assertEqual(result, output)
                if stage:
                    ask.assert_not_called()
                    self.assertEqual(events, ["endpoint", "export", "close"])
                else:
                    ask.assert_called_once()
                    self.assertEqual(events, ["close"])
