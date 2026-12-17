"""Check the order of CLI prompts and the EGO handshake with mocked dependencies."""
from concurrent.futures import CancelledError
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

from icv_nav import cli
from icv_nav.config import PROJECT_ROOT, load_config
from icv_nav.ego_planner_client import EGOBridgeError


class CliStartupTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.cfg = load_config(PROJECT_ROOT / "configs/ue_ego.yaml")
        self.cfg["results_dir"] = self.folder
        stack.enter_context(patch("sys.argv", ["cli", "interactive"]))
        stack.enter_context(patch.dict(os.environ, UAV_INSTANCE_METHOD=""))
        stack.enter_context(patch.object(cli, "load_config", return_value=self.cfg))
        stack.enter_context(patch.object(cli, "dotenv_values", return_value={}))
        self.client = stack.enter_context(patch.object(cli, "EGOPlannerClient")).return_value
        self.fly = stack.enter_context(patch.object(cli, "run_flight_session", return_value=None))
        self.single = stack.enter_context(patch.object(cli, "run_instruction", return_value=None))
        self.console = stack.enter_context(redirect_stdout(StringIO()))
        stack.enter_context(redirect_stderr(self.console))

    def events(self):
        log = next(self.folder.glob("interactive_session_*.jsonl"))
        return [json.loads(line)["event"] for line in log.read_text(encoding="utf8").splitlines()]

    def test_both_inputs_available_before_connection_finishes(self):
        started, confirmed = Event(), Event()

        def connect(*, cancel_event):
            started.set()
            if not confirmed.wait(3):
                raise AssertionError("The EGO handshake blocked user input")

        def answer(prompt):
            self.assertTrue(started.wait(3))
            self.fly.assert_not_called()
            if "number" in prompt.lower():
                return "09"
            confirmed.set()
            return "y"

        self.client.connect.side_effect = connect
        with patch.dict(os.environ, UAV_INSTANCE_METHOD="C"), patch("builtins.input", side_effect=answer), \
                patch("icv_nav.experiment_sheet.select_task", return_value=("Test instruction", "09")):
            self.assertEqual(cli.main(), 0)
        self.client.connect.assert_called_once()
        self.assertIs(self.fly.call_args.kwargs["ego_client"], self.client)
        self.assertEqual(self.fly.call_args.args[0]["sheet_task"], "09")
        events = self.events()
        self.assertLess(events.index("waiting_for_start_confirmation"), events.index("ego_connected"))
        self.assertLess(events.index("ego_connected"), events.index("navigation_started"))
        self.client.close.assert_called_once()

    def test_cancel_stops_pending_connection_before_close(self):
        started, stopped = Event(), Event()

        def connect(*, cancel_event):
            started.set()
            if cancel_event.wait(3):
                stopped.set()
                raise CancelledError()

        self.client.connect.side_effect = connect
        self.client.close.side_effect = lambda: self.assertTrue(stopped.is_set())
        with patch("builtins.input", side_effect=lambda p: "take off" if "route" in p.lower() and started.wait(3) else "n"):
            self.assertEqual(cli.main(), 0)
        self.fly.assert_not_called()
        self.client.close.assert_called_once()
        self.assertIn("start_cancelled", self.events())
        self.assertNotIn("ego_connected", self.events())

    def test_failed_handshake_never_starts_navigation(self):
        self.client.connect.side_effect = EGOBridgeError("Mock handshake failed")
        with patch("builtins.input", side_effect=["take off", "y"]):
            self.assertEqual(cli.main(), 2)
        self.assertIn("Mock handshake failed", self.console.getvalue())
        self.assertIn("session_failed", self.events())
        self.fly.assert_not_called()
        self.client.close.assert_called_once()

    def test_depth_backend_has_no_ego_connection(self):
        self.cfg["planner"]["backend"] = "depth"
        with patch("builtins.input", side_effect=["Test route", "y"]):
            self.assertEqual(cli.main(), 0)
        self.single.assert_called_once()
        self.client.connect.assert_not_called()
        self.assertNotIn("ego_connect_started", self.events())
