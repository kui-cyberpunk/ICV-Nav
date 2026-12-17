"""Run DowntownWest V4 and CityEnviron navigation from the command line."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from threading import Event, Lock
import time

from dotenv import dotenv_values

from .config import PROJECT_ROOT, load_config
from .loop import run_instruction, run_flight_session
from .ego_planner_client import EGOPlannerClient


def main() -> int:
    parser = argparse.ArgumentParser(description="ICV-Nav aerial navigation in DowntownWest and CityEnviron")
    sub = parser.add_subparsers(dest="command", required=True)
    interactive = sub.add_parser(
        "interactive",
        help="Fly an instruction in the simulator",
    )
    interactive.add_argument("--scene-id", type=int, default=11, help="Scene ID (default 11)")
    interactive.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Maximum navigation rounds (defaults to the value in the profile)",
    )
    interactive.add_argument("--config", type=Path, default=None, help="YAML profile path")

    check = sub.add_parser("check", help="Inspect the connection, RGB-D and pose without flying or calling a model")
    check.add_argument("--config", type=Path, required=True, help="Simulator YAML profile")

    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.command == "check":
        from .direct_backend import create_backend
        from PIL import Image
        import numpy as np
        backend = create_backend(cfg["simulator"])
        try:
            backend.open()
            obs = backend.observe()
            out = Path(cfg["results_dir"]) / ("check_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
            out.mkdir(parents=True, exist_ok=True)
            Image.fromarray(obs.rgb).save(out / "rgb.png")
            np.save(out / "depth_m.npy", obs.depth_m)
            valid = obs.depth_m[np.isfinite(obs.depth_m) & (obs.depth_m > 0)]
            # A correctly sized but black frame is unusable.
            rgb_black = bool(np.max(obs.rgb) == 0)
            observation_usable = not rgb_black and valid.size > 0
            print(f"Connected. RGB shape {obs.rgb.shape}, depth shape {obs.depth_m.shape}")
            print(f"Pose {obs.pose.as_dict()}")
            info = {"connection": getattr(backend, "connection_info", {}),
                    "rgb_shape": list(obs.rgb.shape), "depth_shape": list(obs.depth_m.shape),
                    "pose": obs.pose.as_dict(), "model_calls": 0, "flight_commands": 0,
                    "observation_usable": observation_usable,
                    "rgb_all_black": rgb_black,
                    "rgb_min": int(np.min(obs.rgb)), "rgb_max": int(np.max(obs.rgb)),
                    "valid_depth_fraction": float(valid.size / obs.depth_m.size),
                    "depth_min_m": float(valid.min()) if valid.size else None,
                    "depth_max_m": float(valid.max()) if valid.size else None}
            (out / "check.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
            print("Scene", info["connection"].get("profile", cfg["simulator"].get("name")),
                        "| Client", info["connection"].get("client_module", "airsim"))
            print(f"Valid positive depth pixels {valid.size / obs.depth_m.size:.1%}")
            print(f"Saved the camera check to {out}. No flight commands or model calls were made.")
            if not observation_usable:
                print("Camera check failed. RGB is black or no valid depth pixels were returned.", file=sys.stderr)
                return 2
            return 0
        except Exception as exc:
            print(f"Observation check failed: {exc}", file=sys.stderr)
            return 2
        finally:
            backend.close()

    if args.command == "interactive":
        if args.max_steps is None:
            args.max_steps = int(cfg.get("run", {}).get("max_steps", 5))
        if args.max_steps < 1:
            print("Use at least one navigation round.", file=sys.stderr)
            return 2
        ego_client = None
        ego_pool = None
        log_lock = Lock()
        session_status = "running"
        session_log_path = Path(cfg.get("results_dir", PROJECT_ROOT / "runs")) / (
            f"interactive_session_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jsonl"
        )

        def session_event(event: str, **details):
            entry = {
                "time": datetime.now().astimezone().isoformat(timespec="milliseconds"),
                "event": event,
                **details,
            }
            session_log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_lock, session_log_path.open("a", encoding="utf-8") as log:
                log.write(json.dumps(entry, ensure_ascii=False) + "\n")
                log.flush()

        session_event("session_started", status=session_status, config_path=str(args.config) if args.config else None)
        print(f"Session log {session_log_path}", flush=True)
        try:
            if cfg.get("planner", {}).get("backend") == "ego":
                print("Connecting to EGO-Planner in the background. You can enter and confirm the route now.", flush=True)
                session_event("ego_connect_started")
                ego_client = EGOPlannerClient(cfg["planner"])
                cancel_connect = Event()

                def connect_ego():
                    ego_client.connect(cancel_event=cancel_connect)
                    session_event("ego_connected")

                ego_pool = ThreadPoolExecutor(max_workers=1)
                ego_ready = ego_pool.submit(connect_ego)

            from .experiment_sheet import experiment_stage, is_city_experiment, select_task
            scene_name = cfg["simulator"].get("name")
            sheet_stage = experiment_stage(scene_name)
            city_experiment = is_city_experiment(scene_name)
            session_event("waiting_for_instruction")
            try:
                if city_experiment:
                    prompt = "Enter a CityEnviron task number (01-12): "
                elif sheet_stage == "formal":
                    prompt = "Enter a DowntownWest task number (01-20) or a route instruction: "
                else:
                    prompt = "Enter a route instruction: "
                instruction = input(prompt).strip()
                instruction, sheet_task = select_task(instruction, scene_name)
            except (EOFError, KeyboardInterrupt):
                session_status = "cancelled"
                session_event("instruction_input_cancelled", status=session_status)
                print("\nCancelled.")
                return 0
            if not instruction:
                session_status = "cancelled"
                session_event("empty_instruction", status=session_status)
                print("Enter a nonempty route instruction.")
                return 2
            if sheet_task:
                cfg = dict(cfg, sheet_task=sheet_task)
            session_event("instruction_received", instruction=instruction, sheet_task=sheet_task,
                          experiment_stage=sheet_stage)
            if ego_pool is not None and ego_ready.done():
                ego_ready.result()  # Surface connection errors before asking for takeoff confirmation.

            env_values = dotenv_values(PROJECT_ROOT / ".env")
            model_name = (
                cfg.get("vlm", {}).get("model")
                or os.getenv("VLN_MODEL")
                or env_values.get("VLN_MODEL")
                or "qwen3.8-flash (default)"
            )
            visual_calls = 2 if cfg.get("navigation", {}).get("directional_search") else 1
            call_limit = min(args.max_steps * visual_calls + 1, int(cfg.get("vlm",{}).get("max_requests",args.max_steps+1)))
            scene_label = cfg["simulator"].get("name") or f"Scene {args.scene_id}"
            print(f"Scene {scene_label} | Model {model_name}")
            print(
                f"Up to {args.max_steps} navigation rounds. EGO obstacle avoidance stays in the current round. "
                f"Up to {call_limit} model requests including route planning, with no automatic retries."
            )

            simulator_cfg = cfg["simulator"]
            if city_experiment:
                print("After confirmation, the simulator will set and check the task start position and heading.")
            if simulator_cfg.get("takeoff_before_planning"):
                height = float(simulator_cfg.get("takeoff_height_m", 2))
                prompt = f"Take off, hover at least {height:g} m above the start and begin navigation? Accept model API charges [y/N] "
            else:
                prompt = "Start navigation and accept model API charges? [y/N] "
            session_event("waiting_for_start_confirmation")
            answer = input(prompt)
            if answer.strip().lower() not in {"y", "yes"}:
                session_status = "cancelled"
                session_event("start_cancelled", status=session_status)
                print("Cancelled without sending any model requests.")
                return 0

            if ego_pool is not None:
                if not ego_ready.done():
                    print("Confirmed. Waiting for EGO-Planner to connect...", flush=True)
                ego_ready.result()

            if city_experiment:
                from .city_setup import place_start
                pose = place_start(simulator_cfg, sheet_task)
                session_event("city_start_verified", sheet_task=sheet_task, pose=pose)
            if sheet_task or sheet_stage == "cross":
                cfg["sheet_start"] = time.monotonic()
            persistent = (cfg.get("planner", {}).get("backend") == "ego"
                          and cfg["simulator"].get("takeoff_before_planning"))
            runner = run_flight_session if persistent else run_instruction
            run_args = dict(
                scene_id=args.scene_id,
                instruction=instruction,
                max_steps=args.max_steps,
                config_path=str(args.config) if args.config else None,
            )
            session_event("navigation_started", persistent_session=bool(persistent))
            if ego_client is not None:
                run_args["ego_client"] = ego_client
            output = runner(cfg, **run_args)
            session_status = "finished"
            session_event("navigation_returned", status=session_status, record_path=str(output) if output else None)
        except KeyboardInterrupt:
            session_status = "interrupted"
            session_event("session_interrupted", status=session_status)
            print("Session interrupted. Progress was saved.", file=sys.stderr, flush=True)
            return 130
        except Exception as exc:
            session_status = "failed"
            session_event("session_failed", status=session_status,
                          error_type=type(exc).__name__, error=str(exc))
            print(f"Navigation stopped with {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
        finally:
            if ego_pool is not None:
                cancel_connect.set()
                ego_pool.shutdown(wait=True, cancel_futures=True)
            if ego_client is not None:
                try:
                    ego_client.close()
                except Exception as exc:
                    session_status = "failed"
                    session_event("ego_close_failed", status=session_status,
                                  error_type=type(exc).__name__, error=str(exc))
            session_event("session_process_exit", status=session_status)
        if output:
            print(f"Saved navigation log to {output}")
        return 0

if __name__ == "__main__":
    raise SystemExit(main())
