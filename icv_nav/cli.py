# 命令行入口：DowntownWest V4 与 CityEnviron 实验。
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


# 程序入口。组织配置、执行和退出码，具体流程见下方代码。
def main() -> int:
    parser = argparse.ArgumentParser(description="无人机闭环导航：DowntownWest V4 和 CityEnviron")
    sub = parser.add_subparsers(dest="command", required=True)
    interactive = sub.add_parser(
        "interactive",
        help="输入自然语言路线，让仿真无人机按闭环执行",
    )
    interactive.add_argument("--scene-id", type=int, default=11, help="场景编号，默认 11")
    interactive.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="最多导航轮数，省略时读取配置",
    )
    interactive.add_argument("--config", type=Path, default=None, help="可选 YAML 配置文件路径")

    check = sub.add_parser("check", help="只检查连接、RGB-D和位姿，不飞行、不调用模型")
    check.add_argument("--config", type=Path, required=True, help="仿真连接配置")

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
            # 数组尺寸正确不代表能用于导航：纯黑图像不能当作正常取图。
            rgb_black = bool(np.max(obs.rgb) == 0)
            observation_usable = not rgb_black and valid.size > 0
            print(f"连接成功：RGB={obs.rgb.shape}，深度={obs.depth_m.shape}")
            print(f"位姿：{obs.pose.as_dict()}")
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
            print("环境：", info["connection"].get("profile", cfg["simulator"].get("name")),
                  "；客户端：", info["connection"].get("client_module", "airsim"))
            print(f"有效正深度比例：{valid.size / obs.depth_m.size:.1%}")
            print(f"结果保存在：{out}；未起飞，未调用模型。")
            if not observation_usable:
                print("观测未通过：RGB纯黑或没有有效深度；连接正常不等于图像正常。", file=sys.stderr)
                return 2
            return 0
        except Exception as exc:
            print(f"观测检查失败：{exc}", file=sys.stderr)
            return 2
        finally:
            backend.close()

    if args.command == "interactive":
        if args.max_steps is None:
            args.max_steps = int(cfg.get("run", {}).get("max_steps", 5))
        if args.max_steps < 1:
            print("最大步数必须至少为 1。", file=sys.stderr)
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
        print(f"本次交互会话记录：{session_log_path}", flush=True)
        try:
            if cfg.get("planner", {}).get("backend") == "ego":
                print("正在后台连接 EGO-Planner，可以直接输入指令并确认。", flush=True)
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
                    prompt = "请输入 CityEnviron 实验任务编号 01–12："
                elif sheet_stage == "formal":
                    prompt = "请输入实验任务编号 01–20，或粘贴路线指令："
                else:
                    prompt = "请输入无人机路线指令："
                instruction = input(prompt).strip()
                instruction, sheet_task = select_task(instruction, scene_name)
            except (EOFError, KeyboardInterrupt):
                session_status = "cancelled"
                session_event("instruction_input_cancelled", status=session_status)
                print("\n已取消。")
                return 0
            if not instruction:
                session_status = "cancelled"
                session_event("empty_instruction", status=session_status)
                print("路线指令不能为空。")
                return 2
            if sheet_task:
                cfg = dict(cfg, sheet_task=sheet_task)
            session_event("instruction_received", instruction=instruction, sheet_task=sheet_task,
                          experiment_stage=sheet_stage)
            if ego_pool is not None and ego_ready.done():
                ego_ready.result()  # 已经连接失败时，不再询问是否起飞。

            env_values = dotenv_values(PROJECT_ROOT / ".env")
            model_name = (
                cfg.get("vlm", {}).get("model")
                or os.getenv("VLN_MODEL")
                or env_values.get("VLN_MODEL")
                or "qwen3.8-flash（默认值）"
            )
            visual_calls = 2 if cfg.get("navigation", {}).get("directional_search") else 1
            call_limit = min(args.max_steps * visual_calls + 1, int(cfg.get("vlm",{}).get("max_requests",args.max_steps+1)))
            scene_label = cfg["simulator"].get("name") or f"场景{args.scene_id}"
            print(f"环境：{scene_label}；模型：{model_name}")
            print(
                f"本次最多执行 {args.max_steps} 轮导航（EGO 粗飞避障计入同一轮）；"
                f"最多 {call_limit} 次模型请求（含路线拆解；命中文本缓存或保持目标时更少；不自动重试）。"
            )

            simulator_cfg = cfg["simulator"]
            if city_experiment:
                print("确认后将自动设置并核对本题的仿真起点和朝向。")
            if simulator_cfg.get("takeoff_before_planning"):
                height = float(simulator_cfg.get("takeoff_height_m", 2))
                prompt = f"是否现在起飞到起点上方至少 {height:g} 米并悬停，然后开始导航？同意模型 API 用量请输入 y 或 是 [y/N] "
            else:
                prompt = "确认开始并允许模型 API 产生用量？输入 y 继续，其它输入取消：[y/N] "
            session_event("waiting_for_start_confirmation")
            answer = input(prompt)
            if answer.strip().lower() not in {"y", "yes", "是"}:
                session_status = "cancelled"
                session_event("start_cancelled", status=session_status)
                print("已取消；没有发送模型请求。")
                return 0

            if ego_pool is not None:
                if not ego_ready.done():
                    print("已确认，正在等待 EGO-Planner 连接完成……", flush=True)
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
            print("交互会话被中断；已保存当前进度记录。", file=sys.stderr, flush=True)
            return 130
        except Exception as exc:
            session_status = "failed"
            session_event("session_failed", status=session_status,
                          error_type=type(exc).__name__, error=str(exc))
            print(f"交互导航已停止，原因为 {type(exc).__name__}: {exc}", file=sys.stderr)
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
            print(f"交互导航记录已保存到 {output}")
        return 0

if __name__ == "__main__":
    raise SystemExit(main())
