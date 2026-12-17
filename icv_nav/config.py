# 配置读取。加载 YAML，并允许环境变量覆盖数据目录和结果目录。
from __future__ import annotations

from pathlib import Path
from typing import Any
import os
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "ue_ego.yaml"


# 读入配置文件，补充项目路径，并应用可选环境变量覆盖项。
def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve() if path else DEFAULT_CONFIG
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg["_project_root"] = str(PROJECT_ROOT)
    cfg["_config_path"] = str(config_path)
    sim = cfg["simulator"]
    sim["client_source"] = str((PROJECT_ROOT / sim["client_source"]).resolve())
    cfg["results_dir"] = str(PROJECT_ROOT / cfg.get("results_dir", "runs"))
    planner = cfg.get("planner", {})
    if "log_path" in planner:
        planner["log_path"] = str(PROJECT_ROOT / planner["log_path"])
    if os.getenv("UAV_VLN_RESULTS_DIR"):
        cfg["results_dir"] = os.environ["UAV_VLN_RESULTS_DIR"]
    if os.getenv("UAV_VLN_DATA_ROOT"):
        cfg.setdefault("dataset", {})["root"] = os.environ["UAV_VLN_DATA_ROOT"]
    return cfg
