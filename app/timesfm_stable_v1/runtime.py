"""Run directory and output helpers."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from .config import RuntimeConfig


def prepare_run_dir(cfg: RuntimeConfig, output_dir: str | None = None) -> tuple[str, Path, Path]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(output_dir).resolve() if output_dir else (cfg.runs_dir / timestamp).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    groups_dir = run_dir / "groups"
    groups_dir.mkdir(parents=True, exist_ok=True)
    return timestamp, run_dir, groups_dir


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def refresh_latest(run_dir: Path, latest_dir: Path) -> None:
    latest_dir.mkdir(parents=True, exist_ok=True)
    for child in latest_dir.iterdir():
        if child.is_file():
            child.unlink()
    for name in [
        "daily_report.md",
        "rebalance_plan.json",
        "top_candidates.csv",
        "all_group_predictions.csv",
        "summary.json",
        "run.log",
        "failed_symbols.csv",
        "group_run_summary.csv",
        "runtime_config.json",
        "artifact_runtime_manifest.json",
        "timing_signal.json",
        "target_weights.csv",
        "rebalance_orders.csv",
        "portfolio_state_snapshot.json",
    ]:
        src = run_dir / name
        if src.exists():
            shutil.copy2(src, latest_dir / name)


def write_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)

