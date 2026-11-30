#!/usr/bin/env python3
"""Convert weekly eval outputs into stable-v1 live-compatible artifacts."""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def normalize_seed(value: Any) -> str:
    return "".join(ch for ch in str(value) if ch.isdigit()).zfill(6)


def copy_if_exists(src: Path, dst: Path) -> None:
    if src.exists():
        shutil.copy2(src, dst)


def load_metrics(metrics_path: Path) -> dict[str, Any]:
    if not metrics_path.exists():
        return {}
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def build_seed_rows(optimal_df: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in optimal_df.to_dict(orient="records"):
        seed = normalize_seed(row["Seed"])
        rows.append(
            {
                "seed": int(seed),
                "source_group": "",
                "best_group": f"seed_{seed}_v1",
                "priority_bucket": 1,
                "n_candidates_min": 0,
                "n_candidates_max": 0,
                "best_recent20_avg_ret": float(row.get("Recent20AvgRet", 0.0)),
                "best_cum_ret": float(row.get("CumRet", 0.0)),
                "best_trade_score": float(row.get("TradeScore", 0.0)),
                "best_hitrate": float(row.get("HitRate", 0.0)),
                "task": f"seed_group_eval_{seed}_weekly",
            }
        )
    return rows


def build_stage2_rows(optimal_df: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in optimal_df.to_dict(orient="records"):
        seed = normalize_seed(row["Seed"])
        rows.append(
            {
                "group_name": f"seed_{seed}_v1",
                "seed": int(seed),
                "seed_status": "ok",
                "trade_score": float(row.get("TradeScore", 0.0)),
                "hitrate": float(row.get("HitRate", 0.0)),
                "avg_ret": float(row.get("AvgRet", 0.0)),
                "cum_ret": float(row.get("CumRet", 0.0)),
                "profit_factor": float(row.get("ProfitFactor", 0.0)),
                "max_drawdown": float(row.get("MaxDrawdown", 0.0)),
                "recent20_avg_ret": float(row.get("Recent20AvgRet", 0.0)),
                "recent60_avg_ret": float(row.get("Recent60AvgRet", 0.0)),
                "seed_group_rank": 1,
                "source_task": f"seed_group_eval_{seed}_weekly",
            }
        )
    return rows


def to_portable_path(path: Path, *base_dirs: Path) -> str:
    """Return a POSIX relative path under the first matching base directory."""
    resolved = path.resolve()
    for base in base_dirs:
        try:
            return resolved.relative_to(base.resolve()).as_posix()
        except ValueError:
            continue
    return resolved.as_posix()


def resolve_input_path(raw: str, *search_roots: Path) -> Path:
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path.resolve()
    for root in search_roots:
        candidate = (root / path).resolve()
        if candidate.exists():
            return candidate
    return (search_roots[0] / path).resolve()


def build_config_yaml(
    config_path: Path,
    run_name: str,
    config_json_path: Path,
    batch_dir: Path,
    group_definitions_dir: Path,
    stable_root: Path,
) -> None:
    payload = {
        "app": {
            "stable_version": "stable-v1",
        },
        "defaults": {
            "provider": "akshare",
            "market_duckdb": "data/market.duckdb",
            "index_duckdb": "data/index_market.duckdb",
            "horizon": 5,
            "top_k": 20,
            "context_length": None,
            "akshare_adjust": "qfq",
        },
        "runtime": {
            "runs_dir": "runs",
            "latest_dir": f"latest_{run_name}",
            "logs_dir": "logs",
            "tmp_dir": "tmp",
            "refresh_latest": True,
            "write_group_outputs": True,
        },
        "artifacts": {
            "manifest": to_portable_path(config_path.parent / "manifest.json", stable_root),
            "config_json": to_portable_path(config_json_path, stable_root),
            "batch_dir": to_portable_path(batch_dir, stable_root),
            "group_definitions_dir": to_portable_path(group_definitions_dir, stable_root),
            "model_dir": "artifacts/vendor/local_timesfm_model",
            "timesfm_src_dir": "artifacts/vendor/timesfm-master/src",
        },
    }
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare live artifacts from weekly eval outputs.")
    parser.add_argument("weekly_eval_dir", help="weekly eval run directory")
    parser.add_argument(
        "--group-definitions-dir",
        default="data/group_definitions_all42",
        help="group definitions dir for live prediction",
    )
    parser.add_argument(
        "--output-root",
        default="artifacts/weekly_eval_live",
        help="target root for generated live artifacts (relative to stable-v1 root)",
    )
    args = parser.parse_args()

    stable_root = Path(__file__).resolve().parents[1]
    workspace_root = stable_root.parent
    weekly_eval_dir = resolve_input_path(args.weekly_eval_dir, stable_root, workspace_root)
    if not weekly_eval_dir.exists():
        raise FileNotFoundError(f"weekly eval dir not found: {weekly_eval_dir}")

    optimal_path = weekly_eval_dir / "optimal_windows.csv"
    runtime_config_path = weekly_eval_dir / "runtime_config.json"
    if not optimal_path.exists():
        raise FileNotFoundError(f"missing optimal_windows.csv: {optimal_path}")
    if not runtime_config_path.exists():
        raise FileNotFoundError(f"missing runtime_config.json: {runtime_config_path}")

    group_definitions_dir = resolve_input_path(args.group_definitions_dir, stable_root, workspace_root)
    if not group_definitions_dir.exists():
        raise FileNotFoundError(f"group definitions dir not found: {group_definitions_dir}")

    run_name = weekly_eval_dir.name
    raw_output_root = Path(args.output_root).expanduser()
    if raw_output_root.is_absolute():
        target_root = (raw_output_root.resolve() / run_name)
    elif raw_output_root.parts and raw_output_root.parts[0] == "stable-v1":
        target_root = (workspace_root / raw_output_root / run_name).resolve()
    else:
        target_root = (stable_root / raw_output_root / run_name).resolve()
    if target_root.exists():
        shutil.rmtree(target_root)

    tasks_root = target_root / "data" / "tasks"
    config_dir = tasks_root / f"{run_name}_stable_config"
    batch_dir = tasks_root / f"{run_name}_live_batch"
    groups_copy_dir = target_root / "data" / group_definitions_dir.name
    config_dir.mkdir(parents=True, exist_ok=True)
    batch_dir.mkdir(parents=True, exist_ok=True)

    optimal_df = pd.read_csv(optimal_path)
    optimal_df["Seed"] = optimal_df["Seed"].map(normalize_seed)

    missing_groups = sorted(
        seed for seed in optimal_df["Seed"].tolist() if not (group_definitions_dir / f"seed_{seed}.json").exists()
    )
    if missing_groups:
        raise FileNotFoundError(f"missing group definitions for seeds: {missing_groups[:10]}")

    seed_rows = build_seed_rows(optimal_df)
    stage2_rows = build_stage2_rows(optimal_df)

    runtime_config = json.loads(runtime_config_path.read_text(encoding="utf-8"))
    config_json_path = config_dir / f"{run_name}_stable_config.json"
    config_json_path.write_text(
        json.dumps(
            {
                "name": run_name,
                "description": f"Live-ready artifacts generated from {run_name}.",
                "source_batch": to_portable_path(weekly_eval_dir, stable_root, workspace_root),
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "historical_windows": runtime_config.get("historical_windows", []),
                "source_group_definitions_dir": to_portable_path(group_definitions_dir, stable_root, workspace_root),
                "seeds": seed_rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    pd.DataFrame(stage2_rows).to_csv(batch_dir / "stage2_best_groups.csv", index=False)

    for seed in optimal_df["Seed"].tolist():
        source_dir = weekly_eval_dir / f"seed_{seed}_30d"
        task_name = f"seed_group_eval_{seed}_weekly"
        group_name = f"seed_{seed}_v1"
        group_dir = batch_dir / "tasks" / task_name / "groups" / group_name
        summary_dir = batch_dir / "tasks" / task_name / "summary"
        group_dir.mkdir(parents=True, exist_ok=True)
        summary_dir.mkdir(parents=True, exist_ok=True)

        copy_if_exists(source_dir / "adapter.pth", group_dir / "adapter.pth")
        copy_if_exists(source_dir / "results.csv", group_dir / "results.csv")
        copy_if_exists(source_dir / "metrics.json", group_dir / "meta.json")

        metrics = load_metrics(source_dir / "metrics.json")
        if metrics:
            summary_payload = {
                "seed": seed,
                "best_group": group_name,
                "source_dir": to_portable_path(source_dir, stable_root, workspace_root),
                "metrics": metrics,
            }
            (summary_dir / "best_seed_group.json").write_text(
                json.dumps(summary_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    shutil.copytree(group_definitions_dir, groups_copy_dir)

    manifest = {
        "artifact_version": f"stable-v1-weekly-eval-live-{run_name}",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "selection": {
            "name": run_name,
            "description": "Weekly eval outputs repackaged for stable-v1 live prediction.",
            "source_batch": to_portable_path(weekly_eval_dir, stable_root, workspace_root),
        },
        "frozen": {
            "config_json": to_portable_path(config_json_path, stable_root),
            "batch_dir": to_portable_path(batch_dir, stable_root),
            "stage2_best_groups_csv": to_portable_path(batch_dir / "stage2_best_groups.csv", stable_root),
            "group_definitions_dir": to_portable_path(groups_copy_dir, stable_root),
            "group_definition_file_count": len(list(groups_copy_dir.glob("*.json"))),
        },
        "vendor": {
            "model_dir": "artifacts/vendor/local_timesfm_model",
            "timesfm_src_dir": "artifacts/vendor/timesfm-master/src",
        },
    }
    (target_root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    config_yaml_path = target_root / f"{run_name}.yaml"
    build_config_yaml(
        config_path=config_yaml_path,
        run_name=run_name,
        config_json_path=config_json_path,
        batch_dir=batch_dir,
        group_definitions_dir=groups_copy_dir,
        stable_root=stable_root,
    )

    print(
        json.dumps(
            {
                "weekly_eval_dir": to_portable_path(weekly_eval_dir, stable_root, workspace_root),
                "artifact_root": to_portable_path(target_root, stable_root),
                "config_yaml": to_portable_path(config_yaml_path, stable_root),
                "config_json": to_portable_path(config_json_path, stable_root),
                "batch_dir": to_portable_path(batch_dir, stable_root),
                "group_definitions_dir": to_portable_path(groups_copy_dir, stable_root),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
