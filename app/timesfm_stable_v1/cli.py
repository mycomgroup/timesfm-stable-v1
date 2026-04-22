"""CLI for the stable-v1 production project."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from .artifacts import build_runtime_manifest, validate_runtime_artifacts
from .config import build_runtime_config, get_project_root
from .logging_utils import setup_logging
from .runtime import prepare_run_dir, refresh_latest, write_csv, write_json


def _try_git_commit(repo_root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None
    return result.stdout.strip() or None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="stable-v1 production CLI")
    parser.add_argument(
        "--config",
        default=None,
        metavar="PATH",
        help="path to YAML config file (default: configs/production.yaml)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run-live", help="run daily live prediction")
    run_parser.add_argument("--provider", choices=["akshare", "duckdb"], default=None)
    run_parser.add_argument("--market-duckdb", default=None)
    run_parser.add_argument("--index-duckdb", default=None)
    run_parser.add_argument("--start", default=None)
    run_parser.add_argument("--end", default=None)
    run_parser.add_argument("--horizon", type=int, default=None)
    run_parser.add_argument("--top-k", type=int, default=None)
    run_parser.add_argument("--context-length", type=int, default=None)
    run_parser.add_argument("--akshare-adjust", choices=["", "qfq", "hfq"], default=None)
    run_parser.add_argument("--model-dir", default=None)
    run_parser.add_argument("--output-dir", default=None)

    doctor_parser = subparsers.add_parser("doctor", help="validate project health")
    doctor_parser.add_argument("--json", action="store_true")
    return parser


def _runtime_environment_errors() -> list[str]:
    errors: list[str] = []
    if sys.version_info < (3, 10):
        version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        errors.append(f"Python >= 3.10 is required for TimesFM runtime, current: {version}")
        return errors

    try:
        from .modeling import 加载模型  # noqa: PLC0415
    except Exception as exc:
        errors.append(f"TimesFM runtime import failed: {exc}")
        return errors

    try:
        加载模型(None)
    except Exception as exc:
        errors.append(f"TimesFM model load failed: {exc}")
    return errors


def run_doctor(args: argparse.Namespace) -> int:
    config_path = Path(args.config).resolve() if getattr(args, "config", None) else None
    cfg = build_runtime_config(args, get_project_root(), config_path=config_path)
    errors = validate_runtime_artifacts(cfg)
    errors.extend(_runtime_environment_errors())
    payload = {
        "project_root": str(cfg.project_root),
        "stable_version": cfg.stable_version,
        "errors": errors,
        "status": "ok" if not errors else "failed",
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"stable-v1 doctor: {payload['status']}")
        for item in errors:
            print(f"  - {item}")
    return 0 if not errors else 1


def run_live(args: argparse.Namespace) -> int:
    from .prediction import run_prediction

    config_path = Path(args.config).resolve() if getattr(args, "config", None) else None
    cfg = build_runtime_config(args, get_project_root(), config_path=config_path)
    errors = validate_runtime_artifacts(cfg)
    if errors:
        raise RuntimeError("artifact validation failed: " + "; ".join(errors))

    timestamp, run_dir, groups_dir = prepare_run_dir(cfg, getattr(args, "output_dir", None))
    log_path = run_dir / "run.log"
    logger = setup_logging("timesfm_stable_v1.live", log_path)
    logger.info("stable-v1 live run started")
    logger.info("output_dir=%s", run_dir)

    all_predictions, top_candidates, group_summary, failed_symbols = run_prediction(
        cfg=cfg,
        logger=logger,
        groups_dir=groups_dir if cfg.write_group_outputs else None,
    )

    write_csv(all_predictions, run_dir / "all_group_predictions.csv")
    write_csv(top_candidates, run_dir / "top_candidates.csv")
    write_csv(group_summary, run_dir / "group_run_summary.csv")
    write_csv(failed_symbols, run_dir / "failed_symbols.csv")

    runtime_manifest = build_runtime_manifest(cfg)
    write_json(run_dir / "artifact_runtime_manifest.json", runtime_manifest)
    runtime_config_payload = {
        "stable_version": cfg.stable_version,
        "provider": cfg.provider,
        "market_duckdb": cfg.market_duckdb,
        "index_duckdb": cfg.index_duckdb,
        "start": cfg.start,
        "end": cfg.end,
        "horizon": cfg.horizon,
        "top_k": cfg.top_k,
        "context_length": cfg.context_length,
        "akshare_adjust": cfg.akshare_adjust,
        "model_dir": str(cfg.model_dir),
        "artifact_manifest": str(cfg.artifact_manifest),
        "config_json": str(cfg.config_json),
        "batch_dir": str(cfg.batch_dir),
        "group_definitions_dir": str(cfg.group_definitions_dir),
    }
    write_json(run_dir / "runtime_config.json", runtime_config_payload)

    data_cutoff_date = str(all_predictions["last_history_date"].max())
    summary = {
        "run_name": run_dir.name,
        "stable_version": cfg.stable_version,
        "run_started_at": timestamp,
        "run_finished_at": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "provider": cfg.provider,
        "horizon": cfg.horizon,
        "top_k": cfg.top_k,
        "group_count": int(group_summary[group_summary["run_status"] == "ok"].shape[0]),
        "prediction_rows": int(len(all_predictions)),
        "unique_symbols": int(all_predictions["symbol"].nunique()),
        "positive_prediction_rows": int((all_predictions["expected_return"] > 0).sum()),
        "top_candidates_rows": int(len(top_candidates)),
        "failed_symbols_count": int(len(failed_symbols)),
        "data_cutoff_date": data_cutoff_date,
        "data_cutoff_date_min": str(all_predictions["last_history_date"].min()),
        "requested_start_date": cfg.start,
        "requested_end_date": cfg.end,
        "akshare_adjust": cfg.akshare_adjust,
        "model_dir": str(cfg.model_dir),
        "config_json": str(cfg.config_json),
        "batch_dir": str(cfg.batch_dir),
        "group_definitions_dir": str(cfg.group_definitions_dir),
        "output_dir": str(run_dir),
        "latest_dir": str(cfg.latest_dir),
        "run_log": str(log_path),
        "git_commit": _try_git_commit(cfg.project_root.parent),
    }
    write_json(run_dir / "summary.json", summary)

    if cfg.refresh_latest:
        refresh_latest(run_dir, cfg.latest_dir)

    logger.info(
        "stable-v1 live run finished rows=%s top=%s failed=%s cutoff=%s",
        len(all_predictions),
        len(top_candidates),
        len(failed_symbols),
        data_cutoff_date,
    )
    print(
        json.dumps(
            {
                "output_dir": str(run_dir),
                "top_candidates": str((run_dir / "top_candidates.csv").resolve()),
                "all_group_predictions": str((run_dir / "all_group_predictions.csv").resolve()),
                "summary": str((run_dir / "summary.json").resolve()),
                "failed_symbols": str((run_dir / "failed_symbols.csv").resolve()),
                "run_log": str(log_path.resolve()),
                "data_cutoff_date": data_cutoff_date,
            },
            ensure_ascii=False,
        )
    )
    return 0


def main() -> int:
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "doctor":
        return run_doctor(args)
    if args.command == "run-live":
        return run_live(args)
    raise ValueError(f"unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
