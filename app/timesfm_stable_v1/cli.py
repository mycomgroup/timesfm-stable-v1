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
    run_parser.add_argument("--provider", choices=["akshare", "duckdb", "eastmoney"], default=None)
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
    run_parser.add_argument("--ranking-mode", choices=["composite", "pure_signal"], default=None)
    run_parser.add_argument("--min-price", type=float, default=None)
    run_parser.add_argument("--max-per-group", type=int, default=None)
    run_parser.add_argument("--min-avg-amount-20d", type=float, default=None)
    run_parser.add_argument("--enable-portfolio", action="store_true")
    run_parser.add_argument("--rebalance-period", type=int, default=None)
    run_parser.add_argument("--timing-mode", choices=["none", "ew_ma20", "csi800_ma20", "blend50_ma20"], default=None)
    run_parser.add_argument("--timing-ma-window", type=int, default=None)
    run_parser.add_argument("--timing-index-symbol", default=None)
    run_parser.add_argument("--portfolio-state", default=None)
    run_parser.add_argument("--dry-run-state", action="store_true", help="compute rebalance orders without overwriting persistent state file")

    retrain_parser = subparsers.add_parser(
        "retrain-weekly",
        help="train strictly zero-leakage weekly (horizon=5) Ridge adapters",
    )
    retrain_parser.add_argument("--source-config", default=None, help="source YAML defining universe groups")
    retrain_parser.add_argument("--universe-name", required=True, help="short universe identifier (e.g. final28, strict55)")
    retrain_parser.add_argument("--as-of-date", default=None, help="strict training cutoff YYYY-MM-DD (target_date <= as_of_date)")
    retrain_parser.add_argument("--output-root", required=True, help="destination artifact root directory")
    retrain_parser.add_argument("--provider", choices=["akshare", "duckdb", "eastmoney"], default=None)
    retrain_parser.add_argument("--market-duckdb", default=None)
    retrain_parser.add_argument("--index-duckdb", default=None)
    retrain_parser.add_argument("--market-parquet", default=None, help="optional pre-cached OHLCV parquet for fast offline retrain")
    retrain_parser.add_argument("--horizon", type=int, default=5)
    retrain_parser.add_argument("--context-length", type=int, default=30)
    retrain_parser.add_argument("--train-days", type=int, default=200)
    retrain_parser.add_argument("--ridge-alpha", type=float, default=0.1)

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


def run_retrain_weekly(args: argparse.Namespace) -> int:
    from .retrain import retrain_weekly_artifacts

    root = get_project_root()
    src_cfg_raw = getattr(args, "source_config", None) or getattr(args, "config", None)
    src_cfg_path = Path(src_cfg_raw).resolve() if src_cfg_raw else None
    cfg = build_runtime_config(args, root, config_path=src_cfg_path)
    as_of_date = args.as_of_date or datetime.now().strftime("%Y-%m-%d")
    out_root = Path(args.output_root)
    if not out_root.is_absolute():
        out_root = (root / out_root).resolve()
    market_pq = Path(args.market_parquet).resolve() if getattr(args, "market_parquet", None) else None

    result = retrain_weekly_artifacts(
        source_cfg=cfg,
        output_root=out_root,
        as_of_date=as_of_date,
        universe_name=args.universe_name,
        horizon=int(args.horizon),
        context_len=int(args.context_length),
        train_days=int(args.train_days),
        ridge_alpha=float(args.ridge_alpha),
        market_parquet=market_pq,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def run_live(args: argparse.Namespace) -> int:
    from .portfolio import (
        compute_equal_weight_series,
        compute_timing_signal,
        load_portfolio_state,
        save_portfolio_state,
        update_tranche_portfolio,
    )
    from .prediction import run_prediction
    from .providers import load_index_history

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

    price_history_out: dict[str, Any] = {} if cfg.portfolio_enabled else None  # type: ignore[assignment]
    all_predictions, top_candidates, group_summary, failed_symbols = run_prediction(
        cfg=cfg,
        logger=logger,
        groups_dir=groups_dir if cfg.write_group_outputs else None,
        price_history_out=price_history_out,
    )

    write_csv(all_predictions, run_dir / "all_group_predictions.csv")
    write_csv(top_candidates, run_dir / "top_candidates.csv")
    write_csv(group_summary, run_dir / "group_run_summary.csv")
    write_csv(failed_symbols, run_dir / "failed_symbols.csv")

    data_cutoff_date = str(all_predictions["last_history_date"].max())

    portfolio_summary: dict[str, Any] | None = None
    timing_payload: dict[str, Any] | None = None
    if cfg.portfolio_enabled:
        ew_df = compute_equal_weight_series(price_history_out or {})
        index_df = None
        if cfg.timing_mode in {"csi800_ma20", "blend50_ma20"}:
            try:
                import pandas as _pd

                idx_start = (_pd.Timestamp(data_cutoff_date) - _pd.Timedelta(days=max(cfg.timing_ma_window * 5, 120))).strftime("%Y-%m-%d")
                index_df = load_index_history(
                    cfg.timing_index_symbol,
                    cfg.provider,
                    index_duckdb=cfg.index_duckdb,
                    start=idx_start,
                    end=data_cutoff_date,
                )
            except Exception as exc:
                logger.warning("择时指数 %s 加载失败，将仅基于可得序列判断: %s", cfg.timing_index_symbol, exc)

        timing = compute_timing_signal(
            timing_mode=cfg.timing_mode,
            as_of_date=data_cutoff_date,
            ew_df=ew_df,
            index_df=index_df,
            ma_window=cfg.timing_ma_window,
            index_symbol=cfg.timing_index_symbol,
        )
        timing_payload = timing.to_dict()
        prev_state = load_portfolio_state(cfg.portfolio_state_path)
        new_state, target_df, order_df, portfolio_summary = update_tranche_portfolio(
            prev_state=prev_state,
            as_of_date=data_cutoff_date,
            top_candidates=top_candidates,
            timing=timing,
            rebalance_period=cfg.rebalance_period,
        )
        write_json(run_dir / "timing_signal.json", timing_payload)
        write_csv(target_df, run_dir / "target_weights.csv")
        write_csv(order_df, run_dir / "rebalance_orders.csv")
        write_json(run_dir / "portfolio_state_snapshot.json", new_state)
        if cfg.portfolio_state_path is not None and not cfg.dry_run_state:
            save_portfolio_state(cfg.portfolio_state_path, new_state)
        logger.info(
            "portfolio updated exposure=%.2f holdings=%s buy=%s sell=%s turn=%.4f",
            portfolio_summary["target_exposure"],
            portfolio_summary["n_target_holdings"],
            portfolio_summary["n_buy_orders"],
            portfolio_summary["n_sell_orders"],
            portfolio_summary["est_one_way_turnover"],
        )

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
        "ranking_mode": cfg.ranking_mode,
        "min_price": cfg.min_price,
        "max_per_group": cfg.max_per_group,
        "min_avg_amount_20d": cfg.min_avg_amount_20d,
        "portfolio_enabled": cfg.portfolio_enabled,
        "rebalance_period": cfg.rebalance_period,
        "timing_mode": cfg.timing_mode,
        "timing_ma_window": cfg.timing_ma_window,
        "timing_index_symbol": cfg.timing_index_symbol,
        "portfolio_state_path": str(cfg.portfolio_state_path) if cfg.portfolio_state_path else None,
        "model_dir": str(cfg.model_dir),
        "artifact_manifest": str(cfg.artifact_manifest),
        "config_json": str(cfg.config_json),
        "batch_dir": str(cfg.batch_dir),
        "group_definitions_dir": str(cfg.group_definitions_dir),
    }
    write_json(run_dir / "runtime_config.json", runtime_config_payload)

    summary = {
        "run_name": run_dir.name,
        "stable_version": cfg.stable_version,
        "run_started_at": timestamp,
        "run_finished_at": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "provider": cfg.provider,
        "horizon": cfg.horizon,
        "top_k": cfg.top_k,
        "ranking_mode": cfg.ranking_mode,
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
    if portfolio_summary is not None:
        summary["portfolio"] = portfolio_summary
        summary["timing"] = timing_payload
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
    out_payload: dict[str, Any] = {
        "output_dir": str(run_dir),
        "top_candidates": str((run_dir / "top_candidates.csv").resolve()),
        "all_group_predictions": str((run_dir / "all_group_predictions.csv").resolve()),
        "summary": str((run_dir / "summary.json").resolve()),
        "failed_symbols": str((run_dir / "failed_symbols.csv").resolve()),
        "run_log": str(log_path.resolve()),
        "data_cutoff_date": data_cutoff_date,
    }
    if portfolio_summary is not None:
        out_payload["timing_signal"] = str((run_dir / "timing_signal.json").resolve())
        out_payload["target_weights"] = str((run_dir / "target_weights.csv").resolve())
        out_payload["rebalance_orders"] = str((run_dir / "rebalance_orders.csv").resolve())
        out_payload["target_exposure"] = portfolio_summary["target_exposure"]
    print(json.dumps(out_payload, ensure_ascii=False))
    return 0


def main() -> int:
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "doctor":
        return run_doctor(args)
    if args.command == "run-live":
        return run_live(args)
    if args.command == "retrain-weekly":
        return run_retrain_weekly(args)
    raise ValueError(f"unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())

