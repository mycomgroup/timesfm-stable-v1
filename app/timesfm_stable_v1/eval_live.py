"""Post-market live evaluation: backfill realized T+horizon returns for historical stable-v1 runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .providers import DataRequest, load_historical_data


def _normalize_symbol(value: Any) -> str:
    return "".join(ch for ch in str(value) if ch.isdigit()).zfill(6)


def _discover_run_dirs(runs_dir: Path, profile_filter: str | None = None) -> list[Path]:
    if not runs_dir.exists():
        return []
    found: list[Path] = []
    for child in sorted(runs_dir.iterdir()):
        if not child.is_dir():
            continue
        summary_path = child / "summary.json"
        top_path = child / "top_candidates.csv"
        if not summary_path.exists() or not top_path.exists():
            continue
        if profile_filter:
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                haystack = " ".join(
                    str(summary.get(k, ""))
                    for k in ("run_name", "config_json", "batch_dir", "latest_dir", "horizon")
                )
                if profile_filter not in haystack:
                    continue
            except Exception:
                continue
        found.append(child)
    return found


def _load_close_series(
    symbol: str,
    provider: str,
    start_date: str,
    market_duckdb: str | None,
    akshare_adjust: str,
    cache: dict[str, pd.DataFrame],
) -> pd.DataFrame | None:
    sym = _normalize_symbol(symbol)
    if sym in cache:
        return cache[sym]

    try:
        req = DataRequest(
            provider=provider,
            symbol=sym,
            start=start_date,
            end=None,
            duckdb_path=market_duckdb if provider == "duckdb" else None,
            value_column="close",
            auto_fetch_akshare=False,
            akshare_adjust=akshare_adjust,
            kline=False,
        )
        df = load_historical_data(req)
        if df.empty:
            cache[sym] = pd.DataFrame()
            return None
        df = df[["date", "value"]].copy()
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
        cache[sym] = df
        return df
    except Exception:
        cache[sym] = pd.DataFrame()
        return None


def _lookup_forward_return(
    price_df: pd.DataFrame | None,
    decision_date: str,
    horizon: int,
) -> dict[str, Any]:
    """基于交易日序列查找 decision_date（T）及其后第 horizon 个交易日（T+h）的真实收益率。"""
    if price_df is None or price_df.empty or not decision_date:
        return {
            "matured": False,
            "entry_date": "",
            "entry_close": np.nan,
            "exit_date": "",
            "exit_close": np.nan,
            "actual_return": np.nan,
            "hit": np.nan,
        }

    target_ts = pd.Timestamp(decision_date).normalize()
    dates = price_df["date"].to_numpy()
    # 找到 <= decision_date 的最后一个交易日作为入场基准价（收盘买入口径）
    pos = int(np.searchsorted(dates, target_ts.to_datetime64(), side="right")) - 1
    if pos < 0:
        return {
            "matured": False,
            "entry_date": "",
            "entry_close": np.nan,
            "exit_date": "",
            "exit_close": np.nan,
            "actual_return": np.nan,
            "hit": np.nan,
        }

    exit_pos = pos + max(int(horizon), 1)
    entry_close = float(price_df["value"].iloc[pos])
    entry_date = str(pd.Timestamp(price_df["date"].iloc[pos]).date())

    if exit_pos >= len(price_df) or entry_close <= 0:
        return {
            "matured": False,
            "entry_date": entry_date,
            "entry_close": entry_close,
            "exit_date": "",
            "exit_close": np.nan,
            "actual_return": np.nan,
            "hit": np.nan,
        }

    exit_close = float(price_df["value"].iloc[exit_pos])
    exit_date = str(pd.Timestamp(price_df["date"].iloc[exit_pos]).date())
    actual_ret = (exit_close - entry_close) / entry_close * 100.0
    return {
        "matured": True,
        "entry_date": entry_date,
        "entry_close": entry_close,
        "exit_date": exit_date,
        "exit_close": exit_close,
        "actual_return": actual_ret,
        "hit": bool(actual_ret > 0.0),
    }


def evaluate_live_runs(
    runs_dir: Path,
    provider: str = "duckdb",
    market_duckdb: str | None = None,
    akshare_adjust: str = "qfq",
    profile_filter: str | None = None,
    round_trip_cost_pct: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """回填历史 runs/ 推荐榜单的真实 T+horizon 表现，输出明细/按日/按 seed 三张表与总览。"""
    run_dirs = _discover_run_dirs(runs_dir, profile_filter=profile_filter)
    if not run_dirs:
        empty_detail = pd.DataFrame()
        empty_by_run = pd.DataFrame()
        empty_by_seed = pd.DataFrame()
        summary = {"runs_scanned": 0, "total_rows": 0, "matured_rows": 0}
        return empty_detail, empty_by_run, empty_by_seed, summary

    # 确定最早需要拉取的历史起始日
    earliest_cutoff: pd.Timestamp | None = None
    run_meta: list[tuple[Path, dict[str, Any], pd.DataFrame]] = []
    for run_dir in run_dirs:
        try:
            summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            top_df = pd.read_csv(run_dir / "top_candidates.csv")
        except Exception:
            continue
        if top_df.empty:
            continue
        cutoff_str = str(summary.get("data_cutoff_date", "")).strip()
        if cutoff_str:
            ts = pd.Timestamp(cutoff_str)
            if earliest_cutoff is None or ts < earliest_cutoff:
                earliest_cutoff = ts
        run_meta.append((run_dir, summary, top_df))

    start_fetch = (
        (earliest_cutoff - pd.Timedelta(days=15)).strftime("%Y-%m-%d")
        if earliest_cutoff is not None
        else "2025-01-01"
    )

    price_cache: dict[str, pd.DataFrame] = {}
    detail_rows: list[dict[str, Any]] = []

    for run_dir, summary, top_df in run_meta:
        run_name = str(summary.get("run_name", run_dir.name))
        horizon = int(summary.get("horizon", 1))
        cutoff_date = str(summary.get("data_cutoff_date", ""))
        config_name = Path(str(summary.get("config_json", ""))).stem if summary.get("config_json") else ""

        for rank_idx, row in enumerate(top_df.to_dict(orient="records"), start=1):
            sym = _normalize_symbol(row.get("symbol", ""))
            raw_lhd = row.get("last_history_date")
            decision_date = str(raw_lhd).strip() if pd.notna(raw_lhd) and str(raw_lhd).strip() else cutoff_date
            price_df = _load_close_series(
                symbol=sym,
                provider=provider,
                start_date=start_fetch,
                market_duckdb=market_duckdb,
                akshare_adjust=akshare_adjust,
                cache=price_cache,
            )
            outcome = _lookup_forward_return(price_df, decision_date=decision_date, horizon=horizon)
            actual_ret = outcome["actual_return"]
            net_ret = (actual_ret - round_trip_cost_pct) if outcome["matured"] else np.nan

            detail_rows.append(
                {
                    "run_name": run_name,
                    "config_name": config_name,
                    "data_cutoff_date": cutoff_date,
                    "horizon": horizon,
                    "rank": rank_idx,
                    "symbol": sym,
                    "seed": _normalize_symbol(row["seed"]) if "seed" in row and pd.notna(row["seed"]) else "",
                    "best_group": str(row.get("best_group", "")),
                    "expected_return": float(row.get("expected_return", np.nan)),
                    "final_score": float(row.get("final_score", np.nan)) if pd.notna(row.get("final_score")) else np.nan,
                    "risk_flags": str(row.get("risk_flags", "")) if pd.notna(row.get("risk_flags")) else "",
                    "entry_date": outcome["entry_date"],
                    "entry_close": outcome["entry_close"],
                    "exit_date": outcome["exit_date"],
                    "exit_close": outcome["exit_close"],
                    "matured": outcome["matured"],
                    "actual_return": actual_ret,
                    "net_actual_return": net_ret,
                    "hit": outcome["hit"],
                }
            )

    detail_df = pd.DataFrame(detail_rows)
    matured_df = detail_df[detail_df["matured"] == True].copy() if not detail_df.empty else pd.DataFrame()  # noqa: E712

    if matured_df.empty:
        summary_out = {
            "runs_scanned": len(run_meta),
            "total_rows": int(len(detail_df)),
            "matured_rows": 0,
            "hit_rate": 0.0,
            "avg_actual_return": 0.0,
            "avg_net_return": 0.0,
        }
        return detail_df, pd.DataFrame(), pd.DataFrame(), summary_out

    by_run_rows: list[dict[str, Any]] = []
    for (run_name, config_name, cutoff_date, horizon), grp in matured_df.groupby(
        ["run_name", "config_name", "data_cutoff_date", "horizon"], dropna=False
    ):
        top5 = grp[grp["rank"] <= 5]
        by_run_rows.append(
            {
                "run_name": run_name,
                "config_name": config_name,
                "data_cutoff_date": cutoff_date,
                "horizon": int(horizon),
                "matured_count": int(len(grp)),
                "hit_rate": round(float(grp["hit"].astype(float).mean() * 100.0), 2),
                "avg_actual_return": round(float(grp["actual_return"].mean()), 4),
                "avg_net_return": round(float(grp["net_actual_return"].mean()), 4),
                "median_actual_return": round(float(grp["actual_return"].median()), 4),
                "top5_avg_return": round(float(top5["actual_return"].mean()), 4) if not top5.empty else np.nan,
            }
        )
    by_run_df = pd.DataFrame(by_run_rows).sort_values(["data_cutoff_date", "run_name"]).reset_index(drop=True)

    by_seed_rows: list[dict[str, Any]] = []
    for (seed, best_group, horizon), grp in matured_df.groupby(["seed", "best_group", "horizon"], dropna=False):
        by_seed_rows.append(
            {
                "seed": seed,
                "best_group": best_group,
                "horizon": int(horizon),
                "samples": int(len(grp)),
                "hit_rate": round(float(grp["hit"].astype(float).mean() * 100.0), 2),
                "avg_actual_return": round(float(grp["actual_return"].mean()), 4),
                "avg_net_return": round(float(grp["net_actual_return"].mean()), 4),
                "median_actual_return": round(float(grp["actual_return"].median()), 4),
            }
        )
    by_seed_df = pd.DataFrame(by_seed_rows).sort_values(
        ["avg_net_return", "hit_rate", "samples"], ascending=[False, False, False]
    ).reset_index(drop=True)

    summary_out = {
        "runs_scanned": len(run_meta),
        "matured_runs": int(len(by_run_df)),
        "total_rows": int(len(detail_df)),
        "matured_rows": int(len(matured_df)),
        "hit_rate": round(float(matured_df["hit"].astype(float).mean() * 100.0), 2),
        "avg_actual_return": round(float(matured_df["actual_return"].mean()), 4),
        "avg_net_return": round(float(matured_df["net_actual_return"].mean()), 4),
        "median_actual_return": round(float(matured_df["actual_return"].median()), 4),
    }
    return detail_df, by_run_df, by_seed_df, summary_out
