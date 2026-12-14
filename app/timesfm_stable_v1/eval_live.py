"""Post-market live evaluation: backfill realized T+horizon C2C & O2O returns and slippage for historical stable-v1 runs."""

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
            kline=True,
        )
        df = load_historical_data(req)
        if df.empty:
            cache[sym] = pd.DataFrame()
            return None
        keep_cols = ["date", "value"]
        if "open" in df.columns:
            keep_cols.append("open")
        df = df[keep_cols].copy()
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
    """基于交易日序列查找 decision_date（T）的 C2C（收盘对收盘）与 O2O（次日开盘对开盘）真实收益率及隔夜滑点。"""
    empty_out = {
        "matured": False,
        "entry_date": "",
        "entry_close": np.nan,
        "exit_date": "",
        "exit_close": np.nan,
        "actual_return": np.nan,
        "hit": np.nan,
        "o2o_matured": False,
        "o2o_entry_date": "",
        "o2o_entry_open": np.nan,
        "entry_slippage_pct": np.nan,
        "o2o_exit_date": "",
        "o2o_exit_open": np.nan,
        "o2o_actual_return": np.nan,
        "o2o_hit": np.nan,
    }
    if price_df is None or price_df.empty or not decision_date:
        return dict(empty_out)

    target_ts = pd.Timestamp(decision_date).normalize()
    dates = price_df["date"].to_numpy()
    # 找到 <= decision_date 的最后一个交易日作为入场基准日（收盘买入口径）
    pos = int(np.searchsorted(dates, target_ts.to_datetime64(), side="right")) - 1
    if pos < 0:
        return dict(empty_out)

    h = max(int(horizon), 1)
    exit_pos = pos + h
    entry_close = float(price_df["value"].iloc[pos])
    entry_date = str(pd.Timestamp(price_df["date"].iloc[pos]).date())

    out = dict(empty_out)
    out["entry_date"] = entry_date
    out["entry_close"] = entry_close

    # C2C outcome
    if exit_pos < len(price_df) and entry_close > 0:
        exit_close = float(price_df["value"].iloc[exit_pos])
        exit_date = str(pd.Timestamp(price_df["date"].iloc[exit_pos]).date())
        actual_ret = (exit_close - entry_close) / entry_close * 100.0
        out["matured"] = True
        out["exit_date"] = exit_date
        out["exit_close"] = exit_close
        out["actual_return"] = actual_ret
        out["hit"] = bool(actual_ret > 0.0)

    # O2O outcome & overnight entry slippage (when `open` prices are available)
    if "open" in price_df.columns:
        o2o_entry_pos = pos + 1
        if o2o_entry_pos < len(price_df):
            raw_entry_open = pd.to_numeric(price_df["open"].iloc[o2o_entry_pos], errors="coerce")
            if pd.notna(raw_entry_open) and float(raw_entry_open) > 0:
                o2o_entry_open = float(raw_entry_open)
                out["o2o_entry_date"] = str(pd.Timestamp(price_df["date"].iloc[o2o_entry_pos]).date())
                out["o2o_entry_open"] = o2o_entry_open
                if entry_close > 0:
                    out["entry_slippage_pct"] = (o2o_entry_open - entry_close) / entry_close * 100.0

                o2o_exit_pos = o2o_entry_pos + h
                if o2o_exit_pos < len(price_df):
                    raw_exit_open = pd.to_numeric(price_df["open"].iloc[o2o_exit_pos], errors="coerce")
                    if pd.notna(raw_exit_open) and float(raw_exit_open) > 0:
                        o2o_exit_open = float(raw_exit_open)
                        o2o_ret = (o2o_exit_open - o2o_entry_open) / o2o_entry_open * 100.0
                        out["o2o_matured"] = True
                        out["o2o_exit_date"] = str(pd.Timestamp(price_df["date"].iloc[o2o_exit_pos]).date())
                        out["o2o_exit_open"] = o2o_exit_open
                        out["o2o_actual_return"] = o2o_ret
                        out["o2o_hit"] = bool(o2o_ret > 0.0)

    return out


def _safe_mean(series: pd.Series, digits: int = 4) -> float | None:
    valid = pd.to_numeric(series, errors="coerce").dropna()
    if valid.empty:
        return None
    return round(float(valid.mean()), digits)


def evaluate_live_runs(
    runs_dir: Path,
    provider: str = "duckdb",
    market_duckdb: str | None = None,
    akshare_adjust: str = "qfq",
    profile_filter: str | None = None,
    round_trip_cost_pct: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """回填历史 runs/ 推荐榜单的真实 T+horizon C2C 与 O2O 表现，输出明细/按日/按 seed 三张表与总览。"""
    run_dirs = _discover_run_dirs(runs_dir, profile_filter=profile_filter)
    if not run_dirs:
        empty_detail = pd.DataFrame()
        empty_by_run = pd.DataFrame()
        empty_by_seed = pd.DataFrame()
        summary = {
            "runs_scanned": 0,
            "total_rows": 0,
            "matured_rows": 0,
            "o2o_matured_rows": 0,
        }
        return empty_detail, empty_by_run, empty_by_seed, summary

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
            o2o_ret = outcome["o2o_actual_return"]
            o2o_net_ret = (o2o_ret - round_trip_cost_pct) if outcome["o2o_matured"] else np.nan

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
                    "o2o_entry_date": outcome["o2o_entry_date"],
                    "o2o_entry_open": outcome["o2o_entry_open"],
                    "entry_slippage_pct": outcome["entry_slippage_pct"],
                    "o2o_exit_date": outcome["o2o_exit_date"],
                    "o2o_exit_open": outcome["o2o_exit_open"],
                    "o2o_matured": outcome["o2o_matured"],
                    "o2o_actual_return": o2o_ret,
                    "o2o_net_actual_return": o2o_net_ret,
                    "o2o_hit": outcome["o2o_hit"],
                }
            )

    detail_df = pd.DataFrame(detail_rows)
    matured_df = detail_df[detail_df["matured"] == True].copy() if not detail_df.empty else pd.DataFrame()  # noqa: E712
    o2o_matured_df = (
        detail_df[detail_df["o2o_matured"] == True].copy() if not detail_df.empty else pd.DataFrame()  # noqa: E712
    )

    if matured_df.empty:
        summary_out = {
            "runs_scanned": len(run_meta),
            "total_rows": int(len(detail_df)),
            "matured_rows": 0,
            "hit_rate": 0.0,
            "avg_actual_return": 0.0,
            "avg_net_return": 0.0,
            "o2o_matured_rows": int(len(o2o_matured_df)),
            "avg_entry_slippage_pct": _safe_mean(detail_df["entry_slippage_pct"]) if not detail_df.empty else None,
        }
        return detail_df, pd.DataFrame(), pd.DataFrame(), summary_out

    by_run_rows: list[dict[str, Any]] = []
    for (run_name, config_name, cutoff_date, horizon), grp in matured_df.groupby(
        ["run_name", "config_name", "data_cutoff_date", "horizon"], dropna=False
    ):
        top5 = grp[grp["rank"] <= 5]
        o2o_grp = grp[grp["o2o_matured"] == True]  # noqa: E712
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
                "o2o_matured_count": int(len(o2o_grp)),
                "o2o_hit_rate": round(float(o2o_grp["o2o_hit"].astype(float).mean() * 100.0), 2) if not o2o_grp.empty else np.nan,
                "avg_o2o_return": round(float(o2o_grp["o2o_actual_return"].mean()), 4) if not o2o_grp.empty else np.nan,
                "avg_o2o_net_return": round(float(o2o_grp["o2o_net_actual_return"].mean()), 4) if not o2o_grp.empty else np.nan,
                "avg_entry_slippage_pct": _safe_mean(grp["entry_slippage_pct"]),
            }
        )
    by_run_df = pd.DataFrame(by_run_rows).sort_values(["data_cutoff_date", "run_name"]).reset_index(drop=True)

    by_seed_rows: list[dict[str, Any]] = []
    for (seed, best_group, horizon), grp in matured_df.groupby(["seed", "best_group", "horizon"], dropna=False):
        o2o_grp = grp[grp["o2o_matured"] == True]  # noqa: E712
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
                "o2o_samples": int(len(o2o_grp)),
                "avg_o2o_net_return": round(float(o2o_grp["o2o_net_actual_return"].mean()), 4) if not o2o_grp.empty else np.nan,
                "avg_entry_slippage_pct": _safe_mean(grp["entry_slippage_pct"]),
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
        "o2o_matured_rows": int(len(o2o_matured_df)),
        "o2o_hit_rate": round(float(o2o_matured_df["o2o_hit"].astype(float).mean() * 100.0), 2) if not o2o_matured_df.empty else None,
        "avg_o2o_return": _safe_mean(o2o_matured_df["o2o_actual_return"]) if not o2o_matured_df.empty else None,
        "avg_o2o_net_return": _safe_mean(o2o_matured_df["o2o_net_actual_return"]) if not o2o_matured_df.empty else None,
        "avg_entry_slippage_pct": _safe_mean(detail_df["entry_slippage_pct"]),
    }
    return detail_df, by_run_df, by_seed_df, summary_out
