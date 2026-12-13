#!/usr/bin/env python3
"""Fetch 2020-12-01 ~ 2026-11-27 (6-year) QFQ stock and index data from EastMoney for 5-year Walk-Forward validation."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "app"))
sys.path.insert(0, str(SCRIPT_DIR))

from cache_signals import DEFAULT_INDEX_DB, DEFAULT_MARKET_DB, load_universe_configs
from fetch_latest_2026 import _fetch_kline, fetch_all_stocks

OUT_CACHE_DIR = PROJECT_ROOT / "runs" / "holding_research_cache_5yr"


def build_5yr_benchmarks(
    market_df: pd.DataFrame,
    strict55_syms: list[str],
    final28_syms: list[str],
) -> pd.DataFrame:
    all_dates = sorted(market_df[market_df["date"] >= "2021-01-01"]["date"].unique())

    def _ew_index(syms: list[str], prefix: str) -> pd.DataFrame:
        sub = market_df[(market_df["symbol"].isin(syms)) & (market_df["date"] >= "2021-01-01")].copy()
        sub = sub[sub["prev_close"].notna() & (sub["prev_close"] > 0)]
        daily = sub.groupby("date")["close_ret"].mean().reindex(all_dates).fillna(0.0)
        nav = (1.0 + daily).cumprod()
        ma20 = nav.rolling(20, min_periods=20).mean()
        vol20_ann = daily.rolling(20, min_periods=20).std(ddof=1) * np.sqrt(252.0)
        return pd.DataFrame(
            {
                "date": all_dates,
                f"{prefix}_ret": daily.values,
                f"{prefix}_nav": nav.values,
                f"{prefix}_ma20": ma20.values,
                f"{prefix}_vol20_ann": vol20_ann.values,
                f"{prefix}_above_ma20": (nav > ma20).values,
            }
        )

    bench = _ew_index(strict55_syms, "strict55_ew")
    bench = bench.merge(_ew_index(final28_syms, "final28_ew"), on="date", how="outer")

    idx_specs = [
        ("1.000001", "sh000001"),
        ("1.000300", "sh000300"),
        ("1.000905", "sh000905"),
        ("1.000906", "sh000906"),
        ("1.000852", "sh000852"),
    ]
    for secid, col in idx_specs:
        _name, klines = _fetch_kline(secid, beg="20201101", end="20261231")
        idx_rows = [
            {"date": parts[0], "close": float(parts[2])}
            for line in klines
            if len((parts := line.split(","))) >= 3
        ]
        if not idx_rows:
            continue
        idf = pd.DataFrame(idx_rows).drop_duplicates(subset=["date"], keep="last").sort_values("date")
        s = idf.set_index("date")["close"]
        ret = s.pct_change()
        ma20 = s.rolling(20, min_periods=20).mean()
        tmp = pd.DataFrame(
            {
                "date": s.index,
                f"{col}_close": s.values,
                f"{col}_ret": ret.values,
                f"{col}_ma20": ma20.values,
                f"{col}_above_ma20": (s > ma20).values,
            }
        )
        tmp = tmp[tmp["date"] >= "2021-01-01"]
        bench = bench.merge(tmp, on="date", how="left")

    bench["csi800_proxy_ret"] = 0.5 * bench["sh000300_ret"] + 0.5 * bench["sh000905_ret"]
    return bench.sort_values("date").reset_index(drop=True)


def main() -> int:
    t0 = time.time()
    OUT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    configs = load_universe_configs(DEFAULT_MARKET_DB, DEFAULT_INDEX_DB)
    union_syms = sorted(set(configs["strict55"]["unique_symbols"]) | set(configs["final28"]["unique_symbols"]))

    market_df, failed = fetch_all_stocks(union_syms, beg="20201101", end="20261231")
    market_df.to_parquet(OUT_CACHE_DIR / "market_5yr.parquet", index=False)

    bench_df = build_5yr_benchmarks(
        market_df,
        configs["strict55"]["unique_symbols"],
        configs["final28"]["unique_symbols"],
    )
    bench_df.to_parquet(OUT_CACHE_DIR / "benchmarks_5yr.parquet", index=False)

    all_dates = sorted(market_df[market_df["date"] >= "2022-01-01"]["date"].unique())
    meta = {
        "source": "EastMoney push2his fqt=1 (qfq)",
        "loaded_symbols": int(market_df["symbol"].nunique()),
        "failed_symbols": failed,
        "total_rows": len(market_df),
        "first_date": str(market_df["date"].min()),
        "last_date": str(market_df["date"].max()),
        "eval_dates_2022_2026": len(all_dates),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_CACHE_DIR / "cache_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[done] 5-year cache ready:", meta, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
