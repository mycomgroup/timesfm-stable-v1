#!/usr/bin/env python3
"""Build a 100% independent out-of-universe 300-stock pool (`ext300`) using ONLY pre-2022 liquidity.

Anti-overfitting & zero-overlap design:
- Excludes ALL 351 stocks from `strict55` and `final28` (0% overlap).
- Selects top 300 liquid A-shares strictly by 2021 average daily turnover (`2021-01-01 ~ 2021-12-31`,
  completely before the 2022~2026 test window!).
- Groups stocks objectively by Shenwan industry (`industry_category.csv`); industries with >=4 stocks
  form their own groups and smaller industries are bucketed by 2021 liquidity order.
- Fetches clean 2020-11-01 ~ 2026-12-31 QFQ daily bars via `fetch_all_stocks`.
"""

from __future__ import annotations

import json
import sys
import time
import os
from pathlib import Path

import duckdb
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "app"))
sys.path.insert(0, str(SCRIPT_DIR))

from cache_signals import DEFAULT_INDEX_DB, DEFAULT_MARKET_DB, load_universe_configs
from fetch_latest_2026 import fetch_all_stocks

CACHE_5YR = PROJECT_ROOT / "runs" / "holding_research_cache_5yr"
IND_CSV = Path(os.environ.get("TIMESFM_INDUSTRY_CSV", str(PROJECT_ROOT / "data" / "industry_category.csv")))


def select_ext300_pre2022() -> tuple[list[str], dict[str, list[str]]]:
    universes = load_universe_configs(DEFAULT_MARKET_DB, DEFAULT_INDEX_DB)
    used_syms = set(universes["strict55"]["unique_symbols"]) | set(universes["final28"]["unique_symbols"])

    ind = pd.read_csv(IND_CSV)
    ind["sym6"] = ind["code"].astype(str).str.split(".").str[0]
    ind = ind.drop_duplicates(subset=["sym6"])
    sym_to_ind = dict(zip(ind["sym6"], ind["category"]))

    con = duckdb.connect(str(DEFAULT_MARKET_DB), read_only=True)
    # Strictly use 2021 trading activity (pre-2022!) to avoid any look-ahead selection
    q = """
        SELECT
            symbol AS db_symbol,
            COUNT(DISTINCT date) AS n_days,
            AVG(amount) AS avg_amount_2021,
            AVG(close) AS avg_close_2021
        FROM daily_data
        WHERE date >= '2021-01-01' AND date <= '2021-12-31'
          AND close > 0 AND volume > 0 AND amount > 0
        GROUP BY symbol
        HAVING COUNT(DISTINCT date) >= 200
        ORDER BY avg_amount_2021 DESC
    """
    df = con.execute(q).df()
    con.close()

    # Keep standard A-share prefixes and map to 6-digit symbol
    df = df[df["db_symbol"].str.startswith(("sh60", "sz00", "sz30", "sh688"))].copy()
    df["symbol"] = df["db_symbol"].str.slice(2)
    df = df[~df["symbol"].isin(used_syms)]
    df["industry"] = df["symbol"].map(sym_to_ind)
    df = df.dropna(subset=["industry"]).drop_duplicates(subset=["symbol"]).reset_index(drop=True)

    top300 = df.head(300).copy()
    syms = sorted(top300["symbol"].tolist())

    ind_counts = top300["industry"].value_counts()
    large_inds = set(ind_counts[ind_counts >= 4].index.tolist())

    groups: dict[str, list[str]] = {}
    small_rows = []
    for row in top300.itertuples(index=False):
        if row.industry in large_inds:
            groups.setdefault(f"ind_{row.industry}", []).append(row.symbol)
        else:
            small_rows.append(row.symbol)

    chunk_size = 8
    for i in range(0, len(small_rows), chunk_size):
        chunk = small_rows[i : i + chunk_size]
        if len(chunk) < 4 and groups:
            prev_k = f"liq_bucket_{(i // chunk_size) - 1}"
            if prev_k in groups:
                groups[prev_k].extend(chunk)
            else:
                groups[f"liq_bucket_{i // chunk_size}"] = chunk
        else:
            groups[f"liq_bucket_{i // chunk_size}"] = chunk

    return syms, groups


def main() -> None:
    t0 = time.time()
    CACHE_5YR.mkdir(parents=True, exist_ok=True)
    syms, groups = select_ext300_pre2022()
    print(
        f"[ext300] selected {len(syms)} zero-overlap pre-2022 liquid A-shares across {len(groups)} groups",
        flush=True,
    )

    mkt, failed = fetch_all_stocks(syms, beg="20201101", end="20261231")
    valid_syms = set(mkt["symbol"].unique())
    clean_groups = {g: [s for s in sl if s in valid_syms] for g, sl in groups.items()}
    clean_groups = {g: sl for g, sl in clean_groups.items() if len(sl) >= 2}

    mkt.to_parquet(CACHE_5YR / "ext300_market_5yr.parquet", index=False)
    meta = {
        "n_selected": len(syms),
        "n_fetched": len(valid_syms),
        "n_failed": len(failed),
        "failed_sample": failed[:10],
        "n_groups": len(clean_groups),
        "date_min": str(mkt["date"].min()),
        "date_max": str(mkt["date"].max()),
        "rows": int(len(mkt)),
        "groups": clean_groups,
    }
    (CACHE_5YR / "ext300_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[ext300] saved {len(mkt)} rows ({len(valid_syms)} syms, {len(clean_groups)} groups, "
        f"{meta['date_min']}~{meta['date_max']}) in {time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
