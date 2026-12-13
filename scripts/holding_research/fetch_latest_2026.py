#!/usr/bin/env python3
"""Fetch latest 2024-06-01 ~ 2026-11-27 QFQ market data and broad indices from EastMoney,
then cache daily signals for strict55 (h=1, h=5) and final28 (h=1) across all 2026 trading days."""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "app"))
sys.path.insert(0, str(SCRIPT_DIR))

from cache_signals import (
    DEFAULT_INDEX_DB,
    DEFAULT_MARKET_DB,
    build_symbol_history_index,
    compute_h1_signals_for_pool,
    compute_strict55_h5_adapter_signals,
    load_universe_configs,
)
from timesfm_stable_v1.providers import normalize_symbol

OUT_CACHE_DIR = PROJECT_ROOT / "runs" / "holding_research_cache_nov2026"


def _to_eastmoney_secid(pure_code: str) -> str:
    if pure_code.startswith("6"):
        return f"1.{pure_code}"
    return f"0.{pure_code}"


def _fetch_kline(secid: str, beg: str = "20240601", end: str = "20261231", retries: int = 4) -> tuple[str, list[str]]:
    url = (
        f"https://push2his.eastmoney.com/api/qt/stock/kline/get"
        f"?secid={secid}&fields1=f1,f2,f3,f4,f5,f6"
        f"&fields2=f51,f52,f53,f54,f55,f56,f57"
        f"&klt=101&fqt=1&beg={beg}&end={end}"
    )
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36",
                    "Referer": "https://quote.eastmoney.com/",
                },
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            data = payload.get("data")
            if not data:
                return "", []
            return str(data.get("name", "")), data.get("klines", []) or []
        except Exception as exc:
            last_err = exc
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Failed fetching {secid}: {last_err}")


def fetch_all_stocks(pure_symbols: list[str], beg: str = "20240601", end: str = "20261231") -> tuple[pd.DataFrame, list[str]]:
    t0 = time.time()
    rows: list[dict[str, Any]] = []
    failed: list[str] = []

    def _worker(sym: str) -> tuple[str, str, list[str]]:
        secid = _to_eastmoney_secid(sym)
        name, klines = _fetch_kline(secid, beg=beg, end=end)
        return sym, name, klines

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(_worker, s): s for s in pure_symbols}
        done_cnt = 0
        for fut in as_completed(futs):
            sym = futs[fut]
            done_cnt += 1
            try:
                s, name, klines = fut.result()
                if not klines:
                    failed.append(s)
                    continue
                db_sym = normalize_symbol(s, "db")
                for line in klines:
                    # EastMoney order: f51=date, f52=open, f53=close, f54=high, f55=low, f56=volume, f57=amount
                    parts = line.split(",")
                    if len(parts) < 6:
                        continue
                    op = float(parts[1])
                    cl = float(parts[2])
                    hi = float(parts[3])
                    lo = float(parts[4])
                    vol = float(parts[5])
                    if op <= 0 or cl <= 0 or hi <= 0 or lo <= 0 or vol <= 0:
                        continue
                    rows.append(
                        {
                            "symbol": s,
                            "db_symbol": db_sym,
                            "name": name,
                            "date": parts[0],
                            "open": op,
                            "high": hi,
                            "low": lo,
                            "close": cl,
                            "volume": vol,
                        }
                    )
            except Exception as exc:
                print(f"  [warn] failed {sym}: {exc}", flush=True)
                failed.append(sym)
            if done_cnt % 100 == 0 or done_cnt == len(pure_symbols):
                print(f"  [fetch] {done_cnt}/{len(pure_symbols)} elapsed={time.time()-t0:.1f}s failed={len(failed)}", flush=True)

    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["symbol", "date"], keep="last").sort_values(["symbol", "date"]).reset_index(drop=True)
    df["prev_close"] = df.groupby("symbol")["close"].shift(1)
    df["is_st"] = df["name"].astype(str).str.contains("ST", case=False, na=False)
    df["limit_pct"] = np.where(
        df["is_st"],
        0.05,
        np.where(
            df["symbol"].str.startswith(("30", "688")),
            0.20,
            np.where(df["symbol"].str.startswith(("8", "4", "92")), 0.30, 0.10),
        ),
    )
    df["open_ret"] = df["open"] / df["prev_close"] - 1.0
    df["close_ret"] = df["close"] / df["prev_close"] - 1.0
    tol = 0.003
    is_flat = np.abs(df["high"] - df["low"]) < 1e-6
    df["one_line_up"] = is_flat & (df["close_ret"] >= df["limit_pct"] - tol)
    df["one_line_down"] = is_flat & (df["close_ret"] <= -(df["limit_pct"] - tol))
    df["open_lim_up"] = df["open_ret"] >= df["limit_pct"] - tol
    df["open_lim_down"] = df["open_ret"] <= -(df["limit_pct"] - tol)
    df["close_lim_up"] = df["close_ret"] >= df["limit_pct"] - tol
    df["close_lim_down"] = df["close_ret"] <= -(df["limit_pct"] - tol)
    df["is_suspended"] = False
    print(f"[fetch] loaded {len(df)} valid rows for {df['symbol'].nunique()}/{len(pure_symbols)} symbols in {time.time()-t0:.1f}s", flush=True)
    return df, sorted(failed)


def build_latest_benchmarks(
    market_df: pd.DataFrame,
    strict55_syms: list[str],
    final28_syms: list[str],
) -> pd.DataFrame:
    all_dates = sorted(market_df[market_df["date"] >= "2025-01-01"]["date"].unique())

    def _ew_index(syms: list[str], prefix: str) -> pd.DataFrame:
        sub = market_df[(market_df["symbol"].isin(syms)) & (market_df["date"] >= "2025-01-01")].copy()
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
        _name, klines = _fetch_kline(secid, beg="20241101", end="20261231")
        idx_rows = []
        for line in klines:
            parts = line.split(",")
            if len(parts) < 3:
                continue
            idx_rows.append({"date": parts[0], "close": float(parts[2])})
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
        tmp = tmp[tmp["date"] >= "2025-01-01"]
        bench = bench.merge(tmp, on="date", how="left")

    bench["csi800_proxy_ret"] = 0.5 * bench["sh000300_ret"] + 0.5 * bench["sh000905_ret"]
    return bench.sort_values("date").reset_index(drop=True)


def main() -> int:
    OUT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    configs = load_universe_configs(DEFAULT_MARKET_DB, DEFAULT_INDEX_DB)
    union_syms = sorted(set(configs["strict55"]["unique_symbols"]) | set(configs["final28"]["unique_symbols"]))

    market_df, failed = fetch_all_stocks(union_syms, beg="20240601", end="20261231")
    all_2026_dates = sorted(market_df[market_df["date"] >= "2026-01-05"]["date"].unique())
    signal_dates = all_2026_dates[:-1]  # through second-to-last trading day so last day realizes return
    print(f"[dates] 2026 trading dates={len(all_2026_dates)} ({all_2026_dates[0]}..{all_2026_dates[-1]}), signal dates={len(signal_dates)} ({signal_dates[0]}..{signal_dates[-1]})")

    market_2026 = market_df[market_df["date"] >= "2025-11-01"].reset_index(drop=True)
    market_2026.to_parquet(OUT_CACHE_DIR / "market_2026.parquet", index=False)

    bench_df = build_latest_benchmarks(
        market_df,
        configs["strict55"]["unique_symbols"],
        configs["final28"]["unique_symbols"],
    )
    bench_df.to_parquet(OUT_CACHE_DIR / "benchmarks_2026.parquet", index=False)
    print(f"[benchmarks] saved {len(bench_df)} rows ({bench_df['date'].min()}..{bench_df['date'].max()})")

    sym_hist = build_symbol_history_index(market_df)
    s55_h1 = compute_h1_signals_for_pool("strict55", configs["strict55"], sym_hist, signal_dates)
    s55_h1.to_parquet(OUT_CACHE_DIR / "signals_strict55_h1.parquet", index=False)

    f28_h1 = compute_h1_signals_for_pool("final28", configs["final28"], sym_hist, signal_dates)
    f28_h1.to_parquet(OUT_CACHE_DIR / "signals_final28_h1.parquet", index=False)

    s55_h5_ad = compute_strict55_h5_adapter_signals(configs["strict55"], sym_hist, signal_dates, train_end="2025-12-31")
    s55_h5_ad.to_parquet(OUT_CACHE_DIR / "signals_strict55_h5_adapter.parquet", index=False)

    meta = {
        "source": "EastMoney push2his fqt=1 (qfq)",
        "all_2026_dates_count": len(all_2026_dates),
        "first_date": all_2026_dates[0],
        "last_date": all_2026_dates[-1],
        "signal_first_date": signal_dates[0],
        "signal_last_date": signal_dates[-1],
        "failed_symbols": failed,
        "loaded_symbols": int(market_df["symbol"].nunique()),
    }
    (OUT_CACHE_DIR / "cache_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[done] Nov 2026 full-year cache ready:", meta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
