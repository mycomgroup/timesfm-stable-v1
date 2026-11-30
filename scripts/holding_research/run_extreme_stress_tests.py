#!/usr/bin/env python3
"""Extreme Stress-Test & Robustness Validation Suite (2022-01-04 ~ 2026-11-27, 1,187 signal days).

Tests 5 harsh real-world stress dimensions before merging production code:
1. Cost & Slippage Stress (1.0x / 1.5x / 2.0x / 3.0x fees) + Execution Latency (T+2 open, signal_lag=1),
   comparing against fee-adjusted same-timing passive equal-weight benchmarks!
2. Timing Signal Anti-Whipsaw & MA-Length Sensitivity:
   - Single MA20 (`EW`, `CSI800`), Smooth 50/50 Blend (`EW+CSI800`), OR/AND resonance,
   - Hysteresis band (±1%) & 2-day confirmation filters,
   - MA window plateau (`MA10, MA15, MA20, MA30, MA40, MA60`) to prove MA20 is not an isolated peak.
3. 100% Independent Zero-Overlap Out-of-Universe Validation (`ext300`: 300 pre-2022 liquid A-shares
   with 0% overlap with `strict55`/`final28`), including 5Y Rank IC, quintiles, grouped vs global Ridge,
   and 1x/2x fee O2O backtests vs fee-adjusted `ext300` passive EW.
4. Liquidity Filter Stress (`20d avg amount >= 50M / 100M / 200M CNY`) to rule out micro-cap illiquidity.
5. Single-Start Luck Distribution (all 20 offsets for T=20), 4 Extreme Crisis Windows (2022 crash,
   2024 micro-cap crash, 2024-924 melt-up/reversal, 2026-May~Nov bear), plus Newey-West t-stat,
   20-day Block Bootstrap (5,000 draws), and Rolling-1Y Win Rate.
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "app"))
sys.path.insert(0, str(SCRIPT_DIR))

from backtest_engine import (
    BUY_COST_RATE,
    SELL_COST_RATE,
    BacktestResult,
    DailySignalBook,
    MarketDataStore,
    run_fixed_period_backtest,
)
from cache_signals import DEFAULT_INDEX_DB, DEFAULT_MARKET_DB, load_universe_configs
from run_5yr_walkforward import (
    ARTIFACT_DIR,
    CACHE_5YR,
    OUT_5YR,
    compute_symbol_features_vectorized,
    generate_walkforward_signals,
)

STRESS_OUT = PROJECT_ROOT / "runs" / "holding_research_results_stress"


@dataclass
class _GroupEntry:
    best_group: str
    seed: str = ""


def build_ew_series(mkt_df: pd.DataFrame, syms: list[str]) -> pd.DataFrame:
    """Exact daily equal-weight close index (base=1000) for a stock universe."""
    sub = mkt_df[mkt_df["symbol"].isin(syms)].sort_values(["symbol", "date"]).copy()
    sub["ret"] = sub.groupby("symbol")["close"].pct_change().clip(-0.22, 0.22)
    ew = sub.groupby("date", sort=True)["ret"].mean().fillna(0.0)
    dates = ew.index.tolist()
    vals = 1000.0 * np.cumprod(1.0 + ew.to_numpy(dtype=np.float64))
    return pd.DataFrame({"date": dates, "close": vals, "ret": ew.to_numpy(dtype=np.float64)})


def build_exposure_map(
    dates: list[str],
    closes: np.ndarray,
    ma_window: int = 20,
    confirm_days: int = 1,
    band: float = 0.0,
    below_exp: float = 0.0,
) -> dict[str, float]:
    """Build strictly causal exposure schedule (computed using close <= t only).

    - `band > 0`: hysteresis band: enter 1.0 when close > MA*(1+band), exit to `below_exp` when close < MA*(1-band).
    - `confirm_days >= 2`: require `confirm_days` consecutive days above/below MA to flip state.
    """
    s = pd.Series(closes, dtype=np.float64)
    ma = s.rolling(ma_window, min_periods=ma_window).mean().to_numpy()
    state = 1.0
    above_streak = 0
    below_streak = 0
    out: dict[str, float] = {}
    for i, d in enumerate(dates):
        m = ma[i]
        c = closes[i]
        if np.isnan(m) or m <= 0:
            out[str(d)] = 1.0
            continue
        if band > 0.0:
            if c > m * (1.0 + band):
                state = 1.0
            elif c < m * (1.0 - band):
                state = below_exp
        elif confirm_days > 1:
            if c >= m:
                above_streak += 1
                below_streak = 0
                if above_streak >= confirm_days:
                    state = 1.0
            else:
                below_streak += 1
                above_streak = 0
                if below_streak >= confirm_days:
                    state = below_exp
        else:
            state = 1.0 if c >= m else below_exp
        out[str(d)] = state
    return out


def combine_exposure_maps(
    map_a: dict[str, float],
    map_b: dict[str, float],
    dates: list[str],
    mode: str = "blend50",
) -> dict[str, float]:
    out: dict[str, float] = {}
    for d in dates:
        a = map_a.get(d, 1.0)
        b = map_b.get(d, 1.0)
        if mode == "blend50":
            out[d] = 0.5 * a + 0.5 * b
        elif mode == "and":
            out[d] = 1.0 if (a > 0.5 and b > 0.5) else 0.0
        elif mode == "or":
            out[d] = 1.0 if (a > 0.5 or b > 0.5) else 0.0
        else:
            raise ValueError(mode)
    return out


def compute_passive_timed_benchmark(
    mkt_df: pd.DataFrame,
    syms: list[str],
    signal_dates: list[str],
    all_dates: list[str],
    exposure_map: dict[str, float] | None,
    mode: str = "O2O",
    buy_cost: float = BUY_COST_RATE,
    sell_cost: float = SELL_COST_RATE,
) -> pd.DataFrame:
    """Exact fee-adjusted passive equal-weight benchmark under the SAME timing schedule & cost rate.

    For O2O on signal date t (exec_date = t+1):
      - Holding return from open(t+1) to open(t+2) equals equal-weight average of (open_{t+2}/open_{t+1} - 1).
      - When target exposure changes from prev_exp to cur_exp, pay buy_cost on increases and sell_cost on decreases!
    """
    sub = mkt_df[mkt_df["symbol"].isin(syms)].sort_values(["symbol", "date"]).copy()
    if mode == "O2O":
        sub["next_open"] = sub.groupby("symbol")["open"].shift(-1)
        sub["step_ret"] = (sub["next_open"] / sub["open"] - 1.0).clip(-0.22, 0.22)
        day_ret_map = sub.groupby("date")["step_ret"].mean().to_dict()
    else:
        sub["next_close"] = sub.groupby("symbol")["close"].shift(-1)
        sub["step_ret"] = (sub["next_close"] / sub["close"] - 1.0).clip(-0.22, 0.22)
        day_ret_map = sub.groupby("date")["step_ret"].mean().to_dict()

    date_to_idx = {d: i for i, d in enumerate(all_dates)}
    rows = []
    prev_exp = 0.0
    switches = 0
    for sig_d in signal_dates:
        idx = date_to_idx[sig_d]
        exec_d = sig_d if mode == "C2C" else all_dates[idx + 1]
        cur_exp = 1.0 if exposure_map is None else float(exposure_map.get(sig_d, 1.0))
        delta = cur_exp - prev_exp
        if abs(delta) > 1e-6 and prev_exp > 0 or (abs(delta) > 1e-6 and len(rows) > 0):
            switches += 1
        cost = (delta * buy_cost) if delta > 0 else ((-delta) * sell_cost)
        raw_r = float(day_ret_map.get(exec_d, 0.0))
        if np.isnan(raw_r):
            raw_r = 0.0
        gross_r = cur_exp * raw_r
        net_r = (1.0 - cost) * (1.0 + gross_r) - 1.0
        rows.append(
            {
                "date": sig_d,
                "exec_date": exec_d,
                "gross_ret": gross_r,
                "net_ret": net_r,
                "one_way_turnover": 0.5 * abs(delta),
                "equity_exposure": cur_exp,
                "cost": cost,
            }
        )
        prev_exp = cur_exp
    df = pd.DataFrame(rows)
    df.attrs["switches"] = switches
    return df


def summarize_daily_df(df: pd.DataFrame, label: str = "") -> dict[str, Any]:
    net = df["net_ret"].to_numpy(dtype=np.float64)
    gross = df["gross_ret"].to_numpy(dtype=np.float64)
    n = len(net)
    eq = np.cumprod(1.0 + net)
    cum_net = float(eq[-1] - 1.0)
    cum_gross = float(np.prod(1.0 + gross) - 1.0)
    cagr = float((1.0 + cum_net) ** (242.0 / n) - 1.0) if n > 0 else 0.0
    peaks = np.maximum.accumulate(eq)
    mdd = float(np.min(eq / peaks - 1.0))
    std = float(np.std(net, ddof=1))
    sharpe = float((np.mean(net) / std) * math.sqrt(242.0)) if std > 1e-12 else 0.0
    calmar = float(cagr / abs(mdd)) if abs(mdd) > 1e-9 else 0.0
    avg_turn = float(df["one_way_turnover"].mean()) if "one_way_turnover" in df.columns else 0.0
    avg_exp = float(df["equity_exposure"].mean()) if "equity_exposure" in df.columns else 1.0

    yrs: dict[str, float] = {}
    tmp = df.copy()
    tmp["yr"] = tmp["date"].str.slice(0, 4)
    for y, g in tmp.groupby("yr"):
        yrs[f"y{y}"] = float(np.prod(1.0 + g["net_ret"].to_numpy(dtype=np.float64)) - 1.0)

    return {
        "label": label,
        "cum_gross": cum_gross,
        "cum_net": cum_net,
        "cagr": cagr,
        "max_dd": mdd,
        "sharpe": sharpe,
        "calmar": calmar,
        "avg_turn": avg_turn,
        "avg_exp": avg_exp,
        **yrs,
    }


def count_exposure_switches(exposure_map: dict[str, float], dates: list[str]) -> int:
    vals = [float(exposure_map.get(d, 1.0)) for d in dates]
    return sum(1 for i in range(1, len(vals)) if abs(vals[i] - vals[i - 1]) > 1e-6)


def compute_active_stats(
    strat_df: pd.DataFrame,
    bench_df: pd.DataFrame,
    nw_lags: int = 5,
    n_boot: int = 5000,
    block_len: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Statistical significance of daily active return (strat_net - bench_net)."""
    m = pd.merge(
        strat_df[["date", "net_ret"]].rename(columns={"net_ret": "s_ret"}),
        bench_df[["date", "net_ret"]].rename(columns={"net_ret": "b_ret"}),
        on="date",
        how="inner",
    ).sort_values("date")
    diff = (m["s_ret"] - m["b_ret"]).to_numpy(dtype=np.float64)
    n = len(diff)
    mean_d = float(np.mean(diff))
    ann_alpha_arith = mean_d * 242.0
    ann_te = float(np.std(diff, ddof=1) * math.sqrt(242.0))
    ir = float(ann_alpha_arith / ann_te) if ann_te > 1e-12 else 0.0

    # Newey-West HAC variance
    xc = diff - mean_d
    gamma0 = float(np.dot(xc, xc) / n)
    nw_var = gamma0
    for lag in range(1, nw_lags + 1):
        w = 1.0 - lag / (nw_lags + 1.0)
        g_l = float(np.dot(xc[lag:], xc[:-lag]) / n)
        nw_var += 2.0 * w * g_l
    se_nw = math.sqrt(max(nw_var, 1e-18) / n)
    t_nw = float(mean_d / se_nw)
    # Normal one-sided p-value using erfc
    p_one_sided = 0.5 * math.erfc(t_nw / math.sqrt(2.0))

    # Stationary/circular block bootstrap of cumulative active return spread
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / block_len))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offsets = np.arange(block_len)
    idx = (starts[:, :, None] + offsets[None, None, :]) % n
    idx = idx.reshape(n_boot, -1)[:, :n]
    boot_s = m["s_ret"].to_numpy(dtype=np.float64)[idx]
    boot_b = m["b_ret"].to_numpy(dtype=np.float64)[idx]
    boot_spread = np.prod(1.0 + boot_s, axis=1) - np.prod(1.0 + boot_b, axis=1)
    boot_prob_pos = float(np.mean(boot_spread > 0.0))
    boot_ci_low, boot_ci_high = float(np.percentile(boot_spread, 2.5)), float(np.percentile(boot_spread, 97.5))
    boot_med = float(np.median(boot_spread))

    # Monthly, yearly, and rolling-252d win rates
    m["ym"] = m["date"].str.slice(0, 7)
    m["yr"] = m["date"].str.slice(0, 4)
    m_s = m.groupby("ym")["s_ret"].apply(lambda x: float(np.prod(1.0 + x) - 1.0))
    m_b = m.groupby("ym")["b_ret"].apply(lambda x: float(np.prod(1.0 + x) - 1.0))
    monthly_win = float(np.mean((m_s - m_b) > 0.0))
    y_s = m.groupby("yr")["s_ret"].apply(lambda x: float(np.prod(1.0 + x) - 1.0))
    y_b = m.groupby("yr")["b_ret"].apply(lambda x: float(np.prod(1.0 + x) - 1.0))
    yearly_win = float(np.mean((y_s - y_b) > 0.0))

    # Rolling 252-day cumulative return comparison
    s_eq = np.concatenate([[1.0], np.cumprod(1.0 + m["s_ret"].to_numpy(dtype=np.float64))])
    b_eq = np.concatenate([[1.0], np.cumprod(1.0 + m["b_ret"].to_numpy(dtype=np.float64))])
    if n > 252:
        r252_s = s_eq[252:] / s_eq[:-252] - 1.0
        r252_b = b_eq[252:] / b_eq[:-252] - 1.0
        roll1y_win = float(np.mean(r252_s > r252_b))
        roll1y_med_spread = float(np.median(r252_s - r252_b))
    else:
        roll1y_win = float("nan")
        roll1y_med_spread = float("nan")

    cum_spread = float(s_eq[-1] - b_eq[-1])
    return {
        "n_days": n,
        "cum_spread": cum_spread,
        "ann_alpha_arith": ann_alpha_arith,
        "ann_te": ann_te,
        "ir": ir,
        "t_nw": t_nw,
        "p_one_sided": p_one_sided,
        "boot_prob_pos": boot_prob_pos,
        "boot_med_spread": boot_med,
        "boot_ci95_low": boot_ci_low,
        "boot_ci95_high": boot_ci_high,
        "monthly_win": monthly_win,
        "yearly_win": yearly_win,
        "roll1y_win": roll1y_win,
        "roll1y_med_spread": roll1y_med_spread,
    }


def evaluate_crisis_windows(
    strat_res: BacktestResult,
    bench_df: pd.DataFrame,
    csi800_df: pd.DataFrame,
) -> list[dict[str, Any]]:
    windows = [
        ("2022熊市急跌", "2022-01-04", "2022-04-26"),
        ("2024年初微盘踩踏", "2024-01-02", "2024-02-05"),
        ("2024-924逼空与回撤", "2024-09-24", "2024-10-15"),
        ("2026最新7M下行盲测", "2026-04-21", "2026-11-26"),
    ]
    sdf = strat_res.daily_df
    csi = csi800_df.sort_values("date").copy()
    csi["ret"] = csi["close"].pct_change().fillna(0.0)
    rows = []
    for wname, ds, de in windows:
        sub_s = sdf[(sdf["date"] >= ds) & (sdf["date"] <= de)]
        sub_b = bench_df[(bench_df["date"] >= ds) & (bench_df["date"] <= de)]
        sub_c = csi[(csi["date"] >= ds) & (csi["date"] <= de)]
        if sub_s.empty:
            continue
        s_eq = np.cumprod(1.0 + sub_s["net_ret"].to_numpy(dtype=np.float64))
        b_eq = np.cumprod(1.0 + sub_b["net_ret"].to_numpy(dtype=np.float64))
        c_eq = np.cumprod(1.0 + sub_c["ret"].to_numpy(dtype=np.float64))
        s_ret = float(s_eq[-1] - 1.0)
        b_ret = float(b_eq[-1] - 1.0)
        c_ret = float(c_eq[-1] - 1.0)
        s_mdd = float(np.min(s_eq / np.maximum.accumulate(s_eq) - 1.0))
        b_mdd = float(np.min(b_eq / np.maximum.accumulate(b_eq) - 1.0))
        c_mdd = float(np.min(c_eq / np.maximum.accumulate(c_eq) - 1.0))
        rows.append(
            {
                "window": wname,
                "range": f"{ds}~{de}",
                "n_days": len(sub_s),
                "strat_ret": s_ret,
                "strat_mdd": s_mdd,
                "avg_exp": float(sub_s["equity_exposure"].mean()),
                "timed_ew_ret": b_ret,
                "timed_ew_mdd": b_mdd,
                "csi800_ret": c_ret,
                "csi800_mdd": c_mdd,
                "alpha_vs_timed_ew": s_ret - b_ret,
                "alpha_vs_csi800": s_ret - c_ret,
            }
        )
    return rows


def compute_rank_ic_and_quintiles(sig_df: pd.DataFrame, mkt_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute annual 5d C2C and 5d O2O Rank IC + 5-year quintiles on any signal DataFrame."""
    m = mkt_df.sort_values(["symbol", "date"]).copy()
    m["fwd5_c2c"] = m.groupby("symbol")["close"].shift(-5) / m["close"] - 1.0
    m["open_t1"] = m.groupby("symbol")["open"].shift(-1)
    m["open_t6"] = m.groupby("symbol")["open"].shift(-6)
    m["fwd5_o2o"] = m["open_t6"] / m["open_t1"] - 1.0

    # Deduplicate daily symbol predictions (highest expected_return)
    dedup = (
        sig_df.sort_values(["date", "expected_return"], ascending=[True, False])
        .drop_duplicates(subset=["date", "symbol"], keep="first")
    )
    j = pd.merge(dedup[["date", "symbol", "expected_return", "last_price"]], m[["date", "symbol", "fwd5_c2c", "fwd5_o2o"]], on=["date", "symbol"], how="inner")
    j = j.dropna(subset=["fwd5_c2c", "fwd5_o2o"])
    j["yr"] = j["date"].str.slice(0, 4)

    ic_rows = []
    for yr, g in list(j.groupby("yr")) + [("5Y_ALL", j)]:
        daily_c2c = []
        daily_o2o = []
        for _d, dg in g.groupby("date"):
            if len(dg) < 20:
                continue
            r1 = dg["expected_return"].corr(dg["fwd5_c2c"], method="spearman")
            r2 = dg["expected_return"].corr(dg["fwd5_o2o"], method="spearman")
            if pd.notna(r1):
                daily_c2c.append(float(r1))
            if pd.notna(r2):
                daily_o2o.append(float(r2))
        c2c_arr = np.array(daily_c2c, dtype=np.float64)
        o2o_arr = np.array(daily_o2o, dtype=np.float64)
        ic_rows.append(
            {
                "year": yr,
                "n_days": len(c2c_arr),
                "ic_5d_c2c": float(c2c_arr.mean()),
                "ir_5d_c2c": float((c2c_arr.mean() / c2c_arr.std(ddof=1)) * math.sqrt(242.0)) if len(c2c_arr) > 2 else 0.0,
                "ic_5d_o2o": float(o2o_arr.mean()),
                "ir_5d_o2o": float((o2o_arr.mean() / o2o_arr.std(ddof=1)) * math.sqrt(242.0)) if len(o2o_arr) > 2 else 0.0,
            }
        )

    # Quintiles on 5d O2O
    j["pct"] = j.groupby("date")["expected_return"].rank(pct=True)
    j["q"] = pd.cut(j["pct"], bins=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0001], labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
    pool_mean = float(j["fwd5_o2o"].mean())
    q_rows = []
    for qn, qg in j.groupby("q", observed=False):
        mu = float(qg["fwd5_o2o"].mean())
        q_rows.append(
            {
                "bucket": str(qn),
                "count": int(len(qg)),
                "mean_5d_o2o": mu,
                "ann_gross": mu * (242.0 / 5.0),
                "spread_vs_pool_5d": mu - pool_mean,
            }
        )
    return pd.DataFrame(ic_rows), pd.DataFrame(q_rows)


def filter_signals_by_liquidity(
    sig_df: pd.DataFrame,
    mkt_df: pd.DataFrame,
    min_avg_amount_20d: float,
) -> pd.DataFrame:
    """Strictly causal 20-day rolling average daily turnover (CNY) filter (`close * volume_lots * 100`)."""
    m = mkt_df.sort_values(["symbol", "date"]).copy()
    m["est_amount"] = m["close"].astype(np.float64) * m["volume"].astype(np.float64) * 100.0
    m["avg_amt20"] = m.groupby("symbol")["est_amount"].transform(lambda s: s.rolling(20, min_periods=5).mean())
    merged = pd.merge(sig_df, m[["date", "symbol", "avg_amt20"]], on=["date", "symbol"], how="left")
    return merged[merged["avg_amt20"] >= min_avg_amount_20d].drop(columns=["avg_amt20"]).copy()


def main() -> None:
    t0 = time.time()
    STRESS_OUT.mkdir(parents=True, exist_ok=True)
    universes = load_universe_configs(DEFAULT_MARKET_DB, DEFAULT_INDEX_DB)
    mkt_df = pd.read_parquet(CACHE_5YR / "market_5yr.parquet")
    bench_df_raw = pd.read_parquet(CACHE_5YR / "benchmarks_5yr.parquet")

    print("[stress] computing vectorized 32 features for strict55/final28...", flush=True)
    sym_feats: dict[str, dict[str, Any]] = {}
    for sym, g in mkt_df.groupby("symbol", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        dates, cl, X = compute_symbol_features_vectorized(g)
        if len(dates) > 0:
            sym_feats[str(sym)] = {"dates": dates, "close": cl, "X": X}

    print("[stress] generating 20-quarter zero-leakage h=5 Walk-Forward signals (strict55 & final28)...", flush=True)
    s55_sig = generate_walkforward_signals("strict55", universes["strict55"], sym_feats, horizon=5)
    f28_sig = generate_walkforward_signals("final28", universes["final28"], sym_feats, horizon=5)

    # Build market stores (2022-01-04 ~ 2026-11-27)
    s55_syms = universes["strict55"]["unique_symbols"]
    f28_syms = universes["final28"]["unique_symbols"]
    mkt_s55 = MarketDataStore(mkt_df[mkt_df["symbol"].isin(s55_syms)], bench_df_raw, min_date="2022-01-04", max_signal_date="2026-11-26")
    mkt_f28 = MarketDataStore(mkt_df[mkt_df["symbol"].isin(f28_syms)], bench_df_raw, min_date="2022-01-04", max_signal_date="2026-11-26")
    sig_dates = mkt_s55.signal_dates
    all_dates = mkt_s55.all_dates
    print(f"[stress] signal_dates={len(sig_dates)} ({sig_dates[0]} ~ {sig_dates[-1]})", flush=True)

    # Pre-build EW and CSI800 series (full 2020~2026 so MA60 is warm on 2022-01-04!)
    ew_s55_df = build_ew_series(mkt_df, s55_syms)
    ew_f28_df = build_ew_series(mkt_df, f28_syms)
    csi800_df = (
        bench_df_raw[["date", "sh000906_close"]]
        .rename(columns={"sh000906_close": "close"})
        .dropna(subset=["close"])
        .sort_values("date")
        .reset_index(drop=True)
    )

    # Align exposure maps helper
    ew_s55_dates, ew_s55_cl = ew_s55_df["date"].tolist(), ew_s55_df["close"].to_numpy(dtype=np.float64)
    ew_f28_dates, ew_f28_cl = ew_f28_df["date"].tolist(), ew_f28_df["close"].to_numpy(dtype=np.float64)
    csi_dates, csi_cl = csi800_df["date"].tolist(), csi800_df["close"].to_numpy(dtype=np.float64)

    book_s55_p5 = DailySignalBook(s55_sig, min_price=5.0, exp_ret_transform="raw")
    book_f28_p5 = DailySignalBook(f28_sig, min_price=5.0, exp_ret_transform="raw")

    # =========================================================================
    # TEST 1: TIMING ROBUSTNESS, ANTI-WHIPSAW & MA WINDOW PLATEAU
    # =========================================================================
    print("\n=== TEST 1: Timing Robustness, Anti-Whipsaw & MA-Length Plateau ===", flush=True)
    timing_configs_s55: list[tuple[str, dict[str, float] | None]] = [
        ("NoTiming (100%)", None),
        ("EW_MA10 (0%)", build_exposure_map(ew_s55_dates, ew_s55_cl, ma_window=10)),
        ("EW_MA15 (0%)", build_exposure_map(ew_s55_dates, ew_s55_cl, ma_window=15)),
        ("EW_MA20 (0%)", build_exposure_map(ew_s55_dates, ew_s55_cl, ma_window=20)),
        ("EW_MA20_2dConfirm", build_exposure_map(ew_s55_dates, ew_s55_cl, ma_window=20, confirm_days=2)),
        ("EW_MA20_Band1%", build_exposure_map(ew_s55_dates, ew_s55_cl, ma_window=20, band=0.01)),
        ("EW_MA30 (0%)", build_exposure_map(ew_s55_dates, ew_s55_cl, ma_window=30)),
        ("EW_MA40 (0%)", build_exposure_map(ew_s55_dates, ew_s55_cl, ma_window=40)),
        ("EW_MA60 (0%)", build_exposure_map(ew_s55_dates, ew_s55_cl, ma_window=60)),
        ("CSI800_MA20 (0%)", build_exposure_map(csi_dates, csi_cl, ma_window=20)),
        ("CSI800_MA20_2dConfirm", build_exposure_map(csi_dates, csi_cl, ma_window=20, confirm_days=2)),
        ("CSI800_MA20_Band1%", build_exposure_map(csi_dates, csi_cl, ma_window=20, band=0.01)),
        ("CSI800_MA30 (0%)", build_exposure_map(csi_dates, csi_cl, ma_window=30)),
        (
            "Blend50_50_MA20 (EW+CSI800)",
            combine_exposure_maps(
                build_exposure_map(ew_s55_dates, ew_s55_cl, ma_window=20),
                build_exposure_map(csi_dates, csi_cl, ma_window=20),
                sig_dates,
                "blend50",
            ),
        ),
        (
            "Blend50_50_MA20_2dConfirm",
            combine_exposure_maps(
                build_exposure_map(ew_s55_dates, ew_s55_cl, ma_window=20, confirm_days=2),
                build_exposure_map(csi_dates, csi_cl, ma_window=20, confirm_days=2),
                sig_dates,
                "blend50",
            ),
        ),
        (
            "Blend50_50_MA20_Band1%",
            combine_exposure_maps(
                build_exposure_map(ew_s55_dates, ew_s55_cl, ma_window=20, band=0.01),
                build_exposure_map(csi_dates, csi_cl, ma_window=20, band=0.01),
                sig_dates,
                "blend50",
            ),
        ),
        (
            "Blend50_50_MA30",
            combine_exposure_maps(
                build_exposure_map(ew_s55_dates, ew_s55_cl, ma_window=30),
                build_exposure_map(csi_dates, csi_cl, ma_window=30),
                sig_dates,
                "blend50",
            ),
        ),
        (
            "Resonance_AND_MA20",
            combine_exposure_maps(
                build_exposure_map(ew_s55_dates, ew_s55_cl, ma_window=20),
                build_exposure_map(csi_dates, csi_cl, ma_window=20),
                sig_dates,
                "and",
            ),
        ),
        (
            "Resonance_OR_MA20",
            combine_exposure_maps(
                build_exposure_map(ew_s55_dates, ew_s55_cl, ma_window=20),
                build_exposure_map(csi_dates, csi_cl, ma_window=20),
                sig_dates,
                "or",
            ),
        ),
    ]

    timing_rows = []
    saved_daily: dict[str, pd.DataFrame] = {}
    saved_bench: dict[str, pd.DataFrame] = {}

    for tname, exp_map in timing_configs_s55:
        res = run_fixed_period_backtest(
            name=f"s55_K30_T20_{tname}",
            pool="strict55",
            market=mkt_s55,
            signals=book_s55_p5,
            top_k=30,
            period_T=20,
            max_per_group=2,
            mode="O2O",
            overlapping=True,
            custom_exposure_map=exp_map,
        )
        bench_ew = compute_passive_timed_benchmark(mkt_df, s55_syms, sig_dates, all_dates, exp_map, mode="O2O")
        s_sum = summarize_daily_df(res.daily_df, tname)
        b_sum = summarize_daily_df(bench_ew, f"PassiveEW_{tname}")
        sw = 0 if exp_map is None else count_exposure_switches(exp_map, sig_dates)
        row = {
            "pool": "strict55",
            "timing": tname,
            "switches_5y": sw,
            "switches_per_yr": round(sw / (len(sig_dates) / 242.0), 1),
            **{k: v for k, v in s_sum.items() if k != "label"},
            "passive_ew_net": b_sum["cum_net"],
            "passive_ew_mdd": b_sum["max_dd"],
            "active_alpha_5y": s_sum["cum_net"] - b_sum["cum_net"],
            "active_cagr_diff": s_sum["cagr"] - b_sum["cagr"],
        }
        timing_rows.append(row)
        if tname in ("NoTiming (100%)", "EW_MA20 (0%)", "CSI800_MA20 (0%)", "Blend50_50_MA20 (EW+CSI800)", "Blend50_50_MA20_2dConfirm", "Blend50_50_MA20_Band1%"):
            saved_daily[f"s55_{tname}"] = res.daily_df
            saved_bench[f"s55_{tname}"] = bench_ew
        print(
            f"  [s55] {tname:28s} | Net={row['cum_net']:+6.1%} CAGR={row['cagr']:+5.1%} MDD={row['max_dd']:+6.1%} "
            f"Sh={row['sharpe']:.2f} Turn={row['avg_turn']:4.1%} Sw/yr={row['switches_per_yr']:4.1f} | "
            f"PassEW={row['passive_ew_net']:+6.1%} Alpha={row['active_alpha_5y']:+6.1%}",
            flush=True,
        )

    # Also test key timing rules on final28 (Top20 & Top30)
    timing_configs_f28 = [
        ("NoTiming (100%)", None),
        ("EW_MA20 (0%)", build_exposure_map(ew_f28_dates, ew_f28_cl, ma_window=20)),
        ("CSI800_MA20 (0%)", build_exposure_map(csi_dates, csi_cl, ma_window=20)),
        (
            "Blend50_50_MA20 (EW+CSI800)",
            combine_exposure_maps(
                build_exposure_map(ew_f28_dates, ew_f28_cl, ma_window=20),
                build_exposure_map(csi_dates, csi_cl, ma_window=20),
                sig_dates,
                "blend50",
            ),
        ),
        (
            "Blend50_50_MA20_2dConfirm",
            combine_exposure_maps(
                build_exposure_map(ew_f28_dates, ew_f28_cl, ma_window=20, confirm_days=2),
                build_exposure_map(csi_dates, csi_cl, ma_window=20, confirm_days=2),
                sig_dates,
                "blend50",
            ),
        ),
        (
            "Blend50_50_MA20_Band1%",
            combine_exposure_maps(
                build_exposure_map(ew_f28_dates, ew_f28_cl, ma_window=20, band=0.01),
                build_exposure_map(csi_dates, csi_cl, ma_window=20, band=0.01),
                sig_dates,
                "blend50",
            ),
        ),
    ]
    for k_f28 in (20, 30):
        for tname, exp_map in timing_configs_f28:
            res = run_fixed_period_backtest(
                name=f"f28_K{k_f28}_T20_{tname}",
                pool="final28",
                market=mkt_f28,
                signals=book_f28_p5,
                top_k=k_f28,
                period_T=20,
                max_per_group=2,
                mode="O2O",
                overlapping=True,
                custom_exposure_map=exp_map,
            )
            bench_ew = compute_passive_timed_benchmark(mkt_df, f28_syms, sig_dates, all_dates, exp_map, mode="O2O")
            s_sum = summarize_daily_df(res.daily_df, tname)
            b_sum = summarize_daily_df(bench_ew, f"PassiveEW_{tname}")
            sw = 0 if exp_map is None else count_exposure_switches(exp_map, sig_dates)
            row = {
                "pool": f"final28_K{k_f28}",
                "timing": tname,
                "switches_5y": sw,
                "switches_per_yr": round(sw / (len(sig_dates) / 242.0), 1),
                **{k: v for k, v in s_sum.items() if k != "label"},
                "passive_ew_net": b_sum["cum_net"],
                "passive_ew_mdd": b_sum["max_dd"],
                "active_alpha_5y": s_sum["cum_net"] - b_sum["cum_net"],
                "active_cagr_diff": s_sum["cagr"] - b_sum["cagr"],
            }
            timing_rows.append(row)
            if k_f28 == 20 and tname in ("EW_MA20 (0%)", "Blend50_50_MA20 (EW+CSI800)", "Blend50_50_MA20_2dConfirm"):
                saved_daily[f"f28K20_{tname}"] = res.daily_df
                saved_bench[f"f28K20_{tname}"] = bench_ew
            print(
                f"  [f28 K{k_f28}] {tname:28s} | Net={row['cum_net']:+6.1%} CAGR={row['cagr']:+5.1%} MDD={row['max_dd']:+6.1%} "
                f"Sh={row['sharpe']:.2f} Turn={row['avg_turn']:4.1%} | PassEW={row['passive_ew_net']:+6.1%} Alpha={row['active_alpha_5y']:+6.1%}",
                flush=True,
            )

    pd.DataFrame(timing_rows).to_csv(STRESS_OUT / "stress_timing_whipsaw.csv", index=False)

    # =========================================================================
    # TEST 2: COST / SLIPPAGE MULTIPLIER & EXECUTION LATENCY (T+2 OPEN)
    # =========================================================================
    print("\n=== TEST 2: Cost Stress (1x / 1.5x / 2x / 3x) & T+2 Signal Delay ===", flush=True)
    cost_rows = []
    s55_blend = dict(timing_configs_s55)["Blend50_50_MA20 (EW+CSI800)"]
    s55_blend_2d = dict(timing_configs_s55)["Blend50_50_MA20_2dConfirm"]
    s55_ew_ma20 = dict(timing_configs_s55)["EW_MA20 (0%)"]
    f28_blend = dict(timing_configs_f28)["Blend50_50_MA20 (EW+CSI800)"]
    f28_blend_2d = dict(timing_configs_f28)["Blend50_50_MA20_2dConfirm"]

    stress_targets = [
        ("strict55_K30_T20_EW_MA20", "strict55", mkt_s55, book_s55_p5, s55_syms, 30, s55_ew_ma20),
        ("strict55_K30_T20_Blend50", "strict55", mkt_s55, book_s55_p5, s55_syms, 30, s55_blend),
        ("strict55_K30_T20_Blend50_2d", "strict55", mkt_s55, book_s55_p5, s55_syms, 30, s55_blend_2d),
        ("final28_K20_T20_Blend50", "final28", mkt_f28, book_f28_p5, f28_syms, 20, f28_blend),
        ("final28_K20_T20_Blend50_2d", "final28", mkt_f28, book_f28_p5, f28_syms, 20, f28_blend_2d),
    ]
    scenarios = [
        ("1.0x Cost (O2O)", 1.0, 0, "O2O"),
        ("1.5x Cost (O2O)", 1.5, 0, "O2O"),
        ("2.0x Cost (O2O)", 2.0, 0, "O2O"),
        ("3.0x Cost (O2O)", 3.0, 0, "O2O"),
        ("1.0x Cost + T+2 Delay", 1.0, 1, "O2O"),
        ("2.0x Cost + T+2 Delay", 2.0, 1, "O2O"),
        ("1.0x Cost (C2C)", 1.0, 0, "C2C"),
        ("2.0x Cost (C2C)", 2.0, 0, "C2C"),
    ]
    for sname, pname, mstore, sbook, psyms, tk, emap in stress_targets:
        for sc_name, mult, lag, md in scenarios:
            bc, sc = BUY_COST_RATE * mult, SELL_COST_RATE * mult
            res = run_fixed_period_backtest(
                name=f"{sname}_{sc_name}",
                pool=pname,
                market=mstore,
                signals=sbook,
                top_k=tk,
                period_T=20,
                max_per_group=2,
                mode=md,
                overlapping=True,
                custom_exposure_map=emap,
                buy_cost_rate=bc,
                sell_cost_rate=sc,
                signal_lag=lag,
            )
            # Same-cost, same-timing passive benchmark (shift timing by lag too if delayed!)
            eff_emap = emap
            if lag > 0 and emap is not None:
                eff_emap = {sig_dates[i]: emap.get(sig_dates[max(0, i - lag)], 1.0) for i in range(len(sig_dates))}
            bench_ew = compute_passive_timed_benchmark(
                mkt_df, psyms, sig_dates, all_dates, eff_emap, mode=md, buy_cost=bc, sell_cost=sc
            )
            s_sum = summarize_daily_df(res.daily_df, sc_name)
            b_sum = summarize_daily_df(bench_ew, "bench")
            row = {
                "strategy": sname,
                "scenario": sc_name,
                "cost_mult": mult,
                "signal_lag": lag,
                "mode": md,
                **{k: v for k, v in s_sum.items() if k != "label"},
                "passive_ew_net": b_sum["cum_net"],
                "active_alpha_5y": s_sum["cum_net"] - b_sum["cum_net"],
            }
            cost_rows.append(row)
        print(
            f"  [cost] {sname}: 1x={cost_rows[-8]['cum_net']:+.1%} (Alpha {cost_rows[-8]['active_alpha_5y']:+.1%}) | "
            f"2x={cost_rows[-6]['cum_net']:+.1%} (Alpha {cost_rows[-6]['active_alpha_5y']:+.1%}) | "
            f"3x={cost_rows[-5]['cum_net']:+.1%} (Alpha {cost_rows[-5]['active_alpha_5y']:+.1%}) | "
            f"T+2={cost_rows[-4]['cum_net']:+.1%} (Alpha {cost_rows[-4]['active_alpha_5y']:+.1%})",
            flush=True,
        )
    pd.DataFrame(cost_rows).to_csv(STRESS_OUT / "stress_cost_latency.csv", index=False)

    # =========================================================================
    # TEST 3: LIQUIDITY FILTER STRESS (20d avg amount >= 50M / 100M / 200M CNY)
    # =========================================================================
    print("\n=== TEST 3: Liquidity Filter Stress (20d Avg Daily Turnover >= 50M / 100M / 200M CNY) ===", flush=True)
    liq_rows = []
    for pname, raw_sig, mstore, psyms, tk, emap in [
        ("strict55_K30_Blend50", s55_sig, mkt_s55, s55_syms, 30, s55_blend),
        ("strict55_K30_EW_MA20", s55_sig, mkt_s55, s55_syms, 30, s55_ew_ma20),
        ("final28_K20_Blend50", f28_sig, mkt_f28, f28_syms, 20, f28_blend),
    ]:
        bench_ew = compute_passive_timed_benchmark(mkt_df, psyms, sig_dates, all_dates, emap, mode="O2O")
        b_net = summarize_daily_df(bench_ew)["cum_net"]
        for liq_label, thresh in [("No Liq Filter (P>=5)", 0.0), ("Amt20 >= 50M CNY", 5e7), ("Amt20 >= 100M CNY", 1e8), ("Amt20 >= 200M CNY", 2e8)]:
            f_sig = raw_sig if thresh <= 0 else filter_signals_by_liquidity(raw_sig, mkt_df, thresh)
            cov_ratio = len(f_sig) / max(len(raw_sig), 1)
            bk = DailySignalBook(f_sig, min_price=5.0, exp_ret_transform="raw")
            res = run_fixed_period_backtest(
                name=f"{pname}_{liq_label}",
                pool=pname,
                market=mstore,
                signals=bk,
                top_k=tk,
                period_T=20,
                max_per_group=2,
                mode="O2O",
                overlapping=True,
                custom_exposure_map=emap,
            )
            s_sum = summarize_daily_df(res.daily_df, liq_label)
            row = {
                "strategy": pname,
                "liquidity_filter": liq_label,
                "signal_retention": cov_ratio,
                **{k: v for k, v in s_sum.items() if k != "label"},
                "passive_ew_net": b_net,
                "active_alpha_5y": s_sum["cum_net"] - b_net,
            }
            liq_rows.append(row)
            print(
                f"  [liq] {pname:22s} | {liq_label:20s} (keep {cov_ratio:5.1%}) | "
                f"Net={row['cum_net']:+6.1%} MDD={row['max_dd']:+6.1%} Sh={row['sharpe']:.2f} Alpha={row['active_alpha_5y']:+6.1%}",
                flush=True,
            )
    pd.DataFrame(liq_rows).to_csv(STRESS_OUT / "stress_liquidity.csv", index=False)

    # =========================================================================
    # TEST 4: SINGLE-START LUCK (20 OFFSETS) + CRISIS WINDOWS + STATISTICAL SIGNIFICANCE
    # =========================================================================
    print("\n=== TEST 4: Single-Start Offset Luck, Crisis Windows & Statistical Significance ===", flush=True)
    offset_rows = []
    for sname, mstore, sbook, tk, emap in [
        ("strict55_K30_T20_Blend50", mkt_s55, book_s55_p5, 30, s55_blend),
        ("strict55_K30_T20_EW_MA20", mkt_s55, book_s55_p5, 30, s55_ew_ma20),
        ("final28_K20_T20_Blend50", mkt_f28, book_f28_p5, 20, f28_blend),
    ]:
        nets = []
        sharpes = []
        mdds = []
        for off in range(20):
            r_off = run_fixed_period_backtest(
                name=f"{sname}_off{off}",
                pool=sname,
                market=mstore,
                signals=sbook,
                top_k=tk,
                period_T=20,
                max_per_group=2,
                mode="O2O",
                overlapping=False,
                offset=off,
                custom_exposure_map=emap,
            )
            sm = summarize_daily_df(r_off.daily_df)
            nets.append(sm["cum_net"])
            sharpes.append(sm["sharpe"])
            mdds.append(sm["max_dd"])
        r_ov = run_fixed_period_backtest(
            name=f"{sname}_overlap",
            pool=sname,
            market=mstore,
            signals=sbook,
            top_k=tk,
            period_T=20,
            max_per_group=2,
            mode="O2O",
            overlapping=True,
            custom_exposure_map=emap,
        )
        ov_sm = summarize_daily_df(r_ov.daily_df)
        row = {
            "strategy": sname,
            "overlap_net": ov_sm["cum_net"],
            "overlap_sharpe": ov_sm["sharpe"],
            "overlap_mdd": ov_sm["max_dd"],
            "off_min_net": float(np.min(nets)),
            "off_p25_net": float(np.percentile(nets, 25)),
            "off_med_net": float(np.median(nets)),
            "off_p75_net": float(np.percentile(nets, 75)),
            "off_max_net": float(np.max(nets)),
            "off_std_net": float(np.std(nets, ddof=1)),
            "off_min_sharpe": float(np.min(sharpes)),
            "off_med_sharpe": float(np.median(sharpes)),
            "off_max_sharpe": float(np.max(sharpes)),
        }
        offset_rows.append(row)
        print(
            f"  [offsets] {sname:26s} | Overlap={row['overlap_net']:+6.1%} (Sh {row['overlap_sharpe']:.2f}) | "
            f"20 Offsets: min={row['off_min_net']:+6.1%} med={row['off_med_net']:+6.1%} max={row['off_max_net']:+6.1%} (std={row['off_std_net']:.1%})",
            flush=True,
        )
    pd.DataFrame(offset_rows).to_csv(STRESS_OUT / "stress_offsets.csv", index=False)

    # Crisis windows & Statistical significance
    stat_rows = []
    crisis_all = []
    for label, d_key, mstore, sbook, psyms, tk, emap in [
        ("strict55_K30_T20_EW_MA20", "s55_EW_MA20 (0%)", mkt_s55, book_s55_p5, s55_syms, 30, s55_ew_ma20),
        ("strict55_K30_T20_Blend50", "s55_Blend50_50_MA20 (EW+CSI800)", mkt_s55, book_s55_p5, s55_syms, 30, s55_blend),
        ("strict55_K30_T20_Blend50_2d", "s55_Blend50_50_MA20_2dConfirm", mkt_s55, book_s55_p5, s55_syms, 30, s55_blend_2d),
        ("final28_K20_T20_EW_MA20", "f28K20_EW_MA20 (0%)", mkt_f28, book_f28_p5, f28_syms, 20, dict(timing_configs_f28)["EW_MA20 (0%)"]),
        ("final28_K20_T20_Blend50", "f28K20_Blend50_50_MA20 (EW+CSI800)", mkt_f28, book_f28_p5, f28_syms, 20, f28_blend),
        ("final28_K20_T20_Blend50_2d", "f28K20_Blend50_50_MA20_2dConfirm", mkt_f28, book_f28_p5, f28_syms, 20, f28_blend_2d),
    ]:
        res = run_fixed_period_backtest(
            name=label,
            pool=label,
            market=mstore,
            signals=sbook,
            top_k=tk,
            period_T=20,
            max_per_group=2,
            mode="O2O",
            overlapping=True,
            custom_exposure_map=emap,
        )
        bdf = saved_bench[d_key]
        st = compute_active_stats(res.daily_df, bdf)
        st["strategy"] = label
        stat_rows.append(st)
        print(
            f"  [stats] {label:28s} | Spread={st['cum_spread']:+6.1%} IR={st['ir']:+.2f} "
            f"NW-t={st['t_nw']:+.2f} (p={st['p_one_sided']:.4f}) BootP(>0)={st['boot_prob_pos']:5.1%} "
            f"Roll1YWin={st['roll1y_win']:5.1%} YrWin={st['yearly_win']:5.1%}",
            flush=True,
        )
        if label in ("strict55_K30_T20_Blend50", "final28_K20_T20_Blend50"):
            cw = evaluate_crisis_windows(res, bdf, csi800_df)
            for r in cw:
                r["strategy"] = label
                crisis_all.append(r)
    pd.DataFrame(stat_rows).to_csv(STRESS_OUT / "stress_significance.csv", index=False)
    pd.DataFrame(crisis_all).to_csv(STRESS_OUT / "stress_crisis_windows.csv", index=False)

    # =========================================================================
    # TEST 5: 100% INDEPENDENT ZERO-OVERLAP EXTERNAL POOL (`ext300`)
    # =========================================================================
    ext_pq = CACHE_5YR / "ext300_market_5yr.parquet"
    ext_meta_path = CACHE_5YR / "ext300_meta.json"
    if ext_pq.exists() and ext_meta_path.exists():
        print("\n=== TEST 5: 100% Independent Out-of-Universe Pool (`ext300`, 0% overlap with strict55/final28) ===", flush=True)
        ext_mkt = pd.read_parquet(ext_pq)
        ext_meta = json.loads(ext_meta_path.read_text())
        ext_groups: dict[str, list[str]] = ext_meta["groups"]
        ext_syms = sorted(ext_mkt["symbol"].unique().tolist())

        # Double-check zero overlap
        overlap = set(ext_syms) & (set(s55_syms) | set(f28_syms))
        assert len(overlap) == 0, f"Overlap detected: {overlap}"
        print(f"  [ext300] verified {len(ext_syms)} stocks across {len(ext_groups)} groups, overlap with strict55/final28 = 0!", flush=True)

        ext_feats: dict[str, dict[str, Any]] = {}
        for sym, g in ext_mkt.groupby("symbol", sort=False):
            g = g.sort_values("date").reset_index(drop=True)
            dates, cl, X = compute_symbol_features_vectorized(g)
            if len(dates) > 0:
                ext_feats[str(sym)] = {"dates": dates, "close": cl, "X": X}

        # 5a. Grouped Ridge WF (industry/liquidity groups)
        ext_pool_info = {
            "entries": [_GroupEntry(best_group=g) for g in sorted(ext_groups.keys())],
            "group_symbols": ext_groups,
        }
        ext_sig_grp = generate_walkforward_signals("ext300_grouped", ext_pool_info, ext_feats, horizon=5)

        # 5b. Global single-group Ridge WF ablation (does grouping itself help?)
        ext_global_info = {
            "entries": [_GroupEntry(best_group="ALL_EXT300")],
            "group_symbols": {"ALL_EXT300": ext_syms},
        }
        ext_sig_glob = generate_walkforward_signals("ext300_global", ext_global_info, ext_feats, horizon=5)

        ic_grp, q_grp = compute_rank_ic_and_quintiles(ext_sig_grp, ext_mkt)
        ic_glob, q_glob = compute_rank_ic_and_quintiles(ext_sig_glob, ext_mkt)
        ic_grp.to_csv(STRESS_OUT / "ext300_ic_grouped.csv", index=False)
        q_grp.to_csv(STRESS_OUT / "ext300_quintiles_grouped.csv", index=False)
        ic_glob.to_csv(STRESS_OUT / "ext300_ic_global.csv", index=False)
        print("  [ext300 Grouped h=5 WF Rank IC]:\n" + ic_grp.to_string(index=False), flush=True)
        print("  [ext300 Grouped h=5 WF Quintiles]:\n" + q_grp.to_string(index=False), flush=True)
        print("  [ext300 Global  h=5 WF Rank IC]:\n" + ic_glob.to_string(index=False), flush=True)

        mkt_ext = MarketDataStore(ext_mkt, bench_df_raw, min_date="2022-01-04", max_signal_date="2026-11-26")
        ext_sig_dates = mkt_ext.signal_dates
        ext_all_dates = mkt_ext.all_dates
        ew_ext_df = build_ew_series(ext_mkt, ext_syms)
        ew_ext_dates, ew_ext_cl = ew_ext_df["date"].tolist(), ew_ext_df["close"].to_numpy(dtype=np.float64)

        ext_ew_ma20 = build_exposure_map(ew_ext_dates, ew_ext_cl, ma_window=20)
        ext_csi_ma20 = build_exposure_map(csi_dates, csi_cl, ma_window=20)
        ext_blend = combine_exposure_maps(ext_ew_ma20, ext_csi_ma20, ext_sig_dates, "blend50")
        ext_blend_2d = combine_exposure_maps(
            build_exposure_map(ew_ext_dates, ew_ext_cl, ma_window=20, confirm_days=2),
            build_exposure_map(csi_dates, csi_cl, ma_window=20, confirm_days=2),
            ext_sig_dates,
            "blend50",
        )

        book_ext_grp = DailySignalBook(ext_sig_grp, min_price=5.0, exp_ret_transform="raw")
        book_ext_glob = DailySignalBook(ext_sig_glob, min_price=5.0, exp_ret_transform="raw")

        ext_rows = []
        for model_name, bk, mpg in [("ext300_Grouped_h5", book_ext_grp, 2), ("ext300_Global_h5", book_ext_glob, None)]:
            for tname, emap in [
                ("NoTiming (100%)", None),
                ("EW_MA20 (0%)", ext_ew_ma20),
                ("CSI800_MA20 (0%)", ext_csi_ma20),
                ("Blend50_50_MA20", ext_blend),
                ("Blend50_50_MA20_2d", ext_blend_2d),
            ]:
                for mult in (1.0, 2.0):
                    if mult == 2.0 and tname not in ("EW_MA20 (0%)", "Blend50_50_MA20"):
                        continue
                    bc, sc = BUY_COST_RATE * mult, SELL_COST_RATE * mult
                    res = run_fixed_period_backtest(
                        name=f"{model_name}_{tname}_{mult}x",
                        pool="ext300",
                        market=mkt_ext,
                        signals=bk,
                        top_k=30,
                        period_T=20,
                        max_per_group=mpg,
                        mode="O2O",
                        overlapping=True,
                        custom_exposure_map=emap,
                        buy_cost_rate=bc,
                        sell_cost_rate=sc,
                    )
                    bench_ew = compute_passive_timed_benchmark(
                        ext_mkt, ext_syms, ext_sig_dates, ext_all_dates, emap, mode="O2O", buy_cost=bc, sell_cost=sc
                    )
                    s_sum = summarize_daily_df(res.daily_df)
                    b_sum = summarize_daily_df(bench_ew)
                    st = compute_active_stats(res.daily_df, bench_ew) if mult == 1.0 and tname == "Blend50_50_MA20" else {}
                    row = {
                        "model": model_name,
                        "timing": tname,
                        "cost_mult": mult,
                        **{k: v for k, v in s_sum.items() if k != "label"},
                        "passive_ew_net": b_sum["cum_net"],
                        "passive_ew_mdd": b_sum["max_dd"],
                        "active_alpha_5y": s_sum["cum_net"] - b_sum["cum_net"],
                        "nw_t": st.get("t_nw", float("nan")),
                        "p_one_sided": st.get("p_one_sided", float("nan")),
                        "boot_prob_pos": st.get("boot_prob_pos", float("nan")),
                    }
                    ext_rows.append(row)
                    if model_name == "ext300_Grouped_h5" and mult == 1.0 and tname == "Blend50_50_MA20":
                        saved_daily["ext300_Blend50"] = res.daily_df
                        saved_bench["ext300_Blend50"] = bench_ew
                    print(
                        f"  [ext300] {model_name:18s} | {tname:18s} | {mult:.0f}x | Net={row['cum_net']:+6.1%} "
                        f"CAGR={row['cagr']:+5.1%} MDD={row['max_dd']:+6.1%} Sh={row['sharpe']:.2f} | "
                        f"PassEW={row['passive_ew_net']:+6.1%} Alpha={row['active_alpha_5y']:+6.1%}",
                        flush=True,
                    )
        pd.DataFrame(ext_rows).to_csv(STRESS_OUT / "stress_ext300.csv", index=False)
    else:
        print("[WARN] ext300 parquet not found; skipping TEST 5", flush=True)

    # =========================================================================
    # PLOT SUMMARY 4-PANEL STRESS-TEST OVERVIEW
    # =========================================================================
    make_stress_chart(
        saved_daily=saved_daily,
        saved_bench=saved_bench,
        csi800_df=csi800_df,
        timing_df=pd.DataFrame(timing_rows),
        cost_df=pd.DataFrame(cost_rows),
        offset_df=pd.DataFrame(offset_rows),
        out_path=ARTIFACT_DIR / "extreme_stress_test_overview.png",
    )
    print(f"\n[DONE] Extreme stress test suite completed in {time.time() - t0:.1f}s!", flush=True)


def make_stress_chart(
    saved_daily: dict[str, pd.DataFrame],
    saved_bench: dict[str, pd.DataFrame],
    csi800_df: pd.DataFrame,
    timing_df: pd.DataFrame,
    cost_df: pd.DataFrame,
    offset_df: pd.DataFrame,
    out_path: Path,
) -> None:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei", "Noto Sans CJK SC"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=150)

    # Panel 1: 5Y Equity Curves across 3 Pools under Blend50_50_MA20 (O2O) vs Benchmarks
    ax = axes[0, 0]
    curves = [
        ("s55_Blend50_50_MA20 (EW+CSI800)", "strict55 Top30 Blend50", "#1f77b4", 2.2, "-"),
        ("f28K20_Blend50_50_MA20 (EW+CSI800)", "final28 Top20 Blend50", "#2ca02c", 2.2, "-"),
        ("ext300_Blend50", "ext300 (0% Overlap) Blend50", "#d62728", 2.2, "-"),
    ]
    for key, label, col, lw, ls in curves:
        if key in saved_daily:
            df = saved_daily[key]
            dt = pd.to_datetime(df["date"])
            eq = np.cumprod(1.0 + df["net_ret"].to_numpy(dtype=np.float64))
            ax.plot(dt, eq, label=f"{label} ({eq[-1]-1:+.1%})", color=col, lw=lw, ls=ls)
    for bkey, blab, col in [
        ("s55_Blend50_50_MA20 (EW+CSI800)", "Passive strict55 EW+Blend50", "#1f77b4"),
        ("ext300_Blend50", "Passive ext300 EW+Blend50", "#d62728"),
    ]:
        if bkey in saved_bench:
            bdf = saved_bench[bkey]
            dt = pd.to_datetime(bdf["date"])
            eq = np.cumprod(1.0 + bdf["net_ret"].to_numpy(dtype=np.float64))
            ax.plot(dt, eq, label=f"{blab} ({eq[-1]-1:+.1%})", color=col, lw=1.3, ls="--", alpha=0.7)
    csi = csi800_df[(csi800_df["date"] >= "2022-01-04") & (csi800_df["date"] <= "2026-11-26")].copy()
    csi_eq = csi["close"].to_numpy(dtype=np.float64) / float(csi["close"].iloc[0])
    ax.plot(pd.to_datetime(csi["date"]), csi_eq, label=f"CSI 800 ({csi_eq[-1]-1:+.1%})", color="#7f7f7f", lw=1.4, ls=":")
    ax.axhline(1.0, color="black", lw=0.7, alpha=0.4)
    ax.set_title("1. 5Y Net Equity Across 3 Independent Pools (O2O, Blend50 MA20)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Cumulative NAV (Start = 1.0)")
    ax.legend(fontsize=7.8, loc="upper left")
    ax.grid(True, alpha=0.25)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # Panel 2: Cost & Execution Latency Stress (1x / 1.5x / 2x / 3x / T+2)
    ax = axes[0, 1]
    sc_order = ["1.0x Cost (O2O)", "1.5x Cost (O2O)", "2.0x Cost (O2O)", "3.0x Cost (O2O)", "1.0x Cost + T+2 Delay", "2.0x Cost + T+2 Delay"]
    sc_labels = ["1.0x\nO2O", "1.5x\nO2O", "2.0x\nO2O", "3.0x\nO2O", "1.0x\nT+2", "2.0x\nT+2"]
    x = np.arange(len(sc_order))
    w = 0.25
    for idx_s, (skey, slabel, col) in enumerate([
        ("strict55_K30_T20_Blend50", "strict55 Blend50", "#1f77b4"),
        ("final28_K20_T20_Blend50", "final28 Blend50", "#2ca02c"),
        ("strict55_K30_T20_EW_MA20", "strict55 EW_MA20", "#ff7f0e"),
    ]):
        sub = cost_df[cost_df["strategy"] == skey].set_index("scenario")
        vals = [sub.loc[s, "cum_net"] * 100.0 if s in sub.index else 0.0 for s in sc_order]
        bars = ax.bar(x + (idx_s - 1) * w, vals, width=w, label=slabel, color=col, alpha=0.88)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:+.0f}%", ha="center", va="bottom", fontsize=7)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(sc_labels, fontsize=8.5)
    ax.set_ylabel("5-Year Cumulative Net Return (%)")
    ax.set_title("2. Cost Multiplier (up to 3x Fees) & T+2 Delay Stress", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.5)
    ax.grid(True, axis="y", alpha=0.25)

    # Panel 3: MA-Window Plateau & Anti-Whipsaw Timing Comparison (strict55)
    ax = axes[1, 0]
    t_sub = timing_df[timing_df["pool"] == "strict55"]
    pick = [
        "NoTiming (100%)",
        "EW_MA10 (0%)",
        "EW_MA15 (0%)",
        "EW_MA20 (0%)",
        "EW_MA30 (0%)",
        "EW_MA40 (0%)",
        "EW_MA60 (0%)",
        "CSI800_MA20 (0%)",
        "Blend50_50_MA20 (EW+CSI800)",
        "Blend50_50_MA20_2dConfirm",
        "Blend50_50_MA20_Band1%",
    ]
    t_sub = t_sub.set_index("timing").reindex(pick).dropna(how="all")
    y_pos = np.arange(len(t_sub))
    net_vals = t_sub["cum_net"].to_numpy() * 100.0
    alp_vals = t_sub["active_alpha_5y"].to_numpy() * 100.0
    ax.barh(y_pos - 0.18, net_vals, height=0.35, color="#1f77b4", alpha=0.85, label="5Y Net Return (%)")
    ax.barh(y_pos + 0.18, alp_vals, height=0.35, color="#ff7f0e", alpha=0.85, label="Active Alpha vs Same-Timing EW (%)")
    ax.axvline(0.0, color="black", lw=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(t_sub.index, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Percentage (%)")
    ax.set_title("3. Timing MA-Length Plateau & Anti-Whipsaw (strict55 O2O)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, axis="x", alpha=0.25)

    # Panel 4: Single-Start Offset Luck (20 Offsets) vs Overlapping Tranches
    ax = axes[1, 1]
    labels = offset_df["strategy"].tolist()
    y_o = np.arange(len(labels))
    for i, r in offset_df.iterrows():
        ax.plot([r["off_min_net"] * 100, r["off_max_net"] * 100], [i, i], color="#7f7f7f", lw=3, alpha=0.5, label="20-Offset Min~Max" if i == 0 else "")
        ax.plot([r["off_p25_net"] * 100, r["off_p75_net"] * 100], [i, i], color="#1f77b4", lw=7, alpha=0.65, label="20-Offset IQR (P25~P75)" if i == 0 else "")
        ax.scatter([r["off_med_net"] * 100], [i], color="black", s=45, zorder=5, label="20-Offset Median" if i == 0 else "")
        ax.scatter([r["overlap_net"] * 100], [i], color="#d62728", marker="D", s=75, zorder=6, label="Overlapping Tranches (1/20 Daily)" if i == 0 else "")
        ax.text(r["off_max_net"] * 100 + 1.5, i, f"Ov {r['overlap_net']:+.1%}\n[{r['off_min_net']:+.0%}~{r['off_max_net']:+.0%}]", va="center", fontsize=8)
    ax.set_yticks(y_o)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_ylim(-0.55, len(labels) - 0.15)
    ax.set_xlabel("5-Year Cumulative Net Return (%)")
    ax.set_title("4. Single-Start Luck Dispersion (T=20) vs Overlapping Tranches", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper left", framealpha=0.92)
    ax.grid(True, axis="x", alpha=0.25)
    ax.set_xlim(left=min(0, offset_df["off_min_net"].min() * 100 - 5), right=offset_df["off_max_net"].max() * 100 + 26)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[chart] saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
