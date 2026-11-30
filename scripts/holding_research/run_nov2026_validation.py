#!/usr/bin/env python3
"""Out-of-sample validation of all April 2026 conclusions on latest 2026-01-05 ~ 2026-11-27 real market data.

Strictly zero retuning: evaluates the exact same strategy families, parameters, and C1/C2 ablations
across 4 explicit windows:
  - Full YTD:      2026-01-05 ~ 2026-11-26 (217 signal days)
  - Val (seed):    2026-01-05 ~ 2026-03-10 (41 days)
  - Early Blind:   2026-03-11 ~ 2026-04-20 (28 days, previous report blind window)
  - NEW 7M Blind:  2026-04-21 ~ 2026-11-26 (~148 days, completely unseen 7-month OOS!)
  - Total Blind:   2026-03-11 ~ 2026-11-26 (~176 days, 8.5 months pure OOS)
"""

from __future__ import annotations

import json
import sys
import time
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
sys.path.insert(0, str(SCRIPT_DIR))

from backtest_engine import (
    SPLIT_BLIND_START,
    BacktestResult,
    DailySignalBook,
    MarketDataStore,
    run_adaptive_backtest,
    run_fixed_period_backtest,
)

CACHE_DIR = PROJECT_ROOT / "runs" / "holding_research_cache_nov2026"
OUT_DIR = PROJECT_ROOT / "runs" / "holding_research_results_nov2026"
ARTIFACT_DIR = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/8fef8b9d-3aa8-4db7-a3bd-b6667740096c")


def _extract_row(res: BacktestResult, group_tag: str, desc: str) -> dict[str, Any]:
    m = res.metrics
    bc = res.blocked_counts
    bcb = res.blocked_counts_blind
    row = {
        "group_tag": group_tag,
        "pool": res.pool,
        "strategy": res.name,
        "config": desc,
        "mode": res.mode,
        "full_gross_ret": m["full_gross_ret"],
        "full_net_ret": m["full_net_ret"],
        "full_max_dd": m["full_max_dd"],
        "full_sharpe": m["full_sharpe"],
        "avg_daily_turnover": m["avg_daily_turnover"],
        "avg_hold_days": m["avg_hold_days"],
        "avg_exposure": m["avg_exposure"],
        "val_net_ret": m["val_net_ret"],
        "blind_early_net_ret": m["blind_early_net_ret"],
        "blind_new_gross_ret": m["blind_new_gross_ret"],
        "blind_new_net_ret": m["blind_new_net_ret"],
        "blind_new_max_dd": m["blind_new_max_dd"],
        "blind_new_sharpe": m["blind_new_sharpe"],
        "blind_all_gross_ret": m["blind_gross_ret"],
        "blind_all_net_ret": m["blind_net_ret"],
        "blind_all_max_dd": m["blind_max_dd"],
        "blind_all_sharpe": m["blind_sharpe"],
        "blocked_total": sum(bc.values()),
        "blind_blocked_total": sum(bcb.values()),
    }
    for mo in range(1, 12):
        key = f"m_2026-{mo:02d}"
        row[key] = m.get(key, np.nan)
    return row


def compute_multi_window_alpha(res: BacktestResult, market: MarketDataStore) -> list[dict[str, Any]]:
    df = res.daily_df.copy()
    nxt = {market.all_dates[i]: market.all_dates[i + 1] for i in range(len(market.all_dates) - 1)}
    df["ret_date"] = df["date"].map(nxt)

    bench_specs = [
        ("strict55_ew", "strict55_ew_ret", "自身股票池等权 (strict55 351只)"),
        ("final28_ew", "final28_ew_ret", "对照组等权 (final28 187只)"),
        ("sh000906", "sh000906_ret", "中证800 (sh000906)"),
        ("csi800_proxy", "csi800_proxy_ret", "0.5*沪深300+0.5*中证500"),
        ("sh000001", "sh000001_ret", "上证指数 (sh000001)"),
        ("sh000300", "sh000300_ret", "沪深300 (sh000300)"),
        ("sh000905", "sh000905_ret", "中证500 (sh000905)"),
    ]
    rows = []
    for b_key, col, label in bench_specs:
        if col not in market.bench.columns:
            continue
        merged = df.copy()
        merged["b_ret"] = merged["ret_date"].map(market.bench[col])
        v = merged.dropna(subset=["b_ret"])
        if v.empty:
            continue

        def _c(sub: pd.DataFrame) -> tuple[float, float, float]:
            sn = float((1.0 + sub["net_ret"]).prod() - 1.0)
            br = float((1.0 + sub["b_ret"]).prod() - 1.0)
            return sn, br, sn - br

        fn, fb, fa = _c(v)
        bn_all, bb_all, ba_all = _c(v[v["date"] >= SPLIT_BLIND_START])
        bn_new, bb_new, ba_new = _c(v[v["date"] >= "2026-04-21"])
        rows.append(
            {
                "strategy": res.name,
                "mode": res.mode,
                "benchmark_label": label,
                "full_net": fn,
                "bench_full": fb,
                "alpha_full": fa,
                "blind_all_net": bn_all,
                "bench_blind_all": bb_all,
                "alpha_blind_all": ba_all,
                "blind_new_net": bn_new,
                "bench_blind_new": bb_new,
                "alpha_blind_new": ba_new,
            }
        )
    return rows


def plot_nov2026_overview(
    df: pd.DataFrame,
    curves_map: dict[str, pd.DataFrame],
    market: MarketDataStore,
    hi_df: pd.DataFrame,
) -> Path:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    # Panel 1: Full-year O2O NAV with 3 shaded regimes
    ax = axes[0, 0]
    plot_items = [
        ("C_TriBar_H7_TP8_SL4_P5GZ", "TriBar(H7,TP8/SL4)+P5+GZ (h1)", "#1f77b4", 2.2, "-"),
        ("C_TriBar_H7_TP8_SL4_P5GZ_EW_MA50", "TriBar+P5+GZ+MA20(50%) (h1)", "#2ca02c", 2.2, "-"),
        ("C_SigDecay_m03_H7_P5GZ", "SigDecay(-0.3%,H7)+P5+GZ (h1)", "#ff7f0e", 1.8, "-"),
        ("W_h5_TriBar_H7_TP8_SL4_P5GZ", "h5_Adapter+TriBar+P5+GZ", "#9467bd", 1.8, "-"),
        ("A_strict55_Top20_T5", "Fixed T=5 (Top20 Raw)", "#8c564b", 1.4, ":"),
        ("A_strict55_Top20_T1", "Baseline T=1 (Top20 Raw)", "#d62728", 1.5, "--"),
    ]
    ref_dates = None
    for key, lbl, col, lw, ls in plot_items:
        sub = curves_map.get(key)
        if sub is None or sub.empty:
            continue
        dt = pd.to_datetime(sub["date"])
        nav = (1.0 + sub["net_ret"]).cumprod()
        ax.plot(dt, (nav - 1.0) * 100.0, label=lbl, color=col, linewidth=lw, linestyle=ls)
        if ref_dates is None:
            ref_dates = sub["date"].tolist()

    if ref_dates:
        nxt = {market.all_dates[i]: market.all_dates[i + 1] for i in range(len(market.all_dates) - 1)}
        ret_dates = [nxt[d] for d in ref_dates]
        ew_r = pd.Series([market.bench.loc[rd, "strict55_ew_ret"] for rd in ret_dates])
        c8_r = pd.Series([market.bench.loc[rd, "sh000906_ret"] for rd in ret_dates])
        ax.plot(pd.to_datetime(ref_dates), ((1.0 + ew_r).cumprod() - 1.0) * 100.0, label="strict55 EW (351)", color="#555555", linewidth=1.6, linestyle="-.")
        ax.plot(pd.to_datetime(ref_dates), ((1.0 + c8_r).cumprod() - 1.0) * 100.0, label="CSI 800 (sh000906)", color="#17becf", linewidth=1.4, linestyle="-.")

    ax.axvspan(pd.Timestamp("2026-03-11"), pd.Timestamp("2026-04-20"), color="#ffe8cc", alpha=0.35, label="Early Blind (03-11~04-20)")
    ax.axvspan(pd.Timestamp("2026-04-21"), pd.Timestamp("2026-11-27"), color="#e6f4ea", alpha=0.30, label="NEW 7M Blind (04-21~11-26)")
    ax.axhline(0, color="#888888", linewidth=0.8)
    ax.set_title("2026 Full-Year O2O Net Return (%) — True 7-Month Unseen Test", fontsize=11, fontweight="bold")
    ax.set_ylabel("Cumulative Net Return (%)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.0, loc="upper left", ncol=2, framealpha=0.9)

    # Panel 2: Fixed Period T Sensitivity on NEW 7M Blind & Full YTD (strict55 Top20 O2O)
    ax = axes[0, 1]
    a20 = df[(df["group_tag"] == "A_Fixed") & (df["pool"] == "strict55") & (df["mode"] == "O2O") & (df["strategy"].str.contains("strict55_Top20_T"))].copy()
    a20["T"] = a20["strategy"].str.extract(r"_T(\d+)$").astype(int)
    a20 = a20.sort_values("T")
    x = np.arange(len(a20))
    w = 0.26
    ax.bar(x - w, a20["full_net_ret"] * 100, width=w, label="Full YTD Net (%)", color="#1f77b4")
    ax.bar(x, a20["blind_all_net_ret"] * 100, width=w, label="Total Blind 03-11~11-26 (%)", color="#ff7f0e")
    ax.bar(x + w, a20["blind_new_net_ret"] * 100, width=w, label="NEW 7M Blind 04-21~11-26 (%)", color="#2ca02c")
    ax2 = ax.twinx()
    ax2.plot(x, a20["avg_daily_turnover"] * 100, color="#d62728", marker="o", linewidth=1.8, label="Daily Turnover (%/d)")
    ax2.set_ylabel("Avg Daily Turnover (%/d)", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax.axhline(0, color="#666666", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"T={t}" for t in a20["T"]])
    ax.set_ylabel("Net Return (%)")
    ax.set_title("Group A: Fixed Period T Over 11 Months (strict55 Top20 O2O)", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.25, axis="y")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="lower right")

    # Panel 3: Head-Inversion Check in NEW 7M Blind Window (T=5 O2O)
    ax = axes[1, 0]
    hi5 = hi_df[(hi_df["T"] == 5) & (hi_df["mode"] == "O2O")].copy()
    filters = ["Raw", "Price>=5", "Group Z", "Price>=5 + Group Z"]
    k10_full, k20_full, k10_new, k20_new = [], [], [], []
    for f in filters:
        r10 = hi5[(hi5["filter"] == f) & (hi5["top_k"] == 10)].iloc[0]
        r20 = hi5[(hi5["filter"] == f) & (hi5["top_k"] == 20)].iloc[0]
        k10_full.append(r10["full_net_ret"] * 100)
        k20_full.append(r20["full_net_ret"] * 100)
        k10_new.append(r10["blind_new_net_ret"] * 100)
        k20_new.append(r20["blind_new_net_ret"] * 100)
    x = np.arange(len(filters))
    w = 0.2
    ax.bar(x - 1.5 * w, k10_full, width=w, label="Top10 G2 Full YTD", color="#1f77b4")
    ax.bar(x - 0.5 * w, k20_full, width=w, label="Top20 G2 Full YTD", color="#aec7e8")
    ax.bar(x + 0.5 * w, k10_new, width=w, label="Top10 G2 NEW 7M Blind", color="#2ca02c")
    ax.bar(x + 1.5 * w, k20_new, width=w, label="Top20 G2 NEW 7M Blind", color="#98df8a")
    ax.axhline(0, color="#666666", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["Raw", "Price>=5", "Group Z", "Price>=5\n+ Group Z"], fontsize=9)
    ax.set_ylabel("Net Return (%)")
    ax.set_title("Group C1: Head-Inversion Check in 7M Blind Test (T=5 O2O)", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.25, axis="y")
    ax.legend(fontsize=7.5, loc="best", ncol=2)

    # Panel 4: Monthly Net Return Breakdown (2026-01 ~ 2026-11, O2O)
    ax = axes[1, 1]
    months = [f"m_2026-{m:02d}" for m in range(1, 12)]
    m_lbls = [f"{m:02d}" for m in range(1, 12)]
    o2o_df = df[df["mode"] == "O2O"].set_index("strategy")
    bar_strats = [
        ("A_strict55_Top20_T1", "T=1 Baseline", "#d62728"),
        ("C_TriBar_H7_TP8_SL4_P5GZ", "TriBar+P5+GZ", "#1f77b4"),
        ("C_TriBar_H7_TP8_SL4_P5GZ_EW_MA50", "TriBar+P5+GZ+MA20(50%)", "#2ca02c"),
    ]
    x = np.arange(len(months))
    w = 0.25
    for idx_s, (sn, lbl, col) in enumerate(bar_strats):
        if sn in o2o_df.index:
            vals = [float(o2o_df.loc[sn, m]) * 100 for m in months]
            ax.bar(x + (idx_s - 1) * w, vals, width=w, label=lbl, color=col)
    ax.axhline(0, color="#666666", linewidth=0.8)
    ax.axvline(3.5, color="#888888", linestyle="--", linewidth=1.0, label="New 7M Blind Starts (05~11)")
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls)
    ax.set_xlabel("2026 Month")
    ax.set_ylabel("Monthly Net Return (%)")
    ax.set_title("Monthly Net Return Breakdown (2026-01 ~ 2026-11, O2O)", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.25, axis="y")
    ax.legend(fontsize=7.5, loc="best")

    plt.tight_layout()
    out_path = ARTIFACT_DIR / "nov2026_oos_validation.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[chart] saved {out_path}")
    return out_path


def main() -> int:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    mkt = pd.read_parquet(CACHE_DIR / "market_2026.parquet")
    bench = pd.read_parquet(CACHE_DIR / "benchmarks_2026.parquet")
    sig55_h1 = pd.read_parquet(CACHE_DIR / "signals_strict55_h1.parquet")
    sig28_h1 = pd.read_parquet(CACHE_DIR / "signals_final28_h1.parquet")
    sig55_h5 = pd.read_parquet(CACHE_DIR / "signals_strict55_h5_adapter.parquet")

    market = MarketDataStore(mkt, bench)
    print(f"[nov2026] signal dates: {len(market.signal_dates)} ({market.signal_dates[0]} .. {market.signal_dates[-1]}), last bar: {market.all_dates[-1]}")

    bk55_raw = DailySignalBook(sig55_h1)
    bk55_p5 = DailySignalBook(sig55_h1, min_price=5.0, exp_ret_transform="raw")
    bk55_gz = DailySignalBook(sig55_h1, min_price=None, exp_ret_transform="group_zscore")
    bk55_p5gz = DailySignalBook(sig55_h1, min_price=5.0, exp_ret_transform="group_zscore")
    bk28_raw = DailySignalBook(sig28_h1)
    bk28_p5gz = DailySignalBook(sig28_h1, min_price=5.0, exp_ret_transform="group_zscore")
    bk55_h5_raw = DailySignalBook(sig55_h5)
    bk55_h5_p5gz = DailySignalBook(sig55_h5, min_price=5.0, exp_ret_transform="group_zscore")

    rows: list[dict[str, Any]] = []
    registry: dict[tuple[str, str], BacktestResult] = {}

    # 1. Group A: Fixed T = 1, 2, 3, 5, 10 (strict55 & final28)
    for pool, bk, prefix, top_k, mpg in [
        ("strict55", bk55_raw, "strict55_Top20", 20, None),
        ("strict55", bk55_raw, "strict55_Top10_G2", 10, 2),
        ("strict55", bk55_raw, "strict55_Top20_G2", 20, 2),
        ("final28", bk28_raw, "final28_Top20", 20, None),
        ("final28", bk28_raw, "final28_Top10_G2", 10, 2),
    ]:
        for T in [1, 2, 3, 5, 10]:
            for mode in ["C2C", "O2O"]:
                nm = f"A_{prefix}_T{T}"
                r = run_fixed_period_backtest(nm, pool, market, bk, top_k=top_k, period_T=T, max_per_group=mpg, mode=mode, overlapping=(T > 1))
                registry[(nm, mode)] = r
                rows.append(_extract_row(r, "A_Fixed", f"T={T}, K={top_k}, G={mpg or 'NoCap'}"))

    # 2. Group B: All 4 Adaptive Families (exact same representative & top configs, ZERO retuning)
    b_specs = [
        # B1 Rank Buffer
        ("B1_RankBuf", "B1_RankBuf_K10_Out25", "strict55", bk55_raw, "rank_buffer", 10, {"k_out": 25}),
        ("B1_RankBuf", "B1_RankBuf_K10_Out30", "strict55", bk55_raw, "rank_buffer", 10, {"k_out": 30}),
        ("B1_RankBuf", "B1_RankBuf_K10_Out40", "strict55", bk55_raw, "rank_buffer", 10, {"k_out": 40}),
        ("B1_RankBuf", "B1_RankBuf_K20_Out60", "strict55", bk55_raw, "rank_buffer", 20, {"k_out": 60}),
        # B2 Signal Decay
        ("B2_SigDecay", "B2_SigDecay_K10_th00_H7", "strict55", bk55_raw, "signal_decay", 10, {"exit_thresh": 0.0, "max_hold": 7}),
        ("B2_SigDecay", "B2_SigDecay_K10_thm03_H7", "strict55", bk55_raw, "signal_decay", 10, {"exit_thresh": -0.3, "max_hold": 7}),
        ("B2_SigDecay", "B2_SigDecay_K10_thm05_H7", "strict55", bk55_raw, "signal_decay", 10, {"exit_thresh": -0.5, "max_hold": 7}),
        ("B2_SigDecay", "B2_SigDecay_K20_thm05_H7", "strict55", bk55_raw, "signal_decay", 20, {"exit_thresh": -0.5, "max_hold": 7}),
        ("B2_SigDecay", "B2_SigDecay_K20_thm05_H10", "strict55", bk55_raw, "signal_decay", 20, {"exit_thresh": -0.5, "max_hold": 10}),
        # B3 Vol Adaptive
        ("B3_VolAdapt", "B3_VolAdapt_K10_abs_2_4_7", "strict55", bk55_raw, "vol_adaptive", 10, {"vol_scheme": "abs_2_4_7"}),
        ("B3_VolAdapt", "B3_VolAdapt_K10_abs_3_5_8", "strict55", bk55_raw, "vol_adaptive", 10, {"vol_scheme": "abs_3_5_8"}),
        ("B3_VolAdapt", "B3_VolAdapt_K20_abs_3_5_8", "strict55", bk55_raw, "vol_adaptive", 20, {"vol_scheme": "abs_3_5_8"}),
        ("B3_VolAdapt", "B3_VolAdapt_K20_q120_2_5_8", "strict55", bk55_raw, "vol_adaptive", 20, {"vol_scheme": "q120_2_5_8"}),
        # B4 Triple Barrier (full plateau)
        ("B4_TriBar", "B4_TriBar_K10_H5_TP6_SL3", "strict55", bk55_raw, "triple_barrier", 10, {"max_hold": 5, "tp": 0.06, "sl": -0.03}),
        ("B4_TriBar", "B4_TriBar_K10_H5_TP8_SL4", "strict55", bk55_raw, "triple_barrier", 10, {"max_hold": 5, "tp": 0.08, "sl": -0.04}),
        ("B4_TriBar", "B4_TriBar_K10_H7_TP6_SL3", "strict55", bk55_raw, "triple_barrier", 10, {"max_hold": 7, "tp": 0.06, "sl": -0.03}),
        ("B4_TriBar", "B4_TriBar_K10_H7_TP6_SL4", "strict55", bk55_raw, "triple_barrier", 10, {"max_hold": 7, "tp": 0.06, "sl": -0.04}),
        ("B4_TriBar", "B4_TriBar_K10_H7_TP8_SL3", "strict55", bk55_raw, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.03}),
        ("B4_TriBar", "B4_TriBar_K10_H7_TP8_SL4", "strict55", bk55_raw, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}),
        ("B4_TriBar", "B4_TriBar_K20_H7_TP8_SL4", "strict55", bk55_raw, "triple_barrier", 20, {"max_hold": 7, "tp": 0.08, "sl": -0.04}),
    ]
    for gtag, nm, pool, bk, st, k, prm in b_specs:
        for mode in ["C2C", "O2O"]:
            r = run_adaptive_backtest(nm, pool, market, bk, st, top_k=k, max_per_group=2, mode=mode, params=prm)
            registry[(nm, mode)] = r
            rows.append(_extract_row(r, gtag, f"{st} K={k} {prm}"))

    # 3. Group C: Exact April Winners + Ablations + Parameter Plateau + final28 Cross-Pool + Weekly h5
    c_specs = [
        # April #1 & #2 & #3 winners (strictly unchanged parameters!)
        ("C_Winner", "C_TriBar_H7_TP8_SL4_P5", "strict55", bk55_p5, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, None, 1.0),
        ("C_Winner", "C_TriBar_H7_TP8_SL4_GZ", "strict55", bk55_gz, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, None, 1.0),
        ("C_Winner", "C_TriBar_H7_TP8_SL4_P5GZ", "strict55", bk55_p5gz, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, None, 1.0),
        ("C_Winner", "C_TriBar_H7_TP8_SL4_P5GZ_EW_MA50", "strict55", bk55_p5gz, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, "strict55_ew", 0.5),
        ("C_Winner", "C_TriBar_H7_TP8_SL4_P5GZ_EW_MA00", "strict55", bk55_p5gz, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, "strict55_ew", 0.0),
        ("C_Winner", "C_TriBar_H7_TP8_SL4_P5GZ_CSI800_MA50", "strict55", bk55_p5gz, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, "sh000906", 0.5),
        ("C_Winner", "C_TriBar_H7_TP8_SL4_P5GZ_CSI800_MA00", "strict55", bk55_p5gz, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, "sh000906", 0.0),
        ("C_Winner", "C_SigDecay_m03_H7_P5GZ", "strict55", bk55_p5gz, "signal_decay", 10, {"exit_thresh": -0.3, "max_hold": 7}, None, 1.0),
        ("C_Winner", "C_SigDecay_m03_H7_P5GZ_EW_MA50", "strict55", bk55_p5gz, "signal_decay", 10, {"exit_thresh": -0.3, "max_hold": 7}, "strict55_ew", 0.5),
        ("C_Winner", "C_RankBuf_K10_Out30_P5GZ", "strict55", bk55_p5gz, "rank_buffer", 10, {"k_out": 30}, None, 1.0),
        ("C_Winner", "C_RankBuf_K10_Out40_P5GZ", "strict55", bk55_p5gz, "rank_buffer", 10, {"k_out": 40}, None, 1.0),
        ("C_Winner", "C_VolAdapt_K10_abs358_P5GZ", "strict55", bk55_p5gz, "vol_adaptive", 10, {"vol_scheme": "abs_3_5_8"}, None, 1.0),
        # TriBar P5+GZ plateau neighborhood
        ("C_Plateau", "C_TriBar_H5_TP6_SL3_P5GZ", "strict55", bk55_p5gz, "triple_barrier", 10, {"max_hold": 5, "tp": 0.06, "sl": -0.03}, None, 1.0),
        ("C_Plateau", "C_TriBar_H5_TP8_SL4_P5GZ", "strict55", bk55_p5gz, "triple_barrier", 10, {"max_hold": 5, "tp": 0.08, "sl": -0.04}, None, 1.0),
        ("C_Plateau", "C_TriBar_H7_TP6_SL3_P5GZ", "strict55", bk55_p5gz, "triple_barrier", 10, {"max_hold": 7, "tp": 0.06, "sl": -0.03}, None, 1.0),
        ("C_Plateau", "C_TriBar_H7_TP6_SL4_P5GZ", "strict55", bk55_p5gz, "triple_barrier", 10, {"max_hold": 7, "tp": 0.06, "sl": -0.04}, None, 1.0),
        ("C_Plateau", "C_TriBar_H7_TP8_SL3_P5GZ", "strict55", bk55_p5gz, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.03}, None, 1.0),
        ("C_Plateau", "C_TriBar_K20_H7_TP8_SL4_P5GZ", "strict55", bk55_p5gz, "triple_barrier", 20, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, None, 1.0),
        # final28 cross-pool check
        ("C_Final28", "C_final28_TriBar_H7_TP8_SL4_Raw", "final28", bk28_raw, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, None, 1.0),
        ("C_Final28", "C_final28_TriBar_H7_TP8_SL4_P5GZ", "final28", bk28_p5gz, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, None, 1.0),
        ("C_Final28", "C_final28_TriBar_H7_TP8_SL4_P5GZ_MA50", "final28", bk28_p5gz, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, "final28_ew", 0.5),
        ("C_Final28", "C_final28_SigDecay_m03_H7_P5GZ", "final28", bk28_p5gz, "signal_decay", 10, {"exit_thresh": -0.3, "max_hold": 7}, None, 1.0),
        # Weekly h5_Adapter check
        ("W_WeeklyH5", "W_h5_TriBar_H7_TP8_SL4_P5GZ", "strict55", bk55_h5_p5gz, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, None, 1.0),
        ("W_WeeklyH5", "W_h5_TriBar_H7_TP8_SL4_P5GZ_EW_MA50", "strict55", bk55_h5_p5gz, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, "strict55_ew", 0.5),
    ]
    for gtag, nm, pool, bk, st, k, prm, tidx, bexp in c_specs:
        for mode in ["C2C", "O2O"]:
            r = run_adaptive_backtest(nm, pool, market, bk, st, top_k=k, max_per_group=2, mode=mode, params=prm, timing_index=tidx, below_ma20_exposure=bexp)
            registry[(nm, mode)] = r
            rows.append(_extract_row(r, gtag, f"{st} K={k} {prm} timing={tidx}:{bexp}"))

    # Fixed T=5 with P5+GZ & Weekly h5 Fixed T=5
    for gtag, nm, bk, k, mpg, tidx, bexp in [
        ("C_Winner", "C_Fixed_T3_Top10_G2_P5GZ", bk55_p5gz, 10, 2, None, 1.0),
        ("C_Winner", "C_Fixed_T5_Top10_G2_P5GZ", bk55_p5gz, 10, 2, None, 1.0),
        ("C_Winner", "C_Fixed_T5_Top10_G2_P5GZ_EW_MA50", bk55_p5gz, 10, 2, "strict55_ew", 0.5),
        ("C_Winner", "C_Fixed_T10_Top10_G2_P5GZ", bk55_p5gz, 10, 2, None, 1.0),
        ("W_WeeklyH5", "W_h5_Fixed_T5_Top20_Raw", bk55_h5_raw, 20, None, None, 1.0),
        ("W_WeeklyH5", "W_h5_Fixed_T5_Top10_G2_Raw", bk55_h5_raw, 10, 2, None, 1.0),
        ("W_WeeklyH5", "W_h5_Fixed_T5_Top10_G2_P5GZ", bk55_h5_p5gz, 10, 2, None, 1.0),
    ]:
        T = 3 if "_T3_" in nm else (10 if "_T10_" in nm else 5)
        for mode in ["C2C", "O2O"]:
            r = run_fixed_period_backtest(nm, "strict55", market, bk, top_k=k, period_T=T, max_per_group=mpg, mode=mode, overlapping=True, timing_index=tidx, below_ma20_exposure=bexp)
            registry[(nm, mode)] = r
            rows.append(_extract_row(r, gtag, f"Fixed T={T} K={k} G={mpg} timing={tidx}:{bexp}"))

    # 4. Head-Inversion Diagnostic across 11 months
    hi_rows = []
    for f_lbl, bk in [("Raw", bk55_raw), ("Price>=5", bk55_p5), ("Group Z", bk55_gz), ("Price>=5 + Group Z", bk55_p5gz)]:
        for T in [1, 3, 5]:
            for top_k in [10, 20]:
                for mode in ["C2C", "O2O"]:
                    r = run_fixed_period_backtest(f"HI_{f_lbl}_T{T}_K{top_k}", "strict55", market, bk, top_k=top_k, period_T=T, max_per_group=2, mode=mode, overlapping=(T > 1))
                    m = r.metrics
                    hi_rows.append(
                        {
                            "filter": f_lbl,
                            "T": T,
                            "top_k": top_k,
                            "mode": mode,
                            "full_net_ret": m["full_net_ret"],
                            "val_net_ret": m["val_net_ret"],
                            "blind_early_net_ret": m["blind_early_net_ret"],
                            "blind_new_net_ret": m["blind_new_net_ret"],
                            "blind_all_net_ret": m["blind_net_ret"],
                            "full_sharpe": m["full_sharpe"],
                        }
                    )

    res_df = pd.DataFrame(rows)
    hi_df = pd.DataFrame(hi_rows)

    # Multi-benchmark Alpha for key strategies
    alpha_targets = [
        "C_TriBar_H7_TP8_SL4_P5GZ",
        "C_TriBar_H7_TP8_SL4_P5GZ_EW_MA50",
        "C_SigDecay_m03_H7_P5GZ",
        "C_Fixed_T5_Top10_G2_P5GZ",
        "C_Fixed_T5_Top10_G2_P5GZ_EW_MA50",
        "W_h5_TriBar_H7_TP8_SL4_P5GZ",
        "W_h5_Fixed_T5_Top10_G2_P5GZ",
        "A_strict55_Top20_T1",
    ]
    alpha_rows = []
    for sn in alpha_targets:
        for mode in ["C2C", "O2O"]:
            if (sn, mode) in registry:
                alpha_rows.extend(compute_multi_window_alpha(registry[(sn, mode)], market))

    res_df.to_csv(OUT_DIR / "nov2026_summary.csv", index=False)
    hi_df.to_csv(OUT_DIR / "nov2026_head_inversion.csv", index=False)
    pd.DataFrame(alpha_rows).to_csv(OUT_DIR / "nov2026_alpha.csv", index=False)

    curves_map = {k: registry[(k, "O2O")].daily_df for k in [
        "C_TriBar_H7_TP8_SL4_P5GZ",
        "C_TriBar_H7_TP8_SL4_P5GZ_EW_MA50",
        "C_SigDecay_m03_H7_P5GZ",
        "W_h5_TriBar_H7_TP8_SL4_P5GZ",
        "A_strict55_Top20_T5",
        "A_strict55_Top20_T1",
    ] if (k, "O2O") in registry}
    plot_nov2026_overview(res_df, curves_map, market, hi_df)

    print(f"[done] Ran {len(res_df)} full-year 2026 backtests in {time.time()-t0:.2f}s. Saved to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
