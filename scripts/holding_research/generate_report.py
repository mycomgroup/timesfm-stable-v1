#!/usr/bin/env python3
"""Generate publication-quality charts and structured report tables from experiment outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "runs" / "holding_research_cache"
RES_DIR = PROJECT_ROOT / "runs" / "holding_research_results"
ARTIFACT_DIR = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/8fef8b9d-3aa8-4db7-a3bd-b6667740096c")


def make_charts() -> Path:
    df = pd.read_csv(RES_DIR / "all_experiments_summary.csv")
    curves = pd.read_parquet(RES_DIR / "top_daily_curves.parquet")
    bench = pd.read_parquet(CACHE_DIR / "benchmarks_2026.parquet")
    hi = pd.read_csv(RES_DIR / "head_inversion_check.csv")
    offs = pd.read_csv(RES_DIR / "fixed_offset_ranges.csv")

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    # ------------------------------------------------------------------
    # Panel 1: O2O Cumulative Net NAV (Full + Shaded Blind Test Period)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    o2o_curves = curves[curves["mode"] == "O2O"].copy()
    plot_specs = [
        ("C_B4_TriBar_strict55_K10_H7_TP8_SL4_G2_C1_PriceGe5_GZ", "TriBar(H7,TP8/SL4)+P5+GZ", "#1f77b4", 2.3, "-"),
        ("C_B4_TriBar_strict55_K10_H7_TP8_SL4_G2_C12_P5GZ_EW_MA20_50", "TriBar+P5+GZ+MA20(50%)", "#2ca02c", 2.3, "-"),
        ("C_B2_SigDecay_strict55_K10_thm03_H7_G2_C1_PriceGe5_GZ", "SigDecay(-0.3%,H7)+P5+GZ", "#ff7f0e", 1.9, "-"),
        ("B4_TriBar_strict55_K10_H7_TP8_SL4_G2", "TriBar(Raw, No C1/C2)", "#9467bd", 1.6, "--"),
        ("A_strict55_Top20_T5", "Fixed T=5 (Top20 Raw)", "#8c564b", 1.4, ":"),
        ("A_strict55_Top20_T1", "Baseline T=1 (Top20 Raw)", "#d62728", 1.6, "--"),
    ]
    sample_dates = None
    for s_name, label, color, lw, ls in plot_specs:
        sub = o2o_curves[o2o_curves["strategy"] == s_name].sort_values("date")
        if sub.empty:
            continue
        dt = pd.to_datetime(sub["date"])
        nav = (1.0 + sub["net_ret"]).cumprod()
        ax.plot(dt, (nav - 1.0) * 100.0, label=label, color=color, linewidth=lw, linestyle=ls)
        if sample_dates is None:
            sample_dates = sub["date"].tolist()

    # Add strict55_ew and sh000906 aligned to return dates
    if sample_dates:
        mkt = pd.read_parquet(CACHE_DIR / "market_2026.parquet")
        all_d = sorted(mkt[mkt["date"] >= "2026-01-05"]["date"].unique())
        nxt = {all_d[i]: all_d[i + 1] for i in range(len(all_d) - 1)}
        b_idx = bench.set_index("date")
        ret_dates = [nxt[d] for d in sample_dates]
        ew_r = pd.Series([b_idx.loc[rd, "strict55_ew_ret"] if rd in b_idx.index else 0.0 for rd in ret_dates])
        ew_nav = (1.0 + ew_r).cumprod()
        ax.plot(pd.to_datetime(sample_dates), (ew_nav - 1.0) * 100.0, label="strict55 EW (351)", color="#555555", linewidth=1.6, linestyle="-.")

        c800_mask = [rd in b_idx.index and pd.notna(b_idx.loc[rd, "sh000906_ret"]) for rd in ret_dates]
        c800_dt = [pd.to_datetime(d) for d, ok in zip(sample_dates, c800_mask) if ok]
        c800_r = pd.Series([b_idx.loc[rd, "sh000906_ret"] for rd, ok in zip(ret_dates, c800_mask) if ok])
        c800_nav = (1.0 + c800_r).cumprod()
        ax.plot(c800_dt, (c800_nav - 1.0) * 100.0, label="CSI 800 (sh000906)", color="#17becf", linewidth=1.4, linestyle="-.")

    ax.axvspan(pd.Timestamp("2026-03-11"), pd.Timestamp("2026-04-21"), color="#ffe8cc", alpha=0.35, label="Pure Blind Test (03-11~04-20)")
    ax.axhline(0, color="#999999", linewidth=0.8)
    ax.set_ylim(bottom=-10.0, top=22.5)
    ax.set_title("O2O Cumulative Net Return (%) — Full & Pure Blind Test", fontsize=11, fontweight="bold")
    ax.set_ylabel("Cumulative Net Return (%)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.3, loc="upper left", ncol=2, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel 2: Fixed Period T Sensitivity (O2O Turnover vs Net Return)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    a_t20 = df[(df["group_tag"] == "A_Fixed") & (df["pool"] == "strict55") & (df["mode"] == "O2O") & (df["strategy"].str.contains("strict55_Top20_T"))].copy()
    a_t20["T"] = a_t20["strategy"].str.extract(r"_T(\d+)$").astype(int)
    a_t20 = a_t20.sort_values("T")
    x = np.arange(len(a_t20))
    w = 0.28
    ax.bar(x - w, a_t20["full_gross_ret"] * 100, width=w, label="Full Gross (%)", color="#aec7e8")
    ax.bar(x, a_t20["full_net_ret"] * 100, width=w, label="Full Net (Tranche, %)", color="#1f77b4")
    ax.bar(x + w, a_t20["blind_net_ret"] * 100, width=w, label="Blind Net (Tranche, %)", color="#ff7f0e")

    # Add single-start min~max error bars on Full Net for T > 1
    for idx_i, (_, r) in enumerate(a_t20.iterrows()):
        if r["T"] > 1 and pd.notna(r.get("offset_full_net_min")):
            lo = r["offset_full_net_min"] * 100
            hi_v = r["offset_full_net_max"] * 100
            mid = r["full_net_ret"] * 100
            ax.errorbar(idx_i, mid, yerr=[[max(0, mid - lo)], [max(0, hi_v - mid)]], fmt="none", ecolor="#000000", capsize=4, linewidth=1.2)

    ax2 = ax.twinx()
    ax2.plot(x, a_t20["avg_daily_turnover"] * 100, color="#d62728", marker="o", linewidth=1.8, label="Daily Turnover (%/d)")
    ax2.set_ylabel("Avg Daily Turnover (%/d)", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax.axhline(0, color="#666666", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"T={t}" for t in a_t20["T"]])
    ax.set_ylabel("Return (%)")
    ax.set_title("Group A: Fixed Period T Sensitivity (strict55 Top20 O2O)", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.25, axis="y")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper right")

    # ------------------------------------------------------------------
    # Panel 3: Head-Inversion Resolution (T=5 Top10 vs Top20 O2O)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    hi5 = hi[(hi["T"] == 5) & (hi["mode"] == "O2O")].copy()
    filters = ["Raw (Baseline)", "last_price >= 5", "Group Z-score", "last_price >= 5 + Group Z-score"]
    short_labels = ["Raw", "Price>=5", "Group Z", "Price>=5\n+ Group Z"]
    k10_full, k20_full, k10_blind, k20_blind = [], [], [], []
    for f in filters:
        r10 = hi5[(hi5["filter"] == f) & (hi5["top_k"] == 10)].iloc[0]
        r20 = hi5[(hi5["filter"] == f) & (hi5["top_k"] == 20)].iloc[0]
        k10_full.append(r10["full_net_ret"] * 100)
        k20_full.append(r20["full_net_ret"] * 100)
        k10_blind.append(r10["blind_net_ret"] * 100)
        k20_blind.append(r20["blind_net_ret"] * 100)
    x = np.arange(len(filters))
    w = 0.2
    ax.bar(x - 1.5 * w, k10_full, width=w, label="Top10 G2 Full Net", color="#1f77b4")
    ax.bar(x - 0.5 * w, k20_full, width=w, label="Top20 G2 Full Net", color="#aec7e8")
    ax.bar(x + 0.5 * w, k10_blind, width=w, label="Top10 G2 Blind Net", color="#2ca02c")
    ax.bar(x + 1.5 * w, k20_blind, width=w, label="Top20 G2 Blind Net", color="#98df8a")
    ax.axhline(0, color="#666666", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=9)
    ax.set_ylabel("Net Return (%)")
    ax.set_title("Group C1: Resolving Top10 vs Top20 Head Inversion (T=5 O2O)", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.25, axis="y")
    ax.legend(fontsize=7.5, loc="upper left", ncol=2)

    # ------------------------------------------------------------------
    # Panel 4: Monthly Net Return Breakdown (2026-01 ~ 2026-04, O2O)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    months = ["m_2026-01", "m_2026-02", "m_2026-03", "m_2026-04"]
    m_labels = ["2026-01", "2026-02", "2026-03", "2026-04"]
    bar_strats = [
        ("A_strict55_Top20_T1", "T=1 Baseline", "#d62728"),
        ("C_B4_TriBar_strict55_K10_H7_TP8_SL4_G2_C1_PriceGe5_GZ", "TriBar+P5+GZ", "#1f77b4"),
        ("C_B4_TriBar_strict55_K10_H7_TP8_SL4_G2_C12_P5GZ_EW_MA20_50", "TriBar+P5+GZ+MA20(50%)", "#2ca02c"),
        ("C_B2_SigDecay_strict55_K10_thm03_H7_G2_C1_PriceGe5_GZ", "SigDecay+P5+GZ", "#ff7f0e"),
    ]
    x = np.arange(len(months))
    w = 0.19
    o2o_df = df[df["mode"] == "O2O"].set_index("strategy")
    for idx_s, (s_name, lbl, col) in enumerate(bar_strats):
        if s_name in o2o_df.index:
            vals = [float(o2o_df.loc[s_name, m]) * 100 for m in months]
            ax.bar(x + (idx_s - 1.5) * w, vals, width=w, label=lbl, color=col)
    ax.axhline(0, color="#666666", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels)
    ax.set_ylabel("Monthly Net Return (%)")
    ax.set_title("Monthly Net Return Breakdown (2026-01 ~ 2026-04, O2O)", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.25, axis="y")
    ax.legend(fontsize=7.5, loc="upper right")

    plt.tight_layout()
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ARTIFACT_DIR / "holding_research_overview.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[chart] saved {out_path}")
    return out_path


if __name__ == "__main__":
    make_charts()
