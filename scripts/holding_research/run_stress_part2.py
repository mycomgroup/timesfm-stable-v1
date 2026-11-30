#!/usr/bin/env python3
"""Part 2 of Extreme Stress Test: ext300 independent pool + fair matched-liquidity EW benchmark + factor anatomy + 4-panel chart."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "app"))
sys.path.insert(0, str(SCRIPT_DIR))

from backtest_engine import (
    BUY_COST_RATE,
    SELL_COST_RATE,
    DailySignalBook,
    MarketDataStore,
    run_fixed_period_backtest,
)
from cache_signals import DEFAULT_INDEX_DB, DEFAULT_MARKET_DB, load_universe_configs
from run_5yr_walkforward import (
    ARTIFACT_DIR,
    CACHE_5YR,
    compute_symbol_features_vectorized,
    generate_walkforward_signals,
)
from run_extreme_stress_tests import (
    STRESS_OUT,
    _GroupEntry,
    build_ew_series,
    build_exposure_map,
    combine_exposure_maps,
    compute_active_stats,
    compute_passive_timed_benchmark,
    compute_rank_ic_and_quintiles,
    make_stress_chart,
    summarize_daily_df,
)


def compute_matched_liquidity_passive_ew(
    mkt_df: pd.DataFrame,
    syms: list[str],
    signal_dates: list[str],
    all_dates: list[str],
    exposure_map: dict[str, float],
    min_price: float = 5.0,
    min_avg_amount_20d: float = 0.0,
    buy_cost: float = BUY_COST_RATE,
    sell_cost: float = SELL_COST_RATE,
) -> pd.DataFrame:
    """Fair passive equal-weight benchmark restricted to the EXACT same causal price & liquidity subset!"""
    sub = mkt_df[mkt_df["symbol"].isin(syms)].sort_values(["symbol", "date"]).copy()
    sub["est_amount"] = sub["close"].astype(np.float64) * sub["volume"].astype(np.float64) * 100.0
    sub["avg_amt20"] = sub.groupby("symbol")["est_amount"].transform(lambda s: s.rolling(20, min_periods=5).mean())
    sub["open_t1"] = sub.groupby("symbol")["open"].shift(-1)
    sub["open_t2"] = sub.groupby("symbol")["open"].shift(-2)
    sub["o2o_ret"] = (sub["open_t2"] / sub["open_t1"] - 1.0).clip(-0.22, 0.22)

    mask = sub["close"] >= min_price
    if min_avg_amount_20d > 0:
        mask = mask & (sub["avg_amt20"] >= min_avg_amount_20d)
    day_ret = sub[mask].groupby("date")["o2o_ret"].mean().to_dict()

    rows = []
    prev_exp = 0.0
    for sig_d in signal_dates:
        cur_exp = float(exposure_map.get(sig_d, 1.0))
        delta = cur_exp - prev_exp
        cost = (delta * buy_cost) if delta > 0 else ((-delta) * sell_cost)
        r = float(day_ret.get(sig_d, 0.0))
        if np.isnan(r):
            r = 0.0
        gross_r = cur_exp * r
        net_r = (1.0 - cost) * (1.0 + gross_r) - 1.0
        rows.append({"date": sig_d, "gross_ret": gross_r, "net_ret": net_r, "one_way_turnover": 0.5 * abs(delta), "equity_exposure": cur_exp})
        prev_exp = cur_exp
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    universes = load_universe_configs(DEFAULT_MARKET_DB, DEFAULT_INDEX_DB)
    mkt_df = pd.read_parquet(CACHE_5YR / "market_5yr.parquet")
    bench_df_raw = pd.read_parquet(CACHE_5YR / "benchmarks_5yr.parquet")
    s55_syms = universes["strict55"]["unique_symbols"]
    f28_syms = universes["final28"]["unique_symbols"]

    csi800_df = (
        bench_df_raw[["date", "sh000906_close"]]
        .rename(columns={"sh000906_close": "close"})
        .dropna(subset=["close"])
        .sort_values("date")
        .reset_index(drop=True)
    )
    csi_dates, csi_cl = csi800_df["date"].tolist(), csi800_df["close"].to_numpy(dtype=np.float64)

    # =========================================================================
    # PART A: FAIR MATCHED-LIQUIDITY PASSIVE BENCHMARK (Diagnosing Test 3!)
    # =========================================================================
    print("=== PART A: Matched-Liquidity Passive Benchmark Diagnosis ===", flush=True)
    mkt_s55 = MarketDataStore(mkt_df[mkt_df["symbol"].isin(s55_syms)], bench_df_raw, min_date="2022-01-04", max_signal_date="2026-11-26")
    sig_dates = mkt_s55.signal_dates
    all_dates = mkt_s55.all_dates
    ew_s55_df = build_ew_series(mkt_df, s55_syms)
    ew_f28_df = build_ew_series(mkt_df, f28_syms)
    s55_blend = combine_exposure_maps(
        build_exposure_map(ew_s55_df["date"].tolist(), ew_s55_df["close"].to_numpy(dtype=np.float64), ma_window=20),
        build_exposure_map(csi_dates, csi_cl, ma_window=20),
        sig_dates,
        "blend50",
    )
    f28_blend = combine_exposure_maps(
        build_exposure_map(ew_f28_df["date"].tolist(), ew_f28_df["close"].to_numpy(dtype=np.float64), ma_window=20),
        build_exposure_map(csi_dates, csi_cl, ma_window=20),
        sig_dates,
        "blend50",
    )

    liq_df = pd.read_csv(STRESS_OUT / "stress_liquidity.csv")
    matched_rows = []
    for pname, psyms, emap in [("strict55_K30_Blend50", s55_syms, s55_blend), ("final28_K20_Blend50", f28_syms, f28_blend)]:
        for liq_label, thresh in [("No Liq Filter (P>=5)", 0.0), ("Amt20 >= 50M CNY", 5e7), ("Amt20 >= 100M CNY", 1e8), ("Amt20 >= 200M CNY", 2e8)]:
            mb = compute_matched_liquidity_passive_ew(mkt_df, psyms, sig_dates, all_dates, emap, min_price=5.0, min_avg_amount_20d=thresh)
            mb_sum = summarize_daily_df(mb)
            strat_row = liq_df[(liq_df["strategy"] == pname) & (liq_df["liquidity_filter"] == liq_label)].iloc[0]
            matched_rows.append(
                {
                    "strategy": pname,
                    "liquidity_filter": liq_label,
                    "strat_net": float(strat_row["cum_net"]),
                    "matched_subset_ew_net": mb_sum["cum_net"],
                    "true_matched_alpha": float(strat_row["cum_net"]) - mb_sum["cum_net"],
                    "full_pool_ew_net": float(strat_row["passive_ew_net"]),
                }
            )
            print(
                f"  [matched-liq] {pname:21s} | {liq_label:20s} | Strat={strat_row['cum_net']:+6.1%} | "
                f"MatchedSubEW={mb_sum['cum_net']:+6.1%} | TrueAlpha={strat_row['cum_net'] - mb_sum['cum_net']:+6.1%}",
                flush=True,
            )
    pd.DataFrame(matched_rows).to_csv(STRESS_OUT / "stress_liquidity_matched.csv", index=False)

    # =========================================================================
    # PART B: TEST 5 — 100% INDEPENDENT ZERO-OVERLAP EXTERNAL POOL (`ext300`)
    # =========================================================================
    print("\n=== PART B (TEST 5): 100% Independent Out-of-Universe Pool (`ext300`, 225 liquid A-shares, 0% overlap) ===", flush=True)
    ext_mkt = pd.read_parquet(CACHE_5YR / "ext300_market_5yr.parquet")
    ext_meta = json.loads((CACHE_5YR / "ext300_meta.json").read_text())
    ext_groups: dict[str, list[str]] = ext_meta["groups"]
    ext_syms = sorted(ext_mkt["symbol"].unique().tolist())

    overlap = set(ext_syms) & (set(s55_syms) | set(f28_syms))
    assert len(overlap) == 0, f"Overlap detected: {overlap}"
    print(f"  [ext300] verified {len(ext_syms)} stocks across {len(ext_groups)} groups, overlap = 0", flush=True)

    ext_feats: dict[str, dict[str, Any]] = {}
    for sym, g in ext_mkt.groupby("symbol", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        dates, cl, X = compute_symbol_features_vectorized(g)
        if len(dates) > 0:
            ext_feats[str(sym)] = {"dates": dates, "close": cl, "X": X}

    ext_pool_info = {
        "entries": [_GroupEntry(best_group=g, seed=g) for g in sorted(ext_groups.keys())],
        "group_symbols": ext_groups,
    }
    ext_sig_grp = generate_walkforward_signals("ext300_grouped", ext_pool_info, ext_feats, horizon=5)

    ext_global_info = {
        "entries": [_GroupEntry(best_group="ALL_EXT300", seed="ALL_EXT300")],
        "group_symbols": {"ALL_EXT300": ext_syms},
    }
    ext_sig_glob = generate_walkforward_signals("ext300_global", ext_global_info, ext_feats, horizon=5)

    ic_grp, q_grp = compute_rank_ic_and_quintiles(ext_sig_grp, ext_mkt)
    ic_glob, q_glob = compute_rank_ic_and_quintiles(ext_sig_glob, ext_mkt)
    ic_grp.to_csv(STRESS_OUT / "ext300_ic_grouped.csv", index=False)
    q_grp.to_csv(STRESS_OUT / "ext300_quintiles_grouped.csv", index=False)
    ic_glob.to_csv(STRESS_OUT / "ext300_ic_global.csv", index=False)
    q_glob.to_csv(STRESS_OUT / "ext300_quintiles_global.csv", index=False)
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
    saved_daily: dict[str, pd.DataFrame] = {}
    saved_bench: dict[str, pd.DataFrame] = {}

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
                    f"PassEW={row['passive_ew_net']:+6.1%} Alpha={row['active_alpha_5y']:+6.1%}"
                    + (f" (NW-t={st['t_nw']:+.2f}, BootP={st['boot_prob_pos']:.1%})" if st else ""),
                    flush=True,
                )
    pd.DataFrame(ext_rows).to_csv(STRESS_OUT / "stress_ext300.csv", index=False)

    # Also re-generate just the 2 main Blend50 equity curves for strict55 & final28 to complete the 4-panel chart!
    sym_feats: dict[str, dict[str, Any]] = {}
    for sym, g in mkt_df.groupby("symbol", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        dates, cl, X = compute_symbol_features_vectorized(g)
        if len(dates) > 0:
            sym_feats[str(sym)] = {"dates": dates, "close": cl, "X": X}
    s55_sig = generate_walkforward_signals("strict55", universes["strict55"], sym_feats, horizon=5)
    f28_sig = generate_walkforward_signals("final28", universes["final28"], sym_feats, horizon=5)

    mkt_f28 = MarketDataStore(mkt_df[mkt_df["symbol"].isin(f28_syms)], bench_df_raw, min_date="2022-01-04", max_signal_date="2026-11-26")
    r_s55 = run_fixed_period_backtest(
        "s55_blend", "strict55", mkt_s55, DailySignalBook(s55_sig, min_price=5.0), 30, 20, 2, "O2O", True, custom_exposure_map=s55_blend
    )
    r_f28 = run_fixed_period_backtest(
        "f28_blend", "final28", mkt_f28, DailySignalBook(f28_sig, min_price=5.0), 20, 20, 2, "O2O", True, custom_exposure_map=f28_blend
    )
    saved_daily["s55_Blend50_50_MA20 (EW+CSI800)"] = r_s55.daily_df
    saved_bench["s55_Blend50_50_MA20 (EW+CSI800)"] = compute_passive_timed_benchmark(mkt_df, s55_syms, sig_dates, all_dates, s55_blend, mode="O2O")
    saved_daily["f28K20_Blend50_50_MA20 (EW+CSI800)"] = r_f28.daily_df
    saved_bench["f28K20_Blend50_50_MA20 (EW+CSI800)"] = compute_passive_timed_benchmark(mkt_df, f28_syms, sig_dates, all_dates, f28_blend, mode="O2O")

    make_stress_chart(
        saved_daily=saved_daily,
        saved_bench=saved_bench,
        csi800_df=csi800_df,
        timing_df=pd.read_csv(STRESS_OUT / "stress_timing_whipsaw.csv"),
        cost_df=pd.read_csv(STRESS_OUT / "stress_cost_latency.csv"),
        offset_df=pd.read_csv(STRESS_OUT / "stress_offsets.csv"),
        out_path=ARTIFACT_DIR / "extreme_stress_test_overview.png",
    )
    print(f"\n[DONE part 2] finished in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
