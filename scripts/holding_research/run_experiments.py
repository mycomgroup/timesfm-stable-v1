#!/usr/bin/env python3
"""Run Groups A, B, C holding-period & adaptive experiments on strict55 and final28."""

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
sys.path.insert(0, str(SCRIPT_DIR))

from backtest_engine import (
    SPLIT_BLIND_START,
    SPLIT_VAL_END,
    BacktestResult,
    DailySignalBook,
    MarketDataStore,
    run_adaptive_backtest,
    run_fixed_period_backtest,
)

CACHE_DIR = PROJECT_ROOT / "runs" / "holding_research_cache"
OUT_DIR = PROJECT_ROOT / "runs" / "holding_research_results"


def _row_from_result(
    res: BacktestResult,
    group_tag: str,
    family: str,
    config_desc: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    m = res.metrics
    bc = res.blocked_counts
    bcb = res.blocked_counts_blind
    row = {
        "group_tag": group_tag,
        "pool": res.pool,
        "family": family,
        "strategy": res.name,
        "config": config_desc,
        "mode": res.mode,
        "full_gross_ret": m["full_gross_ret"],
        "full_net_ret": m["full_net_ret"],
        "full_max_dd": m["full_max_dd"],
        "full_sharpe": m["full_sharpe"],
        "avg_daily_turnover": m["avg_daily_turnover"],
        "avg_hold_days": m["avg_hold_days"],
        "avg_exposure": m["avg_exposure"],
        "val_gross_ret": m["val_gross_ret"],
        "val_net_ret": m["val_net_ret"],
        "blind_gross_ret": m["blind_gross_ret"],
        "blind_net_ret": m["blind_net_ret"],
        "blind_max_dd": m["blind_max_dd"],
        "blind_sharpe": m["blind_sharpe"],
        "m_2026-01": m.get("m_2026-01", np.nan),
        "m_2026-02": m.get("m_2026-02", np.nan),
        "m_2026-03": m.get("m_2026-03", np.nan),
        "m_2026-04": m.get("m_2026-04", np.nan),
        "blocked_buy_lu": bc["buy_limit_up"],
        "blocked_buy_susp": bc["buy_suspended"],
        "blocked_sell_ld": bc["sell_limit_down"],
        "blocked_sell_susp": bc["sell_suspended"],
        "blocked_total": sum(bc.values()),
        "blind_blocked_buy_lu": bcb.get("buy_limit_up", 0),
        "blind_blocked_buy_susp": bcb.get("buy_suspended", 0),
        "blind_blocked_sell_ld": bcb.get("sell_limit_down", 0),
        "blind_blocked_sell_susp": bcb.get("sell_suspended", 0),
        "blind_blocked_total": sum(bcb.values()),
    }
    if extra:
        row.update(extra)
    return row


def compute_benchmark_alpha(
    res: BacktestResult,
    market: MarketDataStore,
) -> list[dict[str, Any]]:
    """Compute exact date-aligned full & blind Alpha against all required benchmarks."""
    df = res.daily_df.copy()
    # Map signal date d_t -> realized return date d_{t+1}
    next_date_map = {market.all_dates[i]: market.all_dates[i + 1] for i in range(len(market.all_dates) - 1)}
    df["ret_date"] = df["date"].map(next_date_map)

    bench_specs = [
        ("strict55_ew", "strict55_ew_ret", "自身股票池等权 (strict55 351只)"),
        ("final28_ew", "final28_ew_ret", "对照组等权 (final28 187只)"),
        ("sh000906", "sh000906_ret", "中证800 (sh000906)"),
        ("csi800_proxy", "csi800_proxy_ret", "0.5*沪深300+0.5*中证500"),
        ("sh000001", "sh000001_ret", "上证指数 (sh000001)"),
        ("sh000300", "sh000300_ret", "沪深300 (sh000300)"),
        ("sh000905", "sh000905_ret", "中证500 (sh000905)"),
    ]

    rows: list[dict[str, Any]] = []
    for b_key, col, label in bench_specs:
        if col not in market.bench.columns:
            continue
        b_series = market.bench[col]
        merged = df.copy()
        merged["b_ret"] = merged["ret_date"].map(b_series)
        valid = merged.dropna(subset=["b_ret"])
        if valid.empty:
            continue

        def _calc(sub: pd.DataFrame) -> tuple[float, float, float, float]:
            s_net = float((1.0 + sub["net_ret"]).prod() - 1.0)
            s_gross = float((1.0 + sub["gross_ret"]).prod() - 1.0)
            b_cum = float((1.0 + sub["b_ret"]).prod() - 1.0)
            return s_gross, s_net, b_cum, s_net - b_cum

        fg, fn, fb, fa = _calc(valid)
        blind_v = valid[valid["date"] >= SPLIT_BLIND_START]
        bg, bn, bb, ba = _calc(blind_v)

        rows.append(
            {
                "strategy": res.name,
                "mode": res.mode,
                "benchmark_key": b_key,
                "benchmark_label": label,
                "aligned_end_sig_date": str(valid["date"].max()),
                "aligned_end_ret_date": str(valid["ret_date"].max()),
                "n_days_full": len(valid),
                "n_days_blind": len(blind_v),
                "strat_full_net": fn,
                "bench_full_ret": fb,
                "alpha_full_net": fa,
                "strat_blind_net": bn,
                "bench_blind_ret": bb,
                "alpha_blind_net": ba,
            }
        )
    return rows


def main() -> int:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    mkt = pd.read_parquet(CACHE_DIR / "market_2026.parquet")
    bench = pd.read_parquet(CACHE_DIR / "benchmarks_2026.parquet")
    sig55_h1 = pd.read_parquet(CACHE_DIR / "signals_strict55_h1.parquet")
    sig28_h1 = pd.read_parquet(CACHE_DIR / "signals_final28_h1.parquet")
    sig55_h5_ad = pd.read_parquet(CACHE_DIR / "signals_strict55_h5_adapter.parquet")
    h5_zs_path = CACHE_DIR / "signals_strict55_h5_timesfm_zs.parquet"
    sig55_h5_zs = pd.read_parquet(h5_zs_path) if h5_zs_path.exists() else None

    market = MarketDataStore(mkt, bench)
    book55 = DailySignalBook(sig55_h1)
    book28 = DailySignalBook(sig28_h1)
    book55_h5_ad = DailySignalBook(sig55_h5_ad)
    book55_h5_zs = DailySignalBook(sig55_h5_zs) if sig55_h5_zs is not None else None

    all_rows: list[dict[str, Any]] = []
    offset_range_rows: list[dict[str, Any]] = []
    results_registry: dict[tuple[str, str], BacktestResult] = {}

    # =========================================================================
    # GROUP A: Fixed Rebalance Period Sensitivity (T = 1, 2, 3, 5, 10)
    # =========================================================================
    print("=== Running Group A: Fixed Period Sensitivity ===", flush=True)
    group_a_configs = [
        ("strict55", book55, "strict55_Top20", 20, None),
        ("strict55", book55, "strict55_Top10_G2", 10, 2),
        ("strict55", book55, "strict55_Top20_G2", 20, 2),
        ("final28", book28, "final28_Top20", 20, None),
        ("final28", book28, "final28_Top10_G2", 10, 2),
    ]

    for pool, book, prefix, top_k, mpg in group_a_configs:
        for T in [1, 2, 3, 5, 10]:
            for mode in ["C2C", "O2O"]:
                # 1. Overlapping Tranches (for T=1 identical to single)
                name = f"A_{prefix}_T{T}"
                res = run_fixed_period_backtest(
                    name=name,
                    pool=pool,
                    market=market,
                    signals=book,
                    top_k=top_k,
                    period_T=T,
                    max_per_group=mpg,
                    mode=mode,
                    overlapping=(T > 1),
                    offset=0,
                )
                results_registry[(name, mode)] = res

                # 2. Single-Start offsets min~max range for T > 1
                extra: dict[str, Any] = {}
                if T > 1:
                    off_full_nets, off_blind_nets, off_sharpes = [], [], []
                    for off in range(T):
                        r_off = run_fixed_period_backtest(
                            name=f"{name}_off{off}",
                            pool=pool,
                            market=market,
                            signals=book,
                            top_k=top_k,
                            period_T=T,
                            max_per_group=mpg,
                            mode=mode,
                            overlapping=False,
                            offset=off,
                        )
                        off_full_nets.append(r_off.metrics["full_net_ret"])
                        off_blind_nets.append(r_off.metrics["blind_net_ret"])
                        off_sharpes.append(r_off.metrics["full_sharpe"])
                    extra = {
                        "offset_full_net_min": float(min(off_full_nets)),
                        "offset_full_net_max": float(max(off_full_nets)),
                        "offset_blind_net_min": float(min(off_blind_nets)),
                        "offset_blind_net_max": float(max(off_blind_nets)),
                        "offset_sharpe_min": float(min(off_sharpes)),
                        "offset_sharpe_max": float(max(off_sharpes)),
                    }
                    offset_range_rows.append(
                        {
                            "strategy": name,
                            "pool": pool,
                            "mode": mode,
                            "T": T,
                            "tranche_full_net": res.metrics["full_net_ret"],
                            "tranche_blind_net": res.metrics["blind_net_ret"],
                            **extra,
                        }
                    )
                all_rows.append(
                    _row_from_result(
                        res,
                        group_tag="A_Fixed",
                        family=f"Fixed_{prefix}",
                        config_desc=f"T={T}, {'Tranche' if T>1 else 'Daily'}, K={top_k}, G={mpg or 'NoCap'}",
                        extra=extra,
                    )
                )

    # Group A Extra: True horizon=5 weekly models + 5-day holding vs horizon=1 + 5-day holding
    print("=== Running Group A-Weekly: Horizon=5 vs Horizon=1 (T=5) ===", flush=True)
    weekly_books = [("h5_Adapter", book55_h5_ad)]
    if book55_h5_zs is not None:
        weekly_books.append(("h5_TimesFM_ZS", book55_h5_zs))

    for w_label, w_book in weekly_books:
        for prefix, top_k, mpg in [("Top20", 20, None), ("Top10_G2", 10, 2), ("Top20_G2", 20, 2)]:
            for mode in ["C2C", "O2O"]:
                name = f"A_strict55_{w_label}_{prefix}_T5"
                res = run_fixed_period_backtest(
                    name=name,
                    pool="strict55",
                    market=market,
                    signals=w_book,
                    top_k=top_k,
                    period_T=5,
                    max_per_group=mpg,
                    mode=mode,
                    overlapping=True,
                )
                results_registry[(name, mode)] = res
                off_full_nets, off_blind_nets = [], []
                for off in range(5):
                    r_off = run_fixed_period_backtest(
                        name=f"{name}_off{off}",
                        pool="strict55",
                        market=market,
                        signals=w_book,
                        top_k=top_k,
                        period_T=5,
                        max_per_group=mpg,
                        mode=mode,
                        overlapping=False,
                        offset=off,
                    )
                    off_full_nets.append(r_off.metrics["full_net_ret"])
                    off_blind_nets.append(r_off.metrics["blind_net_ret"])
                all_rows.append(
                    _row_from_result(
                        res,
                        group_tag="A_Weekly_H5",
                        family=f"Weekly_{w_label}",
                        config_desc=f"{w_label}, T=5 Tranche, K={top_k}, G={mpg or 'NoCap'}",
                        extra={
                            "offset_full_net_min": float(min(off_full_nets)),
                            "offset_full_net_max": float(max(off_full_nets)),
                            "offset_blind_net_min": float(min(off_blind_nets)),
                            "offset_blind_net_max": float(max(off_blind_nets)),
                        },
                    )
                )

    # =========================================================================
    # GROUP B: 4 Adaptive Holding Frameworks on strict55 (Top10 G2 & Top20 G2)
    #          + core controls on final28
    # =========================================================================
    print("=== Running Group B: 4 Adaptive Holding Frameworks ===", flush=True)

    # B1: Rank Buffer
    b1_specs = [
        ("strict55", book55, 10, [25, 30, 40]),
        ("strict55", book55, 20, [40, 50, 60]),
        ("final28", book28, 10, [25, 30]),
        ("final28", book28, 20, [40, 50]),
    ]
    for pool, book, k_in, k_outs in b1_specs:
        for k_out in k_outs:
            for mode in ["C2C", "O2O"]:
                name = f"B1_RankBuf_{pool}_K{k_in}_Out{k_out}_G2"
                res = run_adaptive_backtest(
                    name=name,
                    pool=pool,
                    market=market,
                    signals=book,
                    strategy_type="rank_buffer",
                    top_k=k_in,
                    max_per_group=2,
                    mode=mode,
                    params={"k_out": k_out},
                )
                results_registry[(name, mode)] = res
                all_rows.append(
                    _row_from_result(
                        res,
                        group_tag="B1_RankBuffer",
                        family=f"RankBuf_K{k_in}",
                        config_desc=f"K_in={k_in}, K_out={k_out}, G=2",
                    )
                )

    # B2: Signal-Decay Exit
    for pool, book, ks in [("strict55", book55, [10, 20]), ("final28", book28, [10])]:
        for top_k in ks:
            for exit_thresh in [0.0, -0.3, -0.5]:
                for max_hold in [5, 7, 10]:
                    if pool == "final28" and not (exit_thresh in {0.0, -0.3} and max_hold in {5, 10}):
                        continue
                    for mode in ["C2C", "O2O"]:
                        th_str = f"{exit_thresh:+.1f}".replace("+", "p").replace("-", "m").replace(".", "")
                        name = f"B2_SigDecay_{pool}_K{top_k}_th{th_str}_H{max_hold}_G2"
                        res = run_adaptive_backtest(
                            name=name,
                            pool=pool,
                            market=market,
                            signals=book,
                            strategy_type="signal_decay",
                            top_k=top_k,
                            max_per_group=2,
                            mode=mode,
                            params={"exit_thresh": exit_thresh, "max_hold": max_hold},
                        )
                        results_registry[(name, mode)] = res
                        all_rows.append(
                            _row_from_result(
                                res,
                                group_tag="B2_SignalDecay",
                                family=f"SigDecay_K{top_k}",
                                config_desc=f"K={top_k}, exit<={exit_thresh:.1f}%, maxH={max_hold}d, G=2",
                            )
                        )

    # B3: Volatility-Adaptive Holding
    vol_schemes = [
        ("abs_2_4_7", "Vol>25%:2d / 15-25%:4d / <15%:7d"),
        ("abs_3_5_8", "Vol>25%:3d / 15-25%:5d / <15%:8d"),
        ("q120_2_5_8", "Roll120d Tercile 2/5/8d"),
        ("q252_3_5_8", "Roll252d Tercile 3/5/8d"),
    ]
    for pool, book, ks in [("strict55", book55, [10, 20]), ("final28", book28, [10])]:
        for top_k in ks:
            for scheme_key, scheme_desc in vol_schemes:
                if pool == "final28" and scheme_key not in {"abs_3_5_8", "q120_2_5_8"}:
                    continue
                for mode in ["C2C", "O2O"]:
                    name = f"B3_VolAdapt_{pool}_K{top_k}_{scheme_key}_G2"
                    res = run_adaptive_backtest(
                        name=name,
                        pool=pool,
                        market=market,
                        signals=book,
                        strategy_type="vol_adaptive",
                        top_k=top_k,
                        max_per_group=2,
                        mode=mode,
                        params={"vol_scheme": scheme_key},
                    )
                    results_registry[(name, mode)] = res
                    all_rows.append(
                        _row_from_result(
                            res,
                            group_tag="B3_VolAdaptive",
                            family=f"VolAdapt_K{top_k}",
                            config_desc=f"K={top_k}, {scheme_desc}, G=2",
                        )
                    )

    # B4: Triple-Barrier
    for pool, book, ks in [("strict55", book55, [10, 20]), ("final28", book28, [10])]:
        for top_k in ks:
            for max_hold in [5, 7]:
                for tp, sl in [(0.06, -0.03), (0.06, -0.04), (0.08, -0.03), (0.08, -0.04)]:
                    if pool == "final28" and not (max_hold == 5 and (tp, sl) in {(0.06, -0.03), (0.08, -0.04)}):
                        continue
                    for mode in ["C2C", "O2O"]:
                        name = f"B4_TriBar_{pool}_K{top_k}_H{max_hold}_TP{int(tp*100)}_SL{int(abs(sl)*100)}_G2"
                        res = run_adaptive_backtest(
                            name=name,
                            pool=pool,
                            market=market,
                            signals=book,
                            strategy_type="triple_barrier",
                            top_k=top_k,
                            max_per_group=2,
                            mode=mode,
                            params={"max_hold": max_hold, "tp": tp, "sl": sl},
                        )
                        results_registry[(name, mode)] = res
                        all_rows.append(
                            _row_from_result(
                                res,
                                group_tag="B4_TripleBarrier",
                                family=f"TriBar_K{top_k}",
                                config_desc=f"K={top_k}, H={max_hold}d, TP=+{int(tp*100)}%, SL={int(sl*100)}%, G=2",
                            )
                        )

    # =========================================================================
    # Identify Top 2 A/B strategies on strict55 (by O2O blind_net_ret + full robustness)
    # =========================================================================
    ab_df = pd.DataFrame(all_rows)
    s55_ab_o2o = ab_df[
        (ab_df["pool"] == "strict55")
        & (ab_df["mode"] == "O2O")
        & (ab_df["group_tag"] != "A_Weekly_H5")
    ].copy()
    # Rank by blind_net_ret (core evaluation criterion!) and print top 15
    top_o2o = s55_ab_o2o.sort_values(["blind_net_ret", "full_sharpe"], ascending=[False, False]).head(15)
    print("\n=== Top 15 strict55 A/B strategies by O2O Blind Net Return ===")
    cols_show = ["group_tag", "strategy", "full_net_ret", "full_max_dd", "full_sharpe", "avg_daily_turnover", "avg_hold_days", "blind_net_ret"]
    print(top_o2o[cols_show].to_string(index=False))

    # Pick Top 2 DISTINCT families (best Adaptive + best Fixed or Top 2 overall distinct families) for Group C ablations!
    # Also keep explicit Top10 vs Top20 head-inversion ablation!
    picked_for_c: list[dict[str, Any]] = []
    seen_families: set[str] = set()
    for _, row in top_o2o.iterrows():
        fam_root = row["group_tag"]
        if fam_root not in seen_families:
            picked_for_c.append(row.to_dict())
            seen_families.add(fam_root)
        if len(picked_for_c) >= 2:
            break
    print("\n=== Selected Top 2 Distinct-Family A/B Strategies for Group C Ablations ===")
    for p in picked_for_c:
        print(f"  -> {p['strategy']} ({p['config']}): O2O blind_net={p['blind_net_ret']*100:+.2f}%, full_net={p['full_net_ret']*100:+.2f}%, sharpe={p['full_sharpe']:.2f}")

    # =========================================================================
    # GROUP C: Low-Cost Ablations (C1: Low-Price/Z-score/Clip, C2: MA20 Timing)
    # =========================================================================
    print("\n=== Running Group C: Ablations on Top 2 + Head-Inversion Check ===", flush=True)

    # Pre-build C1 modified signal books for strict55
    c1_books = {
        "raw": book55,
        "p5": DailySignalBook(sig55_h1, min_price=5.0, exp_ret_transform="raw"),
        "gz": DailySignalBook(sig55_h1, min_price=None, exp_ret_transform="group_zscore"),
        "p5_gz": DailySignalBook(sig55_h1, min_price=5.0, exp_ret_transform="group_zscore"),
        "p5_clip5": DailySignalBook(sig55_h1, min_price=5.0, exp_ret_transform="clip_5"),
    }

    def _run_from_strategy_name(
        strat_name: str,
        sig_book: DailySignalBook,
        mode: str,
        suffix: str,
        timing_index: str | None = None,
        below_ma20_exposure: float = 1.0,
    ) -> BacktestResult:
        # Parse strategy back to runner call cleanly
        out_name = f"C_{strat_name}_{suffix}"
        if strat_name.startswith("A_strict55_Top"):
            parts = strat_name.split("_")
            # e.g. A_strict55_Top20_T5 or A_strict55_Top10_G2_T5
            top_k = 10 if "Top10" in strat_name else 20
            mpg = 2 if "_G2_" in strat_name else None
            T = int(parts[-1][1:])
            return run_fixed_period_backtest(
                out_name, "strict55", market, sig_book, top_k=top_k, period_T=T,
                max_per_group=mpg, mode=mode, overlapping=(T > 1),
                timing_index=timing_index, below_ma20_exposure=below_ma20_exposure,
            )
        if strat_name.startswith("B1_RankBuf_"):
            # B1_RankBuf_strict55_K10_Out30_G2
            toks = strat_name.split("_")
            k_in = int(toks[3][1:])
            k_out = int(toks[4][3:])
            return run_adaptive_backtest(
                out_name, "strict55", market, sig_book, "rank_buffer", top_k=k_in, max_per_group=2,
                mode=mode, params={"k_out": k_out}, timing_index=timing_index, below_ma20_exposure=below_ma20_exposure,
            )
        if strat_name.startswith("B2_SigDecay_"):
            # B2_SigDecay_strict55_K10_thm03_H7_G2
            toks = strat_name.split("_")
            top_k = int(toks[3][1:])
            th_tok = toks[4][2:]
            sign = -1.0 if th_tok.startswith("m") else 1.0
            exit_thresh = sign * int(th_tok[1:]) / 10.0
            max_hold = int(toks[5][1:])
            return run_adaptive_backtest(
                out_name, "strict55", market, sig_book, "signal_decay", top_k=top_k, max_per_group=2,
                mode=mode, params={"exit_thresh": exit_thresh, "max_hold": max_hold},
                timing_index=timing_index, below_ma20_exposure=below_ma20_exposure,
            )
        if strat_name.startswith("B3_VolAdapt_"):
            # B3_VolAdapt_strict55_K10_abs_3_5_8_G2
            toks = strat_name.split("_")
            top_k = int(toks[3][1:])
            scheme_key = "_".join(toks[4:-1])
            return run_adaptive_backtest(
                out_name, "strict55", market, sig_book, "vol_adaptive", top_k=top_k, max_per_group=2,
                mode=mode, params={"vol_scheme": scheme_key},
                timing_index=timing_index, below_ma20_exposure=below_ma20_exposure,
            )
        if strat_name.startswith("B4_TriBar_"):
            # B4_TriBar_strict55_K10_H5_TP6_SL3_G2
            toks = strat_name.split("_")
            top_k = int(toks[3][1:])
            max_hold = int(toks[4][1:])
            tp = int(toks[5][2:]) / 100.0
            sl = -int(toks[6][2:]) / 100.0
            return run_adaptive_backtest(
                out_name, "strict55", market, sig_book, "triple_barrier", top_k=top_k, max_per_group=2,
                mode=mode, params={"max_hold": max_hold, "tp": tp, "sl": sl},
                timing_index=timing_index, below_ma20_exposure=below_ma20_exposure,
            )
        raise ValueError(f"Cannot parse strategy: {strat_name}")

    # Run C1 & C2 ablations on Top 2 picked strategies
    c_ablation_specs = [
        ("C1_PriceGe5", "p5", None, 1.0, "Filter last_price>=5"),
        ("C1_GroupZScore", "gz", None, 1.0, "Group Z-score expected_return"),
        ("C1_PriceGe5_GZ", "p5_gz", None, 1.0, "last_price>=5 + Group Z-score"),
        ("C1_PriceGe5_Clip5", "p5_clip5", None, 1.0, "last_price>=5 + Clip[-5%,+5%]"),
        ("C2_EW_MA20_50", "raw", "strict55_ew", 0.5, "strict55_ew < MA20 -> 50%"),
        ("C2_EW_MA20_00", "raw", "strict55_ew", 0.0, "strict55_ew < MA20 -> 0%"),
        ("C2_CSI800_MA20_50", "raw", "sh000906", 0.5, "sh000906 < MA20 -> 50%"),
        ("C2_CSI800_MA20_00", "raw", "sh000906", 0.0, "sh000906 < MA20 -> 0%"),
        ("C12_P5_EW_MA20_50", "p5", "strict55_ew", 0.5, "price>=5 + strict55_ew MA20->50%"),
        ("C12_P5GZ_EW_MA20_50", "p5_gz", "strict55_ew", 0.5, "price>=5 + GZ + strict55_ew MA20->50%"),
    ]

    for p in picked_for_c:
        base_name = p["strategy"]
        for abl_key, bk_key, t_idx, b_exp, desc in c_ablation_specs:
            for mode in ["C2C", "O2O"]:
                res = _run_from_strategy_name(
                    base_name, c1_books[bk_key], mode, abl_key, timing_index=t_idx, below_ma20_exposure=b_exp
                )
                results_registry[(res.name, mode)] = res
                all_rows.append(
                    _row_from_result(
                        res,
                        group_tag="C_Ablation",
                        family=f"Abl_{base_name}",
                        config_desc=f"{base_name} + {desc}",
                    )
                )

    # Explicit Head-Inversion Diagnostic: Top 10 G2 vs Top 20 G2 under T=1 & T=5 across C1 filters
    head_inv_rows: list[dict[str, Any]] = []
    for bk_key, bk_label in [
        ("raw", "Raw (Baseline)"),
        ("p5", "last_price >= 5"),
        ("gz", "Group Z-score"),
        ("p5_gz", "last_price >= 5 + Group Z-score"),
        ("p5_clip5", "last_price >= 5 + Clip[-5%,+5%]"),
    ]:
        for T in [1, 5]:
            for top_k in [10, 20]:
                for mode in ["C2C", "O2O"]:
                    r = run_fixed_period_backtest(
                        f"HI_{bk_key}_T{T}_K{top_k}_G2",
                        "strict55",
                        market,
                        c1_books[bk_key],
                        top_k=top_k,
                        period_T=T,
                        max_per_group=2,
                        mode=mode,
                        overlapping=(T > 1),
                    )
                    head_inv_rows.append(
                        {
                            "filter": bk_label,
                            "T": T,
                            "top_k": top_k,
                            "mode": mode,
                            "full_gross_ret": r.metrics["full_gross_ret"],
                            "full_net_ret": r.metrics["full_net_ret"],
                            "blind_gross_ret": r.metrics["blind_gross_ret"],
                            "blind_net_ret": r.metrics["blind_net_ret"],
                            "full_sharpe": r.metrics["full_sharpe"],
                            "avg_daily_turnover": r.metrics["avg_daily_turnover"],
                        }
                    )

    # =========================================================================
    # Multi-Benchmark Alpha for Top 3 Strategies (across A/B and C)
    # =========================================================================
    full_df = pd.DataFrame(all_rows)
    # Top 3 A/B on strict55 (O2O blind net ret, distinct families) + overall Top 3 including C
    s55_all_o2o = full_df[(full_df["pool"] == "strict55") & (full_df["mode"] == "O2O")].copy()
    top3_ab_names: list[str] = []
    seen_ab_fams: set[str] = set()
    for _, r in s55_all_o2o[s55_all_o2o["group_tag"].str.startswith(("A_Fixed", "B"))].sort_values(
        ["blind_net_ret", "full_sharpe"], ascending=[False, False]
    ).iterrows():
        if r["group_tag"] not in seen_ab_fams:
            top3_ab_names.append(r["strategy"])
            seen_ab_fams.add(r["group_tag"])
        if len(top3_ab_names) >= 3:
            break

    top3_overall_names: list[str] = []
    seen_all_keys: set[str] = set()
    for _, r in s55_all_o2o.sort_values(["blind_net_ret", "full_sharpe"], ascending=[False, False]).iterrows():
        if r["strategy"] not in seen_all_keys:
            top3_overall_names.append(r["strategy"])
            seen_all_keys.add(r["strategy"])
        if len(top3_overall_names) >= 3:
            break

    alpha_target_names = list(dict.fromkeys(top3_ab_names + top3_overall_names))
    alpha_rows: list[dict[str, Any]] = []
    for s_name in alpha_target_names:
        for mode in ["C2C", "O2O"]:
            res = results_registry[(s_name, mode)]
            alpha_rows.extend(compute_benchmark_alpha(res, market))

    # Save all results
    full_df.to_csv(OUT_DIR / "all_experiments_summary.csv", index=False)
    pd.DataFrame(offset_range_rows).to_csv(OUT_DIR / "fixed_offset_ranges.csv", index=False)
    pd.DataFrame(head_inv_rows).to_csv(OUT_DIR / "head_inversion_check.csv", index=False)
    pd.DataFrame(alpha_rows).to_csv(OUT_DIR / "top3_benchmark_alpha.csv", index=False)

    # Save daily equity curves for top strategies + baseline for plotting
    curves_to_save = list(dict.fromkeys(["A_strict55_Top20_T1", "A_strict55_Top10_G2_T1", "A_strict55_Top20_T5"] + alpha_target_names))
    curve_frames = []
    for s_name in curves_to_save:
        for mode in ["C2C", "O2O"]:
            if (s_name, mode) in results_registry:
                d = results_registry[(s_name, mode)].daily_df.copy()
                d["strategy"] = s_name
                d["mode"] = mode
                curve_frames.append(d)
    pd.concat(curve_frames, ignore_index=True).to_parquet(OUT_DIR / "top_daily_curves.parquet", index=False)

    meta_out = {
        "picked_for_c": [p["strategy"] for p in picked_for_c],
        "top3_ab_names": top3_ab_names,
        "top3_overall_names": top3_overall_names,
        "has_timesfm_h5_zs": book55_h5_zs is not None,
        "total_runs": len(full_df),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "experiment_meta.json").write_text(json.dumps(meta_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[done] Ran {len(full_df)} backtest runs in {time.time()-t0:.2f}s. Saved to {OUT_DIR}")
    print("Top 3 A/B (distinct families):", top3_ab_names)
    print("Top 3 Overall:", top3_overall_names)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
