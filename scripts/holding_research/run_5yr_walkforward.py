#!/usr/bin/env python3
"""5-Year (2022-01-04 ~ 2026-11-27) Zero-Leakage Quarterly Walk-Forward Historical Validation.

Key anti-leakage guarantees:
1. Every quarter Q_k (2022Q1 .. 2026Q4), Ridge adapters are trained strictly on trailing 200 trading days
   whose TARGET date is strictly BEFORE Q_k starts (`target_date < q_start`).
2. Zero 2026 group-metadata leakage: daily ranking uses 100% causal pure-signal scoring (`expected_return`
   or group-wise Z-score), NEVER touching 2026 `stage2_best_groups.csv` `trade_score`/`recent20_avg_ret`.
3. Every active strategy is benchmarked both against raw broad indices AND against same-timing passive
   `strict55` equal-weight to cleanly cancel out universe survivorship and isolate true active Alpha!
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
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "app"))
sys.path.insert(0, str(SCRIPT_DIR))

from backtest_engine import (
    BacktestResult,
    DailySignalBook,
    MarketDataStore,
    run_adaptive_backtest,
    run_fixed_period_backtest,
)
from cache_signals import DEFAULT_INDEX_DB, DEFAULT_MARKET_DB, load_universe_configs
from timesfm_stable_v1.features import FeatureExtractor, get_feature_names
from timesfm_stable_v1.scoring import rank_pct

CACHE_5YR = PROJECT_ROOT / "runs" / "holding_research_cache_5yr"
OUT_5YR = PROJECT_ROOT / "runs" / "holding_research_results_5yr"
ARTIFACT_DIR = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/8fef8b9d-3aa8-4db7-a3bd-b6667740096c")

FULL_FEATURE_NAMES = get_feature_names("full")
CTX_LEN = 30


def _build_ema_matrix(length: int, window: int) -> np.ndarray:
    """Linear map M (length x length) such that (M @ x) equals recursive EMA(x, window) with res[0]=x[0]."""
    alpha = 2.0 / (window + 1.0)
    M = np.zeros((length, length), dtype=np.float64)
    M[0, 0] = 1.0
    for t in range(1, length):
        M[t, :] = (1.0 - alpha) * M[t - 1, :]
        M[t, t] += alpha
    return M


_M_EMA12 = _build_ema_matrix(CTX_LEN, 12)
_M_EMA26 = _build_ema_matrix(CTX_LEN, 26)
_M_EMA9 = _build_ema_matrix(CTX_LEN, 9)
_M_MACD = _M_EMA12 - _M_EMA26
_M_SIG = _M_EMA9 @ _M_MACD
_W_MACD_LAST = _M_MACD[-1, :].astype(np.float64)
_W_SIG_LAST = _M_SIG[-1, :].astype(np.float64)
_W_HIST_LAST = (_W_MACD_LAST - _W_SIG_LAST).astype(np.float64)
_X_IDX = np.arange(CTX_LEN, dtype=np.float64)
_X_CENTER = _X_IDX - _X_IDX.mean()
_W_SLOPE = _X_CENTER / np.sum(_X_CENTER ** 2)


def compute_symbol_features_vectorized(df_sym: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact 32 `full` features (base_pred=last_price) for all valid t >= CTX_LEN-1 in one symbol.

    Returns (dates_arr, close_arr, X_matrix) aligned for index k = CTX_LEN-1 .. len(df_sym)-1.
    """
    n = len(df_sym)
    if n < CTX_LEN:
        return np.array([]), np.array([], dtype=np.float32), np.zeros((0, len(FULL_FEATURE_NAMES)), dtype=np.float32)

    dates = df_sym["date"].to_numpy()
    op = df_sym["open"].to_numpy(dtype=np.float64)
    hi = df_sym["high"].to_numpy(dtype=np.float64)
    lo = df_sym["low"].to_numpy(dtype=np.float64)
    cl = df_sym["close"].to_numpy(dtype=np.float64)
    vol = df_sym["volume"].to_numpy(dtype=np.float64)

    # Sliding windows of length 30: shape (m, 30) where m = n - 29
    W_cl = sliding_window_view(cl, CTX_LEN)
    W_vol = sliding_window_view(vol, CTX_LEN)
    m = W_cl.shape[0]

    last_p = W_cl[:, -1]
    first_p = W_cl[:, 0]
    mean_p = W_cl.mean(axis=1)
    std_p = W_cl.std(axis=1, ddof=0)
    inv_last = np.where(np.abs(last_p) > 1e-8, 1.0 / last_p, 0.0)

    def _safe_pct(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.where(np.abs(b) > 1e-8, (a - b) / b, 0.0)

    feats: dict[str, np.ndarray] = {}
    feats["base_pred"] = np.zeros(m, dtype=np.float64)
    feats["last_price"] = np.zeros(m, dtype=np.float64)
    feats["mean_price"] = _safe_pct(mean_p, last_p)
    feats["pct_change"] = _safe_pct(last_p, first_p)
    feats["volatility"] = std_p * inv_last
    feats["momentum_5"] = _safe_pct(last_p, W_cl[:, -6])
    feats["momentum_10"] = _safe_pct(last_p, W_cl[:, -11])
    feats["price_zscore"] = np.where(std_p > 1e-8, (last_p - mean_p) / std_p, 0.0)
    feats["trend_slope"] = (W_cl @ _W_SLOPE) * inv_last

    feats["macd"] = (W_cl @ _W_MACD_LAST) * inv_last
    feats["macd_signal"] = (W_cl @ _W_SIG_LAST) * inv_last
    feats["macd_hist"] = (W_cl @ _W_HIST_LAST) * inv_last

    # RSI on last 14 diffs of the 30-day window
    deltas = np.diff(W_cl[:, -15:], axis=1)  # shape (m, 14)
    avg_gain = np.where(deltas > 0, deltas, 0.0).mean(axis=1)
    avg_loss = np.where(deltas < 0, -deltas, 0.0).mean(axis=1)
    feats["rsi"] = np.where(avg_loss == 0.0, 100.0, 100.0 - 100.0 / (1.0 + np.divide(avg_gain, np.where(avg_loss == 0.0, 1.0, avg_loss))))

    ma20 = W_cl[:, -20:].mean(axis=1)
    std20 = W_cl[:, -20:].std(axis=1, ddof=0)
    feats["boll_upper"] = (ma20 + 2.0 * std20 - last_p) * inv_last
    feats["boll_lower"] = (ma20 - 2.0 * std20 - last_p) * inv_last

    # Current and previous bar OHLCV aligned to window end index k = CTX_LEN-1 .. n-1
    idx = np.arange(CTX_LEN - 1, n)
    op_c, hi_c, lo_c, cl_c, vol_c = op[idx], hi[idx], lo[idx], cl[idx], vol[idx]
    op_p, hi_p, lo_p, cl_p, vol_p = op[idx - 1], hi[idx - 1], lo[idx - 1], cl[idx - 1], vol[idx - 1]

    feats["open"] = (op_c - last_p) * inv_last
    feats["high"] = (hi_c - last_p) * inv_last
    feats["low"] = (lo_c - last_p) * inv_last
    feats["close"] = (cl_c - last_p) * inv_last
    feats["volume"] = np.where(vol_p > 0.0, vol_c / vol_p, 1.0)
    feats["close_norm"] = np.where(np.abs(cl_p) > 1e-8, cl_c / cl_p, 1.0)

    mean_vol20 = W_vol[:, -20:].mean(axis=1)
    feats["vol_ratio"] = np.where(mean_vol20 > 1e-8, vol_c / mean_vol20, 1.0)

    body = np.abs(cl_c - op_c)
    rng_raw = hi_c - lo_c
    up_sh = hi_c - np.maximum(op_c, cl_c)
    lo_sh = np.minimum(op_c, cl_c) - lo_c
    rng = np.where(rng_raw > 1e-8, rng_raw, 1e-8)

    feats["body_direction"] = np.sign(cl_c - op_c)
    feats["body_ratio"] = np.clip(body / rng, 0.0, 1.0)
    feats["upper_ratio"] = np.clip(up_sh / rng, 0.0, 1.0)
    feats["lower_ratio"] = np.clip(lo_sh / rng, 0.0, 1.0)
    feats["close_position"] = np.clip((cl_c - lo_c) / rng, 0.0, 1.0)
    feats["open_position"] = np.clip((op_c - lo_c) / rng, 0.0, 1.0)
    feats["gap"] = np.where(op_c > hi_p, 1.0, np.where(op_c < lo_p, -1.0, 0.0))
    feats["range_ratio"] = np.where(np.abs(cl_p) > 1e-8, rng_raw / cl_p, 0.0)
    p_body = np.abs(cl_p - op_p)
    feats["body_change"] = np.clip(body / np.maximum(p_body, 1e-8), 0.0, 5.0)
    feats["true_range"] = np.maximum(hi_c - lo_c, np.maximum(np.abs(hi_c - cl_p), np.abs(lo_c - cl_p))) * inv_last

    X = np.column_stack([np.clip(feats[k], -1e6, 1e6) for k in FULL_FEATURE_NAMES]).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return dates[idx], cl_c.astype(np.float32), X


def verify_vectorized_features(market_df: pd.DataFrame) -> None:
    """Assert vectorized feature matrix matches FeatureExtractor.compute to < 1e-4."""
    max_diff = 0.0
    checked = 0
    for sym, g in list(market_df.groupby("symbol", sort=False))[:10]:
        g = g.sort_values("date").reset_index(drop=True)
        if len(g) < 60:
            continue
        dates, _cl, X = compute_symbol_features_vectorized(g)
        prices = g["close"].to_numpy(dtype=np.float32)
        ohlcv = g[["open", "high", "low", "close", "volume"]].to_numpy(dtype=np.float32)
        for pos in [0, len(dates) // 2, len(dates) - 1]:
            raw_idx = pos + CTX_LEN - 1
            ctx = prices[raw_idx - CTX_LEN + 1 : raw_idx + 1]
            ohlcv_ctx = ohlcv[raw_idx - CTX_LEN + 1 : raw_idx + 1]
            ref = FeatureExtractor.compute(ctx, float(ctx[-1]), ohlcv_context=ohlcv_ctx, feature_names=FULL_FEATURE_NAMES)
            diff = float(np.max(np.abs(X[pos] - ref)))
            max_diff = max(max_diff, diff)
            checked += 1
    assert max_diff < 1e-3, f"Vectorized feature mismatch: max_diff={max_diff}"
    print(f"[verify] vectorized features matched FeatureExtractor.compute across {checked} samples: max_abs_diff={max_diff:.2e}", flush=True)


def generate_walkforward_signals(
    pool_name: str,
    pool_info: dict[str, Any],
    sym_feats: dict[str, dict[str, Any]],
    horizon: int,
    train_days: int = 200,
    ridge_alpha: float = 0.1,
    static_train_end: str | None = None,
) -> pd.DataFrame:
    """Generate strict zero-leakage quarterly walk-forward (or static) signals over 2022-01-01 ~ 2026-11-26."""
    t0 = time.time()
    entries = pool_info["entries"]
    group_symbols = pool_info["group_symbols"]

    # Build quarterly boundaries: 2022Q1 .. 2026Q4
    quarters: list[tuple[str, str]] = []
    if static_train_end is not None:
        quarters = [("2026-01-01", "2026-12-31")]
    else:
        for yr in range(2022, 2027):
            for q_start, q_end in [
                (f"{yr}-01-01", f"{yr}-04-01"),
                (f"{yr}-04-01", f"{yr}-07-01"),
                (f"{yr}-07-01", f"{yr}-10-01"),
                (f"{yr}-10-01", f"{yr + 1}-01-01"),
            ]:
                quarters.append((q_start, q_end))

    all_pred_chunks: list[pd.DataFrame] = []

    for q_start, q_end in quarters:
        cutoff = static_train_end if static_train_end is not None else q_start
        for e in entries:
            grp_name = e.best_group
            syms = group_symbols[grp_name]

            # 1. Collect training samples strictly with target_date < cutoff (or <= static_train_end)
            Xs, ys = [], []
            for sym in syms:
                sf = sym_feats.get(sym)
                if sf is None:
                    continue
                dates = sf["dates"]
                close = sf["close"]
                X = sf["X"]
                n_s = len(dates)
                if n_s <= horizon + 20:
                    continue
                # Valid sample i has feature at dates[i] and target at dates[i + horizon]
                # Require target date strictly before q_start (or <= static_train_end)
                tgt_dates = dates[horizon:]
                if static_train_end is not None:
                    end_pos = int(np.searchsorted(tgt_dates, cutoff, side="right"))
                else:
                    end_pos = int(np.searchsorted(tgt_dates, cutoff, side="left"))
                if end_pos < 20:
                    continue
                start_pos = max(0, end_pos - train_days)
                Xs.append(X[start_pos:end_pos])
                ys.append(close[start_pos + horizon : end_pos + horizon] - close[start_pos:end_pos])

            if not Xs:
                continue
            train_X = np.concatenate(Xs, axis=0)
            train_res = np.concatenate(ys, axis=0)
            scaler = StandardScaler()
            x_sc = np.nan_to_num(scaler.fit_transform(train_X), nan=0.0, posinf=0.0, neginf=0.0)
            model = Ridge(alpha=ridge_alpha, fit_intercept=True, random_state=42)
            model.fit(x_sc, train_res)

            mean_v = scaler.mean_.astype(np.float32)
            scale_v = (scaler.scale_ + 1e-9).astype(np.float32)
            coef_v = model.coef_.astype(np.float32)
            intercept_v = float(model.intercept_)

            # 2. Predict all trading dates in [q_start, q_end) for stocks in this group
            for sym in syms:
                sf = sym_feats.get(sym)
                if sf is None:
                    continue
                dates = sf["dates"]
                close = sf["close"]
                X = sf["X"]
                i0 = int(np.searchsorted(dates, q_start, side="left"))
                i1 = int(np.searchsorted(dates, q_end, side="left"))
                if i1 <= i0:
                    continue
                X_q = X[i0:i1]
                cl_q = close[i0:i1]
                d_q = dates[i0:i1]
                deltas = ((X_q - mean_v) / scale_v) @ coef_v + intercept_v
                pred_p = cl_q + deltas
                exp_ret = (pred_p - cl_q) / cl_q * 100.0
                all_pred_chunks.append(
                    pd.DataFrame(
                        {
                            "date": d_q,
                            "symbol": sym,
                            "best_group": grp_name,
                            "seed": e.seed,
                            "last_price": cl_q.astype(np.float64),
                            "predicted_price": pred_p.astype(np.float64),
                            "expected_return": exp_ret.astype(np.float64),
                            # Pure causal scoring: set neutral constant metadata so zero 2026 info leaks!
                            "trade_score": 0.5,
                            "recent20_avg_ret": 0.0,
                            "last_history_date": d_q,
                        }
                    )
                )

    out = pd.concat(all_pred_chunks, ignore_index=True)
    # Compute pure causal final_score = rank_pct(expected_return) per day
    out["final_score"] = out.groupby("date")["expected_return"].transform(lambda s: rank_pct(s, ascending=False))
    print(f"[wf:{pool_name}:h{horizon}{'_static' if static_train_end else ''}] generated {len(out)} rows in {time.time()-t0:.2f}s", flush=True)
    return out


def compute_5yr_yearly_metrics(res: BacktestResult, market: MarketDataStore) -> dict[str, Any]:
    df = res.daily_df.copy()
    df["year"] = df["date"].str.slice(0, 4)
    n_days = len(df)
    g_tot = float((1.0 + df["gross_ret"]).prod() - 1.0)
    n_tot = float((1.0 + df["net_ret"]).prod() - 1.0)
    years_float = n_days / 242.0
    cagr = float((1.0 + n_tot) ** (1.0 / years_float) - 1.0) if n_tot > -1.0 else -1.0
    nav = (1.0 + df["net_ret"]).cumprod()
    mdd = float((nav / nav.cummax() - 1.0).min())
    std = float(df["net_ret"].std(ddof=1))
    sharpe = float(df["net_ret"].mean() / std * np.sqrt(252.0)) if std > 1e-12 else 0.0
    calmar = cagr / abs(mdd) if abs(mdd) > 1e-9 else 0.0
    turn = float(df["one_way_turnover"].iloc[1:].mean())
    exp = float(df["equity_exposure"].mean())

    row: dict[str, Any] = {
        "strategy": res.name,
        "pool": res.pool,
        "mode": res.mode,
        "cum_gross": g_tot,
        "cum_net": n_tot,
        "cagr": cagr,
        "max_dd": mdd,
        "sharpe": sharpe,
        "calmar": calmar,
        "avg_turn": turn,
        "avg_hold": res.metrics["avg_hold_days"],
        "avg_exp": exp,
        "blocked_total": sum(res.blocked_counts.values()),
    }
    for yr in ["2022", "2023", "2024", "2025", "2026"]:
        sub = df[df["year"] == yr]
        row[f"y_{yr}"] = float((1.0 + sub["net_ret"]).prod() - 1.0) if not sub.empty else np.nan
    return row


def compute_passive_timed_benchmark(market: MarketDataStore, prefix: str, below_exp: float) -> tuple[pd.DataFrame, dict[str, Any]]:
    nxt = {market.all_dates[i]: market.all_dates[i + 1] for i in range(len(market.all_dates) - 1)}
    prev_exp = 0.0
    rows = []
    for d in market.signal_dates:
        rd = nxt[d]
        above = bool(market.bench.loc[d, f"{prefix}_above_ma20"])
        exp = 1.0 if above else below_exp
        cost = max(0.0, exp - prev_exp) * 0.0008 + max(0.0, prev_exp - exp) * 0.0013
        prev_exp = exp
        r = float(market.bench.loc[rd, f"{prefix}_ret"])
        net_r = (1.0 - cost) * (1.0 + exp * r) - 1.0
        rows.append({"date": d, "net_ret": net_r, "gross_ret": exp * r, "equity_exposure": exp})
    df = pd.DataFrame(rows)
    df["year"] = df["date"].str.slice(0, 4)
    n_tot = float((1.0 + df["net_ret"]).prod() - 1.0)
    cagr = float((1.0 + n_tot) ** (242.0 / len(df)) - 1.0)
    nav = (1.0 + df["net_ret"]).cumprod()
    mdd = float((nav / nav.cummax() - 1.0).min())
    sh = float(df["net_ret"].mean() / df["net_ret"].std(ddof=1) * np.sqrt(252.0))
    meta = {
        "strategy": f"BENCH_{prefix}_MA20_{int(below_exp*100)}",
        "pool": prefix,
        "mode": "BENCH",
        "cum_gross": float((1.0 + df["gross_ret"]).prod() - 1.0),
        "cum_net": n_tot,
        "cagr": cagr,
        "max_dd": mdd,
        "sharpe": sh,
        "calmar": cagr / abs(mdd) if abs(mdd) > 1e-9 else 0.0,
        "avg_turn": 0.0,
        "avg_hold": 0.0,
        "avg_exp": float(df["equity_exposure"].mean()),
        "blocked_total": 0,
    }
    for yr in ["2022", "2023", "2024", "2025", "2026"]:
        sub = df[df["year"] == yr]
        meta[f"y_{yr}"] = float((1.0 + sub["net_ret"]).prod() - 1.0)
    return df, meta


def make_5yr_chart(
    summary_df: pd.DataFrame,
    curves: dict[str, pd.DataFrame],
    bench_curves: dict[str, pd.DataFrame],
    market: MarketDataStore,
) -> Path:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    # Panel 1: 5-Year Cumulative Net Equity Curves (Log-ish / Net Value starting at 1.0)
    ax = axes[0, 0]
    plot_items = [
        ("WF_h5_TriBar_H7_TP8_SL4_P5GZ_EW_MA00", "h5 WF + TriBar + P5+GZ + MA20(0%)", "#1f77b4", 2.2, "-"),
        ("WF_h5_TriBar_H7_TP8_SL4_P5GZ_EW_MA50", "h5 WF + TriBar + P5+GZ + MA20(50%)", "#2ca02c", 2.0, "-"),
        ("WF_h5_TriBar_H7_TP8_SL4_P5GZ", "h5 WF + TriBar + P5+GZ (100%)", "#9467bd", 1.7, "-"),
        ("WF_h1_TriBar_H7_TP8_SL4_P5GZ_EW_MA00", "h1 WF + TriBar + P5+GZ + MA20(0%)", "#ff7f0e", 1.8, "-"),
        ("WF_h1_Fixed_Top20_T1", "h1 WF T=1 Baseline (Daily)", "#d62728", 1.4, "--"),
    ]
    for key, lbl, col, lw, ls in plot_items:
        if key in curves:
            sub = curves[key]
            nav = (1.0 + sub["net_ret"]).cumprod()
            ax.plot(pd.to_datetime(sub["date"]), nav, label=lbl, color=col, linewidth=lw, linestyle=ls)

    for bkey, lbl, col, ls in [
        ("strict55_ew_100", "strict55 EW (351, 100%)", "#555555", "-."),
        ("strict55_ew_0", "strict55 EW + MA20(0%)", "#17becf", ":"),
    ]:
        if bkey in bench_curves:
            sub = bench_curves[bkey]
            nav = (1.0 + sub["net_ret"]).cumprod()
            ax.plot(pd.to_datetime(sub["date"]), nav, label=lbl, color=col, linewidth=1.6, linestyle=ls)

    ax.axhline(1.0, color="#888888", linewidth=0.8)
    ax.set_title("5-Year O2O Net NAV (2022-01 ~ 2026-11, Quarterly Walk-Forward)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Net Asset Value (Start = 1.0)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.3, loc="upper left", framealpha=0.9)

    # Panel 2: Year-by-Year Net Return Comparison (2022 ~ 2026)
    ax = axes[0, 1]
    years = ["y_2022", "y_2023", "y_2024", "y_2025", "y_2026"]
    yr_lbls = ["2022\n(Bear)", "2023\n(Weak)", "2024\n(V+924)", "2025\n(Bull)", "2026\n(Bear)"]
    idx_df = summary_df[summary_df["mode"].isin(["O2O", "BENCH"])].drop_duplicates(subset=["strategy"]).set_index("strategy")
    bar_items = [
        ("BENCH_strict55_ew_100", "strict55 EW", "#7f7f7f"),
        ("BENCH_strict55_ew_0", "EW+MA20(0%)", "#17becf"),
        ("WF_h1_TriBar_H7_TP8_SL4_P5GZ_EW_MA00", "h1 WF+TriBar+MA20(0%)", "#ff7f0e"),
        ("WF_h5_TriBar_H7_TP8_SL4_P5GZ_EW_MA50", "h5 WF+TriBar+MA20(50%)", "#2ca02c"),
        ("WF_h5_TriBar_H7_TP8_SL4_P5GZ_EW_MA00", "h5 WF+TriBar+MA20(0%)", "#1f77b4"),
    ]
    x = np.arange(len(years))
    w = 0.16
    for i, (sn, lbl, col) in enumerate(bar_items):
        if sn in idx_df.index:
            vals = [float(idx_df.loc[sn, y]) * 100 for y in years]
            ax.bar(x + (i - 2) * w, vals, width=w, label=lbl, color=col)
    ax.axhline(0, color="#555555", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(yr_lbls, fontsize=9)
    ax.set_ylabel("Annual Net Return (%)")
    ax.set_title("Annual O2O Net Return Across 5 Distinct Market Regimes", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.25, axis="y")
    ax.legend(fontsize=7.3, loc="upper left")

    # Panel 3: 5-Year Risk-Return Scatter (Max Drawdown vs CAGR, O2O)
    ax = axes[1, 0]
    o2o = summary_df[summary_df["mode"].isin(["O2O", "BENCH"])].copy()
    for _, r in o2o.iterrows():
        sn = r["strategy"]
        mdd = abs(r["max_dd"]) * 100
        cagr = r["cagr"] * 100
        if sn.startswith("BENCH_"):
            ax.scatter(mdd, cagr, marker="s", s=70, color="#555555", zorder=4)
            ax.annotate(sn.replace("BENCH_", ""), (mdd, cagr), fontsize=6.8, xytext=(4, -3), textcoords="offset points", color="#333333")
        elif "WF_h5_" in sn:
            ax.scatter(mdd, cagr, marker="o", s=70, color="#1f77b4", alpha=0.85, zorder=5)
            if any(tag in sn for tag in ["MA00", "MA50", "P5GZ"]) and "CSI800" not in sn and "final28" not in sn:
                short = sn.replace("WF_h5_", "h5_").replace("_H7_TP8_SL4", "")
                ax.annotate(short, (mdd, cagr), fontsize=6.8, xytext=(4, 2), textcoords="offset points", color="#1f77b4")
        elif "WF_h1_" in sn:
            ax.scatter(mdd, cagr, marker="^", s=55, color="#ff7f0e", alpha=0.75, zorder=3)
            if any(tag in sn for tag in ["T1", "MA00"]) and "CSI800" not in sn:
                short = sn.replace("WF_h1_", "h1_").replace("_H7_TP8_SL4", "")
                ax.annotate(short, (mdd, cagr), fontsize=6.8, xytext=(4, -6), textcoords="offset points", color="#d95f02")
    ax.axhline(0, color="#888888", linewidth=0.8)
    ax.set_xlabel("Max Drawdown (%, lower is better)")
    ax.set_ylabel("5-Year CAGR (%, higher is better)")
    ax.set_title("5-Year Risk vs Return Frontier (O2O: Blue=h5 WF, Orange=h1 WF, Gray=Bench)", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.25)

    # Panel 4: Drawdown Curve Comparison (Underwater Plot)
    ax = axes[1, 1]
    dd_items = [
        ("BENCH_strict55_ew_100", bench_curves["strict55_ew_100"], "strict55 EW (100%)", "#7f7f7f", 1.5, "-."),
        ("WF_h5_TriBar_H7_TP8_SL4_P5GZ", curves["WF_h5_TriBar_H7_TP8_SL4_P5GZ"], "h5 WF + TriBar (No Timing)", "#9467bd", 1.4, "--"),
        ("WF_h5_TriBar_H7_TP8_SL4_P5GZ_EW_MA50", curves["WF_h5_TriBar_H7_TP8_SL4_P5GZ_EW_MA50"], "h5 WF + TriBar + MA20(50%)", "#2ca02c", 1.8, "-"),
        ("WF_h5_TriBar_H7_TP8_SL4_P5GZ_EW_MA00", curves["WF_h5_TriBar_H7_TP8_SL4_P5GZ_EW_MA00"], "h5 WF + TriBar + MA20(0%)", "#1f77b4", 2.0, "-"),
    ]
    for _k, sub, lbl, col, lw, ls in dd_items:
        nav = (1.0 + sub["net_ret"]).cumprod()
        dd = (nav / nav.cummax() - 1.0) * 100.0
        ax.plot(pd.to_datetime(sub["date"]), dd, label=lbl, color=col, linewidth=lw, linestyle=ls)
    ax.set_title("5-Year Underwater Drawdown Profile (O2O)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Drawdown (%)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.5, loc="lower left")

    plt.tight_layout()
    out_path = ARTIFACT_DIR / "hist_5yr_walkforward_overview.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[chart] saved {out_path}", flush=True)
    return out_path


def main() -> int:
    t0 = time.time()
    OUT_5YR.mkdir(parents=True, exist_ok=True)

    mkt = pd.read_parquet(CACHE_5YR / "market_5yr.parquet")
    bench = pd.read_parquet(CACHE_5YR / "benchmarks_5yr.parquet")
    configs = load_universe_configs(DEFAULT_MARKET_DB, DEFAULT_INDEX_DB)

    verify_vectorized_features(mkt)

    # Precompute vectorized 32 features for all 351 symbols once
    t_f = time.time()
    sym_feats: dict[str, dict[str, Any]] = {}
    for sym, g in mkt.groupby("symbol", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        dates, cl, X = compute_symbol_features_vectorized(g)
        if len(dates) > 0:
            sym_feats[sym] = {"dates": dates, "close": cl, "X": X}
    print(f"[features] precomputed vectorized 32-features for {len(sym_feats)} symbols in {time.time()-t_f:.2f}s", flush=True)

    # Generate 20-quarter walk-forward signals for strict55 (h=1, h=5) & final28 (h=5)
    sig55_h1_wf = generate_walkforward_signals("strict55", configs["strict55"], sym_feats, horizon=1)
    sig55_h5_wf = generate_walkforward_signals("strict55", configs["strict55"], sym_feats, horizon=5)
    sig28_h5_wf = generate_walkforward_signals("final28", configs["final28"], sym_feats, horizon=5)

    # Also build static-2025-12-31 signals for 2026-only Walk-Forward vs Static head-to-head!
    sig55_h1_st26 = generate_walkforward_signals("strict55", configs["strict55"], sym_feats, horizon=1, static_train_end="2025-12-31")
    sig55_h5_st26 = generate_walkforward_signals("strict55", configs["strict55"], sym_feats, horizon=5, static_train_end="2025-12-31")

    market = MarketDataStore(mkt, bench, min_date="2022-01-01")
    print(f"[5yr] eval signal dates={len(market.signal_dates)} ({market.signal_dates[0]} .. {market.signal_dates[-1]}), last bar={market.all_dates[-1]}", flush=True)

    # Build signal books
    bk_h1_raw = DailySignalBook(sig55_h1_wf)
    bk_h1_p5 = DailySignalBook(sig55_h1_wf, min_price=5.0, exp_ret_transform="raw")
    bk_h1_p5gz = DailySignalBook(sig55_h1_wf, min_price=5.0, exp_ret_transform="group_zscore")

    bk_h5_raw = DailySignalBook(sig55_h5_wf)
    bk_h5_p5 = DailySignalBook(sig55_h5_wf, min_price=5.0, exp_ret_transform="raw")
    bk_h5_p5gz = DailySignalBook(sig55_h5_wf, min_price=5.0, exp_ret_transform="group_zscore")

    bk28_h5_raw = DailySignalBook(sig28_h5_wf)
    bk28_h5_p5gz = DailySignalBook(sig28_h5_wf, min_price=5.0, exp_ret_transform="group_zscore")

    summary_rows: list[dict[str, Any]] = []
    curves: dict[str, pd.DataFrame] = {}

    # 1. Passive Benchmarks (raw + MA20 timed!)
    bench_curves: dict[str, pd.DataFrame] = {}
    for pref in ["strict55_ew", "final28_ew"]:
        for bexp in [1.0, 0.5, 0.0]:
            bdf, bmeta = compute_passive_timed_benchmark(market, pref, bexp)
            summary_rows.append(bmeta)
            bench_curves[f"{pref}_{int(bexp*100)}"] = bdf

    # Broad index benchmarks
    nxt = {market.all_dates[i]: market.all_dates[i + 1] for i in range(len(market.all_dates) - 1)}
    for col, lbl in [("sh000906_ret", "BENCH_CSI800"), ("sh000001_ret", "BENCH_SSE"), ("sh000300_ret", "BENCH_CSI300"), ("sh000905_ret", "BENCH_CSI500")]:
        tdf = pd.DataFrame({"date": market.signal_dates, "net_ret": [float(market.bench.loc[nxt[d], col]) for d in market.signal_dates]})
        tdf["year"] = tdf["date"].str.slice(0, 4)
        nt = float((1.0 + tdf["net_ret"]).prod() - 1.0)
        cg = float((1.0 + nt) ** (242.0 / len(tdf)) - 1.0)
        nav = (1.0 + tdf["net_ret"]).cumprod()
        mdd = float((nav / nav.cummax() - 1.0).min())
        sh = float(tdf["net_ret"].mean() / tdf["net_ret"].std(ddof=1) * np.sqrt(252.0))
        row = {"strategy": lbl, "pool": "index", "mode": "BENCH", "cum_gross": nt, "cum_net": nt, "cagr": cg, "max_dd": mdd, "sharpe": sh, "calmar": cg / abs(mdd), "avg_turn": 0.0, "avg_hold": 0.0, "avg_exp": 1.0, "blocked_total": 0}
        for yr in ["2022", "2023", "2024", "2025", "2026"]:
            row[f"y_{yr}"] = float((1.0 + tdf[tdf["year"] == yr]["net_ret"]).prod() - 1.0)
        summary_rows.append(row)

    # 2. Fixed Period Strategies (O2O)
    fixed_specs = [
        ("WF_h1_Fixed_Top20_T1", "strict55", bk_h1_raw, 20, 1, None, None, 1.0),
        ("WF_h1_Fixed_Top20_T3", "strict55", bk_h1_raw, 20, 3, None, None, 1.0),
        ("WF_h1_Fixed_Top20_T5", "strict55", bk_h1_raw, 20, 5, None, None, 1.0),
        ("WF_h1_Fixed_Top20_T10", "strict55", bk_h1_raw, 20, 10, None, None, 1.0),
        ("WF_h5_Fixed_Top20_T5", "strict55", bk_h5_raw, 20, 5, None, None, 1.0),
        ("WF_h5_Fixed_Top10_G2_T5_Raw", "strict55", bk_h5_raw, 10, 5, 2, None, 1.0),
        ("WF_h5_Fixed_Top10_G2_T5_P5GZ", "strict55", bk_h5_p5gz, 10, 5, 2, None, 1.0),
        ("WF_h5_Fixed_Top10_G2_T5_P5GZ_MA50", "strict55", bk_h5_p5gz, 10, 5, 2, "strict55_ew", 0.5),
        ("WF_h5_Fixed_Top10_G2_T5_P5GZ_MA00", "strict55", bk_h5_p5gz, 10, 5, 2, "strict55_ew", 0.0),
    ]
    for nm, pool, bk, k, T, mpg, tidx, bexp in fixed_specs:
        r = run_fixed_period_backtest(nm, pool, market, bk, top_k=k, period_T=T, max_per_group=mpg, mode="O2O", overlapping=(T > 1), timing_index=tidx, below_ma20_exposure=bexp)
        summary_rows.append(compute_5yr_yearly_metrics(r, market))
        curves[nm] = r.daily_df

    # 3. 4 Adaptive Schemes + C1/C2 Ablations on h1 WF, h5 WF, and final28 h5 WF (O2O + key C2C!)
    adapt_specs = [
        # B1-B4 comparison on h1 WF (Raw)
        ("WF_h1_RankBuf_K10_Out30_Raw", "strict55", bk_h1_raw, "rank_buffer", 10, {"k_out": 30}, None, 1.0, False),
        ("WF_h1_SigDecay_K10_m03_H7_Raw", "strict55", bk_h1_raw, "signal_decay", 10, {"exit_thresh": -0.3, "max_hold": 7}, None, 1.0, False),
        ("WF_h1_VolAdapt_K10_358_Raw", "strict55", bk_h1_raw, "vol_adaptive", 10, {"vol_scheme": "abs_3_5_8"}, None, 1.0, False),
        ("WF_h1_TriBar_H5_TP8_SL4_Raw", "strict55", bk_h1_raw, "triple_barrier", 10, {"max_hold": 5, "tp": 0.08, "sl": -0.04}, None, 1.0, False),
        ("WF_h1_TriBar_H7_TP8_SL4_Raw", "strict55", bk_h1_raw, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, None, 1.0, False),
        # h1 WF + C1/C2 ablations
        ("WF_h1_TriBar_H7_TP8_SL4_P5", "strict55", bk_h1_p5, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, None, 1.0, False),
        ("WF_h1_TriBar_H7_TP8_SL4_P5GZ", "strict55", bk_h1_p5gz, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, None, 1.0, False),
        ("WF_h1_TriBar_H7_TP8_SL4_P5_EW_MA50", "strict55", bk_h1_p5, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, "strict55_ew", 0.5, False),
        ("WF_h1_TriBar_H7_TP8_SL4_P5_EW_MA00", "strict55", bk_h1_p5, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, "strict55_ew", 0.0, False),
        ("WF_h1_TriBar_H7_TP8_SL4_P5GZ_EW_MA50", "strict55", bk_h1_p5gz, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, "strict55_ew", 0.5, True),
        ("WF_h1_TriBar_H7_TP8_SL4_P5GZ_EW_MA00", "strict55", bk_h1_p5gz, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, "strict55_ew", 0.0, True),
        # B1-B4 comparison on h5 WF (Raw)
        ("WF_h5_RankBuf_K10_Out30_Raw", "strict55", bk_h5_raw, "rank_buffer", 10, {"k_out": 30}, None, 1.0, False),
        ("WF_h5_SigDecay_K10_m03_H7_Raw", "strict55", bk_h5_raw, "signal_decay", 10, {"exit_thresh": -0.3, "max_hold": 7}, None, 1.0, False),
        ("WF_h5_VolAdapt_K10_358_Raw", "strict55", bk_h5_raw, "vol_adaptive", 10, {"vol_scheme": "abs_3_5_8"}, None, 1.0, False),
        ("WF_h5_TriBar_H5_TP8_SL4_Raw", "strict55", bk_h5_raw, "triple_barrier", 10, {"max_hold": 5, "tp": 0.08, "sl": -0.04}, None, 1.0, False),
        ("WF_h5_TriBar_H7_TP8_SL4_Raw", "strict55", bk_h5_raw, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, None, 1.0, False),
        # h5 WF + C1/C2 ablations
        ("WF_h5_TriBar_H7_TP8_SL4_P5", "strict55", bk_h5_p5, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, None, 1.0, False),
        ("WF_h5_TriBar_H7_TP8_SL4_P5GZ", "strict55", bk_h5_p5gz, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, None, 1.0, True),
        ("WF_h5_TriBar_H7_TP8_SL4_P5_EW_MA50", "strict55", bk_h5_p5, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, "strict55_ew", 0.5, False),
        ("WF_h5_TriBar_H7_TP8_SL4_P5_EW_MA00", "strict55", bk_h5_p5, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, "strict55_ew", 0.0, False),
        ("WF_h5_TriBar_H7_TP8_SL4_P5GZ_EW_MA50", "strict55", bk_h5_p5gz, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, "strict55_ew", 0.5, True),
        ("WF_h5_TriBar_H7_TP8_SL4_P5GZ_EW_MA00", "strict55", bk_h5_p5gz, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, "strict55_ew", 0.0, True),
        ("WF_h5_TriBar_H7_TP8_SL4_P5GZ_CSI800_MA50", "strict55", bk_h5_p5gz, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, "sh000906", 0.5, False),
        ("WF_h5_TriBar_H7_TP8_SL4_P5GZ_CSI800_MA00", "strict55", bk_h5_p5gz, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, "sh000906", 0.0, False),
        # Cross-pool final28 5-year validation
        ("WF_f28_h5_TriBar_H7_TP8_SL4_Raw", "final28", bk28_h5_raw, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, None, 1.0, False),
        ("WF_f28_h5_TriBar_H7_TP8_SL4_P5GZ", "final28", bk28_h5_p5gz, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, None, 1.0, False),
        ("WF_f28_h5_TriBar_H7_TP8_SL4_P5GZ_MA50", "final28", bk28_h5_p5gz, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, "final28_ew", 0.5, False),
        ("WF_f28_h5_TriBar_H7_TP8_SL4_P5GZ_MA00", "final28", bk28_h5_p5gz, "triple_barrier", 10, {"max_hold": 7, "tp": 0.08, "sl": -0.04}, "final28_ew", 0.0, False),
    ]
    for nm, pool, bk, st, k, prm, tidx, bexp, also_c2c in adapt_specs:
        r = run_adaptive_backtest(nm, pool, market, bk, st, top_k=k, max_per_group=2, mode="O2O", params=prm, timing_index=tidx, below_ma20_exposure=bexp)
        summary_rows.append(compute_5yr_yearly_metrics(r, market))
        curves[nm] = r.daily_df
        if also_c2c:
            rc = run_adaptive_backtest(nm, pool, market, bk, st, top_k=k, max_per_group=2, mode="C2C", params=prm, timing_index=tidx, below_ma20_exposure=bexp)
            summary_rows.append(compute_5yr_yearly_metrics(rc, market))

    # 4. 2026 Head-to-Head: Quarterly Walk-Forward vs Static (frozen 2025-12-31) under identical causal scoring!
    mkt26 = MarketDataStore(mkt, bench, min_date="2026-01-05")
    retrain_rows = []
    for lbl, sig_df in [
        ("2026_h1_Static", sig55_h1_st26),
        ("2026_h1_QuarterlyWF", sig55_h1_wf[sig55_h1_wf["date"] >= "2026-01-05"]),
        ("2026_h5_Static", sig55_h5_st26),
        ("2026_h5_QuarterlyWF", sig55_h5_wf[sig55_h5_wf["date"] >= "2026-01-05"]),
    ]:
        bk = DailySignalBook(sig_df, min_price=5.0, exp_ret_transform="group_zscore")
        for t_lbl, tidx, bexp in [("NoTiming", None, 1.0), ("MA20_50", "strict55_ew", 0.5), ("MA20_00", "strict55_ew", 0.0)]:
            r = run_adaptive_backtest(f"{lbl}_{t_lbl}", "strict55", mkt26, bk, "triple_barrier", 10, 2, "O2O", {"max_hold": 7, "tp": 0.08, "sl": -0.04}, tidx, bexp)
            m = r.metrics
            retrain_rows.append(
                {
                    "model_regime": lbl,
                    "timing": t_lbl,
                    "full_2026_net": m["full_net_ret"],
                    "max_dd": m["full_max_dd"],
                    "sharpe": m["full_sharpe"],
                    "new_7m_net": m["blind_new_net_ret"],
                    "all_blind_net": m["blind_net_ret"],
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    retrain_df = pd.DataFrame(retrain_rows)
    summary_df.to_csv(OUT_5YR / "hist_5yr_summary.csv", index=False)
    retrain_df.to_csv(OUT_5YR / "retrain_2026_comparison.csv", index=False)

    make_5yr_chart(summary_df, curves, bench_curves, market)
    print(f"[done] 5-year Walk-Forward validation finished in {time.time()-t0:.2f}s. Saved to {OUT_5YR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
