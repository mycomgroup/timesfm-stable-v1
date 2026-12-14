#!/usr/bin/env python3
"""Cache 2026 daily prediction signals, market OHLCV data, and benchmarks for holding-period research.

Strictly prevents lookahead:
- Signal on date `t` uses only market data with `date <= t`.
- Horizon=1 signals match `timesfm-stable-v1` production inference (`prediction.py` + `modeling.py` + `scoring.py`) bit-for-bit.
- Zero-leakage Horizon=5 adapters on strict55 are trained strictly on `date <= 2025-12-31`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import os
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "app"))
sys.path.insert(0, str(PROJECT_ROOT / "artifacts" / "vendor" / "timesfm-master" / "src"))

from timesfm_stable_v1.config import build_runtime_config
from timesfm_stable_v1.features import FeatureExtractor, get_feature_names
from timesfm_stable_v1.finetuning import LinearAdapter, load_adapter, train_linear_adapter
from timesfm_stable_v1.prediction import default_start, load_stage2_entries, normalize_seed
from timesfm_stable_v1.providers import normalize_symbol
from timesfm_stable_v1.scoring import score_predictions
from timesfm_stable_v1.universe import get_stock_universe

DEFAULT_MARKET_DB = os.environ.get("TIMESFM_MARKET_DB", str(PROJECT_ROOT / "data" / "market.duckdb"))
DEFAULT_INDEX_DB = os.environ.get("TIMESFM_INDEX_DB", str(PROJECT_ROOT / "data" / "index_market.duckdb"))
CACHE_DIR = PROJECT_ROOT / "runs" / "holding_research_cache"


class _DummyArgs:
    def __init__(self, market_db: str, index_db: str) -> None:
        self.provider = "duckdb"
        self.market_duckdb = market_db
        self.index_duckdb = index_db
        self.start = None
        self.end = None
        self.horizon = None
        self.top_k = None
        self.context_length = None
        self.akshare_adjust = "qfq"
        self.model_dir = None


def load_universe_configs(market_db: str, index_db: str) -> dict[str, dict[str, Any]]:
    configs = {}
    for name, rel_yaml in [
        ("strict55", "configs/strict55_candidate.yaml"),
        ("final28", "configs/production.yaml"),
    ]:
        cfg = build_runtime_config(_DummyArgs(market_db, index_db), PROJECT_ROOT, PROJECT_ROOT / rel_yaml)
        entries = load_stage2_entries(cfg)
        group_symbols: dict[str, list[str]] = {}
        all_syms: set[str] = set()
        adapters: dict[str, LinearAdapter] = {}
        for e in entries:
            syms = get_stock_universe(e.best_group, index_db, str(cfg.group_definitions_dir))
            group_symbols[e.best_group] = syms
            all_syms.update(syms)
            adapters[e.best_group] = LinearAdapter(load_adapter(str(e.adapter_path)))
        configs[name] = {
            "cfg": cfg,
            "entries": entries,
            "group_symbols": group_symbols,
            "unique_symbols": sorted(all_syms),
            "adapters": adapters,
        }
        print(f"[universe] {name}: {len(entries)} groups, {len(all_syms)} unique symbols")
    return configs


def load_market_data(market_db: str, pure_symbols: list[str], start_date: str = "2024-06-01") -> pd.DataFrame:
    db_symbols = [normalize_symbol(s, "db") for s in pure_symbols]
    con = duckdb.connect(market_db, read_only=True)
    try:
        placeholders = ",".join(["?"] * len(db_symbols))
        df = con.execute(
            f"""
            SELECT symbol AS db_symbol, name, date, open, high, low, close, volume
            FROM daily_data
            WHERE adjust = 'qfq'
              AND symbol IN ({placeholders})
              AND date >= ?
              AND date <= '2026-04-21'
              AND open > 0 AND high > 0 AND low > 0 AND close > 0 AND volume > 0
            ORDER BY symbol, date
            """,
            db_symbols + [start_date],
        ).fetchdf()
    finally:
        con.close()

    df["symbol"] = df["db_symbol"].map(normalize_seed)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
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

    # A-share real-market limit-up / limit-down flags
    tol = 0.003
    is_flat = np.abs(df["high"] - df["low"]) < 1e-6
    df["one_line_up"] = is_flat & (df["close_ret"] >= df["limit_pct"] - tol)
    df["one_line_down"] = is_flat & (df["close_ret"] <= -(df["limit_pct"] - tol))
    df["open_lim_up"] = df["open_ret"] >= df["limit_pct"] - tol
    df["open_lim_down"] = df["open_ret"] <= -(df["limit_pct"] - tol)
    df["close_lim_up"] = df["close_ret"] >= df["limit_pct"] - tol
    df["close_lim_down"] = df["close_ret"] <= -(df["limit_pct"] - tol)
    df["is_suspended"] = (df["volume"] <= 0) | df["open"].isna() | df["close"].isna() | (df["open"] <= 0) | (df["close"] <= 0)
    return df


def build_benchmarks(
    market_df: pd.DataFrame,
    index_db: str,
    strict55_syms: list[str],
    final28_syms: list[str],
) -> pd.DataFrame:
    # Build equal-weight indices strictly from daily close-to-close returns
    all_dates = sorted(market_df[market_df["date"] >= "2025-01-01"]["date"].unique())

    def _ew_index(syms: list[str], prefix: str) -> pd.DataFrame:
        sub = market_df[(market_df["symbol"].isin(syms)) & (market_df["date"] >= "2025-01-01")].copy()
        sub = sub[sub["prev_close"].notna() & (sub["prev_close"] > 0) & (~sub["is_suspended"])]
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

    # Load index_daily_data benchmarks
    idx_map = {
        "sh000001": "sh000001",
        "sh000300": "sh000300",
        "sh000905": "sh000905",
        "sh000906": "sh000906",
        "sh000852": "sh000852",
    }
    con = duckdb.connect(index_db, read_only=True)
    try:
        placeholders = ",".join(["?"] * len(idx_map))
        idf = con.execute(
            f"""
            SELECT symbol, date, open, close
            FROM index_daily_data
            WHERE symbol IN ({placeholders})
              AND date >= '2025-01-01'
            ORDER BY symbol, date
            """,
            list(idx_map.keys()),
        ).fetchdf()
    finally:
        con.close()

    idf["date"] = pd.to_datetime(idf["date"]).dt.strftime("%Y-%m-%d")
    idf = idf.drop_duplicates(subset=["symbol", "date"], keep="last").sort_values(["symbol", "date"])

    for sym, col in idx_map.items():
        s = idf[idf["symbol"] == sym].set_index("date")["close"].sort_index()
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
        bench = bench.merge(tmp, on="date", how="left")

    # Also compute 0.5*sh000300 + 0.5*sh000905 synthetic CSI800 check
    proxy_ret = 0.5 * bench["sh000300_ret"] + 0.5 * bench["sh000905_ret"]
    bench["csi800_proxy_ret"] = proxy_ret
    return bench.sort_values("date").reset_index(drop=True)


def build_symbol_history_index(market_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Pre-index numpy arrays per symbol for ultra-fast, exact rolling window extraction."""
    hist: dict[str, dict[str, Any]] = {}
    for sym, grp in market_df.groupby("symbol", sort=False):
        grp = grp.sort_values("date")
        hist[sym] = {
            "dates": grp["date"].to_numpy(),
            "close": grp["close"].to_numpy(dtype=np.float32),
            "ohlcv": grp[["open", "high", "low", "close", "volume"]].to_numpy(dtype=np.float32),
        }
    return hist


def compute_h1_signals_for_pool(
    pool_name: str,
    pool_info: dict[str, Any],
    sym_hist: dict[str, dict[str, Any]],
    signal_dates: list[str],
) -> pd.DataFrame:
    """Compute exact timesfm-stable-v1 horizon=1 signals across all trading dates."""
    t0 = time.time()
    entries = pool_info["entries"]
    group_symbols = pool_info["group_symbols"]
    adapters = pool_info["adapters"]

    # Pre-compute full feature vectors per (symbol, date) once since all 55 adapters share `full` (32 features)
    # and context_len=30, base_val=last_observed!
    # Verify shared context_len and feature_names first.
    all_ctx = {e.adapter_context_len for e in entries}
    assert len(all_ctx) == 1, f"Unexpected context_lens: {all_ctx}"
    ctx_len = next(iter(all_ctx))

    # Cache features keyed by (symbol, date) -> (last_price, last_history_date, feat_dict_vec)
    full_names = get_feature_names("full")
    unique_syms = pool_info["unique_symbols"]
    feat_cache: dict[tuple[str, str], tuple[float, str, np.ndarray]] = {}

    for sym in unique_syms:
        h = sym_hist.get(sym)
        if h is None:
            continue
        dates_arr = h["dates"]
        close_arr = h["close"]
        ohlcv_arr = h["ohlcv"]
        for d in signal_dates:
            # Strict cutoff: date <= d (and >= default_start(d, ctx_len))
            start_d = default_start(d, ctx_len)
            end_idx = int(np.searchsorted(dates_arr, d, side="right"))
            start_idx = int(np.searchsorted(dates_arr, start_d, side="left"))
            if end_idx - start_idx < ctx_len:
                continue
            ctx = close_arr[end_idx - ctx_len : end_idx]
            ohlcv_ctx = ohlcv_arr[end_idx - ctx_len : end_idx]
            if np.isnan(ctx).any():
                # Match prediction.py: dropna on value
                valid_mask = ~np.isnan(close_arr[start_idx:end_idx])
                valid_close = close_arr[start_idx:end_idx][valid_mask]
                if len(valid_close) < ctx_len:
                    continue
                ctx = valid_close[-ctx_len:]
                ohlcv_ctx = ohlcv_arr[start_idx:end_idx][valid_mask][-ctx_len:]
            last_p = float(ctx[-1])
            last_hist_d = str(dates_arr[end_idx - 1])
            feats = FeatureExtractor.compute(ctx, last_p, ohlcv_context=ohlcv_ctx, feature_names=full_names)
            feat_cache[(sym, d)] = (last_p, last_hist_d, feats)

    # Map feature indices for each adapter (in case order differs)
    adapter_feat_idx: dict[str, np.ndarray] = {}
    for e in entries:
        ad = adapters.get(e.best_group)
        if ad is None:
            continue
        adapter_feat_idx[e.best_group] = np.array([full_names.index(fn) for fn in ad.weights.feature_names], dtype=int)

    day_frames: list[pd.DataFrame] = []
    for d in signal_dates:
        rows: list[dict[str, Any]] = []
        for e in entries:
            ad = adapters.get(e.best_group)
            if ad is None:
                continue
            f_idx = adapter_feat_idx[e.best_group]
            syms = group_symbols[e.best_group]
            valid_syms = []
            feat_list = []
            meta_list = []
            for sym in syms:
                item = feat_cache.get((sym, d))
                if item is None:
                    continue
                last_p, last_hist_d, full_feats = item
                valid_syms.append(sym)
                feat_list.append(full_feats[f_idx])
                meta_list.append((last_p, last_hist_d))
            if not feat_list:
                continue
            X = np.stack(feat_list, axis=0)
            deltas = ad.apply(X)
            for sym, (last_p, last_hist_d), delta in zip(valid_syms, meta_list, deltas):
                if last_p <= 0:
                    continue
                pred_p = float(last_p + ad.residual_to_price_delta(float(delta), last_p))
                exp_ret = (pred_p - last_p) / last_p * 100.0
                rows.append(
                    {
                        "date": d,
                        "symbol": sym,
                        "best_group": e.best_group,
                        "seed": e.seed,
                        "last_price": last_p,
                        "predicted_price": pred_p,
                        "expected_return": exp_ret,
                        "trade_score": e.trade_score,
                        "recent20_avg_ret": e.recent20_avg_ret,
                        "recent60_avg_ret": e.recent60_avg_ret,
                        "cum_ret": e.cum_ret,
                        "hitrate": e.hitrate,
                        "last_history_date": last_hist_d,
                    }
                )
        if not rows:
            continue
        day_df = pd.DataFrame(rows)
        day_df = score_predictions(day_df)
        day_df = day_df.sort_values(
            by=["final_score", "expected_return", "recent20_avg_ret"],
            ascending=[False, False, False],
        ).reset_index(drop=True)
        day_frames.append(day_df)

    out = pd.concat(day_frames, ignore_index=True) if day_frames else pd.DataFrame()
    print(f"[h1:{pool_name}] cached {len(out)} rows across {len(signal_dates)} days in {time.time()-t0:.2f}s")
    return out


def compute_strict55_h5_adapter_signals(
    pool_info: dict[str, Any],
    sym_hist: dict[str, dict[str, Any]],
    signal_dates: list[str],
    train_end: str = "2025-12-31",
    train_days: int = 200,
    context_len: int = 30,
    horizon: int = 5,
) -> pd.DataFrame:
    """Train strict zero-leakage horizon=5 Ridge adapters (date <= 2025-12-31) on strict55 and predict 2026."""
    t0 = time.time()
    entries = pool_info["entries"]
    group_symbols = pool_info["group_symbols"]
    full_names = get_feature_names("full")

    # Pre-compute training samples (date <= train_end) per unique symbol
    train_samples_by_sym: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for sym in pool_info["unique_symbols"]:
        h = sym_hist.get(sym)
        if h is None:
            continue
        dates_arr = h["dates"]
        end_idx = int(np.searchsorted(dates_arr, train_end, side="right"))
        if end_idx < context_len + horizon + 20:
            continue
        start_idx = max(0, end_idx - (train_days + context_len + horizon))
        prices = h["close"][start_idx:end_idx]
        ohlcv = h["ohlcv"][start_idx:end_idx]
        n_samples = len(prices) - context_len - horizon + 1
        if n_samples <= 0:
            continue
        X_list, y_list, b_list = [], [], []
        for i in range(n_samples):
            ctx = prices[i : i + context_len]
            if np.isnan(ctx).any():
                continue
            target = float(prices[i + context_len + horizon - 1])
            if np.isnan(target):
                continue
            base = float(ctx[-1])
            feats = FeatureExtractor.compute(ctx, base, ohlcv_context=ohlcv[i : i + context_len], feature_names=full_names)
            X_list.append(feats)
            y_list.append(target)
            b_list.append(base)
        if X_list:
            train_samples_by_sym[sym] = (
                np.stack(X_list, axis=0),
                np.array(y_list, dtype=np.float32),
                np.array(b_list, dtype=np.float32),
            )

    # Train one Ridge horizon=5 adapter per strict55 group (strictly <= 2025-12-31)
    h5_adapters: dict[str, LinearAdapter] = {}
    for e in entries:
        syms = group_symbols[e.best_group]
        Xs, ys, bs = [], [], []
        for sym in syms:
            if sym in train_samples_by_sym:
                x_s, y_s, b_s = train_samples_by_sym[sym]
                Xs.append(x_s)
                ys.append(y_s)
                bs.append(b_s)
        if not Xs:
            print(f"[h5_adapter] skip empty group: {e.best_group}", flush=True)
            continue
        train_X = np.concatenate(Xs, axis=0)
        train_y = np.concatenate(ys, axis=0)
        train_b = np.concatenate(bs, axis=0)
        weights = train_linear_adapter(
            train_X=train_X,
            train_y=train_y,
            train_base=train_b,
            context_len=context_len,
            horizon_len=horizon,
            feature_names=full_names,
            stock_code=f"group:{e.best_group}",
            model_type="ridge",
            ridge_alpha=0.1,
        )
        h5_adapters[e.best_group] = LinearAdapter(weights)

    print(f"[h5_adapter] trained {len(h5_adapters)} strict55 horizon=5 adapters (train_end={train_end}) in {time.time()-t0:.2f}s")

    pool_h5 = dict(pool_info)
    pool_h5["adapters"] = h5_adapters
    return compute_h1_signals_for_pool("strict55_h5_adapter", pool_h5, sym_hist, signal_dates)


def compute_strict55_h5_timesfm_zs(
    pool_info: dict[str, Any],
    sym_hist: dict[str, dict[str, Any]],
    signal_dates: list[str],
    context_len: int = 30,
    horizon: int = 5,
    per_core_batch_size: int = 32,
) -> pd.DataFrame:
    """Batch-infer zero-shot TimesFM 2.5 horizon=5 forecasts for strict55 with per_core_batch_size=32."""
    from timesfm import ForecastConfig, TimesFM_2p5_200M_torch

    t0 = time.time()
    model_dir = str(PROJECT_ROOT / "artifacts" / "vendor" / "local_timesfm_model")
    model = TimesFM_2p5_200M_torch.from_pretrained(model_dir, torch_compile=False)
    model.compile(
        ForecastConfig(
            max_context=32,
            max_horizon=128,
            per_core_batch_size=per_core_batch_size,
            normalize_inputs=True,
            use_continuous_quantile_head=True,
            force_flip_invariance=True,
            infer_is_positive=False,
            fix_quantile_crossing=True,
        )
    )
    print(f"[h5_timesfm_zs] model compiled (per_core_batch_size={per_core_batch_size}) in {time.time()-t0:.2f}s", flush=True)

    # Gather all unique (sym, date) contexts
    unique_syms = pool_info["unique_symbols"]
    keys: list[tuple[str, str]] = []
    contexts: list[np.ndarray] = []
    meta: list[tuple[float, str]] = []

    for d in signal_dates:
        start_d = default_start(d, context_len)
        for sym in unique_syms:
            h = sym_hist.get(sym)
            if h is None:
                continue
            dates_arr = h["dates"]
            end_idx = int(np.searchsorted(dates_arr, d, side="right"))
            start_idx = int(np.searchsorted(dates_arr, start_d, side="left"))
            if end_idx - start_idx < context_len:
                continue
            ctx = h["close"][end_idx - context_len : end_idx]
            if np.isnan(ctx).any():
                valid_close = h["close"][start_idx:end_idx]
                valid_close = valid_close[~np.isnan(valid_close)]
                if len(valid_close) < context_len:
                    continue
                ctx = valid_close[-context_len:]
            keys.append((sym, d))
            contexts.append(ctx.astype(np.float32))
            meta.append((float(ctx[-1]), str(dates_arr[end_idx - 1])))

    print(f"[h5_timesfm_zs] running batched inference on {len(contexts)} unique (symbol, date) pairs...", flush=True)
    chunk_size = per_core_batch_size * 16  # 512 per progress tick
    pred_map: dict[tuple[str, str], tuple[float, float, str]] = {}
    t_inf = time.time()
    for start in range(0, len(contexts), chunk_size):
        end = min(start + chunk_size, len(contexts))
        pts, _ = model.forecast(horizon=horizon, inputs=contexts[start:end])
        for i in range(end - start):
            k = keys[start + i]
            last_p, last_hist_d = meta[start + i]
            pred_p = float(pts[i, horizon - 1])
            pred_map[k] = (last_p, pred_p, last_hist_d)
        if end % (chunk_size * 4) == 0 or end == len(contexts):
            elapsed = time.time() - t_inf
            rate = end / max(elapsed, 1e-6)
            eta = (len(contexts) - end) / max(rate, 1e-6)
            print(f"  [h5_timesfm_zs] {end}/{len(contexts)} ({end/len(contexts)*100:.1f}%) elapsed={elapsed:.1f}s ETA={eta:.1f}s", flush=True)

    entries = pool_info["entries"]
    group_symbols = pool_info["group_symbols"]
    day_frames: list[pd.DataFrame] = []
    for d in signal_dates:
        rows: list[dict[str, Any]] = []
        for e in entries:
            for sym in group_symbols[e.best_group]:
                item = pred_map.get((sym, d))
                if item is None:
                    continue
                last_p, pred_p, last_hist_d = item
                exp_ret = (pred_p - last_p) / last_p * 100.0
                rows.append(
                    {
                        "date": d,
                        "symbol": sym,
                        "best_group": e.best_group,
                        "seed": e.seed,
                        "last_price": last_p,
                        "predicted_price": pred_p,
                        "expected_return": exp_ret,
                        "trade_score": e.trade_score,
                        "recent20_avg_ret": e.recent20_avg_ret,
                        "recent60_avg_ret": e.recent60_avg_ret,
                        "cum_ret": e.cum_ret,
                        "hitrate": e.hitrate,
                        "last_history_date": last_hist_d,
                    }
                )
        if not rows:
            continue
        day_df = pd.DataFrame(rows)
        day_df = score_predictions(day_df)
        day_df = day_df.sort_values(
            by=["final_score", "expected_return", "recent20_avg_ret"],
            ascending=[False, False, False],
        ).reset_index(drop=True)
        day_frames.append(day_df)

    out = pd.concat(day_frames, ignore_index=True) if day_frames else pd.DataFrame()
    print(f"[h5_timesfm_zs] cached {len(out)} rows in {time.time()-t0:.1f}s", flush=True)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Cache 2026 signals and market data.")
    parser.add_argument("--market-db", default=DEFAULT_MARKET_DB)
    parser.add_argument("--index-db", default=DEFAULT_INDEX_DB)
    parser.add_argument("--out-dir", default=str(CACHE_DIR))
    parser.add_argument("--include-timesfm-h5-zs", action="store_true", help="Also run batched TimesFM h=5 zero-shot")
    parser.add_argument("--only-timesfm-h5-zs", action="store_true", help="Only run batched TimesFM h=5 zero-shot")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    configs = load_universe_configs(args.market_db, args.index_db)
    union_syms = sorted(set(configs["strict55"]["unique_symbols"]) | set(configs["final28"]["unique_symbols"]))
    print(f"[all] union unique symbols (strict55 U final28): {len(union_syms)}")

    market_df = load_market_data(args.market_db, union_syms, start_date="2024-06-01")
    all_2026_dates = sorted(market_df[market_df["date"] >= "2026-01-05"]["date"].unique())
    signal_dates = [d for d in all_2026_dates if d <= "2026-04-20"]
    print(f"[dates] 2026 trading dates={len(all_2026_dates)} ({all_2026_dates[0]}..{all_2026_dates[-1]}), signal dates={len(signal_dates)} ({signal_dates[0]}..{signal_dates[-1]})")

    sym_hist = build_symbol_history_index(market_df)

    if not args.only_timesfm_h5_zs:
        market_2026 = market_df[market_df["date"] >= "2025-11-01"].reset_index(drop=True)
        market_2026.to_parquet(out_dir / "market_2026.parquet", index=False)

        bench_df = build_benchmarks(
            market_df,
            args.index_db,
            configs["strict55"]["unique_symbols"],
            configs["final28"]["unique_symbols"],
        )
        bench_df.to_parquet(out_dir / "benchmarks_2026.parquet", index=False)
        print(f"[benchmarks] saved {len(bench_df)} rows ({bench_df['date'].min()}..{bench_df['date'].max()})")

        s55_h1 = compute_h1_signals_for_pool("strict55", configs["strict55"], sym_hist, signal_dates)
        s55_h1.to_parquet(out_dir / "signals_strict55_h1.parquet", index=False)

        f28_h1 = compute_h1_signals_for_pool("final28", configs["final28"], sym_hist, signal_dates)
        f28_h1.to_parquet(out_dir / "signals_final28_h1.parquet", index=False)

        s55_h5_ad = compute_strict55_h5_adapter_signals(configs["strict55"], sym_hist, signal_dates)
        s55_h5_ad.to_parquet(out_dir / "signals_strict55_h5_adapter.parquet", index=False)

        meta = {
            "signal_dates": signal_dates,
            "all_2026_dates": all_2026_dates,
            "strict55_groups": len(configs["strict55"]["entries"]),
            "strict55_unique_symbols": len(configs["strict55"]["unique_symbols"]),
            "final28_groups": len(configs["final28"]["entries"]),
            "final28_unique_symbols": len(configs["final28"]["unique_symbols"]),
        }
        (out_dir / "cache_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.include_timesfm_h5_zs or args.only_timesfm_h5_zs:
        s55_h5_zs = compute_strict55_h5_timesfm_zs(configs["strict55"], sym_hist, signal_dates, per_core_batch_size=32)
        s55_h5_zs.to_parquet(out_dir / "signals_strict55_h5_timesfm_zs.parquet", index=False)

    print("[done] caching completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
