"""Zero-leakage quarterly/periodic Ridge adapter retraining for weekly (horizon=5) production artifacts."""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import RuntimeConfig
from .features import FeatureExtractor, get_feature_names
from .finetuning import (
    BASE_MODE_LAST_OBSERVED,
    TARGET_MODE_PRICE_DELTA,
    TARGET_MODE_RETURN,
    save_adapter,
    train_linear_adapter,
)
from .prediction import normalize_seed
from .providers import DataRequest, load_historical_data
from .universe import get_stock_universe

logger = logging.getLogger(__name__)


def _build_group_training_matrix(
    symbol_frames: dict[str, pd.DataFrame],
    symbols: list[str],
    *,
    as_of_date: str,
    horizon: int = 5,
    context_len: int = 30,
    train_days: int = 200,
    feature_names: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Build strictly causal training arrays where EVERY sample satisfies `target_date <= as_of_date`.

    Targets follow the exact `AdvancedStockModel` convention:
    `train_y = close[t + horizon]`, `train_base = close[t]` -> residual `close[t + horizon] - close[t]`.
    """
    cutoff_ts = pd.Timestamp(as_of_date)
    x_rows: list[np.ndarray] = []
    y_rows: list[float] = []
    base_rows: list[float] = []
    used_symbols = 0

    for sym in symbols:
        df = symbol_frames.get(sym)
        if df is None or df.empty:
            continue
        sub = df[pd.to_datetime(df["date"]) <= cutoff_ts].sort_values("date").reset_index(drop=True)
        n = len(sub)
        if n < context_len + horizon + 5:
            continue

        closes = sub["close"].to_numpy(dtype=np.float32)
        ohlcv_cols = ["open", "high", "low", "close", "volume"]
        has_ohlcv = all(c in sub.columns for c in ohlcv_cols)
        ohlcv = sub[ohlcv_cols].to_numpy(dtype=np.float32) if has_ohlcv else None

        # Sample end index `t` uses window [t - context_len + 1 .. t] and predicts `t + horizon`.
        # Because `sub` is strictly truncated to `date <= cutoff_ts`, `t + horizon <= n - 1` guarantees zero leakage.
        max_t = n - 1 - horizon
        min_t = max(context_len - 1, max_t - train_days + 1)
        if max_t < min_t:
            continue

        sym_samples = 0
        for t in range(min_t, max_t + 1):
            ctx = closes[t - context_len + 1 : t + 1]
            last_p = float(ctx[-1])
            target_p = float(closes[t + horizon])
            if last_p <= 0.0 or target_p <= 0.0:
                continue
            ohlcv_ctx = ohlcv[t - context_len + 1 : t + 1] if ohlcv is not None else None
            feat = FeatureExtractor.compute(
                ctx,
                last_p,
                ohlcv_context=ohlcv_ctx,
                feature_names=feature_names,
            )
            x_rows.append(feat)
            y_rows.append(target_p)
            base_rows.append(last_p)
            sym_samples += 1
        if sym_samples > 0:
            used_symbols += 1

    if not x_rows:
        return (
            np.zeros((0, len(feature_names)), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            0,
        )
    return (
        np.vstack(x_rows).astype(np.float32),
        np.asarray(y_rows, dtype=np.float32),
        np.asarray(base_rows, dtype=np.float32),
        used_symbols,
    )


def _load_source_seeds(config_json: Path, batch_dir: Path) -> list[dict[str, str]]:
    payload = json.loads(config_json.read_text(encoding="utf-8"))
    seed_rows = payload.get("seeds", [])
    if not isinstance(seed_rows, list) or not seed_rows:
        raise ValueError(f"源配置中没有 seeds: {config_json}")

    stage2_csv = batch_dir / "stage2_best_groups.csv"
    stage2_df = pd.read_csv(stage2_csv) if stage2_csv.exists() else pd.DataFrame()
    if not stage2_df.empty and "seed" in stage2_df.columns:
        stage2_df["seed"] = stage2_df["seed"].map(normalize_seed)

    out: list[dict[str, str]] = []
    for row in seed_rows:
        seed = normalize_seed(row["seed"])
        best_group = str(row.get("best_group", "")).strip()
        if not stage2_df.empty:
            matched = stage2_df[stage2_df["seed"] == seed]
            if not matched.empty and pd.notna(matched.iloc[0].get("group_name")):
                best_group = str(matched.iloc[0]["group_name"]).strip()
        if not best_group:
            raise ValueError(f"seed={seed} 缺少 best_group")
        out.append(
            {
                "seed": seed,
                "source_group": str(row.get("source_group", "")).strip(),
                "best_group": best_group,
            }
        )
    return out


def _load_symbol_frames(
    symbols: list[str],
    *,
    provider: str,
    start_date: str,
    as_of_date: str,
    market_duckdb: str | None,
    akshare_adjust: str = "qfq",
    market_parquet: Path | None = None,
    max_workers: int = 8,
) -> dict[str, pd.DataFrame]:
    """Load daily OHLCV history up to `as_of_date` from parquet cache or live/duckdb provider."""
    if market_parquet is not None and market_parquet.exists():
        raw = pd.read_parquet(market_parquet)
        norm_targets = {normalize_seed(s) for s in symbols}
        raw = raw.assign(_norm_sym=raw["symbol"].map(normalize_seed))
        raw = raw[raw["_norm_sym"].isin(norm_targets)].copy()
        raw["date"] = pd.to_datetime(raw["date"])
        raw = raw[(raw["date"] >= pd.Timestamp(start_date)) & (raw["date"] <= pd.Timestamp(as_of_date))]
        frames: dict[str, pd.DataFrame] = {}
        for sym, g in raw.groupby("_norm_sym", sort=False):
            g = g.drop(columns=["_norm_sym"]).sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
            if not g.empty:
                frames[str(sym)] = g
        return frames

    def _fetch_one(sym: str) -> tuple[str, pd.DataFrame | None]:
        try:
            req = DataRequest(
                provider=provider,
                symbol=sym,
                start=start_date,
                end=as_of_date,
                duckdb_path=market_duckdb if provider == "duckdb" else None,
                value_column="close" if provider in {"akshare", "duckdb", "eastmoney"} else "value",
                auto_fetch_akshare=False,
                akshare_adjust=akshare_adjust,
                kline=True,
            )
            df = load_historical_data(req)
            return sym, (df if not df.empty else None)
        except Exception as exc:
            logger.warning("重训拉取行情失败 %s: %s", sym, exc)
            return sym, None

    frames = {}
    # duckdb is not thread-safe; akshare Sina uses py_mini_racer V8 which aborts under multithreading
    workers = 1 if provider in {"duckdb", "akshare"} else max(1, min(max_workers, len(symbols)))
    if workers == 1:
        for sym in symbols:
            s, df = _fetch_one(sym)
            if df is not None:
                frames[s] = df
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_fetch_one, sym) for sym in symbols]
            for fut in as_completed(futs):
                s, df = fut.result()
                if df is not None:
                    frames[s] = df
    return frames


def retrain_weekly_artifacts(
    *,
    source_cfg: RuntimeConfig,
    output_root: Path,
    as_of_date: str,
    universe_name: str,
    horizon: int = 5,
    context_len: int = 30,
    train_days: int = 200,
    ridge_alpha: float = 0.1,
    feature_set: str = "full",
    target_mode: str = TARGET_MODE_PRICE_DELTA,
    market_parquet: Path | None = None,
) -> dict[str, Any]:
    """Train strictly zero-leakage `horizon=5` Ridge adapters for all groups and emit a frozen-contract artifact dir."""
    if target_mode not in {TARGET_MODE_PRICE_DELTA, TARGET_MODE_RETURN}:
        raise ValueError(f"Unsupported target_mode={target_mode!r}; expected 'price_delta' or 'return'")
    out_root = output_root.resolve()
    seeds_meta = _load_source_seeds(source_cfg.config_json, source_cfg.batch_dir)

    group_symbols_map: dict[str, list[str]] = {}
    all_symbols: set[str] = set()
    for item in seeds_meta:
        grp = item["best_group"]
        syms = [
            normalize_seed(s)
            for s in get_stock_universe(
                grp,
                duckdb_path=source_cfg.index_duckdb,
                group_definitions_dir=str(source_cfg.group_definitions_dir),
            )
        ]
        group_symbols_map[grp] = syms
        all_symbols.update(syms)

    # Calendar buffer: (train_days + context_len + horizon) trading days -> ~1.7x calendar days
    lookback_cal_days = int((train_days + context_len + horizon + 30) * 1.65)
    start_date = (pd.Timestamp(as_of_date) - pd.Timedelta(days=lookback_cal_days)).strftime("%Y-%m-%d")

    symbol_frames = _load_symbol_frames(
        sorted(all_symbols),
        provider=source_cfg.provider,
        start_date=start_date,
        as_of_date=as_of_date,
        market_duckdb=source_cfg.market_duckdb,
        akshare_adjust=source_cfg.akshare_adjust,
        market_parquet=market_parquet,
    )

    feature_names = get_feature_names(feature_set)
    task_root = out_root / "data" / "tasks" / f"weekly_lowturn_{universe_name}"
    batch_dir = out_root / "data" / "tasks" / f"weekly_lowturn_{universe_name}_batch"
    task_root.mkdir(parents=True, exist_ok=True)
    batch_dir.mkdir(parents=True, exist_ok=True)

    config_seeds_rows: list[dict[str, Any]] = []
    stage2_rows: list[dict[str, Any]] = []
    trained_groups = 0
    total_samples = 0
    skipped_groups: list[str] = []

    for item in seeds_meta:
        seed = item["seed"]
        grp = item["best_group"]
        syms = group_symbols_map.get(grp, [])
        train_X, train_y, train_base, used_syms = _build_group_training_matrix(
            symbol_frames,
            syms,
            as_of_date=as_of_date,
            horizon=horizon,
            context_len=context_len,
            train_days=train_days,
            feature_names=feature_names,
        )
        if len(train_X) < 20:
            skipped_groups.append(grp)
            logger.warning("分组 %s 训练样本不足 (%d < 20)，跳过", grp, len(train_X))
            continue

        weights = train_linear_adapter(
            train_X=train_X,
            train_y=train_y,
            train_base=train_base,
            train_last=train_base,
            context_len=context_len,
            horizon_len=horizon,
            feature_names=feature_names,
            stock_code=grp,
            model_type="ridge",
            ridge_alpha=ridge_alpha,
            target_mode=target_mode,
            base_mode=BASE_MODE_LAST_OBSERVED,
        )

        source_task = f"seed_group_eval_{seed}_weekly_h{horizon}"
        adapter_dir = batch_dir / "tasks" / source_task / "groups" / grp
        adapter_dir.mkdir(parents=True, exist_ok=True)
        save_adapter(weights, str(adapter_dir / "adapter.pth"))

        trained_groups += 1
        total_samples += int(len(train_X))

        # Keep metadata strictly neutral (0.0) so pure_signal ranking has zero stale-metadata bias
        config_seeds_rows.append(
            {
                "seed": seed,
                "source_group": item["source_group"],
                "best_group": grp,
                "best_trade_score": 0.0,
                "best_recent20_avg_ret": 0.0,
                "best_recent60_avg_ret": 0.0,
                "best_cum_ret": 0.0,
                "best_hitrate": 0.0,
                "task": source_task,
            }
        )
        stage2_rows.append(
            {
                "group_name": grp,
                "seed": seed,
                "seed_status": "ok",
                "trade_score": 0.0,
                "hitrate": 0.0,
                "avg_ret": 0.0,
                "cum_ret": 0.0,
                "recent20_avg_ret": 0.0,
                "recent60_avg_ret": 0.0,
                "train_samples": int(len(train_X)),
                "train_symbols": int(used_syms),
                "as_of_date": as_of_date,
                "source_task": source_task,
            }
        )

    if trained_groups == 0:
        raise RuntimeError(f"没有任何分组成功训练 (universe={universe_name}, as_of_date={as_of_date})")

    config_json_path = task_root / f"weekly_lowturn_{universe_name}_config.json"
    config_json_path.write_text(
        json.dumps(
            {
                "universe": universe_name,
                "horizon": horizon,
                "context_len": context_len,
                "train_days": train_days,
                "ridge_alpha": ridge_alpha,
                "feature_set": feature_set,
                "target_mode": target_mode,
                "as_of_date": as_of_date,
                "seeds": config_seeds_rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    stage2_csv_path = batch_dir / "stage2_best_groups.csv"
    pd.DataFrame(stage2_rows).to_csv(stage2_csv_path, index=False)

    def _portable(path: Path) -> str:
        try:
            return str(path.resolve().relative_to(source_cfg.project_root.resolve()))
        except ValueError:
            return str(path)

    manifest_path = out_root / "manifest.json"
    manifest_payload = {
        "artifact_version": f"stable-v1-weekly-lowturn-{universe_name}-{as_of_date.replace('-', '')}",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "selection": {
            "name": f"weekly_lowturn_{universe_name}",
            "description": (
                f"Zero-leakage quarterly-retrained horizon={horizon} Ridge adapters for {universe_name} "
                f"(target_date <= {as_of_date}, train_days={train_days}, alpha={ridge_alpha})."
            ),
            "as_of_date": as_of_date,
            "horizon": horizon,
            "context_len": context_len,
            "train_days": train_days,
            "ridge_alpha": ridge_alpha,
            "feature_set": feature_set,
            "target_mode": target_mode,
            "trained_groups": trained_groups,
            "skipped_groups": skipped_groups,
            "total_train_samples": total_samples,
        },
        "frozen": {
            "config_json": _portable(config_json_path),
            "batch_dir": _portable(batch_dir),
            "stage2_best_groups_csv": _portable(stage2_csv_path),
            "group_definitions_dir": _portable(source_cfg.group_definitions_dir),
        },
        "vendor": {
            "model_dir": _portable(source_cfg.model_dir),
        },
    }
    manifest_path.write_text(json.dumps(manifest_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "universe": universe_name,
        "as_of_date": as_of_date,
        "feature_set": feature_set,
        "target_mode": target_mode,
        "output_root": str(out_root),
        "manifest": str(manifest_path),
        "config_json": str(config_json_path),
        "batch_dir": str(batch_dir),
        "trained_groups": trained_groups,
        "skipped_groups": len(skipped_groups),
        "total_train_samples": total_samples,
        "loaded_symbols": len(symbol_frames),
    }
