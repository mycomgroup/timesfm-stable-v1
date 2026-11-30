"""Prediction workflow for the stable-v1 production project."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .config import RuntimeConfig
from .finetuning import LinearAdapter, load_adapter
from .modeling import AdvancedStockModel, 加载模型
from .providers import DataRequest, load_historical_data
from .scoring import compute_trade_score, score_predictions, select_top_candidates
from .universe import get_stock_universe


_TRADE_SCORE_COLS = (
    "recent20_avg_ret",
    "recent60_avg_ret",
    "hitrate",
    "profit_factor",
    "max_drawdown",
)


@dataclass
class Stage2SeedEntry:
    seed: str
    source_group: str
    best_group: str
    trade_score: float
    recent20_avg_ret: float
    recent60_avg_ret: float
    cum_ret: float
    hitrate: float
    adapter_path: Path
    adapter_context_len: int


def normalize_seed(value: Any) -> str:
    return "".join(ch for ch in str(value) if ch.isdigit()).zfill(6)


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if pd.isna(out):
        return default
    return out


def default_start(end: str | None, context_len: int) -> str:
    end_ts = pd.Timestamp(end) if end else pd.Timestamp.today().normalize()
    start_ts = end_ts - pd.Timedelta(days=max(context_len * 8, 240))
    return start_ts.strftime("%Y-%m-%d")


def resolve_adapter_path(batch_dir: Path, seed: str, best_group: str, source_task: str | None) -> Path:
    if source_task:
        direct = batch_dir / "tasks" / source_task / "groups" / best_group / "adapter.pth"
        if direct.exists():
            return direct

    candidates = sorted(batch_dir.glob(f"tasks/seed_group_eval_{seed}_*/groups/{best_group}/adapter.pth"))
    if candidates:
        return candidates[-1]
    raise FileNotFoundError(f"未找到 adapter: seed={seed}, best_group={best_group}, batch_dir={batch_dir}")


def load_stage2_entries(cfg: RuntimeConfig) -> list[Stage2SeedEntry]:
    payload = json.loads(cfg.config_json.read_text(encoding="utf-8"))
    seed_rows = payload.get("seeds", [])
    if not isinstance(seed_rows, list) or not seed_rows:
        raise ValueError(f"配置文件中没有 seeds: {cfg.config_json}")

    config_df = pd.DataFrame(seed_rows)
    config_df["seed"] = config_df["seed"].map(normalize_seed)
    summary_df = pd.read_csv(cfg.batch_dir / "stage2_best_groups.csv")
    summary_df["seed"] = summary_df["seed"].map(normalize_seed)
    # 历史冻结产物中的 trade_score 由倒置的 _rank_pct 计算，若原始指标列齐全则按修正公式重算。
    if all(col in summary_df.columns for col in _TRADE_SCORE_COLS) and len(summary_df) > 0:
        summary_df["trade_score"] = compute_trade_score(summary_df)

    entries: list[Stage2SeedEntry] = []
    for _, row in config_df.iterrows():
        seed = row["seed"]
        matched = summary_df[summary_df["seed"] == seed]
        summary_row = matched.iloc[0] if not matched.empty else None

        best_group = (
            str(summary_row["group_name"])
            if summary_row is not None and pd.notna(summary_row.get("group_name"))
            else str(row.get("best_group", "")).strip()
        )
        if not best_group:
            raise ValueError(f"seed={seed} 缺少 best_group")

        source_task = None
        if summary_row is not None and pd.notna(summary_row.get("source_task")):
            source_task = str(summary_row["source_task"]).strip()
        elif pd.notna(row.get("task")):
            source_task = str(row.get("task")).strip()

        adapter_path = resolve_adapter_path(cfg.batch_dir, seed, best_group, source_task)
        adapter_weights = load_adapter(str(adapter_path))
        entries.append(
            Stage2SeedEntry(
                seed=seed,
                source_group=str(row.get("source_group", "")).strip(),
                best_group=best_group,
                trade_score=safe_float(summary_row.get("trade_score") if summary_row is not None else row.get("best_trade_score")),
                recent20_avg_ret=safe_float(summary_row.get("recent20_avg_ret") if summary_row is not None else row.get("best_recent20_avg_ret")),
                recent60_avg_ret=safe_float(summary_row.get("recent60_avg_ret") if summary_row is not None else row.get("best_recent60_avg_ret")),
                cum_ret=safe_float(summary_row.get("cum_ret") if summary_row is not None else row.get("best_cum_ret")),
                hitrate=safe_float(summary_row.get("hitrate") if summary_row is not None else row.get("best_hitrate")),
                adapter_path=adapter_path,
                adapter_context_len=int(adapter_weights.context_len),
            )
        )
    return entries


def _estimate_avg_amount_20d(df: pd.DataFrame) -> float:
    if df.empty:
        return 0.0
    tail = df.tail(20)
    if "amount" in tail.columns:
        amt = pd.to_numeric(tail["amount"], errors="coerce").dropna()
        if not amt.empty and float(amt.mean()) > 0.0:
            return float(amt.mean())
    if "close" in tail.columns and "volume" in tail.columns:
        cl = pd.to_numeric(tail["close"], errors="coerce")
        vol = pd.to_numeric(tail["volume"], errors="coerce")
        est = (cl * vol * 100.0).dropna()
        if not est.empty:
            return float(est.mean())
    return 0.0


def predict_group(
    model: AdvancedStockModel,
    entry: Stage2SeedEntry,
    cfg: RuntimeConfig,
    context_len: int,
    start_date: str,
    *,
    history_cache: dict[tuple[str, str], pd.DataFrame] | None = None,
    price_history_out: dict[str, pd.Series] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    symbols = get_stock_universe(
        entry.best_group,
        duckdb_path=cfg.index_duckdb,
        group_definitions_dir=str(cfg.group_definitions_dir),
    )
    if not symbols:
        return pd.DataFrame(), pd.DataFrame([{"seed": entry.seed, "best_group": entry.best_group, "reason": "empty_universe"}])

    success_rows: list[dict[str, Any]] = []
    failed_rows: list[dict[str, Any]] = []
    prepared: list[dict[str, Any]] = []

    for symbol in symbols:
        norm_sym = normalize_seed(symbol)
        cache_key = (norm_sym, start_date)
        try:
            df = history_cache.get(cache_key) if history_cache is not None else None
            if df is None:
                req = DataRequest(
                    provider=cfg.provider,
                    symbol=symbol,
                    start=start_date,
                    end=cfg.end,
                    duckdb_path=cfg.market_duckdb if cfg.provider == "duckdb" else None,
                    value_column="close" if cfg.provider in {"akshare", "duckdb", "eastmoney"} else "value",
                    auto_fetch_akshare=False,
                    akshare_adjust=cfg.akshare_adjust,
                    kline=True,
                )
                df = load_historical_data(req)
                if history_cache is not None and not df.empty:
                    history_cache[cache_key] = df
            if df.empty:
                raise ValueError("empty_history")
            df = df.copy()
            val_raw = pd.to_numeric(df["value"], errors="coerce")
            if len(val_raw) < context_len:
                raise ValueError(f"insufficient_history:{len(val_raw)}<{context_len}")
            recent_raw = val_raw.iloc[-context_len:]
            bad_ratio = float((recent_raw.isna() | (recent_raw <= 0)).mean())
            if bad_ratio > 0.20:
                raise ValueError(f"corrupted_nonpositive_prices:ratio={bad_ratio:.2f}")
            if pd.isna(val_raw.iloc[-1]) or float(val_raw.iloc[-1]) <= 0:
                raise ValueError("corrupted_last_price_nonpositive")
            for _col in ("value", "open", "high", "low", "close"):
                if _col in df.columns:
                    df.loc[pd.to_numeric(df[_col], errors="coerce") <= 0, _col] = float("nan")
            df = df.ffill().bfill()

            if price_history_out is not None and norm_sym not in price_history_out:
                dates_str = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
                vals = pd.to_numeric(df["close"] if "close" in df.columns else df["value"], errors="coerce")
                price_history_out[norm_sym] = pd.Series(vals.to_numpy(dtype=float), index=dates_str.tolist()).dropna()

            series = df["value"].dropna().to_numpy(dtype="float32")
            if len(series) < context_len:
                raise ValueError(f"insufficient_history:{len(series)}<{context_len}")

            model_input = series[-context_len:]
            ohlcv_ctx = None
            ohlcv_cols = ["open", "high", "low", "close", "volume"]
            if all(c in df.columns for c in ohlcv_cols):
                ohlcv = df[ohlcv_cols].to_numpy(dtype="float32")
                ohlcv_ctx = ohlcv[-context_len:] if len(ohlcv) > context_len else ohlcv

            last_price = float(series[-1])
            if last_price <= 0:
                raise ValueError("nonpositive_last_price")
            prev_price = float(series[-2]) if len(series) >= 2 else last_price
            last_pct_chg = (last_price - prev_price) / prev_price * 100.0 if prev_price > 0 else 0.0
            last_volume = float(df["volume"].iloc[-1]) if "volume" in df.columns and pd.notna(df["volume"].iloc[-1]) else None
            is_one_word_bar = False
            if "high" in df.columns and "low" in df.columns:
                hi_val = df["high"].iloc[-1]
                lo_val = df["low"].iloc[-1]
                if pd.notna(hi_val) and pd.notna(lo_val):
                    is_one_word_bar = abs(float(hi_val) - float(lo_val)) <= 1e-6

            prepared.append(
                {
                    "symbol": norm_sym,
                    "model_input": model_input,
                    "ohlcv_ctx": ohlcv_ctx,
                    "last_price": last_price,
                    "last_pct_chg": round(last_pct_chg, 4),
                    "last_volume": last_volume,
                    "is_one_word_bar": is_one_word_bar,
                    "last_history_ts": pd.to_datetime(df["date"].iloc[-1]),
                    "history_points": int(len(series)),
                    "avg_amount_20d": _estimate_avg_amount_20d(df),
                }
            )
        except Exception as exc:
            failed_rows.append(
                {
                    "seed": entry.seed,
                    "best_group": entry.best_group,
                    "symbol": norm_sym,
                    "reason": type(exc).__name__,
                    "error": str(exc),
                    "provider": cfg.provider,
                }
            )

    if prepared:
        try:
            batch_inputs = [item["model_input"] for item in prepared]
            batch_ohlcv = [item["ohlcv_ctx"] for item in prepared] if all(item["ohlcv_ctx"] is not None for item in prepared) else None
            pts, _ = model.forecast(inputs=batch_inputs, horizon=cfg.horizon, ohlcv_inputs=batch_ohlcv)
            target_idx = min(max(int(cfg.horizon) - 1, 0), pts.shape[1] - 1)
            for idx, item in enumerate(prepared):
                pred_price = float(pts[idx, target_idx])
                last_price = item["last_price"]
                expected_return = (pred_price - last_price) / last_price * 100.0
                last_history_ts = item["last_history_ts"]
                success_rows.append(
                    {
                        "symbol": item["symbol"],
                        "last_price": last_price,
                        "predicted_price": pred_price,
                        "expected_return": expected_return,
                        "last_pct_chg": item["last_pct_chg"],
                        "last_volume": item["last_volume"],
                        "is_one_word_bar": item["is_one_word_bar"],
                        "avg_amount_20d": item["avg_amount_20d"],
                        "timestamp": str(last_history_ts),
                        "last_history_date": str(last_history_ts.date()),
                        "history_points": item["history_points"],
                        "context_length": int(min(context_len, item["history_points"])),
                        "provider": cfg.provider,
                    }
                )
        except Exception:
            # Fallback to per-symbol forecasting for granular error isolation
            for item in prepared:
                try:
                    ohlcv_in = [item["ohlcv_ctx"]] if item["ohlcv_ctx"] is not None else None
                    pts, _ = model.forecast(inputs=[item["model_input"]], horizon=cfg.horizon, ohlcv_inputs=ohlcv_in)
                    pred_price = float(pts[0, min(max(int(cfg.horizon) - 1, 0), pts.shape[1] - 1)])
                    last_price = item["last_price"]
                    expected_return = (pred_price - last_price) / last_price * 100.0
                    last_history_ts = item["last_history_ts"]
                    success_rows.append(
                        {
                            "symbol": item["symbol"],
                            "last_price": last_price,
                            "predicted_price": pred_price,
                            "expected_return": expected_return,
                            "last_pct_chg": item["last_pct_chg"],
                            "last_volume": item["last_volume"],
                            "is_one_word_bar": item["is_one_word_bar"],
                            "avg_amount_20d": item["avg_amount_20d"],
                            "timestamp": str(last_history_ts),
                            "last_history_date": str(last_history_ts.date()),
                            "history_points": item["history_points"],
                            "context_length": int(min(context_len, item["history_points"])),
                            "provider": cfg.provider,
                        }
                    )
                except Exception as exc:
                    failed_rows.append(
                        {
                            "seed": entry.seed,
                            "best_group": entry.best_group,
                            "symbol": item["symbol"],
                            "reason": type(exc).__name__,
                            "error": str(exc),
                            "provider": cfg.provider,
                        }
                    )

    return pd.DataFrame(success_rows), pd.DataFrame(failed_rows)


def run_prediction(
    cfg: RuntimeConfig,
    logger: Any,
    groups_dir: Path | None = None,
    *,
    price_history_out: dict[str, pd.Series] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    entries = load_stage2_entries(cfg)
    max_needed_ctx = max((cfg.context_length or e.adapter_context_len) for e in entries)
    compile_ctx = max(32, ((int(max_needed_ctx) + 31) // 32) * 32)
    compile_horizon = max(128, ((int(cfg.horizon) + 127) // 128) * 128)
    base_model = 加载模型(str(cfg.model_dir), max_context=compile_ctx, max_horizon=compile_horizon, per_core_batch_size=32)

    group_frames: list[pd.DataFrame] = []
    failed_frames: list[pd.DataFrame] = []
    group_summary_rows: list[dict[str, Any]] = []
    history_cache: dict[tuple[str, str], pd.DataFrame] = {}

    for entry in entries:
        adapter_weights = load_adapter(str(entry.adapter_path))
        model = AdvancedStockModel(base_model=base_model, adapter=LinearAdapter(adapter_weights))
        context_len = cfg.context_length or entry.adapter_context_len
        start_date = cfg.start or default_start(cfg.end, context_len)

        logger.info(
            "running seed=%s group=%s context_len=%s start=%s end=%s",
            entry.seed,
            entry.best_group,
            context_len,
            start_date,
            cfg.end,
        )
        group_df, failed_df = predict_group(
            model,
            entry,
            cfg,
            context_len,
            start_date,
            history_cache=history_cache,
            price_history_out=price_history_out,
        )

        if not failed_df.empty:
            failed_frames.append(failed_df)
            logger.warning("seed=%s group=%s failed_symbols=%s", entry.seed, entry.best_group, len(failed_df))

        if group_df.empty:
            group_summary_rows.append(
                {
                    "seed": entry.seed,
                    "best_group": entry.best_group,
                    "source_group": entry.source_group,
                    "run_status": "empty_predictions",
                    "success_count": 0,
                    "failed_count": int(len(failed_df)),
                    "positive_count": 0,
                    "last_history_date_min": "",
                    "last_history_date_max": "",
                    "live_context_len": context_len,
                    "start_date": start_date,
                    "end_date": cfg.end or "",
                }
            )
            continue

        group_df["seed"] = entry.seed
        group_df["source_group"] = entry.source_group
        group_df["best_group"] = entry.best_group
        group_df["trade_score"] = entry.trade_score
        group_df["recent20_avg_ret"] = entry.recent20_avg_ret
        group_df["recent60_avg_ret"] = entry.recent60_avg_ret
        group_df["cum_ret"] = entry.cum_ret
        group_df["hitrate"] = entry.hitrate
        group_df["adapter_path"] = str(entry.adapter_path)
        group_df["adapter_context_len"] = entry.adapter_context_len
        group_df["live_context_len"] = context_len
        group_df["start_date"] = start_date
        group_df["requested_end_date"] = cfg.end or ""
        group_df = group_df.sort_values("expected_return", ascending=False).reset_index(drop=True)
        group_df["group_rank"] = range(1, len(group_df) + 1)
        if groups_dir is not None:
            group_df.to_csv(groups_dir / f"{entry.best_group}.csv", index=False)
        group_frames.append(group_df)

        group_summary_rows.append(
            {
                "seed": entry.seed,
                "best_group": entry.best_group,
                "source_group": entry.source_group,
                "run_status": "ok",
                "success_count": int(len(group_df)),
                "failed_count": int(len(failed_df)),
                "positive_count": int((group_df["expected_return"] > 0).sum()),
                "last_history_date_min": str(group_df["last_history_date"].min()),
                "last_history_date_max": str(group_df["last_history_date"].max()),
                "live_context_len": context_len,
                "start_date": start_date,
                "end_date": cfg.end or "",
            }
        )

    if not group_frames:
        raise RuntimeError("没有生成任何有效预测结果")

    from .risk import tag_risk_flags

    all_predictions = pd.concat(group_frames, ignore_index=True)
    all_predictions = score_predictions(all_predictions, ranking_mode=cfg.ranking_mode)
    all_predictions = tag_risk_flags(all_predictions)
    all_predictions = all_predictions.sort_values(
        by=["final_score", "expected_return", "recent20_avg_ret"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    selection_source = all_predictions
    if (cfg.risk_mode or "tag_only").strip().lower() == "filter" and "tradable" in all_predictions.columns:
        tradable_only = all_predictions[all_predictions["tradable"] == True].copy()  # noqa: E712
        if not tradable_only.empty:
            selection_source = tradable_only
    top_candidates = select_top_candidates(
        selection_source,
        cfg.top_k,
        min_price=cfg.min_price,
        max_per_group=cfg.max_per_group,
        min_avg_amount_20d=cfg.min_avg_amount_20d,
    )
    failed_symbols = (
        pd.concat(failed_frames, ignore_index=True)
        if failed_frames
        else pd.DataFrame(columns=["seed", "best_group", "symbol", "reason", "error", "provider"])
    )
    return all_predictions, top_candidates, pd.DataFrame(group_summary_rows), failed_symbols


