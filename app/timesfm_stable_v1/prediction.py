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


def predict_group(
    model: AdvancedStockModel,
    entry: Stage2SeedEntry,
    cfg: RuntimeConfig,
    context_len: int,
    start_date: str,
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

    for symbol in symbols:
        try:
            req = DataRequest(
                provider=cfg.provider,
                symbol=symbol,
                start=start_date,
                end=cfg.end,
                duckdb_path=cfg.market_duckdb if cfg.provider == "duckdb" else None,
                value_column="close" if cfg.provider in {"akshare", "duckdb"} else "value",
                auto_fetch_akshare=False,
                akshare_adjust=cfg.akshare_adjust,
                kline=True,
            )
            df = load_historical_data(req)
            if df.empty:
                raise ValueError("empty_history")
            series = df["value"].dropna().to_numpy(dtype="float32")
            if len(series) < context_len:
                raise ValueError(f"insufficient_history:{len(series)}<{context_len}")

            model_input = series[-context_len:]
            ohlcv_inputs = None
            ohlcv_cols = ["open", "high", "low", "close", "volume"]
            if all(c in df.columns for c in ohlcv_cols):
                ohlcv = df[ohlcv_cols].to_numpy(dtype="float32")
                ohlcv_inputs = [ohlcv[-context_len:] if len(ohlcv) > context_len else ohlcv]

            pts, _ = model.forecast(inputs=[model_input], horizon=cfg.horizon, ohlcv_inputs=ohlcv_inputs)
            pred_price = float(pts[0, cfg.horizon - 1])
            last_price = float(series[-1])
            expected_return = (pred_price - last_price) / last_price * 100.0
            last_history_ts = pd.to_datetime(df["date"].iloc[-1])

            success_rows.append(
                {
                    "symbol": normalize_seed(symbol),
                    "last_price": last_price,
                    "predicted_price": pred_price,
                    "expected_return": expected_return,
                    "timestamp": str(last_history_ts),
                    "last_history_date": str(last_history_ts.date()),
                    "history_points": int(len(series)),
                    "context_length": int(min(context_len, len(series))),
                    "provider": cfg.provider,
                }
            )
        except Exception as exc:
            failed_rows.append(
                {
                    "seed": entry.seed,
                    "best_group": entry.best_group,
                    "symbol": normalize_seed(symbol),
                    "reason": type(exc).__name__,
                    "error": str(exc),
                    "provider": cfg.provider,
                }
            )

    return pd.DataFrame(success_rows), pd.DataFrame(failed_rows)


def run_prediction(cfg: RuntimeConfig, logger: Any, groups_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    entries = load_stage2_entries(cfg)
    base_model = 加载模型(str(cfg.model_dir))

    group_frames: list[pd.DataFrame] = []
    failed_frames: list[pd.DataFrame] = []
    group_summary_rows: list[dict[str, Any]] = []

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
        group_df, failed_df = predict_group(model, entry, cfg, context_len, start_date)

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
        group_df["group_rank"] = range(1, len(group_df) + 1)
        group_df["start_date"] = start_date
        group_df["requested_end_date"] = cfg.end or ""
        group_df = group_df.sort_values("expected_return", ascending=False).reset_index(drop=True)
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

    all_predictions = pd.concat(group_frames, ignore_index=True)
    all_predictions = score_predictions(all_predictions)
    all_predictions = all_predictions.sort_values(
        by=["final_score", "expected_return", "recent20_avg_ret"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    top_candidates = select_top_candidates(all_predictions, cfg.top_k)
    failed_symbols = (
        pd.concat(failed_frames, ignore_index=True)
        if failed_frames
        else pd.DataFrame(columns=["seed", "best_group", "symbol", "reason", "error", "provider"])
    )
    return all_predictions, top_candidates, pd.DataFrame(group_summary_rows), failed_symbols

