"""Low-turnover overlapping-tranche portfolio & Blend50_50_MA20 timing engine for stable-v1."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TimingResult:
    timing_mode: str
    ma_window: int
    as_of_date: str
    target_exposure: float
    ew_date: str | None
    ew_close: float | None
    ew_ma: float | None
    ew_above: bool | None
    index_symbol: str
    index_date: str | None
    index_close: float | None
    index_ma: float | None
    index_above: bool | None
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "timing_mode": self.timing_mode,
            "ma_window": self.ma_window,
            "as_of_date": self.as_of_date,
            "target_exposure": round(float(self.target_exposure), 4),
            "cash_weight": round(max(0.0, 1.0 - float(self.target_exposure)), 4),
            "ew": {
                "date": self.ew_date,
                "close": round(self.ew_close, 4) if self.ew_close is not None else None,
                "ma": round(self.ew_ma, 4) if self.ew_ma is not None else None,
                "above_ma": self.ew_above,
            },
            "index": {
                "symbol": self.index_symbol,
                "date": self.index_date,
                "close": round(self.index_close, 4) if self.index_close is not None else None,
                "ma": round(self.index_ma, 4) if self.index_ma is not None else None,
                "above_ma": self.index_above,
            },
            "note": self.note,
        }


def compute_equal_weight_series(price_history_by_symbol: dict[str, pd.Series]) -> pd.DataFrame:
    """Build daily equal-weight close index (base=1000) from symbol -> Series(index=YYYY-MM-DD, values=close)."""
    if not price_history_by_symbol:
        return pd.DataFrame(columns=["date", "close"])

    ret_frames: list[pd.Series] = []
    for sym, series in price_history_by_symbol.items():
        if series is None or len(series) < 2:
            continue
        s = pd.to_numeric(series, errors="coerce").dropna().astype(float)
        s = s[s > 0.0]
        s = s[~s.index.duplicated(keep="last")].sort_index().tail(250)
        if len(s) < 2:
            continue
        r = s.pct_change().replace([np.inf, -np.inf], np.nan).clip(-0.22, 0.22).dropna()
        if not r.empty:
            ret_frames.append(r.rename(sym))

    if not ret_frames:
        return pd.DataFrame(columns=["date", "close"])

    wide = pd.concat(ret_frames, axis=1).sort_index()
    ew_ret = wide.mean(axis=1, skipna=True).fillna(0.0)
    ew_nav = 1000.0 * (1.0 + ew_ret).cumprod()
    return pd.DataFrame({"date": ew_nav.index.astype(str).tolist(), "close": ew_nav.to_numpy(dtype=float)})


def _latest_ma_status(df: pd.DataFrame | None, ma_window: int) -> tuple[str | None, float | None, float | None, bool | None]:
    if df is None or df.empty:
        return None, None, None, None
    clean = df.dropna(subset=["date", "close"]).sort_values("date").drop_duplicates(subset=["date"], keep="last")
    if len(clean) < ma_window:
        return (
            str(clean["date"].iloc[-1]),
            float(clean["close"].iloc[-1]),
            None,
            None,
        )
    closes = clean["close"].to_numpy(dtype=float)
    last_close = float(closes[-1])
    ma_val = float(np.mean(closes[-ma_window:]))
    return str(clean["date"].iloc[-1]), last_close, ma_val, bool(last_close >= ma_val)


def compute_timing_signal(
    *,
    timing_mode: str,
    as_of_date: str,
    ew_df: pd.DataFrame | None,
    index_df: pd.DataFrame | None,
    ma_window: int = 20,
    index_symbol: str = "sh000906",
) -> TimingResult:
    """Compute strictly causal target equity exposure (0.0 / 0.5 / 1.0)."""
    mode = (timing_mode or "none").strip().lower()
    ew_d, ew_c, ew_ma, ew_above = _latest_ma_status(ew_df, ma_window)
    idx_d, idx_c, idx_ma, idx_above = _latest_ma_status(index_df, ma_window)

    if mode == "none":
        return TimingResult(
            timing_mode=mode,
            ma_window=ma_window,
            as_of_date=as_of_date,
            target_exposure=1.0,
            ew_date=ew_d,
            ew_close=ew_c,
            ew_ma=ew_ma,
            ew_above=ew_above,
            index_symbol=index_symbol,
            index_date=idx_d,
            index_close=idx_c,
            index_ma=idx_ma,
            index_above=idx_above,
            note="timing disabled (100% invested)",
        )

    if mode == "ew_ma20":
        exp = 1.0 if (ew_above is None or ew_above) else 0.0
        note = "pool EW >= MA" if exp > 0 else "pool EW < MA -> 0% defensive cash"
    elif mode == "csi800_ma20":
        exp = 1.0 if (idx_above is None or idx_above) else 0.0
        note = f"{index_symbol} >= MA" if exp > 0 else f"{index_symbol} < MA -> 0% defensive cash"
    elif mode == "blend50_ma20":
        parts: list[float] = []
        notes: list[str] = []
        if ew_above is not None:
            parts.append(1.0 if ew_above else 0.0)
            notes.append(f"EW:{'ON' if ew_above else 'OFF'}")
        if idx_above is not None:
            parts.append(1.0 if idx_above else 0.0)
            notes.append(f"{index_symbol}:{'ON' if idx_above else 'OFF'}")
        if not parts:
            exp = 1.0
            note = "insufficient history for MA; fallback to 100%"
        else:
            exp = float(sum(parts) / len(parts))
            note = " | ".join(notes)
    else:
        raise ValueError(f"不支持的 timing_mode: {timing_mode}")

    return TimingResult(
        timing_mode=mode,
        ma_window=ma_window,
        as_of_date=as_of_date,
        target_exposure=exp,
        ew_date=ew_d,
        ew_close=ew_c,
        ew_ma=ew_ma,
        ew_above=ew_above,
        index_symbol=index_symbol,
        index_date=idx_d,
        index_close=idx_c,
        index_ma=idx_ma,
        index_above=idx_above,
        note=note,
    )


def load_portfolio_state(state_path: Path | None) -> dict[str, Any] | None:
    if state_path is None or not state_path.exists():
        return None
    payload = json.loads(state_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return None
    return payload


def save_portfolio_state(state_path: Path, state: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def _aggregate_tranche_weights(
    tranches: list[list[dict[str, Any]]],
    target_exposure: float,
) -> dict[str, float]:
    n_tr = len(tranches)
    if n_tr == 0 or target_exposure <= 0.0:
        return {}
    weights: dict[str, float] = {}
    for tr in tranches:
        if not tr:
            continue
        per_stock = (target_exposure / n_tr) / len(tr)
        for item in tr:
            sym = str(item["symbol"])
            weights[sym] = weights.get(sym, 0.0) + per_stock
    return weights


def update_tranche_portfolio(
    *,
    prev_state: dict[str, Any] | None,
    as_of_date: str,
    top_candidates: pd.DataFrame,
    timing: TimingResult,
    rebalance_period: int = 20,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Advance the T-tranche overlapping portfolio by one signal day (idempotent on same date).

    Returns:
      (new_state, target_weights_df, rebalance_orders_df, portfolio_summary)
    """
    period = max(int(rebalance_period), 1)
    fresh_picks: list[dict[str, Any]] = []
    if top_candidates is not None and not top_candidates.empty:
        for row in top_candidates.to_dict(orient="records"):
            fresh_picks.append(
                {
                    "symbol": str(row["symbol"]),
                    "best_group": str(row.get("best_group", "")),
                    "expected_return": float(row.get("expected_return", 0.0)),
                    "last_price": float(row.get("last_price", 0.0)),
                }
            )

    prev_weights: dict[str, float] = {}
    if prev_state is None or len(prev_state.get("tranches", [])) != period:
        # Cold-start initialization: seed all T tranches with initial picks
        step = 0
        active_slot = 0
        tranches = [list(fresh_picks) for _ in range(period)]
        same_day_rerun = False
    else:
        last_date = str(prev_state.get("as_of_date", ""))
        prev_weights = {str(k): float(v) for k, v in (prev_state.get("effective_weights") or {}).items()}
        tranches = [list(tr) for tr in prev_state["tranches"]]
        prev_step = int(prev_state.get("step", 0))
        if last_date and as_of_date < last_date:
            raise ValueError(
                f"portfolio state date regression refused: as_of_date={as_of_date} < last_date={last_date} "
                "(use --dry-run-state or a separate state file for historical replays)"
            )
        if as_of_date == last_date:
            # Idempotent re-run on the same trading date: keep step and prev_weights before today
            same_day_rerun = True
            step = prev_step
            active_slot = step % period
            prev_eff = prev_state.get("prev_effective_weights")
            if prev_eff is not None:
                prev_weights = {str(k): float(v) for k, v in prev_eff.items()}
            if fresh_picks:
                tranches[active_slot] = list(fresh_picks)
        else:
            same_day_rerun = False
            step = prev_step + 1
            active_slot = step % period
            if fresh_picks:
                tranches[active_slot] = list(fresh_picks)

    target_weights = _aggregate_tranche_weights(tranches, timing.target_exposure)

    # Build lookup metadata from candidates + tranche history
    meta_map: dict[str, dict[str, Any]] = {}
    for tr in tranches:
        for item in tr:
            meta_map[str(item["symbol"])] = item

    # Target weights DataFrame
    tranche_counts: dict[str, int] = {}
    for tr in tranches:
        for item in tr:
            s = str(item["symbol"])
            tranche_counts[s] = tranche_counts.get(s, 0) + 1

    target_rows: list[dict[str, Any]] = []
    for sym, w in sorted(target_weights.items(), key=lambda kv: (-kv[1], kv[0])):
        meta = meta_map.get(sym, {})
        target_rows.append(
            {
                "as_of_date": as_of_date,
                "symbol": sym,
                "best_group": meta.get("best_group", ""),
                "target_weight": round(w, 6),
                "tranche_count": int(tranche_counts.get(sym, 0)),
                "last_price": meta.get("last_price", np.nan),
                "expected_return": meta.get("expected_return", np.nan),
            }
        )
    target_df = pd.DataFrame(
        target_rows,
        columns=["as_of_date", "symbol", "best_group", "target_weight", "tranche_count", "last_price", "expected_return"],
    )

    # Rebalance orders DataFrame (exact diff vs prev_weights)
    all_syms = sorted(set(prev_weights) | set(target_weights))
    order_rows: list[dict[str, Any]] = []
    buy_turn = 0.0
    sell_turn = 0.0
    for sym in all_syms:
        pw = float(prev_weights.get(sym, 0.0))
        tw = float(target_weights.get(sym, 0.0))
        delta = tw - pw
        if delta > 1e-6:
            action = "BUY"
            buy_turn += delta
        elif delta < -1e-6:
            action = "SELL"
            sell_turn += -delta
        else:
            action = "HOLD"
        meta = meta_map.get(sym, {})
        order_rows.append(
            {
                "as_of_date": as_of_date,
                "symbol": sym,
                "best_group": meta.get("best_group", ""),
                "action": action,
                "prev_weight": round(pw, 6),
                "target_weight": round(tw, 6),
                "delta_weight": round(delta, 6),
            }
        )
    order_df = pd.DataFrame(
        order_rows,
        columns=["as_of_date", "symbol", "best_group", "action", "prev_weight", "target_weight", "delta_weight"],
    )
    if not order_df.empty:
        action_rank = {"SELL": 0, "BUY": 1, "HOLD": 2}
        order_df = order_df.assign(_r=order_df["action"].map(action_rank)).sort_values(
            ["_r", "delta_weight", "symbol"], ascending=[True, True, True]
        ).drop(columns=["_r"]).reset_index(drop=True)

    one_way_turn = 0.5 * (buy_turn + sell_turn)
    new_state = {
        "schema_version": 1,
        "as_of_date": as_of_date,
        "step": step,
        "active_slot": active_slot,
        "rebalance_period": period,
        "target_exposure": round(float(timing.target_exposure), 4),
        "timing": timing.to_dict(),
        "prev_effective_weights": {k: round(v, 6) for k, v in prev_weights.items()},
        "effective_weights": {k: round(v, 6) for k, v in target_weights.items()},
        "tranches": tranches,
    }
    portfolio_summary = {
        "as_of_date": as_of_date,
        "step": step,
        "active_slot": active_slot,
        "rebalance_period": period,
        "same_day_rerun": same_day_rerun,
        "timing_mode": timing.timing_mode,
        "target_exposure": round(float(timing.target_exposure), 4),
        "cash_weight": round(max(0.0, 1.0 - sum(target_weights.values())), 4),
        "n_target_holdings": len(target_weights),
        "n_buy_orders": int((order_df["action"] == "BUY").sum()) if not order_df.empty else 0,
        "n_sell_orders": int((order_df["action"] == "SELL").sum()) if not order_df.empty else 0,
        "est_buy_turnover": round(buy_turn, 6),
        "est_sell_turnover": round(sell_turn, 6),
        "est_one_way_turnover": round(one_way_turn, 6),
    }
    return new_state, target_df, order_df, portfolio_summary
