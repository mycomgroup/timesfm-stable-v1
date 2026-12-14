#!/usr/bin/env python3
"""Exact portfolio backtest engine for C2C and O2O holding-period & adaptive strategies.

Key guarantees:
- Zero lookahead: decisions on signal date `t` use only signals/prices/vol/MA20 up to `t` close.
- Exact cash + share accounting with asymmetric A-share transaction costs:
  buy = 0.08% (commission + slippage), sell = 0.13% (stamp duty + commission + slippage).
- Real A-share tradability constraints:
  * Suspension (missing valid bar on execution date): skip buy; forced hold on sell.
  * Limit-up (C2C: one-line limit-up; O2O: one-line limit-up OR open at limit-up): skip buy, backfill next eligible candidate.
  * Limit-down (C2C: one-line limit-down; O2O: one-line limit-down OR open at limit-down): forced hold on sell.
- Tracks exact blocked trade counts, daily one-way turnover, and actual holding days.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "app") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "app"))

from timesfm_stable_v1.scoring import score_predictions

BUY_COST_RATE = 0.0008
SELL_COST_RATE = 0.0013

SPLIT_VAL_END = "2026-03-10"
SPLIT_BLIND_START = "2026-03-11"


@dataclass
class PositionLot:
    symbol: str
    group: str
    shares: float
    entry_price: float
    entry_idx: int
    last_mark_price: float
    target_hold: int | None = None
    days_held: int = 0


@dataclass
class BacktestResult:
    name: str
    pool: str
    mode: str  # "C2C" or "O2O"
    daily_df: pd.DataFrame
    metrics: dict[str, Any]
    blocked_counts: dict[str, int]
    blocked_counts_blind: dict[str, int] = field(default_factory=dict)


class MarketDataStore:
    """Fast O(1) lookup store for daily OHLCV, tradability flags, and benchmarks."""

    def __init__(
        self,
        market_df: pd.DataFrame,
        bench_df: pd.DataFrame,
        max_signal_date: str | None = None,
        min_date: str = "2026-01-05",
    ) -> None:
        self.all_dates = sorted(market_df[market_df["date"] >= min_date]["date"].unique())
        if max_signal_date is not None:
            self.signal_dates = [d for d in self.all_dates[:-1] if d <= max_signal_date]
        else:
            self.signal_dates = self.all_dates[:-1]
        self.date_to_idx = {d: i for i, d in enumerate(self.all_dates)}

        # Keyed by (date, symbol) -> dict of fields
        self.bars: dict[tuple[str, str], dict[str, Any]] = {}
        sub = market_df[market_df["date"] >= min_date]
        for row in sub.itertuples(index=False):
            self.bars[(row.date, row.symbol)] = {
                "open": float(row.open),
                "high": float(row.high),
                "low": float(row.low),
                "close": float(row.close),
                "volume": float(row.volume),
                "one_line_up": bool(row.one_line_up),
                "one_line_down": bool(row.one_line_down),
                "open_lim_up": bool(row.open_lim_up),
                "open_lim_down": bool(row.open_lim_down),
            }

        self.bench = bench_df.set_index("date").sort_index()
        # Precompute trailing 120d and 252d rolling quantiles of strict55_ew_vol20_ann (strictly causal <= t)
        vol = self.bench["strict55_ew_vol20_ann"]
        self.bench["vol20_q33_120"] = vol.rolling(120, min_periods=40).quantile(1 / 3)
        self.bench["vol20_q67_120"] = vol.rolling(120, min_periods=40).quantile(2 / 3)
        self.bench["vol20_q33_252"] = vol.rolling(252, min_periods=60).quantile(1 / 3)
        self.bench["vol20_q67_252"] = vol.rolling(252, min_periods=60).quantile(2 / 3)

    def get_bar(self, date: str, symbol: str) -> dict[str, Any] | None:
        return self.bars.get((date, symbol))

    def can_buy(self, exec_date: str, symbol: str, mode: str) -> tuple[bool, str | None]:
        bar = self.get_bar(exec_date, symbol)
        if bar is None:
            return False, "buy_suspended"
        if mode == "C2C":
            if bar["one_line_up"]:
                return False, "buy_limit_up"
        else:
            if bar["one_line_up"] or bar["open_lim_up"]:
                return False, "buy_limit_up"
        return True, None

    def can_sell(self, exec_date: str, symbol: str, mode: str) -> tuple[bool, str | None]:
        bar = self.get_bar(exec_date, symbol)
        if bar is None:
            return False, "sell_suspended"
        if mode == "C2C":
            if bar["one_line_down"]:
                return False, "sell_limit_down"
        else:
            if bar["one_line_down"] or bar["open_lim_down"]:
                return False, "sell_limit_down"
        return True, None

    def exec_price(self, exec_date: str, symbol: str, mode: str) -> float | None:
        bar = self.get_bar(exec_date, symbol)
        if bar is None:
            return None
        return bar["close"] if mode == "C2C" else bar["open"]

    def mark_price(self, t_idx: int, symbol: str, mode: str, fallback: float) -> float:
        """End-of-step valuation price for signal step `t_idx`."""
        if mode == "C2C":
            next_date = self.all_dates[t_idx + 1]
            bar = self.get_bar(next_date, symbol)
            return bar["close"] if bar is not None else fallback
        else:
            # O2O: bought at open(d_{t+1}); marked to open(d_{t+2}) if exists, else close(d_{t+1}) on last day
            if t_idx + 2 < len(self.all_dates):
                next_exec_date = self.all_dates[t_idx + 2]
                bar = self.get_bar(next_exec_date, symbol)
                if bar is not None:
                    return bar["open"]
                # Fallback to d_{t+1} close if suspended on d_{t+2}
                bar_prev = self.get_bar(self.all_dates[t_idx + 1], symbol)
                return bar_prev["close"] if bar_prev is not None else fallback
            else:
                last_date = self.all_dates[t_idx + 1]
                bar = self.get_bar(last_date, symbol)
                return bar["close"] if bar is not None else fallback


class DailySignalBook:
    """Pre-indexed daily ranked universe & positive buy pool, supporting C1 ablations."""

    def __init__(
        self,
        signals_df: pd.DataFrame,
        min_price: float | None = None,
        exp_ret_transform: str = "raw",  # "raw", "group_zscore", "clip_5", "clip_3"
    ) -> None:
        self.by_date: dict[str, dict[str, Any]] = {}
        df = signals_df.copy()
        # Keep only fresh signals where stock actually traded on signal date
        df = df[df["last_history_date"] == df["date"]].copy()

        if min_price is not None:
            df = df[df["last_price"] >= float(min_price)].copy()

        for date, g in df.groupby("date", sort=True):
            day = g.copy()
            day["raw_expected_return"] = day["expected_return"].astype(float)

            if exp_ret_transform == "group_zscore":
                grp_mean = day.groupby("best_group")["raw_expected_return"].transform("mean")
                grp_std = day.groupby("best_group")["raw_expected_return"].transform("std").fillna(0.0)
                day["expected_return"] = np.where(grp_std > 1e-8, (day["raw_expected_return"] - grp_mean) / grp_std, 0.0)
                day = score_predictions(day)
            elif exp_ret_transform == "clip_5":
                day["expected_return"] = day["raw_expected_return"].clip(-5.0, 5.0)
                day = score_predictions(day)
            elif exp_ret_transform == "clip_3":
                day["expected_return"] = day["raw_expected_return"].clip(-3.0, 3.0)
                day = score_predictions(day)
            elif min_price is not None:
                # Re-score cleanly after low-price removal
                day = score_predictions(day)

            # Deduplicate by symbol exactly like select_top_candidates
            ranked_all = (
                day.sort_values(
                    by=["final_score", "expected_return", "trade_score", "recent20_avg_ret"],
                    ascending=[False, False, False, False],
                )
                .drop_duplicates(subset=["symbol"], keep="first")
                .reset_index(drop=True)
            )
            ranked_all["rank"] = np.arange(1, len(ranked_all) + 1)

            rank_map = dict(zip(ranked_all["symbol"], ranked_all["rank"]))
            exp_ret_map = dict(zip(ranked_all["symbol"], ranked_all["raw_expected_return"]))
            group_map = dict(zip(ranked_all["symbol"], ranked_all["best_group"]))

            # Positive buy pool (strictly raw_expected_return > 0, fallback to all if empty)
            pos = ranked_all[ranked_all["raw_expected_return"] > 0.0]
            buy_pool_df = pos if not pos.empty else ranked_all
            buy_pool = list(
                zip(
                    buy_pool_df["symbol"].tolist(),
                    buy_pool_df["best_group"].tolist(),
                    buy_pool_df["rank"].tolist(),
                    buy_pool_df["raw_expected_return"].tolist(),
                )
            )

            self.by_date[str(date)] = {
                "rank_map": rank_map,
                "exp_ret_map": exp_ret_map,
                "group_map": group_map,
                "buy_pool": buy_pool,
            }


def _select_candidates(
    buy_pool: list[tuple[str, str, int, float]],
    n_needed: int,
    exclude_symbols: set[str],
    existing_group_counts: dict[str, int],
    max_per_group: int | None,
    market: MarketDataStore,
    exec_date: str,
    mode: str,
    blocked_counts: dict[str, int],
    max_rank: int | None = None,
) -> list[tuple[str, str]]:
    """Pick up to `n_needed` tradable candidates respecting group cap & optional max_rank."""
    chosen: list[tuple[str, str]] = []
    if n_needed <= 0:
        return chosen
    g_counts = dict(existing_group_counts)

    for sym, grp, rk, _er in buy_pool:
        if len(chosen) >= n_needed:
            break
        if sym in exclude_symbols:
            continue
        if max_rank is not None and rk > max_rank:
            break
        if max_per_group is not None and g_counts.get(grp, 0) >= max_per_group:
            continue
        ok, reason = market.can_buy(exec_date, sym, mode)
        if not ok:
            if reason:
                blocked_counts[reason] = blocked_counts.get(reason, 0) + 1
            continue
        chosen.append((sym, grp))
        g_counts[grp] = g_counts.get(grp, 0) + 1
        exclude_symbols = exclude_symbols | {sym}
    return chosen


def _get_target_exposure(
    market: MarketDataStore,
    signal_date: str,
    timing_index: str | None,
    below_ma20_exposure: float,
) -> float:
    if not timing_index:
        return 1.0
    if signal_date not in market.bench.index:
        return 1.0
    col = f"{timing_index}_above_ma20"
    if col not in market.bench.columns:
        return 1.0
    val = market.bench.loc[signal_date, col]
    if pd.isna(val):
        # For indices missing 04-20 (index_market ends 04-17), forward-fill last known MA20 state strictly <= signal_date
        prior = market.bench.loc[:signal_date, col].dropna()
        if prior.empty:
            return 1.0
        val = prior.iloc[-1]
    return 1.0 if bool(val) else float(below_ma20_exposure)


def _compute_metrics(daily_df: pd.DataFrame, completed_holds: list[int], active_holds: list[int]) -> dict[str, Any]:
    def _period_stats(sub: pd.DataFrame) -> dict[str, float]:
        if sub.empty:
            return {"gross_ret": 0.0, "net_ret": 0.0, "max_dd": 0.0, "sharpe": 0.0}
        g_nav = (1.0 + sub["gross_ret"]).cumprod()
        n_nav = (1.0 + sub["net_ret"]).cumprod()
        gross_ret = float(g_nav.iloc[-1] - 1.0)
        net_ret = float(n_nav.iloc[-1] - 1.0)
        peak = n_nav.cummax()
        dd = n_nav / peak - 1.0
        max_dd = float(dd.min())
        std = float(sub["net_ret"].std(ddof=1)) if len(sub) > 1 else 0.0
        sharpe = float(sub["net_ret"].mean() / std * np.sqrt(252.0)) if std > 1e-12 else 0.0
        return {"gross_ret": gross_ret, "net_ret": net_ret, "max_dd": max_dd, "sharpe": sharpe}

    full = _period_stats(daily_df)
    val = _period_stats(daily_df[daily_df["date"] <= SPLIT_VAL_END])
    blind = _period_stats(daily_df[daily_df["date"] >= SPLIT_BLIND_START])
    blind_early = _period_stats(daily_df[(daily_df["date"] >= SPLIT_BLIND_START) & (daily_df["date"] <= "2026-04-20")])
    blind_new = _period_stats(daily_df[daily_df["date"] >= "2026-04-21"])

    # Monthly net returns
    daily_df = daily_df.copy()
    daily_df["month"] = daily_df["date"].str.slice(0, 7)
    monthly = {}
    for m, grp in daily_df.groupby("month"):
        monthly[f"m_{m}"] = float((1.0 + grp["net_ret"]).prod() - 1.0)

    # Steady-state daily one-way turnover (exclude initial day-0 cash deployment)
    steady = daily_df.iloc[1:] if len(daily_df) > 1 else daily_df
    avg_daily_turnover = float(steady["one_way_turnover"].mean())

    all_holds = completed_holds + active_holds
    avg_hold_days = float(np.mean(all_holds)) if all_holds else 0.0
    avg_exposure = float(daily_df["equity_exposure"].mean())

    out = {
        "full_gross_ret": full["gross_ret"],
        "full_net_ret": full["net_ret"],
        "full_max_dd": full["max_dd"],
        "full_sharpe": full["sharpe"],
        "avg_daily_turnover": avg_daily_turnover,
        "avg_hold_days": avg_hold_days,
        "avg_exposure": avg_exposure,
        "val_gross_ret": val["gross_ret"],
        "val_net_ret": val["net_ret"],
        "blind_gross_ret": blind["gross_ret"],
        "blind_net_ret": blind["net_ret"],
        "blind_max_dd": blind["max_dd"],
        "blind_sharpe": blind["sharpe"],
        "blind_early_net_ret": blind_early["net_ret"],
        "blind_new_gross_ret": blind_new["gross_ret"],
        "blind_new_net_ret": blind_new["net_ret"],
        "blind_new_max_dd": blind_new["max_dd"],
        "blind_new_sharpe": blind_new["sharpe"],
    }
    out.update(monthly)
    return out


def run_fixed_period_backtest(
    name: str,
    pool: str,
    market: MarketDataStore,
    signals: DailySignalBook,
    top_k: int,
    period_T: int,
    max_per_group: int | None = None,
    mode: str = "C2C",
    overlapping: bool = True,
    offset: int = 0,
    timing_index: str | None = None,
    below_ma20_exposure: float = 1.0,
    buy_cost_rate: float = BUY_COST_RATE,
    sell_cost_rate: float = SELL_COST_RATE,
    custom_exposure_map: dict[str, float] | None = None,
    signal_lag: int = 0,
) -> BacktestResult:
    """Fixed rebalance period T with either Overlapping Tranches (1/T daily) or Single-Start offset."""
    n_tranches = period_T if overlapping else 1
    # Each tranche maintains its own cash & lots; trades are netted across tranches daily before fees!
    tranche_cash = [1.0 / n_tranches for _ in range(n_tranches)]
    tranche_lots: list[dict[str, PositionLot]] = [{} for _ in range(n_tranches)]

    blocked_counts = {
        "buy_limit_up": 0,
        "buy_suspended": 0,
        "sell_limit_down": 0,
        "sell_suspended": 0,
    }
    blocked_pre_blind: dict[str, int] | None = None
    completed_holds: list[int] = []
    daily_rows: list[dict[str, Any]] = []

    has_timing = (timing_index is not None) or (custom_exposure_map is not None)

    for t_idx, sig_date in enumerate(market.signal_dates):
        if blocked_pre_blind is None and sig_date >= SPLIT_BLIND_START:
            blocked_pre_blind = dict(blocked_counts)
        exec_date = sig_date if mode == "C2C" else market.all_dates[t_idx + 1]
        eff_sig_date = market.signal_dates[max(0, t_idx - signal_lag)] if signal_lag > 0 else sig_date
        sig_info = signals.by_date[eff_sig_date]
        if custom_exposure_map is not None:
            target_exp = float(custom_exposure_map.get(eff_sig_date, 1.0))
        else:
            target_exp = _get_target_exposure(market, eff_sig_date, timing_index, below_ma20_exposure)

        # 1. Mark all existing lots to execution price and compute pre-trade portfolio shares & NAV
        pre_shares_total: dict[str, float] = {}
        v_pre = sum(tranche_cash)
        for tr_idx in range(n_tranches):
            for sym, lot in tranche_lots[tr_idx].items():
                p_ex = market.exec_price(exec_date, sym, mode)
                if p_ex is not None:
                    lot.last_mark_price = p_ex
                v_pre += lot.shares * lot.last_mark_price
                pre_shares_total[sym] = pre_shares_total.get(sym, 0.0) + lot.shares

        # 2. Decide per-tranche rebalance actions
        for tr_idx in range(n_tranches):
            # Advance holding days for existing lots
            for lot in tranche_lots[tr_idx].values():
                lot.days_held += 1

            if overlapping:
                is_rebal = (t_idx == 0) or (t_idx % period_T == tr_idx)
            else:
                is_rebal = (t_idx == 0) or (t_idx % period_T == offset)

            tr_val = tranche_cash[tr_idx] + sum(l.shares * l.last_mark_price for l in tranche_lots[tr_idx].values())

            if is_rebal:
                # Determine desired Top-K stocks for this tranche
                desired_list: list[tuple[str, str]] = []
                if target_exp > 0:
                    # First check which stocks from buy_pool are either already held or buyable
                    g_counts: dict[str, int] = {}
                    seen: set[str] = set()
                    for sym, grp, _rk, _er in sig_info["buy_pool"]:
                        if len(desired_list) >= top_k:
                            break
                        if sym in seen:
                            continue
                        if max_per_group is not None and g_counts.get(grp, 0) >= max_per_group:
                            continue
                        if sym not in tranche_lots[tr_idx]:
                            ok, reason = market.can_buy(exec_date, sym, mode)
                            if not ok:
                                if reason:
                                    blocked_counts[reason] += 1
                                continue
                        desired_list.append((sym, grp))
                        seen.add(sym)
                        g_counts[grp] = g_counts.get(grp, 0) + 1

                desired_syms = {s for s, _ in desired_list}
                desired_grp_map = dict(desired_list)

                # Sell stocks not in desired_syms (if tradable)
                for sym in list(tranche_lots[tr_idx].keys()):
                    if sym not in desired_syms:
                        ok, reason = market.can_sell(exec_date, sym, mode)
                        if not ok:
                            if reason:
                                blocked_counts[reason] += 1
                            continue
                        lot = tranche_lots[tr_idx].pop(sym)
                        tranche_cash[tr_idx] += lot.shares * lot.last_mark_price
                        completed_holds.append(lot.days_held)

                # Recompute target value per desired stock (respecting target_exp and any frozen lots)
                frozen_val = sum(l.shares * l.last_mark_price for s, l in tranche_lots[tr_idx].items() if s not in desired_syms)
                equity_budget = max(0.0, tr_val * target_exp - frozen_val)
                if desired_list and equity_budget > 0:
                    target_per_stock = equity_budget / len(desired_list)
                    # First trim overweight kept positions (if sellable)
                    for sym, _grp in desired_list:
                        if sym in tranche_lots[tr_idx]:
                            lot = tranche_lots[tr_idx][sym]
                            cur_val = lot.shares * lot.last_mark_price
                            if cur_val > target_per_stock + 1e-12:
                                ok, reason = market.can_sell(exec_date, sym, mode)
                                if not ok:
                                    if reason:
                                        blocked_counts[reason] += 1
                                    continue
                                trim_val = cur_val - target_per_stock
                                lot.shares -= trim_val / lot.last_mark_price
                                tranche_cash[tr_idx] += trim_val
                    # Then buy new / top-up underweight positions
                    needed_buys = []
                    for sym, grp in desired_list:
                        already_held = sym in tranche_lots[tr_idx]
                        cur_val = tranche_lots[tr_idx][sym].shares * tranche_lots[tr_idx][sym].last_mark_price if already_held else 0.0
                        diff = target_per_stock - cur_val
                        if diff > 1e-12:
                            if already_held:
                                ok, reason = market.can_buy(exec_date, sym, mode)
                                if not ok:
                                    if reason:
                                        blocked_counts[reason] += 1
                                    continue
                            needed_buys.append((sym, grp, diff))
                    total_need = sum(d for _, _, d in needed_buys)
                    scale = min(1.0, tranche_cash[tr_idx] / total_need) if total_need > 1e-12 else 0.0
                    for sym, grp, diff in needed_buys:
                        buy_amt = diff * scale
                        if buy_amt <= 1e-12:
                            continue
                        p_ex = market.exec_price(exec_date, sym, mode)
                        if p_ex is None:
                            continue
                        if sym in tranche_lots[tr_idx]:
                            tranche_lots[tr_idx][sym].shares += buy_amt / p_ex
                        else:
                            tranche_lots[tr_idx][sym] = PositionLot(
                                symbol=sym,
                                group=grp,
                                shares=buy_amt / p_ex,
                                entry_price=p_ex,
                                entry_idx=t_idx,
                                last_mark_price=p_ex,
                                days_held=0,
                            )
                        tranche_cash[tr_idx] -= buy_amt
            elif has_timing:
                # Non-rebalance day, but check if market timing forces exposure cut or re-entry
                cur_eq = sum(l.shares * l.last_mark_price for l in tranche_lots[tr_idx].values())
                desired_eq = tr_val * target_exp
                if cur_eq > desired_eq + 1e-6 * tr_val and cur_eq > 0:
                    # Proportionally trim sellable positions
                    cut_ratio = (cur_eq - desired_eq) / cur_eq
                    for sym in list(tranche_lots[tr_idx].keys()):
                        ok, reason = market.can_sell(exec_date, sym, mode)
                        if not ok:
                            if reason:
                                blocked_counts[reason] += 1
                            continue
                        lot = tranche_lots[tr_idx][sym]
                        sell_sh = lot.shares * cut_ratio
                        lot.shares -= sell_sh
                        tranche_cash[tr_idx] += sell_sh * lot.last_mark_price
                        if lot.shares <= 1e-12:
                            tranche_lots[tr_idx].pop(sym)
                            completed_holds.append(lot.days_held)
                elif desired_eq > cur_eq + 1e-6 * tr_val and tranche_cash[tr_idx] > 1e-9:
                    # Re-deploy cash into current holdings (or top_k if empty)
                    if tranche_lots[tr_idx]:
                        buyable = [s for s in tranche_lots[tr_idx] if market.can_buy(exec_date, s, mode)[0]]
                        if buyable:
                            deploy = min(tranche_cash[tr_idx], desired_eq - cur_eq)
                            per_s = deploy / len(buyable)
                            for s in buyable:
                                lot = tranche_lots[tr_idx][s]
                                lot.shares += per_s / lot.last_mark_price
                                tranche_cash[tr_idx] -= per_s
                    else:
                        # Tranche was 100% cash (from 0% timing), buy fresh Top-K
                        chosen = _select_candidates(
                            sig_info["buy_pool"], top_k, set(), {}, max_per_group, market, exec_date, mode, blocked_counts
                        )
                        if chosen:
                            deploy = min(tranche_cash[tr_idx], desired_eq)
                            per_s = deploy / len(chosen)
                            for sym, grp in chosen:
                                p_ex = market.exec_price(exec_date, sym, mode)
                                if p_ex:
                                    tranche_lots[tr_idx][sym] = PositionLot(sym, grp, per_s / p_ex, p_ex, t_idx, p_ex, days_held=0)
                                    tranche_cash[tr_idx] -= per_s

        # 3. Net trades across all tranches for exact single-account transaction cost
        post_shares_total: dict[str, float] = {}
        price_lookup: dict[str, float] = {}
        for tr_idx in range(n_tranches):
            for sym, lot in tranche_lots[tr_idx].items():
                post_shares_total[sym] = post_shares_total.get(sym, 0.0) + lot.shares
                price_lookup[sym] = lot.last_mark_price
        for sym in pre_shares_total:
            if sym not in price_lookup:
                p_ex = market.exec_price(exec_date, sym, mode)
                price_lookup[sym] = p_ex if p_ex is not None else 0.0

        buy_val = 0.0
        sell_val = 0.0
        for sym in set(pre_shares_total) | set(post_shares_total):
            diff_sh = post_shares_total.get(sym, 0.0) - pre_shares_total.get(sym, 0.0)
            p = price_lookup.get(sym, 0.0)
            if diff_sh > 1e-12:
                buy_val += diff_sh * p
            elif diff_sh < -1e-12:
                sell_val += (-diff_sh) * p

        cost_val = buy_val * buy_cost_rate + sell_val * sell_cost_rate
        cost_ratio = cost_val / v_pre if v_pre > 0 else 0.0
        buy_turn = buy_val / v_pre if v_pre > 0 else 0.0
        sell_turn = sell_val / v_pre if v_pre > 0 else 0.0
        one_way_turn = 0.5 * (buy_turn + sell_turn)

        # Deduct transaction cost proportionally across tranches (exact compounding!)
        if cost_ratio > 0:
            shrink = 1.0 - cost_ratio
            for tr_idx in range(n_tranches):
                tranche_cash[tr_idx] *= shrink
                for lot in tranche_lots[tr_idx].values():
                    lot.shares *= shrink

        v_post = sum(tranche_cash) + sum(
            l.shares * l.last_mark_price for tr in tranche_lots for l in tr.values()
        )
        eq_post = sum(l.shares * l.last_mark_price for tr in tranche_lots for l in tr.values())
        equity_exposure = eq_post / v_post if v_post > 0 else 0.0

        # 4. Advance to end-of-step valuation
        v_end = sum(tranche_cash)
        for tr_idx in range(n_tranches):
            for sym, lot in tranche_lots[tr_idx].items():
                p_end = market.mark_price(t_idx, sym, mode, lot.last_mark_price)
                lot.last_mark_price = p_end
                v_end += lot.shares * p_end

        gross_ret = (v_end / v_post - 1.0) if v_post > 0 else 0.0
        net_ret = (v_end / v_pre - 1.0) if v_pre > 0 else 0.0

        daily_rows.append(
            {
                "date": sig_date,
                "exec_date": exec_date,
                "gross_ret": gross_ret,
                "net_ret": net_ret,
                "buy_turnover": buy_turn,
                "sell_turnover": sell_turn,
                "one_way_turnover": one_way_turn,
                "cost": cost_ratio,
                "equity_exposure": equity_exposure,
                "n_holdings": len(post_shares_total),
            }
        )

    active_holds = [lot.days_held + 1 for tr in tranche_lots for lot in tr.values()]
    daily_df = pd.DataFrame(daily_rows)
    metrics = _compute_metrics(daily_df, completed_holds, active_holds)
    pre_snap = blocked_pre_blind or {k: 0 for k in blocked_counts}
    blocked_blind = {k: blocked_counts[k] - pre_snap.get(k, 0) for k in blocked_counts}
    return BacktestResult(
        name=name,
        pool=pool,
        mode=mode,
        daily_df=daily_df,
        metrics=metrics,
        blocked_counts=blocked_counts,
        blocked_counts_blind=blocked_blind,
    )


def _vol_to_hold_days(market: MarketDataStore, signal_date: str, vol_scheme: str) -> int:
    if signal_date not in market.bench.index:
        return 5
    row = market.bench.loc[signal_date]
    v = float(row["strict55_ew_vol20_ann"])
    if np.isnan(v):
        return 5
    if vol_scheme == "abs_2_4_7":
        return 2 if v > 0.25 else (4 if v >= 0.15 else 7)
    if vol_scheme == "abs_3_5_8":
        return 3 if v > 0.25 else (5 if v >= 0.15 else 8)
    if vol_scheme == "q120_2_5_8":
        q33, q67 = float(row["vol20_q33_120"]), float(row["vol20_q67_120"])
        if np.isnan(q33) or np.isnan(q67):
            return 5
        return 2 if v > q67 else (5 if v >= q33 else 8)
    if vol_scheme == "q252_3_5_8":
        q33, q67 = float(row["vol20_q33_252"]), float(row["vol20_q67_252"])
        if np.isnan(q33) or np.isnan(q67):
            return 5
        return 3 if v > q67 else (5 if v >= q33 else 8)
    raise ValueError(f"Unknown vol_scheme: {vol_scheme}")


def run_adaptive_backtest(
    name: str,
    pool: str,
    market: MarketDataStore,
    signals: DailySignalBook,
    strategy_type: str,  # "rank_buffer", "signal_decay", "vol_adaptive", "triple_barrier"
    top_k: int,
    max_per_group: int | None = 2,
    mode: str = "C2C",
    params: dict[str, Any] | None = None,
    timing_index: str | None = None,
    below_ma20_exposure: float = 1.0,
) -> BacktestResult:
    """Adaptive holding portfolio simulator (zero churn on retained positions)."""
    params = params or {}
    cash = 1.0
    lots: dict[str, PositionLot] = {}

    blocked_counts = {
        "buy_limit_up": 0,
        "buy_suspended": 0,
        "sell_limit_down": 0,
        "sell_suspended": 0,
    }
    blocked_pre_blind: dict[str, int] | None = None
    completed_holds: list[int] = []
    daily_rows: list[dict[str, Any]] = []
    last_known_close: dict[str, float] = {}

    for t_idx, sig_date in enumerate(market.signal_dates):
        if blocked_pre_blind is None and sig_date >= SPLIT_BLIND_START:
            blocked_pre_blind = dict(blocked_counts)
        exec_date = sig_date if mode == "C2C" else market.all_dates[t_idx + 1]
        sig_info = signals.by_date[sig_date]
        rank_map = sig_info["rank_map"]
        exp_ret_map = sig_info["exp_ret_map"]
        target_exp = _get_target_exposure(market, sig_date, timing_index, below_ma20_exposure)

        # 1. Update strictly causal close cache (date <= sig_date) and mark existing holdings to execution price
        pre_shares: dict[str, float] = {}
        v_pre = cash
        for sym, lot in lots.items():
            sb = market.get_bar(sig_date, sym)
            if sb is not None:
                last_known_close[sym] = sb["close"]
            lot.days_held += 1
            p_ex = market.exec_price(exec_date, sym, mode)
            if p_ex is not None:
                lot.last_mark_price = p_ex
            v_pre += lot.shares * lot.last_mark_price
            pre_shares[sym] = lot.shares

        # 2. Evaluate exit signals on currently held lots (strictly using data <= sig_date close!)
        to_sell: list[str] = []
        for sym, lot in lots.items():
            should_exit = False
            if strategy_type == "rank_buffer":
                k_out = int(params["k_out"])
                rk = rank_map.get(sym, 10**9)
                if rk > k_out:
                    should_exit = True
            elif strategy_type == "signal_decay":
                exit_thresh = float(params["exit_thresh"])  # in %
                max_hold = int(params["max_hold"])
                er = exp_ret_map.get(sym, None)
                if lot.days_held >= max_hold:
                    should_exit = True
                elif er is not None and er <= exit_thresh:
                    should_exit = True
            elif strategy_type == "vol_adaptive":
                tgt_h = lot.target_hold if lot.target_hold is not None else 5
                if lot.days_held >= tgt_h:
                    should_exit = True
            elif strategy_type == "triple_barrier":
                max_hold = int(params["max_hold"])
                tp = float(params["tp"])  # e.g. 0.06
                sl = float(params["sl"])  # e.g. -0.03
                # Check cumulative return strictly at signal date close!
                sig_bar = market.get_bar(sig_date, sym)
                check_price = sig_bar["close"] if sig_bar is not None else last_known_close.get(sym, lot.entry_price)
                cum_ret = check_price / lot.entry_price - 1.0 if lot.entry_price > 0 else 0.0
                if lot.days_held >= max_hold or cum_ret >= tp or cum_ret <= sl:
                    should_exit = True
            else:
                raise ValueError(f"Unknown strategy_type: {strategy_type}")

            if should_exit:
                to_sell.append(sym)

        # Execute allowed exits
        for sym in to_sell:
            ok, reason = market.can_sell(exec_date, sym, mode)
            if not ok:
                if reason:
                    blocked_counts[reason] += 1
                continue
            lot = lots.pop(sym)
            cash += lot.shares * lot.last_mark_price
            completed_holds.append(lot.days_held)

        # 3. Apply market timing exposure ceiling if needed
        cur_eq = sum(l.shares * l.last_mark_price for l in lots.values())
        desired_eq = v_pre * target_exp
        if cur_eq > desired_eq + 1e-6 * v_pre and cur_eq > 0:
            cut_ratio = (cur_eq - desired_eq) / cur_eq
            for sym in list(lots.keys()):
                ok, reason = market.can_sell(exec_date, sym, mode)
                if not ok:
                    if reason:
                        blocked_counts[reason] += 1
                    continue
                lot = lots[sym]
                sell_sh = lot.shares * cut_ratio
                lot.shares -= sell_sh
                cash += sell_sh * lot.last_mark_price
                if lot.shares <= 1e-12:
                    lots.pop(sym)
                    completed_holds.append(lot.days_held)
            cur_eq = sum(l.shares * l.last_mark_price for l in lots.values())

        # 4. Fill open slots up to top_k using available equity budget (zero churn on retained lots)
        n_free = max(0, top_k - len(lots))
        deploy_budget = min(cash, max(0.0, desired_eq - cur_eq))
        if n_free > 0 and deploy_budget > 1e-9:
            existing_g_counts: dict[str, int] = {}
            for lot in lots.values():
                existing_g_counts[lot.group] = existing_g_counts.get(lot.group, 0) + 1

            # For rank_buffer, strictly prefer top candidates (by pigeonhole, unheld top candidates are <= K_in unless blocked by group cap/limit-up)
            chosen = _select_candidates(
                sig_info["buy_pool"],
                n_free,
                set(lots.keys()),
                existing_g_counts,
                max_per_group,
                market,
                exec_date,
                mode,
                blocked_counts,
                max_rank=None,
            )
            if chosen:
                # Cap per-new-slot allocation to target_exp / top_k when partially filled, or deploy equally across chosen
                slot_cap = desired_eq / top_k
                alloc_per_new = min(deploy_budget / len(chosen), slot_cap * 1.25)
                if len(lots) == 0:
                    alloc_per_new = deploy_budget / len(chosen)
                new_hold_days = (
                    _vol_to_hold_days(market, sig_date, str(params["vol_scheme"]))
                    if strategy_type == "vol_adaptive"
                    else None
                )
                for sym, grp in chosen:
                    p_ex = market.exec_price(exec_date, sym, mode)
                    if p_ex is None:
                        continue
                    amt = min(alloc_per_new, cash)
                    if amt <= 1e-12:
                        break
                    lots[sym] = PositionLot(
                        symbol=sym,
                        group=grp,
                        shares=amt / p_ex,
                        entry_price=p_ex,
                        entry_idx=t_idx,
                        last_mark_price=p_ex,
                        target_hold=new_hold_days,
                        days_held=0,
                    )
                    cash -= amt
        elif target_exp > 0 and deploy_budget > 0.05 * v_pre and len(lots) > 0:
            # Re-deploying cash after market timing rose from 50% -> 100% into existing held stocks
            buyable = [s for s in lots if market.can_buy(exec_date, s, mode)[0]]
            if buyable:
                per_s = deploy_budget / len(buyable)
                for s in buyable:
                    lot = lots[s]
                    lot.shares += per_s / lot.last_mark_price
                    cash -= per_s

        # 5. Compute exact turnover & deduct asymmetric costs
        post_shares = {sym: lot.shares for sym, lot in lots.items()}
        buy_val = 0.0
        sell_val = 0.0
        for sym in set(pre_shares) | set(post_shares):
            diff_sh = post_shares.get(sym, 0.0) - pre_shares.get(sym, 0.0)
            p = lots[sym].last_mark_price if sym in lots else (market.exec_price(exec_date, sym, mode) or 0.0)
            if diff_sh > 1e-12:
                buy_val += diff_sh * p
            elif diff_sh < -1e-12:
                sell_val += (-diff_sh) * p

        cost_val = buy_val * BUY_COST_RATE + sell_val * SELL_COST_RATE
        cost_ratio = cost_val / v_pre if v_pre > 0 else 0.0
        buy_turn = buy_val / v_pre if v_pre > 0 else 0.0
        sell_turn = sell_val / v_pre if v_pre > 0 else 0.0
        one_way_turn = 0.5 * (buy_turn + sell_turn)

        if cost_ratio > 0:
            shrink = 1.0 - cost_ratio
            cash *= shrink
            for lot in lots.values():
                lot.shares *= shrink

        v_post = cash + sum(l.shares * l.last_mark_price for l in lots.values())
        eq_post = sum(l.shares * l.last_mark_price for l in lots.values())
        equity_exposure = eq_post / v_post if v_post > 0 else 0.0

        # 6. End-of-step valuation
        v_end = cash
        for sym, lot in lots.items():
            p_end = market.mark_price(t_idx, sym, mode, lot.last_mark_price)
            lot.last_mark_price = p_end
            v_end += lot.shares * p_end

        gross_ret = (v_end / v_post - 1.0) if v_post > 0 else 0.0
        net_ret = (v_end / v_pre - 1.0) if v_pre > 0 else 0.0

        daily_rows.append(
            {
                "date": sig_date,
                "exec_date": exec_date,
                "gross_ret": gross_ret,
                "net_ret": net_ret,
                "buy_turnover": buy_turn,
                "sell_turnover": sell_turn,
                "one_way_turnover": one_way_turn,
                "cost": cost_ratio,
                "equity_exposure": equity_exposure,
                "n_holdings": len(lots),
            }
        )

    active_holds = [lot.days_held + 1 for lot in lots.values()]
    daily_df = pd.DataFrame(daily_rows)
    metrics = _compute_metrics(daily_df, completed_holds, active_holds)
    pre_snap = blocked_pre_blind or {k: 0 for k in blocked_counts}
    blocked_blind = {k: blocked_counts[k] - pre_snap.get(k, 0) for k in blocked_counts}
    return BacktestResult(
        name=name,
        pool=pool,
        mode=mode,
        daily_df=daily_df,
        metrics=metrics,
        blocked_counts=blocked_counts,
        blocked_counts_blind=blocked_blind,
    )
