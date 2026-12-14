from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESEARCH_DIR = PROJECT_ROOT / "scripts" / "holding_research"
if str(RESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(RESEARCH_DIR))

from backtest_engine import (  # noqa: E402
    DailySignalBook,
    MarketDataStore,
    _vol_to_hold_days,
    run_adaptive_backtest,
    run_fixed_period_backtest,
)
from timesfm_stable_v1.finetuning import (  # noqa: E402
    AdapterWeights,
    BASE_MODE_LAST_OBSERVED,
    LinearAdapter,
    TARGET_MODE_RETURN,
)


def _make_bar(date: str, symbol: str, o: float, h: float, l: float, c: float, *, one_line_up: bool = False) -> dict:
    return {
        "date": date,
        "symbol": symbol,
        "open": o,
        "high": h,
        "low": l,
        "close": c,
        "volume": 10000.0,
        "one_line_up": one_line_up,
        "one_line_down": False,
        "open_lim_up": one_line_up,
        "open_lim_down": False,
    }


def _make_signal(date: str, symbol: str, grp: str, er: float, lp: float) -> dict:
    return {
        "date": date,
        "last_history_date": date,
        "symbol": symbol,
        "best_group": grp,
        "last_price": lp,
        "expected_return": er,
        "final_score": er / 10.0,
        "trade_score": 0.5,
        "recent20_avg_ret": 0.5,
    }


class HoldingResearchTests(unittest.TestCase):
    def test_fixed_period_topup_blocks_limit_up_already_held_stock(self) -> None:
        # Day 0: buy 600001 (50%) and 600002 (50%).
        # Day 1 (rebalance T=1): 600002 doubles while 600001 is locked at one-line limit-up -> 600001 is underweight,
        # so rebalance wants to top up 600001, which MUST be blocked by can_buy().
        dates = ["2026-01-05", "2026-01-06", "2026-01-07"]
        bars = [
            _make_bar(dates[0], "600001", 10.0, 10.0, 10.0, 10.0),
            _make_bar(dates[0], "600002", 10.0, 10.0, 10.0, 10.0),
            _make_bar(dates[1], "600001", 11.0, 11.0, 11.0, 11.0, one_line_up=True),
            _make_bar(dates[1], "600002", 20.0, 20.0, 20.0, 20.0),
            _make_bar(dates[2], "600001", 11.0, 11.0, 11.0, 11.0),
            _make_bar(dates[2], "600002", 20.0, 20.0, 20.0, 20.0),
        ]
        bench = pd.DataFrame({"date": dates, "strict55_ew_vol20_ann": [0.2, 0.2, 0.2]})
        sigs = pd.DataFrame(
            [
                _make_signal(dates[0], "600001", "g1", 3.0, 10.0),
                _make_signal(dates[0], "600002", "g2", 2.0, 10.0),
                _make_signal(dates[1], "600001", "g1", 3.0, 11.0),
                _make_signal(dates[1], "600002", "g2", 2.0, 20.0),
            ]
        )
        market = MarketDataStore(pd.DataFrame(bars), bench, min_date=dates[0])
        book = DailySignalBook(sigs)
        res = run_fixed_period_backtest(
            "test_topup_block", "p", market, book, top_k=2, period_T=1, mode="C2C", overlapping=False
        )
        self.assertGreaterEqual(res.blocked_counts["buy_limit_up"], 1)

    def test_vol_to_hold_days_nan_quantiles_return_neutral_5(self) -> None:
        dates = ["2026-01-05", "2026-01-06"]
        bars = [_make_bar(d, "600001", 10.0, 10.0, 10.0, 10.0) for d in dates]
        bench = pd.DataFrame({"date": dates, "strict55_ew_vol20_ann": [0.20, 0.20]})
        market = MarketDataStore(pd.DataFrame(bars), bench, min_date=dates[0])
        self.assertEqual(_vol_to_hold_days(market, dates[0], "q120_2_5_8"), 5)
        self.assertEqual(_vol_to_hold_days(market, dates[0], "q252_3_5_8"), 5)

    def test_triple_barrier_o2o_no_lookahead_when_signal_day_suspended(self) -> None:
        # Day 0 (sig=d0, exec=d1 open=10): buy 600001 at 10.0.
        # Day 1 (sig=d1): 600001 is suspended on d1 (no bar on d1? Wait: bought on d1 open, then suspended on d2,
        # and on d3 open crashes to 5.0 -> on sig_date=d2, 600001 has no bar on d2, so check_price must NOT peek at d3 open=5.0!)
        dates = ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09"]
        bars = [
            _make_bar(dates[0], "600001", 10.0, 10.0, 10.0, 10.0),
            _make_bar(dates[1], "600001", 10.0, 10.0, 10.0, 10.0),
            # dates[2]: 600001 suspended (missing bar), 600002 trades so dates[2] is in all_dates
            _make_bar(dates[2], "600002", 10.0, 10.0, 10.0, 10.0),
            # dates[3]: 600001 resumes at open=5.0 (-50%, would trigger -5% SL if leaked on dates[2]!)
            _make_bar(dates[3], "600001", 5.0, 5.0, 5.0, 5.0),
            _make_bar(dates[4], "600001", 5.0, 5.0, 5.0, 5.0),
            _make_bar(dates[4], "600002", 10.0, 10.0, 10.0, 10.0),
        ]
        bench = pd.DataFrame({"date": dates, "strict55_ew_vol20_ann": [0.2] * len(dates)})
        sigs = pd.DataFrame(
            [
                _make_signal(dates[0], "600001", "g1", 3.0, 10.0),
                _make_signal(dates[1], "600001", "g1", 3.0, 10.0),
                _make_signal(dates[2], "600002", "g2", 1.0, 10.0),
                _make_signal(dates[3], "600002", "g2", 2.0, 10.0),
            ]
        )
        market = MarketDataStore(pd.DataFrame(bars), bench, min_date=dates[0])
        book = DailySignalBook(sigs)
        res = run_adaptive_backtest(
            "test_o2o_no_leak",
            "p",
            market,
            book,
            strategy_type="triple_barrier",
            top_k=1,
            mode="O2O",
            params={"max_hold": 10, "tp": 0.20, "sl": -0.05},
        )
        # On sig_date=dates[2] (row index 2), 600001 must NOT be sold at dates[3] open because dates[2] had no bar!
        row_d2 = res.daily_df[res.daily_df["date"] == dates[2]].iloc[0]
        self.assertEqual(float(row_d2["sell_turnover"]), 0.0)
        # On sig_date=dates[3], dates[3] close=5.0 IS known, so it exits at dates[4] open.
        row_d3 = res.daily_df[res.daily_df["date"] == dates[3]].iloc[0]
        self.assertGreater(float(row_d3["sell_turnover"]), 0.0)

    def test_cache_signals_respects_return_target_mode_and_empty_dates(self) -> None:
        from cache_signals import compute_h1_signals_for_pool

        dates = pd.date_range("2025-10-01", periods=40, freq="B").strftime("%Y-%m-%d").to_numpy()
        closes = np.full(40, 100.0, dtype=np.float32)
        ohlcv = np.column_stack([closes, closes, closes, closes, np.full(40, 1000.0, dtype=np.float32)])
        sym_hist = {"600519": {"dates": dates, "close": closes, "ohlcv": ohlcv}}

        # Adapter with target_mode='return' and constant intercept=+0.05 (+5% -> +5.0 RMB on 100 RMB stock)
        weights = AdapterWeights(
            coef=np.array([0.0, 0.05], dtype=np.float32),
            mean=np.array([0.0], dtype=np.float32),
            scale=np.array([1.0], dtype=np.float32),
            feature_names=["base_pred"],
            context_len=30,
            horizon_len=1,
            target_mode=TARGET_MODE_RETURN,
            base_mode=BASE_MODE_LAST_OBSERVED,
        )
        entry = SimpleNamespace(
            seed="600519",
            best_group="g1",
            adapter_context_len=30,
            trade_score=0.5,
            recent20_avg_ret=0.5,
            recent60_avg_ret=0.5,
            cum_ret=1.0,
            hitrate=55.0,
        )
        pool_info = {
            "entries": [entry],
            "group_symbols": {"g1": ["600519"]},
            "unique_symbols": ["600519"],
            "adapters": {"g1": LinearAdapter(weights)},
        }
        # Include an early date with insufficient history (empty day) + a valid date
        out = compute_h1_signals_for_pool("test", pool_info, sym_hist, ["2025-10-05", str(dates[-1])])
        self.assertEqual(len(out), 1)
        self.assertAlmostEqual(float(out["predicted_price"].iloc[0]), 105.0, places=3)
        self.assertAlmostEqual(float(out["expected_return"].iloc[0]), 5.0, places=3)


if __name__ == "__main__":
    unittest.main()
