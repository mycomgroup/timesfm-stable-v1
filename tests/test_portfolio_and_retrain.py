from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from timesfm_stable_v1.config import build_runtime_config, load_production_config
from timesfm_stable_v1.portfolio import (
    compute_equal_weight_series,
    compute_timing_signal,
    load_portfolio_state,
    save_portfolio_state,
    update_tranche_portfolio,
)
from timesfm_stable_v1.retrain import _build_group_training_matrix
from timesfm_stable_v1.features import get_feature_names
from timesfm_stable_v1.scoring import score_predictions, select_top_candidates


class ScoringExtensionsTests(unittest.TestCase):
    def test_pure_signal_ignores_stale_group_metadata(self) -> None:
        df = pd.DataFrame(
            [
                {"symbol": "000001", "best_group": "g1", "expected_return": 3.0, "last_price": 10.0, "trade_score": -5.0, "recent20_avg_ret": -5.0, "avg_amount_20d": 1e8},
                {"symbol": "000002", "best_group": "g1", "expected_return": 2.0, "last_price": 4.0, "trade_score": 9.0, "recent20_avg_ret": 9.0, "avg_amount_20d": 1e8},
                {"symbol": "000003", "best_group": "g1", "expected_return": 1.8, "last_price": 12.0, "trade_score": 0.0, "recent20_avg_ret": 0.0, "avg_amount_20d": 1e8},
                {"symbol": "000004", "best_group": "g1", "expected_return": 1.5, "last_price": 15.0, "trade_score": 0.0, "recent20_avg_ret": 0.0, "avg_amount_20d": 1e8},
                {"symbol": "000005", "best_group": "g2", "expected_return": 1.2, "last_price": 20.0, "trade_score": 0.0, "recent20_avg_ret": 0.0, "avg_amount_20d": 3e7},
                {"symbol": "000006", "best_group": "g2", "expected_return": 1.0, "last_price": 22.0, "trade_score": 0.0, "recent20_avg_ret": 0.0, "avg_amount_20d": 8e7},
            ]
        )
        scored = score_predictions(df, ranking_mode="pure_signal")
        # 000001 must rank #1 despite negative stale trade_score
        self.assertEqual(scored.sort_values("final_score", ascending=False).iloc[0]["symbol"], "000001")

        # min_price=5.0 drops 000002; max_per_group=2 drops 000004 (3rd in g1); min_avg_amount_20d=5e7 drops 000005
        top = select_top_candidates(
            scored,
            top_k=5,
            min_price=5.0,
            max_per_group=2,
            min_avg_amount_20d=5e7,
        )
        self.assertEqual(top["symbol"].tolist(), ["000001", "000003", "000006"])


class PortfolioTimingAndTrancheTests(unittest.TestCase):
    def _make_series_df(self, closes: list[float]) -> pd.DataFrame:
        dates = pd.bdate_range("2026-01-05", periods=len(closes)).strftime("%Y-%m-%d").tolist()
        return pd.DataFrame({"date": dates, "close": closes})

    def test_blend50_ma20_three_regimes(self) -> None:
        up = self._make_series_df([100.0 + i for i in range(25)])
        down = self._make_series_df([150.0 - i for i in range(25)])

        sig_full = compute_timing_signal(timing_mode="blend50_ma20", as_of_date="2026-02-06", ew_df=up, index_df=up, ma_window=20)
        self.assertEqual(sig_full.target_exposure, 1.0)

        sig_half = compute_timing_signal(timing_mode="blend50_ma20", as_of_date="2026-02-06", ew_df=up, index_df=down, ma_window=20)
        self.assertEqual(sig_half.target_exposure, 0.5)

        sig_zero = compute_timing_signal(timing_mode="blend50_ma20", as_of_date="2026-02-06", ew_df=down, index_df=down, ma_window=20)
        self.assertEqual(sig_zero.target_exposure, 0.0)

    def test_tranche_rotation_idempotency_and_exposure_scaling(self) -> None:
        up = self._make_series_df([100.0 + i for i in range(25)])
        down = self._make_series_df([150.0 - i for i in range(25)])
        timing_full = compute_timing_signal(timing_mode="blend50_ma20", as_of_date="2026-05-01", ew_df=up, index_df=up, ma_window=20)
        timing_half = compute_timing_signal(timing_mode="blend50_ma20", as_of_date="2026-05-04", ew_df=up, index_df=down, ma_window=20)
        timing_zero = compute_timing_signal(timing_mode="blend50_ma20", as_of_date="2026-05-05", ew_df=down, index_df=down, ma_window=20)

        cands_day1 = pd.DataFrame(
            [
                {"symbol": "000001", "best_group": "g1", "expected_return": 2.0, "last_price": 10.0},
                {"symbol": "000002", "best_group": "g2", "expected_return": 1.5, "last_price": 12.0},
            ]
        )
        state1, tgt1, ord1, sum1 = update_tranche_portfolio(
            prev_state=None,
            as_of_date="2026-05-01",
            top_candidates=cands_day1,
            timing=timing_full,
            rebalance_period=4,
        )
        self.assertEqual(sum1["step"], 0)
        self.assertAlmostEqual(float(tgt1["target_weight"].sum()), 1.0, places=5)
        self.assertEqual(len(state1["tranches"]), 4)

        # Idempotent re-run on the SAME date must NOT advance step
        state1_dup, tgt1_dup, _, sum1_dup = update_tranche_portfolio(
            prev_state=state1,
            as_of_date="2026-05-01",
            top_candidates=cands_day1,
            timing=timing_full,
            rebalance_period=4,
        )
        self.assertEqual(sum1_dup["step"], 0)
        self.assertTrue(sum1_dup["same_day_rerun"])
        self.assertAlmostEqual(float(tgt1_dup["target_weight"].sum()), 1.0, places=5)

        # Next trading day with 50% exposure: rotates ONLY 1/4 slot to 000003 & 000004
        cands_day2 = pd.DataFrame(
            [
                {"symbol": "000003", "best_group": "g3", "expected_return": 2.5, "last_price": 15.0},
                {"symbol": "000004", "best_group": "g4", "expected_return": 2.1, "last_price": 18.0},
            ]
        )
        state2, tgt2, ord2, sum2 = update_tranche_portfolio(
            prev_state=state1_dup,
            as_of_date="2026-05-04",
            top_candidates=cands_day2,
            timing=timing_half,
            rebalance_period=4,
        )
        self.assertEqual(sum2["step"], 1)
        self.assertAlmostEqual(float(tgt2["target_weight"].sum()), 0.5, places=5)
        w_map = dict(zip(tgt2["symbol"], tgt2["target_weight"]))
        # 3 of 4 tranches hold {000001, 000002} -> each 0.5 * (3/4) / 2 = 0.1875
        # 1 of 4 tranches holds {000003, 000004} -> each 0.5 * (1/4) / 2 = 0.0625
        self.assertAlmostEqual(w_map["000001"], 0.1875, places=5)
        self.assertAlmostEqual(w_map["000003"], 0.0625, places=5)

        # Defensive 0% cash day: sells everything to 0 weight
        state3, tgt3, ord3, sum3 = update_tranche_portfolio(
            prev_state=state2,
            as_of_date="2026-05-05",
            top_candidates=cands_day2,
            timing=timing_zero,
            rebalance_period=4,
        )
        self.assertEqual(len(tgt3), 0)
        self.assertEqual(sum3["cash_weight"], 1.0)
        self.assertTrue((ord3["action"] == "SELL").all())

        # Persistence roundtrip
        with tempfile.TemporaryDirectory() as tmp:
            sp = Path(tmp) / "state.json"
            save_portfolio_state(sp, state3)
            reloaded = load_portfolio_state(sp)
            self.assertEqual(reloaded["step"], 2)
            self.assertEqual(reloaded["as_of_date"], "2026-05-05")

    def test_equal_weight_series_computation(self) -> None:
        dates = ["2026-01-05", "2026-01-06", "2026-01-07"]
        hist = {
            "000001": pd.Series([10.0, 11.0, 11.0], index=dates),
            "000002": pd.Series([20.0, 20.0, 22.0], index=dates),
        }
        ew = compute_equal_weight_series(hist)
        self.assertEqual(len(ew), 2)
        # Day 1 avg ret = (+10% + 0%)/2 = +5% -> 1050; Day 2 avg ret = (0% + 10%)/2 = +5% -> 1102.5
        self.assertAlmostEqual(float(ew["close"].iloc[0]), 1050.0, places=4)
        self.assertAlmostEqual(float(ew["close"].iloc[1]), 1102.5, places=4)


class ZeroLeakageRetrainTests(unittest.TestCase):
    def test_training_matrix_strictly_excludes_future_targets(self) -> None:
        dates = pd.bdate_range("2025-01-02", periods=90)
        base_prices = np.linspace(10.0, 15.0, 90)
        # Inject an extreme price spike AFTER as_of_date (index 60+)
        spiked_prices = base_prices.copy()
        spiked_prices[60:] = 9999.0

        def _make_df(prices: np.ndarray) -> pd.DataFrame:
            return pd.DataFrame(
                {
                    "date": dates,
                    "open": prices,
                    "high": prices * 1.01,
                    "low": prices * 0.99,
                    "close": prices,
                    "volume": np.full(len(prices), 10000.0),
                }
            )

        as_of = str(dates[59].date())
        feats = get_feature_names("full")
        X1, y1, b1, _ = _build_group_training_matrix({"000001": _make_df(base_prices)}, ["000001"], as_of_date=as_of, horizon=5, context_len=30, train_days=200, feature_names=feats)
        X2, y2, b2, _ = _build_group_training_matrix({"000001": _make_df(spiked_prices)}, ["000001"], as_of_date=as_of, horizon=5, context_len=30, train_days=200, feature_names=feats)

        self.assertGreater(len(X1), 10)
        np.testing.assert_allclose(X1, X2)
        np.testing.assert_allclose(y1, y2)
        np.testing.assert_allclose(b1, b2)

    def test_weekly_lowturn_yaml_configs_parse_cleanly(self) -> None:
        root = Path(__file__).resolve().parents[1]
        for fname, exp_k in [("weekly_lowturn_final28.yaml", 20), ("weekly_lowturn_strict55.yaml", 30)]:
            prod = load_production_config(root, config_path=root / "configs" / fname)
            self.assertEqual(prod.default_horizon, 5)
            self.assertEqual(prod.default_top_k, exp_k)
            self.assertEqual(prod.ranking_mode, "pure_signal")
            self.assertEqual(prod.min_price, 5.0)
            self.assertEqual(prod.max_per_group, 2)
            self.assertTrue(prod.portfolio_enabled)
            self.assertEqual(prod.rebalance_period, 20)
            self.assertEqual(prod.timing_mode, "blend50_ma20")


    def test_backward_date_refused_to_protect_live_state(self) -> None:
        timing = compute_timing_signal(
            timing_mode="none", as_of_date="2026-04-10", ew_df=None, index_df=None
        )
        cands = pd.DataFrame([{"symbol": "600519", "best_group": "g1", "expected_return": 1.0, "last_price": 1500.0}])
        state1, _, _, _ = update_tranche_portfolio(
            prev_state=None, as_of_date="2026-04-10", top_candidates=cands, timing=timing, rebalance_period=5
        )
        with self.assertRaises(ValueError):
            update_tranche_portfolio(
                prev_state=state1, as_of_date="2026-04-09", top_candidates=cands, timing=timing, rebalance_period=5
            )

    def test_retrain_load_symbol_frames_normalizes_parquet_symbols(self) -> None:
        import tempfile
        from timesfm_stable_v1.retrain import _load_symbol_frames

        with tempfile.TemporaryDirectory(prefix="pq_norm_") as td:
            pq_path = Path(td) / "market.parquet"
            df = pd.DataFrame([
                {"symbol": "sh600519", "date": "2026-12-10", "open": 1530.0, "high": 1550.0, "low": 1525.0, "close": 1540.0, "volume": 4e6},
                {"symbol": "600519.SH", "date": "2026-12-11", "open": 1540.0, "high": 1555.0, "low": 1535.0, "close": 1542.0, "volume": 4.9e6},
                {"symbol": "000001.SZ", "date": "2026-12-11", "open": 12.0, "high": 12.2, "low": 11.9, "close": 12.1, "volume": 1e8},
            ])
            df.to_parquet(pq_path, index=False)
            frames = _load_symbol_frames(
                ["600519", "000001"],
                provider="duckdb",
                start_date="2026-12-01",
                as_of_date="2026-12-11",
                market_duckdb=None,
                market_parquet=pq_path,
            )
            self.assertEqual(set(frames.keys()), {"600519", "000001"})
            self.assertEqual(len(frames["600519"]), 2)

    def test_same_day_rerun_preserves_empty_prev_weights_on_cold_start(self) -> None:
        timing = compute_timing_signal(
            timing_mode="none", as_of_date="2026-04-10", ew_df=None, index_df=None
        )
        cands = pd.DataFrame([{"symbol": "600519", "best_group": "g1", "expected_return": 1.0, "last_price": 1500.0}])
        state1, _, orders1, summary1 = update_tranche_portfolio(
            prev_state=None, as_of_date="2026-04-10", top_candidates=cands, timing=timing, rebalance_period=5
        )
        self.assertEqual(summary1["n_buy_orders"], 1)
        self.assertAlmostEqual(summary1["est_one_way_turnover"], 0.5, places=6)

        state2, _, orders2, summary2 = update_tranche_portfolio(
            prev_state=state1, as_of_date="2026-04-10", top_candidates=cands, timing=timing, rebalance_period=5
        )
        self.assertTrue(summary2["same_day_rerun"])
        self.assertEqual(summary2["n_buy_orders"], 1)
        self.assertAlmostEqual(summary2["est_one_way_turnover"], 0.5, places=6)
        self.assertEqual(orders2["action"].tolist(), orders1["action"].tolist())
        self.assertEqual(state2["prev_effective_weights"], {})

if __name__ == "__main__":
    unittest.main()
