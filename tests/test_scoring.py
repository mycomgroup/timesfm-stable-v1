from __future__ import annotations

import unittest

import pandas as pd

from timesfm_stable_v1.scoring import compute_trade_score, rank_pct, score_predictions, select_top_candidates


class ScoringTests(unittest.TestCase):
    def test_rank_pct_handles_constant_series(self) -> None:
        result = rank_pct(pd.Series([1, 1, 1]))
        self.assertEqual(result.tolist(), [0.5, 0.5, 0.5])

    def test_compute_trade_score_rewards_better_metrics_and_smaller_drawdown(self) -> None:
        df = pd.DataFrame(
            [
                {"symbol": "good", "recent20_avg_ret": 0.56, "recent60_avg_ret": 0.28, "hitrate": 55.0, "profit_factor": 5.0, "max_drawdown": -1.5},
                {"symbol": "mid", "recent20_avg_ret": 0.05, "recent60_avg_ret": 0.02, "hitrate": 45.0, "profit_factor": 1.1, "max_drawdown": -8.0},
                {"symbol": "bad", "recent20_avg_ret": -4.8, "recent60_avg_ret": -2.2, "hitrate": 30.0, "profit_factor": 0.2, "max_drawdown": -100.0},
            ]
        )
        scores = compute_trade_score(df)
        self.assertGreater(scores.iloc[0], scores.iloc[1])
        self.assertGreater(scores.iloc[1], scores.iloc[2])

    def test_rank_pct_keeps_pos_inf_at_top(self) -> None:
        scores = rank_pct(pd.Series([float("inf"), 3.0, 1.0]), ascending=False)
        self.assertAlmostEqual(float(scores.iloc[0]), 1.0)
        self.assertGreater(float(scores.iloc[0]), float(scores.iloc[1]))

    def test_score_and_select_top_candidates(self) -> None:
        df = pd.DataFrame(
            [
                {"symbol": "000001", "expected_return": 1.2, "trade_score": 0.3, "recent20_avg_ret": 0.2},
                {"symbol": "000002", "expected_return": 0.8, "trade_score": 0.2, "recent20_avg_ret": 0.1},
                {"symbol": "000003", "expected_return": -0.5, "trade_score": 0.9, "recent20_avg_ret": 0.9},
            ]
        )
        scored = score_predictions(df)
        self.assertIn("final_score", scored.columns)
        top = select_top_candidates(scored, top_k=2)
        self.assertEqual(len(top), 2)
        self.assertTrue((top["expected_return"] > 0).all())

