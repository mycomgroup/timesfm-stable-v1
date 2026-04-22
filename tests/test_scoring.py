from __future__ import annotations

import unittest

import pandas as pd

from timesfm_stable_v1.scoring import rank_pct, score_predictions, select_top_candidates


class ScoringTests(unittest.TestCase):
    def test_rank_pct_handles_constant_series(self) -> None:
        result = rank_pct(pd.Series([1, 1, 1]))
        self.assertEqual(result.tolist(), [0.5, 0.5, 0.5])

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

