from __future__ import annotations

import unittest

from timesfm_stable_v1.prediction import default_start, normalize_seed, safe_float


class PredictionUtilsTests(unittest.TestCase):
    def test_normalize_seed(self) -> None:
        self.assertEqual(normalize_seed("683"), "000683")
        self.assertEqual(normalize_seed("sz000683"), "000683")

    def test_safe_float(self) -> None:
        self.assertEqual(safe_float("1.5"), 1.5)
        self.assertEqual(safe_float(None, default=2.0), 2.0)

    def test_default_start(self) -> None:
        self.assertEqual(default_start("2026-03-27", 30), "2025-07-30")

    def test_providers_standardize_deduplicates_dates(self) -> None:
        import pandas as pd
        from timesfm_stable_v1.providers import _standardize_output

        raw = pd.DataFrame(
            [
                {"date": "2026-03-02", "close": 10.0, "open": 9.9, "high": 10.1, "low": 9.8, "volume": 100.0},
                {"date": "2026-03-02", "close": 10.5, "open": 9.9, "high": 10.6, "low": 9.8, "volume": 120.0},
                {"date": "2026-03-03", "close": 11.0, "open": 10.5, "high": 11.2, "low": 10.4, "volume": 150.0},
            ]
        )
        out = _standardize_output(raw, "date", "close", "000001", extra_cols=["open", "high", "low", "close", "volume"])
        self.assertEqual(len(out), 2)
        self.assertAlmostEqual(float(out.iloc[0]["close"]), 10.5)

    def test_predict_group_rejects_corrupted_zero_price_history(self) -> None:
        import types
        from pathlib import Path
        from unittest import mock
        import numpy as np
        import pandas as pd
        from timesfm_stable_v1.prediction import Stage2SeedEntry, predict_group

        dates = pd.date_range("2026-01-01", periods=10, freq="B")
        closes = np.array([10.0, 0.0, 0.0, 0.0, 10.0, 10.1, 10.2, 10.3, 10.4, 10.5], dtype=np.float32)
        bad_df = pd.DataFrame(
            {"date": dates, "value": closes, "open": closes, "high": closes, "low": closes, "close": closes, "volume": np.ones(10)}
        )
        entry = Stage2SeedEntry(
            seed="000983", source_group="", best_group="seed_000983_v1",
            trade_score=0.5, recent20_avg_ret=0.1, recent60_avg_ret=0.1, cum_ret=1.0, hitrate=50.0,
            adapter_path=Path("dummy.pth"), adapter_context_len=10,
        )
        cfg = types.SimpleNamespace(
            provider="duckdb", end="2026-01-20", market_duckdb="dummy.duckdb", index_duckdb="dummy.duckdb",
            group_definitions_dir=Path("."), akshare_adjust="qfq", horizon=1,
        )
        with (
            mock.patch("timesfm_stable_v1.prediction.get_stock_universe", return_value=["000983"]),
            mock.patch("timesfm_stable_v1.prediction.load_historical_data", return_value=bad_df),
        ):
            ok_df, fail_df = predict_group(mock.Mock(), entry, cfg, context_len=10, start_date="2026-01-01")
            self.assertTrue(ok_df.empty)
            self.assertEqual(len(fail_df), 1)
            self.assertIn("corrupted_nonpositive_prices", str(fail_df.iloc[0]["error"]))

    def test_run_prediction_assigns_group_rank_after_sorting(self) -> None:
        import logging
        import types
        from pathlib import Path
        from unittest import mock
        import numpy as np
        import pandas as pd
        from timesfm_stable_v1.finetuning import AdapterWeights
        from timesfm_stable_v1.prediction import Stage2SeedEntry, run_prediction

        entry = Stage2SeedEntry(
            seed="000001", source_group="ind_test", best_group="seed_000001_v1",
            trade_score=0.8, recent20_avg_ret=0.2, recent60_avg_ret=0.1, cum_ret=5.0, hitrate=55.0,
            adapter_path=Path("dummy.pth"), adapter_context_len=5,
        )
        unsorted_df = pd.DataFrame(
            [
                {"symbol": "000001", "last_price": 10.0, "predicted_price": 10.1, "expected_return": 1.0, "timestamp": "2026-03-27", "last_history_date": "2026-03-27", "history_points": 30, "context_length": 5, "provider": "duckdb"},
                {"symbol": "000002", "last_price": 10.0, "predicted_price": 10.5, "expected_return": 5.0, "timestamp": "2026-03-27", "last_history_date": "2026-03-27", "history_points": 30, "context_length": 5, "provider": "duckdb"},
                {"symbol": "000003", "last_price": 10.0, "predicted_price": 10.3, "expected_return": 3.0, "timestamp": "2026-03-27", "last_history_date": "2026-03-27", "history_points": 30, "context_length": 5, "provider": "duckdb"},
            ]
        )
        dummy_w = AdapterWeights(
            coef=np.array([0.0], dtype=np.float32), mean=np.array([], dtype=np.float32), scale=np.array([], dtype=np.float32),
            feature_names=[], context_len=5, horizon_len=1,
        )
        cfg = types.SimpleNamespace(
            model_dir=Path("."),
            context_length=5,
            start="2026-01-01",
            end="2026-03-27",
            horizon=1,
            top_k=3,
            ranking_mode="stage2_blend",
            risk_mode="tag_only",
            min_price=0.0,
            max_per_group=0,
            min_avg_amount_20d=0.0,
        )
        with (
            mock.patch("timesfm_stable_v1.prediction.load_stage2_entries", return_value=[entry]),
            mock.patch("timesfm_stable_v1.prediction.加载模型", return_value=mock.Mock()),
            mock.patch("timesfm_stable_v1.prediction.load_adapter", return_value=dummy_w),
            mock.patch("timesfm_stable_v1.prediction.predict_group", return_value=(unsorted_df, pd.DataFrame())),
        ):
            all_preds, _, _, _ = run_prediction(cfg, logging.getLogger("test"), groups_dir=None)
            ranks = dict(zip(all_preds["symbol"], all_preds["group_rank"]))
            self.assertEqual(ranks["000002"], 1)
            self.assertEqual(ranks["000003"], 2)
            self.assertEqual(ranks["000001"], 3)


