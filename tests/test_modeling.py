from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from timesfm_stable_v1.finetuning import (
    BASE_MODE_LAST_OBSERVED,
    BASE_MODE_TIMESFM,
    TARGET_MODE_PRICE_DELTA,
    TARGET_MODE_RETURN,
    AdapterWeights,
    LinearAdapter,
    infer_base_mode,
    load_adapter,
    train_linear_adapter,
)
from timesfm_stable_v1.modeling import AdvancedStockModel


class _FakeBaseModel:
    def forecast(self, horizon: int, inputs: list[np.ndarray], **kwargs):
        # 构造 horizon 步的点预测和分位数预测，方便验证 step = horizon - 1 索引
        pts = np.array([[105.0 + step for step in range(horizon)] for _ in inputs], dtype=np.float32)
        qts = np.array(
            [[[104.0 + step, 105.0 + step, 106.0 + step] for step in range(horizon)] for _ in inputs],
            dtype=np.float32,
        )
        return pts, qts


class ModelingTests(unittest.TestCase):
    def test_timesfm_base_mode_applies_residual_to_timesfm_point(self) -> None:
        weights = AdapterWeights(
            coef=np.array([1.5], dtype=np.float32),
            mean=np.array([], dtype=np.float32),
            scale=np.array([], dtype=np.float32),
            feature_names=[],
            context_len=3,
            horizon_len=1,
            stock_code=None,
            target_mode=TARGET_MODE_PRICE_DELTA,
            base_mode=BASE_MODE_TIMESFM,
        )
        model = AdvancedStockModel(base_model=_FakeBaseModel(), adapter=LinearAdapter(weights))

        pts, qts = model.forecast(inputs=[np.array([98.0, 99.0, 100.0], dtype=np.float32)], horizon=1)

        self.assertAlmostEqual(float(pts[0, 0]), 106.5)
        self.assertTrue(np.allclose(qts[0, 0], np.array([105.5, 106.5, 107.5], dtype=np.float32)))

    def test_last_observed_base_mode_applies_relative_to_last_observed_price(self) -> None:
        weights = AdapterWeights(
            coef=np.array([1.5], dtype=np.float32),
            mean=np.array([], dtype=np.float32),
            scale=np.array([], dtype=np.float32),
            feature_names=[],
            context_len=3,
            horizon_len=1,
            stock_code=None,
            target_mode=TARGET_MODE_PRICE_DELTA,
            base_mode=BASE_MODE_LAST_OBSERVED,
        )
        model = AdvancedStockModel(base_model=_FakeBaseModel(), adapter=LinearAdapter(weights))

        pts, qts = model.forecast(inputs=[np.array([98.0, 99.0, 100.0], dtype=np.float32)], horizon=1)

        self.assertAlmostEqual(float(pts[0, 0]), 101.5)
        self.assertTrue(np.allclose(qts[0, 0], np.array([100.5, 101.5, 102.5], dtype=np.float32)))

    def test_return_target_mode_scales_by_last_observed_and_targets_horizon_step(self) -> None:
        # horizon=5 时只修正 pts[:, 4] 和 qts[:, 4, :]，且收益率残差 0.02 * 100 = +2.0
        weights = AdapterWeights(
            coef=np.array([0.02], dtype=np.float32),
            mean=np.array([], dtype=np.float32),
            scale=np.array([], dtype=np.float32),
            feature_names=[],
            context_len=3,
            horizon_len=5,
            stock_code=None,
            target_mode=TARGET_MODE_RETURN,
            base_mode=BASE_MODE_TIMESFM,
        )
        model = AdvancedStockModel(base_model=_FakeBaseModel(), adapter=LinearAdapter(weights))

        pts, qts = model.forecast(inputs=[np.array([98.0, 99.0, 100.0], dtype=np.float32)], horizon=5)

        # 第 1 天保持原始 TimesFM 预测 105.0，第 5 天 (index=4) 109.0 + 2.0 = 111.0
        self.assertAlmostEqual(float(pts[0, 0]), 105.0)
        self.assertAlmostEqual(float(pts[0, 4]), 111.0)
        self.assertTrue(np.allclose(qts[0, 0], np.array([104.0, 105.0, 106.0], dtype=np.float32)))
        self.assertTrue(np.allclose(qts[0, 4], np.array([110.0, 111.0, 112.0], dtype=np.float32)))

    def test_infer_base_mode_distinguishes_timesfm_and_last_observed(self) -> None:
        self.assertEqual(
            infer_base_mode(["base_pred", "volatility"], np.array([0.0, 0.1]), np.array([1.0, 0.2])),
            BASE_MODE_LAST_OBSERVED,
        )
        self.assertEqual(
            infer_base_mode(["base_pred", "volatility"], np.array([0.002, 0.1]), np.array([0.012, 0.2])),
            BASE_MODE_TIMESFM,
        )

    def test_frozen_artifact_adapter_infers_timesfm_base_mode(self) -> None:
        root = Path(__file__).resolve().parents[1]
        adapters = sorted((root / "artifacts" / "frozen").rglob("adapter.pth"))
        if not adapters:
            self.skipTest("no frozen adapter found")
        weights = load_adapter(str(adapters[0]))
        self.assertEqual(weights.base_mode, BASE_MODE_TIMESFM)
        self.assertEqual(weights.target_mode, TARGET_MODE_PRICE_DELTA)

    def test_train_linear_adapter_return_mode_is_price_scale_invariant(self) -> None:
        rng = np.random.default_rng(7)
        x = rng.normal(size=(80, 4)).astype(np.float32)
        last_low = np.full(80, 5.0, dtype=np.float32)
        last_high = np.full(80, 500.0, dtype=np.float32)
        base_low = last_low * 1.01
        base_high = last_high * 1.01
        true_ret = 0.01 * x[:, 0] - 0.005 * x[:, 1]
        y_low = base_low + true_ret * last_low
        y_high = base_high + true_ret * last_high

        w_low = train_linear_adapter(
            x, y_low, base_low, context_len=10, horizon_len=1,
            feature_names=["f0", "f1", "f2", "f3"], train_last=last_low,
        )
        w_high = train_linear_adapter(
            x, y_high, base_high, context_len=10, horizon_len=1,
            feature_names=["f0", "f1", "f2", "f3"], train_last=last_high,
        )
        self.assertEqual(w_low.target_mode, TARGET_MODE_RETURN)
        self.assertTrue(np.allclose(w_low.coef, w_high.coef, atol=1e-5))

    def test_horizon_mismatch_raises_value_error(self) -> None:
        weights_h5 = AdapterWeights(
            coef=np.array([1.5], dtype=np.float32),
            mean=np.array([], dtype=np.float32),
            scale=np.array([], dtype=np.float32),
            feature_names=[],
            context_len=3,
            horizon_len=5,
            stock_code=None,
            target_mode=TARGET_MODE_PRICE_DELTA,
            base_mode=BASE_MODE_TIMESFM,
        )
        model_h5 = AdvancedStockModel(base_model=_FakeBaseModel(), adapter=LinearAdapter(weights_h5))
        ctx = np.array([98.0, 99.0, 100.0], dtype=np.float32)

        with self.assertRaisesRegex(ValueError, "horizon"):
            model_h5.forecast(inputs=[ctx], horizon=1)

        weights_h1 = AdapterWeights(
            coef=np.array([1.5], dtype=np.float32),
            mean=np.array([], dtype=np.float32),
            scale=np.array([], dtype=np.float32),
            feature_names=[],
            context_len=3,
            horizon_len=1,
            stock_code=None,
            target_mode=TARGET_MODE_PRICE_DELTA,
            base_mode=BASE_MODE_TIMESFM,
        )
        model_h1 = AdvancedStockModel(base_model=_FakeBaseModel(), adapter=LinearAdapter(weights_h1))
        with self.assertRaisesRegex(ValueError, "horizon"):
            model_h1.forecast(inputs=[ctx], horizon=5)

        with self.assertRaisesRegex(ValueError, "正整数"):
            model_h1.forecast(inputs=[ctx], horizon=0)

    def test_horizon5_last_observed_mode_writes_index_4(self) -> None:
        weights = AdapterWeights(
            coef=np.array([3.5], dtype=np.float32),
            mean=np.array([], dtype=np.float32),
            scale=np.array([], dtype=np.float32),
            feature_names=[],
            context_len=3,
            horizon_len=5,
            stock_code=None,
            target_mode=TARGET_MODE_PRICE_DELTA,
            base_mode=BASE_MODE_LAST_OBSERVED,
        )
        model = AdvancedStockModel(base_model=_FakeBaseModel(), adapter=LinearAdapter(weights))
        pts, qts = model.forecast(inputs=[np.array([98.0, 99.0, 100.0], dtype=np.float32)], horizon=5)

        # 第 1 步保持裸 TimesFM 105.0，第 5 步为 last_observed(100.0) + 3.5 = 103.5
        self.assertAlmostEqual(float(pts[0, 0]), 105.0)
        self.assertAlmostEqual(float(pts[0, 4]), 103.5)
        self.assertTrue(np.allclose(qts[0, 4], np.array([102.5, 103.5, 104.5], dtype=np.float32)))

    def test_weekly_eval_live_adapters_all_have_horizon5_and_timesfm_base_mode(self) -> None:
        root = Path(__file__).resolve().parents[1]
        weekly_dir = root / "artifacts" / "weekly_eval_live" / "weekly_eval_20260422_151230"
        adapters = sorted(weekly_dir.rglob("adapter.pth"))
        if not adapters:
            self.skipTest("no weekly_eval_20260422_151230 adapters found")
        self.assertEqual(len(adapters), 42)
        for adapter_path in adapters:
            weights = load_adapter(str(adapter_path))
            self.assertEqual(int(weights.horizon_len), 5)
            self.assertEqual(weights.base_mode, BASE_MODE_TIMESFM)
            self.assertEqual(weights.target_mode, TARGET_MODE_PRICE_DELTA)

    def test_predict_group_uses_adapted_horizon_step_for_h1_h5_and_rejects_mismatch(self) -> None:
        import types
        from unittest import mock
        import pandas as pd
        from timesfm_stable_v1.prediction import Stage2SeedEntry, predict_group

        dates = pd.date_range("2026-01-01", periods=10, freq="B")
        closes = np.linspace(91.0, 100.0, 10, dtype=np.float32)
        mock_df = pd.DataFrame(
            {
                "date": dates,
                "value": closes,
                "open": closes,
                "high": closes * 1.01,
                "low": closes * 0.99,
                "close": closes,
                "volume": np.full(10, 1000.0, dtype=np.float32),
            }
        )
        entry = Stage2SeedEntry(
            seed="000001",
            source_group="",
            best_group="seed_000001_v1",
            trade_score=1.0,
            recent20_avg_ret=1.0,
            recent60_avg_ret=1.0,
            cum_ret=10.0,
            hitrate=60.0,
            adapter_path=Path("dummy.pth"),
            adapter_context_len=5,
        )

        def _make_cfg(horizon: int):
            return types.SimpleNamespace(
                provider="duckdb",
                end="2026-01-15",
                market_duckdb="dummy.duckdb",
                index_duckdb="dummy_idx.duckdb",
                group_definitions_dir=Path("."),
                akshare_adjust="qfq",
                horizon=horizon,
            )

        with (
            mock.patch("timesfm_stable_v1.prediction.get_stock_universe", return_value=["000001"]),
            mock.patch("timesfm_stable_v1.prediction.load_historical_data", return_value=mock_df),
        ):
            # horizon=5, base_mode=timesfm: 裸 TimesFM index=4 是 109.0，加残差 +2.5 应得 111.5
            w_h5_tfm = AdapterWeights(
                coef=np.array([2.5], dtype=np.float32),
                mean=np.array([], dtype=np.float32),
                scale=np.array([], dtype=np.float32),
                feature_names=[],
                context_len=5,
                horizon_len=5,
                target_mode=TARGET_MODE_PRICE_DELTA,
                base_mode=BASE_MODE_TIMESFM,
            )
            m_h5_tfm = AdvancedStockModel(base_model=_FakeBaseModel(), adapter=LinearAdapter(w_h5_tfm))
            ok_df, fail_df = predict_group(m_h5_tfm, entry, _make_cfg(5), context_len=5, start_date="2026-01-01")
            self.assertTrue(fail_df.empty)
            self.assertAlmostEqual(float(ok_df.iloc[0]["predicted_price"]), 111.5)

            # horizon=5, base_mode=last_observed: last_observed(100.0) + 3.0 = 103.0（绝不是裸 TimesFM 的 109.0）
            w_h5_last = AdapterWeights(
                coef=np.array([3.0], dtype=np.float32),
                mean=np.array([], dtype=np.float32),
                scale=np.array([], dtype=np.float32),
                feature_names=[],
                context_len=5,
                horizon_len=5,
                target_mode=TARGET_MODE_PRICE_DELTA,
                base_mode=BASE_MODE_LAST_OBSERVED,
            )
            m_h5_last = AdvancedStockModel(base_model=_FakeBaseModel(), adapter=LinearAdapter(w_h5_last))
            ok_df, fail_df = predict_group(m_h5_last, entry, _make_cfg(5), context_len=5, start_date="2026-01-01")
            self.assertTrue(fail_df.empty)
            self.assertAlmostEqual(float(ok_df.iloc[0]["predicted_price"]), 103.0)

            # horizon=1 遇到 horizon_len=5 适配器：应捕获 ValueError 进入 failed_df
            ok_df, fail_df = predict_group(m_h5_tfm, entry, _make_cfg(1), context_len=5, start_date="2026-01-01")
            self.assertTrue(ok_df.empty)
            self.assertEqual(len(fail_df), 1)
            self.assertEqual(fail_df.iloc[0]["reason"], "ValueError")

    def test_forecast_is_safe_when_base_model_mutates_inputs_in_place(self) -> None:
        class _MutatingBatchBaseModel(_FakeBaseModel):
            def forecast(self, horizon: int, inputs: list[np.ndarray], **kwargs):
                pts, qts = super().forecast(horizon=horizon, inputs=inputs, **kwargs)
                # 模拟 TimesFM 在 per_core_batch_size > 1 时对 inputs 原地 padding
                inputs += [np.zeros(3, dtype=np.float32)] * 7
                return pts, qts

        weights = AdapterWeights(
            coef=np.array([2.0], dtype=np.float32),
            mean=np.array([], dtype=np.float32),
            scale=np.array([], dtype=np.float32),
            feature_names=[],
            context_len=3,
            horizon_len=5,
            target_mode=TARGET_MODE_PRICE_DELTA,
            base_mode=BASE_MODE_TIMESFM,
        )
        model = AdvancedStockModel(base_model=_MutatingBatchBaseModel(), adapter=LinearAdapter(weights))
        user_inputs = [np.array([98.0, 99.0, 100.0], dtype=np.float32)]
        pts, _ = model.forecast(inputs=user_inputs, horizon=5)
        self.assertEqual(len(user_inputs), 1)
        self.assertAlmostEqual(float(pts[0, 4]), 111.0)


