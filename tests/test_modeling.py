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
