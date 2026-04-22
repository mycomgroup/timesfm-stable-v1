from __future__ import annotations

import unittest

import numpy as np

from timesfm_stable_v1.finetuning import AdapterWeights, LinearAdapter
from timesfm_stable_v1.modeling import AdvancedStockModel


class _FakeBaseModel:
    def forecast(self, horizon: int, inputs: list[np.ndarray], **kwargs):
        pts = np.array([[105.0]], dtype=np.float32)
        qts = np.array([[[104.0, 105.0, 106.0]]], dtype=np.float32)
        return pts, qts


class ModelingTests(unittest.TestCase):
    def test_adapter_output_is_applied_relative_to_last_observed_price(self) -> None:
        weights = AdapterWeights(
            coef=np.array([1.5], dtype=np.float32),
            mean=np.array([], dtype=np.float32),
            scale=np.array([], dtype=np.float32),
            feature_names=[],
            context_len=3,
            horizon_len=1,
            stock_code=None,
        )
        model = AdvancedStockModel(base_model=_FakeBaseModel(), adapter=LinearAdapter(weights))

        pts, qts = model.forecast(inputs=[np.array([98.0, 99.0, 100.0], dtype=np.float32)], horizon=1)

        self.assertAlmostEqual(float(pts[0, 0]), 101.5)
        self.assertTrue(np.allclose(qts[0, 0], np.array([100.5, 101.5, 102.5], dtype=np.float32)))
