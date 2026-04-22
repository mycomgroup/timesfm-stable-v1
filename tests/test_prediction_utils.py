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

