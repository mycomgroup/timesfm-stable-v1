from __future__ import annotations

import types
import unittest
from pathlib import Path

from timesfm_stable_v1.config import build_runtime_config, get_project_root, load_production_config


class ConfigTests(unittest.TestCase):
    def test_load_production_config(self) -> None:
        root = get_project_root()
        cfg = load_production_config(root)
        self.assertEqual(cfg.stable_version, "stable-v1")
        self.assertTrue(cfg.artifact_manifest.endswith("artifacts/frozen/manifest.json"))

    def test_build_runtime_config_defaults(self) -> None:
        args = types.SimpleNamespace(
            provider=None,
            market_duckdb=None,
            index_duckdb=None,
            start=None,
            end=None,
            horizon=None,
            top_k=None,
            context_length=None,
            akshare_adjust=None,
            model_dir=None,
            output_dir=None,
        )
        cfg = build_runtime_config(args)
        self.assertEqual(cfg.provider, "akshare")
        self.assertTrue(str(cfg.artifact_manifest).endswith("artifacts/frozen/manifest.json"))

    def test_build_runtime_config_resolves_duckdb_from_workspace_parent(self) -> None:
        args = types.SimpleNamespace(
            provider=None,
            market_duckdb="data/market.duckdb",
            index_duckdb="data/index_market.duckdb",
            start=None,
            end=None,
            horizon=None,
            top_k=None,
            context_length=None,
            akshare_adjust=None,
            model_dir=None,
            output_dir=None,
        )
        cfg = build_runtime_config(args)
        self.assertTrue(Path(cfg.market_duckdb).exists())
        self.assertTrue(Path(cfg.index_duckdb).exists())
        self.assertTrue(str(cfg.market_duckdb).endswith("data/market.duckdb"))
        self.assertTrue(str(cfg.index_duckdb).endswith("data/index_market.duckdb"))
