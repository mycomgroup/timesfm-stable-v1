from __future__ import annotations

import types
import unittest

from timesfm_stable_v1.artifacts import load_manifest, validate_runtime_artifacts
from timesfm_stable_v1.config import build_runtime_config


class ArtifactTests(unittest.TestCase):
    def test_manifest_loads(self) -> None:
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
        manifest = load_manifest(cfg.artifact_manifest)
        self.assertIn("artifact_version", manifest.payload)

    def test_runtime_artifacts_validate(self) -> None:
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
        errors = validate_runtime_artifacts(cfg)
        self.assertEqual(errors, [])

