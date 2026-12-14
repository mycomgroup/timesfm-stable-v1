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
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            (workspace / "data").mkdir(parents=True, exist_ok=True)
            parent_market = workspace / "data" / "market.duckdb"
            parent_index = workspace / "data" / "index_market.duckdb"
            parent_market.write_bytes(b"")
            parent_index.write_bytes(b"")

            fake_project = workspace / "timesfm-stable-v1"
            (fake_project / "configs").mkdir(parents=True, exist_ok=True)
            prod_src = get_project_root() / "configs" / "production.yaml"
            (fake_project / "configs" / "production.yaml").write_text(
                prod_src.read_text(encoding="utf-8"), encoding="utf-8"
            )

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
            cfg = build_runtime_config(args, project_root=fake_project)
            self.assertEqual(Path(cfg.market_duckdb).resolve(), parent_market.resolve())
            self.assertEqual(Path(cfg.index_duckdb).resolve(), parent_index.resolve())

    def test_weekly_eval_yaml_uses_portable_relative_paths(self) -> None:
        from timesfm_stable_v1.artifacts import validate_runtime_artifacts

        root = get_project_root()
        weekly_yaml = (
            root
            / "artifacts"
            / "weekly_eval_live"
            / "weekly_eval_20260422_151230"
            / "weekly_eval_20260422_151230.yaml"
        )
        raw_text = weekly_yaml.read_text(encoding="utf-8")
        self.assertNotIn("/Users/", raw_text)

        prod = load_production_config(root, config_path=weekly_yaml)
        self.assertEqual(prod.default_horizon, 5)
        for rel in (prod.artifact_manifest, prod.config_json, prod.batch_dir, prod.group_definitions_dir):
            self.assertFalse(Path(rel).is_absolute(), f"expected relative path, got {rel}")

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
        cfg = build_runtime_config(args, project_root=root, config_path=weekly_yaml)
        self.assertEqual(cfg.horizon, 5)
        self.assertEqual(validate_runtime_artifacts(cfg), [])

    def test_prepare_weekly_eval_script_emits_relative_paths(self) -> None:
        import importlib.util
        import tempfile
        import yaml

        root = get_project_root()
        script_path = root / "scripts" / "prepare_weekly_eval_live_artifacts.py"
        spec = importlib.util.spec_from_file_location("prepare_weekly_eval_live_artifacts", script_path)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)

        with tempfile.TemporaryDirectory() as tmp_dir:
            fake_root = Path(tmp_dir)
            target_root = fake_root / "artifacts" / "weekly_eval_live" / "weekly_eval_test"
            target_root.mkdir(parents=True, exist_ok=True)
            cfg_yaml = target_root / "weekly_eval_test.yaml"
            module.build_config_yaml(
                config_path=cfg_yaml,
                run_name="weekly_eval_test",
                config_json_path=target_root / "data" / "tasks" / "cfg.json",
                batch_dir=target_root / "data" / "tasks" / "batch",
                group_definitions_dir=target_root / "data" / "groups",
                stable_root=fake_root,
            )
            payload = yaml.safe_load(cfg_yaml.read_text(encoding="utf-8"))
            artifacts = payload["artifacts"]
            self.assertEqual(artifacts["manifest"], "artifacts/weekly_eval_live/weekly_eval_test/manifest.json")
            self.assertEqual(artifacts["config_json"], "artifacts/weekly_eval_live/weekly_eval_test/data/tasks/cfg.json")
            self.assertEqual(artifacts["batch_dir"], "artifacts/weekly_eval_live/weekly_eval_test/data/tasks/batch")
            self.assertEqual(artifacts["group_definitions_dir"], "artifacts/weekly_eval_live/weekly_eval_test/data/groups")

