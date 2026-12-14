from __future__ import annotations

from dataclasses import replace
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import duckdb
import numpy as np
import pandas as pd

from timesfm_stable_v1.cli import build_parser
from timesfm_stable_v1.config import build_runtime_config, get_project_root, load_production_config
from timesfm_stable_v1.eval_live import _lookup_forward_return, evaluate_live_runs
from timesfm_stable_v1.finetuning import TARGET_MODE_RETURN, load_adapter
from timesfm_stable_v1.providers import DataRequest, load_historical_data, load_index_history
from timesfm_stable_v1.retrain import retrain_weekly_artifacts
from timesfm_stable_v1.sync_duckdb import sync_duckdb_databases


class EngineeringUpgradesTests(unittest.TestCase):
    def test_all_configs_have_valid_group_definitions_dir(self) -> None:
        root = get_project_root()
        yaml_files = sorted((root / "configs").glob("*.yaml"))
        self.assertGreaterEqual(len(yaml_files), 7)
        for cfg_path in yaml_files:
            prod = load_production_config(root, config_path=cfg_path)
            gd = Path(prod.group_definitions_dir)
            if not gd.is_absolute():
                gd = (root / gd).resolve()
            self.assertTrue(gd.exists(), f"{cfg_path.name} has missing group_definitions_dir: {gd}")

    def test_no_hardcoded_home_paths_in_repo(self) -> None:
        root = get_project_root()
        offenders: list[str] = []
        for subdir in ("app", "scripts", "configs"):
            for path in (root / subdir).rglob("*"):
                if not path.is_file() or path.suffix not in {".py", ".sh", ".yaml", ".yml"}:
                    continue
                text = path.read_text(encoding="utf-8", errors="ignore")
                if "/home/" in text:
                    offenders.append(str(path.relative_to(root)))
        self.assertEqual(offenders, [], f"Found hardcoded /home/ paths in: {offenders}")

    def test_retrain_supports_return_target_mode_and_full_v2(self) -> None:
        root = get_project_root()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            gd_dir = tmp_dir / "groups"
            gd_dir.mkdir()
            (gd_dir / "seed_600519.json").write_text(
                json.dumps(
                    {
                        "seed": "600519",
                        "groups": [
                            {
                                "name": "group_demo",
                                "seed": "600519",
                                "symbols": ["600519", "000001"],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            cfg_json = tmp_dir / "src_config.json"
            cfg_json.write_text(
                json.dumps({"seeds": [{"seed": "600519", "source_group": "g0", "best_group": "group_demo"}]}),
                encoding="utf-8",
            )
            batch_dir = tmp_dir / "src_batch"
            batch_dir.mkdir()

            dates = pd.bdate_range("2025-01-02", periods=120)
            rows = []
            rng = np.random.default_rng(42)
            for sym, base_p in (("sh600519", 1500.0), ("sz000001", 12.0)):
                prices = base_p * np.cumprod(1.0 + rng.normal(0.0005, 0.015, size=len(dates)))
                for d, p in zip(dates, prices):
                    rows.append(
                        {
                            "symbol": sym,
                            "date": d.strftime("%Y-%m-%d"),
                            "open": float(p * 0.998),
                            "high": float(p * 1.01),
                            "low": float(p * 0.99),
                            "close": float(p),
                            "volume": 100000.0,
                        }
                    )
            pq_path = tmp_dir / "market.parquet"
            pd.DataFrame(rows).to_parquet(pq_path, index=False)

            args = build_parser().parse_args(["run-live"])
            cfg = build_runtime_config(args, project_root=root)
            cfg = replace(cfg, config_json=cfg_json, batch_dir=batch_dir, group_definitions_dir=gd_dir)

            out_root = tmp_dir / "out_artifacts"
            res = retrain_weekly_artifacts(
                source_cfg=cfg,
                output_root=out_root,
                as_of_date=str(dates[-1].date()),
                universe_name="demo",
                horizon=5,
                context_len=30,
                train_days=60,
                ridge_alpha=1.0,
                feature_set="full_v2",
                target_mode=TARGET_MODE_RETURN,
                market_parquet=pq_path,
            )
            self.assertEqual(res["target_mode"], TARGET_MODE_RETURN)
            self.assertEqual(res["feature_set"], "full_v2")
            self.assertEqual(res["trained_groups"], 1)

            cfg_out = json.loads(Path(res["config_json"]).read_text(encoding="utf-8"))
            manifest_out = json.loads(Path(res["manifest"]).read_text(encoding="utf-8"))
            self.assertEqual(cfg_out["target_mode"], TARGET_MODE_RETURN)
            self.assertEqual(cfg_out["feature_set"], "full_v2")
            self.assertEqual(manifest_out["selection"]["target_mode"], TARGET_MODE_RETURN)
            self.assertEqual(manifest_out["selection"]["feature_set"], "full_v2")

            adapter_path = (
                Path(res["batch_dir"]) / "tasks" / "seed_group_eval_600519_weekly_h5" / "groups" / "group_demo" / "adapter.pth"
            )
            adapter = load_adapter(str(adapter_path))
            self.assertEqual(adapter.target_mode, TARGET_MODE_RETURN)
            self.assertEqual(len(adapter.feature_names), 27)

    def test_sync_duckdb_incremental_idempotent_upsert(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            market_db = tmp_dir / "market.duckdb"
            index_db = tmp_dir / "index_market.duckdb"

            dates1 = pd.bdate_range("2026-01-05", periods=5)
            df1 = pd.DataFrame(
                {
                    "date": dates1,
                    "value": [10.0, 10.2, 10.4, 10.6, 10.8],
                    "open": [9.9, 10.1, 10.3, 10.5, 10.7],
                    "high": [10.1, 10.3, 10.5, 10.7, 10.9],
                    "low": [9.8, 10.0, 10.2, 10.4, 10.6],
                    "close": [10.0, 10.2, 10.4, 10.6, 10.8],
                    "volume": [1000.0] * 5,
                    "amount": [10000.0] * 5,
                }
            )
            idx1 = pd.DataFrame({"date": dates1.strftime("%Y-%m-%d"), "close": [4000.0, 4010.0, 4020.0, 4030.0, 4040.0]})

            with (
                mock.patch("timesfm_stable_v1.sync_duckdb.load_historical_data", return_value=df1),
                mock.patch("timesfm_stable_v1.sync_duckdb.load_index_history", return_value=idx1),
            ):
                r1 = sync_duckdb_databases(
                    symbols=["600519"],
                    market_duckdb=market_db,
                    index_duckdb=index_db,
                    index_symbols=("sh000906",),
                    provider="eastmoney",
                    akshare_adjust="qfq",
                    end_date="2026-01-09",
                )
            self.assertEqual(r1["synced_stocks"], 1)
            self.assertEqual(r1["stock_rows_upserted"], 5)
            self.assertEqual(r1["synced_indices"], 1)

            dates2 = pd.bdate_range("2026-01-08", periods=3)
            df2 = pd.DataFrame(
                {
                    "date": dates2,
                    "value": [10.6, 10.85, 11.1],
                    "open": [10.5, 10.75, 11.0],
                    "high": [10.7, 10.95, 11.2],
                    "low": [10.4, 10.65, 10.9],
                    "close": [10.6, 10.85, 11.1],
                    "volume": [1200.0] * 3,
                    "amount": [12500.0] * 3,
                }
            )
            idx2 = pd.DataFrame({"date": dates2.strftime("%Y-%m-%d"), "close": [4030.0, 4045.0, 4060.0]})

            with (
                mock.patch("timesfm_stable_v1.sync_duckdb.load_historical_data", return_value=df2),
                mock.patch("timesfm_stable_v1.sync_duckdb.load_index_history", return_value=idx2),
            ):
                sync_duckdb_databases(
                    symbols=["600519"],
                    market_duckdb=market_db,
                    index_duckdb=index_db,
                    index_symbols=("sh000906",),
                    provider="eastmoney",
                    akshare_adjust="qfq",
                    end_date="2026-01-12",
                )

            loaded_stock = load_historical_data(
                DataRequest(
                    provider="duckdb",
                    symbol="600519",
                    duckdb_path=str(market_db),
                    akshare_adjust="qfq",
                    kline=True,
                )
            )
            self.assertEqual(len(loaded_stock), 6)
            self.assertAlmostEqual(float(loaded_stock["close"].iloc[-1]), 11.1, places=4)
            self.assertAlmostEqual(float(loaded_stock["close"].iloc[-2]), 10.85, places=4)

            loaded_idx = load_index_history("sh000906", "duckdb", index_duckdb=str(index_db))
            self.assertEqual(len(loaded_idx), 6)
            self.assertAlmostEqual(float(loaded_idx["close"].iloc[-1]), 4060.0, places=4)

            con = duckdb.connect(str(market_db), read_only=True)
            try:
                cnt = con.execute("SELECT COUNT(*) FROM daily_data").fetchone()[0]
            finally:
                con.close()
            self.assertEqual(cnt, 6)

    def test_eval_live_o2o_and_slippage_metrics(self) -> None:
        dates = pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"])
        price_df = pd.DataFrame(
            {
                "date": dates,
                "value": [10.0, 10.5, 11.0, 11.5],
                "open": [9.9, 10.2, 10.8, 11.2],
            }
        )
        out = _lookup_forward_return(price_df, decision_date="2026-01-05", horizon=1)
        self.assertTrue(out["matured"])
        self.assertAlmostEqual(out["actual_return"], 5.0, places=4)
        self.assertTrue(out["o2o_matured"])
        self.assertEqual(out["o2o_entry_date"], "2026-01-06")
        self.assertEqual(out["o2o_exit_date"], "2026-01-07")
        self.assertAlmostEqual(out["entry_slippage_pct"], 2.0, places=4)
        self.assertAlmostEqual(out["o2o_actual_return"], (10.8 - 10.2) / 10.2 * 100.0, places=4)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            runs_dir = tmp_dir / "runs"
            run_dir = runs_dir / "run_001"
            run_dir.mkdir(parents=True)
            (run_dir / "summary.json").write_text(
                json.dumps({"run_name": "run_001", "horizon": 1, "data_cutoff_date": "2026-01-05"}),
                encoding="utf-8",
            )
            pd.DataFrame(
                [
                    {
                        "symbol": "600519",
                        "seed": "600519",
                        "best_group": "g1",
                        "expected_return": 3.0,
                        "final_score": 0.9,
                        "last_history_date": "2026-01-05",
                    }
                ]
            ).to_csv(run_dir / "top_candidates.csv", index=False)

            with mock.patch("timesfm_stable_v1.eval_live._load_close_series", return_value=price_df):
                detail, by_run, by_seed, summary = evaluate_live_runs(
                    runs_dir=runs_dir,
                    provider="duckdb",
                    round_trip_cost_pct=0.2,
                )
            self.assertEqual(summary["matured_rows"], 1)
            self.assertEqual(summary["o2o_matured_rows"], 1)
            self.assertAlmostEqual(summary["avg_entry_slippage_pct"], 2.0, places=4)
            self.assertAlmostEqual(summary["avg_o2o_net_return"], (10.8 - 10.2) / 10.2 * 100.0 - 0.2, places=3)
            self.assertIn("avg_o2o_net_return", by_run.columns)
            self.assertIn("avg_entry_slippage_pct", by_seed.columns)

    def test_cli_parses_new_retrain_and_sync_duckdb_flags(self) -> None:
        parser = build_parser()
        args_rt = parser.parse_args(
            [
                "retrain-weekly",
                "--universe-name",
                "final28",
                "--output-root",
                "artifacts/test",
                "--target-mode",
                "return",
                "--feature-set",
                "full_v2",
            ]
        )
        self.assertEqual(args_rt.target_mode, "return")
        self.assertEqual(args_rt.feature_set, "full_v2")

        args_sync = parser.parse_args(
            [
                "sync-duckdb",
                "--provider",
                "eastmoney",
                "--lookback-days",
                "180",
                "--overlap-days",
                "3",
            ]
        )
        self.assertEqual(args_sync.command, "sync-duckdb")
        self.assertEqual(args_sync.lookback_days, 180)
        self.assertEqual(args_sync.overlap_days, 3)


if __name__ == "__main__":
    unittest.main()
