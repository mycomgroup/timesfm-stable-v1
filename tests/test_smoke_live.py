from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class SmokeLiveTests(unittest.TestCase):
    def test_run_live_duckdb(self) -> None:
        root = Path(__file__).resolve().parents[1]
        env = os.environ.copy()
        env["STABLE_V1_ROOT"] = str(root)
        env["PYTHONPATH"] = f"{root / 'app'}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(root / "app")
        with tempfile.TemporaryDirectory(prefix="stable_v1_smoke_") as tmp_dir:
            out_dir = Path(tmp_dir) / "run"
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "timesfm_stable_v1.cli",
                    "run-live",
                    "--provider",
                    "duckdb",
                    "--end",
                    "2026-03-27",
                    "--output-dir",
                    str(out_dir),
                ],
                check=True,
                capture_output=True,
                text=True,
                env=env,
            )
            payload = json.loads(result.stdout)
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["provider"], "duckdb")
            self.assertEqual(summary["group_count"], 28)
            self.assertEqual(summary["prediction_rows"] + summary["failed_symbols_count"], 200)
            self.assertGreaterEqual(summary["prediction_rows"], 190)
            self.assertEqual(payload["data_cutoff_date"], "2026-03-27")
