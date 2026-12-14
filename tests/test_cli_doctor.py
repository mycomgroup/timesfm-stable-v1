from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path


class DoctorCliTests(unittest.TestCase):
    def test_doctor_json(self) -> None:
        root = Path(__file__).resolve().parents[1]
        env = os.environ.copy()
        env["STABLE_V1_ROOT"] = str(root)
        env["PYTHONPATH"] = f"{root / 'app'}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(root / "app")
        result = subprocess.run(
            [sys.executable, "-m", "timesfm_stable_v1.cli", "doctor", "--json"],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        payload = json.loads(result.stdout)
        self.assertEqual(payload["status"], "ok")

