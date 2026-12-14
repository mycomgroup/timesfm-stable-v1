#!/bin/bash
set -euo pipefail

# Parallel shadow-production runner: runs existing daily baselines alongside the new
# 5-year-validated weekly low-turnover strategies and prints a side-by-side summary table.

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
export STABLE_V1_ROOT="${ROOT_DIR}"
export PYTHONPATH="${ROOT_DIR}/app${PYTHONPATH:+:${PYTHONPATH}}"

find_python_bin() {
  if [ -n "${PYTHON_BIN:-}" ]; then
    echo "${PYTHON_BIN}"
    return 0
  fi
  local candidates=(
    "${ROOT_DIR}/.venv/bin/python"
    "${ROOT_DIR}/../.venv/bin/python"
    "python"
    "python3.12"
    "python3.11"
    "python3.10"
    "python3"
  )
  local candidate
  for candidate in "${candidates[@]}"; do
    if [ -x "${candidate}" ] && "${candidate}" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
      echo "${candidate}"
      return 0
    elif command -v "${candidate}" >/dev/null 2>&1 && "${candidate}" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
      echo "${candidate}"
      return 0
    fi
  done
  return 1
}

PYTHON_BIN="$(find_python_bin || true)"
if [ -z "${PYTHON_BIN}" ]; then
  echo "stable-v1 parallel runner: no Python >= 3.10 interpreter found"
  exit 1
fi

PROVIDER="${PROVIDER:-eastmoney}"
export PROVIDER
export PYTHON_BIN

echo "================================================================================"
echo " stable-v1 4-Track Parallel Live Run (provider=${PROVIDER}, end=${END_DATE:-latest})"
echo "================================================================================"

echo ""
echo "[1/4] Legacy Daily Baseline: final28 (configs/production.yaml)"
bash "${ROOT_DIR}/scripts/run_live.sh"

echo ""
echo "[2/4] Legacy Daily Candidate: strict55 (configs/strict55_candidate.yaml)"
bash "${ROOT_DIR}/scripts/run_live_strict55_candidate.sh"

echo ""
echo "[3/4] NEW Weekly Low-Turnover Primary: final28 Top20 T=20 Blend50_50_MA20"
UNIVERSE=final28 bash "${ROOT_DIR}/scripts/run_live_weekly_lowturn.sh"

echo ""
echo "[4/4] NEW Weekly Low-Turnover High-Capacity: strict55 Top30 T=20 Blend50_50_MA20"
UNIVERSE=strict55 bash "${ROOT_DIR}/scripts/run_live_weekly_lowturn.sh"

echo ""
echo "================================================================================"
echo " Side-by-Side Live Run Summary"
echo "================================================================================"
"${PYTHON_BIN}" - <<'PY'
import json, os
from pathlib import Path
import pandas as pd

root = Path(os.environ.get("STABLE_V1_ROOT") or Path.cwd())
tracks = [
    ("legacy_final28_h1", root / "latest"),
    ("legacy_strict55_h1", root / "latest_strict55_candidate"),
    ("weekly_final28_T20", root / "latest_weekly_lowturn_final28"),
    ("weekly_strict55_T20", root / "latest_weekly_lowturn_strict55"),
]
rows = []
for name, d in tracks:
    sp = d / "summary.json"
    if not sp.exists():
        rows.append({"track": name, "status": "MISSING"})
        continue
    s = json.loads(sp.read_text(encoding="utf-8"))
    port = s.get("portfolio") or {}
    timing = s.get("timing") or {}
    top_p = d / "top_candidates.csv"
    top3 = ""
    if top_p.exists():
        tdf = pd.read_csv(top_p, dtype={"symbol": str})
        top3 = ",".join(tdf["symbol"].head(3).tolist())
    rows.append(
        {
            "track": name,
            "cutoff": s.get("data_cutoff_date", ""),
            "h": s.get("horizon", ""),
            "rank": s.get("ranking_mode", "composite"),
            "ok_grps": s.get("group_count", 0),
            "top_k": s.get("top_candidates_rows", 0),
            "failed": s.get("failed_symbols_count", 0),
            "exposure": f"{port['target_exposure']:.0%}" if "target_exposure" in port else "100%(raw)",
            "timing": timing.get("note", "-"),
            "holdings": port.get("n_target_holdings", "-"),
            "turn": f"{port['est_one_way_turnover']:.1%}" if "est_one_way_turnover" in port else "-",
            "top3": top3,
        }
    )
print(pd.DataFrame(rows).to_string(index=False))
PY
