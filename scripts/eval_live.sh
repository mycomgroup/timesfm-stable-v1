#!/bin/bash
set -euo pipefail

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
    "python3.12"
    "python3.11"
    "python3.10"
    "python3"
  )
  local candidate
  for candidate in "${candidates[@]}"; do
    if [ -x "${candidate}" ] || command -v "${candidate}" >/dev/null 2>&1; then
      if "${candidate}" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
        echo "${candidate}"
        return 0
      fi
    fi
  done
  return 1
}

PYTHON_BIN="$(find_python_bin || true)"
if [ -z "${PYTHON_BIN}" ]; then
  echo "stable-v1 eval_live: no Python >= 3.10 interpreter found"
  exit 1
fi

PROVIDER="${PROVIDER:-duckdb}"
MARKET_DUCKDB="${MARKET_DUCKDB:-data/market.duckdb}"
RUNS_DIR="${RUNS_DIR:-${ROOT_DIR}/runs}"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/runs/live_eval_report}"
PROFILE_FILTER="${PROFILE_FILTER:-}"

ARGS=(
  -m timesfm_stable_v1.cli
  eval-live
  --provider "${PROVIDER}"
  --market-duckdb "${MARKET_DUCKDB}"
  --runs-dir "${RUNS_DIR}"
  --out-dir "${OUT_DIR}"
)

if [ -n "${PROFILE_FILTER}" ]; then
  ARGS+=(--profile-filter "${PROFILE_FILTER}")
fi

echo "=== Running stable-v1 post-market live evaluation (${PROVIDER}) ==="
"${PYTHON_BIN}" "${ARGS[@]}"
