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
    "python"
    "python3.12"
    "python3.11"
    "python3.10"
    "python3"
  )
  local candidate
  for candidate in "${candidates[@]}"; do
    if [ -x "${candidate}" ]; then
      if "${candidate}" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
        echo "${candidate}"
        return 0
      fi
    elif command -v "${candidate}" >/dev/null 2>&1; then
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
  echo "stable-v1 sync_duckdb: no Python >= 3.10 interpreter found"
  exit 1
fi

CONFIG_FILE="${CONFIG_FILE:-${ROOT_DIR}/configs/strict55_candidate.yaml}"
PROVIDER="${PROVIDER:-eastmoney}"
MARKET_DUCKDB="${MARKET_DUCKDB:-${ROOT_DIR}/data/market.duckdb}"
INDEX_DUCKDB="${INDEX_DUCKDB:-${ROOT_DIR}/data/index_market.duckdb}"
LOOKBACK_DAYS="${LOOKBACK_DAYS:-420}"
OVERLAP_DAYS="${OVERLAP_DAYS:-5}"

ARGS=(
  -m timesfm_stable_v1.cli
  --config "${CONFIG_FILE}"
  sync-duckdb
  --provider "${PROVIDER}"
  --market-duckdb "${MARKET_DUCKDB}"
  --index-duckdb "${INDEX_DUCKDB}"
  --lookback-days "${LOOKBACK_DAYS}"
  --overlap-days "${OVERLAP_DAYS}"
)

exec "${PYTHON_BIN}" "${ARGS[@]}" "$@"
