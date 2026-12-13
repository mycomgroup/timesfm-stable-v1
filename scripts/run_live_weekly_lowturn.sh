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
  echo "stable-v1 weekly_lowturn: no Python >= 3.10 interpreter found"
  exit 1
fi

UNIVERSE="${UNIVERSE:-final28}" # final28 (primary) | strict55 (high-capacity)
CONFIG_PATH="${CONFIG_PATH:-${ROOT_DIR}/configs/weekly_lowturn_${UNIVERSE}.yaml}"

if [ ! -f "${CONFIG_PATH}" ]; then
  echo "stable-v1 weekly_lowturn: missing config ${CONFIG_PATH}"
  exit 1
fi

ARGS=(
  -m timesfm_stable_v1.cli
  --config "${CONFIG_PATH}"
  run-live
)

if [ -n "${PROVIDER:-}" ]; then
  ARGS+=(--provider "${PROVIDER}")
fi
if [ -n "${MARKET_DUCKDB:-}" ]; then
  ARGS+=(--market-duckdb "${MARKET_DUCKDB}")
fi
if [ -n "${INDEX_DUCKDB:-}" ]; then
  ARGS+=(--index-duckdb "${INDEX_DUCKDB}")
fi
if [ -n "${START_DATE:-}" ]; then
  ARGS+=(--start "${START_DATE}")
fi
if [ -n "${END_DATE:-}" ]; then
  ARGS+=(--end "${END_DATE}")
fi
if [ -n "${TOP_K:-}" ]; then
  ARGS+=(--top-k "${TOP_K}")
fi
if [ -n "${MIN_PRICE:-}" ]; then
  ARGS+=(--min-price "${MIN_PRICE}")
fi
if [ -n "${MIN_AVG_AMOUNT_20D:-}" ]; then
  ARGS+=(--min-avg-amount-20d "${MIN_AVG_AMOUNT_20D}")
fi
if [ -n "${TIMING_MODE:-}" ]; then
  ARGS+=(--timing-mode "${TIMING_MODE}")
fi
if [ -n "${PORTFOLIO_STATE:-}" ]; then
  ARGS+=(--portfolio-state "${PORTFOLIO_STATE}")
fi
if [ "${DRY_RUN_STATE:-0}" = "1" ]; then
  ARGS+=(--dry-run-state)
fi
if [ -n "${OUTPUT_DIR:-}" ]; then
  ARGS+=(--output-dir "${OUTPUT_DIR}")
fi

echo "=== Running stable-v1 weekly low-turnover live (${UNIVERSE}, provider=${PROVIDER:-config-default}) ==="
"${PYTHON_BIN}" "${ARGS[@]}"
