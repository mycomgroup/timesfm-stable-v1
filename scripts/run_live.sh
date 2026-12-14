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
    "${ROOT_DIR}/../.venv/bin/python"
    "${ROOT_DIR}/.venv/bin/python"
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
  echo "stable-v1 run_live: no Python >= 3.10 interpreter found"
  exit 1
fi

PY_VERSION="$("${PYTHON_BIN}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")')"
"${PYTHON_BIN}" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' || {
  echo "stable-v1 run_live: Python >= 3.10 is required for TimesFM runtime, current: ${PY_VERSION}"
  exit 1
}

PROVIDER="${PROVIDER:-akshare}"
MARKET_DUCKDB="${MARKET_DUCKDB:-data/market.duckdb}"
INDEX_DUCKDB="${INDEX_DUCKDB:-data/index_market.duckdb}"
HORIZON="${HORIZON:-1}"
TOP_K="${TOP_K:-20}"
CONTEXT_LEN="${CONTEXT_LEN:-}"
START_DATE="${START_DATE:-}"
END_DATE="${END_DATE:-}"
AKSHARE_ADJUST="${AKSHARE_ADJUST:-qfq}"
MODEL_DIR="${MODEL_DIR:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
RISK_MODE="${RISK_MODE:-}"
RANKING_MODE="${RANKING_MODE:-}"
MIN_PRICE="${MIN_PRICE:-}"
MIN_AVG_AMOUNT_20D="${MIN_AVG_AMOUNT_20D:-}"
MAX_PER_GROUP="${MAX_PER_GROUP:-}"
HOLDINGS_FILE="${HOLDINGS_FILE:-}"
BUFFER_BUY_K="${BUFFER_BUY_K:-}"
BUFFER_HOLD_RANK="${BUFFER_HOLD_RANK:-}"
BUFFER_MAX_PER_GROUP="${BUFFER_MAX_PER_GROUP:-}"
BUFFER_MIN_PRICE="${BUFFER_MIN_PRICE:-}"
BUFFER_MIN_AVG_AMOUNT_20D="${BUFFER_MIN_AVG_AMOUNT_20D:-}"
CAPITAL="${CAPITAL:-}"

ARGS=(
  -m timesfm_stable_v1.cli
  run-live
)

if [ -n "${PROVIDER}" ]; then
  ARGS+=(--provider "${PROVIDER}")
fi
if [ -n "${MARKET_DUCKDB}" ]; then
  ARGS+=(--market-duckdb "${MARKET_DUCKDB}")
fi
if [ -n "${INDEX_DUCKDB}" ]; then
  ARGS+=(--index-duckdb "${INDEX_DUCKDB}")
fi
if [ -n "${HORIZON}" ]; then
  ARGS+=(--horizon "${HORIZON}")
fi
if [ -n "${TOP_K}" ]; then
  ARGS+=(--top-k "${TOP_K}")
fi
if [ -n "${AKSHARE_ADJUST}" ]; then
  ARGS+=(--akshare-adjust "${AKSHARE_ADJUST}")
fi
if [ -n "${CONTEXT_LEN}" ]; then
  ARGS+=(--context-length "${CONTEXT_LEN}")
fi
if [ -n "${START_DATE}" ]; then
  ARGS+=(--start "${START_DATE}")
fi
if [ -n "${END_DATE}" ]; then
  ARGS+=(--end "${END_DATE}")
fi
if [ -n "${MODEL_DIR}" ]; then
  ARGS+=(--model-dir "${MODEL_DIR}")
fi
if [ -n "${OUTPUT_DIR}" ]; then
  ARGS+=(--output-dir "${OUTPUT_DIR}")
fi
if [ -n "${RISK_MODE}" ]; then
  ARGS+=(--risk-mode "${RISK_MODE}")
fi
if [ -n "${RANKING_MODE}" ]; then
  ARGS+=(--ranking-mode "${RANKING_MODE}")
fi
if [ -n "${MIN_PRICE}" ]; then
  ARGS+=(--min-price "${MIN_PRICE}")
fi
if [ -n "${MIN_AVG_AMOUNT_20D}" ]; then
  ARGS+=(--min-avg-amount-20d "${MIN_AVG_AMOUNT_20D}")
fi
if [ -n "${MAX_PER_GROUP}" ]; then
  ARGS+=(--max-per-group "${MAX_PER_GROUP}")
fi
if [ -n "${HOLDINGS_FILE}" ]; then
  ARGS+=(--holdings-file "${HOLDINGS_FILE}")
fi
if [ -n "${BUFFER_BUY_K}" ]; then
  ARGS+=(--buffer-buy-k "${BUFFER_BUY_K}")
fi
if [ -n "${BUFFER_HOLD_RANK}" ]; then
  ARGS+=(--buffer-hold-rank "${BUFFER_HOLD_RANK}")
fi
if [ -n "${BUFFER_MAX_PER_GROUP}" ]; then
  ARGS+=(--buffer-max-per-group "${BUFFER_MAX_PER_GROUP}")
fi
if [ -n "${BUFFER_MIN_PRICE}" ]; then
  ARGS+=(--buffer-min-price "${BUFFER_MIN_PRICE}")
fi
if [ -n "${BUFFER_MIN_AVG_AMOUNT_20D}" ]; then
  ARGS+=(--buffer-min-avg-amount-20d "${BUFFER_MIN_AVG_AMOUNT_20D}")
fi
if [ -n "${CAPITAL}" ]; then
  ARGS+=(--capital "${CAPITAL}")
fi

echo "=== Running stable-v1 live prediction (${PROVIDER}) ==="
"${PYTHON_BIN}" "${ARGS[@]}"
