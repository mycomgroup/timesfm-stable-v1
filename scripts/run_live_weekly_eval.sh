#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
export STABLE_V1_ROOT="${ROOT_DIR}"
export PYTHONPATH="${ROOT_DIR}/app${PYTHONPATH:+:${PYTHONPATH}}"

RUN_NAME="${1:-${RUN_NAME:-weekly_eval_20260422_151230}}"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-${ROOT_DIR}/artifacts/weekly_eval_live/${RUN_NAME}}"
CONFIG_PATH="${CONFIG_PATH:-${ARTIFACT_ROOT}/${RUN_NAME}.yaml}"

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
  echo "stable-v1 weekly-eval live: no Python >= 3.10 interpreter found"
  exit 1
fi

if [ ! -f "${CONFIG_PATH}" ]; then
  echo "stable-v1 weekly-eval live: missing config: ${CONFIG_PATH}"
  echo "hint: run python3 stable-v1/scripts/prepare_weekly_eval_live_artifacts.py <weekly_eval_dir>"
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
if [ -n "${HORIZON:-}" ]; then
  ARGS+=(--horizon "${HORIZON}")
fi
if [ -n "${TOP_K:-}" ]; then
  ARGS+=(--top-k "${TOP_K}")
fi
if [ -n "${CONTEXT_LEN:-}" ]; then
  ARGS+=(--context-length "${CONTEXT_LEN}")
fi
if [ -n "${AKSHARE_ADJUST:-}" ]; then
  ARGS+=(--akshare-adjust "${AKSHARE_ADJUST}")
fi
if [ -n "${MODEL_DIR:-}" ]; then
  ARGS+=(--model-dir "${MODEL_DIR}")
fi
if [ -n "${OUTPUT_DIR:-}" ]; then
  ARGS+=(--output-dir "${OUTPUT_DIR}")
fi

echo "=== Running stable-v1 weekly-eval live prediction (${RUN_NAME}) ==="
echo "Config: ${CONFIG_PATH}"
"${PYTHON_BIN}" "${ARGS[@]}"
