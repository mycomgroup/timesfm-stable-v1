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
  echo "stable-v1 retrain_weekly_lowturn: no Python >= 3.10 interpreter found"
  exit 1
fi

UNIVERSE="${UNIVERSE:-all}" # final28 | strict55 | all
PROVIDER="${PROVIDER:-eastmoney}"
AS_OF_DATE="${AS_OF_DATE:-$(date +%Y-%m-%d)}"
TRAIN_DAYS="${TRAIN_DAYS:-200}"
RIDGE_ALPHA="${RIDGE_ALPHA:-0.1}"

run_one() {
  local uni="$1"
  local src_cfg="$2"
  local out_root="${ROOT_DIR}/artifacts/weekly_lowturn_${uni}"

  local ARGS=(
    -m timesfm_stable_v1.cli
    retrain-weekly
    --source-config "${src_cfg}"
    --universe-name "${uni}"
    --as-of-date "${AS_OF_DATE}"
    --output-root "${out_root}"
    --provider "${PROVIDER}"
    --horizon 5
    --context-length 30
    --train-days "${TRAIN_DAYS}"
    --ridge-alpha "${RIDGE_ALPHA}"
  )
  if [ -n "${MARKET_DUCKDB:-}" ]; then
    ARGS+=(--market-duckdb "${MARKET_DUCKDB}")
  fi
  if [ -n "${INDEX_DUCKDB:-}" ]; then
    ARGS+=(--index-duckdb "${INDEX_DUCKDB}")
  fi
  if [ -n "${MARKET_PARQUET:-}" ]; then
    ARGS+=(--market-parquet "${MARKET_PARQUET}")
  fi
  if [ -n "${TARGET_MODE:-}" ]; then
    ARGS+=(--target-mode "${TARGET_MODE}")
  fi
  if [ -n "${FEATURE_SET:-}" ]; then
    ARGS+=(--feature-set "${FEATURE_SET}")
  fi

  echo "=== Retraining weekly low-turnover adapters: ${uni} (as_of=${AS_OF_DATE}, provider=${PROVIDER}) ==="
  "${PYTHON_BIN}" "${ARGS[@]}"
}

case "${UNIVERSE}" in
  final28)
    run_one "final28" "${ROOT_DIR}/configs/production.yaml"
    ;;
  strict55)
    run_one "strict55" "${ROOT_DIR}/configs/strict55_candidate.yaml"
    ;;
  all)
    run_one "final28" "${ROOT_DIR}/configs/production.yaml"
    run_one "strict55" "${ROOT_DIR}/configs/strict55_candidate.yaml"
    ;;
  *)
    echo "Unsupported UNIVERSE=${UNIVERSE} (expected final28|strict55|all)"
    exit 1
    ;;
esac
