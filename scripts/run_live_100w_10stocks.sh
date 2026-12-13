#!/bin/bash
set -euo pipefail

# Audited 100W x 10-stock daily live runner (final28 187-stock universe).
# Defaults:
#   - 100W capital (override with CAPITAL=300000 for 30W pilot)
#   - 10-buy / 30-sell buffered rebalance, max 2 per group
#   - min_price >= 5.0 RMB, 20d avg turnover >= 30M CNY, board-aware limit/halt filter
#   - Automatically reads configs/holdings.txt if present

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
export STABLE_V1_ROOT="${ROOT_DIR}"
export PYTHONPATH="${ROOT_DIR}/app${PYTHONPATH:+:${PYTHONPATH}}"

DEFAULT_HOLDINGS="${ROOT_DIR}/configs/holdings.txt"
if [ -z "${HOLDINGS_FILE:-}" ] && [ -f "${DEFAULT_HOLDINGS}" ]; then
  export HOLDINGS_FILE="${DEFAULT_HOLDINGS}"
fi

export PROVIDER="${PROVIDER:-akshare}"
export RANKING_MODE="${RANKING_MODE:-pure_signal}"
export RISK_MODE="${RISK_MODE:-filter}"
export MAX_PER_GROUP="${MAX_PER_GROUP:-2}"
export MIN_PRICE="${MIN_PRICE:-5.0}"
export MIN_AVG_AMOUNT_20D="${MIN_AVG_AMOUNT_20D:-30000000}"
export BUFFER_BUY_K="${BUFFER_BUY_K:-10}"
export BUFFER_HOLD_RANK="${BUFFER_HOLD_RANK:-30}"
export BUFFER_MAX_PER_GROUP="${BUFFER_MAX_PER_GROUP:-2}"
export BUFFER_MIN_PRICE="${BUFFER_MIN_PRICE:-5.0}"
export BUFFER_MIN_AVG_AMOUNT_20D="${BUFFER_MIN_AVG_AMOUNT_20D:-30000000}"
export CAPITAL="${CAPITAL:-1000000}"

echo "=== Running stable-v1 100W x 10-stock live (provider=${PROVIDER}, ranking=${RANKING_MODE}, capital=${CAPITAL}, holdings=${HOLDINGS_FILE:-none}) ==="
exec bash "${ROOT_DIR}/scripts/run_live.sh"
