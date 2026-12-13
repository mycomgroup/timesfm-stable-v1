#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TARGET_ROOT="${ROOT_DIR}/artifacts/frozen"

CONFIG_JSON="${1:-}"
BATCH_DIR="${2:-}"
GROUP_DEFINITIONS_DIR="${3:-}"

if [ -z "${CONFIG_JSON}" ] || [ -z "${BATCH_DIR}" ] || [ -z "${GROUP_DEFINITIONS_DIR}" ]; then
  echo "usage: bash stable-v1/scripts/freeze_artifacts.sh <config_json> <batch_dir> <group_definitions_dir>"
  exit 1
fi

TMP_DIR="${ROOT_DIR}/tmp/freeze_$$"
mkdir -p "${TMP_DIR}/data/tasks" "${TMP_DIR}/data"
cp -R "$(dirname "${CONFIG_JSON}")" "${TMP_DIR}/data/tasks/"
cp -R "${BATCH_DIR}" "${TMP_DIR}/data/tasks/"
cp -R "${GROUP_DEFINITIONS_DIR}" "${TMP_DIR}/data/"
if [ -f "${TARGET_ROOT}/manifest.json" ]; then
  cp "${TARGET_ROOT}/manifest.json" "${TMP_DIR}/manifest.json"
else
  echo "warning: ${TARGET_ROOT}/manifest.json not found; please create manifest.json before running doctor/run-live" >&2
fi

rm -rf "${TARGET_ROOT}"
mkdir -p "${ROOT_DIR}/artifacts"
mv "${TMP_DIR}" "${TARGET_ROOT}"

echo "frozen artifacts updated at ${TARGET_ROOT}"

