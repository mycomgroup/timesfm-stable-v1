#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
REPO_ROOT="$(cd "${ROOT_DIR}/.." && pwd)"
CANDIDATE_ROOT="${ROOT_DIR}/artifacts/strict55_candidate"

STRICT_CONFIG_JSON="${1:-${REPO_ROOT}/data/tasks/seed_stage2_strict55/seed_stage2_strict55_stable_config.json}"
STRICT_BATCH_DIR="${2:-${REPO_ROOT}/data/tasks/seed_stage2_strict55_batch_prepared}"
GROUP_DEFINITIONS_DIR="${3:-${REPO_ROOT}/data/group_definitions_all}"

if [ ! -f "${STRICT_CONFIG_JSON}" ]; then
  echo "missing strict config json: ${STRICT_CONFIG_JSON}"
  exit 1
fi
if [ ! -d "${STRICT_BATCH_DIR}" ]; then
  echo "missing strict batch dir: ${STRICT_BATCH_DIR}"
  exit 1
fi
if [ ! -d "${GROUP_DEFINITIONS_DIR}" ]; then
  echo "missing group definitions dir: ${GROUP_DEFINITIONS_DIR}"
  exit 1
fi

TMP_DIR="${ROOT_DIR}/tmp/strict55_candidate_$$"
mkdir -p "${TMP_DIR}/data/tasks" "${TMP_DIR}/data"

cp -R "$(dirname "${STRICT_CONFIG_JSON}")" "${TMP_DIR}/data/tasks/"
cp -R "${STRICT_BATCH_DIR}" "${TMP_DIR}/data/tasks/"
cp -R "${GROUP_DEFINITIONS_DIR}" "${TMP_DIR}/data/"

STRICT_CONFIG_BASENAME="$(basename "$(dirname "${STRICT_CONFIG_JSON}")")"
STRICT_BATCH_BASENAME="$(basename "${STRICT_BATCH_DIR}")"
GROUP_DEFS_BASENAME="$(basename "${GROUP_DEFINITIONS_DIR}")"

cat > "${TMP_DIR}/manifest.json" <<EOF
{
  "artifact_version": "stable-v1-strict55-candidate-$(date +%Y%m%d_%H%M%S)",
  "created_at": "$(date +%Y-%m-%dT%H:%M:%S%z)",
  "selection": {
    "name": "seed_stage2_strict55",
    "description": "Strict55 candidate artifacts prepared without touching production frozen assets.",
    "source_batch": "data/tasks/${STRICT_BATCH_BASENAME}",
    "selection_source": "data/tasks/${STRICT_CONFIG_BASENAME}/strict55_seed_list.csv"
  },
  "frozen": {
    "config_json": "artifacts/strict55_candidate/data/tasks/${STRICT_CONFIG_BASENAME}/$(basename "${STRICT_CONFIG_JSON}")",
    "batch_dir": "artifacts/strict55_candidate/data/tasks/${STRICT_BATCH_BASENAME}",
    "stage2_best_groups_csv": "artifacts/strict55_candidate/data/tasks/${STRICT_BATCH_BASENAME}/stage2_best_groups.csv",
    "group_definitions_dir": "artifacts/strict55_candidate/data/${GROUP_DEFS_BASENAME}",
    "group_definition_file_count": $(find "${GROUP_DEFINITIONS_DIR}" -maxdepth 1 -name '*.json' | wc -l | tr -d ' ')
  },
  "vendor": {
    "model_dir": "artifacts/vendor/local_timesfm_model",
    "timesfm_src_dir": "artifacts/vendor/timesfm-master/src"
  },
  "runtime_contract": {
    "required_outputs": [
      "top_candidates.csv",
      "all_group_predictions.csv",
      "summary.json"
    ],
    "additional_outputs": [
      "failed_symbols.csv",
      "group_run_summary.csv",
      "run.log",
      "runtime_config.json",
      "artifact_runtime_manifest.json"
    ]
  }
}
EOF

rm -rf "${CANDIDATE_ROOT}"
mkdir -p "${ROOT_DIR}/artifacts"
mv "${TMP_DIR}" "${CANDIDATE_ROOT}"

echo "strict55 candidate artifacts prepared at ${CANDIDATE_ROOT}"
