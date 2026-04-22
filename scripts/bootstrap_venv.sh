#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VENV_DIR="${ROOT_DIR}/.venv"

find_python_bin() {
  if [ -n "${PYTHON_BIN:-}" ]; then
    echo "${PYTHON_BIN}"
    return 0
  fi

  local candidates=(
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
  echo "stable-v1 runtime requires Python >= 3.10, but no compatible interpreter was found"
  exit 1
fi

PY_VERSION="$("${PYTHON_BIN}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")')"
"${PYTHON_BIN}" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' || {
  echo "stable-v1 runtime requires Python >= 3.10, current: ${PY_VERSION}"
  exit 1
}

if [ -x "${VENV_DIR}/bin/python" ]; then
  EXISTING_VENV_MM="$("${VENV_DIR}/bin/python" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
  TARGET_MM="$("${PYTHON_BIN}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
  if [ "${EXISTING_VENV_MM}" != "${TARGET_MM}" ]; then
    echo "Recreating venv: existing Python ${EXISTING_VENV_MM}, target Python ${TARGET_MM}"
    rm -rf "${VENV_DIR}"
  fi
fi

echo "Using Python ${PY_VERSION} from ${PYTHON_BIN}"
"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
python -m ensurepip --upgrade >/dev/null 2>&1 || true
python -m pip --version
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e "${ROOT_DIR}"

echo "venv ready: ${VENV_DIR}"
echo "project package installed from pyproject.toml"
