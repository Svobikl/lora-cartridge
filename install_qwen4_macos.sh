#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"
if [[ "${OS_NAME}" != "Darwin" || "${ARCH_NAME}" != "arm64" ]]; then
    echo "{\"status\":\"ERROR\",\"error\":\"install_qwen4_macos.sh requires Apple Silicon macOS (Darwin arm64); got ${OS_NAME} ${ARCH_NAME}.\"}" >&2
    exit 1
fi

PYTHON_BIN=""
for _cand in "${VIRTUAL_ENV:+${VIRTUAL_ENV}/bin/python}" "${SCRIPT_DIR}/.venv/bin/python" python3.13 python3.12 python3.11 python3 python; do
    [[ -n "${_cand}" ]] || continue
    if [[ "${_cand}" == */* ]]; then
        [[ -x "${_cand}" ]] || continue
        _bin="${_cand}"
    else
        _bin="$(command -v "${_cand}" 2>/dev/null || true)"
        [[ -n "${_bin}" ]] || continue
    fi
    if "${_bin}" -c 'import sys; sys.exit(0 if (3, 11) <= sys.version_info[:2] <= (3, 13) else 1)' 2>/dev/null; then
        PYTHON_BIN="${_bin}"
        break
    fi
done

if [[ -n "${PYTHON_BIN}" ]]; then
    # Usage: ./install_qwen4_macos.sh [--install-dir DIR] [--non-interactive] [--dry-run]
    exec "${PYTHON_BIN}" "${SCRIPT_DIR}/install.py" --model qwen4 --profile scientific_full --with-mlx --mlx-only "$@"
elif command -v uv >/dev/null 2>&1; then
    exec uv run --python 3.12 "${SCRIPT_DIR}/install.py" --model qwen4 --profile scientific_full --with-mlx --mlx-only "$@"
else
    echo '{"status":"ERROR","error":"oMLX v0.8.6rc1 requires Python 3.11, 3.12, or 3.13 (or uv) on PATH."}' >&2
    exit 1
fi
