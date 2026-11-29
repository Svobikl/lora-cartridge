#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
else
    echo '{"status":"ERROR","error":"python3 (3.11+) is required on PATH."}' >&2
    exit 1
fi

# Supports --include-homelab, --build-llama-cpp, --with-mlx (opt-in experimental Apple Silicon MLX), --dry-run
exec "${PYTHON_BIN}" "${SCRIPT_DIR}/install.py" "$@"
