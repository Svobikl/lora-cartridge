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

# Usage: ./install_qwen4.sh [--quant UD-IQ3_S|UD-IQ4_XS|UD-Q4_K_M|UD-Q4_K_XL|UD-Q6_K_XL|Q8_0|BF16] [--non-interactive] [--dry-run]
exec "${PYTHON_BIN}" "${SCRIPT_DIR}/install.py" --model qwen4 --profile scientific_full "$@"
