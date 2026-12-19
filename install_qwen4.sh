#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON_BIN=""
for _cand in "${VIRTUAL_ENV:+${VIRTUAL_ENV}/bin/python}" "${SCRIPT_DIR}/.venv/bin/python" python3.13 python3.12 python3.11 python3.10 python3 python; do
    [[ -n "${_cand}" ]] || continue
    if [[ "${_cand}" == */* ]]; then
        [[ -x "${_cand}" ]] || continue
        _bin="${_cand}"
    else
        _bin="$(command -v "${_cand}" 2>/dev/null || true)"
        [[ -n "${_bin}" ]] || continue
    fi
    if "${_bin}" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
        PYTHON_BIN="${_bin}"
        break
    fi
done

if [[ -z "${PYTHON_BIN}" ]]; then
    echo '{"status":"ERROR","error":"python3 (3.10+, or 3.11-3.13 for oMLX) is required on PATH."}' >&2
    exit 1
fi

HAS_MLX_FLAG=0
for _arg in "$@"; do
    case "${_arg}" in
        --with-mlx|--mlx-only|--macos-omlx)
            HAS_MLX_FLAG=1
            break
            ;;
    esac
done

if [[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" && "${HAS_MLX_FLAG}" -eq 0 ]]; then
    echo "Hint: For Apple Silicon macOS (oMLX v0.8.6rc1 256K + Lightning MTP, zero GGUF), run ./install_qwen4_macos.sh" >&2
fi

# Usage: ./install_qwen4.sh [--quant UNBOUND-RCO-IQ3_XXS|GSQ-RCO-IQ3_XXS|GSQ-RCO-IQ3_S|GSQ-RCO-IQ2_S|UD-IQ3_S|UD-IQ4_XS|UD-Q4_K_M|UD-Q4_K_XL|UD-Q6_K_XL|Q8_0|BF16] [--lang_pack none|cz|full] [--with-mlx] [--mlx-only] [--macos-omlx] [--non-interactive] [--dry-run]
exec "${PYTHON_BIN}" "${SCRIPT_DIR}/install.py" --model qwen4 --profile scientific_full "$@"
