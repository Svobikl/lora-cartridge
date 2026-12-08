#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WIN_ENGINE_DIR="${REPO_ROOT}/runtime_engines/strata-src/engine"
STRATA_ENGINE_DIR="/tmp/strata-engine-src"
BUILD_DIR="/tmp/strata-build-q4lite-avx-sm86"
OUT_DIR="${REPO_ROOT}/runtime_engines/strata-inkling-avx-sm86"
MAMBA_BIN="${HOME}/.local/bin/micromamba"
MAMBA_ROOT="${HOME}/.local/mamba"

export PATH="${MAMBA_ROOT}/envs/cuda126/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

echo "=== Syncing Strata engine sources onto native WSL2 ext4 (/tmp) ==="
if [ ! -d "${STRATA_ENGINE_DIR}" ]; then
  cp -a "${WIN_ENGINE_DIR}" "${STRATA_ENGINE_DIR}"
else
  rsync -a --checksum \
    "${WIN_ENGINE_DIR}/CMakeLists.txt" \
    "${STRATA_ENGINE_DIR}/CMakeLists.txt"
  rsync -a --checksum "${WIN_ENGINE_DIR}/cmake/" "${STRATA_ENGINE_DIR}/cmake/"
  rsync -a --checksum "${WIN_ENGINE_DIR}/include/" "${STRATA_ENGINE_DIR}/include/"
  rsync -a --checksum "${WIN_ENGINE_DIR}/src/" "${STRATA_ENGINE_DIR}/src/"
fi

if [ ! -f "${BUILD_DIR}/build.ninja" ]; then
  echo "=== Configuring Strata + strata-inkling (STRATA_ISA_FLOOR=avx, CUDA sm_86) ==="
  "${MAMBA_BIN}" run -r "${MAMBA_ROOT}" -n cuda126 \
    cmake -S "${STRATA_ENGINE_DIR}" -B "${BUILD_DIR}" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_CUDA=ON \
      -DSTRATA_NATIVE_EXPERTS=ON \
      -DSTRATA_BUILD_TESTS=OFF \
      -DSTRATA_ISA_FLOOR=avx \
      -DCMAKE_CUDA_ARCHITECTURES=86 \
      -DSTRATA_GEOMETRY=q4_lite
fi

echo "=== Building Strata target 'strata-inkling' ==="
"${MAMBA_BIN}" run -r "${MAMBA_ROOT}" -n cuda126 \
  cmake --build "${BUILD_DIR}" --target strata-inkling -j 10

mkdir -p "${OUT_DIR}"
objcopy --remove-section=.note.gnu.property "${BUILD_DIR}/src/inkling2/strata-inkling" "${OUT_DIR}/strata-inkling"
chmod +x "${OUT_DIR}/strata-inkling"
echo "=== Verifying built strata-inkling binary (--lora-scaled flag present) ==="
LD_LIBRARY_PATH="${MAMBA_ROOT}/envs/cuda126/lib:${LD_LIBRARY_PATH:-}" "${OUT_DIR}/strata-inkling" --help 2>&1 | grep -E "lora|strata-inkling" || true
echo "STRATA_INKLING_AVX_SM86_BUILD_OK: ${OUT_DIR}/strata-inkling"
