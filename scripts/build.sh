#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENGINE_DIR="${REPO_ROOT}/engine"
BUILD_DIR="${ENGINE_DIR}/build"
BUILD_TYPE="${BUILD_TYPE:-Release}"

echo "[build.sh] Configuring CMake (${BUILD_TYPE})..."
cmake -S "${ENGINE_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE="${BUILD_TYPE}"

if command -v nproc >/dev/null 2>&1; then
    JOBS="$(nproc)"
else
    JOBS=4
fi

echo "[build.sh] Building targets with ${JOBS} jobs..."
cmake --build "${BUILD_DIR}" --parallel "${JOBS}"

echo "[build.sh] Built binaries in ${BUILD_DIR}:"
for bin in engine_serial engine_omp engine_mpi bench_kernels; do
    if [[ -f "${BUILD_DIR}/${bin}" ]]; then
        echo "  - ${BUILD_DIR}/${bin}"
    fi
done
