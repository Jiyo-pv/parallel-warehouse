#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DIST_DIR="${REPO_ROOT}/dist"
STAGE_NAME="WarehouseSim-linux"
STAGE_DIR="${DIST_DIR}/${STAGE_NAME}"
ARCHIVE_PATH="${DIST_DIR}/${STAGE_NAME}.tar.gz"

echo "[package.sh] Building C engines..."
bash "${SCRIPT_DIR}/build.sh"

rm -rf "${STAGE_DIR}"
mkdir -p "${STAGE_DIR}/engine/build"

for bin in engine_serial engine_omp engine_mpi bench_kernels; do
    if [[ -f "${REPO_ROOT}/engine/build/${bin}" ]]; then
        cp "${REPO_ROOT}/engine/build/${bin}" "${STAGE_DIR}/engine/build/"
    fi
done

cp -r "${REPO_ROOT}/app" "${STAGE_DIR}/app"
cp "${REPO_ROOT}/requirements.txt" "${STAGE_DIR}/"
if [[ -f "${REPO_ROOT}/README.md" ]]; then
    cp "${REPO_ROOT}/README.md" "${STAGE_DIR}/"
fi

cat > "${STAGE_DIR}/run.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${HERE}"
if [[ -f "app/main.py" ]]; then
    exec python3 -m app.main "$@"
else
    echo "app/main.py is not present yet. Starting cluster worker instead..."
    exec python3 -m app.cluster --worker "$@"
fi
EOF
chmod +x "${STAGE_DIR}/run.sh"

tar -C "${DIST_DIR}" -czf "${ARCHIVE_PATH}" "${STAGE_NAME}"
echo "[package.sh] Created ${ARCHIVE_PATH}"
