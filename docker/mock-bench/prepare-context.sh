#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SOURCE_VENV="${1:-/mnt/sfs_turbo/lmc/venv-hif8}"
DEST="${ROOT}/docker/mock-bench/runtime/venv"

if [[ ! -x "${SOURCE_VENV}/bin/python" ]]; then
    echo "missing source virtualenv: ${SOURCE_VENV}" >&2
    exit 1
fi

rm -rf "$(dirname "$DEST")"
mkdir -p "$(dirname "$DEST")"
cp -a "$SOURCE_VENV" "$DEST"

echo "prepared ${DEST}"
echo "build with:"
echo "  docker build -f docker/mock-bench/Dockerfile -t drivevla-qwen3vl-bench:20261208 ."
