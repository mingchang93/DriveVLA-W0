#!/usr/bin/env bash
# 在 a52 上构建。a53 根分区只剩 5 GB，不要在那构建。
set -euo pipefail

CTX=${CTX:-/mnt/sfs_turbo/lmc/docker-hif8-build}
TAG=${TAG:-drivevla-w0-hif8:qwen-hif8-6ccc0c1}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

cp -f "$HERE/Dockerfile" "$CTX/Dockerfile"
cp -f "$HERE/drivevla-env.sh" "$CTX/drivevla-env.sh"

docker build -t "$TAG" "$CTX"
docker image ls "$TAG" --format '{{.Repository}}:{{.Tag}} {{.Size}} {{.ID}}'
