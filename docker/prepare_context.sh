#!/usr/bin/env bash
# 在装有 /mnt/sfs_turbo 和 docker 的机器上执行（a52）：把代码、venv、解释器
# 整理成 docker 构建上下文。不改任何缺省路径，只把环境从 /mnt 搬到 /opt。
set -euo pipefail

REF=${REF:-6ccc0c1}
SRC_REPO=${SRC_REPO:-/mnt/sfs_turbo/lmc/DriveVLA-W0}
VENV=${VENV:-/mnt/sfs_turbo/lmc/venv-hif8}
PYBASE=${PYBASE:-/mnt/sfs_turbo/lmc/py312-base}
CTX=${CTX:-/mnt/sfs_turbo/lmc/docker-hif8-build}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

say() { echo "[$(date '+%F %T')] $*"; }
die() { echo "FAIL: $*" >&2; exit 1; }

mkdir -p "$CTX/opt"
rm -rf "$CTX/opt/DriveVLA-W0" "$CTX/opt/venv-hif8" "$CTX/opt/py312-base"

say "code $REF"
mkdir -p "$CTX/opt/DriveVLA-W0"
git -C "$SRC_REPO" archive --format=tar "$REF" | tar -x -C "$CTX/opt/DriveVLA-W0"
test -f "$CTX/opt/DriveVLA-W0/utils/train_qwen_vla.py" || die "archive has no train_qwen_vla.py"
test -f "$CTX/opt/DriveVLA-W0/reference/transformers/src/transformers/__init__.py" \
  || die "archive has no reference/transformers"

say "copy venv + interpreter"
cp -a "$VENV"   "$CTX/opt/venv-hif8"
cp -a "$PYBASE" "$CTX/opt/py312-base"

say "relocate venv"
cat > "$CTX/opt/venv-hif8/pyvenv.cfg" <<'EOF'
home = /opt/py312-base/bin
include-system-site-packages = false
version = 3.12.15
executable = /opt/py312-base/bin/python3.12
command = /opt/py312-base/bin/python3.12 -m venv /opt/venv-hif8
EOF
ln -sfn /opt/py312-base/bin/python3.12 "$CTX/opt/venv-hif8/bin/python3.12"
find "$CTX/opt/venv-hif8/bin" -type f \
  -exec sed -i 's|/mnt/sfs_turbo/lmc/venv-hif8|/opt/venv-hif8|g' {} +
echo /opt/DriveVLA-W0/reference/transformers/src \
  > "$CTX/opt/venv-hif8/lib/python3.12/site-packages/__editable__.transformers-4.56.0.pth"

say "relocate launchers"
Z="$CTX/opt/DriveVLA-W0/tools/zyc"
sed -i -e 's|^ROOT=/mnt/sfs_turbo/lmc/DriveVLA-W0$|ROOT=/opt/DriveVLA-W0|' \
       -e 's|^ROOT=/mnt/sfs_turbo/zyc/DriveVLA-W0$|ROOT=/opt/DriveVLA-W0|' \
       -e 's|/mnt/sfs_turbo/lmc/venv-hif8|/opt/venv-hif8|g' \
       -e 's|--sd_model_path /mnt/sfs_turbo/models/stable-diffusion-v1-5/unet|--sd_model_path "${SD_MODEL:-/mnt/sfs_turbo/models/stable-diffusion-v1-5/unet}"|' \
       "$Z"/*.sh
sed -i -e 's|^DATA=/mnt/sfs_turbo/\(.*\)$|DATA=${DATA:-/mnt/sfs_turbo/\1}|' \
       -e 's|^CAM=/mnt/sfs_turbo/\(.*\)$|CAM=${CAM:-/mnt/sfs_turbo/\1}|' \
       "$Z"/run_sft_navsim.sh "$Z"/run_sft_nodet.sh

say "assert"
grep -rn '/mnt/sfs_turbo' "$CTX/opt/venv-hif8/bin" "$CTX/opt/venv-hif8/pyvenv.cfg" \
  && die "stale path in venv bin/pyvenv.cfg"
[ "$(cat "$CTX/opt/venv-hif8/lib/python3.12/site-packages/__editable__.transformers-4.56.0.pth")" \
  = "/opt/DriveVLA-W0/reference/transformers/src" ] || die "bad editable pth"
! grep -q '/mnt/sfs_turbo/lmc/venv-hif8' "$Z"/*.sh || die "stale venv activate path"
! grep -q '^ROOT=/mnt/' "$Z"/*.sh || die "stale ROOT"

say "done. image inputs:"
du -sh "$CTX/opt/DriveVLA-W0" "$CTX/opt/venv-hif8" "$CTX/opt/py312-base"
md5sum "$CTX/opt/venv-hif8/pyvenv.cfg" \
       "$CTX/opt/venv-hif8/lib/python3.12/site-packages/__editable__.transformers-4.56.0.pth" \
       "$CTX/opt/DriveVLA-W0/utils/train_qwen_vla.py" \
       "$CTX/opt/DriveVLA-W0/reference/transformers/src/transformers/models/qwen3_vl/modeling_qwen3_vl_ross.py"
