#!/usr/bin/env bash
# Preserve superseded DeepSpeed optimizer states off the shared filesystem.
#
# Model weights remain in every checkpoint on SFS. For checkpoints older than
# the newest one, move global_step* optimizer state to a53 local disk and leave
# a symlink at the original path. This keeps resume paths valid on a53 without
# deleting optimizer state.
set -uo pipefail
export TZ=Asia/Shanghai

RUNS=/mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs
OPS=/mnt/sfs_turbo/zyc/drivevla-w0-zyc/ops
ARCHIVE=/root/hif8_checkpoint_archive_20261129
LOG=$OPS/hif8_optim_state_archive_20261129.log
PATTERN='pt_dts196_i200_disjoint2va_20261129_s{42,43,44}'

mkdir -p "$ARCHIVE"

say() {
  printf '[%s] [optim-archive] %s\n' "$(date '+%F %T %Z')" "$*" | tee -a "$LOG"
}

free_kb() {
  df -Pk / | awk 'NR==2 {print $4}'
}

archive_one() {
  local run=$1 checkpoint=$2 gs target parent
  gs=$(find "$checkpoint" -maxdepth 1 -type d -name 'global_step*' | sort | tail -1)
  [ -n "$gs" ] || return 0
  [ -L "$gs" ] && return 0
  parent=$(basename "$checkpoint")
  target=$ARCHIVE/$(basename "$run")/$parent
  [ "$(free_kb)" -gt $((20 * 1024 * 1024)) ] ||
    return 0
  mkdir -p "$target"
  if [ -e "$target/$(basename "$gs")" ]; then
    say "archive target already exists; leaving source untouched: $target/$(basename "$gs")"
    return 0
  fi
  say "moving $(basename "$gs") from $run/$parent to $target"
  mv "$gs" "$target/" || {
    say "move failed for $gs"
    return 1
  }
  ln -s "$target/$(basename "$gs")" "$gs"
  say "preserved and linked: $gs -> $target/$(basename "$gs")"
}

say "started; local free before=$(free_kb) KiB"
while :; do
  for seed in 42 43 44; do
    run=$RUNS/pt_dts196_i200_disjoint2va_20261129_s${seed}
    [ -d "$run" ] || continue
    mapfile -t checkpoints < <(
      find "$run" -maxdepth 1 -type d -name 'checkpoint-*' -printf '%f\n' |
        sort -V
    )
    [ "${#checkpoints[@]}" -ge 2 ] || continue
    latest=${checkpoints[-1]}
    for checkpoint_name in "${checkpoints[@]}"; do
      [ "$checkpoint_name" = "$latest" ] && continue
      archive_one "$run" "$run/$checkpoint_name" || true
    done
  done
  say "heartbeat: local_free=$(free_kb) KiB shared_free=$(df -Pk /mnt/sfs_turbo | awk 'NR==2 {print $4}') KiB"
  sleep 300
done
