#!/usr/bin/env bash
# 2026-12-08 — all four zero-shot 4k navtest arms, sequentially on a54.
#
# One inference at a time (each arm takes all 8 cards); PDMS scoring is CPU-only
# and additionally serialized by the shared full-eval lock, so the chain never
# runs two inferences on this node. The first tag is already in flight from the
# 11:00 arm; this waits for it instead of duplicating it.
set -uo pipefail
export TZ=Asia/Shanghai

NODE=a54
OPS=${OPS:-/mnt/sfs_turbo/lmc/ops_zeroshot4k_20261208}
cd "$OPS" || exit 1
export CONTAINER=zyc-w0

TAGS="zs4k_cts196_s43_ungrouped zs4k_bf16_s43_ungrouped zs4k_bf16_s43_grouped zs4k_cts196_s43_grouped"

say() {
  printf '[%s] [chain] %s\n' "$(date '+%F %T %Z')" "$*" | tee -a "$OPS/$NODE.chain.log"
}

inflight() {
  pgrep -f "eval_concurrent_inference_serial_score.sh.*$1" >/dev/null 2>&1
}

say "chain start; tags: $TAGS"
for t in $TAGS; do
  while inflight "$t" && [ ! -e "$OPS/$t.DONE" ]; do
    say "waiting for in-flight $t"
    sleep 60
  done
  if [ -e "$OPS/$t.DONE" ]; then
    say "$t already DONE: $(cat "$OPS/$t.DONE")"
    continue
  fi
  say "$t: free SFS $(df -h /mnt/sfs_turbo | tail -1 | awk '{print $4}')"
  TAG=$t bash "$OPS/queue_zeroshot4k_20261208.sh" "$NODE" 2>&1 | tee -a "$OPS/$NODE.chain.log"
  if [ -e "$OPS/$t.DONE" ]; then
    say "$t PASS: $(cat "$OPS/$t.DONE")"
  else
    say "$t FAILED"
    [ -e "$OPS/${NODE}_NEEDS_ATTENTION" ] &&
      mv "$OPS/${NODE}_NEEDS_ATTENTION" "$OPS/${NODE}_NEEDS_ATTENTION.$t"
  fi
done
say "chain complete"
exec sleep 86400
