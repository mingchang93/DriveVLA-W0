#!/usr/bin/env bash
# 2026-12-09 — one node of the grouped 6-seed batch: train, then zero-shot eval.
#
# Armed for 00:00 CST via TARGET_AT, honoured by the training queue. After the
# training queue exits, this node builds the eval views and scores its share of
# the 18 zero-shot arms (8 new grouped + 10 ungrouped). PDMS is serialized by the
# shared lock inside the eval script, so node order does not matter.
set -uo pipefail
export TZ=Asia/Shanghai

NODE=${1:?usage: run_grouped6_node.sh <a51|a52|a53|a54>}
# tmux drops the client environment, so the gate lives in the script.
export TARGET_AT=${TARGET_AT:-"2026-12-09 00:00:00"}
OPS=/mnt/sfs_turbo/lmc/ops_grouped6_20261209
EVOPS=/mnt/sfs_turbo/lmc/ops_zeroshot4k_20261208
LOG=$OPS/$NODE.chain.log

say() {
  printf '[%s] [chain-%s] %s\n' "$(date '+%F %T %Z')" "$NODE" "$*" |
    tee -a "$LOG"
}

case "$NODE" in
  a51) EVALS="zs4k_cts196_s42_grouped zs4k_cts196_s42_ungrouped zs4k_bf16_s42_grouped zs4k_bf16_s42_ungrouped zs4k_cts196_s44_grouped" ;;
  a52) EVALS="zs4k_cts196_s44_ungrouped zs4k_bf16_s44_grouped zs4k_bf16_s44_ungrouped zs4k_bf16_s47_grouped zs4k_bf16_s47_ungrouped" ;;
  a53) EVALS="zs4k_cts196_s45_grouped zs4k_cts196_s45_ungrouped zs4k_cts196_s47_ungrouped zs4k_bf16_s45_grouped" ;;
  a54) EVALS="zs4k_cts196_s50_ungrouped zs4k_bf16_s50_grouped zs4k_bf16_s50_ungrouped zs4k_bf16_s45_ungrouped" ;;
  *) echo "unsupported node: $NODE" >&2; exit 2 ;;
esac

say "chain start: training first (gate ${TARGET_AT:-now}), then ${EVALS}"
bash "$OPS/queue_grouped6_20261209.sh" "$NODE" 2>&1 | tee -a "$LOG"
say "training queue exited rc=${PIPESTATUS[0]}"

say "building eval views"
bash "$OPS/zeroshot4k_prep_eval_views.sh" 2>&1 | tee -a "$LOG"

for t in $EVALS; do
  say "eval start: $t"
  TAG=$t CONTAINER=zyc-w0 bash "$EVOPS/queue_zeroshot4k_20261208.sh" "$NODE" 2>&1 |
    tee -a "$LOG"
  say "eval done rc=${PIPESTATUS[0]}: $t"
done

say "chain complete"
exec sleep 86400
