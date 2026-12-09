#!/usr/bin/env bash
# 2026-12-08 — zero-shot full-navtest PDMS for the four seed-43 4k pretrain checkpoints.
#
#   a51: BF16    s43 grouped      zs4k_bf16_s43_grouped
#   a52: CTS-196 s43 grouped      zs4k_cts196_s43_grouped
#   a53: BF16    s43 ungrouped    zs4k_bf16_s43_ungrouped
#   a54: CTS-196 s43 ungrouped    zs4k_cts196_s43_ungrouped
#
# One arm per node, 8 cards, full navtest (12,146 scenes). Inference runs in
# parallel across nodes; PDMS scoring is serialized by the lock inside
# eval_concurrent_inference_serial_score.sh because the navsim workspace and its
# metric cache are shared.
#
# These are zero-shot numbers: nuPlan-pretrained weights, no NAVSIM SFT, scored
# with the navsim action normalizer. They are comparable to the 11-2x zero-shot
# pretrain block in HANDOFF.md (0.53-0.63 PDMS) and to each other, not to any SFT
# number.
#
# Usage:
#   bash queue_zeroshot4k_20261208.sh <a51|a52|a53|a54> [--score-only]
#   TARGET_AT="2026-12-09 08:00:00" bash queue_zeroshot4k_20261208.sh a51
#
# Prerequisite: bash zeroshot4k_prep_eval_views.sh  (must print PREP: 4/4 views ready)
set -uo pipefail
export TZ=Asia/Shanghai

NODE=${1:?usage: queue_zeroshot4k_20261208.sh <a51|a52|a53|a54> [--score-only]}
SCORE_ONLY=0
for arg in "$@"; do
  [ "$arg" = "--score-only" ] && SCORE_ONLY=1
done

TARGET_AT=${TARGET_AT:-}
FREE_HBM_MB=${FREE_HBM_MB:-8000}
NPUS=${NPUS:-8}

ROOT=${ROOT:-/mnt/sfs_turbo/lmc/DriveVLA-W0}
OPS=${OPS:-/mnt/sfs_turbo/lmc/ops_zeroshot4k_20261208}
VIEWS=${VIEWS:-/mnt/sfs_turbo/lmc/eval_views/zeroshot4k_20261208}
W=${W:-/mnt/sfs_turbo/zyc/drivevla-w0-zyc}
EVAL=${EVAL:-$ROOT/tools/zyc/eval_concurrent_inference_serial_score.sh}
LOG=$OPS/$NODE.queue.log

mkdir -p "$OPS"

case "$NODE" in
  a51) DEF_TAG=zs4k_bf16_s43_grouped ;;
  a52) DEF_TAG=zs4k_cts196_s43_grouped ;;
  a53) DEF_TAG=zs4k_bf16_s43_ungrouped ;;
  a54) DEF_TAG=zs4k_cts196_s43_ungrouped ;;
  *) echo "unsupported node: $NODE" >&2; exit 2 ;;
esac
# TAG=<name> moves any arm onto any free node; the DONE marker is per tag.
TAG=${TAG:-$DEF_TAG}

say() {
  printf '[%s] [%s] %s\n' "$(date '+%F %T %Z')" "$NODE" "$*" | tee -a "$LOG"
}

die() {
  say "!! FAILED: $*"
  printf 'node=%s tag=%s time=%s\n%s\n' \
    "$NODE" "$TAG" "$(date '+%F %T %Z')" "$*" \
    >"$OPS/${NODE}_NEEDS_ATTENTION"
  exit 1
}

hbm_max() {
  npu-smi info 2>/dev/null | grep -oE '[0-9]+ +/ +98304' |
    awk '{if ($1+0 > m) m=$1+0} END {print m+0}'
}

occupied() {
  npu-smi info 2>/dev/null | grep -oE '[0-9]+ +/ +98304' |
    awk -v t="$FREE_HBM_MB" '$1+0 > t {c++} END {print c+0}'
}

newest_csv() {
  ls -1t "$W/navsim_workspace/exp/eval_${TAG}_full"/*/*.csv 2>/dev/null | head -1
}

# rows<TAB>average_score  (the average row is token="average"; the CSV carries a
# leading unnamed index column, so token is field 2 and score is the last field)
csv_stats() {
  local csv
  csv=$(newest_csv)
  [ -n "$csv" ] || { echo "0 -"; return; }
  awk -F, 'NR>1 && $2!="average" {n++} $2=="average" {s=$NF}
           END {printf "%d %s\n", n+0, (s=="" ? "-" : s)}' "$csv"
}

wait_for_target() {
  [ -n "$TARGET_AT" ] || return 0
  local target epoch now wait
  target=$(date -d "$TARGET_AT" +%s 2>/dev/null) || die "bad TARGET_AT: $TARGET_AT"
  say "reservation gate: waiting for $TARGET_AT"
  while :; do
    now=$(date +%s)
    [ "$now" -ge "$target" ] && break
    remaining=$(( target - now ))
    # Sleep the exact remainder when it is short, so the gate opens on the second.
    sleep $(( remaining > 600 ? 600 : remaining ))
  done
  say "reservation gate open"
}

# Never reclaim someone else's work: wait for the cards, do not kill holders.
wait_for_free_npus() {
  local n=0
  while :; do
    if [ "$(occupied)" -eq 0 ]; then
      say "NPUs free (max HBM $(hbm_max) MB)"
      return 0
    fi
    n=$((n + 1))
    [ $((n % 6)) -eq 1 ] && say "waiting for NPUs: $(occupied) busy, max HBM $(hbm_max) MB"
    sleep 300
  done
}

say "queue start: tag=$TAG score_only=$SCORE_ONLY npus=$NPUS"
say "view=$VIEWS/$TAG"
[ -e "$VIEWS/$TAG/config.json" ] || die "missing eval view; run zeroshot4k_prep_eval_views.sh first"

if [ "$SCORE_ONLY" = "0" ]; then
  read -r rows score < <(csv_stats)
  if [ -e "$OPS/$TAG.DONE" ] && [ "$rows" -eq 12146 ]; then
    say "already complete: rows=$rows PDMS=$score — nothing to do"
    exit 0
  fi
  wait_for_target
  wait_for_free_npus
  rm -f "$OPS/$TAG.DONE" "$OPS/${NODE}_NEEDS_ATTENTION"
else
  say "score-only retry from $W/navsim_workspace/eval_${TAG}_full/json_output"
fi

say "eval start: $TAG"
if [ -n "${CONTAINER:-}" ]; then
  # The eval itself needs torch_npu + the venv, so it runs inside the container;
  # npu-smi / the CSV checks stay on the host.
  say "launching inside container $CONTAINER"
  docker exec "$CONTAINER" env SCORE_ONLY="$SCORE_ONLY" \
    bash "$EVAL" "$VIEWS/$TAG" "$TAG" full "$NPUS" 2>&1 | tee -a "$OPS/$NODE.$TAG.log"
else
  SCORE_ONLY=$SCORE_ONLY NPUS=$NPUS \
    bash "$EVAL" "$VIEWS/$TAG" "$TAG" full "$NPUS" 2>&1 | tee -a "$OPS/$NODE.$TAG.log"
fi
rc=${PIPESTATUS[0]}
say "eval exit rc=$rc"

read -r rows score < <(csv_stats)
if ! grep -q "EVALDONE_${TAG}_full" "$OPS/$NODE.$TAG.log" 2>/dev/null; then
  die "eval did not reach EVALDONE_${TAG}_full (rc=$rc rows=$rows)"
fi
if [ "$rows" -ne 12146 ]; then
  die "scored $rows of 12,146 scenes (rc=$rc); rerun with --score-only"
fi

say "PASS $TAG: scenes=$rows PDMS=$score"
printf 'tag=%s node=%s scenes=%s pdms=%s finished=%s\n' \
  "$TAG" "$NODE" "$rows" "$score" "$(date '+%F %T %Z')" >"$OPS/$TAG.DONE"
say "queue complete"
