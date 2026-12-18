#!/usr/bin/env bash
# Run the a54 probe chain once, then leave the pane alive for inspection.
set -uo pipefail
log=${1:?usage: run_probe_once.sh <log>}
bash /mnt/sfs_turbo/lmc/DriveVLA-W0/tools/zyc/arm_a54_probe_20261203.sh >>"$log" 2>&1
echo "[$(date '+%F %T %Z')] probe chain rc=$?" >>"$log"
exec bash
