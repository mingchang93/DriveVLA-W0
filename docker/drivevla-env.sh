#!/bin/bash
# Activates the baked environment. Sourced by the launchers and available as
# /etc/profile.d/drivevla.sh for `docker exec ... bash -lc`.
source /opt/venv-hif8/bin/activate
export PYTHONPATH="/opt/DriveVLA-W0:/opt/DriveVLA-W0/reference/Qwen2.5-VL/qwen-vl-finetune${PYTHONPATH:+:$PYTHONPATH}"
cd /opt/DriveVLA-W0 || return 1
