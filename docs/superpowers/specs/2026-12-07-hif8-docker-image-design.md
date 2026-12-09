# Self-contained HiF8 training image — design

Date: 2026-12-07

## Intent

Produce a Docker image that can run DriveVLA-W0 HiF8 training (nuPlan pretrain,
navsim SFT) on a different NPU server, where the model weights and the nuPlan /
NAVSIM data already exist. Today that ability depends entirely on
`/mnt/sfs_turbo`: the venv, the code and every launcher path live there, and
`zyc-w0` is just the public CANN image plus that mount. Move the container and
nothing works.

## Goals

- One image: code + Python environment + CANN user space. No SFS, no pip install
  on the target, no venv setup.
- Same numerics: bake the committed `qwen-hif8` tree and the exact venv that
  produced the existing arms, not a fresh resolve.
- Data/models supplied by the target server through documented env vars and
  mounts.

## Non-goals

- NAVSIM evaluation / PDMS scoring (needs the navsim conda env and the devkit;
  not part of training).
- The MindSpeed-MM + FSDPTurbo HiF8 line (`/mnt/sfs_turbo/zyc/hif8/`) — that is a
  different repo and environment.
- Packaging the NPU driver/firmware. Those are host bind mounts in every Ascend
  container and cannot live in the image.
- Copying data or weights into the image.

## Constraints

- Host: aarch64, Ascend 950, docker, `--privileged` (as `zyc-w0` runs today).
- The image carries CANN 9.2 user space; the target's host driver must be
  compatible with it. If the target runs another CANN major version this design
  does not apply.
- Base image is public:
  `swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.2.0-950-openeuler24.03-py3.12`
  (14.7 GB, already present on a52/a53/a54).
- The current venv's interpreter is a standalone build at
  `/mnt/sfs_turbo/lmc/py312-base` (python 3.12.15). It is shipped with the image
  so the ABI matches exactly.
- Target can pull the base image (user-confirmed).

## Approach chosen

Dockerfile on the public CANN base, with the environment copied in and
relocated to `/opt`.

Rejected:

- `docker commit` of the live container: the venv is a bind mount, so a commit
  captures none of it; opaque and unrepeatable anyway.
- Image without relocation (keep historical `/mnt/sfs_turbo/...` paths inside):
  zero surgery, but any `-v ...:/mnt/sfs_turbo` mount silently shadows code and
  venv. Too easy to break from the outside.
- Rebuilding the venv from `pip freeze`: several packages were installed from
  local `file://` wheels (torch, CANN bundles), so the freeze is not resolvable
  in general.

## What the image contains

| Path | Content | Source |
|---|---|---|
| base | CANN 9.2.0 + python 3.12.15 + g++ 12.3 | public SWR image |
| `/opt/DriveVLA-W0` | repo at `origin/qwen-hif8` @ `6ccc0c1` | `git archive` of the pushed branch |
| `/opt/py312-base` | standalone python 3.12.15 | `/mnt/sfs_turbo/lmc/py312-base` |
| `/opt/venv-hif8` | the working venv, 94 packages | `/mnt/sfs_turbo/lmc/venv-hif8` |
| `/opt/drivevla-env.sh` | activate venv + PYTHONPATH + CANN sanity | new, 5 lines |

Relocation surgery (all mechanical, checked by one import test):

1. `pyvenv.cfg`: `home = /opt/py312-base/bin`.
2. `bin/python`, `bin/python3`, `bin/python3.12` → `/opt/py312-base/bin/python3.12`.
3. `bin/activate*`, `bin/pip*` shebangs and `VIRTUAL_ENV` → `/opt/venv-hif8`.
4. `__editable__.transformers-4.56.0.pth` → `/opt/DriveVLA-W0/reference/transformers/src`.

Launcher edits (in the build context only, not committed to the branch):

- `source /mnt/sfs_turbo/lmc/venv-hif8/bin/activate` → `/opt/venv-hif8/bin/activate`
  (both launchers).
- `ROOT=/mnt/sfs_turbo/zyc/DriveVLA-W0` → `/opt/DriveVLA-W0`
  (`run_stage1_pretrain.sh`; `run_sft_navsim.sh` already derives ROOT from its own path).
- `--sd_model_path /mnt/sfs_turbo/models/stable-diffusion-v1-5/unet` → `"$SD_MODEL"`.
- `DATA=`/`CAM=` in `run_sft_navsim.sh` gain `${VAR:-current value}` defaults;
  the pretrain script already has them.

Data contract (env vars, defaults equal today's literals):

| Var | Meaning |
|---|---|
| `MODEL` | backbone or previous-stage checkpoint directory |
| `DATA` | nuPlan / navsim pickle |
| `CAM` | camera image root (`<log>/CAM_F0/<frame>.jpg`) |
| `SD_MODEL` | `stable-diffusion-v1-5/unet` directory |
| `OUT` | run output directory (mounted so checkpoints survive the container) |

## Build and run

- `docker/prepare_context.sh` stages the context on the build host (a52 — a53's
  `/` is full): archive the branch, copy + relocate the venv, apply the launcher
  edits, print md5s of the inputs.
- `docker/Dockerfile` is a plain `FROM` + `COPY` + dir pre-creation.
- `docker/build.sh` builds `drivevla-w0-hif8:qwen-hif8-6ccc0c1`.
- `docker/run.sh` shows the run flags, mirroring `zyc-w0`'s HostConfig:
  `--privileged --ipc=host --network=host --shm-size=64g`, driver binds
  (`/usr/local/Ascend/driver`, `/usr/local/dcmi`, `/usr/local/sbin/npu-smi`,
  `/etc/ascend_install.info`, `/usr/bin/hccn_tool`) and the data mounts.

## Verification

1. `python -c "import torch, torch_npu, transformers, deepspeed; print(versions, torch.npu.device_count())"` inside the built image == the same values from `zyc-w0`.
2. 20-step `run_stage1_pretrain.sh` smoke on one card, with the real pickle and
   camera root, HiF8 `dts` — `TRAIN_EXIT=0` and a finite loss.
3. Compare the first-step loss with the existing arm at the same config; a
   mismatch means the baked environment differs and must be reported, not
   papered over.

## Risks

- The venv has 94 packages including CANN-bundled wheels; only the import test
  and the smoke prove them. Anything missing shows up at import time, not at
  runtime.
- Driver/CANN compatibility on the target is unverified until it runs there.
- The branch is baked clean; the 24 modified files in the box's `lmc` checkout
  and the 46 in `zyc`'s are deliberately not included (the user chose the
  committed tree).
- Image size: base 14.7 GB + ~1.65 GB delta.
