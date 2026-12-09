# Self-contained HiF8 image — implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `drivevla-w0-hif8:qwen-hif8-6ccc0c1` on a52, verify it, and save it gzipped under `/mnt/sfs_turbo/lmc/`.

**Architecture:** `FROM` the public CANN 9.2.0 base, `COPY` in the relocatable venv, its conda-built python 3.12.15, and the `qwen-hif8` tree, all under `/opt`. Data and weights stay host mounts, addressed by `DATA`/`CAM`/`MODEL`/`SD_MODEL`/`OUT`.

**Tech Stack:** docker (a52), bash, git archive, sed.

**Spec:** `docs/superpowers/specs/2026-12-07-hif8-docker-image-design.md`

## Global Constraints

- Base image: `swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.2.0-950-openeuler24.03-py3.12` (exact).
- Code: `origin/qwen-hif8` @ `6ccc0c1`.
- Tag: `drivevla-w0-hif8:qwen-hif8-6ccc0c1`.
- Build on a52 (a53 `/` has 5 GB free; a52 has 950 GB).
- All heavy writes go to `/mnt/sfs_turbo`, never `/`.
- Never change a default path: every `X=${X:-<old literal>}` keeps the old literal.

## Review Focus

- A mount at `/mnt/sfs_turbo` must not be able to shadow code or venv — they are under `/opt`; verify after build that `/mnt/sfs_turbo` is not in the image.
- `import transformers` must resolve to `/opt/DriveVLA-W0/reference/transformers/src`, not to a box path. A stale `.pth` silently imports nothing.
- `torch.npu.is_available()` must be true in the image on a52; a wrong `ASCEND_HOME_PATH` or missing driver bind makes it false without an error.
- A missing env var must fail loudly on the file, not silently train on the wrong pickle.

---

### Task 1: Image definition files

**Files:**
- Create: `docker/Dockerfile`, `docker/prepare_context.sh`, `docker/build.sh`, `docker/run.sh`, `docker/drivevla-env.sh`, `docker/README.md`

**Interfaces:**
- Produces: `prepare_context.sh` stages `$CTX/{opt/DriveVLA-W0,opt/venv-hif8,opt/py312-base,drivevla-env.sh}` and prints md5s; `Dockerfile` consumes that context; `build.sh` produces the tag.

- [ ] **Step 1:** `driverla-env.sh` = activate venv, export `PYTHONPATH=/opt/DriveVLA-W0:/opt/DriveVLA-W0/reference/Qwen2.5-VL/qwen-vl-finetune`, `cd /opt/DriveVLA-W0`.
- [ ] **Step 2:** `Dockerfile` = `FROM` + three `COPY`s + `RUN mkdir -p` for the historical data parents + `WORKDIR`.
- [ ] **Step 3:** `prepare_context.sh` = `git archive`, `cp -a` venv/py312-base, then the relocation edits with a `grep -q` assert per edit.
- [ ] **Step 4:** `build.sh` = `docker build -t ... $CTX`, printing the image size.
- [ ] **Step 5:** `run.sh` = the `docker run` flags copied from `zyc-w0` HostConfig.
- [ ] **Step 6:** `README.md` = mount + env contract only, no rationale.

### Task 2: Stage the context on a52

- [ ] **Step 1:** `git fetch https://github.com/mingchang93/DriveVLA-W0.git qwen-hif8` in the box repo, confirm `rev-parse FETCH_HEAD` == `6ccc0c1`.
- [ ] **Step 2:** Run `prepare_context.sh` with `REF=6ccc0c1`, `CTX=/mnt/sfs_turbo/lmc/docker-hif8-build`.
- [ ] **Step 3:** `du -sh` each staged dir; `grep -rn "/mnt/sfs_turbo" $CTX/opt/venv-hif8/bin $CTX/opt/venv-hif8/pyvenv.cfg` must be empty.

### Task 3: Build

- [ ] **Step 1:** `docker build` on a52; expect exit 0 and ~16.5 GB.
- [ ] **Step 2:** `docker run --rm --privileged --ipc=host --network=host --shm-size=64g <driver binds> <tag> bash -lc 'source /opt/drivevla-env.sh && python -c "import torch,torch_npu,transformers,deepspeed;print(torch.__version__,torch_npu.__version__,transformers.__version__,deepspeed.__version__,torch.npu.device_count())"'` — compare to the same command in `zyc-w0`.
- [ ] **Step 3:** `python -c "import transformers;print(transformers.__file__)"` == `/opt/DriveVLA-W0/reference/transformers/src/transformers/__init__.py`.

### Task 4: Smoke training

- [ ] **Step 1:** Find an idle card (`npu-smi info`). 
- [ ] **Step 2:** Run `STEPS=20 NPROC=1 HIF8=dts DATA=... CAM=... MODEL=... SD_MODEL=... OUT=/mnt/sfs_turbo/lmc/docker-hif8-smoke` against SFS mounts; require `TRAIN_EXIT=0` and a finite first loss.
- [ ] **Step 3:** Record the first-step loss next to the existing arm's value; a mismatch is reported, not hidden.

### Task 5: Save

- [ ] **Step 1:** `docker save <tag> | gzip -1 > /mnt/sfs_turbo/lmc/drivevla-w0-hif8-qwen-hif8-6ccc0c1.tar.gz`.
- [ ] **Step 2:** Verify with `gzip -t` and `tar -tzf | head`, record size and `sha256`.
