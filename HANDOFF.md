> **接手前先读这条**（2026-11-13 加）
>
> 本文件的工作方式说明**已经不适用**，照着走会走错：
> - 第 5 行说"所有交互走 `ott9-a56` 上的 tmux pane `lmc-w0-hif8`" —— **a56 已释放**，
>   现在的机器是 `ott9-a51` / `a52` / `a53` / `a54`（a51 是跳板）
> - 第 13 行说"Box repo: `/mnt/sfs_turbo/lmc/DriveVLA-W0`" —— 那是 lmc 的仓库；
>   我们的工作在 **`/mnt/sfs_turbo/zyc/DriveVLA-W0`**，工作目录 `/mnt/sfs_turbo/zyc/drivevla-w0-zyc`
> - "Current state" 停在 2026-11-09
>
> **当前的交接文档是 `HANDOFF-hif8-2026-11-13.md`**（同目录，也在
> `/mnt/sfs_turbo/zyc/drivevla-w0-zyc/drivevla-w0-hif8-handoff.md`，另有同名 `.html`）。
> 它覆盖：数据与官方对齐、HiF8 实现与 ckpt 结构、运行方式与全部环境变量、
> 已确立的事实（带「实测 / 未验证 / 已更正」标记）、抽帧与续训的根因与闭环、
> torchtitan 与 BaiZe 两个参考实现、以及 11 条踩过的坑。
>
> 本文件下面的实验记录仍有价值，当历史看。

> **2026-11-28 correction — every run tagged `DTS` before 2026-11-18 is static-scale, not interval-10.**
>
> The optimizer post-step hook advanced the DTS clock twice per training step, so the sample
> condition was never reached and the cold-start scale stayed fixed for the entire run. Every
> pre-11-18 `DTS` number in this file therefore measures a **static-scale HiF8 recipe**, and none
> of them may be quoted as an interval-10 / delayed-scaling result. In particular the old
> "+0.95 % DTS gain" (`aligned_hif8_196_dts`) is retracted: it is a static-scale result.
>
> Identification rule, checkable from the log alone: pre-11-18 `DTS` logs carry no `clock_src`
> field and no positive refresh records; fixed runs log `clock_src: trainer`, `static: False`,
> and positive refresh counts. The first true interval-10 results are the 2026-11-19 `r2` runs.
>
> The affected sections below keep their original tables and carry their own dated 2026-11-24
> correction notes; this note is the authoritative summary for all of them.

---

# HANDOFF

Operational log for DriveVLA-W0 work. Updated after every experiment.

## Ways of working (hard rules)

1. All box interaction goes through the tmux pane `lmc-w0-hif8` on `ott9-a56`.
   No side-channel ssh commands for repo work.
2. `HANDOFF.md` is updated after every experiment (config, log path, result, window).
3. The agent monitors the pane for task status proactively.
4. Change flow: edit on the Mac -> commit after approval -> push -> land on the box
   -> run. Box repo: `/mnt/sfs_turbo/lmc/DriveVLA-W0`.

## Environment

- Box: `ott9-a56` (`liteserver-a5-2-00002.novalocal`), tmux pane `lmc-w0-hif8:0.0`,
  shell inside the Ascend container. The container is **CANN 9.2.0** with python
  3.12.15; 8 NPUs visible.
- Training venv: `/mnt/sfs_turbo/lmc/venv-hif8` (python 3.12.15, no system site
  packages). torch 2.11.0+cpu, torch_npu 2.11.0, torchvision 0.26.0+cpu,
  torchaudio 2.7.1 (`--no-deps`; no 2.11 aarch64 wheel, and audio is unused),
  transformers 4.56.0 editable from this repo, diffusers 0.39.0, deepspeed
  0.17.6, accelerate 1.15.0, einops 0.8.1, huggingface_hub 0.36.2, scipy,
  pyyaml, ninja 1.13.2.
  Verified: `torch.npu.is_available()` true with 8 devices on CANN 9.2, and the
  vendored Qwen3-VL ROSS class imports.
- `venv-w0` is stale: built against `/usr/local/python3.12.13` in a different,
  CANN 9.1 container; its `python`/`pip` targets do not exist here. Do not use it.
- Local repo: `/Users/liumingchang/Documents/HwWork-temp/autonomous_driving/codespaces/DriveVLA-W0`
- Branch: `qwen-hif8` (branched from `upstream/main` @ `a55766c`), pushed to
  `origin/qwen-hif8` = `git@github.com-work:mingchang93/DriveVLA-W0.git`.
- Box repo: `/mnt/sfs_turbo/lmc/DriveVLA-W0`, checked out on `qwen-hif8` @ `6598667`
  (untracked `run_*.sh` files from earlier work are left in place).

### Paths on the box

- Models: `/mnt/sfs_turbo/models/`
  - `Qwen3-VL-2B-Instruct/` (target for the startup smoke), `Qwen3-VL-8B-Instruct/`,
    `Qwen3-VL-30B-A3B-Instruct/`, `Qwen2.5-VL-7B-Instruct/`, `Qwen2.5-VL-3B-Instruct/`
  - `stable-diffusion-v1-5/` — pass its `unet/` as `--sd_model_path`; the code
    derives `vae/` and `scheduler/` as siblings via `"/unet" -> "/vae"|"/scheduler"`.
  - Also present: `Emu3-Stage1/`, `Emu3-VisionTokenizer/`, `physical-intelligence-fast/`.
- Data: `/mnt/sfs_turbo/lmc/navsim_openscene/`
  - `navsim_trainval_subset.pkl`, `navsim_trainval_subset_x20.pkl`,
    `navsim_flops_L420.pkl`, `openscene-v1.1/`
  - The camera `--data_root` (directory holding `<log>/CAM_F0/<frame>.jpg`) still
    has to be pinned from inside `openscene-v1.1/` before the run.

### Dataset plan (Qwen3-VL-2B SFT + hold-out eval)

Hold-out evaluation target is **NAVSIM v1.1 `navtest`** (`data_split: test`); the
paper reports PDMS (v1) and EPDMS (v2) there. This checkout only ships the v1.1
devkit, so v2 EPDMS is out of scope for now. The in-house 70M-frame set is private.

| Purpose | Artifact | Destination |
|---|---|---|
| SFT | `openscene_metadata_trainval.tgz` | `navsim_logs/trainval` |
| SFT | 200 x `openscene_sensor_trainval_camera_*.tgz` | `sensor_blobs/trainval` |
| Hold-out eval | `openscene_metadata_test.tgz` | `navsim_logs/test` |
| Hold-out eval | 32 x `openscene_sensor_test_camera_*.tgz` | `sensor_blobs/test` |
| PDMS scoring | `nuplan-maps-v1.1.zip` | `maps/` (`NUPLAN_MAPS_ROOT`) |
| derived | navtest scene-token yaml; norm stats + FAST tokenizer | generated / already in `configs/` |

Not needed: LiDAR blobs (single front camera), Emu VQ code arrays for model input
(the Qwen/ROSS path rewrites the pickle's `.npy` path to `CAM_F0/<frame>.jpg`), and
the private in-house set. The pickle generator still needs the nuPlan processed
pickle + VQ root for its pre-1s fallback lookup.

Download source: OpenScene v1.1 on Hugging Face
(`OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/...`) and the nuPlan maps zip.
`huggingface.co` and the motional S3 host time out from the box, so camera/metadata
tarballs come from `hf-mirror.com` (302 to the xet CAS CDN) and the maps via the
`vultr-server` SOCKS relay. Downloads run in their own tmux sessions so the
`lmc-w0-hif8` training pane stays free.

Exact sizes from the mirror API (`?blobs=true`): trainval camera **200 splits,
1242.2 GB** (mean 6.21 GB); test camera **32 splits, 127.9 GB**; metadata_test
0.48 GB; metadata_trainval 7.05 GB (extracted, 1310 log pickles). Total ≈ **1.37 TB**.

Download record — **complete 2026-11-09 22:58 UTC** (`DOWNLOAD COMPLETE
trainval=1310 test=147 meta_test=147 failed=0`), ~11 h wall clock.
- Producers: `lmc-dl2` ran `parallel_dl.sh` (6 workers: trainval camera 2..199,
  test metadata, test camera 0..31, `normalize_test`, 3 retry passes);
  `lmc-dl-retry` ran `retry_failed_v2.sh`, a converging sweeper over `_failed/`.
- Failure root cause: **HTTP 429 Too Many Requests from `hf-mirror.com`**, which
  `wget` treats as fatal, so throttled workers died in ~1 s and burned through the
  queue. Individual probes succeeded (302 → 206 from the xet CDN), which is why it
  looked transient. The sweeper handles it with
  `--retry-on-http-error=429,500,502,503,504 --retry-on-host-error`,
  `--waitretry=30`, per-file `wget -o _wget_logs/<name>.log` and random backoff;
  it lost no splits.
- Throughput was an aggregate **~40 MB/s per-IP ceiling** (6 connections → 47 MB/s,
  8 → 40, 10 → 39), so worker counts only decided which pool finished last.
- Splits 0 and 1 came from the earlier sequential run and have no `_done` marker;
  they are covered by the content checks below.
- Verification (`verify_download.py`, exit 0):

```
[splits] trainval done=198 +extra=[0,1] missing=0 []
[splits] test done=32 missing=0 []
[meta]   test=ok trainval=ok
[logs:trainval] metadata=1310 camera_dirs=1310 missing=0 orphan=0
[frames:trainval] checked=1310 short_logs=0
[logs:test] metadata=147 camera_dirs=147 missing=0 orphan=0
[frames:test] checked=147 short_logs=0
RESULT: COMPLETE
```

Ops scripts live next to the data: `navsim_openscene/parallel_dl.sh`,
`retry_failed_v2.sh`, `verify_download.py`; logs `parallel_dl.log`,
`retry_v2.log`, `verify_final.log`.
- Maps: `/root/.ssh/id_vultr` was authorized on `45.77.5.43` for the transfer, then
  the key and its `authorized_keys` line were deleted. Archive 970,997,691 B, sha256
  `444860429f9a3bcf89a6459d683fa82eb9219aa259d8d9b8cdefdb37f0b56b05`, extracted
  1.4 GB to `openscene-v1.1/nuplan-maps-v1.0/` (archive deleted). Export
  `NUPLAN_MAPS_ROOT=/mnt/sfs_turbo/lmc/navsim_openscene/openscene-v1.1`.

## Current state (2026-11-09)

Committed `ba4ce89` "Port the minimal Qwen3-VL-2B backbone path" and landed it on
the box. Contents:

- `reference/transformers/src/transformers/models/qwen3_vl/` vendored (config,
  modeling, modular, processor, video processor; ROSS head). No `npu_fused_ops`
  dependency.
- `utils/train_qwen_vla.py`: family detection from `config.json` (`qwen3_vl`),
  Qwen3 config/model/processor selection, forced `sdpa`, `torch_npu` bootstrap,
  device-aware synchronize on save.
- `qwenvl`: optional `flash_attn` / `decord` imports (aarch64).
- `requirements_qwen.txt`, `scripts/sft/zero2.json`.

`venv-hif8` is prepared and the 20-step Qwen3-VL-2B smoke passes (experiment 1).

## Data inventory — Qwen3-VL-2B path (2026-11-11)

Scope: only what `utils/train_qwen_vla.py` -> `qwenvl/dataset/data_qwen_vla.py`
(`nuplan2va_ross`, `navsim2va_ross`) and `inference/qwen/inference_action_navsim_vava.py`
read. nuPlan lives in `/mnt/sfs_turbo/datasets/nuplan-v1.1`, NAVSIM in
`/mnt/sfs_turbo/lmc/navsim_openscene`, the reference pickles in
`/mnt/sfs_turbo/models/DriveVLA-W0/DriveVLA-W0`. SFS free: 7.9 TB.

Assets every Qwen run needs, all landed: `Qwen3-VL-2B-Instruct`,
`stable-diffusion-v1-5/unet` + `.../vae` (ROSS encoder/denoiser, and the VAE
decodes FID frames), `configs/fast` (FAST action tokenizer), and the ROSS
`negative_prompt_sd15.pt` that ships in the repo.
**Not read on this path:** VQ code trees, the Emu3 tokenizer/checkpoint, LiDAR,
the other 7 cameras, nuPlan maps at training time, and any `*_vq_*.pkl`.

### Pretrain — nuPlan v1.1, front camera (`nuplan2va_ross`)

`--data_path <pickle>` + `--data_root <images root>` with
`<log>/CAM_F0/<frame>.jpg`; `configs/normalizer_nuplan/norm_stats.json` is
applied at data-prep time, not at run time.

| Artifact | Needed | Landed | Missing |
|---|---|---|---|
| Per-log sqlite DB (poses) | 1.11 TiB of zips | 12,066 `.db`: mini 64 + boston, pittsburgh, singapore, vegas_1-4 + maps | `vegas_5` 81.9/136.5 GB, `vegas_6` 65.8/175 GB, `val` 57.2/96.9 GB (in flight on a53) |
| CAM_F0 JPEGs | 43 train + 12 val + 9 mini shards (5.9 TiB of tar, ~0.72 TiB extracted) | 9 mini + 4 train shards = 193 log dirs | 6 train shards in the subset pass, then 33 train + 12 val in backfill |
| Processed pickle (step0-4) | one per split | mini only: `_mini/output/nuplan_processed_data.pkl`, 67 MB, 1,304 segments, 258,580 frames, `verify_final` PASS | full `_full/output/nuplan_processed_data.pkl`; pipeline script ready, not run |

Pickle/dataset conventions line up: step1 samples frames at **10 Hz** (20 s
segment = 200 frames), step2 emits 8 waypoints at 0.5 s, and the dataset's
`frames_per_second=10` / `gap_frames=10` give the 1 s pre-frame gap; the Qwen
nuPlan dataset derives the pre pair from the same sequence, so no `pre_1s_*`
fields are needed. Deviation from the paper: the class hardcodes
`va_pair_num = 2` (2VA) while the paper pretrains on 6VA.

**Gap:** the generated pickle has only passed `verify_final`; no smoke has run
it through `LazySupervisedNuplan2VAROSSDataset` on NPU yet.

### SFT and hold-out — NAVSIM v1.1 (`navsim2va_ross`)

`--data_path <pickle>` + `--data_root sensor_blobs/trainval`; the dataset needs
`image`, `pre_1s_image`, `text`, `pre_1s_text`, `action`, `pre_1s_action`.

| Artifact | Landed | Missing |
|---|---|---|
| `navsim_logs/trainval` 1310 pickles, `test` 147; `sensor_blobs/trainval` 1310 dirs, `test` 147 dirs (1.37 TB) | verified COMPLETE 2026-11-09 | - |
| SFT pickle `navsim_emu_vla_256_144_trainval_pre_1s.pkl` | 103,288 samples, 12 images each, all keys above | - |
| Navtest pickle `navsim_emu_vla_256_144_test_pre_1s.pkl` | 12,146 samples | no `token` key -> scene-token list needed for PDMS |
| Maps `openscene-v1.1/nuplan-maps-v1.0` | 4 cities | - |
| PDMS scoring env | - | `nuplan-devkit` + hydra outside `venv-hif8` |

The pickles are dated 2026-10-17 and shipped with the model release, so SFT
needs no pickle generation; their `.npy` paths are rewritten to
`<data_root>/<log>/CAM_F0/<frame>.jpg`.
**Gap:** only the 467-sample subset pickle has been trained on (experiment 1);
the 103,288-sample pickle has not been through a step yet.

### FID (`tools/eval_world_model_fid.py`)

Needs the pretrain pickle + held-out images (so the 12 val shards matter for the
paper's FID split), the SD VAE, and InceptionV3 pool3 features. Inception weights
are missing: `~/.cache/torch/hub/checkpoints` is empty and
`download.pytorch.org` is unreachable from the box, so fetch the file through
the mirror/proxy and pass `--inception_weights_path`.



## Hold-out evaluation path

`inference/qwen/inference_action_navsim_vava.py` is the policy runner
(`inference_2va.sh` → one JSON trajectory per token → `run_pdm_score.py`
`agent=emu_vla_agent` → PDMS v1). It previously hardcoded Qwen2.5-VL; the port adds:

- `resolve_backbone()`: `config.json` `model_type == "qwen3_vl"` → plain
  `Qwen3VLForConditionalGeneration` + `Qwen3VLProcessor` + `sdpa`; otherwise the
  original Qwen2.5 path (FA2 only on CUDA).
- Plain class, not `...ROSS`: the ROSS `forward` asserts on training masks
  (`image_hidden.shape[1] == 2`) and would fail under `generate`;
  `denoiser.*`/`vae.*` checkpoint keys load as unexpected-key warnings.
- `hccl` / `npu:{rank}` when `torch.npu` is available; `PROJECT_ROOT` added to
  `sys.path` so `reference.transformers...` resolves under `torchrun`.

Evaluation needs only the FAST-token `lm_head` — the paper's MoE action expert is
not instantiated anywhere on this path (`train_qwen_vla.py` imports nothing from
`models/policy_head`; the Emu3 pipeline owns those heads). PDMS v1 is implemented,
EPDMS v2 is not in this checkout. Rope verified: Qwen3's `get_rope_index` and the
dataset's `get_rope_index_2` give bit-identical positions for single-image samples
(same token ids 151652/151655/151656, merge 2) — maxdiff 0.

Smoke plumbing: `/mnt/sfs_turbo/lmc/smoke_qwen3vl_2b/make_eval_smoke_pkl.py`
builds a navsim-format pickle directly from log pickles (no nuPlan fallback, no VQ
codes), and `run_eval_smoke.sh` runs the ported runner on one NPU rank. Image
sizing is inherited from the checkpoint's `preprocessor_config.json`
(`max_pixels` 150528, `min_pixels` 12544), so no CLI flags are needed.

Still missing for a real navtest run: the navtest pickle over
`navsim_logs/test` with the true scene-token list (`tools/pickle_gen/`'s script
hardcodes its author's paths and needs the nuPlan pre-1s fallback, so it needs the
same treatment the smoke builder got), and the PDMS scoring step.

## Experiment log

| # | Date | What | Config | Log | Result |
|---|------|------|--------|-----|--------|
| 1 | 2026-11-09 | Qwen3-VL-2B + ROSS startup smoke, 20 steps | NAVSIM subset (467 samples), 8 NPUs x bs 2, `zero2.json`, `max_pixels` 150528, `cur_frame_idx` 3, `future_nums` 8, lr 5e-5, grad ckpt on | `/mnt/sfs_turbo/lmc/smoke_qwen3vl_2b/train.log` (kept as `train_exp1.log`) | **PASS**: 20/20 steps, `TRAIN_EXIT=0`, ~1.26 it/s (~21 s); loss 21.14 -> 6.41, grad_norm 556 -> 38, `action_loss` 7.8 -> 6.1, `ross_loss` 0.03-0.34 |
| 2 | 2026-11-09 | Eval smoke of the ported runner, 1 NPU rank | 6 scenes from extracted trainval logs, 2 images/sample, `cur_frame_idx` 3, `future_nums` 8, bf16, sdpa, `model_max_length` 2048; passed both with `--use_previous_actions` on (pre-fix) and off (post-fix, `0d709e6`) | `/mnt/sfs_turbo/lmc/smoke_qwen3vl_2b/eval_smoke/infer.log` | **PASS**: `EVAL_EXIT=0`, 6/6 JSONs, action 8x3 finite; constant dx across the horizon (20-step checkpoint) |
| 3 | 2026-11-09 | Training smoke rerun at `24a3db3` | same config as exp 1 | `/mnt/sfs_turbo/lmc/smoke_qwen3vl_2b/train.log` | **PASS**: 20/20 steps, 27.9 s (1.39 s/it, network contention from downloads), train_loss 9.23, `TRAIN_EXIT=0` |
| 4 | 2026-11-12 | NAVSIM 2VA SFT, 4000 steps, **bf16 baseline arm** | ZYC checkout `zyc-hif8` @ `63898d1` + uncommitted HiF8/determinism edits; official trainval pickle (103,288), 8 NPUs x bs 6 x ga 1 (gb 48), `zero1.json`, lr 8e-5, warmup 50, world model on (3072.6M / 2988.9M trainable), seed 42 | `/mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs/night_bf16/train.log` | **PASS**: 4000/4000, `TRAIN_EXIT=0`, 06:13:10 -> 08:14:22 (2 h 01 m, ~1.82 s/step), loss 1.8074; **navtest PDMS 68.43** (12,146 scenes, 0 failed) |
| 5 | 2026-11-12 | same, **HiF8 168** (`cts`, ignore `lm_head,o_proj`) | same as exp 4 | `.../runs/night_hif8_168/train.log` | **PASS**: 4000/4000, `TRAIN_EXIT=0` 08:14:54, loss 1.8021; **navtest PDMS 68.69** |
| 6 | 2026-11-12 | same, **HiF8 196** (`cts`, ignore `lm_head`) | same as exp 4 | `.../runs/night_hif8_196/train.log` | **PASS**: 4000/4000, `TRAIN_EXIT=0` 08:15:03, loss 1.8013; **navtest PDMS 69.89** |
| 7 | 2026-11-12 | same, **HiF8 edge3** (`cts`, + layers 0-2/25-27 kept bf16) | same as exp 4 | `.../runs/night_hif8_edge3/train.log` | **PASS**: 4000/4000, `TRAIN_EXIT=0` 08:15:22, loss 1.8088; **navtest PDMS 67.55** |
| 8 | 2026-11-12 | Stage-1 nuPlan 2VA trial, 50 steps, bf16 | `_full` pickle (5,385 segments), 8 NPUs x mb 12 (gb 96), `zero1.json`, 50 steps | `.../runs/pretrain_trial50/train.log` | **PASS**: 50/50, `TRAIN_EXIT=0`, final loss 4.729, 6.4 GB checkpoint |
| 9 | 2026-11-12 | Stage-1 nuPlan 2VA trial, 50 steps, HiF8 | same as exp 8 + `HIF8=cts` | `.../runs/pretrain_trial50_hif8/train.log` | **KILLED**: SIGTERM ~2 min 45 s in, no checkpoint |
| 10 | 2026-11-12 | 2B SFT, **bf16**, second recipe (`aligned` family) | same data/bs/zero1/seed as exp 4, but **lr 1e-5, warmup 200** (read off the run's own lr series) | `.../runs/aligned_bf16/train.log` | **PASS**: 4000/4000, 120 min, loss 1.8703; **navtest PDMS 81.20** |
| 11 | 2026-11-12 | same, **HiF8 196** (`cts`, ignore `lm_head`) | as exp 10 | `.../runs/aligned_hif8_196/train.log` | **PASS**: 120 min, loss 1.8915; **PDMS 81.03** |
| 12 | 2026-11-13 | same, **HiF8 168** (`cts`, ignore `lm_head,o_proj`) | as exp 10 | `.../runs/aligned_hif8_168/train.log` | **PASS**: 120 min, loss 1.8910; **PDMS 80.75** |
| 13 | 2026-11-13 | same, **HiF8 132** (`cts`, + layers 0-2/25-27 bf16) | as exp 10 | `.../runs/aligned_hif8_132/train.log` | **PASS**: 120 min, loss 1.8816; **PDMS 80.98** |
| 14 | 2026-11-13 | same, **HiF8 static scale 132** (`dts` tag; broken clock made interval 10 static) | as exp 10 | `.../runs/aligned_hif8_132_dts/train.log` | **PASS**: 125 min, loss 1.8927; **PDMS 80.99** |
| 15 | 2026-11-13 | same, **HiF8 static scale 196** (`dts` tag; broken clock made interval 10 static) | as exp 10 | `.../runs/aligned_hif8_196_dts/train.log` | **PASS**: 129 min, loss 1.8844; **PDMS 81.97** (static scale vs bf16, not a DTS-refresh gain) |
| 16 | 2026-11-13 | 7B SFT, **bf16** (Qwen2.5-VL-7B-Instruct) | same recipe as exp 10, 8 NPUs x bs 6 (gb 48), 4000 steps, seed 42 | `.../runs/w7b_bf16/train.log` | **PASS**: 143 min, loss 1.6984; **PDMS 84.07** |
| 17 | 2026-11-13 | same, **HiF8 132** (`cts`, + layers 0-2/25-27 bf16) | as exp 16 | `.../runs/w7b_hif8_132/train.log` | **PASS** on 2nd attempt (first `TRAIN_EXIT=1`), 139 min, loss 1.6932; **PDMS 83.97** |
| 18 | 2026-11-13 | same, **HiF8 168** (`cts`, ignore `lm_head,o_proj`) | as exp 16 | `.../runs/w7b_hif8_168/train.log` | **PASS**: 137 min, loss 1.7198; **PDMS 84.00** |
| 19 | 2026-11-13 | same, **HiF8 196** (`cts`, ignore `lm_head`) | as exp 16 | `.../runs/w7b_hif8_196/train.log` | **PASS**: 137 min, loss 1.7092; **PDMS 83.74** |

> Correction (2026-11-24): every pre-11-18 run carrying a `DTS` tag used the broken
> optimizer-hook clock. Its scale stayed at the cold-start value for the entire run.
> Treat those arms as static-scale HiF8; the first true interval-10 results are the
> 11-18/19 `r2` runs.

Eval-smoke findings (all outside the model code):
- The exported SFT checkpoint has no `video_preprocessor_config.json`, so
  `Qwen3VLProcessor.from_pretrained(checkpoint)` falls back to `AutoConfig` and
  fails on `qwen3_vl`. Worked around by copying the base model's file; the runner
  now loads `AutoImageProcessor` only.
- `preprocess_qwen_2_visual_vla_sources` inserts action segments unconditionally;
  with `--use_previous_actions` off all three are `None` and it raises
  `AttributeError: 'NoneType' object has no attribute 'tolist'`. Fixed in the
  runner. The passing run above used `--use_previous_actions`.
- The pickle's image path must be `<log>/<frame>.npy` (two components). A
  three-component `<log>/CAM_F0/<frame>.npy` makes the rewrite produce
  `<raw_img_root>/CAM_F0/<frame>.jpg` and silently falls through to `None`.
- Navtest itself is not downloaded yet; this smoke used trainval-derived scenes to
  exercise the same code path. The navtest pickle + token yaml + PDMS run follow
  the test split.

Blockers found and fixed on the way to the smoke (all landed on `qwen-hif8`):
- `b691a7e` vendored `transformers.data` collator shim (the 4.56 tree omits it)
- `e614e09` ROSS negative-prompt path resolved relative to the module
- `6598667` negative-prompt `.pt` loaded with `map_location="cpu"`, `weights_only=False`

## Next step

Data is complete (1.37 TB, verified). Open items, in order:
1. **Full SFT** on trainval: choose `use_previous_actions` (the smoke used off; the
   reference runner/vocab path expects it on for history tokens), step count and
   batch size, then run from `venv-hif8` in the `lmc-w0-hif8` pane.
2. **Navtest eval artifacts**: generate the navtest pickle from `navsim_logs/test`
   with the true scene-token list, and the `{tokens: [...]}` yaml.
3. **PDMS run**: `run_pdm_score.py` with `agent=emu_vla_agent` once the devkit env
   (`nuplan-devkit`, hydra) is verified in the venv.


## 2026-11-10 — pretrain FID + nuPlan 2VA data prep (written, not run)

Target path: **Qwen3-VL-2B** — `Qwen3VLForConditionalGenerationROSS`, `sdpa`,
denoiser `z_channel` = `text_config.hidden_size` (2048), dataset tag
`qwen3vl_ross` exactly as `utils/train_qwen_vla.py` sets it. The FID tool detects
the family from `config.json`; the Qwen2.5 branch is only a mirror of the eval
runner and is not used here.

Box was busy, so nothing below has been executed; only `py_compile` was run locally.

New tools:
- `tools/eval_world_model_fid.py` — 2VA world-model FID. Loads the ROSS wrapper
  (family detected from `config.json`), samples pre/cur pairs with the same
  dataset + collator as training, runs `model.denoiser.inference(z, z_a, steps)`,
  decodes with the frozen VAE, dumps `gen/`, `gt/` and optionally `recon/` PNGs
  (VAE decode-of-encode control), then scores FID with InceptionV3 pool3
  features. `--mode generate|fid|all`; smoke = `--num_samples 20
  --num_inference_steps 10`. Needs an SFT checkpoint that still carries
  `denoiser.*`/`vae.*` weights (missing keys are reported).
- `tools/pickle_gen/nuplan_pickle_gen/step0_export_nuplan.py` — dependency-free
  sqlite export of each `<log>.db` (`image ⋈ camera(CAM_F0) ⋈ ego_pose` ordered
  by image timestamp) into the JSON + `<log>/CAM_F0/*.jpg` layout step1 expects.
  `poses[i] = inv(ego_i) @ ego_{i+1}` (last = identity) because step2/step3b
  multiply consecutive entries; this matches the shipped
  `configs/normalizer_nuplan` scale (mean dx 2.04 m per 0.5 s).
- `tools/pickle_gen/nuplan_pickle_gen/running_stats.py` — local replacement for
  the missing `utils.dataset.normalize_pi0`.

Patched: steps 1/2/3a/3b/4, `verify_final.py`, `run_all.py`
- paths come from `NUPLAN_ROOT`, `NUPLAN_JSON_DIR`, `NUPLAN_IMAGES_DIR`,
  `NUPLAN_INTERMEDIATE_DIR`, `NUPLAN_OUTPUT_DIR`, `NUPLAN_OUTPUT_PICKLE`,
  `NUPLAN_NORMALIZER_DIR`; no `/mnt/vdb1` left on the pipeline path
- VQ codes are optional: unset `NUPLAN_VQ_DIR` and step1 no longer requires
  `.npy`; `npy_paths` is still derived from the jpg names and is what the
  dataset rewrites to `<data_root>/<log>/CAM_F0/<frame>.jpg`
- `step3a --threshold` (or `NUPLAN_COMMAND_THRESHOLD`) skips the interactive
  prompt
- step4 reuses `configs/normalizer_nuplan/norm_stats.json` by default so the
  action-token distribution stays identical to training; set
  `NUPLAN_RECOMPUTE_NORMALIZER=1` for a full-dataset recompute

Planned commands (once the box is free):

```bash
export NUPLAN_ROOT=/mnt/sfs_turbo/lmc/data/nuplan
python tools/pickle_gen/nuplan_pickle_gen/step0_export_nuplan.py \
  --db-root $NUPLAN_ROOT/raw/splits/mini --blob-root $NUPLAN_ROOT/raw/sensor_blobs
python tools/pickle_gen/nuplan_pickle_gen/run_all.py           # steps 1..4 + verify
python tools/eval_world_model_fid.py --mode all --num_samples 20 \
  --num_inference_steps 10 --output_dir /mnt/sfs_turbo/lmc/fid_smoke ...
```

Blockers:
- **nuPlan download is credential-blocked**: no `~/.aws`, no
  `AWS_ACCESS_KEY_ID`, no `nuplan` package installed, so the official mini split
  cannot be fetched from here. The pipeline is ready for a local copy.
- FID needs `torchvision` InceptionV3 weights; if the box has no egress, pass
  `--inception_weights_path` with a pre-downloaded checkpoint.
- FID on fewer than ~2048 frames is a relative signal only (the reference
  protocol uses ~50k); use the navtest pickle for a true hold-out.

Local synthetic check (mac, no box, 90-frame fake log): step0 -> step1 (VQ
disabled) -> step2 -> step3a (`--threshold 2.0`) -> step3b -> step4 -> verify all
exit 0. It caught one format bug that is now fixed: `poses` must be nested 4x4
matrices (step2 matmuls each entry), not flattened 16-vectors. With 0.4 m per
10 Hz frame the generated action is 2.0 m per 0.5 s, and the tail is zero-padded
as expected. Nothing was run on the NPU box.

## 2026-11-10 — nuPlan v1.1 landing on a54 (in progress)

New box is `ott9-a54`. The public bucket `s3://motional-nuplan` (region
ap-northeast-1) is anonymously listable/readable from it. Total v1.1 is
**18.45 TiB** (DB zips 1.11, cameras 6.69, LiDAR 10.65) while the shared SFS has
11 TiB free, so the literal "entire dataset" cannot land. Scope was matched to
the paper: pretrain is nuPlan **front camera only** (Table 1 "1x Cam") at
256x144 with 6VA/1 s spacing; LiDAR and the other seven cameras are unused
(Sec. 4.2, Table 9).

Throughput: 8 and 16 parallel streams both cap at ~36-37 MB/s on a54, and the
jump host a51 independently caps at ~39 MB/s, so the ceiling is the cluster
uplink, not per-connection. No full China mirror exists (HF has only
`nuplan_maps` and small example repos).

Transfer reduction (valid only for the `mini_set` zips): those are 45-150 GB
zips holding all 8 channels. `tools/pickle_gen/nuplan_pickle_gen/zipfetch.py`
reads the central directory over HTTP range requests and fetches only the
requested members (CRC-checked), so the mini part drops to ~0.73 TiB of bytes.
Verified on `nuplan-v1.1_mini_camera_0.zip`: 48.6 GiB shard -> 30,290 CAM_F0
frames, 5.95 GiB transferred, 11.2 min. The `train_*`/`val_*` shards are tars
and cannot be trimmed this way (see the 2026-11-10/11 entries).

Running layout `/mnt/sfs_turbo/datasets/nuplan-v1.1/`:
- `db/<log>.db` (mini extracted: 64 logs, 14 GB; train/val in flight)
- `images/<log>/CAM_F0/<frame>.jpg`
- `_fetch/{fetch_nuplan.py,zipfetch.py,run_mini_pipeline.sh,venv}` (venv has
  numpy/tqdm/matplotlib from the Huawei mirror)
- `_state/*.done` resume markers, `_logs/*.log`, `_tmp/` in-flight zips

Queues (tmux `lmc-dl-nuplan`, both resumable):
- `--kinds db,maps`: 12 items, 1.02 TiB (mini done)
- `--kinds camera`: 64 shards, ~5.9 TiB compressed (9 mini zips + 43 train +
  12 val tars)
Original estimate of ~1.75 TiB of transfer / ~15-17 h held only for the zips;
the tar shards force the full ~5.2 TiB (see 2026-11-11). Test sensor blobs,
LiDAR, and the other 7 cameras are deliberately excluded from `images/`.

### 2026-11-10 (later) — shard format surprise and revised plan

The `train_*`/`val_*` camera shards are **tar** archives misnamed `.zip`
(`ustar` at offset 257), so the channel-skipping trick only applies to the
`mini_set` zips, which really are zips with all 8 channels. The tars **do**
carry all 8 cameras (see the correction below). Consequences:

- `fetch_nuplan.py` now probes the first 512 bytes: zip -> `zipfetch.py`,
  tar -> resumable download + `tar -xf` into `images/`.
- The 43 train + 12 val camera tars must be streamed in full: ~5.7 TiB,
  ~45-50 h at the ~31 MB/s host cap (DB queue shares the same link). The
  earlier "~1.75 TiB, ~15 h" figure assumed CAM_F0 could be range-read out of
  the tars at 1/8 the bytes; that is not possible for tar.
- One a53 tar extraction (`train_camera_0`) landed at 21:47; extraction is
  verified by tar's own exit code; frame counts are checked afterwards against
  the DBs.
- Partial `.zip` downloads from a54 were resumed by curl `-C -` on a53.

### 2026-11-11 — tar contents correction, filtered extraction, throughput cap

`tar -tf` on a partial `train_camera_16` tar shows `<shard>/<log>/CAM_L0/...`
first, and one extracted log holds all 8 channel dirs (CAM_F0 456 MB of 3.5 GB
total). So the earlier "tars contain CAM_F0 only" note was wrong: the tars are
8-channel and every log was being written out 8x larger than the paper scope
needs. Two consequences:

- Extraction is now filtered: `tar -xf <tar> -C images --strip-components=1
  --wildcards '*/CAM_F0/*'` (verified on GNU tar 1.35 with a 2-channel test
  tar). Needed disk drops from ~5.9 TiB to ~0.72 TiB; without it the remaining
  tars plus 1.0 TiB of in-flight temp would have hit the 512 GiB free guard.
  The camera queue (tmux `lmc-dl-nuplan`, `--jobs 8`) was stopped parent-first
  then workers and relaunched from the same partial `_tmp/*.tar` files, so all
  232 GB already fetched resumed.
- The ~0.53 TB already extracted before the patch keeps its extra 7 channels
  (4 train shards, ~0.42 TB). Harmless for step0; deleting it is optional.

Throughput (measured 2026-11-11 07:55-08:40 CST): a53 is at its host ceiling
with 8 workers — 31 MB/s aggregate from `_tmp` growth, and an extra 200 MB
range stream added on top got only 4.4 MB/s. The same range from idle a54 got
30.4 MB/s (28.1 MB/s via the regional endpoint, so no gain there). Per-host cap,
not per-connection: more streams or another endpoint on a53 buys nothing. The
`--shard-parity {odd,even}` flag in `fetch_nuplan.py` splits camera shards
across hosts for a ~60 MB/s aggregate; on 2026-11-11 the decision was to keep
a53 alone (a54 hosts other tenants plus the repro session), i.e. ~45-50 h for
the remaining 5.21 TiB, ~26 h if the split is enabled later.

### 2026-11-11 — subset-first camera pass

Decision: land a pretrain-sized camera subset first, then backfill. The camera
queue was replaced by `_fetch/run_cam_subset_then_rest.sh` (tmux
`lmc-dl-nuplan`), which runs
`fetch_nuplan.py --only nuplan-v1.1_train_camera_{12,13,14,15,16,18} --jobs 6`
in the foreground and then re-runs the full camera queue (`--jobs 8`) in the
same shell, so no arm is lost between passes. Those six are the most-progressed
in-flight tars (~0.70 TiB left, ~7 h with the DB queue still sharing the link);
the two least-progressed (17, 19) keep their partial tars for the backfill.

New flag: `--only <comma separated job names>` (validated against the job
list, exits on unknown names). Logs: `_logs/fetch_cam5_a53_subset.log`
(ends with `SUBSET_EXIT=<rc>`) and `_logs/fetch_cam6_a53_backfill.log`.

The 51 pending shards are 43 train + 12 val once camera_12..19 are counted;
`images/` now grows ~1/8 as fast as before because of the CAM_F0 filter.

### 2026-11-11 10:00 CST — link collapse, downloads stalled

Between 08:00 and 09:50 CST the queues fell from ~31 MB/s to ~1-6 MB/s and the
in-flight `_tmp` tars/zips stopped growing (60 s delta 0 MB, except
`train_camera_18` which still held ~5 MB/s). Evidence that this is the site's
international egress, not our code:

- Per socket: `delivery_rate` 0.22-0.26 Mbps, `cwnd` pinned at 10, RTT 88-104 ms,
  `rcv_ooopack` 0.1-1.6M; four fresh parallel range GETs from a53 got
  0.07-0.19 MB/s each, so extra streams do not add bandwidth.
- a53 NIC rx was 33 MB/s while our sockets saw ~5 MB/s, so other tenants'
  traffic holds most of the host's allowance; a54's NIC was idle (0 MB/s) yet a
  fresh S3 GET still only reached 0.12 MB/s, so the shared upstream is also a
  limit.
- Other destinations from a53: Aliyun 15.5 MB/s, hf-mirror 6.7 MB/s (was
  40-47), Cloudflare 3.6 MB/s. From `vultr-server` the same S3 object gave
  24.2 MB/s, so S3 itself is healthy.
- Only `cubic`/`reno` are available on the 6.6 openEuler kernel, so BBR is not a
  local lever.

Decision: leave both queues running untouched. `curl` hangs on a slow link
rather than failing, so in-flight shards keep their partials and resume by
themselves; restarting only resets cwnd and loses nothing but time. Re-planning
waits on a throughput re-measurement: at ~5 MB/s the six-shard subset is ~1.7
days and the full camera set ~12 days, against ~7 h / ~45 h measured at 08:00.

**Concurrency A/B, 10:45-11:05 CST.** Cut 9 flows to 2 (`--jobs 1 --only
camera_12` + DB `--jobs 1`): camera_12 measured **98 KB/s over 90 s**, vegas_5
73 KB/s, so per flow stayed at ~0.1 MB/s and the aggregate fell to ~0.17 MB/s.
Restored 8 camera flows (+1 DB): per flow 113-190 KB/s and aggregate **~1.12
MB/s** (995 KB/s tars + 128 KB/s zip). Conclusion: the streams are not
competing — every S3 flow is loss-starved (`cwnd` 10 MSS, RTT ~90 ms,
`rcv_ooopack` 0.1-1.6M) and aggregate scales with flow count at ~0.12-0.15 MB/s
per flow. Non-AWS sources are unaffected: a53 pulled 11.7 MB/s on one flow from
`hf-mirror` -> xet, and vultr pulls the same S3 object at 24 MB/s. At 1.12 MB/s
the 8-shard subset needs ~8 days and the whole set ~4-5 months; the DB queue at
one flow (0.13 MB/s) would need ~18 days, so it is now the laggard. Runner:
`_fetch/run_cam8_then_rest.sh` (subset pass then backfill, both `--jobs 8`).

### 2026-11-11 14:25 CST — orchestrators SIGKILLed, supervisors added

All four `fetch_nuplan.py` processes (camera subset, DB `val`, DB retry, camera_15
retry) were killed with SIGKILL at 14:24:54 / 14:25:53 (wrapper logs show exit
137) while their `curl` children survived as orphans. No OOM: dmesg has no kill
records, memory was 17 GB used of 1502 GB, and the tmux session and the wrapper
shells stayed alive. The signature — python gone, curls alive, shell alive — is
a `pkill -f fetch_nuplan`-style action from outside our session, not a crash.

Fallout and recovery:
- Pass 2 had restarted at 14:24:58 and spawned a second curl per shard, so seven
  shards had two writers on the same file for ~10 minutes. Both streams are the
  same byte range of the same object, so the partials should be consistent; a
  completed tar that fails to extract will be treated as suspect and re-fetched.
- Killed all 18 orphan curls before relaunching, so nothing is double-writing.
- Both queues now run under restart-on-kill wrappers,
  `_fetch/run_cam_supervised.sh` and `_fetch/run_db_supervised.sh`: they re-run
  the orchestrator every 60 s (max 50 attempts) until it reports
  `DONE finished=N missing=0`, and stream to the log with `tee` so progress stays
  visible during an attempt. Flow count: 8 camera + 2 DB.
- Partials preserved through the event: camera_12/13/14/15/16/17/18/19 =
  94.2/61.0/40.5/47.5/27.5/28.2/62.4/29.2 GB; vegas_5/vegas_6/val =
  99.9/67.9/58.7 GB.
- The kills repeated at 15:26 and 15:29 and both queues died at the *same*
  timestamps, which is an external action, not a crash. `who` shows root logins
  from 1.95.179.234 at 13:55 and 14:23 and from 10.0.16.12 at 15:11; each
  precedes a kill burst (14:24:54, 15:26+). No OOM records, memory idle.
- First supervisor version had a bug: it cleaned up every `_tmp/nuplan*` curl
  regardless of queue, so the DB wrapper killed the camera wrapper's fresh
  curls (jobs logged `curl rc=-15`), and each retry added a curl set on top of
  the previous orphans (30 flows observed). Fixed by scoping the cleanup glob
  (`*_tmp/nuplan-v1.1_*camera_*` for the camera wrapper, `*_tmp/nuplan-v1.1_*.zip`
  for DB), killing all orphans, and relaunching: exactly one writer per file,
  10 flows.
- `curl rc=56` (connection reset) was also shrinking each attempt's pool
  permanently, so `fetch_nuplan.py` now re-queues a failed job up to
  `MAX_RETRIES = 3` inside the same run (`RETRY` in the log, `requeue=N` in the
  message) instead of dropping it until the attempt ends. A job that still
  fails after three retries is reported as `FAIL`.

### 2026-11-12 00:30 CST — archives corrupted by duplicate writers, repaired by range

Symptoms: eight camera tars failed their in-job extraction with `tar rc=2`
("Skipping to next header") and both remaining DB zips failed with
`unzip rc=2` ("bad CRC"), while every file size matched S3 exactly.

Diagnosis:
- Two fresh S3 fetches of the same 64 MiB range were identical, and that range
  matched the local file, at 50 GiB; 62/63/64/65 GiB and the tail of camera_13
  also matched. The damage is therefore localised, not a global shift or a bad
  object.
- `/tmp/tar_region.py` walks headers and checks the ustar checksum: camera_13's
  first bad header is at byte 60,844,597,248 (56.66 GiB), with ~400 damaged
  patches over the following ~0.4 GiB. That is exactly where a duplicate curl
  joined the file at 14:24, so two processes were appending the same object at
  slightly different offsets; their bytes interleaved while both were alive and
  realigned once the duplicate was killed.
- Repair instead of re-downloading: `/tmp/repair_tar.py` re-fetches a 1 GiB
  window from the last good header and splices it in place, then re-scans.
  camera_13 came back clean after one round; the same driver ran over the other
  seven tars. `/tmp/repair_zip.py` does the member-level version for zips:
  decompress each member, compare CRC, splice the compressed range of any bad
  one (vegas_5's bad member is
  `2021.07.13.18.48.33_veh-37_00440_01932.db`).

The queues were stopped for the repair so nothing extracted a half-repaired
archive, and were restarted from the partials afterwards.

### 2026-11-11 — mini end-to-end validation (PASS)

Ran `_fetch/run_mini_pipeline.sh` on a53 with the data venv (numpy/tqdm/matplotlib),
64 mini DBs (symlinked in `_mini/db`) and the extracted CAM_F0 tree:

- step0: 64/64 logs exported, 0 missing images
- step1: 1,304 segments (200 frames each)
- step2: actions generated, 0 failed segments
- step3a/3b: threshold 2.0 m; commands 78.8% straight, 15.1% right, 6.1% left
- step4: reused `configs/normalizer_nuplan/norm_stats.json` (q99
  [6.729, 0.162, 0.135]); pickle 67 MB, 258,580 frames
- verify_final: PASS

Pickle schema check: `{segment_id, image, action, text}`; `image[0]` is
`<log>/<frame>.npy` (two components, as the dataset expects), `action`
(200, 8, 3) float64 in [-1, 1], `text` length == frames.

Download state at the same time: DBs 7/9 zips + mini + maps (12,066 .db),
cameras 4/43 train tars + all 9 mini shards; 51 tar shards (~5.2 TiB) queued at
8 workers (~30 MB/s aggregate, ETA ~50 h); 8.1 TiB free. Two orphan duplicate
curls writing the same tars were killed; queues relaunched cleanly.

## 2026-11-12 04:00-07:20 CST — nuPlan subset repaired, re-fetched, pickled (PASS)

### What the corruption actually was

The duplicate-writer episodes left three kinds of damage, and they need
different fixes:

1. **Banded header damage** (cam12/13/14/15/17): a stretch where two curls
   interleaved appends. `tar -tf` exits rc=2 with `Skipping to next header`,
   but the rest of the archive is canonical. Fixed by re-fetching the band plus
   padding and splicing it in place; each tar needed 1-6 windows of 0.1-4.7 GiB.
2. **Data-level divergence** (cam16/18/19): header walk is *clean* yet
   `local[off] != s3[off]` for 1 MiB windows across the first 20 GB - the
   bytes are simply wrong while the tar structure survives. Not repairable by
   band patching; re-downloaded from scratch.
3. **Mid-stream zero runs** (cam19): a run of NUL blocks inside the archive
   followed by more members. Both GNU tar and the header walker treat a zero
   block as EOF, so the walker reported "clean" while tar still printed
   `Skipping to next header` (twice). The final block layout was verified
   directly (18 trailing NUL blocks = legitimate EOF), so the run was
   mid-archive, not at the tail.

### Tools written for this (all on a53 /tmp)

- `tar_bands.py` — walks headers; on a bad block it probes forward in 1 MiB
  steps for the resync header, then refines backwards in 512 B steps. Reports
  `[prev_good, resume)` windows in seconds instead of the 512 B-at-a-time walk.
- `tar_bands2.py` — same, but treats a zero run followed by more data as damage
  (the case `tar_region.py` and `tar -tf` agree to stop on).
- `splice.sh` — fetches `[S,E]` in 4 MiB-ish chunked `curl -r` calls and
  `dd ... oflag=seek_bytes seek=$S conv=notrunc` into the file; retries from the
  partial length if a chunk fails.
- `seg_dl.sh` — N parallel byte-range downloads to `.segN` files, then `cat`
  them together; used for the fresh cam16/18/19 fetches (3 segments each).
- `resume_archive.sh` — append-only resume with stall detection.
- `sample_cmp.sh` — md5-compares a 1 MiB local window against the same S3 range;
  this is what distinguished band damage from data-level divergence.
- `zip_fix.py` — splices one member's compressed range (plus its local header
  when that is what broke); `zip_crc.py` — full CRC walk of a DB zip.

### Link behaviour that shaped the design

- `curl` **hangs** on this path instead of failing, so every fetch now carries
  `--speed-limit 2000 --speed-time 45`; before that, two splices sat at 1.4 GB
  and 87 MB for 20 min with the process still alive.
- Throughput recovered completely: 3-6 flows sustain **33-41 MB/s** aggregate
  (per-flow ~11 MB/s). The 0.1 MB/s-per-flow collapse of 2026-11-11 is over.
- Scan "resume" offsets understate a band: the damage regularly straddles the
  window edge, so patch windows are padded 32-64 MiB on both sides.

### Final state of the subset (train camera 12-19)

All eight tars are byte-exact S3 size and `tar -tf` rc=0, 0 errors:

| shard | size (GB) | members | logs | DB | CAM_F0 |
|---|---|---|---|---|---|
| cam12 | 125.8 | 551,981 | 33 | 33/33 | extracted |
| cam13 | 122.8 | 581,954 | 48 | 48/48 | extracted |
| cam14 | 129.1 | 600,080 | 44 | 44/44 | extracted |
| cam15 | 126.3 | 574,083 | 18 | 18/18 | extracted |
| cam16 | 134.4 | 648,473 |  8 |  8/8  | extracted |
| cam17 | 110.2 | 529,425 |  7 |  7/7  | extracted |
| cam18 | 132.1 | 641,195 | 17 | 17/17 | extracted |
| cam19 | 110.6 | 536,918 | 13 | 13/13 | extracted |
| total | 981.4 | 4,664,109 | 188 | 188/188 | |

cam12/13/14/15/17 match S3 md5 at sampled offsets (5/27/55 GB grid);
cam16/18/19 are fresh downloads (0 errors, full member counts restored -
cam16 gained 495 members over the patched copy, cam19 one).

Note: a shard holds the same log name in up to 8 channel dirs, and frames are
named by content hash, so identical JPEGs collapse to one filename
(5,691 tar entries -> 5,690 files on disk for one log). That is not data loss.

### Pickle run (`_fetch/run_full_pipeline.sh` variant, `run_subset_pipeline.sh`)

Only logs that have **both** a `.db` and `images/<log>/CAM_F0` are fed in
(373 of the 374 image logs; `db_subset/` is a symlink farm). Output:

- step0: 373/373 logs exported, **1,067,449 frames**, missing_images=0
- step1: **5,385 segments** (200 frames each)
- step2: 0 failed segments; step3a threshold 2.0 m (mean 0.620, sd 2.947)
- step3b: commands go straight 867,903 / left 53,252 / right 141,385
- step4 + verify_final: **PASS**
- pickle `_full/output/nuplan_processed_data.pkl` (284.7 MB): 5,385 segments,
  1,062,540 frames, keys `{segment_id, image, action, text}`,
  `action` (200, 8, 3) float64 in [-0.329, 1.000], `image[i]` =
  `<log>/<hash>.npy`. `qwenvl/dataset/data_qwen_vla.py:399-414` rewrites that to
  `<data_root>/<log>/CAM_F0/<hash>.jpg`, so `--data_root` =
  `/mnt/sfs_turbo/datasets/nuplan-v1.1/images` for `nuplan2va_ross`.

Normalizer: `_full/output/normalizer/` is empty; the repo's
`configs/normalizer_nuplan/norm_stats.json` is the one the launcher uses.

### DB zips

- vegas_5: 1 bad member (`2021.07.13.18.48.33_veh-37_00440_01932.db`, 469 MB
  compressed) - spliced, CRC ok.
- vegas_6: 3 bad members (724 MB, 107 MB, and one whose local header was gone,
  525 MB incl. header) - all spliced, all CRC ok.
- Both re-extracted into `db/` (the earlier extraction had stopped at the first
  CRC error): 13,437 -> **14,571** files, all four repaired members pass
  `sqlite3 "pragma quick_check" -> ok`. Train DB shards are now complete
  (boston, pittsburgh, singapore, vegas_1-6); `val` is in `db/` too.

### Still open

- Camera shards 20-199 are **not** downloaded (5.3 TiB, ~37 h at 40 MB/s).
- The 12-19 subset is a pretrain smoke set, not the paper's 8k-step corpus.

## 2026-11-12 — NAVSIM SFT four-arm A/B and full navtest PDMS (PASS)

Produced in **ZYC's checkout**, not in `/mnt/sfs_turbo/lmc/DriveVLA-W0`: repo
`/mnt/sfs_turbo/zyc/DriveVLA-W0`, branch `zyc-hif8`, commit `63898d1` (same commit
message as this repo's `4f34d27`, **different hash** — the two histories are not
the same), plus 8 modified + 52 untracked files. Records: exp 4-9 in the
experiment log above.

### Config (identical for all four arms except quantisation)

| Field | Value |
|---|---|
| dataset | `navsim2va_ross`, `/mnt/sfs_turbo/zjj/datasets/DriveVLA-W0/navsim_emu_vla_256_144_trainval_pre_1s.pkl` (103,288 scenes), `--data_root .../sensor_blobs/trainval` |
| model | `/mnt/sfs_turbo/models/Qwen3-VL-2B-Instruct` + SD-1.5 `unet` (world model **on**) |
| params | total 3072.6M, trainable 2988.9M |
| schedule | 4000 steps, 8 NPUs x bs 6 x ga 1 = **gb 48**, warmup 50, lr 8e-5 -> min 1e-6, cosine_with_min_lr, wd 0.1, clip 5.0, beta (0.9, 0.95) |
| data pipeline | `cur_frame_idx 3`, `future_nums 8`, `use_previous_actions`, `max_pixels 147456`, `min_pixels 12544`, `model_max_length 1400`, seed 42 |
| deepspeed | `scripts/sft/zero1.json` (zero2 does not fit at this microbatch) |
| ckpt | `--save_strategy no`; the final model is written by `safe_save_model_for_hf_trainer` (6.4 GB incl. tokenizer + preprocessor) |

### Results (navtest, 12,146 scenes, PDMS v1, 0 failed scenarios)

| Arm | Quantisation | Final loss (step 4000) | **PDMS** | vs bf16 | Mini (21 scenes) |
|---|---|---|---|---|---|
| `night_bf16` (a52) | off, baseline | 1.8074 | **68.43** | — | 46.13 |
| `night_hif8_168` (a53) | `cts`, ignore `lm_head,o_proj` | 1.8021 | **68.69** | +0.27 | 44.55 |
| `night_hif8_196` (a51) | `cts`, ignore `lm_head` | 1.8013 | **69.89** | +1.46 | 40.93 |
| `night_hif8_edge3` (a54) | `cts`, + layers 0-2/25-27 bf16 | 1.8088 | **67.55** | -0.79 | 48.67 |

Wall clock ~2 h 01 m per arm (06:13:10 -> 08:14:22 for the bf16 arm; the other
three ended 08:14:54 / 08:15:03 / 08:15:22), i.e. ~1.82 s/step at gb 48.

Reading the table: one seed, one run per arm, no error bar. The four PDMS scores
sit in a 2.3-point band and the four final losses differ by 0.008 nats, so this
data does not rank the arms — it only shows that HiF8 (168/196/edge3) did not
degrade PDMS relative to bf16 by any amount visible above single-seed noise. Do
not quote the +1.46 on the 196 arm as a gain. The 21-scene mini run ranks the arms
completely differently (edge3 first, 196 last) and is **not** a comparison — it
only proves each checkpoint loads and the chain runs.

### Which sub-metric moves the PDMS

Recomputed from the per-scene CSVs (`exp/eval_all_<arm>_full/<ts>/<ts>.csv`); the
header plus a `token="average"` summary row inflate the row count to 12,147, and
the 12,146 real scenes reproduce the logged scores exactly (0.684286 / 0.686950 /
0.698910 / 0.675533).

| mean over 12,146 scenes | bf16 | HiF8-168 | HiF8-196 | HiF8-edge3 |
|---|---|---|---|---|
| PDMS | 0.6843 | 0.6869 | 0.6989 | 0.6755 |
| no-at-fault collision (NC) | 0.9257 | 0.9259 | 0.9293 | 0.9226 |
| drivable-area compliance (DAC) | 0.8134 | 0.8148 | **0.8265** | 0.8082 |
| ego progress (EP) | 0.6287 | 0.6327 | **0.6454** | 0.6219 |
| TTC within bound | 0.8576 | 0.8555 | 0.8581 | 0.8495 |
| comfort | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| scenes with DAC = 0 | 2,266 | 2,249 | **2,107** | 2,329 |
| scenes with NC = 0 | 812 | 800 | **775** | 848 |
| scenes with DDC = 0 | 599 | 614 | 603 | 663 |

Exact decomposition by veto status (contribution to the mean-score delta, `n` =
scene count; `x` = arm, `r` = bf16):

| arm | Δ PDMS | both clean | bf16 vetoed, arm not | arm vetoed, bf16 not |
|---|---|---|---|---|
| 168 | +0.0027 | +0.0013 (8,146) | +0.0652 (971) | −0.0634 (937) |
| 196 | +0.0146 | +0.0023 (8,163) | +0.0745 (1,108) | −0.0620 (920) |
| edge3 | −0.0088 | −0.0014 (8,148) | +0.0553 (832) | −0.0625 (935) |

Inside the both-clean scenes, where no veto couples the terms, first-order
contributions for the 196 arm are EP +0.0020, TTC +0.0002, comfort 0.0000.

So the arm spread is **not** a smooth metric difference. It is ~4.6 % of scenes
gaining and ~5.4 % losing the multiplicative veto, each swing worth ~0.25 of that
scene's score, and the net is the small imbalance of the two. DAC is the dominant
flip (2,107-2,329 zeroed scenes per arm) and DDC also vetoes despite carrying
weight 0. Two consequences: comfort never fails in any arm (0 scenes), so its 2/12
weight is a constant and explains nothing; and a ~1,000-scene symmetric churn of a
0/1 flag is exactly the quantity that needs a second seed before it can be read as
a quantisation effect.

### How the eval was run

`tools/zyc/eval_ckpt.sh <ckpt> <tag> full 2` per arm (four in parallel, 2 NPUs
each, `tools/zyc/eval_all.sh`), two stages:

1. **Inference** — `venv-hif8`, `torchrun --nproc_per_node=2
   inference/qwen/inference_action_navsim_vava.py`, `--test_data_pkl
   navsim_workspace/navtest_qwen_2va.pkl`, `--token_yaml
   navsim_workspace/navtest_tokens.yaml`, `--norm_stats_path
   configs/normalizer_navsim_trainval/norm_stats.json`, `--cur_frame_idx 3
   --future_nums 8 --model_max_length 1400 --use_previous_actions --bf16
   --save_gt`, images from
   `/mnt/sfs_turbo/lmc/navsim_openscene/openscene-v1.1/sensor_blobs/test`.
2. **PDMS** — `run_pdm_score.py train_test_split=navtest agent=emu_vla_agent`,
   run from the separate conda env `/mnt/sfs_turbo/zyc/miniconda3/envs/navsim`
   (python 3.9, nuplan-devkit + hydra), Ray pool of 192 threads, metric cache
   `navsim_workspace/exp/metric_cache`.

Artifacts per arm: `navsim_workspace/eval_all_<arm>_full/json_output`
(12,146 `<token>.json` + 12,146 `_agent_human_traj_diff.json` + 12,146 `.png`)
and `navsim_workspace/exp/eval_all_<arm>_full/<timestamp>/` with the CSV and
`run_pdm_score.log`. The outer `eval_all.log` holds only its two startup lines,
so the per-arm `run_pdm_score.log` and CSV are the record.

### Caveats that belong with these numbers

- The HiF8 code is **not committed**: `models/quant/` is untracked, and
  `argument.py`, `utils/train_qwen_vla.py`, `modeling_qwen3_vl_ross.py`,
  `denoiser_sd.py`, `unet_2d_condition.py`, both launchers and `FACTS.md` are
  modified. The determinism package in those edits is what makes the four arms
  comparable at all (seed before model build — the denoiser mlp/pos_embed are
  randomly initialised; `torch.npu.conv/matmul.allow_hf32 = False`; `.contiguous()`
  before the deterministic `F.interpolate`; UNet timestep `float64 -> float32`).
- Evaluation loads the plain `Qwen3VLForConditionalGeneration`; `denoiser.*` /
  `vae.*` load as unexpected keys, so PDMS scores the action policy only. The
  world model is exercised in training, not in this metric.
- PDMS v1 only (v1.1 devkit); EPDMS v2 is not implemented in this checkout.
- Eval inputs used here are `navtest_qwen_2va.pkl` + `navtest_tokens.yaml`
  (both 12,146 scenes / tokens, 2026-11-11 09:38) and the metric cache above —
  not the `tools/zyc/make_navtest_pkl.py` path, which builds the same schema.

### Stage-1 (nuPlan 2VA pretrain) trial

- `runs/pretrain_trial50`: first trial on the generated
  `_full/output/nuplan_processed_data.pkl` (5,385 segments), mb 12 x 8 cards
  (gb 96), 50 steps, bf16, world model on → **completed**, `TRAIN_EXIT=0`,
  loss 4.729 at step 50, 6.4 GB checkpoint. Its `train.log` stamps are 8 h
  behind host CST (01:48:39 -> 01:52:49; directory mtime 09:52 CST).
- `runs/pretrain_trial50_hif8`: same with `HIF8=cts` — killed by SIGTERM at
  ~2 min 45 s, no checkpoint. Not yet requeued.
- `drivevla-w0-zyc/nuplan_pickle/` (09:24) holds 3 exported logs with an empty
  `output/` — an aborted pickle attempt, unrelated to the working `_full` pickle.

### Box state while this was recorded

- `tools/zyc/extract_v2.sh 27 28` is still extracting `CAM_F0` from the held
  camera tars: `.../nuplan-v1.1/images` went 540 -> **708 log dirs**, 9 tars
  left, guarded by `tools/zyc/diskguard.sh`. Shared SFS **1.9 T free of 21 T
  (92 % used)**.
- No ZYC job is running. All 8 NPUs on a53 and a54 are held by another tenant's
  2-node Qwen3-VL-8B 50-step MFU run (a53 master, a54 rank 1), so new arms have
  to wait or move to a51/a52.
- `watchdog.log` stops at 08:35 and nothing supervises ZYC's jobs any more.

### Open

1. Publish or reconcile the HiF8/determinism delta — it lives only in ZYC's
   checkout, and `models/quant/` is not even tracked.
2. Requeue the HiF8 stage-1 trial once the cards free; bf16 stage-1 has only run
   to step 50.
3. Repeat at least one arm with a different seed before quoting any PDMS delta.
4. Finish the camera backfill (shards 20-199) against 1.9 T of free space.

## 2026-11-13 — 2B `aligned` family (incl. HiF8 static-scale) and 7B family: full navtest PDMS + sub-metrics

Exp 10-19. Still produced in **ZYC's checkout** (`/mnt/sfs_turbo/zyc/DriveVLA-W0`,
branch `zyc-hif8` @ `63898d1` + the same uncommitted HiF8/determinism edits).
Every number below was read on 2026-11-13 09:59 CST from that box, not re-run.

> **2026-11-24 correction — the two "DTS" rows below are static-scale, not interval-10.**
> The optimizer post-step hook advanced the DTS clock twice per training step. With an even
> interval and `sample_last=1`, the sampler condition never fired, so the cold-start scale
> remained fixed for the entire run. The old `aligned_hif8_{132,196}_dts` scores therefore
> measure a **static-scale HiF8 recipe**, not delayed scaling at interval 10. True interval-10
> results first appear in the 11-18/19 `r2` runs, whose logs show
> `clock_src=trainer`, `static=False`, and positive refresh counts.

Per-arm records: `one_<tag>.log` (train summary + HBM), `runs/<tag>/train.log`,
`runs/<tag>/trainer_state.json`, `eval_<tag>.log` (eval windows + final PDMS),
per-scene CSVs at `navsim_workspace/exp/eval_<tag>_full/<timestamp>/<timestamp>.csv`,
and `submetrics.py` (stdlib; reads those CSVs, intersects the scene sets, prints
means and paired t against a chosen baseline).

### The `aligned` / `w7b` families are not on the exp 4-7 recipe

Read off each run's own lr series (`trainer_state.json` -> `log_history`):

| family | first logged lr | peak lr | implied warmup |
|---|---|---|---|
| `night_*` (exp 4-7) | 1.6e-6 | 8e-5 | 50 steps |
| `aligned_*`, `w7b_*` (exp 10-19) | 5e-8 | 1e-5 | 200 steps |

So the **0.68 -> 0.81 level shift between the two families is not a quantisation
result**, and the two families must not be compared with each other. Which knob
drives the shift is **not established**: the run record carries the lr ladder
only, and the launcher (`tools/zyc/run_sft_navsim.sh`, mtime 11-13 03:46) postdates
the 11-12 arms so it cannot be cited for them. Everything below compares arms
inside one family, where data order, seed, batch and schedule are shared.

### 2B (Qwen3-VL-2B-Instruct): 4000 steps, 8 NPUs x bs 6 (gb 48), seed 42, zero1, world model on

| Arm | HiF8 | Quantised Linear | Final loss | Train | Eval (cards) | mini | **full PDMS** | vs bf16 |
|---|---|---|---|---|---|---|---|---|
| `aligned_bf16` | off | 0 | 1.8703 | 120 min | 11-12 19:36-20:15 (4) | 0.5776 | **0.81203** | — |
| `aligned_hif8_168` | `cts`, ignore `lm_head,o_proj` | 168 | 1.8910 | 120 min | 11-13 06:32-06:55 (8) | 0.5703 | **0.80748** | −0.56 % |
| `aligned_hif8_132` | `cts`, + layers 0-2/25-27 bf16 | 132 | 1.8816 | 120 min | 11-13 07:29-07:54 (8) | 0.6168 | **0.80980** | −0.28 % |
| `aligned_hif8_196` | `cts`, ignore `lm_head` | 196 | 1.8915 | 120 min | 11-12 19:36-20:15 (4) | 0.6113 | **0.81026** | −0.22 % |
| `aligned_hif8_132_dts` | `dts` label, **static scale** (broken clock), ignore as 132 | 132 | 1.8927 | 125 min | 11-13 09:18-09:42 (8) | 0.6525 | **0.80985** | −0.27 % |
| `aligned_hif8_196_dts` | `dts` label, **static scale** (broken clock), ignore `lm_head` | 196 | 1.8844 | 129 min | 11-13 09:11-09:35 (8) | 0.6438 | **0.81971** | **+0.95 %** |

### 7B (Qwen2.5-VL-7B-Instruct): same recipe as the 2B aligned family, 4000 steps, gb 48, seed 42

| Arm | HiF8 | Quantised Linear | Final loss | Train | Eval (cards) | mini | **full PDMS** | vs bf16 |
|---|---|---|---|---|---|---|---|---|
| `w7b_bf16` | off | 0 | 1.6984 | 143 min | 11-13 06:39-07:03 (8) | 0.7006 | **0.84066** | — |
| `w7b_hif8_132` | `cts`, + layers 0-2/25-27 bf16 | 132 | 1.6932 | 139 min | 11-13 08:04-08:27 (8) | 0.7462 | **0.83970** | −0.11 % |
| `w7b_hif8_168` | `cts`, ignore `lm_head,o_proj` | 168 | 1.7198 | 137 min | 11-13 06:14-06:37 (8) | 0.8067 | **0.83999** | −0.08 % |
| `w7b_hif8_196` | `cts`, ignore `lm_head` | 196 | 1.7092 | 137 min | 11-13 06:09-06:32 (8) | 0.7499 | **0.83738** | −0.39 % |

`w7b_hif8_132` needed two attempts (first `TRAIN_EXIT=1`, then a clean 4000/4000).

### Quantisation scope, confirmed in code

`utils/train_qwen_vla.py:346-380` turns `--hif8_apply` / `--hif8_ignore` into dotted
substring lists (defaults `model.language_model.layers.` / `lm_head,o_proj`), and
`models/quant/hif8_cts.py:163-193` / `hif8_dts.py:404-434` apply the identical rule:
a `nn.Linear` is replaced only if its FQN contains an `apply` substring, contains no
`ignore` substring (ignore wins), and `min(in_features, out_features) >= 64`;
everything else stays bf16 and is only recorded as skipped.

Consequence: `apply` never reaches the head, so **`lm_head` is bf16 in every arm**
(168, 196, 132, both DTS arms, and all four 7B arms). The `lm_head` entry in the
ignore list is a guard, not the effective switch. The arms differ as follows:

| arm | ignore list | quantised | composition |
|---|---|---|---|
| 168 | `lm_head, o_proj` | 168 | 28 layers x 6 (q, k, v, gate, up, down) |
| 196 | `lm_head` | 196 | 28 layers x 7 (adds **o_proj**) |
| 132 | `lm_head, o_proj, layers.0.,1.,2.,25.,26.,27.` | 132 | 22 layers x 6 |

So the 196 arms differ from 168 by quantising `o_proj` (28 matrices), **not** by
touching `lm_head`; the 132 arms additionally keep layers 0-2 / 25-27 in bf16.
The code's own self-check maps `{lm_head}` -> 196, `{lm_head,o_proj}` -> 168,
`{lm_head,down_proj}` -> 168, `{lm_head,o_proj,down_proj}` -> 140; the 132 arms carry
an extra ignore prefix so no expected count is asserted, which is why only the 168
and 196 logs print `[HiF8] 数量自检通过`. DTS uses the same scope with `interval=10`
(the code rejects `interval < 2`; 1 would be CTS) and `amax_sample_last` in
`1 .. interval-1`. For these historical `_dts` runs, that intended schedule did not execute:
the clock bug left every scale at its cold-start value.

Within the 2B family this gives two clean single-knob contrasts: 168 -> 196 isolates
`o_proj` quantisation (0.80748 -> 0.81026), and 196 -> 196_dts isolates **static scaling**
from CTS (0.81026 -> 0.81971). It does **not** isolate interval 10.

### The dataset's window design sets the resolution of every comparison here

Loaded both pickles on 2026-11-13 (host `python3` for the eval pickle,
`docker exec zyc-w0 python` for the 335 MB train pickle):

| pickle | entries | segments | logs | windows/segment | windows/log |
|---|---|---|---|---|---|
| `navsim_emu_vla_256_144_trainval_pre_1s.pkl` | 103,288 | **1,192** | 162 | mean 86.7 (1 … 1,080) | 638 |
| `navtest_qwen_2va.pkl` (ours) | 12,146 | **136** | 44 | mean 89.3 (8 … 568) | 276 |
| `navsim_emu_vla_256_144_test_pre_1s.pkl` (zjj, official) | 12,146 | — | — | — | — |

So "12,146 scenes" and "103,288 scenes" are **window counts**, not independent
scenes: they are 136 and 1,192 NAVSIM scenes respectively, each expanded into ~87-89
sliding windows. The windows inside a segment sit 0.5 s apart (`pre_1s_action` is the
`action` array shifted by 2 rows, i.e. 2 Hz) and each carries a 12-step (6 s) horizon,
so **adjacent windows share 11 of 12 future steps and 3 of 4 history images**. Segment
and log sets of the two splits are disjoint (0 overlap on both), and our navtest pkl
matches zjj's official test pkl entry-for-entry (nearest-neighbour max-abs action
distance <= 0.017 over 150 sampled entries; only ordering and float32 rounding differ).

What that does to the 196-dts vs bf16 comparison:

| unit of analysis | n | mean Δ PDMS | t |
|---|---|---|---|
| windows (naive, what `submetrics.py` prints) | 12,146 | +0.00768 | 2.65 |
| segment means | 136 | +0.00714 | 1.87 |
| log means | 44 | +0.00693 | 1.46 |
| log block bootstrap (4,000 resamples) | 44 | +0.00765, 95 % CI [+0.0010, +0.0145] | — |

Window-level ICC of the PDMS delta is 0.01, design effect ~1.9, so clustering
inflates the window-level t by ~1.4x rather than by sqrt(89). One SE at segment
level is **0.38 PDMS points**, i.e. the eval resolves ~1-point differences at ~2.5 sigma
and cannot resolve anything under ~0.5. All the non-DTS arms (-0.22 … -0.56 %) sit
inside 1.2 SE. The +0.95 % survives the coarser units but only marginally (p ~ 0.06
at segment level, 0.15 at log level) — it moves from "outside noise" to "borderline"
and needs the second seed.

Estimator choice moves the verdict on the same two checkpoints, so quote the unit:
window-level t 2.65 (p 0.008); cluster-robust by segment t 2.50; cluster bootstrap on
the window-weighted mean 95 % CI [+0.0016, +0.0137] (P(<=0) = 0.008); equal weight per
scene CI [-0.0002, +0.0146] (P(<=0) = 0.030); sign-flip on scene means p 0.061; log
level p 0.158. Segment size does not bias the delta (corr(log windows, delta) = +0.03),
so the spread between estimators is variance, not a length effect. With a scene-level
delta SD of 0.044 and 136 scenes, 80 % power is only reached at a **1.1-point** PDMS
difference — a 0.8-point effect is expected to land on the boundary, which is exactly
where this one sits.

The hard-flag surplus behaves the same way: 68 segments net +236 vetoed scenes
against 39 segments net -100 (120 of the 136 segments involved, largest single net
+14), so it is a broad, small shift rather than a handful of drives.

### Sub-metrics, 2B family, 12,146 common scenes, paired against `aligned_bf16`

`python3 submetrics.py aligned_bf16 aligned_hif8_132 aligned_hif8_132_dts aligned_hif8_196 aligned_hif8_196_dts aligned_hif8_168`

| sub-metric | bf16 | 132 | 132-static | 196 | **196-static** | 168 |
|---|---|---|---|---|---|---|
| NC no-fault collision (hard) | 0.97427 | 0.97402 (−0.03 %) | 0.97411 (−0.02 %) | 0.97328 (−0.10 %) | **0.97604 (+0.18 %)** | 0.97143 (−0.29 %) |
| DAC drivable area (hard) | 0.90277 | 0.90252 (−0.03 %) | 0.90227 (−0.06 %) | 0.90482 (+0.23 %) | **0.91092 (+0.90 %)** | 0.90186 (−0.10 %) |
| DDC driving direction (hard) | 0.96690 | 0.96814 (+0.13 %) | 0.96600 (−0.09 %) | 0.96801 (+0.12 %) | **0.96913 (+0.23 %)** | 0.96723 (+0.03 %) |
| EP ego progress (soft) | 0.75325 | 0.75202 (−0.16 %) | 0.75007 (−0.42 %) | 0.75193 (−0.18 %) | **0.75937 (+0.81 %)** | 0.74930 (−0.52 %) |
| TTC within bound (soft) | 0.92985 | 0.92631 (−0.38 %) | 0.92730 (−0.27 %) | 0.92467 (−0.56 %) | **0.93101 (+0.12 %)** | 0.92351 (−0.68 %) |
| comfort (soft) | 0.99992 | 0.99984 | 0.99984 | 0.99992 | 1.00000 | 0.99984 |
| **PDMS** | 0.81203 | 0.80980 (−0.28 %) | 0.80985 (−0.27 %) | 0.81026 (−0.22 %) | **0.81971 (+0.95 %)** | 0.80748 (−0.56 %) |
| PDMS paired t | — | −0.76 | −0.74 | −0.60 | **+2.65** | −1.53 |

### Sub-metrics, 7B family, same 12,146 scenes, paired against `w7b_bf16`

`python3 submetrics.py w7b_bf16 w7b_hif8_132 w7b_hif8_168 w7b_hif8_196`

| sub-metric | bf16 | 132 | 168 | 196 |
|---|---|---|---|---|
| NC | 0.98230 | 0.98226 (−0.00 %) | 0.98012 (−0.22 %) | 0.98123 (−0.11 %) |
| DAC | 0.92475 | 0.92335 (−0.15 %) | 0.92417 (−0.06 %) | 0.92269 (−0.22 %) |
| DDC | 0.97394 | 0.97575 (+0.19 %) | 0.97477 (+0.09 %) | 0.97452 (+0.06 %) |
| EP | 0.77838 | 0.77749 (−0.11 %) | 0.77784 (−0.07 %) | 0.77615 (−0.29 %) |
| TTC | 0.94385 | 0.94443 (+0.06 %) | 0.94410 (+0.03 %) | 0.94097 (−0.31 %) |
| comfort | 1.00000 | 1.00000 | 1.00000 | 1.00000 |
| **PDMS** | 0.84066 | 0.83970 (−0.11 %) | 0.83999 (−0.08 %) | 0.83738 (−0.39 %) |
| PDMS paired t | — | −0.43 | −0.30 | −1.41 |

### Loss trajectory, 2B `aligned_bf16` vs `aligned_hif8_168`: EMA(β=0.9), 4000 steps

Added 2026-11-13. Both runs log one `{'loss': …}` line per step, 4000 each, so the
two series pair by step index:

| source | path |
|---|---|
| bf16 | `/mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs/aligned_bf16/train.log` |
| HiF8-168 | `/mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs/aligned_hif8_168/train.log` |

Pairing check: `corr(loss_bf16, loss_168) = 0.9999`; sd of the step-wise difference
0.0173 against sd of the loss 0.381 after warmup. The arms saw the same batch order,
so what follows is the quantisation difference, not data order.

Definitions, because the two "EMA" numbers are not interchangeable:

- `rel_t = (L_168,t − L_bf16,t) / L_bf16,t` (signed, per step)
- `E_1 = L_1`, `E_t = 0.9·E_{t−1} + 0.1·L_t` — EMA of the loss
- **rel of the EMA** = `(E_168,t − E_bf16,t) / E_bf16,t` — this is the "EMA diff"
- **EMA of the rel** = `EMA(rel_t)` — a different number, quoted below for contrast

| quantity | value |
|---|---|
| **EMA(0.9) rel difference, mean over 4000 steps** | **+0.3045 %** |
| EMA(0.9) rel, endpoint (step 4000) | +0.7500 % |
| EMA(0.9) rel, min … max | −0.4327 % … +1.1114 % |
| EMA(0.9) rel, mean over last 500 steps | +0.4748 % |
| EMA(0.9) rel, mean over last 100 steps | +0.5731 % |
| EMA of `rel_t`, mean / endpoint | +0.3081 % / +0.7463 % |
| EMA(β=0.99) rel, mean / endpoint | +0.2723 % / +0.5380 % |
| per-step `rel_t`, signed mean / absolute mean | +0.3108 % / 0.6728 % (ratio 2.17) |
| per-step `rel_t`, median / p95 / p99 / max | 0.5501 % / 1.7593 % / 2.3030 % / 4.2399 % |
| mean Δ in nats; `exp(Δ)−1` | +0.00579 nats; +0.5805 % |
| EMA(0.9) steps outside the 0.25 % band | 2400 / 4000 (60.0 %) |
| post-warmup (201–4000) EMA rel, mean | +0.3245 % |

Drift, mean of `rel of the EMA` inside each window: 1–500 +0.1056 % → 501–1000
+0.2922 % → 1001–2000 +0.2168 % → 2001–3000 +0.3435 % → 3001–3500 +0.4428 % →
3501–4000 +0.4748 %. Final printed loss 1.8703 (bf16) vs 1.8910 (168), i.e. +1.1068 %
on the last step.

Reading the loss: the offset is one-directional (HiF8 strictly higher,
`abs/signed = 2.17`), it grows through training, and it fails the 0.25 % EMA band on
60 % of steps. In absolute terms it is small — the step-wise difference is 4.5 % of
the loss sd — so this is the same optimisation trajectory with a slight upward bias,
not a diverged run. It is also *not* the explanation of the PDMS delta below: the
2B bf16→168 PDMS shift is −0.56 % and is carried by hard-flag membership, while the
7B 168 arm ends at a **larger** final-loss gap (+1.26 %, 1.6984 → 1.7198) yet a
**smaller** PDMS shift (−0.08 %), so loss and PDMS are not proportional here.

### Reading, and what these numbers do not support

- `aligned_hif8_196_dts` (actually static scale) is the only arm in either family that moves PDMS outside
  noise (+0.95 %, paired t 2.65). Every other arm is a small negative
  (−0.08 … −0.56 %, |t| < 1.6); on 7B nothing beats bf16 in any direction, largest
  loss −0.39 % on the 196 arm. In the 11-12 `night` family two arms (168, 196)
  were above bf16, but that family is a different recipe, so it is only the
  **sign pattern** that repeats (the `196` config above bf16 in both families), not
  the magnitude.
- **Where the +0.95 % actually comes from** (decomposition over the per-scene CSVs;
  groups defined by whether any of NC/DAC/DDC is 0 in an arm):

  | group | n | contribution to Δ PDMS |
  |---|---|---|
  | both clean | 9,903 | −0.00100 |
  | bf16 vetoed, arm not | 801 | +0.05500 |
  | arm vetoed, bf16 not | 665 | −0.04636 |
  | both vetoed | 777 | +0.00005 |
  | **total** | 12,146 | **+0.00768** |

  Hard-flag zeros, bf16 -> arm, are NC 276 -> 254, DAC 1,181 -> 1,082,
  DDC 226 -> 206, i.e. 1,578 -> 1,442 scenes carrying any veto: **136 fewer**.
  That surplus is the entire delta. Inside the 9,903 scenes where neither arm is
  vetoed the quantised arm is slightly **worse** (EP −0.0033, TTC +0.0003,
  comfort 0.0000), so the all-scene EP +0.81 % above is a membership effect — which
  scenes carry a veto — not better progress where both arms drive cleanly.
- The other three arms show the same two large opposing groups nearly cancelling
  (196: 781 / 757; 132-dts: 771 / 762; 168: 763 / 786) and are likewise negative
  inside both-clean scenes (−0.0019 … −0.0023). So "a quantised arm beats bf16"
  is here a statement about 136 scenes out of 12,146 where bf16 takes a DAC/NC hit
  and the quantised arm does not — not about a better policy.
- Candidate causes for that surplus, **none established**: (i) training noise —
  one run per arm, so the run-to-run spread of the veto count is unknown;
  (ii) quantisation noise acting as a regulariser in a short schedule (4000
  steps x 48 = 192 k draws over 103,288 windows, i.e. 1.86 passes per distinct
  window but only **1,192 distinct driving behaviours**) — consistent with the sign
  pattern, higher teacher-forced loss (1.8844 vs 1.8703; the 168 arm shows the same
  sign at +0.30 % mean / +0.75 % final, see the loss-trajectory section) yet fewer hard-flag
  zeros; (iii) static scaling itself changing hard-flag membership — the CTS -> static
  swing on the same ignore list is 0.81026 -> 0.81971. This is not a refresh-schedule
  effect because the historical run never refreshed. The single-knob contrast
  (196 -> 196_dts = CTS -> static scale, +1.17 pt) puts the swing on the scale recipe,
  not on the extra 28 matrices. (i) vs (ii) separate with a second seed; (iii) needs
  a mechanism test.
- **The old "+0.95 % DTS gain" is retracted.** The refresh schedule never fired in
  `aligned_hif8_196_dts`; the arm measured static scaling. Whether true delayed scaling
  helps or hurts at this scope is not established by this run.
- One seed, one run per arm, no error bar. The 11-12 section's finding is confirmed
  for these arms: a PDMS delta of this size is the net imbalance of ~800-scene
  hard-flag groups swinging ±0.05 each, so a +0.95 % needs a second seed before it
  is quoted as a gain.
- `mini` (21 scenes) is not a comparison: it ranks 168 last on 2B and first on 7B.
  It only proves the checkpoint loads and the chain runs.
- Every eval line prints `valid results: 0`; the CSVs hold 12,146 real scenes and
  reproduce the logged PDMS exactly, so it is a harness log quirk — cause not
  established (the 11-12 four-arm run printed the same).
- PDMS scores the action policy only: `denoiser.*`/`vae.*` load as unexpected keys
  at inference, so the world model is exercised in training, not in this metric.

### How these evals were run

`bash tools/zyc/eval_ckpt.sh <runs/<tag>> <tag> full 8` — inference with
`torchrun --nproc_per_node=8 inference/qwen/inference_action_navsim_vava.py
--test_data_pkl navsim_workspace/navtest_qwen_2va.pkl --token_yaml
navsim_workspace/navtest_tokens.yaml --norm_stats_path
configs/normalizer_navsim_trainval/norm_stats.json --cur_frame_idx 3 --future_nums 8
--model_max_length 1400 --use_previous_actions --bf16 --save_gt`, then
`run_pdm_score.py train_test_split=navtest agent=emu_vla_agent` from
`/mnt/sfs_turbo/zyc/miniconda3/envs/navsim`. Same pkl / token yaml / metric cache
as the 11-12 run (pkl and yaml 11-11 09:38, cache 11-11 09:17), 22 min per full
eval at 8 cards vs 38 min at 2 cards per arm.

### Box state while this was recorded (11-13 09:59 CST)

- No ZYC training or eval process alive on a54; nothing queued after the 09:42 eval.
- `diskguard.log` still ticking (15.3 T free of 21 T); no extraction running.
- The nuPlan data pipeline is blocked at step 3a: `pipeline/step3a_analyze_displacement_distribution.py:336`
  calls `input()` for the threshold choice, so it dies with `EOFError` under a
  non-interactive shell. Step 2 finished first (15,895 actions + waypoints).

### Open (this section)

1. Run a true interval-10 `aligned_hif8_196` arm before making any DTS-refresh claim.
   The historical +0.95 % belongs to the static-scale recipe, not to DTS.
2. Completed 2026-11-24: the historical refresh check failed. Scales were static; the
   first valid refresh evidence is in the 11-19 `r2` logs.
3. Publish the HiF8/DTS/determinism delta — still uncommitted in ZYC's checkout.
4. Give step 3a a non-interactive threshold argument so the pipeline can run
   unattended.

## 2026-11-16 — Pretrain x SFT precision 2x2, sub-metrics, EMA loss, and two SFT stages killed mid-run

All four arms share the same outer recipe: nuPlan 2VA pretrain 8000 steps at lr 5e-5,
gbs 96 (mb 12 x 8), then SFT 4000 steps at lr 1e-5, bs 6 x 8, seed 42, then full
navtest (12,146 scenes / 36,438 json, PDMS v1). The pretrain-lr sweep that produced
the 5e-5 setting is recorded in ZYC's `drivevla-w0-hif8-handoff.md` (08 section), not
here — this section only covers the precision cross.

> **2026-11-24 correction — every `DTS` cell in this section is static-scale.**
> The runs requested interval 10, but the optimizer-hook clock bug prevented all amax
> refreshes. `sft_bfpt5e5_dts*`, `sft_dts196_lr5e5`, and the other 11-16 `DTS` tags below
> therefore measure a fixed cold-start scale. They are not interval-10 DTS results.
> The true interval-10 measurements are the `r2` runs in the 11-19 section.

"HiF8" in the historical tables below means the DTS-tagged **static-scale** variant with
`ignore=[lm_head,o_proj]`, which quantises **196 of 497 Linear layers** (301 left in bf16).

### The four arms

| cell | SFT run dir | pretrain init | chain / driver log |
|---|---|---|---|
| **1** BF/BF | `runs/sft_ptlr5e5` | `runs/pt_ptlr5e5` | `chain_ptlr5e5.log` |
| **2** BF/HiF | `runs/sft_bfpt5e5_dts196sft` | `runs/pt_ptlr5e5` (same as 1) | `sftpt_bfpt5e5_dts196sft.log` |
| **3** HiF/BF | `runs/sft_dtspt5e5_bfsft` | `runs/pt_dts196_lr5e5` | `sftpt_dtspt5e5_bfsft.log` |
| **4** HiF/HiF | `runs/sft_dts196_lr5e5` | `runs/pt_dts196_lr5e5` | `chain_dts196_lr5e5.log` |

Cells 2 and 4 reuse their column partner's pretrain checkpoint byte-for-byte, so the
pretrain stage has only **two** distinct trajectories (1=2 and 3=4) while SFT has four.

### Results

| Pretrain \ SFT | bf16 | HiF8-static-196 |
|---|---|---|
| **bf16** | **1** 0.85473 | **2** 0.85499 |
| **HiF8-static-196** | **3** 0.84810 | **4** 0.85044 |

| metric | 1 BF/BF | 2 BF/HiF | 3 HiF/BF | 4 HiF/HiF |
|---|---|---|---|---|
| NC | 98.493 | 98.469 | 98.242 | 98.337 |
| DAC | 93.644 | 93.776 | 93.150 | 93.430 |
| DDC | 97.855 | 97.884 | 97.859 | 97.921 |
| EP | 79.151 | 79.168 | 78.517 | 78.776 |
| TTC | 95.077 | 94.937 | 94.764 | 94.607 |
| comfort | 100.000 | 100.000 | 99.984 | 100.000 |
| **PDMS** | **85.473** | **85.499** | **84.810** | **85.044** |

The four single-knob contrasts (paired over the same 12,146 scenes, `submetrics.py`):

| contrast | variable isolated | dPDMS | paired t |
|---|---|---|---|
| 2 - 1 | quantise SFT only, bf16 pretrain | +0.03 | +0.13 |
| 4 - 3 | quantise SFT only, HiF8 pretrain | +0.23 | +1.10 |
| 3 - 1 | quantise pretrain only, bf16 SFT | -0.66 | -2.73 |
| 4 - 2 | quantise pretrain only, HiF8 SFT | -0.46 | -1.95 |

### Reading

- **Quantising the SFT stage is free.** Both SFT-only contrasts are positive and
  statistically nil (t +0.13, +1.10); per-factor movement is under 0.3 points on
  every metric. This closes the SFT-side quantisation axis rather than opening it.
- **Quantising the pretrain stage is the only directional cost**, and it is broad:
  EP -0.39 to -0.63, DAC -0.35 to -0.49, TTC -0.31 to -0.33, NC -0.13 to -0.25 all
  move together, DDC does not move (+0.04 / +0.06, noise). So it is not a comfort or
  direction artefact: the quantised-pretrain model drives slightly less far and
  clips slightly more.
- Magnitude is 0.46-0.66 points, about **one noise floor** (+-0.006 from the three
  2e-4 replicates). One seed per cell, no repeats. The paired t is legitimate as a
  within-split comparison of these two trained models; it is not a statement about
  seed-to-seed variation. Report this as a trend, and **do not quote 0.85499 as
  beating 0.85473** — they are tied (+0.03, t +0.13).
- Practical rule for the pipeline: keep HiF8 out of nuPlan pretraining, put it
  anywhere in SFT. Nothing here changes the lr finding; all four cells sit at
  pretrain lr 5e-5 and all four are 4.5-5 points above the 2e-4 arms.

### Loss trajectory: EMA(beta=0.9), action_loss

Definitions as in the 11-13 section: `E_1 = L_1`, `E_t = 0.9 E_{t-1} + 0.1 L_t`,
deviation reported as rel of the EMA against cell 1. Losses are `action_loss` from
each run's `train.log` (the `ross_loss` field in the same dict was not used).

Pretrain, two distinct trajectories:

| EMA @ step | 1 BF | 3 HiF8-static-196 | rel |
|---|---|---|---|
| 500 | 1.7456 | 1.7501 | +0.26 % |
| 1000 | 1.5758 | 1.5898 | +0.89 % |
| 2000 | 1.3157 | 1.3100 | -0.43 % |
| 4000 | 1.2196 | 1.2319 | +1.00 % |
| 6000 | 1.2060 | 1.2034 | -0.22 % |
| 8000 | 1.1165 | 1.1257 | +0.82 % |
| mean, last 500 | 1.1185 | 1.1231 | +0.41 % |

Signed mean over all 8000 steps +0.31 %, absolute mean 0.47 %; the sign flips six
times across the run.

SFT, four arms:

| EMA @ step | 1 BF->BF | 2 BF->HiF | 3 HiF->BF | 4 HiF->HiF |
|---|---|---|---|---|
| 100 | 1.6779 | 1.6777 | 1.6786 | 1.6798 |
| 200 | 1.5427 | 1.5443 | 1.5620 | 1.5628 |
| 500 | 1.4234 | 1.4271 | 1.4204 | 1.4243 |
| 1000 | 1.4483 | 1.4487 | 1.4418 | 1.4430 |
| 2000 | 1.4147 | 1.4127 | 1.4241 | 1.4266 |
| 3000 | 1.2242 | 1.2309 | 1.2496 | 1.2466 |
| 4000 | 1.1917 | 1.1922 | 1.2062 | 1.2054 |
| mean, last 500 | 1.2052 | 1.2101 | 1.2195 | 1.2230 |

Relative EMA deviation against cell 1 (%):

| | @100 | @500 | @2000 | @4000 | last 500 | signed mean | abs mean |
|---|---|---|---|---|---|---|---|
| cell 2 | -0.01 | +0.26 | -0.14 | **+0.05** | +0.41 | +0.17 | 0.22 |
| cell 3 | +0.04 | -0.21 | +0.67 | **+1.22** | +1.21 | +0.83 | 0.95 |
| cell 4 | +0.11 | +0.07 | +0.85 | **+1.15** | +1.51 | +0.96 | 1.06 |

- The SFT loss ranks the arms **exactly as PDMS does**: cells 1 and 2 (1.1917 / 1.1922
  -> 85.47 / 85.50) below cell 4 (1.2054 -> 85.04) below cell 3 (1.2062 -> 84.81).
  The split is inherited from the pretrain stage and is already visible at **SFT step
  200** (+1.25 / +1.30 % for cells 3 / 4), i.e. the quantised pretrain hands SFT a
  measurably worse starting point before the optimiser has done any work.
- **The pretrain loss does not detect the damage.** Cell 3's 8000-step EMA stays
  inside +-1 % of cell 1 and changes sign six times, yet the same checkpoint
  fine-tuned identically loses 0.66 PDMS. So pretrain action loss cannot be used as
  an early-stopping or acceptance signal for a quantised pretrain, and the 2x2 PDMS
  ranking cannot be predicted from the 8k-step curve. This is the opposite of the
  pretrain-lr sweep, where loss and PDMS moved together.
- The shared bump (minimum near step 1000, rise to 2000, drop at 3000) appears in all
  four SFT curves, so it is a property of the SFT recipe / data order, not of an arm.

### Two SFT stages were killed by SIGTERM this morning

| chain | host | SFT killed at | last milestone |
|---|---|---|---|
| `chain_dts132_lr5e5` | a53 | 09:04:39 | SFT step 50 |
| `chain_dts168_lr5e5` | a54 | 09:06:09 | SFT step 50 |

Both `runs/sft_dts{132,168}_lr5e5/train.log` end in `got signal: 15` +
`TRAIN_EXIT=1`, and the chain shells died with them (neither chain log has its
stage-2 exit-code line). Stage-1 checkpoints (1569 tensors / 2 shards / 6.77 GB each)
survived in `runs/pt_dts{132,168}_lr5e5`.

**Cause not established.** Two different hosts, 90 s apart, with no matching entry in
any local log: `diskguard.log` shows 14 TB free and `暂停=0` throughout, and both
`release_*.log`s had finished at 08:44. These two are the "HiF8 pretrain + HiF8 SFT"
arms at 168 / 132 granularity, i.e. not part of the 2x2 above.

### SFT-side quantisation granularity: three placements, all inside noise

The 132 arm's 08:43 eval produced only 5,292 of 36,438 json and was marked FAILED;
both were re-scored by a 4-card eval-only rerun on a54 the same morning.

| arm | SFT quantisation | PDMS |
|---|---|---|
| `bfpt5e5_dts168sft` | DTS tag, **static scale**, ignore `lm_head,o_proj` | 0.85552 |
| `bfpt5e5_dts196sft` | DTS tag, **static scale**, ignore `lm_head,o_proj` (196 Linear) | 0.85499 |
| `bfpt5e5_dts132sft` | DTS tag, **static scale**, ignore `lm_head,o_proj,layers.0-2,layers.25-27` | 0.85286 |

All three start from the same bf16 pretrain checkpoint (`pt_ptlr5e5`) and differ only
in SFT quantisation scope. Spread 0.8529-0.8555 = 0.27 points, every arm within
|t| < 1.7 of cell 1's 0.85473, and 0.85552 is not a new best for the same reason
0.85499 is not. Together with the 2x2 this says the SFT-side quantisation axis is
flat, so further granularity sweeps there are not worth 8-card time.

### All eight arms: the corrected table, and where each gap comes from

Extends the three-placement subsection above to every arm with a full navtest score on the
box, including the two the circulated table omits: `dtspt5e5_bfsft` (pretrain-only
quantisation) and the 168 / 132 HiF8-HiF8 diagonal. Machine-generated from the per-scene
CSVs, nothing re-scored — `tools/zyc/navsim_exp_stats.py <exp dirs>` for the components,
`tools/zyc/pdm_attrib.py <base> <arms>` for the split.

Units: PDMS and every component are means x100 over the 12,146 scenes. The CSV holds 12,147
rows because `run_pdm_score.py` appends a `token=average` summary row; averaging a set
together with its own mean leaves the mean unchanged, so no cell here is biased by it. A gap
quoted in **pd** is one unit of that x100 scale, i.e. 85.473 -> 85.552 is +0.079 pd.

| metric | type | bf16/bf16 | bf16/196 | bf16/168 | bf16/132 | 196/bf16 | 196/196 | 168/168 | 132/132 |
|---|---|---|---|---|---|---|---|---|---|
| NC | hard, mult | 98.49333 | 98.46863 | 98.40277 | 98.34102 | 98.24222 | 98.33690 | 98.35748 | 98.39865 |
| DAC | hard, mult | 93.64400 | 93.77573 | 93.93216 | 93.61107 | 93.15001 | 93.42994 | 93.64400 | 93.77573 |
| DDC | weight 0 | 97.85526 | 97.88408 | 97.85114 | 97.95818 | 97.85938 | 97.92113 | 97.92524 | 97.99111 |
| EP | soft 5/12 | 79.15055 | 79.16768 | 79.18537 | 78.93541 | 78.51746 | 78.77616 | 78.99305 | 79.07991 |
| TTC | soft 5/12 | 95.07657 | 94.93660 | 94.82957 | 94.92014 | 94.76371 | 94.60728 | 94.48378 | 94.55788 |
| comfort | soft 2/12 | 100.00000 | 100.00000 | 99.99177 | 100.00000 | 99.98353 | 100.00000 | 99.98353 | 100.00000 |
| **PDMS** | | **85.47303** | **85.49854** | **85.55184** | **85.28577** | **84.81018** | **85.04436** | **85.19759** | **85.35076** |
| relative to base | | — | +0.030 % | +0.092 % | -0.219 % | **-0.776 %** | -0.502 % | -0.322 % | -0.143 % |
| dPDMS (pd) | | 0.0000 | +0.0255 | +0.0788 | -0.1873 | **-0.6629** | -0.4287 | -0.2754 | -0.1223 |

**The component means do not multiply back to PDMS, so do not reconstruct the last three
rows by hand.** Feeding the column means into `NC * DAC * (5*EP + 5*TTC + 2*comfort) / 12`
gives 82.33 for the base arm against the measured 85.47. The formula holds per scene, and the
components correlate strongly (a scene that loses NC usually loses DAC too), so the mean of
the per-scene products sits 3.1 pd above the product of the means. The same nonlinearity is
why the first-order leverage split below sums to +0.095 pd against a real +0.079, and why the
Shapley column, not the leverage column, is the one to quote when the gap is a few hundredths
of a pd.

Four corrections against the circulated version, none of which changes a digit of its seven
present columns:

1. **`196/bf16` was missing.** It is the only arm that isolates pretrain quantisation behind
   a bf16 SFT, and it is the lowest score in the family (-0.66 pd). Without it the table
   halves the pretrain cost.
2. **comfort typo**: last column read `100000`, measured 100.00000.
3. **DDC is not "hard".** The score is `NC * DAC * (5*EP + 5*TTC + 2*comfort) / 12` with
   `driving_direction_weight = 0.0` in `PDMScorerConfig`, so DDC is reported but enters no
   score. Keep the row, draw nothing from it. Formula checked per scene: it reproduces the
   `score` column on 12,146 of 12,147 rows to 1e-9, the one miss being the average row.
4. The three right-hand columns are a **diagonal**, not a grid: each pairs with the same SFT
   granularity, so no off-diagonal cell (e.g. 196 pretrain + 132 SFT) exists.

Paired against `bf16/bf16` over the same scenes, on the per-scene `score` column:

| arm | dPDMS (pd) | t | 95 % CI (pd) |
|---|---|---|---|
| bf16/196 | +0.0255 | +0.13 | -0.373 … +0.424 |
| bf16/168 | **+0.0788** | **+0.40** | **-0.309 … +0.467** |
| bf16/132 | -0.1873 | -0.89 | -0.598 … +0.224 |
| 196/bf16 | **-0.6629** | **-2.73** | **-1.138 … -0.187** |
| 196/196 | -0.4287 | -1.82 | -0.891 … +0.033 |
| 168/168 | -0.2754 | -1.18 | -0.733 … +0.183 |
| 132/132 | -0.1223 | -0.52 | -0.581 … +0.337 |

Only `196/bf16` clears |t| = 2. Everything on the bf16-pretrain row sits at |t| < 0.9 with a
CI several times its own point estimate.

**Why PDMS can rise while three of five components fall.** 1 percentage point of each
component is worth, in pd (partial derivative at base values):

| NC | DAC | EP | TTC | comfort |
|---|---|---|---|---|
| 85.75 | **88.96** | 38.44 | 38.44 | 15.37 |

So for `bf16/168` the DAC gain of +0.288 pp is worth +0.256 pd while the TTC loss of
-0.247 pp costs only -0.095 pd and NC's -0.091 pp costs -0.078 pd: a mid-sized DAC gain
outweighs equal-sized EP / TTC losses by 2.3x. A score increase here is a property of the
weighting, not evidence that the arm drives better.

Exact Shapley split of each gap across the five scored components (sums to dPDMS by
construction, pd):

| arm | dPDMS | NC | DAC | EP | TTC | comfort |
|---|---|---|---|---|---|---|
| bf16/196 | +0.026 | -0.025 | +0.105 | -0.007 | -0.048 | 0.000 |
| bf16/168 | +0.079 | -0.044 | **+0.204** | -0.015 | -0.065 | -0.001 |
| bf16/132 | -0.187 | -0.075 | -0.006 | -0.061 | -0.045 | 0.000 |
| 196/bf16 | -0.663 | -0.129 (20 %) | **-0.334 (50 %)** | -0.124 (19 %) | -0.073 (11 %) | -0.003 |
| 196/196 | -0.429 | -0.097 (23 %) | -0.095 (22 %) | -0.089 (21 %) | -0.148 (35 %) | 0.000 |
| 168/168 | -0.275 | -0.069 (25 %) | +0.031 (helps) | -0.052 (19 %) | **-0.184 (67 %)** | -0.002 |
| 132/132 | -0.122 | -0.053 (43 %) | **+0.142 (helps)** | -0.026 (22 %) | **-0.185 (152 %)** | 0.000 |

Readings that follow:

- **`bf16/168` is a tie, not a win.** +0.079 pd with t = +0.40 and a CI six times the point
  estimate; scene-level it is 4,052 higher, 4,206 lower, 3,888 identical, i.e. net -154
  scenes with the mean positive only because the wins are individually larger. Quoting
  0.85552 as beating 0.85473 is the same error as quoting 0.85499.
- **The DAC and TTC moves are not one tradeoff.** corr(dDAC, dTTC) = +0.055 over the scenes,
  with 511 scenes moving on DAC only, 326 on TTC only, 30 on both. Naming a mechanism
  ("takes more margin, accepts shorter TTC") would be invention; what is measured is two
  disjoint scene sets moving independently.
- **The pretrain cost is drivable-compliance-led, not collision-led** in `196/bf16` (DAC half
  the gap), and it is the one arm with a paired scene-level collision increase: 95 scenes
  collide only with the arm vs 63 only with the base (McNemar p = 0.013), and 438 vs 378 on
  drivable-area (p = 0.039, borderline across six tests).
- **Narrowing the quantisation changes the shape, not just the size.** 196 -> 168 -> 132
  moves DAC -0.095 / +0.031 / +0.142 (above base by 132) while TTC stays -0.148 / -0.184 /
  -0.185. The residue of a narrow quantised pretrain is shorter accepted TTC with drivable
  behaviour restored.
- **Flat trajectory error and moving PDMS are compatible.** ADE 0.809-0.828 / FDE
  1.762-1.803 across all eight arms, from own post-processing of `action` vs
  `action_gt_denorm`, with the error predominantly longitudinal (lateral 0.214-0.219 m
  against longitudinal 0.729-0.750 m). PDMS does not score that planned path:
  `pdm_score.py` builds a proposal from it and runs it through `PDMSimulator` / LQR, so the
  scored path is a tracking simulation sampled at 10 Hz against agent boxes and the
  drivable map. See the erratum below: these are the corrected numbers, and the ones
  quoted before it were computed on a misaligned window.

Still missing to settle the diagonal: **PT-168 + bf16 SFT** and **PT-132 + bf16 SFT**. Both
stages move together in every right-hand column, so the improvement 196 -> 168 -> 132 cannot
currently be assigned to pretrain scope rather than SFT scope.

### Seven requested metrics, and an erratum on the earlier ADE / FDE

**The erratum first.** Every ADE / FDE / head / LDist figure quoted in this file before this
subsection was computed on the wrong thing, in two independent ways. The dumps are per-step
SE2 increments, not poses: `tools/pickle_gen/pickle_generation_navsim_pre_1s.py` builds
`relative_action_list` as `rel_all[j, j+1]`, commented "only relative", and its `pre_1s`
variant shifts that list by 2 frames, which fixes the frame spacing at 0.5 s. So

1. increments expressed in a rotating frame have to be composed
   (`pose[k+1] = pose[k] + R(theta[k]) . (dx, dy)`) before an error means anything;
   differencing them raw measures a displacement difference, not a position error;
2. the GT window is 12 increments spanning `[i-3, i+8]`, so its first three rows are *past*
   intervals and the 8-step predicted horizon aligns with `gt[3:11]`, not `gt[0:8]`.

The alignment is measured, not assumed: a shift search over 200 scenes gives a mean |d dx| of
0.450 m at shift 0 against 0.230 m at shift +3. Both defects are fixed in
`tools/zyc/traj_metrics.py` (`87f4235`), which now carries a `--selftest` covering
composition, alignment and a turning case.

Corrected, all eight arms, 12,146 scenes each. ADE / FDE / LDist in metres over the 4 s
horizon, head in degrees:

| arm | ADE | FDE | head | LDist | lateral |
|---|---|---|---|---|---|
| bf16/bf16 | 0.813 | 1.767 | 1.585 | 0.734 | 0.217 |
| bf16/196 | 0.809 | 1.762 | 1.587 | 0.730 | 0.216 |
| bf16/168 | 0.812 | 1.764 | 1.580 | 0.734 | 0.214 |
| bf16/132 | 0.813 | 1.766 | 1.582 | 0.734 | 0.216 |
| 196/bf16 | 0.828 | 1.803 | 1.590 | 0.750 | 0.217 |
| 196/196 | 0.821 | 1.786 | 1.587 | 0.741 | 0.219 |
| 168/168 | 0.813 | 1.762 | 1.578 | 0.736 | 0.214 |
| 132/132 | 0.809 | 1.763 | 1.588 | 0.729 | 0.217 |

The ranking and the spread are unchanged from the invalid version, so no conclusion in this
section moves; the magnitudes roughly double and the lateral error is 0.217 m, not 0.031 m.
One reading does change shape: `196/bf16`, the worst PDMS arm, is also the worst on ADE,
FDE, head and LDist, which the broken version flattened into 0.472-0.476.

The seven metrics for the non-DTS (CTS) arms that were asked for (`tools/zyc/metrics7.py`,
run 2026-11-17 on the 11-13 `aligned` family, where the quantisation is CTS and nothing in
the pretrain path is quantised; the two-stage CTS cells of 11-17/18 are a separate section
below and are not in this table):

| metric | bf16 | cts-168 | cts-196 | cts-168 vs base | cts-196 vs base |
|---|---|---|---|---|---|
| ADE (m) | 1.0495 | 1.0400 | 1.0491 | -0.0095, t -1.40 | -0.0004, t -0.06 |
| FDE (m) | 2.0930 | 2.0932 | 2.1025 | +0.0003, t +0.02 | +0.0095, t +0.69 |
| Head Error (deg) | 2.0312 | 2.0439 | 2.0611 | +0.0128, t +0.67 | +0.0299, t +1.57 |
| LDist (m) | 0.9455 | 0.9357 | 0.9438 | -0.0098, t -1.44 | -0.0017, t -0.25 |
| Agent Coll | 2.272 % (276) | 2.528 % (307) | 2.330 % (283) | 169 vs 138, p 0.087 | 142 vs 135, p 0.719 |
| HB Coll | 0.008 % (1) | 0.000 % (0) | 0.000 % (0) | 0 vs 1, p 1.000 | 0 vs 1, p 1.000 |
| Lane Cross | 9.723 % (1,181) | 9.814 % (1,192) | 9.518 % (1,156) | 619 vs 608, p 0.775 | 599 vs 624, p 0.493 |

Sources: `navsim_workspace/exp/eval_aligned_bf16_full` (PDMS 81.20328),
`eval_aligned_hif8_168_full` (80.74802), `eval_aligned_hif8_196_full` (81.02600), each with
its own `eval_<tag>_full/json_output`, 12,146 scenes per arm. Run dirs `runs/aligned_bf16`,
`runs/aligned_hif8_168`, `runs/aligned_hif8_196`; their launch lines read `hif8=off`,
`hif8=cts ignore=lm_head,o_proj`, `hif8=cts ignore=lm_head`, i.e. no DTS anywhere.

**This trio is not the 11-16 2x2/diagonal and must not be compared with it.** The `aligned`
family is a different SFT recipe (lr 1e-5, 200-step warmup, no pretrain stage at all), which
is why every absolute number here is ~0.2 m worse than the chain arms above; only the paired
columns are meaningful.

Paired over the same scenes: t for the continuous rows, exact McNemar for the binary ones.
The ordering does match PDMS (168 lowest of the three, 196 in between), but the resolution is
thin: 168 is 0.010 m shorter in ADE and LDist at |t| ~ 1.4, takes 31 more agent collisions
(169 vs 138 discordant, p 0.087) and 11 more DAC zeroes; 196 moves head error the wrong way
(+0.030 deg, t +1.57) while recovering both DAC (-0.21 pp, p 0.493) and collisions
(p 0.719). Nothing crosses |t| = 2 and no binary row reaches p < 0.08. Three definitional
notes are needed to read the binary rows:

- **Agent Coll is `no_at_fault_collisions == 0.0`, and the column is ternary, not binary.**
  `pdm_scorer.py:340` assigns `0.0` when the struck object is in `AGENT_TYPES` and `0.5` when
  it is not, taking the minimum over the collisions of a proposal. `AGENT_TYPES` is
  `{BICYCLE, EGO, PEDESTRIAN, VEHICLE}`, so `0.0` is exactly "vehicle, pedestrian or
  cyclist" and the `0.5` rows -- 73 on the base arm, 80 on cts-168, 83 on cts-196 -- are
  static or unknown objects. Counting `NC < 1` instead would give 349 / 387 / 366 scenes, a
  different metric; the mean-based rate, `100 - NC`, is 2.573 % / 2.857 % / 2.672 % and mixes
  the two.
- **HB Coll is close to degenerate on these arms too.** It needs a collision *and* a predicted
  deceleration of at least 3 m/s^2, and predicted deceleration has almost no mass up there
  (p99 = 1.99 on all three arms; max 4.40 base / 4.59 cts-168 / 4.97 cts-196). The single base
  event comes from a 4.40 m/s^2 collision scene; among the 307 and 283 collision scenes of the
  quantised arms the largest predicted deceleration is only 2.18 and 2.17, so they cannot
  produce one at any threshold above that. Lower thresholds: 1.5 m/s^2 gives 11 / 5 / 16
  (p 0.146 / 0.332) and 1.0 m/s^2 gives 34 / 33 / 38 (p 1.000 / 0.665). The ground truth in the
  same dumps reaches 9.32 m/s^2 with 45 scenes at or above 3.0 over all 12 GT rows (29 over the
  8 predicted rows), so the data contains emergency braking that the model never plans. Why the
  predicted range stops near 3-5 is **not established**; the action tokenizer's quantile range
  is the candidate and it is untested.
- **Lane Cross is the drivable-map proxy**, `100 * (1 - mean DAC)`, i.e. 1,181 / 1,192 / 1,156
  scenes. It is not a painted-lane-line test and a normal lane change does not trip it.

### How these evals were run

Full navtest via `bash tools/zyc/eval_ckpt.sh <runs/<tag>> <tag> full 8` (8 cards,
~22 min per arm); the two re-scores used a 4-card eval-only variant, two arms in
parallel on a54's 8 cards, ~31 min each. Sub-metrics and paired t from
`python3 submetrics.py <base> <arm>...` run under
`/mnt/sfs_turbo/zyc/miniconda3/envs/navsim/bin/python3`, which reads the per-scene CSVs
under `navsim_workspace/exp/eval_<tag>_full/*/*.csv`. The seven metrics come from
`python3 metrics7.py <exp dir> <json_output dir>` per arm, base first
(`eval_aligned_bf16_full`, `eval_aligned_hif8_168_full`, `eval_aligned_hif8_196_full` for the
CTS table; the same command with the chain dirs reproduces the static-scale trio), which is what the
paired columns above are. The three `aligned_*` directories hold 24,292 json each
(12,146 x 2: dump + `_agent_human_traj_diff`, no PNG) and the eight chain directories
36,438 (12,146 x 3), so every number above is the full split. `metrics7.py` needed one fix
on 2026-11-17: its exact McNemar converted `2.0 ** n` to float and raised `OverflowError`
whenever the discordant pairs exceeded 1,024 (Lane Cross on these arms has ~1,200), so the
denominator is now the integer `1 << n`.

### Box state while this was recorded (11-16 10:02 CST)

- a54: the two 4-card eval-only jobs had just finished; no ZYC chain or queue alive.
- a53: no ZYC process, and `npu-smi` reports 8 `Ascend950DT` chips with 0 % AICore and
  0 MB HBM. On 11-15 the same host reported 8 `python3` processes at ~62 GB per card,
  so either the box or its driver view changed; not investigated.
- a52 and a51: another tenant's `VLLMWorker_DP` on all 8 cards each (91 GB / 83 GB).
- a3 / a31 / a38: other tenants' serving containers, ~63 GB HBM resident per chip with
  no process rows visible from the host. Do not treat these as idle.
- a21 / a22: unreachable (`Permission denied (publickey)`).

### Open (this section)

1. Second seed on cells 1 and 3 before the pretrain-quantisation cost is quoted: at
   0.46-0.66 points it is ~1 noise floor, and the entire claim rests on that one pair.
2. Find the cause of the 09:04 / 09:06 SIGTERM. Two hosts 90 s apart with no log entry
   is either a deliberate stop or an external sweeper; until it is identified, any
   relaunch can be killed the same way.
3. Relaunch the 132 / 168 SFT stages from their surviving stage-1 checkpoints if that
   pretrain-quantisation placement still matters — nothing is queued for them.
4. The pretrain loss being blind to the quantisation cost means a cheap acceptance
   test for a quantised pretrain needs to be something other than its own loss curve;
   a short SFT from the checkpoint is the obvious candidate and is untested.

## 2026-11-17/18 — CTS in rows 2 and 3 of the 2x2, all three ignore sets (a51-a54)

> **2026-11-24 correction — the comparison columns here are static-scale, not DTS.**
> All pre-11-18 `DTS` runs used the broken optimizer-hook clock. The "DTS counterpart" and
> "DTS equivalent" columns below therefore mean a fixed cold-start scale. For true interval-10
> comparisons use the 11-19 `r2` columns; those are not paired by node with the CTS arms.

Why this exists: the only two-stage CTS cells on record were in the **2e-4 family**
(`sftpt_cts168`, `sftpt_cts196`, `chain_sft_cts196`), while the 2x2, the diagonal and the
trajectory tables all live in the **5e-5 family** (`pt_ptlr5e5` pretrain, SFT lr 1e-5). So
the sentence "CTS exists only as single-stage SFT" was false, but "there is no CTS cell in
the family the 2x2 quotes" was true. This run closes that gap with six cells.

Read "row 2" and "row 3" as the two axes of the 11-16 2x2, not as numbered rows of any
table: row 2 = **bf16 pretrain -> quantised SFT**, row 3 = **quantised pretrain -> quantised
SFT**. Each row is run at all three ignore sets, so the result is a 2x3 block rather than
the single 196 diagonal the 2x2 has.

Everything outside quantisation is byte-identical to the 11-16 arms: same pretrain
(`pt_ptlr5e5`, lr 5e-5, 8000 steps, gbs 96 = mb 12 x 8), same SFT (lr 1e-5, bs 6 x 8, 4000
steps, `zero2.json`, seed 42, GC off), same navtest full split (12,146 scenes / 36,438
json), same launchers (`sft_from_pt.sh`, `chain_ptlr.sh`) and the same container (`zyc-w0`,
the env every comparable DTS-tag arm ran in). The only edits are `HIF8_*=cts` and the ignore
set, made through thin wrappers (`r2_<N>.sh`, `r3_<N>.sh`) that export environment variables
and exec the unmodified launcher. One further difference, non-behavioural: row 3 sets
`SAVE_STEPS_PT=2000` instead of the launcher default 1000, which changes how often a
pretrain checkpoint is written and nothing about the training trajectory.

### Setup

Ignore set -> quantised Linear out of 497 (the arithmetic: 196 - 28 `o_proj` = 168;
168 - 36 for the six listed layers x 6 Linears = 132):

| name | ignore list | quantised | left in bf16 |
|---|---|---|---|
| 132 | `lm_head,o_proj,layers.0.,layers.1.,layers.2.,layers.25.,layers.26.,layers.27.` | 132 | 365 |
| 168 | `lm_head,o_proj` | 168 | 329 |
| 196 | `lm_head` | 196 | 301 |

| node | row | arm | run dirs | log |
|---|---|---|---|---|
| a53 | 2 | CTS-168 -> CTS-132 -> CTS-196, serial | `runs/sft_bfpt5e5_cts{168,132,196}sft` | `sftpt_bfpt5e5_cts{168,132,196}sft.log` |
| a54 | 3 | CTS-168 | `runs/pt_cts168_lr5e5`, `runs/sft_cts168_lr5e5` | `chain_cts168_lr5e5.log` |
| a51 | 3 | CTS-132 | `runs/pt_cts132_lr5e5`, `runs/sft_cts132_lr5e5` | `chain_cts132_lr5e5.log` |
| a52 | 3 | CTS-196 | `runs/pt_cts196_lr5e5`, `runs/sft_cts196_lr5e5` | `chain_cts196_lr5e5.log` |

Row 3 needs one node per arm because the pretrain dominates (2.5 s/step x 8000); row 2
reuses the existing bf16 pretrain, so three arms fit on one node. Launched 2026-11-17
23:51 CST, last score 2026-11-18 07:41 CST.

Measured stage costs, for sizing future runs: pretrain 20,643 / 20,700 / 20,880 s
(132 / 168 / 196) against 20,708 s for `chain_dts196_lr5e5`, so CTS adds nothing
measurable to pretrain; SFT stage 93-98 min at 1.43 s/step; full eval 22-25 min on 8 cards.

### Results

Row 2 — bf16 pretrain `pt_ptlr5e5` -> CTS SFT (isolates SFT-side quantisation):

| ignore set | CTS | static-scale counterpart | dPDMS vs static | t | vs bf16/bf16 (0.85473) |
|---|---|---|---|---|---|
| 132 | 0.85402 | 0.85286 | **+0.12 pd** | +0.55 | -0.07 pd (-0.084 %) |
| 168 | 0.85435 | 0.85552 | -0.12 pd | -0.57 | -0.04 pd (-0.045 %) |
| 196 | 0.85289 | 0.85499 | -0.21 pd | -1.02 | -0.18 pd (-0.215 %) |

Row 3 — CTS pretrain (8000 steps, lr 5e-5) -> CTS SFT:

| ignore set | CTS | static-scale counterpart | dPDMS vs static | t | vs bf16/bf16 (0.85473) |
|---|---|---|---|---|---|
| 132 | **0.76743** | 0.85351 | **-8.61 pd** | **-26.76** | **-8.73 pd (-10.21 %)** |
| 168 | 0.82626 | 0.85198 | -2.57 pd | -9.54 | -2.85 pd (-3.33 %) |
| 196 | 0.80314 | 0.85044 | -4.73 pd | -16.15 | -5.16 pd (-6.04 %) |

Because row 2 and row 3 now share the *same* SFT quantisation, a cleaner pretrain-only
contrast is available than in the 11-16 2x2 (where the SFT side also changed):

| ignore set | CTS pretrain vs bf16 pretrain, CTS SFT | static-scale equivalent |
|---|---|---|
| 132 | **-8.66 pd** (0.85402 -> 0.76743) | +0.07 pd (0.85286 -> 0.85351) |
| 168 | -2.81 pd (0.85435 -> 0.82626) | -0.35 pd (0.85552 -> 0.85198) |
| 196 | -4.98 pd (0.85289 -> 0.80314) | -0.45 pd (0.85499 -> 0.85044) |

So quantising the pretrain costs **0.0-0.5 pd with the historical static-scale recipe and
2.8-8.7 pd with CTS** in this family.

> **Superseded 2026-11-24.** The historical `DTS` half used a broken clock and was actually
> static-scale quantisation. With true interval-10 DTS, the pretrain costs measured by the
> same-node r2 runs are -2.66 / -0.45 / -4.11 pd at 132 / 168 / 196, i.e. only 168 stays
> inside the noise floor. CTS is still worse at every ignore set (2.8-8.7 pd), but the margin
> is no longer an order of magnitude. Read the 2026-11-19 section before quoting either column.

### Components, paired against `ptlr5e5` over the same 12,146 scenes

`submetrics.py ptlr5e5 <arm>`; means x1, `t` is the paired t of the per-scene column.

| arm | NC | DAC | DDC | EP | TTC | comfort | PDMS | t vs base |
|---|---|---|---|---|---|---|---|---|
| bf16/bf16 (base) | 0.98493 | 0.93644 | 0.97855 | 0.79151 | 0.95077 | 1.00000 | 0.85473 | — |
| bf16/static-132 | 0.98341 | 0.93611 | 0.97958 | 0.78935 | 0.94920 | 1.00000 | 0.85286 | -0.89 |
| bf16/static-168 | 0.98403 | 0.93932 | 0.97851 | 0.79185 | 0.94830 | 0.99992 | 0.85552 | +0.40 |
| bf16/static-196 | 0.98469 | 0.93776 | 0.97884 | 0.79168 | 0.94937 | 1.00000 | 0.85499 | +0.13 |
| bf16/CTS-132 | 0.98353 | 0.93767 | 0.97876 | 0.79071 | 0.94879 | 1.00000 | 0.85402 | -0.35 |
| bf16/CTS-168 | 0.98419 | 0.93735 | 0.97966 | 0.79119 | 0.94879 | 1.00000 | 0.85435 | -0.18 |
| bf16/CTS-196 | 0.98390 | 0.93628 | 0.97913 | 0.78993 | 0.94871 | 0.99992 | 0.85289 | -0.89 |
| static-132/static-132 | 0.98399 | 0.93776 | 0.97991 | 0.79080 | 0.94558 | 1.00000 | 0.85351 | -0.52 |
| static-168/static-168 | 0.98357 | 0.93644 | 0.97925 | 0.78993 | 0.94484 | 0.99984 | 0.85198 | -1.18 |
| static-196/static-196 | 0.98337 | 0.93430 | 0.97921 | 0.78776 | 0.94607 | 1.00000 | 0.85044 | -1.82 |
| static-196/bf16 SFT | 0.98242 | 0.93150 | 0.97859 | 0.78517 | 0.94764 | 0.99984 | 0.84810 | -2.73 |
| CTS-132/CTS-132 | 0.95620 | 0.87650 | 0.95818 | 0.71027 | 0.90145 | 0.99992 | **0.76743** | -26.74 |
| CTS-168/CTS-168 | 0.97736 | 0.91742 | 0.97394 | 0.76529 | 0.93389 | 1.00000 | 0.82626 | -10.60 |
| CTS-196/CTS-196 | 0.96945 | 0.90260 | 0.96925 | 0.74582 | 0.91808 | 1.00000 | 0.80314 | -17.75 |

Row 2's components are flat: every column is within 0.21 pp of base and the largest |t| is
1.58 (NC on CTS-132, DDC on CTS-168). Row 3 moves **every** component in the wrong direction
at |t| >= 4.4, which rules out a comfort, direction or single-scenario artefact — these are
uniformly worse drivers. The three static row-3 arms and `static-196/bf16 SFT` are the comparison
columns here: they lose at most 0.66 pd (t >= -2.73), an order of magnitude short of the CTS
row-3 losses.

### Trajectory and event metrics (independent of the simulator)

`metrics7.py` reads `action` and `action_gt_denorm` from each arm's `json_output`, composes
8 increments of 0.5 s into poses aligned to gt rows 3..10, and reports twelve metrics:
**ADE** (mean per-step displacement, m), **FDE** (final displacement), **head** / **headF**
(mean and final absolute heading error, deg), **LDist** / **LDistF** (mean and final
absolute longitudinal error, m), **lat** / **latF** (mean and final absolute lateral error,
m), **latBias** (mean signed lateral error, m, `+` = prediction left of GT), plus
**AgentColl** / **LaneCross** (100 x the fraction of scenes with
`no_at_fault_collisions == 0.0` / `drivable_area_compliance < 0.5`, i.e. NAVSIM's own
agent-collision and drivable-area tests read off the score csv) and **HBColl** (collision
with a predicted decel >= 3 m/s^2).

This matters because PDMS scores an LQR rollout of the plan, not the plan itself, so a second
measurement on the raw prediction is genuinely independent. It reproduces the same ordering.

Mean over the eight 0.5 s steps (ADE / head / LDist / lat / latBias):

| arm | ADE m | head deg | LDist m | lat m | latBias m |
|---|---|---|---|---|---|
| bf16/bf16 (base) | 0.8134 | 1.5852 | 0.7339 | 0.2174 | +0.0003 |
| bf16/static-132 | 0.8132 | 1.5816 | 0.7344 | 0.2164 | -0.0004 |
| bf16/static-168 | 0.8118 | 1.5803 | 0.7338 | 0.2141 | -0.0007 |
| bf16/static-196 | 0.8090 | 1.5870 | 0.7297 | 0.2164 | -0.0032 |
| bf16/CTS-132 | 0.8084 | 1.5758 | 0.7290 | 0.2146 | +0.0000 |
| bf16/CTS-168 | 0.8117 | 1.5822 | 0.7322 | 0.2167 | -0.0011 |
| bf16/CTS-196 | 0.8139 | 1.5888 | 0.7354 | 0.2157 | -0.0036 |
| static-132/static-132 | 0.8095 | 1.5878 | 0.7295 | 0.2170 | -0.0048 |
| static-168/static-168 | 0.8134 | 1.5778 | 0.7363 | 0.2143 | -0.0065 |
| static-196/static-196 | 0.8212 | 1.5871 | 0.7409 | 0.2186 | -0.0033 |
| static-196/bf16 SFT | 0.8284 | 1.5900 | 0.7503 | 0.2174 | -0.0029 |
| CTS-132/CTS-132 | **1.0791** | **2.2895** | **0.9680** | **0.2792** | +0.0001 |
| CTS-168/CTS-168 | 0.9198 | 1.8358 | 0.8293 | 0.2392 | -0.0056 |
| CTS-196/CTS-196 | 0.9705 | 1.9415 | 0.8770 | 0.2497 | +0.0060 |

Final step only (FDE / headF / LDistF / latF), and the events:

| arm | FDE m | headF deg | LDistF m | latF m | AgentColl | HBColl | LaneCross |
|---|---|---|---|---|---|---|---|
| bf16/bf16 (base) | 1.7672 | 2.7395 | 1.5481 | 0.5439 | 1.375 % | 0.000 % | 6.356 % |
| bf16/static-132 | 1.7661 | 2.7367 | 1.5480 | 0.5422 | 1.515 % | 0.000 % | 6.389 % |
| bf16/static-168 | 1.7642 | 2.7501 | 1.5488 | 0.5355 | 1.490 % | 0.000 % | 6.068 % |
| bf16/static-196 | 1.7617 | 2.7568 | 1.5443 | 0.5413 | 1.416 % | 0.000 % | 6.224 % |
| bf16/CTS-132 | 1.7553 | 2.7329 | 1.5381 | 0.5359 | 1.515 % | 0.000 % | 6.233 % |
| bf16/CTS-168 | 1.7644 | 2.7517 | 1.5458 | 0.5430 | 1.466 % | 0.000 % | 6.265 % |
| bf16/CTS-196 | 1.7672 | 2.7574 | 1.5507 | 0.5411 | 1.482 % | 0.000 % | 6.372 % |
| static-132/static-132 | 1.7630 | 2.7528 | 1.5440 | 0.5417 | 1.507 % | 0.000 % | 6.224 % |
| static-168/static-168 | 1.7625 | 2.7366 | 1.5505 | 0.5353 | 1.490 % | 0.000 % | 6.356 % |
| static-196/static-196 | 1.7858 | 2.7605 | 1.5651 | 0.5476 | 1.540 % | 0.000 % | 6.570 % |
| static-196/bf16 SFT | 1.8034 | 2.7594 | 1.5882 | 0.5450 | 1.638 % | 0.000 % | 6.850 % |
| CTS-132/CTS-132 | **2.4433** | **4.3133** | **2.1282** | **0.7241** | **4.059 %** | 0.000 % | **12.350 %** |
| CTS-168/CTS-168 | 2.0174 | 3.2393 | 1.7699 | 0.5999 | 2.067 % | 0.000 % | 8.258 % |
| CTS-196/CTS-196 | 2.1445 | 3.5205 | 1.8844 | 0.6348 | 2.808 % | 0.008 % | 9.740 % |

Paired against base over the same 12,146 scenes, delta (t), from
`metrics7.py <base> <arm> ...` in one invocation:

| arm | dADE | dhead | dLDist | dlat | dlatBias | AgentColl | LaneCross |
|---|---|---|---|---|---|---|---|
| bf16/static-132 | -0.0003 (-0.07) | -0.0036 (-0.34) | +0.0005 (+0.13) | -0.0010 (-0.62) | -0.0007 (-0.36) | p 0.129 | p 0.904 |
| bf16/static-168 | -0.0016 (-0.44) | -0.0049 (-0.44) | -0.0001 (-0.04) | -0.0033 (-2.11) | -0.0010 (-0.52) | p 0.215 | p 0.144 |
| bf16/static-196 | -0.0044 (-1.23) | +0.0018 (+0.16) | -0.0042 (-1.16) | -0.0010 (-0.62) | -0.0035 (-1.78) | p 0.679 | p 0.538 |
| bf16/CTS-132 | -0.0051 (-1.40) | -0.0095 (-0.82) | -0.0049 (-1.37) | -0.0028 (-1.73) | -0.0003 (-0.14) | p 0.125 | p 0.568 |
| bf16/CTS-168 | -0.0017 (-0.48) | -0.0030 (-0.28) | -0.0017 (-0.47) | -0.0007 (-0.46) | -0.0015 (-0.78) | p 0.315 | p 0.693 |
| bf16/CTS-196 | +0.0005 (+0.14) | +0.0036 (+0.31) | +0.0015 (+0.41) | -0.0017 (-1.08) | -0.0039 (-2.03) | p 0.228 | p 0.968 |
| static-132/static-132 | -0.0040 (-0.80) | +0.0025 (+0.15) | -0.0044 (-0.91) | -0.0004 (-0.20) | -0.0052 (-1.99) | p 0.236 | p 0.584 |
| static-168/static-168 | -0.0001 (-0.01) | -0.0074 (-0.44) | +0.0023 (+0.48) | -0.0030 (-1.50) | -0.0068 (-2.60) | p 0.292 | p 1.000 |
| static-196/static-196 | +0.0077 (+1.61) | +0.0018 (+0.12) | +0.0069 (+1.46) | +0.0013 (+0.64) | -0.0036 (-1.46) | p 0.128 | p 0.363 |
| CTS-132/CTS-132 | +0.2657 (+33.39) | +0.7042 (+28.06) | +0.2340 (+29.27) | +0.0618 (+22.12) | -0.0002 (-0.07) | p 0.0000 | p 0.0000 |
| CTS-168/CTS-168 | +0.1064 (+17.07) | +0.2506 (+12.99) | +0.0954 (+15.32) | +0.0219 (+9.37) | -0.0059 (-1.92) | p 0.0000 | p 0.0000 |
| CTS-196/CTS-196 | +0.1571 (+23.86) | +0.3562 (+18.03) | +0.1431 (+21.67) | +0.0323 (+13.29) | +0.0057 (+1.75) | p 0.0000 | p 0.0000 |
| static-196/bf16 SFT | +0.0150 (+3.09) | +0.0047 (+0.31) | +0.0164 (+3.40) | +0.0001 (+0.04) | -0.0032 (-1.29) | p 0.013 | p 0.039 |

The three CTS pretrains are outside anything the other eleven arms reach on every axis:
ADE t = +33.39 / +17.07 / +23.86, all four LDist / lat columns at |t| >= 8.5, and both
events at exact-McNemar p = 0.0000. **The row-3 damage is not one-dimensional**: lateral
error rises by 0.022 / 0.031 / 0.062 m (t +9.4 to +22.1) alongside the longitudinal rise, and
`latBias` stays at or below 6 mm on all three (|t| <= 1.9 against base), so the added error is
scatter around GT rather than a directional offset.

`static-196/bf16 SFT` is the other arm that leaves the noise floor, and the split explains it:
ADE +0.0150 m at t 3.09 with LDist +0.0164 (t 3.40) and lat +0.0001 (t 0.04) — the bf16-SFT
cost of the static-196 pretrain is longitudinal only. Every other arm stays at |t| <= 1.67 on
ADE / FDE / head / headF / LDist / LDistF, and the only readings above |t| = 2 anywhere else
are lateral: bf16/static-168 lat -0.0033 (t -2.11), bf16/CTS-196 latBias -0.0039 (t -2.03) and
static-168/static-168 latBias -0.0068 (t -2.60). Those are 3 % of the 0.21 m lateral error and
should not be read as a driving difference.

Paired CTS-against-static-scale within the same stage pair, over the same scenes:

| pair | dADE | t | dFDE | t | AgentColl p | LaneCross p |
|---|---|---|---|---|---|---|
| row 2, 132 | -0.0048 | -1.32 | -0.0108 | -1.34 | 1.0000 | 0.4658 |
| row 2, 168 | -0.0001 | -0.03 | +0.0002 | +0.03 | 0.8358 | 0.3494 |
| row 2, 196 | +0.0049 | +1.37 | +0.0055 | +0.68 | 0.4926 | 0.4870 |
| row 3, 132 | +0.2697 | +34.09 | +0.6803 | +35.07 | 0.0000 | 0.0000 |
| row 3, 168 | +0.1064 | +16.94 | +0.2549 | +17.22 | 0.0000 | 0.0000 |
| row 3, 196 | +0.1494 | +22.89 | +0.3588 | +23.18 | 0.0000 | 0.0000 |

The same pairs on the remaining columns (delta, t):

| pair | dhead | dheadF | dLDist | dLDistF | dlat | dlatF | dlatBias |
|---|---|---|---|---|---|---|---|
| row 2, 132 | -0.0058 (-0.51) | -0.0037 (-0.15) | -0.0054 (-1.49) | -0.0099 (-1.26) | -0.0018 (-1.16) | -0.0063 (-1.46) | +0.0004 (+0.20) |
| row 2, 168 | +0.0019 (+0.18) | +0.0017 (+0.07) | -0.0016 (-0.43) | -0.0030 (-0.38) | +0.0026 (+1.71) | +0.0076 (+1.85) | -0.0005 (-0.25) |
| row 2, 196 | +0.0018 (+0.15) | +0.0005 (+0.02) | +0.0057 (+1.58) | +0.0064 (+0.82) | -0.0007 (-0.46) | -0.0002 (-0.06) | -0.0004 (-0.19) |
| row 3, 132 | +0.7017 (+27.94) | +1.5605 (+27.42) | +0.2385 (+30.10) | +0.5842 (+30.49) | +0.0622 (+22.03) | +0.1823 (+22.60) | +0.0049 (+1.32) |
| row 3, 168 | +0.2580 (+13.34) | +0.5028 (+11.78) | +0.0931 (+14.81) | +0.2194 (+15.13) | +0.0249 (+10.72) | +0.0645 (+9.76) | +0.0009 (+0.28) |
| row 3, 196 | +0.3544 (+18.10) | +0.7600 (+17.34) | +0.1361 (+20.85) | +0.3193 (+20.94) | +0.0311 (+12.88) | +0.0872 (+12.91) | +0.0093 (+2.96) |

### Seven-column additions: how they were checked

Three definitional defects were found and fixed on 2026-11-18 while extending the report from
seven columns to twelve; none of them changed a number that was already published.

1. **`latBias` sign was documented backwards.** `traj_metrics.py` said `+ = pred right of GT`.
   The dumps are in the ego frame of the current step, x forward and y left
   (`convert_absolute_to_relative_se2_array` scores `(p - origin) @ R(-heading).T`, which sends
   a point left of the ego to `(0, +1)`), so `+` is **left**. Checked on the dumps, not only in
   the algebra: GT scenes whose mean predicted-window `dtheta` exceeds 0.05 rad end at a mean
   final lateral offset of **+2.95 m** over 50 such scenes, i.e. a left turn is +y.
2. **`AgentColl` was documented as `100 x (1 - mean no_at_fault_collisions)`.** The code counts
   `NC == 0.0` only. `pdm_scorer.py:340` gives 0.0 for agent types, 0.5 for static/unknown
   objects and 1.0 for clear, so the mean-based rate would add the 0.5 rows (73 on the
   aligned base arm) and is a different metric. The docstring now says which one is computed.
3. **`load_csv` could parse a different file than the one it selected.** It kept the last
   file's rows but the last *scoring* file's path. With one score csv per eval dir nothing
   changed, but a dir holding a second csv would have mixed the two.
4. The `--selftest` in `traj_metrics.py` gains a lateral case (0.4 m of left offset per step
   gives `lat` 1.8 m mean / 3.2 m final and `latBias` +1.8 m), and an independent numpy
   rotation walk over 300 scenes reproduces `ADE` and `lat` to 7.8e-15.

Two caveats on this table. **`HBColl` carries no information on this data** — every arm reads
0.000 % except CTS-196 at a single scene, because a predicted decel of 3 m/s^2 appears in at
most one scene per arm; that is a property of the threshold, and the column should not be
quoted as a result. And `cts132_recheck` has PDMS only: its trajectory metrics were not
recomputed, so the ~0.2 pd eval-reproducibility seen on PDMS is assumed, not measured, to
apply here too — immaterial against a 0.27 m ADE gap.

### The 132 arm is reproducible, and it inverts the ordering

Two facts, both measured:

1. **It is not an eval artefact.** The original eval of `cts132_lr5e5` ran concurrently with
   the 168 and 196 evals, three nodes writing into one shared `navsim_workspace/exp/`, so it
   was re-scored alone on an idle a51 with nothing else on the box
   (`eval_cts132_recheck_full`, 36,438 json): **0.76538 vs 0.76743**, a gap of 0.002 that
   matches the run-to-run noise of one eval. The damage is in the checkpoint.
2. **It is not the quantisation count.** 132 quantises the *fewest* layers (365 left in
   bf16) and scores the *worst*; 168 quantises 36 more and scores 5.8 pd higher. The old
   ordering 196 < 168 < 132 in the DTS diagonal does not carry over to CTS pretraining,
   where the order is 132 << 196 < 168.

What is **not** established: the mechanism. The candidate — and this is my hypothesis, not a
measurement — is that keeping layers 0-2/25-27 in bf16 changes the activation range reaching
the quantised layers, and the *shape* of that range is what per-tensor scaling is sensitive
to. Note the direction of the two failure modes, since an earlier draft of this paragraph had
it backwards:

- CTS has no interval by construction: `npu_dynamic_quant` derives the scale from the current
  tensor's amax on every call (`models/quant/hif8_cts.py`), so the largest element lands at
  `dst_type_max` and **nothing clips**. The cost of a wide or outlier-heavy range is
  *resolution*: one scale per tensor means a large element coarsens everything below it.
- Intended DTS is the opposite: the scale would be refreshed from a sampled step and reused
  for up to `interval - 1` more. The historical runs did not execute that schedule; they
  stayed static at cold start.

So "CTS clips harder" is not available as an explanation — if anything the ordering is
reversed, and the CTS-132 collapse (the arm with the *most* layers left in bf16) would have to
come from precision loss rather than saturation. Nothing in this run tests either story; it
needs the per-layer amax distributions of the 132 and 168 pretrains compared side by side.

### What these numbers do and do not support

- **Supported:** in the 5e-5 family, CTS in the SFT stage alone is equivalent to bf16 and to
  the historical static-scale recipe: all three CTS arms sit within 0.18 pd of the bf16 base
  and within 0.21 pd of their static-scale counterparts, largest |t| = 1.02 across those six comparisons. This reproduces the 11-16
  2x2's SFT-axis conclusion in a second quantisation scheme, which is the strongest form of
  that claim so far.
- **Supported:** CTS in the pretrain stage is not equivalent to static scaling. The gap is
  2.6-8.6 pd at |t| up to 26.8, far outside noise, and holds at all three ignore sets.
  Comparison against true DTS is only available unpaired in the 11-19 r2 runs.
- **Not supported:** any claim that CTS is generally worse than true DTS. Rows 2 and 3 differ
  only in which stage is quantised; the older comparison uses static scaling, not true DTS.
- **Not supported:** attributing the row-3 ordering (168 > 196 > 132) to quantisation
  breadth, for the inversion reason above.
- One seed per cell. The row-2 differences are all within one noise floor and should not be
  ranked; the row-3 differences do not need a second seed to be directional, but a second
  seed would be needed before quoting the exact 8.61 pd.

### How this was run and how to reproduce

- Wrappers on `/mnt/sfs_turbo/zyc/drivevla-w0-zyc/`: `r2_{132,168,196}.sh`,
  `r3_{132,168,196}.sh`, `a53_queue.sh` (runs the three row-2 arms back to back). They only
  export `PT_DIR`/`TAG`/`HIF8_*`/`IG_*`/`SAVE_STEPS_PT` and exec `sft_from_pt.sh` or
  `chain_ptlr.sh`; both launchers are unmodified from the DTS runs.
- Container: `docker exec zyc-w0 ...`. The `drivevla-w0` image was tried first and cannot run
  these launchers at all — `venv-hif8` is built on `/usr/local/python3.12.15`, which that
  image does not ship, so `bin/torchrun` fails with exit 127 after 0 steps. `zyc-w0` has it.
- Scores: `submetrics.py <base> <arm>...` and `metrics7.py <exp dir> <json_output dir>...`
  under `/mnt/sfs_turbo/zyc/miniconda3/envs/navsim/bin/python3`, reading
  `navsim_workspace/exp/eval_<tag>_full/*/*.csv` and `navsim_workspace/eval_<tag>_full/json_output`.
  `metrics7.py` + `traj_metrics.py` were copied byte-identically (md5 checked) from the repo's
  `tools/zyc/` into `/mnt/sfs_turbo/zyc/drivevla-w0-zyc/m7tools/`, because no checkout on the
  box carries them. The 14-arm run is saved there as `m7_all12.txt` (6 s per arm, all 14 arms
  in one invocation with the base first, so every pair is printed against it); the earlier
  seven-column run is `m7_all.txt`. The twelve-column version reproduces the seven numbers of
  the earlier run exactly, which is the regression check for the extension.
- Eval tags: `bfpt5e5_cts{132,168,196}sft`, `cts{132,168,196}_lr5e5`, plus the recheck
  `cts132_recheck` (kept separate, not folded into any table).

### Open (this section)

1. **Compare per-layer amax between the CTS-132 and CTS-168 pretrains.** This is the direct
   test of the hypothesis above and needs no retraining: instrument `npu_dynamic_quant`'s
   returned scale (or log `amax` per quantised module) on a few hundred steps of each arm and
   ask whether 132's ranges are wider or more outlier-dominated where CTS then loses
   resolution. Minutes to hours, not a full arm.
   Deliberately **not** on this list: "re-run with a different `interval`". `interval` is a DTS
   parameter only (`convert_to_hif8_cts` does not accept one, and `hif8_dts.py` rejects
   `interval < 2` because 1 *is* CTS) — re-deriving the scale from the current tensor is the
   definition of CTS, not a setting to sweep.
2. Only if (1) shows a range problem: a CTS variant with a delayed or running-MAX scale, or a
   wider `dst_type_max` (both currently hard-coded in `hif8_cts.py` as 15 forward / 224 grads).
   That is a new recipe, and a full 132 arm (pretrain + SFT + eval, ~8 h) to score it.
3. **`pt_cts132 -> bf16 SFT`**, the analogue of `runs/sft_dtspt5e5_bfsft`, to separate "CTS
   pretrain damages the weights" from "CTS pretrain + CTS SFT interact". ~2 h if the
   checkpoint is reused; nothing is queued.
4. The quantisation self-check in `utils/train_qwen_vla.py:368` has an expected-count map of
   `{196, 168, 168, 140}` and therefore prints **nothing** for the 132 combination. The count
   still matched (132 = 168 - 6x6), but a silent skip in the one assertion that guards
   quantisation scope is a trap worth closing by adding the 132 entry.
5. Second seed on row 3 CTS-168 before the 2.57 pd figure is quoted as a fixed number.


## 2026-11-18/19 — gbs 8 (mb 1 × 8): the two CTS runs at MBS = 1

A sweep of the 215 `train.log` under `/mnt/sfs_turbo/{lmc,zyc}/*/runs/` (2026-11-30) found
five at micro-batch 1. Three belong to this family in ZYC's checkout
(`zyc/drivevla-w0-zyc`), and two of them are CTS. **Neither this file nor
`HANDOFF-hif8-2026-11-13.md` records any HiF8 arm below mb 12 (pretrain) or bs 6 (SFT)** —
every CTS arm written up elsewhere is mb 12 × 8 = gbs 96 or bs 6 × 8 = gbs 48.

| run | hif8 | batch | steps | status |
|---|---|---|---|---|
| `runs/pt_night_gbs8_cts` | `cts`, ignore `lm_head` | 8 cards × mb 1 × ga 1 = **gbs 8** | 8000/8000 | complete, log 2026-11-19 04:07, 8000 `grad_norm` lines, 6.4 G checkpoint |
| `runs/pt_night_smoke_gbs8` | `cts` | same | 53 | smoke, 2026-11-18 22:26 |
| `runs/pt_night_gbs8_bf16` | off | same | 8000/8000 | bf16 control, 2026-11-19 02:12 |
| `runs/sft_night_gbs8_cts` | `cts` interval 10, ignore `lm_head` | **bs 6** × 8 = gbs 48 | 4000/4000 | `TRAIN_EXIT=0`, 2026-11-18 21:46 |

The SFT carries "gbs8" in its name, but its own micro-batch is 6 — the tag names the
pretrain it was chained to, not its batch.

`navsim_workspace/eval_night_gbs8_cts_full/json_output/` holds 36,438 JSONs, i.e. a full
navtest pass (12,146 scenes × 3), but no scored summary is stored in that directory — so
this arm has eval artifacts and **no published PDMS**.

Not established:

- Which checkpoint `sft_night_gbs8_cts` started from. It finished 11-18 21:46, before
  `pt_night_gbs8_cts` ended 11-19 04:07, so it cannot have consumed that arm's final weights.
- Whether the gbs-8 family was ever scored with `metrics7.py` / `submetrics.py`.

Reading note: `pt_night_gbs8_cts` is the only CTS pretrain on record at a global batch of 8,
12× below the gbs 96 that every 2x2 / `r2` / seed-sweep arm used. A per-step `grad_norm`
or loss comparison against those arms is confounded by batch, so read this arm against
`pt_night_gbs8_bf16` — same batch, same seed 42, `deterministic=True` in both logs.

A separate BF16-vs-CTS seed trio at gbs 8 from 2026-12-01 (4,000 of 8,000 steps, lmc's
`bf16mb1_20261201` / `night_20261130`) is recorded in the 11-30/12-01 section; it is the n=3
control for the micro-batch-1 comparison and does not belong to this 8k family.


## 2026-11-19 — DTS row 2 and row 3 re-run at pretrain lr 5e-5, refresh-clock verification, one unstable cell

> **2026-11-24 correction — the 11-16 comparison column is not DTS.**
> The historical "DTS" runs compared below used the broken optimizer-hook clock and kept
> their cold-start scale for the entire run. Therefore every `r2 minus 11-16` difference in
> this section is a **static-scale -> true-DTS implementation change**, not a repeatability
> or seed-variance measurement. The `r2` columns are the first valid interval-10 results.
> Likewise, the 11-16 row-3-minus-row-2 "pretrain cost" measures static scaling, while the
> r2 contrast measures true DTS.

Why this exists: three reasons, in the order they forced the work.

1. The historical DTS-tagged cells of the 5e-5 family had one measurement each. Every CTS claim
   in the 11-18 section is read *against* those static-scale cells, so the comparison column
   had neither a true DTS result nor an error bar. Re-running the six arms replaces that column
   with genuine interval-10 measurements.
2. `models/quant/hif8_dts.py` carried a guard that aborted the run when the clock source was
   not one of the two expected values. The first launch of all six arms at 23:30 died in
   ~60 s on it. The guard had to be resolved and, with it, the refresh cadence proven rather
   than assumed.
3. Result on (1), corrected 2026-11-24: the old 11-16 `DTS` cells were static-scale, while the
   re-run enabled true interval-10 refreshes. The large 132/196 changes are a recipe change,
   not run-to-run variance, so the old DTS column must be removed rather than compared.

Everything outside quantisation is byte-identical to the 11-16 arms: pretrain `pt_ptlr5e5`
(lr 5e-5, 8000 steps, gbs 96 = mb 12 x 8) reused for row 2 and re-trained for row 3, SFT lr 1e-5
(bs 6 x 8, 4000 steps, `zero2.json`, seed 42, GC off, `HIF8_INTERVAL=10`), navtest full split
(12,146 scenes / 36,438 json), container `zyc-w0`, interpreter `/mnt/sfs_turbo/lmc/venv-hif8`.
New tags only, so nothing overwrites a baseline: `sft_r2_bfpt5e5_dts{132,168,196}sft`,
`pt_r2_dts{X}_lr5e5`, `sft_r2_dts{X}_lr5e5`, `eval_<tag>_full`.

### Setup

Each node ran one row-2 arm and then the matching row-3 arm, so every pretrain-only contrast
below is within a single node on a single schedule.

| node | row 2 (bf16 pretrain -> DTS SFT) | row 3 (DTS pretrain -> DTS SFT) | log |
|---|---|---|---|
| a52 | `sft_r2_bfpt5e5_dts168sft` | `pt_r2_dts168_lr5e5` -> `sft_r2_dts168_lr5e5` | `r2_a52.log` |
| a53 | `sft_r2_bfpt5e5_dts132sft` | `pt_r2_dts132_lr5e5` -> `sft_r2_dts132_lr5e5` | `r2_a53.log` |
| a54 | `sft_r2_bfpt5e5_dts196sft` | `pt_r2_dts196_lr5e5` -> `sft_r2_dts196_lr5e5` | `r2_a54.log` |

Ignore sets are the 11-17 ones (132 = 132 quantised / 365 in bf16; 168 = 168 / 329; 196 = 196 /
301). Six arms, six `阶段三 退出码 0`, three `ALLDONE`, 36,438 json each.

Measured stage costs: pretrain 20,984.5 / 21,185.8 / 21,251.6 s (132 / 168 / 196) against
20,708 s for `chain_dts196_lr5e5` on 11-16, so the re-run costs the same; SFT ~1.65 h;
full eval 22-25 min on 8 cards.

### The two-line deletion, and why it cannot move a number

`hif8_dts.py:393-394` held a stray `else:` plus `raise ValueError("HIF8_DTS_CLOCK_SRC 只支持
trainer / optimizer ...")` attached to the *static-recipe* branch chain. With `CLOCK_SRC=trainer`
the preceding `elif` is taken, so the removed `else` was unreachable on the path every arm uses:
the deletion changes control flow only for the configurations that were meant to abort.

Evidence, both on a51 and both on the patched file:

- Guard restored (control): aborts within 60 s at `hif8_dts.py:394` with **0** refreshes,
  `VERDICT=FAIL` (`guard_restore_test.log`).
- Patched code, 80-step smoke, `HIF8_INTERVAL=10`: refreshes #1-#8 at steps 10, 20, ... 80,
  consecutive deltas all exactly 10, every refresh logging `588/588 points had pending`,
  `VERDICT=PASS` (`smoke_clock196_a51_guard.log`, driver `smoke_clock_now.sh`).

So the deletion decides proceed-vs-abort and nothing else. File state afterwards: md5
`27d30a7cf15108101b34403f9b8e5b76`, 23,946 B, zero `raise` occurrences in the region, and the
diff against the pre-edit backup `hif8_dts.py.bak-r2before` (md5 `b838188b...`) is exactly the
two deleted lines. **The correct repair, not applied:** move the `else` back onto the
clock-source chain so an unknown `HIF8_DTS_CLOCK_SRC` still fails loudly. As it stands an
unknown source now falls through silently.

Note for reading pretrain logs: they do not print the `hif8=...` header; the scheme is in
`[HiF8] 模式 dts（间隔 N 步）`, and per-refresh `refresh #N at step=M` lines appear only under
`HIF8_DTS_CLOCK=1`.

### Results

Row 2 — bf16 pretrain -> DTS SFT. The r2 column is true DTS; the 11-16 column is static:

| ignore set | r2 true DTS | 11-16 static | static -> true DTS | vs bf16/bf16 base (0.85473) |
|---|---|---|---|---|
| 132 | 0.85720 | 0.85286 | **+0.43 pd** | +0.25 pd |
| 168 | 0.85641 | 0.85552 | +0.09 pd | +0.17 pd |
| 196 | 0.85438 | 0.85499 | -0.06 pd | -0.04 pd |

The small differences here still show that bf16-pretrain -> true-DTS-SFT is insensitive to
which layers carry the quantisation, but they cannot be quoted as repeatability because the
two columns ran different scale semantics.

Row 3 — DTS pretrain -> DTS SFT. The r2 column is the first both-stage true-DTS result:

| ignore set | r2 true DTS | 11-16 static | static -> true DTS | vs bf16/bf16 base (0.85473) |
|---|---|---|---|---|
| 132 | 0.83055 | 0.85351 | **-2.30 pd** | -2.42 pd |
| 168 | 0.85194 | 0.85198 | -0.00 pd | -0.28 pd |
| 196 | 0.81324 | 0.85044 | **-3.72 pd** | -4.15 pd |

### The pretrain-only contrast changes after fixing the DTS clock

Same-node, same-run pairing (row 3 minus row 2, both from r2) is the cleanest true-DTS pretrain
contrast. The 11-16 column is retained only to show what the static recipe measured:

| ignore set | true-DTS pretrain cost, r2 | static-scale cost, 11-16 |
|---|---|---|
| 132 | **-2.66 pd** (0.85720 -> 0.83055) | +0.07 pd |
| 168 | -0.45 pd (0.85641 -> 0.85194) | -0.35 pd |
| 196 | **-4.11 pd** (0.85438 -> 0.81324) | -0.45 pd |

The 168 numbers happen to agree, but 132 and 196 do not. That is not evidence of run-to-run
variance: the old column used fixed cold-start scales, while r2 refreshed every 10 steps.
**The 11-18 statement that quantising pretraining costs "0.0-0.5 pd with DTS" was based on
static-scale runs and is retracted.** The valid true-DTS pretrain cost is currently 0.4-4.1 pd
depending on ignore set; CTS pretrain costs 2.8-8.7 pd. CTS remains worse at every ignore set,
but the gap is not an order of magnitude.

What is *not* established: why true DTS hurts 132 and 196 while 168 moves by less. The
implementation change explains why the old and new columns differ, but not why the effect is
scope-dependent.

- Not the eval pipeline: all six r2 evals completed on the full split and 168 repeated within
  0.003 pd.
- Not per-node instability: the r2 row-2 arms are broadly stable across nodes, while the
  both-stage true-DTS arms move sharply for 132 and 196.
- Not the eval restarts recorded below: 168 restarted and held; 132 ran first-try and moved.
- Not the ignore-set breadth: 168 quantises the middle count and is the one that held, so
  "more or fewer bf16 layers" has no monotone story here either.

Candidates that remain, untested: (a) true-DTS-pretrain run-to-run variance is larger than
the bf16-pretrain floor and one seed per cell cannot see it; (b) the true refresh schedule
interacts with layer scope or with the 8000-step pretrain trajectory. A second seed plus a
layer/scale probe separates them.

### Components, `average` row of each arm's newest score csv, same 12,146 valid scenes

These are unpaired means read off the csv, **not** `submetrics.py` output, so there is no `t`
column here — the paired version of this table has not been run for the r2 arms. Column order
follows the 11-18 table.

| arm | NC | DAC | DDC | EP | TTC | comfort | PDMS |
|---|---|---|---|---|---|---|---|
| bf16/static-132 (11-16) | 0.98341 | 0.93611 | 0.97958 | 0.78935 | 0.94920 | 1.00000 | 0.85286 |
| bf16/true-DTS-132 (r2) | 0.98481 | 0.93907 | 0.97933 | 0.79321 | 0.95126 | 1.00000 | 0.85720 |
| bf16/static-168 (11-16) | 0.98403 | 0.93932 | 0.97851 | 0.79185 | 0.94830 | 0.99992 | 0.85552 |
| bf16/true-DTS-168 (r2) | 0.98460 | 0.93899 | 0.97909 | 0.79334 | 0.94928 | 1.00000 | 0.85641 |
| bf16/static-196 (11-16) | 0.98469 | 0.93776 | 0.97884 | 0.79168 | 0.94937 | 1.00000 | 0.85499 |
| bf16/true-DTS-196 (r2) | 0.98407 | 0.93759 | 0.97958 | 0.79096 | 0.94920 | 0.99984 | 0.85438 |
| static-132/static-132 (11-16) | 0.98399 | 0.93776 | 0.97991 | 0.79080 | 0.94558 | 1.00000 | 0.85351 |
| true-DTS-132/true-DTS-132 (r2) | 0.97616 | 0.92220 | 0.97509 | 0.77031 | 0.93290 | 1.00000 | 0.83055 |
| static-168/static-168 (11-16) | 0.98357 | 0.93644 | 0.97925 | 0.78993 | 0.94484 | 0.99984 | 0.85198 |
| true-DTS-168/true-DTS-168 (r2) | 0.98345 | 0.93603 | 0.97991 | 0.78898 | 0.94665 | 1.00000 | 0.85194 |
| static-196/static-196 (11-16) | 0.98337 | 0.93430 | 0.97921 | 0.78776 | 0.94607 | 1.00000 | 0.85044 |
| true-DTS-196/true-DTS-196 (r2) | 0.97180 | 0.90927 | 0.97085 | 0.75601 | 0.92327 | 1.00000 | 0.81324 |

Two things the shape of that table settles:

- **The degradation is not one metric breaking.** Every component of the two moved arms falls
  together — 132: NC -0.78 pp, DAC -1.56, EP -2.05, TTC -1.27, DDC -0.48; 196: NC -1.16,
  DAC -2.50, EP -3.18, TTC -2.23, DDC -0.84. This is a uniformly worse driver, not a collision
  or a drivable-area artefact, and it mirrors how the CTS row-3 arms fail.
- **Comfort is untouched everywhere.** Six arms, one scene's worth of deviation (0.99984) and
  otherwise exactly 1.0. It is a discrete jerk/latency test that the policy either clears or
  does not, and no amount of quantisation drift crossed it — the same conclusion the 11-13 and
  11-17 tables reached.
- EP loses the most in both moved arms, which is the expected signature: it is the continuous
  progress term, so it absorbs small trajectory deviations that the discrete metrics tolerate.

### Two anomalies recorded, not explained

1. **`chain_ptlr.sh: line 159: in_bf16: command not found`, once on a52 and once on a54, zero
   times on a53.** In both cases it was followed by a silent restart of `阶段三` ~50 s later, and
   the retried eval produced a valid score. Cause not established: `in_bf16` is not defined
   anywhere in `chain_ptlr.sh`, so the reference is either a leftover from an edited copy or an
   inherited shell function; the run does not fail because the command is only used for a
   branch label. Worth 10 minutes of looking, since a branch conditioned on an undefined
   variable always takes the same side and that side is currently "not bf16".
2. **Score-csv mtimes are exactly 8 h ahead of the timestamps in their own filenames**
   (e.g. `2026.11.19.01.31.07.csv` with mtime 09:31). Every r2 score dir shows the offset, so
   any wall-clock reasoning about these evals has to use the filename, not `ls -l`. The same
   skew makes `find -newermt` useless for deciding whether a dir was written recently: a
   09:30 cutoff matched every r2 csv. The real eval windows are 01:26-02:11 and the row-2 evals
   17:35-17:38 on 11-18.

### What these numbers do and do not support

- **Supported:** bf16-pretrain -> true-DTS-SFT at lr 5e-5 stays within +-0.5 pd of the
  historical static-scale arms at all three ignore sets. The earlier static->true-DTS change
  is what the r2 rerun measured; it is not a repeatability estimate.
- **Supported:** the DTS refresh clock fires every `interval` steps as configured, verified at
  10 steps over 8 consecutive refreshes with all tracked points pending each time.
- **Supported:** the 11-16 "DTS-pretrain costs" were static-scale costs. The true-DTS
  132/196 costs are 2.7/4.1 pd, so the 11-18 CTS contrast must use the r2 numbers.
- **Not supported:** any claim that DTS pretrain is safe. Two of three cells now show a real
  regression; 168 alone is clean, and 168 is a single seed.
- **Not supported:** any ranking between 132 and 196 as "how much the pretrain tolerates".
  Both moved, one run each, and the 11-16 ordering that made 196 look worst is not reproduced
  in magnitude even though the direction matches.
- **Still unknown:** whether the 11-16 numbers or the r2 numbers are the outlier for 132 and
  196. One seed on each side cannot decide it.
- The row-2 arms in this re-run are also subject to the 11-18 open item 4: the quantisation
  scope self-check in `utils/train_qwen_vla.py:368` has no 132 entry and prints nothing for that
  combination, so the 132 arms again ran that assertion silently.

### How this was run and how to reproduce

- Driver: `/mnt/sfs_turbo/zyc/drivevla-w0-zyc/r2_sched.sh <host> <ignore set> ...`, whose 9th
  argument is the pretrain start time (`START`, default 2315) so a rerun can be shifted without
  editing a running script. It execs the unmodified `chain_ptlr.sh`; per-host status from
  `r2stat.sh`, per-host logs `r2_a52.log` / `r2_a53.log` / `r2_a54.log`.
- Clock evidence: `smoke_clock_now.sh` (takes label and batch size), run on a51 via
  `docker exec zyc-w0`, patched code then guard-restored control; logs
  `smoke_clock196_a51_guard.log`, `guard_restore_test.log`.
- Scores read from `navsim_workspace/exp/eval_<tag>_full/<timestamp>/<timestamp>.csv`, the
  `average` row. Newest timestamp per tag, which matters: a52 and a54 each hold an abandoned
  first attempt (`01.32.31` on a52, `01.43.23` on a54) next to the scored one.
- Cancelled, for the record: a54 had a clock smoke queued behind these arms. It was stopped
  (`tmux kill-session -t smoke-clock`, PIDs 1003952 / 1227532 / 1003953) before it launched
  anything, so no container side effects and no partial run to clean up.

### Open (this section)

1. **Second seed on true-DTS-132 and true-DTS-196 pretrain.** The old static-scale cells cannot
   provide a variance estimate for this recipe. This decides whether the r2 regressions are
   repeatable. ~8.0-8.5 h per arm at the measured stage costs.
2. **Run the paired `submetrics.py` for the six r2 arms** so this section's component table
   gains `t` values and becomes comparable, cell for cell, with the 11-18 table. Minutes.
3. **Close the `in_bf16` reference** in `chain_ptlr.sh:159` and the missing `132` entry in the
   `expected-count` map of `utils/train_qwen_vla.py:368` (same item as 11-18 open 4, now
   exercised twice).
4. **Restore the `else` onto the clock-source chain** in `hif8_dts.py` so an unknown
   `HIF8_DTS_CLOCK_SRC` fails loudly again. The backup `hif8_dts.py.bak-r2before` holds the
   pre-edit text; the current file is the two-line deletion only.
5. **Untriaged WIP.** ZYC's tree still carries ~123 uncommitted lines across `hif8_dts.py` and
   `train_qwen_vla.py` on top of these edits. Nothing in this run isolates their effect, so any
   cross-date comparison on that tree carries that caveat.

## 2026-11-24 — consolidated full-navtest result inventory

This is a scan of Yichen's workspace (`/mnt/sfs_turbo/zyc/drivevla-w0-zyc`) for the requested
single-stage and two-stage result sets. All PDMS values are the full 12,146-scene navtest result,
read from the `average` row of
`navsim_workspace/exp/eval_<tag>_full/<timestamp>/<timestamp>.csv`.

On 2026-11-25, two additional seeds completed for the single-stage BF16 reference. Seeds 42, 43,
and 44 span **0.00310 PDMS (0.38%)**; their results and loss trajectories are in the
single-stage seed-variance subsection below.

On 2026-11-26, three SFT-seed arms completed on the two-stage side with the pretrain checkpoint
held fixed at `pt_ptlr5e5`: SFT seeds 42 / 43 / 44 span **0.00172 PDMS (0.20%)**. The seed-42 arm
is byte-identical to the existing `sft_r2_bfpt5e5_dts168sft`, whose 11-18 evaluation reads 0.00099
higher, so that spread is about 1.7x an eval repeat on one checkpoint. See the two-stage block
below.

The 8,000-step NuPlan pretrain checkpoints were also evaluated directly on navtest before SFT.
Their zero-shot PDMS scores span **0.09653**; loss trajectories and scores are together in the
NuPlan pretrain-only subsection below.

**There is no 192-layer arm anywhere in the workspace.** A source scan of run directories, train
logs, launch scripts, and eval tags found no `192` Linear count. The third arm in this workspace
is **196 layers**; the user confirmed 192 was a typo for 196.

### Single-stage: 4,000-step NAVSIM SFT only

No nuPlan pretraining is used in this block (`aligned_*` / `w7b_*` recipe: lr 1e-5, 200-step
warmup, 8 NPUs x bs 6 = gbs 48, seed 42). The seed-43 and seed-44 rows are the 2026-11-25
seed-variance arms: same recipe, only `seed` changed — see the subsection below for their results,
loss trajectories, and spread.

| Model / layers | HiF8 mode | Run | Tail `action_loss` (last 500) | Eval dir | PDMS | `ep==0` |
|---|---|---|---:|---|---:|---:|
| Qwen2.5-VL-7B | BF16 | `w7b_bf16` | 1.4340 | `eval_w7b_bf16_full` | 0.840658 | 9.02% |
| Qwen2.5-VL-7B / 132 | CTS | `w7b_hif8_132` | 1.4323 | `eval_w7b_hif8_132_full` | 0.839700 | 9.15% |
| Qwen2.5-VL-7B / 168 | CTS | `w7b_hif8_168` | 1.4370 | `eval_w7b_hif8_168_full` | 0.839988 | 9.17% |
| Qwen2.5-VL-7B / 196 | CTS | `w7b_hif8_196` | 1.4367 | `eval_w7b_hif8_196_full` | 0.837381 | 9.27% |
| Qwen3-VL-2B | BF16 reference | `aligned_bf16` | 1.6380 | `eval_aligned_bf16_full` | 0.812033 | 11.77% |
| Qwen3-VL-2B | BF16 reference, seed 43 | `aligned_bf16_seed43` | 1.6410 | `eval_aligned_bf16_seed43_full` | 0.813236 | 11.48% |
| Qwen3-VL-2B | BF16 reference, seed 44 | `aligned_bf16_seed44` | 1.6290 | `eval_aligned_bf16_seed44_full_retry` | 0.810138 | 11.86% |
| Qwen3-VL-2B / 132 | CTS | `aligned_hif8_132` | 1.6390 | `eval_aligned_hif8_132_full` | 0.809797 | 11.80% |
| Qwen3-VL-2B / 168 | CTS | `aligned_hif8_168` | 1.6420 | `eval_aligned_hif8_168_full` | 0.807480 | 12.06% |
| Qwen3-VL-2B / 196 | CTS | `aligned_hif8_196` | 1.6412 | `eval_aligned_hif8_196_full` | 0.810260 | 11.63% |
| Qwen3-VL-2B / 132 | DTS tag, **static scale** | `aligned_hif8_132_dts` | — | `eval_aligned_hif8_132_dts_full` | 0.809851 | 11.78% |
| Qwen3-VL-2B / 168 | true DTS i10 | **missing** | — | — | — | — |
| Qwen3-VL-2B / 196 | DTS tag, **static scale** | `aligned_hif8_196_dts` | — | `eval_aligned_hif8_196_dts_full` | 0.819715 | 10.74% |

### Single-stage seed variance: `aligned_bf16` seeds 42 / 43 / 44

Three runs of the 11-24 single-stage recipe with only `seed` changed: seed 42 is the original
`aligned_bf16` run; seeds 43 and 44 were added on 11-25. All use the Qwen3-VL-2B-Instruct base
checkpoint (no pretrain), the official trainval pickle, 8 NPUs x bs 6 x ga 1 (gbs 48), 4,000
steps, `zero1.json`, lr 1e-5 with 200-step warmup, world model on, and HiF8 off. All three logs
print `[Reproducibility] 建模前已播种 seed=NN` then `seed=NN deterministic=True device=npu`, and
the `learning_rate` series peaks at `1.000e-05` with the same shape in all three, so the arms
differ in initialisation and sample order.

| Seed | Run dir | Start (CST) | tqdm wall clock | s/step |
|---:|---|---|---|---:|
| 42 | `runs/aligned_bf16` | 11-12 14:40:12 | 2:00:14 | 1.80 |
| 43 | `runs/aligned_bf16_seed43` | 11-25 02:13:16 | 1:30:49 | 1.36 |
| 44 | `runs/aligned_bf16_seed44` | 11-25 05:36:59 | 1:32:19 | 1.38 |

| Seed | Run | Tail `action_loss` (mean, last 500) | PDMS | `ep==0` | Eval dir |
|---:|---|---:|---:|---:|---|
| 42 | `aligned_bf16` | 1.6357 | 0.812033 | 11.77% | `eval_aligned_bf16_full` |
| 43 | `aligned_bf16_seed43` | 1.6410 | **0.813236** | 11.48% | `eval_aligned_bf16_seed43_full` |
| 44 | `aligned_bf16_seed44` | 1.6290 | 0.810138 | 11.86% | `eval_aligned_bf16_seed44_full_retry` |

The 11-24 inventory carries 1.6380 for seed 42; recomputed over the last 500 logged `action_loss`
values it is 1.6357, so the two windows differ slightly and the seed ordering is unaffected.

Seed 44's first scoring attempt (`eval_aligned_bf16_seed44_full`, 11-25 07:28) died after Ray
spawned 192 workers and the Raylet exited before any scenario was scored. Rerunning
`run_pdm_score.py` against the same `json_output` with `worker.threads_per_node=64` scored all
12,146 scenes, rc=0. That cap is still a runtime override, not committed in `tools/zyc/eval_ckpt.sh`.

Total loss, EMA(0.99):

| step | seed 42 | seed 43 | seed 44 | spread |
|---:|---:|---:|---:|---:|
| 10 | 18.4409 | 18.5562 | 18.6038 | 0.1629 |
| 100 | 13.0047 | 13.0556 | 13.0784 | 0.0737 |
| 500 | 3.0641 | 3.0926 | 3.0627 | 0.0299 |
| 1000 | 2.3599 | 2.3665 | 2.3535 | 0.0130 |
| 2000 | 2.0229 | 2.0309 | 2.0273 | 0.0079 |
| 3000 | 1.8212 | 1.8218 | 1.8299 | 0.0087 |
| 4000 | 1.7723 | 1.7826 | 1.7820 | 0.0103 |

- Seed spread on this recipe is **0.0031 PDMS (0.38%)** and `ep==0` spans 11.48-11.86%. That is
  the size of a single arm's unpaired uncertainty here. Most of the bf16-vs-HiF8 deltas in the
  single-stage block are the same magnitude (-0.0018 to -0.0046; the 196 static-scale row is
  +0.0077), but those arms share seed 42 and the same data order with `aligned_bf16`, so seed
  noise does not enter those paired comparisons.
- The loss separation is a warm-up effect: the EMA spread falls from 0.163 at step 10 to 0.013 at
  step 1000 and then holds at 0.008-0.010 (0.5-0.6%). Per-step noise sd over the last 500 steps is
  0.096-0.106, ~10x the seed gap, so only the EMA separates the seeds.
- Loss and PDMS do not order the seeds the same way: 43 has the best PDMS and the highest total
  loss, 44 has the lowest `action_loss` and the worst PDMS. With n=3 at this resolution neither
  predicts the other.
- These arms start from the base checkpoint, not from the seed-matched pretrain checkpoints below,
  so this spread is not the pretrain spread being washed out — the two are independent samples.

The matched-seed NuPlan pretrain runs are independent of these single-stage SFT arms. Their
pretrain-only loss and zero-shot navtest results are recorded in the dedicated subsection below.

Sources:

- Train logs: `/mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs/aligned_bf16{,_seed43,_seed44}/train.log`.
- Score CSVs: `navsim_workspace/exp/<eval dir>/<timestamp>/<timestamp>.csv`, `average` row; the
  per-scene rows give the `ep==0` share (`ego_progress == 0`, which coincides exactly with
  `score == 0`).
- Per-step series: regex `'loss': X, 'grad_norm': Y` and
  `'action_loss': X, 'ross_loss': Y` over the whole log, one match per step (4,000 SFT); EMA is
  `s_t = 0.99 s_{t-1} + 0.01 x_t` with `s_1 = x_1`.

Open:

1. Seed 42's SFT launcher predates the `interval=10 seed=` header line that the 43/44 launchers
   print. Per-step loss logging is identical (4,000 points), but the checkpoint-save cadence may
   differ.
2. No seed-variance arm exists for any HiF8 scope; every HiF8 number in the single-stage block is
   a single seed-42 run.

### NuPlan pretrain-only: seeds 42 / 43 / 44, zero-shot NAVSIM navtest

These are the three BF16 NuPlan pretrain checkpoints (`pt_ptlr5e5`, `pt_bf16_s43`,
`pt_bf16_s44`) evaluated directly on the full navtest split, before any NAVSIM SFT. Each trained
for 8,000 steps with gbs 96 and peak lr 5e-5. The evals each scored 12,146 / 12,146 scenes.

| Seed | Pretrain run | Final total loss, EMA(0.99) | Zero-shot eval tag | Navtest PDMS | Δ vs seed 42 |
|---:|---|---:|---|---:|---:|
| 42 | `pt_ptlr5e5` | 1.2339 | `pt_ptlr5e5` | 0.632253 | — |
| 43 | `pt_bf16_s43` | 1.3328 | `pt_bf16_s43` | 0.546175 | -0.086078 (-13.61%) |
| 44 | `pt_bf16_s44` | 1.3638 | `pt_bf16_s44` | 0.535723 | -0.096530 (-15.27%) |

Total loss trajectory, EMA(0.99):

| step | seed 42 | seed 43 | seed 44 | spread |
|---:|---:|---:|---:|---:|
| 1000 | 1.7413 | 1.7630 | 1.7493 | 0.0217 |
| 2000 | 1.5543 | 1.5999 | 1.5925 | 0.0455 |
| 4000 | 1.3852 | 1.4782 | 1.4888 | 0.1036 |
| 6000 | 1.2880 | 1.3883 | 1.4145 | 0.1265 |
| 8000 | 1.2339 | 1.3328 | 1.3638 | 0.1299 |

The loss spread grows from 0.0217 at step 1,000 to 0.1299 at step 8,000. At the final step, seed
43's EMA loss is 8.0% above seed 42's and seed 44's is 10.5% above; seed 43 and 44 differ by
0.031 (2.4%). Zero-shot navtest ranks the seeds in the same order: seed 42 highest, then 43, then
44. This is a descriptive three-seed comparison, not evidence that training loss predicts navtest
performance.

Sources: train logs `runs/{pt_ptlr5e5,pt_bf16_s43,pt_bf16_s44}/train.log`; zero-shot eval outputs
`eval_{pt_ptlr5e5,pt_bf16_s43,pt_bf16_s44}_full`, with PDMS from each full-navtest score CSV's
`average` row and successful-scene count from the eval log. Per-step series are parsed from the
training logs; EMA uses `s_t = 0.99 s_{t-1} + 0.01 x_t`, `s_1 = x_1`.

### Two-stage: 8,000-step nuPlan pretrain -> 4,000-step NAVSIM SFT

**BF16 pretrain -> BF16 SFT, different seeds**

| Seed | Runs | PDMS |
|---:|---|---:|
| 42 | `pt_ptlr5e5` -> `sft_ptlr5e5` | 0.854730 |
| 43 | `pt_bf16_s43` -> `sft_bf16_s43` | 0.805825 |
| 44 | `pt_bf16_s44` -> `sft_bf16_s44` | 0.810343 |

**BF16 pretrain held at seed 42 (`pt_ptlr5e5`), SFT seed varied 42 / 43 / 44** (2026-11-26)

All three start from the same pretrain checkpoint, so unlike the table above this varies only the
SFT seed (initialisation and sample order) and leaves pretrain seed variance out. Recipe is the
11-19 `sft_r2_bfpt5e5_dts168sft` recipe verbatim: Qwen3-VL-2B, 4,000 steps, 8 NPUs x bs 6 x ga 1
(gbs 48), `zero2.json`, lr 1e-5, DTS HiF8 with `lm_head,o_proj` ignored (168 Linear quantised, 329
not), refresh interval 10. All three log `clock_src': 'trainer'`, 5 refreshes, `TRAIN_EXIT=0` at
4,000/4,000 steps, and 1.45-1.46 s/step.

| SFT seed | Run | Tail `action_loss` (last 500) | PDMS | `ep==0` | Eval dir |
|---:|---|---:|---:|---:|---|
| 42 | `sft_ptlr5e5_dts168_i10_s42` | 1.2096 | 0.855418 | 7.68% | `eval_ptlr5e5_dts168_i10_s42_full` |
| 43 | `sft_ptlr5e5_dts168_i10_s43` | 1.2191 | 0.855149 | 7.55% | `eval_ptlr5e5_dts168_i10_s43_full` |
| 44 | `sft_ptlr5e5_dts168_i10_s44` | 1.1999 | 0.853695 | 7.69% | `eval_ptlr5e5_dts168_i10_s44_full` |

Eval repeat on one checkpoint: `sft_ptlr5e5_dts168_i10_s42` and `sft_r2_bfpt5e5_dts168sft` have
identical `model-00001-of-00002.safetensors`, `model-00002-of-00002.safetensors` and
`model.safetensors.index.json` (md5 match), yet their evaluations read 0.855418 (11-25, `ep==0`
7.68%) and 0.856413 (11-18, `ep==0` 7.45%). Same weights, same 12,146 scenes, 0.00099 PDMS and
0.23 pp apart. That is the floor for reading any sub-0.002 gap in this inventory.

Total loss, EMA(0.99):

| step | seed 42 | seed 43 | seed 44 | spread |
|---:|---:|---:|---:|---:|
| 100 | 2.1831 | 2.1615 | 2.0615 | 0.1216 |
| 500 | 1.6297 | 1.6538 | 1.6286 | 0.0252 |
| 1000 | 1.5865 | 1.5988 | 1.5840 | 0.0148 |
| 2000 | 1.5367 | 1.5432 | 1.5371 | 0.0064 |
| 3000 | 1.3647 | 1.3715 | 1.3696 | 0.0068 |
| 4000 | 1.3511 | 1.3610 | 1.3592 | 0.0099 |

- SFT seed spread here is **0.00172 PDMS (0.20%)**, tighter than the 0.00310 (0.38%) of the
  single-stage `aligned_bf16` seeds, and about 1.7x the eval repeat above.
- BF16 SFT vs DTS-168 SFT on the same pretrain checkpoint and the same seed 42: 0.854730
  (`sft_ptlr5e5`) vs 0.855418 (this block), +0.00069, inside that floor.
- Loss spreads 0.73% at the end while PDMS spreads 0.20%, and seed 42 is both the lowest-loss and
  the highest-PDMS arm, while seed 44 has the lowest `action_loss` and the lowest PDMS. At this
  resolution the loss ordering is not a usable proxy for the metric.
- The curves are indistinguishable until about step 3000; the whole separation appears in the last
  1,000 steps (spread 0.0064 at step 2000, 0.0099 at 4,000). Warm-up and the lr-decay knee at
  about 2,200 are identical across seeds, as expected from a shared schedule.

Sources: queue `queue_pretrain_eval_sft_from_ptlr5e5_dts168_i10_a54.sh` (its `run_sft` env line is
the recipe above), train logs `runs/sft_ptlr5e5_dts168_i10_s4{2,3,4}/train.log`, score CSVs
`navsim_workspace/exp/eval_ptlr5e5_dts168_i10_s4{2,3,4}_full/<timestamp>/<timestamp>.csv`,
`average` row plus per-scene `ego_progress == 0` count.

**BF16 pretrain -> HiF8 SFT**

| Layers | 11-18 CTS SFT | CTS PDMS (`ep==0`) | 11-16 static scale | Static PDMS | 11-19 true DTS i10 | DTS i10 PDMS |
|---:|---|---:|---|---:|---|---:|
| 132 | `sft_bfpt5e5_cts132sft` | 0.854016 (7.68%) | `sft_bfpt5e5_dts132sft` | 0.852858 | `sft_r2_bfpt5e5_dts132sft` | 0.857197 |
| 168 | `sft_bfpt5e5_cts168sft` | 0.854346 (7.66%) | `sft_bfpt5e5_dts168sft` | 0.855518 | `sft_r2_bfpt5e5_dts168sft` | 0.856413 |
| 196 | `sft_bfpt5e5_cts196sft` | 0.852892 (7.76%) | `sft_bfpt5e5_dts196sft` | 0.854985 | `sft_r2_bfpt5e5_dts196sft` | 0.854380 |

All three columns start from the same BF16 pretrain checkpoint, `pt_ptlr5e5` (lr 5e-5, 8,000 steps); SFT tail `action_loss` (last 500 steps) for the 11-18 CTS SFT runs is `1.2089` (132), `1.2095` (168), and `1.2113` (196).

**HiF8 pretrain -> HiF8 SFT (CTS and DTS interval 10)**

| Layers | 11-18 CTS PT -> CTS SFT | CTS PT / SFT tail `act_loss` | CTS PDMS (`ep==0`) | 11-16 static PT -> static SFT | Static PDMS | 11-19 true DTS i10 rerun score(s) |
|---:|---|---:|---:|---|---:|---|
| 132 | `pt_cts132_lr5e5` -> `sft_cts132_lr5e5` | 1.2729 / 1.4215 | 0.767432 (15.89%); recheck 0.765381 (15.95%) | `sft_dts132_lr5e5` | 0.853508 | 0.830552 |
| 168 | `pt_cts168_lr5e5` -> `sft_cts168_lr5e5` | 1.2228 / 1.3386 | 0.826256 (10.18%) | `sft_dts168_lr5e5` | 0.851976 | 0.853160, 0.851942 |
| 196 | `pt_cts196_lr5e5` -> `sft_cts196_lr5e5` | 1.2175 / 1.3511 | 0.803142 (12.25%) | `sft_dts196_lr5e5` | 0.850444 | 0.814681, 0.813238 |

The large 132 and 196 changes between 11-16 and 11-19 are not repeatability measurements: the
11-16 runs used static cold-start scales, while the `r2` runs performed true interval-10
refreshes. And on the 11-18 full-CTS diagonal (`interval=1`, current-tensor `amax` on every call),
132 already degrades the hardest (`0.767432` / `0.765381`, `ep==0` 15.9%, PT tail `action_loss`
`1.2729` vs `1.2228` for 168), whereas BF16 PT -> CTS SFT is flat across all three scopes
(`0.854016` / `0.854346` / `0.852892`).

**DTS HiF8 pretrain -> DTS HiF8 SFT, interval 200**

| Layers | Seed | SFT run | PDMS |
|---:|---:|---|---:|
| 132 | 42 | `sft_dts132_i200_s42` | 0.755560 |
| 168 | 42 | `sft_dts168_i200_s42` | 0.848391 mean; four evals 0.845462-0.850181 |
| 196 | 42 | `sft_dts196_i200` | 0.855851 |
| 196 | 43 | `sft_dts196_i200_s43` | 0.852255 |

Additional seed coverage found:

- `sft_dts168_i10_s43` exists, is true DTS with `clock_src: trainer`, and scored 0.722588.
- No seed-43 i10 result exists for 132 or 196.
- No seed-43 i200 result exists for 132 or 168.

### Additional pre-fix results that were mislabeled as DTS interval 10

These were discovered while reconciling the clock bug. They are not new training runs; their
labels change from DTS to static-scale HiF8.

| Run / experiment | PDMS | Actual recipe |
|---|---:|---|
| `chain_dts168` | 0.680366 | PT and SFT static-scale |
| `chain_dts196` | 0.678924 | PT and SFT static-scale |
| `ptsft_dts168pt_bfsft` | 0.682188 | PT static-scale; SFT bf16 |
| `ptsft_dts196pt_bfsft` | 0.677553 | PT static-scale; SFT bf16 |
| `sft_dtspt5e5_bfsft` | 0.848102 | PT static-scale; SFT bf16 |
| `sftpt_dts168` | 0.681324 | PT bf16; SFT static-scale |
| `sftpt_dts196` | 0.686626 | PT bf16; SFT static-scale |

Identification rule: pre-11-18 `DTS` logs have no `clock_src` field and no positive
`points sampled` refresh records. Fixed runs log `clock_src: trainer`, `static: False`, and
positive refresh counts. Mechanically, the old optimizer hook ran twice per training step, so
the DTS step counter stayed even; for `interval=10`, `step mod 10` could never reach
`interval-1 = 9`, and no amax sample was recorded. The interval-200 runs are genuine DTS in
both stages.

### The 132-layer i200 anomaly

`sft_dts132_i200_s42` is the only result in this block that is far outside both the interval-10
controls and the 168/196 i200 arms. Its 0.755560 PDMS is not an incomplete-eval artefact: the
directory has the expected 36,438 total JSONs, including 12,146 model-output JSONs, and the CSV
contains 12,146 valid scenes.

The loss gap also exists before the final evaluation:

- Pretrain action loss, 132 vs 168: signed mean +5.96%, +0.0711 nats, `exp(delta)-1` +7.37%.
- SFT action loss, 132 vs 168: signed mean +11.09%, +0.1470 nats, `exp(delta)-1` +15.84%.
- Relative to the true-DTS i10 r2 control at 132 layers, i200 adds +3.48% in pretrain and +8.07% in SFT.
- Relative to the true-DTS i10 r2 control at 168 layers, i200 adds only +1.01% in pretrain and +1.32% in SFT.

The final PDMS drop is mostly additional catastrophic failures rather than uniformly lower
quality:

- 132 has 2,068 zero-score scenes (17.02%) versus 956 for 168 (7.87%).
- The excess zero-score contribution is -0.08448 of the total -0.09462 PDMS difference (~89%).
- Mean score among nonzero scenes is 0.9106 for 132 versus 0.9228 for 168.
- Score zero coincides exactly with `ego_progress == 0`.

The observed mechanism is therefore a 132/i200 interaction that causes much more frequent
closed-loop progress failures. Layer-scope versus refresh-interval causality is not yet isolated;
the two-stage arms also ran on different hosts and the 168 arm used
`dataloader_pin_memory=False` as an operational workaround. That setting changes host-memory
transfer behavior, not tensor values or optimizer math.

### Missing result cells

1. No 192-layer runs; use 196.
2. No true-DTS-i10 single-stage arm exists for 132, 168, or 196; the old 132/196
   `_dts` rows are static-scale.
3. No i10 seed-43 runs for 132 or 196.
4. No i200 seed-43 runs for 132 or 168.
5. The SFT-seed sweep with the pretrain held at `pt_ptlr5e5` exists only for 168 at interval 10
   (seeds 42/43/44). No such sweep for 132 or 196, and none for bf16 SFT.

## 2026-11-27 — DTS-168 i10 pretrain seed sweep on scene-level sampling, with matching BF16 references

Three complete chains (pretrain 8,000 -> SFT 4,000 -> full navtest eval) at seeds 42 / 43 / 44,
all on **scene-level** sampling, launched 11-26 23:30 CST and finished 11-27 05:19-08:08 CST. Each
seed carries its own pretrain checkpoint into its own SFT, which is the difference from the 11-26
SFT sweep that held `pt_ptlr5e5` fixed for all three seeds.

### Setup

- Pretrain: 8 NPUs x mb 12 x ga 1 = gbs 96, 8,000 steps, peak lr 5e-5, recompute off, save every
  1,000 steps. HiF8 is true DTS at `interval=10` over 168 Linear layers
  (`HIF8=dts HIF8_IGNORE=lm_head,o_proj HIF8_INTERVAL=10`), and the log records
  `nuplan_pair_sampling=False` / `数据采样: scene-level, historical default`.
- SFT: 8 NPUs x bs 6 x ga 1 = gbs 48, 4,000 steps, lr 1e-5, `zero2.json`, init from that seed's
  own pretrain output.
- Eval: full navtest, 12,146 scenes, `eval_ckpt.sh <ckpt> <tag> full 8`; every run produced 36,438
  JSONs and scored 12,146 valid scenes.
- Hosts a51 / a52 / a54, container `zyc-w0` (UTC clock, so log timestamps read 8 h behind CST),
  queue script `tools/zyc/queue_pretrain_eval_sft_dts168_i10_a54.sh`.

### Results

| Seed | Pretrain tail-20 loss | Pretrain runtime | SFT tail-20 loss | PDMS (12,146) |
|---:|---:|---|---:|---:|
| 42 | 1.241 | 20,817 s (5h47m) | 1.373 | **0.852851** |
| 43 | 1.364 | 20,597 s (5h43m) | 1.593 | **0.722685** |
| 44 | 1.391 | 20,721 s (5h45m) | 1.488 | **0.801014** |

- Seed spread on this recipe is **0.1302 PDMS**, 15.3% of the best arm and ~76x the 0.00172 (0.20%)
  spread of the 11-26 SFT sweep that held the pretrain fixed. The variance here is the pretrain
  seed, not the SFT seed.
- All three metrics order the seeds the same way: 42 best, 43 worst, 44 between. This is the
  opposite of the single-stage `aligned_bf16` sweep (11-24), where loss and PDMS disagreed, so the
  agreement here is n=3 evidence, not a rule.
- 43's SFT degrades much further than its pretrain does (pretrain 1.364 vs 1.241 = +0.123; SFT
  1.593 vs 1.373 = +0.220), i.e. the SFT stage amplifies the seed gap.

### BF16 references on the same scene-level sampling

Same recipe keys (scene-level, gbs 96, 8,000 steps, peak lr 5e-5), no quantization:

| Arm | Run dir | Seed | Pretrain tail-20 loss |
|---|---|---:|---:|
| BF16 baseline | `runs/pt_ptlr5e5` | 42 | 1.225 |
| BF16 | `runs/pt_bf16_s43` | 43 | 1.305 |
| BF16 | `runs/pt_bf16_s44` | 44 | 1.389 |

Each log prints `[Reproducibility] seed=<n> deterministic=True device=npu`, so all three are
seed-matched to the HiF8 arms.

Quantization cost (HiF8 - BF16, same seed, same sampling): **+0.016 (seed 42)**, **+0.059 (seed
43)**, **+0.002 (seed 44)**. All three are below the seed-to-seed spread of either family (0.150
across the three HiF8 arms, 0.164 across the three BF16 scene-level arms), so a single-seed quant
comparison cannot resolve anything at 8,000 steps.

Caveat: `pt_ptlr5e5` ran 11-14 and `pt_bf16_s43` 11-19, both before the 11-26 HiF8 arm, so a small
code-version effect is folded into those deltas.

### Not comparable: the a53 pair-level BF16 arms

`pt_aligned_bf16_pair_s42` (8,000 steps, `TRAIN_EXIT=0`, tail 1.402) and `pt_aligned_bf16_pair_s43`
(8,000 steps, `TRAIN_EXIT=0`, tail 1.234) print `nuplan_pair_sampling=True`, i.e. pair-level
sampling with `DATA_SEED=42`. They cannot be paired against the scene-level HiF8 arms.

Doing so anyway reads as HiF8 being 0.161 *lower* at seed 42. That is a sampling artefact, not a
quantization effect: within the pair-level family seed 42 sits 0.168 above seed 43, the same
magnitude. `pt_aligned_bf16_pair_s44` never started on the first attempt — its launcher failed 3 s
in on `ImportError: libhccl.so` because the systemd unit invokes the launcher on the host instead of
via `docker exec zyc-w0 bash`. The arm was run the following day as
`pt_bf16_pair_s44_f3d652f_20261128` (8,000 steps, `TRAIN_EXIT=0`, tail-20 1.2565, no holdout); see
the 11-28 section for that result and for how the two code trees differ. Note that the s42 and s43
pair arms carry no recorded commit, so their tree is not identified.

### Run and eval directories (for future reference)

Relative to `/mnt/sfs_turbo/zyc/drivevla-w0-zyc`:

| Seed | Pretrain run dir | SFT run dir | Eval dir |
|---:|---|---|---|
| 42 | `runs/pt_dts168_i10_20261126_s42` | `runs/sft_dts168_i10_20261126_s42` | `navsim_workspace/exp/eval_dts168_i10_20261126_s42_full` |
| 43 | `runs/pt_dts168_i10_20261126_s43` | `runs/sft_dts168_i10_20261126_s43` | `navsim_workspace/exp/eval_dts168_i10_20261126_s43_full` |
| 44 | `runs/pt_dts168_i10_20261126_s44` | `runs/sft_dts168_i10_20261126_s44` | `navsim_workspace/exp/eval_dts168_i10_20261126_s44_full` |

Score CSVs, `average` row of `<eval dir>/<timestamp>/<timestamp>.csv`:

- seed 42: `2026.11.27.00.03.30/2026.11.27.00.08.37.csv`
- seed 43: `2026.11.26.23.18.15/2026.11.26.23.23.27.csv`
- seed 44: `2026.11.26.23.40.59/2026.11.26.23.46.00.csv`

Timestamps are container UTC. BF16 reference run dirs are listed in the table above. Pair-level a53
arms live under `/mnt/sfs_turbo/lmc/runs/pt_aligned_bf16_pair_s4{2,3,4}` and have no eval.

### What these numbers do and do not support

- They do support a real pretrain seed effect of 0.13 PDMS at 168 layers / interval 10 on this
  recipe, far outside the ~0.001 eval-repeat floor recorded on 11-24 and 11-26.
- They do not support any HiF8-vs-BF16 claim from a single seed: the quant cost (0.002-0.059 in
  loss) is smaller than the seed spread in either family.
- They do not make the a53 pair-level arms comparable to anything here.

### Open

1. All three seeds now have a seed-matched scene-level BF16 partner (`pt_ptlr5e5` = 42,
   `pt_bf16_s43` = 43, `pt_bf16_s44` = 44), so the seed-42 pair no longer has an open end.
2. BF16 pair-level seed 44 was run on 11-27 as `pt_bf16_pair_s44_f3d652f_20261128`; the 11-28
   section records it. The pair family still has no seed-matched holdout evaluation.
3. No seed sweep exists for 132 or 196 at interval 10 on this scene-level recipe.

Sources: chain logs `/mnt/sfs_turbo/zyc/drivevla-w0-zyc/chain_dts168_i10_20261126_s4{2,3,4}.log`,
train logs `runs/{pt,sft}_dts168_i10_20261126_s4{2,3,4}/train.log`, and the score CSVs above.
Loss tails are the mean of the last 20 logged `{'loss': ...}` values; the reported PDMS is the
`Final average score of valid results` line of each chain log.

## 2026-11-28 — data-sampling axis: pair sampling vs disjoint-2VA pairs with a log-level holdout

Four 8,000-step BF16 pretrain arms on a51-a54, all reading the same 768,000-pair pool with
`DATA_SEED=42` fixed and the model seed only permuting the order. Three run the disjoint-2VA
sampler with a log-level holdout; the fourth is the pair-sampling seed-44 arm that was still
missing from the 11-27 section, and it runs on the older tree.

This axis is orthogonal to the 11-27 section: those arms vary quantization at fixed sampling, these
vary sampling at fixed precision. Loss levels are not comparable across the two sections.

### Setup

- Data: `/mnt/sfs_turbo/zyc/official_pretrain_meta/meta/nuplan_processed_data_ndarray.pkl`,
  768,000 pairs, `DATA_SEED=42` fixes the pair set, `SEED` permutes only the order.
- 8 NPUs x mb 12 x ga 1 = gbs 96, 8,000 steps, recompute off, checkpoint every 1,000 steps with
  4,000-8,000 retained on disk.
- Holdout (a52-a54 only): log-level split, `log_fraction=0.05`, `validation_seed=20261127`,
  4,096 pairs, `eval_steps=500`, so 16 evaluations with the last one at step 8,000.
- Both families print `nuplan_pair_sampling=True`; the disjoint arms add `mode=disjoint_2va`.
  The flag alone no longer identifies the sampler, so classify arms by the `[DataSampling]` line.
- Run from lmc's workspace, in two checkouts of the same repo, both clean at launch:
  `/mnt/sfs_turbo/lmc/DriveVLA-W0` at `2060607` (a52-a54) and
  `/mnt/sfs_turbo/lmc/DriveVLA-W0-pair-f3d652f`, detached at `f3d652f` (a51). Run directories and
  the dataset pickle are absolute paths, so both checkouts write to the same `runs/` and read the
  same data under zyc's workspace.
- Launched 11-27, log timestamps 17:00:07-17:00:11 start to 22:32:05-23:23:32 finish.

### Results

| Node | Seed | Code | Sampling | Runtime | Train tail-20 | Holdout, step 8,000 |
|---|---:|---|---|---|---:|---:|
| a51 | 44 | `f3d652f` | pair-level | 5:29:54 | 1.2565 | n/a (no holdout) |
| a52 | 42 | `2060607` | disjoint 2VA + holdout | 6:10:22 | 1.2459 | 1.1824 |
| a53 | 43 | `2060607` | disjoint 2VA + holdout | 6:17:09 | 1.2627 | **1.1660** |
| a54 | 44 | `2060607` | disjoint 2VA + holdout | 6:21:32 | 1.2747 | 1.1733 |

Tail-100 training loss, same order: 1.2556 / 1.2501 / 1.2605 / 1.2694.

- Train-loss spread across the three disjoint seeds is **0.0288** (1.2459 to 1.2747); holdout spread
  is **0.0164** (1.1660 to 1.1824).
- The two orderings disagree: training loss ranks 42 < 43 < 44, holdout ranks 43 < 44 < 42. Seed 42
  has the lowest training loss and the worst holdout, the same disagreement recorded for the 11-24
  single-stage sweep. n=3, so this is a pattern to watch, not a rule.
- The pair-sampling arm has no siblings on its own tree, so the pair family still has no measurable
  seed variance here; 1.2565 falls inside the disjoint training range but comes from a different
  sampler and is not a like-for-like number.

### The interim table's "final train loss" is a whole-run mean

The table circulating for these four runs lists 1.5559 / 1.5546 / 1.5630 / 1.5694 as "final train
loss". Those values reproduce exactly as the **mean of all 8,000 logged losses**, which is dominated
by the warm-up (the first step logs ~19). They are 0.29-0.31 above the actual end-of-run values in
the table above and should not be quoted as final. Use the tail-20 or tail-100 columns.

### Two code trees, so two sets of arms

`2060607` is `f3d652f` plus `ae3a40f` (11-27 handoff), `ea79cb4` (disjoint 2VA pair matching
sampler), `9c16104` (normalize the pair subset before model-seed permutation) and `2060607` (holdout
validation). The a51 pair arm is at `f3d652f`, i.e. before any of the sampler or holdout changes,
which is why it has no holdout curve. Both trees were clean when the arms ran, so the two commit ids
are exact rather than nominal.

Consequences: the a51 arm cannot be paired with a52-a54 on any metric, and the "leakage-safe" claim
in the `2060607` commit message is the commit's own wording — the audit that would confirm it
(`tools/zyc/audit_nuplan_holdout_validation.py`) has not been run as part of this record.

### Run directories

All under `/mnt/sfs_turbo/lmc/runs`, on the shared SFS and therefore visible from a51-a54. Written by
whichever of the two checkouts launched the arm, so the pair arm's output is a sibling of the
disjoint arms' rather than in a separate tree:

| Node | Run dir | Checkpoints |
|---|---|---|
| a51 | `pt_bf16_pair_s44_f3d652f_20261128` | 4000-8000 |
| a52 | `pt_bf16_holdout_20261128_s42` | 4000-8000 |
| a53 | `pt_bf16_holdout_20261128_s43` | 4000-8000 |
| a54 | `pt_bf16_holdout_20261128_s44` | 4000-8000 |

There is no separate eval directory: the holdout loss is computed inline by the trainer and appears
as `{'eval_loss': ...}` in `train.log`.

### What these numbers do and do not support

- They do support a small but consistent seed effect on both objectives at this recipe, and they show
  the training and holdout orderings need not agree.
- They do not support any comparison between the a51 pair arm and the a52-a54 disjoint arms, nor any
  comparison against the 11-27 scene-level or HiF8 numbers.
- They do not support a claim that the holdout is leakage-free; only the audit script can settle that.

### Open

1. The pair-sampling family needs seeds 42 and 43 on `f3d652f` (or on `2060607`) before its seed
   spread can be quoted.
2. The holdout has no PDMS counterpart, so generalization here means held-out log loss only.
3. Run `tools/zyc/audit_nuplan_holdout_validation.py` to check that the held-out logs do not
   contribute training pairs.

Sources: `train.log` in each run directory above (headers record seed, sampling mode, holdout
settings and data path; the `[DataSampling]` line records `data_seed`, `model_seed`, `samples` and
`val_pairs`). Loss tails are the mean of the last 20 and last 100 logged `{'loss': ...}` values;
holdout values are the last `eval_loss` of 16.

## 2026-11-29 — disjoint-2VA BF16/HiF8 seed sweep execution snapshot

Snapshot taken at **2026-11-29 10:48 CST**; the final results were added as the jobs completed,
including BF16 seed 43 at **11:03 CST**, BF16 seed 44 at **12:26 CST**, and HiF8 seed 43 at
**13:11 CST**. `1` means completed. Paths use these roots:

- `LMC=/mnt/sfs_turbo/lmc/runs`
- `RUNS=/mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs`
- `OPS=/mnt/sfs_turbo/zyc/drivevla-w0-zyc/ops`
- `EVAL=/mnt/sfs_turbo/zyc/drivevla-w0-zyc/navsim_workspace`

| Arm | Seed | NuPlan pretrain and `train.log` | NAVSIM SFT and `train.log` | Full eval output dir | Launcher and operational log |
|---|---:|---|---|---|---|
| BF16 disjoint-2VA | 42 | 1 — `LMC/pt_bf16_holdout_20261128_s42/train.log` | 1 — `RUNS/sft_bf16pt_bf16sft_disjoint2va_20261129_s42/train.log` | Done, 12,146 scenes, PDMS 0.857166 — `EVAL/eval_bf16pt_bf16sft_disjoint2va_20261129_s42_full` | `OPS/run_a51_bf16_sft_queue_20261129.sh`; `OPS/run_a51_bf16_sft_queue_20261129.log` |
| BF16 disjoint-2VA | 43 | 1 — `LMC/pt_bf16_holdout_20261128_s43/train.log` | 1 — `RUNS/sft_bf16pt_bf16sft_disjoint2va_20261129_s43/train.log` | Done, 12,146 scenes, PDMS 0.8537496127201603 — `EVAL/eval_bf16pt_bf16sft_disjoint2va_20261129_s43_full` | SFT: `OPS/run_a51_bf16_sft_queue_20261129.sh`; moved eval: `OPS/eval_bf16_s43_on_a53_20261129.sh`; logs: `OPS/run_a51_bf16_sft_queue_20261129.log`, `OPS/eval_bf16_s43_on_a53_20261129.log` |
| BF16 disjoint-2VA | 44 | 1 — `LMC/pt_bf16_holdout_20261128_s44/train.log` | 1 — `RUNS/sft_bf16pt_bf16sft_disjoint2va_20261129_s44/train.log` | Done, 12,146 scenes, PDMS 0.8528533816859841 — `EVAL/eval_bf16pt_bf16sft_disjoint2va_20261129_s44_full` | `OPS/move_seed44_bf16_sft_to_a54_20261129.sh`; `OPS/move_seed44_bf16_sft_to_a54_20261129.log` |
| HiF8 disjoint-2VA | 42 | 1 — `RUNS/pt_dts168_i10_disjoint2va_20261129_s42/train.log` | 1 — `RUNS/sft_dts168_i10_disjoint2va_20261129_s42/train.log` | Done, 12,146 scenes, PDMS 0.857737 — `EVAL/eval_dts168_i10_disjoint2va_20261129_s42_full` | SFT: `OPS/resume_pair_hif8_sft_eval_20261129.sh 42 a52`; log: `OPS/resume_pair_hif8_sft_eval_20261129_a52.log`; eval recovery: `OPS/eval_hif8_existing_queue_a54_20261129.sh` |
| HiF8 disjoint-2VA | 43 | 1 — `RUNS/pt_dts168_i10_disjoint2va_20261129_s43/train.log` | 1 — `RUNS/sft_dts168_i10_disjoint2va_20261129_s43/train.log` | Done, 12,146 scenes, PDMS 0.7469420067510896 — `EVAL/eval_dts168_i10_disjoint2va_20261129_s43_full` | `OPS/rerun_hif8_s43_on_a53_after_bf16_eval_20261129.sh` → `OPS/resume_pair_hif8_sft_eval_20261129.sh 43 a53`; logs: `OPS/rerun_hif8_s43_on_a53_after_bf16_eval_20261129.log`, `OPS/resume_pair_hif8_sft_eval_20261129_a53.log` |
| HiF8 disjoint-2VA | 44 | 1 — `RUNS/pt_dts168_i10_disjoint2va_20261129_s44/train.log` | 1 — `RUNS/sft_dts168_i10_disjoint2va_20261129_s44/train.log` | Done, 12,146 scenes, PDMS 0.790734 — `EVAL/eval_dts168_i10_disjoint2va_20261129_s44_full` | SFT: `OPS/resume_pair_hif8_sft_eval_20261129.sh 44 a54`; log: `OPS/resume_pair_hif8_sft_eval_20261129_a54.log`; eval recovery: `OPS/eval_hif8_existing_queue_a54_20261129.sh` |

For HiF8 seed 43, the failed a52 attempt originally occupied
`RUNS/sft_dts168_i10_disjoint2va_20261129_s43/train.log`. The a53 waiter preserved it under
`RUNS/incomplete_sft_dts168_i10_disjoint2va_20261129_s43_a52_20261129_104412/`; the original path
was then recreated by the clean a53 rerun.

## 2026-11-30 — two-node 196/i200 pretrain and paired 196/168 SFT sweep (PASS)

All nine jobs completed on **a53/a54 only**. The queue started on 2026-11-29 and finished at
**2026-11-30 07:46:47 CST**.

### Recipe

- All pretrains: HiF8 DTS-196, interval 200, `disjoint_2va`, `data_seed=42`,
  model seeds 42 / 43 / 44, 8,000 steps.
- Arm A: SFT 4,000 steps with HiF8 DTS-196, interval 200, from that seed's new pretrain.
- Arm B: SFT 4,000 steps with HiF8 DTS-168, interval 10, from the same seed's new pretrain.
- All six ARM A/B evaluations are full navtest: 12,146 successful scenes each.
- Shared queue implementation: `OPS/worker_hif8_two_node_queue_20261129.sh`.
- SFT/eval implementation: `OPS/run_hif8_sft_eval_from_196pt_20261129.sh`.

### Execution matrix

This table covers only the new 2026-11-29/30 batch. The BF16 references used for comparison were
not rerun in this batch. Paths use these roots:

- `RUNS=/mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs`
- `OPS=/mnt/sfs_turbo/zyc/drivevla-w0-zyc/ops`
- `EVAL=/mnt/sfs_turbo/zyc/drivevla-w0-zyc/navsim_workspace`

| Arm | Seed | NuPlan pretrain and `train.log` | NAVSIM SFT and `train.log` | Full eval output dir | Launcher and operational log |
|---|---:|---|---|---|---|
| 196/i200 PT → 196/i200 SFT | 42 | 1 — `RUNS/pt_dts196_i200_disjoint2va_20261129_s42/train.log` (a54) | 1 — `RUNS/sft_dts196_i200_disjoint2va_20261129_s42/train.log` (a53) | Done, 12,146 scenes, PDMS 0.849062563658086 — `EVAL/eval_dts196_i200_disjoint2va_20261129_s42_full` | Queue: `OPS/worker_hif8_two_node_queue_20261129.sh`; run log: `OPS/run_dts196_i200_disjoint2va_20261129_s42_a53.log` |
| 196/i200 PT → 168/i10 SFT | 42 | 1 — `RUNS/pt_dts196_i200_disjoint2va_20261129_s42/train.log` (a54) | 1 — `RUNS/sft_dts196i200pt_dts168i10sft_disjoint2va_20261129_s42/train.log` (a53) | Done, 12,146 scenes, PDMS 0.8506379800259279 — `EVAL/eval_dts196i200pt_dts168i10sft_disjoint2va_20261129_s42_full` | Queue: `OPS/worker_hif8_two_node_queue_20261129.sh`; run log: `OPS/run_dts196i200pt_dts168i10sft_disjoint2va_20261129_s42_a53.log` |
| 196/i200 PT → 196/i200 SFT | 43 | 1 — `RUNS/pt_dts196_i200_disjoint2va_20261129_s43/train.log` (a53) | 1 — `RUNS/sft_dts196_i200_disjoint2va_20261129_s43/train.log` (a53) | Done, 12,146 scenes, PDMS 0.7809840742171176 — `EVAL/eval_dts196_i200_disjoint2va_20261129_s43_full` | Queue: `OPS/worker_hif8_two_node_queue_20261129.sh`; run log: `OPS/run_dts196_i200_disjoint2va_20261129_s43_a53.log` |
| 196/i200 PT → 168/i10 SFT | 43 | 1 — `RUNS/pt_dts196_i200_disjoint2va_20261129_s43/train.log` (a53) | 1 — `RUNS/sft_dts196i200pt_dts168i10sft_disjoint2va_20261129_s43/train.log` (a54) | Done, 12,146 scenes, PDMS 0.7747079011689364 — `EVAL/eval_dts196i200pt_dts168i10sft_disjoint2va_20261129_s43_full` | Queue: `OPS/worker_hif8_two_node_queue_20261129.sh`; run log: `OPS/run_dts196i200pt_dts168i10sft_disjoint2va_20261129_s43_a54.log` |
| 196/i200 PT → 196/i200 SFT | 44 | 1 — `RUNS/pt_dts196_i200_disjoint2va_20261129_s44/train.log` (a54) | 1 — `RUNS/sft_dts196_i200_disjoint2va_20261129_s44/train.log` (a53) | Done, 12,146 scenes, PDMS 0.7820692239789385 — `EVAL/eval_dts196_i200_disjoint2va_20261129_s44_full` | Queue: `OPS/worker_hif8_two_node_queue_20261129.sh`; run log: `OPS/run_dts196_i200_disjoint2va_20261129_s44_a53.log` |
| 196/i200 PT → 168/i10 SFT | 44 | 1 — `RUNS/pt_dts196_i200_disjoint2va_20261129_s44/train.log` (a54) | 1 — `RUNS/sft_dts196i200pt_dts168i10sft_disjoint2va_20261129_s44/train.log` (a54) | Done, 12,146 scenes, PDMS 0.7842670890078374 — `EVAL/eval_dts196i200pt_dts168i10sft_disjoint2va_20261129_s44_full` | Queue: `OPS/worker_hif8_two_node_queue_20261129.sh`; run log: `OPS/run_dts196i200pt_dts168i10sft_disjoint2va_20261129_s44_a54.log` |

Operational summary logs:

- Queue: `OPS/two_node_hif8_queue_20261129.log`
- a53 worker: `OPS/two_node_hif8_worker_a53_20261129.log`
- a54 worker: `OPS/two_node_hif8_worker_a54_20261129.log`
- Archive: `OPS/hif8_optim_state_archive_20261129.log`

### Results

| Seed | SFT recipe | PDMS | Eval JSON files |
|---:|---|---:|---:|
| 42 | DTS-196 / i200 | 0.849062563658086 | 36,438 |
| 42 | DTS-168 / i10 | 0.8506379800259279 | 36,438 |
| 43 | DTS-196 / i200 | 0.7809840742171176 | 36,438 |
| 43 | DTS-168 / i10 | 0.7747079011689364 | 36,438 |
| 44 | DTS-196 / i200 | 0.7820692239789385 | 36,438 |
| 44 | DTS-168 / i10 | 0.7842670890078374 | 36,438 |

Across seeds:

- 196/i200 mean PDMS: **0.804039**, range **0.068078**.
- 168/i10 mean PDMS: **0.803204**, range **0.075930**.
- The 168-minus-196 delta is +0.001575 at seed 42, -0.006276 at seed 43, and +0.002198
  at seed 44. The recipe ordering flips, so this seed sweep does not establish a stable
  winner between the two SFT precision recipes.

### Run directories

Relative to `RUNS=/mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs`:

| Seed | 196/i200 pretrain | 196/i200 SFT | 168/i10 SFT |
|---:|---|---|---|
| 42 | `pt_dts196_i200_disjoint2va_20261129_s42` | `sft_dts196_i200_disjoint2va_20261129_s42` | `sft_dts196i200pt_dts168i10sft_disjoint2va_20261129_s42` |
| 43 | `pt_dts196_i200_disjoint2va_20261129_s43` | `sft_dts196_i200_disjoint2va_20261129_s43` | `sft_dts196i200pt_dts168i10sft_disjoint2va_20261129_s43` |
| 44 | `pt_dts196_i200_disjoint2va_20261129_s44` | `sft_dts196_i200_disjoint2va_20261129_s44` | `sft_dts196i200pt_dts168i10sft_disjoint2va_20261129_s44` |

### Operational notes

- P42 and P43 finished pretraining successfully at 19:23 and 19:21 on 11-29, but an obsolete
  validator expected all refresh records in `train.log`; DTS only prints refresh 1-3. The
  checkpoints were validated directly, the false failed markers were cleared, and the queue
  resumed at 21:39.
- Intermediate DeepSpeed optimizer states were moved off SFS to a53 local disk and linked back,
  preserving checkpoint contents while keeping the shared filesystem available. No completed
  checkpoint, JSON, score, or evaluation output was deleted.
- Final queue state contains `done_P42`, `done_P43`, `done_P44`, and all six `done_S*` markers,
  plus `ALL_DONE`.

## 2026-11-30/12-01 — MBS1 CTS and the DTS-196/i200 order-vs-weights ablation, four nodes (PASS)

Nine nuPlan pretrain arms on a51-a54, armed at **01:00 CST** and finished at **06:53 CST**. This
batch is **pretrain only**: no SFT, no navtest evaluation, so nothing here carries a PDMS number.

`a51`/`a52` were fully held by other tenants' jobs before the start; the queue clears holders by PID
(`TERM`, then `KILL` survivors) and never touches a container.

### Recipe

- All arms: `disjoint_2va`, `data_seed=42`, `model_seed` and pair-order seed as listed, `ignore
  lm_head` → **196 Linear quantized**, `GC=False`, `LOGSTEP=1`.
- **A** = CTS, `mb 1 × 8 = gbs 8`. **B, C** = HiF8 DTS-196 interval 200, `mb 12 × 8 = gbs 96`.
- Every arm trains **4,000 steps with `max_steps=8000` plus `STOP_AT_STEP=4000`**, so the cosine
  denominator and the 400-step warmup stay the 8k arm's (see "Why the arms are written this way").
- Checkpoints: `save_strategy=steps`, `save_steps=1000` → `checkpoint-1000/2000/3000/4000`,
  weights plus optimizer state, `save_total_limit=5`.
- Launcher: `tools/zyc/arm_night_20261130.sh <node>`; one process per node, plans read from a single
  array so the logged `plan:` line cannot drift from what runs.

### Execution matrix

Paths use these roots: `RUNS=/mnt/sfs_turbo/lmc/runs/night_20261130`,
`LMC=/mnt/sfs_turbo/lmc/runs`, `ZRUNS=/mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs`,
`OPS=/mnt/sfs_turbo/lmc/ops_night_20261130`.

| Arm | Node | seed / order | Batch | Wall | Final-batch loss / grad_norm (step 4,000) | Run dir |
|---|---|---:|---|---:|---|---|
| CTS | a53 | 42 / 42 | gbs 8 | 1h03 | 1.1668 / 5.71 | `pt_cts_mb1_2va_20261130_s42` |
| CTS | a53 | 43 / 43 | gbs 8 | 1h02 | 1.7589 / 6.99 | `pt_cts_mb1_2va_20261130_s43` |
| CTS | a54 | 44 / 44 | gbs 8 | 1h02 | 0.9102 / 5.67 | `pt_cts_mb1_2va_20261130_s44` |
| DTS-196 i200 | a51 | 43 / 42 | gbs 96 | 2h55 | 1.6551 / 2.37 | `pt_dts196_i200_abl_20261130_s43_o42` |
| DTS-196 i200 | a51 | 42 / 43 | gbs 96 | 2h56 | 1.5226 / 2.36 | `pt_dts196_i200_abl_20261130_s42_o43` |
| DTS-196 i200 | a52 | 44 / 42 | gbs 96 | 2h56 | 1.5316 / 2.30 | `pt_dts196_i200_abl_20261130_s44_o42` |
| DTS-196 i200 | a52 | 42 / 44 | gbs 96 | 2h56 | 1.4843 / 2.32 | `pt_dts196_i200_abl_20261130_s42_o44` |
| DTS-196 i200 + probes | a53 | 43 / 43 | gbs 96 | 2h59 | 1.6511 / 2.33 | `pt_dts196_i200_probe_20261130_s43` |
| DTS-196 i200 + probes | a54 | 44 / 44 | gbs 96 | 2h54 | 1.3934 / 2.33 | `pt_dts196_i200_probe_20261130_s44` |

All nine: `TRAIN_EXIT=0`, 4,000 steps, `量化 196 个 Linear`, checkpoints 1000-4000, and pair budget
exactly as intended — **64,000** for the CTS arms (4,000 × gbs 8) and **768,000** for arms B and C.

### Ablation design and the reference cell

End-EMA (alpha 0.99) at step 4,000 in each cell; figure
`visualizations/loss-trajectories/ablation-order-weights.png`.

| | order 42 | order 43 | order 44 |
|---|---|---|---|
| weights 42 | (42,42) · **1.4093** — reused, not rerun | (42,43) · **1.4071** — a51 | (42,44) · **1.5109** — a52 |
| weights 43 | (43,42) · **1.5046** — a51 | (43,43) · **1.4986** = `probe_s43` | — |
| weights 44 | (44,42) · **1.5051** — a52 | — | (44,44) · **1.5085** = `probe_s44` |

Spread across each axis of the grid: **weights 0.0957**, **order 0.1038**, **diagonal 0.0992**
nats. The two knobs move the 4k-step loss by the same amount, so neither dominates; the pattern is
"every cell involving 44 sits at ~1.50-1.51, (42,42) and (42,43) at ~1.41, and (43,*) at ~1.50",
which does not separate into a clean weights term plus an order term at two seeds per axis.

- "Weights" is `--seed` only: `set_reproducibility` runs before the model is built, dropout is
  removed, determinism is on.
- "Order" is `--pair_order_seed`, which changes only `randperm(num_pair_samples)`, never the pair set.
- The (42,42) cell is `ZRUNS/pt_dts196_i200_disjoint2va_20261129_s42` (8k, 196 Linear, i200); its
  first 4,000 steps are the cell, which the prefix test below verifies rather than assumes.

### Why the arms are written this way (both changes are in the repo)

1. **`NUPLAN_PAIR_SAMPLES` pins the pair budget.** The budget is `max_steps × gbs` and the order is
   `randperm(num_pair_samples)`, so a 4k arm otherwise draws 384,000 pairs and reshuffles the whole
   stream. Measured with `tools/zyc/audit_nuplan_pair_sampling.py`, same seeds: the 768,000 set starts
   `1464916, 418769, 2408965, …` and the 384,000 set `1464916, 314641, 2265227, …` — identical only
   at the first sample; `order_sha256` `93c35291…` vs `a4d97841…`. Pinning to 768,000 makes the 4k
   arms consume the 8k arm's exact prefix.
2. **`STOP_AT_STEP` decouples steps from the LR horizon.** `cosine_with_min_lr` is parameterised by
   `max_steps` and `warmup_steps` is a fixed 400, so a 4k arm would train at a 2× compressed schedule
   (mean LR 0.509 of peak vs 0.805; at step 3,000 0.195 vs 0.743). With `max_steps=8000` +
   `STOP_AT_STEP=4000` the LR at every step equals the 8k arm's, and the callback ordering in
   `reference/transformers/.../trainer.py` (on_step_end 2753 → save 2754 → break 2770) means the
   stopping step still writes its checkpoint.

### Verification runs

| Run | Steps | Result |
|---|---:|---|
| `LMC/smoke_hif8_layer` | 4 | probe CSV end-to-end under HiF8-DTS: 168 layers × 2 roles per step |
| pin check | 2 | `[DataSampling] pair budget PINNED by NUPLAN_PAIR_SAMPLES=768000` reaches the dataset |
| stop check | 2 | stops after step 2 **and** `checkpoint-2` exists → the save is not preempted |
| `LMC/prefix_warmup_20261130_s43` | 500 | vs `ZRUNS/pt_dts196_i200_disjoint2va_20261129_s43`: **500/500 exact, max abs Δloss = 0.0** |

The 500-step prefix is the load-bearing one: it shows the 4k recipe reproduces the 11-29 arm's first
500 steps bit-for-bit at the log's 4-decimal precision, i.e. same data order, same init, same LR.

### Probe artefacts (arms C)

`probe.csv` 2,880 rows; `layer.csv` 14.7 MB covering steps **2,000-4,000** (every 25 steps, plus the
dense window 2,000-2,200, roles `g` and `w`); `dw.csv`, `elem.csv`, `struct.csv` present.
`coh.csv` is **absent** on both: `hif8_coh` needs `hif8_grid.json`, which is not on these nodes.

### What these numbers do and do not support

- They do support that the ablation grid is complete and that every cell ran the intended data
  stream, budget and schedule — the per-arm assertions (196 Linear, exact samples, exact steps) and
  the 500-step prefix are the evidence.
- They do **not** support any accuracy comparison: these are 4k-step pretrains with no SFT and no
  evaluation. The final-batch losses in the table are single-step values, not converged losses.
- On the ablation the numbers support a *magnitude* claim only: weights and order each move the
  4k-step end-EMA by ~0.10 nats, comparable to each other and to the diagonal. They do not support
  a direction or a variance decomposition — 5 cells, two of which are shared, cannot separate the
  two terms, and the (42,44) cell breaks the "seed 42 is low" reading.
- The CTS arms are `gbs 8` while everything else is `gbs 96`, so their loss level is not comparable
  across recipes. Among the three CTS seeds the end-EMA (alpha 0.99) at step 4,000 is 1.7060 /
  1.7029 / 1.6622 — spread **0.0438 nats**, with the curves overlapping through the 2,500-4,000 tail
  (`visualizations/loss-trajectories/cts-mb1-seed-families.png`). The much wider spread in the
  table's final-batch column (0.9102-1.7589) is single-batch noise, not a seed effect.
- They do not support "a resumed 4k arm equals the 8k arm": the DTS scale state is deliberately not
  checkpointed (`ScalePoint` holds plain attributes, not buffers), so a resume re-seeds scales and
  restarts the interval-200 clock while the CTS arms have no such state.

### BF16 mb1 control trio (recorded 2026-12-07; not part of the nine-arm batch)

The 12-01 noon queue (`tools/zyc/arm_bf16_mb1_20261201.sh`, a53/a54, 12:10) ran the BF16 control for
the three CTS mb1 arms above. Same recipe keys — `disjoint_2va`, `DATA_SEED=42`, `ORDER_SEED=SEED`,
`mb 1 × 8 = gbs 8`, 4,000 steps of `max_steps=8000` + `STOP_AT_STEP=4000`, `GC=False` — with `HIF8=off`.
All three: `TRAIN_EXIT=0`, 4,000 logged steps.

Run dirs: `LMC/bf16mb1_20261201/pt_bf16_mb1_2va_20261201_s{42,43,44}`. The handoff previously carried
only the CTS trio, which is why this control went unrecorded.

End-EMA (alpha 0.99) at step 4,000:

| seed | BF16 mb1 | CTS mb1 | CTS − BF16 |
|---:|---:|---:|---:|
| 42 | 1.7080 | 1.7060 | +0.0020 |
| 43 | 1.7022 | 1.7029 | −0.0007 |
| 44 | 1.6626 | 1.6622 | +0.0004 |
| spread | **0.0454** | **0.0438** | — |

At gbs 8 the two precisions coincide within 0.002 nats on every seed, share the same seed ordering
(42 high, 44 low), and have the same seed spread (0.044-0.045). This is the first n=3 evidence that
CTS ≡ BF16 at micro-batch 1.

- Supports: at gbs 8 the seed sensitivity is precision-independent, and the CTS-BF16 gap is <=0.002
  nats at all three seeds.
- Does not support "mb1 is stable" in an absolute sense: 0.045 nats is ~2.6 %, not zero, and it is
  the same spread in both precisions.
- Confound: the mb1 arms see 4,000 x 8 = 32,000 pairs against 384,000 at gbs 96, so this does not
  isolate per-tensor scale pooling from batch size and coverage. `ORDER_SEED=SEED` keeps init and
  order coupled, as in every BF16 pretrain arm on record.

### Operational notes

- `npu-smi 25.1.rc3.1` does **not** list processes in its main table; PIDs only appear under
  `npu-smi info -t proc-mem -i N`. The holder-kill and occupancy checks were rewritten accordingly
  (occupancy = cards with HBM above 8 GB; idle baseline ~4.8 GB). The inherited main-table parser
  returned an empty set and would have started arms on cards holding ~86 GB.
- Before the 01:00 start, a51 (97 GB) and a52 (98 GB) and a54 (98 GB) were fully held by other
  tenants' containers; the kill cleared them and all four nodes ran to completion.
- The queue was re-planned during the evening by hand; the plan actually executed is the `plan:` line
  in each `OPS/<node>.log`.

Sources: `train.log` in each run directory (headers record seed, order seed, sampling mode and HiF8
recipe; `[DataSampling]` records `data_seed`, `model_seed`, `samples`); `OPS/<node>.log` for the
arm-by-arm validation lines; `OPS/FINAL_AUDIT.txt` and `OPS/MONITOR.md` for the closing audit.

## 2026-12-02 — CTS-196 mb12 order ablation on disjoint_2va, four nodes (PASS)

Seven nuPlan 2VA pretrain arms on a51-a54, armed at **01:00 CST** and finished at **06:52 CST**. This
batch is **pretrain only**: no SFT, no navtest evaluation, so nothing here carries a PDMS number.

The grid is the CTS control of the 11-30/12-01 DTS-196 i200 ablation: same seven cells, same pair set,
same budget, same schedule; the only change is `HIF8=cts` instead of `HIF8=dts interval=200`.
`a51`/`a52` were fully held by other tenants' jobs before the start; the queue clears holders by PID
(`TERM`, then `KILL` survivors) and never touches a container.

### Recipe

- All arms: `disjoint_2va`, `data_seed=42` (**one pair set for all seven**), `SEED` x `ORDER_SEED` as
  listed, `ignore lm_head` -> **196 Linear quantized** (301 in bf16), `GC=False`, `LOGSTEP=1`.
- `mb 12 x 8 = gbs 96`, `STEPS=8000` plus `STOP_AT_STEP=4000`: 4,000 steps on the 8k cosine, so the LR
  at every step equals the 8k arm's (see "Why the arms are written this way" in the 11-30 section).
- Pair budget pinned to **768,000**; a 4k arm consumes 384,000 draws, i.e. the first half of the 8k
  stream. `ORDER_SEED` only permutes `randperm(num_pair_samples)`; it never changes the pair set.
- Checkpoints: `save_strategy=steps`, `save_steps=1000` -> `checkpoint-1000/2000/3000/4000`, weights
  plus DeepSpeed optimizer state (8 ZeRO shards), `scheduler.pt` and `rng_state_*.pth`. `save_total_limit`
  is 5, so all four survive.
- Probes on for every arm: `probe.csv` (every 25 steps, 6 modules, rank 0), `layer.csv` (steps
  2,000-4,000, every 25, window 200, roles `g,w`), `elem.csv` (10), `struct.csv` (50), `dw.csv`.
  `coh.csv` is absent on every arm: `hif8_coh` needs `hif8_grid.json`, which is not on these nodes
  (same as the 11-30 probe arms).
- Launcher: `tools/zyc/arm_cts_mb12_order_20261202.sh <a51|a52|a53|a54>`, one process per node, plans
  read from a single array so the logged `plan:` line cannot drift from what runs.

### Execution matrix

Paths use these roots: `RUNS=/mnt/sfs_turbo/lmc/runs/cts_mb12_20261202`,
`OPS=/mnt/sfs_turbo/lmc/ops_cts_mb12_20261202`.

| Node | model / order | Batch | Window (CST) | Wall | Final-batch loss / grad_norm (step 4,000) | End-EMA (alpha 0.99) | Run dir |
|---|---|---:|---|---:|---|---:|---|
| a51 | 42 / 42 | gbs 96 | 01:00:18 - 03:58:32 | 2h58 | 1.6213 / 2.31 | 1.5012 | `pt_cts196_mb12_ds42_s42_o42` |
| a51 | 42 / 43 | gbs 96 | 03:58:42 - 06:52:07 | 2h53 | 1.5261 / 2.44 | 1.4034 | `pt_cts196_mb12_ds42_s42_o43` |
| a52 | 42 / 44 | gbs 96 | 01:00:14 - 03:57:18 | 2h57 | 1.4055 / 2.36 | 1.4165 | `pt_cts196_mb12_ds42_s42_o44` |
| a52 | 43 / 42 | gbs 96 | 03:57:28 - 06:52:25 | 2h55 | 1.5863 / 2.37 | 1.4458 | `pt_cts196_mb12_ds42_s43_o42` |
| a53 | 43 / 43 | gbs 96 | 01:00:19 - 03:58:30 | 2h58 | 1.6694 / 2.30 | 1.5077 | `pt_cts196_mb12_ds42_s43_o43` |
| a53 | 44 / 42 | gbs 96 | 03:58:39 - 06:50:18 | 2h52 | 1.4237 / 2.34 | 1.4168 | `pt_cts196_mb12_ds42_s44_o42` |
| a54 | 44 / 44 | gbs 96 | 01:00:24 - 03:56:12 | 2h56 | 1.3852 / 2.34 | 1.5078 | `pt_cts196_mb12_ds42_s44_o44` |

All seven: `TRAIN_EXIT=0`, 4,000 steps, `量化 196 个 Linear`, `samples=768000`, `checkpoint-4000` with
`global_step 4000`, `probe.csv` 2,880 data rows, `layer.csv` ~12.7 MB, root safetensors present.
Batch wall 5 h 52 m. Two arms per node on a51-a53, one on a54, which then idles (the flattest split of
seven arms over four nodes).

### Grid

End-EMA (alpha 0.99) at step 4,000 in each cell:

| | order 42 | order 43 | order 44 |
|---|---|---|---|
| weights 42 | (42,42) **1.5012** | (42,43) **1.4034** | (42,44) **1.4165** |
| weights 43 | (43,42) **1.4458** | (43,43) **1.5077** | — |
| weights 44 | (44,42) **1.4168** | — | (44,44) **1.5078** |

Spread across the grid: overall **0.1044** nats (1.4034 - 1.5078). Per axis: order at weights 42,
0.0978; weights at order 42, 0.0844; diagonal, 0.0066.

### Checkpointing and resume

- Every arm wrote `checkpoint-1000/2000/3000/4000` (46 GB each, 189 GB per arm) with the full ZeRO-1
  optimizer state, `scheduler.pt` and eight `rng_state_*.pth`, so a crashed arm resumes exactly.
- `utils/train_qwen_vla.py:751` chooses `trainer.train(resume_from_checkpoint=True)` whenever
  `checkpoint-*` exists, and the queue moves the failed attempt's `train.log` to `.attempt-<ts>` before
  relaunching, so the resume does not overwrite the evidence.
- Resume was verified end to end before the batch on an idle node: 2 steps -> `checkpoint-1`,
  `checkpoint-2`; relaunch logged `Checkpoint found, resuming training...` and finished at
  `global_step 4` with `checkpoint-3/4` and `TRAIN_EXIT=0`.
- CTS keeps no cross-step scale state (unlike DTS, whose `ScalePoint` is not checkpointed), so a CTS
  resume is exact.
- `save_total_limit` is 5 and a 4k arm emits four checkpoints, so the final one is always retained.

### What these numbers do and do not support

- They do support that the seven-cell grid ran as specified: one pair set (`data_seed=42`), the intended
  order seed per cell, the intended budget (384,000 draws from a 768,000 pinned set), 4,000 steps on the
  8k LR horizon, and 196 Linear quantized in every arm. The per-arm assertions in `OPS/<node>.log` and
  the `[DataSampling]` line in each `train.log` are the evidence.
- They do **not** support any accuracy comparison: pretrain-only, no SFT and no evaluation.
- On the grid the numbers support a *magnitude* claim only. Order moves the 4k end-EMA by ~0.10 nats at
  fixed weights and weights move it by ~0.08 at fixed order, while the diagonal itself spans only 0.007;
  the pattern is "every cell involving order 43 or 44 at weights 43/44 sits at ~1.50-1.51, (42,43) sits
  lowest at 1.4034", which does not decompose into a clean weights term plus an order term.
- They do not support a comparison against the 11-30 DTS-196 i200 grid as a loss delta alone: the
  precision differs, and that section's own end-EMAs (1.4071-1.5109) sit in the same band. The useful
  contrast is per cell (CTS vs DTS at the same seed pair), and it needs both batches' checkpoints in an
  SFT+eval to mean anything.
- They do not support "a resumed 4k arm equals the 8k arm": the arms are 4k by construction, and the
  prefix property is inherited from the pinned budget, not measured here.

### Operational notes

- At 01:00 each node TERM'd then KILLed the 8 PIDs holding its NPUs (the exact lists are in
  `OPS/<node>.log`, `cleanup round=1`; they are not contiguous, e.g. a54 skips 726204), confirmed
  `NPUs cleared after round=1`, and never touched a container.
- No arm failed and no retry was used; no `<node>_NEEDS_ATTENTION` marker was written.
- a53 finished its second arm at 06:50 and a51/a52 at 06:52; the queue's `COMPLETE node=<n> (all arms)`
  line is present on all four nodes.
- Disk: 189 GB per arm (4 checkpoints plus the root model), ~1.3 TB for the batch, against 6.2 TB free.
- Monitoring ran every 30 min, including the pre-start window; one status read used a malformed path
  (`..._s<seed>` instead of `..._s42`) and reported `steps=0` for three running arms. That was a
  monitor-command bug, not a training fault: the next read with the correct paths showed 1,239-1,271
  steps and `checkpoint-1000` on all three.

Sources: `train.log` in each run directory above (header records seed, order seed, sampling mode,
budget and probe settings; `[DataSampling]` records `data_seed`, `model_seed`, `samples`);
`OPS/<node>.log` for the 01:00 cleanup PIDs, the per-arm `exit=/quant196=/samples=` validation lines and
the `COMPLETE` markers; `checkpoint-4000/trainer_state.json` for `global_step 4000`; `probe.csv`,
`layer.csv`, `elem.csv`, `struct.csv`, `dw.csv` for the probe artefacts.


## 2026-12-03 — BF16 mb12 matched 4k reference and the per-sample shared-scale probe (pretrain only, no eval)

Two deliverables today, and the first one changes the premise of the second.

1. The three **BF16 mb12 4k arms** that the 12-02 CTS grid never had a matched reference for.
2. The plan's **P1 cross-rank amax probe** and **P2b per-sample shared-scale probe**, run on the
   matched CTS/BF16 step-4000 checkpoints.

Pretrain only: no SFT, no navtest, no PDMS. Every number below is 4,000 steps of nuPlan 2VA on the
8k cosine (gbs 96, mb 12, `disjoint_2va`, `data_seed=42`, 768,000 pinned pairs), with the pair set
and order seed equal on both sides of every comparison.

### The matched BF16 re-run removes most of the "CTS gap"

End-EMA (alpha 0.99, `E_1 = L_1`) at step 4,000, same data, same seed pair, only the precision differs:

| seed / order | BF16 12-03 (`holdout=0`) | CTS 12-02 (`holdout=0`) | CTS − BF16 |
|---|---:|---:|---:|
| 42 / 42 | **1.5014** | **1.5012** | −0.0002 |
| 43 / 43 | **1.4103** | **1.5077** | +0.0974 |
| 44 / 44 | **1.5139** | **1.5078** | −0.0061 |

This is the comparison the 12-02 section could not make. The plan's `+7.35 %` at seed 42 came from
comparing the 12-02 CTS arm against the **11-28** BF16 arms, and those two generations do not share
data: the 11-28 arms ran `holdout_validation=True` (5 % log holdout, `val_pairs=4096`, eval every 500),
the 12-02/12-03 arms run `holdout_validation=False`. Recomputing the 11-28 logs with the same EMA
script reproduces the plan's numbers exactly (1.3984 / 1.4016 / 1.4235), so the difference is the
holdout, not the arithmetic: **the seed-42 gap was a cross-generation comparison**, and at matched
data it is zero within 0.0002 nats. Seed 44 is also zero (−0.006). Only seed 43 shows a real +0.097
nats, and there BF16 is the outlier: 1.4103 is 0.09-0.10 below the other two BF16 arms, while the three
CTS arms sit in a 0.006 band.

### Probe setup (applies to Q1-Q3 below)

- **P1** — 200 steps of CTS-4000 s42_o42 and of DTS-196 i200 `s42_o43`
  (`runs/night_20261130/pt_dts196_i200_abl_20261130_s42_o43/checkpoint-4000`); `hif8_probe` expanded
  `{rank}` and added a `rank` column, `HIF8_PROBE_RANK=-1` → 8 ranks in one file. 28,800 rows each,
  aggregated to 3,600 `(call, label, role)` rows with min/max amax across ranks.
- **P2b** — `models/quant/shared_scale_probe.py`, attached before the Trainer wraps the model
  (`utils/train_qwen_vla.py:539`) by `VLA_SHARED_SCALE_PROBE`. For each hooked Linear it captures the
  layer **input** (`role=x`) and **grad_output** (`role=g`), splits `[B,L,H]` into 12 samples, and
  writes `amax_all, amax_valid, Ab, R, top1, e_input, e_output` per sample under three recipes:
  `shared` = `Ab/dst_max`, `sample` = `a_i/dst_max`, `token` = `row_amax/dst_max`, with
  `dst_max=15` forward and `224` backward. Error is `e_input = ||q−x||/||x||` and
  `e_output = ||W(q−x)||/||Wx||` on at most 256 valid tokens per sample. `R_i = Ab/a_i`.
- 5 steps, 12 samples, rank 0, layers **0/7/14/21/27** × `q_proj`/`o_proj`/`mlp.down_proj` → 15
  positions × 2 roles × 3 recipes × 60 samples = **5,400 rows** per run.
- Batch conditions: `mixed` = 12 distinct logs (the real pair set, `nuplan_processed_data_ndarray.pkl`);
  `same_log` = 12 distinct segments of one log; `same_segment` = 12 truncated copies of one 200-frame
  segment (`2021.05.12.19.36.12_veh-35_00005_00204_seg_000`) so all 480 pair draws come from one entry.
  Segment/log IDs for the two synthetic conditions are in `runs/probe_pickles_20261203/meta.json`.
- Runs: CTS-4000 and BF16-4000 for `mixed`/`same_segment`/`same_log` at seed 42, plus `mixed` at seeds
  43/44 for both precisions — 10 runs, all `TRAIN_EXIT=0`, 5,400 rows, `runs/probe_20261203/p2b_*`.

### Q1 — samples from one data entry: activations are near-constant, gradients are not

Spread of per-sample amax within a batch, pooled over 60 samples, in binades (`log2 max/min`):

| layer | q_proj | o_proj | down_proj |
|---|---:|---:|---:|
| 0 | 0.12 | **0.00** | 0.32 |
| 7 | 0.03 | 0.29 | 0.01 |
| 14 | 0.28 | 0.01 | 0.01 |
| 21 | 0.03 | 0.46 | **0.94** |
| 27 | 0.11 | 0.44 | 0.59 |

Gradients over the same samples: **1.90–5.09 binades** per cell (per-batch median 1.41–3.74).

The activation tightness is not "small spread around a mean", it is **discreteness**: 7 of the 15 cells
take only 1-4 distinct values in 60 samples. `layer 0 o_proj` is 1.75 in all 60; `layer 0 q_proj` is
3.828125 in 57 and 4.15625 in 3; `layer 14 o_proj` is 152 in 48. The per-tensor amax is pinned by a few
fixed extreme elements, so the sample set rarely moves it. Gradients are continuous (45-57 distinct
values per 60), because each window contributes a different amount of supervised signal.

Within-batch `R` for activations: layers 0/7/14 never exceed **1.25** (0 of 180 sample-cells above 1.3);
layer 21 reaches 1.92 (8.3 % above 1.3), layer 27 1.42 (4.4 %). For gradients: 81 % of samples are above
R=1.3, 55 % above 2, 20 % above 4 — inside a single segment.

Cost, pairing `shared` against `sample` per sample: activations +0.00 to +0.10 pp (worst cell
`layer 14 q_proj`, +0.10 mean / +0.40 worst single sample), and **negative for every gradient cell**
(−0.34 to −1.03 pp mean), with 2-25 % of gradient samples worse (worst single +2.47 pp, a near-zero
gradient).

### Q2 — across segments, logs and scenes

Same table, `mixed` (12 logs) and `same_log` (12 segments, one log), for contrast:

- Activations: `mixed` 0.00–2.13 binades (worst `layer 21 down_proj`), `same_log` 0.00–1.90. Median
  batch spread 0.24 binade, p90 1.11 — so scene mixing doubles the median but most batches stay tight.
- Gradients: `mixed` 5.63–10.72 binades, `same_log` 5.71–12.97. Median batch spread 7.44 binades, and
  the range is set by the near-zero-gradient samples (amax down to ~1e-7) that appear once the pool is
  wider than one segment.
- Cross-rank (the unit that actually shares a scale under `HIF8_CTS_SYNC=0`): 8-rank max/min amax is
  **0.20 binade median for activations** (p90 0.36, p99 0.98) and **1.00 binade for gradients**
  (p90 1.64, p99 2.22) on CTS; DTS at i200 is the same (0.20 / 1.07). Rank-to-rank spread is smaller
  than batch-to-batch spread.

### Q3 — does one shared scale inflate the error of low-amax samples?

Mean `e_output` (%), 5 layers × 3 modules × 5 steps × 12 samples:

| weights | batch | role | shared | per-sample | per-token |
|---|---|---|---:|---:|---:|
| BF16-4000 s42 | mixed | x | 2.310 | 2.262 | **1.898** |
| BF16-4000 s42 | mixed | g | **3.676** | 4.207 | 4.821 |
| CTS-4000 s42 | mixed | x | 2.297 | 2.264 | 1.875 |
| CTS-4000 s42 | mixed | g | **3.687** | 4.242 | 4.845 |
| CTS-4000 s42 | same-segment | x | 2.285 | 2.267 | 1.886 |
| CTS-4000 s42 | same-segment | g | **3.756** | 4.430 | 4.857 |
| CTS-4000 s42 | same-log | x | 2.295 | 2.265 | 1.873 |
| CTS-4000 s42 | same-log | g | **3.676** | 4.226 | 4.835 |
| CTS-4000 s43 | mixed | x / g | 2.386 / 3.742 | 2.345 / 4.117 | 1.912 / 4.827 |
| CTS-4000 s44 | mixed | x / g | 2.358 / 3.641 | 2.313 / 4.297 | 1.940 / 4.815 |

- **Activations:** sharing costs ~0.05 pp against per-sample and ~0.4 pp against per-token. The penalty
  grows with `log2 R` as H1 predicted (+0.02 pp at R≤1.5 → +0.25 pp at 2<R≤4, `corr=0.5-0.7`), but the
  absolute size is negligible.
- **Gradients:** sharing is **better** than per-sample by 0.3-1.4 pp across the range up to R≈256
  (0.5 pp on the five-layer mean); per-token is worst. Direction is monotone in the scale (shared > sample > token in error,
  i.e. smaller code values are more accurate at `dst_max=224`), which is consistent with the format
  taper that also motivates `dst_max=15` forward. Only the extreme tail reverses: for R>256
  (49/900 samples, 5 %), shared costs +0.71 pp, and those samples have amax ~1e-6, two orders below
  the batch.
- CTS-4000 and BF16-4000 weights give the same errors to within 0.02 pp, so this is a property of the
  recipe, not of the trained weights.

**Correction to the 12-03 interim report.** The table quoted earlier as "mean over five layers"
(1.658 / 1.606 / 1.430 for x) is **layer 27 only**. The five-layer means are 2.297 / 2.264 / 1.875
for CTS-4000 x, and 3.687 / 4.242 / 4.845 for g.

### What these numbers do and do not support

- They support that the three BF16 mb12 arms ran the intended recipe (4 checkpoints each, 4,000 steps,
  `samples=768000`, `holdout=0`, one quantisation-free arm per seed) and that the 11-28 BF16 numbers
  were produced with a log holdout, which is why they do not compare to the 12-02 CTS grid.
- They support, at matched data, that **the shared scale is not what separates CTS from BF16**: the
  measured activation penalty is 0.05 pp and the gradient penalty is negative, against a 0.1 nat loss
  difference at seed 43 and none at 42/44.
- They support the mechanism claims for the probe itself: activation amax is pinned by a few discrete
  extremes (7 of 15 cells take ≤4 distinct values in 60 samples), gradient amax is per-window
  (45-57 distinct values, 5-7 binades even within one segment), and the shared-scale cost is small
  until the near-zero-gradient tail.
- They do **not** support "shared scale causes a CTS accuracy gap": magnitude is 0.1 pp in output
  space, the sign is wrong for gradients, and the matched loss difference at seed 42/44 is zero.
- They do **not** support that the R>256 samples are harmless for the update: relative error is +0.7 pp
  on them, and `dW` / fixed-weight loss in nats were not measured.
- They do **not** generalise Q1 beyond one segment: `same_segment` is one entry, 60 sample-cells, one
  rank, 5 steps, and the winner positions (`layer 21 down_proj`, `layer 27 down_proj`) move between the
  CTS and BF16 checkpoints by ±0.5 binade.
- They do not carry any accuracy claim: pretrain loss only.

### Open

- **Seed 43 is the only nonzero matched delta** (+0.097 nats). Decide whether it is BF16 seed variance
  (that arm is 0.10 below its siblings) or a real CTS effect, e.g. rerun BF16 s43 with a different
  `ORDER_SEED`, or add the per-token arm at s43.
- **Q1 generalisation**: rerun `same_segment` on 4-6 segments from different logs (highway,
  intersection, night); ~3-5 min per segment on one card plus a pickle build.
- **Sample identity**: `sample_meta` (`data_qwen_vla.py:1477-1490`, `dataset_idx, pair_idx,
  source_scene_idx, segment_id, log, cur_idx, pre_idx`) and the collator JSONL
  (`VLA_SAMPLE_LOG`, `1614-1637`) exist but were **not enabled** on these runs, so the `mixed` batches
  have no per-sample IDs. A 5-step replay with `VLA_SAMPLE_LOG` set gives them; the sampler is
  deterministic (`DATA_SEED=42`, `ORDER_SEED=42`).
- **The remaining link to loss**: fixed-weight `L_bf16` vs `L_shared` vs `L_token` in nats, and
  `||dW−dW_bf16||/||dW_bf16||`, on the same batches. Without those, P2 stops at output-space error.

### Operational notes

- a54 main chain (23:30-02:54): P1 CTS 200 steps 23:30-23:41 (28,800 rows); P1-DTS failed
  (`HcclAllreduce error code 11`, 84 rows) and was retried later as `p1b_dts`
  (02:55-03:07, 28,800 rows, exit 0); `p2_cts42_mixed` failed on `HcclBroadcast error code 15`
  (0 rows) and was retried by the 02:40 recover chain; `same_segment`/`same_log` completed on the
  first attempt. Both failures are the known transient HCCL start-up class; the retries used a fresh
  HCCL range and succeeded.
- a54 then trained BF16 s42 (23:47-02:36, `checkpoint-4000`) and immediately probed it
  (`mixed`/`same_segment`/`same_log`, 02:36-02:54).
- a51 BF16 s43 and a52 BF16 s44 armed 01:30 and finished 06:28 / 06:29 (`TRAIN_EXIT=0`,
  `samples=768000`, `checkpoint-4000`); their `mixed` probes ran 06:29-06:33 after the checkpoints
  landed. a53 stayed spare.
- No `NEEDS_ATTENTION` marker, no retry of a training arm, all NPUs released, HBM back to ~4.8 GB.
- Probes on a54 serialise one card each (~90 s per 5-step run including checkpoint load); the probes
  write `scale.csv` incrementally, so a killed run leaves a partial file with a header.

Sources: `runs/bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s{42,43,44}_o{42,43,44}/train.log`
(`[DataSampling] holdout_validation=False`, `samples=768000`) and `checkpoint-4000`;
`runs/pt_bf16_holdout_20261128_s{42,43,44}/train.log` (`holdout_validation=True`) for the 11-28
comparison; `runs/probe_20261203/p2b_*/scale.csv` (5,400 rows each) and `summary_p2b_all.csv`;
`runs/probe_20261203/rank_spread_{cts42,dts42}.csv`; `runs/probe_pickles_20261203/meta.json`;
`models/quant/shared_scale_probe.py`; `tools/zyc/arm_a54_probe_20261203.sh`,
`tools/zyc/arm_recover_20261203.sh`, `tools/zyc/arm_optional_43_44.sh`,
`tools/zyc/arm_bf16_mb12_20261203.sh`, `tools/zyc/make_probe_pickles.py`,
`tools/zyc/analyze_shared_scale.py`; `ops_probe_20261203/{a54.log,recover.log,optional.log}` and
`ops_bf16mb12_20261203/{a51,a52}.log` for exit codes and windows.

## 2026-12-04/05 — nine-arm 8k nuPlan pretrain: six resumes and the first CTS holdout-ON trio (PASS)

All nine jobs completed on **a51/a52/a53 only** (a54 was reserved by another tenant and never
touched). The queue armed at 2026-12-04 22:30 CST and finished at **2026-12-05 13:40:56 CST**.
Pretrain only: no SFT, no navtest, no PDMS. Every arm ended `TRAIN_EXIT=0`, `samples=768000`,
`checkpoint-8000` on disk with full DeepSpeed optimizer state, and two final `model-*.safetensors`
shards.

### Recipe

- Six resume arms continue the 12-02/12-03 `disjoint_2va` mb 12 x 8 = gbs 96 arms from their
  `checkpoint-4000` to 8,000 steps on the **original 8k cosine** (peak 5e-5, warmup 400, min_lr
  1e-6). `data_seed=42`, model seed = order seed = 42/43/44, 768,000-pair budget.
- Three new holdout arms: same pretrain recipe with `nuplan_holdout_validation=1`,
  `log_fraction=0.05`, `validation_seed=20261127`, 4,096 validation pairs evaluated every 500
  steps, `EVAL_BS=1`; everything else identical to the 11-28 BF16 holdout recipe except
  `HIF8=cts`. These run the full 8,000 steps, like the 11-28 BF16 holdout arms they are compared
  against.
- All arms: HiF8 CTS-196 (`ignore=['lm_head']`, 196 quantised Linears) or BF16 baseline, mb 12 x
  8, ZeRO-1, `deterministic=True`, `remove_dropout=True`, save every 1,000 steps, keep 5.
- Resume inheritance was audited per arm before launch: `pre_resume_audit.txt` and
  `args_compare.txt` in the ops dir, `POST_RESUME_ARG_COMPARISON=PASS critical_mismatches=[]`.

### Execution matrix

This table covers only the new 2026-12-04/05 batch. Paths use these roots:

- `RUNS=/mnt/sfs_turbo/lmc/runs`
- `OPS=/mnt/sfs_turbo/lmc/ops_nuplan_pretrain_8k_20261204`
- Container/repo: `zyc-w0` at `/mnt/sfs_turbo/lmc/DriveVLA-W0`

| Arm | Seed | Run dir and `train.log` | Node | Window (CST) | Outcome |
|---|---:|---|---|---|---|
| CTS-196 resume 4k→8k | 42 | `RUNS/cts_mb12_20261202/pt_cts196_mb12_ds42_s42_o42/train.log` | a53 | 12-04 22:42:23 → 12-05 01:29:23 | `TRAIN_EXIT=0`, checkpoint-8000, 2 shards |
| CTS-196 resume 4k→8k | 43 | `RUNS/cts_mb12_20261202/pt_cts196_mb12_ds42_s43_o43/train.log` | a51 | 12-04 22:42:31 → 12-05 01:35:10 | `TRAIN_EXIT=0`, checkpoint-8000, 2 shards |
| CTS-196 resume 4k→8k | 44 | `RUNS/cts_mb12_20261202/pt_cts196_mb12_ds42_s44_o44/train.log` | a51 | 12-05 08:19:37 → 11:10:21 | `TRAIN_EXIT=0`, checkpoint-8000, 2 shards |
| BF16 resume 4k→8k | 42 | `RUNS/bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s42_o42/train.log` | a53 | 12-05 01:31:51 → 04:17:40 | `TRAIN_EXIT=0`, checkpoint-8000, 2 shards |
| BF16 resume 4k→8k | 43 | `RUNS/bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s43_o43/train.log` | a53 | 12-05 10:53:54 → 13:40:49 | `TRAIN_EXIT=0`, checkpoint-8000, 2 shards |
| BF16 resume 4k→8k | 44 | `RUNS/bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s44_o44/train.log` | a52 | 12-05 05:10:35 → 07:58:50 | `TRAIN_EXIT=0`, checkpoint-8000, 2 shards |
| CTS-196 holdout ON, fresh 8k | 42 | `RUNS/cts_mb12_holdout_20261204/pt_cts196_mb12_holdout_ds42_s42_o42/train.log` | a53 | 12-05 04:19:28 → 10:51:25 | `TRAIN_EXIT=0`, checkpoint-8000, 2 shards |
| CTS-196 holdout ON, fresh 8k | 43 | `RUNS/cts_mb12_holdout_20261204/pt_cts196_mb12_holdout_ds42_s43_o43/train.log` | a51 | 12-05 01:36:59 → 08:16:55 | `TRAIN_EXIT=0`, checkpoint-8000, 2 shards |
| CTS-196 holdout ON, fresh 8k | 44 | `RUNS/cts_mb12_holdout_20261204/pt_cts196_mb12_holdout_ds42_s44_o44/train.log` | a52 | 12-04 22:40:55 → 12-05 05:07:44 | `TRAIN_EXIT=0`, checkpoint-8000, 2 shards |

Operational logs: `OPS/{a51,a52,a53}.log` (queue), `OPS/{a51,a52,a53}.tmux.log` (pane),
`OPS/*.run.out` (per-arm trainer output), `OPS/*.pre_resume_audit.txt` and `OPS/*.args_compare.txt`
(resume inheritance), `OPS/{a51,a52,a53}.recipe_manifest.md`,
`OPS/{a51,a53}_QUEUE_COMPLETE`, `OPS/MONITOR_NOTE_a52_defmarker_removed.txt`.

Resume mechanics had been pre-verified on 12-04 on a53: two independent resumes from
`checkpoint-4000` of CTS s43/o43 produced bit-identical step-4001 `loss 1.4724`,
`grad_norm 2.2366676330566406`, `lr 2.7523193964072147e-05`, i.e. the same batch, RNG state and
optimizer state.

### Results

Endpoint is EMA 0.99 with `E_1 = L_1`. For resumed arms the 4k value comes from the rotated
`train.log.attempt-*` that ends at step 4000, and the 8k value from the 4,001–8,000 log; for
fresh holdout arms both come from the single 0–8,000 log.

**Holdout OFF, matched (seed = order):**

| Arm | 4k EMA | 8k EMA |
|---|---:|---:|
| CTS-42 | 1.5012 | 1.4069 |
| CTS-43 | 1.5077 | 1.4083 |
| CTS-44 | 1.5078 | 1.3788 |
| BF16-42 | 1.5014 | 1.4156 |
| BF16-43 | 1.4103 | 1.2601 |
| BF16-44 | 1.5139 | 1.4172 |

CTS − BF16: **−0.0002 / +0.0974 / −0.0061** at 4k, and **−0.0087 / +0.1482 / −0.0384** at 8k.

**Holdout ON (CTS new vs BF16 11-28), training EMA and 4,096-pair eval:**

| Seed | CTS 4k | BF16 4k | CTS 8k | BF16 8k | CTS eval@4k | BF16 eval@4k | CTS eval@8k | BF16 eval@8k |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 1.4888 | 1.3984 | 1.3557 | 1.2545 | 1.3158 | 1.2505 | 1.2266 | 1.1824 |
| 43 | 1.4127 | 1.4016 | 1.2745 | 1.2639 | 1.2695 | 1.2613 | 1.1740 | 1.1660 |
| 44 | 1.5131 | 1.4235 | 1.4042 | 1.2725 | 1.3346 | 1.2652 | 1.2483 | 1.1733 |

CTS − BF16 at 8k: training **+0.101 / +0.011 / +0.132**; eval **+0.044 / +0.008 / +0.075**.

### Operational notes

- **False start at 22:35.** The first launch of CTS s42 (a53) and CTS s43 (a51) was killed at
  22:38-22:39 by the queue's NPU-holder reclaim (`Signal 15`, `exitcode -15` on every rank,
  `ERR99999`, `TRAIN_EXIT=1`) — a start/cleanup race, not an HCCL fault. Both were relaunched at
  22:42 from the intact `checkpoint-4000` and completed normally. `latest=checkpoint-4000` and
  `exit=missing` in those two log windows are this event.
- The queue's preflight briefly reported `CTS did not quantize 196 Linears` because the log at
  that instant was the just-truncated attempt log. It is a false positive; the arms did quantise
  196 Linears.
- a52 wrote `a52 BF16 s44 DEFERRED` after BF16 s44 had already completed, and the queue script
  then hit a bash syntax error at lines 511/513 (`4: command not found`, `syntax error near ;;`).
  Benign: the arm was complete (`TRAIN_EXIT=0`, checkpoint-8000, 2 shards), a51 saw "no a52 defer
  marker" and did not duplicate it, and the marker was removed
  (`OPS/MONITOR_NOTE_a52_defmarker_removed.txt`).
- No `NEEDS_ATTENTION` marker survived. a51 (11:10:28) and a53 (13:40:56) wrote
  `QUEUE_COMPLETE`; a52 wrote its `DEFERRED` marker at 07:58:58 and then exited on the same
  line-511/513 syntax error, after its last arm had already completed. HBM peak ~67.3 GB per busy
  node, idle baseline 4.8 GB.
- Resume inheritance held: `POST_RESUME_ARG_COMPARISON=PASS`, `critical_mismatches=[]`, only
  `deepspeed_plugin` / `distributed_state` / `hf_deepspeed_config` object identities differ.

### What these numbers do and do not support

- **Supported:** all six resumes continued the same arm (same pair set and order, same schedule,
  same optimizer state) and every arm reached 8,000 steps with `samples=768000` and a complete
  checkpoint; the three holdout arms ran the 11-28 recipe with `HIF8=cts` and produced the first
  16-point validation curves for CTS.
- **Supported:** the holdout-OFF seed-43 gap **widened** from +0.097 at 4k to +0.148 at 8k
  (CTS 1.4083 vs BF16 1.2601); it did not saturate. The other two seeds stayed within ±0.04.
- **Supported:** the s43 anomaly is **generation-specific**. In the holdout generation CTS s43 is
  the *low* arm (1.4127 at 4k, 1.2745 at 8k) and matches BF16 s43 (+0.011), while s42 and s44
  show +0.10 / +0.13.
- **Supported:** in the holdout generation the BF16 arms converge tightly (8k 1.2545 / 1.2639 /
  1.2725, spread 0.018) while CTS spans 1.2745–1.4042 (0.130). On the 4,096-pair eval the CTS
  deficit is smaller and monotone in seed (+0.044 / +0.008 / +0.075).
- **Not supported:** any claim that CTS is uniformly worse or uniformly equal. Across the six
  matched pairs at 8k the deltas are −0.009 / +0.148 / −0.038 / +0.101 / +0.011 / +0.132
  (mean +0.058, median +0.056); n = 3 per generation, and one cell dominates each sign.
- **Not comparable:** the eval losses are on the held-out 4,096 pairs and are systematically
  below the training EMA (the two estimate different window distributions), so an "alignment"
  claim on eval and one on train are separate claims.
- **Still unmeasured:** `dW`, per-sample loss contribution, and any downstream navtest/PDMS; this
  batch is pretrain loss only.

### Open

- The holdout-OFF s43 divergence grew with training, while the holdout-ON s43 did not diverge.
  That kills "seed 43 is intrinsically slow under CTS" as an explanation and points at a
  pool/order interaction. The next discriminator is the same cell on a different ORDER_SEED.
- CTS holdout s42/s44 sit +0.10/+0.13 above BF16 at 8k on training loss. Whether that survives at
  the eval level is a 4k-pair question already answered partially (+0.044/+0.075); a full
  navtest is needed for anything stronger.
- The BF16 holdout 11-28 arms were reused; their `pair_order_seed` is not printed in their logs
  and no launcher is on record. The recipe manifest for the new CTS arms pins the split, but the
  BF16 side's order seed remains unverified.

### Sources

`RUNS/cts_mb12_20261202/pt_cts196_mb12_ds42_s{42,43,44}_o{42,43,44}/`,
`RUNS/bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s{42,43,44}_o{42,43,44}/`,
`RUNS/cts_mb12_holdout_20261204/pt_cts196_mb12_holdout_ds42_s{42,43,44}_o{42,43,44}/`,
`RUNS/pt_bf16_holdout_20261128_s{42,43,44}/` (BF16 holdout reference, reused);
`tools/zyc/queue_nuplan_pretrain_8k_20261204.sh`, `OPS/{a51,a52,a53}.log`,
`OPS/{a51,a52,a53}.recipe_manifest.md`, `OPS/*.pre_resume_audit.txt`,
`OPS/*.args_compare.txt`, `OPS/*.run.out`.

## 2026-12-06 — MB12 spread matrix complete

All 10 scheduled `disjoint_2va`, `data_seed=42`, 4k-of-8k arms completed.
Every arm has `TRAIN_EXIT=0`, `global_step=4000`, complete
`checkpoint-4000/global_step4000`, rank RNG state, `samples=768000`, and two root
`model-*.safetensors` shards. Every CTS arm quantised 196 Linears and has
`probe.csv` with 2,880 data rows. Every train log contains
`nuplan_pair_sampling=True mode=disjoint_2va data_seed=42`.

| Cell | Precision | Completed on | Completion time |
|---|---|---|---|
| s42/o43 | CTS-196 | a51 | 2026-12-06 02:51:35 |
| s42/o44 | CTS-196 | a51 | 2026-12-06 05:44:01 |
| s43/o42 | CTS-196 | a51 | 2026-12-06 11:30:37 |
| s44/o42 | CTS-196 | a52 | 2026-12-06 02:52:07 |
| s45/o45 | CTS-196 | a52 | 2026-12-06 05:45:52 |
| s46/o46 | CTS-196 | a51 recovery queue | 2026-12-06 14:24:17 |
| s47/o47 | CTS-196 | a53 | 2026-12-06 02:48:40 |
| s45/o45 | BF16 | a53 | 2026-12-06 05:36:43 |
| s46/o46 | BF16 | a51 recovery queue | 2026-12-06 17:12:18 |
| s47/o47 | BF16 | a54 | 2026-12-06 12:47:22 |

### Operational incidents

- At 08:23 the shared `/mnt/sfs_turbo` filesystem reached 100% with zero bytes
  free. The three third arms were near completion but had no intermediate
  checkpoint because saves were configured only at step 4000.
- The failed partial outputs are archived under
  `OPS/incident_diskfull-20261206_0823/` and as
  `RUNS/**/*.diskfull-20261206_0823`.
- Storage recovery removed only `checkpoint-5000/6000/7000` from nine completed
  older 8k runs, preserving their `checkpoint-4000`, final `checkpoint-8000`,
  logs, and root exports. This restored about 1.29 TB.
- The CTS and BF16 s46/o46 reruns originally stopped on a52/a53 at user request
  (last logged steps 2228 and 2267, no checkpoint). Their stopped outputs are
  archived as `*.stopped2k-20261206_1010`; they were rerun sequentially on a51
  through `queue_a51_s46_resume_20261206.sh`.
- The final launcher fixes the prior false `grep -c` quant-count check and
  asserts the mandatory disjoint-2VA sampling line.

### Sources

`RUNS/cts_mb12_20261205/`, `RUNS/bf16mb12_20261205/`,
`OPS/a51.log`, `OPS/a54.log`, `OPS/a51_s46_resume_queue.log`,
`tools/zyc/arm_mb12_spread_20261205.sh`,
`tools/zyc/queue_a51_s46_resume_20261206.sh`.

## 2026-12-04/07 — weekend execution ledger

This section consolidates the operations run from the 12-04 22:30 queue through the final
12-07 07:05 completion. It is an index over the detailed sections above, not a replacement for
their result tables.

**Scope:** 25 completed pretrain arms, all using NuPlan `disjoint_2va`, `data_seed=42`, mb 12 x
8 = gbs 96, unless a row says otherwise. No SFT, navtest, or PDMS was part of this weekend.

| Window | Batch | Arms | Nodes | Endpoint | Outcome |
|---|---|---:|---|---|---|
| 12-04 22:30 → 12-05 13:40 | 4k→8k resumes + first CTS holdout-ON trio | 9 | a51/a52/a53 | 8,000 or holdout-ON 8,000 | 9/9 complete; see the 12-04/05 section |
| 12-06 00:00 → 17:12 | MB12 spread matrix, 4k of the 8k schedule | 10 | a51/a52/a53/a54 | 4,000 | 10/10 complete; see the 12-06 spread section |
| 12-06 22:30 → 12-07 07:05 | Fresh diagonal CTS/BF16 seeds 48/49/50 | 6 | a51/a52 only | 4,000 | 6/6 complete; final table below |

The 10-arm spread batch contained:

- CTS cross cells: s42/o43, s42/o44, s43/o42, s44/o42.
- CTS diagonal: s45/o45, s46/o46, s47/o47.
- BF16 diagonal: s45/o45, s46/o46, s47/o47.

The final six-arm batch added CTS and BF16 diagonals at s48/o48, s49/o49, and s50/o50. Together
with the pre-weekend 12-02/12-03 diagonal cells for seeds 42/43/44, this yields n = 9 per
precision on the same 4k-of-8k recipe.

### Weekend execution matrix

Paths below are relative to `RUNS=/mnt/sfs_turbo/lmc/runs`; operational logs are under
`OPS=/mnt/sfs_turbo/lmc/ops_cts_mb12_20261205` unless another ops root is named.

#### A. 12-04/05 — 8k resumes and the first CTS holdout-ON trio

| Arm | Run dir and `train.log` | Node | Window (CST) | Outcome |
|---|---|---|---|---|
| CTS-196 resume 4k→8k s42/o42 | `cts_mb12_20261202/pt_cts196_mb12_ds42_s42_o42` | a53 | 12-04 22:42:23 → 12-05 01:29:23 | PASS: exit 0, checkpoint-8000, 2 shards |
| CTS-196 resume 4k→8k s43/o43 | `cts_mb12_20261202/pt_cts196_mb12_ds42_s43_o43` | a51 | 12-04 22:42:31 → 12-05 01:35:10 | PASS: exit 0, checkpoint-8000, 2 shards |
| CTS-196 resume 4k→8k s44/o44 | `cts_mb12_20261202/pt_cts196_mb12_ds42_s44_o44` | a51 | 12-05 08:19:37 → 11:10:21 | PASS: exit 0, checkpoint-8000, 2 shards |
| BF16 resume 4k→8k s42/o42 | `bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s42_o42` | a53 | 12-05 01:31:51 → 04:17:40 | PASS: exit 0, checkpoint-8000, 2 shards |
| BF16 resume 4k→8k s43/o43 | `bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s43_o43` | a53 | 12-05 10:53:54 → 13:40:49 | PASS: exit 0, checkpoint-8000, 2 shards |
| BF16 resume 4k→8k s44/o44 | `bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s44_o44` | a52 | 12-05 05:10:35 → 07:58:50 | PASS: exit 0, checkpoint-8000, 2 shards |
| CTS-196 holdout-ON fresh 8k s42/o42 | `cts_mb12_holdout_20261204/pt_cts196_mb12_holdout_ds42_s42_o42` | a53 | 12-05 04:19:28 → 10:51:25 | PASS: exit 0, checkpoint-8000, 2 shards |
| CTS-196 holdout-ON fresh 8k s43/o43 | `cts_mb12_holdout_20261204/pt_cts196_mb12_holdout_ds42_s43_o43` | a51 | 12-05 01:36:59 → 08:16:55 | PASS: exit 0, checkpoint-8000, 2 shards |
| CTS-196 holdout-ON fresh 8k s44/o44 | `cts_mb12_holdout_20261204/pt_cts196_mb12_holdout_ds42_s44_o44` | a52 | 12-04 22:40:55 → 12-05 05:07:44 | PASS: exit 0, checkpoint-8000, 2 shards |

The detailed 12-04/05 `OPS` root is `ops_nuplan_pretrain_8k_20261204`, not
`ops_cts_mb12_20261205`.

#### B. 12-06 — 10-arm MB12 spread matrix

| Arm | Run dir and `train.log` | Node | Window (CST) | Outcome |
|---|---|---|---|---|
| CTS-196 s42/o43 | `cts_mb12_20261205/pt_cts196_mb12_ds42_s42_o43` | a51 | 12-06 00:00:01 → 02:51:35 | PASS: exit 0, checkpoint-4000, 2 shards |
| CTS-196 s42/o44 | `cts_mb12_20261205/pt_cts196_mb12_ds42_s42_o44` | a51 | 12-06 02:52:36 → 05:44:01 | PASS: exit 0, checkpoint-4000, 2 shards |
| CTS-196 s43/o42 | `cts_mb12_20261205/pt_cts196_mb12_ds42_s43_o42` | a51 | 12-06 08:35:06 → 11:30:37 | PASS on retry: first 05:45 attempt hit disk-full |
| CTS-196 s44/o42 | `cts_mb12_20261205/pt_cts196_mb12_ds42_s44_o42` | a52 | 12-06 00:00:11 → 02:52:07 | PASS: exit 0, checkpoint-4000, 2 shards |
| CTS-196 s45/o45 | `cts_mb12_20261205/pt_cts196_mb12_ds42_s45_o45` | a52 | 12-06 02:53:08 → 05:45:52 | PASS: exit 0, checkpoint-4000, 2 shards |
| CTS-196 s46/o46 | `cts_mb12_20261205/pt_cts196_mb12_ds42_s46_o46` | a51 | 12-06 11:30:57 → 14:24:17 | PASS on recovery queue; original a52 attempt stopped at step 2228 |
| CTS-196 s47/o47 | `cts_mb12_20261205/pt_cts196_mb12_ds42_s47_o47` | a53 | 12-06 00:00:18 → 02:48:40 | PASS: exit 0, checkpoint-4000, 2 shards |
| BF16 s45/o45 | `bf16mb12_20261205/pt_bf16_mb12_2va_20261205_s45_o45` | a53 | 12-06 02:49:41 → 05:36:43 | PASS: exit 0, checkpoint-4000, 2 shards |
| BF16 s46/o46 | `bf16mb12_20261205/pt_bf16_mb12_2va_20261205_s46_o46` | a51 | 12-06 14:24:26 → 17:12:18 | PASS on recovery queue; original a53 attempt stopped at step 2267 |
| BF16 s47/o47 | `bf16mb12_20261205/pt_bf16_mb12_2va_20261205_s47_o47` | a54 | 12-06 10:02:47 → 12:47:22 | PASS: exit 0, checkpoint-4000, 2 shards |

#### C. 12-06/07 — fresh diagonal seeds 48/49/50

| Arm | Run dir and `train.log` | Node | Window (CST) | Outcome |
|---|---|---|---|---|
| CTS-196 s48/o48 | `cts_mb12_20261205/pt_cts196_mb12_ds42_s48_o48` | a51 | 12-06 22:30:01 → 12-07 01:22:27 | PASS: exit 0, checkpoint-4000, 196 Linears, probe rows 2,880 |
| CTS-196 s49/o49 | `cts_mb12_20261205/pt_cts196_mb12_ds42_s49_o49` | a52 | 12-06 22:30:02 → 12-07 01:23:14 | PASS: exit 0, checkpoint-4000, 196 Linears, probe rows 2,880 |
| BF16 s48/o48 | `bf16mb12_20261205/pt_bf16_mb12_2va_20261205_s48_o48` | a51 | 12-07 01:22:36 → 04:11:06 | PASS: exit 0, checkpoint-4000, 2 shards |
| BF16 s49/o49 | `bf16mb12_20261205/pt_bf16_mb12_2va_20261205_s49_o49` | a52 | 12-07 01:23:23 → 04:10:49 | PASS: exit 0, checkpoint-4000, 2 shards |
| CTS-196 s50/o50 | `cts_mb12_20261205/pt_cts196_mb12_ds42_s50_o50` | a51 | 12-07 04:13:12 → 07:05:16 | PASS: exit 0, checkpoint-4000, 196 Linears, probe rows 2,880 |
| BF16 s50/o50 | `bf16mb12_20261205/pt_bf16_mb12_2va_20261205_s50_o50` | a52 | 12-07 04:13:13 → 07:00:56 | PASS: exit 0, checkpoint-4000, 2 shards |

### Final seeds 48–50

| Precision | Seed | Node | Trainer runtime | Mean train loss | Completed |
|---|---:|---|---:|---:|---:|
| CTS-196 | 48 | a51 | 2:50:53.93 | 1.859852 | 12-07 01:22:27 |
| CTS-196 | 49 | a52 | 2:51:35.05 | 1.811784 | 12-07 01:23:14 |
| BF16 | 48 | a51 | 2:46:51.70 | 1.858259 | 12-07 04:11:06 |
| BF16 | 49 | a52 | 2:45:45.92 | 1.803798 | 12-07 04:10:49 |
| CTS-196 | 50 | a51 | 2:50:28.82 | 1.860027 | 12-07 07:05:16 |
| BF16 | 50 | a52 | 2:46:04.51 | 1.803397 | 12-07 07:00:56 |

Every arm passed the final audit:

- `TRAIN_EXIT=0`, logged step `4000/8000`, and `samples=768000`.
- `checkpoint-4000`, `global_step4000`, `trainer_state.json` global step 4000, and rank RNG state.
- Two root `model-*.safetensors` shards.
- `nuplan_pair_sampling=True mode=disjoint_2va data_seed=42`.
- Every CTS arm quantised 196 Linears and wrote 2,880 rows to `probe.csv`.
- Both nodes returned to zero NPU-holder PIDs after completion.

Run roots:

- CTS: `RUNS/cts_mb12_20261205/pt_cts196_mb12_ds42_s{48,49,50}_o{48,49,50}/`
- BF16: `RUNS/bf16mb12_20261205/pt_bf16_mb12_2va_20261205_s{48,49,50}_o{48,49,50}/`

### Nine-seed diagonal snapshot

These are training-loss EMAs at step 4,000, defined as EMA 0.99 with `E_1 = L_1`. Seeds 42–44
come from the earlier 12-02/12-03 4k arms; seeds 45–50 are the 12-06/07 executions. This table
documents the completed sample population and does not add a new downstream-accuracy claim.

| Seed | CTS-196 4k EMA | BF16 4k EMA | CTS − BF16 |
|---:|---:|---:|---:|
| 42 | 1.5012 | 1.5014 | −0.0002 |
| 43 | 1.5077 | 1.4103 | +0.0974 |
| 44 | 1.5078 | 1.5139 | −0.0061 |
| 45 | 1.3917 | 1.3922 | −0.0005 |
| 46 | 1.4179 | 1.4080 | +0.0099 |
| 47 | 1.5059 | 1.4069 | +0.0990 |
| 48 | 1.4988 | 1.4962 | +0.0026 |
| 49 | 1.4111 | 1.4035 | +0.0076 |
| 50 | 1.4932 | 1.3915 | +0.1017 |

Across the nine seeds, the CTS − BF16 4k-EMA delta has mean **+0.0346** and median
**+0.0076** nats. The result is still three large positive cells (seeds 43, 47, 50) and six
near-zero or slightly negative cells. It does not support a uniformly worse CTS claim; neither
does it explain the recurring ~+0.10 cells without a downstream evaluation.

### Operational timeline and incidents

- **12-04 22:30–22:39:** the 9-arm 8k queue started. CTS s42 and s43 were initially killed by an
  NPU-reclaim start/cleanup race, then relaunched at 22:42 from intact `checkpoint-4000`; both
  completed normally.
- **12-05 13:40:56:** all nine 8k jobs completed. Every final artifact had `TRAIN_EXIT=0`,
  `samples=768000`, complete optimizer/RNG state, and two model shards.
- **12-06 08:23:** `/mnt/sfs_turbo` reached 100% while three 4k spread arms were near completion.
  Their partial outputs were archived under `OPS/incident_diskfull-20261206_0823/` and as
  `RUNS/**/*.diskfull-20261206_0823`.
- **12-06 storage recovery:** removed `checkpoint-5000/6000/7000` from nine completed older 8k
  runs, preserving their `checkpoint-4000`, final `checkpoint-8000`, logs, and root exports.
- **12-06 additional reclamation:** removed the `checkpoint-1000/2000/3000` directories from the
  nine completed `night_20261130` arms, after checking each had an intact `checkpoint-4000`,
  `train.log`, and `TRAIN_EXIT=0`. This restored about 1.2 TB. The intermediate checkpoints are
  not recoverable locally unless a backup exists.
- **12-06 s46 rerun:** CTS and BF16 s46 originally stopped on a52/a53 at user request without a
  checkpoint. The stopped outputs are archived as `*.stopped2k-20261206_1010`; both were rerun
  sequentially on a51 and completed at 14:24:17 and 17:12:18.
- **12-06 22:30 final-batch correction:** the initial launcher was mistakenly configured for all
  four nodes even though only a51/a52 were reserved. It killed 12 non-project Ray/VLLM PIDs on
  a54 at 22:30:05 and, when a tenant immediately reclaimed a53, eight additional tenant PIDs
  (`1982271–1982278`) at 22:33. Only PIDs were signalled; no containers were touched. This was
  an operational error and is recorded here rather than omitted.
- **12-06 22:35–22:38:** project training on a53/a54 was stopped and their two partial s50
  directories were archived as `*.wrongnode-20261206_2235`. The batch was reduced to a51/a52.
- **12-07 01:22–04:11:** CTS s48/s49 and BF16 s48/s49 completed on a51/a52. The original
  follow-up watcher incorrectly waited for the interactive tmux pane to die, but `send-keys`
  leaves the shell alive. It was replaced with an artifact-gated watcher.
- **12-07 04:13:** corrected follow-up watchers launched CTS s50 on a51 and BF16 s50 on a52.
- **12-07 guard correction:** two TERM attempts were logged against project ranks whose `ps`
  arguments had become empty during teardown. Training was unaffected; the guard was changed to
  skip empty/exited command lines.
- **12-07 07:00–07:05:** both final s50 arms completed. Guards were stopped, the recurring monitor
  was deleted, and no NPU-holder PIDs remained on a51/a52.

### Reproducibility and sources

Primary launchers and recovery helpers:

- `tools/zyc/arm_mb12_spread_20261205.sh`
- `tools/zyc/queue_a51_s46_resume_20261206.sh`
- `tools/zyc/followup_mb12_seed50_20261206.sh`
- `tools/zyc/guard_mb12_s48_50_20261206.sh`

Operational logs:

- `OPS/{a51,a52,a53,a54}.log` for the spread queue.
- `OPS/{a51,a52}.seed50.followup.log` and `OPS/{a51,a52}.seed50.tmux.log` for the corrected
  final-batch handoff.
- `OPS/{a51,a52}.guard.log` for reservation protection.

The final artifact audit used each run's `train.log`, `checkpoint-4000/trainer_state.json`,
`checkpoint-4000/global_step4000`, rank RNG state, root model shards, and CTS `probe.csv`.

## 2026-12-08 — scene-grouped MB12 order and 3-layer probe run

**Setup.** The first 384,000 windows of the fixed 768,000-window disjoint-2VA pool are
reordered without changing their multiset or the disjoint-pair guarantee. Complete 12-window
scene blocks stay pure; scene tails are packed deterministically into at most two scenes per
block. The remaining 384,000-window order is unchanged.

**Offline validation on the real prefix (data_seed=42, order_seed=43).**

- Blocks: 32,000; pure one-scene fraction **70.2844%**.
- Scenes per 12-window block: median **1**, mean **1.297**, p90 **2**, hard max **2**.
- Scenes per 96-window global step: median **9**, mean **9.301**, p90 **11**, max **11**.
- `sorted(grouped_prefix) == sorted(reference_prefix)`, both order and set hashes reproduce,
  and the final pool still has zero repeated VA pairs.

**Smoke.** Five steps on eight NPUs completed with `TRAIN_EXIT=0`. Eight per-rank probe files
each contain **63 quantisation points** (layers 0/14/27 × seven Linears × roles x/g/w);
`layer.csv` contains **196 labels for each of x/g/w**; and `samples.jsonl` is non-empty.

**Tmux queue armed for 2026-12-08 00:30 CST, only a51/a52.**

| Node | Queue |
|---|---|
| a51 | CTS s43 4k, then CTS s47 4k |
| a52 | BF16 s43 4k, then CTS s50 4k, then CTS s42 2k control |

All arms use `STEPS=8000`, early-stop at 4k/2k, `data_seed=42`, pinned 768k windows,
`bs=12`, `ga=1`, and node-local tmux. The CTS probes use
`HIF8_PROBE_LABELS='layers\.(0|14|27)\.'` with 21 modules per role and every-rank CSV output.

**Operations.** Reclaimed 21 obsolete `checkpoint-1000/2000/3000` directories from completed
runs with intact `checkpoint-4000` and `TRAIN_EXIT=0`; this raised free SFS capacity from
450 GB to 1.5 TB. The manifests are under `OPS/grouped_20261208/`. Node-local 30-minute
monitor and PID-only guard sessions are launched at the reservation boundary. Code commit:
`a0e0ec2 feat(zyc): scene-grouped mb12 order and 3-layer probes`.

**00:30 launch incident and recovery.** All arms exited immediately with `rc=127` because
`pretrain()` appended the arm tag itself to `docker exec env`; the function had not shifted its
five positional arguments before appending caller `KEY=VALUE` entries. `env` therefore tried to
execute the tag and printed `env: '<tag>': No such file or directory`. No NPU work or output
directory was created. Commit `0177f87` adds `shift 5`; both idempotent queues were restarted
immediately at 00:40 after clearing the failure markers, and both trainers reached grouped-order
dataset construction successfully.

**Final result — 5/5 arms complete, 2026-12-08 08:01 CST.** Every arm passed
`TRAIN_EXIT=0`, the exact checkpoint/global-step/RNG gates, `samples=768000`, two root model
shards, the non-empty sample sidecar, and grouped-order validation. All four CTS arms quantised
196 Linears; every CTS probe gate passed on all eight ranks (21 labels per role for layers
0/14/27, 196 labels per role in `layer.csv`).

| Arm | Run directory under `/mnt/sfs_turbo/lmc/runs/grouped_20261208/` | Steps | EMA 0.99 | Last loss | Pure | Mean scenes/block | p90 | Max |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CTS s43/o43 | `pt_cts196_mb12_grouped_s43_o43_4000` | 4k | 1.437951 | 1.830600 | 70.2844% | 1.297 | 2 | 2 |
| CTS s47/o47 | `pt_cts196_mb12_grouped_s47_o47_4000` | 4k | 1.364164 | 0.694000 | 70.0812% | 1.299 | 2 | 2 |
| BF16 s43/o43 | `pt_bf16_mb12_grouped_s43_o43_4000` | 4k | 1.436738 | 1.823700 | 70.2844% | 1.297 | 2 | 2 |
| CTS s50/o50 | `pt_cts196_mb12_grouped_s50_o50_4000` | 4k | 1.375594 | 1.307400 | 70.3156% | 1.297 | 2 | 2 |
| CTS s42/o42 | `pt_cts196_mb12_grouped_s42_o42_2000` | 2k | 1.493326 | 1.338500 | 70.4937% | 1.295 | 2 | 2 |

Against the ungrouped 4k references, CTS s43 moved from 1.5077 to **1.43795**, CTS s47 from
1.5059 to **1.36416**, and CTS s50 from 1.4932 to **1.37559**. BF16 s43 was 1.43674 grouped
versus 1.4103 ungrouped. These are training-loss observations only; no downstream claim is made.

Final audit tooling: `tools/zyc/final_audit_grouped.py`. Result JSON:
`OPS/grouped_20261208/final_audit.json`. Guards and node-local monitor loops were stopped after
all runs completed; both nodes returned to the 4.8 GB idle HBM baseline. SFS had 758 GB free.

## 2026-12-08 — BF16 mb12 off-diagonal cells: order vs init, four arms (PASS)

The 12-03 BF16 batch had only the diagonal cells, so every BF16 pretrain arm on record set
`ORDER_SEED=SEED` and init and order moved together. This batch runs the four off-diagonal cells
of the CTS 12-02 grid in BF16, completing 7 of the 9 BF16 cells.

**Recipe** — BF16, `mb 12 x 8 = gbs 96`, `disjoint_2va`, `data_seed=42`, pinned
`NUPLAN_PAIR_SAMPLES=768000`, `STEPS=8000` + `STOP_AT_STEP=4000` (first 4k of the 8k cosine),
`GC=False`, `DATALOADER_PIN_MEMORY=False`, `SAVE_STEPS=2000` (checkpoint-2000/4000 plus the 6.4 GB
final export). Model seed = `--seed`, order seed = `--pair_order_seed`.
Launcher: `/mnt/sfs_turbo/lmc/ops_bf16_offdiag_20261208/run_bf16_offdiag.sh` (ops script, not in the
repo; derived from `tools/zyc/arm_bf16_mb12_20261203.sh`). Armed 2026-12-07 19:25 CST, started
2026-12-08 01:00:00 CST, finished 06:32 CST. No arm failed, no retry, no NPU-holder cleanup after
the 01:00 gate; the 30-minute monitor needed no intervention.

| Node | model / order | Run dir (under `/mnt/sfs_turbo/lmc/runs/bf16mb12_offdiag_20261208/`) | Wall (CST) | Last loss | Tail-20 | EMA 0.99 @4k |
|---|---|---|---:|---:|---:|---:|
| a53 | 42 / 43 | `pt_bf16_mb12_2va_20261208_s42_o43` | 01:00:02–03:46:17 | 1.5320 | 1.3908 | **1.407742** |
| a53 | 42 / 44 | `pt_bf16_mb12_2va_20261208_s42_o44` | 03:46:26–06:32:10 | 1.3943 | 1.4003 | **1.414213** |
| a54 | 43 / 42 | `pt_bf16_mb12_2va_20261208_s43_o42` | 01:00:01–03:44:37 | 1.6387 | 1.5196 | **1.501803** |
| a54 | 44 / 42 | `pt_bf16_mb12_2va_20261208_s44_o42` | 03:44:47–06:31:17 | 1.4407 | 1.4262 | **1.411215** |

All four: 4,000/4,000 logged steps, `TRAIN_EXIT=0`, `samples=768000`, the BF16-baseline log line,
`checkpoint-2000` and `checkpoint-4000` with `global_step4000` + `rng_state_0.pth`, and two root
`model-*.safetensors` shards. The batch is 389 GB on SFS; 812 GB free at the closing audit.

**BF16 grid** (EMA 0.99 at step 4,000; diagonals reused from 12-03, off-diagonals from this batch):

| weights \ order | 42 | 43 | 44 |
|---|---:|---:|---:|
| **42** | 1.5014 | **1.4077** | **1.4142** |
| **43** | **1.5018** | 1.4103 | — |
| **44** | **1.4112** | — | 1.5139 |

**Same grid in CTS-196 (12-02)**, for the precision contrast:

| weights \ order | 42 | 43 | 44 |
|---|---:|---:|---:|
| **42** | 1.5012 | 1.4034 | 1.4165 |
| **43** | 1.4458 | 1.5077 | — |
| **44** | 1.4168 | — | 1.5078 |

Per shared cell, BF16 − CTS: `(42,42) +0.0002`, `(42,43) +0.0043`, `(42,44) -0.0023`,
`(43,42) +0.0560`, `(43,43) -0.0974`, `(44,42) -0.0056`, `(44,44) +0.0061`.

**Reading.**

- **Order alone is now measured in BF16.** At fixed weights 42, changing only the order seed moves
  the 4k EMA by **-0.0937 / -0.0872 nats** (1.5014 -> 1.4077 / 1.4142). At fixed order 42, changing
  the weights moves it by 0.0906 nats (1.5018 - 1.4112). So the ~0.10-nat BF16 seed spread is not
  purely initialisation; order is a first-class lever in BF16 as it was in the HiF8 grids.
- **The grid is not additive.** `(42,42)` is high while `(42,43)` and `(42,44)` are low;
  `(43,42)` is high while `(43,43)` is low; `(44,42)` is low while `(44,44)` is high. Same shape as
  the CTS grid, so a simple "weights term plus order term" decomposition is not available at three
  seeds per axis.
- **Five of the seven shared cells agree with CTS within 0.006 nats**, including every cell that
  does not involve weights 43. The `(43,*)` row is the outlier: `(43,42)` is +0.056 higher in BF16
  and `(43,43)` is -0.097 lower. That is the same seed-43 mode flip recorded in 12-03, now shown to
  be order-dependent rather than a property of seed 43 alone.
- The low mode is reached by different cells per precision: BF16 low at `(43,43)` and `(44,42)`;
  CTS low at `(42,43)`, `(42,44)`, `(44,42)`.

**Adjacent evidence on the ordering lever.** The scene-grouped run above (same day, different
sampler: 12-window same-scene blocks) moved the same high-mode seeds down for CTS (s43 1.5077 ->
1.43795, s47 1.5059 -> 1.36416, s50 1.4932 -> 1.37559) but moved BF16 s43 up (1.4103 -> 1.43674).
So reordering by segment is not a uniform stabiliser; its sign depends on precision and seed.

**What this does and does not support.** It supports order as a ~0.09-nat lever at fixed init in
BF16 and the non-additivity of the grid. It does not support a variance decomposition, a claim
about downstream accuracy (pretrain loss only, no SFT/navtest), or bit-level reproducibility: at
4k only half the pinned stream is consumed, so "different order" also means "a different 384k-window
half", one run exists per cell, `(43,44)`/`(44,43)` are still missing, and the code tree was dirty
at launch (same uncommitted edits as 12-03, no md5 pinned).

Sources: `train.log` and `checkpoint-4000/trainer_state.json` in each run dir above; node logs
`/mnt/sfs_turbo/lmc/ops_bf16_offdiag_20261208/{a53,a54}.log` (CST) and per-arm `<tag>.out`;
12-03 diagonals from `runs/bf16mb12_20261203/`; 12-02 CTS grid from the 11-30/12-01 section.

## 2026-12-08/09 — grouped6 eight-arm training and zero-shot eval matrix

This run used all four reserved nodes from **2026-12-09 00:00 CST**. All eight training arms
completed, all four training chains reached `chain complete`, and **all 20 zero-shot evals are
scored** — the 18 tags queued by `run_grouped6_node.sh` plus two CTS-grouped tags that were
missed by that queue and run separately at 13:00 on a54 (see **Late evals** below). Together with
the four s43 evals from 2026-12-08 this completes the 6-seed × 2-precision × 2-ordering matrix,
24/24 cells.

### Recipe

- Qwen3-VL-2B, disjoint-2VA pair sampling, `DATA_SEED=42`, 768,000-window pinned budget.
- `BS=12`, `GA=1`, `STEPS=8000`, `STOP_AT_STEP=4000`, so each arm uses the first half of the
  common 8k cosine schedule.
- `PAIR_ORDER_MODE=grouped`, first 384,000 windows scene-blocked at 12 windows, at most two
  scenes per block; the remaining 384,000 windows retain the reference order.
- Five BF16 arms and three CTS-196 arms. CTS uses 196 quantised Linears, three probe layers
  (0/14/27), and eight rank probe CSVs.
- Every training arm passed `TRAIN_EXIT=0`, `samples=768000`, `checkpoint-4000`,
  `"global_step": 4000`, and a non-empty `rng_state_0.pth`.

### Training execution matrix

Training root:

```text
/mnt/sfs_turbo/lmc/runs/grouped6_20261209/
```

| Node | Init / order seed | Precision | Run dir under training root | Completed (CST) |
|---|---|---|---|---|
| a51 | 42 / 42 | CTS-196 | `pt_cts196_mb12_grouped_s42_o42_4000` | 02:49:54 |
| a51 | 44 / 44 | CTS-196 | `pt_cts196_mb12_grouped_s44_o44_4000` | 05:41:15 |
| a52 | 45 / 45 | CTS-196 | `pt_cts196_mb12_grouped_s45_o45_4000` | 02:51:04 |
| a52 | 42 / 42 | BF16 | `pt_bf16_mb12_grouped_s42_o42_4000` | 05:36:40 |
| a53 | 44 / 44 | BF16 | `pt_bf16_mb12_grouped_s44_o44_4000` | 02:46:37 |
| a53 | 45 / 45 | BF16 | `pt_bf16_mb12_grouped_s45_o45_4000` | 05:32:02 |
| a54 | 47 / 47 | BF16 | `pt_bf16_mb12_grouped_s47_o47_4000` | 02:48:14, retry 2 |
| a54 | 50 / 50 | BF16 | `pt_bf16_mb12_grouped_s50_o50_4000` | 05:33:52 |

The first a54 attempt OOMed at 00:03 because a late tenant process took NPU memory after the
midnight reclaim. The remaining holder was explicitly killed by PID, the failed output was
archived by the idempotent queue, and attempt 2 completed normally.

### Eval execution matrix

Eval scripts and logs:

```text
/mnt/sfs_turbo/lmc/ops_zeroshot4k_20261208/
/mnt/sfs_turbo/lmc/eval_views/zeroshot4k_20261208/
/mnt/sfs_turbo/zyc/drivevla-w0-zyc/navsim_workspace/exp/
```

All rows below ran full NAVSIM navtest (12,146 scenes) and produced a `.DONE` marker. Source paths
are relative to `/mnt/sfs_turbo/lmc/runs/`.

| Node | Eval tag | Checkpoint source | PDMS |
|---|---|---|---|
| a51 | `zs4k_cts196_s42_grouped` | `grouped6_20261209/pt_cts196_mb12_grouped_s42_o42_4000` | 0.473674 |
| a51 | `zs4k_cts196_s42_ungrouped` | `cts_mb12_20261202/pt_cts196_mb12_ds42_s42_o42` | 0.455784 |
| a51 | `zs4k_bf16_s42_grouped` | `grouped6_20261209/pt_bf16_mb12_grouped_s42_o42_4000` | 0.469801 |
| a51 | `zs4k_bf16_s42_ungrouped` | `bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s42_o42` | 0.471651 |
| a51 | `zs4k_cts196_s44_grouped` | `grouped6_20261209/pt_cts196_mb12_grouped_s44_o44_4000` | 0.482605 |
| a52 | `zs4k_cts196_s44_ungrouped` | `cts_mb12_20261202/pt_cts196_mb12_ds42_s44_o44` | 0.460078 |
| a52 | `zs4k_bf16_s44_grouped` | `grouped6_20261209/pt_bf16_mb12_grouped_s44_o44_4000` | 0.484443 |
| a52 | `zs4k_bf16_s44_ungrouped` | `bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s44_o44` | 0.453262 |
| a52 | `zs4k_bf16_s47_grouped` | `grouped6_20261209/pt_bf16_mb12_grouped_s47_o47_4000` | 0.476540 |
| a52 | `zs4k_bf16_s47_ungrouped` | `bf16mb12_20261205/pt_bf16_mb12_2va_20261205_s47_o47` | 0.604486 |
| a53 | `zs4k_cts196_s45_grouped` | `grouped6_20261209/pt_cts196_mb12_grouped_s45_o45_4000` | 0.479319 |
| a53 | `zs4k_cts196_s45_ungrouped` | `cts_mb12_20261205/pt_cts196_mb12_ds42_s45_o45` | 0.587423 |
| a53 | `zs4k_cts196_s47_ungrouped` | `cts_mb12_20261205/pt_cts196_mb12_ds42_s47_o47` | 0.478061 |
| a53 | `zs4k_bf16_s45_grouped` | `grouped6_20261209/pt_bf16_mb12_grouped_s45_o45_4000` | 0.479619 |
| a54 | `zs4k_cts196_s50_ungrouped` | `cts_mb12_20261205/pt_cts196_mb12_ds42_s50_o50` | 0.464750 |
| a54 | `zs4k_bf16_s50_grouped` | `grouped6_20261209/pt_bf16_mb12_grouped_s50_o50_4000` | 0.478609 |
| a54 | `zs4k_bf16_s50_ungrouped` | `bf16mb12_20261205/pt_bf16_mb12_2va_20261205_s50_o50` | 0.595664 |
| a54 | `zs4k_bf16_s45_ungrouped` | `bf16mb12_20261205/pt_bf16_mb12_2va_20261205_s45_o45` | 0.590704 |
| a54 | `zs4k_cts196_s47_grouped` | `grouped_20261208/pt_cts196_mb12_grouped_s47_o47_4000` | 0.471945 |
| a54 | `zs4k_cts196_s50_grouped` | `grouped_20261208/pt_cts196_mb12_grouped_s50_o50_4000` | 0.478630 |

Over all 20 evals of this batch, grouped mean PDMS is **0.477518** over ten arms and ungrouped mean
is **0.516186** over ten arms, i.e. −3.87 pd. That contrast is descriptive only: the ungrouped mean
is dragged down by three arms that land near 59–60 (s45 CTS, s47 and s50 BF16), which is the
variance effect quantified in the next subsection, not a level shift.

### Grouped vs ungrouped, six seeds (the actual result)

Paired over the same 12,146 windows, PDMS ×100. s43 rows are the 2026-12-08 evals; the rest are
this batch.

| seed | BF16 ungrp → grpd | dPDMS (t) | CTS‑196 ungrp → grpd | dPDMS (t) |
|---|---|---:|---|---:|
| 42 | 47.165 → 46.980 | −0.19 (−0.58) | 45.578 → 47.367 | +1.79 (+5.69) |
| 43 | 60.506 → 46.890 | **−13.62** (−33.79) | 48.191 → 47.472 | −0.72 (−2.28) |
| 44 | 45.326 → 48.444 | +3.12 (+9.73) | 46.008 → 48.260 | +2.25 (+7.00) |
| 45 | 59.070 → 47.962 | **−11.11** (−28.09) | 58.742 → 47.932 | **−10.81** (−27.73) |
| 47 | 60.449 → 47.654 | **−12.80** (−31.59) | 47.806 → 47.194 | −0.61 (−1.98) |
| 50 | 59.566 → 47.861 | **−11.71** (−28.57) | 46.475 → 47.863 | +1.39 (+4.46) |

The paired deltas are bimodal and do not read as a level shift. What the matrix shows is a
**collapse of between-seed variance**:

| set | n | mean | sd | range |
|---|---:|---:|---:|---|
| ungrouped, this batch | 10 | 51.619 | **6.45** | 45.33 … 60.45 |
| grouped, this batch | 10 | 47.752 | **0.44** | 46.98 … 48.44 |

The grouped ten are the eight `grouped6_20261209` arms plus the two late `grouped_20261208` CTS arms
(s47, s50); same recipe, so they are pooled. Ungrouped ten are seeds 42/44/45/47/50 in both
precisions.

Ungrouped arms split into two clusters — 45.3–48.2 at seeds 42/44 and 58.7–60.4 at seeds 43/45/47/50 —
in both precisions. Every grouped arm lands in a 1.5-pd band (46.98–48.44) regardless of seed or
precision, so the grouped sd is **15× smaller**. The "good seeds 42/44/45 vs bad seeds 43/47/50"
distinction that motivated this batch exists only in the ungrouped ordering; under grouped ordering
there is nothing left to separate.

Caveats that bound this: one run per cell (no seed replicate of any arm), zero-shot with the navsim
action normalizer, 4k of an 8k cosine (LR still high), and the deltas are over 12,146 sliding
windows (~136 independent NAVSIM scenes, adjacent windows share 11 of 12 future steps), so the
window-level |t| overstates precision by roughly 1.4×. Do not read the three near-zero deltas as
"grouping is free" — they are the seeds whose ungrouped run was already in the low cluster.

### Paired CTS − BF16 and loss rel error, all 24 cells

Δ = CTS − BF16 in PDMS, fraction of 1 (CSV units). **rel** = mean over steps 201-4000 of
`(EMA0.9_CTS − EMA0.9_BF16) / EMA0.9_BF16` on the per-step `{'loss': ...}` series, `E_1 = L_1`;
positive means the CTS loss is higher. PDMS repeats the eval table so each pair reads in one row.

| seed | kind | grouped BF16 | grouped CTS-196 | Δ | grouped rel % | ungrouped BF16 | ungrouped CTS-196 | Δ | ungrouped rel % |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | good | 0.469801 | 0.473674 | +0.003873 | −0.005 | 0.471651 | 0.455784 | −0.015867 | +0.008 |
| 43 | bad | 0.468896 | 0.474722 | +0.005826 | +0.033 | 0.605056 | 0.481906 | **−0.123150** | **+3.666** |
| 44 | good | 0.484443 | 0.482605 | −0.001838 | −0.076 | 0.453262 | 0.460078 | +0.006816 | +0.034 |
| 45 | good | 0.479619 | 0.479319 | −0.000300 | −0.026 | 0.590704 | 0.587423 | −0.003281 | −0.094 |
| 47 | bad | 0.476540 | 0.471945 | −0.004595 | +0.102 | 0.604486 | 0.478061 | **−0.126425** | **+3.836** |
| 50 | bad | 0.478609 | 0.478630 | +0.000021 | +0.096 | 0.595664 | 0.464750 | **−0.130914** | **+3.985** |
| **mean, 6 seeds** | | **0.476318** | **0.476816** | +0.000498 | | **0.553471** | **0.488000** | −0.065471 | |

- Grouped: |Δ| ≤ 0.006 at all six seeds and |rel| ≤ 0.11 %, the same verdict as the 4k EMA 0.99
  grid (±0.002 nats). Ungrouped: −0.123 / −0.126 / −0.131 at 43/47/50 with +3.7-4.0 % rel,
  and |Δ| ≤ 0.016 with |rel| ≤ 0.09 % at 42/44/45. Loss and score locate the penalty on the same
  three seeds and only in the ungrouped ordering.
- The rel column tracks Δ, not the level. Grouped 47/50 carry +0.10 / +0.10 % rel against
  Δ −0.0046 / +0.0000, i.e. the loss gap is still positive but far below the ungrouped 3.7-4.0 %.
- The grouped/ungrouped level gap (12 arms each, s43 included: 0.476567 vs 0.520735) is not a loss
  effect: grouped BF16 ends at a lower 4k EMA 0.99 loss than ungrouped at four of six seeds
  (42, 44, 47, 50) and higher at 43 and 45. It is the 4k zero-shot instability quantified above,
  so only the paired columns carry a comparison.

Loss curves: `visualizations/loss-trajectories/seed-pairs-s{42,43,44,45,47,50}-bf16-vs-cts196-grouped-ungrouped.png`,
generated by `build_seed_pairs_grouped_vs_ungrouped.py` in the same directory.

### Late evals (13:00 on a54, 2026-12-09)

`zeroshot4k_prep_eval_views.sh` prepared 22 views but the `EVALS` arrays in
`run_grouped6_node.sh` queued only 18, so two ready CTS-grouped views were never launched. Both
were armed at 13:00 on a54 from the 2026-12-08 checkpoints and completed before the jump-host
outage:

| Eval tag | Checkpoint source under `/mnt/sfs_turbo/lmc/runs/` | PDMS | Finished |
|---|---|---|---|
| `zs4k_cts196_s47_grouped` | `grouped_20261208/pt_cts196_mb12_grouped_s47_o47_4000` | 0.471945 | 13:23:39 |
| `zs4k_cts196_s50_grouped` | `grouped_20261208/pt_cts196_mb12_grouped_s50_o50_4000` | 0.478630 | 13:50:56 |

Runner: `ops_zeroshot4k_20261208/arm_two_cts_evals_a54.sh` in tmux `twocts-a54` — gate 13:00, then
a 15-minute grace before any PID reclaim. a54 was free at the gate (the tenant that had held it at
12:51 released by 12:56), so no process was killed. At 13:54 the jump host `ecs-gy` rebooted and
took every reverse tunnel with it, which made the nodes unreachable for ~12 minutes; both evals had
already finished and their `.DONE` markers were intact when access returned at 14:06.

### Sampler fix required by seed 44

The first arm of the batch (a52 BF16 s44) failed three times in three minutes with
`RuntimeError: grouped-order could not repair a small-tail remainder`, raised on all eight ranks
before any step. It is deterministic in the data path and precision-independent, so it would have
hit CTS s44 identically.

Cause: the tail packer repairs a dead-end by borrowing a complete block from another scene, but its
donor search only inspected scenes already in the tail heap. A scene whose tail is `0` never enters
that heap, so its spare complete blocks were invisible and the packer declared failure while
hundreds of borrowable blocks existed.

Fix (`reference/Qwen2.5-VL/qwen-vl-finetune/qwenvl/dataset/data_qwen_vla.py`,
`_scene_grouped_pair_order`): fall back to the most block-rich scene regardless of heap membership
(rank-tiebroken for determinism) and, when that donor is not in the heap, push it back with one
full block of tail mass so the normal split path consumes it. Nothing else changes, so seeds that
already worked are byte-identical.

Verified CPU-only with `tools/zyc/validate_grouped_order.py --order-seed N` on the real 768k prefix:

| order seed | pure | mean scenes/block | max | set_equal |
|---|---:|---:|---:|---|
| 42 | 0.7049 | 1.295 | 2 | ✔ |
| 43 | 0.7028 | 1.297 | 2 | ✔ |
| 44 | 0.7062 | 1.294 | 2 | ✔ |
| 45 | 0.7003 | 1.300 | 2 | ✔ |
| 47 | 0.7008 | 1.299 | 2 | ✔ |
| 50 | 0.7032 | 1.297 | 2 | ✔ |

All six pass with `max=2` scenes per block, zero duplicate VA pairs and `sorted(grouped) ==
sorted(reference)`. The fix is applied on the box checkout and mirrored in the local tree
(md5 `bc2035211286e8f5dadd3cd65dfef1e3` both sides) but **is not committed**.

### Operations and verification

- Primary scripts:
  `/mnt/sfs_turbo/lmc/ops_grouped6_20261209/queue_grouped6_20261209.sh`,
  `run_grouped6_node.sh`, `zeroshot4k_prep_eval_views.sh`, and `grouped6_watchdog.sh`.
- Node training/eval logs: `ops_grouped6_20261209/{a51,a52,a53,a54}.{queue,chain,monitor}.log`
  plus per-arm `<tag>.out`.
- The watchdog checked status every 30 minutes and, after midnight, reclaimed non-project NPU
  holder PIDs every minute while preserving the node's `zyc-w0` container cgroup.
- A CTS probe validation initially failed only because the queue launched
  `tools/zyc/validate_grouped_probe.py` from `/root`. Independent validation passed on every
  affected CTS run, and `/root/tools -> /mnt/sfs_turbo/lmc/DriveVLA-W0/tools` was installed on
  all four nodes for the remaining CTS transition.
- Eval-view preparation initially logged `PREP: FAILED` because nodes raced a51's still-finalizing
  CTS s44 checkpoint. All 22 prepared views were subsequently ready and all 20 evals ran.
- Exactly 20/20 eval tags of this batch have `scenes=12146` and `.DONE`; no training or eval
  `NEEDS_ATTENTION` markers remain. Adding the four s43 cells from 2026-12-08, the 6-seed ×
  2-precision × 2-ordering matrix is complete at 24/24.
- Access outage, 2026-12-09 13:54–14:06: `ecs-gy` rebooted and every reverse tunnel into it died
  (a51 is `127.0.0.1:23680` on that host), so all nodes were unreachable. Training and evals live
  in tmux on the nodes and were unaffected; both late evals finished before the reboot.
- Final SFS headroom after evaluation: **1.9 TB**.

## 2026-12-10 — grouped-order 8k resume and zero-shot eval (s42/s43)

Completed the grouped-order s42/s43 8k resumes and their full NAVSIM evaluations on the reserved
a51/a52 window. All four training arms reached `TRAIN_EXIT=0`, `samples=768000`, and
`checkpoint-8000`; all four evaluations scored all **12,146** navtest scenarios. Final eval
completed at **08:49:02 CST**, before the 09:00 deadline.

### Queue and scores

| Node | Arm | Run directory under `/mnt/sfs_turbo/lmc/runs/` | Training finished | PDMS |
|---|---|---|---:|---:|
| a51 | CTS-196 s42/o42 | `grouped6_20261209/pt_cts196_mb12_grouped_s42_o42_4000` | 03:59 | **0.4814751** |
| a52 | CTS-196 s43/o43 | `grouped_20261208/pt_cts196_mb12_grouped_s43_o43_4000` | 03:57 | **0.4750153** |
| a51 | BF16 s42/o42 | `grouped6_20261209/pt_bf16_mb12_grouped_s42_o42_4000` | 08:03 | **0.4768598** |
| a52 | BF16 s43/o43 | `grouped_20261208/pt_bf16_mb12_grouped_s43_o43_4000` | 08:07 | **0.4773862** |

Run-directory audit (**4/4**; exact absolute paths):

```text
a51 CTS : /mnt/sfs_turbo/lmc/runs/grouped6_20261209/pt_cts196_mb12_grouped_s42_o42_4000
a52 CTS : /mnt/sfs_turbo/lmc/runs/grouped_20261208/pt_cts196_mb12_grouped_s43_o43_4000
a51 BF16: /mnt/sfs_turbo/lmc/runs/grouped6_20261209/pt_bf16_mb12_grouped_s42_o42_4000
a52 BF16: /mnt/sfs_turbo/lmc/runs/grouped_20261208/pt_bf16_mb12_grouped_s43_o43_4000
```

These are the complete set of four training run directories for this batch. The 4k-to-8k resume
kept writing into the existing run directory, so checkpoint-4000 and checkpoint-8000 are both
inside each path above.

Each arm resumed from its existing checkpoint-4000 on the original 8k cosine schedule and pinned
768,000-pair budget. Training and evaluation completed for CTS by 05:16 and BF16 by 08:49.

Evaluation output and score CSVs:

```text
a51 CTS JSON:
  /mnt/sfs_turbo/zyc/drivevla-w0-zyc/navsim_workspace/eval_zs8k_cts_s42_full/json_output
a51 CTS CSV:
  /mnt/sfs_turbo/zyc/drivevla-w0-zyc/navsim_workspace/exp/eval_zs8k_cts_s42_full/2026.12.09.21.05.55/2026.12.09.21.11.00.csv
a52 CTS JSON:
  /mnt/sfs_turbo/zyc/drivevla-w0-zyc/navsim_workspace/eval_zs8k_cts_s43_full/json_output
a52 CTS CSV:
  /mnt/sfs_turbo/zyc/drivevla-w0-zyc/navsim_workspace/exp/eval_zs8k_cts_s43_full/2026.12.09.21.11.30/2026.12.09.21.16.43.csv
a51 BF16 JSON:
  /mnt/sfs_turbo/zyc/drivevla-w0-zyc/navsim_workspace/eval_zs8k_bf16_s42_full/json_output
a51 BF16 CSV:
  /mnt/sfs_turbo/zyc/drivevla-w0-zyc/navsim_workspace/exp/eval_zs8k_bf16_s42_full/2026.12.10.00.20.31/2026.12.10.00.25.36.csv
a52 BF16 JSON:
  /mnt/sfs_turbo/zyc/drivevla-w0-zyc/navsim_workspace/eval_zs8k_bf16_s43_full/json_output
a52 BF16 CSV:
  /mnt/sfs_turbo/zyc/drivevla-w0-zyc/navsim_workspace/exp/eval_zs8k_bf16_s43_full/2026.12.10.00.43.49/2026.12.10.00.48.57.csv
```

### Recovery and automation

- Initial CTS starts at 00:30 failed on VLLM/NPU contention: a51 with an AICPU/HCCL error and a52
  with NPU OOM. A second start at 00:35 advanced but was externally preempted at 00:38 by a
  control SSH from 10.0.16.12, which sent SIGKILL to all eight ranks on both nodes.
- `tools/zyc/watchdog_resume_8k_20261210.sh` relaunched the queue from the newest valid checkpoint
  after unexpected exits. `tools/zyc/guard_foreign_vllm_20261210.sh` prevented respawned foreign
  VLLM holders from reclaiming the reserved cards. Both guards expired at 09:00.
- `tools/zyc/eval_ckpt.sh` now hydrates processor metadata missing from intermediate HF
  checkpoints, reuses complete 12,146-action inference output, flushes before PDMS, and emits
  `EVALDONE` only after successful scoring.
- `tools/zyc/queue_resume_8k_eval_20261209.sh` now detects scores in the authoritative NAVSIM
  `exp/eval_*` directory and no longer records `QUEUE_COMPLETE` when an arm was merely skipped.
  The BF16-time gate was adjusted from the over-conservative 250 minutes to 175 minutes using the
  observed runtime.

## 2026-12-11 — NAVSIM SFT from the grouped-8k seed-42 checkpoints, a53/a54 (PASS, 2 cells)

The 12-10 batch left four scored cells at 8k pretrain, all grouped (see that section). The 4k
matrix has six seeds; the SFT level had **no** mb12 cell at all, so this batch opened that axis
with seed 42 in both precisions — the arm that had never been carried past zero-shot pretrain
eval.

### Recipe

- Init: the **run root** of the grouped 8k arm, which is the step-8000 export
  (`trainer_state.json` `global_step: 8000`, shards written seconds after `checkpoint-8000/`).
  The `_4000` in the directory name is the creation name, not the step.
- NAVSIM 2VA SFT: `navsim2va_ross`, `navsim_emu_vla_256_144_trainval_pre_1s.pkl`, 4000 steps,
  bs 6 x 8 = 48, ga 1, `scripts/sft/zero2.json`, lr 1e-5, warmup 200, cosine, wd 0.001,
  `GC=False`, seed 42, `deterministic=True`, `remove_dropout=True`.
- CTS arm: `HIF8=cts`, `HIF8_IGNORE=lm_head`, `HIF8_INTERVAL=200` → log prints
  `量化 196 个 Linear`. BF16 arm: `HIF8=` off.

### Execution matrix

Paths: `RUNS=/mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs`, `W=/mnt/sfs_turbo/zyc/drivevla-w0-zyc`,
`OPS=/mnt/sfs_turbo/lmc/ops_sft8k_20261211`. Both ran inside container `zyc-w0`.

| Node | Arm | Init (under `/mnt/sfs_turbo/lmc/runs/`) | SFT window (CST) | SFT output | Eval tag | PDMS |
|---|---|---|---|---|---|---:|
| a53 | BF16 s42 | `grouped6_20261209/pt_bf16_mb12_grouped_s42_o42_4000` | 07:23:46 → 09:05:01 | `RUNS/sft8k_bf16_s42` | `sft8k_bf16_s42` | **0.687433** |
| a54 | CTS‑196 s42 | `grouped6_20261209/pt_cts196_mb12_grouped_s42_o42_4000` | 07:23:39 → 09:06:56 | `RUNS/sft8k_cts196_s42` | `sft8k_cts196_s42` | **0.761083** |

Both: 4000/4000 steps at **1.53 s/step**, `TRAIN_EXIT=0`, export 1569 tensors / 2 shards /
6.77 GB, 6.4 GB on disk each. Evaluations: 09:05→09:27 and 09:07→09:33, i.e. **22–26 min
each**, run concurrently on the two nodes with scoring serialized — far below the 42–77 min
single-node figures from 12-10, so concurrent inference is the faster path whenever two nodes
are available.

### Results

| Arm | PDMS | vs the 11-29 pretrain→SFT family |
|---|---:|---|
| BF16 s42 | 0.687433 | 0.857166 / 0.853750 / 0.852853 at s42/43/44 |
| CTS‑196 s42 | 0.761083 | 0.857737 / 0.746942 / 0.790734 (168/i10) at s42/43/44 |

CTS is **+7.4 pd above BF16** in this pair, the opposite sign to the 11-29 chain at s42
(BF16 0.8572 vs HiF8 0.8577, a tie). Two facts bound that reading: n = 1 per cell, and the
init here is the grouped 8k arm on the mb12 `disjoint_2va` corpus, not the 11-28 holdout
recipe those 0.85 numbers came from. The absolute level (0.69/0.76 vs 0.85) says the same
thing from the other side: this init is **not** equivalent to `pt_bf16_holdout_20261128`, so
the pair is internally comparable but not comparable to the 11-29 chains.

### The 02:00–07:00 window that was lost (a51/a52)

The first attempt was armed on a51/a52 with a 02:00 gate. Both SFTs were killed by their own
reclaim guard: it preserved processes by `cmdline` containing `sft8k`, but torchrun's worker
ranks carry generic argv, so it SIGTERM'd our own ranks at 272 steps (a51, 02:11:48) and 909
steps (a52, 02:27:45). The node script then exited with `NEEDS_ATTENTION` and nothing
relaunched it for 4.5 h: the 30-minute monitor had been created with the Code Mode automation
API (fires a prompt into a live session) instead of a T3 scheduled task, and the harness log
shows no activity at all between 01:00 and 06:00 CST, so no fire occurred inside the failure
window.

Fix, applied before this batch: the guard now preserves (a) the `zyc-w0` container cgroup,
(b) any process whose `/proc/<pid>/environ` carries `SFT8K_JOB=1` (set on every launch, so it
is inherited by all ranks), and (c) `cmdline` containing `sft8k`. Monitoring moved to a T3
scheduled task plus a host-side watchdog (`OPS/watchdog.sh`, relaunch only when the tmux
session **and** the queue process are both gone, duplicate-safe). Across this batch the guard
logged **zero** kills.

### Operations and verification

- Scripts (SFS, not the repo): `OPS/run_sft8k_node.sh` (a54, CTS), `OPS/run_sft8k_a53.sh`
  (a53, BF16), `OPS/watchdog.sh`, `OPS/STATUS.md`.
- `zyc-w0` did not exist on a53; it was recreated from the a54 image
  (`cann:9.2.0-950-openeuler24.03-py3.12`, 13 devices, privileged, host net/ipc, 64 g shm) and
  verified inside with `torch_npu.npu.device_count() == 8`.
- Both evals: 12,146 scenes, 36,438 JSON files per arm, score CSV
  `W/exp/eval_sft8k_<arm>_full/2026.12.11.01.{21,27}.*/2026.12.11.01.{27,32}.*.csv`.
- A 20-step smoke preceded each arm (BF16 code path, load-test only) and passed in ~2 min;
  the CTS arm's real log then confirmed the 196-Linear quantisation.

### Not established

- Whether the CTS > BF16 sign at s42 survives a second seed, an s43 cell, or a different init
  (the 12‑08 grouped cells s43/s47/s50 are still pretrain-eval only).
- Any statement about the 4k→8k pretrain comparison at the SFT level: only the 8k init was
  run here, so the second 4k of pretraining is not isolated.
- The 0.687 BF16 cell is the lowest pretrain→SFT number on record; before quoting the pair
  against the 11-29 family, confirm both used the same `navtest_qwen_2va.pkl` view set — the
  eval helper is shared, but that was not re-verified for this batch.

## 2026-12-12/13 — amax-key bucketing: measurement, order construction, five runs

Scene-grouped ordering (12-window blocks) collapsed the CTS/BF16 divergence but cost a whole score
basin on seed 43 (46.890 vs 60.506 at 4k). This batch replaces the proxy — "batches that share a
scene" — with the quantity the hypothesis is actually about: **batches that share an activation
scale**. Everything below is per-sample amax of the backward tensor at the 196 quantised Linears
(`role=g`, `_quant(g2, BWD_DST_MAX, ...)`), never the forward activations, which take the
`npu_dynamic_quant` path before the probe is reached.

### 1. Measurement (full pool, base model)

A frozen pass over the pinned 768k pairs at 8000 steps x 96 samples (BS=12, GA=1, lr 1e-12,
`SHUFFLE=False`, `ORDER_SEED=42`) recorded per-sample amax on 13 layers x 7 modules = **91 label
rows per sample**, 69,888,001 rows / 6.5 GB. The probe was extended for this: `HIF8_LAYER_PER_SAMPLE=1`
reduces over every axis except the batch dim (`PROBE_BS`), because at BS=12 the stock writer reduces
the whole micro-batch to one amax.

Key = median over the 91 labels of `log2(amax)` minus that label's median over samples.

| set | p1 | p10 | p50 | p90 | p99 | low at −2.43 |
|---|---:|---:|---:|---:|---:|---:|
| base model, full pool | −6.62 | −3.83 | 0.00 | +2.06 | +2.52 | **17.8 %** |
| our grouped 8k ckpt, 2,400 samples | −5.94 | — | +0.09 | +0.80 | +4.47 | 29.1 % |

Validation, in order of strength:

- **exact reproduction** of zyc's `groups.csv` on the same 2,400 windows: Spearman 1.0000, key
  diff 0.000, bucket agreement 2400/2400 (low 661 = 27.5 %). The row order, the 12-samples-per-step
  layout and the key definition all match.
- **stable across training**: 4k vs 8k of the same run, 0.930 / 99.5 % bucket agreement.
- **transfers across models**: their 8k ckpt vs ours 0.897 / 98.1 %; theirs vs our 4k 0.863 / 98.0 %.
- **per-sample loss is not a substitute**: Spearman(loss, key) = **0.073**, bucket agreement 63.4 %
  against a 70.9 % constant-class baseline; the groups differ by 0.13 nats of loss while their
  gradient amax differs ~78x and their energy 14,362x. Supervised-token counts are identical
  (median 12 in both).

### 2. Order construction

`tools/zyc/build_bucket_order.py` sorts a stream prefix by key, fills each batch of 12 from as many
distinct **stream-position bands** as the local key window allows, then shuffles batch order with a
seed. `validate_bucket_order.py` asserts the permutation and reports key spread, band diversity and
the low-group share. `tools/zyc/reindex_keys.py` moves keys between order seeds through both
`randperm`s — valid because amax is a property of the sample's own activations, independent of its
batch mates.

The stratification is not cosmetic: `corr(key, stream index) = −0.496`. The first ~20 % of the pinned
pool is systematically high-amax (decile means +2.18, +1.45 against −0.3…−1.6 for the rest), so a
naive sort-by-key produces batches that are also one corpus region — scene blocking under another
name. The builder's band requirement is what breaks that.

| order | within-batch key range (median / p90) | position bands per batch | all-low batches |
|---|---|---:|---:|
| random (reference) | 6.808 / 8.881 | — | 0 % |
| naive sort-by-key (4k) | 0.0001 / 0.0006 | ~1 | — |
| **stratified, 4k prefix (s43)** | **0.002 / 0.014** | **12 (p10 11)** | 17.7 % |
| **stratified, full 8k (s43)** | **0.001 / 0.007** | **12 (p10 11)** | 17.7 % |

### 3. Execution matrix

Roots: `RUNS=/mnt/sfs_turbo/lmc/runs`, `OPS=/mnt/sfs_turbo/lmc/ops_sft8k_20261211`,
`X=/mnt/sfs_turbo/lmc/amaxscan_20261212`. All runs inside container `zyc-w0`, init
`/mnt/sfs_turbo/models/Qwen3-VL-2B-Instruct`, mb12 x 8 = gbs 96, `disjoint_2va`, `DATA_SEED=42`,
`SEED=43`, `ORDER_SEED=43`, `SAVE_STRATEGY=no` (root export only).

| Arm | Order file | Run directory | Node | Window (CST) | Eval tag |
|---|---|---|---|---|---|
| BF16 s43/o43, 4k of 8k | `X/order_bucket_4k_strat_s43.npy` | `RUNS/bucket_20261212/pt_bf16_mb12_bucket_s43_o43` | a53 | 12-12 18:53:26 → 21:42:05 (2 h 49 m, 2.47 s/step) | `zs4k_bf16_s43_bucket` |
| CTS-196 s43/o43, 8k | `X/order_bucket_8k_s43.npy` | `RUNS/bucket_20261213/pt_cts196_mb12_bucket_s43_o43` | a51 | 12-13 00:43:26 → export 06:25:50, eval done 06:51:32 | `zs8k_cts196_s43_bucket` |
| BF16 s43/o43, 8k | `X/order_bucket_8k_s43.npy` | `RUNS/bucket_20261213/pt_bf16_mb12_bucket_s43_o43` | a53 | 12-13 00:30:35 → export 06:05, eval done 06:28:15 | `zs8k_bf16_s43_bucket` |

Supporting artifacts: `X/keys.npy` (768k, ORDER_SEED=42 stream), `X/keys_s43.npy` (re-indexed),
`X/order_bucket_8k_s43.npy`, and the 2,400-sample probe passes under
`/mnt/sfs_turbo/lmc/amaxprobe_20261211/{A_theirs8k,B_ours8k,C_ours4k_hydrated,D_ours8k_wide}/layer.csv`.
Launchers: `OPS/run_bucket_bf16.sh` (4k), `OPS/run_bucket_8k.sh` (8k + eval).

### 4. Results

**4k BF16, bucket vs its ungrouped reference:**

| metric | bucket | reference | delta |
|---|---:|---:|---:|
| 4k EMA 0.99 | 1.4294 | 1.4103 | +0.019 nats |
| zero-shot PDMS | 0.466764 | 0.605056 | **−13.83 pd** |

**8k pair, bucket vs ungrouped and against scene grouping:**

| arm | 8k EMA 0.99 | PDMS | ungrouped ref | Δ | scene-grouped 8k |
|---|---:|---:|---:|---:|---:|
| CTS-196 s43 | 1.3051 | 0.504180 | 0.484876 | **+1.93 pd** | 0.475015 |
| BF16 s43 | 1.3129 | 0.514406 | 0.627171 | **−11.28 pd** | 0.477386 |

Pair tracking, the metric this was built for:

| ordering | CTS − BF16 (PDMS) | EMA0.9 loss rel |
|---|---:|---:|
| ungrouped (12-03/12-05 references) | −14.23 pd | +3.666 % over 201-4000 |
| scene-grouped (12-09) | −0.24 pd | ≤0.11 % |
| **amax-bucketed (this batch)** | **−1.02 pd** | **−0.241 % over 201-8000** |

### 5. What this establishes, and what it does not

- **Established:** the key is reproducible, stable across 4k→8k (0.93) and transfers across models
  (0.86-0.90), so a static bucketing built from one frozen pass is defensible. Loss cannot stand in
  for it (0.073).
- **Established:** amax bucketing closes the CTS/BF16 divergence as effectively as scene grouping
  (−1.02 pd vs −14.23 pd ungrouped; −0.24 % vs +3.67 % rel).
- **Established:** it does so by **pulling BF16 out of its 0.63 basin**, not by lifting CTS (which
  gains +1.9 pd). At 8k the pair meets at ~0.51, between ungrouped (0.63 / 0.48) and scene-grouped
  (0.477 / 0.475).
- **Not established:** whether the ~11 pd BF16 cost is the ordering or the 17.7 % all-low batches.
  Both are present in every bucket arm and this design cannot separate them.
- **Not established:** whether bucketing is level-neutral on a seed without a basin. s42 ungrouped
  is 47.165 (BF16) / 45.578 (CTS) and has never been run under a bucket order.
- **Not established:** that the 0.627 BF16 s43 reference is reproducible — the basin has been
  measured once, and every ordering claim here rests on it.

### 6. Operational notes

- The first probe patch reduced over `t.shape[0]` and ignored `HIF8_PROBE_LABELS` in the layer
  writer; with `{rank}` also not expanding for `HIF8_LAYER`, all 8 ranks wrote one file and it grew
  to **215 GB in 20 minutes** before being killed. Fixed by an explicit `PROBE_BS`, a rank column
  and a label filter; the current writer produces 8,736 rows/step.
- `run_bucket_8k.sh` was edited (adding the a53 case) while a51's bash was mid-execution of the same
  file, which left that shell reading shifted content; a51 sat in its gate loop for 12 minutes until
  restarted. Editing a running script invalidates bash's read offset — edit, then restart.
- A `pkill -f "run_bucket_8k.sh cts"` issued from the same `ssh` command line killed its own shell
  before the relaunch. Kill by explicit PID only.

### 7. Next actions — the knob ladder

The 12-13 pair cannot separate the two explanations for the −11 pd (`ordering per se` vs `17.7 % all-low
batches`), because every bucket arm contains both. The ladder below isolates them one knob at a time,
holding the seed (s43/o43), the 8k schedule, the sample multiset and the stratification fixed.

**Band width (finished 12-13).** Widening the key band keeps the scale far tighter than random while
halving the dead-step fraction. The result is non-monotone: band 2 lifts BF16 to 0.6387, band 4 drops
it to 0.4850 at the same 9.0 % all-low; see §9 for the run table.

| composition | within-batch key spread | all-low batches | PDMS | EMA 0.99 |
|---|---:|---:|---:|---:|
| bucket, band 0.001 (degenerate) | 0.001 | 17.7 % | 0.514406 | 1.3129 |
| **bucket, band 2** (a52) | **1.78** | **9.0 %** | **0.638697** | **1.2147** |
| **bucket, band 4** (a54) | **2.79** | **9.0 %** | **0.484959** | **1.3709** |
| random mixing | 6.81 | 0 % | 0.627171 | 1.2601 |

Orders: `X/order_band{2,4}_8k_s43.npy`, built with `build_bucket_order.py --band N`, gate 12-13
09:10, both nodes, evals included. Reading rule: if PDMS climbs toward 0.627 as the band widens, the
cost was the dead steps; if it is flat, homogenising the stream costs regardless of how wide the band is.

**Not started, ranked.**

| # | knob | concrete change | what it settles | cost | verdict |
|---:|---|---|---|---:|---|
| 1 | order replicate | builder `--seed` changed, same batch composition | error bar on 0.514 (is it a level or a draw) | 2 h 49 m at 4k | do it only if the band result lands within ~2 pd of the 0.627 reference |
| 2 | seed without a basin | bucket order on s42/o42 (ungrouped BF16 47.165, CTS 45.578) | whether bucketing is level-neutral where no basin exists — the only cell that generalises | 2 × 5.5 h, or 2 × 2 h 49 m at 4k | **highest value after the ladder**; every current claim is s43-only |
| 3 | low-group handling | drop the 17.8 % low samples, or sample them every other epoch | dead steps directly | 5.5 h | strong discriminator, but a recovery is ambiguous (fewer dead steps vs a different training distribution) |
| 4 | grouping variants | `PAIR_ORDER_BLOCK` 6 / 24, `PAIR_ORDER_GROUP_PREFIX` 96000 | whether the scene-grouping loss scales with adjacency or is flat in block size | 3 h each | only if scene grouping stays a live option |
| 5 | threshold | cut at −1.0 or −4.0 instead of −2.43 | sensitivity to where the easy/hard line is drawn | 5.5 h | skip: the distribution's valley is empty (1.3 % of samples within 0.5 binade of the cut), so moving inside it changes little |

**Before any of the above**, two 25-minute checks that gate the interpretation: re-evaluate the ungrouped
BF16 s43 8k checkpoint (currently 0.627171, measured once) to confirm the basin is reproducible, and the
same for CTS (0.484876). If either drifts, the −11 pd has no stable baseline and the ladder is measuring
noise.

**Reproduction pointers.** Code: `PAIR_ORDER_MODE=bucket` + `_bucket_pair_order` in
`data_qwen_vla.py` (local commit `9a581a6`, box `203ac3d` — landed as a patch because the box could not
reach GitHub), `tools/zyc/{build_bucket_order,validate_bucket_order,reindex_keys}.py`. Data:
`X/keys.npy`, `X/keys_s43.npy`, `X/order_bucket_4k_strat_s43.npy`, `X/order_bucket_8k_s43.npy`,
`X/order_band{2,4}_8k_s43.npy`. The band path had two bugs worth remembering: the cap was inert
because the 240-sample fill window always sat inside 0.001 binades, and the first interleave dropped
samples so the order was not a permutation — both are fixed and the validator (`OK`) is the gate.


### 8. Tier 2 — the 4k pair at s42/o42 (2026-12-13, a51 CTS + a53 BF16)

This settles item 2 of the ladder in §7 (bucketing on a seed without a basin), and its result is the
opposite of what that row expected: bucketing is not level-neutral at s42 either.

The s43 runs could not separate "bucketing costs the level" from "bucketing removes one basin".
s42/o42 has no basin (ungrouped 0.471651 BF16 / 0.455784 CTS), so the same treatment was repeated
there. Same order file (`X/order_bucket_4k_strat.npy`, built on the s42 stream: 32,000 batches,
within-batch key range 0.001, 9.3 % all-low versus 17.7 % on the s43 stream), 4,000 of 8,000 steps,
base init, mb12 gbs96, `disjoint_2va`, `DATA_SEED=42`, `SEED=42`, `ORDER_SEED=42`.

| Arm | Run directory | Node | Window (CST) | Eval tag |
|---|---|---|---|---|
| CTS-196 s42/o42, 4k | `RUNS/bucket_s42_20261213/pt_cts196_mb12_bucket_s42_o42` | a51 | 08:20:19 → export 11:07:25, eval done 11:51:17 | `zs4k_cts196_s42_bucket` |
| BF16 s42/o42, 4k | `RUNS/bucket_s42_20261213/pt_bf16_mb12_bucket_s42_o42` | a53 | 08:20:25 → export 11:06:17, eval done 11:28:54 | `zs4k_bf16_s42_bucket` |

Launcher: `OPS/run_bucket_4k.sh`; logs `OPS/bucket4k_{cts,bf16}.log`.

**Results, all four bucket cells against their ungrouped references:**

| seed | arm | ungrouped PDMS | bucket PDMS | Δ | ungrouped EMA | bucket EMA | Δ loss |
|---|---|---:|---:|---:|---:|---:|---:|
| 42 | BF16 | 0.471651 | **0.596434** | **+12.48 pd** | 1.5014 | 1.3530 | **−0.148** |
| 42 | CTS-196 | 0.455784 | 0.458600 | +0.28 pd | 1.5012 | 1.4409 | −0.060 |
| 43 | BF16 | 0.627171 | 0.514406 | **−11.28 pd** | 1.2601 | 1.3129 | +0.053 |
| 43 | CTS-196 | 0.484876 | 0.504180 | +1.93 pd | 1.4083 | 1.3051 | −0.103 |

**The same treatment lifts s42 BF16 by 12.5 pd and drops s43 BF16 by 11.3 pd**, and the loss moves
with the score in every cell. What separates the two precisions is their spread, not their mean:

| arm | four cells | range |
|---|---|---:|
| CTS-196 | 0.4558 / 0.4586 / 0.4849 / 0.5042 | **4.6 pd** |
| BF16 | 0.4717 / 0.5964 / 0.6272 / 0.5144 | **15.6 pd** |

So "CTS does not track BF16 for some seeds" is BF16 variance, not CTS variance. CTS is the stable
arm; BF16 lands in one of two modes (~0.47 or ~0.60–0.63) depending on the ordering draw, and both
scene grouping and amax bucketing change which draw you get rather than fixing anything.

**Design consequence:** at 4k the ordering lottery is ±12 pd while the quantisation difference is
1–2 pd, so a single run per cell cannot resolve it. Any further ordering or precision comparison
needs n ≥ 3 order seeds per cell and a distribution comparison; the earlier single-run contrasts in
this document (grouped vs ungrouped at s43, bucket vs ungrouped at s42) are one draw each.

**Not established:** whether BF16's mode is predictable before the run — the 4k EMA does separate
the four cells (1.26 / 1.31 / 1.35 for the high mode against 1.50 for the low one), which would make
an n=1 screen possible, but that is four points and not a calibration.

### 9. Band-width ladder — the s43/o43 8k arms (2026-12-13, a52/a54 BF16 + a53 CTS)

§7 left the band table at *running*. Both BF16 arms finished and evaluated on 12-13; the CTS-196
band-2 arm finished on a53 at 21:02:30 and evaluated at 21:25:16. Setup is identical to §3 except
the builder's `--band`: same s43/o43 stream, 8k schedule, base init, mb12 x 8 = gbs 96,
`disjoint_2va`, `DATA_SEED=43`, `SEED=43`, `ORDER_SEED=43`, root export only, inside `zyc-w0`.

| Arm | Order file | Run directory | Node | Window (CST) | Eval tag | PDMS | 8k EMA 0.99 | 4k EMA 0.99 |
|---|---|---|---:|---|---|---:|---:|---:|
| BF16 band 2 | `X/order_band2_8k_s43.npy` | `RUNS/band_20261213/pt_bf16_mb12_band2_s43_o43` | a52 | 09:10:26 → train rc=0 14:40:59, eval done 15:04:35 | `zs8k_bf16_s43_band2` | **0.638697** | 1.2147 | 1.3137 |
| BF16 band 4 | `X/order_band4_8k_s43.npy` | `RUNS/band_20261213/pt_bf16_mb12_band4_s43_o43` | a54 | 09:11:08 → train rc=0 14:42:35, eval done 15:28:26 | `zs8k_bf16_s43_band4` | 0.484959 | 1.3709 | 1.4499 |
| CTS-196 band 2 | `X/order_band2_8k_s43.npy` | `RUNS/band_20261213/pt_cts196_mb12_band2_s43_o43` | a53 | 15:24:48 → train rc=0 21:02:30, eval done 21:25:16 | `zs8k_cts196_s43_band2` | **0.482865** | 1.3637 | 1.4075 |

Both BF16 evals report `succ=12146`; markers `OPS/bf16_s43_band2.pdms`, `OPS/bf16_s43_band4.pdms`.
The CTS arm prints `量化 196 个 Linear` (=1) and writes `OPS/cts_s43_band2.pdms` on completion.
Launchers/logs: `OPS/run_band_8k.sh <band> <node>` → `OPS/band{2,4}.log` + `band{2,4}_eval.out`;
CTS: `OPS/run_band2_cts_a53.sh` → `OPS/band2_cts.log` + `band2_cts.out`.

**Composition and result** (the band-0.001 and random rows are §3-§4):

| composition | within-batch key spread | all-low | PDMS | 8k EMA 0.99 |
|---|---:|---:|---:|---:|
| bucket, band 0.001 | 0.001 | 17.7 % | 0.514406 | 1.3129 |
| **bucket, band 2** | **1.78** | **9.0 %** | **0.638697** | **1.2147** |
| bucket, band 4 | 2.79 | 9.0 % | 0.484959 | 1.3709 |
| random | 6.81 | 0 % | 0.627171 | 1.2601 |

**The band response is not monotone.** Band 2 and band 4 sit at the same 9.0 % all-low fraction but
differ by 0.156 nats and **15.3 pd** (0.6387 vs 0.4850), so the dead-step share alone does not
explain the band effect; either the within-batch spread (1.78 vs 2.79) or the specific composition
draw does. At n=1 per band those are not separable.

BF16 100-step mean loss (same order seed, same schedule):

| step | band 0.001 | band 2 | band 4 |
|---:|---:|---:|---:|
| 2,000 | 1.492 | 1.441 | 1.530 |
| 4,000 | 1.385 | 1.312 | 1.453 |
| 6,000 | 1.319 | 1.221 | 1.387 |
| 8,000 | 1.315 | 1.218 | 1.374 |

Band 2's advantage over band 0.001 appears after 4k (0.073 nats at 4k, 0.097 at 8k); band 4 is worse
than both from 2k onward.

**Loss ranks PDMS at 8k, not at 4k.** Across the four BF16 ordering cells the 8k order is exact:
1.2147 → 0.6387, 1.2601 → 0.6272, 1.3129 → 0.5144, 1.3709 → 0.4850. At 4k it does not: band 0.001
and band 2 are only 0.073 nats apart at 4k (1.3868 vs 1.3137) but 12.4 pd apart at 8k, and band 4 is
the worst at both. So a 4k EMA is not a valid screen across orderings; the 8k endpoint is the
readout horizon.

Consequence for the current arm: the band-2 BF16 reference 0.6387 is one draw, and band 4 shows the
same-9 % region can also land at 0.485. The paired CTS readout can be stated against the band-2 BF16
draw, but "band 2 fixes BF16's level" is not a level claim until the band-2 cell is replicated
(§7 item 1).

**Result, CTS band 2.** The 8k EMA 0.99 is 1.3637 against BF16 1.2147: **+0.149 nats / +12.3 % rel**
(from +0.094 nats / +7.1 % at 4k; `rel = (EMA_cts − EMA_bf16)/EMA_bf16`, α=0.99, `E1=L1`). PDMS lands
at **0.482865**, i.e. **−15.58 pd** from BF16 band 2 and −2.13 pd from CTS's own band-0.001 arm
(0.504180). Tracking fails the ≤2-pd bar by a wide margin and the level did not survive: the pair
sits in the random-mixing regime (−14.23 pd), not the band-0.001 regime (−1.02 pd).

The loss-only projection (~0.49-0.52) was directionally right but ~1 pd high. Part of the 8k loss
gap is the +0.05 data-phase step at ~7.78k seen in BF16 (both arms share the order file), not a
smooth divergence; the smoothed 4k→8k widening (+7.1 % → +12.3 %) is still real.

Interpretation: band 2 restores BF16's 0.639 basin but does not fix CTS tracking. With band 0.001
(both ~0.51) and band 4 BF16 (0.485), the band knob moves BF16, not CTS — CTS's four ordering cells
are 0.4558 / 0.4586 / 0.4849 / 0.5042 (4.6 pd) against BF16's 15.6 pd.

Same-checkpoint repeatability (a54, fresh full inference, `_rep` tags): BF16 0.627171 → 0.630211
(+0.30 pd), CTS 0.484876 → 0.483094 (−0.18 pd), succ=12146 both. Measurement noise is ≤0.3 pd, so
the 15.6-pd pair gap is not an eval artefact.

### 10. Precision screens — the 4k table and the o_proj result (2026-12-14, a51/a52/a54)

The ordering ladder was exhausted (§9: CTS spans 4.6 pd over six cells, BF16 15.6 pd), so this batch
held the band-2 order and the 8k schedule fixed and changed the quantizer. Every 4k cell is
`checkpoint-4000` of the same `STEPS=8000` run (or `STOP_AT_STEP=4000`), so the 4k rows share data
order, LR prefix and seeds; the 8k column is the completed run. PDMS is the full 12,146-scene navtest;
EMA is α=0.99 with `E1=L1`.

| Arm | Order / run directory | Steps | HiF8 config | PDMS @ ckpt | EMA@4k | EMA@8k |
|---|---|---|---|---:|---:|---:|
| BF16 band 0.001 (ref) | `X/order_bucket_8k_s43.npy`; `RUNS/bucket_20261213/pt_bf16_mb12_bucket_s43_o43` ckpt-4000 | 8k run, 4k eval | off | 0.456493 | 1.3868 | 1.3129 |
| CTS-196 band 0.001 (ref) | same order; `RUNS/bucket_20261213/pt_cts196_mb12_bucket_s43_o43` ckpt-4000 | 8k run, 4k eval | cts, ignore `lm_head` (196) | 0.465770 | 1.3830 | 1.3051 |
| BF16 band 2 (ref) | `X/order_band2_8k_s43.npy`; `RUNS/band_20261213/pt_bf16_mb12_band2_s43_o43` ckpt-4000 | 8k run, 4k eval | off | 0.547647 | 1.3137 | 1.2147 |
| CTS-196 band 2 (ref) | same order; `RUNS/band_20261213/pt_cts196_mb12_band2_s43_o43` ckpt-4000 | 8k run, 4k eval | cts, ignore `lm_head` (196) | 0.469005 | 1.4075 | 1.3637 |
| BF16 lowdrop | `X/order_lowdrop_8k_s43.npy`; `RUNS/lowdrop_20261213/pt_bf16_mb12_lowdrop_s43_o43` ckpt-4000 | stopped ~4.6k | off | 0.539308 | 1.5544 | — |
| CTS-196 lowdrop | same order; `RUNS/lowdrop_20261213/pt_cts196_mb12_lowdrop_s43_o43` ckpt-4000 | stopped ~4.6k | cts, ignore `lm_head` (196) | 0.459583 | 1.6788 | — |
| **CTS-168 band 2** | `X/order_band2_8k_s43.npy`; `RUNS/precision_20261214/pt_cts168_mb12_band2_s43_o43` | 4k (`STOP_AT_STEP=4000`) | cts, ignore `lm_head,o_proj` (**168**) | **0.617641** | 1.3173 | — |
| CTS-DTS band 2 | same order; `RUNS/precision_20261214/pt_dts_mb12_band2_s43_o43` | 8k | dts, ignore `lm_head` (196), interval 10, `HIF8_DTS_HISTORY=16`, `HIF8_DTS_ALGO=max` | 0.479273 | 1.4077 | 1.3663 |

Eval tags: `zs4k_bf16_s43_bucket8k`, `zs4k_cts196_s43_bucket8k`, `zs4k_bf16_s43_band2`,
`zs4k_cts196_s43_band2`, `zs4k_bf16_s43_lowdrop`, `zs4k_cts196_s43_lowdrop`,
`zs4k_cts168_s43_band2`, `zs8k_dts_s43_band2`. Launchers/logs: `OPS/run_precision4k.sh`,
`OPS/run_precision8k.sh`, `OPS/eval_4k_refs_queue.sh` → `OPS/precision_*.log`,
`OPS/eval_4k_refs_queue.log`.

All PDMS values are checkpoint-4000 evals except DTS, which is the 8k endpoint. The band-2 CTS-196
8k endpoint is 0.482865 (§9).

**4k pair table.**

| order | CTS | BF16 | CTS−BF16 |
|---|---:|---:|---:|
| band 0.001 | 0.465770 | 0.456493 | **+0.93 pd** |
| band 2 | 0.469005 | 0.547647 | −7.86 pd |
| lowdrop | 0.459583 | 0.539308 | −7.97 pd |
| band 2, CTS 168 | **0.617641** | 0.547647 | **+7.00 pd** |

- **Dead-batch removal lifts BF16, not CTS.** The lowdrop order is the band-0.001 order rebuilt on
  the stream with key < −2.43 removed (631,656/768,000 = 82.25 %, 3 tail samples dropped to make the
  block count divisible by 12; 0 all-low batches, median spread 0.0009). At 4k it moves BF16
  **+8.28 pd** and CTS **−0.62 pd**: the treatment breaks a pair that tracked at +0.93 pd.
- **o_proj is the tracking culprit.** With `o_proj` excluded (168 vs 196 Linears) at the same band-2
  order and 4k checkpoint, CTS moves **+14.86 pd** (0.469005 → 0.617641) and **+7.00 pd over BF16**.
  The 4k EMA falls 1.4075 → 1.3173 (−0.090 nats) against BF16 1.3137. The EMA-smoothed relative
  error is **+0.27 %** (α=0.99, range −0.16…+0.42 %) versus **+7.1 %** for the 196-Linear arm; the
  band-0.001 pair was −0.24 %. CTS 168 sits in the tracking regime, 196 does not.
- **DTS is a null.** At 8k the smoothed scale gives EMA 1.3663 vs 1.3637 and PDMS 0.479273 vs
  0.482865 (−0.36 pd): decoupling the scale from the batch amax does nothing, so the batch-amax
  scale hypothesis is dead.
- **Horizon matters.** The band-2 196 pair moves +7.1 % → +12.3 % rel from 4k to 8k and −7.86 →
  −15.58 pd; a 4k cell is a checkpoint, not a proxy for the 8k level. Eval repeatability is ≤0.3 pd
  (§9), so the 168 gains are far outside noise.

**Not established.** The CTS-168 8k endpoint (the resume attempt failed: HF ignored
`--resume_from_checkpoint` and restarted at step 0; killed, the optimizer checkpoint is intact); a
second seed/order for 168; which of the 28 excluded `o_proj` layers matter; and 168 at band 0.001.

**Operational.** Killed-before-export runs have no run root, so `eval_ckpt.sh`'s processor hydration
finds nothing — copy `preprocessor_config.json`, `video_preprocessor_config.json`,
`configuration.json`, `chat_template.json` from the base model into the checkpoint (one 26-s failed
eval otherwise). Full evals serialize on `navsim_workspace/.eval_full.lockdir`.

## 2026-12-14 — CTS-168 band-2 8k endpoint (PASS, one seed/order)

Resumed the 4k CTS-168 arm to 8000 on a53, holding the band-2 order
(`X/order_band2_8k_s43.npy`), `DATA_SEED=42`, `SEED=43`, `ORDER_SEED=43`, mb12 x 8 = gbs 96,
8k cosine, `HIF8=cts`, `HIF8_IGNORE=lm_head,o_proj` (168 Linear). Training ran 11:15-14:06
(~2 h 51 m at 2.5 s/step); full navtest ran 14:07:52-14:32:14, all 12,146 scenes, tag
`zs8k_cts168_s43_band2`.

Run dir: `RUNS/precision_20261214/pt_cts168_mb12_band2_s43_o43`; `checkpoint-8000` retained.

| metric | value |
|---|---:|
| PDMS @ 8k | **0.630253** |
| BF16 band-2 8k (reference) | 0.638697 |
| CTS-168 vs BF16 | **−0.84 pd** |
| CTS-196 band-2 8k | 0.482865 |
| CTS-168 vs CTS-196 | **+14.74 pd** |
| CTS-168 @ 4k | 0.617641 |
| 4k → 8k, CTS-168 | +1.26 pd |
| 4k → 8k, BF16 band-2 | +9.10 pd |
| EMA 0.99 @ 8k, CTS-168 | 1.222949 |
| EMA 0.99 @ 8k, BF16 | 1.214700 |
| rel of EMA (α=0.99) | **+0.679 %** |
| EMA Δ, nats (exp(Δ)−1) | +0.00825 (+0.83 %) |

Raw loss over the resumed half (4001-8000): signed rel **+0.493 %**, absolute rel **0.718 %**,
abs/signed 1.46, mean Δ **+0.0059 nats**; last 500 signed +0.642 %, absolute 0.771 %, mean Δ
+0.0076 nats. The 4k rel of EMA was +0.270 %, so the loss gap widened slowly, not diverged.

**Reading.** Excluding `o_proj` fixes the 196 tracking failure at the 8k endpoint: 196 is
−15.58 pd, 168 is **−0.84 pd**, inside the ≤2-pd bar. The 4k +7.00-pd advantage does not
persist: BF16 band-2 gains +9.10 pd from 4k to 8k while CTS-168 gains +1.26 pd, so the 8k pair
is essentially tied. The loss gap stays small and positive (+0.68 % rel), consistent with the
small PDMS deficit. This is still n=1 seed/order at one horizon; a second seed/order, 168 at
band 0.001, and which of the 28 `o_proj` layers matter remain open.

**Operational.** The resume must write into the original run directory: `train_qwen_vla.py`
only calls `trainer.train(resume_from_checkpoint=True)` when `output_dir` contains
`checkpoint-*`; a fresh `_resume8k` directory restarts at step 0. The 4k log is archived as
`train.log.4k`; eval ran on `checkpoint-8000` and finished 2 min after the 14:30 extension.

## 2026-12-15 — band-2 43/* order screen, 4k, six arms (PASS, loss only)

Six 4k nuPlan pretrain arms on a51/a54 at fixed weights seed 43 and the band-2 order, crossing
two order seeds (42, 44) with three precision arms (BF16, CTS-168, CTS-196). Together with the
existing 43/43 band-2 anchors this completes the 3×3 order × precision table at 4k. No navtest
eval was launched for any of the six, so this section reports training loss only; PDMS is not
available for the new cells.

**Recipe.** All six: `SEED=43`, `DATA_SEED=42`, `disjoint_2va`, `NUPLAN_PAIR_SAMPLES=768000`,
mb 12 × 8 = gbs 96, `STEPS=8000` + `STOP_AT_STEP=4000` (first 4k of the 8k cosine),
`SAVE_STRATEGY=steps SAVE_STEPS=1000`, `GC=False`, `DATALOADER_PIN_MEMORY=False`, `LOGSTEP=1`,
`PAIR_ORDER_MODE=bucket`, `PAIR_ORDER_BUCKET_FILE=X/order_band2_8k_s{42,44}.npy`.
Precisions: BF16 = HiF8 off; CTS-168 = `HIF8=cts HIF8_IGNORE=lm_head,o_proj`;
CTS-196 = `HIF8=cts HIF8_IGNORE=lm_head`. The s42/s44 order files were built 2026-12-15 00:02
with their seed-aligned key arrays: `keys_s42.npy` is `keys.npy`, and `keys_s43.npy` /
`keys_s44.npy` match `keys[inv_p42[p_s]]` for the dataset's `torch.randperm` order generators
(`p_s = randperm(768000, generator=seed s)`). `validate_bucket_order.py` passes for all three
band-2 orders: median within-batch key range 1.784, p90 1.912, all-low batches 9.0 %,
single-band batches 0 %.

**Execution matrix and rank status.** Run root `RUNS=/mnt/sfs_turbo/lmc/runs/precision_20261215`;
launcher `OPS/run_band2_queue_20261215.sh <a51|a54>`; logs `OPS/band2_queue_{a51,a54}.log`,
`OPS/q_pt_<arm>.out`, and `OPS/q_resume_pt_cts196_mb12_band2_s43_o42.out`. Times are CST.

| Rank | Arm | Run dir under `RUNS/precision_20261215/` | Status | Node / window (CST) |
|---:|---|---|---|---|
| 1 | 43/42 BF16, 4k | `pt_bf16_mb12_band2_s43_o42` | DONE (PASS) | a51, 00:03:25–02:57:07 |
| 2 | 43/42 CTS-168, 4k | `pt_cts168_mb12_band2_s43_o42` | DONE (PASS) | a54, 00:03:26–02:51:39 |
| 3 | 43/42 CTS-196, 4k | `pt_cts196_mb12_band2_s43_o42` | DONE (PASS, resumed) | a51, 05:49:58–08:11:18 killed; 08:28:34–09:15:39 resumed |
| 4 | 43/42 8k resume, BF16 | — | OPEN — not launched | — |
| 5 | 43/42 8k resume, CTS-168 | — | OPEN — not launched | — |
| 6 | 43/44 BF16, 4k | `pt_bf16_mb12_band2_s43_o44` | DONE (PASS) | a51, 02:57:11–05:49:54 |
| 7 | 43/44 CTS-168, 4k | `pt_cts168_mb12_band2_s43_o44` | DONE (PASS) | a54, 02:51:43–05:39:00 |
| 8 | 43/44 CTS-196, 4k | `pt_cts196_mb12_band2_s43_o44` | DONE (PASS) | a54, 05:39:04–08:28:26 |
| 9 | 43/45 or 43/50, 4k | — | OPEN — 4th arm skipped (after 05:50 cutoff) | — |

**Validation.** Every completed arm reached 4,000/4,000 steps with `TRAIN_EXIT=0`,
`samples=768000`, the expected `量化 168/196 个 Linear` line (`未量化 329/301`), a
`checkpoint-4000` directory and two root `model-*.safetensors` shards. The cts196/o42 arm
required a resume: its first attempt was SIGKILLed at step 3278 on a51 after
`checkpoint-3000` (wrapper `rc=0`, log `TRAIN_EXIT=1`, no root export; queue wrote
`pt_cts196_mb12_band2_s43_o42_NEEDS_ATTENTION`); a manual resume from `checkpoint-3000` ran
3001→4000 (44:48) and finished `TRAIN_EXIT=0` at 09:15:39. The loss series is continuous across
3000→3001. The 4th arms (`bf16 o45` on a51, `cts168 o45` on a54) were skipped by the 05:50
cutoff on both nodes.

**Results — 4k EMA.** Definitions: per-step training loss from `trainer_state.json`;
`EMA α=0.99, E1=L1`; `EMA α=0.9, E1=L1`; tail-100 is the mean of steps 3901–4000. The 43/43 rows
are the existing band-2 anchors (BF16 and CTS-196 from 2026-12-13; CTS-168 from 2026-12-14), not
re-run: `RUNS/band_20261213/pt_bf16_mb12_band2_s43_o43`,
`RUNS/band_20261213/pt_cts196_mb12_band2_s43_o43`,
`RUNS/precision_20261214/pt_cts168_mb12_band2_s43_o43`. `EMA 0.99 @4k` reproduces the anchors at
BF16 1.313728, CTS-168 1.317280, CTS-196 1.407499.

| Order | Precision | EMA 0.99 @4k | EMA 0.9 @4k | Tail-100 |
|---:|---|---:|---:|---:|
| 42 | BF16 | 1.406407 | 1.390902 | 1.4063 |
| 42 | CTS-168 | 1.316795 | 1.298832 | 1.3155 |
| 42 | CTS-196 | 1.406751 | 1.391375 | 1.4067 |
| 43 | BF16 (anchor) | 1.313728 | 1.301327 | 1.3115 |
| 43 | CTS-168 (anchor) | 1.317280 | 1.304285 | 1.3152 |
| 43 | CTS-196 (anchor) | 1.407499 | 1.398024 | 1.4075 |
| 44 | BF16 | 1.409275 | 1.392212 | 1.4107 |
| 44 | CTS-168 | 1.333426 | 1.315412 | 1.3342 |
| 44 | CTS-196 | 1.401146 | 1.382597 | 1.4024 |

**Paired against BF16 at the same order.** `ΔEMA = EMA(CTS) − EMA(BF16)`; `rel of EMA =
ΔEMA/EMA(BF16)`; `raw signed` = mean `(L_cts − L_bf16)/L_bf16` and `raw abs` = mean
`|L_cts − L_bf16|/|L_bf16|` over steps 1–4000; `EMA of rel` is the α=0.99 EMA of the per-step
relative difference over steps 1–4000; `exp(Δ)−1` is in percent. At α=0.9 the relative shifts are
the same: o42 −6.62 % / +0.03 %, o43 +0.23 % / +7.43 %, o44 −5.52 % / −0.69 % (168/196). Over
steps 2001–4000 the signed raw shifts are −5.01 / +0.08 / +0.25 / +5.66 / −4.19 / −0.27 %.

| Order | Pair | ΔEMA (nats) | rel of EMA | exp(Δ)−1 | raw signed | raw abs | EMA of rel |
|---:|---|---:|---:|---:|---:|---:|---:|
| 42 | CTS-168 − BF16 | −0.089611 | −6.37 % | −8.57 % | −3.20 % | 3.28 % | −6.38 % |
| 42 | CTS-196 − BF16 | +0.000345 | +0.025 % | +0.034 % | +0.11 % | 0.43 % | +0.027 % |
| 43 | CTS-168 − BF16 | +0.003552 | +0.27 % | +0.36 % | +0.22 % | 0.56 % | +0.27 % |
| 43 | CTS-196 − BF16 | +0.093771 | +7.14 % | +9.83 % | +3.71 % | 3.77 % | +7.15 % |
| 44 | CTS-168 − BF16 | −0.075848 | −5.38 % | −7.30 % | −2.40 % | 2.70 % | −5.40 % |
| 44 | CTS-196 − BF16 | −0.008129 | −0.58 % | −0.81 % | −0.08 % | 0.50 % | −0.57 % |

**Reading.**

- **BF16 is the order-sensitive arm.** Across o42/o43/o44 it spans 1.3137–1.4093 (0.0955 nats).
  Order 43 is the unique low draw; o42 and o44 land at the same high level (~1.406–1.409).
- **CTS-168 and CTS-196 are much more order-stable at two separate levels.** CTS-168 spans
  1.3168–1.3334 (0.0166 nats); CTS-196 spans 1.4011–1.4075 (0.0064 nats). They do not track
  BF16's order draw; they sit near the two BF16 levels instead.
- **Per order, one HiF8 arm matches BF16 closely at 4k:** o42 CTS-196 (+0.025 % rel of EMA),
  o43 CTS-168 (+0.27 %), o44 CTS-196 (−0.58 %); the match holds at α=0.9 and over 2k–4k.
  Which arm matches is order-dependent, so no single fixed HiF8 recipe tracks BF16 across all
  three draws. The o43 `168 tracks BF16` pairing is the draw where BF16 happens to be low; at
  o42/o44 BF16 joins the high band occupied by CTS-196.
- **Trajectory split.** All arms are within ~0.01 nats through step 500. Same-trajectory pairs
  (o43 BF16/CTS-168; o42/o44 BF16/CTS-196) stay within ~0.005 nats per 200-step block;
  different-trajectory pairs drift from ~600–800 steps onward (o42 CTS-168−BF16: −0.011 at
  600–800, −0.049 at 1800–2000; o43 CTS-196−BF16: +0.017 at 600–800, +0.054 at 1800–2000).
- **Band-2 context.** Relative to the ungrouped weights-43 cells, band 2 lowers BF16 by ~0.095
  nats at both o42 (1.5018 → 1.4064) and o43 (1.4103 → 1.3137), preserving the o42−o43 gap
  (+0.0915 vs +0.0927). For CTS-196 it removes the ungrouped o42/o43 gap (1.4458 vs 1.5077 →
  1.4068 vs 1.4075).
- **No PDMS claim.** These are 4k training-loss results. Per §9, 4k loss does not rank 8k PDMS
  across orderings (band 0.001 vs band 2 BF16 differed 0.073 nats at 4k but 12.4 pd at 8k). The
  only PDMS tracking evidence remains the single 43/43 8k pair: CTS-168 −0.84 pd, CTS-196
  −15.58 pd versus BF16.

**Open items (rank 4–5, rank 9 and follow-ups).**

- **Ranks 4–5 — 43/42 8k resumes (BF16, CTS-168):** not launched. The original gate expected
  BF16 o42 in the low-loss band; the 4k result is 1.4064 (high band, matching CTS-196), and the
  CTS-168 arm is at 1.3168. Decide whether the next spend is an 8k resume of one new order to get
  an 8k endpoint, or 4k PDMS evals first.
- **Rank 9 — 43/45 or 43/50 4k:** skipped at the 05:50 cutoff on both nodes. Remains open if a
  third order draw is needed to test whether o42/o44 are representative high draws (n=3 order
  draws at one weights seed is not a distribution).
- **PDMS for the six new checkpoint-4000s:** not run. This is the direct test of whether the 4k
  loss-level matches translate to PDMS, in particular whether CTS-196 tracks BF16 PDMS at o42/o44
  as CTS-168 did at o43. Note that at o43 the 4k PDMS for CTS-168 was +7.00 pd over BF16 while
  the 8k endpoint was −0.84 pd, so 4k PDMS is not a substitute for 8k.
- **8k endpoints for the new cells and further controls:** no 8k runs for o42/o44; all new cells
  are weights seed 43 only; band 2 only. Also still open from §10/2026-12-14: a second weights
  seed/order for CTS-168, 168 at band 0.001, and which of the 28 excluded `o_proj` layers matter.

## 2026-12-16 — NAVSIM SFT from band-2 43/43 8k checkpoints: BF16 vs CTS-168 (PASS)

Overnight run on a52/a53 (reserved 02:00–05:00 CST): SFT 4,000 steps on NAVSIM from the two
band-2 43/43 8k pretrain exports, then full navtest (12,146 scenes). Both arms completed by
04:12:30 CST, before the 05:15 deadline. There were no failures, no retry, and no manual
recovery after the 02:00 gate.

**Recipe.** Inits are the 8k exports (`global_step: 8000`):
- a52 BF16: `RUNS/band_20261213/pt_bf16_mb12_band2_s43_o43`
- a53 CTS-168: `RUNS/precision_20261214/pt_cts168_mb12_band2_s43_o43`

SFT: `navsim2va_ross`, `navsim_emu_vla_256_144_trainval_pre_1s.pkl`, 4,000 steps, bs 6 × 8 = 48,
ga 1, `scripts/sft/zero2.json`, lr 1e-5, warmup 200, cosine, wd 0.001, `GC=False`, `SEED=43`,
`LOGSTEP=1`, deterministic, dropout removed. Precision matches init: a52 `HIF8=` off (BF16);
a53 `HIF8=cts`, `HIF8_IGNORE=lm_head,o_proj` (`量化 168 个 Linear`; `HIF8_INTERVAL=10`, unused by
CTS). Each node ran a 20-step smoke (`TRAIN_EXIT=0`), then SFT, then `ckcheck` (1569 tensors /
2 shards / 6.77 GB), then full navtest via `eval_concurrent_inference_serial_score.sh` (8 NPUs,
concurrent inference, serialized scoring lock).

Launcher: `OPS/run_sft4k_band2_8k_node.sh <a52|a53> <bf16|cts168>`; the earlier a51-only script
`OPS/run_sft4k_band2_8k_a51.sh` was stopped before its gate and never ran. Run dirs:
`/mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs/sft_b2_8k_bf16` and `.../sft_b2_8k_cts168`; eval tags
`sft_b2_8k_bf16`, `sft_b2_8k_cts168`; markers `OPS/sft_b2_8k_{bf16,cts168}.pdms`.

**Execution matrix.** Times are CST.

| Node | Arm | 8k init | SFT window | Eval window | PDMS | Scenes / json |
|---|---|---|---|---:|---:|---|
| a52 | BF16 | `band_20261213/pt_bf16_mb12_band2_s43_o43` | 02:03:03–03:43:17 | 03:43:21–04:06:57 | **0.852405** | 12,146 / 36,438 |
| a53 | CTS-168 | `precision_20261214/pt_cts168_mb12_band2_s43_o43` | 02:02:58–03:46:23 | 03:46:27–04:12:30 | **0.850484** | 12,146 / 36,438 |

Both SFTs: 4000/4000 steps, `TRAIN_EXIT=0`, `ckcheck` pass; a53 logs `量化 168 个 Linear`.
Gate reached 02:00:00; NPUs were free at 02:00:47/02:00:48 and smoke passed at 02:02:58/02:03:02.

**Result.**

| Pair | PDMS | Δ (pd) | rel |
|---|---:|---:|---:|
| BF16 SFT (a52) | **0.852405** | — | — |
| CTS-168 SFT (a53) | **0.850484** | **−0.19 pd** | **−0.23 %** |
| BF16 band-2 8k zero-shot (reference) | 0.638697 | — | — |
| CTS-168 band-2 8k zero-shot (reference) | 0.630253 | −0.84 pd | −1.32 % |
| Old BF16 PT → CTS-168 SFT (5e-5 family, reference) | 0.854346 vs 0.854730 | −0.04 pd | −0.045 % |
| Old CTS-168 PT → CTS-168 SFT (5e-5 family, reference) | 0.826256 vs 0.854730 | −2.85 pd | −3.33 % |

**Reading.** With `o_proj` excluded (168 vs 196), tracking holds through the full 8k band-2 chain:
CTS-168 is −0.19 pd below BF16 after SFT, inside the ≤2-pd bar and essentially tied. The 8k
zero-shot pair (−0.84 pd) and the old BF16-pretrain→CTS-168-SFT tie (−0.04 pd) point the same
way. The old 5e-5 CTS-168→CTS-168 chain lost −2.85 pd; the new band-2 8k chain loses only
−0.19 pd, so the prior full-chain penalty did not reappear here. This is n=1 seed/order (43/43)
at the band-2 8k checkpoint, and it is the first NAVSIM SFT endpoint from the band-2 43/43 pair.

**Training-loss EMA0.9 relative error.** From each run's `trainer_state.json` per-step loss.
Definition: `EMA_1 = L_1`, `EMA_t = 0.9 * EMA_{t-1} + 0.1 * L_t`; `rel of EMA` at step t is
`(EMA0.9_CTS168(t) - EMA0.9_BF16(t)) / EMA0.9_BF16(t)`. The 4k SFT segment uses
`sft_b2_8k_{bf16,cts168}` steps 1–4000; the full chain concatenates the 8k pretrain series
(steps 1–8000) with SFT (steps 1–4000), continuing the EMA across the 8000→8001 boundary
(12,000 steps total). `post-warmup` is the mean over steps 201–L; `endpoint` is step L;
`EMA of raw rel` is `EMA0.9[(L_cts - L_bf16) / L_bf16]`, not the same quantity as `rel of EMA`.

| Segment | Steps | signed mean rel of EMA | abs mean | post-warmup mean | endpoint | min … max | EMA of raw rel mean / endpoint |
|---|---:|---:|---:|---:|---:|---:|---:|
| SFT 4k | 4,000 | +0.9316 % | 0.9575 % | +0.9770 % | +1.4844 % | −1.8096 … +2.1781 % | +0.9390 % / +1.4827 % |
| 8k pretrain (context) | 8,000 | +0.3461 % | 0.3670 % | +0.3579 % | +0.7715 % | −0.5470 … +1.0645 % | +0.3490 % / +0.7645 % |
| 8k + 4k full chain | 12,000 | +0.5428 % | 0.5624 % | +0.5539 % | +1.4844 % | −1.0645 … +2.1781 % | +0.5476 % / +1.4827 % |

Raw per-step relative differences (no EMA): SFT 4k signed mean +0.9464 %, abs mean 1.1929 %;
full chain signed mean +0.5487 %, abs mean 0.8090 %. The 4k endpoint matches the full chain
because the 8k prefix's EMA0.9 decays to ~0 by step 12,000. For reference at α=0.99, the mean
`rel of EMA` is +0.8479 % (4k SFT) and +0.5289 % (full chain), both endpoint +1.4870 %.

**Final PDMS sub-metrics.** Means ×100 over the 12,146 scenes from each eval's score CSV
(`exp/eval_sft_b2_8k_{bf16,cts168}_full/<timestamp>/<timestamp>.csv`); `Δ` is CTS-168 − BF16
in percentage points. As noted in §9, PDMS is rebuilt by the simulator and the component means
do not multiply back to PDMS (DDC also has weight 0 in `PDMScorerConfig`).

| Metric | BF16 SFT | CTS-168 SFT | Δ (pp) |
|---|---:|---:|---:|
| **PDMS** (`score`) | **85.2405** | **85.0484** | **−0.1921** |
| NC `no_at_fault_collisions` | 98.1764 | 98.1311 | −0.0453 |
| DAC `drivable_area_compliance` | 93.8334 | 93.6111 | −0.2223 |
| DDC `driving_direction_compliance` | 98.0611 | 97.9335 | −0.1276 |
| EP `ego_progress` | 78.9798 | 78.7836 | −0.1962 |
| TTC `time_to_collision_within_bound` | 94.5249 | 94.4261 | −0.0988 |
| Comfort | 100.0000 | 100.0000 | 0.0000 |

**Trajectory and event metrics.** `metrics7.py` over the same 12,146 scenes' `json_output`
dumps: 8 predicted 0.5 s increments composed in the ego frame; `head` is mean_t `|Δθ|` (deg),
`LDist` is mean_t `|Δx|` (m); `AgentColl` is 100 × the fraction of scenes with
`no_at_fault_collisions == 0.0` (agent-only, not `100 − mean NC`); `LaneCross` is 100 × the
fraction with `drivable_area_compliance < 0.5`.

| Metric | BF16 SFT | CTS-168 SFT | Δ (CTS−BF16) | Paired stat |
|---|---:|---:|---:|---:|
| ADE (m) | 0.8262 | 0.8213 | −0.0050 | t = −0.97 |
| FDE (m) | 1.7747 | 1.7846 | +0.0099 | t = +0.84 |
| Head error (deg) | 1.5670 | 1.5919 | +0.0249 | t = +1.50 |
| LDist (m) | 0.7489 | 0.7412 | −0.0077 | t = −1.53 |
| AgentColl (%) | 1.696 (206 scenes) | 1.704 (207 scenes) | +0.008 pp | McNemar p = 1.0000 |
| LaneCross (%) | 6.167 | 6.389 | +0.222 pp | McNemar p = 0.3497 |

Supplementary columns from the same dump: headF 2.7061 vs 2.7706 deg (+0.0645, t +1.80),
LDistF 1.5632 vs 1.5631 m (−0.0001, t −0.01), lat 0.2147 vs 0.2174 m (+0.0027, t +1.33),
latF 0.5344 vs 0.5432 m (+0.0088, t +1.57), latBias −0.0055 vs −0.0011 m (+0.0043, t +1.65),
HBColl 0.000 % both (no predicted deceleration ≥3 m/s² in a collision scene). No trajectory or
event comparison reaches |t| = 2 or McNemar p < 0.3; the sub-metric and raw-trajectory splits
are consistent with the two SFT arms being tied at this seed/order.

**Not established / open.**
- CTS-196 SFT from its band-2 43/43 8k anchor was not run (the deferred control); this batch has
  BF16 and CTS-168 only.
- Order/weight replication: o42/o44 still have only 4k pretrain checkpoints (no 8k resume, no
  SFT), and there is no second weights seed.
- The 2026-12-15 4k loss table and its ranks 4–5 / rank 9 open items remain as listed there.

**Operational.** The recurring 20-minute monitor
`scheduled-task:71cf55bd-d395-4f0c-a604-6087a7b3d93b` watched both nodes, saw both arms
complete by 04:12:30, and was disabled. Logs: `OPS/sft_b2_8k_a52.log`, `OPS/sft_b2_8k_a53.log`,
`OPS/a52_sft_b2_8k_bf16.out`, `OPS/a53_sft_b2_8k_cts168.out`; eval outputs and PDMS markers are
under `OPS/`.

## 2026-12-16 — MXFP8 E4M3-168 NAVSIM SFT vs `aligned_bf16` (loss only, no eval)

**Paths.**
- Run dir: `/mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs/aligned_mxfp8_e4m3_168` (`train.log`,
  `trainer_state.json`, `driver.out`, two safetensors 4.7G / 1.7G = 6.4G,
  `model.safetensors.index.json`, config/tokenizer/processor files). No full navtest eval yet.
- BF16 counterpart: `/mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs/aligned_bf16` (`train.log`,
  `trainer_state.json`), the 2026-11-12 second-recipe (`aligned` family) base-model NAVSIM SFT.
- Code: branch `qwen-mxfp8` @ `d37c8eb`, landed at
  `/mnt/sfs_turbo/lmc/DriveVLA-W0-mxfp8`; container `mxfp8-w0` on ott9-a52 with
  container-local patched FSDPTurbo at `/opt/FSDPTurbo` (`gdn.py` optional `fla` guard so
  `fsdp_turbo.ops.npu` registers MX kernels).

**Recipe (aligned with `aligned_bf16`).** `navsim2va_ross`, official trainval pickle
`/mnt/sfs_turbo/zjj/datasets/DriveVLA-W0/navsim_emu_vla_256_144_trainval_pre_1s.pkl`, base
`Qwen3-VL-2B-Instruct`, 8 NPUs × bs 6 × ga 1 (gb 48), 4,000 steps, `scripts/sft/zero1.json`,
lr 1e-5, warmup 200, cosine, wd 0.001, clip 5.0, betas (0.9, 0.95), eps 1e-6, `GC=False`,
world model on, deterministic, dropout off, seed 42, logging every step.

**MXFP8 quantisation.** FSDPTurbo `MXFP8LinearConfig(quant_format="E4M3")` + `MXLinear`
(`enable_fsdp_low_precision_all_gather=False`; weight/bias stay ordinary BF16 Parameters):
dynamic dual-axis block-32 MXFP8 with E8M0 scales via
`torch_npu.npu_dynamic_mx_quant_with_dual_axis` and `npu_quant_matmul` (`group_sizes=[1,1,32]`);
applied to `model.language_model.layers.`, ignoring `lm_head,o_proj` → **168 Linear quantised**
(329 left BF16), count self-check passed.

**Result.** 4000/4000, `TRAIN_EXIT=0`, training completed 2026-12-16 21:48:54 CST;
`train_runtime = 5923.4965 s` (1 h 38 m 43 s, 1.46 s/it), `train_loss = 2.3838140`,
final-step loss `1.9009`, final lr `1.71e-12`, epoch `1.8587`. BF16 counterpart:
`train_runtime = 7214.6975 s` (2 h 00 m 14 s, 1.94 s/it), `train_loss = 2.3811376`,
final-step loss `1.8703`, epoch `1.8587`. Wall-time differs on different nodes/days; not a
controlled throughput comparison.

**Loss trajectory A/B.** Definitions: `rel_t = (L_mxfp8 − L_bf16) / L_bf16`;
`Δ_t = L_mxfp8 − L_bf16` (nats); `EMA_1 = L_1`, `EMA_t = α·EMA_{t−1} + (1−α)·L_t`;
*rel of EMA* = `(EMA_mxfp8 − EMA_bf16)/EMA_bf16`; *EMA of rel* = `EMA(rel_t)`;
post-warmup is steps 201–4000.

| Metric | signed mean | abs mean | ratio | post-warmup | endpoint (4000) | range |
|---|---:|---:|---:|---:|---:|---:|
| Raw per-step rel | **+0.2297 %** | **0.6727 %** | 2.93 | — | +1.6361 % | −2.9397 … +3.3085 % |
| Rel of EMA α=0.90 | **+0.2201 %** | 0.3106 % | 1.41 | +0.2515 % | +0.7903 % | −1.8838 … +1.0328 % |
| Rel of EMA α=0.99 | **+0.1396 %** | 0.2887 % | 2.07 | +0.2083 % | +0.4412 % | −1.6181 … +0.4945 % |
| EMA of rel α=0.90 | +0.2244 % | 0.3125 % | — | — | +0.7992 % | −1.8877 … +1.0523 % |
| EMA of rel α=0.99 | +0.1800 % | 0.2851 % | — | — | +0.4480 % | −1.6192 … +0.4999 % |

Raw mean `Δ = +0.002676` nats (`exp(Δ)−1 = +0.2680 %`); mean `train_loss` 2.383814 vs
2.381138. EMA α=0.9 mean `Δ_EMA = +0.001998` (`exp−1 = +0.2000 %`); α=0.99 mean
`Δ_EMA = −0.004638`, endpoint `+0.007820`. Final-step: 1.9009 vs 1.8703 (+0.0306 nats,
+1.6361 % rel, `exp(Δ)−1 = +3.1073 %`) — noisier than the smoothed endpoint. Raw signs:
MXFP8 higher 2453/4000, lower 1535, equal 12; median +0.2190 %, IQR −0.3039 … +0.7622 %,
p5 −1.1275 %, p95 +1.5661 %.

**Trajectory shape.** MXFP8 starts lower (step 1: 18.146 vs 18.4337, −1.56 %), crosses to
≈0 by ~step 500–600, then drifts slightly positive; 500-step mean Δ (nats):
1–500 −0.0105, 501–1000 +0.0064, 1001–1500 +0.0028, 1501–2000 +0.0001,
2001–2500 +0.0029, 2501–3000 +0.0057, 3001–3500 +0.0067, 3501–4000 +0.0073.
The abs/signed ratio (2.93 raw, 1.41 at α=0.9) shows batch noise dominates instantaneous
per-step gaps; the smoothed bias is small and positive.

**Not established / open.** Loss-only comparison (single seed/order); no full navtest eval
has been run for `aligned_mxfp8_e4m3_168` yet, so no PDMS comparison. The checkpoint is saved
in the run dir listed above with the same processor-file set as `aligned_bf16`; eval will
need the usual processor config hydration before scoring. All a52 NPUs were released and the
host guard was stopped after training.

## 2026-12-16/17 — MXFP8 batch: three experiments and BF16 counterparts

Three MXFP8 experiments ran between 2026-12-16 and 2026-12-17: one single-stage NAVSIM SFT
(E4M3) and two full nuPlan-pretrain -> NAVSIM-SFT chains on hybrid MXFP8 (E4M3 inputs/weights,
E5M2 gradients). This section records the two hybrid chains and cross-references the E4M3 SFT
(details in the 2026-12-16 section above). All arms use the same base model
`/mnt/sfs_turbo/models/Qwen3-VL-2B-Instruct`, quantise 168 Linear layers
(`apply=model.language_model.layers.`, `ignore=lm_head,o_proj`), and run on ott9-a51/a52 in
container `mxfp8-w0` with landed repo `/mnt/sfs_turbo/lmc/DriveVLA-W0-mxfp8` (branch
`qwen-mxfp8`, HEAD `dfa2c27`).

### Summary and BF16 counterparts

| # | MXFP8 experiment | MXFP8 quantisation | MXFP8 run dirs | BF16 counterpart run dirs | BF16 PDMS |
|---:|---|---|---|---|---:|
| 1 | `aligned_mxfp8_e4m3_168` — NAVSIM SFT 4,000 steps, no pretrain, seed 42 | E4M3 inputs/weights/grads (single-stage SFT) | `/mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs/aligned_mxfp8_e4m3_168` | `/mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs/aligned_bf16` | 0.81203 |
| 2 | a51 chain — pre-11-26 recipe, original scene sampler, seed 42: `pt_hybrid168_origscenesampler_s42` -> `sft_hybrid168_origscenesampler_s42` | hybrid (E4M3 inputs/weights, E5M2 grads) | `/data2/lmc/mxfp8_hybrid_20261217/pt_hybrid168_origscenesampler_s42`, `/data2/lmc/mxfp8_hybrid_20261217/sft_hybrid168_origscenesampler_s42` | `/mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs/pt_ptlr5e5` -> `/mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs/sft_ptlr5e5` | 0.854730 |
| 3 | a52 chain — band-2 43/43 disjoint-2VA, seed 43: `pt_hybrid168_band2_s43_o43` -> `sft_hybrid168_band2_s43_o43` | hybrid (E4M3 inputs/weights, E5M2 grads) | `/data2/lmc/mxfp8_hybrid_20261217/pt_hybrid168_band2_s43_o43`, `/data2/lmc/mxfp8_hybrid_20261217/sft_hybrid168_band2_s43_o43` | `/mnt/sfs_turbo/lmc/runs/band_20261213/pt_bf16_mb12_band2_s43_o43` -> `/mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs/sft_b2_8k_bf16` | 0.852405 |

Counterpart notes:
- #1: `aligned_bf16` is the 2026-11-12 aligned-family BF16 SFT (same 4,000 steps, bs 6 x 8,
  `zero1.json`, lr 1e-5, warmup 200, seed 42). `aligned_mxfp8_e4m3_168` has no full navtest
  eval yet; loss A/B is in the 2026-12-16 section. BF16 PDMS 0.81203.
- #2: `pt_ptlr5e5` -> `sft_ptlr5e5` is the seed-42 BF16 scene-level chain (8,000-step nuPlan
  pretrain, gbs 96, lr 5e-5; 4,000-step SFT, gbs 48, lr 1e-5), matching a51's original
  sampler (`nuplan_pair_sampling=False`) and pre-11-26 recipe. `pt_ptlr5e5` zero-shot navtest
  PDMS is 0.632253; chain PDMS is 0.854730. Both ran 11-14/11-18, so a small code-version
  difference versus the 12-17 chain is folded in.
- #3: the BF16 band-2 43/43 chain is the direct 2026-12-16 counterpart (same
  `order_band2_8k_s43.npy`, `DATA_SEED=42`, weights/order seed 43, 8,000-step mb12 x 8
  pretrain -> 4,000-step bs6 x 8 SFT). `pt_bf16_mb12_band2_s43_o43` lives under
  `/mnt/sfs_turbo/lmc/runs/`, not `zyc/.../runs`; zero-shot pretrain PDMS 0.638697, chain
  PDMS 0.852405.

### Hybrid chains — recipe and setup

Both hybrid chains:
- MXFP8 format `hybrid`: E4M3 inputs/weights, E5M2 gradients, block size 32, E8M0 scales,
  `apply=model.language_model.layers.`, `ignore=lm_head,o_proj` -> **168 Linear quantised**
  (329 BF16); logs report `[MXFP8] 模式 hybrid` and the count self-check.
- Pretrain: nuPlan 2VA, 8 NPUs x mb 12 x ga 1 (gbs 96), 8,000 steps, `scripts/sft/zero1.json`,
  lr 5e-5, wd 0.1, warmup 400, `cosine_with_min_lr` (`min_lr=1e-6`), clip 5.0,
  betas (0.9, 0.95), eps 1e-6, `GC=False`, `save_strategy=no` (final root export).
- SFT: NAVSIM 2VA, 8 NPUs x bs 6 x ga 1 (gbs 48), 4,000 steps, `scripts/sft/zero2.json`,
  lr 1e-5, wd 0.001, warmup 200, cosine, clip 5.0, betas (0.9, 0.95), eps 1e-6, `GC=False`,
  deterministic, dropout removed, `save_strategy=no` (final root export).
- Both used `DATALOADER_PIN_MEMORY=False` after a host pin-memory OOM
  (`aclrtMallocHostWithCfg`) on a51 at step 2 in the first attempt.

a51 — original scene sampler (pre-11-26 recipe), seed 42:
- `PAIR_SAMPLING=0`, `nuplan_pair_sampling=False`: unmodified scene-dataset sampler, random
  scene order (HF `RandomSampler`) and random valid anchor within each scene; no scene
  grouping, no disjoint-2VA, no bucket order.
- Run dirs: `/data2/lmc/mxfp8_hybrid_20261217/pt_hybrid168_origscenesampler_s42` (pretrain)
  and `/data2/lmc/mxfp8_hybrid_20261217/sft_hybrid168_origscenesampler_s42` (SFT, init from
  the pretrain export).

a52 — band-2 43/43 disjoint-2VA chain, seed 43:
- `PAIR_SAMPLING=1 DATA_SEED=42 PAIR_SAMPLING_MODE=disjoint_2va ORDER_SEED=43
  NUPLAN_PAIR_SAMPLES=768000 PAIR_ORDER_MODE=bucket
  PAIR_ORDER_BUCKET_FILE=/mnt/sfs_turbo/lmc/amaxscan_20261212/order_band2_8k_s43.npy`,
  model seed 43. Logs record `mode=disjoint_2va`, `samples=768000` and the bucket-order file.
- Run dirs: `/data2/lmc/mxfp8_hybrid_20261217/pt_hybrid168_band2_s43_o43` (pretrain) and
  `/data2/lmc/mxfp8_hybrid_20261217/sft_hybrid168_band2_s43_o43` (SFT, init from the pretrain
  export).

### Results

| Node | Chain | Stage | Steps / exit | Runtime | `train_loss` | Final step loss |
|---|---|---|---|---:|---:|---:|
| a51 | orig scene sampler, s42 | pretrain | 8000/8000, `TRAIN_EXIT=0` | 19,959.10 s (5h32m39s) | 1.5501 | 1.1859 |
| a51 | orig scene sampler, s42 | SFT | 4000/4000, `TRAIN_EXIT=0` | 6,296.36 s (1h44m56s) | 1.4944 | 1.4519 |
| a52 | band-2 43/43 disjoint-2VA, s43 | pretrain | 8000/8000, `TRAIN_EXIT=0` | 19,944.56 s (5h32m24s) | 1.4825 | 0.7100 |
| a52 | band-2 43/43 disjoint-2VA, s43 | SFT | 4000/4000, `TRAIN_EXIT=0` | 6,228.88 s (1h43m48s) | 1.4974 | 1.5025 |

Both SFT exports contain two safetensors shards (4.7G + 1.7G), `model.safetensors.index.json`,
and the full processor/config set (`configuration.json`, `video_preprocessor_config.json`,
`chat_template.json` copied from the pretrain dir, plus tokenizer/processor files).

**Evals.**
- a51 SFT full navtest eval started 08:46 CST (waited on the full-eval lock until 09:07),
  and was cancelled on request at 09:12 CST after 3,966/12,146 scene JSONs. No PDMS. The
  partial output dir was renamed to
  `/mnt/sfs_turbo/zyc/drivevla-w0-zyc/navsim_workspace/eval_sft_hybrid168_origscenesampler_s42_full.cancelled_20261217_0912`;
  the lockdir was released and all NPUs freed.
- a52 SFT full navtest eval completed 09:07:13 CST: **PDMS = 0.8479457** (`succ=12146`),
  eval dir `/mnt/sfs_turbo/zyc/drivevla-w0-zyc/navsim_workspace/eval_sft_hybrid168_band2_s43_o43_full`
  (36,438 JSONs). Markers:
  `/data2/lmc/ops_mxfp8_hybrid_20261217/sft_hybrid168_band2_s43_o43.pdms` (value
  `0.8479457179274031`) and `/data2/lmc/ops_mxfp8_hybrid_20261217/a52.DONE`.

**Operational.**
- First attempts launched 00:22–00:30 CST on shared SFS and died at 01:19 CST when
  `/mnt/sfs_turbo` hit 0 free; both chains were relaunched from scratch at 01:26 CST on
  node-local `/data2` (`OPS=/data2/lmc/ops_mxfp8_hybrid_20261217`,
  `RUNS=/data2/lmc/mxfp8_hybrid_20261217`). No partial pretrain was reused.
- Launcher: `/mnt/sfs_turbo/lmc/ops_mxfp8_hybrid_20261217/run_mxfp8_hybrid_chain_20261217.sh
  <a51|a52>`; logs `a51.log`, `a51_pt.out`, `a51_sft.out` (and same for a52) under
  `/data2/lmc/ops_mxfp8_hybrid_20261217/`; guards spawn inside the launcher and had no
  foreign-kill entries.
- Monitor task `scheduled-task:command:mcp:a94b046f-069d-46c5-b6c5-c7c826006e3e:schedule-task:mxfp8-hybrid-20261217-monitor-20m`
  was disabled on 2026-12-17 after the a51 eval cancellation.

## 2026-12-17 — MXFP8 hybrid-168 aligned NAVSIM SFT + full navtest vs `aligned_bf16`

**Paths.**
- MXFP8 run dir (node-local on ott9-a54):
  `/data2/lmc/mxfp8_hybrid_20261217/aligned_mxfp8_hybrid_168`
  (`train.log`, `trainer_state.json`, `training_args.bin`,
  `model-00001-of-00002.safetensors` 4.7G, `model-00002-of-00002.safetensors` 1.7G,
  `model.safetensors.index.json` 149K, and the full processor/config set:
  `configuration.json`, `video_preprocessor_config.json`, `chat_template.json`,
  `chat_template.jinja`, `preprocessor_config.json`, `config.json`, `generation_config.json`,
  tokenizer files).
- BF16 counterpart run dir: `/mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs/aligned_bf16`
  (the 2026-11-12 aligned-family base-model NAVSIM SFT; PDMS 0.81203).
- Eval dir: `/mnt/sfs_turbo/zyc/drivevla-w0-zyc/navsim_workspace/eval_aligned_mxfp8_hybrid_168_full`
  (36,438 JSONs, 12,146 scored scenes).
- Markers: `/data2/lmc/ops_mxfp8_hybrid_20261217/aligned_mxfp8_hybrid_168.pdms`
  (`0.8091932684400399`) and `/data2/lmc/ops_mxfp8_hybrid_20261217/aligned_sft.DONE`.
- Code: branch `qwen-mxfp8` @ `5f0daf1`, landed at
  `/mnt/sfs_turbo/lmc/DriveVLA-W0-mxfp8`; container `mxfp8-w0` on ott9-a54 (created from
  `cann:9.2.0-950-openeuler24.03-py3.12`, with container-local patched `/opt/FSDPTurbo`).

**Recipe (aligned with `aligned_bf16`; only quantisation changed from the E4M3 run to hybrid).**
`navsim2va_ross`, official trainval pickle
`/mnt/sfs_turbo/zjj/datasets/DriveVLA-W0/navsim_emu_vla_256_144_trainval_pre_1s.pkl`, base
`Qwen3-VL-2B-Instruct`, 8 NPUs x bs 6 x ga 1 (gbs 48), 4,000 steps, `scripts/sft/zero1.json`,
lr 1e-5, wd 0.001, warmup 200, cosine, clip 5.0, betas (0.9, 0.95), eps 1e-6, `GC=False`,
seed 42, deterministic, dropout removed, `DATALOADER_PIN_MEMORY=False`, logging every step.
**MXFP8 = hybrid**: E4M3 inputs/weights, E5M2 gradients, block size 32, E8M0 scales, applied to
`model.language_model.layers.`, ignoring `lm_head,o_proj` -> **168 Linear quantised**
(329 BF16), count self-check passed.

**Result.**
- SFT: 4000/4000, `TRAIN_EXIT=0`, completed 2026-12-17 15:00:53 CST;
  `train_runtime = 6232.2442 s` (1 h 43 m 52 s, 1.52 s/it), `train_loss = 2.3880485`,
  final-step loss `1.8948`, final lr `1.7087e-12`, epoch `1.86`.
- Full navtest eval: `succ=12146`, **PDMS = 0.8091932684400399**.
- BF16 counterpart (`aligned_bf16`) PDMS = **0.81203**; MXFP8 hybrid-168 is **−0.28 pd**
  vs BF16. The E4M3 single-stage arm `aligned_mxfp8_e4m3_168` (run dir
  `/mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs/aligned_mxfp8_e4m3_168`) was loss-only with no
  full navtest eval.

**PDMS sub-metrics.** Means x100 over the same 12,146 valid scenes from each eval's score
CSV (`exp/eval_aligned_bf16_full/2026.11.12.20.09.06/2026.11.12.20.15.24.csv` and
`exp/eval_aligned_mxfp8_hybrid_168_full/2026.12.17.07.18.08/2026.12.17.07.23.17.csv`).
Delta is MXFP8 hybrid-168 minus BF16 aligned in percentage points.

| Metric | BF16 aligned | MXFP8 hybrid-168 | Delta (pp) |
|---|---:|---:|---:|
| **PDMS** (`score`) | **81.2033** | **80.9193** | **-0.2840** |
| NC `no_at_fault_collisions` | 97.4271 | 97.3572 | -0.0700 |
| DAC `drivable_area_compliance` | 90.2766 | 90.1449 | -0.1317 |
| DDC `driving_direction_compliance` | 96.6903 | 96.5791 | -0.1111 |
| EP `ego_progress` | 75.3250 | 75.3678 | +0.0427 |
| TTC `time_to_collision_within_bound` | 92.9853 | 92.4173 | -0.5681 |
| Comfort | 99.9918 | 99.9835 | -0.0082 |

**Loss trajectory.** `visualizations/loss-trajectories/mxfp8-hybrid168-aligned-vs-bf16.png`
(same three-panel style as the band-2 figure): EMA 0.99 end 1.7723 (BF16) vs 1.7834
(MXFP8 hybrid-168), +0.01106 nats / +0.624 % rel; the third panel is relative error computed
from EMA 0.9 losses, `(EMA0.9_MXFP8 - EMA0.9_BF16) / EMA0.9_BF16`, with mean **+0.463 %**
over steps 200-4000 and endpoint **+0.751 %**.

**Operational.** Launcher
`/data2/lmc/ops_mxfp8_hybrid_20261217/run_mxfp8_hybrid_aligned_sft_20261217.sh` on a54
(tmux `mxfp8-hybrid-aligned` started 13:15:32 CST immediately after container/env prep;
no NPU reclaim was needed). Logs under `/data2/lmc/ops_mxfp8_hybrid_20261217/`:
`aligned_sft.log`, `aligned_sft.out`, `aligned_sft_eval.out`, `aligned_sft.guard.log`.
The 5-minute monitor task `scheduled-task:7bf02bd3-2557-48c4-aa69-4fd43087561a`
was disabled on completion (15:23:22 CST).

## 2026-12-18 — MXFP8 hybrid-168 NAVSIM SFT from BF16 nuPlan 8k (`pt_ptlr5e5`) + full navtest

**Task.** Run NAVSIM 2VA SFT from the old BF16 nuPlan 8k export `pt_ptlr5e5` (seed 42,
pre-11-26 original scene sampler) with MXFP8 hybrid, using the same SFT recipe as the
2026-12-17 afternoon `aligned_mxfp8_hybrid_168` run, then full navtest eval. The arm was
armed on `ott9-a51` at 2026-12-17 17:52 CST with gate 2026-12-18 04:00:00 CST and
completed both stages before the 09:00 CST deadline.

**Paths.**
- MXFP8 run dir (node-local on ott9-a51): `/data2/lmc/mxfp8_hybrid_20261217/sft_ptlr5e5_hybrid168_s42`
  (`train.log`, `trainer_state.json`, `training_args.bin`,
  `model-00001-of-00002.safetensors` 4.7G, `model-00002-of-00002.safetensors` 1.7G,
  `model.safetensors.index.json` 149K, plus `configuration.json`,
  `video_preprocessor_config.json`, `chat_template.json`, `preprocessor_config.json` and the
  tokenizer files).
- Init checkpoint: `/mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs/pt_ptlr5e5` (BF16 nuPlan 8k root
  export, seed 42, pre-11-26 original scene sampler).
- Corresponding BF16 arm run dir: `/mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs/sft_ptlr5e5`
  (BF16 NAVSIM SFT initialized from `pt_ptlr5e5`; eval PDMS 0.854730).
- Eval dir: `/mnt/sfs_turbo/zyc/drivevla-w0-zyc/navsim_workspace/eval_sft_ptlr5e5_hybrid168_s42_full`
  (36,438 JSONs, 12,146 scored scenes).
- Markers: `/data2/lmc/ops_mxfp8_hybrid_20261217/sft_ptlr5e5_hybrid168_s42.pdms`
  (`0.8541095613888593`) and `/data2/lmc/ops_mxfp8_hybrid_20261217/sft_ptlr5e5_hybrid168_s42.DONE`.
- Launcher: `/data2/lmc/ops_mxfp8_hybrid_20261217/run_mxfp8_hybrid_sft_ptlr5e5_20261218.sh`
  (tmux `mxfp8-sft-ptlr5e5`, node a51); logs under
  `/data2/lmc/ops_mxfp8_hybrid_20261217/`: `sft_ptlr5e5_hybrid168_s42.log`,
  `sft_ptlr5e5_hybrid168_s42.pane.log`, `sft_ptlr5e5_hybrid168_s42.out`,
  `sft_ptlr5e5_hybrid168_s42_eval.out`, `sft_ptlr5e5_hybrid168_s42.guard.log`.
- Code: branch `qwen-mxfp8` at `/mnt/sfs_turbo/lmc/DriveVLA-W0-mxfp8` (HEAD `a8bb31c6` at
  run time; SFT launcher/training code unchanged from `5f0daf1`), container `mxfp8-w0` on
  ott9-a51.

**Recipe (same as `aligned_mxfp8_hybrid_168`, only init checkpoint changed).**
`navsim2va_ross`, official trainval pickle
`/mnt/sfs_turbo/zjj/datasets/DriveVLA-W0/navsim_emu_vla_256_144_trainval_pre_1s.pkl`,
8 NPUs x bs 6 x ga 1 (gbs 48), 4,000 steps, `scripts/sft/zero1.json`, lr 1e-5, wd 0.001,
warmup 200, cosine, clip 5.0, betas (0.9, 0.95), eps 1e-6, `GC=False`, seed 42,
deterministic, dropout removed, `DATALOADER_PIN_MEMORY=False`, logging every step.
**MXFP8 = hybrid**: E4M3 inputs/weights, E5M2 gradients, block size 32, E8M0 scales, applied
to `model.language_model.layers.`, ignoring `lm_head,o_proj` -> **168 Linear quantised**
(329 BF16), count self-check passed.

**Result.**
- SFT: 4000/4000, `TRAIN_EXIT=0`, completed 2026-12-18 05:46:27 CST;
  `train_runtime = 6291.4679 s` (1h44m51s, 1.54 s/it), `train_loss = 1.4955942`,
  final-step loss `1.4968`, final lr `1.7087e-12`, epoch `1.86`.
- Full navtest eval: `succ=12146`, **PDMS = 0.8541095613888593**, completed 2026-12-18
  06:08:16 CST (2h52m before the 09:00 deadline).
- BF16 counterpart (`sft_ptlr5e5`, run dir `/mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs/sft_ptlr5e5`)
  PDMS = **0.854730**; MXFP8 hybrid-168 is **−0.000621 PDMS (−0.0621 pd, −0.073 % relative)**
  vs BF16.

**PDMS sub-metrics** (means x100 over the same 12,146 valid scenes; CSV
`exp/eval_sft_ptlr5e5_hybrid168_s42_full/2026.12.17.22.03.03/2026.12.17.22.08.12.csv`
vs BF16 `exp/eval_ptlr5e5_full/2026.11.14.17.18.31/2026.11.14.17.23.33.csv`):

| Metric | BF16 `sft_ptlr5e5` | MXFP8 hybrid-168 | Delta (pp) |
|---|---:|---:|---:|
| **PDMS** (`score`) | **85.4730** | **85.4110** | **-0.0621** |
| NC `no_at_fault_collisions` | 98.4933 | 98.4069 | -0.0864 |
| DAC `drivable_area_compliance` | 93.6440 | 93.6852 | +0.0412 |
| DDC `driving_direction_compliance` | 97.8553 | 97.9541 | +0.0988 |
| EP `ego_progress` | 79.1506 | 79.0984 | -0.0521 |
| TTC `time_to_collision_within_bound` | 95.0766 | 94.9531 | -0.1235 |
| Comfort | 100.0000 | 99.9918 | -0.0082 |

**Loss trajectory.** `visualizations/loss-trajectories/mxfp8-hybrid168-sft-from-ptlr5e5-vs-bf16.png`
(same three-panel layout as `grouped-bf16-vs-grouped-cts196-s43.png`: full run log
loss with thin per-step + thick EMA 0.99, 2500-4000 zoom, relative error of EMA 0.9
vs BF16 from step 200). EMA 0.99 end: BF16 1.3477 vs MXFP8 1.3527 (+0.00497 nats,
+0.369 % rel); EMA 0.9 relative-error panel: mean +0.196 %, endpoint +0.390 %.

**Operational.** At the 04:00 gate all 8 NPUs were free; no reclaim, restart, or failure
occurred. The 20-minute monitor task
`scheduled-task:command:mcp:bf5cfe5b-56d6-4d48-b7fd-01fd17c695e6:schedule-task:monitor-mxfp8-sft-ptlr5e5-20261218`
was disabled on completion (06:08 CST).
