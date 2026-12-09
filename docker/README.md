# HiF8 训练镜像

CANN 9.2.0 公共基础镜像 + `qwen-hif8` 代码 + `/opt/venv-hif8` 环境，自包含：
目标机不需要 CANN 之外的 Python 环境，也不需要 `/mnt/sfs_turbo`。模型权重和数据
从宿主机挂进去。

## 构建（a52）

```bash
# 1) 代码必须是已推送的 commit
git -C /mnt/sfs_turbo/lmc/DriveVLA-W0 fetch https://github.com/mingchang93/DriveVLA-W0.git qwen-hif8
bash docker/prepare_context.sh        # 产出 /mnt/sfs_turbo/lmc/docker-hif8-build
bash docker/build.sh                  # 产出 drivevla-w0-hif8:qwen-hif8-6ccc0c1
```

## 运行

```bash
MODEL_ROOT=/path/models DATA_ROOT=/path/data RUNS_ROOT=/path/runs bash docker/run.sh
```

然后用下面的环境变量指到挂载点：

| 变量 | 指向 |
|---|---|
| `MODEL` | 骨干权重目录，或上一阶段的 ckpt |
| `SD_MODEL` | `stable-diffusion-v1-5/unet` |
| `DATA` | nuPlan / NAVSIM 的 pickle |
| `CAM` | 相机图根目录（`<log>/CAM_F0/<frame>.jpg`） |
| `OUT` | 输出目录，落在 `RUNS_ROOT` 下 |
| `HIF8` | 空 = bf16，`cts`，`dts` |

不传就退回脚本里的历史路径（`/mnt/sfs_turbo/...`），那些在容器里不存在，会直接
报文件找不到，不会静默跑错数据。

## 导出

```bash
docker save drivevla-w0-hif8:qwen-hif8-6ccc0c1 | gzip -1 \
  > /mnt/sfs_turbo/lmc/drivevla-w0-hif8-qwen-hif8-6ccc0c1.tar.gz
```
