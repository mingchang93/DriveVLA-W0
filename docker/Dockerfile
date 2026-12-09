FROM swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.2.0-950-openeuler24.03-py3.12

# 代码和环境都在 /opt，挂 /mnt 时不会挡住它们。
COPY opt/py312-base      /opt/py312-base
COPY opt/venv-hif8       /opt/venv-hif8
COPY opt/DriveVLA-W0     /opt/DriveVLA-W0
COPY drivevla-env.sh     /opt/drivevla-env.sh

# 历史数据路径的父目录，供 bind mount 用。
RUN ln -s /opt/drivevla-env.sh /etc/profile.d/drivevla.sh \
 && mkdir -p /mnt/sfs_turbo/models \
             /mnt/sfs_turbo/datasets \
             /mnt/sfs_turbo/zyc/official_pretrain_meta/meta \
             /mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs \
             /mnt/sfs_turbo/lmc/navsim_openscene/openscene-v1.1/sensor_blobs \
             /mnt/sfs_turbo/zjj/datasets/DriveVLA-W0

WORKDIR /opt/DriveVLA-W0
