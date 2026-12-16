#!/bin/bash
#SBATCH -J sar33_train
#SBATCH -p dg50
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH -o logs/slurm/%x_%j.out
#SBATCH -e logs/slurm/%x_%j.err

# 单卡 RTX 5090 (32GB) + 16 CPU 训练模板（默认 USE_SHM=1 解压至计算节点 /dev/shm 内存盘消除 GPFS I/O 瓶颈；可传 USE_SHM=0 直读 unpacked/）
# 提交示例：
#   mkdir -p logs/slurm
#   sbatch -J q2_a_init --export=ALL,DATASET_TAG=q2,CONFIG_YML=options/SAR/33_step32_128/q2/01_A_init_s42.yml \
#       scripts/slurm/33_step32_128/run_train_single_gpu.slurm

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${REPO_ROOT}"
mkdir -p logs/slurm

: "${DATASET_TAG:?Must set DATASET_TAG (e.g. q2, q2p5, q3, qh2p5_ql1p5, qh3_ql2, qh4_ql2)}"
: "${CONFIG_YML:?Must set CONFIG_YML (path to YAML config)}"

ARCHIVE_ROOT="${ARCHIVE_ROOT:-/data/home/dg007034/dataset_range_2dsft_seg512_step32_stride480_128x128}"
USE_SHM="${USE_SHM:-1}"
AUTO_RESUME="${AUTO_RESUME:-1}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUNBUFFERED=1

echo "[INFO] Host=$(hostname) JobID=${SLURM_JOB_ID:-local} Dataset=${DATASET_TAG} Config=${CONFIG_YML}"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader

FORCE_YML_ARGS=()
SHM_DIR=""
cleanup() {
  if [[ -n "${SHM_DIR}" && -d "${SHM_DIR}" ]]; then
    echo "[INFO] Cleaning up ${SHM_DIR}"
    rm -rf "${SHM_DIR}"
  fi
}
trap cleanup EXIT INT TERM

if [[ "${USE_SHM}" == "1" ]]; then
  # 从 registry 解析该数据集对应的压缩包名，并将 GT + LQ 解压到计算节点本地 /dev/shm 消除 GPFS 小文件 I/O 瓶颈
  DATASET_KEY=$(.venv/bin/python -c "import json; d=json.load(open('docs/33_step32_128/dataset_registry.json')); print(d['${DATASET_TAG}']['dataset_key'])")
  LQ_TAR="${ARCHIVE_ROOT}/${DATASET_KEY}.tar.gz"
  GT_TAR="${ARCHIVE_ROOT}/GT.tar.gz"
  if [[ ! -f "${GT_TAR}" || ! -f "${LQ_TAR}" ]]; then
    echo "[ERROR] Missing archive(s): GT=${GT_TAR}, LQ=${LQ_TAR}" >&2
    exit 1
  fi

  SHM_DIR="/dev/shm/sar33_${USER}_${SLURM_JOB_ID:-$$}"
  mkdir -p "${SHM_DIR}"
  echo "[INFO] Extracting GT & ${DATASET_KEY} into ${SHM_DIR} ..."
  T0=$(date +%s)
  tar -xzf "${GT_TAR}" -C "${SHM_DIR}" &
  PID_GT=$!
  tar -xzf "${LQ_TAR}" -C "${SHM_DIR}" &
  PID_LQ=$!
  wait "${PID_GT}" "${PID_LQ}"
  echo "[INFO] Extracted into /dev/shm in $(( $(date +%s) - T0 ))s."

  SHM_GT="${SHM_DIR}/GT"
  SHM_LQ="${SHM_DIR}/${DATASET_KEY}/LQ"
  FORCE_YML_ARGS=(
    --force_yml
    "datasets:train:dataroot_lq=${SHM_LQ}"
    "datasets:train:dataroot_gt=${SHM_GT}"
    "datasets:val:dataroot_lq=${SHM_LQ}"
    "datasets:val:dataroot_gt=${SHM_GT}"
  )
else
  # 默认直读已解压的 unpacked/ 目录，启动前先校验路径存在
  DATASET_KEY=$(.venv/bin/python -c "import json; d=json.load(open('docs/33_step32_128/dataset_registry.json')); print(d['${DATASET_TAG}']['dataset_key'])")
  UNPACKED_GT="${ARCHIVE_ROOT}/unpacked/GT"
  UNPACKED_LQ="${ARCHIVE_ROOT}/unpacked/${DATASET_KEY}/LQ"
  if [[ ! -d "${UNPACKED_GT}" || ! -d "${UNPACKED_LQ}" ]]; then
    echo "[ERROR] Unpacked dataset not found: GT=${UNPACKED_GT}, LQ=${UNPACKED_LQ}" >&2
    exit 1
  fi
  echo "[INFO] Using unpacked dataset: GT=${UNPACKED_GT}, LQ=${UNPACKED_LQ}"
fi

TRAIN_CMD=(.venv/bin/python -u basicsr/train.py -opt "${CONFIG_YML}")
if [[ "${AUTO_RESUME}" == "1" ]]; then
  TRAIN_CMD+=(--auto_resume)
fi
if [[ ${#FORCE_YML_ARGS[@]} -gt 0 ]]; then
  TRAIN_CMD+=("${FORCE_YML_ARGS[@]}")
fi
if [[ -n "${EXTRA_ARGS}" ]]; then
  # shellcheck disable=SC2206
  TRAIN_CMD+=(${EXTRA_ARGS})
fi

echo "[INFO] Launching: ${TRAIN_CMD[*]}"
"${TRAIN_CMD[@]}"

# 训练完成后自动挑选最优 PSNR/SSIM 并生成 net_g_best_psnr.pth 软链，保障下游序列作业无缝热启
EXP_NAME=$(.venv/bin/python -c "import yaml; print(yaml.safe_load(open('${CONFIG_YML}', encoding='utf-8'))['name'])")
if [[ -d "experiments/${EXP_NAME}/models" ]]; then
  echo "[INFO] Pruning checkpoints and linking net_g_best_psnr.pth for experiments/${EXP_NAME} ..."
  .venv/bin/python scripts/prune_checkpoints.py --exp-dir "experiments/${EXP_NAME}"
fi
