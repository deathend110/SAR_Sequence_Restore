#!/bin/bash
#SBATCH -J sar33_train_2gpu
#SBATCH -p dg50
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:2
#SBATCH -o logs/slurm/%x_%j.out
#SBATCH -e logs/slurm/%x_%j.err

# 可选双卡 RTX 5090 (2×32GB) DDP 训练模板（每卡保持单卡标定的最大 batch_size，两卡均打满显存）
# 提交示例（仅当个别长序列任务需要压缩墙钟时间时使用）：
#   sbatch -J q2_v5best_2g --export=ALL,DATASET_TAG=q2,CONFIG_YML=options/SAR/33_step32_128/q2/05_V5_APStat_Best_s42.yml \
#       scripts/slurm/33_step32_128/run_train_multi_gpu.slurm

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${REPO_ROOT}"
mkdir -p logs/slurm

: "${DATASET_TAG:?Must set DATASET_TAG}"
: "${CONFIG_YML:?Must set CONFIG_YML}"

ARCHIVE_ROOT="${ARCHIVE_ROOT:-/data/home/dg007034/dataset_range_2dsft_seg512_step32_stride480_128x128}"
USE_SHM="${USE_SHM:-0}"
AUTO_RESUME="${AUTO_RESUME:-1}"
NPROC="${NPROC:-2}"
MASTER_PORT=$(( 29500 + (${SLURM_JOB_ID:-1000} % 10000) ))

export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUNBUFFERED=1

echo "[INFO] Host=$(hostname) JobID=${SLURM_JOB_ID:-local} NPROC=${NPROC} Port=${MASTER_PORT}"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader

FORCE_YML_ARGS=(--force_yml "num_gpu=${NPROC}")
SHM_DIR=""
cleanup() {
  if [[ -n "${SHM_DIR}" && -d "${SHM_DIR}" ]]; then
    rm -rf "${SHM_DIR}"
  fi
}
trap cleanup EXIT INT TERM

if [[ "${USE_SHM}" == "1" ]]; then
  DATASET_KEY=$(.venv/bin/python -c "import json; d=json.load(open('docs/33_step32_128/dataset_registry.json')); print(d['${DATASET_TAG}']['dataset_key'])")
  SHM_DIR="/dev/shm/sar33_${USER}_${SLURM_JOB_ID:-$$}"
  mkdir -p "${SHM_DIR}"
  tar -xzf "${ARCHIVE_ROOT}/GT.tar.gz" -C "${SHM_DIR}" &
  PID_GT=$!
  tar -xzf "${ARCHIVE_ROOT}/${DATASET_KEY}.tar.gz" -C "${SHM_DIR}" &
  PID_LQ=$!
  wait "${PID_GT}" "${PID_LQ}"

  SHM_GT="${SHM_DIR}/GT"
  SHM_LQ="${SHM_DIR}/${DATASET_KEY}/LQ"
  FORCE_YML_ARGS+=(
    "datasets:train:dataroot_lq=${SHM_LQ}"
    "datasets:train:dataroot_gt=${SHM_GT}"
    "datasets:val:dataroot_lq=${SHM_LQ}"
    "datasets:val:dataroot_gt=${SHM_GT}"
  )
else
  DATASET_KEY=$(.venv/bin/python -c "import json; d=json.load(open('docs/33_step32_128/dataset_registry.json')); print(d['${DATASET_TAG}']['dataset_key'])")
  UNPACKED_GT="${ARCHIVE_ROOT}/unpacked/GT"
  UNPACKED_LQ="${ARCHIVE_ROOT}/unpacked/${DATASET_KEY}/LQ"
  if [[ ! -d "${UNPACKED_GT}" || ! -d "${UNPACKED_LQ}" ]]; then
    echo "[ERROR] Unpacked dataset not found: GT=${UNPACKED_GT}, LQ=${UNPACKED_LQ}" >&2
    exit 1
  fi
  echo "[INFO] Using unpacked dataset: GT=${UNPACKED_GT}, LQ=${UNPACKED_LQ}"
fi

TRAIN_CMD=(
  .venv/bin/python -m torch.distributed.run
  --nproc_per_node="${NPROC}"
  --master_port="${MASTER_PORT}"
  basicsr/train.py
  -opt "${CONFIG_YML}"
  --launcher pytorch
)
if [[ "${AUTO_RESUME}" == "1" ]]; then
  TRAIN_CMD+=(--auto_resume)
fi
TRAIN_CMD+=("${FORCE_YML_ARGS[@]}")

echo "[INFO] Launching DDP: ${TRAIN_CMD[*]}"
"${TRAIN_CMD[@]}"

EXP_NAME=$(.venv/bin/python -c "import yaml; print(yaml.safe_load(open('${CONFIG_YML}', encoding='utf-8'))['name'])")
if [[ -d "experiments/${EXP_NAME}/models" ]]; then
  echo "[INFO] Pruning checkpoints and linking net_g_best_psnr.pth for experiments/${EXP_NAME} ..."
  .venv/bin/python scripts/prune_checkpoints.py --exp-dir "experiments/${EXP_NAME}"
fi
