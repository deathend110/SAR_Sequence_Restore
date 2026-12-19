#!/usr/bin/env bash
# RTX 4090 x2 (默认 GPU 1,2) 标准化 DDP 训练 + 自动按 val_id 建软链（不删 .pth，仅清 .state）
# 用法：bash scripts/run_ddp_4090.sh <CONFIG_YML> [MASTER_PORT] [GPU_IDS]
set -euo pipefail

CONFIG_YML="${1:?Usage: run_ddp_4090.sh <CONFIG_YML> [MASTER_PORT] [GPU_IDS]}"
MASTER_PORT="${2:-29850}"
GPU_IDS="${3:-1,2}"
NPROC=$(echo "${GPU_IDS}" | awk -F',' '{print NF}')

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

# 1. 启动前确保 /dev/shm .npy 缓存就绪（若重启丢失则自动从 NVMe 秒级恢复）
if [[ ! -f /dev/shm/sar33_npy_cache/index.json ]]; then
  echo "[INFO] /dev/shm/sar33_npy_cache missing, restoring via pack_33_step32_128_npy.py ..."
  .venv/bin/python scripts/pack_33_step32_128_npy.py
fi

# 2. 启动前实时校验目标 GPU 显存空闲（防止误撞他人任务）
echo "[INFO] Target GPUs: ${GPU_IDS} (NPROC=${NPROC}, PORT=${MASTER_PORT})"
nvidia-smi --id="${GPU_IDS}" --query-gpu=index,name,memory.used,memory.free --format=csv,noheader

export CUDA_VISIBLE_DEVICES="${GPU_IDS}"
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export NCCL_IB_DISABLE=1
export PYTHONUNBUFFERED=1

.venv/bin/python -m torch.distributed.run \
  --nproc_per_node="${NPROC}" \
  --master_port="${MASTER_PORT}" \
  basicsr/train.py \
  -opt "${CONFIG_YML}" \
  --launcher pytorch \
  --auto_resume

# 3. 训练完毕：仅清理 .state 优化器状态，完整保留全部 net_g_*.pth，按 val_id 自动建软链
EXP_NAME=$(.venv/bin/python -c "import yaml; print(yaml.safe_load(open('${CONFIG_YML}', encoding='utf-8'))['name'])")
if [[ -d "experiments/${EXP_NAME}/models" ]]; then
  echo "[INFO] Linking best checkpoints on val_id (keep all .pth, prune .state) for experiments/${EXP_NAME} ..."
  .venv/bin/python scripts/prune_checkpoints.py \
    --exp-dir "experiments/${EXP_NAME}" \
    --select-dataset val_id \
    --keep-all-models
fi
