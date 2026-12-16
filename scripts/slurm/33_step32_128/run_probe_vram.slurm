#!/bin/bash
#SBATCH -J sar33_preflight_probe
#SBATCH -p dg50
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH -o logs/slurm/%x_%j.out
#SBATCH -e logs/slurm/%x_%j.err

# 单卡计算节点联合预检作业（零占用登录节点）：
#   1. 先在 5090 上跑完 5 个核心模型的 33×128×128 端到端冒烟验证（前向/反向/热启恒等/33帧验证）；
#   2. 冒烟通过后立即二分探测 5 个模型的最大安全 batch_size（峰值锁定 26–29 GB / 32 GB），
#      输出 docs/33_step32_128/vram_probe_5090.json 并自动回填至全部数据集 YAML。
# 提交命令（用户确认启动显卡后再执行）：
#   mkdir -p logs/slurm && sbatch scripts/slurm/33_step32_128/run_probe_vram.slurm

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${REPO_ROOT}"
mkdir -p logs/slurm

RUN_SMOKE="${RUN_SMOKE:-1}"
CONFIG_DIR="${CONFIG_DIR:-options/SAR/33_step32_128/q2}"
MAX_VRAM_GB="${MAX_VRAM_GB:-29.0}"
OUT_JSON="${OUT_JSON:-docs/33_step32_128/vram_probe_5090.json}"
APPLY_ROOT="${APPLY_ROOT:-options/SAR/33_step32_128}"

export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUNBUFFERED=1

echo "[INFO] Host=$(hostname) JobID=${SLURM_JOB_ID:-local} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

if [[ "${RUN_SMOKE}" == "1" ]]; then
  echo "[INFO] Step 1/2: Running 5-model 33x128x128 end-to-end smoke test on GPU..."
  .venv/bin/python -u scripts/smoke_test_33_step32_128.py --device cuda
fi

echo "[INFO] Step 2/2: Probing RTX 5090 32GB optimal batch sizes..."
CMD=(
  .venv/bin/python -u scripts/probe_vram_33_step32_128.py
  --config-dir "${CONFIG_DIR}"
  --max-vram-gb "${MAX_VRAM_GB}"
  --out-json "${OUT_JSON}"
)
if [[ -n "${APPLY_ROOT}" ]]; then
  CMD+=(--apply-to-root "${APPLY_ROOT}")
fi

echo "[INFO] Running: ${CMD[*]}"
"${CMD[@]}"
