#!/bin/bash
#SBATCH -J sar33_eval_grpA
#SBATCH -p dg50
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH -o logs/slurm/%x_%j.out
#SBATCH -e logs/slurm/%x_%j.err

# Group A (q2 & qh2p5_ql1p5) 统一评估 + 7 张高分辨率图表生成作业
# 使用计算节点 /dev/shm 并行解压 GT + q2 + qh2p5_ql1p5 消除 GPFS 随机小文件 I/O

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${REPO_ROOT}"
mkdir -p logs/slurm

ARCHIVE_ROOT="${ARCHIVE_ROOT:-/data/home/dg007034/dataset_range_2dsft_seg512_step32_stride480_128x128}"
OUT_DIR="${OUT_DIR:-docs/33_step32_128/eval_groupA}"
USE_SHM="${USE_SHM:-1}"

export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUNBUFFERED=1

echo "[INFO] Host=$(hostname) JobID=${SLURM_JOB_ID:-local} OutDir=${OUT_DIR}"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader

SHM_DIR=""
cleanup() {
  if [[ -n "${SHM_DIR}" && -d "${SHM_DIR}" ]]; then
    echo "[INFO] Cleaning up ${SHM_DIR}"
    rm -rf "${SHM_DIR}"
  fi
}
trap cleanup EXIT INT TERM

EXTRA_IO_ARGS=()
if [[ "${USE_SHM}" == "1" ]]; then
  Q2_KEY=$(.venv/bin/python -c "import json; d=json.load(open('docs/33_step32_128/dataset_registry.json')); print(d['q2']['dataset_key'])")
  HL_KEY=$(.venv/bin/python -c "import json; d=json.load(open('docs/33_step32_128/dataset_registry.json')); print(d['qh2p5_ql1p5']['dataset_key'])")
  SHM_DIR="/dev/shm/sar33_eval_${USER}_${SLURM_JOB_ID:-$$}"
  mkdir -p "${SHM_DIR}"
  echo "[INFO] Extracting GT, ${Q2_KEY}, ${HL_KEY} into ${SHM_DIR} ..."
  T0=$(date +%s)
  tar -xzf "${ARCHIVE_ROOT}/GT.tar.gz" -C "${SHM_DIR}" &
  P1=$!
  tar -xzf "${ARCHIVE_ROOT}/${Q2_KEY}.tar.gz" -C "${SHM_DIR}" &
  P2=$!
  tar -xzf "${ARCHIVE_ROOT}/${HL_KEY}.tar.gz" -C "${SHM_DIR}" &
  P3=$!
  wait "${P1}" "${P2}" "${P3}"
  echo "[INFO] Extracted 3 archives into /dev/shm in $(( $(date +%s) - T0 ))s."
  EXTRA_IO_ARGS=(
    --dataroot-gt "${SHM_DIR}/GT"
    --dataroot-lq-map "q2=${SHM_DIR}/${Q2_KEY}/LQ,qh2p5_ql1p5=${SHM_DIR}/${HL_KEY}/LQ"
  )
fi

echo "[INFO] Running unified GPU evaluation (test + val for q2 & qh2p5_ql1p5) ..."
.venv/bin/python -u scripts/eval_33_step32_128.py \
  --out-dir "${OUT_DIR}" \
  --datasets "q2,qh2p5_ql1p5" \
  --splits "test,val" \
  --num-vis-samples 3 \
  "${EXTRA_IO_ARGS[@]}"

echo "[INFO] Generating 7 publication-quality charts and Markdown summary ..."
.venv/bin/python -u scripts/plot_33_step32_128_eval.py --eval-dir "${OUT_DIR}"

echo "[DONE] Unified evaluation and plotting finished cleanly."
