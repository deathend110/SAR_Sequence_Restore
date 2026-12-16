#!/bin/bash
#SBATCH -J sar33_unpack
#SBATCH -p dg50
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH -o logs/slurm/%x_%j.out
#SBATCH -e logs/slurm/%x_%j.err

# 0 卡纯 CPU 计算节点解压作业：将共享 GT 与全部 6 个 LQ 压缩包并行解压至 unpacked/
# 严格不在登录节点执行，且不占用任何 GPU 资源。

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${REPO_ROOT}"
mkdir -p logs/slurm

ARCHIVE_ROOT="${ARCHIVE_ROOT:-/data/home/dg007034/dataset_range_2dsft_seg512_step32_stride480_128x128}"
OUT_DIR="${OUT_DIR:-${ARCHIVE_ROOT}/unpacked}"
mkdir -p "${OUT_DIR}"

echo "[INFO] Host=$(hostname) JobID=${SLURM_JOB_ID:-local} CPUs=${SLURM_CPUS_PER_TASK:-8}"
echo "[INFO] Source=${ARCHIVE_ROOT}"
echo "[INFO] Target=${OUT_DIR}"

shopt -s nullglob
ARCHIVES=(
  "${ARCHIVE_ROOT}/GT.tar.gz"
  "${ARCHIVE_ROOT}"/range_2d_sft_*.tar.gz
)
if [[ ${#ARCHIVES[@]} -eq 0 ]]; then
  echo "[ERROR] No .tar.gz archives found under ${ARCHIVE_ROOT}" >&2
  exit 1
fi

unpack_one() {
  local tar_path="$1"
  local base
  base="$(basename "${tar_path}" .tar.gz)"
  local marker="${OUT_DIR}/.${base}.unpacked_ok"
  if [[ -f "${marker}" ]]; then
    echo "[SKIP] Already unpacked: ${base}"
    return 0
  fi
  local t0
  t0=$(date +%s)
  echo "[START] Unpacking ${base}.tar.gz ..."
  tar -xzf "${tar_path}" -C "${OUT_DIR}"
  local dt=$(( $(date +%s) - t0 ))
  touch "${marker}"
  echo "[DONE]  Unpacked ${base} in ${dt}s."
}

# 7 个包并发各占 1 核（总计 <= 8 核），充分利用计算节点 CPU 并行解压
PIDS=()
for tar_path in "${ARCHIVES[@]}"; do
  if [[ ! -f "${tar_path}" ]]; then
    echo "[ERROR] Missing archive: ${tar_path}" >&2
    exit 1
  fi
  unpack_one "${tar_path}" &
  PIDS+=($!)
done

FAILED=0
for pid in "${PIDS[@]}"; do
  if ! wait "${pid}"; then
    FAILED=1
  fi
done

if [[ "${FAILED}" != "0" ]]; then
  echo "[ERROR] One or more archives failed to unpack." >&2
  exit 1
fi

echo "================ Unpack Verification ================"
GT_CNT=$(find "${OUT_DIR}/GT" -mindepth 1 -maxdepth 1 -type d | wc -l)
echo "[VERIFY] GT sequences: ${GT_CNT}"
for d in "${OUT_DIR}"/range_2d_sft_*; do
  if [[ -d "${d}/LQ" ]]; then
    CNT=$(find "${d}/LQ" -mindepth 1 -maxdepth 1 -type d | wc -l)
    echo "[VERIFY] $(basename "${d}")/LQ sequences: ${CNT}"
  fi
done
echo "[ALL DONE] Unpack finished at $(date '+%F %T')"
