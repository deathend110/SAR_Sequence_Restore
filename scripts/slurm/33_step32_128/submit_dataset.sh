#!/bin/bash
# 按数据集一键编排提交 33_step32_128 的 5 个核心单卡作业（默认仅 --dry-run 打印命令，传入 --submit 才真正 sbatch）
#
# 用法：
#   bash scripts/slurm/33_step32_128/submit_dataset.sh q2                  # 干跑查看全部 sbatch 命令
#   bash scripts/slurm/33_step32_128/submit_dataset.sh q2 --stage1 --submit # 仅提交底座 #1 A_init + #2 V5_Single
#   bash scripts/slurm/33_step32_128/submit_dataset.sh q2 --stage2 --submit # 仅提交序列 #3/#4/#5（底座已出权重）
#   bash scripts/slurm/33_step32_128/submit_dataset.sh q2 --chain --submit  # 一次性提交底座并用 afterok 串联序列模型

set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <dataset_tag> [--stage1|--stage2|--chain] [--submit]" >&2
  echo "  dataset_tag: q2 | q2p5 | q3 | qh2p5_ql1p5 | qh3_ql2 | qh4_ql2" >&2
  exit 1
fi

TAG="$1"
shift

MODE="chain"
DO_SUBMIT=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage1) MODE="stage1" ;;
    --stage2) MODE="stage2" ;;
    --chain)  MODE="chain" ;;
    --submit) DO_SUBMIT=1 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
  shift
done

CFG_DIR="options/SAR/33_step32_128/${TAG}"
SLURM_SCRIPT="scripts/slurm/33_step32_128/run_train_single_gpu.slurm"
if [[ ! -d "${CFG_DIR}" ]]; then
  echo "[ERROR] Config dir not found: ${CFG_DIR}" >&2
  exit 1
fi

mkdir -p logs/slurm

run_or_echo() {
  local job_name="$1"
  local cfg_yml="$2"
  local dep_arg="${3:-}"
  local cmd=(sbatch --parsable -J "${job_name}")
  if [[ -n "${dep_arg}" ]]; then
    cmd+=(--dependency="afterok:${dep_arg}")
  fi
  cmd+=(--export="ALL,DATASET_TAG=${TAG},CONFIG_YML=${cfg_yml}" "${SLURM_SCRIPT}")

  if [[ "${DO_SUBMIT}" == "1" ]]; then
    local jid
    jid=$("${cmd[@]}")
    echo "[SUBMITTED] ${job_name} -> JobID=${jid} (${cfg_yml})" >&2
    echo "${jid}"
  else
    echo "[DRY-RUN] ${cmd[*]}" >&2
    echo "DRY_${job_name}"
  fi
}

JID_A=""
JID_V5S=""

if [[ "${MODE}" == "stage1" || "${MODE}" == "chain" ]]; then
  JID_A=$(run_or_echo "${TAG}_01_ainit" "${CFG_DIR}/01_A_init_s42.yml")
  JID_V5S=$(run_or_echo "${TAG}_02_v5s" "${CFG_DIR}/02_V5_Single_s42.yml")
fi

if [[ "${MODE}" == "stage2" || "${MODE}" == "chain" ]]; then
  DEP_A=""
  DEP_V5S=""
  if [[ "${MODE}" == "chain" ]]; then
    DEP_A="${JID_A}"
    DEP_V5S="${JID_V5S}"
  fi
  run_or_echo "${TAG}_03_hlrv2" "${CFG_DIR}/03_V2_HLR_v2_s42.yml" "${DEP_A}" >/dev/null
  run_or_echo "${TAG}_04_v31"   "${CFG_DIR}/04_V31_E2_WDSR_s42.yml" "${DEP_A}" >/dev/null
  run_or_echo "${TAG}_05_v5b"   "${CFG_DIR}/05_V5_APStat_Best_s42.yml" "${DEP_V5S}" >/dev/null
fi
