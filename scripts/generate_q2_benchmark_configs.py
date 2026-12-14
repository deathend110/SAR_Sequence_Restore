"""生成全 Q=2 基准测试（11 个模型，方案 I：均匀像素权 1.0/1.0 + 非因果对称重叠损失）的全部隔离 YAML 配置。"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import yaml


Q2_ROOT = '/data/cjz/SAR_Transformer/dataset_range_2dsft/range_2d_sft_q2_s0_fr1p3_fa0p4_phi0_lp0p99_hp99p9_roi600'
Q2_LQ = f'{Q2_ROOT}/LQ'
Q2_GT = f'{Q2_ROOT}/GT'
SPLIT_TRAIN = 'docs/UCAN_exp1/splits/scene_split_v1/train.txt'
SPLIT_VAL = 'docs/UCAN_exp1/splits/scene_split_v1/val.txt'
OUT_DIR = Path('options/SAR/q2_benchmark')

A_INIT_CKPT = 'experiments/sar_q2_01_a_init_s42/models/net_g_best_psnr.pth'
V5_SINGLE_CKPT = 'experiments/sar_q2_08b_v5_single_512x512_s42/models/net_g_best_psnr.pth'


def _load(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding='utf-8'))


def _patch_datasets(cfg: dict) -> None:
    for split_key in ('train', 'val', 'test'):
        if split_key in cfg.get('datasets', {}):
            ds = cfg['datasets'][split_key]
            ds['dataroot_lq'] = Q2_LQ
            ds['dataroot_gt'] = Q2_GT
            if split_key == 'train':
                ds['split_file'] = SPLIT_TRAIN
            elif split_key == 'val':
                ds['split_file'] = SPLIT_VAL
            else:
                ds['split_file'] = 'docs/UCAN_exp1/splits/scene_split_v1/test.txt'


def _patch_option1_losses(cfg: dict, symmetric_overlap: bool = True) -> None:
    """方案 I：统一像素级损失权重为均匀 1.0/1.0，并将非因果 DirectionalOverlapLoss 置为对称双向。"""
    tr = cfg.get('train', {})
    if 'l_region_weight' in tr:
        tr['l_region_weight'] = 1.0
    if 'f4_frame_weight' in tr:
        tr['f4_frame_weight'] = 1.0
    for loss_item in tr.get('extra_losses', []) or []:
        if loss_item.get('type') == 'DirectionalOverlapLoss' and symmetric_overlap:
            loss_item['symmetric'] = True
    # 修正 PyYAML 科学计数法浮点格式
    pix = tr.get('pixel_opt')
    if isinstance(pix, dict) and 'eps' in pix:
        pix['eps'] = float(pix['eps'])


def _dump(cfg: dict, filename: str, header: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    text = f'# {header}\n' + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
    (OUT_DIR / filename).write_text(text, encoding='utf-8')


def main() -> None:
    # 00. 评测 A_init_q2 与 LQ 基准的序列包装配置
    c00 = _load('options/SAR/cross_frame_v1/eval_a_init.yml')
    c00['name'] = 'sar_q2_00_eval_a_init'
    _patch_datasets(c00)
    c00['path']['pretrain_backbone_g'] = A_INIT_CKPT
    c00['dist_params'] = {'backend': 'nccl', 'port': 29591}
    _dump(c00, 'Q2_00_eval_A_init.yml', 'Q=2 基准：A_init_q2 与 LQ 序列评测配置')

    # 01. A_init_q2 (UCAN 单帧底座, 100k, milestones=[60k, 85k])
    c01 = _load('options/SAR/train_ucan_a_init_scene_v1.yml')
    c01['name'] = 'sar_q2_01_a_init_s42'
    c01['network_g']['use_checkpoint'] = True
    _patch_datasets(c01)
    c01['train']['total_iter'] = 100000
    c01['train']['scheduler']['milestones'] = [60000, 85000]
    c01['val']['val_freq'] = 100000
    c01['val']['val_iters'] = [20000, 40000, 60000, 80000, 100000]
    c01['logger']['save_checkpoint_freq'] = 100000
    c01['logger']['save_checkpoint_iters'] = [20000, 40000, 60000, 80000, 100000]
    c01['dist_params'] = {'backend': 'nccl', 'port': 29591}
    _patch_option1_losses(c01)
    _dump(c01, 'Q2_01_A_init_s42.yml', 'Q=2 #1: A_init_q2 (UCAN 单帧底座, scene_split_v1, 100k)')

    # 02. v1_D1_q2 (UCANSequence v1 D1, 从 A_init_q2 热启骨干)
    c02 = _load('options/SAR/cross_frame_v1/D1_s42.yml')
    c02['name'] = 'sar_q2_02_v1_d1_s42'
    _patch_datasets(c02)
    c02['path'] = {
        'pretrain_backbone_g': A_INIT_CKPT,
        'strict_load_g': True,
        'param_key_g': 'params',
        'resume_state': None,
    }
    c02['dist_params'] = {'backend': 'nccl', 'port': 29592}
    _patch_option1_losses(c02)
    _dump(c02, 'Q2_02_v1_D1_s42.yml', 'Q=2 #2: v1_D1_q2 (UCANSequence v1 质量门控跨帧, 20k)')

    # 03. HLR_v2_q2 (2 GPU, bs=2/GPU -> global_bs=4, 4.5k, 均匀像素权 + 原生对称 overlap_consistency=0.1)
    c03 = _load('options/SAR/v2_step3/UCAN_HLR_v2_s42.yml')
    c03['name'] = 'sar_q2_03_hlr_v2_s42'
    c03['num_gpu'] = 2
    c03['datasets']['train']['batch_size_per_gpu'] = 2
    _patch_datasets(c03)
    c03['path']['pretrain_backbone_g'] = A_INIT_CKPT
    c03['dist_params'] = {'backend': 'nccl', 'port': 29593}
    _patch_option1_losses(c03)
    _dump(c03, 'Q2_03_HLR_v2_s42.yml', 'Q=2 #3: HLR_v2_q2 (UCANSequence HLR v2, 方案 I 均匀像素权 + 对称重叠)')

    # 04. HLR_v2_extra_losses_q2 (4.5k, 方案 I 均匀像素权 + 对称重叠)
    c04 = _load('options/SAR/v2_step3/UCAN_HLR_v2_extra_losses_s42.yml')
    c04['name'] = 'sar_q2_04_hlr_v2_extra_s42'
    _patch_datasets(c04)
    c04['path']['pretrain_backbone_g'] = A_INIT_CKPT
    c04['dist_params'] = {'backend': 'nccl', 'port': 29594}
    _patch_option1_losses(c04, symmetric_overlap=True)
    _dump(c04, 'Q2_04_HLR_v2_extra_s42.yml', 'Q=2 #4: HLR_v2_extra_losses_q2 (方案 I 均匀像素权 + 对称重叠)')

    # 05. V31_E1_APCalib_q2 (4.5k, 方案 I)
    c05 = _load('options/SAR/v3_1/UCAN_v3_1_E1_APCalib_s42.yml')
    c05['name'] = 'sar_q2_05_v31_e1_apcalib_s42'
    _patch_datasets(c05)
    c05['path']['pretrain_backbone_g'] = A_INIT_CKPT
    c05['dist_params'] = {'backend': 'nccl', 'port': 29595}
    _patch_option1_losses(c05, symmetric_overlap=True)
    _dump(c05, 'Q2_05_V31_E1_APCalib_s42.yml', 'Q=2 #5: V31_E1_APCalib_q2 (方案 I 均匀像素权 + 对称重叠)')

    # 06. UCAN_v31_Best_q2 (V31_E2_WDSR, 4.5k, 方案 I)
    c06 = _load('options/SAR/v3_1/UCAN_v3_1_E2_WDSR_s42.yml')
    c06['name'] = 'sar_q2_06_v31_e2_wdsr_s42'
    _patch_datasets(c06)
    c06['path']['pretrain_backbone_g'] = A_INIT_CKPT
    c06['dist_params'] = {'backend': 'nccl', 'port': 29596}
    _patch_option1_losses(c06, symmetric_overlap=True)
    _dump(c06, 'Q2_06_V31_E2_WDSR_s42.yml', 'Q=2 #6: UCAN_v31_Best_q2 (V31_E2_WDSR, 方案 I 均匀像素权 + 对称重叠)')

    # 07. V31_Causal_L1_q2 (4.5k, 方案 I 均匀像素权, 关重叠损失)
    c07 = _load('options/SAR/v3_1/UCAN_v3_1_Causal_L1_s42.yml')
    c07['name'] = 'sar_q2_07_v31_causal_l1_s42'
    _patch_datasets(c07)
    c07['path']['pretrain_backbone_g'] = A_INIT_CKPT
    c07['dist_params'] = {'backend': 'nccl', 'port': 29597}
    _patch_option1_losses(c07, symmetric_overlap=False)
    _dump(c07, 'Q2_07_V31_Causal_L1_s42.yml', 'Q=2 #7: V31_Causal_L1_q2 (方案 I 均匀像素权, 无重叠损失)')

    # 08a. V5_Single_q2 Stage 1a (64k @ 256x512, 吸收 Step 2 稳健超参: wd=5e-4, mse=1.0, 均匀 1.0/1.0)
    c08a = _load('options/SAR/v5/APStat_v5_Step2_V5Single_256x512_s42_40k_to_64k.yml')
    c08a['name'] = 'sar_q2_08a_v5_single_256x512_s42'
    _patch_datasets(c08a)
    c08a['path']['pretrain_network_g'] = None
    c08a['train']['total_iter'] = 64000
    c08a['train']['optim_g']['lr'] = 3.0e-04
    c08a['train']['optim_g']['weight_decay'] = 5.0e-04
    c08a['train']['scheduler']['periods'] = [64000]
    c08a['train']['scheduler']['eta_min'] = 3.0e-05
    c08a['train']['mse_loss_weight'] = 1.0
    c08a['val']['val_freq'] = 64000
    c08a['val']['val_iters'] = [20000, 40000, 52000, 64000]
    c08a['logger']['save_checkpoint_freq'] = 64000
    c08a['logger']['save_checkpoint_iters'] = [20000, 40000, 52000, 64000]
    c08a['dist_params'] = {'backend': 'nccl', 'port': 29598}
    _patch_option1_losses(c08a)
    _dump(c08a, 'Q2_08a_V5_Single_256x512_s42.yml', 'Q=2 #8a: V5_Single_q2 256x512 (64k, 均匀像素权 1.0/1.0)')

    # 08b. V5_Single_q2 Stage 1b (16k @ 512x512, 均匀 1.0/1.0)
    c08b = _load('options/SAR/v5/APStat_v5_Step2_V5Single_512x512_s42.yml')
    c08b['name'] = 'sar_q2_08b_v5_single_512x512_s42'
    _patch_datasets(c08b)
    c08b['path']['pretrain_network_g'] = 'experiments/sar_q2_08a_v5_single_256x512_s42/models/net_g_best_psnr.pth'
    c08b['dist_params'] = {'backend': 'nccl', 'port': 29598}
    _patch_option1_losses(c08b)
    _dump(c08b, 'Q2_08b_V5_Single_512x512_s42.yml', 'Q=2 #8b: V5_Single_q2 512x512 微调 (16k, 均匀像素权 1.0/1.0)')

    # 09. V5_Blind_q2 (30k 微步 = 15k 优化步, 方案 I)
    c09 = _load('options/SAR/v5/APStat_v5_Step3_V5Blind_s42.yml')
    c09['name'] = 'sar_q2_09_v5_blind_s42'
    _patch_datasets(c09)
    c09['path']['pretrain_backbone_g'] = V5_SINGLE_CKPT
    c09['dist_params'] = {'backend': 'nccl', 'port': 29599}
    _patch_option1_losses(c09, symmetric_overlap=True)
    _dump(c09, 'Q2_09_V5_Blind_s42.yml', 'Q=2 #9: V5_Blind_q2 (零跨帧盲对照, 方案 I 均匀像素权 + 对称重叠)')

    # 10. APStat_v5_Best_q2 (S1_SceneStat, 30k 微步, 方案 I)
    c10 = _load('options/SAR/v5/APStat_v5_Step4_S1SceneStat_s42.yml')
    c10['name'] = 'sar_q2_10_apstat_v5_best_s42'
    _patch_datasets(c10)
    c10['path']['pretrain_backbone_g'] = V5_SINGLE_CKPT
    c10['dist_params'] = {'backend': 'nccl', 'port': 29600}
    _patch_option1_losses(c10, symmetric_overlap=True)
    _dump(c10, 'Q2_10_APStat_v5_Best_s42.yml', 'Q=2 #10: APStat_v5_Best_q2 (S1_SceneStat, 方案 I 均匀像素权 + 对称重叠)')

    # 11. APStat_v5_Causal_L1_q2 (30k 微步, 方案 I, 无重叠损失)
    c11 = _load('options/SAR/v5/APStat_v5_Step8_CausalL1_s42.yml')
    c11['name'] = 'sar_q2_11_apstat_v5_causal_l1_s42'
    _patch_datasets(c11)
    c11['path']['pretrain_backbone_g'] = V5_SINGLE_CKPT
    c11['dist_params'] = {'backend': 'nccl', 'port': 29601}
    _patch_option1_losses(c11, symmetric_overlap=False)
    _dump(c11, 'Q2_11_APStat_v5_Causal_L1_s42.yml', 'Q=2 #11: APStat_v5_Causal_L1_q2 (方案 I 均匀像素权, 无重叠损失)')

    print(f'Generated {len(list(OUT_DIR.glob("*.yml")))} YAML files in {OUT_DIR}')


if __name__ == '__main__':
    main()
