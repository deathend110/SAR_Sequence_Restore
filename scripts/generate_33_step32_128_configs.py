"""一键生成 33_step32_128 多数据集（3 组 6 数据集 × 5 核心代表模型）训练配置。

覆盖三组等效均率对照：
- Group A (avg Q=2.0): q2 (fixed_q)          <-> qh2p5_ql1p5 (hlh)
- Group B (avg Q=2.5): q2p5 (fixed_q)        <-> qh3_ql2 (hlh)
- Group C (avg Q=3.0): q3 (fixed_q)          <-> qh4_ql2 (hlh)

每组数据生成 5 个核心代表模型（不含 V5_Blind，V2best 锁定纯 HLR_v2）：
  01_A_init_s42.yml          (UCAN 单帧底座, 128x128)
  02_V5_Single_s42.yml       (APStatFormer 单帧底座, 原生 128x128 单阶段)
  03_V2_HLR_v2_s42.yml       (UCANSequence HLR_v2, 热启自 01_A_init)
  04_V31_E2_WDSR_s42.yml     (UCANSequence V31_E2_WDSR, 热启自 01_A_init)
  05_V5_APStat_Best_s42.yml  (APStatFormer S1_SceneStat, 热启自 02_V5_Single)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

ARCHIVE_ROOT = Path('/data/home/dg007034/dataset_range_2dsft_seg512_step32_stride480_128x128')
DEFAULT_UNPACKED_ROOT = ARCHIVE_ROOT / 'unpacked'
OUT_ROOT = Path('options/SAR/33_step32_128')
SPLIT_TRAIN = 'docs/33_step32_128/splits/train.txt'
SPLIT_VAL = 'docs/33_step32_128/splits/val.txt'

# 33×128×128 原生通用几何规格（所有模型严格 1:1 整数对齐）
GEOM_33_128 = {
    'num_frames': 33,
    'frame_height': 128,
    'frame_width': 128,
    'frame_step': 8,
    'grid_w': 16,
    'logic_length': 384.0,
    'valid_margin': 86.0,
    'aperture_length': 150.0,
    'h_intervals': [[0, 128], [256, 384]],
}

# 6 数据集注册表（支持从实际上传目录自动匹配带前缀的 .tar.gz 名称）
DATASET_REGISTRY: dict[str, dict] = {
    'q2': {
        'group': 'A_avg2p0',
        'mode': 'fixed_q',
        'prefix': 'range_2d_sft_q2_',
        'default_key': 'range_2d_sft_q2_s0_fr1p3_fa0p4_phi0_lp0p99_hp99p9_roi600',
        'port_base': 29700,
    },
    'qh2p5_ql1p5': {
        'group': 'A_avg2p0',
        'mode': 'hlh',
        'prefix': 'range_2d_sft_qh2p5_ql1p5_',
        'default_key': 'range_2d_sft_qh2p5_ql1p5_s1_fr0p9_fa0p5_phi0_lp0p99_hp99p9_roi600_eb64',
        'port_base': 29710,
    },
    'q2p5': {
        'group': 'B_avg2p5',
        'mode': 'fixed_q',
        'prefix': 'range_2d_sft_q2p5_',
        'default_key': 'range_2d_sft_q2p5_sm1_fr1p6_fa0p35_phi0_lp0p99_hp99p9_roi600',
        'port_base': 29720,
    },
    'qh3_ql2': {
        'group': 'B_avg2p5',
        'mode': 'hlh',
        'prefix': 'range_2d_sft_qh3_ql2_',
        'default_key': 'range_2d_sft_qh3_ql2_sm1_fr1p3_fa0p2_phi0_lp0p99_hp99p9_roi600_eb64',
        'port_base': 29730,
    },
    'q3': {
        'group': 'C_avg3p0',
        'mode': 'fixed_q',
        'prefix': 'range_2d_sft_q3_',
        'default_key': 'range_2d_sft_q3_sm2_fr1p4_fa0p2_phi0_lp0p99_hp99p9_roi600',
        'port_base': 29740,
    },
    'qh4_ql2': {
        'group': 'C_avg3p0',
        'mode': 'hlh',
        'prefix': 'range_2d_sft_qh4_ql2_',
        'default_key': 'range_2d_sft_qh4_ql2_sm1_fr1p3_fa0p5_phi0_lp0p99_hp99p9_roi600_eb64',
        'port_base': 29750,
    },
}


def resolve_dataset_key(tag: str, archive_root: Path) -> tuple[str, str | None]:
    """优先从已上传目录中匹配真实压缩包名，尚未上传时回退至 default_key。"""
    spec = DATASET_REGISTRY[tag]
    if archive_root.is_dir():
        matches = sorted(archive_root.glob(f"{spec['prefix']}*.tar.gz"))
        if matches:
            archive_name = matches[0].name
            return archive_name[:-len('.tar.gz')], archive_name
    return spec['default_key'], None


def _ucan_backbone() -> dict:
    return {
        'type': 'UCAN',
        'upscale': 1,
        'in_chans': 1,
        'img_size': 128,
        'embed_dim': 48,
        'window_size': 16,
        'img_range': 1.0,
        'mlp_ratio': 1.0,
        'conv_depth': 5,
        'share': ['N', 'F', 'N', 'F'],
        'mhsa_num_heads': 2,
        'dfl_num_heads': 1,
        'use_checkpoint': False,
        'upsampler': None,
        'resi_connection': '1conv',
        'lksa_gate_gamma': 4.0,
    }


def _apstat_base_network(*, use_scene_stat: bool) -> dict:
    cfg = {
        'type': 'APStatFormer',
        'in_chans': 1,
        'channels': [32, 64, 96, 160],
        'num_blocks': [2, 3, 3, 4],
        'heads': [2, 4, 4, 8],
        'ffn_expansion': 2.0,
        'd_scene': 128,
        'deep_block_type': 'ortho_axial_rope',
        'use_ap_adaln': True,
        'adaln_hidden': 16,
        'use_scene_stat': use_scene_stat,
        'use_slot_dict': False,
        'causal_mode': 'full',
        'blind_mode': False,
        # 5090 32GB 显存充裕，关闭梯度检查点优先换取最高吞吐
        'ckpt_levels': [],
        **GEOM_33_128,
    }
    if use_scene_stat:
        cfg['scene_stat_opt'] = {
            'strip_dim': 48,
            'num_heads': 4,
            'num_layers': 2,
            'psd_bins': 16,
            'h_stat_hidden': 32,
            'h_quality_threshold': 0.75,
        }
    return cfg


def _val_metrics() -> dict:
    return {
        'psnr': {'type': 'calculate_psnr', 'crop_border': 0, 'test_y_channel': False},
        'ssim': {'type': 'calculate_ssim', 'crop_border': 0, 'test_y_channel': False},
    }


def _dump_yml(cfg: dict, out_path: Path, header: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = f'# {header}\n' + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
    out_path.write_text(text, encoding='utf-8')


def build_configs_for_dataset(
    tag: str,
    *,
    dataset_key: str,
    unpacked_root: Path,
    probe_overrides: dict[str, dict] | None = None,
) -> list[Path]:
    spec = DATASET_REGISTRY[tag]
    mode = spec['mode']
    is_fixed = mode == 'fixed_q'
    port_base = spec['port_base']

    lq_dir = str(unpacked_root / dataset_key / 'LQ')
    gt_dir = str(unpacked_root / 'GT')
    exp_prefix = f'33_step32_128_{tag}'
    a_init_ckpt = f'experiments/{exp_prefix}_01_a_init_s42/models/net_g_best_psnr.pth'
    v5_single_ckpt = f'experiments/{exp_prefix}_02_v5_single_s42/models/net_g_best_psnr.pth'

    out_dir = OUT_ROOT / tag
    overrides = probe_overrides or {}

    def _apply_probe(fname: str, cfg: dict) -> dict:
        if fname in overrides:
            rec = overrides[fname]
            cfg['datasets']['train']['batch_size_per_gpu'] = int(rec['recommended_bs'])
            cfg['train']['optim_g']['lr'] = float(rec['recommended_lr'])
            if rec.get('recommended_backbone_lr') is not None and 'backbone_lr' in cfg['train']:
                cfg['train']['backbone_lr'] = float(rec['recommended_backbone_lr'])
        return cfg

    written: list[Path] = []

    # ------------------------------------------------------------------
    # 01. A_init (UCAN 单帧底座, 128×128 全分辨率, 拉长至 120k iter)
    # ------------------------------------------------------------------
    f01 = '01_A_init_s42.yml'
    c01 = {
        'name': f'{exp_prefix}_01_a_init_s42',
        'model_type': 'UCANModel',
        'scale': 1,
        'num_gpu': 1,
        'manual_seed': 42,
        'final_test_opt': None,
        'datasets': {
            'train': {
                'name': 'sar_single_train',
                'type': 'SARSingleDataset',
                'dataroot_lq': lq_dir,
                'dataroot_gt': gt_dir,
                'split_file': SPLIT_TRAIN,
                'gt_size': 128,
                'use_shuffle': True,
                'num_worker_per_gpu': 6,
                'batch_size_per_gpu': 48,
                'dataset_enlarge_ratio': 1,
                'prefetch_mode': None,
                **GEOM_33_128,
            },
            'val': {
                'name': 'sar_single_val',
                'type': 'SARSingleDataset',
                'dataroot_lq': lq_dir,
                'dataroot_gt': gt_dir,
                'split_file': SPLIT_VAL,
                **GEOM_33_128,
            },
        },
        'network_g': _ucan_backbone(),
        'path': {
            'pretrain_network_g': None,
            'strict_load_g': True,
            'param_key_g': 'params',
            'resume_state': None,
        },
        'train': {
            'total_iter': 120000,
            'warmup_iter': 1000,
            'ema_decay': 0.999,
            'optim_g': {'type': 'Adam', 'lr': 6.0e-4, 'weight_decay': 0, 'betas': [0.9, 0.99]},
            'scheduler': {
                'type': 'CosineAnnealingRestartLR',
                'periods': [120000],
                'restart_weights': [1],
                'eta_min': 1.0e-6,
            },
            'pixel_opt': {'type': 'CharbonnierLoss', 'loss_weight': 1.0, 'reduction': 'mean', 'eps': 1.0e-9},
        },
        'val': {
            'val_freq': 120000,
            'val_iters': [20000, 40000, 60000, 80000, 100000, 120000],
            'save_img': False,
            'pbar': False,
            'metrics': _val_metrics(),
        },
        'logger': {
            'print_freq': 500,
            'save_checkpoint_freq': 120000,
            'save_checkpoint_iters': [20000, 40000, 60000, 80000, 100000, 120000],
            'use_tb_logger': True,
            'wandb': {'project': None, 'resume_id': None},
        },
        'dist_params': {'backend': 'nccl', 'port': port_base + 1},
    }
    _dump_yml(_apply_probe(f01, c01), out_dir / f01, f'33_step32_128 [{tag}|{mode}] #1: A_init (UCAN 单帧底座)')
    written.append(out_dir / f01)

    # ------------------------------------------------------------------
    # 02. V5_Single (APStatFormer 单帧底座, 原生 128×128 单阶段, 100k iter)
    # ------------------------------------------------------------------
    f02 = '02_V5_Single_s42.yml'
    c02 = {
        'name': f'{exp_prefix}_02_v5_single_s42',
        'model_type': 'APStatSingleModel',
        'scale': 1,
        'num_gpu': 1,
        'manual_seed': 42,
        'datasets': {
            'train': {
                'name': 'sar_single_train',
                'type': 'SARSingleDataset',
                'dataroot_lq': lq_dir,
                'dataroot_gt': gt_dir,
                'split_file': SPLIT_TRAIN,
                'crop_height': 128,
                'crop_width': 128,
                'enable_sar_flip_aug': True,
                'enable_range_flip': False,
                'return_aperture_prior': False,
                'use_shuffle': True,
                'num_worker_per_gpu': 6,
                'batch_size_per_gpu': 32,
                'dataset_enlarge_ratio': 1,
                'prefetch_mode': None,
                **GEOM_33_128,
            },
            'val': {
                'name': 'sar_single_val',
                'type': 'SARSingleDataset',
                'dataroot_lq': lq_dir,
                'dataroot_gt': gt_dir,
                'split_file': SPLIT_VAL,
                **GEOM_33_128,
            },
        },
        'network_g': _apstat_base_network(use_scene_stat=False),
        'path': {
            'pretrain_network_g': None,
            'strict_load_g': True,
            'param_key_g': 'params_ema',
            'resume_state': None,
        },
        'train': {
            'total_iter': 100000,
            'warmup_iter': 1000,
            'ema_decay': 0.999,
            'ema_warmup': True,
            'amp_dtype': 'bf16',
            'grad_accum_steps': 1,
            'grad_clip_norm': 1.0,
            'mse_loss_weight': 1.0,
            'l_region_weight': 1.0 if is_fixed else 1.25,
            'f4_frame_weight': 1.0 if is_fixed else 1.10,
            'optim_g': {'type': 'AdamW', 'lr': 4.5e-4, 'weight_decay': 5.0e-4, 'betas': [0.9, 0.99]},
            'scheduler': {
                'type': 'CosineAnnealingRestartLR',
                'periods': [100000],
                'restart_weights': [1],
                'eta_min': 1.0e-6,
            },
            'pixel_opt': {'type': 'CharbonnierLoss', 'loss_weight': 1.0, 'reduction': 'mean', 'eps': 1.0e-9},
            'extra_losses': [
                {
                    'type': 'SWTLoss',
                    'log_key': 'l_swt',
                    'loss_weight': 0.018,
                    'wavelet': 'haar',
                    'levels': 2,
                    'loss_weight_ll': 0.0,
                    'loss_weight_lh': 1.0,
                    'loss_weight_hl': 1.0,
                    'loss_weight_hh': 1.0,
                    'use_spatial_weight': True,
                }
            ],
            **GEOM_33_128,
        },
        'val': {
            'val_freq': 100000,
            'val_iters': [20000, 40000, 60000, 80000, 100000],
            'save_img': False,
            'pbar': False,
            'use_bf16_val': False,
            'metrics': _val_metrics(),
        },
        'logger': {
            'print_freq': 500,
            'save_checkpoint_freq': 100000,
            'save_checkpoint_iters': [20000, 40000, 60000, 80000, 100000],
            'use_tb_logger': True,
            'wandb': {'project': None, 'resume_id': None},
        },
        'dist_params': {'backend': 'nccl', 'port': port_base + 2},
    }
    _dump_yml(_apply_probe(f02, c02), out_dir / f02, f'33_step32_128 [{tag}|{mode}] #2: V5_Single (APStatFormer 单帧底座)')
    written.append(out_dir / f02)

    # ------------------------------------------------------------------
    # 03. V2best: HLR_v2 (热启自 A_init, 拉长至 20k iter)
    # ------------------------------------------------------------------
    f03 = '03_V2_HLR_v2_s42.yml'
    c03 = {
        'name': f'{exp_prefix}_03_v2_hlr_v2_s42',
        'model_type': 'UCANSequenceModel',
        'scale': 1,
        'num_gpu': 1,
        'manual_seed': 42,
        'datasets': {
            'train': {
                'name': 'sar_seq_train',
                'type': 'SARSequenceDataset',
                'dataroot_lq': lq_dir,
                'dataroot_gt': gt_dir,
                'split_file': SPLIT_TRAIN,
                'crop_height': 128,
                'deterministic_crop_seed': 42,
                'enable_sar_flip_aug': True,
                'grid_h': 4,
                'use_shuffle': True,
                'num_worker_per_gpu': 6,
                'batch_size_per_gpu': 12,
                'dataset_enlarge_ratio': 1,
                'prefetch_mode': None,
                **GEOM_33_128,
            },
            'val': {
                'name': 'sar_seq_val',
                'type': 'SARSequenceDataset',
                'dataroot_lq': lq_dir,
                'dataroot_gt': gt_dir,
                'split_file': SPLIT_VAL,
                'crop_height': None,
                'grid_h': 4,
                **GEOM_33_128,
            },
        },
        'network_g': {
            'type': 'UCANSequence',
            'backbone_opt': _ucan_backbone(),
            'token_opt': None,
            'hlr_opt': {
                'enabled': True,
                'stage1_enabled': True,
                'stage2_enabled': True,
                'num_frames': GEOM_33_128['num_frames'],
                'grid_w': GEOM_33_128['grid_w'],
                'frame_width': GEOM_33_128['frame_width'],
                'frame_step': GEOM_33_128['frame_step'],
                'h_intervals': GEOM_33_128['h_intervals'],
                'stage1_opt': {
                    'token_dim': 128,
                    'num_heads': 4,
                    'num_layers': 3,
                    'ffn_ratio': 2.0,
                    'num_freq_bands': 8,
                    'kaiming_conv_init': True,
                },
                'stage2_opt': {
                    'embed_dim': 128,
                    'num_heads': 4,
                    'num_protos': 128,
                    'max_patch_cols': 64,
                    'ffn_ratio': 2.0,
                    'alpha_h_init_logit': -2.0,
                    'use_upsample_norm': True,
                    'exit_bias': False,
                    'kaiming_conv_init': True,
                    'gate_after_exit': True,
                },
            },
            'checkpoint_rg_pair': False,
            'train_frame_chunk_size': 11,
            'eval_frame_batch_size': 33,
        },
        'path': {
            'pretrain_backbone_g': a_init_ckpt,
            'strict_load_g': True,
            'param_key_g': 'params_ema',
            'resume_state': None,
        },
        'train': {
            'total_iter': 20000,
            'warmup_iter': 400,
            'ema_decay': 0.999,
            'ema_warmup': True,
            'amp_dtype': 'bf16',
            'freeze_backbone_iters': 3000,
            'backbone_lr': 2.0e-5,
            'grad_clip_norm': 1.0,
            'mse_loss_weight': 2.0,
            'l_region_weight': 1.0 if is_fixed else 1.6,
            'f4_frame_weight': 1.0 if is_fixed else 1.3,
            'overlap_consistency_weight': 0.1,
            'grad_loss_weight': 0.02,
            'ssim_loss_weight': 0.01,
            'optim_g': {'type': 'Adam', 'lr': 2.5e-4, 'weight_decay': 0, 'betas': [0.9, 0.99]},
            'scheduler': {
                'type': 'CosineAnnealingRestartLR',
                'periods': [20000],
                'restart_weights': [1],
                'eta_min': 1.0e-6,
            },
            'pixel_opt': {'type': 'CharbonnierLoss', 'loss_weight': 1.0, 'reduction': 'mean', 'eps': 1.0e-9},
            **GEOM_33_128,
        },
        'val': {
            'val_freq': 20000,
            'val_iters': [4000, 8000, 12000, 16000, 20000],
            'save_img': False,
            'pbar': False,
            'metrics': _val_metrics(),
        },
        'logger': {
            'print_freq': 200,
            'save_checkpoint_freq': 20000,
            'save_checkpoint_iters': [4000, 8000, 12000, 16000, 20000],
            'use_tb_logger': True,
            'wandb': {'project': None, 'resume_id': None},
        },
        'dist_params': {'backend': 'nccl', 'port': port_base + 3},
    }
    _dump_yml(_apply_probe(f03, c03), out_dir / f03, f'33_step32_128 [{tag}|{mode}] #3: V2best (HLR_v2)')
    written.append(out_dir / f03)

    # ------------------------------------------------------------------
    # 04. V3.1best: V31_E2_WDSR (热启自 A_init, 冻结主干, 拉长至 20k iter)
    # ------------------------------------------------------------------
    f04 = '04_V31_E2_WDSR_s42.yml'
    c04 = {
        'name': f'{exp_prefix}_04_v31_e2_wdsr_s42',
        'model_type': 'UCANSequenceModel',
        'scale': 1,
        'num_gpu': 1,
        'manual_seed': 42,
        'datasets': {
            'train': {
                'name': 'sar_seq_train',
                'type': 'SARSequenceDataset',
                'dataroot_lq': lq_dir,
                'dataroot_gt': gt_dir,
                'split_file': SPLIT_TRAIN,
                'crop_height': 128,
                'deterministic_crop_seed': 42,
                'enable_sar_flip_aug': True,
                'grid_h': 4,
                'use_shuffle': True,
                'num_worker_per_gpu': 6,
                'batch_size_per_gpu': 12,
                'dataset_enlarge_ratio': 1,
                'prefetch_mode': None,
                **GEOM_33_128,
            },
            'val': {
                'name': 'sar_seq_val',
                'type': 'SARSequenceDataset',
                'dataroot_lq': lq_dir,
                'dataroot_gt': gt_dir,
                'split_file': SPLIT_VAL,
                'crop_height': None,
                'grid_h': 4,
                **GEOM_33_128,
            },
        },
        'network_g': {
            'type': 'UCANSequence',
            'backbone_opt': _ucan_backbone(),
            'token_opt': None,
            'hlr_opt': None,
            'v3_opt': {
                'enabled': True,
                'freeze_encoder_forever': True,
                'causal_mode': 'full',
                **GEOM_33_128,
                'dec_adapt_opt': {'enabled': False, 'tune_tail_conv': False},
                'stage1_opt': {
                    'enabled': True,
                    'strip_dim': 96,
                    'num_heads': 4,
                    'num_layers': 2,
                    'num_intensity_bins': 6,
                    'freq_bins_y': 8,
                    'freq_bins_x': 8,
                    'enable_overlap_gate': True,
                    'spectral_aperture_gate': True,
                    'mask_single_view_overlap': True,
                },
                'stage2_opt': {
                    'enabled': True,
                    'subband_dim': 96,
                    'num_heads': 4,
                    'coarse_block_size': 4,
                    'fine_pool_size': 2,
                    'top_k_blocks': 6,
                    'h_quality_threshold': 0.75,
                    'query_quality_max': 0.92,
                    'attn_temperature': 0.5,
                    'use_diff_attn': True,
                    'use_proto_bank': False,
                    'num_protos': 64,
                    'differentiable_routing': True,
                    'dedup_ground_hbank': True,
                    'decoupled_proto_gate': True,
                    'peak_preserving_fine': True,
                },
            },
            'checkpoint_rg_pair': False,
            'train_frame_chunk_size': 11,
            'eval_frame_batch_size': 33,
        },
        'path': {
            'pretrain_backbone_g': a_init_ckpt,
            'strict_load_g': True,
            'param_key_g': 'params_ema',
            'resume_state': None,
        },
        'train': {
            'total_iter': 20000,
            'warmup_iter': 400,
            'ema_decay': 0.999,
            'ema_warmup': True,
            'amp_dtype': 'bf16',
            'freeze_backbone_iters': 0,
            'grad_clip_norm': 1.0,
            'mse_loss_weight': 2.0,
            'l_region_weight': 1.0 if is_fixed else 1.5,
            'f4_frame_weight': 1.0 if is_fixed else 1.25,
            'spatial_weight_mode': 'aperture',
            'overlap_consistency_weight': 0.0,
            'grad_loss_weight': 0.0,
            'ssim_loss_weight': 0.0,
            'optim_g': {'type': 'Adam', 'lr': 3.5e-4, 'weight_decay': 0, 'betas': [0.9, 0.99]},
            'scheduler': {
                'type': 'CosineAnnealingRestartLR',
                'periods': [20000],
                'restart_weights': [1],
                'eta_min': 1.0e-6,
            },
            'pixel_opt': {'type': 'CharbonnierLoss', 'loss_weight': 1.0, 'reduction': 'mean', 'eps': 1.0e-9},
            'extra_losses': [
                {
                    'type': 'DirectionalOverlapLoss',
                    'log_key': 'l_dir_overlap',
                    'loss_weight': 0.05,
                    'symmetric': is_fixed,
                    **GEOM_33_128,
                }
            ],
            **GEOM_33_128,
        },
        'val': {
            'val_freq': 20000,
            'val_iters': [4000, 8000, 12000, 16000, 20000],
            'save_img': False,
            'pbar': False,
            'metrics': _val_metrics(),
        },
        'logger': {
            'print_freq': 200,
            'save_checkpoint_freq': 20000,
            'save_checkpoint_iters': [4000, 8000, 12000, 16000, 20000],
            'use_tb_logger': True,
            'wandb': {'project': None, 'resume_id': None},
        },
        'dist_params': {'backend': 'nccl', 'port': port_base + 4},
    }
    _dump_yml(_apply_probe(f04, c04), out_dir / f04, f'33_step32_128 [{tag}|{mode}] #4: V3.1best (V31_E2_WDSR)')
    written.append(out_dir / f04)

    # ------------------------------------------------------------------
    # 05. V5best: APStat_v5_Best (S1_SceneStat, 热启自 V5_Single, 30k 纯优化步)
    # ------------------------------------------------------------------
    f05 = '05_V5_APStat_Best_s42.yml'
    c05 = {
        'name': f'{exp_prefix}_05_v5_apstat_best_s42',
        'model_type': 'APStatSequenceModel',
        'scale': 1,
        'num_gpu': 1,
        'manual_seed': 42,
        'datasets': {
            'train': {
                'name': 'sar_seq_train',
                'type': 'SARSequenceDataset',
                'dataroot_lq': lq_dir,
                'dataroot_gt': gt_dir,
                'split_file': SPLIT_TRAIN,
                'crop_height': 128,
                'deterministic_crop_seed': 42,
                'enable_sar_flip_aug': True,
                'enable_range_flip': False,
                'return_aperture_prior': False,
                'grid_h': 4,
                'use_shuffle': True,
                'num_worker_per_gpu': 6,
                'batch_size_per_gpu': 6,
                'dataset_enlarge_ratio': 1,
                'prefetch_mode': None,
                **GEOM_33_128,
            },
            'val': {
                'name': 'sar_seq_val',
                'type': 'SARSequenceDataset',
                'dataroot_lq': lq_dir,
                'dataroot_gt': gt_dir,
                'split_file': SPLIT_VAL,
                'crop_height': None,
                'grid_h': 4,
                **GEOM_33_128,
            },
        },
        'network_g': _apstat_base_network(use_scene_stat=True),
        'path': {
            'pretrain_backbone_g': v5_single_ckpt,
            'strict_load_g': True,
            'param_key_g': 'params_ema',
            'resume_state': None,
        },
        'train': {
            'total_iter': 30000,
            'warmup_iter': 500,
            'backbone_warmup_iters': 2000,
            'freeze_backbone_iters': 0,
            'ema_decay': 0.999,
            'ema_warmup': True,
            'amp_dtype': 'bf16',
            'grad_accum_steps': 1,
            'grad_clip_norm': 1.0,
            'backbone_lr': 8.0e-5,
            'mse_loss_weight': 2.0,
            'l_region_weight': 1.0 if is_fixed else 1.5,
            'f4_frame_weight': 1.0 if is_fixed else 1.25,
            'rand_drop_isolate_prob': 0.15,
            'rand_drop_edge_prob': 0.10,
            'optim_g': {'type': 'AdamW', 'lr': 3.5e-4, 'weight_decay': 1.0e-4, 'betas': [0.9, 0.99]},
            'scheduler': {
                'type': 'CosineAnnealingRestartLR',
                'periods': [30000],
                'restart_weights': [1],
                'eta_min': 1.0e-6,
            },
            'pixel_opt': {'type': 'CharbonnierLoss', 'loss_weight': 1.0, 'reduction': 'mean', 'eps': 1.0e-9},
            'extra_losses': [
                {
                    'type': 'SWTLoss',
                    'log_key': 'l_swt',
                    'loss_weight': 0.018,
                    'wavelet': 'haar',
                    'levels': 2,
                    'loss_weight_ll': 0.0,
                    'loss_weight_lh': 1.0,
                    'loss_weight_hl': 1.0,
                    'loss_weight_hh': 1.0,
                    'use_spatial_weight': True,
                },
                {
                    'type': 'DirectionalOverlapLoss',
                    'log_key': 'l_dir_overlap',
                    'loss_weight': 0.4,
                    'symmetric': is_fixed,
                    **GEOM_33_128,
                },
            ],
            **GEOM_33_128,
        },
        'val': {
            'val_freq': 30000,
            'val_iters': [6000, 12000, 18000, 24000, 30000],
            'save_img': False,
            'pbar': False,
            'use_bf16_val': False,
            'metrics': _val_metrics(),
        },
        'logger': {
            'print_freq': 200,
            'save_checkpoint_freq': 30000,
            'save_checkpoint_iters': [6000, 12000, 18000, 24000, 30000],
            'use_tb_logger': True,
            'wandb': {'project': None, 'resume_id': None},
        },
        'dist_params': {'backend': 'nccl', 'port': port_base + 5},
    }
    _dump_yml(_apply_probe(f05, c05), out_dir / f05, f'33_step32_128 [{tag}|{mode}] #5: V5best (APStat_v5 S1_SceneStat)')
    written.append(out_dir / f05)

    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--datasets',
        nargs='+',
        default=['all'],
        help='要生成配置的数据集标签（all 或 q2 q2p5 q3 qh2p5_ql1p5 qh3_ql2 qh4_ql2 子集）',
    )
    parser.add_argument('--archive-root', default=str(ARCHIVE_ROOT))
    parser.add_argument('--unpacked-root', default=str(DEFAULT_UNPACKED_ROOT))
    parser.add_argument('--vram-probe-json', default=None, help='可选：加载 5090 显存探针 JSON 覆盖 bs 与 lr')
    args = parser.parse_args()

    tags = list(DATASET_REGISTRY.keys()) if 'all' in args.datasets else args.datasets
    for t in tags:
        if t not in DATASET_REGISTRY:
            raise ValueError(f'Unknown dataset tag: {t}. Available: {list(DATASET_REGISTRY.keys())}')

    probe_overrides = None
    if args.vram_probe_json:
        report = json.loads(Path(args.vram_probe_json).read_text(encoding='utf-8'))
        probe_overrides = {item['config']: item for item in report['models']}

    archive_root = Path(args.archive_root)
    unpacked_root = Path(args.unpacked_root)
    manifest_summary = {}

    for tag in tags:
        dataset_key, archive_name = resolve_dataset_key(tag, archive_root)
        written = build_configs_for_dataset(
            tag,
            dataset_key=dataset_key,
            unpacked_root=unpacked_root,
            probe_overrides=probe_overrides,
        )
        manifest_summary[tag] = {
            'group': DATASET_REGISTRY[tag]['group'],
            'mode': DATASET_REGISTRY[tag]['mode'],
            'dataset_key': dataset_key,
            'archive_found': archive_name,
            'configs': [str(p) for p in written],
        }
        status = f'archive={archive_name}' if archive_name else 'archive=PENDING'
        print(f'[{tag:11s}] ({DATASET_REGISTRY[tag]["mode"]:7s}) -> {len(written)} YAMLs | {status}')

    reg_path = Path('docs/33_step32_128/dataset_registry.json')
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    reg_path.write_text(json.dumps(manifest_summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote dataset registry summary to {reg_path}')


if __name__ == '__main__':
    main()
