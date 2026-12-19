"""统一生成 options/SAR/33_step32_128_v2/ 下 Phase 1/2/3 全部 YAML 配置。

硬性防错约束：
1. 全部数据集指向 /dev/shm/sar33_npy_cache/*.npy（zero-decode mmap）；
2. 训练与选优严格隔离：train_sub.txt 训练，val_id.txt 主选优，val_ood.txt 副监控，city1_histeq test 绝对封存；
3. HLH 混合采样严格 symmetric=false、l_region_weight=1.5/1.6、f4_frame_weight=1.25；
   均匀固定 Q 严格 symmetric=true、l_region_weight=1.0、f4_frame_weight=1.0；
4. 所有 V31 模型严格热启自同源数据集的 sar33v2_<tag>_01_a_init_s42/models/net_g_best_psnr.pth。
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import yaml

SHM_ROOT = '/dev/shm/sar33_npy_cache'
SPLIT_TRAIN = 'docs/33_step32_128_v2/splits/train_sub.txt'
SPLIT_VAL_ID = 'docs/33_step32_128_v2/splits/val_id.txt'
SPLIT_VAL_OOD = 'docs/33_step32_128_v2/splits/val_ood.txt'
OUT_ROOT = Path('options/SAR/33_step32_128_v2')
REGISTRY_PATH = Path('docs/33_step32_128/dataset_registry.json')

GEOM = {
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

DEFAULT_BS = {
    '01_A_init': 7,
    '02_V5_Single': 56,
    'V31_DecOnly': 8,
    'V31_FullUnfreeze': 7,
}

VAL_METRICS = {
    'psnr': {'type': 'calculate_psnr', 'crop_border': 0, 'test_y_channel': False},
    'ssim': {'type': 'calculate_ssim', 'crop_border': 0, 'test_y_channel': False},
}


def _load_bs(vram_json: Path | None) -> dict[str, int]:
    bs = dict(DEFAULT_BS)
    if vram_json and vram_json.is_file():
        data = json.loads(vram_json.read_text(encoding='utf-8'))
        tiers = data.get('tiers', {})
        for k in bs:
            if k in tiers:
                bs[k] = int(tiers[k]['recommended_bs'])
    return bs


def _dual_val_datasets(ds_type: str, tag: str, extra: dict | None = None) -> dict:
    lq = f'{SHM_ROOT}/{tag}.npy'
    gt = f'{SHM_ROOT}/GT.npy'
    base_val = {
        'type': ds_type,
        'dataroot_lq': lq,
        'dataroot_gt': gt,
        **copy.deepcopy(GEOM),
    }
    if extra:
        base_val.update(extra)
    v_id = {**copy.deepcopy(base_val), 'name': f'sar_{tag}_val_id', 'split_file': SPLIT_VAL_ID}
    v_ood = {**copy.deepcopy(base_val), 'name': f'sar_{tag}_val_ood', 'split_file': SPLIT_VAL_OOD}
    return {'val_id': v_id, 'val_ood': v_ood}


def _dir_overlap_loss(symmetric: bool) -> dict:
    return {
        'type': 'DirectionalOverlapLoss',
        'log_key': 'l_dir_overlap',
        'loss_weight': 0.05,
        'symmetric': bool(symmetric),
        **copy.deepcopy(GEOM),
    }


def _ssim_loss(loss_weight: float = 0.08, cs_only: bool = False) -> dict:
    return {
        'type': 'SSIMLoss',
        'log_key': 'l_ssim',
        'loss_weight': float(loss_weight),
        'window_size': 11,
        'sigma': 1.5,
        'data_range': 1.0,
        'cs_only': bool(cs_only),
        'use_spatial_weight': True,
    }


def _swt_loss(loss_weight: float = 0.018) -> dict:
    return {
        'type': 'SWTLoss',
        'log_key': 'l_swt',
        'loss_weight': float(loss_weight),
        'wavelet': 'haar',
        'levels': 2,
        'loss_weight_ll': 0.0,
        'loss_weight_lh': 1.0,
        'loss_weight_hl': 1.0,
        'loss_weight_hh': 1.0,
        'use_spatial_weight': True,
    }


def _save_yaml(path: Path, header: str, cfg: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
    path.write_text(f'# {header}\n{body}', encoding='utf-8')


def make_a_init_cfg(tag: str, bs: int, port: int) -> dict:
    val_iters = [10000, 20000, 30000, 40000, 50000, 60000, 65000]
    return {
        'name': f'sar33v2_{tag}_01_a_init_s42',
        'model_type': 'UCANModel',
        'scale': 1,
        'num_gpu': 2,
        'manual_seed': 42,
        'final_test_opt': None,
        'datasets': {
            'train': {
                'name': 'sar_single_train_sub',
                'type': 'SARSingleDataset',
                'dataroot_lq': f'{SHM_ROOT}/{tag}.npy',
                'dataroot_gt': f'{SHM_ROOT}/GT.npy',
                'split_file': SPLIT_TRAIN,
                'gt_size': 128,
                'use_shuffle': True,
                'num_worker_per_gpu': 6,
                'batch_size_per_gpu': bs,
                'dataset_enlarge_ratio': 1,
                'prefetch_mode': None,
                'pin_memory': True,
                'persistent_workers': True,
                'prefetch_factor': 2,
                **copy.deepcopy(GEOM),
            },
            **_dual_val_datasets('SARSingleDataset', tag),
        },
        'network_g': {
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
        },
        'path': {'pretrain_network_g': None, 'strict_load_g': True, 'param_key_g': 'params_ema', 'resume_state': None},
        'train': {
            'total_iter': 65000,
            'warmup_iter': 1000,
            'ema_decay': 0.999,
            'ema_warmup': True,
            'amp_dtype': 'bf16',
            'grad_clip_norm': 1.0,
            'optim_g': {'type': 'Adam', 'lr': 3.2e-4, 'weight_decay': 0, 'betas': [0.9, 0.99]},
            'scheduler': {'type': 'CosineAnnealingRestartLR', 'periods': [65000], 'restart_weights': [1], 'eta_min': 1.0e-6},
            'pixel_opt': {'type': 'CharbonnierLoss', 'loss_weight': 1.0, 'reduction': 'mean', 'eps': 1.0e-9},
        },
        'val': {
            'val_freq': 65000,
            'val_iters': val_iters,
            'val_batch_size': 16,
            'val_num_workers': 4,
            'val_metric_workers': 8,
            'save_img': False,
            'pbar': False,
            'metrics': copy.deepcopy(VAL_METRICS),
        },
        'logger': {
            'print_freq': 500,
            'save_checkpoint_freq': 65000,
            'save_checkpoint_iters': val_iters,
            'use_tb_logger': True,
            'wandb': {'project': None, 'resume_id': None},
        },
        'dist_params': {'backend': 'nccl', 'port': port},
    }


def make_v5_single_cfg(tag: str, mode: str, bs: int, port: int) -> dict:
    is_hlh = mode == 'hlh'
    val_iters = [3000, 6000, 9000, 12000, 15000, 18000]
    return {
        'name': f'sar33v2_{tag}_02_v5_single_s42',
        'model_type': 'APStatSingleModel',
        'scale': 1,
        'num_gpu': 2,
        'manual_seed': 42,
        'datasets': {
            'train': {
                'name': 'sar_single_train_sub',
                'type': 'SARSingleDataset',
                'dataroot_lq': f'{SHM_ROOT}/{tag}.npy',
                'dataroot_gt': f'{SHM_ROOT}/GT.npy',
                'split_file': SPLIT_TRAIN,
                'crop_height': 128,
                'crop_width': 128,
                'enable_sar_flip_aug': True,
                'enable_range_flip': False,
                'return_aperture_prior': False,
                'use_shuffle': True,
                'num_worker_per_gpu': 6,
                'batch_size_per_gpu': bs,
                'dataset_enlarge_ratio': 1,
                'prefetch_mode': None,
                'pin_memory': True,
                'persistent_workers': True,
                'prefetch_factor': 2,
                **copy.deepcopy(GEOM),
            },
            **_dual_val_datasets('SARSingleDataset', tag),
        },
        'network_g': {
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
            'use_scene_stat': False,
            'use_slot_dict': False,
            'causal_mode': 'full',
            'blind_mode': False,
            'ckpt_levels': [],
            **copy.deepcopy(GEOM),
        },
        'path': {'pretrain_network_g': None, 'strict_load_g': True, 'param_key_g': 'params_ema', 'resume_state': None},
        'train': {
            'total_iter': 18000,
            'warmup_iter': 500,
            'ema_decay': 0.999,
            'ema_warmup': True,
            'amp_dtype': 'bf16',
            'grad_accum_steps': 1,
            'grad_clip_norm': 1.0,
            'mse_loss_weight': 1.0,
            'l_region_weight': 1.25 if is_hlh else 1.0,
            'f4_frame_weight': 1.1 if is_hlh else 1.0,
            'optim_g': {'type': 'AdamW', 'lr': 8.4e-4, 'weight_decay': 0.0005, 'betas': [0.9, 0.99]},
            'scheduler': {'type': 'CosineAnnealingRestartLR', 'periods': [18000], 'restart_weights': [1], 'eta_min': 1.0e-6},
            'pixel_opt': {'type': 'CharbonnierLoss', 'loss_weight': 1.0, 'reduction': 'mean', 'eps': 1.0e-9},
            'extra_losses': [_swt_loss(0.018)],
            **copy.deepcopy(GEOM),
        },
        'val': {
            'val_freq': 18000,
            'val_iters': val_iters,
            'val_batch_size': 32,
            'val_num_workers': 4,
            'val_metric_workers': 8,
            'save_img': False,
            'pbar': False,
            'use_bf16_val': True,
            'metrics': copy.deepcopy(VAL_METRICS),
        },
        'logger': {
            'print_freq': 250,
            'save_checkpoint_freq': 18000,
            'save_checkpoint_iters': val_iters,
            'use_tb_logger': True,
            'wandb': {'project': None, 'resume_id': None},
        },
        'dist_params': {'backend': 'nccl', 'port': port},
    }


def make_v31_cfg(
    *,
    exp_name: str,
    tag: str,
    mode: str,
    freeze_mode: str,
    bs: int,
    total_iter: int,
    seq_lr: float,
    bb_lr: float,
    freeze_bb_iters: int,
    bb_warmup_iters: int,
    l_region_w: float,
    f4_frame_w: float,
    use_ssim_swt: bool,
    ssim_weight: float = 0.08,
    ssim_cs_only: bool = False,
    swt_weight: float = 0.018,
    port: int = 29850,
) -> dict:
    is_hlh = mode == 'hlh'
    extra_losses = [_dir_overlap_loss(symmetric=(not is_hlh))]
    if use_ssim_swt:
        extra_losses.append(_ssim_loss(loss_weight=ssim_weight, cs_only=ssim_cs_only))
        extra_losses.append(_swt_loss(loss_weight=swt_weight))

    val_iters = sorted(set(list(range(400, total_iter + 1, 400)) + [total_iter]))
    return {
        'name': exp_name,
        'model_type': 'UCANSequenceModel',
        'scale': 1,
        'num_gpu': 2,
        'manual_seed': 42,
        'datasets': {
            'train': {
                'name': 'sar_seq_train_sub',
                'type': 'SARSequenceDataset',
                'dataroot_lq': f'{SHM_ROOT}/{tag}.npy',
                'dataroot_gt': f'{SHM_ROOT}/GT.npy',
                'split_file': SPLIT_TRAIN,
                'crop_height': 128,
                'deterministic_crop_seed': 42,
                'enable_sar_flip_aug': True,
                'grid_h': 4,
                'use_shuffle': True,
                'num_worker_per_gpu': 6,
                'batch_size_per_gpu': bs,
                'dataset_enlarge_ratio': 1,
                'prefetch_mode': None,
                'pin_memory': True,
                'persistent_workers': True,
                'prefetch_factor': 2,
                **copy.deepcopy(GEOM),
            },
            **_dual_val_datasets('SARSequenceDataset', tag, extra={'crop_height': None, 'grid_h': 4}),
        },
        'network_g': {
            'type': 'UCANSequence',
            'backbone_opt': {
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
            },
            'token_opt': None,
            'hlr_opt': None,
            'v3_opt': {
                'enabled': True,
                'backbone_freeze_mode': freeze_mode,
                'freeze_encoder_forever': freeze_mode in ('all', 'encoder_only'),
                'causal_mode': 'full',
                **copy.deepcopy(GEOM),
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
            'pretrain_backbone_g': f'experiments/sar33v2_{tag}_01_a_init_s42/models/net_g_best_psnr.pth',
            'strict_load_g': True,
            'param_key_g': 'params_ema',
            'resume_state': None,
        },
        'train': {
            'total_iter': total_iter,
            'warmup_iter': 150,
            'ema_decay': 0.999,
            'ema_warmup': True,
            'amp_dtype': 'bf16',
            'freeze_backbone_iters': freeze_bb_iters,
            'backbone_warmup_iters': bb_warmup_iters,
            'grad_clip_norm': 1.0,
            'backbone_lr': bb_lr,
            'mse_loss_weight': 2.0,
            'l_region_weight': l_region_w if is_hlh else 1.0,
            'f4_frame_weight': f4_frame_w if is_hlh else 1.0,
            'spatial_weight_mode': 'aperture',
            'overlap_consistency_weight': 0.0,
            'grad_loss_weight': 0.0,
            'ssim_loss_weight': 0.0,
            'optim_g': {'type': 'Adam', 'lr': seq_lr, 'weight_decay': 0, 'betas': [0.9, 0.99]},
            'scheduler': {'type': 'CosineAnnealingRestartLR', 'periods': [total_iter], 'restart_weights': [1], 'eta_min': 1.0e-6},
            'pixel_opt': {'type': 'CharbonnierLoss', 'loss_weight': 1.0, 'reduction': 'mean', 'eps': 1.0e-9},
            'extra_losses': extra_losses,
            **copy.deepcopy(GEOM),
        },
        'val': {
            'val_freq': total_iter,
            'val_iters': val_iters,
            'val_num_workers': 4,
            'val_metric_workers': 8,
            'save_img': False,
            'pbar': False,
            'use_bf16_val': True,
            'metrics': copy.deepcopy(VAL_METRICS),
        },
        'logger': {
            'print_freq': 50,
            'save_checkpoint_freq': total_iter,
            'save_checkpoint_iters': val_iters,
            'use_tb_logger': True,
            'wandb': {'project': None, 'resume_id': None},
        },
        'dist_params': {'backend': 'nccl', 'port': port},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vram-json', default='docs/33_step32_128_v2/vram_probe_4090.json')
    parser.add_argument('--best-freeze-mode', default='none', choices=['encoder_only', 'none'])
    parser.add_argument('--best-use-ssim-swt', type=int, default=1)
    parser.add_argument('--best-ssim-weight', type=float, default=0.08)
    parser.add_argument('--best-ssim-cs-only', type=int, default=0)
    parser.add_argument('--best-swt-weight', type=float, default=0.018)
    parser.add_argument('--best-bb-lr', type=float, default=2.0e-5)
    parser.add_argument('--best-freeze-bb-iters', type=int, default=300)
    parser.add_argument('--best-l-region-w', type=float, default=1.6)
    args = parser.parse_args()

    bs = _load_bs(Path(args.vram_json))
    registry = json.loads(REGISTRY_PATH.read_text(encoding='utf-8'))

    # 1. Phase 1 & 3 base models + V31_v2_Best across all 6 datasets
    port = 29800
    for tag, meta in registry.items():
        mode = meta['mode']
        ds_dir = OUT_ROOT / tag
        _save_yaml(
            ds_dir / '01_A_init_s42.yml',
            f'sar33v2 [{tag}|{mode}] 01_A_init (UCAN single, BF16+TF32, train_sub)',
            make_a_init_cfg(tag, bs=bs['01_A_init'], port=port),
        )
        port += 1
        _save_yaml(
            ds_dir / '02_V5_Single_s42.yml',
            f'sar33v2 [{tag}|{mode}] 02_V5_Single (APStatFormer single, BF16+TF32, train_sub)',
            make_v5_single_cfg(tag, mode=mode, bs=bs['02_V5_Single'], port=port),
        )
        port += 1
        best_bs = bs['V31_DecOnly'] if args.best_freeze_mode == 'encoder_only' else bs['V31_FullUnfreeze']
        best_iters = 2000 if args.best_freeze_mode == 'encoder_only' else 2200
        _save_yaml(
            ds_dir / '04_V31_v2_s42.yml',
            f'sar33v2 [{tag}|{mode}] 04_V31_v2_Best (freeze={args.best_freeze_mode}, ssim_swt={bool(args.best_use_ssim_swt)})',
            make_v31_cfg(
                exp_name=f'sar33v2_{tag}_04_v31_v2_s42',
                tag=tag,
                mode=mode,
                freeze_mode=args.best_freeze_mode,
                bs=best_bs,
                total_iter=best_iters,
                seq_lr=1.5e-4,
                bb_lr=args.best_bb_lr,
                freeze_bb_iters=args.best_freeze_bb_iters,
                bb_warmup_iters=300,
                l_region_w=args.best_l_region_w,
                f4_frame_w=1.25,
                use_ssim_swt=bool(args.best_use_ssim_swt),
                ssim_weight=args.best_ssim_weight,
                ssim_cs_only=bool(args.best_ssim_cs_only),
                swt_weight=args.best_swt_weight,
                port=port,
            ),
        )
        port += 1

    # 2. Phase 2 ablation configs on qh2p5_ql1p5
    abl_dir = OUT_ROOT / 'ablation_qh2p5'
    _save_yaml(
        abl_dir / 'e1_deconly_s42.yml',
        'Phase 2 Exp-1: encoder_only (decoder unfreeze), L_base',
        make_v31_cfg(
            exp_name='sar33v2_abl_qh2p5_e1_deconly_s42',
            tag='qh2p5_ql1p5',
            mode='hlh',
            freeze_mode='encoder_only',
            bs=bs['V31_DecOnly'],
            total_iter=2000,
            seq_lr=1.5e-4,
            bb_lr=2.5e-5,
            freeze_bb_iters=300,
            bb_warmup_iters=300,
            l_region_w=1.5,
            f4_frame_w=1.25,
            use_ssim_swt=False,
            port=29851,
        ),
    )
    _save_yaml(
        abl_dir / 'e2_fullunfrz_s42.yml',
        'Phase 2 Exp-2: none (full backbone unfreeze), L_base',
        make_v31_cfg(
            exp_name='sar33v2_abl_qh2p5_e2_fullunfrz_s42',
            tag='qh2p5_ql1p5',
            mode='hlh',
            freeze_mode='none',
            bs=bs['V31_FullUnfreeze'],
            total_iter=2200,
            seq_lr=1.5e-4,
            bb_lr=2.0e-5,
            freeze_bb_iters=300,
            bb_warmup_iters=300,
            l_region_w=1.5,
            f4_frame_w=1.25,
            use_ssim_swt=False,
            port=29852,
        ),
    )
    e3_bs = bs['V31_DecOnly'] if args.best_freeze_mode == 'encoder_only' else bs['V31_FullUnfreeze']
    e3_iters = 2000 if args.best_freeze_mode == 'encoder_only' else 2200
    _save_yaml(
        abl_dir / 'e3_full_loss_s42.yml',
        'Phase 2 Exp-3: winning unfreeze + SSIMLoss(0.08) + SWTLoss(0.018)',
        make_v31_cfg(
            exp_name='sar33v2_abl_qh2p5_e3_full_loss_s42',
            tag='qh2p5_ql1p5',
            mode='hlh',
            freeze_mode=args.best_freeze_mode,
            bs=e3_bs,
            total_iter=e3_iters,
            seq_lr=1.5e-4,
            bb_lr=args.best_bb_lr,
            freeze_bb_iters=args.best_freeze_bb_iters,
            bb_warmup_iters=300,
            l_region_w=args.best_l_region_w,
            f4_frame_w=1.25,
            use_ssim_swt=True,
            ssim_weight=args.best_ssim_weight,
            ssim_cs_only=bool(args.best_ssim_cs_only),
            swt_weight=args.best_swt_weight,
            port=29853,
        ),
    )
    print(f'Generated all configs under {OUT_ROOT} using bs={bs}, best_freeze_mode={args.best_freeze_mode}')


if __name__ == '__main__':
    main()
