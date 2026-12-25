"""生成 Restormer 与 BasicVSR++ 在 33x128x128 v2 全部 6 套数据集上的训练配置。

对齐原则：
1. 数据集路径与划分严格一致：/dev/shm/sar33_npy_cache/*.npy + train_sub / val_id / val_ood；
2. 模型与优化/损失配置严格遵循各模型官方推荐设定（Restormer: L1Loss + AdamW; BasicVSR++: Charbonnier + Adam + SpyNet）；
3. 支持双卡 (s42) 与单卡 GPU3 (s42_g3) 两种部署形态，通过 grad_accum_steps 保持全局等效 batch size 完全一致。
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
SPYNET_PATH = 'experiments/pretrained_models/flownet/spynet_sintel_final-3d2a1287.pth'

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

VAL_METRICS = {
    'psnr': {'type': 'calculate_psnr', 'crop_border': 0, 'test_y_channel': False},
    'ssim': {'type': 'calculate_ssim', 'crop_border': 0, 'test_y_channel': False},
}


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
    return {
        'val_id': {**copy.deepcopy(base_val), 'name': f'sar_{tag}_val_id', 'split_file': SPLIT_VAL_ID},
        'val_ood': {**copy.deepcopy(base_val), 'name': f'sar_{tag}_val_ood', 'split_file': SPLIT_VAL_OOD},
    }


def _save_yaml(path: Path, header: str, cfg: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
    path.write_text(f'# {header}\n{body}', encoding='utf-8')


def _select_restormer_bs(vram_json: Path | None, global_bs: int) -> int:
    """选择吞吐最优且能整除 global_bs 的单卡 batch size（bs=8 吞吐高于 bs=12 且显存余量充足）。"""
    best_bs = 8
    if vram_json and vram_json.is_file():
        data = json.loads(vram_json.read_text(encoding='utf-8'))
        tested = data.get('tiers', {}).get('05_Restormer', {}).get('tested', [])
        safe_cands = [
            t for t in tested if t.get('safe') and global_bs % int(t['batch_size']) == 0
        ]
        if safe_cands:
            best = max(safe_cands, key=lambda t: float(t['samples_per_sec']))
            best_bs = int(best['batch_size'])
    return best_bs


def _select_basicvsrpp_bs(vram_json: Path | None, num_gpu: int, global_bs: int) -> tuple[int, bool]:
    """根据显存探针选择 BasicVSR++ 最优单卡 bs 与 use_checkpoint 设置。"""
    per_gpu_target = max(1, global_bs // num_gpu)
    if vram_json and vram_json.is_file():
        data = json.loads(vram_json.read_text(encoding='utf-8'))
        tiers = data.get('tiers', {})
        no_ckpt = tiers.get('06_BasicVSRPP_no_ckpt', {})
        ckpt = tiers.get('06_BasicVSRPP_ckpt', {})
        # 若开启 checkpoint 且单卡可直跑目标批大小且吞吐更优，优先使用
        if int(ckpt.get('recommended_bs', 0)) >= per_gpu_target:
            return per_gpu_target, True
        if int(no_ckpt.get('recommended_bs', 0)) >= per_gpu_target:
            return per_gpu_target, False
        rec = int(ckpt.get('recommended_bs', 4))
        return max(1, min(rec, per_gpu_target)), True
    return min(4, per_gpu_target), True


def make_restormer_cfg(
    *,
    tag: str,
    num_gpu: int,
    bs_per_gpu: int,
    global_bs: int,
    opt_steps: int,
    warmup_opt_steps: int,
    val_opt_steps: list[int],
    port: int,
) -> dict:
    step_bs = bs_per_gpu * num_gpu
    if global_bs % step_bs != 0:
        raise ValueError(f'Restormer global_bs={global_bs} not divisible by bs_per_gpu*num_gpu={step_bs}')
    accum = global_bs // step_bs
    total_iter = opt_steps * accum
    warmup_iter = warmup_opt_steps * accum if warmup_opt_steps > 0 else -1
    val_iters = [s * accum for s in val_opt_steps]

    return {
        'name': f'sar33v2_{tag}_05_restormer_s42',
        'model_type': 'APStatSingleModel',
        'scale': 1,
        'num_gpu': num_gpu,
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
                'batch_size_per_gpu': bs_per_gpu,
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
            'type': 'Restormer',
            'inp_channels': 1,
            'out_channels': 1,
            'dim': 48,
            'num_blocks': [4, 6, 6, 8],
            'num_refinement_blocks': 4,
            'heads': [1, 2, 4, 8],
            'ffn_expansion_factor': 2.66,
            'bias': False,
            'LayerNorm_type': 'BiasFree',
            'dual_pixel_task': False,
        },
        'path': {'pretrain_network_g': None, 'strict_load_g': True, 'param_key_g': 'params_ema', 'resume_state': None},
        'train': {
            'total_iter': total_iter,
            'warmup_iter': warmup_iter,
            'ema_decay': 0.999,
            'ema_warmup': True,
            'amp_dtype': 'bf16',
            'grad_accum_steps': accum,
            'grad_clip_norm': 1.0,
            'mse_loss_weight': 0.0,
            'l_region_weight': 1.0,
            'f4_frame_weight': 1.0,
            'optim_g': {'type': 'AdamW', 'lr': 3.0e-4, 'weight_decay': 1.0e-4, 'betas': [0.9, 0.999]},
            'scheduler': {'type': 'CosineAnnealingRestartLR', 'periods': [total_iter], 'restart_weights': [1], 'eta_min': 1.0e-6},
            'pixel_opt': {'type': 'L1Loss', 'loss_weight': 1.0, 'reduction': 'mean'},
            **copy.deepcopy(GEOM),
        },
        'val': {
            'val_freq': total_iter,
            'val_iters': val_iters,
            'val_batch_size': 16,
            'val_num_workers': 4,
            'val_metric_workers': 8,
            'save_img': False,
            'pbar': False,
            'use_bf16_val': True,
            'metrics': copy.deepcopy(VAL_METRICS),
        },
        'logger': {
            'print_freq': 250 * accum,
            'save_checkpoint_freq': total_iter,
            'save_checkpoint_iters': val_iters,
            'use_tb_logger': True,
            'wandb': {'project': None, 'resume_id': None},
        },
        'dist_params': {'backend': 'nccl', 'port': port},
    }


def make_basicvsrpp_cfg(
    *,
    tag: str,
    num_gpu: int,
    bs_per_gpu: int,
    use_checkpoint: bool,
    global_bs: int,
    opt_steps: int,
    warmup_opt_steps: int,
    fix_flow_opt_steps: int,
    flow_warmup_opt_steps: int,
    val_opt_steps: list[int],
    port: int,
) -> dict:
    step_bs = bs_per_gpu * num_gpu
    if global_bs % step_bs != 0:
        raise ValueError(f'BasicVSR++ global_bs={global_bs} not divisible by bs_per_gpu*num_gpu={step_bs}')
    accum = global_bs // step_bs
    total_iter = opt_steps * accum
    warmup_iter = warmup_opt_steps * accum if warmup_opt_steps > 0 else -1
    fix_flow_iters = fix_flow_opt_steps * accum
    flow_warmup_iters = flow_warmup_opt_steps * accum
    val_iters = [s * accum for s in val_opt_steps]

    return {
        'name': f'sar33v2_{tag}_06_basicvsrpp_s42',
        'model_type': 'SARVideoBaselineModel',
        'scale': 1,
        'num_gpu': num_gpu,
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
                'batch_size_per_gpu': bs_per_gpu,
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
            'type': 'BasicVSRPPForSAR',
            'in_chans': 1,
            'out_chans': 1,
            'mid_channels': 64,
            'num_blocks': 7,
            'max_residue_magnitude': 10,
            'deformable_groups': 16,
            'spynet_path': SPYNET_PATH,
            'cpu_cache_length': 100,
            'use_checkpoint': bool(use_checkpoint),
        },
        'path': {'pretrain_network_g': None, 'strict_load_g': True, 'param_key_g': 'params_ema', 'resume_state': None},
        'train': {
            'total_iter': total_iter,
            'warmup_iter': warmup_iter,
            'ema_decay': 0.999,
            'ema_warmup': True,
            'amp_dtype': 'bf16',
            'grad_accum_steps': accum,
            'grad_clip_norm': 1.0,
            'fix_flow_iters': fix_flow_iters,
            'flow_warmup_iters': flow_warmup_iters,
            'flow_lr_mul': 0.25,
            'mse_loss_weight': 0.0,
            'l_region_weight': 1.0,
            'f4_frame_weight': 1.0,
            'optim_g': {'type': 'Adam', 'lr': 1.0e-4, 'weight_decay': 0, 'betas': [0.9, 0.99]},
            'scheduler': {'type': 'CosineAnnealingRestartLR', 'periods': [total_iter], 'restart_weights': [1], 'eta_min': 1.0e-7},
            'pixel_opt': {'type': 'CharbonnierLoss', 'loss_weight': 1.0, 'reduction': 'mean', 'eps': 1.0e-9},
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
            'print_freq': 100 * accum,
            'save_checkpoint_freq': total_iter,
            'save_checkpoint_iters': val_iters,
            'use_tb_logger': True,
            'wandb': {'project': None, 'resume_id': None},
        },
        'dist_params': {'backend': 'nccl', 'port': port},
    }


def _evenly_spaced_steps(total_steps: int, n_points: int = 6) -> list[int]:
    pts = sorted({max(1, round(total_steps * i / n_points)) for i in range(1, n_points + 1)})
    if pts[-1] != total_steps:
        pts.append(total_steps)
    return pts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vram-json', default='docs/33_step32_128_v2/vram_probe_baselines_4090.json')
    parser.add_argument('--restormer-global-bs', type=int, default=64)
    parser.add_argument('--restormer-opt-steps', type=int, default=12000)
    parser.add_argument('--basicvsrpp-global-bs', type=int, default=8)
    parser.add_argument('--basicvsrpp-opt-steps', type=int, default=10000)
    args = parser.parse_args()

    vram_path = Path(args.vram_json)
    registry = json.loads(REGISTRY_PATH.read_text(encoding='utf-8'))

    r_bs = _select_restormer_bs(vram_path, args.restormer_global_bs)
    r_npts = 5 if (args.restormer_opt_steps % 5 == 0 and args.restormer_opt_steps % 6 != 0) else 6
    b_npts = 5 if (args.basicvsrpp_opt_steps % 5 == 0 and args.basicvsrpp_opt_steps % 6 != 0) else 6
    r_val_steps = _evenly_spaced_steps(args.restormer_opt_steps, r_npts)
    b_val_steps = _evenly_spaced_steps(args.basicvsrpp_opt_steps, b_npts)

    for idx, (tag, meta) in enumerate(registry.items()):
        mode = meta['mode']
        ds_dir = OUT_ROOT / tag

        # 05_Restormer: 2x4090 & 1x4090(GPU3)
        for num_gpu, suffix, port_base in [(2, '', 29860), (1, '_g3', 29870)]:
            r_accum = args.restormer_global_bs // (r_bs * num_gpu)
            _save_yaml(
                ds_dir / f'05_Restormer_s42{suffix}.yml',
                (
                    f'{num_gpu}x4090 [{tag}|{mode}] 05_Restormer (official dim=48, L1+AdamW), '
                    f'bs={r_bs}x{num_gpu} accum={r_accum} => eff_bs={args.restormer_global_bs}, {args.restormer_opt_steps} opt steps'
                ),
                make_restormer_cfg(
                    tag=tag,
                    num_gpu=num_gpu,
                    bs_per_gpu=r_bs,
                    global_bs=args.restormer_global_bs,
                    opt_steps=args.restormer_opt_steps,
                    warmup_opt_steps=500,
                    val_opt_steps=r_val_steps,
                    port=port_base + idx,
                ),
            )

        # 06_BasicVSRPP: 2x4090 & 1x4090(GPU3)
        for num_gpu, suffix, port_base in [(2, '', 29880), (1, '_g3', 29890)]:
            b_bs, b_ckpt = _select_basicvsrpp_bs(vram_path, num_gpu, args.basicvsrpp_global_bs)
            b_accum = args.basicvsrpp_global_bs // (b_bs * num_gpu)
            _save_yaml(
                ds_dir / f'06_BasicVSRPP_s42{suffix}.yml',
                (
                    f'{num_gpu}x4090 [{tag}|{mode}] 06_BasicVSRPP (2x 128->64->128 + SpyNet), '
                    f'bs={b_bs}x{num_gpu} accum={b_accum} ckpt={b_ckpt} => eff_bs={args.basicvsrpp_global_bs}, '
                    f'{args.basicvsrpp_opt_steps} opt steps'
                ),
                make_basicvsrpp_cfg(
                    tag=tag,
                    num_gpu=num_gpu,
                    bs_per_gpu=b_bs,
                    use_checkpoint=b_ckpt,
                    global_bs=args.basicvsrpp_global_bs,
                    opt_steps=args.basicvsrpp_opt_steps,
                    warmup_opt_steps=300,
                    fix_flow_opt_steps=500,
                    flow_warmup_opt_steps=300,
                    val_opt_steps=b_val_steps,
                    port=port_base + idx,
                ),
            )

    print(
        f'Generated Restormer (bs={r_bs}, opt_steps={args.restormer_opt_steps}) and '
        f'BasicVSR++ (opt_steps={args.basicvsrpp_opt_steps}) configs for all {len(registry)} datasets under {OUT_ROOT}.'
    )


if __name__ == '__main__':
    main()
