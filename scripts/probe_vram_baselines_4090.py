"""RTX 4090 (24 GB) 显存与吞吐探针（Restormer 与 BasicVSR++ 对比基准专用）。"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.probe_vram_4090_v2 import _enable_ada_fast_flags, probe_tier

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


def _build_restormer_probe_opt() -> dict:
    return {
        'name': 'probe_restormer',
        'model_type': 'APStatSingleModel',
        'scale': 1,
        'num_gpu': 1,
        'manual_seed': 42,
        **copy.deepcopy(GEOM),
        'datasets': {
            'train': {
                'crop_height': 128,
                'crop_width': 128,
            }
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
            'total_iter': 100,
            'warmup_iter': -1,
            'ema_decay': 0.999,
            'ema_warmup': True,
            'amp_dtype': 'bf16',
            'grad_accum_steps': 1,
            'grad_clip_norm': 1.0,
            'mse_loss_weight': 0.0,
            'l_region_weight': 1.0,
            'f4_frame_weight': 1.0,
            'optim_g': {'type': 'AdamW', 'lr': 3.0e-4, 'weight_decay': 1.0e-4, 'betas': [0.9, 0.999]},
            'scheduler': {'type': 'CosineAnnealingRestartLR', 'periods': [100], 'restart_weights': [1], 'eta_min': 1.0e-6},
            'pixel_opt': {'type': 'L1Loss', 'loss_weight': 1.0, 'reduction': 'mean'},
            **copy.deepcopy(GEOM),
        },
        'val': {'use_bf16_val': True},
    }


def _build_basicvsrpp_probe_opt(use_checkpoint: bool) -> dict:
    return {
        'name': f'probe_basicvsrpp_ckpt{int(use_checkpoint)}',
        'model_type': 'SARVideoBaselineModel',
        'scale': 1,
        'num_gpu': 1,
        'manual_seed': 42,
        **copy.deepcopy(GEOM),
        'datasets': {
            'train': {
                'crop_height': 128,
            }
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
            'total_iter': 100,
            'warmup_iter': -1,
            'ema_decay': 0.999,
            'ema_warmup': True,
            'amp_dtype': 'bf16',
            'grad_accum_steps': 1,
            'grad_clip_norm': 1.0,
            # 显存探针直接打开全参数梯度，测算解冻后最坏显存峰值
            'fix_flow_iters': 0,
            'flow_warmup_iters': 0,
            'flow_lr_mul': 0.25,
            'mse_loss_weight': 0.0,
            'l_region_weight': 1.0,
            'f4_frame_weight': 1.0,
            'optim_g': {'type': 'Adam', 'lr': 1.0e-4, 'weight_decay': 0, 'betas': [0.9, 0.99]},
            'scheduler': {'type': 'CosineAnnealingRestartLR', 'periods': [100], 'restart_weights': [1], 'eta_min': 1.0e-7},
            'pixel_opt': {'type': 'CharbonnierLoss', 'loss_weight': 1.0, 'reduction': 'mean', 'eps': 1.0e-9},
            **copy.deepcopy(GEOM),
        },
        'val': {'use_bf16_val': True},
    }


def _estimate_hours(samples_per_sec: float, target_samples: int, n_gpus: int) -> float:
    return round(target_samples / max(samples_per_sec * n_gpus, 1e-6) / 3600.0, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-vram-gb', type=float, default=22.0)
    parser.add_argument('--steps', type=int, default=3)
    parser.add_argument('--out-json', default='docs/33_step32_128_v2/vram_probe_baselines_4090.json')
    args = parser.parse_args()

    _enable_ada_fast_flags()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU is required.')

    dev_name = torch.cuda.get_device_name(0)
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f'Probing baselines on {dev_name} ({total_gb:.2f} GB), ceiling={args.max_vram_gb:.2f} GB', flush=True)

    specs = [
        ('05_Restormer', _build_restormer_probe_opt(), [8, 12, 16, 20, 24, 28, 32, 40]),
        ('06_BasicVSRPP_no_ckpt', _build_basicvsrpp_probe_opt(use_checkpoint=False), [1, 2, 3, 4, 6]),
        ('06_BasicVSRPP_ckpt', _build_basicvsrpp_probe_opt(use_checkpoint=True), [1, 2, 3, 4, 6, 8]),
    ]

    results = {}
    for label, opt, cands in specs:
        try:
            results[label] = probe_tier(label, opt, cands, max_vram_gb=args.max_vram_gb, steps=args.steps)
        except RuntimeError as exc:
            print(f'[WARN] {label}: {exc}', flush=True)
            results[label] = {'label': label, 'error': str(exc)}

    # 预估 Stage 0（qh4_ql2）训练耗时：Restormer 30k opt steps @ global_bs=64；BasicVSR++ 15k opt steps @ global_bs=8
    estimates = {}
    if 'samples_per_sec' in results.get('05_Restormer', {}):
        sps = results['05_Restormer']['samples_per_sec']
        total_imgs = 30000 * 64
        estimates['05_Restormer_30k_bs64'] = {
            'total_samples': total_imgs,
            'epochs': round(total_imgs / (2274 * 33), 2),
            'est_hours_1gpu': _estimate_hours(sps, total_imgs, 1),
            'est_hours_2gpu': _estimate_hours(sps, total_imgs, 2),
        }
    for k in ('06_BasicVSRPP_no_ckpt', '06_BasicVSRPP_ckpt'):
        if 'samples_per_sec' in results.get(k, {}):
            sps = results[k]['samples_per_sec']
            total_seqs = 15000 * 8
            estimates[f'{k}_15k_bs8'] = {
                'total_samples': total_seqs,
                'epochs': round(total_seqs / 2274, 2),
                'est_hours_1gpu': _estimate_hours(sps, total_seqs, 1),
                'est_hours_2gpu': _estimate_hours(sps, total_seqs, 2),
            }

    print('\n=== Stage 0 Estimated Training Time (excluding validation overhead) ===', flush=True)
    for k, est in estimates.items():
        print(
            f"  {k:32s}: {est['epochs']} ep | 1x4090={est['est_hours_1gpu']:.2f}h | 2x4090={est['est_hours_2gpu']:.2f}h",
            flush=True,
        )

    report = {
        'gpu_name': dev_name,
        'gpu_total_gb': round(total_gb, 2),
        'max_vram_gb': args.max_vram_gb,
        'tiers': results,
        'stage0_estimates': estimates,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Saved baseline probe report to {out_path}', flush=True)


if __name__ == '__main__':
    main()
