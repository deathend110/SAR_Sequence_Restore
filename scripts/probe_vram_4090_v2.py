"""RTX 4090 (24 GB) 显存打满探针与 Batch/吞吐标定脚本（sar33v2 四档模型专用）。"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import time
from pathlib import Path

import torch
import yaml

from basicsr.models import build_model
from basicsr.utils.sar_geometry import resolve_geometry_from_opt


def _enable_ada_fast_flags() -> None:
    torch.backends.cudnn.benchmark = True
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision('high')


def _make_synthetic_batch(opt: dict, batch_size: int) -> dict:
    geom = resolve_geometry_from_opt(opt)
    model_type = opt['model_type']
    if model_type in ('UCANModel', 'APStatSingleModel'):
        ds_train = opt.get('datasets', {}).get('train', {})
        h = int(ds_train.get('crop_height') or ds_train.get('gt_size') or geom.frame_height)
        w = int(ds_train.get('crop_width') or ds_train.get('gt_size') or geom.frame_width)
        return {
            'lq': torch.rand(batch_size, 1, h, w),
            'gt': torch.rand(batch_size, 1, h, w),
            'frame_idx': torch.randint(0, geom.num_frames, (batch_size,), dtype=torch.long),
        }

    h = int((opt.get('datasets', {}).get('train', {})).get('crop_height') or geom.frame_height)
    w = geom.frame_width
    fids = torch.arange(geom.num_frames, dtype=torch.long).unsqueeze(0).expand(batch_size, geom.num_frames).clone()
    return {
        'lq_seq': torch.rand(batch_size, geom.num_frames, 1, h, w),
        'gt_seq': torch.rand(batch_size, geom.num_frames, 1, h, w),
        'frame_ids': fids,
    }


def _prepare_probe_opt(raw_opt: dict) -> dict:
    opt = copy.deepcopy(raw_opt)
    opt['is_train'] = True
    opt['dist'] = False
    opt['num_gpu'] = 1
    opt.setdefault('path', {})
    opt['path']['pretrain_network_g'] = None
    opt['path']['pretrain_backbone_g'] = None
    opt['path']['resume_state'] = None
    opt['path'].setdefault('experiments_root', '/tmp/sar33v2_vram_probe')
    # 探测最坏显存情况：不跳过骨干梯度（freeze_backbone_iters=0）
    if 'train' in opt:
        opt['train']['freeze_backbone_iters'] = 0
    return opt


def _try_batch_size(raw_opt: dict, batch_size: int, steps: int = 3) -> tuple[bool, dict]:
    opt = _prepare_probe_opt(raw_opt)
    model = None
    try:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        model = build_model(opt)
        batch = _make_synthetic_batch(opt, batch_size)
        t_start = 0.0
        for step in range(1, steps + 1):
            if step == 2:
                torch.cuda.synchronize()
                t_start = time.perf_counter()
            model.feed_data(batch)
            model.optimize_parameters(step)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t_start
        measured_steps = max(1, steps - 1)

        peak_alloc_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        peak_resv_gb = torch.cuda.max_memory_reserved() / (1024 ** 3)
        step_ms = (elapsed / measured_steps) * 1000.0
        return True, {
            'batch_size': batch_size,
            'peak_allocated_gb': round(peak_alloc_gb, 3),
            'peak_reserved_gb': round(peak_resv_gb, 3),
            'step_time_ms': round(step_ms, 2),
            'samples_per_sec': round(batch_size / max(elapsed / measured_steps, 1e-6), 3),
        }
    except torch.cuda.OutOfMemoryError:
        return False, {'batch_size': batch_size, 'oom': True}
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def probe_tier(
    label: str,
    raw_opt: dict,
    candidates: list[int],
    max_vram_gb: float = 22.5,
    steps: int = 3,
) -> dict:
    print(f'--- Probing {label} (candidates={candidates}, max_vram={max_vram_gb:.2f} GB) ---', flush=True)
    tested = []
    best_ok = None
    for bs in candidates:
        ok, info = _try_batch_size(raw_opt, bs, steps=steps)
        safe = ok and info['peak_reserved_gb'] <= max_vram_gb
        info['safe'] = safe
        tested.append(info)
        if ok:
            print(
                f"  bs={bs:3d} -> alloc={info['peak_allocated_gb']:.2f}G / resv={info['peak_reserved_gb']:.2f}G "
                f"| {info['step_time_ms']:.1f}ms ({info['samples_per_sec']:.2f}/s) [{'SAFE' if safe else 'OVER'}]",
                flush=True,
            )
            if safe and (best_ok is None or bs > best_ok['batch_size']):
                best_ok = info
        else:
            print(f'  bs={bs:3d} -> OOM', flush=True)

    if best_ok is None:
        raise RuntimeError(f'No safe batch_size found for {label} under {max_vram_gb} GB')
    return {
        'label': label,
        'model_type': raw_opt['model_type'],
        'recommended_bs': int(best_ok['batch_size']),
        'peak_allocated_gb': best_ok['peak_allocated_gb'],
        'peak_reserved_gb': best_ok['peak_reserved_gb'],
        'step_time_ms': best_ok['step_time_ms'],
        'samples_per_sec': best_ok['samples_per_sec'],
        'tested': tested,
    }


def _build_probe_specs() -> list[tuple[str, dict, list[int]]]:
    a_opt = yaml.safe_load(Path('options/SAR/33_step32_128/qh2p5_ql1p5/01_A_init_s42.yml').read_text(encoding='utf-8'))
    a_opt['train'].update({'amp_dtype': 'bf16', 'ema_warmup': True, 'grad_clip_norm': 1.0})

    v5_opt = yaml.safe_load(Path('options/SAR/33_step32_128/qh2p5_ql1p5/02_V5_Single_s42.yml').read_text(encoding='utf-8'))
    v5_opt['train'].update({'amp_dtype': 'bf16', 'ema_warmup': True, 'grad_clip_norm': 1.0})

    v31_base = yaml.safe_load(Path('options/SAR/33_step32_128/qh2p5_ql1p5/04_V31_E2_WDSR_s42.yml').read_text(encoding='utf-8'))
    v31_base['train']['extra_losses'].extend([
        {
            'type': 'SSIMLoss',
            'log_key': 'l_ssim',
            'loss_weight': 0.08,
            'window_size': 11,
            'sigma': 1.5,
            'data_range': 1.0,
            'cs_only': False,
            'use_spatial_weight': True,
        },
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
    ])

    v31_dec = copy.deepcopy(v31_base)
    v31_dec['network_g']['v3_opt']['backbone_freeze_mode'] = 'encoder_only'
    v31_dec['network_g']['v3_opt']['freeze_encoder_forever'] = True
    v31_dec['train']['backbone_lr'] = 2.5e-5
    v31_dec['train']['optim_g']['lr'] = 1.5e-4

    v31_full = copy.deepcopy(v31_base)
    v31_full['network_g']['v3_opt']['backbone_freeze_mode'] = 'none'
    v31_full['network_g']['v3_opt']['freeze_encoder_forever'] = False
    v31_full['train']['backbone_lr'] = 2.0e-5
    v31_full['train']['optim_g']['lr'] = 1.5e-4

    return [
        ('01_A_init', a_opt, [6, 7, 8]),
        ('02_V5_Single', v5_opt, [48, 52, 56, 60]),
        ('V31_DecOnly', v31_dec, [6, 7, 8, 9]),
        ('V31_FullUnfreeze', v31_full, [5, 6, 7, 8]),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-vram-gb', type=float, default=22.5)
    parser.add_argument('--steps', type=int, default=3)
    parser.add_argument('--out-json', default='docs/33_step32_128_v2/vram_probe_4090.json')
    args = parser.parse_args()

    _enable_ada_fast_flags()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU is required.')

    dev_name = torch.cuda.get_device_name(0)
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f'Probing on {dev_name} ({total_gb:.2f} GB), ceiling={args.max_vram_gb:.2f} GB', flush=True)

    results = {}
    for label, opt, cands in _build_probe_specs():
        results[label] = probe_tier(label, opt, cands, max_vram_gb=args.max_vram_gb, steps=args.steps)

    report = {
        'gpu_name': dev_name,
        'gpu_total_gb': round(total_gb, 2),
        'max_vram_gb': args.max_vram_gb,
        'target_window_gb': [20.0, args.max_vram_gb],
        'tiers': results,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Saved probe report to {out_path}', flush=True)


if __name__ == '__main__':
    main()
