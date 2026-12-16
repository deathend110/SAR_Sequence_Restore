"""RTX 5090 (32GB) 显存打满探针与 Batch/LR 自动标定脚本。

用途（在计算节点单卡 5090 上运行，禁止在无卡登录节点调用 GPU 模式）：
1. 对 33_step32_128 的 5 个核心模型（A_init、V5_Single、HLR_v2、V31_E2_WDSR、APStat_v5_Best）
   逐一以真实前向 + 反向 + 优化器更新 + EMA + 复合损失探测最大安全 batch_size_per_gpu；
2. 目标将单卡峰值显存锁定在 26–29 GB（默认 32GB 的 82%–90%，安全红线 29.5 GB），兼顾显存利用率与防 OOM；
3. 输出标定报告 JSON（含峰值显存、单步耗时、吞吐与按 sqrt 规则缩放的推荐 LR），并可选一键写回全部 YAML。
"""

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


def _make_synthetic_batch(opt: dict, batch_size: int) -> dict:
    """按 YAML 类型（单帧 vs 序列）构造与真实 33×128×128 完全一致的合成输入批次。"""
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


def _prepare_probe_opt(raw_opt: dict, device_is_cuda: bool) -> dict:
    """复制配置并清零预训练权重路径，避免探针阶段依赖尚未产出的底座 checkpoint。"""
    opt = copy.deepcopy(raw_opt)
    opt['is_train'] = True
    opt['dist'] = False
    opt['num_gpu'] = 1 if device_is_cuda else 0
    opt.setdefault('path', {})
    opt['path']['pretrain_network_g'] = None
    opt['path']['pretrain_backbone_g'] = None
    opt['path']['resume_state'] = None
    opt['path'].setdefault('experiments_root', '/tmp/sar33_vram_probe')
    if not device_is_cuda and 'train' in opt:
        opt['train']['amp_dtype'] = None
    return opt


def _try_batch_size(raw_opt: dict, batch_size: int, steps: int = 3) -> tuple[bool, dict]:
    """在 CUDA 上执行若干完整训练步，返回 (是否安全通过, 显存与耗时指标)。"""
    opt = _prepare_probe_opt(raw_opt, device_is_cuda=True)
    model = None
    try:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        model = build_model(opt)
        batch = _make_synthetic_batch(opt, batch_size)
        # 步 1 预热分配优化器状态与 cuDNN workspace；后续步骤测稳定耗时与峰值显存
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
            'samples_per_sec': round(batch_size / max(elapsed / measured_steps, 1e-6), 2),
        }
    except torch.cuda.OutOfMemoryError:
        return False, {'batch_size': batch_size, 'oom': True}
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def probe_single_config(
    yml_path: Path,
    *,
    max_vram_gb: float = 29.0,
    min_bs: int = 1,
    max_bs_single: int = 256,
    max_bs_seq: int = 32,
    steps: int = 3,
) -> dict:
    """二分搜索单卡最大安全 batch_size（使 peak_reserved_gb <= max_vram_gb）。"""
    raw_opt = yaml.safe_load(yml_path.read_text(encoding='utf-8'))
    is_single = raw_opt['model_type'] in ('UCANModel', 'APStatSingleModel')
    upper_cap = max_bs_single if is_single else max_bs_seq
    init_bs = int(raw_opt.get('datasets', {}).get('train', {}).get('batch_size_per_gpu', 4))
    ref_lr = float(raw_opt.get('train', {}).get('optim_g', {}).get('lr', 2e-4))
    ref_bb_lr = raw_opt.get('train', {}).get('backbone_lr')

    # 1. 指数扩张找上界
    best_ok: dict | None = None
    lo = min_bs
    hi = upper_cap
    cur = max(min_bs, min(init_bs, upper_cap))
    tested: dict[int, tuple[bool, dict]] = {}

    def _eval(bs: int) -> tuple[bool, dict]:
        if bs in tested:
            return tested[bs]
        ok, info = _try_batch_size(raw_opt, bs, steps=steps)
        safe = ok and info['peak_reserved_gb'] <= max_vram_gb
        tested[bs] = (safe, info)
        if ok:
            print(
                f"    try bs={bs:3d} -> alloc={info['peak_allocated_gb']:.2f}G / "
                f"resv={info['peak_reserved_gb']:.2f}G ({info['step_time_ms']:.1f}ms) "
                f"[{'SAFE' if safe else 'OVER'}]",
                flush=True,
            )
        else:
            print(f'    try bs={bs:3d} -> OOM', flush=True)
        return safe, info

    safe, info = _eval(cur)
    if safe:
        best_ok = info
        lo = cur
        while cur < upper_cap:
            nxt = min(upper_cap, cur * 2)
            if nxt == cur:
                break
            s_nxt, i_nxt = _eval(nxt)
            if s_nxt:
                best_ok = i_nxt
                lo = nxt
                cur = nxt
            else:
                hi = nxt - 1
                break
    else:
        hi = cur - 1
        while cur > min_bs:
            cur = max(min_bs, cur // 2)
            s_cur, i_cur = _eval(cur)
            if s_cur:
                best_ok = i_cur
                lo = cur
                break
            hi = cur - 1

    # 2. 在 [lo, hi] 内二分精搜最大安全整数 batch_size
    if best_ok is not None:
        left, right = lo + 1, hi
        while left <= right:
            mid = (left + right) // 2
            s_mid, i_mid = _eval(mid)
            if s_mid:
                best_ok = i_mid
                left = mid + 1
            else:
                right = mid - 1

    if best_ok is None:
        raise RuntimeError(f'Even batch_size={min_bs} exceeded {max_vram_gb} GB for {yml_path.name}')

    opt_bs = int(best_ok['batch_size'])
    # 按 Adam/AdamW sqrt 缩放规则给出推荐学习率（相对 YAML 初始 bs）
    lr_scale = math.sqrt(float(opt_bs) / float(max(init_bs, 1)))
    rec_lr = round(ref_lr * lr_scale, 8)
    rec_bb_lr = round(float(ref_bb_lr) * lr_scale, 8) if ref_bb_lr is not None else None
    total_iter = int(raw_opt.get('train', {}).get('total_iter', 10000))
    est_hours = round((best_ok['step_time_ms'] / 1000.0) * total_iter / 3600.0, 2)

    return {
        'config': yml_path.name,
        'model_type': raw_opt['model_type'],
        'init_bs': init_bs,
        'recommended_bs': opt_bs,
        'peak_allocated_gb': best_ok['peak_allocated_gb'],
        'peak_reserved_gb': best_ok['peak_reserved_gb'],
        'step_time_ms': best_ok['step_time_ms'],
        'samples_per_sec': best_ok['samples_per_sec'],
        'init_lr': ref_lr,
        'recommended_lr': rec_lr,
        'recommended_backbone_lr': rec_bb_lr,
        'total_iter': total_iter,
        'est_train_hours_1gpu': est_hours,
    }


def apply_probe_results(probe_report: dict, config_root: Path) -> int:
    """将显存探针标定的最优 batch_size 与学习率同步写回 config_root 下所有数据集的对应 YAML。"""
    by_filename = {item['config']: item for item in probe_report['models']}
    updated = 0
    for yml_path in sorted(config_root.rglob('*.yml')):
        if yml_path.name not in by_filename:
            continue
        rec = by_filename[yml_path.name]
        lines = yml_path.read_text(encoding='utf-8').splitlines()
        header = lines[0] if lines and lines[0].startswith('#') else ''
        cfg = yaml.safe_load(yml_path.read_text(encoding='utf-8'))
        cfg['datasets']['train']['batch_size_per_gpu'] = int(rec['recommended_bs'])
        cfg['train']['optim_g']['lr'] = float(rec['recommended_lr'])
        if rec.get('recommended_backbone_lr') is not None and 'backbone_lr' in cfg.get('train', {}):
            cfg['train']['backbone_lr'] = float(rec['recommended_backbone_lr'])
        body = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
        yml_path.write_text((header + '\n' + body) if header else body, encoding='utf-8')
        updated += 1
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-dir', default='options/SAR/33_step32_128/q2', help='待探测的 5 个代表模型配置目录')
    parser.add_argument('--max-vram-gb', type=float, default=29.0, help='单卡安全显存上限（5090 32GB 推荐 28.5–29.5）')
    parser.add_argument('--steps', type=int, default=3, help='每个候选 batch_size 运行的探测步数')
    parser.add_argument('--out-json', default='docs/33_step32_128/vram_probe_5090.json')
    parser.add_argument('--apply-to-root', default=None, help='可选：将标定结果自动写回该目录下所有数据集 YAML')
    parser.add_argument('--dry-run-cpu', action='store_true', help='仅在 CPU 校验配置读取与合成张量构造，不触碰 GPU')
    args = parser.parse_args()

    cfg_dir = Path(args.config_dir)
    ymls = sorted(p for p in cfg_dir.glob('0[1-5]_*.yml'))
    if not ymls:
        raise FileNotFoundError(f'No 01_..05_ YAML configs found in {cfg_dir}')

    if args.dry_run_cpu:
        for p in ymls:
            raw = yaml.safe_load(p.read_text(encoding='utf-8'))
            opt = _prepare_probe_opt(raw, device_is_cuda=False)
            batch = _make_synthetic_batch(opt, batch_size=1)
            shape_desc = {k: tuple(v.shape) for k, v in batch.items()}
            print(f'[DRY-RUN-CPU] {p.name}: model={opt["model_type"]}, batch_shapes={shape_desc}')
        print('VRAM probe script CPU dry-run OK.')
        return

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU is required for VRAM probing. Submit via scripts/slurm/33_step32_128/run_probe_vram.slurm.')

    dev_name = torch.cuda.get_device_name(0)
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f'Probing on GPU: {dev_name} ({total_gb:.2f} GB), safe ceiling={args.max_vram_gb:.2f} GB')

    results = []
    for p in ymls:
        print(f'--- Probing {p.name} ---', flush=True)
        res = probe_single_config(p, max_vram_gb=args.max_vram_gb, steps=args.steps)
        results.append(res)
        print(
            f"  [OK] bs={res['recommended_bs']} | alloc={res['peak_allocated_gb']:.2f}G / "
            f"resv={res['peak_reserved_gb']:.2f}G | {res['step_time_ms']:.1f} ms/step | "
            f"rec_lr={res['recommended_lr']:.3e} | est={res['est_train_hours_1gpu']:.2f}h",
            flush=True,
        )

    report = {
        'gpu_name': dev_name,
        'gpu_total_gb': round(total_gb, 2),
        'max_vram_gb': args.max_vram_gb,
        'config_dir': str(cfg_dir),
        'models': results,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Saved VRAM probe report to {out_path}')

    if args.apply_to_root:
        n_upd = apply_probe_results(report, Path(args.apply_to_root))
        print(f'Applied calibrated batch_size & lr to {n_upd} YAML files under {args.apply_to_root}')


if __name__ == '__main__':
    main()
