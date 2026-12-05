"""APStat-Former (v5.1) Step 0-B 真数据 4090 BF16 10 步训练 + 全幅 FP32 推理显存/耗时冒烟脚本。

依次核验：
1. Stage 1 全幅 512x512, bs=4, ckpt L1-2 BF16 10 步训练（峰值显存 < 18 GiB, 零 NaN/Inf, 检查 SWTLoss 占比）；
2. Stage 2 全幅 9x512x512, bs=1, grad_accum=2, ckpt L1-4 BF16 10 步训练（峰值显存 < 18 GiB, 零 NaN/Inf, 检查各 Loss 占比）；
3. 全幅 9x512x512 FP32 推理冒烟（2 条真实 val 序列，验证输出有限与显存/速度）。

全部实测数据落盘至 docs/SAR_v5/results_v5/step0_bf16_smoke.json。
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from copy import deepcopy
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from basicsr.data import build_dataset
from basicsr.models import build_model
from basicsr.utils.options import yaml_load


def _run_one_stage(
    opt_path: Path,
    tag: str,
    num_iters: int,
    tmp_root: Path,
    eval_full_seq: bool = False,
) -> dict:
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    opt = yaml_load(str(opt_path))
    run_opt = deepcopy(opt)
    stage_tmp = tmp_root / tag
    for d in ('models', 'training_states', 'visualization'):
        (stage_tmp / d).mkdir(parents=True, exist_ok=True)

    run_opt['name'] = f'apstat_v5_smoke_{tag}'
    run_opt['num_gpu'] = 1
    run_opt['dist'] = False
    run_opt['is_train'] = True
    run_opt['rank'] = 0
    run_opt['world_size'] = 1
    run_opt['path'].update({
        'pretrain_network_g': None,
        'pretrain_backbone_g': None,
        'resume_state': None,
        'experiments_root': str(stage_tmp),
        'models': str(stage_tmp / 'models'),
        'training_states': str(stage_tmp / 'training_states'),
        'visualization': str(stage_tmp / 'visualization'),
        'log': str(stage_tmp),
    })

    run_opt['datasets']['train']['phase'] = 'train'
    run_opt['datasets']['val']['phase'] = 'val'
    train_set = build_dataset(run_opt['datasets']['train'])
    val_set = build_dataset(run_opt['datasets']['val'])
    bs = int(run_opt['datasets']['train']['batch_size_per_gpu'])
    train_loader = DataLoader(train_set, batch_size=bs, shuffle=False, num_workers=2, pin_memory=True)

    model = build_model(run_opt)
    bare = model.get_bare_model(model.net_g)
    total_params = sum(p.numel() for p in bare.parameters())
    trainable_params = sum(p.numel() for p in bare.parameters() if p.requires_grad)

    loss_history = []
    data_iter = iter(train_loader)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for step in range(1, num_iters + 1):
        batch = next(data_iter)
        model.update_learning_rate(step, warmup_iter=run_opt['train'].get('warmup_iter', 200))
        model.feed_data(batch)
        model.optimize_parameters(step)
        log_d = {k: float(v) for k, v in model.get_current_log().items()}
        for k, v in log_d.items():
            if not torch.isfinite(torch.tensor(v)):
                raise RuntimeError(f'[{tag}] Non-finite loss {k}={v} at step {step}')
        loss_history.append({'iter': step, **log_d})
    torch.cuda.synchronize()
    train_sec = time.perf_counter() - t0
    train_peak_alloc = float(torch.cuda.max_memory_allocated(device) / (1024 ** 3))
    train_peak_res = float(torch.cuda.max_memory_reserved(device) / (1024 ** 3))

    res = {
        'opt': str(opt_path),
        'gpu_name': torch.cuda.get_device_name(device),
        'total_params': total_params,
        'trainable_params': trainable_params,
        'batch_size_per_gpu': bs,
        'grad_accum_steps': int(run_opt['train'].get('grad_accum_steps', 1)),
        'ckpt_levels': list(run_opt['network_g'].get('ckpt_levels', [])),
        'num_iters': num_iters,
        'train_total_sec': round(train_sec, 3),
        'train_sec_per_iter': round(train_sec / num_iters, 3),
        'train_peak_allocated_gib': round(train_peak_alloc, 3),
        'train_peak_reserved_gib': round(train_peak_res, 3),
        'under_18gib_limit': bool(train_peak_res < 18.0),
        'loss_history': loss_history,
    }

    if eval_full_seq:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        net_eval = model.net_g_ema if hasattr(model, 'net_g_ema') else bare
        net_eval.eval()
        tele_samples = []
        eval_shapes = []
        torch.cuda.synchronize()
        te0 = time.perf_counter()
        with torch.no_grad():
            for idx in range(2):
                item = val_set[idx]
                lq = item['lq_seq'].unsqueeze(0).to(device)
                fids = item['frame_ids'].unsqueeze(0).to(device)
                tq = item['token_quality'].unsqueeze(0).to(device)
                out, tele = net_eval(lq, frame_ids=fids, token_quality=tq, return_telemetry=True)
                if not torch.isfinite(out).all():
                    raise RuntimeError(f'[{tag}] Non-finite FP32 eval output on seq {idx}')
                eval_shapes.append(list(out.shape))
                tele_samples.append({k: float(v) for k, v in tele.items() if isinstance(v, (int, float))})
        torch.cuda.synchronize()
        eval_sec = time.perf_counter() - te0
        res.update({
            'eval_fp32_shapes': eval_shapes,
            'eval_fp32_sec_per_seq': round(eval_sec / 2.0, 3),
            'eval_fp32_peak_allocated_gib': round(float(torch.cuda.max_memory_allocated(device) / (1024 ** 3)), 3),
            'eval_fp32_peak_reserved_gib': round(float(torch.cuda.max_memory_reserved(device) / (1024 ** 3)), 3),
            'eval_telemetry': tele_samples,
        })

    del model, bare, train_loader, train_set, val_set
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage1-opt', default='options/SAR/v5/APStat_v5_Step1_ArmA_512x512_s42.yml')
    parser.add_argument('--stage2-opt', default='options/SAR/v5/APStat_v5_Step4_S1SceneStat_s42.yml')
    parser.add_argument('--stage2-dict-opt', default='options/SAR/v5/APStat_v5_Step5_S2Dict_s42.yml')
    parser.add_argument('--out', default='docs/SAR_v5/results_v5/step0_bf16_smoke.json')
    parser.add_argument('--iters', type=int, default=10)
    args = parser.parse_args()

    out_path = Path(args.out)
    tmp_root = out_path.parent / '_smoke_tmp'
    out_path.parent.mkdir(parents=True, exist_ok=True)

    summary = {
        'stage1_512x512_bs4_ckpt12': _run_one_stage(
            Path(args.stage1_opt), 'stage1', num_iters=args.iters, tmp_root=tmp_root, eval_full_seq=False
        ),
        'stage2_9x512x512_bs1_ga2_ckpt14': _run_one_stage(
            Path(args.stage2_opt), 'stage2_s1', num_iters=args.iters, tmp_root=tmp_root, eval_full_seq=True
        ),
        'stage2_dict_9x512x512_bs1_ga2_ckpt14': _run_one_stage(
            Path(args.stage2_dict_opt), 'stage2_s2', num_iters=4, tmp_root=tmp_root, eval_full_seq=True
        ),
    }

    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
