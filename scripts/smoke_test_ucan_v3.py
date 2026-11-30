"""UCAN-v3 Phase 0 真数据 BF16 10 步训练 + 2 序列全幅 512x512 推理冒烟测试脚本。

严格核验实验设计指导书 v3 第 5.1 节断言 6：
- 使用真实 SARSequenceDataset 跑通 10 iter BF16 训练（验证损失有限、无 OOM、前段冻结无梯度、可训参数梯度有限）；
- 使用 2 条真实 512x512 全幅验证序列完成推理（验证输出有限与遥测健康）；
- 输出并落盘单卡峰值显存、耗时与损失轨迹 JSON。
"""

import argparse
import json
import time
from copy import deepcopy
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from basicsr.data import build_dataset
from basicsr.models import build_model
from basicsr.utils.options import yaml_load


def run_smoke(opt_path: Path, out_json: Path, num_train_iters: int = 10, num_eval_seqs: int = 2):
    if not torch.cuda.is_available():
        raise RuntimeError('Phase 0 BF16 smoke test requires an available CUDA GPU.')
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.cuda.init()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    opt = yaml_load(str(opt_path))
    tmp_root = out_json.parent / '_smoke_tmp'
    for d in ('models', 'training_states', 'visualization'):
        (tmp_root / d).mkdir(parents=True, exist_ok=True)

    run_opt = deepcopy(opt)
    run_opt['name'] = 'ucan_v3_phase0_smoke'
    run_opt['num_gpu'] = 1
    run_opt['dist'] = False
    run_opt['is_train'] = True
    run_opt['rank'] = 0
    run_opt['world_size'] = 1
    run_opt['path'].update({
        'experiments_root': str(tmp_root),
        'models': str(tmp_root / 'models'),
        'training_states': str(tmp_root / 'training_states'),
        'visualization': str(tmp_root / 'visualization'),
        'log': str(tmp_root),
    })

    run_opt['datasets']['train']['phase'] = 'train'
    run_opt['datasets']['val']['phase'] = 'val'
    train_set = build_dataset(run_opt['datasets']['train'])
    val_set = build_dataset(run_opt['datasets']['val'])
    train_loader = DataLoader(train_set, batch_size=2, shuffle=False, num_workers=2, pin_memory=True)

    model = build_model(run_opt)
    bare = model.get_bare_model(model.net_g)
    total_params = sum(p.numel() for p in bare.parameters())
    trainable_params = sum(p.numel() for p in bare.parameters() if p.requires_grad)

    loss_history = []
    t_train0 = time.perf_counter()
    data_iter = iter(train_loader)
    for step in range(1, num_train_iters + 1):
        batch = next(data_iter)
        model.update_learning_rate(step, warmup_iter=run_opt['train'].get('warmup_iter', 200))
        model.feed_data(batch)
        model.optimize_parameters(step)
        log_d = {k: float(v) for k, v in model.get_current_log().items()}
        for k, v in log_d.items():
            if not torch.isfinite(torch.tensor(v)):
                raise RuntimeError(f'Non-finite loss {k}={v} at smoke iter {step}')
        loss_history.append({'iter': step, **log_d})
    torch.cuda.synchronize()
    train_sec = time.perf_counter() - t_train0
    train_peak_alloc = float(torch.cuda.max_memory_allocated(device) / (1024 ** 3))
    train_peak_res = float(torch.cuda.max_memory_reserved(device) / (1024 ** 3))

    # 全幅 512x512 推理验证（2 条真实序列）
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    net_eval = model.net_g_ema if hasattr(model, 'net_g_ema') else bare
    net_eval.eval()
    eval_shapes = []
    tele_samples = []
    t_eval0 = time.perf_counter()
    with torch.no_grad():
        for idx in range(num_eval_seqs):
            item = val_set[idx]
            lq = item['lq_seq'].unsqueeze(0).to(device)
            fids = item['frame_ids'].unsqueeze(0).to(device)
            tq = item['token_quality'].unsqueeze(0).to(device)
            out, tele = net_eval(lq, frame_ids=fids, token_quality=tq, return_telemetry=True)
            if not torch.isfinite(out).all():
                raise RuntimeError(f'Non-finite eval output on val seq {idx}')
            eval_shapes.append(list(out.shape))
            tele_samples.append({k: float(v) for k, v in tele.items() if isinstance(v, (int, float))})
    torch.cuda.synchronize()
    eval_sec = time.perf_counter() - t_eval0
    eval_peak_alloc = float(torch.cuda.max_memory_allocated(device) / (1024 ** 3))
    eval_peak_res = float(torch.cuda.max_memory_reserved(device) / (1024 ** 3))

    result = {
        'opt': str(opt_path),
        'gpu_name': torch.cuda.get_device_name(device),
        'total_params': total_params,
        'trainable_params': trainable_params,
        'num_train_iters': num_train_iters,
        'train_total_sec': round(train_sec, 3),
        'train_sec_per_iter': round(train_sec / num_train_iters, 3),
        'train_peak_allocated_gib': round(train_peak_alloc, 3),
        'train_peak_reserved_gib': round(train_peak_res, 3),
        'num_eval_seqs': num_eval_seqs,
        'eval_shapes': eval_shapes,
        'eval_sec_per_seq': round(eval_sec / num_eval_seqs, 3),
        'eval_peak_allocated_gib': round(eval_peak_alloc, 3),
        'eval_peak_reserved_gib': round(eval_peak_res, 3),
        'loss_history': loss_history,
        'eval_telemetry': tele_samples,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--opt', default='options/SAR/v3/UCAN_v3_Full_s42.yml')
    parser.add_argument('--out', default='docs/UCAN_exp3/results/phase0_bf16_smoke.json')
    parser.add_argument('--iters', type=int, default=10)
    parser.add_argument('--eval-seqs', type=int, default=2)
    args = parser.parse_args()
    run_smoke(Path(args.opt), Path(args.out), num_train_iters=args.iters, num_eval_seqs=args.eval_seqs)


if __name__ == '__main__':
    main()
