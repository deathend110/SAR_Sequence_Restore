"""Restormer 与 BasicVSRPPForSAR 基准模型接入单测。

验证内容：
1. Restormer（26.12M）在 FP32/BF16 下前向与 L1Loss 反向传播无 NaN，忽略 frame_ids 正常；
2. BasicVSRPPForSAR（~7.22M）加载 SpyNet 权重并在 FP32/BF16 及 use_checkpoint=False/True 下前向与反向无 NaN；
3. SARVideoBaselineModel 的 fix_flow_iters 冻结与解冻后 flow_lr_mul 线性爬坡逻辑严格生效；
4. eval_33_step32_128.infer_model_sequence 对 Restormer 与 BasicVSRPPForSAR（含 isolate_F16）输出有效。
"""

from __future__ import annotations

import copy
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from basicsr.archs import build_network
from basicsr.losses import build_loss
from basicsr.models import build_model
from scripts.eval_33_step32_128 import infer_model_sequence

SPYNET_PATH = 'experiments/pretrained_models/flownet/spynet_sintel_final-3d2a1287.pth'


def test_restormer() -> None:
    net = build_network(
        {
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
        }
    ).cuda()
    n_params = sum(p.numel() for p in net.parameters())
    assert 26_000_000 <= n_params <= 26_300_000, f'Unexpected Restormer params: {n_params}'

    cri = build_loss({'type': 'L1Loss', 'loss_weight': 1.0, 'reduction': 'mean'}).cuda()
    x = torch.rand(2, 1, 128, 128, device='cuda')
    gt = torch.rand(2, 1, 128, 128, device='cuda')
    fids = torch.tensor([0, 16], dtype=torch.long, device='cuda')

    for use_bf16 in (False, True):
        net.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
            out = net(x, frame_ids=fids)
        assert out.shape == (2, 1, 128, 128)
        loss = cri(out.float(), gt.float())
        assert torch.isfinite(loss), f'Non-finite loss for Restormer bf16={use_bf16}'
        loss.backward()
        for name, p in net.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and torch.isfinite(p.grad).all(), f'Bad grad on {name}'

    # 验证单帧推理包装
    net.eval()
    lq_seq = torch.rand(1, 33, 1, 128, 128, device='cuda')
    tq = torch.ones(1, 33, 4, 16, device='cuda')
    all_fids = torch.arange(33, dtype=torch.long, device='cuda').unsqueeze(0)
    with torch.no_grad():
        pred = infer_model_sequence(net, 'ucan_single', lq_seq, all_fids, tq)
    assert pred.shape == (33, 128, 128) and np.isfinite(pred).all()
    print(f'[PASS] Restormer: params={n_params:,d}, FP32/BF16 & eval_infer OK')


def test_basicvsrpp_arch() -> None:
    cri = build_loss({'type': 'CharbonnierLoss', 'loss_weight': 1.0, 'reduction': 'mean', 'eps': 1.0e-9}).cuda()
    x = torch.rand(1, 33, 1, 128, 128, device='cuda')
    gt = torch.rand(1, 33, 1, 128, 128, device='cuda')

    for use_ckpt in (False, True):
        net = build_network(
            {
                'type': 'BasicVSRPPForSAR',
                'in_chans': 1,
                'out_chans': 1,
                'mid_channels': 64,
                'num_blocks': 7,
                'max_residue_magnitude': 10,
                'deformable_groups': 16,
                'spynet_path': SPYNET_PATH,
                'cpu_cache_length': 100,
                'use_checkpoint': use_ckpt,
            }
        ).cuda()
        n_params = sum(p.numel() for p in net.parameters())
        assert 7_000_000 <= n_params <= 7_500_000, f'Unexpected BasicVSRPPForSAR params: {n_params}'

        for use_bf16 in (False, True):
            net.train()
            net.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                out = net(x)
            assert out.shape == (1, 33, 1, 128, 128)
            loss = cri(out.float(), gt.float())
            assert torch.isfinite(loss), f'Non-finite loss for BasicVSRPP ckpt={use_ckpt} bf16={use_bf16}'
            loss.backward()
            for name, p in net.named_parameters():
                if p.requires_grad:
                    assert p.grad is not None and torch.isfinite(p.grad).all(), f'Bad grad on {name}'

    # 验证序列推理包装（常规与 isolate_F16）
    net.eval()
    tq = torch.ones(1, 33, 4, 16, device='cuda')
    fids = torch.arange(33, dtype=torch.long, device='cuda').unsqueeze(0)
    with torch.no_grad():
        pred_full = infer_model_sequence(net, 'video_baseline', x, fids, tq, masked_source_frames=None)
        pred_iso = infer_model_sequence(
            net, 'video_baseline', x, fids, tq, masked_source_frames=[t for t in range(33) if t != 16]
        )
    assert pred_full.shape == (33, 128, 128) and np.isfinite(pred_full).all()
    assert pred_iso.shape == (33, 128, 128) and np.isfinite(pred_iso).all()
    print(f'[PASS] BasicVSRPPForSAR: params={n_params:,d}, ckpt=False/True, FP32/BF16 & eval_infer OK')


def test_sar_video_baseline_model_flow_control() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        opt = {
            'name': 'unit_test_basicvsrpp',
            'model_type': 'SARVideoBaselineModel',
            'scale': 1,
            'num_gpu': 1,
            'is_train': True,
            'dist': False,
            'manual_seed': 42,
            'num_frames': 5,
            'frame_height': 128,
            'frame_width': 128,
            'frame_step': 8,
            'grid_w': 16,
            'logic_length': 160.0,
            'valid_margin': 86.0,
            'aperture_length': 150.0,
            'h_intervals': [[0, 64], [96, 160]],
            'network_g': {
                'type': 'BasicVSRPPForSAR',
                'in_chans': 1,
                'out_chans': 1,
                'mid_channels': 16,
                'num_blocks': 2,
                'deformable_groups': 4,
                'spynet_path': SPYNET_PATH,
                'use_checkpoint': False,
            },
            'path': {
                'pretrain_network_g': None,
                'strict_load_g': True,
                'param_key_g': 'params',
                'resume_state': None,
                'experiments_root': tmpdir,
                'models': tmpdir,
                'training_states': tmpdir,
                'log': tmpdir,
                'visualization': tmpdir,
            },
            'train': {
                'total_iter': 6,
                'warmup_iter': -1,
                'ema_decay': 0.999,
                'ema_warmup': True,
                'amp_dtype': 'bf16',
                'grad_accum_steps': 1,
                'grad_clip_norm': 1.0,
                'fix_flow_iters': 2,
                'flow_warmup_iters': 2,
                'flow_lr_mul': 0.25,
                'optim_g': {'type': 'Adam', 'lr': 1.0e-4, 'weight_decay': 0, 'betas': [0.9, 0.99]},
                'scheduler': {
                    'type': 'CosineAnnealingRestartLR',
                    'periods': [6],
                    'restart_weights': [1],
                    'eta_min': 1.0e-7,
                },
                'pixel_opt': {'type': 'CharbonnierLoss', 'loss_weight': 1.0, 'reduction': 'mean', 'eps': 1.0e-9},
            },
            'val': {'use_bf16_val': True},
        }

        model = build_model(copy.deepcopy(opt))
        spynet_init = {
            k: v.detach().clone() for k, v in model.net_g.named_parameters() if k.startswith('spynet.')
        }
        main_init = {
            k: v.detach().clone() for k, v in model.net_g.named_parameters() if k.startswith('feat_extract.')
        }
        batch = {
            'lq_seq': torch.rand(1, 5, 1, 128, 128),
            'gt_seq': torch.rand(1, 5, 1, 128, 128),
            'frame_ids': torch.arange(5, dtype=torch.long).unsqueeze(0),
        }

        # iter 1-2：冻结 spynet 权重不变，主干正常更新
        for it in (1, 2):
            model.update_learning_rate(it, warmup_iter=-1)
            model.feed_data(batch)
            model.optimize_parameters(it)

        spynet_diff_frozen = max(
            float((v.detach() - spynet_init[k]).abs().max())
            for k, v in model.net_g.named_parameters()
            if k.startswith('spynet.')
        )
        main_diff_frozen = max(
            float((v.detach() - main_init[k]).abs().max())
            for k, v in model.net_g.named_parameters()
            if k.startswith('feat_extract.')
        )
        assert spynet_diff_frozen == 0.0, f'SpyNet changed during freeze: {spynet_diff_frozen}'
        assert main_diff_frozen > 0.0, 'Main backbone did not update during freeze'

        # iter 3-4：spynet 解冻并按 flow_lr_mul * ramp 线性爬坡后正常更新（含 eta_min=1e-7 精确核验）
        model.update_learning_rate(3, warmup_iter=-1)
        lrs_it3 = model.get_current_learning_rate()
        cos3 = 0.5 * (1.0 + math.cos(math.pi * 2.0 / 6.0))
        exp_main3 = 1.0e-7 + cos3 * (1.0e-4 - 1.0e-7)
        exp_flow3 = 0.5 * (1.0e-7 + cos3 * (2.5e-5 - 1.0e-7))
        assert abs(lrs_it3[1] - exp_main3) < 1e-10 and abs(lrs_it3[0] - exp_flow3) < 1e-10, (
            f'Unexpected LRs at iter 3: {lrs_it3} vs ({exp_flow3}, {exp_main3})'
        )
        model.feed_data(batch)
        model.optimize_parameters(3)

        model.update_learning_rate(4, warmup_iter=-1)
        lrs_it4 = model.get_current_learning_rate()
        cos4 = 0.5 * (1.0 + math.cos(math.pi * 3.0 / 6.0))
        exp_main4 = 1.0e-7 + cos4 * (1.0e-4 - 1.0e-7)
        exp_flow4 = 1.0 * (1.0e-7 + cos4 * (2.5e-5 - 1.0e-7))
        assert abs(lrs_it4[1] - exp_main4) < 1e-10 and abs(lrs_it4[0] - exp_flow4) < 1e-10, (
            f'Unexpected LRs at iter 4: {lrs_it4} vs ({exp_flow4}, {exp_main4})'
        )
        model.feed_data(batch)
        model.optimize_parameters(4)

        spynet_diff_unfrozen = max(
            float((v.detach() - spynet_init[k]).abs().max())
            for k, v in model.net_g.named_parameters()
            if k.startswith('spynet.')
        )
        assert spynet_diff_unfrozen > 0.0, 'SpyNet did not update after unfreeze'
    print('[PASS] SARVideoBaselineModel: fix_flow_iters freeze & flow_lr_mul ramp verified')


if __name__ == '__main__':
    assert torch.cuda.is_available(), 'CUDA is required'
    test_restormer()
    test_basicvsrpp_arch()
    test_sar_video_baseline_model_flow_control()
    print('ALL BASELINE UNIT TESTS PASSED.')
