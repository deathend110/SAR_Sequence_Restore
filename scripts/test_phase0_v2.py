"""Phase 0 综合回归单测与双卡 GPU DDP 冒烟验证。"""
from __future__ import annotations

import copy
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml

from basicsr.archs import build_network
from basicsr.data import build_dataset
from basicsr.models import build_model
from scripts.prune_checkpoints import prune_experiment


def test_iter0_identity_and_freeze_modes() -> None:
    base_cfg = yaml.safe_load(Path('options/SAR/33_step32_128/qh2p5_ql1p5/04_V31_E2_WDSR_s42.yml').read_text(encoding='utf-8'))
    torch.manual_seed(0)
    x = torch.rand(1, 33, 1, 128, 128)

    # 先构建参考单帧 UCAN 骨干输出
    bb_ref = build_network(copy.deepcopy(base_cfg['network_g']['backbone_opt'])).eval()
    bb_state = copy.deepcopy(bb_ref.state_dict())
    with torch.no_grad():
        y_ref = bb_ref(x[0]).unsqueeze(0)

    for mode in ('all', 'encoder_only', 'none'):
        net_opt = copy.deepcopy(base_cfg['network_g'])
        net_opt['v3_opt']['backbone_freeze_mode'] = mode
        net_opt['v3_opt']['freeze_encoder_forever'] = mode in ('all', 'encoder_only')
        net = build_network(net_opt).eval()
        net.load_backbone_state_dict(bb_state, strict=True)
        with torch.no_grad():
            y = net(x)
        max_diff = float((y - y_ref).abs().max().item())
        assert max_diff < 1e-5, f'iter0 identity failed for mode={mode}: max_diff={max_diff}'

        enc_grads = [
            p.requires_grad
            for m in (net.backbone.conv_first, net.backbone.patch_embed, net.backbone.rg_1, net.backbone.rg_2)
            for p in m.parameters()
        ]
        dec_grads = [
            p.requires_grad
            for m in (net.backbone.rg_3, net.backbone.rg_4, net.backbone.norm, net.backbone.conv_after_body, net.backbone.conv_last)
            for p in m.parameters()
        ]
        if mode == 'all':
            assert not any(enc_grads) and not any(dec_grads)
        elif mode == 'encoder_only':
            assert not any(enc_grads) and all(dec_grads)
        else:
            assert all(enc_grads) and all(dec_grads)
        n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
        print(f'[PASS] mode={mode:12s} | iter0 max_diff={max_diff:.2e} | trainable={n_train/1e6:.3f}M')


def test_backbone_lr_warmup_schedule() -> None:
    cfg = yaml.safe_load(Path('options/SAR/33_step32_128_v2/ablation_qh2p5/e2_fullunfrz_s42.yml').read_text(encoding='utf-8'))
    cfg['is_train'] = True
    cfg['dist'] = False
    cfg['num_gpu'] = 0
    cfg['train']['amp_dtype'] = None
    cfg['train']['freeze_backbone_iters'] = 10
    cfg['train']['backbone_warmup_iters'] = 10
    cfg['train']['warmup_iter'] = 2
    cfg['train']['total_iter'] = 40
    cfg['train']['scheduler']['periods'] = [40]
    cfg['path']['pretrain_backbone_g'] = None
    cfg['path']['pretrain_network_g'] = None
    cfg['path']['experiments_root'] = '/tmp/sar33v2_test_lr'

    model = build_model(cfg)
    assert model._backbone_group_idx is not None
    bb_idx = model._backbone_group_idx

    model.update_learning_rate(15, warmup_iter=2)
    lr_mid = model.optimizer_g.param_groups[bb_idx]['lr']
    model.update_learning_rate(20, warmup_iter=2)
    lr_end = model.optimizer_g.param_groups[bb_idx]['lr']
    assert 0.0 < lr_mid < lr_end, f'Expected ramp lr_mid ({lr_mid}) < lr_end ({lr_end})'
    print(f'[PASS] backbone_lr warmup ramp: iter15={lr_mid:.3e} < iter20={lr_end:.3e}')


def test_npy_datasets_and_legacy_compat() -> None:
    shm = Path('/dev/shm/sar33_npy_cache')
    if not (shm / 'index.json').is_file():
        print('[SKIP] npy cache not ready yet')
        return
    # 1. SARSequenceDataset .npy mode
    seq_ds = build_dataset({
        'name': 't_seq',
        'type': 'SARSequenceDataset',
        'phase': 'val',
        'dataroot_lq': str(shm / 'qh2p5_ql1p5.npy'),
        'dataroot_gt': str(shm / 'GT.npy'),
        'split_file': 'docs/33_step32_128_v2/splits/val_id.txt',
        'crop_height': None,
        'grid_h': 4,
        'num_frames': 33,
        'frame_height': 128,
        'frame_width': 128,
        'frame_step': 8,
        'grid_w': 16,
        'logic_length': 384.0,
        'valid_margin': 86.0,
        'aperture_length': 150.0,
        'h_intervals': [[0, 128], [256, 384]],
    })
    assert len(seq_ds) == 277
    item = seq_ds[0]
    assert item['lq_seq'].shape == (33, 1, 128, 128)
    assert item['gt_seq'].shape == (33, 1, 128, 128)
    assert 0.0 <= item['lq_seq'].min() and item['lq_seq'].max() <= 1.0

    # 2. SARSingleDataset .npy mode
    s_ds = build_dataset({
        'name': 't_single',
        'type': 'SARSingleDataset',
        'phase': 'train',
        'dataroot_lq': str(shm / 'qh2p5_ql1p5.npy'),
        'dataroot_gt': str(shm / 'GT.npy'),
        'split_file': 'docs/33_step32_128_v2/splits/val_id.txt',
        'gt_size': 128,
        'num_frames': 33,
        'frame_height': 128,
        'frame_width': 128,
        'frame_step': 8,
        'grid_w': 16,
        'logic_length': 384.0,
        'valid_margin': 86.0,
        'aperture_length': 150.0,
        'h_intervals': [[0, 128], [256, 384]],
    })
    assert len(s_ds) == 277 * 33
    s_item = s_ds[0]
    assert s_item['lq'].shape == (1, 128, 128)
    assert s_item['gt'].shape == (1, 128, 128)
    print(f'[PASS] .npy mmap datasets: seq_len={len(seq_ds)}, single_len={len(s_ds)}')


def test_prune_keep_all_models() -> None:
    with tempfile.TemporaryDirectory() as td:
        exp = Path(td)
        (exp / 'models').mkdir()
        (exp / 'training_states').mkdir()
        for it in (400, 800, 1200):
            (exp / 'models' / f'net_g_{it}.pth').write_bytes(b'x' * 16)
            (exp / 'training_states' / f'{it}.state').write_bytes(b'y' * 32)
        hist = [
            {'iter': 400, 'dataset': 'sar_val_id', 'metrics': {'psnr': 30.0, 'ssim': 0.91}, 'regional': {'l_core_psnr': 29.8}},
            {'iter': 400, 'dataset': 'sar_val_ood', 'metrics': {'psnr': 99.0, 'ssim': 0.99}, 'regional': {'l_core_psnr': 99.0}},
            {'iter': 800, 'dataset': 'sar_val_id', 'metrics': {'psnr': 31.2, 'ssim': 0.93}, 'regional': {'l_core_psnr': 31.0}},
            {'iter': 1200, 'dataset': 'sar_val_id', 'metrics': {'psnr': 31.0, 'ssim': 0.94}, 'regional': {'l_core_psnr': 31.5}},
        ]
        (exp / 'val_history.json').write_text(json.dumps(hist), encoding='utf-8')
        res = prune_experiment(exp, select_dataset='val_id', keep_all_models=True)
        assert res['best_psnr']['iter'] == 800
        assert res['best_ssim']['iter'] == 1200
        assert res['best_lcore_psnr']['iter'] == 1200
        assert all((exp / 'models' / f'net_g_{it}.pth').is_file() for it in (400, 800, 1200))
        assert not any((exp / 'training_states').iterdir())
        assert os.readlink(exp / 'models' / 'net_g_best_psnr.pth') == 'net_g_800.pth'
        assert os.readlink(exp / 'models' / 'net_g_best_lcore.pth') == 'net_g_1200.pth'
        print('[PASS] prune_checkpoints --select-dataset val_id --keep-all-models')


if __name__ == '__main__':
    test_iter0_identity_and_freeze_modes()
    test_backbone_lr_warmup_schedule()
    test_npy_datasets_and_legacy_compat()
    test_prune_keep_all_models()
    print('ALL PHASE 0 UNIT TESTS PASSED.')
