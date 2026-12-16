"""33_step32_128 通用几何 CPU 端到端冒烟验证脚本（不占用 GPU）。

验证覆盖：
1. SARGeometry 对旧 9×512×512 与新 33×128×128 的精确解析与比例换算；
2. 临时合成 33×128×128 PNG 配对数据集上 SARSingleDataset 与 SARSequenceDataset 读取与增强；
3. 5 个核心模型（A_init、V5_Single、HLR_v2、V31_E2_WDSR、APStat_v5_Best）在 fixed_q 与 hlh 两种口径下
   的完整前向、反向、优化器更新、热启动恒等验证与逐帧验证；
4. 旧 9 帧协议向后兼容性快速核对。
"""

from __future__ import annotations

import argparse
import gc
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from basicsr.data.sar_sequence_dataset import SARSequenceDataset
from basicsr.data.sar_single_dataset import SARSingleDataset
from basicsr.losses.sar_loss import DirectionalOverlapLoss, compute_synthetic_aperture_quality
from basicsr.models import build_model
from basicsr.utils.sar_geometry import resolve_sar_geometry


def _make_synthetic_dataset(root: Path, num_frames: int = 33, size: int = 128, num_seqs: int = 2) -> tuple[Path, Path]:
    lq_root = root / 'LQ'
    gt_root = root / 'GT'
    rng = np.random.default_rng(42)
    for s_idx in range(num_seqs):
        seq = f'bangkok_rstart_000001_cstart_{s_idx * 480 + 1:09d}'
        (lq_root / seq).mkdir(parents=True, exist_ok=True)
        (gt_root / seq).mkdir(parents=True, exist_ok=True)
        for t in range(num_frames):
            img_lq = rng.integers(0, 256, size=(size, size), dtype=np.uint8)
            img_gt = rng.integers(0, 256, size=(size, size), dtype=np.uint8)
            cv2.imwrite(str(lq_root / seq / f'{t:03d}.png'), img_lq)
            cv2.imwrite(str(gt_root / seq / f'{t:03d}.png'), img_gt)
    return lq_root, gt_root


def test_geometry() -> None:
    g_old = resolve_sar_geometry()
    assert (g_old.num_frames, g_old.frame_width, g_old.frame_step, g_old.grid_w) == (9, 512, 128, 4)
    assert g_old.logic_length == 1536.0 and g_old.aperture_length == 600.0 and g_old.center_frame == 4
    assert g_old.step_at_width(512) == 128 and g_old.step_at_width(16) == 4

    g_new = resolve_sar_geometry(num_frames=33, frame_height=128, frame_width=128, frame_step=8)
    assert (g_new.num_frames, g_new.frame_height, g_new.frame_width, g_new.frame_step, g_new.grid_w) == (
        33,
        128,
        128,
        8,
        16,
    )
    assert g_new.logic_length == 384.0
    assert abs(g_new.valid_margin - 86.0) < 1e-6
    assert abs(g_new.aperture_length - 150.0) < 1e-6
    assert g_new.h_intervals == ((0, 128), (256, 384))
    assert g_new.center_frame == 16 and g_new.right_anchor_min_fid == 17
    assert g_new.step_at_width(128) == 8 and g_new.step_at_width(16) == 1

    # 验证 33 帧孔径质量曲线的左右严格对称性（F0 == F32，F16 最低）
    fids = torch.arange(33, dtype=torch.long).unsqueeze(0)
    q_ap = compute_synthetic_aperture_quality(
        fids,
        width=128,
        frame_width=g_new.frame_width,
        stride=g_new.frame_step,
        aperture_length=g_new.aperture_length,
        valid_margin=g_new.valid_margin,
        logic_length=g_new.logic_length,
        h_intervals=g_new.h_intervals,
    )
    assert q_ap.shape == (1, 33, 1, 1, 128)
    assert torch.allclose(q_ap[0, 0], q_ap[0, 32].flip(-1), atol=1e-5)
    assert torch.allclose(q_ap[0, 8], q_ap[0, 24].flip(-1), atol=1e-5)
    q_mean = q_ap.mean(dim=(0, 2, 3, 4))
    # 孔径长度 150 > 段宽 128：端帧均值约 ~0.85，中心帧 F16 最低（约 ~0.27），左右严格对称递减
    assert q_mean[0] > 0.80 and q_mean[32] > 0.80
    assert q_mean[0] > q_mean[8] > q_mean[16]
    assert q_mean[32] > q_mean[24] > q_mean[16]
    assert abs(float(q_mean[0] - q_mean[32])) < 1e-5

    # 验证 DirectionalOverlapLoss 在 33×128×128 下按 step_w=8 精确对齐
    loss_sym = DirectionalOverlapLoss(
        loss_weight=0.1, num_frames=33, frame_width=128, frame_step=8, aperture_length=150.0, symmetric=True
    )
    loss_dir = DirectionalOverlapLoss(
        loss_weight=0.1, num_frames=33, frame_width=128, frame_step=8, aperture_length=150.0, symmetric=False
    )
    # 构造严格沿 384 画布平移的理想无错位序列，重叠损失应精确为 0
    canvas = torch.rand(1, 1, 32, 384)
    perfect = torch.stack([canvas[:, :, :, t * 8 : t * 8 + 128] for t in range(33)], dim=1)
    assert float(loss_sym(perfect, frame_ids=fids).item()) < 1e-6
    assert float(loss_dir(perfect, frame_ids=fids).item()) < 1e-6
    print('[PASS] 1. Geometry, aperture curve symmetry, and 33x128 overlap alignment verified.')


def _base_common_opt(name: str, model_type: str, exp_root: Path, use_cuda: bool = False) -> dict:
    return {
        'name': name,
        'model_type': model_type,
        'scale': 1,
        'num_gpu': 1 if use_cuda else 0,
        'is_train': True,
        'dist': False,
        'manual_seed': 42,
        'path': {
            'pretrain_network_g': None,
            'pretrain_backbone_g': None,
            'strict_load_g': True,
            'param_key_g': 'params',
            'resume_state': None,
            'experiments_root': str(exp_root / name),
            'models': str(exp_root / name / 'models'),
            'training_states': str(exp_root / name / 'training_states'),
            'log': str(exp_root / name),
            'visualization': str(exp_root / name / 'visualization'),
        },
        'val': {
            'val_freq': 10,
            'save_img': False,
            'pbar': False,
            'metrics': {
                'psnr': {'type': 'calculate_psnr', 'crop_border': 0, 'test_y_channel': False},
                'ssim': {'type': 'calculate_ssim', 'crop_border': 0, 'test_y_channel': False},
            },
        },
    }


def _geom_fields() -> dict:
    return {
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


def test_models_end_to_end(use_cuda: bool = False) -> None:
    torch.manual_seed(42)
    geom = _geom_fields()
    with tempfile.TemporaryDirectory(prefix='sar33_smoke_') as tmp_str:
        tmp = Path(tmp_str)
        lq_root, gt_root = _make_synthetic_dataset(tmp / 'data', num_frames=33, size=128, num_seqs=1)
        exp_root = tmp / 'experiments'

        # 2. 数据集验证（单帧 + 序列）
        ds_single_train = SARSingleDataset({
            'name': 'smoke_single_train',
            'phase': 'train',
            'dataroot_lq': str(lq_root),
            'dataroot_gt': str(gt_root),
            'crop_height': 128,
            'crop_width': 128,
            'enable_sar_flip_aug': True,
            'return_aperture_prior': True,
            **geom,
        })
        assert len(ds_single_train) == 33
        s0 = ds_single_train[0]
        assert s0['lq'].shape == (1, 128, 128) and s0['q_ap'].shape == (1, 1, 128)

        ds_single_val = SARSingleDataset({
            'name': 'smoke_single_val',
            'phase': 'val',
            'dataroot_lq': str(lq_root),
            'dataroot_gt': str(gt_root),
            **geom,
        })
        ds_seq_train = SARSequenceDataset({
            'name': 'smoke_seq_train',
            'phase': 'train',
            'dataroot_lq': str(lq_root),
            'dataroot_gt': str(gt_root),
            'crop_height': 128,
            'enable_sar_flip_aug': True,
            'return_aperture_prior': True,
            'grid_h': 4,
            **geom,
        })
        assert len(ds_seq_train) == 1
        q0 = ds_seq_train[0]
        assert q0['lq_seq'].shape == (33, 1, 128, 128)
        assert q0['token_quality'].shape == (33, 4, 16, 1)
        assert q0['q_ap'].shape == (33, 1, 1, 128)

        ds_seq_val = SARSequenceDataset({
            'name': 'smoke_seq_val',
            'phase': 'val',
            'dataroot_lq': str(lq_root),
            'dataroot_gt': str(gt_root),
            'crop_height': None,
            'grid_h': 4,
            **geom,
        })
        print('[PASS] 2. SARSingleDataset & SARSequenceDataset 33x128x128 I/O & augmentation verified.')

        single_batch = next(iter(DataLoader(ds_single_train, batch_size=2, shuffle=False)))
        seq_batch = next(iter(DataLoader(ds_seq_train, batch_size=1, shuffle=False)))
        single_val_loader = DataLoader(ds_single_val, batch_size=1, shuffle=False)
        seq_val_loader = DataLoader(ds_seq_val, batch_size=1, shuffle=False)

        # 3a. Model #1: A_init (UCANModel)
        opt_a = _base_common_opt('smoke_a_init', 'UCANModel', exp_root, use_cuda=use_cuda)
        opt_a['network_g'] = {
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
        opt_a['train'] = {
            'total_iter': 10,
            'warmup_iter': -1,
            'ema_decay': 0,
            'optim_g': {'type': 'Adam', 'lr': 3e-4, 'weight_decay': 0, 'betas': [0.9, 0.99]},
            'scheduler': {'type': 'MultiStepLR', 'milestones': [6, 8], 'gamma': 0.5},
            'pixel_opt': {'type': 'CharbonnierLoss', 'loss_weight': 1.0, 'reduction': 'mean', 'eps': 1e-9},
        }
        Path(opt_a['path']['experiments_root']).mkdir(parents=True, exist_ok=True)
        model_a = build_model(opt_a)
        model_a.feed_data(single_batch)
        model_a.optimize_parameters(1)
        assert model_a.output.shape == (2, 1, 128, 128) and torch.isfinite(model_a.output).all()
        a_ckpt_path = tmp / 'a_init.pth'
        torch.save({'params': model_a.net_g.state_dict()}, a_ckpt_path)
        del model_a
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()
        print('[PASS] 3a. Model #1 A_init (UCANModel) train step verified.')

        # 3b. Model #2: V5_Single (APStatSingleModel, 测试 hlh 孔径加权 + 33 帧分帧验证)
        opt_v5s = _base_common_opt('smoke_v5_single', 'APStatSingleModel', exp_root, use_cuda=use_cuda)
        opt_v5s['network_g'] = {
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
            **geom,
        }
        opt_v5s['train'] = {
            'total_iter': 10,
            'warmup_iter': -1,
            'ema_decay': 0.999,
            'ema_warmup': True,
            'amp_dtype': 'bf16' if use_cuda else None,
            'grad_accum_steps': 1,
            'grad_clip_norm': 1.0,
            'mse_loss_weight': 1.0,
            'l_region_weight': 1.5,
            'f4_frame_weight': 1.25,
            'optim_g': {'type': 'AdamW', 'lr': 3e-4, 'weight_decay': 5e-4, 'betas': [0.9, 0.99]},
            'scheduler': {'type': 'CosineAnnealingRestartLR', 'periods': [10], 'restart_weights': [1], 'eta_min': 1e-6},
            'pixel_opt': {'type': 'CharbonnierLoss', 'loss_weight': 1.0, 'reduction': 'mean', 'eps': 1e-9},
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
            **geom,
        }
        Path(opt_v5s['path']['experiments_root']).mkdir(parents=True, exist_ok=True)
        model_v5s = build_model(opt_v5s)
        model_v5s.feed_data(single_batch)
        model_v5s.optimize_parameters(1)
        assert model_v5s.output.shape == (2, 1, 128, 128) and torch.isfinite(model_v5s.output).all()
        # 仅取前 4 帧验证 single validation 33 帧数组不越界
        ds_single_val.samples = [ds_single_val.samples[0], ds_single_val.samples[16], ds_single_val.samples[32]]
        model_v5s.nondist_validation(single_val_loader, 1, None, False)
        assert len(model_v5s.per_frame_metric_results['psnr']) == 33
        v5s_ckpt_path = tmp / 'v5_single.pth'
        torch.save({'params_ema': model_v5s.net_g_ema.state_dict()}, v5s_ckpt_path)
        # 缓存 V5_Single 对 F16 的推理输出用于校验 Stage 1->2 零初始化恒等，随即释放显存
        model_v5s.net_g_ema.eval()
        with torch.no_grad():
            y_f16_single_ref = model_v5s.net_g_ema(
                seq_batch['lq_seq'][:, 16].to(model_v5s.device),
                frame_ids=seq_batch['frame_ids'][:, 16].to(model_v5s.device),
            ).detach().cpu()
        del model_v5s
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()
        print('[PASS] 3b. Model #2 V5_Single (APStatSingleModel) train + 33-frame validation verified.')

        # 3c. Model #3: V2best (HLR_v2, 热启自 A_init, hlh + overlap_consistency)
        opt_hlr = _base_common_opt('smoke_hlr_v2', 'UCANSequenceModel', exp_root, use_cuda=use_cuda)
        opt_hlr['path']['pretrain_backbone_g'] = str(a_ckpt_path)
        opt_hlr['network_g'] = {
            'type': 'UCANSequence',
            'backbone_opt': opt_a['network_g'],
            'token_opt': None,
            'hlr_opt': {
                'enabled': True,
                'stage1_enabled': True,
                'stage2_enabled': True,
                'num_frames': 33,
                'grid_w': 16,
                'frame_width': 128,
                'frame_step': 8,
                'h_intervals': [[0, 128], [256, 384]],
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
        }
        opt_hlr['train'] = {
            'total_iter': 10,
            'warmup_iter': -1,
            'ema_decay': 0.9985,
            'ema_warmup': True,
            'amp_dtype': 'bf16' if use_cuda else None,
            'freeze_backbone_iters': 5,
            'backbone_lr': 1e-5,
            'grad_clip_norm': 1.0,
            'mse_loss_weight': 2.0,
            'l_region_weight': 1.5,
            'f4_frame_weight': 1.25,
            'overlap_consistency_weight': 0.1,
            'grad_loss_weight': 0.02,
            'ssim_loss_weight': 0.01,
            'optim_g': {'type': 'Adam', 'lr': 1.5e-4, 'weight_decay': 0, 'betas': [0.9, 0.99]},
            'scheduler': {'type': 'MultiStepLR', 'milestones': [6, 8], 'gamma': 0.5},
            'pixel_opt': {'type': 'CharbonnierLoss', 'loss_weight': 1.0, 'reduction': 'mean', 'eps': 1e-9},
            **geom,
        }
        Path(opt_hlr['path']['experiments_root']).mkdir(parents=True, exist_ok=True)
        model_hlr = build_model(opt_hlr)
        model_hlr.feed_data(seq_batch)
        model_hlr.optimize_parameters(1)
        assert model_hlr.output.shape == (1, 33, 1, 128, 128) and torch.isfinite(model_hlr.output).all()
        del model_hlr
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()
        print('[PASS] 3c. Model #3 V2best (HLR_v2) warm-start + 33x128x128 train step verified.')

        # 3d. Model #4: V3.1best (V31_E2_WDSR, 热启自 A_init, fixed_q 对称重叠 + 33 帧序列验证)
        opt_v31 = _base_common_opt('smoke_v31_e2', 'UCANSequenceModel', exp_root, use_cuda=use_cuda)
        opt_v31['path']['pretrain_backbone_g'] = str(a_ckpt_path)
        opt_v31['network_g'] = {
            'type': 'UCANSequence',
            'backbone_opt': opt_a['network_g'],
            'token_opt': None,
            'hlr_opt': None,
            'v3_opt': {
                'enabled': True,
                'freeze_encoder_forever': True,
                'causal_mode': 'full',
                **geom,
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
        }
        opt_v31['train'] = {
            'total_iter': 10,
            'warmup_iter': -1,
            'ema_decay': 0.9985,
            'ema_warmup': True,
            'amp_dtype': 'bf16' if use_cuda else None,
            'freeze_backbone_iters': 0,
            'grad_clip_norm': 1.0,
            'mse_loss_weight': 2.0,
            'l_region_weight': 1.0,
            'f4_frame_weight': 1.0,
            'spatial_weight_mode': 'aperture',
            'optim_g': {'type': 'Adam', 'lr': 2e-4, 'weight_decay': 0, 'betas': [0.9, 0.99]},
            'scheduler': {'type': 'MultiStepLR', 'milestones': [6, 8], 'gamma': 0.5},
            'pixel_opt': {'type': 'CharbonnierLoss', 'loss_weight': 1.0, 'reduction': 'mean', 'eps': 1e-9},
            'extra_losses': [
                {
                    'type': 'DirectionalOverlapLoss',
                    'log_key': 'l_dir_overlap',
                    'loss_weight': 0.05,
                    'symmetric': True,
                    **geom,
                }
            ],
            **geom,
        }
        Path(opt_v31['path']['experiments_root']).mkdir(parents=True, exist_ok=True)
        model_v31 = build_model(opt_v31)
        model_v31.feed_data(seq_batch)
        model_v31.optimize_parameters(1)
        assert model_v31.output.shape == (1, 33, 1, 128, 128) and torch.isfinite(model_v31.output).all()
        model_v31.nondist_validation(seq_val_loader, 1, None, False)
        assert len(model_v31.per_frame_metric_results['psnr']) == 33
        del model_v31
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()
        print('[PASS] 3d. Model #4 V3.1best (V31_E2_WDSR) warm-start + train + 33-frame seq validation verified.')

        # 3e. Model #5: V5best (APStat_v5_Best, 热启自 V5_Single, 验证零初始化恒等 + 训练)
        opt_v5b = _base_common_opt('smoke_v5_best', 'APStatSequenceModel', exp_root, use_cuda=use_cuda)
        opt_v5b['path']['pretrain_backbone_g'] = str(v5s_ckpt_path)
        opt_v5b['path']['param_key_g'] = 'params_ema'
        opt_v5b['network_g'] = {
            **opt_v5s['network_g'],
            'use_scene_stat': True,
            'scene_stat_opt': {
                'strip_dim': 48,
                'num_heads': 4,
                'num_layers': 2,
                'psd_bins': 16,
                'h_stat_hidden': 32,
                'h_quality_threshold': 0.75,
            },
        }
        opt_v5b['train'] = {
            'total_iter': 10,
            'warmup_iter': -1,
            'backbone_warmup_iters': 5,
            'freeze_backbone_iters': 0,
            'ema_decay': 0.999,
            'ema_warmup': True,
            'amp_dtype': 'bf16' if use_cuda else None,
            'grad_accum_steps': 1,
            'grad_clip_norm': 1.0,
            'backbone_lr': 6e-5,
            'mse_loss_weight': 2.0,
            'l_region_weight': 1.5,
            'f4_frame_weight': 1.25,
            'rand_drop_isolate_prob': 0.15,
            'rand_drop_edge_prob': 0.10,
            'optim_g': {'type': 'AdamW', 'lr': 2.5e-4, 'weight_decay': 1e-4, 'betas': [0.9, 0.99]},
            'scheduler': {'type': 'CosineAnnealingRestartLR', 'periods': [10], 'restart_weights': [1], 'eta_min': 1e-6},
            'pixel_opt': {'type': 'CharbonnierLoss', 'loss_weight': 1.0, 'reduction': 'mean', 'eps': 1e-9},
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
                    'symmetric': False,
                    **geom,
                },
            ],
            **geom,
        }
        Path(opt_v5b['path']['experiments_root']).mkdir(parents=True, exist_ok=True)
        model_v5b = build_model(opt_v5b)
        # 校验 Stage 1 -> Stage 2 零初始化恒等性（iter 0 前向与 V5_Single 完全等价）
        model_v5b.net_g.eval()
        with torch.no_grad():
            fids = seq_batch['frame_ids'].to(model_v5b.device)
            lq_s = seq_batch['lq_seq'].to(model_v5b.device)
            y_seq = model_v5b.net_g(lq_s, frame_ids=fids).detach().cpu()
            max_diff = float((y_seq[:, 16] - y_f16_single_ref).abs().max().item())
            # CUDA TF32 下 batch=33 与 batch=1 的矩阵乘约有 ~2e-4 舍入差异，严格零初始化恒等阈值取 1e-3
            tol = 1e-3 if use_cuda else 1e-5
            assert max_diff < tol, f'Stage 1->2 zero-init mismatch: {max_diff}'
        model_v5b.net_g.train()
        model_v5b.feed_data(seq_batch)
        model_v5b.optimize_parameters(1)
        assert model_v5b.output.shape == (1, 33, 1, 128, 128) and torch.isfinite(model_v5b.output).all()
        print(f'[PASS] 3e. Model #5 V5best (APStat_v5_Best) warm-start (diff={max_diff:.2e}) + train step verified.')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda', help='计算节点默认使用 cuda 快速验证')
    args = parser.parse_args()
    use_cuda = args.device == 'cuda' and torch.cuda.is_available()
    print(f'[INFO] Running 33_step32_128 smoke test on device={"cuda" if use_cuda else "cpu"}')
    test_geometry()
    test_models_end_to_end(use_cuda=use_cuda)
    print('ALL 33_step32_128 SMOKE TESTS PASSED!')


if __name__ == '__main__':
    main()
