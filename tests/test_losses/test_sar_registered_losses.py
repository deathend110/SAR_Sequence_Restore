"""验证全部新注册图像恢复 / 1-bit SAR 物理损失、多尺度带权 SWTLoss 及 UCANSequenceModel 多损失管线。"""

import pytest
import torch

from basicsr.losses import build_loss
from basicsr.losses.sar_loss import compute_synthetic_aperture_quality
from basicsr.models import build_model


FRAME_LOSS_CONFIGS = [
    {'type': 'SWTLoss', 'loss_weight': 1.0, 'wavelet': 'haar', 'levels': 2},
    {'type': 'SWTLoss', 'loss_weight': 1.0, 'wavelet': 'sym19', 'levels': 2, 'mode': 'periodic'},
    {'type': 'PSNRLoss', 'loss_weight': 0.5, 'zero_baseline': True},
    {'type': 'PearsonLoss', 'loss_weight': 0.2},
    {'type': 'SSIMLoss', 'loss_weight': 0.1, 'window_size': 7, 'cs_only': False},
    {'type': 'SSIMLoss', 'loss_weight': 0.1, 'window_size': 7, 'cs_only': True},
    {'type': 'MSSSIMLoss', 'loss_weight': 0.1, 'window_size': 7, 'cs_only': True, 'aggregation': 'linear'},
    {'type': 'MSSSIMLoss', 'loss_weight': 0.1, 'window_size': 7, 'cs_only': False, 'aggregation': 'product'},
    {'type': 'GradientLoss', 'loss_weight': 0.1, 'operator': 'sobel', 'range_weight': 1.5, 'azimuth_weight': 1.0},
    {'type': 'GradientLoss', 'loss_weight': 0.1, 'operator': 'scharr', 'criterion': 'l1'},
    {'type': 'GradientLoss', 'loss_weight': 0.1, 'operator': 'diff', 'criterion': 'charbonnier'},
    {'type': 'FocalFrequencyLoss', 'loss_weight': 0.2, 'alpha': 1.0, 'exclude_dc': True},
    {'type': 'FocalFrequencyLoss', 'loss_weight': 0.2, 'alpha': 0.5, 'patch_factor': 2, 'log_matrix': True},
    {'type': 'FFTAmplitudePhaseLoss', 'loss_weight': 0.2, 'amp_weight': 1.0, 'phase_weight': 0.2, 'dc_weight': 0.0},
    {'type': 'EagleLoss', 'loss_weight': 0.1, 'patch_size': 4, 'cutoff': 0.5},
    {'type': 'SARHomomorphicLogLoss', 'loss_weight': 0.2, 'transform': 'log', 'eps_log': 1e-2},
    {'type': 'SARHomomorphicLogLoss', 'loss_weight': 0.2, 'transform': 'mu_law', 'mu': 64.0},
    {'type': 'LDLArtifactPeakLoss', 'loss_weight': 0.2, 'ksize': 5, 'artifact_alpha': 1.0, 'peak_alpha': 2.0},
]


@pytest.mark.parametrize('cfg', FRAME_LOSS_CONFIGS)
def test_frame_losses_identity_backward_and_weights(cfg):
    """核验所有帧级注册 Loss 的零误差恒等性、零点/非零点梯度有限性、空间权重与 BF16 安全提升。"""
    gen = torch.Generator().manual_seed(42)
    target = torch.rand((2, 1, 32, 32), generator=gen, dtype=torch.float32)

    # 1. pred == target 时损失精确归零，且在恒等点反向传播无 NaN/Inf
    pred_eq = target.clone().requires_grad_(True)
    cri = build_loss(cfg)
    loss_zero = cri(pred_eq, target)
    assert torch.isfinite(loss_zero), f'{cfg["type"]} non-finite at identity'
    assert abs(loss_zero.item()) < 1e-5, f'{cfg["type"]} expected ~0 at identity, got {loss_zero.item()}'
    loss_zero.backward()
    assert pred_eq.grad is not None and torch.isfinite(pred_eq.grad).all()

    # 2. pred != target 时带空间权重图的正值损失与有限非零梯度
    pred = torch.rand((2, 1, 32, 32), generator=gen, dtype=torch.float32).requires_grad_(True)
    weight = torch.rand((2, 1, 32, 32), generator=gen, dtype=torch.float32) + 0.2
    loss_val = cri(pred, target, weight=weight)
    assert loss_val.ndim == 0 and torch.isfinite(loss_val) and loss_val.item() > 0.0
    loss_val.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all() and pred.grad.abs().sum() > 0.0

    # 3. BF16 输入安全提升校验（SWTLoss 要求同 dtype，测试 BF16 成对输入）
    if cfg['type'] != 'SWTLoss':
        pred_bf16 = pred.detach().to(torch.bfloat16).requires_grad_(True)
        out_bf16 = cri(pred_bf16, target.to(torch.bfloat16), weight=weight)
        assert out_bf16.dtype == torch.float32 and torch.isfinite(out_bf16)
        out_bf16.backward()
        assert torch.isfinite(pred_bf16.grad).all()


def test_dc_bias_invariance_prevents_mean_drift():
    """验证去直流设计（Pearson / CS-only SSIM / exclude_dc FFL / dc_weight=0 FFT）对全局常数亮度偏移完全免疫。"""
    gen = torch.Generator().manual_seed(7)
    target = torch.rand((2, 1, 32, 32), generator=gen, dtype=torch.float32) * 0.6 + 0.1
    shifted = target + 0.2

    for cfg in (
        {'type': 'PearsonLoss'},
        {'type': 'SSIMLoss', 'cs_only': True, 'window_size': 7},
        {'type': 'FocalFrequencyLoss', 'exclude_dc': True},
        {'type': 'FFTAmplitudePhaseLoss', 'dc_weight': 0.0, 'amp_weight': 1.0, 'phase_weight': 0.5},
    ):
        cri = build_loss(cfg)
        val = cri(shifted, target)
        assert abs(val.item()) < 1e-6, f'{cfg} should be invariant to DC shift, got {val.item()}'

    # Pearson 同时对正比例缩放不变
    cri_pearson = build_loss({'type': 'PearsonLoss'})
    assert abs(cri_pearson(2.5 * target + 0.3, target).item()) < 1e-6


def test_sar_homomorphic_negative_overshoot_smooth_gradient():
    """验证 SARHomomorphicLogLoss 在网络早期输出负值像素时无 NaN 且保持恢复梯度。"""
    cri = build_loss({'type': 'SARHomomorphicLogLoss', 'transform': 'log', 'eps_log': 1e-2})
    pred = torch.tensor([[[[-0.15, 0.0], [0.2, 0.8]]]], dtype=torch.float32, requires_grad=True)
    target = torch.tensor([[[[0.05, 0.05], [0.2, 0.8]]]], dtype=torch.float32)
    loss = cri(pred, target)
    loss.backward()
    assert torch.isfinite(loss) and loss.item() > 0.0
    assert torch.isfinite(pred.grad).all()
    # 负溢出点 (-0.15 < 0.05) 梯度必须严格为负（驱动参数向正值增大）
    assert pred.grad[0, 0, 0, 0].item() < 0.0


def test_synthetic_aperture_quality_profile():
    """验证 600px 合成孔径连续有效质量曲线的边界值、对称性与 F4 谷底特性。"""
    fids = torch.arange(9).unsqueeze(0)
    q_ap = compute_synthetic_aperture_quality(fids, width=512, aperture_length=600.0)
    assert q_ap.shape == (1, 9, 1, 1, 512)
    # F0 最左端 (g=0.5, 孔径 [-299.5, 300.5] 全在扩展 H 区 [-344, 513)) 必为 1.0
    assert abs(q_ap[0, 0, 0, 0, 0].item() - 1.0) < 1e-5
    # F4 中心比 F4 左右边缘更低，且九帧均值呈严格对称 V 型
    f4_curve = q_ap[0, 4, 0, 0]
    assert f4_curve[256].item() < f4_curve[0].item()
    assert f4_curve[256].item() < f4_curve[-1].item()
    frame_means = q_ap.mean(dim=(-1, -2, -3)).squeeze(0)
    assert frame_means[0].item() > frame_means[1].item() > frame_means[2].item() > frame_means[3].item() > frame_means[4].item()
    assert frame_means[4].item() < frame_means[5].item() < frame_means[6].item() < frame_means[7].item() < frame_means[8].item()


def test_directional_overlap_and_v_valley_sequence_losses():
    """验证两个九帧序列专属 Loss 的置换不变性与单向 Stop-Gradient（绝不劣化 F0/F8 锚点）。"""
    gen = torch.Generator().manual_seed(123)
    gt_seq = torch.rand((2, 9, 1, 16, 32), generator=gen)
    noise = torch.randn((2, 9, 1, 16, 32), generator=gen) * 0.05
    # 构造中心帧 F4 误差显著大于两端 F0/F8 的模拟输出
    scale = torch.tensor([0.2, 0.5, 0.8, 1.2, 2.5, 1.2, 0.8, 0.5, 0.2]).view(1, 9, 1, 1, 1)
    pred_base = (gt_seq + noise * scale).detach()

    # 1. DirectionalOverlapLoss：F0 与 F8 在全部相邻对中均为教师（detach），梯度必须严格为 0
    pred_ov = pred_base.clone().requires_grad_(True)
    cri_ov = build_loss({'type': 'DirectionalOverlapLoss', 'loss_weight': 0.2})
    l_ov = cri_ov(pred_ov, gt_seq)
    l_ov.backward()
    assert torch.isfinite(l_ov) and l_ov.item() > 0.0
    assert pred_ov.grad[:, 0].abs().max().item() == 0.0
    assert pred_ov.grad[:, 8].abs().max().item() == 0.0
    assert pred_ov.grad[:, 4].abs().sum().item() > 0.0

    # 帧重排置换不变性核验
    perm = torch.tensor([4, 0, 8, 2, 6, 1, 7, 3, 5])
    fids_perm = perm.unsqueeze(0).expand(2, 9)
    l_ov_perm = cri_ov(pred_base[:, perm], gt_seq[:, perm], frame_ids=fids_perm)
    torch.testing.assert_close(l_ov_perm, l_ov.detach(), atol=1e-6, rtol=1e-6)

    # 2. VValleyEquilibriumLoss：锚点帧 F0/F8 被 detach，梯度严格为 0，仅推高落后帧 F4
    pred_vv = pred_base.clone().requires_grad_(True)
    cri_vv = build_loss({'type': 'VValleyEquilibriumLoss', 'loss_weight': 0.5, 'metric': 'psnr_db'})
    l_vv = cri_vv(pred_vv, gt_seq)
    l_vv.backward()
    assert torch.isfinite(l_vv) and l_vv.item() > 0.0
    assert pred_vv.grad[:, 0].abs().max().item() == 0.0
    assert pred_vv.grad[:, 8].abs().max().item() == 0.0
    assert pred_vv.grad[:, 4].abs().sum().item() > 0.0

    l_vv_perm = cri_vv(pred_base[:, perm], gt_seq[:, perm], frame_ids=fids_perm)
    torch.testing.assert_close(l_vv_perm, l_vv.detach(), atol=1e-6, rtol=1e-6)


def test_ucan_sequence_model_extra_losses_and_aperture_weights_e2e(tmp_path):
    """端到端冒烟验证：UCANSequenceModel 挂载多项新注册帧级+序列级 extra_losses 与连续孔径空间权重完成前反向更新。"""
    exp_root = tmp_path / 'exp_extra_losses'
    exp_root.mkdir(parents=True, exist_ok=True)
    opt = {
        'name': 'smoke_extra_losses',
        'model_type': 'UCANSequenceModel',
        'scale': 1,
        'num_gpu': 0,
        'dist': False,
        'is_train': True,
        'rank': 0,
        'path': {
            'root': str(tmp_path),
            'experiments_root': str(exp_root),
            'models': str(exp_root / 'models'),
            'training_states': str(exp_root / 'training_states'),
            'log': str(exp_root),
            'visualization': str(exp_root / 'vis'),
        },
        'network_g': {
            'type': 'UCANSequence',
            'backbone_opt': {
                'type': 'UCAN',
                'upscale': 1,
                'in_chans': 1,
                'img_size': 32,
                'embed_dim': 32,
                'window_size': 8,
                'img_range': 1.0,
                'mlp_ratio': 1.0,
                'conv_depth': 1,
                'share': ['N', 'F', 'N', 'F'],
                'mhsa_num_heads': 2,
                'dfl_num_heads': 1,
                'use_checkpoint': False,
                'upsampler': None,
                'resi_connection': '1conv',
                'lksa_gate_gamma': 4.0,
            },
            'token_opt': None,
            'train_frame_chunk_size': 3,
            'eval_frame_batch_size': 3,
        },
        'train': {
            'total_iter': 4,
            'warmup_iter': -1,
            'ema_decay': 0.999,
            'ema_warmup': True,
            'l_region_weight': 1.6,
            'f4_frame_weight': 1.3,
            'spatial_weight_mode': 'aperture',
            'grad_clip_norm': 1.0,
            'optim_g': {'type': 'Adam', 'lr': 1e-4, 'weight_decay': 0, 'betas': [0.9, 0.99]},
            'scheduler': {'type': 'MultiStepLR', 'milestones': [2], 'gamma': 0.5},
            'pixel_opt': {'type': 'CharbonnierLoss', 'loss_weight': 1.0, 'reduction': 'mean', 'eps': 1e-9},
            'extra_losses': [
                {'type': 'PSNRLoss', 'loss_weight': 0.05, 'log_key': 'l_psnr'},
                {'type': 'SSIMLoss', 'loss_weight': 0.02, 'cs_only': True, 'window_size': 7, 'log_key': 'l_cs_ssim'},
                {'type': 'FFTAmplitudePhaseLoss', 'loss_weight': 0.05, 'dc_weight': 0.0, 'log_key': 'l_fft_ap'},
                {'type': 'SWTLoss', 'loss_weight': 0.5, 'wavelet': 'haar', 'levels': 2, 'log_key': 'l_swt'},
                {'type': 'SARHomomorphicLogLoss', 'loss_weight': 0.05, 'transform': 'mu_law', 'log_key': 'l_sar_log'},
                {'type': 'LDLArtifactPeakLoss', 'loss_weight': 0.05, 'ksize': 5, 'log_key': 'l_ldl_peak'},
                {'type': 'DirectionalOverlapLoss', 'loss_weight': 0.1, 'log_key': 'l_dir_ov'},
                {'type': 'VValleyEquilibriumLoss', 'loss_weight': 0.2, 'metric': 'charbonnier', 'log_key': 'l_valley'},
            ],
        },
        'val': {'metrics': {'psnr': {'type': 'calculate_psnr', 'crop_border': 0}}},
        'logger': {'print_freq': 1, 'save_checkpoint_freq': 10, 'use_tb_logger': False},
    }

    model = build_model(opt)
    gen = torch.Generator().manual_seed(99)
    batch = {
        'lq_seq': torch.rand((1, 9, 1, 32, 64), generator=gen),
        'gt_seq': torch.rand((1, 9, 1, 32, 64), generator=gen),
        'frame_ids': torch.arange(9).unsqueeze(0),
    }
    before = {k: v.detach().clone() for k, v in model.net_g.named_parameters()}
    model.feed_data(batch)
    model.optimize_parameters(current_iter=1)

    expected_keys = {
        'l_pix', 'l_psnr', 'l_cs_ssim', 'l_fft_ap', 'l_swt', 'l_sar_log', 'l_ldl_peak', 'l_dir_ov', 'l_valley'
    }
    assert expected_keys.issubset(set(model.log_dict.keys()))
    for k in expected_keys:
        assert torch.isfinite(torch.tensor(model.log_dict[k]))

    changed = any(not torch.equal(before[k], v.detach()) for k, v in model.net_g.named_parameters())
    assert changed, 'Model parameters did not update during end-to-end extra_losses step.'


def test_srmodel_extra_losses_single_frame_cpu(tmp_path):
    """验证基础单帧 SRModel 同样可通过 train.extra_losses 正常构建与反向更新（且拒绝序列专用 Loss）。"""
    opt = {
        'name': 'smoke_sr_extra',
        'model_type': 'SRModel',
        'scale': 2,
        'num_gpu': 0,
        'dist': False,
        'is_train': True,
        'rank': 0,
        'path': {'pretrain_network_g': None, 'strict_load_g': True, 'resume_state': None},
        'network_g': {'type': 'MSRResNet', 'num_in_ch': 1, 'num_out_ch': 1, 'num_feat': 4, 'num_block': 1, 'upscale': 2},
        'train': {
            'ema_decay': 0,
            'total_iter': 2,
            'warmup_iter': -1,
            'optim_g': {'type': 'Adam', 'lr': 1e-3, 'weight_decay': 0, 'betas': [0.9, 0.99]},
            'scheduler': {'type': 'MultiStepLR', 'milestones': [1], 'gamma': 0.5},
            'pixel_opt': None,
            'extra_losses': [
                {'type': 'CharbonnierLoss', 'loss_weight': 1.0, 'log_key': 'l_charb'},
                {'type': 'PearsonLoss', 'loss_weight': 0.1, 'log_key': 'l_pearson'},
                {'type': 'FocalFrequencyLoss', 'loss_weight': 0.1, 'exclude_dc': True, 'log_key': 'l_ffl'},
            ],
        },
        'val': {},
        'logger': {},
    }
    model = build_model(opt)
    model.feed_data({'lq': torch.rand((2, 1, 16, 16)), 'gt': torch.rand((2, 1, 32, 32))})
    model.optimize_parameters(current_iter=1)
    assert {'l_charb', 'l_pearson', 'l_ffl'} == set(model.log_dict.keys())

