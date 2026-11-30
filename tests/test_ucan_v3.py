"""UCAN-v3 (UCAN-APWR) 完整单元测试套件（严格覆盖实验设计指导书 v3 第 5.1 节全部必过断言）。

覆盖项：
1. 恒等热启动等价断言（加载真实 A_init 权重，max(|UCAN_v3(x) - A_init(x)|) < 1e-6）；
2. 前段零梯度与参数预算断言（conv_first/rg_1/rg_2 .grad is None，M1/M2/M3 可训出口非零有限梯度，可训总量 < 550,000）；
3. 2D Haar DWT / iDWT 精确往返重构断言（H=128/512, W=512, max abs err < 1e-6）；
4. 极端屏蔽鲁棒性与因果隔离断言（mask_h_0_8 与 isolate_f4 有限无 NaN，且 isolate_f4 严格独立于外帧变化）；
5. 在线块因果 Causal_L1 零未来泄漏与 9 帧置换等变性断言（改 F6/F7/F8 对 F4 严格差值 == 0.0）；
6. Phase 1 阶梯配置（E0/E1/E2/E3）与 Phase 2 反证消融（Bilinear / SameRow+StepPrior）及 DDP static_graph 兼容测试。
"""

from copy import deepcopy
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from basicsr.archs import build_network
from basicsr.archs.ucan_v3_modules import haar_dwt2d, haar_idwt2d
from basicsr.data.sar_sequence_dataset import compute_grid_quality_tensor
from basicsr.models import build_model


@pytest.fixture(autouse=True)
def bounded_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def _backbone_opt() -> dict:
    return {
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


def _v3_full_opt(**overrides) -> dict:
    opt = {
        'enabled': True,
        'freeze_encoder_forever': True,
        'causal_mode': 'full',
        'aperture_length': 600.0,
        'dec_adapt_opt': {
            'enabled': True,
            'lora_rank': 8,
            'lora_scale': 4.0,
            'use_2d_rope': True,
            'use_sigmoid_gate': True,
            'tune_tail_conv': True,
        },
        'stage1_opt': {
            'enabled': True,
            'strip_dim': 96,
            'num_heads': 4,
            'num_layers': 2,
            'num_intensity_bins': 6,
            'freq_bins_y': 8,
            'freq_bins_x': 8,
            'enable_overlap_gate': True,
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
            'attn_temperature': 0.35,
            'use_diff_attn': True,
            'use_proto_bank': True,
            'num_protos': 64,
        },
    }
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(opt.get(k), dict):
            opt[k].update(v)
        else:
            opt[k] = v
    return opt


def _make_v3_net(v3_overrides: dict | None = None, train_chunk: int = 0, eval_chunk: int = 0) -> torch.nn.Module:
    v3_opt = _v3_full_opt(**(v3_overrides or {}))
    return build_network({
        'type': 'UCANSequence',
        'backbone_opt': _backbone_opt(),
        'token_opt': None,
        'hlr_opt': None,
        'v3_opt': v3_opt,
        'train_frame_chunk_size': train_chunk,
        'eval_frame_batch_size': eval_chunk,
    })


def _make_dummy_batch(batch_size: int = 1, height: int = 32, width: int = 128, seed: int = 7) -> dict:
    gen = torch.Generator().manual_seed(seed)
    return {
        'lq_seq': torch.rand(batch_size, 9, 1, height, width, generator=gen),
        'gt_seq': torch.rand(batch_size, 9, 1, height, width, generator=gen),
        'frame_ids': torch.arange(9, dtype=torch.long).unsqueeze(0).expand(batch_size, 9).clone(),
        'token_quality': compute_grid_quality_tensor(list(range(9)), 4, 4)
        .unsqueeze(0)
        .expand(batch_size, 9, 4, 4, 1)
        .clone(),
    }


def _activate_zero_init_branches(net: torch.nn.Module):
    """给零初始化残差/门控/LoRA 出口注入受控非零微扰，用于验证隔离、掩膜、因果与置换等变性质。"""
    with torch.no_grad():
        for name, param in net.named_parameters():
            if any(
                key in name
                for key in (
                    'lora_b',
                    '.eta',
                    'gate_proj.weight',
                    'bin_head',
                    'spec_out',
                    'out_proj',
                    'exit_proj',
                    'gate_conv',
                    'rel_frame_table',
                    'rel_ground_table',
                )
            ):
                param.normal_(0.0, 0.05)


def test_v3_identity_warm_start_exact_with_a_init():
    """断言 1：加载真实 A_init 权重初始化完整 UCAN-v3，[1, 9, 1, 128, 512] 输入与单帧 A_init 偏差 < 1e-6。"""
    torch.manual_seed(42)
    net_a = build_network({
        'type': 'UCANSequence',
        'backbone_opt': _backbone_opt(),
        'token_opt': None,
        'hlr_opt': None,
        'v3_opt': None,
        'eval_frame_batch_size': 1,
    })
    net_v3 = _make_v3_net(eval_chunk=1)

    a_init_path = Path('experiments/ucan_a_init_scene_v1/models/net_g_best_psnr.pth')
    if a_init_path.is_file():
        ckpt = torch.load(a_init_path, map_location='cpu', weights_only=True)
        state = ckpt.get('params', ckpt)
        net_a.load_backbone_state_dict(state, strict=True)
        net_v3.load_backbone_state_dict(state, strict=True)
    else:
        net_v3.backbone.load_state_dict(net_a.backbone.state_dict(), strict=True)

    net_a.eval()
    net_v3.eval()
    batch = _make_dummy_batch(batch_size=1, height=128, width=512, seed=42)
    with torch.no_grad():
        out_a = net_a(batch['lq_seq'], frame_ids=batch['frame_ids'], token_quality=batch['token_quality'])
        out_v3, tele = net_v3(
            batch['lq_seq'],
            frame_ids=batch['frame_ids'],
            token_quality=batch['token_quality'],
            return_telemetry=True,
        )

    max_diff = float((out_v3 - out_a).abs().max().item())
    assert max_diff < 1e-6, f'Identity warm start failed: max_diff={max_diff}'
    assert tele['v3_s1_histo_rms'] == pytest.approx(0.0, abs=1e-7)
    assert tele['v3_s1_spec_rms'] == pytest.approx(0.0, abs=1e-7)
    assert tele['v3_s2_wavelet_rms'] == pytest.approx(0.0, abs=1e-7)
    assert tele['v3_rope_mix'] == pytest.approx(0.0, abs=1e-7)


def test_v3_frozen_encoder_zero_grad_and_param_budget():
    """断言 2：前段 conv_first/rg_1/rg_2 零梯度，M1/M2/M3 可训出口非零有限梯度，总可训参数 < 550,000。"""
    torch.manual_seed(42)
    net = _make_v3_net(train_chunk=3, eval_chunk=1)
    net.train()

    bb_params = sum(p.numel() for p in net.backbone.parameters())
    trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in net.parameters())
    m1_params = sum(p.numel() for p in net.dec_adapt.parameters())
    m2_params = sum(p.numel() for p in net.stage1_v3.parameters())
    m3_params = sum(p.numel() for p in net.stage2_v3.parameters())
    assert bb_params == 683_817
    assert trainable_params < 550_000, (
        f'Trainable params exceeded 550k budget: {trainable_params} '
        f'(M1={m1_params}, M2={m2_params}, M3={m3_params}, total={total_params})'
    )

    batch = _make_dummy_batch(batch_size=1, height=32, width=128, seed=11)
    # 跑 2 步以打通全部零初始化链（第 1 步打开零出口，第 2 步全链上游均获非零梯度）
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=1e-3)
    for step in (1, 2):
        opt.zero_grad()
        out = net(batch['lq_seq'], frame_ids=batch['frame_ids'], token_quality=batch['token_quality'])
        loss = (out - batch['gt_seq']).pow(2).mean()
        loss.backward()
        # 永久冻结的前段与骨干主体必须绝对无梯度
        for mod_name in ('conv_first', 'patch_embed', 'rg_1', 'rg_2', 'rg_3', 'rg_4', 'norm'):
            mod = getattr(net.backbone, mod_name)
            for pname, p in mod.named_parameters():
                assert p.requires_grad is False, f'backbone.{mod_name}.{pname} should be frozen'
                assert p.grad is None, f'backbone.{mod_name}.{pname} unexpectedly received grad'
        if step == 1:
            # 第 1 步所有零初始化出口立即获得有限非零梯度
            for exit_name, p in net.named_parameters():
                if any(k in exit_name for k in ('lora_b', '.eta', 'gate_proj.weight', 'bin_head.weight', 'spec_out.weight', 'out_proj.weight', 'exit_proj.weight')):
                    assert p.grad is not None and torch.isfinite(p.grad).all()
                    assert float(p.grad.abs().max()) > 0.0, f'{exit_name} got zero grad at step 1'
        opt.step()

    # 第 2 步后检查全部可训参数梯度有限且非零
    dead = []
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None or not torch.isfinite(p.grad).all() or float(p.grad.abs().max()) == 0.0:
            dead.append(name)
    assert dead == [], f'Dead or non-finite trainable params at step 2: {dead}'


def test_haar_dwt2d_idwt2d_exact_reconstruction():
    """断言 3：2D Haar DWT / iDWT 对 H=128/512, W=512 往返重构最大绝对误差 < 1e-6 且能量严格守恒。"""
    torch.manual_seed(7)
    for h, w in ((128, 512), (512, 512)):
        x = torch.randn(1, 48, h, w)
        ll, lh, hl, hh = haar_dwt2d(x)
        assert ll.shape == (1, 48, h // 2, w // 2)
        assert lh.shape == ll.shape and hl.shape == ll.shape and hh.shape == ll.shape
        x_rec = haar_idwt2d(ll, lh, hl, hh)
        assert x_rec.shape == x.shape
        max_err = float((x_rec - x).abs().max().item())
        assert max_err < 1e-6, f'Haar DWT/iDWT err too large for {(h, w)}: {max_err}'
        energy_in = float(x.square().sum().item())
        energy_out = float((ll.square() + lh.square() + hl.square() + hh.square()).sum().item())
        assert energy_out == pytest.approx(energy_in, rel=1e-5)


def test_v3_extreme_masking_robustness_and_f4_isolation():
    """断言 4：mask_h_0_8 与 isolate_f4 有限无 NaN，mask_h_0_8 实质影响 F4，isolate_f4 下 F4 严格独立于外帧。"""
    torch.manual_seed(13)
    net = _make_v3_net(eval_chunk=0)
    _activate_zero_init_branches(net)
    net.eval()

    batch = _make_dummy_batch(batch_size=1, height=32, width=128, seed=19)
    masked_h08 = [0, 8]
    masked_all_others = [0, 1, 2, 3, 5, 6, 7, 8]

    with torch.no_grad():
        out_normal, tele_n = net(
            batch['lq_seq'],
            frame_ids=batch['frame_ids'],
            token_quality=batch['token_quality'],
            return_telemetry=True,
        )
        out_mask08 = net(
            batch['lq_seq'],
            frame_ids=batch['frame_ids'],
            token_quality=batch['token_quality'],
            masked_source_frames=masked_h08,
        )
        out_iso_base = net(
            batch['lq_seq'],
            frame_ids=batch['frame_ids'],
            token_quality=batch['token_quality'],
            masked_source_frames=masked_all_others,
        )

        # 剧烈篡改除 F4 以外的全部外帧像素
        lq_pert = batch['lq_seq'].clone()
        lq_pert[:, masked_all_others] = torch.rand_like(lq_pert[:, masked_all_others])
        out_iso_pert = net(
            lq_pert,
            frame_ids=batch['frame_ids'],
            token_quality=batch['token_quality'],
            masked_source_frames=masked_all_others,
        )

    assert torch.isfinite(out_normal).all()
    assert torch.isfinite(out_mask08).all()
    assert torch.isfinite(out_iso_base).all()
    assert torch.isfinite(out_iso_pert).all()
    assert tele_n['v3_s2_wavelet_rms'] > 0.0
    assert tele_n['v3_s2_l_gate_mean'] > tele_n['v3_s2_h_gate_mean']

    # 屏蔽 F0, F8 必须真实改变 F4 输出
    diff_mask08 = float((out_mask08[:, 4] - out_normal[:, 4]).abs().max().item())
    assert diff_mask08 > 1e-4, f'mask_h_0_8 did not meaningfully change F4: {diff_mask08}'

    # isolate_f4 下篡改全部其他帧，F4 输出必须严格不变
    diff_iso = float((out_iso_pert[:, 4] - out_iso_base[:, 4]).abs().max().item())
    assert diff_iso < 1e-5, f'isolate_f4 leaked external frames into F4: max_diff={diff_iso}'


def test_v3_causal_l1_zero_future_leakage_and_permutation_equivariance():
    """断言 5：Causal_L1 下改 F6/F7/F8 对 F4 输出差值严格等于 0.0，且双向/因果均满足严格 9 帧置换等变。"""
    torch.manual_seed(29)
    net_causal = _make_v3_net({'causal_mode': 'causal_l1'}, eval_chunk=0)
    _activate_zero_init_branches(net_causal)
    net_causal.eval()

    batch = _make_dummy_batch(batch_size=1, height=32, width=128, seed=31)
    with torch.no_grad():
        ref_out = net_causal(
            batch['lq_seq'], frame_ids=batch['frame_ids'], token_quality=batch['token_quality']
        )

        # 修改未来帧 F6, F7, F8：对 F0..F4（可见集 <= F5）差值严格为 0.0
        lq_fut = batch['lq_seq'].clone()
        lq_fut[:, 6:] = torch.rand_like(lq_fut[:, 6:])
        out_fut = net_causal(lq_fut, frame_ids=batch['frame_ids'], token_quality=batch['token_quality'])
        max_leak = float((out_fut[:, :5] - ref_out[:, :5]).abs().max().item())
        assert max_leak == 0.0, f'Causal_L1 leaked F6..F8 into F0..F4: max_leak={max_leak}'
        # 确认 F6..F8 本身确实发生了变化
        assert float((out_fut[:, 6:] - ref_out[:, 6:]).abs().max().item()) > 1e-4

        # 确认 F5（1 帧前瞻）与 F0（历史锚点）均真实影响 F4
        lq_f5 = batch['lq_seq'].clone()
        lq_f5[:, 5] = torch.rand_like(lq_f5[:, 5])
        out_f5 = net_causal(lq_f5, frame_ids=batch['frame_ids'], token_quality=batch['token_quality'])
        assert float((out_f5[:, 4] - ref_out[:, 4]).abs().max().item()) > 1e-5

        lq_f0 = batch['lq_seq'].clone()
        lq_f0[:, 0] = torch.rand_like(lq_f0[:, 0])
        out_f0 = net_causal(lq_f0, frame_ids=batch['frame_ids'], token_quality=batch['token_quality'])
        assert float((out_f0[:, 4] - ref_out[:, 4]).abs().max().item()) > 1e-4

        # 置换等变性检验（因果模式）
        perm = torch.tensor([4, 0, 8, 2, 6, 1, 7, 3, 5], dtype=torch.long)
        inv_perm = torch.argsort(perm)
        perm_out = net_causal(
            batch['lq_seq'][:, perm],
            frame_ids=batch['frame_ids'][:, perm],
            token_quality=batch['token_quality'][:, perm],
        )[:, inv_perm]
        assert torch.allclose(perm_out, ref_out, atol=1e-4)

    # 双向模式置换等变性检验
    net_full = _make_v3_net({'causal_mode': 'full'}, eval_chunk=0)
    _activate_zero_init_branches(net_full)
    net_full.eval()
    with torch.no_grad():
        ref_full = net_full(batch['lq_seq'], frame_ids=batch['frame_ids'], token_quality=batch['token_quality'])
        perm_full = net_full(
            batch['lq_seq'][:, perm],
            frame_ids=batch['frame_ids'][:, perm],
            token_quality=batch['token_quality'][:, perm],
        )[:, inv_perm]
        assert torch.allclose(perm_full, ref_full, atol=1e-4)


def test_v3_ablation_variants_and_e0_checkpoint_grad():
    """验证 Phase 1 阶梯变体（E0/E1/E2）与 Phase 2 反证变体（Bilinear / SameRow+StepPrior）均前后向畅通。"""
    torch.manual_seed(42)
    batch = _make_dummy_batch(batch_size=1, height=32, width=128, seed=5)
    variants = [
        # E0: 仅 DecAdapt（测试无 Stage1/2 时 train_frame_chunk_size=3 梯度仍穿透 checkpoint）
        {'stage1_opt': {'enabled': False}, 'stage2_opt': {'enabled': False}},
        # E1: DecAdapt + Stage1
        {'stage1_opt': {'enabled': True}, 'stage2_opt': {'enabled': False}},
        # E2: DecAdapt + Stage1 + Stage2(无原语库)
        {'stage2_opt': {'use_proto_bank': False}},
        # Phase 2: Bilinear 反证
        {'stage2_opt': {'use_bilinear_fallback': True}},
        # Phase 2: SameRow + StepPrior 反证
        {
            'stage1_opt': {'use_step_prior_linear_film': True},
            'stage2_opt': {'same_row_only': True},
        },
    ]
    for cfg in variants:
        net = _make_v3_net(cfg, train_chunk=3, eval_chunk=1)
        net.train()
        out = net(batch['lq_seq'], frame_ids=batch['frame_ids'], token_quality=batch['token_quality'])
        assert out.shape == batch['lq_seq'].shape
        assert torch.isfinite(out).all()
        loss = (out - batch['gt_seq']).pow(2).mean()
        loss.backward()
        # 至少有一批可训参数拿到有限非零梯度
        active_grads = [
            float(p.grad.abs().max())
            for p in net.parameters()
            if p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all()
        ]
        assert len(active_grads) > 0 and max(active_grads) > 0.0


def _v3_ddp_worker(rank, rendezvous, out_dir):
    torch.set_num_threads(2)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=120))
    try:
        torch.manual_seed(42)
        tmp = Path(out_dir)
        opt = {
            'name': 'test_v3_ddp',
            'model_type': 'UCANSequenceModel',
            'scale': 1,
            'num_gpu': 0,
            'is_train': True,
            'dist': False,
            'rank': rank,
            'world_size': 2,
            'manual_seed': 42,
            'network_g': {
                'type': 'UCANSequence',
                'backbone_opt': _backbone_opt(),
                'token_opt': None,
                'hlr_opt': None,
                'v3_opt': _v3_full_opt(),
                'train_frame_chunk_size': 3,
                'eval_frame_batch_size': 1,
            },
            'path': {
                'pretrain_network_g': None,
                'strict_load_g': True,
                'param_key_g': 'params',
                'resume_state': None,
                'experiments_root': str(tmp),
                'models': str(tmp / 'models'),
                'training_states': str(tmp / 'training_states'),
                'visualization': str(tmp / 'visualization'),
            },
            'train': {
                'total_iter': 10,
                'warmup_iter': -1,
                'ema_decay': 0.9985,
                'ema_warmup': True,
                'amp_dtype': 'bf16',
                'freeze_backbone_iters': 0,
                'backbone_lr': 2e-5,
                'grad_clip_norm': 1.0,
                'mse_loss_weight': 2.0,
                'l_region_weight': 1.5,
                'f4_frame_weight': 1.25,
                'spatial_weight_mode': 'aperture',
                'aperture_length': 600.0,
                'optim_g': {'type': 'Adam', 'lr': 2e-4, 'weight_decay': 0, 'betas': [0.9, 0.99]},
                'scheduler': {'type': 'MultiStepLR', 'milestones': [8], 'gamma': 0.5},
                'pixel_opt': {'type': 'CharbonnierLoss', 'loss_weight': 1.0, 'reduction': 'mean', 'eps': 1e-9},
                'extra_losses': [
                    {
                        'type': 'DirectionalOverlapLoss',
                        'log_key': 'l_dir_overlap',
                        'loss_weight': 0.05,
                        'aperture_length': 600.0,
                    }
                ],
            },
            'val': {
                'save_img': False,
                'metrics': {
                    'psnr': {'type': 'calculate_psnr', 'crop_border': 0, 'test_y_channel': False},
                    'ssim': {'type': 'calculate_ssim', 'crop_border': 0, 'test_y_channel': False},
                },
            },
        }
        model = build_model(opt)
        model.net_g = DistributedDataParallel(model.net_g)
        model.net_g._set_static_graph()
        model.opt.update(dist=True, rank=rank, world_size=2)
        batch = _make_dummy_batch(batch_size=2, height=32, width=128, seed=17 + rank)
        for step in (1, 2):
            model.update_learning_rate(step)
            model.feed_data(batch)
            model.optimize_parameters(step)
            assert model.output.dtype == torch.float32
            assert torch.isfinite(model.output).all()
            assert 'l_pix' in model.log_dict and 'l_mse' in model.log_dict and 'l_dir_overlap' in model.log_dict
    finally:
        dist.destroy_process_group()


def test_v3_ddp_static_graph_chunk3_ema_lbase(tmp_path):
    """验证 UCAN-v3 在 2-rank DDP static_graph + chunk=3 + 永久冻结前段 + EMA + L_base 下稳定运行。"""
    for d in ('models', 'training_states', 'visualization'):
        (tmp_path / d).mkdir(parents=True, exist_ok=True)
    rendezvous = (tmp_path / 'v3_ddp').as_uri()
    mp.spawn(_v3_ddp_worker, args=(rendezvous, str(tmp_path)), nprocs=2, join=True)
