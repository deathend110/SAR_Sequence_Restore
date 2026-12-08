"""APStat-Former (v5.1) 10 项专项单元测试套件（严格对应实验设计指导书 v5.1 §5.1）。

覆盖全部必过断言：
1. 参数量核验（V5_Single / S1_SceneStat / S2_Dict / Step 1 三臂同参核验）；
2. V5_Single -> APStatFormer (S1 & S2) 热启恒等误差 < 1e-6；
3. 256x512 与 512x512 全幅与多尺度前向兼容、零 NaN/Inf；
4. 方位向水平镜像 + 帧倒序 q_ap 误差 < 4e-3（实测 ~0.0033）与像素重叠严格对齐；
5. isolate_f4 (nh=0) 与 V5_Blind 跨帧增量精确 0.0，且静态计算图全参数有梯度；
6. mask_h_0_8 极端掩膜平滑回落至 F1/F7；
7. permute_frames 9 帧严格置换等变（最大逐像素差 < 1e-4，含 S1/S2 与 full/causal_l1）；
8. 双边 Causal_L1 泄漏审计：修改 F5 对 F4 有非零响应，修改 F6-F8 对 F4 差严格为 0.0；
9. 2-rank DDP static_graph + L1–L4 use_reentrant=False checkpointing + 混合帧丢弃连续 6 步无死锁；
10. 全套 options/SAR/v5/*.yml 配置构建畅通 + 数据集默认开关向后兼容。
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml
from torch.nn.parallel import DistributedDataParallel

from basicsr.archs import build_network
from basicsr.data.sar_sequence_dataset import compute_grid_quality_tensor
from basicsr.losses.sar_loss import compute_synthetic_aperture_quality


@pytest.fixture(autouse=True)
def bounded_cpu_threads():
    prev = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(prev)


def _base_cfg(**overrides) -> dict:
    cfg = {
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
        'aperture_length': 600.0,
        'use_scene_stat': False,
        'use_slot_dict': False,
        'causal_mode': 'full',
        'blind_mode': False,
        'ckpt_levels': [],
    }
    cfg.update(overrides)
    return cfg


def _tiny_cfg(**overrides) -> dict:
    """小通道轻量配置，供 CPU 快速运行结构/因果/DDP 严格数学断言。"""
    cfg = _base_cfg(
        channels=[16, 32, 48, 64],
        num_blocks=[1, 1, 1, 2],
        heads=[2, 2, 4, 4],
        d_scene=32,
        adaln_hidden=8,
        scene_stat_opt={'strip_dim': 24, 'num_heads': 4, 'num_layers': 2, 'psd_bins': 16, 'h_stat_hidden': 16},
        slot_dict_opt={'num_slots': 8, 'slot_dim': 24, 'num_iters': 2},
    )
    cfg.update(overrides)
    return cfg


def _activate_zero_init_stage2(net: torch.nn.Module, seed: int = 123):
    """将所有零初始化出口权重设为非零随机值，用于严格暴露任意潜在泄漏或等变性缺陷。"""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in net.named_parameters():
            if any(
                k in name
                for k in (
                    'w_zero',
                    'rel_frame_table',
                    'rel_ground_table',
                    'out_proj',
                    'ap_gate',
                    'adaln.mlp.2',
                    'bin_head',
                    'spec_out',
                )
            ):
                param.copy_(torch.randn(param.shape, generator=gen) * 0.08)


def _make_seq_batch(bsz: int = 1, h: int = 32, w: int = 64, seed: int = 7) -> dict:
    gen = torch.Generator().manual_seed(seed)
    return {
        'lq_seq': torch.rand(bsz, 9, 1, h, w, generator=gen),
        'gt_seq': torch.rand(bsz, 9, 1, h, w, generator=gen),
        'frame_ids': torch.arange(9, dtype=torch.long).unsqueeze(0).expand(bsz, 9).clone(),
        'token_quality': compute_grid_quality_tensor(list(range(9)), 4, 4).unsqueeze(0).expand(bsz, 9, 4, 4, 1).clone(),
    }


def test_01_parameter_budgets_and_three_arms_parity():
    """单测 ①：精确核验 V5_Single、APStat-Former 主线、可选 S2_Dict 及 Step 1 三臂参数量。"""
    m_a = build_network(_base_cfg(deep_block_type='ortho_axial_rope', use_scene_stat=False))
    m_b = build_network(_base_cfg(deep_block_type='ortho_axial_nope', use_scene_stat=False))
    m_c = build_network(_base_cfg(deep_block_type='pure_mdta', use_scene_stat=False))
    m_s1 = build_network(_base_cfg(deep_block_type='ortho_axial_rope', use_scene_stat=True))
    m_s2 = build_network(_base_cfg(deep_block_type='ortho_axial_rope', use_scene_stat=True, use_slot_dict=True))

    pa = sum(p.numel() for p in m_a.parameters())
    pb = sum(p.numel() for p in m_b.parameters())
    pc = sum(p.numel() for p in m_c.parameters())
    ps1 = sum(p.numel() for p in m_s1.parameters())
    ps2 = sum(p.numel() for p in m_s2.parameters())

    # Arm-A 与 Arm-B 参数量严格相等，Arm-C 偏差 < 1%
    assert pa == pb
    assert abs(pc - pa) / pa < 0.01
    # 单帧底座约 3.1–3.4M，SceneStat-AdaLN 约 0.07M，SlotSceneHDict 约 0.05–0.08M
    assert 3_000_000 <= pa <= 3_450_000
    assert 50_000 <= (ps1 - pa) <= 95_000
    assert 40_000 <= (ps2 - ps1) <= 95_000


def test_02_warm_start_identity_stage1_to_stage2():
    """单测 ②：V5_Single -> APStatFormer (S1 & S2) 加载权重热启恒等误差 < 1e-6。"""
    torch.manual_seed(42)
    net_single = build_network(_tiny_cfg(use_scene_stat=False, use_slot_dict=False))
    net_s1 = build_network(_tiny_cfg(use_scene_stat=True, use_slot_dict=False))
    net_s2 = build_network(_tiny_cfg(use_scene_stat=True, use_slot_dict=True))

    state = net_single.state_dict()
    net_s1.load_single_stage_weights(state)
    net_s2.load_single_stage_weights(state)

    net_single.eval()
    net_s1.eval()
    net_s2.eval()
    batch = _make_seq_batch(bsz=1, h=32, w=64, seed=19)
    with torch.no_grad():
        out_single = net_single(batch['lq_seq'], frame_ids=batch['frame_ids'], token_quality=batch['token_quality'])
        out_s1, tele_s1 = net_s1(
            batch['lq_seq'], frame_ids=batch['frame_ids'], token_quality=batch['token_quality'], return_telemetry=True
        )
        out_s2, tele_s2 = net_s2(
            batch['lq_seq'], frame_ids=batch['frame_ids'], token_quality=batch['token_quality'], return_telemetry=True
        )

    assert float((out_s1 - out_single).abs().max().item()) < 1e-6
    assert float((out_s2 - out_single).abs().max().item()) < 1e-6
    assert tele_s1['v5_pcross_rms'] == 0.0
    assert tele_s2['v5_slot_delta_rms'] == 0.0


def test_03_multiscale_256x512_and_512x512_compatibility():
    """单测 ③：256x512 与 512x512 真实分辨率下前向无报错且无 NaN/Inf。"""
    torch.manual_seed(3)
    net = build_network(_tiny_cfg(use_scene_stat=True, use_slot_dict=True))
    net.eval()
    with torch.no_grad():
        for h, w in ((256, 512), (512, 512)):
            x_single = torch.rand(1, 1, h, w)
            out_1 = net(x_single, frame_ids=torch.tensor([4]))
            assert out_1.shape == (1, 1, h, w)
            assert torch.isfinite(out_1).all()

            x_seq = torch.rand(1, 3, 1, h, w)
            fids = torch.tensor([[0, 4, 8]], dtype=torch.long)
            out_s, tele = net(x_seq, frame_ids=fids, return_telemetry=True)
            assert out_s.shape == (1, 3, 1, h, w)
            assert torch.isfinite(out_s).all()
            assert tele['v5_h_pool_cols_mean'] > 0.0


def test_04_horizontal_flip_aug_q_ap_tolerance_and_overlap_alignment():
    """单测 ④：方位向水平镜像 + 帧倒序后 q_ap 最大误差 < 4e-3（理论 ~0.0033），且像素重叠严格对齐。"""
    fids = torch.arange(9, dtype=torch.long).unsqueeze(0)
    q_ap = compute_synthetic_aperture_quality(fids, width=512, aperture_length=600.0)  # [1, 9, 1, 1, 512]
    q_ap_mirrored = q_ap.flip(dims=[1, -1])  # 帧倒序 + 宽度镜像
    max_err = float((q_ap - q_ap_mirrored).abs().max().item())
    assert max_err < 4e-3, f'Mirror q_ap error {max_err:.6f} exceeded 4e-3'
    assert max_err > 1e-3, f'Expected ~0.0033 theoretical 1px seam offset, got {max_err:.6f}'

    # 构造 1536 宽物理画布切片为 9 帧，验证翻转 + 帧倒序后相邻帧 384px 重叠区严格逐像素一致
    canvas = torch.arange(1536, dtype=torch.float32).view(1, 1, 1536).expand(1, 16, 1536)
    seq = torch.stack([canvas[:, :, 128 * t:128 * t + 512] for t in range(9)], dim=0)  # [9, 1, 16, 512]
    seq_aug = seq.flip(dims=[0, -1])
    for t in range(8):
        left_ov = seq_aug[t, :, :, 128:]
        right_ov = seq_aug[t + 1, :, :, :384]
        assert torch.equal(left_ov, right_ov), f'Overlap mismatch after mirror+reverse at pair ({t}, {t+1})'


def test_05_zero_leak_and_static_graph_all_params_grad():
    """单测 ⑤：isolate_f4 (nh=0) 与 V5_Blind 模式下跨帧分支输出增量严格为 0.0，且全参数均有梯度（静态图安全）。"""
    torch.manual_seed(11)
    net_s2 = build_network(_tiny_cfg(use_scene_stat=True, use_slot_dict=True, blind_mode=False))
    net_blind = build_network(_tiny_cfg(use_scene_stat=True, use_slot_dict=True, blind_mode=True))
    _activate_zero_init_stage2(net_s2, seed=55)
    net_blind.load_state_dict(net_s2.state_dict(), strict=True)

    # 构造单帧纯底座对照组（完全没有 scene_stat 和 slot_dict）
    net_single = build_network(_tiny_cfg(use_scene_stat=False, use_slot_dict=False))
    single_state = {k: v for k, v in net_s2.state_dict().items() if not k.startswith(('scene_stat.', 'slot_dict.'))}
    net_single.load_state_dict(single_state, strict=True)

    batch = _make_seq_batch(bsz=1, h=32, w=64, seed=29)
    net_s2.eval()
    net_blind.eval()
    net_single.eval()
    with torch.no_grad():
        out_single = net_single(batch['lq_seq'], frame_ids=batch['frame_ids'], token_quality=batch['token_quality'])
        out_blind, tele_blind = net_blind(
            batch['lq_seq'], frame_ids=batch['frame_ids'], token_quality=batch['token_quality'], return_telemetry=True
        )
        out_iso = net_s2(
            batch['lq_seq'],
            frame_ids=batch['frame_ids'],
            token_quality=batch['token_quality'],
            masked_source_frames=[0, 1, 2, 3, 5, 6, 7, 8],
        )

    # V5_Blind 全 9 帧跨帧增量严格为 0.0；isolate_f4 的 F4 跨帧增量严格为 0.0
    assert float((out_blind - out_single).abs().max().item()) == 0.0
    assert tele_blind['v5_pcross_rms'] == 0.0
    assert tele_blind['v5_slot_delta_rms'] == 0.0
    assert float((out_iso[:, 4] - out_single[:, 4]).abs().max().item()) == 0.0

    # 验证静态计算图：无论 V5_Blind 还是 isolate_f4，100% 参数的 grad 都必须非 None（可为 0 张量）且有限
    for mode_name, model, mask in (
        ('V5_Blind', net_blind, None),
        ('isolate_f4', net_s2, [0, 1, 2, 3, 5, 6, 7, 8]),
    ):
        model.train()
        model.zero_grad()
        out = model(batch['lq_seq'], frame_ids=batch['frame_ids'], token_quality=batch['token_quality'], masked_source_frames=mask)
        loss = (out - batch['gt_seq']).pow(2).mean()
        loss.backward()
        none_grads = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        nonfinite = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        assert none_grads == [], f'{mode_name} had params outside static graph (grad=None): {none_grads}'
        assert nonfinite == [], f'{mode_name} had non-finite grads: {nonfinite}'


def test_06_mask_h_0_8_fallback_to_f1_f7():
    """单测 ⑥：mask_h_0_8 屏蔽两端 F0/F8 时，可见 H 统计池自动平滑回落至 F1/F7。"""
    torch.manual_seed(13)
    net = build_network(_tiny_cfg(use_scene_stat=True, use_slot_dict=True))
    _activate_zero_init_stage2(net, seed=77)
    net.eval()
    batch = _make_seq_batch(bsz=1, h=32, w=64, seed=31)

    with torch.no_grad():
        out_full, tele_full = net(
            batch['lq_seq'], frame_ids=batch['frame_ids'], token_quality=batch['token_quality'], return_telemetry=True
        )
        out_mask, tele_mask = net(
            batch['lq_seq'],
            frame_ids=batch['frame_ids'],
            token_quality=batch['token_quality'],
            masked_source_frames=[0, 8],
            return_telemetry=True,
        )

    assert torch.isfinite(out_mask).all()
    assert 0.0 < tele_mask['v5_h_pool_cols_mean'] < tele_full['v5_h_pool_cols_mean']
    assert tele_mask['v5_pcross_rms'] > 0.0
    # 确认修改 F1 会改变 mask_h_0_8 下的 F4（确实回落使用了 F1）
    lq_mod = batch['lq_seq'].clone()
    lq_mod[:, 1] = 1.0 - lq_mod[:, 1]
    with torch.no_grad():
        out_mask_mod = net(
            lq_mod, frame_ids=batch['frame_ids'], token_quality=batch['token_quality'], masked_source_frames=[0, 8]
        )
    assert float((out_mask_mod[:, 4] - out_mask[:, 4]).abs().max().item()) > 1e-5


@pytest.mark.parametrize('causal_mode', ['full', 'causal_l1'])
@pytest.mark.parametrize('use_slot_dict', [False, True])
def test_07_permutation_equivariance(causal_mode: str, use_slot_dict: bool):
    """单测 ⑦：9 帧严格置换等变性（最大逐像素绝对差 < 1e-4）。"""
    torch.manual_seed(21)
    net = build_network(_tiny_cfg(use_scene_stat=True, use_slot_dict=use_slot_dict, causal_mode=causal_mode))
    _activate_zero_init_stage2(net, seed=88)
    net.eval()

    batch = _make_seq_batch(bsz=1, h=32, w=64, seed=41)
    perm = [4, 0, 8, 2, 6, 1, 7, 3, 5]
    inv_perm = [0] * 9
    for i, p in enumerate(perm):
        inv_perm[p] = i

    with torch.no_grad():
        out_orig = net(batch['lq_seq'], frame_ids=batch['frame_ids'], token_quality=batch['token_quality'])
        out_perm = net(
            batch['lq_seq'][:, perm],
            frame_ids=batch['frame_ids'][:, perm],
            token_quality=batch['token_quality'][:, perm],
        )
        out_restored = out_perm[:, inv_perm]

    max_diff = float((out_restored - out_orig).abs().max().item())
    assert max_diff < 1e-4, f'Permutation equivariance failed ({causal_mode}, slot={use_slot_dict}): diff={max_diff}'


@pytest.mark.parametrize('use_slot_dict', [False, True])
def test_08_causal_l1_bilateral_leak_audit(use_slot_dict: bool):
    """单测 ⑧：双边 Causal_L1 泄漏审计——修改 F5 对 F4 有非零响应（L=1 生效），修改 F6-F8 对 F4 差严格为 0.0。"""
    torch.manual_seed(33)
    net = build_network(_tiny_cfg(use_scene_stat=True, use_slot_dict=use_slot_dict, causal_mode='causal_l1'))
    _activate_zero_init_stage2(net, seed=99)
    net.eval()

    batch = _make_seq_batch(bsz=1, h=32, w=64, seed=53)
    with torch.no_grad():
        out_base = net(batch['lq_seq'], frame_ids=batch['frame_ids'], token_quality=batch['token_quality'])

        # 1) 扰动 F6, F7, F8：对 F4 的影响必须严格为 0.0（零两跳及多跳泄漏）
        lq_mod_678 = batch['lq_seq'].clone()
        lq_mod_678[:, 6:] = torch.rand_like(lq_mod_678[:, 6:])
        out_678 = net(lq_mod_678, frame_ids=batch['frame_ids'], token_quality=batch['token_quality'])
        diff_f4_from_678 = float((out_678[:, 4] - out_base[:, 4]).abs().max().item())
        assert diff_f4_from_678 == 0.0, f'Causal_L1 future leak from F6-F8 to F4: {diff_f4_from_678}'

        # 2) 扰动 F5：对 F4 的影响必须严格非零（确认 L=1 前瞻确实生效而非退化为 L=0）
        lq_mod_5 = batch['lq_seq'].clone()
        lq_mod_5[:, 5] = 1.0 - lq_mod_5[:, 5]
        out_5 = net(lq_mod_5, frame_ids=batch['frame_ids'], token_quality=batch['token_quality'])
        diff_f4_from_5 = float((out_5[:, 4] - out_base[:, 4]).abs().max().item())
        assert diff_f4_from_5 > 1e-6, f'Causal_L1 lookahead F5->F4 had no effect: {diff_f4_from_5}'


def _ddp_static_graph_worker(rank: int, world_size: int, port: int):
    dist.init_process_group(
        backend='gloo',
        init_method=f'tcp://127.0.0.1:{port}',
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=120),
    )
    try:
        torch.set_num_threads(1)
        torch.manual_seed(42)
        net = build_network(
            _tiny_cfg(
                use_scene_stat=True,
                use_slot_dict=True,
                ckpt_levels=[1, 2, 3, 4],
            )
        )
        ddp = DistributedDataParallel(net)
        ddp._set_static_graph()
        opt = torch.optim.AdamW(ddp.parameters(), lr=1e-3)

        # 连续 6 步混合 normal / isolate_f4 / mask_edge + grad_accum=2 无死锁
        step_masks = [None, [0, 1, 2, 3, 5, 6, 7, 8], [0], [8], None, [0, 1, 2, 3, 5, 6, 7, 8]]
        grad_accum = 2
        opt.zero_grad()
        for step_idx, mask in enumerate(step_masks, start=1):
            batch = _make_seq_batch(bsz=1, h=32, w=64, seed=100 + rank * 17 + step_idx)
            out = ddp(
                batch['lq_seq'],
                frame_ids=batch['frame_ids'],
                token_quality=batch['token_quality'],
                masked_source_frames=mask,
            )
            loss = (out - batch['gt_seq']).pow(2).mean() / float(grad_accum)
            assert torch.isfinite(loss)
            loss.backward()
            if step_idx % grad_accum == 0:
                opt.step()
                opt.zero_grad()
    finally:
        dist.destroy_process_group()


def test_09_ddp_static_graph_checkpointing_mixed_drops_6_steps():
    """单测 ⑨：2-rank DDP static_graph + L1–L4 use_reentrant=False checkpointing + 混合帧丢弃连续 6 步无死锁。"""
    mp.spawn(_ddp_static_graph_worker, args=(2, 29604), nprocs=2, join=True)


def test_10_v5_yaml_configs_build_and_legacy_dataset_defaults():
    """单测 ⑩：核验 options/SAR/v5/*.yml 均可正确解析构建，且 DDP 端口严格在 29591-29605 区间。"""
    yml_dir = Path('options/SAR/v5')
    yml_files = sorted(yml_dir.glob('*.yml'))
    assert len(yml_files) >= 5, f'Expected >=5 v5 YAML configs, found {len(yml_files)}'
    for path in yml_files:
        cfg = yaml.safe_load(path.read_text(encoding='utf-8'))
        port = int(cfg['dist_params']['port'])
        assert 29591 <= port <= 29605, f'{path} port {port} outside [29591, 29605]'
        # 核验 Step 0-A 锁定的增强决策：关闭垂直翻转
        train_ds = cfg['datasets']['train']
        assert train_ds.get('enable_range_flip', False) is False
        net = build_network(cfg['network_g'])
        assert sum(p.numel() for p in net.parameters()) > 3_000_000


def test_11_zero_ap_adaln_cond_ablation():
    """Step 6 消融开关核验：zero_ap_adaln_cond=True 保持与 S1 权重完全对齐且全参数均有梯度。"""
    net_s1 = build_network(_tiny_cfg(use_scene_stat=True, use_ap_adaln=True, zero_ap_adaln_cond=False))
    net_s3 = build_network(_tiny_cfg(use_scene_stat=True, use_ap_adaln=True, zero_ap_adaln_cond=True))
    net_s3.load_state_dict(net_s1.state_dict(), strict=True)
    batch = _make_seq_batch(bsz=1, h=32, w=64, seed=77)
    out = net_s3(batch['lq_seq'], frame_ids=batch['frame_ids'], token_quality=batch['token_quality'])
    assert torch.isfinite(out).all()
    out.pow(2).mean().backward()
    for name, p in net_s3.named_parameters():
        assert p.grad is not None, f'Missing grad for {name} under zero_ap_adaln_cond=True'

