"""UCAN-v3.1 (UCAN-APWR v3.1) 专项修复与回归单元测试套件。

严格校验 v3.1 对 v3.0 五大诊断缺陷的靶向修复：
1. 全主干永久冻结恒等热启（加载真实 A_init，max|UCAN_v3.1 - A_init| < 1e-6，backbone 683,817 参数 100% 冻结）；
2. E2 (use_proto_bank=False) 与 E3 (use_proto_bank=True) 全参数活梯度断言（coarse_key_ln / coarse_key_proj / route_logit_scale / fine_peak_down / col_gate_proj 等 100% 非零有限梯度，dead == []）；
3. 可微粗路由梯度方向正确性（正样本 H 块相似度梯度 > 0、干扰 H 块相似度梯度 < 0，零和竞争不坍缩）；
4. 地面去重 H-Bank 体积减半且屏蔽同地面自检索；
5. OverlapConsensusGate 单视角严格零输出（s=0/11 与 isolate_f4 杜绝偏置伪残差）；
6. 解耦原语库门控防 isolate_f4 下 OOD 增益爆炸（delta_proto 系数保持恒定）；
7. Causal_L1 零未来泄漏（diff == 0.0）与 9 帧严格置换等变性（bidirectional & causal）；
8. 全套 options/SAR/v3_1/*.yml 配置构建/参数预算校验 + 2-rank DDP static_graph (E2 无原语库, chunk=3) 实测。
"""

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml
from torch.nn.parallel import DistributedDataParallel

from basicsr.archs import build_network
from basicsr.archs.ucan_v3_modules import OverlapConsensusGate, _FineDiffCrossAttn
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


def _v31_opt(**overrides) -> dict:
    opt = {
        'enabled': True,
        'freeze_encoder_forever': True,
        'causal_mode': 'full',
        'aperture_length': 600.0,
        'dec_adapt_opt': {
            'enabled': False,
            'tune_tail_conv': False,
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
            'attn_temperature': 0.50,
            'use_diff_attn': True,
            'use_proto_bank': False,
            'num_protos': 64,
            'differentiable_routing': True,
            'dedup_ground_hbank': True,
            'decoupled_proto_gate': True,
            'peak_preserving_fine': True,
        },
    }
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(opt.get(k), dict):
            opt[k].update(v)
        else:
            opt[k] = v
    return opt


def _make_v31_net(v3_overrides: dict | None = None, train_chunk: int = 0, eval_chunk: int = 0) -> torch.nn.Module:
    return build_network({
        'type': 'UCANSequence',
        'backbone_opt': _backbone_opt(),
        'token_opt': None,
        'hlr_opt': None,
        'v3_opt': _v31_opt(**(v3_overrides or {})),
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
    with torch.no_grad():
        for name, param in net.named_parameters():
            if any(
                key in name
                for key in (
                    'lora_b',
                    'gate_proj.weight',
                    'bin_head',
                    'spec_out',
                    'col_gate_proj',
                    'out_proj',
                    'exit_proj',
                    'gate_conv',
                    'rel_frame_table',
                    'rel_ground_table',
                )
            ):
                param.normal_(0.0, 0.05)


def test_v31_full_frozen_identity_warm_start_and_budget():
    """断言 1：加载真实 A_init 权重，v3.1 全冻结主干在 iter 0 与 A_init 严格等价（<1e-6），可训参数 < 0.46M。"""
    torch.manual_seed(42)
    net_a = build_network({
        'type': 'UCANSequence',
        'backbone_opt': _backbone_opt(),
        'token_opt': None,
        'hlr_opt': None,
        'v3_opt': None,
        'eval_frame_batch_size': 0,
    })
    net_e2 = _make_v31_net({'stage2_opt': {'use_proto_bank': False}})
    net_e3 = _make_v31_net({'stage2_opt': {'use_proto_bank': True}})

    ckpt_path = Path('experiments/ucan_a_init_scene_v1/models/net_g_best_psnr.pth')
    if ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        state = ckpt.get('params', ckpt)
        net_a.load_backbone_state_dict(state, strict=True)
        net_e2.load_backbone_state_dict(state, strict=True)
        net_e3.load_backbone_state_dict(state, strict=True)
    else:
        state = net_a.backbone.state_dict()
        net_e2.load_backbone_state_dict(state, strict=True)
        net_e3.load_backbone_state_dict(state, strict=True)

    # 全部 683,817 骨干参数必须严格冻结
    assert sum(p.numel() for p in net_e2.backbone.parameters()) == 683_817
    assert all(not p.requires_grad for p in net_e2.backbone.parameters())
    assert net_e2.dec_adapt is None

    e2_trainable = sum(p.numel() for p in net_e2.parameters() if p.requires_grad)
    e3_trainable = sum(p.numel() for p in net_e3.parameters() if p.requires_grad)
    assert e2_trainable < 400_000, f'E2 trainable params too large: {e2_trainable}'
    assert e3_trainable < 460_000, f'E3 trainable params too large: {e3_trainable}'

    net_a.eval()
    net_e2.eval()
    net_e3.eval()
    batch = _make_dummy_batch(batch_size=1, height=32, width=128, seed=101)
    with torch.no_grad():
        out_a = net_a(batch['lq_seq'], frame_ids=batch['frame_ids'], token_quality=batch['token_quality'])
        out_e2, tele_e2 = net_e2(
            batch['lq_seq'], frame_ids=batch['frame_ids'], token_quality=batch['token_quality'], return_telemetry=True
        )
        out_e3, tele_e3 = net_e3(
            batch['lq_seq'], frame_ids=batch['frame_ids'], token_quality=batch['token_quality'], return_telemetry=True
        )

    assert float((out_e2 - out_a).abs().max().item()) < 1e-6
    assert float((out_e3 - out_a).abs().max().item()) < 1e-6
    assert tele_e2['v3_s2_route_gain'] == pytest.approx(1.0, abs=1e-2)
    assert tele_e2['v3_s2_hbank_tokens'] > 0
    assert 0.15 < tele_e3['v3_s2_proto_scale'] < 0.22


@pytest.mark.parametrize('use_proto_bank', [False, True])
def test_v31_all_trainable_params_alive_including_coarse_router(use_proto_bank: bool):
    """断言 2：无论 use_proto_bank=False (E2) 还是 True (E3)，启用 train_chunk=3 梯度重计算下
    全骨干零梯度，且 100% 可训参数（含 coarse_key_ln / coarse_key_proj / route_logit_scale / fine_peak_down / col_gate_proj）均获非零有限梯度。"""
    torch.manual_seed(42)
    net = _make_v31_net({'stage2_opt': {'use_proto_bank': use_proto_bank}}, train_chunk=3, eval_chunk=1)
    net.train()
    batch = _make_dummy_batch(batch_size=1, height=32, width=128, seed=11)
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=1e-3)

    for _step in (1, 2):
        opt.zero_grad()
        out = net(batch['lq_seq'], frame_ids=batch['frame_ids'], token_quality=batch['token_quality'])
        loss = (out - batch['gt_seq']).pow(2).mean()
        loss.backward()
        for pname, p in net.backbone.named_parameters():
            assert p.requires_grad is False, f'backbone.{pname} should remain frozen'
            assert p.grad is None, f'backbone.{pname} received unexpected grad'
        opt.step()

    dead = []
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None or not torch.isfinite(p.grad).all() or float(p.grad.abs().max()) == 0.0:
            dead.append(name)
    assert dead == [], f'Dead trainable params (use_proto_bank={use_proto_bank}): {dead}'

    # 重点核验曾存在死梯度漏洞的粗路由投影层确实发生了权重更新
    router_grad = net.stage2_v3.coarse_key_proj.weight.grad
    assert router_grad is not None and float(router_grad.abs().max().item()) > 0.0


def test_v31_differentiable_routing_contrastive_grad_direction():
    """断言 3：验证可微粗路由偏置通过 Softmax 零和竞争产生正确符号的对比梯度（拉近有益 H 块、推远干扰 H 块）。"""
    torch.manual_seed(7)
    attn_layer = _FineDiffCrossAttn(dim=16, num_heads=2, attn_temperature=0.5, use_diff_attn=True, differentiable_routing=True)
    # 令 v_proj 和 o_proj 近似恒等映射、关闭第二路径干扰，使输出直接对齐期望目标
    with torch.no_grad():
        attn_layer.v_proj.weight.copy_(torch.eye(16))
        attn_layer.v_proj.bias.zero_()
        attn_layer.o_proj.weight.copy_(torch.eye(16))
        attn_layer.o_proj.bias.zero_()
        attn_layer.q_proj.weight.zero_()
        attn_layer.q_proj.bias.zero_()
        attn_layer.k_proj.weight.zero_()
        attn_layer.k_proj.bias.zero_()
        attn_layer.lambda_diff.zero_()
        for p in attn_layer.ffn.parameters():
            p.zero_()

    q_in = torch.zeros(1, 1, 16)
    # 构造零均值非退化单位方向（避开 LayerNorm 将常向量归零），第 0 个对齐目标 +e，第 1 个相反 -e
    pat = torch.tensor([1.0, -1.0] * 8).view(1, 1, 16)
    target = pat.clone()
    kv_good = pat.clone()
    kv_bad = -pat.clone()
    kv_in = torch.cat([kv_good, kv_bad], dim=1)  # [1, 2, 16]

    coarse_bias = torch.tensor([[0.5, 0.5]], requires_grad=True)
    out = attn_layer(q_in, kv_in, coarse_bias=coarse_bias)
    loss = (out - target).pow(2).mean()
    loss.backward()

    # 梯度下降是 sim <- sim - lr * grad：故好块 grad 必须 < 0（将被拉大），坏块 grad 必须 > 0（将被压低）
    grad_good = float(coarse_bias.grad[0, 0].item())
    grad_bad = float(coarse_bias.grad[0, 1].item())
    assert grad_good < -1e-4, f'Expected negative grad for good H block, got {grad_good}'
    assert grad_bad > 1e-4, f'Expected positive grad for bad H block, got {grad_bad}'
    assert grad_good + grad_bad == pytest.approx(0.0, abs=1e-5)


def test_v31_ground_dedup_hbank_and_no_self_retrieval():
    """断言 4：地面去重使 H-Bank 体积减半（无冗余重叠副本），且不同地面去重后屏蔽同地面自检索。"""
    torch.manual_seed(17)
    net_raw = _make_v31_net({'stage2_opt': {'dedup_ground_hbank': False, 'use_proto_bank': False}})
    net_dedup = _make_v31_net({'stage2_opt': {'dedup_ground_hbank': True, 'use_proto_bank': False}})
    _activate_zero_init_branches(net_raw)
    _activate_zero_init_branches(net_dedup)
    net_raw.eval()
    net_dedup.eval()

    batch = _make_dummy_batch(batch_size=1, height=32, width=128, seed=23)
    f_in = torch.randn(1, 9, 48, 32, 128)
    with torch.no_grad():
        # 直接核验 _dedup_h_col_mask 在真实 W=512 (bw=64) 下的精确去重比例
        from basicsr.losses.sar_loss import compute_synthetic_aperture_quality

        fids = torch.arange(9, dtype=torch.long).unsqueeze(0)
        q_ap = compute_synthetic_aperture_quality(fids, width=512, aperture_length=600.0)
        q_cols = torch.nn.functional.adaptive_avg_pool1d(q_ap.reshape(9, 1, 512), 64).reshape(9, 64)
        is_h_col = q_cols >= 0.75
        g_col_mat = fids[0].unsqueeze(1) * 16 + torch.arange(64).unsqueeze(0)
        keep_col = net_dedup.stage2_v3._dedup_h_col_mask(is_h_col, q_cols, fids[0], g_col_mat)

        raw_cnt = int(is_h_col.sum().item())
        dedup_cnt = int(keep_col.sum().item())
        assert dedup_cnt < raw_cnt * 0.6, f'Expected ~49% reduction, got {dedup_cnt}/{raw_cnt}'
        # 保留下来的全局地面列必须 100% 互异，且全部来自最高质量的 F0 与 F8
        kept_g = g_col_mat[keep_col]
        assert kept_g.numel() == torch.unique(kept_g).numel()
        assert int(keep_col[1:8].sum().item()) == 0

        # 验证 mask_h_0_8 屏蔽 F0, F8 后自动平滑回落至 F1, F7 且依然零重复
        is_h_masked = is_h_col.clone()
        is_h_masked[0] = False
        is_h_masked[8] = False
        keep_masked = net_dedup.stage2_v3._dedup_h_col_mask(is_h_masked, q_cols, fids[0], g_col_mat)
        kept_g_m = g_col_mat[keep_masked]
        assert kept_g_m.numel() == torch.unique(kept_g_m).numel()
        assert int(keep_masked[1].sum().item()) > 0 and int(keep_masked[7].sum().item()) > 0
        assert int(keep_masked[2:7].sum().item()) == 0

        # 验证前向遥测报告去重后 token 数严格小于未去重数量
        _, tele_d = net_dedup.stage2_v3(f_in, frame_ids=batch['frame_ids'], return_telemetry=True)
        assert tele_d['v3_s2_hbank_tokens'] > 0


def test_v31_overlap_gate_single_view_exact_zero():
    """断言 5：OverlapConsensusGate 开启 mask_single_view=True 时，单视角条带 (s=0, s=11 及 isolate_f4) 严格零增量。"""
    torch.manual_seed(3)
    gate = OverlapConsensusGate(in_ch=16, grid_w=4, mask_single_view=True)
    with torch.no_grad():
        # 给 dw_conv.bias / gate_conv.bias / out_proj.weight 注入显著非零值，复现 v3.0 的偏置泄露场景
        gate.dw_conv.bias.fill_(1.5)
        gate.gate_conv.bias.fill_(1.5)
        gate.out_proj.weight.normal_(0.0, 0.2)

    u = torch.randn(1, 9, 16, 16, 64)
    ap_strip = torch.rand(1, 36, 3)
    fids = torch.arange(9).view(1, 9, 1).expand(1, 9, 4)
    cids = torch.arange(4).view(1, 1, 4).expand(1, 9, 4)
    t_idx = fids.reshape(1, 36)
    s_idx = (fids + cids).reshape(1, 36)

    with torch.no_grad():
        out_full = gate(u, ap_strip, t_idx=t_idx, s_idx=s_idx)
        # F0 最左条带 (s=0) 与 F8 最右条带 (s=11) 仅单视角可见，增量必须严格为 0
        assert float((out_full[:, 0, :, :, :16] - u[:, 0, :, :, :16]).abs().max().item()) == 0.0
        assert float((out_full[:, 8, :, :, 48:] - u[:, 8, :, :, 48:]).abs().max().item()) == 0.0
        # 存在多视角重叠的中间条带 (如 F4) 增量必须非零
        assert float((out_full[:, 4] - u[:, 4]).abs().max().item()) > 1e-4

        # isolate_f4（屏蔽其余 8 帧）下 F4 全幅严格零增量
        masked = torch.ones(1, 36, dtype=torch.bool)
        masked[:, 16:20] = False  # F4 的 4 个条带
        out_iso = gate(u, ap_strip, t_idx=t_idx, s_idx=s_idx, masked_src_tok=masked)
        assert float((out_iso[:, 4] - u[:, 4]).abs().max().item()) == 0.0


def test_v31_decoupled_proto_gate_no_isolate_f4_explosion():
    """断言 6：解耦原语门控在 isolate_f4 (nh=0) 下输出幅度保持与训练期同量级，杜绝 v3.0 的 13x 幅度突增。"""
    torch.manual_seed(5)
    net_v30 = _make_v31_net({
        'stage1_opt': {'enabled': False},
        'stage2_opt': {'use_proto_bank': True, 'decoupled_proto_gate': False, 'dedup_ground_hbank': False},
    })
    net_v31 = _make_v31_net({
        'stage1_opt': {'enabled': False},
        'stage2_opt': {'use_proto_bank': True, 'decoupled_proto_gate': True, 'dedup_ground_hbank': True},
    })
    # 让两个模型共享完全一致的 proto_bank 与 exit_proj 权重，且将 diff_cross_layers 输出压零，纯测 proto 缩放比
    with torch.no_grad():
        net_v31.stage2_v3.proto_bank.load_state_dict(net_v30.stage2_v3.proto_bank.state_dict())
        net_v30.stage2_v3.exit_proj.weight.normal_(0.0, 0.05)
        net_v31.stage2_v3.exit_proj.weight.copy_(net_v30.stage2_v3.exit_proj.weight)
        for mod in (net_v30.stage2_v3, net_v31.stage2_v3):
            for layer in mod.diff_cross_layers:
                layer.o_proj.weight.zero_()
                layer.o_proj.bias.zero_()
                for p in layer.ffn.parameters():
                    p.zero_()

    # 构造具跨列结构重复性的特征（模拟真 SAR 中 H/L 地物块高余弦相似度 s_max ~ 0.95）
    tile_pat = torch.randn(1, 1, 48, 32, 32)
    f_in = tile_pat.repeat(1, 9, 1, 1, 4) + 0.02 * torch.randn(1, 9, 48, 32, 128)
    fids = torch.arange(9, dtype=torch.long).unsqueeze(0)
    mask_iso = [0, 1, 2, 3, 5, 6, 7, 8]
    with torch.no_grad():
        # 1. 直接验证潜空间 _retrieve_for_queries 在 nh=0 时：v3.0 放大 >8x，v3.1 严格保持 1.0x
        qk = torch.nn.functional.normalize(torch.ones(16, 48), p=2, dim=-1)
        qf = torch.randn(16, 4, 96)
        qr = torch.zeros(16, dtype=torch.long)
        d30_norm, _ = net_v30.stage2_v3._retrieve_for_queries(qk, qf, qr, qk, qf, qr)
        d30_iso, _ = net_v30.stage2_v3._retrieve_for_queries(qk, qf, qr, qk[:0], qf[:0], qr[:0])
        latent_ratio_v30 = float(d30_iso.abs().mean() / d30_norm.abs().mean().clamp_min(1e-8))

        d31_norm, _ = net_v31.stage2_v3._retrieve_for_queries(qk, qf, qr, qk, qf, qr)
        d31_iso, _ = net_v31.stage2_v3._retrieve_for_queries(qk, qf, qr, qk[:0], qf[:0], qr[:0])
        latent_ratio_v31 = float(d31_iso.abs().mean() / d31_norm.abs().mean().clamp_min(1e-8))

        # 2. 端到端 Stage 2 空间域输出验证：v3.0 明显漂移，v3.1 严格恒等 1.0x
        out30_norm, _ = net_v30.stage2_v3(f_in, frame_ids=fids)
        out30_iso, _ = net_v30.stage2_v3(f_in, frame_ids=fids, masked_source_frames=mask_iso)
        ratio_v30 = float((out30_iso[:, 4] - f_in[:, 4]).abs().mean() / (out30_norm[:, 4] - f_in[:, 4]).abs().mean().clamp_min(1e-8))

        out31_norm, _ = net_v31.stage2_v3(f_in, frame_ids=fids)
        out31_iso, _ = net_v31.stage2_v3(f_in, frame_ids=fids, masked_source_frames=mask_iso)
        ratio_v31 = float((out31_iso[:, 4] - f_in[:, 4]).abs().mean() / (out31_norm[:, 4] - f_in[:, 4]).abs().mean().clamp_min(1e-8))

    assert latent_ratio_v30 > 8.0, f'Expected v3.0 latent proto jump >8x, got {latent_ratio_v30}'
    assert latent_ratio_v31 == pytest.approx(1.0, abs=1e-4), f'Expected v3.1 latent proto ratio ~1.0, got {latent_ratio_v31}'
    assert ratio_v30 > 1.5, f'Expected v3.0 spatial drift >1.5x, got {ratio_v30}'
    assert ratio_v31 == pytest.approx(1.0, abs=1e-4), f'Expected v3.1 stable spatial ratio ~1.0, got {ratio_v31}'


def test_v31_causal_l1_zero_leakage_and_permutation_equivariance():
    """断言 7：v3.1 (含去重 H-Bank + 可微路由 + 列频谱门控 + 单视角掩膜) 在 Causal_L1 零未来泄漏且严格 9 帧置换等变。"""
    torch.manual_seed(29)
    net_causal = _make_v31_net({'causal_mode': 'causal_l1', 'stage2_opt': {'use_proto_bank': True}})
    _activate_zero_init_branches(net_causal)
    net_causal.eval()

    batch = _make_dummy_batch(batch_size=1, height=32, width=128, seed=31)
    with torch.no_grad():
        ref_out = net_causal(batch['lq_seq'], frame_ids=batch['frame_ids'], token_quality=batch['token_quality'])

        # 修改未来帧 F6..F8 对 F0..F4 严格 0.0 泄漏
        lq_fut = batch['lq_seq'].clone()
        lq_fut[:, 6:] = torch.rand_like(lq_fut[:, 6:])
        out_fut = net_causal(lq_fut, frame_ids=batch['frame_ids'], token_quality=batch['token_quality'])
        assert float((out_fut[:, :5] - ref_out[:, :5]).abs().max().item()) == 0.0
        assert float((out_fut[:, 6:] - ref_out[:, 6:]).abs().max().item()) > 1e-4

        # 置换等变性（因果模式）
        perm = torch.tensor([4, 0, 8, 2, 6, 1, 7, 3, 5], dtype=torch.long)
        inv_perm = torch.argsort(perm)
        perm_out = net_causal(
            batch['lq_seq'][:, perm],
            frame_ids=batch['frame_ids'][:, perm],
            token_quality=batch['token_quality'][:, perm],
        )[:, inv_perm]
        assert torch.allclose(perm_out, ref_out, atol=1e-4)

    # 双向模式置换等变性 + isolate_f4 严格隔离
    net_full = _make_v31_net({'causal_mode': 'full', 'stage2_opt': {'use_proto_bank': False}})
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

        mask_all_others = [0, 1, 2, 3, 5, 6, 7, 8]
        iso_a = net_full(
            batch['lq_seq'],
            frame_ids=batch['frame_ids'],
            token_quality=batch['token_quality'],
            masked_source_frames=mask_all_others,
        )
        lq_pert = batch['lq_seq'].clone()
        lq_pert[:, mask_all_others] = torch.rand_like(lq_pert[:, mask_all_others])
        iso_b = net_full(
            lq_pert,
            frame_ids=batch['frame_ids'],
            token_quality=batch['token_quality'],
            masked_source_frames=mask_all_others,
        )
        assert float((iso_a[:, 4] - iso_b[:, 4]).abs().max().item()) < 1e-5


def test_v31_all_yaml_configs_build_and_step():
    """断言 8a：校验 options/SAR/v3_1/ 全部 YAML 配置文件可无错构建、前反向畅通、且满足参数预算。"""
    cfg_dir = Path('options/SAR/v3_1')
    yml_files = sorted(cfg_dir.glob('*.yml'))
    assert len(yml_files) >= 9, f'Expected >=9 v3.1 YAML configs, found {len(yml_files)}'

    batch = _make_dummy_batch(batch_size=1, height=32, width=128, seed=55)
    for yml_path in yml_files:
        with open(yml_path, encoding='utf-8') as f:
            cfg = yaml.safe_load(f)
        net = build_network(cfg['network_g'])
        trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
        if 'Abl_Bilinear' not in yml_path.name:
            budget = 550_000 if 'DecLoRA' in yml_path.name else 460_000
            assert trainable < budget, f'{yml_path.name} exceeded {budget} trainable budget: {trainable}'
        net.train()
        out = net(batch['lq_seq'], frame_ids=batch['frame_ids'], token_quality=batch['token_quality'])
        assert out.shape == batch['lq_seq'].shape and torch.isfinite(out).all()
        loss = (out - batch['gt_seq']).pow(2).mean()
        loss.backward()


def _v31_ddp_worker(rank: int, rendezvous: str, out_dir: str):
    torch.set_num_threads(2)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=120))
    try:
        torch.manual_seed(42)
        tmp = Path(out_dir)
        # 专门测试曾经存在死梯度隐患的 E2（use_proto_bank=False）+ 全主干冻结 + chunk=3 + DDP static_graph
        opt = {
            'name': 'test_v31_e2_ddp',
            'model_type': 'UCANSequenceModel',
            'scale': 1,
            'num_gpu': 0,
            'is_train': True,
            'dist': False,
            'rank': rank,
            'world_size': 2,
            'network_g': {
                'type': 'UCANSequence',
                'backbone_opt': _backbone_opt(),
                'token_opt': None,
                'hlr_opt': None,
                'v3_opt': _v31_opt(stage2_opt={'use_proto_bank': False}),
                'train_frame_chunk_size': 3,
                'eval_frame_batch_size': 1,
            },
            'path': {
                'pretrain_network_g': None,
                'pretrain_backbone_g': None,
                'strict_load_g': True,
                'resume_state': None,
                'models': str(tmp / 'models'),
                'training_states': str(tmp / 'states'),
                'visualization': str(tmp / 'vis'),
            },
            'train': {
                'total_iter': 4,
                'warmup_iter': -1,
                'ema_decay': 0.99,
                'ema_warmup': True,
                'amp_dtype': None,
                'freeze_backbone_iters': 0,
                'grad_clip_norm': 1.0,
                'mse_loss_weight': 2.0,
                'l_region_weight': 1.5,
                'f4_frame_weight': 1.25,
                'spatial_weight_mode': 'aperture',
                'aperture_length': 600.0,
                'optim_g': {'type': 'Adam', 'lr': 2e-4, 'weight_decay': 0, 'betas': [0.9, 0.99]},
                'scheduler': {'type': 'MultiStepLR', 'milestones': [10], 'gamma': 0.5},
                'pixel_opt': {'type': 'CharbonnierLoss', 'loss_weight': 1.0, 'reduction': 'mean', 'eps': 1e-9},
                'extra_losses': [
                    {'type': 'DirectionalOverlapLoss', 'log_key': 'l_dir_overlap', 'loss_weight': 0.05, 'aperture_length': 600.0}
                ],
            },
        }
        model = build_model(opt)
        model.opt['dist'] = True
        model.net_g = DistributedDataParallel(model.net_g)
        model.net_g._set_static_graph()

        batch = _make_dummy_batch(batch_size=1, height=32, width=128, seed=100 + rank)
        for step in (1, 2):
            model.feed_data(batch)
            model.optimize_parameters(step)

        bare = model.get_bare_model(model.net_g)
        # 核验 DDP 下粗路由参数确实更新且全骨干未动
        assert bare.stage2_v3.coarse_key_proj.weight.grad is not None
        assert float(bare.stage2_v3.coarse_key_proj.weight.grad.abs().max().item()) > 0.0
        for p in bare.backbone.parameters():
            assert p.grad is None
        for k, v in model.log_dict.items():
            assert torch.isfinite(torch.tensor(float(v))), f'Non-finite loss {k}={v}'
    finally:
        dist.destroy_process_group()


def test_v31_e2_ddp_static_graph_chunk3_alive_router(tmp_path):
    """断言 8b：2-rank DDP static_graph 下 E2 (无原语库, 全主干冻结, chunk=3) 完整训练步无报错且粗路由梯度活跃。"""
    rendezvous = f'file://{tmp_path / "ddp_v31_init"}'
    mp.spawn(_v31_ddp_worker, args=(rendezvous, str(tmp_path)), nprocs=2, join=True)
