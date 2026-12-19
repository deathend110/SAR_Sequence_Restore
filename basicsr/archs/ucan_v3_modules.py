"""UCAN-v3 (UCAN-APWR: Aperture-Physics & Wavelet-Retrieval UCAN) 核心模块实现。

包含三大物理-数学双闭环组件与辅助原语：
1. M1 DecAdaptController：解码端（RG3/RG4）零初始化低秩适配（LoRA）、2D 轴向 RoPE 混合与注意力输出端去杂波 Sigmoid 门控；
2. M2 AperturePhysicsCalibrator（Stage 1 AP-Calib）：600px 合成孔径连续先验、H 锚点引导 6 强度分箱逐段非线性校准、距离-方位正交可分离频谱调制与重叠共识门控；
3. M3 WaveletDiffSparseRetriever（Stage 2 WDSR-HLR）：正交 2D Haar DWT/iDWT 无损分解重构、全图跨行 Top-K 稀疏 H-Bank 双路差分注意力与 M=64 物理散射原语库。

所有模块均严格满足：
- iter 0 零初始化恒等映射（与单帧预训练底座 A_init 输出差 < 1e-6）；
- 9 帧严格置换等变性、极端来源屏蔽安全兜底与在线块因果 Causal_L1 零未来泄漏；
- 兼容 BF16 自动混合精度（FFT / Softmax / DWT 关键数值路径受保护）。
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from basicsr.data.sar_sequence_dataset import DEFAULT_H_INTERVALS
from basicsr.losses.sar_loss import compute_synthetic_aperture_quality
from basicsr.utils.sar_geometry import resolve_sar_geometry
from .arch_util import trunc_normal_


# =============================================================================
# 0. 基础物理先验与精确正交 2D Haar 小波原语
# =============================================================================


def haar_dwt2d(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """纯 PyTorch 精确正交归一化 2D Haar 小波分解（能量守恒、零模糊、无外部依赖）。

    Args:
        x: [..., H, W] 张量（H, W 均为偶数）
    Returns:
        (ll, lh, hl, hh)，各形状 [..., H//2, W//2]
    """
    if x.shape[-2] % 2 != 0 or x.shape[-1] % 2 != 0:
        raise ValueError(f'haar_dwt2d requires even H and W, got {tuple(x.shape[-2:])}')
    x00 = x[..., 0::2, 0::2]
    x01 = x[..., 0::2, 1::2]
    x10 = x[..., 1::2, 0::2]
    x11 = x[..., 1::2, 1::2]
    ll = 0.5 * (x00 + x01 + x10 + x11)
    lh = 0.5 * (x00 + x01 - x10 - x11)
    hl = 0.5 * (x00 - x01 + x10 - x11)
    hh = 0.5 * (x00 - x01 - x10 + x11)
    return ll, lh, hl, hh


def haar_idwt2d(
    ll: torch.Tensor,
    lh: torch.Tensor,
    hl: torch.Tensor,
    hh: torch.Tensor,
) -> torch.Tensor:
    """纯 PyTorch 精确正交 2D Haar 逆小波重构（全 out-of-place 张量操作，安全支持 autograd/BF16）。"""
    x00 = 0.5 * (ll + lh + hl + hh)
    x01 = 0.5 * (ll + lh - hl - hh)
    x10 = 0.5 * (ll - lh + hl - hh)
    x11 = 0.5 * (ll - lh - hl + hh)
    top = torch.stack((x00, x01), dim=-1).reshape(*ll.shape[:-1], ll.shape[-1] * 2)
    bot = torch.stack((x10, x11), dim=-1).reshape(*ll.shape[:-1], ll.shape[-1] * 2)
    return torch.stack((top, bot), dim=-2).reshape(*ll.shape[:-2], ll.shape[-2] * 2, ll.shape[-1] * 2)


def _indicator_h_extended(
    g: torch.Tensor,
    valid_margin: float = 344.0,
    logic_length: float = 1536.0,
    h_intervals: tuple[tuple[int, int], ...] = DEFAULT_H_INTERVALS,
) -> torch.Tensor:
    """扩展物理慢时间坐标 g 处的原始高量化指示函数 I_H(g) ∈ {0, 1}。"""
    is_h = (g >= -float(valid_margin)) & (g < 0.0)
    for h0, h1 in h_intervals:
        is_h = is_h | ((g >= float(h0)) & (g < float(h1)))
    is_h = is_h | ((g >= float(logic_length)) & (g < float(logic_length) + float(valid_margin)))
    return is_h.to(torch.float32)


def compute_aperture_priors(
    frame_ids: torch.Tensor,
    width: int,
    token_quality: torch.Tensor | None = None,
    aperture_length: float = 600.0,
    frame_width: int = 512,
    stride: int = 128,
    valid_margin: float = 344.0,
    logic_length: float = 1536.0,
    h_intervals: tuple[tuple[int, int], ...] = DEFAULT_H_INTERVALS,
    use_step_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """计算 3 通道连续孔径物理先验 P_ap = [q_ap, |d_g q_ap|_norm, q_raw]。

    Returns:
        p_ap:  [B, T, 3, 1, W] float32
        q_ap:  [B, T, 1, 1, W] float32
        q_raw: [B, T, 1, 1, W] float32
    """
    device = frame_ids.device
    bsz, t_count = frame_ids.shape
    col_scale = float(frame_width) / float(width)
    x_centers = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) * col_scale
    g_centers = frame_ids.to(torch.float32).unsqueeze(-1) * float(stride) + x_centers.view(1, 1, width)

    if token_quality is not None:
        q_t = token_quality.to(device=device, dtype=torch.float32)
        if q_t.dim() == 5:
            q_strip = q_t.mean(dim=2).squeeze(-1)  # [B, T, gw]
        elif q_t.dim() == 4:
            q_strip = q_t.squeeze(-1)
        else:
            q_strip = q_t
        q_raw = F.interpolate(
            q_strip.reshape(bsz * t_count, 1, -1),
            size=width,
            mode='nearest',
        ).reshape(bsz, t_count, 1, 1, width).clamp(0.0, 1.0)
    else:
        q_raw = _indicator_h_extended(
            g_centers, valid_margin=0.0, logic_length=logic_length, h_intervals=h_intervals
        ).unsqueeze(2).unsqueeze(2)

    if use_step_only:
        q_ap = q_raw
        g_grad = torch.zeros_like(q_raw)
    else:
        q_ap = compute_synthetic_aperture_quality(
            frame_ids,
            width=width,
            frame_width=frame_width,
            stride=stride,
            aperture_length=aperture_length,
            valid_margin=valid_margin,
            logic_length=logic_length,
            h_intervals=h_intervals,
        )
        half_ap = 0.5 * float(aperture_length)
        ih_r = _indicator_h_extended(
            g_centers + half_ap, valid_margin=valid_margin, logic_length=logic_length, h_intervals=h_intervals
        )
        ih_l = _indicator_h_extended(
            g_centers - half_ap, valid_margin=valid_margin, logic_length=logic_length, h_intervals=h_intervals
        )
        g_grad = (ih_r - ih_l).abs().unsqueeze(2).unsqueeze(2)

    p_ap = torch.cat([q_ap, g_grad, q_raw], dim=2)
    return p_ap, q_ap, q_raw


def _masked_frame_flags(
    frame_ids: torch.Tensor,
    masked_source_frames: torch.Tensor | Sequence[int] | None,
) -> torch.Tensor | None:
    """将 masked_source_frames 转为与 frame_ids 同形状的布尔掩膜 [B, T]。"""
    if masked_source_frames is None:
        return None
    if not torch.is_tensor(masked_source_frames):
        if len(masked_source_frames) == 0:
            return None
        masked_t = torch.tensor(list(masked_source_frames), dtype=torch.long, device=frame_ids.device)
    else:
        if masked_source_frames.numel() == 0:
            return None
        masked_t = masked_source_frames.to(device=frame_ids.device, dtype=torch.long)
    return (frame_ids.unsqueeze(-1) == masked_t.view(1, 1, -1)).any(dim=-1)


# =============================================================================
# 1. 模块 M1：解码端微创适配（Dec-Adapt: LoRA + 2D Axial RoPE + Post-SDPA Sigmoid Gate）
# =============================================================================


class ZeroInitLoRALinear(nn.Module):
    """零初始化低秩线性旁路：h_delta = (scale / rank) * B(A(h))，iter 0 严格输出 0。"""

    def __init__(self, in_features: int, out_features: int, rank: int = 8, scale: float = 4.0):
        super().__init__()
        self.rank = int(rank)
        self.scaling = float(scale) / float(rank)
        self.lora_a = nn.Linear(in_features, self.rank, bias=False)
        self.lora_b = nn.Linear(self.rank, out_features, bias=False)
        nn.init.normal_(self.lora_a.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.lora_b.weight)

    def reset_zero_init_branches(self):
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lora_b(self.lora_a(x)) * self.scaling


class ZeroInitLoRAConv1x1(nn.Module):
    """零初始化 1x1 卷积低秩旁路，用于 LKSA 通道融合层微创适配。"""

    def __init__(self, in_channels: int, out_channels: int, rank: int = 4, scale: float = 4.0):
        super().__init__()
        self.rank = int(rank)
        self.scaling = float(scale) / float(rank)
        self.lora_a = nn.Conv2d(in_channels, self.rank, kernel_size=1, bias=False)
        self.lora_b = nn.Conv2d(self.rank, out_channels, kernel_size=1, bias=False)
        nn.init.normal_(self.lora_a.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.lora_b.weight)

    def reset_zero_init_branches(self):
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lora_b(self.lora_a(x)) * self.scaling


class AxialRoPE2DMixer(nn.Module):
    """2D 轴向旋转位置编码平滑升级器（RoPE-ViT, ECCV 2024）。

    将 head_dim=48 的 24 组频率均分为距离轴 y（12 组）与方位轴 x（12 组），
    使用零初始化门控参数 eta 平滑融合原有 1D FourierEmbedding 与 2D 轴向 RoPE：
        PE_mix(u) = (1 - tanh(eta)) * FE_1D(u) + tanh(eta) * RoPE_2D(u; y, x)
    """

    def __init__(self, head_dim: int = 48, rope_theta: float = 10000.0):
        super().__init__()
        if head_dim % 4 != 0:
            raise ValueError(f'AxialRoPE2DMixer requires head_dim divisible by 4, got {head_dim}')
        self.head_dim = int(head_dim)
        self.axis_dim = self.head_dim // 2
        self.rope_theta = float(rope_theta)
        inv_freq = 1.0 / (
            self.rope_theta ** (torch.arange(0, self.axis_dim, 2, dtype=torch.float32) / float(self.axis_dim))
        )
        self.register_buffer('inv_freq', inv_freq, persistent=False)
        self.eta = nn.Parameter(torch.zeros(1))
        self._cache: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def reset_zero_init_branches(self):
        nn.init.zeros_(self.eta)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def _get_2d_sin_cos(
        self, h: int, w: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (h, w, str(device))
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        inv_f = self.inv_freq.to(device=device, dtype=torch.float32)
        y = torch.arange(h, device=device, dtype=torch.float32)
        x = torch.arange(w, device=device, dtype=torch.float32)
        fy = torch.outer(y, inv_f)[:, None, :].expand(h, w, -1).reshape(h * w, -1)
        fx = torch.outer(x, inv_f)[None, :, :].expand(h, w, -1).reshape(h * w, -1)
        fy = torch.cat((fy, fy), dim=-1)[None, None, :, :]
        fx = torch.cat((fx, fx), dim=-1)[None, None, :, :]
        res = (fy.sin(), fy.cos(), fx.sin(), fx.cos())
        if len(self._cache) < 16:
            self._cache[key] = res
        return res

    def forward(self, u: torch.Tensor, u_1d: torch.Tensor, h: int, w: int) -> torch.Tensor:
        with torch.autocast(u.device.type, enabled=False):
            u_f = u.float()
            sin_y, cos_y, sin_x, cos_x = self._get_2d_sin_cos(h, w, u.device)
            u_y, u_x = u_f.chunk(2, dim=-1)
            rot_y = u_y * cos_y - self._rotate_half(u_y) * sin_y
            rot_x = u_x * cos_x - self._rotate_half(u_x) * sin_x
            u_2d = torch.cat((rot_y, rot_x), dim=-1)
            mix = torch.tanh(self.eta.float())
            out = (1.0 - mix) * u_1d.float() + mix * u_2d
        return out.to(dtype=u_1d.dtype)


class PostSDPASigmoidGate(nn.Module):
    """注意力输出端去杂波 Sigmoid 门控（GatedAttention, NeurIPS 2025 Oral）。

    O_tilde = O_attn * sigmoid(W_g * X_in + b_g) / sigmoid(b_init)，
    W_g = 0, b_g = +2.0 保证 iter 0 门控因子严格等于 1.0 且第 1 步即具备非零梯度。
    """

    def __init__(self, dim: int, init_bias: float = 2.0):
        super().__init__()
        self.dim = int(dim)
        self.init_bias = float(init_bias)
        self.inv_init_sigmoid = 1.0 / (1.0 / (1.0 + math.exp(-self.init_bias)))
        self.gate_proj = nn.Linear(self.dim, self.dim, bias=True)
        self.reset_zero_init_branches()

    def reset_zero_init_branches(self):
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, self.init_bias)

    def forward(self, o_attn: torch.Tensor, x_in: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self.gate_proj(x_in).float()) * self.inv_init_sigmoid
        return (o_attn.float() * gate).to(dtype=o_attn.dtype)


class DecAdaptController(nn.Module):
    """管理解码端（rg_3, rg_4）全部微创适配器，并通过非注册字典挂载至骨干子模块。

    该设计确保 self.backbone.state_dict() 保持与原始 UCAN 100% 键名一致，
    同时所有可训适配器参数统一归属 UCANSequence.dec_adapt，支持 DDP/EMA/checkpoint。
    """

    def __init__(
        self,
        backbone: nn.Module,
        lora_rank: int = 8,
        lora_scale: float = 4.0,
        use_2d_rope: bool = True,
        use_sigmoid_gate: bool = True,
        target_groups: Sequence[str] = ('rg_3', 'rg_4'),
    ):
        super().__init__()
        self.lora_rank = int(lora_rank)
        self.lora_scale = float(lora_scale)
        self.use_2d_rope = bool(use_2d_rope)
        self.use_sigmoid_gate = bool(use_sigmoid_gate)
        self.target_groups = tuple(target_groups)

        self.adapters = nn.ModuleDict()
        self._rope_keys: list[str] = []
        self._attach_to_backbone(backbone)

    @staticmethod
    def _set_hook(mod: nn.Module, slot: str, adapter: nn.Module):
        hooks = getattr(mod, '_v3_adapters', None)
        if hooks is None:
            hooks = {}
            setattr(mod, '_v3_adapters', hooks)
        hooks[slot] = adapter

    def _register(self, key: str, mod: nn.Module, slot: str, adapter: nn.Module):
        self.adapters[key] = adapter
        self._set_hook(mod, slot, adapter)

    def _attach_to_backbone(self, backbone: nn.Module):
        r = self.lora_rank
        s = self.lora_scale
        for rg_name in self.target_groups:
            rg = getattr(backbone, rg_name, None)
            if rg is None:
                continue
            layer = rg.residual_group
            # 1. 大窗口注意力 attn1
            attn1 = layer.attn1
            if r > 0:
                self._register(
                    f'{rg_name}_attn1_qkv',
                    attn1,
                    'qkv_lora',
                    ZeroInitLoRALinear(attn1.dim, attn1.dim * 3, rank=r, scale=s),
                )
                self._register(
                    f'{rg_name}_attn1_proj',
                    attn1,
                    'proj_lora',
                    ZeroInitLoRALinear(attn1.dim, attn1.dim, rank=r, scale=s),
                )
            if self.use_sigmoid_gate:
                self._register(
                    f'{rg_name}_attn1_gate',
                    attn1,
                    'post_sdpa_gate',
                    PostSDPASigmoidGate(attn1.dim, init_bias=2.0),
                )

            # 2. HybridBlock 中的窗口注意力与线性注意力（SDFL / DFRL）
            for b_idx, blk in enumerate(layer.blocks):
                wm = blk.win_mhsa
                if r > 0:
                    if hasattr(wm, 'to_qkv'):
                        self._register(
                            f'{rg_name}_b{b_idx}_wm_qkv',
                            wm,
                            'qkv_lora',
                            ZeroInitLoRALinear(wm.dim, wm.dim * 3, rank=r, scale=s),
                        )
                    elif hasattr(wm, 'v'):
                        self._register(
                            f'{rg_name}_b{b_idx}_wm_v',
                            wm,
                            'v_lora',
                            ZeroInitLoRALinear(wm.dim, wm.dim, rank=r, scale=s),
                        )
                    self._register(
                        f'{rg_name}_b{b_idx}_wm_proj',
                        wm,
                        'proj_lora',
                        ZeroInitLoRALinear(wm.dim, wm.dim, rank=r, scale=s),
                    )
                if self.use_sigmoid_gate:
                    self._register(
                        f'{rg_name}_b{b_idx}_wm_gate',
                        wm,
                        'post_sdpa_gate',
                        PostSDPASigmoidGate(wm.dim, init_bias=2.0),
                    )

                la = blk.l_attn
                if r > 0:
                    self._register(
                        f'{rg_name}_b{b_idx}_la_proj',
                        la,
                        'proj_lora',
                        ZeroInitLoRALinear(la.dim, la.dim, rank=r, scale=s),
                    )
                if self.use_2d_rope:
                    rope_key = f'{rg_name}_b{b_idx}_rope2d'
                    rope_dim = la.head_dim * 2
                    self._register(rope_key, la, 'rope2d', AxialRoPE2DMixer(head_dim=rope_dim))
                    self._rope_keys.append(rope_key)

            # 3. LKSA 通道 1x1 卷积轻量化适配
            if r > 0:
                lksa_r = max(2, min(4, r))
                for c_idx, cvl in enumerate(layer.blocks_2):
                    ch_dim = cvl.channel.in_channels
                    self._register(
                        f'{rg_name}_lksa{c_idx}_ch',
                        cvl,
                        'channel_lora',
                        ZeroInitLoRAConv1x1(ch_dim, ch_dim, rank=lksa_r, scale=s),
                    )

    def reset_zero_init_branches(self):
        for adapter in self.adapters.values():
            if hasattr(adapter, 'reset_zero_init_branches'):
                adapter.reset_zero_init_branches()

    def get_rope_mix_mean(self) -> float:
        if not self._rope_keys:
            return 0.0
        vals = [float(torch.tanh(self.adapters[k].eta.detach().float()).item()) for k in self._rope_keys]
        return float(sum(vals) / len(vals))


# =============================================================================
# 2. 模块 M2：Stage 1 孔径物理与强度分箱正交频空校准（AP-Calib）
# =============================================================================


class _StripCrossFrameBlock(nn.Module):
    """轻量跨帧条带 Transformer 层，含物理帧距/地面距偏置与因果/屏蔽掩膜。"""

    def __init__(
        self,
        dim: int = 96,
        num_heads: int = 4,
        ffn_ratio: float = 1.0,
        max_frame_rel: int = 8,
        max_ground_rel: int = 11,
    ):
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.max_frame_rel = int(max_frame_rel)
        self.max_ground_rel = int(max_ground_rel)

        self.ln1 = nn.LayerNorm(self.dim)
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim, bias=True)
        self.rel_frame_table = nn.Parameter(torch.zeros(2 * self.max_frame_rel + 1, self.num_heads))
        self.rel_ground_table = nn.Parameter(torch.zeros(2 * self.max_ground_rel + 1, self.num_heads))

        self.ln2 = nn.LayerNorm(self.dim)
        hidden = max(self.dim, int(round(self.dim * ffn_ratio)))
        self.ffn = nn.Sequential(
            nn.Linear(self.dim, hidden, bias=True),
            nn.GELU(),
            nn.Linear(hidden, self.dim, bias=True),
        )

    def reset_zero_init_branches(self):
        nn.init.zeros_(self.rel_frame_table)
        nn.init.zeros_(self.rel_ground_table)

    def forward(
        self,
        z: torch.Tensor,
        t_idx: torch.Tensor,
        s_idx: torch.Tensor,
        masked_src_tok: torch.Tensor | None = None,
        causal_lookahead: int | None = None,
    ) -> torch.Tensor:
        bsz, n_tok, _ = z.shape
        x = self.ln1(z)
        qkv = self.qkv(x).reshape(bsz, n_tok, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        dt = (t_idx.unsqueeze(2) - t_idx.unsqueeze(1)).clamp(-self.max_frame_rel, self.max_frame_rel) + self.max_frame_rel
        ds = (s_idx.unsqueeze(2) - s_idx.unsqueeze(1)).clamp(-self.max_ground_rel, self.max_ground_rel) + self.max_ground_rel
        bias = (self.rel_frame_table[dt] + self.rel_ground_table[ds]).permute(0, 3, 1, 2).float()

        logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale + bias

        block = None
        if masked_src_tok is not None and masked_src_tok.any():
            # 禁止跨帧读取被屏蔽帧，始终保留自身 token 防止 softmax 全 -inf
            eye = torch.eye(n_tok, dtype=torch.bool, device=z.device).unsqueeze(0)
            block = masked_src_tok.unsqueeze(1) & (~eye)
        if causal_lookahead is not None:
            future_block = t_idx.unsqueeze(1) > (t_idx.unsqueeze(2) + int(causal_lookahead))
            block = future_block if block is None else (block | future_block)
        if block is not None:
            logits = logits.masked_fill(block.unsqueeze(1), float('-inf'))

        attn = torch.softmax(logits, dim=-1).to(dtype=v.dtype)
        out = torch.matmul(attn, v).permute(0, 2, 1, 3).reshape(bsz, n_tok, self.dim)
        z = z + self.proj(out)
        z = z + self.ffn(self.ln2(z))
        return z


class OrthoSepSpectralMod(nn.Module):
    """距离向 (f_y) 与方位向 (f_x) 正交可分离二维频谱调制（严格独立于高度 H=128/512）。

    v3.1 可选 spatial_aperture_gate=True：在保持全局 rfft2 无边界振铃优势的同时，
    根据逐列合成孔径先验 p_ap 预测通道-列级空间门控，避免混合帧中 L 区频谱补偿误伤同帧 H 列。
    """

    def __init__(
        self,
        in_ch: int = 48,
        cond_dim: int = 99,
        freq_bins_y: int = 8,
        freq_bins_x: int = 8,
        spatial_aperture_gate: bool = False,
    ):
        super().__init__()
        self.in_ch = int(in_ch)
        self.freq_bins_y = int(freq_bins_y)
        self.freq_bins_x = int(freq_bins_x)
        self.spatial_aperture_gate = bool(spatial_aperture_gate)
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, 16, bias=True),
            nn.GELU(),
            nn.Linear(16, self.in_ch * (self.freq_bins_y + self.freq_bins_x), bias=True),
        )
        # 零初始化 1x1 出口投射保证 iter 0 严格恒等且 iter 1 即具非零梯度
        self.spec_out = nn.Conv2d(self.in_ch, self.in_ch, kernel_size=1, bias=False)
        if self.spatial_aperture_gate:
            # 基于 3 通道孔径先验预测列级空间门控，抑制纯 H 列不必要的频域扰动
            self.col_gate_proj = nn.Linear(3, self.in_ch, bias=True)
        else:
            self.col_gate_proj = None
        self._basis_y_cache: dict[tuple[int, str], torch.Tensor] = {}
        self._basis_x_cache: dict[tuple[int, str], torch.Tensor] = {}

    def reset_zero_init_branches(self):
        nn.init.zeros_(self.spec_out.weight)
        if self.col_gate_proj is not None:
            nn.init.zeros_(self.col_gate_proj.weight)
            nn.init.zeros_(self.col_gate_proj.bias)

    def _get_1d_basis(self, freqs_01: torch.Tensor, num_bins: int) -> torch.Tensor:
        """构造 [num_bins, N_freq] 一维线性三角插值基底，每列权重和严格等于 1。"""
        pos = freqs_01.clamp(0.0, 1.0) * float(num_bins - 1)
        idx_low = torch.floor(pos).long().clamp(0, num_bins - 2)
        alpha = pos - idx_low.to(torch.float32)
        basis = torch.zeros((num_bins, freqs_01.numel()), device=freqs_01.device, dtype=torch.float32)
        basis.scatter_add_(0, idx_low.unsqueeze(0), (1.0 - alpha).unsqueeze(0))
        basis.scatter_add_(0, (idx_low + 1).unsqueeze(0), alpha.unsqueeze(0))
        return basis

    def _get_axes_basis(self, height: int, width: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        ky = (height, str(device))
        by = self._basis_y_cache.get(ky)
        if by is None:
            fy = torch.fft.fftfreq(height, d=1.0, device=device, dtype=torch.float32).abs() * 2.0
            by = self._get_1d_basis(fy, self.freq_bins_y)
            if len(self._basis_y_cache) < 16:
                self._basis_y_cache[ky] = by

        kx = (width, str(device))
        bx = self._basis_x_cache.get(kx)
        if bx is None:
            fx = torch.fft.rfftfreq(width, d=1.0, device=device, dtype=torch.float32) * 2.0
            bx = self._get_1d_basis(fx, self.freq_bins_x)
            if len(self._basis_x_cache) < 16:
                self._basis_x_cache[kx] = bx
        return by, bx

    def forward(
        self,
        f_rad: torch.Tensor,
        frame_cond: torch.Tensor,
        p_ap: torch.Tensor | None = None,
        return_telemetry: bool = False,
    ) -> tuple[torch.Tensor, float]:
        """f_rad: [B, T, C, H, W], frame_cond: [B, T, cond_dim], p_ap: [B, T, 3, 1, W] 可选。"""
        bsz, t_count, ch, height, width = f_rad.shape
        raw = self.cond_mlp(frame_cond).reshape(bsz * t_count, ch, self.freq_bins_y + self.freq_bins_x).float()
        g_y_bins, g_x_bins = torch.split(raw, [self.freq_bins_y, self.freq_bins_x], dim=-1)

        by, bx = self._get_axes_basis(height, width, f_rad.device)
        g_y = torch.einsum('bck,kh->bch', g_y_bins, by)  # [BT, C, H]
        g_x = torch.einsum('bck,kw->bcw', g_x_bins, bx)  # [BT, C, W//2+1]
        m_spec = 1.0 + 0.4 * torch.tanh(g_y.unsqueeze(-1) + g_x.unsqueeze(-2))

        x_f32 = f_rad.reshape(bsz * t_count, ch, height, width).float()
        spec = torch.fft.rfft2(x_f32, norm='ortho')
        spec_spatial = torch.fft.irfft2(spec * m_spec, s=(height, width), norm='ortho').to(dtype=f_rad.dtype)
        delta = self.spec_out(spec_spatial).reshape(bsz, t_count, ch, height, width)
        if self.col_gate_proj is not None and p_ap is not None:
            # 列级孔径空间门控：L 列 (1-q_ap 大) 放行，纯 H 列抑制冗余频域改写
            p_col = p_ap.squeeze(3).permute(0, 1, 3, 2).to(dtype=f_rad.dtype)  # [B, T, W, 3]
            q_col = p_ap[:, :, 0:1, :, :].float()  # [B, T, 1, 1, W]
            col_logits = self.col_gate_proj(p_col).float().permute(0, 1, 3, 2).unsqueeze(3)  # [B, T, C, 1, W]
            col_gate = torch.sigmoid(col_logits + 2.0 * (1.0 - q_col) - 0.8).to(dtype=delta.dtype)
            delta = delta * col_gate
        out = f_rad + delta
        rms = float(delta.detach().float().square().mean().sqrt().item()) if return_telemetry else 0.0
        return out, rms


class OverlapConsensusGate(nn.Module):
    """同地面条带 s=t+k 跨视角质量加权共识门控（DWConv3x3 + 零初始化残差投射）。

    v3.1 可选 mask_single_view=True：当某条带无其他可见重叠帧（如 s=0/11 或 isolate_f4）时，
    显式置零残差，杜绝 dw_conv/gate_conv 偏置向单视角区域注入常数伪信号。
    """

    def __init__(self, in_ch: int = 48, grid_w: int = 4, mask_single_view: bool = False):
        super().__init__()
        self.in_ch = int(in_ch)
        self.grid_w = int(grid_w)
        self.mask_single_view = bool(mask_single_view)
        self.score_mlp = nn.Sequential(
            nn.Linear(self.in_ch + 3, 16, bias=True),
            nn.GELU(),
            nn.Linear(16, 1, bias=True),
        )
        self.quality_logit_scale = nn.Parameter(torch.tensor(4.0))
        self.dw_conv = nn.Conv2d(self.in_ch, self.in_ch, kernel_size=3, padding=1, groups=self.in_ch, bias=True)
        self.gate_conv = nn.Conv2d(self.in_ch, self.in_ch, kernel_size=1, bias=True)
        self.out_proj = nn.Conv2d(self.in_ch, self.in_ch, kernel_size=1, bias=False)

    def reset_zero_init_branches(self):
        nn.init.zeros_(self.out_proj.weight)

    def forward(
        self,
        u: torch.Tensor,
        ap_strip: torch.Tensor,
        t_idx: torch.Tensor,
        s_idx: torch.Tensor,
        masked_src_tok: torch.Tensor | None = None,
        causal_lookahead: int | None = None,
    ) -> torch.Tensor:
        """u: [B, T, C, H, W], ap_strip: [B, T*gw, 3]。"""
        bsz, t_count, ch, height, width = u.shape
        w_strip = width // self.grid_w
        n_tok = t_count * self.grid_w

        strips = (
            u.reshape(bsz, t_count, ch, height, self.grid_w, w_strip)
            .permute(0, 1, 4, 2, 3, 5)
            .reshape(bsz, n_tok, ch, height, w_strip)
        )
        strip_desc = strips.mean(dim=(-2, -1))
        rel_score = self.score_mlp(torch.cat([strip_desc, ap_strip.to(strip_desc.dtype)], dim=-1)).squeeze(-1).float()
        rel_score = rel_score + self.quality_logit_scale.float() * ap_strip[:, :, 0].float()

        same_ground = s_idx.unsqueeze(2) == s_idx.unsqueeze(1)
        if masked_src_tok is not None and masked_src_tok.any():
            same_frame = t_idx.unsqueeze(2) == t_idx.unsqueeze(1)
            allow = same_ground & (same_frame | (~masked_src_tok.unsqueeze(1)))
        else:
            allow = same_ground
        if causal_lookahead is not None:
            allow = allow & (t_idx.unsqueeze(1) <= (t_idx.unsqueeze(2) + int(causal_lookahead)))

        logits = rel_score.unsqueeze(1).expand(bsz, n_tok, n_tok).masked_fill(~allow, float('-inf'))
        weights = torch.softmax(logits, dim=-1).to(dtype=strips.dtype)

        strips_flat = strips.reshape(bsz, n_tok, ch * height * w_strip)
        agg_flat = torch.bmm(weights, strips_flat)
        diff = (agg_flat - strips_flat).reshape(bsz * n_tok, ch, height, w_strip)
        gated = F.gelu(self.dw_conv(diff)) * torch.sigmoid(self.gate_conv(diff))
        delta_strips = self.out_proj(gated).reshape(bsz, t_count, self.grid_w, ch, height, w_strip)
        if self.mask_single_view:
            # 仅存在 >=2 个可见同地面视角时启用重叠共识，单视角区域严格零增量
            has_multi = (allow.sum(dim=-1) > 1).reshape(bsz, t_count, self.grid_w, 1, 1, 1).to(dtype=delta_strips.dtype)
            delta_strips = delta_strips * has_multi
        delta_u = delta_strips.permute(0, 1, 3, 4, 2, 5).reshape(bsz, t_count, ch, height, width)
        return u + delta_u


class AperturePhysicsCalibrator(nn.Module):
    """Stage 1 (M2): 孔径物理与强度分箱正交频空校准模块（AP-Calib）。"""

    def __init__(
        self,
        in_ch: int = 48,
        strip_dim: int = 96,
        num_heads: int = 4,
        num_layers: int = 2,
        num_frames: int = 9,
        grid_w: int = 4,
        num_intensity_bins: int = 6,
        freq_bins_y: int = 8,
        freq_bins_x: int = 8,
        enable_overlap_gate: bool = True,
        aperture_length: float | None = None,
        causal_mode: str = 'full',
        use_step_prior_linear_film: bool = False,
        spectral_aperture_gate: bool = False,
        mask_single_view_overlap: bool = False,
        frame_height: int | None = None,
        frame_width: int | None = None,
        frame_step: int | None = None,
        valid_margin: float | None = None,
        logic_length: float | None = None,
        h_intervals: tuple[tuple[int, int], ...] | list[list[int]] | None = None,
    ):
        super().__init__()
        self.geom = resolve_sar_geometry(
            num_frames=num_frames,
            frame_height=frame_height,
            frame_width=frame_width,
            frame_step=frame_step,
            grid_w=grid_w,
            logic_length=logic_length,
            valid_margin=valid_margin,
            aperture_length=aperture_length,
            h_intervals=h_intervals,
        )
        self.in_ch = int(in_ch)
        self.strip_dim = int(strip_dim)
        self.grid_w = self.geom.grid_w
        self.num_frames = self.geom.num_frames
        self.use_step_prior_linear_film = bool(use_step_prior_linear_film)
        self.num_intensity_bins = 1 if self.use_step_prior_linear_film else int(num_intensity_bins)
        self.aperture_length = self.geom.aperture_length
        self.causal_mode = str(causal_mode).lower()
        if self.causal_mode not in ('full', 'causal_l1'):
            raise ValueError(f'Unsupported causal_mode: {self.causal_mode}')

        raw_strip_dim = self.in_ch * 4 + 3
        self.tok_norm = nn.LayerNorm(raw_strip_dim)
        self.tok_proj = nn.Linear(raw_strip_dim, self.strip_dim, bias=True)
        self.frame_embed = nn.Embedding(self.num_frames, self.strip_dim)
        self.col_embed = nn.Embedding(self.grid_w, self.strip_dim)

        self.layers = nn.ModuleList([
            _StripCrossFrameBlock(
                dim=self.strip_dim,
                num_heads=num_heads,
                ffn_ratio=1.0,
                max_frame_rel=self.num_frames - 1,
                max_ground_rel=(self.num_frames - 1) + (self.grid_w - 1),
            )
            for _ in range(int(num_layers))
        ])
        self.delta_ln = nn.LayerNorm(self.strip_dim)

        # 强度分箱逐段非线性校准头（6 锚点覆盖极暗杂波底 -> 极亮角反射器峰值）
        ctrl_dim = 32
        self.ctrl_proj = nn.Sequential(
            nn.Linear(self.strip_dim + 3, ctrl_dim, bias=True),
            nn.GELU(),
        )
        self.bin_head = nn.Linear(ctrl_dim, self.num_intensity_bins * 2 * self.in_ch, bias=True)
        if self.num_intensity_bins > 1:
            centers = torch.linspace(-1.5, 2.5, self.num_intensity_bins, dtype=torch.float32)
            self.register_buffer('bin_centers', centers, persistent=False)
            self.bin_log_beta = nn.Parameter(torch.full((self.num_intensity_bins,), math.log(2.0)))
        else:
            self.register_buffer('bin_centers', torch.zeros(1, dtype=torch.float32), persistent=False)
            self.bin_log_beta = None

        self.spectral_mod = OrthoSepSpectralMod(
            in_ch=self.in_ch,
            cond_dim=self.strip_dim + 3,
            freq_bins_y=freq_bins_y,
            freq_bins_x=freq_bins_x,
            spatial_aperture_gate=spectral_aperture_gate,
        )
        self.overlap_gate = (
            OverlapConsensusGate(
                in_ch=self.in_ch,
                grid_w=self.grid_w,
                mask_single_view=mask_single_view_overlap,
            )
            if enable_overlap_gate
            else None
        )

        self._init_weights()
        self.reset_zero_init_branches()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                trunc_normal_(m.weight, std=0.02)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def reset_zero_init_branches(self):
        for layer in self.layers:
            layer.reset_zero_init_branches()
        nn.init.zeros_(self.bin_head.weight)
        nn.init.zeros_(self.bin_head.bias)
        self.spectral_mod.reset_zero_init_branches()
        if self.overlap_gate is not None:
            self.overlap_gate.reset_zero_init_branches()

    def forward(
        self,
        f_enc: torch.Tensor,
        frame_ids: torch.Tensor | None = None,
        token_quality: torch.Tensor | None = None,
        masked_source_frames: torch.Tensor | Sequence[int] | None = None,
        return_telemetry: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """返回 (f_cal, q_ap, telemetry_dict)。"""
        bsz, t_count, ch, height, width = f_enc.shape
        device = f_enc.device
        if frame_ids is None:
            frame_ids = torch.arange(t_count, dtype=torch.long, device=device).unsqueeze(0).expand(bsz, t_count)
        else:
            frame_ids = frame_ids.to(device=device, dtype=torch.long)

        # 1. 合成孔径连续先验 [B, T, 3, 1, W]
        p_ap, q_ap, _ = compute_aperture_priors(
            frame_ids=frame_ids,
            width=width,
            token_quality=token_quality,
            aperture_length=self.geom.aperture_length,
            frame_width=self.geom.frame_width,
            stride=self.geom.frame_step,
            valid_margin=self.geom.valid_margin,
            logic_length=self.geom.logic_length,
            h_intervals=self.geom.h_intervals,
            use_step_only=self.use_step_prior_linear_film,
        )

        # 2. 提取 36 个条带统计描述符 [B, T, 4, 195] -> [B, 36, 96]
        if width % self.grid_w != 0:
            raise ValueError(f'Width {width} must be divisible by grid_w={self.grid_w}')
        w_strip = width // self.grid_w
        strips = (
            f_enc.reshape(bsz, t_count, ch, height, self.grid_w, w_strip)
            .permute(0, 1, 4, 2, 3, 5)
            .float()
        )
        mu = strips.mean(dim=(-2, -1))
        centered = strips - mu.unsqueeze(-1).unsqueeze(-1)
        std = torch.sqrt(centered.square().mean(dim=(-2, -1)) + 1e-6)
        low_q = F.relu(-centered).mean(dim=(-2, -1))
        high_q = torch.sqrt(F.relu(centered).square().mean(dim=(-2, -1)) + 1e-6)
        ap_strip = p_ap.squeeze(3).reshape(bsz, t_count, 3, self.grid_w, w_strip).mean(dim=-1).permute(0, 1, 3, 2)

        raw_desc = torch.cat([mu, std, low_q, high_q, ap_strip], dim=-1).to(dtype=f_enc.dtype)
        z_raw = self.tok_proj(self.tok_norm(raw_desc))

        col_ids = torch.arange(self.grid_w, dtype=torch.long, device=device).view(1, 1, self.grid_w).expand(bsz, t_count, self.grid_w)
        frame_grid = frame_ids.unsqueeze(-1).expand(bsz, t_count, self.grid_w)
        s_grid = frame_grid + col_ids
        z0 = (z_raw + self.frame_embed(frame_grid) + self.col_embed(col_ids)).reshape(bsz, t_count * self.grid_w, self.strip_dim)

        t_idx = frame_grid.reshape(bsz, t_count * self.grid_w)
        s_idx = s_grid.reshape(bsz, t_count * self.grid_w)
        masked_frame_bool = _masked_frame_flags(frame_ids, masked_source_frames)
        masked_src_tok = (
            masked_frame_bool.unsqueeze(-1).expand(bsz, t_count, self.grid_w).reshape(bsz, t_count * self.grid_w)
            if masked_frame_bool is not None
            else None
        )

        # 因果模式下仅第 0 层使用 L=1 前瞻，后续层与重叠门控严格 L=0，确保端到端前瞻严格 <= 1
        z = z0
        for l_idx, layer in enumerate(self.layers):
            la = None if self.causal_mode == 'full' else (1 if l_idx == 0 else 0)
            z = layer(z, t_idx=t_idx, s_idx=s_idx, masked_src_tok=masked_src_tok, causal_lookahead=la)
        delta_z = self.delta_ln(z - z0).reshape(bsz, t_count, self.grid_w, self.strip_dim)

        # 3. 强度分箱逐段非线性辐射校准（暗区压底噪 + 亮峰补削顶）
        dz_w = F.interpolate(
            delta_z.permute(0, 1, 3, 2).reshape(bsz * t_count, self.strip_dim, self.grid_w),
            size=width,
            mode='linear',
            align_corners=False,
        ).reshape(bsz, t_count, self.strip_dim, width).permute(0, 1, 3, 2)  # [B, T, W, D]
        p_col = p_ap.squeeze(3).permute(0, 1, 3, 2).to(dtype=dz_w.dtype)  # [B, T, W, 3]
        ctrl = self.ctrl_proj(torch.cat([dz_w, p_col], dim=-1))
        bin_params = self.bin_head(ctrl).reshape(bsz, t_count, width, self.num_intensity_bins, 2, ch)
        d_gamma = 0.5 * torch.tanh(bin_params[..., 0, :].float()).permute(0, 1, 3, 4, 2)  # [B, T, B_bin, C, W]
        d_beta = 0.5 * torch.tanh(bin_params[..., 1, :].float()).permute(0, 1, 3, 4, 2)

        if self.num_intensity_bins == 1:
            gamma_map = d_gamma[:, :, 0].unsqueeze(3)  # [B, T, C, 1, W]
            beta_map = d_beta[:, :, 0].unsqueeze(3)
        else:
            # 计算帧内标准化像素幅度代理 I_hat，避免跨帧耦合影响因果隔离
            f_f32 = f_enc.float()
            amp = torch.sqrt(f_f32.square().mean(dim=2, keepdim=True) + 1e-6)  # [B, T, 1, H, W]
            amp_mu = amp.mean(dim=(-2, -1), keepdim=True)
            amp_std = torch.sqrt(amp.var(dim=(-2, -1), unbiased=False, keepdim=True) + 1e-5)
            amp_hat = ((amp - amp_mu) / amp_std).clamp(-4.0, 6.0)  # [B, T, 1, H, W]

            beta = self.bin_log_beta.float().clamp(-2.0, 3.0).exp().view(1, 1, self.num_intensity_bins, 1, 1)
            centers = self.bin_centers.view(1, 1, self.num_intensity_bins, 1, 1)
            w_bins = torch.softmax(-beta * (amp_hat - centers).square(), dim=2)  # [B, T, B_bin, H, W]

            gamma_map = torch.einsum('btmhw,btmcw->btchw', w_bins, d_gamma)
            beta_map = torch.einsum('btmhw,btmcw->btchw', w_bins, d_beta)

        f_rad = (f_enc.float() * (1.0 + gamma_map) + beta_map).to(dtype=f_enc.dtype)
        histo_rms = (
            float((f_rad.detach().float() - f_enc.detach().float()).square().mean().sqrt().item())
            if return_telemetry
            else 0.0
        )

        # 4. 距离-方位正交可分离频谱调制
        frame_cond = torch.cat([delta_z.mean(dim=2), ap_strip.mean(dim=2).to(delta_z.dtype)], dim=-1)
        f_spec, spec_rms = self.spectral_mod(f_rad, frame_cond, p_ap=p_ap, return_telemetry=return_telemetry)

        # 5. 重叠区物理共识门控
        if self.overlap_gate is not None:
            cons_la = None if self.causal_mode == 'full' else 0
            f_cal = self.overlap_gate(
                f_spec,
                ap_strip=ap_strip.reshape(bsz, t_count * self.grid_w, 3),
                t_idx=t_idx,
                s_idx=s_idx,
                masked_src_tok=masked_src_tok,
                causal_lookahead=cons_la,
            )
        else:
            f_cal = f_spec

        tele = {}
        if return_telemetry:
            tele['v3_s1_histo_rms'] = histo_rms
            tele['v3_s1_spec_rms'] = spec_rms
        return f_cal, q_ap, tele


# =============================================================================
# 3. 模块 M3：Stage 2 无损小波全 2D 粗到细差分检索与散射原语库（WDSR-HLR）
# =============================================================================


class _FineDiffCrossAttn(nn.Module):
    """精细小波子带低温度双 Softmax 差分交叉注意力（DiffTransformer, ICLR 2025 Oral）。

    v3.1 可选 differentiable_routing=True：将粗路由余弦相似度 coarse_bias 通过可学习正增益
    softplus(route_logit_scale) 注入主信号注意力 logits，通过 Softmax 零和竞争把重建误差梯度
    直接反传至粗路由投影层（coarse_key_ln / coarse_key_proj），根除死梯度与表征坍缩。
    """

    def __init__(
        self,
        dim: int = 96,
        num_heads: int = 4,
        attn_temperature: float = 0.35,
        use_diff_attn: bool = True,
        ffn_ratio: float = 1.5,
        differentiable_routing: bool = False,
    ):
        super().__init__()
        if dim % (num_heads * 2) != 0:
            raise ValueError(f'dim={dim} must be divisible by 2*num_heads={2 * num_heads}')
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.sub_dim = self.head_dim // 2
        self.attn_temperature = float(attn_temperature)
        self.use_diff_attn = bool(use_diff_attn)
        self.differentiable_routing = bool(differentiable_routing)

        self.ln_q = nn.LayerNorm(self.dim)
        self.ln_kv = nn.LayerNorm(self.dim)
        self.q_proj = nn.Linear(self.dim, self.dim, bias=True)
        self.k_proj = nn.Linear(self.dim, self.dim, bias=True)
        self.v_proj = nn.Linear(self.dim, self.dim, bias=True)
        self.o_proj = nn.Linear(self.dim, self.dim, bias=True)
        self.head_norm = nn.LayerNorm(self.head_dim)
        self.lambda_diff = nn.Parameter(torch.full((self.num_heads,), 0.5))
        if self.differentiable_routing:
            # softplus(0.5413) ≈ 1.0，保证粗路由偏置初始具有健康且正的排序增益
            self.route_logit_scale = nn.Parameter(torch.full((self.num_heads,), 0.5413))
        else:
            self.route_logit_scale = None

        self.ln_ffn = nn.LayerNorm(self.dim)
        hidden = int(round(self.dim * ffn_ratio))
        self.ffn = nn.Sequential(
            nn.Linear(self.dim, hidden, bias=True),
            nn.GELU(),
            nn.Linear(hidden, self.dim, bias=True),
        )

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        coarse_bias: torch.Tensor | None = None,
        kv_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """q_in: [Nq, Lq, D], kv_in: [Nq, Lk, D], coarse_bias: [Nq, Lk] 可选 -> 返回 [Nq, Lq, D]。"""
        nq, lq, _ = q_in.shape
        lk = kv_in.shape[1]
        qn = self.ln_q(q_in)
        kvn = self.ln_kv(kv_in)
        v = self.v_proj(kvn).reshape(nq, lk, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        route_bias_4d = None
        if self.route_logit_scale is not None and coarse_bias is not None:
            rg = F.softplus(self.route_logit_scale.float()).view(1, self.num_heads, 1, 1)
            route_bias_4d = rg * coarse_bias.float().view(nq, 1, 1, lk)

        invalid_4d = None
        if kv_valid_mask is not None and not kv_valid_mask.all():
            # 若某一行全无效（理论上由外层兜底），保留第 0 个防 softmax 产出 NaN
            safe_valid = kv_valid_mask.clone()
            empty_rows = ~safe_valid.any(dim=1)
            if empty_rows.any():
                safe_valid[empty_rows, 0] = True
            invalid_4d = (~safe_valid).view(nq, 1, 1, lk)

        if self.use_diff_attn:
            q_pair = self.q_proj(qn).reshape(nq, lq, self.num_heads, 2, self.sub_dim)
            k_pair = self.k_proj(kvn).reshape(nq, lk, self.num_heads, 2, self.sub_dim)
            q1, q2 = q_pair[:, :, :, 0].permute(0, 2, 1, 3), q_pair[:, :, :, 1].permute(0, 2, 1, 3)
            k1, k2 = k_pair[:, :, :, 0].permute(0, 2, 1, 3), k_pair[:, :, :, 1].permute(0, 2, 1, 3)
            scale = 1.0 / (self.attn_temperature * (self.sub_dim ** 0.5))
            logits1 = torch.matmul(q1.float(), k1.float().transpose(-2, -1)) * scale
            logits2 = torch.matmul(q2.float(), k2.float().transpose(-2, -1)) * scale
            if route_bias_4d is not None:
                logits1 = logits1 + route_bias_4d
            if invalid_4d is not None:
                logits1 = logits1.masked_fill(invalid_4d, float('-inf'))
                logits2 = logits2.masked_fill(invalid_4d, float('-inf'))
            a1 = torch.softmax(logits1, dim=-1)
            a2 = torch.softmax(logits2, dim=-1)
            lam = self.lambda_diff.float().clamp(0.0, 1.5).view(1, self.num_heads, 1, 1)
            attn = (a1 - lam * a2).to(dtype=v.dtype)
        else:
            q = self.q_proj(qn).reshape(nq, lq, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            k = self.k_proj(kvn).reshape(nq, lk, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            scale = 1.0 / (self.attn_temperature * (self.head_dim ** 0.5))
            logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
            if route_bias_4d is not None:
                logits = logits + route_bias_4d
            if invalid_4d is not None:
                logits = logits.masked_fill(invalid_4d, float('-inf'))
            attn = torch.softmax(logits, dim=-1).to(dtype=v.dtype)

        head_out = torch.matmul(attn, v).permute(0, 2, 1, 3)  # [Nq, Lq, H, head_dim]
        head_out = self.head_norm(head_out).reshape(nq, lq, self.dim)
        x = q_in + self.o_proj(head_out)
        return x + self.ffn(self.ln_ffn(x))


class ScatteringPrimitiveBank(nn.Module):
    """M=64 可学习物理散射原语字典（ProSR, ECCV 2026），正交初始化并低温度检索。"""

    def __init__(
        self,
        dim: int = 96,
        num_protos: int = 64,
        num_heads: int = 4,
        attn_temperature: float = 0.35,
        ffn_ratio: float = 1.5,
    ):
        super().__init__()
        self.dim = int(dim)
        self.num_protos = int(num_protos)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.attn_temperature = float(attn_temperature)

        self.protos = nn.Parameter(torch.empty(self.num_protos, self.dim))
        nn.init.orthogonal_(self.protos)

        self.ln_q = nn.LayerNorm(self.dim)
        self.ln_p = nn.LayerNorm(self.dim)
        self.q_proj = nn.Linear(self.dim, self.dim, bias=True)
        self.k_proj = nn.Linear(self.dim, self.dim, bias=True)
        self.v_proj = nn.Linear(self.dim, self.dim, bias=True)
        self.o_proj = nn.Linear(self.dim, self.dim, bias=True)
        self.ln_ffn = nn.LayerNorm(self.dim)
        hidden = int(round(self.dim * ffn_ratio))
        self.ffn = nn.Sequential(
            nn.Linear(self.dim, hidden, bias=True),
            nn.GELU(),
            nn.Linear(hidden, self.dim, bias=True),
        )

    def forward(self, q_in: torch.Tensor) -> torch.Tensor:
        """q_in: [Nq, Lq, D] -> 返回 [Nq, Lq, D]。"""
        nq, lq, _ = q_in.shape
        qn = self.ln_q(q_in)
        pn = self.ln_p(self.protos.to(dtype=qn.dtype))

        q = self.q_proj(qn).reshape(nq, lq, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(pn).reshape(1, self.num_protos, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(pn).reshape(1, self.num_protos, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        scale = 1.0 / (self.attn_temperature * (self.head_dim ** 0.5))
        attn = torch.softmax(torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale, dim=-1).to(dtype=v.dtype)
        out = torch.matmul(attn, v).permute(0, 2, 1, 3).reshape(nq, lq, self.dim)
        x = q_in + self.o_proj(out)
        return x + self.ffn(self.ln_ffn(x))


class WaveletDiffSparseRetriever(nn.Module):
    """Stage 2 (M3): 无损小波全 2D 粗到细差分检索与物理散射原语库（WDSR-HLR）。

    同时支持 v3.1 升级开关（默认 False 保持与 v3.0 检查点 100% 向后兼容）：
    - differentiable_routing=True：将粗路由余弦相似度注入细粒度注意力 logits，赋予 coarse_key_proj 非坍缩梯度；
    - dedup_ground_hbank=True：按物理地面粗块坐标去重 H-Bank（立减 ~49% 冗余副本）并屏蔽同地面自检索；
    - decoupled_proto_gate=True：将散射原语库残差门控与 H-Bank 存在性解耦，根除 isolate_f4 下 OOD 幅度爆炸；
    - peak_preserving_fine=True：小波精细降采样加入分组步长卷积残差，重构端 DWConv 改为残差直通，保留 1-2px 尖峰。

    以及 Phase 2 反证消融开关：
    - use_bilinear_fallback=True：将 2D Haar DWT/iDWT 退回 8x8 stride-8 Conv + 3x Bilinear Upsample；
    - same_row_only=True：将全 2D 跨行 Top-K 限制回同一水平粗行。
    """

    def __init__(
        self,
        in_ch: int = 48,
        subband_dim: int = 96,
        num_heads: int = 4,
        coarse_block_size: int = 4,
        fine_pool_size: int = 2,
        top_k_blocks: int = 6,
        h_quality_threshold: float = 0.75,
        query_quality_max: float = 0.92,
        attn_temperature: float = 0.35,
        use_diff_attn: bool = True,
        use_proto_bank: bool = True,
        num_protos: int = 64,
        aperture_length: float | None = None,
        causal_mode: str = 'full',
        same_row_only: bool = False,
        use_bilinear_fallback: bool = False,
        query_chunk_size: int = 2048,
        differentiable_routing: bool = False,
        dedup_ground_hbank: bool = False,
        decoupled_proto_gate: bool = False,
        peak_preserving_fine: bool = False,
        num_frames: int | None = None,
        frame_height: int | None = None,
        frame_width: int | None = None,
        frame_step: int | None = None,
        grid_w: int | None = None,
        valid_margin: float | None = None,
        logic_length: float | None = None,
        h_intervals: tuple[tuple[int, int], ...] | list[list[int]] | None = None,
    ):
        super().__init__()
        self.geom = resolve_sar_geometry(
            num_frames=num_frames,
            frame_height=frame_height,
            frame_width=frame_width,
            frame_step=frame_step,
            grid_w=grid_w,
            logic_length=logic_length,
            valid_margin=valid_margin,
            aperture_length=aperture_length,
            h_intervals=h_intervals,
        )
        self.in_ch = int(in_ch)
        self.subband_dim = int(subband_dim)
        self.num_heads = int(num_heads)
        self.coarse_block_size = int(coarse_block_size)
        self.fine_pool_size = int(fine_pool_size)
        if self.coarse_block_size % self.fine_pool_size != 0:
            raise ValueError('coarse_block_size must be divisible by fine_pool_size')
        self.fine_grid = self.coarse_block_size // self.fine_pool_size  # 默认 2 (每粗块 2x2=4 精细 Token)
        self.top_k_blocks = int(top_k_blocks)
        self.h_quality_threshold = float(h_quality_threshold)
        self.query_quality_max = float(query_quality_max)
        self.attn_temperature = float(attn_temperature)
        self.use_diff_attn = bool(use_diff_attn)
        self.use_proto_bank = bool(use_proto_bank)
        self.aperture_length = self.geom.aperture_length
        self.causal_mode = str(causal_mode).lower()
        self.same_row_only = bool(same_row_only)
        self.use_bilinear_fallback = bool(use_bilinear_fallback)
        self.query_chunk_size = int(query_chunk_size)
        self.differentiable_routing = bool(differentiable_routing)
        self.dedup_ground_hbank = bool(dedup_ground_hbank)
        self.decoupled_proto_gate = bool(decoupled_proto_gate)
        self.peak_preserving_fine = bool(peak_preserving_fine)

        # 1. 小波分解入口或 Phase 2 Bilinear 反证退化入口
        if not self.use_bilinear_fallback:
            self.subband_in = nn.Conv2d(self.in_ch * 4, self.subband_dim, kernel_size=1, bias=True)
            self.coarse_key_ln = nn.LayerNorm(self.in_ch * 3)
            self.coarse_key_proj = nn.Linear(self.in_ch * 3, 48, bias=True)
            if self.peak_preserving_fine and self.fine_pool_size > 1:
                g_down = 4 if self.subband_dim % 4 == 0 else 1
                self.fine_peak_down = nn.Conv2d(
                    self.subband_dim,
                    self.subband_dim,
                    kernel_size=self.fine_pool_size,
                    stride=self.fine_pool_size,
                    groups=g_down,
                    bias=False,
                )
            else:
                self.fine_peak_down = None
        else:
            # 反证对照组：8x8 步长卷积下采样替代无损 2D Haar DWT
            self.bilinear_stem = nn.Sequential(
                nn.Conv2d(self.in_ch, 64, kernel_size=3, stride=2, padding=1, bias=True),
                nn.GELU(),
                nn.Conv2d(64, self.subband_dim, kernel_size=3, stride=2, padding=1, bias=True),
                nn.GELU(),
                nn.Conv2d(self.subband_dim, self.subband_dim, kernel_size=3, stride=2, padding=1, bias=True),
            )
            self.coarse_key_ln = nn.LayerNorm(self.subband_dim)
            self.coarse_key_proj = nn.Linear(self.subband_dim, 48, bias=True)
            self.fine_peak_down = None

        # 2. 分支 A：精细子带双路差分交叉注意力（2 层增强检索深度，总参数严格在预算内）
        self.diff_cross_layers = nn.ModuleList([
            _FineDiffCrossAttn(
                dim=self.subband_dim,
                num_heads=self.num_heads,
                attn_temperature=self.attn_temperature,
                use_diff_attn=self.use_diff_attn,
                ffn_ratio=1.5,
                differentiable_routing=self.differentiable_routing,
            )
            for _ in range(2)
        ])

        # 3. 分支 B：物理散射原语库（可选）
        if self.use_proto_bank:
            self.proto_bank = ScatteringPrimitiveBank(
                dim=self.subband_dim,
                num_protos=num_protos,
                num_heads=self.num_heads,
                attn_temperature=self.attn_temperature,
                ffn_ratio=1.5,
            )
            self.src_gate_w = nn.Parameter(torch.tensor(4.0))
            self.src_gate_b = nn.Parameter(torch.tensor(-1.5))
            if self.decoupled_proto_gate:
                # 独立有界门控：sigmoid(-1.5) ≈ 0.18，确保 isolate_f4 (nh=0) 时不发生 13x 幅度突增
                self.proto_scale_logit = nn.Parameter(torch.tensor(-1.5))
            else:
                self.proto_scale_logit = None
        else:
            self.proto_bank = None
            self.src_gate_w = None
            self.src_gate_b = None
            self.proto_scale_logit = None

        # 4. 无损子像素 + 2D iDWT 重构头（或 Phase 2 Bilinear 反证上采样头）
        if not self.use_bilinear_fallback:
            self.ps_proj = nn.Conv2d(self.subband_dim, self.in_ch * (self.fine_pool_size ** 2), kernel_size=1, bias=True)
            self.ps_up = nn.PixelShuffle(self.fine_pool_size)
            self.recon_gn = nn.GroupNorm(8 if self.in_ch % 8 == 0 else 1, self.in_ch)
            self.recon_dw = nn.Conv2d(self.in_ch, self.in_ch, kernel_size=3, padding=1, groups=self.in_ch, bias=True)
            self.subband_out = nn.Conv2d(self.in_ch, self.in_ch * 4, kernel_size=1, bias=True)
        else:
            self.up1 = nn.Sequential(
                nn.Conv2d(self.subband_dim, 64, kernel_size=3, padding=1, bias=True),
                nn.GroupNorm(8, 64),
                nn.GELU(),
            )
            self.up2 = nn.Sequential(
                nn.Conv2d(64, 48, kernel_size=3, padding=1, bias=True),
                nn.GroupNorm(8, 48),
                nn.GELU(),
            )
            self.up3 = nn.Sequential(
                nn.Conv2d(48, self.in_ch, kernel_size=3, padding=1, bias=True),
                nn.GroupNorm(8 if self.in_ch % 8 == 0 else 1, self.in_ch),
                nn.GELU(),
            )

        # 5. 孔径退化非对称门控 + 零初始化无偏置 1x1 出口
        self.gate_conv = nn.Conv2d(self.in_ch, self.in_ch, kernel_size=1, bias=True)
        self.exit_proj = nn.Conv2d(self.in_ch, self.in_ch, kernel_size=1, bias=False)

        self._init_weights()
        self.reset_zero_init_branches()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        if self.fine_peak_down is not None:
            # 温和缩放保峰残差支路初值，既不破坏 avg_pool2d 统计分布又保证首步高频尖峰可读
            with torch.no_grad():
                self.fine_peak_down.weight.mul_(0.1)
        if self.proto_bank is not None:
            nn.init.orthogonal_(self.proto_bank.protos)

    def reset_zero_init_branches(self):
        nn.init.zeros_(self.gate_conv.weight)
        nn.init.zeros_(self.gate_conv.bias)
        nn.init.zeros_(self.exit_proj.weight)

    @staticmethod
    def _dedup_h_col_mask(
        is_h_col: torch.Tensor,
        q_col: torch.Tensor,
        fids_1b: torch.Tensor,
        g_col_mat: torch.Tensor,
    ) -> torch.Tensor:
        """按物理地面粗块列去重 H-Bank：同一物理地面列仅保留所属帧孔径质量最高的唯一代表帧。

        Args:
            is_h_col: [T, bw] bool（已叠加屏蔽与因果可见性）
            q_col: [T, bw] float32
            fids_1b: [T] long（已按物理帧号升序排列）
            g_col_mat: [T, bw] long（物理全局地面列索引）
        Returns:
            keep_col: [T, bw] bool
        """
        if not is_h_col.any():
            return is_h_col
        total_g_cols = max(1, int(g_col_mat.max().item()) + 1)
        q_frame_mean = q_col.mean(dim=1, keepdim=True)
        # 不同帧 fid 严格互异，微偏置 -1e-5 * fid 在保持“端帧质量优先”的同时彻底消除浮点并列
        prio = q_frame_mean + 1e-3 * q_col - 1e-5 * fids_1b.float().unsqueeze(1)
        prio_valid = torch.where(is_h_col, prio, torch.full_like(prio, -1e9))
        max_prio = torch.full((total_g_cols,), -1e9, device=is_h_col.device, dtype=torch.float32)
        max_prio.scatter_reduce_(0, g_col_mat.reshape(-1), prio_valid.reshape(-1), reduce='amax', include_self=True)
        return is_h_col & (prio_valid >= (max_prio[g_col_mat] - 1e-12))

    def _retrieve_for_queries(
        self,
        q_keys: torch.Tensor,
        q_fine: torch.Tensor,
        q_rows: torch.Tensor,
        h_keys: torch.Tensor,
        h_fine: torch.Tensor,
        h_rows: torch.Tensor,
        q_gids: torch.Tensor | None = None,
        h_gids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, float]:
        """对一批查询块执行分块 Top-K 路由、双路差分注意力与散射原语自适应融合。

        Args:
            q_keys: [Nq, d_r] (L2 normalized)
            q_fine: [Nq, Lf, D2]
            q_rows: [Nq] long
            h_keys: [Nh, d_r] (L2 normalized, may have Nh==0)
            h_fine: [Nh, Lf, D2]
            h_rows: [Nh] long
            q_gids: [Nq] long 可选（物理地面粗块唯一 ID，用于屏蔽同地面自检索）
            h_gids: [Nh] long 可选
        Returns:
            delta_fine: [Nq, Lf, D2]
            alpha_mean: float
        """
        nq, lf, d2 = q_fine.shape
        nh = h_keys.shape[0]
        if nq == 0:
            return q_fine.new_zeros((0, lf, d2)), 0.0

        outs = []
        alpha_sums = 0.0
        for s_idx in range(0, nq, self.query_chunk_size):
            e_idx = min(s_idx + self.query_chunk_size, nq)
            qk = q_keys[s_idx:e_idx]
            qf = q_fine[s_idx:e_idx]
            qr = q_rows[s_idx:e_idx]
            qg = q_gids[s_idx:e_idx] if q_gids is not None else None
            c_n = e_idx - s_idx

            if nh > 0:
                sim = torch.matmul(qk.float(), h_keys.float().transpose(0, 1))  # [c_n, Nh]
                valid_cand = None
                if self.same_row_only:
                    valid_cand = qr.unsqueeze(1) == h_rows.unsqueeze(0)
                if self.dedup_ground_hbank and qg is not None and h_gids is not None:
                    not_self = qg.unsqueeze(1) != h_gids.unsqueeze(0)
                    cand_no_self = not_self if valid_cand is None else (valid_cand & not_self)
                    # 仅当某查询块存在至少 1 个非同地面候选时剔除自身，防止极端情况下全屏蔽
                    has_other = cand_no_self.any(dim=1, keepdim=True)
                    if valid_cand is None:
                        valid_cand = torch.where(has_other, cand_no_self, torch.ones_like(cand_no_self))
                    else:
                        valid_cand = torch.where(has_other, cand_no_self, valid_cand)

                if valid_cand is not None:
                    has_valid = valid_cand.any(dim=1)
                    sim = sim.masked_fill(~valid_cand, -1e4)
                    max_valid = int(valid_cand.sum(dim=1).max().item()) if has_valid.any() else 1
                    k_eff = max(1, min(self.top_k_blocks, max_valid, nh))
                else:
                    has_valid = None
                    k_eff = min(self.top_k_blocks, nh)

                top_vals, top_idx = torch.topk(sim, k=k_eff, dim=-1, largest=True, sorted=True)
                s_max = top_vals[:, 0].clamp(-1.0, 1.0)  # [c_n]
                # 提取选中 H 块的精细子带 Token: [c_n, k_eff * Lf, D2]
                kv_f = h_fine[top_idx].reshape(c_n, k_eff * lf, d2)

                if self.differentiable_routing:
                    top_valid_blk = top_vals > -1e3
                    coarse_bias = top_vals.clamp(-1.0, 1.0).repeat_interleave(lf, dim=1)  # [c_n, k_eff * Lf]
                    kv_valid_mask = top_valid_blk.repeat_interleave(lf, dim=1) if not top_valid_blk.all() else None
                else:
                    coarse_bias = None
                    kv_valid_mask = None

                h_out = qf
                for layer in self.diff_cross_layers:
                    h_out = layer(h_out, kv_f, coarse_bias=coarse_bias, kv_valid_mask=kv_valid_mask)
                delta_h = h_out - qf
                if has_valid is not None and not has_valid.all():
                    delta_h = delta_h * has_valid.to(delta_h.dtype).view(c_n, 1, 1)
            else:
                delta_h = torch.zeros_like(qf)
                s_max = None
                has_valid = None

            if self.proto_bank is not None:
                delta_proto = self.proto_bank(qf) - qf
                if self.decoupled_proto_gate and self.proto_scale_logit is not None:
                    beta_p = torch.sigmoid(self.proto_scale_logit.float()).to(dtype=qf.dtype)
                    if nh > 0 and s_max is not None:
                        alpha = torch.sigmoid(self.src_gate_w.float() * s_max + self.src_gate_b.float()).to(dtype=qf.dtype)
                        if has_valid is not None and not has_valid.all():
                            alpha = alpha * has_valid.to(alpha.dtype)
                        alpha_sums += float(alpha.detach().float().sum().item())
                        delta_c = alpha.view(c_n, 1, 1) * delta_h + beta_p * delta_proto
                    else:
                        # 无外部 H 块（如 isolate_f4）时原语库幅度保持与训练期完全一致的 beta_p
                        delta_c = beta_p * delta_proto
                else:
                    if nh > 0 and s_max is not None:
                        alpha = torch.sigmoid(self.src_gate_w.float() * s_max + self.src_gate_b.float()).to(dtype=qf.dtype)
                        if has_valid is not None and not has_valid.all():
                            alpha = alpha * has_valid.to(alpha.dtype)
                        alpha_sums += float(alpha.detach().float().sum().item())
                        a_view = alpha.view(c_n, 1, 1)
                        delta_c = a_view * delta_h + (1.0 - a_view) * delta_proto
                    else:
                        delta_c = delta_proto
            else:
                if nh > 0:
                    alpha_sums += float(c_n)
                delta_c = delta_h

            outs.append(delta_c)

        return torch.cat(outs, dim=0), (alpha_sums / max(nq, 1))

    def forward(
        self,
        f_cal: torch.Tensor,
        frame_ids: torch.Tensor | None = None,
        q_ap: torch.Tensor | None = None,
        masked_source_frames: torch.Tensor | Sequence[int] | None = None,
        return_telemetry: bool = False,
    ) -> tuple[torch.Tensor, dict]:
        """f_cal: [B, T, C, H, W] -> 返回 (f_dec_in, telemetry_dict)。"""
        bsz, t_count, ch, height, width = f_cal.shape
        device = f_cal.device
        if frame_ids is None:
            frame_ids = torch.arange(t_count, dtype=torch.long, device=device).unsqueeze(0).expand(bsz, t_count)
        else:
            frame_ids = frame_ids.to(device=device, dtype=torch.long)
        if q_ap is None:
            q_ap = compute_synthetic_aperture_quality(
                frame_ids,
                width=width,
                frame_width=self.geom.frame_width,
                stride=self.geom.frame_step,
                aperture_length=self.geom.aperture_length,
                valid_margin=self.geom.valid_margin,
                logic_length=self.geom.logic_length,
                h_intervals=self.geom.h_intervals,
            )

        # 按物理 frame_ids 升序重排，保证 H-Bank 构建与 Top-K 路由严格满足 9 帧置换等变性
        order = torch.argsort(frame_ids, dim=1)
        inv_order = torch.argsort(order, dim=1)
        fids_ord = torch.gather(frame_ids, dim=1, index=order)
        gather_5d = order.view(bsz, t_count, 1, 1, 1)
        f_ord = torch.gather(f_cal, dim=1, index=gather_5d.expand_as(f_cal))
        q_ord = torch.gather(q_ap, dim=1, index=gather_5d.expand_as(q_ap))
        masked_ord = _masked_frame_flags(fids_ord, masked_source_frames)

        f_flat = f_ord.reshape(bsz * t_count, ch, height, width)

        if not self.use_bilinear_fallback:
            ll, lh, hl, hh = haar_dwt2d(f_flat)
            hw, ww = ll.shape[-2], ll.shape[-1]
            cb = self.coarse_block_size
            fp = self.fine_pool_size
            if hw % cb != 0 or ww % cb != 0:
                raise ValueError(f'Wavelet size {(hw, ww)} must be divisible by coarse_block_size={cb}')
            bh, bw = hw // cb, ww // cb
            fg = self.fine_grid
            lf = fg * fg

            xw = self.subband_in(torch.cat([ll, lh, hl, hh], dim=1))  # [BT, D2, Hw, Ww]
            # 粗路由特征：结构子带 LL 均值 + LH/HL 方向能量，对灰度偏移不敏感
            ll_m = F.avg_pool2d(ll.float(), kernel_size=cb, stride=cb)
            lh_e = torch.sqrt(F.avg_pool2d(lh.float().square(), kernel_size=cb, stride=cb) + 1e-6)
            hl_e = torch.sqrt(F.avg_pool2d(hl.float().square(), kernel_size=cb, stride=cb) + 1e-6)
            coarse_raw = torch.cat([ll_m, lh_e, hl_e], dim=1).permute(0, 2, 3, 1).to(dtype=xw.dtype)
            coarse_keys = F.normalize(
                self.coarse_key_proj(self.coarse_key_ln(coarse_raw)).float(), p=2, dim=-1, eps=1e-6
            ).reshape(bsz, t_count, bh * bw, 48)

            # 精细子带 Token：[B, T, bh*bw, fg*fg, D2]
            x_fine = F.avg_pool2d(xw, kernel_size=fp, stride=fp)  # [BT, D2, bh*fg, bw*fg]
            if self.fine_peak_down is not None:
                x_fine = x_fine + self.fine_peak_down(xw)
            fine_tokens = (
                x_fine.reshape(bsz, t_count, self.subband_dim, bh, fg, bw, fg)
                .permute(0, 1, 3, 5, 4, 6, 2)
                .reshape(bsz, t_count, bh * bw, lf, self.subband_dim)
            )
        else:
            # Phase 2 反证对照组：8x8 卷积块，每个粗块仅 1 个精细 Token
            xw = self.bilinear_stem(f_flat)  # [BT, D2, H/8, W/8]
            bh, bw = xw.shape[-2], xw.shape[-1]
            fg = 1
            lf = 1
            coarse_raw = xw.permute(0, 2, 3, 1)
            coarse_keys = F.normalize(
                self.coarse_key_proj(self.coarse_key_ln(coarse_raw)).float(), p=2, dim=-1, eps=1e-6
            ).reshape(bsz, t_count, bh * bw, 48)
            fine_tokens = xw.permute(0, 2, 3, 1).reshape(bsz, t_count, bh * bw, 1, self.subband_dim)

        # 块级有效孔径质量 [B, T, bh*bw]
        q_cols = F.adaptive_avg_pool1d(q_ord.reshape(bsz * t_count, 1, width), bw).reshape(bsz, t_count, 1, bw)
        q_blk = q_cols.expand(bsz, t_count, bh, bw).reshape(bsz, t_count, bh * bw)
        row_ids_1f = torch.arange(bh, device=device, dtype=torch.long).unsqueeze(1).expand(bh, bw).reshape(bh * bw)
        col_ids_1d = torch.arange(bw, device=device, dtype=torch.long)
        step_bw = self.geom.step_at_width(bw)

        delta_batch_list = []
        alpha_acc = []
        hbank_tok_acc = []
        for b_idx in range(bsz):
            q_col_2d = q_cols[b_idx, :, 0, :].float()  # [T, bw]
            is_h_col_base = q_col_2d >= self.h_quality_threshold
            if masked_ord is not None:
                is_h_col_base = is_h_col_base & (~masked_ord[b_idx].unsqueeze(-1))
            is_q = q_blk[b_idx] < self.query_quality_max  # [T, N_blk]

            if self.dedup_ground_hbank:
                g_col_mat = fids_ord[b_idx].unsqueeze(1) * step_bw + col_ids_1d.unsqueeze(0)  # [T, bw]
                g_col_stride = max(1, int(g_col_mat.max().item()) + 1)
                row_grid = torch.arange(bh, device=device, dtype=torch.long).view(1, bh, 1)
                g_blk_ids = (row_grid * g_col_stride + g_col_mat.unsqueeze(1)).reshape(t_count, bh * bw)
            else:
                g_col_mat = None
                g_blk_ids = None

            if self.causal_mode == 'full':
                # 双向模式：全序列可见高纯度 H 块共享同一 H-Bank（v3.1 按物理地面列去重）
                if self.dedup_ground_hbank and g_col_mat is not None:
                    h_col_eff = self._dedup_h_col_mask(is_h_col_base, q_col_2d, fids_ord[b_idx], g_col_mat)
                else:
                    h_col_eff = is_h_col_base
                h_flat_mask = h_col_eff.unsqueeze(1).expand(t_count, bh, bw).reshape(-1)
                h_keys = coarse_keys[b_idx].reshape(-1, 48)[h_flat_mask]
                h_fine = fine_tokens[b_idx].reshape(-1, lf, self.subband_dim)[h_flat_mask]
                h_rows = row_ids_1f.unsqueeze(0).expand(t_count, -1).reshape(-1)[h_flat_mask]
                h_gids = g_blk_ids.reshape(-1)[h_flat_mask] if g_blk_ids is not None else None
                hbank_tok_acc.append(int(h_keys.shape[0]))

                q_flat_mask = is_q.reshape(-1)
                delta_flat = fine_tokens.new_zeros((t_count * bh * bw, lf, self.subband_dim))
                if q_flat_mask.any():
                    q_keys = coarse_keys[b_idx].reshape(-1, 48)[q_flat_mask]
                    q_fine = fine_tokens[b_idx].reshape(-1, lf, self.subband_dim)[q_flat_mask]
                    q_rows = row_ids_1f.unsqueeze(0).expand(t_count, -1).reshape(-1)[q_flat_mask]
                    q_gids = g_blk_ids.reshape(-1)[q_flat_mask] if g_blk_ids is not None else None
                    d_q, a_mean = self._retrieve_for_queries(
                        q_keys, q_fine, q_rows, h_keys, h_fine, h_rows, q_gids=q_gids, h_gids=h_gids
                    )
                    delta_flat = delta_flat.index_copy(0, torch.nonzero(q_flat_mask, as_tuple=False).squeeze(1), d_q)
                    alpha_acc.append(a_mean)
                delta_batch_list.append(delta_flat.reshape(t_count, bh * bw, lf, self.subband_dim))
            else:
                # 在线块因果模式：Stage 1 已使用 L=1，Stage 2 严格仅访问物理帧 fid_s <= fid_t 的 H 块
                delta_t_list = []
                for t_pos in range(t_count):
                    q_mask_t = is_q[t_pos]
                    delta_t = fine_tokens.new_zeros((bh * bw, lf, self.subband_dim))
                    if q_mask_t.any():
                        fid_cur = fids_ord[b_idx, t_pos]
                        vis_frames = fids_ord[b_idx] <= fid_cur
                        h_col_vis = is_h_col_base & vis_frames.unsqueeze(-1)
                        if self.dedup_ground_hbank and g_col_mat is not None:
                            h_col_eff = self._dedup_h_col_mask(h_col_vis, q_col_2d, fids_ord[b_idx], g_col_mat)
                        else:
                            h_col_eff = h_col_vis
                        h_mask_t = h_col_eff.unsqueeze(1).expand(t_count, bh, bw).reshape(-1)
                        h_keys = coarse_keys[b_idx].reshape(-1, 48)[h_mask_t]
                        h_fine = fine_tokens[b_idx].reshape(-1, lf, self.subband_dim)[h_mask_t]
                        h_rows = row_ids_1f.unsqueeze(0).expand(t_count, -1).reshape(-1)[h_mask_t]
                        h_gids = g_blk_ids.reshape(-1)[h_mask_t] if g_blk_ids is not None else None
                        hbank_tok_acc.append(int(h_keys.shape[0]))

                        q_keys = coarse_keys[b_idx, t_pos][q_mask_t]
                        q_fine = fine_tokens[b_idx, t_pos][q_mask_t]
                        q_rows = row_ids_1f[q_mask_t]
                        q_gids = g_blk_ids[t_pos][q_mask_t] if g_blk_ids is not None else None
                        d_q, a_mean = self._retrieve_for_queries(
                            q_keys, q_fine, q_rows, h_keys, h_fine, h_rows, q_gids=q_gids, h_gids=h_gids
                        )
                        delta_t = delta_t.index_copy(0, torch.nonzero(q_mask_t, as_tuple=False).squeeze(1), d_q)
                        alpha_acc.append(a_mean)
                    delta_t_list.append(delta_t)
                delta_batch_list.append(torch.stack(delta_t_list, dim=0))

        delta_all = torch.stack(delta_batch_list, dim=0)

        # 重排回 2D 网格并无损重构至全分辨率 [B*T, C, H, W]
        if not self.use_bilinear_fallback:
            delta_grid = (
                delta_all.reshape(bsz, t_count, bh, bw, fg, fg, self.subband_dim)
                .permute(0, 1, 6, 2, 4, 3, 5)
                .reshape(bsz * t_count, self.subband_dim, bh * fg, bw * fg)
            )
            up_w = self.ps_up(self.ps_proj(delta_grid))  # [BT, C, Hw, Ww]
            if self.peak_preserving_fine:
                # 残差 DWConv：防止 3x3 卷积与 GELU 平滑抹掉 PixelShuffle 还原的 1-2px 强散射尖峰
                up_w = up_w + F.gelu(self.recon_dw(self.recon_gn(up_w)))
            else:
                up_w = F.gelu(self.recon_dw(self.recon_gn(up_w)))
            dw_4 = self.subband_out(up_w)
            d_ll, d_lh, d_hl, d_hh = torch.chunk(dw_4, 4, dim=1)
            recon_flat = haar_idwt2d(d_ll, d_lh, d_hl, d_hh)
        else:
            delta_grid = delta_all.squeeze(3).reshape(bsz * t_count, bh, bw, self.subband_dim).permute(0, 3, 1, 2)
            u1 = self.up1(F.interpolate(delta_grid, scale_factor=2, mode='bilinear', align_corners=False))
            u2 = self.up2(F.interpolate(u1, scale_factor=2, mode='bilinear', align_corners=False))
            recon_flat = self.up3(F.interpolate(u2, size=(height, width), mode='bilinear', align_corners=False))

        # 孔径退化非对称门控 + 零初始化出口卷积
        q_flat = q_ord.reshape(bsz * t_count, 1, 1, width).to(dtype=f_flat.dtype)
        gate_l = torch.sigmoid(self.gate_conv(f_flat).float() + 2.5 * (1.0 - q_flat.float()) - 1.2).to(dtype=f_flat.dtype)
        delta_spatial = self.exit_proj(gate_l * recon_flat)
        out_ord = f_ord + delta_spatial.reshape(bsz, t_count, ch, height, width)

        # 按原始输入帧序逆重排返回
        inv_5d = inv_order.view(bsz, t_count, 1, 1, 1)
        out_seq = torch.gather(out_ord, dim=1, index=inv_5d.expand_as(out_ord))

        tele = {}
        if return_telemetry:
            tele['v3_s2_wavelet_rms'] = float(delta_spatial.detach().float().square().mean().sqrt().item())
            tele['v3_s2_hbank_weight_mean'] = float(sum(alpha_acc) / len(alpha_acc)) if alpha_acc else 0.0
            g_det = gate_l.detach().float().mean(dim=(1, 2), keepdim=True)  # [BT, 1, 1, W]
            qf_det = q_flat.detach().float()
            l_mask = qf_det < 0.5
            h_mask = qf_det >= 0.85
            tele['v3_s2_l_gate_mean'] = float(g_det[l_mask].mean().item()) if l_mask.any() else 0.0
            tele['v3_s2_h_gate_mean'] = float(g_det[h_mask].mean().item()) if h_mask.any() else 0.0
            lam_vals = [float(l.lambda_diff.detach().float().clamp(0.0, 1.5).mean().item()) for l in self.diff_cross_layers]
            tele['v3_diff_lambda'] = float(sum(lam_vals) / len(lam_vals))
            if self.differentiable_routing:
                rg_vals = [
                    float(F.softplus(l.route_logit_scale.detach().float()).mean().item())
                    for l in self.diff_cross_layers
                    if l.route_logit_scale is not None
                ]
                tele['v3_s2_route_gain'] = float(sum(rg_vals) / len(rg_vals)) if rg_vals else 0.0
            if self.dedup_ground_hbank and hbank_tok_acc:
                tele['v3_s2_hbank_tokens'] = float(sum(hbank_tok_acc) / len(hbank_tok_acc))
            if self.decoupled_proto_gate and self.proto_scale_logit is not None:
                tele['v3_s2_proto_scale'] = float(torch.sigmoid(self.proto_scale_logit.detach().float()).item())
        return out_seq, tele
