"""APStat-Former (v5.1): 孔径条件化多尺度场景统计 Transformer（单帧与九帧统一封装）。

核心结构（严格遵循 docs/SAR_v5/实验设计指导书_v5.md §2–§3）：
- 输入 Stem：拼接 [lq, q_ap, |d_g q_ap|] (3 -> 32)；
- 4-level U-Net Transformer：channels=(32, 64, 96, 160), num_blocks=(2, 3, 3, 4), heads=(2, 4, 4, 8)；
  * L1/L2：GatedMDTABlock（通道余弦注意力 + Post-SDPA Sigmoid Gate + GDFN）；
  * L3/L4：支持三臂切换：
      - 'ortho_axial_rope' (Arm-A): 距离/方位正交轴向注意力 + 1D-RoPE + DWConv3x3 + Sigmoid Gate + GDFN；
      - 'ortho_axial_nope' (Arm-B): 同上但关闭 RoPE；
      - 'pure_mdta'        (Arm-C): L3/L4 改用 GatedMDTABlock（同参数量对照）；
- 全层 AdaLN-Zero：Enc1–3/Latent_Pre 注入 [q_ap, |d_g q_ap|]，Latent_Post/Dec3–1 注入 [q_ap, |d_g q_ap|, p_scene]；
- Latent 中枢：p_scene = p_intra(f_lat_pre, q_ap) + W_zero(p_cross)（Stage 1 无 p_cross，Stage 2 零初恒等 <1e-6）；
- 可选 Step 5 增量：SlotSceneHDict (M=16, d=64, [B, T, M, d]) 竞争式动态 H 字典注入 D3；
- ApertureGatedSkip (Enc3->Dec3, Enc2->Dec2, Enc1->Dec1) + 轻量化 FreqHistoOutputRefiner（无全分辨率 MDTA）
  + 质量自适应门控外层残差；
- 支持按层级可控的 torch.utils.checkpoint(..., use_reentrant=False)，原生兼容 DDP static_graph 与 BF16。
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from basicsr.archs.apstat_seq_modules import (
    ColumnAdaLNZero,
    IntraSceneStatEncoder,
    SceneStatAdaLN,
    SlotSceneHDict,
)
from basicsr.archs.arch_util import trunc_normal_
from basicsr.archs.ucan_v3_modules import OrthoSepSpectralMod, compute_aperture_priors
from basicsr.utils.registry import ARCH_REGISTRY
from basicsr.utils.sar_geometry import resolve_sar_geometry


class _ChannelLayerNorm2d(nn.Module):
    """在 FP32 下执行的通道维 LayerNorm，兼容 BF16 autocast 与任意空间尺寸。"""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        mean = x_f.mean(dim=1, keepdim=True)
        var = (x_f - mean).square().mean(dim=1, keepdim=True)
        y = (x_f - mean) * torch.rsqrt(var + self.eps)
        y = y * self.weight.float().view(1, -1, 1, 1) + self.bias.float().view(1, -1, 1, 1)
        return y.to(dtype=orig_dtype)


class _GDFN(nn.Module):
    """Restormer 式门控深度可分离前馈网络（GDFN）。"""

    def __init__(self, dim: int, ffn_expansion: float = 2.0, bias: bool = False):
        super().__init__()
        hidden = int(round(dim * ffn_expansion))
        self.project_in = nn.Conv2d(dim, hidden * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, kernel_size=3, stride=1, padding=1, groups=hidden * 2, bias=bias)
        self.project_out = nn.Conv2d(hidden, dim, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class GatedMDTABlock(nn.Module):
    """浅层/对照用门控通道注意力块（Gated-MDTA + Post-SDPA Sigmoid Gate + AdaLN-Zero + GDFN）。"""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_expansion: float = 2.0,
        cond_in_dim: int = 0,
        adaln_hidden: int = 16,
    ):
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads

        self.norm1 = _ChannelLayerNorm2d(self.dim)
        self.norm2 = _ChannelLayerNorm2d(self.dim)
        self.adaln = (
            ColumnAdaLNZero(self.dim, cond_in_dim=cond_in_dim, hidden_dim=adaln_hidden, num_norms=2)
            if cond_in_dim > 0
            else None
        )

        self.temperature = nn.Parameter(torch.ones(self.num_heads, 1, 1))
        self.qkv = nn.Conv2d(self.dim, self.dim * 3, kernel_size=1, bias=False)
        self.qkv_dwconv = nn.Conv2d(self.dim * 3, self.dim * 3, kernel_size=3, padding=1, groups=self.dim * 3, bias=False)
        # Post-SDPA Sigmoid Gate（抑制均匀相干斑背景注意力汇集）
        self.post_gate = nn.Conv2d(self.dim, self.dim, kernel_size=1, bias=True)
        nn.init.zeros_(self.post_gate.weight)
        nn.init.constant_(self.post_gate.bias, 2.0)

        self.project_out = nn.Conv2d(self.dim, self.dim, kernel_size=1, bias=False)
        self.ffn = _GDFN(self.dim, ffn_expansion=ffn_expansion, bias=False)

    def _attn(self, x_norm: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x_norm.shape
        qkv = self.qkv_dwconv(self.qkv(x_norm))
        q, k, v = qkv.chunk(3, dim=1)

        q = q.reshape(n, self.num_heads, self.head_dim, h * w)
        k = k.reshape(n, self.num_heads, self.head_dim, h * w)
        v = v.reshape(n, self.num_heads, self.head_dim, h * w)

        q = F.normalize(q.float(), dim=-1, eps=1e-6)
        k = F.normalize(k.float(), dim=-1, eps=1e-6)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.temperature.float().unsqueeze(0)
        attn = torch.softmax(attn, dim=-1).to(dtype=v.dtype)

        out = torch.matmul(attn, v).reshape(n, c, h, w)
        gate = torch.sigmoid(self.post_gate(x_norm))
        return self.project_out(out * gate)

    def forward(self, x: torch.Tensor, cond_col: torch.Tensor | None = None) -> torch.Tensor:
        if self.adaln is not None and cond_col is not None:
            g1, b1, g2, b2 = self.adaln(cond_col)
            x_n1 = self.norm1(x) * (1.0 + g1) + b1
            x = x + self._attn(x_n1)
            x_n2 = self.norm2(x) * (1.0 + g2) + b2
            x = x + self.ffn(x_n2)
        else:
            x = x + self._attn(self.norm1(x))
            x = x + self.ffn(self.norm2(x))
        return x


class OrthoAxialRoPE2DBlock(nn.Module):
    """深层正交距离/方位轴向注意力块（CSWin 同构条带分解 + 1D-RoPE + DWConv3x3 交叉耦合 + Post-SDPA 门控）。"""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_expansion: float = 2.0,
        use_rope: bool = True,
        rope_theta: float = 10000.0,
        cond_in_dim: int = 0,
        adaln_hidden: int = 16,
    ):
        super().__init__()
        if num_heads % 2 != 0:
            raise ValueError(f'OrthoAxialRoPE2DBlock requires even num_heads, got {num_heads}')
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.half_heads = self.num_heads // 2
        self.head_dim = self.dim // self.num_heads
        if self.head_dim % 2 != 0:
            raise ValueError(f'OrthoAxialRoPE2DBlock requires even head_dim, got {self.head_dim}')
        self.use_rope = bool(use_rope)
        self.rope_theta = float(rope_theta)

        self.norm1 = _ChannelLayerNorm2d(self.dim)
        self.norm2 = _ChannelLayerNorm2d(self.dim)
        self.adaln = (
            ColumnAdaLNZero(self.dim, cond_in_dim=cond_in_dim, hidden_dim=adaln_hidden, num_norms=2)
            if cond_in_dim > 0
            else None
        )

        self.qkv = nn.Conv2d(self.dim, self.dim * 3, kernel_size=1, bias=False)
        self.post_gate = nn.Conv2d(self.dim, self.dim, kernel_size=1, bias=True)
        nn.init.zeros_(self.post_gate.weight)
        nn.init.constant_(self.post_gate.bias, 2.0)

        # DWConv3x3 局部 2D 交叉耦合（补齐单层对角线 45° 结构覆盖）
        self.local_dw = nn.Conv2d(self.dim, self.dim, kernel_size=3, padding=1, groups=self.dim, bias=False)
        self.project_out = nn.Conv2d(self.dim, self.dim, kernel_size=1, bias=False)
        self.ffn = _GDFN(self.dim, ffn_expansion=ffn_expansion, bias=False)

        inv_freq = 1.0 / (
            self.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / float(self.head_dim))
        )
        self.register_buffer('inv_freq', inv_freq, persistent=False)
        self._rope_cache: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def _get_1d_sin_cos(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (seq_len, str(device))
        cached = self._rope_cache.get(key)
        if cached is not None:
            return cached
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq.to(device=device, dtype=torch.float32))
        emb = torch.cat([freqs, freqs], dim=-1)  # [L, head_dim]
        cos = emb.cos().view(1, 1, seq_len, self.head_dim)
        sin = emb.sin().view(1, 1, seq_len, self.head_dim)
        if len(self._rope_cache) < 32:
            self._rope_cache[key] = (cos, sin)
        return cos, sin

    def _apply_1d_rope(self, x: torch.Tensor) -> torch.Tensor:
        cos, sin = self._get_1d_sin_cos(x.shape[2], x.device)
        x_f = x.float()
        out = x_f * cos + self._rotate_half(x_f) * sin
        return out.to(dtype=x.dtype)

    def _attn(self, x_norm: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x_norm.shape
        q, k, v = self.qkv(x_norm).chunk(3, dim=1)
        half_c = c // 2

        # 距离向头组（前 H/2 头）：沿高度 H 做 1D 轴向注意力
        qy = q[:, :half_c].permute(0, 3, 2, 1).reshape(n * w, h, self.half_heads, self.head_dim).permute(0, 2, 1, 3)
        ky = k[:, :half_c].permute(0, 3, 2, 1).reshape(n * w, h, self.half_heads, self.head_dim).permute(0, 2, 1, 3)
        vy = v[:, :half_c].permute(0, 3, 2, 1).reshape(n * w, h, self.half_heads, self.head_dim).permute(0, 2, 1, 3)
        if self.use_rope:
            qy = self._apply_1d_rope(qy)
            ky = self._apply_1d_rope(ky)
        out_y = F.scaled_dot_product_attention(qy, ky, vy)
        out_y = out_y.permute(0, 2, 1, 3).reshape(n, w, h, half_c).permute(0, 3, 2, 1).contiguous()

        # 方位向头组（后 H/2 头）：沿宽度 W 做 1D 轴向注意力
        qx = q[:, half_c:].permute(0, 2, 3, 1).reshape(n * h, w, self.half_heads, self.head_dim).permute(0, 2, 1, 3)
        kx = k[:, half_c:].permute(0, 2, 3, 1).reshape(n * h, w, self.half_heads, self.head_dim).permute(0, 2, 1, 3)
        vx = v[:, half_c:].permute(0, 2, 3, 1).reshape(n * h, w, self.half_heads, self.head_dim).permute(0, 2, 1, 3)
        if self.use_rope:
            qx = self._apply_1d_rope(qx)
            kx = self._apply_1d_rope(kx)
        out_x = F.scaled_dot_product_attention(qx, kx, vx)
        out_x = out_x.permute(0, 2, 1, 3).reshape(n, h, w, half_c).permute(0, 3, 1, 2).contiguous()

        out = torch.cat([out_y, out_x], dim=1)
        out = out * torch.sigmoid(self.post_gate(x_norm))
        out = out + self.local_dw(out)
        return self.project_out(out)

    def forward(self, x: torch.Tensor, cond_col: torch.Tensor | None = None) -> torch.Tensor:
        if self.adaln is not None and cond_col is not None:
            g1, b1, g2, b2 = self.adaln(cond_col)
            x_n1 = self.norm1(x) * (1.0 + g1) + b1
            x = x + self._attn(x_n1)
            x_n2 = self.norm2(x) * (1.0 + g2) + b2
            x = x + self.ffn(x_n2)
        else:
            x = x + self._attn(self.norm1(x))
            x = x + self.ffn(self.norm2(x))
        return x


class _Downsample(nn.Module):
    """能量守恒下采样：Conv3x3 + PixelUnshuffle(2)。"""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        if out_ch % 4 != 0:
            raise ValueError(f'out_ch must be divisible by 4 for PixelUnshuffle(2), got {out_ch}')
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, out_ch // 4, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelUnshuffle(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class _Upsample(nn.Module):
    """无模糊保峰上采样：Conv3x3 + PixelShuffle(2)。"""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, out_ch * 4, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelShuffle(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class ApertureGatedSkip(nn.Module):
    """孔径门控 U-Net Skip（Enc -> Dec）：H 列默认高权重直通，L 列自主抑制 1-bit 噪声直穿。"""

    def __init__(self, channels: int):
        super().__init__()
        self.gate_conv = nn.Conv2d(channels * 2 + 3, channels, kernel_size=1, bias=True)
        self.fuse_conv = nn.Conv2d(channels * 2, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.gate_conv.weight)
        nn.init.zeros_(self.gate_conv.bias)

    def forward(self, f_up: torch.Tensor, f_enc: torch.Tensor, p_ap: torch.Tensor) -> torch.Tensor:
        """f_up, f_enc: [N, C, H, W], p_ap: [N, 3, 1, W]。"""
        h = f_up.shape[-2]
        p_ap_map = p_ap.to(dtype=f_up.dtype).expand(-1, -1, h, -1)
        q_ap = p_ap[:, 0:1, :, :].to(dtype=f_up.dtype)
        g_skip = torch.sigmoid(self.gate_conv(torch.cat([f_enc, f_up, p_ap_map], dim=1)) + 2.0 * q_ap)
        return self.fuse_conv(torch.cat([f_up, g_skip * f_enc], dim=1))


class FreqHistoOutputRefiner(nn.Module):
    """轻量化频空双域精炼输出头（删除全分辨率 2xMDTA）：
    1. p_scene 驱动的 6 强度分箱逐段非线性辐射校准；
    2. 距离-方位正交可分离列门控频谱调制（FP32 rfft2/irfft2）。
    """

    def __init__(
        self,
        in_ch: int = 32,
        d_scene: int = 128,
        num_intensity_bins: int = 6,
        freq_bins_y: int = 8,
        freq_bins_x: int = 8,
    ):
        super().__init__()
        self.in_ch = int(in_ch)
        self.d_scene = int(d_scene)
        self.num_intensity_bins = int(num_intensity_bins)

        ctrl_dim = 32
        self.ctrl_proj = nn.Sequential(
            nn.Linear(self.d_scene + 3, ctrl_dim, bias=True),
            nn.GELU(),
        )
        self.bin_head = nn.Linear(ctrl_dim, self.num_intensity_bins * 2 * self.in_ch, bias=True)
        centers = torch.linspace(-1.5, 2.5, self.num_intensity_bins, dtype=torch.float32)
        self.register_buffer('bin_centers', centers, persistent=False)
        self.bin_log_beta = nn.Parameter(torch.full((self.num_intensity_bins,), math.log(2.0)))

        self.spectral_mod = OrthoSepSpectralMod(
            in_ch=self.in_ch,
            cond_dim=self.d_scene + 3,
            freq_bins_y=freq_bins_y,
            freq_bins_x=freq_bins_x,
            spatial_aperture_gate=True,
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.zeros_(self.bin_head.weight)
        nn.init.zeros_(self.bin_head.bias)
        self.spectral_mod.reset_zero_init_branches()

    def forward(
        self,
        feat: torch.Tensor,
        p_scene: torch.Tensor,
        p_ap: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        """feat: [B, T, C, H, W], p_scene: [B, T, 4, D], p_ap: [B, T, 3, 1, W]。"""
        bsz, t_count, ch, height, width = feat.shape

        # 1. p_scene 沿宽线性插值至 W，驱动 6 分箱逐段非线性辐射校准
        ps_w = (
            F.interpolate(
                p_scene.permute(0, 1, 3, 2).reshape(bsz * t_count, self.d_scene, -1),
                size=width,
                mode='linear',
                align_corners=False,
            )
            .reshape(bsz, t_count, self.d_scene, width)
            .permute(0, 1, 3, 2)
        )  # [B, T, W, D]
        p_col = p_ap.squeeze(3).permute(0, 1, 3, 2).to(dtype=ps_w.dtype)  # [B, T, W, 3]
        ctrl = self.ctrl_proj(torch.cat([ps_w, p_col], dim=-1))
        bin_params = self.bin_head(ctrl).reshape(bsz, t_count, width, self.num_intensity_bins, 2, ch)
        d_gamma = 0.5 * torch.tanh(bin_params[..., 0, :].float()).permute(0, 1, 3, 4, 2)  # [B, T, M, C, W]
        d_beta = 0.5 * torch.tanh(bin_params[..., 1, :].float()).permute(0, 1, 3, 4, 2)

        f_f32 = feat.float()
        amp = torch.sqrt(f_f32.square().mean(dim=2, keepdim=True) + 1e-6)
        amp_mu = amp.mean(dim=(-2, -1), keepdim=True)
        amp_std = torch.sqrt(amp.var(dim=(-2, -1), unbiased=False, keepdim=True) + 1e-5)
        amp_hat = ((amp - amp_mu) / amp_std).clamp(-4.0, 6.0)

        beta = self.bin_log_beta.float().clamp(-2.0, 3.0).exp().view(1, 1, self.num_intensity_bins, 1, 1)
        centers = self.bin_centers.view(1, 1, self.num_intensity_bins, 1, 1)
        w_bins = torch.softmax(-beta * (amp_hat - centers).square(), dim=2)

        gamma_map = torch.einsum('btmhw,btmcw->btchw', w_bins, d_gamma)
        beta_map = torch.einsum('btmhw,btmcw->btchw', w_bins, d_beta)
        f_rad = (f_f32 * (1.0 + gamma_map) + beta_map).to(dtype=feat.dtype)
        histo_rms = float((f_rad.detach().float() - feat.detach().float()).square().mean().sqrt().item())

        # 2. 正交可分离列门控频谱调制
        frame_cond = torch.cat([p_scene.mean(dim=2), p_ap.mean(dim=(-2, -1)).to(dtype=p_scene.dtype)], dim=-1)
        f_spec, spec_rms = self.spectral_mod(f_rad, frame_cond, p_ap=p_ap)

        tele = {
            'v5_head_histo_rms': histo_rms,
            'v5_head_spec_rms': spec_rms,
        }
        return f_spec, tele


@ARCH_REGISTRY.register()
class APStatFormer(nn.Module):
    """APStat-Former (v5.1)：单帧 Stage 1 与九帧 Stage 2 共享 100% 骨干权重的统一架构。"""

    def __init__(
        self,
        in_chans: int = 1,
        channels: Sequence[int] = (32, 64, 96, 160),
        num_blocks: Sequence[int] = (2, 3, 3, 4),
        heads: Sequence[int] = (2, 4, 4, 8),
        ffn_expansion: float = 2.0,
        d_scene: int = 128,
        deep_block_type: str = 'ortho_axial_rope',
        use_ap_adaln: bool = True,
        zero_ap_adaln_cond: bool = False,
        adaln_hidden: int = 16,
        aperture_length: float | None = None,
        use_scene_stat: bool = False,
        scene_stat_opt: dict | None = None,
        use_slot_dict: bool = False,
        slot_dict_opt: dict | None = None,
        causal_mode: str = 'full',
        blind_mode: bool = False,
        ckpt_levels: Sequence[int] = (),
        num_intensity_bins: int = 6,
        freq_bins_y: int = 8,
        freq_bins_x: int = 8,
        num_frames: int | None = None,
        grid_w: int | None = None,
        frame_height: int | None = None,
        frame_width: int | None = None,
        frame_step: int | None = None,
        valid_margin: float | None = None,
        logic_length: float | None = None,
        h_intervals: tuple[tuple[int, int], ...] | list[list[int]] | None = None,
    ):
        super().__init__()
        if len(channels) != 4 or len(num_blocks) != 4 or len(heads) != 4:
            raise ValueError('channels, num_blocks, and heads must each have length 4.')
        deep_block_type = str(deep_block_type).lower()
        if deep_block_type not in ('ortho_axial_rope', 'ortho_axial_nope', 'pure_mdta'):
            raise ValueError(f'Unsupported deep_block_type: {deep_block_type}')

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
        self.in_chans = int(in_chans)
        self.channels = tuple(int(c) for c in channels)
        self.num_blocks = tuple(int(b) for b in num_blocks)
        self.heads = tuple(int(h) for h in heads)
        self.ffn_expansion = float(ffn_expansion)
        self.d_scene = int(d_scene)
        self.deep_block_type = deep_block_type
        self.use_ap_adaln = bool(use_ap_adaln)
        self.zero_ap_adaln_cond = bool(zero_ap_adaln_cond)
        self.aperture_length = self.geom.aperture_length
        self.num_frames = self.geom.num_frames
        self.grid_w = self.geom.grid_w
        self.use_scene_stat = bool(use_scene_stat)
        self.use_slot_dict = bool(use_slot_dict)
        self.causal_mode = str(causal_mode).lower()
        self.blind_mode = bool(blind_mode)
        self.ckpt_levels = frozenset(int(v) for v in ckpt_levels)

        c1, c2, c3, c4 = self.channels
        b1, b2, b3, b4 = self.num_blocks
        h1, h2, h3, h4 = self.heads
        b4_pre = b4 // 2
        b4_post = b4 - b4_pre

        # 编码端 AdaLN 输入维度（仅孔径先验 [q_ap, |d_g q_ap|]）与解码端 AdaLN 输入维度（孔径先验 + p_scene）
        enc_cond_dim = 2 if self.use_ap_adaln else 0
        dec_cond_dim = (self.d_scene + 2) if self.use_ap_adaln else self.d_scene

        def _make_deep_block(dim: int, num_h: int, cond_dim: int) -> nn.Module:
            if self.deep_block_type == 'pure_mdta':
                return GatedMDTABlock(
                    dim=dim, num_heads=num_h, ffn_expansion=self.ffn_expansion,
                    cond_in_dim=cond_dim, adaln_hidden=adaln_hidden,
                )
            return OrthoAxialRoPE2DBlock(
                dim=dim, num_heads=num_h, ffn_expansion=self.ffn_expansion,
                use_rope=(self.deep_block_type == 'ortho_axial_rope'),
                cond_in_dim=cond_dim, adaln_hidden=adaln_hidden,
            )

        # Stem: [lq, q_ap, |d_g q_ap|] -> C1
        self.stem = nn.Conv2d(self.in_chans + 2, c1, kernel_size=3, stride=1, padding=1, bias=True)

        # Encoder
        self.enc1 = nn.ModuleList([
            GatedMDTABlock(c1, h1, self.ffn_expansion, enc_cond_dim, adaln_hidden) for _ in range(b1)
        ])
        self.down1_2 = _Downsample(c1, c2)
        self.enc2 = nn.ModuleList([
            GatedMDTABlock(c2, h2, self.ffn_expansion, enc_cond_dim, adaln_hidden) for _ in range(b2)
        ])
        self.down2_3 = _Downsample(c2, c3)
        self.enc3 = nn.ModuleList([
            _make_deep_block(c3, h3, enc_cond_dim) for _ in range(b3)
        ])
        self.down3_4 = _Downsample(c3, c4)

        # Latent: 前半段提取深度单帧语义 -> SceneStat-AdaLN -> 后半段融合场景统计
        self.latent_pre = nn.ModuleList([
            _make_deep_block(c4, h4, enc_cond_dim) for _ in range(b4_pre)
        ])
        self.intra_stat = IntraSceneStatEncoder(in_ch=c4, d_scene=self.d_scene, grid_w=self.grid_w, hidden_dim=64)

        if self.use_scene_stat:
            ss_cfg = dict(scene_stat_opt or {})
            ss_cfg.setdefault('causal_mode', self.causal_mode)
            ss_cfg.setdefault('blind_mode', self.blind_mode)
            ss_cfg.setdefault('num_frames', self.num_frames)
            ss_cfg.setdefault('grid_w', self.grid_w)
            ss_cfg.setdefault('frame_width', self.geom.frame_width)
            ss_cfg.setdefault('frame_step', self.geom.frame_step)
            self.scene_stat = SceneStatAdaLN(in_ch=c4, d_scene=self.d_scene, **ss_cfg)
        else:
            self.scene_stat = None

        if self.use_slot_dict:
            sd_cfg = dict(slot_dict_opt or {})
            sd_cfg.setdefault('causal_mode', self.causal_mode)
            sd_cfg.setdefault('blind_mode', self.blind_mode)
            self.slot_dict = SlotSceneHDict(lat_ch=c4, dec_ch=c3, **sd_cfg)
        else:
            self.slot_dict = None

        self.latent_post = nn.ModuleList([
            _make_deep_block(c4, h4, dec_cond_dim) for _ in range(b4_post)
        ])

        # Decoder + Aperture-Gated Skip
        self.up4_3 = _Upsample(c4, c3)
        self.skip3 = ApertureGatedSkip(c3)
        self.dec3 = nn.ModuleList([
            _make_deep_block(c3, h3, dec_cond_dim) for _ in range(b3)
        ])

        self.up3_2 = _Upsample(c3, c2)
        self.skip2 = ApertureGatedSkip(c2)
        self.dec2 = nn.ModuleList([
            GatedMDTABlock(c2, h2, self.ffn_expansion, dec_cond_dim, adaln_hidden) for _ in range(b2)
        ])

        self.up2_1 = _Upsample(c2, c1)
        self.skip1 = ApertureGatedSkip(c1)
        self.dec1 = nn.ModuleList([
            GatedMDTABlock(c1, h1, self.ffn_expansion, dec_cond_dim, adaln_hidden) for _ in range(b1)
        ])

        # 轻量化频空精炼输出头（无全分辨率 MDTA）
        self.output_refiner = FreqHistoOutputRefiner(
            in_ch=c1,
            d_scene=self.d_scene,
            num_intensity_bins=num_intensity_bins,
            freq_bins_y=freq_bins_y,
            freq_bins_x=freq_bins_x,
        )

        # 质量自适应门控外层残差：g_in 初始约 1.0
        self.res_gate = nn.Sequential(
            nn.Conv2d(c1 + 3, 16, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(16, 1, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.res_gate[2].weight)
        nn.init.constant_(self.res_gate[2].bias, -2.5)
        self.out_conv = nn.Conv2d(c1, self.in_chans, kernel_size=3, stride=1, padding=1, bias=True)

    def reset_stage2_zero_init(self):
        """重置 Stage 2 新增跨帧模块的零初始化分支，保证热启恒等误差 < 1e-6。"""
        if self.scene_stat is not None:
            self.scene_stat.reset_zero_init_branches()
        if self.slot_dict is not None:
            self.slot_dict.reset_zero_init_branches()

    def load_single_stage_weights(self, state_dict: dict[str, torch.Tensor]) -> tuple[list[str], list[str]]:
        """将 Stage 1 V5_Single 权重严格载入 Stage 2 APStatFormer，仅允许 scene_stat/slot_dict 为新增缺失键。"""
        clean_state = {
            (k[7:] if k.startswith('module.') else k): v for k, v in state_dict.items()
        }
        missing, unexpected = self.load_state_dict(clean_state, strict=False)
        allowed_prefixes = ('scene_stat.', 'slot_dict.')
        bad_missing = [k for k in missing if not k.startswith(allowed_prefixes)]
        if bad_missing or unexpected:
            raise RuntimeError(
                f'Stage 1->2 weight mismatch! bad_missing={bad_missing}, unexpected={unexpected}'
            )
        self.reset_stage2_zero_init()
        return missing, unexpected

    def _run_blocks(
        self,
        blocks: nn.ModuleList,
        x: torch.Tensor,
        cond_col: torch.Tensor | None,
        level: int,
    ) -> torch.Tensor:
        use_ckpt = self.training and torch.is_grad_enabled() and (level in self.ckpt_levels)
        for blk in blocks:
            if use_ckpt:
                if cond_col is not None:
                    x = grad_checkpoint(blk, x, cond_col, use_reentrant=False)
                else:
                    x = grad_checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x, cond_col)
        return x

    @staticmethod
    def _downsample_p_ap(p_ap_flat: torch.Tensor, width: int) -> torch.Tensor:
        """将 [N, 3, 1, W_full] 孔径先验下采样至当前尺度宽度 [N, 3, 1, W]。"""
        if p_ap_flat.shape[-1] == width:
            return p_ap_flat
        return F.interpolate(p_ap_flat.squeeze(2), size=width, mode='area').unsqueeze(2)

    def _make_enc_cond(self, p_ap_lvl: torch.Tensor, dtype: torch.dtype) -> torch.Tensor | None:
        if not self.use_ap_adaln:
            return None
        # [N, 2, 1, W] -> [N, W, 2]
        ap2 = p_ap_lvl[:, :2, 0, :].permute(0, 2, 1).to(dtype=dtype)
        # Step 6 消融开关：清零全层 AdaLN 的孔径条件输入，仅保留 Stem 孔径注入
        if self.zero_ap_adaln_cond:
            ap2 = torch.zeros_like(ap2)
        return ap2

    def _make_dec_cond(
        self,
        p_ap_lvl: torch.Tensor,
        p_scene_flat: torch.Tensor,
        width: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        # p_scene_flat: [N, D, 4] -> interp -> [N, W, D]
        ps = F.interpolate(p_scene_flat, size=width, mode='linear', align_corners=False).permute(0, 2, 1)
        if not self.use_ap_adaln:
            return ps.to(dtype=dtype)
        ap2 = p_ap_lvl[:, :2, 0, :].permute(0, 2, 1).to(dtype=dtype)
        if self.zero_ap_adaln_cond:
            ap2 = torch.zeros_like(ap2)
        return torch.cat([ap2, ps.to(dtype=dtype)], dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        frame_ids: torch.Tensor | None = None,
        token_quality: torch.Tensor | None = None,
        masked_source_frames: torch.Tensor | Sequence[int] | None = None,
        return_telemetry: bool = False,
    ):
        """统一支持 4D 单帧 [B, 1, H, W] 与 5D 序列 [B, T, 1, H, W] 输入。"""
        is_4d = x.ndim == 4
        if is_4d:
            lq_seq = x.unsqueeze(1)
        elif x.ndim == 5:
            lq_seq = x
        else:
            raise ValueError(f'APStatFormer expects 4D or 5D input, got shape {tuple(x.shape)}')

        bsz, t_count, ch, height, width = lq_seq.shape
        if height % 8 != 0 or width % 8 != 0:
            raise ValueError(f'Height and width must be divisible by 8, got ({height}, {width})')

        device = lq_seq.device
        if frame_ids is None:
            fids = torch.arange(t_count, dtype=torch.long, device=device).unsqueeze(0).expand(bsz, t_count)
        else:
            fids = frame_ids.to(device=device, dtype=torch.long)
            if fids.ndim == 1:
                fids = fids.unsqueeze(1)

        # 1. 构造全分辨率合成孔径先验 P_ap = [q_ap, |d_g q_ap|, q_raw] -> [B, T, 3, 1, W]
        p_ap, q_ap, _ = compute_aperture_priors(
            frame_ids=fids,
            width=width,
            token_quality=token_quality,
            aperture_length=self.geom.aperture_length,
            frame_width=self.geom.frame_width,
            stride=self.geom.frame_step,
            valid_margin=self.geom.valid_margin,
            logic_length=self.geom.logic_length,
            h_intervals=self.geom.h_intervals,
            use_step_only=False,
        )
        n_bt = bsz * t_count
        p_ap_1 = p_ap.reshape(n_bt, 3, 1, width)
        p_ap_2 = self._downsample_p_ap(p_ap_1, width // 2)
        p_ap_3 = self._downsample_p_ap(p_ap_1, width // 4)
        p_ap_4 = self._downsample_p_ap(p_ap_1, width // 8)

        # Stem 输入拼接：[lq, q_ap, |d_g q_ap|]
        x_lq_flat = lq_seq.reshape(n_bt, ch, height, width)
        ap_in = p_ap_1[:, :2, :, :].to(dtype=x_lq_flat.dtype).expand(-1, -1, height, -1)
        f = self.stem(torch.cat([x_lq_flat, ap_in], dim=1))
        feat_dtype = f.dtype

        # 2. Encoder (L1 -> L2 -> L3 -> Latent_Pre)
        e1 = self._run_blocks(self.enc1, f, self._make_enc_cond(p_ap_1, feat_dtype), level=1)
        e2 = self._run_blocks(self.enc2, self.down1_2(e1), self._make_enc_cond(p_ap_2, feat_dtype), level=2)
        e3 = self._run_blocks(self.enc3, self.down2_3(e2), self._make_enc_cond(p_ap_3, feat_dtype), level=3)
        lat_pre = self._run_blocks(self.latent_pre, self.down3_4(e3), self._make_enc_cond(p_ap_4, feat_dtype), level=4)

        # 3. 场景统计中枢：p_scene = p_intra + W_zero(p_cross)
        h_l, w_l = lat_pre.shape[-2], lat_pre.shape[-1]
        f_lat_seq = lat_pre.reshape(bsz, t_count, self.channels[3], h_l, w_l)
        p_ap_lat_seq = p_ap_4.reshape(bsz, t_count, 3, 1, w_l)
        p_intra, ap_strip = self.intra_stat(f_lat_seq, p_ap_lat_seq)  # [B, T, 4, d_scene]

        tele: dict[str, float] = {}
        if self.scene_stat is not None:
            delta_p, ss_tele = self.scene_stat(
                f_lat=f_lat_seq,
                lq_seq=lq_seq,
                p_intra=p_intra,
                ap_strip=ap_strip,
                p_ap_lat=p_ap_lat_seq,
                frame_ids=fids,
                masked_source_frames=masked_source_frames,
            )
            p_scene = p_intra + delta_p
            tele.update(ss_tele)
        else:
            p_scene = p_intra

        # 可选 Step 5：竞争式逐帧动态 H 字典 [B, T, M, d]
        if self.slot_dict is not None:
            slots, has_h_slot, sd_tele = self.slot_dict.build_per_frame_dict(
                f_lat=f_lat_seq,
                p_ap_lat=p_ap_lat_seq,
                frame_ids=fids,
                masked_source_frames=masked_source_frames,
            )
            tele.update(sd_tele)
        else:
            slots, has_h_slot = None, None

        p_scene_flat = p_scene.reshape(n_bt, self.grid_w, self.d_scene).permute(0, 2, 1)  # [N, D, grid_w]

        # 4. Latent_Post & Decoder (全层 AdaLN-Zero 注入 p_scene + 孔径门控 Skip)
        lat_post = self._run_blocks(
            self.latent_post, lat_pre, self._make_dec_cond(p_ap_4, p_scene_flat, width // 8, feat_dtype), level=4
        )

        def _run_skip(skip_mod: nn.Module, f_u: torch.Tensor, f_e: torch.Tensor, p_a: torch.Tensor, lvl: int) -> torch.Tensor:
            if self.training and torch.is_grad_enabled() and (lvl in self.ckpt_levels):
                return grad_checkpoint(skip_mod, f_u, f_e, p_a, use_reentrant=False)
            return skip_mod(f_u, f_e, p_a)

        d3_in = _run_skip(self.skip3, self.up4_3(lat_post), e3, p_ap_3, 3)
        if self.slot_dict is not None and slots is not None and has_h_slot is not None:
            d3_seq = d3_in.reshape(bsz, t_count, self.channels[2], height // 4, width // 4)
            p_ap_3_seq = p_ap_3.reshape(bsz, t_count, 3, 1, width // 4)
            d3_seq, sd_inj_tele = self.slot_dict.query_and_inject(d3_seq, slots, has_h_slot, p_ap_3_seq)
            tele.update(sd_inj_tele)
            d3_in = d3_seq.reshape(n_bt, self.channels[2], height // 4, width // 4)
        d3 = self._run_blocks(
            self.dec3, d3_in, self._make_dec_cond(p_ap_3, p_scene_flat, width // 4, feat_dtype), level=3
        )

        d2_in = _run_skip(self.skip2, self.up3_2(d3), e2, p_ap_2, 2)
        d2 = self._run_blocks(
            self.dec2, d2_in, self._make_dec_cond(p_ap_2, p_scene_flat, width // 2, feat_dtype), level=2
        )

        d1_in = _run_skip(self.skip1, self.up2_1(d2), e1, p_ap_1, 1)
        d1 = self._run_blocks(
            self.dec1, d1_in, self._make_dec_cond(p_ap_1, p_scene_flat, width, feat_dtype), level=1
        )

        # 5. 轻量化频空精炼输出头（6 分箱辐射校准 + 列门控正交频谱调制；level 1 开 checkpoint 时同步重计算省显存）
        d1_seq = d1.reshape(bsz, t_count, self.channels[0], height, width)
        if self.training and torch.is_grad_enabled() and (1 in self.ckpt_levels):
            f_ref_seq = grad_checkpoint(
                lambda feat_in, ps_in, pap_in: self.output_refiner(feat_in, p_scene=ps_in, p_ap=pap_in)[0],
                d1_seq,
                p_scene,
                p_ap,
                use_reentrant=False,
            )
        else:
            f_ref_seq, head_tele = self.output_refiner(d1_seq, p_scene=p_scene, p_ap=p_ap)
            tele.update(head_tele)
        f_ref = f_ref_seq.reshape(n_bt, self.channels[0], height, width)

        # 6. 质量自适应门控外层残差
        p_ap_full = p_ap_1.to(dtype=f_ref.dtype).expand(-1, -1, height, -1)
        q_ap_1 = p_ap_1[:, 0:1, :, :].to(dtype=f_ref.dtype)
        g_in = 1.0 - 0.5 * (1.0 - q_ap_1) * torch.sigmoid(self.res_gate(torch.cat([f_ref, p_ap_full], dim=1)))
        out_flat = g_in * x_lq_flat + self.out_conv(f_ref)
        tele['v5_res_gate_mean'] = float(g_in.detach().float().mean().item())

        out = out_flat.reshape(bsz, ch, height, width) if is_4d else out_flat.reshape(bsz, t_count, ch, height, width)
        if return_telemetry:
            return out, tele
        return out
