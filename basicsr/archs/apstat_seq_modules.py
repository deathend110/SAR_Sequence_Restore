"""APStat-Former (v5.1) 序列专属与孔径/场景条件化核心模块。

包含：
1. IntraSceneStatEncoder：帧内 4 条带 FP32 四阶统计 [mu, std, q10, q90] + ap_strip -> p_intra；
2. SceneStatAdaLN：1/8x 物理对齐跨帧统计中枢（可见 H 区按地面去重 FP32 通道统计 + 16-bin 径向对数 PSD
   + 2 层严格 Causal_L1 跨帧条带交互 -> p_cross，以 p_scene = p_intra + W_zero(p_cross) 保证热启恒等 <1e-6，
   并严格遵守 DDP static_graph 零值 dummy token 静态计算图铁律）；
3. SlotSceneHDict（可选 Step 5 增量）：M=16, d=64 槽位维竞争式动态 H 字典，逐帧独立可见池输出 [B, T, M, d]
   并实时遥测有效秩与槽间最大余弦相似度；
4. ColumnAdaLNZero：L1–L4 全层逐列零初始化 AdaLN-Zero 条件调制器。
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from basicsr.archs.arch_util import trunc_normal_
from basicsr.archs.ucan_v3_modules import _StripCrossFrameBlock, _masked_frame_flags, compute_aperture_priors
from basicsr.utils.sar_geometry import resolve_sar_geometry


def _strip_four_moments_fp32(feat: torch.Tensor, grid_w: int = 4) -> torch.Tensor:
    """对 [B, T, C, H, W] 特征按横向 grid_w=4 条带提取 FP32 四阶统计 [mu, std, q10, q90]。

    返回形状：[B, T, grid_w, 4 * C] (float32)。
    """
    bsz, t_count, ch, height, width = feat.shape
    if width % grid_w != 0:
        raise ValueError(f'Width {width} must be divisible by grid_w={grid_w}.')
    w_strip = width // grid_w
    strips = (
        feat.reshape(bsz, t_count, ch, height, grid_w, w_strip)
        .permute(0, 1, 4, 2, 3, 5)
        .reshape(bsz, t_count, grid_w, ch, height * w_strip)
        .float()
    )
    mu = strips.mean(dim=-1)
    centered = strips - mu.unsqueeze(-1)
    std = torch.sqrt(centered.square().mean(dim=-1) + 1e-6)
    # 使用精确分位数（torch.quantile 在大张量有 2^24 元素限制，这里单条带元素数 <= 64*16=1024，极快且精确）
    qs = torch.quantile(strips, torch.tensor([0.10, 0.90], device=feat.device, dtype=torch.float32), dim=-1)
    q10, q90 = qs[0], qs[1]
    return torch.cat([mu, std, q10, q90], dim=-1)


class IntraSceneStatEncoder(nn.Module):
    """单帧与序列共享的帧内条带场景统计编码器：f_lat + p_ap -> p_intra [B, T, 4, d_scene]。"""

    def __init__(self, in_ch: int = 160, d_scene: int = 128, grid_w: int = 4, hidden_dim: int = 64):
        super().__init__()
        self.in_ch = int(in_ch)
        self.d_scene = int(d_scene)
        self.grid_w = int(grid_w)
        raw_dim = self.in_ch * 4 + 3
        self.norm = nn.LayerNorm(raw_dim)
        self.mlp = nn.Sequential(
            nn.Linear(raw_dim, hidden_dim, bias=True),
            nn.GELU(),
            nn.Linear(hidden_dim, self.d_scene, bias=True),
        )
        self.out_norm = nn.LayerNorm(self.d_scene)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, f_lat: torch.Tensor, p_ap_lat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """f_lat: [B, T, C, H_l, W_l], p_ap_lat: [B, T, 3, 1, W_l]。返回 (p_intra, ap_strip)。"""
        bsz, t_count, _, _, w_l = f_lat.shape
        w_strip = w_l // self.grid_w
        moments = _strip_four_moments_fp32(f_lat, grid_w=self.grid_w)  # [B, T, 4, 4C] fp32
        ap_strip = (
            p_ap_lat.squeeze(3)
            .reshape(bsz, t_count, 3, self.grid_w, w_strip)
            .mean(dim=-1)
            .permute(0, 1, 3, 2)
            .float()
        )  # [B, T, 4, 3] fp32
        raw = torch.cat([moments, ap_strip], dim=-1).to(dtype=self.norm.weight.dtype)
        p_intra = self.out_norm(self.mlp(self.norm(raw)))
        return p_intra, ap_strip


class ColumnAdaLNZero(nn.Module):
    """逐列零初始化 AdaLN-Zero 调制器。

    将逐列物理先验 [q_ap, |d_g q_ap|] 与可选场景向量 p_scene 经零初始化线性投影，
    生成 (gamma1, beta1, gamma2, beta2) 调制块内两个 LayerNorm 输出。
    """

    def __init__(
        self,
        channels: int,
        cond_in_dim: int,
        hidden_dim: int = 16,
        num_norms: int = 2,
    ):
        super().__init__()
        self.channels = int(channels)
        self.num_norms = int(num_norms)
        self.mlp = nn.Sequential(
            nn.Linear(cond_in_dim, hidden_dim, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.num_norms * 2 * self.channels, bias=True),
        )
        self._init_weights()

    def _init_weights(self):
        trunc_normal_(self.mlp[0].weight, std=0.02)
        nn.init.zeros_(self.mlp[0].bias)
        self.reset_zero_init_branches()

    def reset_zero_init_branches(self):
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, cond_col: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """cond_col: [N, W, cond_in_dim] -> 返回 2*num_norms 个 [N, C, 1, W] 张量。"""
        out = self.mlp(cond_col).permute(0, 2, 1).unsqueeze(2)  # [N, 2*num_norms*C, 1, W]
        return out.chunk(self.num_norms * 2, dim=1)


def _build_dedup_h_col_mask_per_target(
    frame_ids: torch.Tensor,
    q_lat: torch.Tensor,
    masked_frame_bool: torch.Tensor | None,
    causal_mode: str,
    blind_mode: bool,
    h_quality_threshold: float = 0.75,
    frame_width: int = 512,
    frame_step: int = 128,
    num_frames: int = 9,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按目标帧 t_q 构造严格因果且物理地面去重的可见外部 H 列掩膜。

    Args:
        frame_ids: [B, T] long
        q_lat:     [B, T, W_l] float32（1/8x 尺度的逐列 q_ap）
        masked_frame_bool: [B, T] bool 或 None（被屏蔽不可作为外部参考来源的帧）
        causal_mode: 'full' 或 'causal_l1'
        blind_mode: True 时禁用全部跨帧来源（V5_Blind 盲对照）

    Returns:
        col_mask: [B, T_q, T_s, W_l] bool（True 表示源帧 t_s 的列 x 入选目标帧 t_q 的去重可见 H 池）
        has_ext_frame: [B, T_q] float32（是否存在任意未屏蔽外部可见帧，用于门控跨帧输出）
    """
    bsz, t_count, w_l = q_lat.shape
    device = q_lat.device
    step_l = max(1, int(round(float(w_l) * float(frame_step) / float(frame_width))))

    # 1. 目标帧 t_q 对源帧 t_s 的外部可见性 [B, T_q, T_s]
    slot_eye = torch.eye(t_count, dtype=torch.bool, device=device).unsqueeze(0)  # [1, T, T]
    ext_allowed = ~slot_eye.expand(bsz, t_count, t_count).clone()  # 仅允许外部帧 t_s != t_q

    if blind_mode or t_count <= 1:
        ext_allowed.zero_()
    else:
        if masked_frame_bool is not None:
            ext_allowed = ext_allowed & (~masked_frame_bool.unsqueeze(1))
        if causal_mode == 'causal_l1':
            # H 池本身严格限制 fid_s <= fid_q (L=0)，避免叠加 L=1 条带层产生两跳 L=2 泄漏
            causal_ok = frame_ids.unsqueeze(1) <= frame_ids.unsqueeze(2)
            ext_allowed = ext_allowed & causal_ok

    has_ext_frame = ext_allowed.any(dim=-1).to(torch.float32)  # [B, T_q]

    # 2. 筛选满足 q_ap >= threshold 的列并按物理地面列去重（优先高 q_ap，其次外侧锚帧 F0/F8，完全不依赖张量槽序）
    cand = ext_allowed.unsqueeze(-1) & (q_lat.unsqueeze(1) >= float(h_quality_threshold))  # [B, T_q, T_s, W_l]
    if not cand.any():
        return torch.zeros_like(cand), has_ext_frame

    x_idx = torch.arange(w_l, device=device, dtype=torch.long).view(1, 1, w_l)
    g_src = frame_ids.unsqueeze(-1) * step_l + x_idx  # [B, T_s, W_l]
    max_g = int(g_src.max().item()) + 1

    # 严格基于物理 fid 的优先级，保证任意 T 帧置换等变性（外侧锚帧优先）
    fid_f = frame_ids.to(torch.float32).unsqueeze(-1)  # [B, T_s, 1]
    max_fid = float(max(int(num_frames) - 1, 1))
    center_fid = 0.5 * max_fid
    priority = q_lat * 100.0 + (fid_f - center_fid).abs() * 1.0 + (max_fid - fid_f) * 1e-3  # [B, T_s, W_l]
    prio_exp = priority.unsqueeze(1).expand(bsz, t_count, t_count, w_l)
    prio_masked = torch.where(cand, prio_exp, torch.full_like(prio_exp, -1e9))

    flat_prio = prio_masked.reshape(bsz * t_count, t_count * w_l)
    flat_g = g_src.unsqueeze(1).expand(bsz, t_count, t_count, w_l).reshape(bsz * t_count, t_count * w_l)

    # 每个物理地面列 g 仅保留优先级最高的单一来源列
    max_prio_per_g = torch.full((bsz * t_count, max_g), -1e8, device=device, dtype=torch.float32)
    max_prio_per_g.scatter_reduce_(1, flat_g, flat_prio, reduce='amax', include_self=True)
    gathered_max = torch.gather(max_prio_per_g, 1, flat_g)
    is_winner = (flat_prio >= gathered_max - 1e-5) & (flat_prio > -1e7)

    # 极端并列保护（理论上唯一物理 fid 不会并列）：按物理 g 仅保留首个
    col_mask = is_winner.reshape(bsz, t_count, t_count, w_l) & cand
    return col_mask, has_ext_frame


class SceneStatAdaLN(nn.Module):
    """1/8x 物理对齐跨帧统计中枢（v5.1 主线跨帧模块，~0.07M）。

    功能：
    1. 构造按目标帧独立、物理地面去重的可见 H 区池（优先 F0/F8，屏蔽时平滑回落 F1/F7）；
    2. 在 FP32 下提取可见 H 区 Latent 逐通道 [mu, std, q10, q90] 与可见 H 区 lq 16-bin 径向对数 PSD；
    3. 结合 2 层置换等变跨帧条带 Transformer（Causal_L1 下第 0 层 L=1、第 1 层 L=0 严防两跳泄漏）；
    4. 通过零初始化 W_zero 输出残差增量，保证 Stage 2 热启误差 < 1e-6；
    5. 当 nh=0 (isolate_f4) 或 blind_mode=True (V5_Blind) 时，走完全相同的零值 dummy 路径并乘 has_ext=0.0，
       确保外部增量精确为 0.0 且 DDP static_graph 下全参数在计算图中。
    """

    def __init__(
        self,
        in_ch: int = 160,
        d_scene: int = 128,
        strip_dim: int = 48,
        num_heads: int = 4,
        num_layers: int = 2,
        num_frames: int = 9,
        grid_w: int = 4,
        psd_bins: int = 16,
        h_stat_hidden: int = 32,
        h_quality_threshold: float = 0.75,
        causal_mode: str = 'full',
        blind_mode: bool = False,
        frame_width: int | None = None,
        frame_step: int | None = None,
    ):
        super().__init__()
        self.geom = resolve_sar_geometry(
            num_frames=num_frames,
            frame_width=frame_width,
            frame_step=frame_step,
            grid_w=grid_w,
        )
        self.in_ch = int(in_ch)
        self.d_scene = int(d_scene)
        self.strip_dim = int(strip_dim)
        self.num_frames = self.geom.num_frames
        self.grid_w = self.geom.grid_w
        self.psd_bins = int(psd_bins)
        self.h_quality_threshold = float(h_quality_threshold)
        self.causal_mode = str(causal_mode).lower()
        self.blind_mode = bool(blind_mode)
        if self.causal_mode not in ('full', 'causal_l1'):
            raise ValueError(f'Unsupported causal_mode: {self.causal_mode}')

        # 可见 H 区统计 [4*C_lat] + 16-bin 径向对数 PSD -> strip_dim
        h_raw_dim = self.in_ch * 4 + self.psd_bins
        self.h_stat_norm = nn.LayerNorm(h_raw_dim)
        self.h_stat_mlp = nn.Sequential(
            nn.Linear(h_raw_dim, h_stat_hidden, bias=True),
            nn.GELU(),
            nn.Linear(h_stat_hidden, self.strip_dim, bias=True),
        )

        # 条带 token 输入投影：p_intra [d_scene] + h_vec [strip_dim] + ap_strip [3] -> strip_dim
        self.tok_in_norm = nn.LayerNorm(self.d_scene + self.strip_dim + 3)
        self.tok_in_proj = nn.Linear(self.d_scene + self.strip_dim + 3, self.strip_dim, bias=True)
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
        # 零初始化出口映射 W_zero：保证 iter 0 时 p_scene = p_intra + 0 严格恒等
        self.w_zero = nn.Linear(self.strip_dim, self.d_scene, bias=True)

        self._radial_bin_cache: dict[tuple[int, int, str], torch.Tensor] = {}
        self._init_weights()
        self.reset_zero_init_branches()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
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
        nn.init.zeros_(self.w_zero.weight)
        nn.init.zeros_(self.w_zero.bias)

    def _get_radial_bin_index(self, height: int, width: int, device: torch.device) -> torch.Tensor:
        key = (height, width, str(device))
        cached = self._radial_bin_cache.get(key)
        if cached is not None:
            return cached
        fy = torch.fft.fftfreq(height, d=1.0, device=device, dtype=torch.float32)
        fx = torch.fft.rfftfreq(width, d=1.0, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(fy, fx, indexing='ij')
        rad = torch.sqrt(gy * gy + gx * gx)
        rad_max = math.sqrt(0.5 * 0.5 + 0.5 * 0.5)
        idx = torch.floor((rad / (rad_max + 1e-12)).clamp(0.0, 1.0) * self.psd_bins).long()
        idx = idx.clamp(0, self.psd_bins - 1)
        if len(self._radial_bin_cache) < 16:
            self._radial_bin_cache[key] = idx
        return idx

    def _compute_frame_radial_log_psd(self, lq_seq: torch.Tensor) -> torch.Tensor:
        """在 FP32 下计算每帧每条带（grid_w=4）的 16-bin 径向平均对数功率谱。

        Args:
            lq_seq: [B, T, 1, H, W]
        Returns:
            psd_strip: [B, T, grid_w, psd_bins] float32
        """
        bsz, t_count, _, height, width = lq_seq.shape
        w_strip = width // self.grid_w
        # 将每帧拆分为 4 个与 128px 步长精确对齐的条带分别算 rfft2，天然兼容地面去重与任意 H
        strips = (
            lq_seq.squeeze(2)
            .reshape(bsz, t_count, height, self.grid_w, w_strip)
            .permute(0, 1, 3, 2, 4)
            .reshape(bsz * t_count * self.grid_w, height, w_strip)
            .float()
        )
        # 去均值防 DC 项主导动态范围
        strips = strips - strips.mean(dim=(-2, -1), keepdim=True)
        spec = torch.fft.rfft2(strips, norm='ortho')
        power = spec.real.square() + spec.imag.square()  # [N, H, W_s//2+1]
        bin_idx = self._get_radial_bin_index(height, w_strip, lq_seq.device).reshape(-1)
        n_total = strips.shape[0]
        flat_pow = power.reshape(n_total, -1)
        idx_exp = bin_idx.unsqueeze(0).expand(n_total, -1)

        bin_sum = torch.zeros((n_total, self.psd_bins), device=lq_seq.device, dtype=torch.float32)
        bin_cnt = torch.zeros((self.psd_bins,), device=lq_seq.device, dtype=torch.float32)
        bin_sum.scatter_add_(1, idx_exp, flat_pow)
        bin_cnt.scatter_add_(0, bin_idx, torch.ones_like(bin_idx, dtype=torch.float32))
        psd_mean = bin_sum / bin_cnt.clamp_min(1.0).unsqueeze(0)
        log_psd = torch.log1p(psd_mean * 100.0)
        return log_psd.reshape(bsz, t_count, self.grid_w, self.psd_bins)

    def _extract_visible_h_summary_fp32(
        self,
        f_lat: torch.Tensor,
        lq_seq: torch.Tensor,
        col_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """按目标帧独立聚合去重可见 H 池的 FP32 [mu, std, q10, q90] + 16-bin 径向对数 PSD。

        静态图安全：当某目标帧 nh=0 时，不跳过任何算子，返回全零向量与 has_h=0.0。
        Returns:
            h_raw: [B, T_q, 4*C + psd_bins] float32
            has_h: [B, T_q] float32
        """
        bsz, t_count, ch, h_l, w_l = f_lat.shape
        device = f_lat.device

        # 逐列提取 Latent 特征均值/二阶矩与分位数近似（保持全张量矢量化、零 Python 循环分支）
        # 对每个源帧列 (t_s, x) 先沿 H_l 统计 [mu, m2, q10, q90]，再用 col_mask 加权归约，
        # 既保持精确 FP32 分位数，又避免 [B, T_q, T_s, C, H_l, W_l] 巨量内存拷贝！
        f_f32 = f_lat.float()  # [B, T_s, C, H_l, W_l]
        col_mu = f_f32.mean(dim=3)  # [B, T_s, C, W_l]
        col_m2 = f_f32.square().mean(dim=3)  # [B, T_s, C, W_l]
        qs = torch.quantile(
            f_f32.permute(0, 1, 2, 4, 3),
            torch.tensor([0.10, 0.90], device=device, dtype=torch.float32),
            dim=-1,
        )  # [2, B, T_s, C, W_l]
        col_q10, col_q90 = qs[0], qs[1]

        w_mask = col_mask.to(torch.float32)  # [B, T_q, T_s, W_l]
        cnt = w_mask.sum(dim=(2, 3))  # [B, T_q]
        has_h = (cnt > 0.5).to(torch.float32)  # [B, T_q]
        denom = cnt.clamp_min(1.0).unsqueeze(-1)  # [B, T_q, 1]

        # 矢量化加权平均：einsum('bqsw,bscw->bqc')
        h_mu = torch.einsum('bqsw,bscw->bqc', w_mask, col_mu) / denom
        h_m2 = torch.einsum('bqsw,bscw->bqc', w_mask, col_m2) / denom
        h_var = (h_m2 - h_mu.square()).clamp_min(0.0)
        h_std = torch.sqrt(h_var + 1e-6) * has_h.unsqueeze(-1)
        h_q10 = torch.einsum('bqsw,bscw->bqc', w_mask, col_q10) / denom
        h_q90 = torch.einsum('bqsw,bscw->bqc', w_mask, col_q90) / denom

        # 可见 H 区 16-bin 径向对数 PSD（按每条带入选 H 列比例加权聚合）
        psd_strip = self._compute_frame_radial_log_psd(lq_seq)  # [B, T_s, 4, 16]
        w_strip = w_l // self.grid_w
        strip_w = w_mask.reshape(bsz, t_count, t_count, self.grid_w, w_strip).sum(dim=-1)  # [B, T_q, T_s, 4]
        strip_denom = strip_w.sum(dim=(2, 3)).clamp_min(1.0).unsqueeze(-1)
        h_psd = torch.einsum('bqsk,bskp->bqp', strip_w, psd_strip) / strip_denom  # [B, T_q, 16]

        h_raw = torch.cat([h_mu, h_std, h_q10, h_q90, h_psd], dim=-1) * has_h.unsqueeze(-1)
        return h_raw, has_h

    def forward(
        self,
        f_lat: torch.Tensor,
        lq_seq: torch.Tensor,
        p_intra: torch.Tensor,
        ap_strip: torch.Tensor,
        p_ap_lat: torch.Tensor,
        frame_ids: torch.Tensor,
        masked_source_frames: torch.Tensor | Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, dict]:
        """计算跨帧增量 delta_p_scene = W_zero(p_cross) [B, T, 4, d_scene] 与遥测字典。"""
        bsz, t_count, _, _, w_l = f_lat.shape
        device = f_lat.device

        q_lat = p_ap_lat[:, :, 0, 0, :].float()  # [B, T, W_l]
        masked_frame_bool = _masked_frame_flags(frame_ids, masked_source_frames)

        # 1. 构造严格因果、物理地面去重的可见 H 列掩膜与帧级外部可见标志
        col_mask, has_ext_frame = _build_dedup_h_col_mask_per_target(
            frame_ids=frame_ids,
            q_lat=q_lat,
            masked_frame_bool=masked_frame_bool,
            causal_mode=self.causal_mode,
            blind_mode=self.blind_mode,
            h_quality_threshold=self.h_quality_threshold,
            frame_width=self.geom.frame_width,
            frame_step=self.geom.frame_step,
            num_frames=self.num_frames,
        )

        # 2. 提取可见 H 统计 + 16-bin 径向对数 PSD（始终走完整算子路径，nh=0 时输出零向量）
        h_raw, has_h = self._extract_visible_h_summary_fp32(f_lat, lq_seq, col_mask)
        h_vec = self.h_stat_mlp(self.h_stat_norm(h_raw.to(dtype=p_intra.dtype))) * has_h.to(dtype=p_intra.dtype).unsqueeze(-1)
        h_vec_strip = h_vec.unsqueeze(2).expand(bsz, t_count, self.grid_w, self.strip_dim)

        # 3. 2 层跨帧条带 Transformer（严格 Causal_L1：第 0 层 L=1，第 1 层 L=0；blind 模式只允许自身）
        tok_in = torch.cat([p_intra, h_vec_strip, ap_strip.to(dtype=p_intra.dtype)], dim=-1)
        z_raw = self.tok_in_proj(self.tok_in_norm(tok_in))

        col_ids = (
            torch.arange(self.grid_w, dtype=torch.long, device=device)
            .view(1, 1, self.grid_w)
            .expand(bsz, t_count, self.grid_w)
        )
        frame_grid = frame_ids.unsqueeze(-1).expand(bsz, t_count, self.grid_w)
        s_grid = frame_grid + col_ids
        z0 = (z_raw + self.frame_embed(frame_grid) + self.col_embed(col_ids)).reshape(
            bsz, t_count * self.grid_w, self.strip_dim
        )
        t_idx = frame_grid.reshape(bsz, t_count * self.grid_w)
        s_idx = s_grid.reshape(bsz, t_count * self.grid_w)

        if self.blind_mode:
            # 盲对照：所有其他 token 均视作被屏蔽（每条带仅自注意，且出口乘 has_ext_frame=0.0）
            masked_src_tok = torch.ones((bsz, t_count * self.grid_w), dtype=torch.bool, device=device)
        elif masked_frame_bool is not None:
            masked_src_tok = (
                masked_frame_bool.unsqueeze(-1)
                .expand(bsz, t_count, self.grid_w)
                .reshape(bsz, t_count * self.grid_w)
            )
        else:
            masked_src_tok = None

        z = z0
        for l_idx, layer in enumerate(self.layers):
            la = None if self.causal_mode == 'full' else (1 if l_idx == 0 else 0)
            z = layer(z, t_idx=t_idx, s_idx=s_idx, masked_src_tok=masked_src_tok, causal_lookahead=la)

        p_cross = self.delta_ln(z - z0).reshape(bsz, t_count, self.grid_w, self.strip_dim)
        # 乘以 has_ext_frame（blind 或 isolate_f4 时为 0.0），确保静态计算图不跳过且跨帧增量严格为 0.0
        gate_ext = has_ext_frame.to(dtype=p_intra.dtype).view(bsz, t_count, 1, 1)
        delta_p = self.w_zero(p_cross) * gate_ext

        tele = {
            'v5_pcross_rms': float(delta_p.detach().float().square().mean().sqrt().item()),
            'v5_h_pool_cols_mean': float(col_mask.float().sum(dim=(2, 3)).mean().item()),
            'v5_has_ext_ratio': float(has_ext_frame.mean().item()),
        }
        return delta_p, tele


class SlotSceneHDict(nn.Module):
    """可选 Step 5 增量：竞争式轻量动态 H 字典（Slot Attention 槽位维竞争防坍缩，~0.064M）。

    严格契约：
    1. 逐帧独立构造因果可见且物理地面去重的 H Token 池，输出 [B, T, M, d] 逐帧专属字典（杜绝全序列共享泄漏）；
    2. 槽位聚合 Softmax 沿槽位维 M 归一化（Slot Attention 竞争机制），防止全部槽坍缩为均值池化；
    3. 零初始化输出投射 + has_h 门控，保证热启恒等 <1e-6、isolate_f4/blind 精确零增量且 DDP 静态图安全；
    4. 持续遥测字典有效秩（Effective Rank）与槽间最大余弦相似度。
    """

    def __init__(
        self,
        lat_ch: int = 160,
        dec_ch: int = 96,
        num_slots: int = 16,
        slot_dim: int = 64,
        num_iters: int = 2,
        h_quality_threshold: float = 0.75,
        causal_mode: str = 'full',
        blind_mode: bool = False,
    ):
        super().__init__()
        self.lat_ch = int(lat_ch)
        self.dec_ch = int(dec_ch)
        self.num_slots = int(num_slots)
        self.slot_dim = int(slot_dim)
        self.num_iters = int(num_iters)
        self.h_quality_threshold = float(h_quality_threshold)
        self.causal_mode = str(causal_mode).lower()
        self.blind_mode = bool(blind_mode)

        # 槽位种子与 Slot Attention（从 1/8x 去重 H Token 聚合 M=16 竞争原型）
        self.slot_seeds = nn.Parameter(torch.randn(1, 1, self.num_slots, self.slot_dim) * 0.05)
        self.tok_norm = nn.LayerNorm(self.lat_ch)
        self.tok_k = nn.Linear(self.lat_ch, self.slot_dim, bias=False)
        self.tok_v = nn.Linear(self.lat_ch, self.slot_dim, bias=False)
        self.slot_norm = nn.LayerNorm(self.slot_dim)
        self.slot_q = nn.Linear(self.slot_dim, self.slot_dim, bias=False)
        self.slot_mlp = nn.Sequential(
            nn.LayerNorm(self.slot_dim),
            nn.Linear(self.slot_dim, self.slot_dim, bias=True),
            nn.GELU(),
            nn.Linear(self.slot_dim, self.slot_dim, bias=True),
        )

        # 解码端 D3 (1/4x, C=96) 向逐帧专属字典 [B, T, M, d] 检索
        self.dec_norm = nn.LayerNorm(self.dec_ch)
        self.dec_q = nn.Linear(self.dec_ch, self.slot_dim, bias=False)
        self.dict_k = nn.Linear(self.slot_dim, self.slot_dim, bias=False)
        self.dict_v = nn.Linear(self.slot_dim, self.slot_dim, bias=False)
        self.ap_gate = nn.Linear(3, self.dec_ch, bias=True)
        self.out_proj = nn.Conv2d(self.slot_dim, self.dec_ch, kernel_size=1, bias=False)

        self._init_weights()
        self.reset_zero_init_branches()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def reset_zero_init_branches(self):
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.ap_gate.weight)
        nn.init.zeros_(self.ap_gate.bias)

    @staticmethod
    def _compute_dict_telemetry(slots: torch.Tensor) -> tuple[float, float]:
        """计算字典有效秩（基于奇异值熵 exp(H(p))）与非对角槽间最大余弦相似度。"""
        with torch.no_grad():
            s_f32 = slots.detach().float()  # [B, T, M, d]
            bt = s_f32.shape[0] * s_f32.shape[1]
            s_mat = s_f32.reshape(bt, s_f32.shape[2], s_f32.shape[3])
            # 有效秩
            sv = torch.linalg.svdvals(s_mat)  # [BT, min(M, d)]
            sv_sum = sv.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            p = (sv / sv_sum).clamp_min(1e-12)
            eff_rank = torch.exp(-(p * p.log()).sum(dim=-1)).mean().item()

            # 槽间最大绝对余弦相似度
            s_norm = F.normalize(s_mat, dim=-1, eps=1e-8)
            cos_mat = torch.matmul(s_norm, s_norm.transpose(-2, -1))
            eye = torch.eye(s_mat.shape[1], device=s_mat.device, dtype=torch.bool).unsqueeze(0)
            cos_off = cos_mat.masked_fill(eye, -1.0)
            max_cos = cos_off.max(dim=-1).values.max(dim=-1).values.mean().item()
        return float(eff_rank), float(max_cos)

    def build_per_frame_dict(
        self,
        f_lat: torch.Tensor,
        p_ap_lat: torch.Tensor,
        frame_ids: torch.Tensor,
        masked_source_frames: torch.Tensor | Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """构造逐帧独立字典 D_scene [B, T, M, d] 与帧级有效标志 has_h [B, T]。"""
        bsz, t_count, ch, h_l, w_l = f_lat.shape
        q_lat = p_ap_lat[:, :, 0, 0, :].float()
        masked_frame_bool = _masked_frame_flags(frame_ids, masked_source_frames)

        col_mask, _ = _build_dedup_h_col_mask_per_target(
            frame_ids=frame_ids,
            q_lat=q_lat,
            masked_frame_bool=masked_frame_bool,
            causal_mode=self.causal_mode,
            blind_mode=self.blind_mode,
            h_quality_threshold=self.h_quality_threshold,
        )  # [B, T_q, T_s, W_l]

        # 为控制显存与算力，将 H_l 按 4 行分块池化至最多 16 行（512->64->16），同时保留全部去重列 W_l
        pool_h = min(h_l, 16)
        f_pool = F.adaptive_avg_pool2d(f_lat.reshape(bsz * t_count, ch, h_l, w_l), (pool_h, w_l))
        # [B, T_s, W_l, pool_h, C] -> [B, T_s * W_l * pool_h, C]
        toks = f_pool.reshape(bsz, t_count, ch, pool_h, w_l).permute(0, 1, 4, 3, 2)
        n_tok = t_count * w_l * pool_h
        toks_flat = self.tok_norm(toks.reshape(bsz, n_tok, ch))
        k_all = self.tok_k(toks_flat).float()  # [B, N, d]
        v_all = self.tok_v(toks_flat).float()  # [B, N, d]

        # 扩展掩膜到 token 维：[B, T_q, T_s, W_l, pool_h] -> [B, T_q, N]
        tok_mask = (
            col_mask.unsqueeze(-1).expand(bsz, t_count, t_count, w_l, pool_h).reshape(bsz, t_count, n_tok)
        )
        has_h = tok_mask.any(dim=-1).to(torch.float32)  # [B, T_q]
        tok_mask_f = tok_mask.to(torch.float32)

        # Slot Attention 迭代：Softmax 沿槽位维 M 竞争归一化！
        slots = self.slot_seeds.expand(bsz, t_count, self.num_slots, self.slot_dim).float()
        scale = self.slot_dim ** -0.5
        for _ in range(self.num_iters):
            q_s = self.slot_q(self.slot_norm(slots.to(dtype=f_lat.dtype))).float()  # [B, T_q, M, d]
            # logits: [B, T_q, M, N]
            logits = torch.einsum('btmd,bnd->btmn', q_s, k_all) * scale
            # 槽位维竞争 Softmax（dim=2 为 M 维）
            attn_m = torch.softmax(logits, dim=2) * tok_mask_f.unsqueeze(2)
            # 按每个槽接收到的有效 token 权重和做归一化（加 eps 防 nh=0 除零，静态图安全）
            attn_norm = attn_m / (attn_m.sum(dim=-1, keepdim=True) + 1e-6)
            updates = torch.einsum('btmn,bnd->btmd', attn_norm, v_all)
            slots = slots + updates
            slots = slots + self.slot_mlp(slots.to(dtype=f_lat.dtype)).float()

        # nh=0 时置零字典内容
        slots = slots * has_h.view(bsz, t_count, 1, 1)
        eff_rank, max_cos = self._compute_dict_telemetry(slots)
        tele = {
            'v5_slot_eff_rank': eff_rank,
            'v5_slot_max_cos': max_cos,
        }
        return slots.to(dtype=f_lat.dtype), has_h, tele

    def query_and_inject(
        self,
        f_dec: torch.Tensor,
        slots: torch.Tensor,
        has_h: torch.Tensor,
        p_ap_dec: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        """解码特征 f_dec [B, T, C_dec, H_d, W_d] 检索逐帧字典 slots [B, T, M, d] 并门控注入。"""
        bsz, t_count, ch, h_d, w_d = f_dec.shape
        x_flat = f_dec.permute(0, 1, 3, 4, 2).reshape(bsz * t_count, h_d * w_d, ch)
        q = self.dec_q(self.dec_norm(x_flat)).float()  # [BT, HW, d]
        s_flat = slots.reshape(bsz * t_count, self.num_slots, self.slot_dim)
        k = self.dict_k(s_flat).float()  # [BT, M, d]
        v = self.dict_v(s_flat).float()  # [BT, M, d]

        scale = self.slot_dim ** -0.5
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1)  # [BT, HW, M]
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(bsz * t_count, self.slot_dim, h_d, w_d)
        delta = self.out_proj(ctx.to(dtype=f_dec.dtype)).reshape(bsz, t_count, ch, h_d, w_d)

        # 孔径列级门控（L 列优先注入）+ has_h 零泄漏门控
        p_col = p_ap_dec.squeeze(3).permute(0, 1, 3, 2).to(dtype=f_dec.dtype)  # [B, T, W_d, 3]
        q_col = p_ap_dec[:, :, 0:1, :, :].float()
        g_logits = self.ap_gate(p_col).float().permute(0, 1, 3, 2).unsqueeze(3)
        col_gate = torch.sigmoid(g_logits + 2.0 * (1.0 - q_col) - 0.5).to(dtype=delta.dtype)
        delta = delta * col_gate * has_h.to(dtype=delta.dtype).view(bsz, t_count, 1, 1, 1)

        tele = {
            'v5_slot_delta_rms': float(delta.detach().float().square().mean().sqrt().item()),
        }
        return f_dec + delta, tele
