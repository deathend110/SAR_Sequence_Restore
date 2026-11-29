"""面向图像恢复与 1-bit SAR 谐波/旁瓣抑制的二维频谱损失模块（FFL、零频解耦幅相损失、EAGLE 梯度频谱方差损失）。"""

import math
import torch
from torch import nn
from torch.nn import functional as F

from basicsr.utils.registry import LOSS_REGISTRY
from .structural_loss import _REDUCTION_MODES, ensure_loss_fp_precision, reduce_per_sample_loss


@LOSS_REGISTRY.register()
class FocalFrequencyLoss(nn.Module):
    """自适应焦点频域损失（Jiang et al., ICCV 2021, arXiv:2012.12821），支持零频（DC）隔离与帧级加权。

    针对 1-bit SAR 2D-SFT 谐波混叠与高频谱缺失，通过动态权重矩阵聚焦难恢复频率分量；
    开启 exclude_dc=True 时剔除每个频谱块的 (0, 0) 直流分量，避免与空域像素损失争夺全局亮度均值。
    """

    def __init__(
        self,
        loss_weight: float = 1.0,
        alpha: float = 1.0,
        patch_factor: int = 1,
        ave_spectrum: bool = False,
        log_matrix: bool = False,
        batch_matrix: bool = False,
        exclude_dc: bool = False,
        reduction: str = 'mean',
    ):
        super().__init__()
        if reduction not in _REDUCTION_MODES:
            raise ValueError(f'Unsupported reduction mode: {reduction}.')
        if patch_factor < 1:
            raise ValueError(f'patch_factor must be >= 1, got {patch_factor}.')
        self.loss_weight = float(loss_weight)
        self.alpha = float(alpha)
        self.patch_factor = int(patch_factor)
        self.ave_spectrum = bool(ave_spectrum)
        self.log_matrix = bool(log_matrix)
        self.batch_matrix = bool(batch_matrix)
        self.exclude_dc = bool(exclude_dc)
        self.reduction = reduction

    def _tensor2freq(self, x: torch.Tensor) -> torch.Tensor:
        pf = self.patch_factor
        bsz, ch, height, width = x.shape
        if height % pf != 0 or width % pf != 0:
            raise ValueError(f'Spatial size ({height}, {width}) must be divisible by patch_factor={pf}.')
        if pf > 1:
            ph, pw = height // pf, width // pf
            x = x.reshape(bsz, ch, pf, ph, pf, pw).permute(0, 2, 4, 1, 3, 5).reshape(bsz, pf * pf * ch, ph, pw)
        freq = torch.fft.fft2(x, norm='ortho')
        return torch.stack([freq.real, freq.imag], dim=-1)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None = None, **kwargs) -> torch.Tensor:
        if pred.shape != target.shape:
            raise ValueError(f'Shape mismatch: {pred.shape} vs {target.shape}.')
        pred = ensure_loss_fp_precision(pred)
        target = ensure_loss_fp_precision(target)

        freq_pred = self._tensor2freq(pred)
        freq_target = self._tensor2freq(target)

        if self.ave_spectrum:
            freq_pred = freq_pred.mean(dim=0, keepdim=True)
            freq_target = freq_target.mean(dim=0, keepdim=True)

        diff_sq = (freq_pred - freq_target).square()
        freq_distance = diff_sq[..., 0] + diff_sq[..., 1]  # [N, C', H', W']

        if self.exclude_dc:
            dc_mask = torch.ones_like(freq_distance)
            dc_mask[:, :, 0, 0] = 0.0
            freq_distance = freq_distance * dc_mask

        with torch.no_grad():
            mat = torch.sqrt(freq_distance + 1e-12).pow(self.alpha)
            if self.log_matrix:
                mat = torch.log1p(mat)
            if self.exclude_dc:
                mat[:, :, 0, 0] = 0.0
            if self.batch_matrix:
                denom = mat.max().clamp_min(1e-12)
            else:
                denom = mat.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
            weight_matrix = (mat / denom).clamp(0.0, 1.0)

        loss_map = weight_matrix * freq_distance
        if self.ave_spectrum:
            scalar = loss_map.mean()
            return self.loss_weight * scalar

        loss_per_sample = loss_map.reshape(pred.shape[0], -1).mean(dim=1)
        return self.loss_weight * reduce_per_sample_loss(loss_per_sample, weight=weight, reduction=self.reduction)


@LOSS_REGISTRY.register()
class FFTAmplitudePhaseLoss(nn.Module):
    """零频解耦的二维傅里叶对数幅度谱与能量加权余弦相位损失（借鉴 Fourmer ICML'23 / FFTformer CVPR'23 / DarkIR CVPR'25）。

    设计机理：
    1. 将 (0, 0) 直流项独立为 dc_weight（默认 0.0，交由空域 MSE/Charbonnier 独占约束，彻底杜绝频域损失引发亮度均值漂移）；
    2. 对非零频（AC）分量计算对数幅度差 |log(1 + |Fp|) - log(1 + |Ft|)|，抑制 1-bit 奇次互调谐波尖峰；
    3. 对非零频分量计算能量加权余弦相位损失，避免纯背景随机相干斑噪声相位干扰梯度，精准对齐散射体边缘相位。
    """

    def __init__(
        self,
        loss_weight: float = 1.0,
        amp_weight: float = 1.0,
        phase_weight: float = 0.2,
        dc_weight: float = 0.0,
        log_amp: bool = True,
        energy_weight_phase: bool = True,
        eps: float = 1e-8,
        reduction: str = 'mean',
    ):
        super().__init__()
        if reduction not in _REDUCTION_MODES:
            raise ValueError(f'Unsupported reduction mode: {reduction}.')
        if eps <= 0:
            raise ValueError(f'eps must be positive, got {eps}.')
        self.loss_weight = float(loss_weight)
        self.amp_weight = float(amp_weight)
        self.phase_weight = float(phase_weight)
        self.dc_weight = float(dc_weight)
        self.log_amp = bool(log_amp)
        self.energy_weight_phase = bool(energy_weight_phase)
        self.eps = float(eps)
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None = None, **kwargs) -> torch.Tensor:
        if pred.shape != target.shape:
            raise ValueError(f'Shape mismatch: {pred.shape} vs {target.shape}.')
        pred = ensure_loss_fp_precision(pred)
        target = ensure_loss_fp_precision(target)

        spec_p = torch.fft.rfft2(pred, norm='ortho')
        spec_t = torch.fft.rfft2(target, norm='ortho')

        bsz = pred.shape[0]
        total_per_sample = torch.zeros(bsz, dtype=pred.dtype, device=pred.device)

        if self.dc_weight > 0.0:
            dc_diff = torch.sqrt(
                (spec_p[:, :, 0, 0].real - spec_t[:, :, 0, 0].real).square() + self.eps
            ) - math.sqrt(self.eps)
            total_per_sample = total_per_sample + self.dc_weight * dc_diff.mean(dim=1)

        # 构造剔除 (0, 0) 直流项的掩膜，避免复数 abs 在零点产生 NaN 次梯度
        ac_mask = torch.ones(spec_p.shape[-2:], dtype=pred.dtype, device=pred.device)
        ac_mask[0, 0] = 0.0
        ac_count = ac_mask.sum().clamp_min(1.0)
        ac_mask_4d = ac_mask.view(1, 1, spec_p.shape[-2], spec_p.shape[-1])

        mag_sq_p = spec_p.real.square() + spec_p.imag.square()
        mag_sq_t = spec_t.real.square() + spec_t.imag.square()
        amp_p = torch.sqrt(mag_sq_p + self.eps) - math.sqrt(self.eps)
        amp_t = torch.sqrt(mag_sq_t + self.eps) - math.sqrt(self.eps)

        if self.amp_weight > 0.0:
            if self.log_amp:
                amp_diff = (torch.log1p(amp_p) - torch.log1p(amp_t)).abs()
            else:
                amp_diff = (amp_p - amp_t).abs()
            amp_loss = (amp_diff * ac_mask_4d).sum(dim=(-2, -1)) / ac_count
            total_per_sample = total_per_sample + self.amp_weight * amp_loss.mean(dim=1)

        if self.phase_weight > 0.0:
            dot = spec_p.real * spec_t.real + spec_p.imag * spec_t.imag + self.eps
            denom = torch.sqrt((mag_sq_p + self.eps) * (mag_sq_t + self.eps))
            phase_err = (1.0 - dot / denom) * ac_mask_4d
            if self.energy_weight_phase:
                with torch.no_grad():
                    e_w = amp_t * ac_mask_4d
                    e_mean = (e_w.sum(dim=(-2, -1), keepdim=True) / ac_count).clamp_min(1e-8)
                    e_w = (e_w / e_mean).clamp(max=5.0)
                phase_loss = (phase_err * e_w).sum(dim=(-2, -1)) / ac_count
            else:
                phase_loss = phase_err.sum(dim=(-2, -1)) / ac_count
            total_per_sample = total_per_sample + self.phase_weight * phase_loss.mean(dim=1)

        return self.loss_weight * reduce_per_sample_loss(total_per_sample, weight=weight, reduction=self.reduction)


@LOSS_REGISTRY.register()
class EagleLoss(nn.Module):
    """边缘感知梯度局域方差频谱损失（EAGLE, Sun et al., 2024, arXiv:2403.10695）。

    先提取 Scharr 水平/垂直梯度场，再计算非重叠局部块内的梯度方差分布图，
    最后经二维高斯高通频谱滤波度量高频结构方差一致性，兼顾边缘锐度与抗散斑鲁棒性。
    """

    def __init__(
        self,
        loss_weight: float = 1.0,
        patch_size: int = 4,
        cutoff: float = 0.5,
        eps: float = 1e-8,
        reduction: str = 'mean',
    ):
        super().__init__()
        if reduction not in _REDUCTION_MODES:
            raise ValueError(f'Unsupported reduction mode: {reduction}.')
        if patch_size < 2:
            raise ValueError(f'patch_size must be >= 2, got {patch_size}.')
        if cutoff <= 0:
            raise ValueError(f'cutoff must be positive, got {cutoff}.')
        self.loss_weight = float(loss_weight)
        self.patch_size = int(patch_size)
        self.cutoff = float(cutoff)
        self.eps = float(eps)
        self.reduction = reduction

        kx = torch.tensor([[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]], dtype=torch.float64) / 32.0
        ky = kx.t().contiguous()
        self.register_buffer('kernel_x', kx.view(1, 1, 3, 3))
        self.register_buffer('kernel_y', ky.view(1, 1, 3, 3))
        self._hp_cache: dict[tuple[int, int, str, str], torch.Tensor] = {}

    def _get_highpass_mask(self, h_patch: int, w_rfft: int, width_patch: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (h_patch, width_patch, str(device), str(dtype))
        cached = self._hp_cache.get(key)
        if cached is None:
            fy = torch.fft.fftfreq(h_patch, d=1.0, device=device, dtype=dtype) * 2.0
            fx = torch.fft.rfftfreq(width_patch, d=1.0, device=device, dtype=dtype) * 2.0
            r_sq = fy[:, None].square() + fx[None, :].square()
            cached = (1.0 - torch.exp(-r_sq / (2.0 * self.cutoff * self.cutoff))).view(1, 1, h_patch, w_rfft)
            if len(self._hp_cache) < 16:
                self._hp_cache[key] = cached
        return cached

    def _compute_grad_variance_map(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, ch, height, width = img.shape
        ps = self.patch_size
        pad_h = (ps - height % ps) % ps
        pad_w = (ps - width % ps) % ps
        if pad_h > 0 or pad_w > 0:
            img = F.pad(img, (0, pad_w, 0, pad_h), mode='reflect')

        img_pad = F.pad(img, (1, 1, 1, 1), mode='reflect')
        kx = self.kernel_x.to(dtype=img.dtype, device=img.device).repeat(ch, 1, 1, 1)
        ky = self.kernel_y.to(dtype=img.dtype, device=img.device).repeat(ch, 1, 1, 1)
        gx = F.conv2d(img_pad, kx, groups=ch)
        gy = F.conv2d(img_pad, ky, groups=ch)

        hp, wp = gx.shape[-2] // ps, gx.shape[-1] // ps
        gx_patches = gx.reshape(bsz, ch, hp, ps, wp, ps).permute(0, 1, 2, 4, 3, 5).reshape(bsz, ch, hp, wp, ps * ps)
        gy_patches = gy.reshape(bsz, ch, hp, ps, wp, ps).permute(0, 1, 2, 4, 3, 5).reshape(bsz, ch, hp, wp, ps * ps)
        vx = gx_patches.var(dim=-1, unbiased=False)
        vy = gy_patches.var(dim=-1, unbiased=False)
        return vx, vy

    def _spectral_l1(self, vp: torch.Tensor, vt: torch.Tensor) -> torch.Tensor:
        hp, wp = vp.shape[-2], vp.shape[-1]
        sp = torch.fft.rfft2(vp, norm='ortho')
        st = torch.fft.rfft2(vt, norm='ortho')
        mask = self._get_highpass_mask(hp, sp.shape[-1], wp, vp.device, vp.dtype)
        diff = torch.sqrt((sp.real - st.real).square() + (sp.imag - st.imag).square() + self.eps) - math.sqrt(self.eps)
        return (diff * mask).reshape(vp.shape[0], -1).mean(dim=1)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None = None, **kwargs) -> torch.Tensor:
        if pred.shape != target.shape:
            raise ValueError(f'Shape mismatch: {pred.shape} vs {target.shape}.')
        pred = ensure_loss_fp_precision(pred)
        target = ensure_loss_fp_precision(target)

        vx_p, vy_p = self._compute_grad_variance_map(pred)
        vx_t, vy_t = self._compute_grad_variance_map(target)
        loss_per_sample = 0.5 * (self._spectral_l1(vx_p, vx_t) + self._spectral_l1(vy_p, vy_t))
        return self.loss_weight * reduce_per_sample_loss(loss_per_sample, weight=weight, reduction=self.reduction)
