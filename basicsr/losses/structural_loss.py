"""面向 1-bit SAR 与通用图像恢复的指标直通、相关性、去直流结构相似度及各向异性梯度损失。"""

import math
import torch
from torch import nn
from torch.nn import functional as F

from basicsr.utils.registry import LOSS_REGISTRY
from .loss_util import weight_reduce_loss

_REDUCTION_MODES = ('none', 'mean', 'sum')


def ensure_loss_fp_precision(tensor: torch.Tensor) -> torch.Tensor:
    """将半精度/BF16 张量安全提升至 FP32，保留 FP32/FP64 原有精度以兼容数值梯度检验。"""
    if tensor.dtype in (torch.float16, torch.bfloat16):
        return tensor.float()
    return tensor


def reduce_per_sample_loss(
    per_sample_loss: torch.Tensor,
    weight: torch.Tensor | None = None,
    reduction: str = 'mean',
) -> torch.Tensor:
    """对样本/帧级标量损失 [N] 执行帧均值加权归约，避免在全局变换前乘空间阶跃掩膜。"""
    if reduction not in _REDUCTION_MODES:
        raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: {_REDUCTION_MODES}')

    if weight is not None:
        if weight.shape[0] != per_sample_loss.shape[0]:
            raise ValueError(f'Weight batch size {weight.shape[0]} != loss batch size {per_sample_loss.shape[0]}.')
        w_frame = weight.reshape(weight.shape[0], -1).mean(dim=1).to(dtype=per_sample_loss.dtype)
        weighted = per_sample_loss * w_frame
        if reduction == 'none':
            return weighted
        if reduction == 'sum':
            return weighted.sum()
        return weighted.sum() / w_frame.sum().clamp_min(1e-12)

    if reduction == 'none':
        return per_sample_loss
    if reduction == 'sum':
        return per_sample_loss.sum()
    return per_sample_loss.mean()


def _build_gaussian_window_2d(
    window_size: int, sigma: float, channels: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=dtype, device=device) - (window_size - 1) / 2.0
    g1d = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d)
    return g2d.view(1, 1, window_size, window_size).repeat(channels, 1, 1, 1)


@LOSS_REGISTRY.register()
class PSNRLoss(nn.Module):
    """逐样本/逐帧对数均方误差损失（NAFNet, ECCV 2022, arXiv:2204.04676）。

    直接优化逐帧对数 dB 误差，梯度按 1/(MSE_n + eps) 自适应倾斜，与九帧平均 PSNR 评价口径一致。
    开启 zero_baseline 时减去常数偏移，保证 pred == target 时损失精确为 0 且非负，导数与原式完全恒等。
    """

    def __init__(self, loss_weight: float = 1.0, eps: float = 1e-8, zero_baseline: bool = True, reduction: str = 'mean'):
        super().__init__()
        if reduction not in _REDUCTION_MODES:
            raise ValueError(f'Unsupported reduction mode: {reduction}.')
        if eps <= 0:
            raise ValueError(f'eps must be positive, got {eps}.')
        self.loss_weight = float(loss_weight)
        self.eps = float(eps)
        self.zero_baseline = bool(zero_baseline)
        self.reduction = reduction
        self._scale = 10.0 / math.log(10.0)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None = None, **kwargs) -> torch.Tensor:
        if pred.shape != target.shape:
            raise ValueError(f'Shape mismatch: {pred.shape} vs {target.shape}.')
        pred = ensure_loss_fp_precision(pred)
        target = ensure_loss_fp_precision(target)

        mse_per_sample = (pred - target).square().reshape(pred.shape[0], -1).mean(dim=1)
        if self.zero_baseline:
            loss_per_sample = self._scale * torch.log1p(mse_per_sample / self.eps)
        else:
            loss_per_sample = self._scale * torch.log(mse_per_sample + self.eps)
        return self.loss_weight * reduce_per_sample_loss(loss_per_sample, weight=weight, reduction=self.reduction)


@LOSS_REGISTRY.register()
class PearsonLoss(nn.Module):
    """逐通道皮尔逊线性相关损失 1 - rho（Histoformer, ECCV 2024, arXiv:2407.10172）。

    对平移偏置与正比例缩放天然不变，可在不争夺全局亮度均值（避免直流漂移）的前提下强约束线性结构保真。
    分子分母同步加入同量级正则项 eps，由 Cauchy-Schwarz 不等式严格保证 loss >= 0 且在 pred == target 时精确为 0。
    """

    def __init__(self, loss_weight: float = 1.0, eps: float = 1e-8, reduction: str = 'mean'):
        super().__init__()
        if reduction not in _REDUCTION_MODES:
            raise ValueError(f'Unsupported reduction mode: {reduction}.')
        if eps <= 0:
            raise ValueError(f'eps must be positive, got {eps}.')
        self.loss_weight = float(loss_weight)
        self.eps = float(eps)
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None = None, **kwargs) -> torch.Tensor:
        if pred.shape != target.shape:
            raise ValueError(f'Shape mismatch: {pred.shape} vs {target.shape}.')
        pred = ensure_loss_fp_precision(pred)
        target = ensure_loss_fp_precision(target)

        bsz, ch = pred.shape[0], pred.shape[1]
        x = pred.reshape(bsz, ch, -1)
        y = target.reshape(bsz, ch, -1)
        dx = x - x.mean(dim=-1, keepdim=True)
        dy = y - y.mean(dim=-1, keepdim=True)

        cov = (dx * dy).sum(dim=-1) + self.eps
        denom = torch.sqrt(((dx * dx).sum(dim=-1) + self.eps) * ((dy * dy).sum(dim=-1) + self.eps))
        loss_per_sample = (1.0 - cov / denom).mean(dim=1)
        return self.loss_weight * reduce_per_sample_loss(loss_per_sample, weight=weight, reduction=self.reduction)


@LOSS_REGISTRY.register()
class SSIMLoss(nn.Module):
    """支持局部亮度解耦（cs_only）与像素级空间权重图的 SSIM 损失。

    当 cs_only=True 时仅优化对比度-结构乘积项 CS(x, y)，完全剥离局部均值项 l(x, y)，
    从而消除标准 SSIM 在非均匀加权复合损失中诱发的辐射均值直流漂移。
    """

    def __init__(
        self,
        loss_weight: float = 1.0,
        window_size: int = 11,
        sigma: float = 1.5,
        data_range: float = 1.0,
        cs_only: bool = False,
        reduction: str = 'mean',
    ):
        super().__init__()
        if reduction not in _REDUCTION_MODES:
            raise ValueError(f'Unsupported reduction mode: {reduction}.')
        if window_size < 3 or window_size % 2 == 0:
            raise ValueError(f'window_size must be an odd integer >= 3, got {window_size}.')
        self.loss_weight = float(loss_weight)
        self.window_size = int(window_size)
        self.sigma = float(sigma)
        self.data_range = float(data_range)
        self.cs_only = bool(cs_only)
        self.reduction = reduction
        self._window_cache: dict[tuple[int, int, str, str], torch.Tensor] = {}

    def _get_window(self, win_sz: int, channels: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (win_sz, channels, str(device), str(dtype))
        cached = self._window_cache.get(key)
        if cached is None:
            cached = _build_gaussian_window_2d(win_sz, self.sigma, channels, device, dtype)
            if len(self._window_cache) < 16:
                self._window_cache[key] = cached
        return cached

    def compute_maps(self, pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """返回与输入同空间尺寸 [N, C, H, W] 的 (ssim_map, cs_map)。"""
        ch, height, width = pred.shape[1], pred.shape[2], pred.shape[3]
        win_sz = min(self.window_size, height, width)
        if win_sz % 2 == 0:
            win_sz = max(1, win_sz - 1)
        pad = win_sz // 2
        window = self._get_window(win_sz, ch, pred.device, pred.dtype)

        if pad > 0:
            x_pad = F.pad(pred, (pad, pad, pad, pad), mode='reflect')
            y_pad = F.pad(target, (pad, pad, pad, pad), mode='reflect')
        else:
            x_pad, y_pad = pred, target

        c1 = (0.01 * self.data_range) ** 2
        c2 = (0.03 * self.data_range) ** 2

        mu_x = F.conv2d(x_pad, window, padding=0, groups=ch)
        mu_y = F.conv2d(y_pad, window, padding=0, groups=ch)
        mu_x_sq = mu_x.square()
        mu_y_sq = mu_y.square()
        mu_xy = mu_x * mu_y

        sigma_x_sq = (F.conv2d(x_pad * x_pad, window, padding=0, groups=ch) - mu_x_sq).clamp_min(0.0)
        sigma_y_sq = (F.conv2d(y_pad * y_pad, window, padding=0, groups=ch) - mu_y_sq).clamp_min(0.0)
        sigma_xy = F.conv2d(x_pad * y_pad, window, padding=0, groups=ch) - mu_xy

        cs_map = (2.0 * sigma_xy + c2) / (sigma_x_sq + sigma_y_sq + c2)
        lum_map = (2.0 * mu_xy + c1) / (mu_x_sq + mu_y_sq + c1)
        return lum_map * cs_map, cs_map

    def forward(self, pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None = None, **kwargs) -> torch.Tensor:
        if pred.shape != target.shape:
            raise ValueError(f'Shape mismatch: {pred.shape} vs {target.shape}.')
        pred = ensure_loss_fp_precision(pred)
        target = ensure_loss_fp_precision(target)

        ssim_map, cs_map = self.compute_maps(pred, target)
        err_map = 1.0 - (cs_map if self.cs_only else ssim_map)
        w = weight.to(dtype=err_map.dtype) if weight is not None else None
        return self.loss_weight * weight_reduce_loss(err_map, weight=w, reduction=self.reduction)


@LOSS_REGISTRY.register()
class MSSSIMLoss(nn.Module):
    """多尺度结构相似度损失（Zhao et al., IEEE TCI 2017, arXiv:1511.08861）。

    支持自适应小尺寸裁剪尺度截断、cs_only 去直流模式及光滑线性/乘积聚合：
    - aggregation='linear'（默认）：在 1-bit SAR 强斑点负相关区无幂次截断死区，收敛邻域一阶泰勒展开与标准乘积式等价；
    - aggregation='product'：经典幂次连乘形式（对负相关做安全正下界保护防止复数 NaN）。
    """

    def __init__(
        self,
        loss_weight: float = 1.0,
        window_size: int = 11,
        sigma: float = 1.5,
        scale_weights: tuple[float, ...] = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333),
        data_range: float = 1.0,
        cs_only: bool = False,
        aggregation: str = 'linear',
        reduction: str = 'mean',
    ):
        super().__init__()
        if reduction not in _REDUCTION_MODES:
            raise ValueError(f'Unsupported reduction mode: {reduction}.')
        if aggregation not in ('linear', 'product'):
            raise ValueError(f'Unsupported aggregation: {aggregation}.')
        self.loss_weight = float(loss_weight)
        self.scale_weights = tuple(float(w) for w in scale_weights)
        self.cs_only = bool(cs_only)
        self.aggregation = aggregation
        self.reduction = reduction
        self._ssim_helper = SSIMLoss(
            loss_weight=1.0,
            window_size=window_size,
            sigma=sigma,
            data_range=data_range,
            cs_only=cs_only,
            reduction='none',
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None = None, **kwargs) -> torch.Tensor:
        if pred.shape != target.shape:
            raise ValueError(f'Shape mismatch: {pred.shape} vs {target.shape}.')
        pred = ensure_loss_fp_precision(pred)
        target = ensure_loss_fp_precision(target)

        x, y = pred, target
        cs_per_scale = []
        ssim_last = None
        max_scales = len(self.scale_weights)
        used_weights = []

        for idx, sw in enumerate(self.scale_weights):
            ssim_map, cs_map = self._ssim_helper.compute_maps(x, y)
            cs_per_scale.append(cs_map.mean(dim=(1, 2, 3)))
            ssim_last = ssim_map.mean(dim=(1, 2, 3))
            used_weights.append(sw)
            if idx < max_scales - 1:
                if min(x.shape[-2], x.shape[-1]) < 8:
                    break
                x = F.avg_pool2d(x, kernel_size=2, stride=2)
                y = F.avg_pool2d(y, kernel_size=2, stride=2)

        w_tensor = pred.new_tensor(used_weights)
        w_tensor = w_tensor / w_tensor.sum()

        if self.aggregation == 'linear':
            loss_per_sample = torch.zeros(pred.shape[0], dtype=pred.dtype, device=pred.device)
            for idx in range(len(cs_per_scale)):
                term = cs_per_scale[idx] if (idx < len(cs_per_scale) - 1 or self.cs_only) else ssim_last
                loss_per_sample = loss_per_sample + w_tensor[idx] * (1.0 - term)
        else:
            prod = torch.ones(pred.shape[0], dtype=pred.dtype, device=pred.device)
            for idx in range(len(cs_per_scale)):
                term = cs_per_scale[idx] if (idx < len(cs_per_scale) - 1 or self.cs_only) else ssim_last
                prod = prod * term.clamp(min=1e-5, max=1.0).pow(w_tensor[idx])
            loss_per_sample = 1.0 - prod

        return self.loss_weight * reduce_per_sample_loss(loss_per_sample, weight=weight, reduction=self.reduction)


@LOSS_REGISTRY.register()
class GradientLoss(nn.Module):
    """支持距离向（垂直）与方位向（水平）各向异性权重的有监督梯度匹配损失。

    针对条带 SAR 距离向谐波与方位向多普勒旁瓣的不对称特性，允许独立调节 range_weight 与 azimuth_weight。
    """

    def __init__(
        self,
        loss_weight: float = 1.0,
        operator: str = 'sobel',
        criterion: str = 'charbonnier',
        eps: float = 1e-9,
        range_weight: float = 1.0,
        azimuth_weight: float = 1.0,
        reduction: str = 'mean',
    ):
        super().__init__()
        if reduction not in _REDUCTION_MODES:
            raise ValueError(f'Unsupported reduction mode: {reduction}.')
        if operator not in ('diff', 'sobel', 'scharr'):
            raise ValueError(f'Unsupported gradient operator: {operator}.')
        if criterion not in ('l1', 'charbonnier'):
            raise ValueError(f'Unsupported criterion: {criterion}.')
        self.loss_weight = float(loss_weight)
        self.operator = operator
        self.criterion = criterion
        self.eps = float(eps)
        self.range_weight = float(range_weight)
        self.azimuth_weight = float(azimuth_weight)
        self.reduction = reduction

        if operator in ('sobel', 'scharr'):
            k_orth = (3.0, 10.0, 3.0) if operator == 'scharr' else (1.0, 2.0, 1.0)
            norm = sum(k_orth) * 2.0
            kx = torch.tensor([[-k_orth[0], 0.0, k_orth[0]], [-k_orth[1], 0.0, k_orth[1]], [-k_orth[2], 0.0, k_orth[2]]], dtype=torch.float64) / norm
            ky = kx.t().contiguous()
            self.register_buffer('kernel_x', kx.view(1, 1, 3, 3))
            self.register_buffer('kernel_y', ky.view(1, 1, 3, 3))

    def _penalty(self, diff: torch.Tensor) -> torch.Tensor:
        if self.criterion == 'l1':
            return diff.abs()
        return torch.sqrt(diff.square() + self.eps) - math.sqrt(self.eps)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None = None, **kwargs) -> torch.Tensor:
        if pred.shape != target.shape:
            raise ValueError(f'Shape mismatch: {pred.shape} vs {target.shape}.')
        pred = ensure_loss_fp_precision(pred)
        target = ensure_loss_fp_precision(target)
        res = pred - target

        if self.operator == 'diff':
            dx = self._penalty(res[:, :, :, 1:] - res[:, :, :, :-1])
            dy = self._penalty(res[:, :, 1:, :] - res[:, :, :-1, :])
            wx = weight[:, :, :, 1:].to(dtype=dx.dtype) if weight is not None else None
            wy = weight[:, :, 1:, :].to(dtype=dy.dtype) if weight is not None else None
            if self.reduction == 'none':
                dx_pad = F.pad(dx, (0, 1, 0, 0))
                dy_pad = F.pad(dy, (0, 0, 0, 1))
                err = 0.5 * (self.azimuth_weight * dx_pad + self.range_weight * dy_pad)
                return self.loss_weight * (err * weight.to(err.dtype) if weight is not None else err)
            lx = weight_reduce_loss(dx, weight=wx, reduction=self.reduction)
            ly = weight_reduce_loss(dy, weight=wy, reduction=self.reduction)
            return self.loss_weight * 0.5 * (self.azimuth_weight * lx + self.range_weight * ly)

        ch = res.shape[1]
        res_pad = F.pad(res, (1, 1, 1, 1), mode='reflect')
        kx = self.kernel_x.to(dtype=res.dtype, device=res.device).repeat(ch, 1, 1, 1)
        ky = self.kernel_y.to(dtype=res.dtype, device=res.device).repeat(ch, 1, 1, 1)
        gx = F.conv2d(res_pad, kx, groups=ch)
        gy = F.conv2d(res_pad, ky, groups=ch)
        err_map = 0.5 * (self.azimuth_weight * self._penalty(gx) + self.range_weight * self._penalty(gy))
        w = weight.to(dtype=err_map.dtype) if weight is not None else None
        return self.loss_weight * weight_reduce_loss(err_map, weight=w, reduction=self.reduction)
