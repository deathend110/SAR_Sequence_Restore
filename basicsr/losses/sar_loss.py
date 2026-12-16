"""面向单比特条带式 SAR 物理统计与九帧滑窗序列恢复的专用损失模块。

包含：
1. 合成孔径连续有效质量曲线计算工具 compute_synthetic_aperture_quality（600px 方位积分模型）；
2. SARHomomorphicLogLoss：同态对数 / μ律方差稳定化损失（针对乘性相干斑与 Rician 暗底偏置）；
3. LDLArtifactPeakLoss：局部方差伪影辨别（LDL, CVPR 2022）与强散射点峰值保护联合损失；
4. DirectionalOverlapLoss：基于孔径质量排序的单向 Stop-Gradient 跨视角重叠自蒸馏损失（序列级）；
5. VValleyEquilibriumLoss：锚点解耦（detach）的 V 谷超额误差均衡损失（序列级，对应 Define.md 目标）。
"""

import math
import torch
from torch import nn
from torch.nn import functional as F

from basicsr.data.sar_sequence_dataset import DEFAULT_H_INTERVALS
from basicsr.utils.registry import LOSS_REGISTRY
from basicsr.utils.sar_geometry import resolve_sar_geometry
from .loss_util import get_local_weights, get_refined_artifact_map, weight_reduce_loss
from .structural_loss import _REDUCTION_MODES, ensure_loss_fp_precision


def compute_synthetic_aperture_quality(
    frame_ids: torch.Tensor,
    width: int,
    frame_width: int = 512,
    stride: int = 128,
    aperture_length: float = 600.0,
    valid_margin: float = 344.0,
    logic_length: float = 1536.0,
    h_intervals: tuple[tuple[int, int], ...] = DEFAULT_H_INTERVALS,
) -> torch.Tensor:
    """精确计算条带 RD 成像方位向合成孔径积分后的逐列有效 H 脉冲占比 q_ap(g) ∈ [0, 1]。

    依据 SAR Dataset Transformer 源码（signal_width=1200, roi_size=600, valid_margin=344）：
    在逻辑坐标 g ∈ [0, 1536] 两侧各扩展 valid_margin 列的 H 区慢时间回波，
    方位向匹配滤波对每个像素积分 [g - L_a/2, g + L_a/2] 区间，返回形状 [B, T, 1, 1, W]。
    """
    device = frame_ids.device
    col_scale = float(frame_width) / float(width)
    x_centers = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) * col_scale
    g_centers = frame_ids.to(torch.float32).unsqueeze(-1) * float(stride) + x_centers.view(1, 1, width)

    half_ap = 0.5 * float(aperture_length)
    a0 = g_centers - half_ap
    a1 = g_centers + half_ap

    # 合并两侧 valid_margin 扩展后的完整物理 H 区慢时间区间
    extended_h: list[tuple[float, float]] = [(-float(valid_margin), 0.0)]
    for h0, h1 in h_intervals:
        extended_h.append((float(h0), float(h1)))
    extended_h.append((float(logic_length), float(logic_length) + float(valid_margin)))

    h_covered = torch.zeros_like(g_centers)
    for seg_l, seg_r in extended_h:
        overlap = (torch.clamp(a1, max=seg_r) - torch.clamp(a0, min=seg_l)).clamp_min(0.0)
        h_covered = h_covered + overlap

    q_ap = (h_covered / max(float(aperture_length), 1e-6)).clamp(0.0, 1.0)
    return q_ap.unsqueeze(2).unsqueeze(2)


@LOSS_REGISTRY.register()
class SARHomomorphicLogLoss(nn.Module):
    """SAR 同态对数 / μ律方差稳定化重建损失（IEEE TGRS 相干斑统计建模 & arXiv:2601.14334）。

    物理动机：
    SAR 幅度图的相干斑噪声在发育杂波区呈乘性（Var(X|A) ∝ A^2），在暗区呈 Rician 正偏置。
    对数或 μ 律压缩可将乘性涨落转化为近似同方差的加性残差，平衡弱杂波纹理与强散射体的梯度尺度。
    针对网络早期可能预测出的微小负值，'log' 模式采用 C^1 连续切线延拓避免产生 NaN 或负半轴梯度死区。
    """

    def __init__(
        self,
        loss_weight: float = 1.0,
        transform: str = 'log',
        eps_log: float = 1e-2,
        mu: float = 64.0,
        criterion: str = 'charbonnier',
        charb_eps: float = 1e-9,
        reduction: str = 'mean',
    ):
        super().__init__()
        if reduction not in _REDUCTION_MODES:
            raise ValueError(f'Unsupported reduction mode: {reduction}.')
        if transform not in ('log', 'mu_law'):
            raise ValueError(f'Unsupported transform: {transform}. Use "log" or "mu_law".')
        if criterion not in ('l1', 'charbonnier'):
            raise ValueError(f'Unsupported criterion: {criterion}.')
        if eps_log <= 0 or mu <= 0:
            raise ValueError('eps_log and mu must be positive.')
        self.loss_weight = float(loss_weight)
        self.transform = transform
        self.eps_log = float(eps_log)
        self.mu = float(mu)
        self.criterion = criterion
        self.charb_eps = float(charb_eps)
        self.reduction = reduction

    def _map_domain(self, x: torch.Tensor) -> torch.Tensor:
        if self.transform == 'mu_law':
            return torch.sign(x) * torch.log1p(self.mu * x.abs()) / math.log(1.0 + self.mu)
        # C^1 光滑延拓：x >= 0 时为 ln(x + eps_log)；x < 0 时沿 x=0 切线 ln(eps_log) + x / eps_log 线性延伸
        pos_branch = torch.log(x.clamp_min(0.0) + self.eps_log)
        neg_branch = math.log(self.eps_log) + x / self.eps_log
        return torch.where(x >= 0.0, pos_branch, neg_branch)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None = None, **kwargs) -> torch.Tensor:
        if pred.shape != target.shape:
            raise ValueError(f'Shape mismatch: {pred.shape} vs {target.shape}.')
        pred = ensure_loss_fp_precision(pred)
        target = ensure_loss_fp_precision(target)

        diff = self._map_domain(pred) - self._map_domain(target)
        if self.criterion == 'l1':
            err_map = diff.abs()
        else:
            err_map = torch.sqrt(diff.square() + self.charb_eps) - math.sqrt(self.charb_eps)
        w = weight.to(dtype=err_map.dtype) if weight is not None else None
        return self.loss_weight * weight_reduce_loss(err_map, weight=w, reduction=self.reduction)


@LOSS_REGISTRY.register()
class LDLArtifactPeakLoss(nn.Module):
    """局部方差伪影辨别（LDL, CVPR 2022, arXiv:2203.09195）与 SAR 强散射点峰值焦点加权损失。

    结合两项针对 1-bit SAR 恢复短板的局部自适应权重（均做 detach 不改变损失极小值点）：
    1. LDL 局部残差方差伪影图：精准识别高频过冲与假亮点伪影（false_bright），若传入 pred_ema 则启用双模型精细辨别；
    2. 强散射点幅度焦点权重 1 + peak_alpha * clamp(target, 0, 1)^peak_gamma：补偿 1-bit Bussgang 硬限幅造成的峰值压缩（peak_err）。
    """

    def __init__(
        self,
        loss_weight: float = 1.0,
        ksize: int = 7,
        artifact_alpha: float = 1.0,
        peak_alpha: float = 2.0,
        peak_gamma: float = 2.0,
        criterion: str = 'charbonnier',
        charb_eps: float = 1e-9,
        reduction: str = 'mean',
    ):
        super().__init__()
        if reduction not in _REDUCTION_MODES:
            raise ValueError(f'Unsupported reduction mode: {reduction}.')
        if ksize < 3 or ksize % 2 == 0:
            raise ValueError(f'ksize must be an odd integer >= 3, got {ksize}.')
        if criterion not in ('l1', 'charbonnier'):
            raise ValueError(f'Unsupported criterion: {criterion}.')
        self.loss_weight = float(loss_weight)
        self.ksize = int(ksize)
        self.artifact_alpha = float(artifact_alpha)
        self.peak_alpha = float(peak_alpha)
        self.peak_gamma = float(peak_gamma)
        self.criterion = criterion
        self.charb_eps = float(charb_eps)
        self.reduction = reduction

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        weight: torch.Tensor | None = None,
        pred_ema: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if pred.shape != target.shape:
            raise ValueError(f'Shape mismatch: {pred.shape} vs {target.shape}.')
        pred = ensure_loss_fp_precision(pred)
        target = ensure_loss_fp_precision(target)

        with torch.no_grad():
            mod_factor = torch.ones_like(target)
            if self.artifact_alpha > 0.0 and min(pred.shape[-2], pred.shape[-1]) > self.ksize:
                if pred_ema is not None and pred_ema.shape == pred.shape:
                    art_map = get_refined_artifact_map(target, pred, ensure_loss_fp_precision(pred_ema), self.ksize)
                else:
                    res_abs = (target - pred).abs().sum(dim=1, keepdim=True)
                    patch_w = (res_abs.var(dim=(-1, -2, -3), unbiased=False, keepdim=True) + 1e-12).pow(0.2)
                    local_w = get_local_weights(res_abs, self.ksize)
                    art_map = patch_w * local_w
                art_mean = art_map.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
                art_norm = (art_map / art_mean).clamp(0.0, 5.0)
                mod_factor = mod_factor + self.artifact_alpha * art_norm

            if self.peak_alpha > 0.0:
                peak_w = target.clamp(0.0, 1.0).pow(self.peak_gamma)
                mod_factor = mod_factor * (1.0 + self.peak_alpha * peak_w)

        diff = pred - target
        if self.criterion == 'l1':
            base_err = diff.abs()
        else:
            base_err = torch.sqrt(diff.square() + self.charb_eps) - math.sqrt(self.charb_eps)

        err_map = base_err * mod_factor
        w = weight.to(dtype=err_map.dtype) if weight is not None else None
        return self.loss_weight * weight_reduce_loss(err_map, weight=w, reduction=self.reduction)


@LOSS_REGISTRY.register()
class DirectionalOverlapLoss(nn.Module):
    """基于 600px 合成孔径有效质量排序的单向 Stop-Gradient 跨视角重叠自蒸馏损失（九帧序列专用）。

    物理机制：
    现有对称重叠一致性损失 ||Y_t - Y_{t+1}|| 会将低质量中心帧的误差反向传导拉低高质量外侧帧。
    本损失按物理帧序恢复相邻滑窗 3/4 宽度（384px）重叠区后，比较两视角在该重叠区的合成孔径质量均值：
    质量较高的一侧施加 detach() 作为教师，单向引导质量较低的一侧（F0->F1->F2->F3->F4<-F5<-F6<-F7<-F8）。
    """

    is_sequence_loss = True

    def __init__(
        self,
        loss_weight: float = 0.1,
        aperture_length: float | None = None,
        criterion: str = 'charbonnier',
        eps: float = 1e-9,
        reduction: str = 'mean',
        symmetric: bool = False,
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
        if reduction not in ('mean', 'sum'):
            raise ValueError(f'Unsupported reduction mode for sequence loss: {reduction}.')
        if criterion not in ('l1', 'charbonnier'):
            raise ValueError(f'Unsupported criterion: {criterion}.')
        self.loss_weight = float(loss_weight)
        self.geom = resolve_sar_geometry(
            num_frames=num_frames,
            frame_height=frame_height,
            frame_width=frame_width,
            frame_step=frame_step,
            grid_w=grid_w,
            aperture_length=aperture_length,
            valid_margin=valid_margin,
            logic_length=logic_length,
            h_intervals=h_intervals,
        )
        self.aperture_length = self.geom.aperture_length
        self.criterion = criterion
        self.eps = float(eps)
        self.reduction = reduction
        # 均匀采样率对照（如固定 Q）可开启对称双向重叠一致性，默认 False 保持原单向自蒸馏不变
        self.symmetric = bool(symmetric)

    def _penalty(self, diff: torch.Tensor) -> torch.Tensor:
        if self.criterion == 'l1':
            return diff.abs()
        return torch.sqrt(diff.square() + self.eps) - math.sqrt(self.eps)

    def forward(
        self,
        pred_seq: torch.Tensor,
        gt_seq: torch.Tensor | None = None,
        frame_ids: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if pred_seq.ndim != 5:
            raise ValueError(f'DirectionalOverlapLoss expects 5D [B, T, C, H, W], got {pred_seq.shape}.')
        pred_seq = ensure_loss_fp_precision(pred_seq)
        bsz, t_count, _, _, width = pred_seq.shape
        if t_count < 2 or width < 4:
            return pred_seq.sum() * 0.0

        device = pred_seq.device
        if frame_ids is None:
            fids = torch.arange(t_count, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, t_count)
        else:
            fids = frame_ids.to(device=device, dtype=torch.long)

        # 按物理 frame_ids 升序重排以保证严格置换不变性
        order = torch.argsort(fids, dim=1)
        fids_ord = torch.gather(fids, dim=1, index=order)
        gather_idx = order.view(bsz, t_count, 1, 1, 1).expand_as(pred_seq)
        pred_ord = torch.gather(pred_seq, dim=1, index=gather_idx)

        step_w = self.geom.step_at_width(width)
        # 仅在确实物理相邻（fid_{i+1} - fid_i == 1）的帧对上计算滑窗重叠区
        adj_valid = (fids_ord[:, 1:] - fids_ord[:, :-1]) == 1  # [B, T-1]
        if not adj_valid.any():
            return pred_seq.sum() * 0.0

        # 比较左帧与右帧的整帧合成孔径有效质量（帧内视野含更多 H 区的一侧作为教师）
        q_frame = compute_synthetic_aperture_quality(
            fids_ord,
            width=width,
            frame_width=self.geom.frame_width,
            stride=self.geom.frame_step,
            aperture_length=self.geom.aperture_length,
            valid_margin=self.geom.valid_margin,
            logic_length=self.geom.logic_length,
            h_intervals=self.geom.h_intervals,
        ).mean(dim=(2, 3, 4))  # [B, T]
        q_left = q_frame[:, :-1]
        q_right = q_frame[:, 1:]

        left_overlap = pred_ord[:, :-1, :, :, step_w:]
        right_overlap = pred_ord[:, 1:, :, :, :width - step_w]

        if self.symmetric:
            # 均匀质量域下采用对称双向重叠一致性（与等质量分支保持一致的 0.5 系数）
            err = 0.5 * self._penalty(right_overlap - left_overlap)
        else:
            # 左帧质量更高时左帧 detach 教右帧；右帧质量更高时右帧 detach 教左帧；相等时双向半权
            left_is_teacher = (q_left > q_right + 1e-6).view(bsz, t_count - 1, 1, 1, 1)
            right_is_teacher = (q_right > q_left + 1e-6).view(bsz, t_count - 1, 1, 1, 1)

            diff_l2r = right_overlap - left_overlap.detach()
            diff_r2l = left_overlap - right_overlap.detach()
            diff_sym = right_overlap - left_overlap

            err = torch.where(
                left_is_teacher,
                self._penalty(diff_l2r),
                torch.where(right_is_teacher, self._penalty(diff_r2l), 0.5 * self._penalty(diff_sym)),
            )
        valid_mask = adj_valid.view(bsz, t_count - 1, 1, 1, 1).to(dtype=err.dtype)
        err_masked = err * valid_mask

        if self.reduction == 'sum':
            return self.loss_weight * err_masked.sum()
        denom = (valid_mask.sum() * (err.shape[2] * err.shape[3] * err.shape[4])).clamp_min(1.0)
        return self.loss_weight * (err_masked.sum() / denom)


@LOSS_REGISTRY.register()
class VValleyEquilibriumLoss(nn.Module):
    """面向 Q(F0) ≈ ... ≈ Q(F8) 的锚点解耦（Stop-Gradient）V 谷超额误差均衡损失（九帧序列专用）。

    设计原理：
    计算每条序列各帧的重建误差 e_{b,t}，取高质量锚点帧（默认 fid ∈ {0, 8}）的平均误差并施加 detach()
    得到不随反向传播劣化的锚点基准 e_{b,ref} = sg(mean_{a∈anchors} e_{b,a}) + margin，
    仅对高于锚点基准的超额误差 ReLU(e_{b,t} - e_{b,ref})^power 施加惩罚：
    - 严禁网络通过拉低 F0/F8 来“假性收窄”V 谷；
    - 当中心帧 F4 落后越多时分配越强的追赶梯度，追平锚点后自动归零。
    """

    is_sequence_loss = True

    def __init__(
        self,
        loss_weight: float = 0.5,
        metric: str = 'charbonnier',
        power: float = 1.0,
        margin: float = 0.0,
        anchor_frames: tuple[int, ...] = (0, 8),
        eps: float = 1e-8,
        reduction: str = 'mean',
    ):
        super().__init__()
        if reduction not in ('mean', 'sum'):
            raise ValueError(f'Unsupported reduction mode for sequence loss: {reduction}.')
        if metric not in ('charbonnier', 'mse', 'psnr_db'):
            raise ValueError(f'Unsupported frame error metric: {metric}.')
        if power <= 0:
            raise ValueError(f'power must be positive, got {power}.')
        self.loss_weight = float(loss_weight)
        self.metric = metric
        self.power = float(power)
        self.margin = float(margin)
        self.anchor_frames = tuple(int(a) for a in anchor_frames)
        self.eps = float(eps)
        self.reduction = reduction
        self._db_scale = 10.0 / math.log(10.0)

    def _per_frame_error(self, pred_seq: torch.Tensor, gt_seq: torch.Tensor) -> torch.Tensor:
        diff = pred_seq - gt_seq
        if self.metric == 'mse':
            return diff.square().mean(dim=(2, 3, 4))
        if self.metric == 'psnr_db':
            mse = diff.square().mean(dim=(2, 3, 4))
            return self._db_scale * torch.log1p(mse / self.eps)
        return (torch.sqrt(diff.square() + self.eps) - math.sqrt(self.eps)).mean(dim=(2, 3, 4))

    def forward(
        self,
        pred_seq: torch.Tensor,
        gt_seq: torch.Tensor,
        frame_ids: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if pred_seq.shape != gt_seq.shape or pred_seq.ndim != 5:
            raise ValueError(f'Expected matching 5D [B, T, C, H, W] tensors, got {pred_seq.shape} vs {gt_seq.shape}.')
        pred_seq = ensure_loss_fp_precision(pred_seq)
        gt_seq = ensure_loss_fp_precision(gt_seq)

        bsz, t_count = pred_seq.shape[0], pred_seq.shape[1]
        if t_count < 2:
            return pred_seq.sum() * 0.0

        device = pred_seq.device
        if frame_ids is None:
            fids = torch.arange(t_count, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, t_count)
        else:
            fids = frame_ids.to(device=device, dtype=torch.long)

        frame_err = self._per_frame_error(pred_seq, gt_seq)  # [B, T]

        with torch.no_grad():
            anchor_t = torch.tensor(self.anchor_frames, device=device, dtype=torch.long).view(1, 1, -1)
            is_anchor = (fids.unsqueeze(-1) == anchor_t).any(dim=-1)  # [B, T]
            has_anchor = is_anchor.any(dim=1, keepdim=True)
            anchor_f = is_anchor.to(dtype=frame_err.dtype)
            anchor_mean = (frame_err * anchor_f).sum(dim=1, keepdim=True) / anchor_f.sum(dim=1, keepdim=True).clamp_min(1.0)
            min_err = frame_err.min(dim=1, keepdim=True).values
            ref_err = torch.where(has_anchor, anchor_mean, min_err) + self.margin
            non_anchor_mask = torch.where(has_anchor, (~is_anchor).to(dtype=frame_err.dtype), torch.ones_like(frame_err))

        excess = F.relu(frame_err - ref_err) * non_anchor_mask
        if self.power != 1.0:
            # 仅对严格大于 0 的超额项做幂运算，避免 excess=0 且 power<1 时产生无穷大次梯度
            pos_mask = excess > 0.0
            excess_pow = torch.zeros_like(excess)
            excess_pow[pos_mask] = excess[pos_mask].pow(self.power)
            excess = excess_pow

        if self.reduction == 'sum':
            return self.loss_weight * excess.sum()
        return self.loss_weight * excess.mean()
