"""APStat-Former (v5.1) Stage 2 九帧全幅端到端序列训练与验证模型包装。

特性：
- 支持从 Stage 1 V5_Single (params_ema) 严格热启动并自动重置新增跨帧模块的零初始化分支；
- 支持梯度累积 (grad_accum_steps)、全层级 checkpointing + DDP static_graph 安全；
- 支持差异化学习率（骨干 lr=6e-5，前 backbone_warmup_iters 线性热身；序列模块 lr=2.5e-4）；
- 支持按 current_iter 与 manual_seed 确定的 DDP 全 rank 同步随机帧丢弃正则
  （15% isolate_f4 + 10% 随机屏蔽 F0 或 F8 + 75% 完整 9 帧；isolate_f4 步自动跳过 DirOverlapLoss）；
- 支持真实像素级孔径加权 Charbonnier + λ·MSE + SWTLoss + DirectionalOverlapLoss，以及 V5_Blind 盲对照。
"""

from __future__ import annotations

import random
from collections import OrderedDict
from contextlib import nullcontext
from copy import deepcopy

import torch
from torch.nn.parallel import DistributedDataParallel

from basicsr.archs import build_network
from basicsr.losses import build_loss
from basicsr.losses.sar_loss import compute_synthetic_aperture_quality
from basicsr.utils import get_root_logger
from basicsr.utils.registry import MODEL_REGISTRY
from basicsr.utils.sar_geometry import resolve_geometry_from_opt
from .sequence_validation import SequenceDistributedValidationMixin
from .sr_model import SRModel


@MODEL_REGISTRY.register()
class APStatSequenceModel(SequenceDistributedValidationMixin, SRModel):
    """APStat-Former Stage 2 九帧端到端联合恢复训练模型。"""

    def __init__(self, opt):
        super().__init__(opt)
        if self.opt.get('dist') and isinstance(self.net_g, DistributedDataParallel):
            # 开启 static_graph 严格兼容 L1–L4 use_reentrant=False checkpointing 与全参数零值 dummy 路径
            self.net_g._set_static_graph()

        backbone_path = self.opt['path'].get('pretrain_backbone_g')
        full_path = self.opt['path'].get('pretrain_network_g')
        if backbone_path is not None and full_path is None:
            param_key = self.opt['path'].get('param_key_g', 'params_ema')
            ckpt = torch.load(backbone_path, map_location='cpu', weights_only=True)
            if isinstance(ckpt, dict):
                if param_key is not None and param_key in ckpt:
                    state = ckpt[param_key]
                elif 'params_ema' in ckpt:
                    state = ckpt['params_ema']
                elif 'params' in ckpt:
                    state = ckpt['params']
                else:
                    state = ckpt
            else:
                state = ckpt
            bare = self.get_bare_model(self.net_g)
            missing, _ = bare.load_single_stage_weights(state)
            if hasattr(self, 'net_g_ema'):
                self.model_ema(0)
            logger = get_root_logger()
            logger.info(
                f'Warm-started APStatFormer from {backbone_path} (key={param_key}, new_stage2_keys={len(missing)}).'
            )

    def init_training_settings(self):
        self.net_g.train()
        train_opt = self.opt['train']
        logger = get_root_logger()

        self.ema_decay = float(train_opt.get('ema_decay', 0))
        self.ema_warmup = bool(train_opt.get('ema_warmup', False))
        if self.ema_decay > 0:
            logger.info(f'Use Exponential Moving Average with decay: {self.ema_decay} (warmup={self.ema_warmup})')
            self.net_g_ema = build_network(self.opt['network_g']).to(self.device)
            load_path = self.opt['path'].get('pretrain_network_g', None)
            loaded_ema = False
            if load_path is not None:
                ckpt = torch.load(load_path, map_location='cpu', weights_only=True)
                if isinstance(ckpt, dict) and 'params_ema' in ckpt:
                    self.load_network(
                        self.net_g_ema, load_path, self.opt['path'].get('strict_load_g', True), 'params_ema'
                    )
                    loaded_ema = True
            if not loaded_ema:
                self.model_ema(0)
            self.net_g_ema.eval()

        amp_raw = train_opt.get('amp_dtype', None)
        if amp_raw is None or str(amp_raw).lower() in ('none', 'null', 'fp32', 'float32', ''):
            self.amp_dtype = None
        elif str(amp_raw).lower() in ('bf16', 'bfloat16'):
            self.amp_dtype = torch.bfloat16
        else:
            raise ValueError(f'Unsupported amp_dtype: {amp_raw}')

        val_opt = self.opt.get('val') or {}
        self.use_bf16_val = bool(val_opt.get('use_bf16_val', False))
        self.grad_accum_steps = max(1, int(train_opt.get('grad_accum_steps', 1)))
        self.grad_clip_norm = float(train_opt.get('grad_clip_norm', 0.0))
        self.freeze_backbone_iters = int(train_opt.get('freeze_backbone_iters', 0))
        self.backbone_warmup_iters = int(train_opt.get('backbone_warmup_iters', 0))
        self.mse_loss_weight = float(train_opt.get('mse_loss_weight', 0.0))
        self.l_region_weight = float(train_opt.get('l_region_weight', 1.0))
        self.f4_frame_weight = float(train_opt.get('f4_frame_weight', 1.0))
        self.geom = resolve_geometry_from_opt(self.opt)
        self.num_frames = self.geom.num_frames
        self.center_frame = self.geom.center_frame
        self.aperture_length = self.geom.aperture_length

        # 随机帧丢弃正则（默认 15% isolate_f4 + 10% 随机屏蔽 F0 或 F8 + 75% 完整 9 帧）
        self.rand_drop_isolate_prob = float(train_opt.get('rand_drop_isolate_prob', 0.15))
        self.rand_drop_edge_prob = float(train_opt.get('rand_drop_edge_prob', 0.10))
        self.rand_drop_seed = int(self.opt.get('manual_seed', 42))

        bare = self.get_bare_model(self.net_g)
        self._seq_prefixes = ('scene_stat.', 'slot_dict.')
        self._backbone_params = [
            p for k, p in bare.named_parameters() if not k.startswith(self._seq_prefixes)
        ]
        self._backbone_group_idx: int | None = None
        self._weight_cache: dict[tuple, torch.Tensor] = {}

        if train_opt.get('pixel_opt'):
            self.cri_pix = build_loss(train_opt['pixel_opt']).to(self.device)
        else:
            self.cri_pix = None

        if train_opt.get('perceptual_opt'):
            self.cri_perceptual = build_loss(train_opt['perceptual_opt']).to(self.device)
        else:
            self.cri_perceptual = None

        self.extra_losses = self._build_extra_losses(train_opt)
        if self.cri_pix is None and self.cri_perceptual is None and not self.extra_losses:
            raise ValueError('All of pixel, perceptual, and extra_losses are None.')

        self.setup_optimizers()
        self.setup_schedulers()
        self.optimizer_g.zero_grad()

        logger.info(
            f'APStatSequenceModel ready: amp={self.amp_dtype}, grad_accum={self.grad_accum_steps}, '
            f'backbone_warmup={self.backbone_warmup_iters}, freeze_bb={self.freeze_backbone_iters}, '
            f'drop=(iso={self.rand_drop_isolate_prob}, edge={self.rand_drop_edge_prob}), '
            f'mse_w={self.mse_loss_weight}, l_region_w={self.l_region_weight}, f4_w={self.f4_frame_weight}.'
        )

    def setup_optimizers(self):
        train_opt = self.opt['train']
        optim_cfg = deepcopy(train_opt['optim_g'])
        optim_type = optim_cfg.pop('type')
        base_lr = float(optim_cfg.pop('lr'))
        backbone_lr = train_opt.get('backbone_lr', None)
        logger = get_root_logger()

        if backbone_lr is None:
            optim_params = [v for _, v in self.net_g.named_parameters() if v.requires_grad]
            self.optimizer_g = self.get_optimizer(optim_type, optim_params, lr=base_lr, **optim_cfg)
            self._backbone_group_idx = None
        else:
            bb_params, seq_params = [], []
            for k, v in self.net_g.named_parameters():
                if not v.requires_grad:
                    continue
                k_clean = k[7:] if k.startswith('module.') else k
                if k_clean.startswith(self._seq_prefixes):
                    seq_params.append(v)
                else:
                    bb_params.append(v)
            param_groups = []
            if bb_params:
                self._backbone_group_idx = len(param_groups)
                param_groups.append({'params': bb_params, 'lr': float(backbone_lr)})
            if seq_params:
                param_groups.append({'params': seq_params, 'lr': base_lr})
            logger.info(
                f'Differential LR: backbone_lr={float(backbone_lr):.3e} ({len(bb_params)} tensors), '
                f'seq_lr={base_lr:.3e} ({len(seq_params)} tensors).'
            )
            self.optimizer_g = self.get_optimizer(optim_type, param_groups, lr=base_lr, **optim_cfg)
        self.optimizers.append(self.optimizer_g)

    def update_learning_rate(self, current_iter, warmup_iter=-1):
        """标准余弦退火 + 骨干前 backbone_warmup_iters 平滑线性热身（序列模块立即以较高 lr 起步）。"""
        super().update_learning_rate(current_iter, warmup_iter=warmup_iter)
        if (
            self._backbone_group_idx is not None
            and self.backbone_warmup_iters > 0
            and current_iter < self.backbone_warmup_iters
        ):
            init_bb_lr = self._get_init_lr()[0][self._backbone_group_idx]
            self.optimizer_g.param_groups[self._backbone_group_idx]['lr'] = (
                init_bb_lr * float(current_iter) / float(self.backbone_warmup_iters)
            )

    def _get_canonical_weights(self, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (width, self.num_frames, self.aperture_length, str(device), str(dtype))
        if key in self._weight_cache:
            return self._weight_cache[key]
        weights = torch.ones((self.num_frames, 1, 1, width), dtype=dtype, device=device)
        if self.l_region_weight != 1.0:
            fids = torch.arange(self.num_frames, device=device, dtype=torch.long).unsqueeze(0)
            q_ap = compute_synthetic_aperture_quality(
                fids,
                width=width,
                frame_width=self.geom.frame_width,
                stride=self.geom.frame_step,
                aperture_length=self.geom.aperture_length,
                valid_margin=self.geom.valid_margin,
                logic_length=self.geom.logic_length,
                h_intervals=self.geom.h_intervals,
            ).squeeze(0).to(dtype=dtype)
            weights = 1.0 + (self.l_region_weight - 1.0) * (1.0 - q_ap)
        if self.f4_frame_weight != 1.0:
            weights[self.center_frame] = weights[self.center_frame] * self.f4_frame_weight
        weights = weights / weights.mean()
        self._weight_cache[key] = weights
        return weights

    def _build_batch_weight_flat(
        self, bsz: int, t_count: int, height: int, width: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor | None:
        if self.l_region_weight == 1.0 and self.f4_frame_weight == 1.0:
            return None
        canonical = self._get_canonical_weights(width, device, dtype)
        if self.frame_ids is not None:
            w_seq = canonical[self.frame_ids]
        else:
            w_seq = canonical[:t_count].unsqueeze(0).expand(bsz, t_count, 1, 1, width)
        w_seq = w_seq / w_seq.mean()
        return w_seq.expand(bsz, t_count, 1, height, width).reshape(bsz * t_count, 1, height, width)

    def _sample_frame_drop(self, current_iter: int) -> tuple[list[int] | None, bool]:
        """按 current_iter 与 manual_seed 确定性采样帧丢弃模式（保证所有 DDP rank 完全同步）。"""
        if self.rand_drop_isolate_prob <= 0.0 and self.rand_drop_edge_prob <= 0.0:
            return None, False
        seed_val = (self.rand_drop_seed * 1000003 + int(current_iter) * 9176 + 13) & 0xFFFFFFFFFFFFFFFF
        rng = random.Random(seed_val)
        u = rng.random()
        if u < self.rand_drop_isolate_prob:
            return [t for t in range(self.num_frames) if t != self.center_frame], True
        if u < self.rand_drop_isolate_prob + self.rand_drop_edge_prob:
            return ([0] if rng.random() < 0.5 else [self.num_frames - 1]), False
        return None, False

    def feed_data(self, data):
        self.lq = data['lq_seq'].to(self.device)
        if 'gt_seq' in data:
            self.gt = data['gt_seq'].to(self.device)
        self.frame_ids = data['frame_ids'].to(self.device) if 'frame_ids' in data else None
        self.token_quality = data['token_quality'].to(self.device) if 'token_quality' in data else None

    def optimize_parameters(self, current_iter):
        is_accum_start = ((current_iter - 1) % self.grad_accum_steps) == 0
        is_accum_end = (current_iter % self.grad_accum_steps) == 0
        if is_accum_start:
            self.optimizer_g.zero_grad()

        masked_src, is_isolate_step = self._sample_frame_drop(current_iter)
        bare = self.get_bare_model(self.net_g)
        is_causal = getattr(bare, 'causal_mode', 'full') == 'causal_l1'

        use_amp = (self.amp_dtype is not None) and (self.lq.device.type == 'cuda')
        amp_ctx = torch.amp.autocast('cuda', dtype=self.amp_dtype) if use_amp else nullcontext()
        with amp_ctx:
            self.output = self.net_g(
                self.lq,
                frame_ids=self.frame_ids,
                token_quality=self.token_quality,
                masked_source_frames=masked_src,
            )
        self.output = self.output.float()

        bsz, t_count, ch, height, width = self.output.shape
        gt_seq_f32 = self.gt.float()
        pred_flat = self.output.reshape(bsz * t_count, ch, height, width)
        gt_flat = gt_seq_f32.reshape(bsz * t_count, ch, height, width)
        weight_flat = self._build_batch_weight_flat(bsz, t_count, height, width, pred_flat.device, pred_flat.dtype)

        l_total = 0.0
        loss_dict = OrderedDict()
        if self.cri_pix is not None:
            l_pix = self.cri_pix(pred_flat, gt_flat, weight=weight_flat)
            l_total = l_total + l_pix
            loss_dict['l_pix'] = l_pix

        if self.mse_loss_weight > 0.0:
            sq_err = (pred_flat - gt_flat).pow(2)
            if weight_flat is not None:
                l_mse_raw = (sq_err * weight_flat).sum() / weight_flat.sum().clamp_min(1e-12)
            else:
                l_mse_raw = sq_err.mean()
            l_mse = self.mse_loss_weight * l_mse_raw
            l_total = l_total + l_mse
            loss_dict['l_mse'] = l_mse

        for log_key, cri_extra, use_spatial_weight in getattr(self, 'extra_losses', ()):
            if getattr(cri_extra, 'is_sequence_loss', False):
                # isolate_f4 步或 Causal_L1 模式下自动跳过非因果 DirectionalOverlapLoss
                if (is_isolate_step or is_causal) and cri_extra.__class__.__name__ == 'DirectionalOverlapLoss':
                    loss_dict[log_key] = self.output.new_tensor(0.0)
                    continue
                l_ext = cri_extra(self.output, gt_seq_f32, frame_ids=self.frame_ids)
            else:
                w_arg = weight_flat if use_spatial_weight else None
                l_ext = cri_extra(pred_flat, gt_flat, weight=w_arg)
            l_total = l_total + l_ext
            loss_dict[log_key] = l_ext

        (l_total / float(self.grad_accum_steps)).backward()

        if is_accum_end:
            if current_iter <= self.freeze_backbone_iters:
                for p in self._backbone_params:
                    p.grad = None

            if self.grad_clip_norm > 0.0:
                active_params = [p for p in self.net_g.parameters() if p.grad is not None]
                if active_params:
                    torch.nn.utils.clip_grad_norm_(active_params, self.grad_clip_norm)

            self.optimizer_g.step()

            if self.ema_decay > 0:
                opt_step = float(current_iter // self.grad_accum_steps)
                eff_decay = (
                    min(self.ema_decay, (1.0 + opt_step) / (10.0 + opt_step))
                    if self.ema_warmup
                    else self.ema_decay
                )
                self.model_ema(decay=eff_decay)

        self.log_dict = self.reduce_loss_dict(loss_dict)

    def test(self):
        net = self.net_g_ema if hasattr(self, 'net_g_ema') else self.net_g
        if isinstance(net, DistributedDataParallel):
            net = self.get_bare_model(net)
        was_training = net.training
        net.eval()
        use_bf16_val = self.use_bf16_val and (self.lq.device.type == 'cuda')
        amp_ctx = torch.amp.autocast('cuda', dtype=torch.bfloat16) if use_bf16_val else nullcontext()
        try:
            with torch.no_grad(), amp_ctx:
                self.output = self._run_sequence_inference(
                    net, self.lq, frame_ids=self.frame_ids, token_quality=self.token_quality
                )
            self.output = self.output.float()
        finally:
            net.train(was_training)
