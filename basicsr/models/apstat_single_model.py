"""APStat-Former (v5.1) Stage 1 单帧全宽训练与逐帧验证模型包装。

特性：
- 将真实 frame_idx 传入 APStatFormer 生成 600px 合成孔径先验，消除 Stage 1 -> Stage 2 分布偏移；
- 支持 BF16 前向 + FP32 损失、梯度累积 (grad_accum_steps)、梯度裁剪、EMA (含 warmup) 与 DDP static_graph；
- 真实像素级孔径加权 Charbonnier + λ·MSE + extra_losses（如去直流 Haar SWTLoss）；
- 单帧验证同时统计总体与逐帧 F0–F8 PSNR/SSIM 并写入 val_history.json，兼容 prune_checkpoints.py。
"""

from __future__ import annotations

import json
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from os import path as osp
from pathlib import Path

import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from basicsr.archs import build_network
from basicsr.losses import build_loss
from basicsr.losses.sar_loss import compute_synthetic_aperture_quality
from basicsr.metrics import calculate_metric
from basicsr.utils import get_root_logger, imwrite, tensor2img
from basicsr.utils.registry import MODEL_REGISTRY
from basicsr.utils.sar_geometry import resolve_geometry_from_opt
from .sr_model import SRModel


@MODEL_REGISTRY.register()
class APStatSingleModel(SRModel):
    """APStat-Former Stage 1 单帧训练模型（支持全宽课程、像素级孔径加权、BF16 与 F0-F8 分帧验证）。"""

    def __init__(self, opt):
        super().__init__(opt)
        if self.opt.get('dist') and isinstance(self.net_g, DistributedDataParallel):
            bare = self.get_bare_model(self.net_g)
            if getattr(bare, 'ckpt_levels', None):
                self.net_g._set_static_graph()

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
        self.mse_loss_weight = float(train_opt.get('mse_loss_weight', 0.0))
        self.l_region_weight = float(train_opt.get('l_region_weight', 1.0))
        self.f4_frame_weight = float(train_opt.get('f4_frame_weight', 1.0))
        self.geom = resolve_geometry_from_opt(self.opt)
        self.num_frames = self.geom.num_frames
        self.center_frame = self.geom.center_frame
        self.aperture_length = self.geom.aperture_length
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
            f'APStatSingleModel ready: amp={self.amp_dtype}, grad_accum={self.grad_accum_steps}, '
            f'mse_w={self.mse_loss_weight}, l_region_w={self.l_region_weight}, f4_w={self.f4_frame_weight}.'
        )

    def setup_optimizers(self):
        train_opt = self.opt['train']
        optim_cfg = deepcopy(train_opt['optim_g'])
        optim_type = optim_cfg.pop('type')
        optim_params = [v for _, v in self.net_g.named_parameters() if v.requires_grad]
        self.optimizer_g = self.get_optimizer(optim_type, optim_params, **optim_cfg)
        self.optimizers.append(self.optimizer_g)

    def _get_canonical_weights(self, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """构造并缓存标准 T 帧的合成孔径逐列权重图 [T, 1, 1, W]，均值归一化为 1.0。"""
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

    def _build_pixel_weight(self, height: int, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
        if self.l_region_weight == 1.0 and self.f4_frame_weight == 1.0:
            return None
        canonical = self._get_canonical_weights(width, device, dtype)  # [9, 1, 1, W]
        if self.frame_idx is not None:
            w = canonical[self.frame_idx]  # [B, 1, 1, W]
        else:
            w = torch.ones((self.lq.shape[0], 1, 1, width), dtype=dtype, device=device)
        return w.expand(-1, 1, height, width)

    def feed_data(self, data):
        self.lq = data['lq'].to(self.device)
        if 'gt' in data:
            self.gt = data['gt'].to(self.device)
        if 'frame_idx' in data:
            f = data['frame_idx']
            self.frame_idx = f.to(self.device, dtype=torch.long) if torch.is_tensor(f) else torch.tensor(f, device=self.device, dtype=torch.long)
        else:
            self.frame_idx = None

    def optimize_parameters(self, current_iter):
        is_accum_start = ((current_iter - 1) % self.grad_accum_steps) == 0
        is_accum_end = (current_iter % self.grad_accum_steps) == 0
        if is_accum_start:
            self.optimizer_g.zero_grad()

        use_amp = (self.amp_dtype is not None) and (self.lq.device.type == 'cuda')
        amp_ctx = torch.amp.autocast('cuda', dtype=self.amp_dtype) if use_amp else nullcontext()
        with amp_ctx:
            self.output = self.net_g(self.lq, frame_ids=self.frame_idx)
        self.output = self.output.float()

        gt_f32 = self.gt.float()
        height, width = self.output.shape[-2], self.output.shape[-1]
        weight_map = self._build_pixel_weight(height, width, self.output.device, self.output.dtype)

        l_total = 0.0
        loss_dict = OrderedDict()
        if self.cri_pix is not None:
            l_pix = self.cri_pix(self.output, gt_f32, weight=weight_map)
            l_total = l_total + l_pix
            loss_dict['l_pix'] = l_pix

        if self.mse_loss_weight > 0.0:
            sq_err = (self.output - gt_f32).pow(2)
            if weight_map is not None:
                l_mse_raw = (sq_err * weight_map).sum() / weight_map.sum().clamp_min(1e-12)
            else:
                l_mse_raw = sq_err.mean()
            l_mse = self.mse_loss_weight * l_mse_raw
            l_total = l_total + l_mse
            loss_dict['l_mse'] = l_mse

        for log_key, cri_extra, use_spatial_weight in getattr(self, 'extra_losses', ()):
            if getattr(cri_extra, 'is_sequence_loss', False):
                raise ValueError(f'Sequence loss [{cri_extra.__class__.__name__}] requires APStatSequenceModel.')
            w_arg = weight_map if use_spatial_weight else None
            l_ext = cri_extra(self.output, gt_f32, weight=w_arg)
            l_total = l_total + l_ext
            loss_dict[log_key] = l_ext

        if not torch.isfinite(l_total):
            raise FloatingPointError(f'Non-finite loss detected at iter {current_iter}: {loss_dict}')

        (l_total / float(self.grad_accum_steps)).backward()

        if is_accum_end:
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
        use_bf16 = self.use_bf16_val and (self.lq.device.type == 'cuda')
        amp_ctx = torch.amp.autocast('cuda', dtype=torch.bfloat16) if use_bf16 else nullcontext()
        try:
            with torch.no_grad(), amp_ctx:
                self.output = net(self.lq, frame_ids=self.frame_idx)
            self.output = self.output.float()
        finally:
            net.train(was_training)

    def dist_validation(self, dataloader, current_iter, tb_logger, save_img):
        dataset = dataloader.dataset
        rank, world_size = dist.get_rank(), dist.get_world_size()
        self._run_single_validation(dataset, dataset.opt['name'], current_iter, tb_logger, save_img, rank, world_size, True)

    def nondist_validation(self, dataloader, current_iter, tb_logger, save_img):
        dataset = dataloader.dataset
        self._run_single_validation(dataset, dataset.opt['name'], current_iter, tb_logger, save_img, 0, 1, False)

    def _run_single_validation(self, dataset, dataset_name, current_iter, tb_logger, save_img, rank, world_size, is_dist):
        logger = get_root_logger()
        train_opt = self.opt.get('train') or {}
        val_opt = self.opt.get('val') or {}
        total_iter = train_opt.get('total_iter')
        val_iters = {int(v) for v in (val_opt.get('val_iters') or [])}
        val_freq = val_opt.get('val_freq')
        already_validated = (
            total_iter is not None
            and (
                (int(total_iter) in val_iters)
                if val_iters
                else (bool(val_freq) and int(total_iter) % int(val_freq) == 0)
            )
        )
        if self.opt.get('is_train') and not save_img and total_iter is not None and int(current_iter) > int(total_iter) and already_validated:
            if rank == 0:
                logger.info(f'Skip duplicate end-of-training validation at iter {current_iter}.')
            return

        metric_opts = val_opt.get('metrics')
        metric_names = list(metric_opts) if metric_opts is not None else []
        n_metrics = len(metric_names)

        val_bs = 1 if save_img else int(val_opt.get('val_batch_size', 32))
        num_workers = int(val_opt.get('val_num_workers', 4)) if (self.device.type == 'cuda' and len(dataset) >= 64) else 0
        local_loader = DataLoader(
            dataset,
            batch_size=val_bs,
            sampler=range(rank, len(dataset), world_size),
            num_workers=num_workers,
            pin_memory=(self.device.type == 'cuda' and num_workers > 0),
        )

        num_frames = int(getattr(dataset, 'num_frames', getattr(self, 'num_frames', 9)))
        frame_sums = torch.zeros((num_frames, n_metrics), dtype=torch.float64, device=self.device)
        frame_counts = torch.zeros((num_frames, 1), dtype=torch.float64, device=self.device)
        start = time.perf_counter()
        if rank == 0:
            logger.info(
                f'Start APStat single validation {dataset_name}: {len(dataset)} frames, '
                f'{world_size} ranks, bs={val_bs}, workers={num_workers}.'
            )
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()

        def _score_one(item_tuple):
            sr_t, gt_t, t_val = item_tuple
            sr_img = tensor2img([sr_t])
            metric_data = {'img': sr_img}
            if gt_t is not None:
                metric_data['img2'] = tensor2img([gt_t])
            vals = [float(calculate_metric(metric_data, metric_opts[name])) for name in metric_names]
            return sr_img, t_val, vals

        cpu_workers = int(val_opt.get('val_metric_workers', 8))
        pool = ThreadPoolExecutor(max_workers=cpu_workers) if (not save_img and val_bs > 1 and cpu_workers > 1) else None
        try:
            for val_data in local_loader:
                f_raw = val_data.get('frame_idx')
                self.feed_data(val_data)
                self.test()
                preds = self.output.detach().cpu()
                gts = self.gt.detach().cpu() if hasattr(self, 'gt') else None
                bsz = preds.shape[0]
                if hasattr(self, 'gt'):
                    del self.gt
                del self.lq, self.output

                t_list = [int(f_raw[i]) for i in range(bsz)] if f_raw is not None else [0] * bsz
                if save_img:
                    img_name = osp.splitext(osp.basename(val_data['lq_path'][0]))[0]
                    sr_img, t_idx, vals = _score_one((preds[0], gts[0] if gts is not None else None, t_list[0]))
                    if self.opt['is_train']:
                        save_img_path = osp.join(self.opt['path']['visualization'], img_name, f'{img_name}_{current_iter}.png')
                    else:
                        suffix = val_opt.get('suffix') or self.opt['name']
                        save_img_path = osp.join(self.opt['path']['visualization'], dataset_name, f'{img_name}_{suffix}.png')
                    imwrite(sr_img, save_img_path)
                    for m_idx in range(n_metrics):
                        frame_sums[t_idx, m_idx] += vals[m_idx]
                    frame_counts[t_idx, 0] += 1.0
                else:
                    tasks = [(preds[i], gts[i] if gts is not None else None, t_list[i]) for i in range(bsz)]
                    results = pool.map(_score_one, tasks) if pool is not None else map(_score_one, tasks)
                    for _, t_idx, vals in results:
                        for m_idx in range(n_metrics):
                            frame_sums[t_idx, m_idx] += vals[m_idx]
                        frame_counts[t_idx, 0] += 1.0
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

        packed = torch.cat([frame_sums, frame_counts], dim=1)
        if is_dist:
            dist.all_reduce(packed)

        total_counts = packed[:, -1]
        total_frames = int(total_counts.sum().item())
        if metric_opts is not None:
            per_frame_metrics = {}
            overall = {}
            for m_idx, name in enumerate(metric_names):
                vals = [
                    packed[t, m_idx].item() / total_counts[t].item() if total_counts[t].item() > 0 else 0.0
                    for t in range(num_frames)
                ]
                per_frame_metrics[name] = vals
                overall[name] = float(packed[:, m_idx].sum().item() / max(total_frames, 1))

            self.metric_results = overall
            self.per_frame_metric_results = per_frame_metrics

            if rank == 0:
                self._initialize_best_metric_results(dataset_name)
                for name, value in self.metric_results.items():
                    self._update_best_metric_result(dataset_name, name, value, current_iter)
                self._log_validation_metric_values(current_iter, dataset_name, tb_logger)

                primary_vals = per_frame_metrics[metric_names[0]]
                if num_frames <= 12:
                    show_indices = list(range(num_frames))
                else:
                    center = (num_frames - 1) // 2
                    show_indices = sorted({0, center // 2, center, center + (num_frames - 1 - center) // 2, num_frames - 1})
                f_str = ' | '.join(f'F{t}:{primary_vals[t]:.4f}' for t in show_indices)
                logger.info(f'Single per-frame {metric_names[0]} @ iter {current_iter}: {f_str}')

                exp_root = self.opt['path'].get('experiments_root')
                if exp_root is not None:
                    hist_path = Path(exp_root) / 'val_history.json'
                    history = json.loads(hist_path.read_text(encoding='utf-8')) if hist_path.is_file() else []
                    history.append({
                        'iter': int(current_iter),
                        'dataset': dataset_name,
                        'total_frames': total_frames,
                        'metrics': overall,
                        'per_frame': per_frame_metrics,
                    })
                    hist_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding='utf-8')

        if rank == 0:
            logger.info(
                f'End APStat single validation {dataset_name}: {total_frames} frames, '
                f'{time.perf_counter() - start:.2f} seconds.'
            )
