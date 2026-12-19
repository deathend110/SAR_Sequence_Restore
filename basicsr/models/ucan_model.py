"""UCAN 的单帧 SAR 适配：支持可选 BF16 AMP、梯度裁剪、EMA warmup 与整帧分布式验证。"""
from collections import OrderedDict
from contextlib import nullcontext

import torch
from torch.nn.parallel import DistributedDataParallel

from basicsr.utils import get_root_logger
from basicsr.utils.registry import MODEL_REGISTRY
from .distributed_validation import DistributedValidationMixin
from .sr_model import SRModel


@MODEL_REGISTRY.register()
class UCANModel(DistributedValidationMixin, SRModel):

    def init_training_settings(self):
        super().init_training_settings()
        train_opt = self.opt['train']
        logger = get_root_logger()
        amp_raw = train_opt.get('amp_dtype', None)
        if amp_raw is None or str(amp_raw).lower() in ('none', 'null', 'fp32', 'float32', ''):
            self.amp_dtype = None
        elif str(amp_raw).lower() in ('bf16', 'bfloat16'):
            self.amp_dtype = torch.bfloat16
        else:
            raise ValueError(f'Unsupported amp_dtype: {amp_raw}')
        self.ema_warmup = bool(train_opt.get('ema_warmup', False))
        self.grad_clip_norm = float(train_opt.get('grad_clip_norm', 0.0))
        if self.amp_dtype is not None:
            logger.info(f'UCANModel enabled autocast amp_dtype={self.amp_dtype} (loss in FP32).')

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()
        amp_dtype = getattr(self, 'amp_dtype', None)
        use_amp = (amp_dtype is not None) and (self.lq.device.type == 'cuda')
        amp_ctx = torch.amp.autocast('cuda', dtype=amp_dtype) if use_amp else nullcontext()
        with amp_ctx:
            self.output = self.net_g(self.lq)
        out_f32 = self.output.float() if use_amp else self.output
        gt_f32 = self.gt.float() if use_amp else self.gt

        l_total = 0
        loss_dict = OrderedDict()
        if self.cri_pix:
            l_pix = self.cri_pix(out_f32, gt_f32)
            l_total = l_total + l_pix
            loss_dict['l_pix'] = l_pix
        if self.cri_perceptual:
            l_percep, l_style = self.cri_perceptual(out_f32, gt_f32)
            if l_percep is not None:
                l_total = l_total + l_percep
                loss_dict['l_percep'] = l_percep
            if l_style is not None:
                l_total = l_total + l_style
                loss_dict['l_style'] = l_style
        for log_key, cri_extra, _ in getattr(self, 'extra_losses', ()):
            l_ext = cri_extra(out_f32, gt_f32)
            l_total = l_total + l_ext
            loss_dict[log_key] = l_ext

        if not torch.isfinite(l_total):
            raise FloatingPointError(f'Non-finite loss detected at iter {current_iter}: {loss_dict}')

        l_total.backward()
        if getattr(self, 'grad_clip_norm', 0.0) > 0.0:
            torch.nn.utils.clip_grad_norm_(self.net_g.parameters(), self.grad_clip_norm)
        self.optimizer_g.step()
        self.log_dict = self.reduce_loss_dict(loss_dict)

        if self.ema_decay > 0:
            eff_decay = (
                min(self.ema_decay, (1.0 + float(current_iter)) / (10.0 + float(current_iter)))
                if getattr(self, 'ema_warmup', False)
                else self.ema_decay
            )
            self.model_ema(decay=eff_decay)

    def test(self):
        net = self.net_g_ema if hasattr(self, 'net_g_ema') else self.net_g
        # 验证分片可能不等长或为空，前向绕过 DDP 的 buffer 同步。
        if isinstance(net, DistributedDataParallel):
            net = self.get_bare_model(net)
        was_training = net.training
        net.eval()
        try:
            with torch.no_grad():
                # UCAN 内部完成窗口 padding；保持与 SwinIR/HINT 相同的整帧评估协议。
                self.output = net(self.lq)
        finally:
            net.train(was_training)
