"""通用 SAR 序列基准模型封装（BasicVSR++ 等视频恢复基线专用）。

继承 UCANSequenceModel 的零解码 mmap 序列数据加载、BF16 混合精度 + FP32 损失、
梯度累积、EMA warmup 及 33 帧双轨分布式验证能力，并将骨干冻结/差分学习率机制
精准映射至 spynet.* 光流子网（避免与 BasicVSR++ 内部的 self.backbone 命名冲突）。
"""

from __future__ import annotations

from copy import deepcopy

from torch.nn.parallel import DistributedDataParallel

from basicsr.utils import get_root_logger
from basicsr.utils.registry import MODEL_REGISTRY
from .ucan_sequence_model import UCANSequenceModel


@MODEL_REGISTRY.register()
class SARVideoBaselineModel(UCANSequenceModel):
    """面向 BasicVSR++ 等序列对比基线的训练与验证模型。"""

    def __init__(self, opt):
        super().__init__(opt)
        # 若开启 gradient checkpointing 且同模块在一轮前向中循环调用 33 帧，需开启 DDP static_graph
        if self.opt.get('dist') and isinstance(self.net_g, DistributedDataParallel):
            bare = self.get_bare_model(self.net_g)
            if getattr(bare, 'use_checkpoint', False):
                self.net_g._set_static_graph()

    def init_training_settings(self):
        train_opt = self.opt['train']
        self.fix_flow_iters = int(train_opt.get('fix_flow_iters', train_opt.get('fix_flow', 0)) or 0)
        self.flow_warmup_iters = int(train_opt.get('flow_warmup_iters', 0) or 0)
        self.flow_lr_mul = float(train_opt.get('flow_lr_mul', 1.0))
        self._flow_group_idx: int | None = None

        super().init_training_settings()

        bare = self.get_bare_model(self.net_g)
        # 覆盖父类按 backbone.* 收集的列表，改用 spynet.* 进行光流冻结热身与线性爬坡
        self._backbone_params = [
            p
            for k, p in bare.named_parameters()
            if (k[7:] if k.startswith('module.') else k).startswith('spynet.') and p.requires_grad
        ]
        self.freeze_backbone_iters = self.fix_flow_iters
        self.backbone_warmup_iters = self.flow_warmup_iters
        self._backbone_group_idx = self._flow_group_idx

        if self.fix_flow_iters > 0 or self.flow_lr_mul != 1.0:
            logger = get_root_logger()
            logger.info(
                f'SARVideoBaselineModel flow control: fix_flow_iters={self.fix_flow_iters}, '
                f'flow_warmup_iters={self.flow_warmup_iters}, flow_lr_mul={self.flow_lr_mul}, '
                f'spynet_tensors={len(self._backbone_params)}.'
            )

    def setup_optimizers(self):
        train_opt = self.opt['train']
        optim_cfg = deepcopy(train_opt['optim_g'])
        optim_type = optim_cfg.pop('type')
        base_lr = float(optim_cfg.pop('lr'))
        flow_lr_mul = float(getattr(self, 'flow_lr_mul', train_opt.get('flow_lr_mul', 1.0)))
        logger = get_root_logger()

        flow_params, normal_params = [], []
        for k, v in self.net_g.named_parameters():
            if not v.requires_grad:
                continue
            k_clean = k[7:] if k.startswith('module.') else k
            if k_clean.startswith('spynet.'):
                flow_params.append(v)
            else:
                normal_params.append(v)

        if flow_params and flow_lr_mul != 1.0:
            self._flow_group_idx = 0
            param_groups = [
                {'params': flow_params, 'lr': base_lr * flow_lr_mul},
                {'params': normal_params, 'lr': base_lr},
            ]
            logger.info(
                f'SARVideoBaselineModel Differential LR: spynet_lr={base_lr * flow_lr_mul:.3e} '
                f'({len(flow_params)} tensors), main_lr={base_lr:.3e} ({len(normal_params)} tensors).'
            )
            self.optimizer_g = self.get_optimizer(optim_type, param_groups, lr=base_lr, **optim_cfg)
        else:
            self._flow_group_idx = 0 if flow_params else None
            optim_params = flow_params + normal_params
            self.optimizer_g = self.get_optimizer(optim_type, optim_params, lr=base_lr, **optim_cfg)
        self.optimizers.append(self.optimizer_g)
