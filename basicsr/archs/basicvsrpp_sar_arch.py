"""面向单通道同分辨率 SAR 序列恢复的 BasicVSR++ 适配架构（保持原 basicvsrpp_arch.py 不动）。

核心适配点：
1. 输入/输出支持单通道（in_chans=1, out_chans=1），送入预训练 3 通道 SpyNet 前自动扩展为 3 通道；
2. 针对 128x128 SAR 帧采用 2x 内部特征尺度（128->64->128）：既满足 SpyNet 最小 64x64 尺寸约束，
   又避免原版 4x 下采样到 32x32 导致的断言报错与高频散射点细节损失；
3. 光流估计与 flow_warp 强制在 FP32 下执行，deform_conv2d 对齐输入/偏移/权重/掩膜 dtype 以安全支持 BF16；
4. 兼容序列模型接口 forward(lqs, frame_ids=None, token_quality=None) 并支持可选 gradient checkpointing。
"""

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
import torchvision

from basicsr.archs.arch_util import flow_warp
from basicsr.archs.basicvsr_arch import ConvResidualBlocks
from basicsr.archs.basicvsrpp_arch import SecondOrderDeformableAlignment
from basicsr.archs.spynet_arch import SpyNet
from basicsr.utils.registry import ARCH_REGISTRY


class SARSecondOrderDeformableAlignment(SecondOrderDeformableAlignment):
    """支持 BF16 autocast 的二阶可变形对齐模块（统一 deform_conv2d 全部张量 dtype）。"""

    def forward(self, x: torch.Tensor, extra_feat: torch.Tensor, flow_1: torch.Tensor, flow_2: torch.Tensor) -> torch.Tensor:
        target_dtype = extra_feat.dtype
        extra_feat = torch.cat([extra_feat, flow_1.to(target_dtype), flow_2.to(target_dtype)], dim=1)
        out = self.conv_offset(extra_feat)
        o1, o2, mask = torch.chunk(out, 3, dim=1)

        offset = self.max_residue_magnitude * torch.tanh(torch.cat((o1, o2), dim=1))
        offset_1, offset_2 = torch.chunk(offset, 2, dim=1)
        f1 = flow_1.to(offset.dtype).flip(1).repeat(1, offset_1.size(1) // 2, 1, 1)
        f2 = flow_2.to(offset.dtype).flip(1).repeat(1, offset_2.size(1) // 2, 1, 1)
        offset = torch.cat([offset_1 + f1, offset_2 + f2], dim=1)
        mask = torch.sigmoid(mask)

        # torchvision.ops.deform_conv2d 不受 autocast 自动转型控制，需显式对齐参数与输入 dtype
        conv_dtype = x.dtype
        bias = self.bias.to(conv_dtype) if self.bias is not None else None
        return torchvision.ops.deform_conv2d(
            x,
            offset.to(conv_dtype),
            self.weight.to(conv_dtype),
            bias,
            self.stride,
            self.padding,
            self.dilation,
            mask.to(conv_dtype),
        )


@ARCH_REGISTRY.register()
class BasicVSRPPForSAR(nn.Module):
    """单通道 2x 内部尺度 (128->64->128) BasicVSR++ 序列恢复基准网络。"""

    def __init__(
        self,
        in_chans: int = 1,
        out_chans: int = 1,
        mid_channels: int = 64,
        num_blocks: int = 7,
        max_residue_magnitude: int = 10,
        deformable_groups: int = 16,
        spynet_path: str | None = None,
        cpu_cache_length: int = 100,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.in_chans = int(in_chans)
        self.out_chans = int(out_chans)
        self.mid_channels = int(mid_channels)
        self.cpu_cache_length = int(cpu_cache_length)
        self.use_checkpoint = bool(use_checkpoint)

        # 预训练光流网络（与官方 BasicVSR++ 保持一致）
        self.spynet = SpyNet(spynet_path)

        # 1 层 stride-2 卷积执行 2x 空间下采样（128x128 -> 64x64），保留足够局部散射结构
        self.feat_extract = nn.Sequential(
            nn.Conv2d(self.in_chans, self.mid_channels, 3, 2, 1),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            ConvResidualBlocks(self.mid_channels, self.mid_channels, 5),
        )

        # 4 路二阶双向循环传播分支
        self.deform_align = nn.ModuleDict()
        self.backbone = nn.ModuleDict()
        modules = ['backward_1', 'forward_1', 'backward_2', 'forward_2']
        for i, module in enumerate(modules):
            if torch.cuda.is_available():
                self.deform_align[module] = SARSecondOrderDeformableAlignment(
                    2 * self.mid_channels,
                    self.mid_channels,
                    3,
                    padding=1,
                    deformable_groups=deformable_groups,
                    max_residue_magnitude=max_residue_magnitude,
                )
            self.backbone[module] = ConvResidualBlocks((2 + i) * self.mid_channels, self.mid_channels, num_blocks)

        # 2x 上采样重建回原分辨率（64x64 -> 128x128）
        self.reconstruction = ConvResidualBlocks(5 * self.mid_channels, self.mid_channels, 5)
        self.upconv1 = nn.Conv2d(self.mid_channels, self.mid_channels * 4, 3, 1, 1, bias=True)
        self.pixel_shuffle = nn.PixelShuffle(2)
        self.conv_hr = nn.Conv2d(self.mid_channels, self.mid_channels, 3, 1, 1)
        self.conv_last = nn.Conv2d(self.mid_channels, self.out_chans, 3, 1, 1)

        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.is_mirror_extended = False

        if len(self.deform_align) > 0:
            self.is_with_alignment = True
        else:
            self.is_with_alignment = False
            warnings.warn(
                'Deformable alignment module is not added because CUDA is unavailable. Alignment is skipped.'
            )

    def check_if_mirror_extended(self, lqs: torch.Tensor) -> None:
        self.is_mirror_extended = False
        if lqs.size(1) % 2 == 0:
            lqs_1, lqs_2 = torch.chunk(lqs, 2, dim=1)
            if torch.norm(lqs_1 - lqs_2.flip(1)) == 0:
                self.is_mirror_extended = True

    def compute_flow(self, lqs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """在 FP32 下运行 SpyNet 计算双向光流；单通道输入复制为 3 通道以适配预训练权重。"""
        n, t, c, h, w = lqs.size()
        if c == 1:
            lqs = lqs.expand(n, t, 3, h, w)
        elif c != 3:
            raise ValueError(f'SpyNet expects 1 or 3 channels, got {c}')

        lqs_1 = lqs[:, :-1, :, :, :].reshape(-1, 3, h, w).float()
        lqs_2 = lqs[:, 1:, :, :, :].reshape(-1, 3, h, w).float()

        with torch.amp.autocast('cuda', enabled=False):
            flows_backward = self.spynet(lqs_1, lqs_2).view(n, t - 1, 2, h, w)
            if self.is_mirror_extended:
                flows_forward = flows_backward.flip(1)
            else:
                flows_forward = self.spynet(lqs_2, lqs_1).view(n, t - 1, 2, h, w)

        if self.cpu_cache:
            flows_backward = flows_backward.cpu()
            flows_forward = flows_forward.cpu()

        return flows_forward, flows_backward

    def _run_ckpt(self, fn, *args):
        if self.use_checkpoint and self.training and any(torch.is_tensor(a) and a.requires_grad for a in args):
            return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def propagate(self, feats: dict[str, list[torch.Tensor]], flows: torch.Tensor, module_name: str) -> dict[str, list[torch.Tensor]]:
        n, t, _, h, w = flows.size()
        frame_idx = range(0, t + 1)
        flow_idx = range(-1, t)
        mapping_idx = list(range(0, len(feats['spatial'])))
        mapping_idx += mapping_idx[::-1]

        if 'backward' in module_name:
            frame_idx = frame_idx[::-1]
            flow_idx = frame_idx

        # 保持与空间特征相同的 dtype（BF16 autocast 下为 bfloat16），避免与 float32 零张量拼接升精度
        ref_feat = feats['spatial'][0]
        feat_prop = torch.zeros((n, self.mid_channels, h, w), dtype=ref_feat.dtype, device=flows.device)
        for i, idx in enumerate(frame_idx):
            feat_current = feats['spatial'][mapping_idx[idx]]
            if self.cpu_cache:
                feat_current = feat_current.cuda()
                feat_prop = feat_prop.cuda()

            if i > 0 and self.is_with_alignment:
                flow_n1 = flows[:, flow_idx[i], :, :, :]
                if self.cpu_cache:
                    flow_n1 = flow_n1.cuda()

                with torch.amp.autocast('cuda', enabled=False):
                    f1_f32 = flow_n1.float()
                    cond_n1 = flow_warp(feat_prop.float(), f1_f32.permute(0, 2, 3, 1)).to(feat_prop.dtype)

                feat_n2 = torch.zeros_like(feat_prop)
                f2_warp_f32 = torch.zeros_like(f1_f32)
                cond_n2 = torch.zeros_like(cond_n1)

                if i > 1:
                    feat_n2 = feats[module_name][-2]
                    if self.cpu_cache:
                        feat_n2 = feat_n2.cuda()
                    flow_n2 = flows[:, flow_idx[i - 1], :, :, :]
                    if self.cpu_cache:
                        flow_n2 = flow_n2.cuda()
                    with torch.amp.autocast('cuda', enabled=False):
                        f2_warp_f32 = f1_f32 + flow_warp(flow_n2.float(), f1_f32.permute(0, 2, 3, 1))
                        cond_n2 = flow_warp(feat_n2.float(), f2_warp_f32.permute(0, 2, 3, 1)).to(feat_prop.dtype)

                cond = torch.cat([cond_n1, feat_current, cond_n2], dim=1)
                feat_prop_cat = torch.cat([feat_prop, feat_n2], dim=1)
                feat_prop = self._run_ckpt(self.deform_align[module_name], feat_prop_cat, cond, f1_f32, f2_warp_f32)

            feat = [feat_current] + [feats[k][idx] for k in feats if k not in ['spatial', module_name]] + [feat_prop]
            if self.cpu_cache:
                feat = [f.cuda() for f in feat]

            feat = torch.cat(feat, dim=1)
            feat_prop = feat_prop + self._run_ckpt(self.backbone[module_name], feat)
            feats[module_name].append(feat_prop)

            if self.cpu_cache:
                feats[module_name][-1] = feats[module_name][-1].cpu()
                torch.cuda.empty_cache()

        if 'backward' in module_name:
            feats[module_name] = feats[module_name][::-1]

        return feats

    def _reconstruct_frame(self, hr: torch.Tensor) -> torch.Tensor:
        hr = self.reconstruction(hr)
        hr = self.lrelu(self.pixel_shuffle(self.upconv1(hr)))
        hr = self.lrelu(self.conv_hr(hr))
        return self.conv_last(hr)

    def upsample(self, lqs: torch.Tensor, feats: dict[str, list[torch.Tensor]]) -> torch.Tensor:
        outputs = []
        num_outputs = len(feats['spatial'])
        mapping_idx = list(range(0, num_outputs))
        mapping_idx += mapping_idx[::-1]

        for i in range(0, lqs.size(1)):
            hr = [feats[k].pop(0) for k in feats if k != 'spatial']
            hr.insert(0, feats['spatial'][mapping_idx[i]])
            hr = torch.cat(hr, dim=1)
            if self.cpu_cache:
                hr = hr.cuda()

            hr = self._run_ckpt(self._reconstruct_frame, hr)
            # 非原地残差相加，保证开启 gradient checkpointing 时 autograd 版本安全
            hr = hr + lqs[:, i, :, :, :]

            if self.cpu_cache:
                hr = hr.cpu()
                torch.cuda.empty_cache()
            outputs.append(hr)

        return torch.stack(outputs, dim=1)

    def forward(
        self,
        lqs: torch.Tensor,
        frame_ids: torch.Tensor | None = None,
        token_quality: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        # frame_ids / token_quality / kwargs 仅用于兼容序列训练验证接口，BasicVSR++ 不依赖位置先验
        _ = frame_ids, token_quality, kwargs
        n, t, c, h, w = lqs.size()

        self.cpu_cache = True if t > self.cpu_cache_length else False
        with torch.amp.autocast('cuda', enabled=False):
            lqs_downsample = F.interpolate(
                lqs.view(-1, c, h, w).float(), scale_factor=0.5, mode='bicubic', align_corners=False
            ).view(n, t, c, h // 2, w // 2)

        assert lqs_downsample.size(3) >= 64 and lqs_downsample.size(4) >= 64, (
            'The downsampled height and width for SpyNet must be at least 64, '
            f'but got {lqs_downsample.size(3)} and {lqs_downsample.size(4)}.'
        )

        self.check_if_mirror_extended(lqs)

        feats: dict[str, list[torch.Tensor]] = {}
        if self.cpu_cache:
            feats['spatial'] = []
            for i in range(0, t):
                feat = self.feat_extract(lqs[:, i, :, :, :]).cpu()
                feats['spatial'].append(feat)
                torch.cuda.empty_cache()
        else:
            feats_ = self.feat_extract(lqs.view(-1, c, h, w))
            fh, fw = feats_.shape[2:]
            feats_ = feats_.view(n, t, -1, fh, fw)
            feats['spatial'] = [feats_[:, i, :, :, :] for i in range(0, t)]

        flows_forward, flows_backward = self.compute_flow(lqs_downsample)

        for iter_ in (1, 2):
            for direction in ('backward', 'forward'):
                module = f'{direction}_{iter_}'
                feats[module] = []
                if direction == 'backward':
                    flows = flows_backward
                elif flows_forward is not None:
                    flows = flows_forward
                else:
                    flows = flows_backward.flip(1)
                feats = self.propagate(feats, flows, module)
                if self.cpu_cache:
                    del flows
                    torch.cuda.empty_cache()

        return self.upsample(lqs, feats)
