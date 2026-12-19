"""UCAN 序列包装网络：保持 RG1->RG2 与 RG3->RG4 原共享接口，在 RG2 后通过纯张量重排插入跨帧 Token 模块。"""

from typing import Sequence

import torch
import torch.nn as nn
import torch.utils.checkpoint

from basicsr.utils.registry import ARCH_REGISTRY
from .cross_frame_token import CrossFrameTokenInteraction
from .hl_retrieval_token import Stage1CalibrationModule, Stage2HLRetrievalModule
from .ucan_arch import UCAN
from .ucan_v3_modules import AperturePhysicsCalibrator, DecAdaptController, WaveletDiffSparseRetriever


@ARCH_REGISTRY.register()
class UCANSequence(nn.Module):
    """九帧 SAR 序列恢复网络（Group A-D、UCAN-HLR v1/v2 及 UCAN-v3 / UCAN-APWR 统一封装）。"""

    def __init__(
        self,
        backbone_opt: dict,
        token_opt: dict | None = None,
        hlr_opt: dict | None = None,
        v3_opt: dict | None = None,
        checkpoint_rg_pair: bool = False,
        eval_frame_batch_size: int = 1,
        train_frame_chunk_size: int = 0,
    ):
        super().__init__()
        self.backbone = UCAN(**backbone_opt)
        self.checkpoint_rg_pair = bool(checkpoint_rg_pair)
        self.eval_frame_batch_size = int(eval_frame_batch_size) if eval_frame_batch_size is not None else 0
        self.train_frame_chunk_size = int(train_frame_chunk_size) if train_frame_chunk_size is not None else 0

        if token_opt is not None and token_opt.get('enabled', True):
            t_cfg = {k: v for k, v in token_opt.items() if k != 'enabled'}
            t_cfg.setdefault('in_ch', backbone_opt.get('embed_dim', 48))
            self.token_interaction = CrossFrameTokenInteraction(**t_cfg)
            # 在 UCAN 初始化之后再显式确保零初始化分支从恒等起点出发
            self.token_interaction.reset_zero_init_branches()
        else:
            self.token_interaction = None

        self.stage1_hlr = None
        self.stage2_hlr = None
        if hlr_opt is not None and hlr_opt.get('enabled', True):
            if self.token_interaction is not None:
                raise ValueError('token_opt and hlr_opt cannot both be enabled simultaneously')
            base_ch = backbone_opt.get('embed_dim', 48)
            # 允许在 hlr_opt 顶层统一配置几何字段并自动下发给 Stage1/Stage2
            hlr_geom_defaults = {
                k: hlr_opt[k]
                for k in ('num_frames', 'grid_w', 'frame_width', 'frame_step', 'h_intervals')
                if k in hlr_opt and hlr_opt[k] is not None
            }
            s1_cfg = dict(hlr_opt.get('stage1_opt') or {})
            if hlr_opt.get('stage1_enabled', True) and s1_cfg.get('enabled', True):
                s1_cfg.pop('enabled', None)
                s1_cfg.setdefault('in_ch', base_ch)
                for gk, gv in hlr_geom_defaults.items():
                    s1_cfg.setdefault(gk, gv)
                self.stage1_hlr = Stage1CalibrationModule(**s1_cfg)
                self.stage1_hlr.reset_zero_init_branches()

            s2_cfg = dict(hlr_opt.get('stage2_opt') or {})
            if hlr_opt.get('stage2_enabled', True) and s2_cfg.get('enabled', True):
                s2_cfg.pop('enabled', None)
                s2_cfg.setdefault('in_ch', base_ch)
                for gk, gv in hlr_geom_defaults.items():
                    s2_cfg.setdefault(gk, gv)
                self.stage2_hlr = Stage2HLRetrievalModule(**s2_cfg)
                self.stage2_hlr.reset_zero_init_branches()

        # UCAN-v3 (UCAN-APWR): 永久冻结前段 + RG2->RG3 交界处统一注入 Stage1(AP-Calib) & Stage2(WDSR-HLR) + 解码端 Dec-Adapt
        self.v3_enabled = False
        self.freeze_encoder_forever = False
        self.dec_adapt = None
        self.stage1_v3 = None
        self.stage2_v3 = None
        if v3_opt is not None and v3_opt.get('enabled', True):
            if self.token_interaction is not None or self.stage1_hlr is not None or self.stage2_hlr is not None:
                raise ValueError('v3_opt cannot be enabled simultaneously with token_opt or hlr_opt')
            self.v3_enabled = True
            freeze_mode_raw = v3_opt.get('backbone_freeze_mode', None)
            if freeze_mode_raw is None:
                self.backbone_freeze_mode = 'all' if bool(v3_opt.get('freeze_encoder_forever', True)) else 'none'
            else:
                self.backbone_freeze_mode = str(freeze_mode_raw).lower()
                if self.backbone_freeze_mode not in ('all', 'encoder_only', 'none'):
                    raise ValueError(f'Unsupported backbone_freeze_mode: {self.backbone_freeze_mode}')
            # 当为 all 或 encoder_only 时编码端均永久冻结，在 forward 中走 no_grad 省显存并显著提速
            self.freeze_encoder_forever = self.backbone_freeze_mode in ('all', 'encoder_only')
            causal_mode = str(v3_opt.get('causal_mode', 'full')).lower()
            aperture_length = v3_opt.get('aperture_length', None)
            base_ch = int(backbone_opt.get('embed_dim', 48))
            v3_geom_defaults = {
                k: v3_opt[k]
                for k in (
                    'num_frames',
                    'grid_w',
                    'frame_height',
                    'frame_width',
                    'frame_step',
                    'valid_margin',
                    'logic_length',
                    'h_intervals',
                )
                if k in v3_opt and v3_opt[k] is not None
            }
            if aperture_length is not None:
                v3_geom_defaults['aperture_length'] = float(aperture_length)

            dec_cfg = dict(v3_opt.get('dec_adapt_opt') or {})
            tune_tail_conv = bool(dec_cfg.pop('tune_tail_conv', True))
            if dec_cfg.get('enabled', True):
                dec_cfg.pop('enabled', None)
                self.dec_adapt = DecAdaptController(self.backbone, **dec_cfg)
                self.dec_adapt.reset_zero_init_branches()

            s1_v3_cfg = dict(v3_opt.get('stage1_opt') or {})
            if s1_v3_cfg.get('enabled', True):
                s1_v3_cfg.pop('enabled', None)
                s1_v3_cfg.setdefault('in_ch', base_ch)
                s1_v3_cfg.setdefault('causal_mode', causal_mode)
                for gk, gv in v3_geom_defaults.items():
                    s1_v3_cfg.setdefault(gk, gv)
                self.stage1_v3 = AperturePhysicsCalibrator(**s1_v3_cfg)
                self.stage1_v3.reset_zero_init_branches()

            s2_v3_cfg = dict(v3_opt.get('stage2_opt') or {})
            if s2_v3_cfg.get('enabled', True):
                s2_v3_cfg.pop('enabled', None)
                s2_v3_cfg.setdefault('in_ch', base_ch)
                s2_v3_cfg.setdefault('causal_mode', causal_mode)
                for gk, gv in v3_geom_defaults.items():
                    if gk != 'grid_w':
                        s2_v3_cfg.setdefault(gk, gv)
                self.stage2_v3 = WaveletDiffSparseRetriever(**s2_v3_cfg)
                self.stage2_v3.reset_zero_init_branches()

            if self.backbone_freeze_mode == 'all':
                # 永久冻结原始 UCAN 主干权重（含 conv_first+rg_1+rg_2 及 rg_3+rg_4 原始权重），杜绝单帧先验漂移
                for p in self.backbone.parameters():
                    p.requires_grad = False
                if tune_tail_conv:
                    for tail_name in ('conv_after_body', 'conv_last'):
                        tail_mod = getattr(self.backbone, tail_name, None)
                        if tail_mod is not None:
                            for p in tail_mod.parameters():
                                p.requires_grad = True
            elif self.backbone_freeze_mode == 'encoder_only':
                # 仅冻结编码端 (conv_first, patch_embed, rg_1, rg_2)，放开解码端 (rg_3, rg_4, norm, conv_after_body, conv_last)
                for enc_mod in (
                    self.backbone.conv_first,
                    self.backbone.patch_embed,
                    self.backbone.rg_1,
                    self.backbone.rg_2,
                ):
                    for p in enc_mod.parameters():
                        p.requires_grad = False

    def load_backbone_state_dict(self, state_dict: dict, strict: bool = True):
        """从单帧 UCAN 或 UCANSequence checkpoint 中精确加载骨干权重（绝不重置新增模块的零初始化）。"""
        cleaned = {}
        has_backbone_prefix = any(k.startswith('backbone.') for k in state_dict.keys())
        extra_prefixes = ('token_interaction.', 'stage1_hlr.', 'stage2_hlr.', 'dec_adapt.', 'stage1_v3.', 'stage2_v3.')
        for k, v in state_dict.items():
            key = k[7:] if k.startswith('module.') else k
            if has_backbone_prefix:
                if key.startswith('backbone.'):
                    cleaned[key[len('backbone.'):]] = v
            else:
                if not key.startswith(extra_prefixes):
                    cleaned[key] = v
        return self.backbone.load_state_dict(cleaned, strict=strict)

    def _run_rg_pair(self, rg_first: nn.Module, rg_second: nn.Module, feat: torch.Tensor, x_size: tuple[int, int]):
        """按 RG1->RG2 或 RG3->RG4 配对执行，可选将共享 attention 封装在重计算单元内部以节约显存。"""
        if self.checkpoint_rg_pair and self.training and torch.is_grad_enabled():
            def _pair_fn(x_in: torch.Tensor) -> torch.Tensor:
                out1, attn_map, qk_map = rg_first(x_in, x_size)
                return rg_second(out1, x_size, attn_map, qk_map)

            return torch.utils.checkpoint.checkpoint(_pair_fn, feat, use_reentrant=False)

        out1, attn_map, qk_map = rg_first(feat, x_size)
        return rg_second(out1, x_size, attn_map, qk_map)

    def _encode_chunk(self, x_chunk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """单帧或帧块前半段前向：conv_first -> patch_embed -> rg_1 -> rg_2。"""
        bb = self.backbone
        xf = bb.conv_first(x_chunk)
        xs = (xf.shape[2], xf.shape[3])
        ft = bb.pos_drop(bb.patch_embed(xf))
        out1, attn_map, qk_map = bb.rg_1(ft, xs)
        ft = bb.rg_2(out1, xs, attn_map, qk_map)
        return xf, ft

    def _decode_body_chunk(self, feat_chunk: torch.Tensor, x_size: tuple[int, int]) -> torch.Tensor:
        """单帧或帧块后半段主体前向：rg_3 -> rg_4 -> norm -> patch_unembed。"""
        bb = self.backbone
        out3, attn_map, qk_map = bb.rg_3(feat_chunk, x_size)
        ft = bb.rg_4(out3, x_size, attn_map, qk_map)
        return bb.patch_unembed(bb.norm(ft), x_size)

    def _reconstruct_chunk(self, u4_chunk: torch.Tensor, xf_chunk: torch.Tensor, x_norm_chunk: torch.Tensor) -> torch.Tensor:
        """单帧或帧块末尾图像残差重建：conv_after_body + x_first -> conv_last + x_norm。"""
        bb = self.backbone
        res = bb.conv_after_body(u4_chunk) + xf_chunk
        return x_norm_chunk + bb.conv_last(res)

    def _decode_chunk(self, feat_chunk: torch.Tensor, xf_chunk: torch.Tensor, x_norm_chunk: torch.Tensor) -> torch.Tensor:
        """单帧或帧块后半段完整前向（保持旧版单 chunk 接口向后兼容）。"""
        xs = (xf_chunk.shape[2], xf_chunk.shape[3])
        u4_chunk = self._decode_body_chunk(feat_chunk, xs)
        return self._reconstruct_chunk(u4_chunk, xf_chunk, x_norm_chunk)

    def forward(
        self,
        lq_seq: torch.Tensor,
        frame_ids: torch.Tensor | None = None,
        token_quality: torch.Tensor | None = None,
        masked_source_frames: torch.Tensor | Sequence[int] | None = None,
        return_telemetry: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        """
        lq_seq: [B, T, 1, H, W]
        返回: [B, T, 1, H, W]
        """
        if lq_seq.dim() != 5:
            raise ValueError(f'Expected 5D input [B, T, C, H, W], got {tuple(lq_seq.shape)}')
        bsz, t_count, ch_in, h_ori, w_ori = lq_seq.shape
        x = lq_seq.reshape(bsz * t_count, ch_in, h_ori, w_ori)

        bb = self.backbone
        # 1. 与 UCAN.forward 完全一致的镜像 padding 与均值/量程规范化
        mod = bb.window_size
        h_pad = ((h_ori + mod - 1) // mod) * mod - h_ori
        w_pad = ((w_ori + mod - 1) // mod) * mod - w_ori
        h, w = h_ori + h_pad, w_ori + w_pad
        x = torch.cat([x, torch.flip(x, [2])], 2)[:, :, :h, :]
        x = torch.cat([x, torch.flip(x, [3])], 3)[:, :, :, :w]
        bb.mean = bb.mean.type_as(x)
        x_norm = (x - bb.mean) * bb.img_range

        chunk_bt = bsz * t_count
        use_train_chunk = (
            self.training
            and torch.is_grad_enabled()
            and self.train_frame_chunk_size > 0
            and self.train_frame_chunk_size < chunk_bt
        )
        use_eval_chunk = (
            (not self.training)
            and (not torch.is_grad_enabled())
            and self.eval_frame_batch_size > 0
            and self.eval_frame_batch_size < chunk_bt
        )

        # 2. 浅层特征与 UCAN 前半段（RG1 -> RG2）
        encoder_frozen = self.freeze_encoder_forever and not any(
            p.requires_grad
            for m in (bb.conv_first, bb.patch_embed, bb.rg_1, bb.rg_2)
            for p in m.parameters()
        )
        if encoder_frozen:
            # 前段永久冻结：显式在 no_grad 下前向，彻底省去前 2 组 RG 的激活显存与反传计算
            step = self.train_frame_chunk_size if (self.training and self.train_frame_chunk_size > 0) else (
                self.eval_frame_batch_size if self.eval_frame_batch_size > 0 else chunk_bt
            )
            with torch.no_grad():
                if step < chunk_bt:
                    xf_list, ft_list = [], []
                    for s_idx in range(0, chunk_bt, step):
                        e_idx = min(s_idx + step, chunk_bt)
                        xf_c, ft_c = self._encode_chunk(x_norm[s_idx:e_idx])
                        xf_list.append(xf_c)
                        ft_list.append(ft_c)
                    x_first = torch.cat(xf_list, dim=0)
                    feat = torch.cat(ft_list, dim=0)
                else:
                    x_first, feat = self._encode_chunk(x_norm)
            x_size = (x_first.shape[2], x_first.shape[3])
        elif use_train_chunk:
            step = self.train_frame_chunk_size
            xf_list, ft_list = [], []
            for s_idx in range(0, chunk_bt, step):
                e_idx = min(s_idx + step, chunk_bt)
                xf_c, ft_c = torch.utils.checkpoint.checkpoint(
                    self._encode_chunk, x_norm[s_idx:e_idx], use_reentrant=False
                )
                xf_list.append(xf_c)
                ft_list.append(ft_c)
            x_first = torch.cat(xf_list, dim=0)
            feat = torch.cat(ft_list, dim=0)
            x_size = (x_first.shape[2], x_first.shape[3])
        elif use_eval_chunk:
            step = self.eval_frame_batch_size
            xf_list, ft_list = [], []
            for s_idx in range(0, chunk_bt, step):
                e_idx = min(s_idx + step, chunk_bt)
                xf_c, ft_c = self._encode_chunk(x_norm[s_idx:e_idx])
                xf_list.append(xf_c)
                ft_list.append(ft_c)
            x_first = torch.cat(xf_list, dim=0)
            feat = torch.cat(ft_list, dim=0)
            x_size = (x_first.shape[2], x_first.shape[3])
        else:
            x_first = bb.conv_first(x_norm)
            x_size = (x_first.shape[2], x_first.shape[3])
            feat = bb.pos_drop(bb.patch_embed(x_first))  # [B*T, HW, C]
            feat = self._run_rg_pair(bb.rg_1, bb.rg_2, feat, x_size)

        # 3. RG2 -> RG3 交界处跨帧交互（旧版 token_interaction / HLR Stage1 或 UCAN-v3 统一解码前 Stage1+Stage2）
        telemetry = {}
        if self.v3_enabled:
            if self.stage1_v3 is not None or self.stage2_v3 is not None:
                c_dim = feat.shape[-1]
                u_spatial = feat.transpose(1, 2).reshape(bsz, t_count, c_dim, x_size[0], x_size[1])
                if use_train_chunk and not return_telemetry:
                    # 训练期对 Stage1+Stage2 启用梯度重计算，将全序列 18 帧中间激活显存压降约 4.3 GiB
                    def _run_v3_s12(u_in: torch.Tensor) -> torch.Tensor:
                        out_u = u_in
                        q_ap_local = None
                        if self.stage1_v3 is not None:
                            out_u, q_ap_local, _ = self.stage1_v3(
                                out_u,
                                frame_ids=frame_ids,
                                token_quality=token_quality,
                                masked_source_frames=masked_source_frames,
                                return_telemetry=False,
                            )
                        if self.stage2_v3 is not None:
                            out_u, _ = self.stage2_v3(
                                out_u,
                                frame_ids=frame_ids,
                                q_ap=q_ap_local,
                                masked_source_frames=masked_source_frames,
                                return_telemetry=False,
                            )
                        return out_u

                    u_spatial = torch.utils.checkpoint.checkpoint(_run_v3_s12, u_spatial, use_reentrant=False)
                else:
                    q_ap_v3 = None
                    if self.stage1_v3 is not None:
                        u_spatial, q_ap_v3, tele1 = self.stage1_v3(
                            u_spatial,
                            frame_ids=frame_ids,
                            token_quality=token_quality,
                            masked_source_frames=masked_source_frames,
                            return_telemetry=return_telemetry,
                        )
                        if return_telemetry:
                            telemetry.update(tele1)
                    if self.stage2_v3 is not None:
                        u_spatial, tele2 = self.stage2_v3(
                            u_spatial,
                            frame_ids=frame_ids,
                            q_ap=q_ap_v3,
                            masked_source_frames=masked_source_frames,
                            return_telemetry=return_telemetry,
                        )
                        if return_telemetry:
                            telemetry.update(tele2)
                feat = u_spatial.reshape(bsz * t_count, c_dim, x_size[0] * x_size[1]).transpose(1, 2).contiguous()
            if return_telemetry and self.dec_adapt is not None:
                telemetry['v3_rope_mix'] = self.dec_adapt.get_rope_mix_mean()
        else:
            stage1_mod = self.token_interaction if self.token_interaction is not None else self.stage1_hlr
            if stage1_mod is not None:
                c_dim = feat.shape[-1]
                u_spatial = feat.transpose(1, 2).reshape(bsz, t_count, c_dim, x_size[0], x_size[1])
                inter_out = stage1_mod(
                    u_spatial,
                    frame_ids=frame_ids,
                    token_quality=token_quality,
                    masked_source_frames=masked_source_frames,
                    return_telemetry=return_telemetry,
                )
                if return_telemetry:
                    u_updated, tele1 = inter_out
                    telemetry.update(tele1)
                else:
                    u_updated = inter_out
                feat = u_updated.reshape(bsz * t_count, c_dim, x_size[0] * x_size[1]).transpose(1, 2).contiguous()

        # 4. UCAN 后半段（RG3 -> RG4）、可选 Step 3 Stage2 H->L 检索与图像重建
        if self.stage2_hlr is None:
            if use_train_chunk:
                step = self.train_frame_chunk_size
                out_list = []
                for s_idx in range(0, chunk_bt, step):
                    e_idx = min(s_idx + step, chunk_bt)
                    out_c = torch.utils.checkpoint.checkpoint(
                        self._decode_chunk,
                        feat[s_idx:e_idx],
                        x_first[s_idx:e_idx],
                        x_norm[s_idx:e_idx],
                        use_reentrant=False,
                    )
                    out_list.append(out_c)
                out = torch.cat(out_list, dim=0)
            elif use_eval_chunk:
                step = self.eval_frame_batch_size
                out_list = []
                for s_idx in range(0, chunk_bt, step):
                    e_idx = min(s_idx + step, chunk_bt)
                    out_list.append(self._decode_chunk(feat[s_idx:e_idx], x_first[s_idx:e_idx], x_norm[s_idx:e_idx]))
                out = torch.cat(out_list, dim=0)
            else:
                feat = self._run_rg_pair(bb.rg_3, bb.rg_4, feat, x_size)
                feat = bb.patch_unembed(bb.norm(feat), x_size)
                out = self._reconstruct_chunk(feat, x_first, x_norm)
        else:
            c_dim = feat.shape[-1]
            if use_train_chunk:
                step = self.train_frame_chunk_size
                u4_list = []
                for s_idx in range(0, chunk_bt, step):
                    e_idx = min(s_idx + step, chunk_bt)
                    u4_c = torch.utils.checkpoint.checkpoint(
                        self._decode_body_chunk,
                        feat[s_idx:e_idx],
                        x_size,
                        use_reentrant=False,
                    )
                    u4_list.append(u4_c)
                u4_spatial = torch.cat(u4_list, dim=0)
            elif use_eval_chunk:
                step = self.eval_frame_batch_size
                u4_list = []
                for s_idx in range(0, chunk_bt, step):
                    e_idx = min(s_idx + step, chunk_bt)
                    u4_list.append(self._decode_body_chunk(feat[s_idx:e_idx], x_size))
                u4_spatial = torch.cat(u4_list, dim=0)
            else:
                ft = self._run_rg_pair(bb.rg_3, bb.rg_4, feat, x_size)
                u4_spatial = bb.patch_unembed(bb.norm(ft), x_size)

            u4_seq = u4_spatial.reshape(bsz, t_count, c_dim, x_size[0], x_size[1])
            s2_out = self.stage2_hlr(
                u4_seq,
                frame_ids=frame_ids,
                masked_source_frames=masked_source_frames,
                return_telemetry=return_telemetry,
            )
            if return_telemetry:
                u4_seq, tele2 = s2_out
                telemetry.update(tele2)
            else:
                u4_seq = s2_out
            u4_spatial = u4_seq.reshape(chunk_bt, c_dim, x_size[0], x_size[1])

            if use_train_chunk:
                step = self.train_frame_chunk_size
                out_list = []
                for s_idx in range(0, chunk_bt, step):
                    e_idx = min(s_idx + step, chunk_bt)
                    out_c = torch.utils.checkpoint.checkpoint(
                        self._reconstruct_chunk,
                        u4_spatial[s_idx:e_idx],
                        x_first[s_idx:e_idx],
                        x_norm[s_idx:e_idx],
                        use_reentrant=False,
                    )
                    out_list.append(out_c)
                out = torch.cat(out_list, dim=0)
            elif use_eval_chunk:
                step = self.eval_frame_batch_size
                out_list = []
                for s_idx in range(0, chunk_bt, step):
                    e_idx = min(s_idx + step, chunk_bt)
                    out_list.append(self._reconstruct_chunk(u4_spatial[s_idx:e_idx], x_first[s_idx:e_idx], x_norm[s_idx:e_idx]))
                out = torch.cat(out_list, dim=0)
            else:
                out = self._reconstruct_chunk(u4_spatial, x_first, x_norm)
        out = out / bb.img_range + bb.mean
        out = out[..., :h_ori * bb.upscale, :w_ori * bb.upscale]
        out_seq = out.reshape(bsz, t_count, ch_in, out.shape[-2], out.shape[-1])

        if return_telemetry:
            return out_seq, telemetry
        return out_seq
