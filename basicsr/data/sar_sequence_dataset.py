"""序列化 SAR 配对数据集：读取完整 9 帧序列、同步纵向裁剪并生成精确 H/L 质量来源标签。"""

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.utils.data as data

from basicsr.utils import img2tensor
from basicsr.utils.registry import DATASET_REGISTRY
from basicsr.utils.sar_geometry import (
    LEGACY_H_INTERVALS,
    LEGACY_LOGIC_LENGTH,
    resolve_sar_geometry,
)

# 基于 SAR Dataset Transformer 源码推导的 0-based 逻辑宽度 1536 上精确 H/L 掩膜：
#   full_mask[1..856] 与 [1369..2224] 为 H，结合 sar_image_roi_indices 起始偏移 344，
#   对应 0-based 全局列 [0, 513) 与 [1025, 1536) 为 H，[513, 1025) 为 L。
DEFAULT_LOGIC_LENGTH = int(LEGACY_LOGIC_LENGTH)
DEFAULT_H_INTERVALS = LEGACY_H_INTERVALS


def compute_grid_quality_tensor(
    frame_ids: list[int] | tuple[int, ...] | torch.Tensor,
    grid_h: int = 4,
    grid_w: int = 4,
    frame_width: int = 512,
    stride: int = 128,
    h_intervals: tuple[tuple[int, int], ...] = DEFAULT_H_INTERVALS,
) -> torch.Tensor:
    """根据帧编号与横向条带投影到生成器 H 掩膜，计算每个区域 token 的 H 覆盖比例 q_i ∈ [0, 1]。

    返回形状: [T, grid_h, grid_w, 1], float32
    """
    if isinstance(frame_ids, torch.Tensor):
        frame_list = [int(v) for v in frame_ids.tolist()]
    else:
        frame_list = [int(v) for v in frame_ids]

    if frame_width % grid_w != 0:
        raise ValueError(f'frame_width={frame_width} must be divisible by grid_w={grid_w}')
    patch_w = frame_width // grid_w

    t_count = len(frame_list)
    q_tensor = torch.zeros((t_count, grid_h, grid_w, 1), dtype=torch.float32)
    for idx, t in enumerate(frame_list):
        frame_g0 = stride * t
        for k in range(grid_w):
            g0 = frame_g0 + k * patch_w
            g1 = g0 + patch_w
            covered = 0
            for h0, h1 in h_intervals:
                overlap = min(g1, h1) - max(g0, h0)
                if overlap > 0:
                    covered += overlap
            ratio = float(covered) / float(patch_w)
            q_tensor[idx, :, k, 0] = ratio
    return q_tensor


@DATASET_REGISTRY.register()
class SARSequenceDataset(data.Dataset):
    """九帧 1-bit SAR 序列配对数据集（支持确定性配对裁剪计划）。"""

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.phase = opt['phase']
        # 解析通用序列几何（缺省严格回退至旧 9×512×512 / step=128 / grid_w=4 协议）
        self.geom = resolve_sar_geometry(
            num_frames=opt.get('num_frames'),
            frame_height=opt.get('frame_height'),
            frame_width=opt.get('frame_width'),
            frame_step=opt.get('frame_step'),
            grid_w=opt.get('grid_w'),
            logic_length=opt.get('logic_length'),
            valid_margin=opt.get('valid_margin'),
            aperture_length=opt.get('aperture_length'),
            h_intervals=opt.get('h_intervals'),
        )
        self.num_frames = self.geom.num_frames
        self.frame_height = self.geom.frame_height
        self.frame_width = self.geom.frame_width
        self.frame_step = self.geom.frame_step

        self.crop_height = opt.get('crop_height')
        if self.phase == 'train':
            if self.crop_height is None:
                self.crop_height = 64 if self.frame_height == 512 else self.frame_height
            if not isinstance(self.crop_height, int) or not 1 <= self.crop_height <= self.frame_height:
                raise ValueError(
                    f'crop_height must be an integer in [1, {self.frame_height}], got {self.crop_height}'
                )
        elif self.crop_height is not None:
            if not isinstance(self.crop_height, int) or not 1 <= self.crop_height <= self.frame_height:
                raise ValueError(
                    f'crop_height must be None or in [1, {self.frame_height}], got {self.crop_height}'
                )

        self.grid_h = int(opt.get('grid_h', 4))
        self.grid_w = self.geom.grid_w
        self.deterministic_crop_seed = opt.get('deterministic_crop_seed')
        self.enable_sar_flip_aug = bool(opt.get('enable_sar_flip_aug', False))
        self.enable_range_flip = bool(opt.get('enable_range_flip', False))
        self.return_aperture_prior = bool(opt.get('return_aperture_prior', False))
        self.epoch = 0

        root_lq = Path(opt['dataroot_lq'])
        root_gt = Path(opt['dataroot_gt'])
        # 自动检测 .npy 零解码缓存模式（dataroot_lq/gt 指向 <tag>.npy，同目录需有 index.json）
        self._use_npy = root_lq.suffix == '.npy' and root_gt.suffix == '.npy'
        self._lq_npy_path = str(root_lq) if self._use_npy else None
        self._gt_npy_path = str(root_gt) if self._use_npy else None
        self._lq_mmap = None
        self._gt_mmap = None

        split_file = opt.get('split_file')
        if self._use_npy:
            for p in (root_lq, root_gt):
                if not p.is_file():
                    raise FileNotFoundError(f'Dataset .npy file not found: {p}')
            idx_path = root_gt.parent / 'index.json'
            if not idx_path.is_file():
                raise FileNotFoundError(f'Missing index.json beside {root_gt}')
            meta = json.loads(idx_path.read_text(encoding='utf-8'))
            if int(meta['num_frames']) != self.num_frames:
                raise ValueError(f'num_frames mismatch: dataset={self.num_frames}, index={meta["num_frames"]}')
            if int(meta['height']) != self.frame_height or int(meta['width']) != self.frame_width:
                raise ValueError(
                    f'shape mismatch: dataset=({self.frame_height},{self.frame_width}), '
                    f'index=({meta["height"]},{meta["width"]})'
                )
            name_to_idx = {name: i for i, name in enumerate(meta['sequence_names'])}
            if split_file:
                with open(split_file, encoding='utf-8') as stream:
                    sequence_names = [line.strip() for line in stream if line.strip()]
                if len(sequence_names) != len(set(sequence_names)):
                    raise ValueError(f'Duplicate sequence names in split_file: {split_file}')
            else:
                sequence_names = list(meta['sequence_names'])
            self.sequences = []
            for sequence_name in sequence_names:
                if sequence_name not in name_to_idx:
                    raise KeyError(f'Sequence {sequence_name} missing in {idx_path}')
                self.sequences.append((sequence_name, name_to_idx[sequence_name]))
        else:
            for root in (root_lq, root_gt):
                if not root.is_dir():
                    raise FileNotFoundError(f'Dataset directory not found: {root}')

            if split_file:
                with open(split_file, encoding='utf-8') as stream:
                    sequence_names = [line.strip() for line in stream if line.strip()]
                if len(sequence_names) != len(set(sequence_names)):
                    raise ValueError(f'Duplicate sequence names in split_file: {split_file}')
                for name in sequence_names:
                    if name in ('.', '..') or '/' in name or '\\' in name:
                        raise ValueError(f'Expected a sequence folder name in {split_file}: {name}')
            else:
                names_lq = {p.name for p in root_lq.iterdir() if p.is_dir()}
                names_gt = {p.name for p in root_gt.iterdir() if p.is_dir()}
                if names_lq != names_gt:
                    raise ValueError(
                        f'Sequence mismatch: missing in {root_gt}: {sorted(names_lq - names_gt)}; '
                        f'missing in {root_lq}: {sorted(names_gt - names_lq)}'
                    )
                sequence_names = sorted(names_lq)

            self.sequences = []
            for sequence_name in sequence_names:
                for root in (root_lq, root_gt):
                    if not (root / sequence_name).is_dir():
                        raise FileNotFoundError(f'Sequence directory not found: {root / sequence_name}')
                lq_paths = []
                gt_paths = []
                for frame_idx in range(self.num_frames):
                    filename = f'{frame_idx:03d}.png'
                    p_lq = root_lq / sequence_name / filename
                    p_gt = root_gt / sequence_name / filename
                    for p in (p_lq, p_gt):
                        if not p.is_file():
                            raise FileNotFoundError(f'Paired frame not found: {p}')
                    lq_paths.append(str(p_lq))
                    gt_paths.append(str(p_gt))
                self.sequences.append((sequence_name, lq_paths, gt_paths))

        # 序列帧编号与静态 H/L 质量标签（按当前几何自动计算）
        self.base_frame_ids = torch.arange(self.num_frames, dtype=torch.long)
        self.base_token_quality = compute_grid_quality_tensor(
            self.base_frame_ids,
            grid_h=self.grid_h,
            grid_w=self.grid_w,
            frame_width=self.frame_width,
            stride=self.frame_step,
            h_intervals=self.geom.h_intervals,
        )

    def set_epoch(self, epoch: int):
        """由外部 sampler 在每轮开始前同步 epoch，用于确定性配对裁剪。"""
        self.epoch = int(epoch)

    def _select_crop_top(self, index: int) -> int:
        if self.crop_height is None or self.crop_height == self.frame_height:
            return 0
        max_top = self.frame_height - self.crop_height
        if self.deterministic_crop_seed is not None:
            # 绑定 seed、epoch 与序列索引，保证同 seed 下各模型样本裁剪计划逐项一致。
            seed_val = (int(self.deterministic_crop_seed) * 1000003 + self.epoch * 1009 + index) & 0xFFFFFFFFFFFFFFFF
            return random.Random(seed_val).randint(0, max_top)
        return random.randint(0, max_top)

    def __getitem__(self, index):
        crop_top = self._select_crop_top(index) if self.phase == 'train' or self.crop_height is not None else 0
        crop_height = self.crop_height if self.crop_height is not None else self.frame_height

        if self._use_npy:
            # 懒打开 mmap，避免 DataLoader fork 多 worker 共享句柄异常
            if self._lq_mmap is None:
                self._lq_mmap = np.load(self._lq_npy_path, mmap_mode='r')
                self._gt_mmap = np.load(self._gt_npy_path, mmap_mode='r')
            sequence_name, seq_idx = self.sequences[index]
            arr_lq = self._lq_mmap[seq_idx]  # [T, H, W] uint8
            arr_gt = self._gt_mmap[seq_idx]
            if crop_height < self.frame_height:
                arr_lq = arr_lq[:, crop_top:crop_top + crop_height, :]
                arr_gt = arr_gt[:, crop_top:crop_top + crop_height, :]
            lq_seq = torch.from_numpy(np.array(arr_lq, copy=True)).unsqueeze(1).float().div_(255.0)
            gt_seq = torch.from_numpy(np.array(arr_gt, copy=True)).unsqueeze(1).float().div_(255.0)
            lq_paths = [f'{sequence_name}/{f:03d}.png' for f in range(self.num_frames)]
            gt_paths = [f'{sequence_name}/{f:03d}.png' for f in range(self.num_frames)]
        else:
            sequence_name, lq_paths, gt_paths = self.sequences[index]
            lq_frames = []
            gt_frames = []
            expected_shape = (self.frame_height, self.frame_width)
            for p_lq, p_gt in zip(lq_paths, gt_paths):
                img_lq = cv2.imread(p_lq, cv2.IMREAD_GRAYSCALE)
                img_gt = cv2.imread(p_gt, cv2.IMREAD_GRAYSCALE)
                for img, path in ((img_lq, p_lq), (img_gt, p_gt)):
                    if img is None:
                        raise ValueError(f'Cannot decode SAR image: {path}')
                    if img.shape != expected_shape:
                        raise ValueError(f'Expected image shape {expected_shape}, got {img.shape}: {path}')
                if crop_height < self.frame_height:
                    img_lq = img_lq[crop_top:crop_top + crop_height, :]
                    img_gt = img_gt[crop_top:crop_top + crop_height, :]
                lq_frames.append(img2tensor(np.ascontiguousarray(img_lq[:, :, None]), bgr2rgb=False).div_(255.0))
                gt_frames.append(img2tensor(np.ascontiguousarray(img_gt[:, :, None]), bgr2rgb=False).div_(255.0))

            lq_seq = torch.stack(lq_frames, dim=0)  # [T, 1, H, W]
            gt_seq = torch.stack(gt_frames, dim=0)  # [T, 1, H, W]

        # 可选物理对称翻转增强（默认 false，零侵入既有配置）
        if self.phase == 'train' and (self.enable_sar_flip_aug or self.enable_range_flip):
            if self.deterministic_crop_seed is not None:
                aug_seed = (
                    int(self.deterministic_crop_seed) * 1000033 + self.epoch * 1013 + index * 17 + 7
                ) & 0xFFFFFFFFFFFFFFFF
                rng = random.Random(aug_seed)
            else:
                rng = random
            if self.enable_sar_flip_aug and rng.random() < 0.5:
                # 方位向水平镜像 + 同步帧倒序 (F_t <-> F_{8-t})，严格保持重叠对齐与孔径对称
                lq_seq = lq_seq.flip(dims=[0, -1]).contiguous()
                gt_seq = gt_seq.flip(dims=[0, -1]).contiguous()
            if self.enable_range_flip and rng.random() < 0.5:
                lq_seq = lq_seq.flip(dims=[-2]).contiguous()
                gt_seq = gt_seq.flip(dims=[-2]).contiguous()

        source_group = sequence_name.split('_rstart_')[0]

        item = {
            'lq_seq': lq_seq,
            'gt_seq': gt_seq,
            'token_quality': self.base_token_quality.clone(),
            'frame_ids': self.base_frame_ids.clone(),
            'crop_top': crop_top,
            'crop_height': crop_height,
            'sequence_name': sequence_name,
            'source_group': source_group,
            'lq_paths': lq_paths,
            'gt_paths': gt_paths,
        }
        if self.return_aperture_prior:
            from basicsr.losses.sar_loss import compute_synthetic_aperture_quality

            item['q_ap'] = compute_synthetic_aperture_quality(
                self.base_frame_ids.unsqueeze(0),
                width=self.frame_width,
                frame_width=self.frame_width,
                stride=self.frame_step,
                aperture_length=self.geom.aperture_length,
                valid_margin=self.geom.valid_margin,
                logic_length=self.geom.logic_length,
                h_intervals=self.geom.h_intervals,
            ).squeeze(0)
        return item

    def __len__(self):
        return len(self.sequences)
