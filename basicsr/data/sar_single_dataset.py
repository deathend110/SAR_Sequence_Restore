import json
import random
from pathlib import Path

import torch
import torch.utils.data as data
import cv2
import numpy as np

from basicsr.utils import img2tensor
from basicsr.utils.registry import DATASET_REGISTRY
from basicsr.utils.sar_geometry import resolve_sar_geometry

# -----------------------------------------
# one-bit SAR image restoration dataset

@DATASET_REGISTRY.register()
class SARSingleDataset(data.Dataset):
    """
    单帧 SAR 配对数据集：保留九帧序列归属和帧位置元数据。
    """

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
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

        self.enable_sar_flip_aug = bool(opt.get('enable_sar_flip_aug', False))
        self.enable_range_flip = bool(opt.get('enable_range_flip', False))
        self.return_aperture_prior = bool(opt.get('return_aperture_prior', False))
        self.crop_height = opt.get('crop_height')
        self.crop_width = opt.get('crop_width')

        if opt['phase'] == 'train':
            if self.crop_height is not None or self.crop_width is not None:
                self.crop_height = int(self.crop_height if self.crop_height is not None else self.frame_height)
                self.crop_width = int(self.crop_width if self.crop_width is not None else self.frame_width)
                if not (1 <= self.crop_height <= self.frame_height and 1 <= self.crop_width <= self.frame_width):
                    raise ValueError(
                        f'crop_height and crop_width must be within ({self.frame_height}, {self.frame_width}), '
                        f'got ({self.crop_height}, {self.crop_width}).'
                    )
                self.patch_size = None
            else:
                self.patch_size = opt['gt_size']
                max_patch = min(self.frame_height, self.frame_width)
                if type(self.patch_size) is not int or not 1 <= self.patch_size <= max_patch:
                    raise ValueError(f'gt_size must be an integer between 1 and {max_patch}.')
            if self.enable_sar_flip_aug:
                eff_w = self.crop_width if self.crop_width is not None else self.patch_size
                if eff_w != self.frame_width:
                    raise ValueError(
                        f'enable_sar_flip_aug requires full-width {self.frame_width}px input to preserve q_ap '
                        f'alignment, got width={eff_w}.'
                    )

        root_L = Path(opt['dataroot_lq'])
        root_H = Path(opt['dataroot_gt'])
        # 自动检测 .npy 零解码缓存模式（dataroot_lq/gt 指向 <tag>.npy，同目录需有 index.json）
        self._use_npy = root_L.suffix == '.npy' and root_H.suffix == '.npy'
        self._lq_npy_path = str(root_L) if self._use_npy else None
        self._gt_npy_path = str(root_H) if self._use_npy else None
        self._lq_mmap = None
        self._gt_mmap = None

        split_file = opt.get('split_file')
        if self._use_npy:
            for p in (root_L, root_H):
                if not p.is_file():
                    raise FileNotFoundError(f'Dataset .npy file not found: {p}')
            idx_path = root_H.parent / 'index.json'
            if not idx_path.is_file():
                raise FileNotFoundError(f'Missing index.json beside {root_H}')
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
            self.samples = []
            for sequence_name in sequence_names:
                if sequence_name not in name_to_idx:
                    raise KeyError(f'Sequence {sequence_name} missing in {idx_path}')
                seq_idx = name_to_idx[sequence_name]
                for frame_idx in range(self.num_frames):
                    self.samples.append((seq_idx, sequence_name, frame_idx))
        else:
            for root in (root_L, root_H):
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
                names_L = {path.name for path in root_L.iterdir() if path.is_dir()}
                names_H = {path.name for path in root_H.iterdir() if path.is_dir()}
                if names_L != names_H:
                    raise ValueError(
                        f'Sequence mismatch: missing in {root_H}: {sorted(names_L - names_H)}; '
                        f'missing in {root_L}: {sorted(names_H - names_L)}'
                    )
                sequence_names = sorted(names_L)

            # 每条 sequence 按 F0～F8 展开为独立单帧样本，保留原始顺序。
            self.samples = []
            for sequence_name in sequence_names:
                for root in (root_L, root_H):
                    sequence_dir = root / sequence_name
                    if not sequence_dir.is_dir():
                        raise FileNotFoundError(f'Sequence directory not found: {sequence_dir}')
                for frame_idx in range(self.num_frames):
                    filename = f'{frame_idx:03d}.png'
                    L_path = root_L / sequence_name / filename
                    H_path = root_H / sequence_name / filename
                    for path in (L_path, H_path):
                        if not path.is_file():
                            raise FileNotFoundError(f'Paired frame not found: {path}')
                    self.samples.append((str(L_path), str(H_path), sequence_name, frame_idx))

    def __getitem__(self, index):
        if self._use_npy:
            if self._lq_mmap is None:
                self._lq_mmap = np.load(self._lq_npy_path, mmap_mode='r')
                self._gt_mmap = np.load(self._gt_npy_path, mmap_mode='r')
            seq_idx, sequence_name, frame_idx = self.samples[index]
            img_L = np.array(self._lq_mmap[seq_idx, frame_idx], copy=True)
            img_H = np.array(self._gt_mmap[seq_idx, frame_idx], copy=True)
            L_path = f'{sequence_name}/{frame_idx:03d}.png'
            H_path = f'{sequence_name}/{frame_idx:03d}.png'
        else:
            L_path, H_path, sequence_name, frame_idx = self.samples[index]
            img_L = cv2.imread(L_path, cv2.IMREAD_GRAYSCALE)
            img_H = cv2.imread(H_path, cv2.IMREAD_GRAYSCALE)
            expected_shape = (self.frame_height, self.frame_width)
            for img, path in ((img_L, L_path), (img_H, H_path)):
                if img is None:
                    raise ValueError(f'Cannot decode SAR image: {path}')
                if img.shape != expected_shape:
                    raise ValueError(f'Expected image shape {expected_shape}, got {img.shape}: {path}')

        if self.opt['phase'] == 'train':
            if self.crop_height is not None and self.crop_width is not None:
                top = random.randint(0, self.frame_height - self.crop_height)
                left = random.randint(0, self.frame_width - self.crop_width)
                img_L = img_L[top:top + self.crop_height, left:left + self.crop_width]
                img_H = img_H[top:top + self.crop_height, left:left + self.crop_width]
            else:
                # LQ/GT 共用裁剪坐标，默认不做翻转或旋转，以保留 SAR 轴向。
                top = random.randint(0, self.frame_height - self.patch_size)
                left = random.randint(0, self.frame_width - self.patch_size)
                img_L = img_L[top:top + self.patch_size, left:left + self.patch_size]
                img_H = img_H[top:top + self.patch_size, left:left + self.patch_size]

            # 可选 2x 方位向水平镜像（仅全宽启用，同步将 frame_idx 映射为 T-1 - frame_idx）
            if self.enable_sar_flip_aug and random.random() < 0.5:
                img_L = img_L[:, ::-1]
                img_H = img_H[:, ::-1]
                frame_idx = (self.num_frames - 1) - frame_idx
            # 可选距离向垂直翻转（默认关闭，需经 Step 0 实证放行）
            if self.enable_range_flip and random.random() < 0.5:
                img_L = img_L[::-1, :]
                img_H = img_H[::-1, :]

        # metadata 用于测试时按 sequence 和帧序重组结果，默认行为保持完全不变。
        item = {
            'lq': img2tensor(np.ascontiguousarray(img_L[:, :, None]), bgr2rgb=False).div_(255),
            'gt': img2tensor(np.ascontiguousarray(img_H[:, :, None]), bgr2rgb=False).div_(255),
            'lq_path': L_path,
            'gt_path': H_path,
            'sequence_name': sequence_name,
            'frame_idx': frame_idx,
        }
        if self.return_aperture_prior:
            from basicsr.losses.sar_loss import compute_synthetic_aperture_quality

            fid_t = torch.tensor([[frame_idx]], dtype=torch.long)
            item['q_ap'] = compute_synthetic_aperture_quality(
                fid_t,
                width=img_L.shape[1],
                frame_width=self.frame_width,
                stride=self.frame_step,
                aperture_length=self.geom.aperture_length,
                valid_margin=self.geom.valid_margin,
                logic_length=self.geom.logic_length,
                h_intervals=self.geom.h_intervals,
            ).squeeze(0).squeeze(0)
        return item

    def __len__(self):
        return len(self.samples)
