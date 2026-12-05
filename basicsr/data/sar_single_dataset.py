import random
from pathlib import Path

import torch
import torch.utils.data as data
import cv2
import numpy as np

from basicsr.utils import img2tensor
from basicsr.utils.registry import DATASET_REGISTRY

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
        self.enable_sar_flip_aug = bool(opt.get('enable_sar_flip_aug', False))
        self.enable_range_flip = bool(opt.get('enable_range_flip', False))
        self.return_aperture_prior = bool(opt.get('return_aperture_prior', False))
        self.crop_height = opt.get('crop_height')
        self.crop_width = opt.get('crop_width')

        if opt['phase'] == 'train':
            if self.crop_height is not None or self.crop_width is not None:
                self.crop_height = int(self.crop_height if self.crop_height is not None else 512)
                self.crop_width = int(self.crop_width if self.crop_width is not None else 512)
                if not (1 <= self.crop_height <= 512 and 1 <= self.crop_width <= 512):
                    raise ValueError(
                        f'crop_height and crop_width must be in [1, 512], got ({self.crop_height}, {self.crop_width}).'
                    )
                self.patch_size = None
            else:
                self.patch_size = opt['gt_size']
                if type(self.patch_size) is not int or not 1 <= self.patch_size <= 512:
                    raise ValueError('gt_size must be an integer between 1 and 512.')
            if self.enable_sar_flip_aug:
                eff_w = self.crop_width if self.crop_width is not None else self.patch_size
                if eff_w != 512:
                    raise ValueError(
                        f'enable_sar_flip_aug requires full-width 512px input to preserve q_ap alignment, got width={eff_w}.'
                    )

        root_L = Path(opt['dataroot_lq'])
        root_H = Path(opt['dataroot_gt'])
        for root in (root_L, root_H):
            if not root.is_dir():
                raise FileNotFoundError(f'Dataset directory not found: {root}')

        split_file = opt.get('split_file')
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
            for frame_idx in range(9):
                filename = f'{frame_idx:03d}.png'
                L_path = root_L / sequence_name / filename
                H_path = root_H / sequence_name / filename
                for path in (L_path, H_path):
                    if not path.is_file():
                        raise FileNotFoundError(f'Paired frame not found: {path}')
                self.samples.append((str(L_path), str(H_path), sequence_name, frame_idx))

    def __getitem__(self, index):
        L_path, H_path, sequence_name, frame_idx = self.samples[index]
        img_L = cv2.imread(L_path, cv2.IMREAD_GRAYSCALE)
        img_H = cv2.imread(H_path, cv2.IMREAD_GRAYSCALE)
        for img, path in ((img_L, L_path), (img_H, H_path)):
            if img is None:
                raise ValueError(f'Cannot decode SAR image: {path}')
            if img.shape != (512, 512):
                raise ValueError(f'Expected image shape (512, 512), got {img.shape}: {path}')

        if self.opt['phase'] == 'train':
            if self.crop_height is not None and self.crop_width is not None:
                top = random.randint(0, 512 - self.crop_height)
                left = random.randint(0, 512 - self.crop_width)
                img_L = img_L[top:top + self.crop_height, left:left + self.crop_width]
                img_H = img_H[top:top + self.crop_height, left:left + self.crop_width]
            else:
                # LQ/GT 共用裁剪坐标，默认不做翻转或旋转，以保留 SAR 轴向。
                top = random.randint(0, 512 - self.patch_size)
                left = random.randint(0, 512 - self.patch_size)
                img_L = img_L[top:top + self.patch_size, left:left + self.patch_size]
                img_H = img_H[top:top + self.patch_size, left:left + self.patch_size]

            # 可选 2x 方位向水平镜像（仅全宽 512 启用，同步将 frame_idx 映射为 8 - frame_idx）
            if self.enable_sar_flip_aug and random.random() < 0.5:
                img_L = img_L[:, ::-1]
                img_H = img_H[:, ::-1]
                frame_idx = 8 - frame_idx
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
            item['q_ap'] = compute_synthetic_aperture_quality(fid_t, width=img_L.shape[1]).squeeze(0).squeeze(0)
        return item

    def __len__(self):
        return len(self.samples)
