"""从共享 GT（目录或 GT.tar.gz 压缩包）生成 33_step32_128 的场景独立划分与几何 Manifest。

划分口径严格延续原 scene_split_v1：
- Train: bangkok, city2_histeq, filed, port, suburb（5 场景）
- Val:   sar_figure（1 场景）
- Test:  city1_histeq（1 场景）
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from collections import defaultdict
from pathlib import Path

SCENE_SPLIT = {
    'train': ['bangkok', 'city2_histeq', 'filed', 'port', 'suburb'],
    'val': ['sar_figure'],
    'test': ['city1_histeq'],
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _scan_from_tar(gt_tar: Path, num_frames: int) -> list[str]:
    """无需解压，直接流式扫描 GT.tar.gz 校验全部序列及 000..{T-1}.png 完整性。"""
    expected_files = {f'{t:03d}.png' for t in range(num_frames)}
    seq_frames: dict[str, set[str]] = defaultdict(set)
    with tarfile.open(gt_tar, 'r:gz') as tf:
        for member in tf:
            if not member.isfile():
                continue
            parts = Path(member.name).parts
            # 兼容 GT/<seq>/000.png 或 <seq>/000.png 两种压缩层级
            if len(parts) >= 2 and parts[-1].endswith('.png'):
                seq_name = parts[-2]
                seq_frames[seq_name].add(parts[-1])

    missing_report = []
    for seq_name, files in sorted(seq_frames.items()):
        if not expected_files.issubset(files):
            missing = sorted(expected_files - files)
            missing_report.append(f'{seq_name}: missing {missing[:5]}')
    if missing_report:
        raise ValueError(f'Incomplete sequences in {gt_tar}: ' + '; '.join(missing_report[:5]))
    return sorted(seq_frames.keys())


def _scan_from_dir(gt_dir: Path, num_frames: int) -> list[str]:
    """扫描已解压的 GT 目录并校验全部帧完整存在。"""
    seq_names = sorted(p.name for p in gt_dir.iterdir() if p.is_dir())
    for seq_name in seq_names:
        for t in range(num_frames):
            p = gt_dir / seq_name / f'{t:03d}.png'
            if not p.is_file():
                raise FileNotFoundError(f'Missing frame: {p}')
    return seq_names


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--gt-source',
        default='/data/home/dg007034/dataset_range_2dsft_seg512_step32_stride480_128x128/GT.tar.gz',
        help='共享 GT 目录路径或 GT.tar.gz 压缩包路径',
    )
    parser.add_argument('--out-dir', default='docs/33_step32_128/splits')
    parser.add_argument('--num-frames', type=int, default=33)
    args = parser.parse_args()

    gt_source = Path(args.gt_source)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if gt_source.is_dir():
        all_seqs = _scan_from_dir(gt_source, args.num_frames)
    elif gt_source.is_file():
        all_seqs = _scan_from_tar(gt_source, args.num_frames)
    else:
        raise FileNotFoundError(f'GT source not found: {gt_source}')

    by_scene: dict[str, list[str]] = defaultdict(list)
    for name in all_seqs:
        scene = name.split('_rstart_')[0]
        by_scene[scene].append(name)

    expected_scenes = set(SCENE_SPLIT['train'] + SCENE_SPLIT['val'] + SCENE_SPLIT['test'])
    if set(by_scene.keys()) != expected_scenes:
        raise ValueError(f'Scene mismatch: found {sorted(by_scene.keys())}, expected {sorted(expected_scenes)}')

    split_stats = {}
    hashes = {}
    seen: set[str] = set()
    for split_name, scenes in SCENE_SPLIT.items():
        seq_list = sorted(seq for s in scenes for seq in by_scene[s])
        if seen & set(seq_list):
            raise ValueError(f'Overlap detected in split: {split_name}')
        seen.update(seq_list)

        out_file = out_dir / f'{split_name}.txt'
        out_file.write_text('\n'.join(seq_list) + '\n', encoding='utf-8')
        hashes[f'{split_name}.txt'] = sha256_file(out_file)
        split_stats[split_name] = {
            'scenes': {s: len(by_scene[s]) for s in scenes},
            'num_sequences': len(seq_list),
            'num_frames': len(seq_list) * args.num_frames,
            'ratio': round(len(seq_list) / len(all_seqs), 6),
        }

    manifest = {
        'geometry_tag': '33_step32_128',
        'split_scheme': 'Scheme A: Scene-disjoint independent split (aligned with scene_split_v1)',
        'gt_source': str(gt_source),
        'geometry': {
            'num_frames': args.num_frames,
            'frame_height': 128,
            'frame_width': 128,
            'frame_step': 8,
            'grid_w': 16,
            'logic_length': 384,
            'valid_margin': 86.0,
            'aperture_length': 150.0,
            'h_intervals': [[0, 128], [256, 384]],
            'center_frame': (args.num_frames - 1) // 2,
        },
        'total_sequences': len(all_seqs),
        'total_frames': len(all_seqs) * args.num_frames,
        'splits': split_stats,
        'sha256': hashes,
    }
    manifest_path = out_dir / 'split_manifest.json'
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote splits and manifest to {out_dir}: total={len(all_seqs)} seqs ({len(all_seqs) * args.num_frames} frames)')
    for k, v in split_stats.items():
        print(f'  {k}: {v["num_sequences"]} seqs ({v["num_frames"]} frames, {v["ratio"]*100:.2f}%)')


if __name__ == '__main__':
    main()
