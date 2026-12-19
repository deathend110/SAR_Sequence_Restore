"""从 .tar.gz 直接流式多核解码为连续 uint8 .npy 内存映射缓存（不落地 76 万小 PNG 文件）。"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ARCHIVE_ROOT = Path('/data/cjz/dataset_range_2dsft_seg512_step32_stride480_128x128_archives')
REGISTRY_PATH = Path('docs/33_step32_128/dataset_registry.json')
NUM_FRAMES = 33
IMG_H, IMG_W = 128, 128


def _decode_chunk(items: list[tuple[int, int, bytes]]) -> list[tuple[int, int, np.ndarray]]:
    out = []
    for s_idx, f_idx, raw in items:
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is None or img.shape != (IMG_H, IMG_W):
            raise ValueError(f'Bad PNG decode at seq={s_idx} frame={f_idx}: shape={None if img is None else img.shape}')
        out.append((s_idx, f_idx, img))
    return out


def load_all_sequence_names() -> list[str]:
    names = []
    for sp in ('train.txt', 'val.txt', 'test.txt'):
        names.extend(
            l.strip() for l in (Path('docs/33_step32_128/splits') / sp).read_text(encoding='utf-8').splitlines() if l.strip()
        )
    names = sorted(set(names))
    assert len(names) == 3301, f'Expected 3301 sequences, got {len(names)}'
    return names


def pack_one_archive(tar_path: Path, out_npy: Path, name_to_idx: dict[str, int], workers: int = 16) -> None:
    if out_npy.is_file():
        arr = np.load(out_npy, mmap_mode='r')
        if arr.shape == (len(name_to_idx), NUM_FRAMES, IMG_H, IMG_W) and arr.dtype == np.uint8:
            print(f'[SKIP] Already valid: {out_npy}', flush=True)
            return

    t0 = time.perf_counter()
    tmp_npy = out_npy.with_suffix('.tmp.npy')
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    mm = np.lib.format.open_memmap(tmp_npy, mode='w+', dtype=np.uint8, shape=(len(name_to_idx), NUM_FRAMES, IMG_H, IMG_W))
    seen = np.zeros((len(name_to_idx), NUM_FRAMES), dtype=np.bool_)

    batch: list[tuple[int, int, bytes]] = []
    BATCH_LIMIT = 4096

    def _flush(pool: ProcessPoolExecutor, buf: list[tuple[int, int, bytes]]) -> None:
        if not buf:
            return
        step = max(1, (len(buf) + workers - 1) // workers)
        chunks = [buf[i:i + step] for i in range(0, len(buf), step)]
        for res in pool.map(_decode_chunk, chunks):
            for s_idx, f_idx, img in res:
                mm[s_idx, f_idx] = img
                seen[s_idx, f_idx] = True

    with ProcessPoolExecutor(max_workers=workers) as pool, tarfile.open(tar_path, 'r:gz') as tf:
        for member in tf:
            if not member.isfile() or not member.name.endswith('.png'):
                continue
            parts = Path(member.name).parts
            seq_name = parts[-2]
            if seq_name not in name_to_idx:
                continue
            f_idx = int(parts[-1].split('.')[0])
            f_obj = tf.extractfile(member)
            assert f_obj is not None
            batch.append((name_to_idx[seq_name], f_idx, f_obj.read()))
            if len(batch) >= BATCH_LIMIT:
                _flush(pool, batch)
                batch.clear()
        _flush(pool, batch)

    mm.flush()
    del mm
    missing = int((~seen).sum())
    if missing != 0:
        tmp_npy.unlink(missing_ok=True)
        raise RuntimeError(f'Incomplete archive {tar_path.name}: missing {missing} frames!')
    tmp_npy.replace(out_npy)
    print(f'[OK] Packed {tar_path.name} -> {out_npy} ({out_npy.stat().st_size / 1024**3:.2f} GiB) in {time.perf_counter() - t0:.1f}s', flush=True)


def verify_random_frames(tar_path: Path, npy_path: Path, name_to_idx: dict[str, int], num_samples: int = 20) -> int:
    """随机抽检若干帧与原 tar.gz 内 PNG 逐像素对比，返回最大绝对误差。"""
    arr = np.load(npy_path, mmap_mode='r')
    rng = random.Random(42)
    chosen_keys = set(rng.sample(list(name_to_idx.keys()), min(num_samples, len(name_to_idx))))
    max_diff = 0
    checked = 0
    with tarfile.open(tar_path, 'r:gz') as tf:
        for member in tf:
            if not member.isfile() or not member.name.endswith('.png'):
                continue
            parts = Path(member.name).parts
            seq_name = parts[-2]
            if seq_name not in chosen_keys:
                continue
            f_idx = int(parts[-1].split('.')[0])
            if f_idx != (checked % NUM_FRAMES):
                continue
            f_obj = tf.extractfile(member)
            assert f_obj is not None
            png = cv2.imdecode(np.frombuffer(f_obj.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
            diff = int(np.max(np.abs(png.astype(np.int32) - arr[name_to_idx[seq_name], f_idx].astype(np.int32))))
            max_diff = max(max_diff, diff)
            checked += 1
            chosen_keys.discard(seq_name)
            if not chosen_keys or checked >= num_samples:
                break
    assert checked > 0, f'No frames verified for {tar_path.name}'
    print(f'[VERIFY] {npy_path.name}: checked={checked} frames, max_abs_diff={max_diff}', flush=True)
    return max_diff


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-root', default=str(ARCHIVE_ROOT))
    parser.add_argument('--shm-dir', default='/dev/shm/sar33_npy_cache')
    parser.add_argument('--nvme-backup-dir', default='/var/tmp/cjz_sar33_npy_cache')
    parser.add_argument('--tags', default='all', help='all 或逗号分隔的 tag（含 GT）')
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--verify', action='store_true', help='打包后随机抽检 20 帧逐像素核验')
    args = parser.parse_args()

    seq_names = load_all_sequence_names()
    name_to_idx = {n: i for i, n in enumerate(seq_names)}
    registry = json.loads(REGISTRY_PATH.read_text(encoding='utf-8'))

    archive_root = Path(args.archive_root)
    shm_dir = Path(args.shm_dir)
    nvme_dir = Path(args.nvme_backup_dir) if args.nvme_backup_dir else None
    shm_dir.mkdir(parents=True, exist_ok=True)

    meta = {'sequence_names': seq_names, 'num_frames': NUM_FRAMES, 'height': IMG_H, 'width': IMG_W, 'dtype': 'uint8'}
    (shm_dir / 'index.json').write_text(json.dumps(meta, ensure_ascii=False), encoding='utf-8')

    jobs = [('GT', archive_root / 'GT.tar.gz')]
    sel = list(registry.keys()) if args.tags == 'all' else [t.strip() for t in args.tags.split(',') if t.strip() and t.strip() != 'GT']
    for tag in sel:
        jobs.append((tag, archive_root / registry[tag]['archive_found']))

    for tag, tar_path in jobs:
        shm_npy = shm_dir / f'{tag}.npy'
        if nvme_dir and (nvme_dir / f'{tag}.npy').is_file() and not shm_npy.is_file():
            print(f'[RESTORE] Copying {tag}.npy from NVMe backup -> /dev/shm ...', flush=True)
            shutil.copy2(nvme_dir / f'{tag}.npy', shm_npy)
        else:
            pack_one_archive(tar_path, shm_npy, name_to_idx, workers=args.workers)
            if nvme_dir:
                nvme_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(shm_dir / 'index.json', nvme_dir / 'index.json')
                if not (nvme_dir / f'{tag}.npy').is_file():
                    t_cp = time.perf_counter()
                    shutil.copy2(shm_npy, nvme_dir / f'{tag}.npy')
                    print(f'[BACKUP] Copied {tag}.npy -> {nvme_dir} in {time.perf_counter() - t_cp:.1f}s', flush=True)
        if args.verify:
            max_diff = verify_random_frames(tar_path, shm_npy, name_to_idx, num_samples=20 if tag in ('GT', 'qh2p5_ql1p5') else 5)
            assert max_diff == 0, f'Pixel mismatch in {tag}: max_abs_diff={max_diff}'


if __name__ == '__main__':
    main()
