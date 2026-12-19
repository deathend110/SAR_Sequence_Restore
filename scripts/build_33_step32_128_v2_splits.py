"""基于 docs/33_step32_128/splits/train.txt 生成严格像素无重叠（600px > 512px 缓冲隔离）的 train_sub / val_id 划分。"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

SRC_DIR = Path('docs/33_step32_128/splits')
OUT_DIR = Path('docs/33_step32_128_v2/splits')
# 各场景末尾划给 val_id 的行数（总计 277 序列，约 10.34%）；紧邻其前的 1 行作 600px 物理隔离缓冲丢弃
VAL_ID_ROWS_PER_SCENE = {
    'bangkok': 2,
    'city2_histeq': 2,
    'filed': 3,
    'port': 2,
    'suburb': 2,
}
MIN_RANGE_GAP_PX = 512  # 原始 seg512 帧高；相邻 rstart 步长 300，隔 1 行即 600 >= 512


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_lines = [l.strip() for l in (SRC_DIR / 'train.txt').read_text(encoding='utf-8').splitlines() if l.strip()]
    val_ood_lines = [l.strip() for l in (SRC_DIR / 'val.txt').read_text(encoding='utf-8').splitlines() if l.strip()]
    test_lines = [l.strip() for l in (SRC_DIR / 'test.txt').read_text(encoding='utf-8').splitlines() if l.strip()]

    by_scene_row: dict[str, dict[int, list[str]]] = defaultdict(lambda: defaultdict(list))
    for seq in train_lines:
        scene, rest = seq.split('_rstart_')
        rstart = int(rest.split('_cstart_')[0])
        by_scene_row[scene][rstart].append(seq)

    train_sub, val_id, buffer_rows = [], [], []
    scene_report = {}
    for scene, row_map in sorted(by_scene_row.items()):
        r_sorted = sorted(row_map.keys())
        n_val = VAL_ID_ROWS_PER_SCENE[scene]
        val_r = r_sorted[-n_val:]
        buf_r = [r_sorted[-(n_val + 1)]]
        trn_r = r_sorted[:-(n_val + 1)]
        gap = min(val_r) - max(trn_r)
        assert gap >= MIN_RANGE_GAP_PX, f'{scene}: gap={gap} < {MIN_RANGE_GAP_PX}'

        t_seqs = sorted(s for r in trn_r for s in row_map[r])
        b_seqs = sorted(s for r in buf_r for s in row_map[r])
        v_seqs = sorted(s for r in val_r for s in row_map[r])
        train_sub.extend(t_seqs)
        buffer_rows.extend(b_seqs)
        val_id.extend(v_seqs)
        scene_report[scene] = {
            'train_sub_seqs': len(t_seqs),
            'buffer_seqs': len(b_seqs),
            'val_id_seqs': len(v_seqs),
            'range_gap_px': gap,
        }

    # 硬断言五份集合两两零交集，严防 val/test 泄露
    sets = [set(train_sub), set(buffer_rows), set(val_id), set(val_ood_lines), set(test_lines)]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            assert sets[i].isdisjoint(sets[j]), f'Split overlap detected between {i} and {j}!'

    outputs = {
        'train_sub.txt': sorted(train_sub),
        'val_id.txt': sorted(val_id),
        'buffer_excluded.txt': sorted(buffer_rows),
        'val_ood.txt': val_ood_lines,
        'test.txt': test_lines,
    }
    hashes = {}
    for fname, seqs in outputs.items():
        p = OUT_DIR / fname
        p.write_text('\n'.join(seqs) + '\n', encoding='utf-8')
        hashes[fname] = sha256_file(p)

    manifest = {
        'split_scheme': 'v2: Pixel-disjoint range-buffered val_id (gap=600px>512px) + sar_figure val_ood + locked city1_histeq test',
        'counts': {k: len(v) for k, v in outputs.items()},
        'scenes': scene_report,
        'sha256': hashes,
    }
    (OUT_DIR / 'split_manifest_v2.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
