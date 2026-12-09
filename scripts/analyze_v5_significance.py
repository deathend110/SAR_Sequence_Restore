"""Step 7 统计显著性、3-Seed 汇总与 2D 空间块 Block Bootstrap 95% 置信区间分析脚本。

在 city1_histeq 484 条（22x22 空间网格）测试序列上计算：
1. APStat_v5_Best 与 V5_Blind 各自的 3-Seed (42 / 123 / 2026) 均值、标准差与极值；
2. APStat_v5_Best (3-Seed 均) 对比 V5_Blind (3-Seed 均)、V5_Single、UCAN_v31_Best (3-Seed 均)、
   HLR_v2、A_init 的逐序列配对双侧 t 检验、Wilcoxon 符号秩检验、胜率与
   2D 空间块 Block Bootstrap 95% CI（修正滑窗重叠空间相关性）。
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats


METRICS = [
    'raw_psnr_mean',
    'raw_ssim_mean',
    'raw_f4_psnr',
    'raw_f4_center_psnr',
    'fusion_psnr_mean',
    'fusion_f4_psnr',
]


def load_per_seq_csv(path: Path) -> dict[str, dict[str, float]]:
    rows: dict[str, dict[str, float]] = {}
    with path.open('r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row['sequence_name'].strip()
            rows[name] = {k: float(row[k]) for k in METRICS if k in row}
    return rows


def load_summary_metrics(path: Path) -> dict[str, float]:
    d = json.loads(path.read_text(encoding='utf-8'))
    r = d['variants']['raw']
    f = d['variants']['fusion']
    return {
        'nine_frame_psnr': float(r['nine_frame_psnr']),
        'nine_frame_ssim': float(r['nine_frame_ssim']),
        'fusion_nine_frame_psnr': float(f['nine_frame_psnr']),
        'fusion_nine_frame_ssim': float(f['nine_frame_ssim']),
        'f4_psnr': float(r['f4_psnr']),
        'f4_ssim': float(r['f4_ssim']),
        'fusion_f4_psnr': float(f['f4_psnr']),
        'f4_center_psnr': float(r['f4_center_psnr']),
        'f4_center_ssim': float(r['f4_center_ssim']),
        'ground_s4_7_psnr': float(r['ground_s4_7_psnr']),
        'v_valley_depth': float(r['v_valley_depth']),
        'peak_err': float(r['scatter_roi']['peak_err']),
        'false_bright': float(r['scatter_roi']['false_bright']),
        'mad': float(d['overlap_consistency_mad']['raw']),
    }


def aggregate_seeds(per_seed: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    keys = list(next(iter(per_seed.values())).keys())
    agg: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = np.array([per_seed[s][k] for s in per_seed], dtype=np.float64)
        agg[k] = {
            'mean': float(np.mean(vals)),
            'std_ddof1': float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            'std_ddof0': float(np.std(vals, ddof=0)),
            'min': float(np.min(vals)),
            'max': float(np.max(vals)),
        }
    return agg


def build_spatial_blocks(seq_names: list[str], block_r: int = 4, block_c: int = 4) -> list[np.ndarray]:
    """按 (rstart, cstart) 在 22x22 空间网格上划分不重叠 2D 空间宏块，用于 Block Bootstrap。"""
    coords = []
    rs_set, cs_set = set(), set()
    for name in seq_names:
        m = re.search(r'rstart_(\d+)_cstart_(\d+)', name)
        if not m:
            raise ValueError(f'Cannot parse spatial coords from {name}')
        r, c = int(m.group(1)), int(m.group(2))
        coords.append((r, c))
        rs_set.add(r)
        cs_set.add(c)
    r_map = {v: i for i, v in enumerate(sorted(rs_set))}
    c_map = {v: i for i, v in enumerate(sorted(cs_set))}

    block_dict: dict[tuple[int, int], list[int]] = {}
    for idx, (r, c) in enumerate(coords):
        b_id = (r_map[r] // block_r, c_map[c] // block_c)
        block_dict.setdefault(b_id, []).append(idx)
    return [np.array(idxs, dtype=np.int64) for _, idxs in sorted(block_dict.items())]


def block_bootstrap_ci(
    diffs: np.ndarray,
    blocks: list[np.ndarray],
    n_resamples: int = 10000,
    seed: int = 2026,
) -> dict[str, float]:
    """按空间宏块有放回重采样，按块内样本数精确加权计算均值分布的 95% 百分位置信区间。"""
    rng = np.random.default_rng(seed)
    n_blocks = len(blocks)
    block_sums = np.array([float(diffs[b].sum()) for b in blocks], dtype=np.float64)
    block_sizes = np.array([len(b) for b in blocks], dtype=np.float64)

    draw = rng.integers(0, n_blocks, size=(n_resamples, n_blocks))
    boot_means = block_sums[draw].sum(axis=1) / block_sizes[draw].sum(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    # 双侧非参数 bootstrap p-value 近似
    p_le_zero = float(np.mean(boot_means <= 0.0))
    p_ge_zero = float(np.mean(boot_means >= 0.0))
    boot_p_two_sided = float(min(1.0, 2.0 * min(p_le_zero, p_ge_zero)))
    return {
        'num_blocks': int(n_blocks),
        'n_resamples': int(n_resamples),
        'boot_mean': float(np.mean(boot_means)),
        'boot_se': float(np.std(boot_means, ddof=1)),
        'ci95_low': float(ci_lo),
        'ci95_high': float(ci_hi),
        'strictly_positive': bool(ci_lo > 0.0),
        'boot_p_two_sided': boot_p_two_sided,
    }


def paired_compare(
    target_per_seed: dict[str, dict[str, dict[str, float]]],
    baseline_rows: dict[str, dict[str, float]],
    seq_names: list[str],
    blocks_4x4: list[np.ndarray],
    blocks_2x4: list[np.ndarray],
) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for metric in METRICS:
        if any(metric not in baseline_rows[s] for s in seq_names):
            continue
        base_vec = np.array([baseline_rows[s][metric] for s in seq_names], dtype=np.float64)
        seed_vecs = {
            sd: np.array([target_per_seed[sd][s][metric] for s in seq_names], dtype=np.float64)
            for sd in target_per_seed
        }
        avg_vec = np.mean(np.stack(list(seed_vecs.values()), axis=0), axis=0)
        diff = avg_vec - base_vec

        t_stat, t_p = stats.ttest_rel(avg_vec, base_vec)
        try:
            w_stat, w_p = stats.wilcoxon(diff)
        except ValueError:
            w_stat, w_p = 0.0, 1.0

        per_seed_stats = {}
        for sd, vec in seed_vecs.items():
            d_sd = vec - base_vec
            _, tp_sd = stats.ttest_rel(vec, base_vec)
            try:
                _, wp_sd = stats.wilcoxon(d_sd)
            except ValueError:
                wp_sd = 1.0
            per_seed_stats[sd] = {
                'mean_diff': float(np.mean(d_sd)),
                'win_rate': float(np.mean(d_sd > 0.0)),
                't_p': float(tp_sd),
                'wilcoxon_p': float(wp_sd),
                'block_bootstrap_4x4': block_bootstrap_ci(d_sd, blocks_4x4),
            }

        out[metric] = {
            'n_sequences': len(seq_names),
            'mean_diff_3seed_avg': float(np.mean(diff)),
            'std_diff_3seed_avg': float(np.std(diff, ddof=1)),
            'win_rate_3seed_avg': float(np.mean(diff > 0.0)),
            'paired_ttest_t': float(t_stat),
            'paired_ttest_p': float(t_p),
            'wilcoxon_stat': float(w_stat),
            'wilcoxon_p': float(w_p),
            'block_bootstrap_4x4': block_bootstrap_ci(diff, blocks_4x4),
            'block_bootstrap_2x4': block_bootstrap_ci(diff, blocks_2x4),
            'per_seed': per_seed_stats,
        }
    return out


def average_csvs(paths: list[Path]) -> dict[str, dict[str, float]]:
    loaded = [load_per_seq_csv(p) for p in paths]
    names = sorted(loaded[0].keys())
    avg: dict[str, dict[str, float]] = {}
    for n in names:
        avg[n] = {}
        for m in METRICS:
            if all(m in d[n] for d in loaded):
                avg[n][m] = float(np.mean([d[n][m] for d in loaded]))
    return avg


def main() -> None:
    best_dirs = {
        '42': Path('docs/SAR_v5/results_v5/step4_s1_scenestat_s42_test/normal'),
        '123': Path('docs/SAR_v5/results_v5/step7_best_s123_test/normal'),
        '2026': Path('docs/SAR_v5/results_v5/step7_best_s2026_test/normal'),
    }
    best_iso_dirs = {
        '42': Path('docs/SAR_v5/results_v5/step4_s1_scenestat_s42_test/isolate_f4'),
        '123': Path('docs/SAR_v5/results_v5/step7_best_s123_test/isolate_f4'),
        '2026': Path('docs/SAR_v5/results_v5/step7_best_s2026_test/isolate_f4'),
    }
    blind_dirs = {
        '42': Path('docs/SAR_v5/results_v5/step3_v5blind_s42_test'),
        '123': Path('docs/SAR_v5/results_v5/step7_v5blind_s123_test/normal'),
        '2026': Path('docs/SAR_v5/results_v5/step7_v5blind_s2026_test/normal'),
    }

    best_per_seed_summary = {sd: load_summary_metrics(d / 'summary.json') for sd, d in best_dirs.items()}
    best_iso_per_seed_summary = {sd: load_summary_metrics(d / 'summary.json') for sd, d in best_iso_dirs.items()}
    blind_per_seed_summary = {sd: load_summary_metrics(d / 'summary.json') for sd, d in blind_dirs.items()}

    best_per_seed_csv = {sd: load_per_seq_csv(d / 'metrics_per_sequence.csv') for sd, d in best_dirs.items()}
    blind_avg_csv = average_csvs([d / 'metrics_per_sequence.csv' for d in blind_dirs.values()])
    v31_avg_csv = average_csvs([
        Path('docs/UCAN_exp3/results_v3_1/v31_e2_wdsr_s42_test/normal/metrics_per_sequence.csv'),
        Path('docs/UCAN_exp3/results_v3_1/v31_e2_wdsr_s123_test/normal/metrics_per_sequence.csv'),
        Path('docs/UCAN_exp3/results_v3_1/v31_e2_wdsr_s2026_test/normal/metrics_per_sequence.csv'),
    ])

    baselines = {
        'V5_Blind_3seed_avg': blind_avg_csv,
        'V5_Single_80k_s42': load_per_seq_csv(Path('docs/SAR_v5/results_v5/step2_v5single_80k_s42_test/metrics_per_sequence.csv')),
        'UCAN_v31_Best_3seed_avg': v31_avg_csv,
        'HLR_v2_s42': load_per_seq_csv(Path('docs/UCAN_exp2/results/v2_step3_hlr_v2_s42/test_best/metrics_per_sequence.csv')),
        'A_init_s42': load_per_seq_csv(Path('docs/UCAN_exp1/results/stage2_a_init/test_best/metrics_per_sequence.csv')),
    }

    seq_names = sorted(best_per_seed_csv['42'].keys())
    assert len(seq_names) == 484, f'Expected 484 test sequences, got {len(seq_names)}'
    blocks_4x4 = build_spatial_blocks(seq_names, block_r=4, block_c=4)
    blocks_2x4 = build_spatial_blocks(seq_names, block_r=2, block_c=4)

    result = {
        'model': 'APStat_v5_Best (S1_SceneStat)',
        'seeds': [42, 123, 2026],
        'spatial_block_bootstrap': {
            'grid': '22x22 (484 sequences)',
            'primary_block_shape': '4x4 (36 spatial blocks)',
            'sensitivity_block_shape': '2x4 (66 spatial blocks)',
            'n_resamples': 10000,
        },
        'apstat_v5_best': {
            'per_seed_summary': best_per_seed_summary,
            'three_seed_aggregate': aggregate_seeds(best_per_seed_summary),
            'isolate_f4_per_seed': best_iso_per_seed_summary,
            'isolate_f4_aggregate': aggregate_seeds(best_iso_per_seed_summary),
        },
        'v5_blind': {
            'per_seed_summary': blind_per_seed_summary,
            'three_seed_aggregate': aggregate_seeds(blind_per_seed_summary),
        },
        'paired_significance_484seq': {
            name: paired_compare(best_per_seed_csv, rows, seq_names, blocks_4x4, blocks_2x4)
            for name, rows in baselines.items()
        },
    }

    out_path = Path('docs/SAR_v5/results_v5/step7_3seed_significance.json')
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Saved Step 7 statistical analysis to {out_path}')
    for b_name in baselines:
        f4 = result['paired_significance_484seq'][b_name]['raw_f4_psnr']
        m9 = result['paired_significance_484seq'][b_name]['raw_psnr_mean']
        ci_f4 = f4['block_bootstrap_4x4']
        ci_9 = m9['block_bootstrap_4x4']
        print(
            f'vs {b_name:24s} | 9f={m9["mean_diff_3seed_avg"]:+.4f} '
            f'CI95=[{ci_9["ci95_low"]:+.4f}, {ci_9["ci95_high"]:+.4f}] (win={m9["win_rate_3seed_avg"]*100:.1f}%) | '
            f'F4={f4["mean_diff_3seed_avg"]:+.4f} '
            f'CI95=[{ci_f4["ci95_low"]:+.4f}, {ci_f4["ci95_high"]:+.4f}] (win={f4["win_rate_3seed_avg"]*100:.1f}%)'
        )


if __name__ == '__main__':
    main()
