"""33x128x128 v2 统一高分辨率绘图与 Markdown 报告生成脚本。

输出：
1. Phase 2 消融模式：渐进解冻三档（Exp-0/1/2/3）逐帧 PSNR/SSIM、物理 12 条带与消融汇总表；
2. Phase 4 全矩阵模式：三组（avg Q=2.0/2.5/3.0）6 套 × 3 模型主表、逐帧曲线、物理地面带落差对比、
   PSNR & SSIM Gap Closure 趋势图与最终报告 docs/33_step32_128_v2/final_report_all3groups.md。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

MODEL_SPECS = [
    ('00_LQ', '#7f8c8d'),
    ('01_A_init', '#2980b9'),
    ('02_V5_Single', '#e67e22'),
    ('04_V31_v2', '#c0392b'),
    ('05_Restormer', '#27ae60'),
    ('06_BasicVSRPP', '#8e44ad'),
]
GC_MODEL_SPECS = [spec for spec in MODEL_SPECS if spec[0] != '00_LQ']


def _plot_ablation(summary: dict, out_dir: Path, split: str) -> None:
    tags = [t for t in summary.get('tags', []) if t in summary['results'] and split in summary['results'][t]]
    for tag in tags:
        res = summary['results'][tag][split]
        frames = np.arange(33)
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), dpi=180)
        for k, v in res.items():
            if not isinstance(v, dict) or 'raw' not in v:
                continue
            r = v['raw']
            axes[0].plot(frames, r['f0_f32_psnr_mean'], label=k, linewidth=1.8)
            axes[1].plot(frames, r['f0_f32_ssim_mean'], label=k, linewidth=1.8)
        for ax, yl in zip(axes, ('PSNR (dB)', 'SSIM')):
            ax.axvspan(12, 20, color='#f2d7d5', alpha=0.35, label='L_core (F12..20)')
            ax.set_xlabel('Frame Index')
            ax.set_ylabel(yl)
            ax.grid(True, linestyle='--', alpha=0.4)
            ax.legend(fontsize=8)
        axes[0].set_title(f'{tag} ({split}) Per-Frame PSNR')
        axes[1].set_title(f'{tag} ({split}) Per-Frame SSIM')
        fig.tight_layout()
        fname = f'ablation_per_frame_{split}.png' if tag == 'qh2p5_ql1p5' else f'ablation_{tag}_per_frame_{split}.png'
        fig.savefig(out_dir / fname)
        plt.close(fig)


def _plot_matrix_curves(summary: dict, out_dir: Path, split: str) -> None:
    pairs = [
        ('qh2p5_ql1p5', 'q2', 'Group A (avg Q=2.0)'),
        ('qh3_ql2', 'q2p5', 'Group B (avg Q=2.5)'),
        ('qh4_ql2', 'q3', 'Group C (avg Q=3.0)'),
    ]
    present = [(h, f, g) for h, f, g in pairs if h in summary['results'] and f in summary['results']]
    if not present:
        return
    frames = np.arange(33)
    fig, axes = plt.subplots(len(present), 2, figsize=(13, 4.0 * len(present)), dpi=180, squeeze=False)
    for row, (h_tag, f_tag, gname) in enumerate(present):
        rh = summary['results'][h_tag].get(split, {})
        rf = summary['results'][f_tag].get(split, {})
        for tag, rdict, ls in [(h_tag, rh, '-'), (f_tag, rf, '--')]:
            for mk, col in MODEL_SPECS:
                if mk not in rdict:
                    continue
                r = rdict[mk]['raw']
                axes[row, 0].plot(frames, r['f0_f32_psnr_mean'], linestyle=ls, color=col, linewidth=1.6, label=f'{tag}:{mk}')
                axes[row, 1].plot(frames, r['f0_f32_ssim_mean'], linestyle=ls, color=col, linewidth=1.6, label=f'{tag}:{mk}')
        for col_i, yl in enumerate(('PSNR (dB)', 'SSIM')):
            ax = axes[row, col_i]
            ax.axvspan(12, 20, color='#f2d7d5', alpha=0.25)
            ax.set_xlabel('Frame Index')
            ax.set_ylabel(yl)
            ax.grid(True, linestyle='--', alpha=0.4)
            ax.legend(fontsize=7, ncol=2)
        axes[row, 0].set_title(f'{gname} ({split}) PSNR')
        axes[row, 1].set_title(f'{gname} ({split}) SSIM')
    fig.tight_layout()
    fig.savefig(out_dir / f'all3groups_per_frame_{split}.png')
    plt.close(fig)

    # Gap Closure 趋势图
    gc = summary.get('gap_closures', {})
    gkeys = [g for g in ('GroupA_avg2p0', 'GroupB_avg2p5', 'GroupC_avg3p0') if g in gc and split in gc[g]]
    if gkeys:
        xs = np.arange(len(gkeys))
        xlabels = {'GroupA_avg2p0': 'avg Q=2.0', 'GroupB_avg2p5': 'avg Q=2.5', 'GroupC_avg3p0': 'avg Q=3.0'}
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=180)
        for mk, col in GC_MODEL_SPECS:
            vals_p = [gc[g][split].get(mk, {}).get('l_core_psnr_gc_pct') for g in gkeys]
            vals_s = [gc[g][split].get(mk, {}).get('l_core_ssim_gc_pct') for g in gkeys]
            if all(v is not None for v in vals_p):
                axes[0].plot(xs, vals_p, marker='o', color=col, linewidth=2.0, label=mk)
            if all(v is not None for v in vals_s):
                axes[1].plot(xs, vals_s, marker='o', color=col, linewidth=2.0, label=mk)
        for ax, title in zip(axes, (f'L_core PSNR Gap Closure ({split})', f'L_core SSIM Gap Closure ({split})')):
            ax.axhline(0.0, color='black', linestyle=':', linewidth=1.0)
            ax.set_xticks(xs)
            ax.set_xticklabels([xlabels[g] for g in gkeys])
            ax.set_ylabel('Gap Closure (%)')
            ax.set_title(title)
            ax.grid(True, linestyle='--', alpha=0.4)
            ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f'all3groups_gap_closure_{split}.png')
        plt.close(fig)


def _plot_physical_bands(summary: dict, out_dir: Path, split: str) -> None:
    tags = [t for t in summary['tags'] if t in summary['results'] and split in summary['results'][t]]
    if not tags:
        return
    strips = np.arange(12)
    fig, axes = plt.subplots(len(tags), 2, figsize=(12, 3.2 * len(tags)), dpi=180, squeeze=False)
    for row, tag in enumerate(tags):
        rd = summary['results'][tag][split]
        for mk, col in MODEL_SPECS:
            if mk not in rd:
                continue
            r = rd[mk]['raw']
            axes[row, 0].plot(strips, r['ground_12strips_psnr'], marker='.', color=col, label=mk)
            axes[row, 1].plot(strips, r['ground_12strips_ssim'], marker='.', color=col, label=mk)
        for ci, yl in enumerate(('PSNR (dB)', 'SSIM')):
            ax = axes[row, ci]
            ax.axvspan(3.5, 7.5, color='#f2d7d5', alpha=0.35, label='L_band')
            ax.set_xlabel('Physical 32px Strip (0..11)')
            ax.set_ylabel(yl)
            ax.grid(True, linestyle='--', alpha=0.4)
            ax.legend(fontsize=7, ncol=2)
        axes[row, 0].set_title(f'{tag} ({split}) Physical 12-Strip PSNR')
        axes[row, 1].set_title(f'{tag} ({split}) Physical 12-Strip SSIM')
    fig.tight_layout()
    fig.savefig(out_dir / f'physical_12strips_{split}.png')
    plt.close(fig)


def _write_matrix_markdown(summary: dict, out_md: Path, out_dir: Path) -> None:
    lines = [
        '# `33×128×128` UCAN-V3.1 v2 三组全矩阵（Group A/B/C）最终量化总报告',
        '',
        '> 独立测试集：`city1_histeq`（396 序列 / 13,068 帧）；验证双轨：`val_id`（277 序列，像素零重叠 600px 缓冲）与 `val_ood`（`sar_figure`，225 序列）。',
        '',
    ]
    for sp in summary['splits']:
        lines.append(f'## {sp} 集全矩阵汇总表（Raw 指标）')
        lines.append('')
        lines.append('| 数据集 | 模型 | Mean-33 PSNR/SSIM | H_anc PSNR | L_core PSNR/SSIM | F16 PSNR/SSIM | gH-gL PSNR/SSIM | MAD | iso_F16 PSNR |')
        lines.append('|---|---|---:|---:|---:|---:|---:|---:|---:|')
        for tag in summary['tags']:
            rd = summary['results'].get(tag, {}).get(sp, {})
            for mk, _ in MODEL_SPECS:
                if mk not in rd:
                    continue
                r = rd[mk]['raw']
                iso = rd[mk].get('isolate_f16_psnr_gain')
                iso_s = f'{iso:+.4f}' if iso is not None else '-'
                lines.append(
                    f"| `{tag}` | `{mk}` | {r['mean_33_psnr']:.4f} / {r['mean_33_ssim']:.4f} | "
                    f"{r['h_anchor_psnr']:.4f} | {r['l_core_psnr']:.4f} / {r['l_core_ssim']:.4f} | "
                    f"{r['f16_psnr']:.4f} / {r['f16_ssim']:.4f} | "
                    f"{r['gH_minus_gL_psnr']:+.4f} / {r['gH_minus_gL_ssim']:+.4f} | "
                    f"{r['overlap_mad']:.3f} | {iso_s} |"
                )
        lines.append('')

        gc = summary.get('gap_closures', {})
        if gc:
            lines.append(f'### {sp} 集跨数据集 Gap Closure（HLH vs FixedQ）')
            lines.append('')
            lines.append('| 组别 | 模型 | L_core PSNR GC | F16 PSNR GC | L_core SSIM GC | F16 SSIM GC |')
            lines.append('|---|---|---:|---:|---:|---:|')
            for gname, gdata in gc.items():
                if sp not in gdata:
                    continue
                for mk, vals in gdata[sp].items():
                    def _fmt(x):
                        return f'{x:+.2f}%' if x is not None else '-'
                    lines.append(
                        f"| `{gname}` | `{mk}` | {_fmt(vals['l_core_psnr_gc_pct'])} | "
                        f"{_fmt(vals['f16_psnr_gc_pct'])} | {_fmt(vals['l_core_ssim_gc_pct'])} | {_fmt(vals['f16_ssim_gc_pct'])} |"
                    )
            lines.append('')

        # 配对统计
        lines.append(f'### {sp} 集 `04_V31_v2` 配对显著性与胜率')
        lines.append('')
        lines.append('| 数据集 | 对比基准 | 指标 | Mean Δ | 95% CI | 胜率 |')
        lines.append('|---|---|---|---:|---:|---:|')
        for tag in summary['tags']:
            ps = summary['results'].get(tag, {}).get(sp, {}).get('_paired_stats', {})
            for pk, st in ps.items():
                lines.append(
                    f"| `{tag}` | `{pk}` | PSNR | {st['mean_delta']:+.4f} | ±{st['ci95_half']:.4f} | {st['win_rate']*100:.1f}% |"
                )
        lines.append('')

    rel = out_dir.name
    for sp in ('test', 'val_id'):
        if (out_dir / f'all3groups_per_frame_{sp}.png').is_file():
            lines.append(f'![{sp} per frame]({rel}/all3groups_per_frame_{sp}.png)')
        if (out_dir / f'all3groups_gap_closure_{sp}.png').is_file():
            lines.append(f'![{sp} gap closure]({rel}/all3groups_gap_closure_{sp}.png)')
        if (out_dir / f'physical_12strips_{sp}.png').is_file():
            lines.append(f'![{sp} physical bands]({rel}/physical_12strips_{sp}.png)')
    out_md.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eval-json', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--report-md', default='')
    args = parser.parse_args()

    summary = json.loads(Path(args.eval_json).read_text(encoding='utf-8'))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for sp in summary['splits']:
        if summary['mode'] == 'ablation':
            _plot_ablation(summary, out_dir, sp)
        else:
            _plot_matrix_curves(summary, out_dir, sp)
        _plot_physical_bands(summary, out_dir, sp)
    if args.report_md:
        _write_matrix_markdown(summary, Path(args.report_md), out_dir)
    print(f'Plots saved to {out_dir}')


if __name__ == '__main__':
    main()
