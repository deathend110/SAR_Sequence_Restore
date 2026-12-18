"""33x128x128 Group A 统一评估图表与汇总报告生成脚本。

读取 scripts/eval_33_step32_128.py 生成的 eval_summary_all.json、逐序列 CSV 与可视化 npz，
输出 7 张高分辨率分析图与一份结构化 Markdown 评估报告（默认位于 docs/33_step32_128/eval_groupA/）。
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# 统一高对比色板（色盲友好）
MODEL_ORDER = [
    '00_LQ',
    '01_A_init',
    '02_V5_Single',
    '04_V31_E2_WDSR',
    '05_V5_APStat_Best',
]
FOUR_MODELS = [
    '01_A_init',
    '02_V5_Single',
    '04_V31_E2_WDSR',
    '05_V5_APStat_Best',
]
MODEL_META = {
    '00_LQ': {'name': 'LQ (1-bit)', 'short': 'LQ', 'color': '#7f8c8d', 'marker': 'x', 'ls': ':'},
    '01_A_init': {'name': '01_A_init (UCAN-1F)', 'short': 'A_init', 'color': '#1f77b4', 'marker': 'o', 'ls': '-'},
    '02_V5_Single': {'name': '02_V5_Single (APStat-1F)', 'short': 'V5_Single', 'color': '#e67e22', 'marker': 's', 'ls': '-'},
    '04_V31_E2_WDSR': {'name': '04_V31_E2_WDSR (UCAN-Seq)', 'short': 'V31_WDSR', 'color': '#009e73', 'marker': '^', 'ls': '-'},
    '05_V5_APStat_Best': {'name': '05_V5_APStat_Best (APStat-Seq)', 'short': 'V5_Best', 'color': '#d62728', 'marker': 'D', 'ls': '-'},
}


def setup_style() -> None:
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 10,
        'axes.titlesize': 11.5,
        'axes.titleweight': 'bold',
        'axes.labelsize': 10,
        'axes.grid': True,
        'grid.alpha': 0.28,
        'grid.linestyle': '--',
        'legend.fontsize': 8.5,
        'legend.framealpha': 0.9,
        'figure.dpi': 200,
        'savefig.dpi': 200,
        'savefig.bbox': 'tight',
        'axes.spines.top': False,
        'axes.spines.right': False,
    })


def load_seq_csv(path: Path) -> list[dict]:
    with path.open('r', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def shade_hl_frames(ax) -> None:
    """在 33 帧横轴上标注中心纯/核心 L 区 (F12..F20) 与中心帧 F16。"""
    ax.axvspan(12, 20, color='#f8d7da', alpha=0.35, label='_nolegend_')
    ax.axvline(16, color='#c0392b', linestyle=':', linewidth=1.0, alpha=0.7)


def plot_fig01_per_frame_curves(summary: dict, fig_dir: Path) -> None:
    """图 1：q2 与 qh2p5_ql1p5 测试集 33 帧逐帧 PSNR & SSIM 曲线（含 Raw 与 +Fusion）。"""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2), sharex=True)
    frames = np.arange(33)
    ds_titles = [
        ('q2', 'Fixed-Q (Q = 2.0)'),
        ('qh2p5_ql1p5', 'Mixed H-L-H (QH = 2.5, QL = 1.5)'),
    ]

    for col, (ds_tag, ds_title) in enumerate(ds_titles):
        res = summary['results'][ds_tag]['test']
        for row, (metric, ylabel) in enumerate([('psnr', 'PSNR (dB)'), ('ssim', 'SSIM')]):
            ax = axes[row, col]
            shade_hl_frames(ax)
            for m_key in MODEL_ORDER:
                meta = MODEL_META[m_key]
                y_raw = res[m_key]['variants']['raw'][f'f0_f32_{metric}_mean']
                lw = 2.3 if m_key in ('04_V31_E2_WDSR', '05_V5_APStat_Best') else 1.7
                ax.plot(
                    frames,
                    y_raw,
                    color=meta['color'],
                    linestyle=meta['ls'],
                    marker=meta['marker'],
                    markersize=3.8,
                    markevery=4,
                    linewidth=lw,
                    label=f'{meta["short"]} (Raw)',
                )
                if m_key != '00_LQ':
                    y_fus = res[m_key]['variants']['fusion'][f'f0_f32_{metric}_mean']
                    ax.plot(
                        frames,
                        y_fus,
                        color=meta['color'],
                        linestyle='--',
                        linewidth=1.15,
                        alpha=0.65,
                        label=f'{meta["short"]} (+Fusion)' if (row == 0 and col == 1) else '_nolegend_',
                    )

            ax.set_title(f'{ds_title} — Test Per-Frame {metric.upper()}')
            ax.set_ylabel(ylabel)
            if row == 1:
                ax.set_xlabel('Frame Index (F0..F32; shaded: L-core F12..F20, dotted: F16)')
            ax.set_xlim(0, 32)
            ax.set_xticks(range(0, 33, 4))
            if row == 0 and col == 0:
                ax.legend(loc='lower right', ncol=2)
            elif row == 0 and col == 1:
                ax.legend(loc='lower center', ncol=2, fontsize=7.8)

    fig.suptitle(
        'Test Set (city1_histeq, 396 Seqs / 13,068 Frames): Per-Frame PSNR & SSIM (Solid=Raw, Dashed=+Fusion)',
        fontsize=13,
        fontweight='bold',
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(fig_dir / 'fig01_per_frame_psnr_ssim_curves.png')
    plt.close(fig)


def plot_fig02_ql1p5_vs_q2_convergence(summary: dict, fig_dir: Path) -> None:
    """图 2：QL=1.5 低采样区相对 Q=2.0 的逼近验证（曲线叠加 + 逐帧差值与 Gap Closure）。"""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))
    frames = np.arange(33)
    res_q2 = summary['results']['q2']['test']
    res_hl = summary['results']['qh2p5_ql1p5']['test']
    gap = summary['cross_dataset_gap']['test']

    # 左图：四个模型在 qh2p5_ql1p5（实线）与 q2（虚线）的逐帧 PSNR 叠加
    ax = axes[0]
    shade_hl_frames(ax)
    for m_key in FOUR_MODELS:
        meta = MODEL_META[m_key]
        y_q2 = res_q2[m_key]['variants']['raw']['f0_f32_psnr_mean']
        y_hl = res_hl[m_key]['variants']['raw']['f0_f32_psnr_mean']
        ax.plot(frames, y_q2, color=meta['color'], linestyle='--', linewidth=1.4, alpha=0.65, label=f'{meta["short"]} @ Q=2.0')
        ax.plot(
            frames,
            y_hl,
            color=meta['color'],
            linestyle='-',
            marker=meta['marker'],
            markersize=4.2,
            markevery=4,
            linewidth=2.3,
            label=f'{meta["short"]} @ QH2.5/QL1.5',
        )
    ax.set_title('Direct Curve Overlay: Mixed (Solid) vs Fixed Q=2.0 (Dashed)')
    ax.set_xlabel('Frame Index (F0..F32)')
    ax.set_ylabel('PSNR (dB)')
    ax.set_xlim(0, 32)
    ax.set_xticks(range(0, 33, 4))
    ax.legend(loc='lower right', ncol=2, fontsize=8.0)

    # 右图：逐帧差值 ΔPSNR(t) = PSNR(qh2p5_ql1p5) - PSNR(q2)
    ax = axes[1]
    shade_hl_frames(ax)
    ax.axhline(0.0, color='#2c3e50', linewidth=1.2, linestyle='-')
    for m_key in MODEL_ORDER:
        meta = MODEL_META[m_key]
        g = gap[m_key]['raw']
        y_diff = g['per_frame_delta_psnr']
        lbl = f'{meta["short"]}: L-core {g["delta_l_core_psnr"]:+.3f} dB'
        if m_key != '00_LQ':
            lbl += f' (Gap Closure {g["l_core_gap_closure_vs_lq_pct"]:.1f}%)'
        ax.plot(
            frames,
            y_diff,
            color=meta['color'],
            linestyle=meta['ls'],
            marker=meta['marker'],
            markersize=4.0,
            markevery=4,
            linewidth=2.2 if m_key in ('04_V31_E2_WDSR', '05_V5_APStat_Best') else 1.6,
            label=lbl,
        )
    ax.set_title('Per-Frame Gap: PSNR(QH2.5/QL1.5) - PSNR(Q=2.0)')
    ax.set_xlabel('Frame Index (F0..F32; closer to 0 in L-core = stronger QL=1.5 recovery)')
    ax.set_ylabel('ΔPSNR (dB)')
    ax.set_xlim(0, 32)
    ax.set_xticks(range(0, 33, 4))
    ax.legend(loc='lower center', fontsize=8.0)

    fig.suptitle(
        'Hypothesis Verification: Convergence of Mixed QH2.5/QL1.5 Low-Rate Core Toward Uniform Q=2.0 (Test Set)',
        fontsize=12.5,
        fontweight='bold',
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(fig_dir / 'fig02_ql1p5_vs_q2_convergence.png')
    plt.close(fig)


def plot_fig03_summary_bars_and_vdepth(summary: dict, fig_dir: Path) -> None:
    """图 3：区域 PSNR 分组柱状图、V 型谷深压降、与重叠区一致性 MAD。"""
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4))

    # Panel A: qh2p5_ql1p5 各模型区域指标对比 (Mean / H_anc / L_core / F16)
    ax = axes[0]
    res_hl = summary['results']['qh2p5_ql1p5']['test']
    regions = [
        ('mean_33_psnr', 'Mean-33'),
        ('h_anchor_psnr', 'H_anchor'),
        ('l_core_psnr', 'L_core'),
        ('f16_psnr', 'F16'),
    ]
    x = np.arange(len(regions))
    width = 0.19
    for idx, m_key in enumerate(FOUR_MODELS):
        meta = MODEL_META[m_key]
        vals = [res_hl[m_key]['variants']['raw'][rk] for rk, _ in regions]
        offset = (idx - 1.5) * width
        bars = ax.bar(x + offset, vals, width, color=meta['color'], label=meta['short'], alpha=0.92)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f'{v:.2f}', ha='center', va='bottom', fontsize=7.0, rotation=90)
    y_min = min(res_hl[m]['variants']['raw']['f16_psnr'] for m in FOUR_MODELS) - 0.35
    y_max = max(res_hl[m]['variants']['raw']['h_anchor_psnr'] for m in FOUR_MODELS) + 0.45
    ax.set_ylim(y_min, y_max)
    ax.set_xticks(x)
    ax.set_xticklabels([rl for _, rl in regions])
    ax.set_ylabel('PSNR (dB)')
    ax.set_title('(A) QH2.5/QL1.5 Regional PSNR (Raw)')
    ax.legend(loc='lower right', fontsize=8.0)

    # Panel B: V-Valley Depth (H_anchor - F16) on qh2p5_ql1p5 (Raw vs +Fusion)
    ax = axes[1]
    x_v = np.arange(len(MODEL_ORDER))
    w_v = 0.36
    raw_v = [res_hl[m]['variants']['raw']['v_depth_psnr'] for m in MODEL_ORDER]
    fus_v = [res_hl[m]['variants']['fusion']['v_depth_psnr'] for m in MODEL_ORDER]
    b1 = ax.bar(x_v - w_v / 2, raw_v, w_v, color='#34495e', alpha=0.88, label='Raw Output')
    b2 = ax.bar(x_v + w_v / 2, fus_v, w_v, color='#1abc9c', alpha=0.88, label='+Fusion')
    for b, v in zip(b1, raw_v):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f'{v:.3f}', ha='center', va='bottom', fontsize=7.5)
    for b, v in zip(b2, fus_v):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f'{v:.3f}', ha='center', va='bottom', fontsize=7.5)
    ax.set_xticks(x_v)
    ax.set_xticklabels([MODEL_META[m]['short'] for m in MODEL_ORDER], rotation=15)
    ax.set_ylabel('V-Valley Depth: H_anchor - F16 (dB, lower is flatter)')
    ax.set_title('(B) QH2.5/QL1.5 V-Valley Suppression')
    ax.legend(loc='upper right')

    # Panel C: Overlap Consistency MAD across q2 & qh2p5_ql1p5
    ax = axes[2]
    res_q2 = summary['results']['q2']['test']
    mad_labels = ['GT', 'LQ'] + [MODEL_META[m]['short'] for m in FOUR_MODELS]
    q2_mads = [res_q2['00_LQ']['overlap_consistency_mad']['GT'], res_q2['00_LQ']['overlap_consistency_mad']['LQ']] + [
        res_q2[m]['variants']['raw']['overlap_mad'] for m in FOUR_MODELS
    ]
    hl_mads = [res_hl['00_LQ']['overlap_consistency_mad']['GT'], res_hl['00_LQ']['overlap_consistency_mad']['LQ']] + [
        res_hl[m]['variants']['raw']['overlap_mad'] for m in FOUR_MODELS
    ]
    x_m = np.arange(len(mad_labels))
    w_m = 0.36
    bm1 = ax.bar(x_m - w_m / 2, q2_mads, w_m, color='#2980b9', alpha=0.88, label='Q=2.0 (Raw)')
    bm2 = ax.bar(x_m + w_m / 2, hl_mads, w_m, color='#c0392b', alpha=0.85, label='QH2.5/QL1.5 (Raw)')
    for b, v in zip(bm1, q2_mads):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.04, f'{v:.2f}', ha='center', va='bottom', fontsize=7.5)
    for b, v in zip(bm2, hl_mads):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.04, f'{v:.2f}', ha='center', va='bottom', fontsize=7.5)
    ax.set_ylim(0, max(q2_mads + hl_mads) * 1.24)
    ax.set_xticks(x_m)
    ax.set_xticklabels(mad_labels, rotation=15)
    ax.set_ylabel('Overlap Consistency MAD (uint8, lower is better)')
    ax.set_title('(C) Cross-Frame Overlap Consistency (MAD)')
    ax.legend(loc='upper right')

    fig.tight_layout()
    fig.savefig(fig_dir / 'fig03_model_summary_bars_and_vdepth.png')
    plt.close(fig)


def plot_fig04_ground_strips_and_ablations(summary: dict, fig_dir: Path) -> None:
    """图 4：48 条物理地面条带 PSNR 剖面 + Fusion 增益 + isolate_F16 跨帧消融。"""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2))
    strip_centers = np.arange(48) * 8 + 4  # 4..380 px

    # 上排左右：q2 与 qh2p5_ql1p5 的 48 条物理地面条带 PSNR
    for col, (ds_tag, ds_title) in enumerate([('q2', 'Fixed Q=2.0'), ('qh2p5_ql1p5', 'Mixed QH2.5/QL1.5')]):
        ax = axes[0, col]
        ax.axvspan(128, 256, color='#f8d7da', alpha=0.35, label='_nolegend_')
        ax.axvline(128, color='#c0392b', linestyle=':', linewidth=1.0)
        ax.axvline(256, color='#c0392b', linestyle=':', linewidth=1.0)
        res = summary['results'][ds_tag]['test']
        for m_key in MODEL_ORDER:
            meta = MODEL_META[m_key]
            y_s = res[m_key]['variants']['raw']['ground_48strips_psnr']
            ax.plot(
                strip_centers,
                y_s,
                color=meta['color'],
                linestyle=meta['ls'],
                linewidth=2.1 if m_key in ('04_V31_E2_WDSR', '05_V5_APStat_Best') else 1.5,
                label=meta['short'],
            )
        ax.set_title(f'{ds_title} — 48 Physical Ground Strips PSNR (0..384 px)')
        ax.set_xlabel('Global Azimuth Coordinate x (px; [0,128) H | [128,256) L | [256,384) H)')
        ax.set_ylabel('Strip PSNR (dB)')
        ax.set_xlim(0, 384)
        ax.set_xticks([0, 64, 128, 192, 256, 320, 384])
        ax.legend(loc='lower right', ncol=2)

    # 左下：+Fusion 增益 (Mean & F16)
    ax = axes[1, 0]
    x = np.arange(len(FOUR_MODELS))
    w = 0.2
    specs = [
        ('q2', 'mean_33_psnr', 'Q=2.0 Mean', '#3498db', -1.5),
        ('q2', 'f16_psnr', 'Q=2.0 F16', '#1b4f72', -0.5),
        ('qh2p5_ql1p5', 'mean_33_psnr', 'QH2.5/QL1.5 Mean', '#e74c3c', 0.5),
        ('qh2p5_ql1p5', 'f16_psnr', 'QH2.5/QL1.5 F16', '#922b21', 1.5),
    ]
    all_deltas = []
    for ds_tag, field, lbl, color, shift in specs:
        res = summary['results'][ds_tag]['test']
        deltas = [
            res[m]['variants']['fusion'][field] - res[m]['variants']['raw'][field]
            for m in FOUR_MODELS
        ]
        all_deltas.extend(deltas)
        bars = ax.bar(x + shift * w, deltas, w, color=color, label=lbl, alpha=0.9)
        for b, d in zip(bars, deltas):
            va = 'bottom' if d >= 0 else 'top'
            ax.text(b.get_x() + b.get_width() / 2, d + (0.002 if d >= 0 else -0.002), f'{d:+.3f}', ha='center', va=va, fontsize=7.0, rotation=90)
    ax.axhline(0.0, color='#2c3e50', linewidth=1.0)
    ax.set_ylim(min(all_deltas) - 0.018, max(all_deltas) + 0.024)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_META[m]['short'] for m in FOUR_MODELS])
    ax.set_ylabel('ΔPSNR (+Fusion - Raw, dB)')
    ax.set_title('Overlap Fusion (+Fusion) Gain on Mean & F16')
    ax.legend(loc='upper left', ncol=2, fontsize=8.0)

    # 右下：isolate_F16 跨帧隔离消融（序列模型 Full vs Isolated vs 单帧底座）
    ax = axes[1, 1]
    groups = [
        ('Q=2.0\nUCAN Family', 'q2', '01_A_init', '04_V31_E2_WDSR'),
        ('Q=2.0\nAPStat Family', 'q2', '02_V5_Single', '05_V5_APStat_Best'),
        ('QH2.5/QL1.5\nUCAN Family', 'qh2p5_ql1p5', '01_A_init', '04_V31_E2_WDSR'),
        ('QH2.5/QL1.5\nAPStat Family', 'qh2p5_ql1p5', '02_V5_Single', '05_V5_APStat_Best'),
    ]
    xg = np.arange(len(groups))
    wg = 0.25
    single_vals, iso_vals, full_vals = [], [], []
    for _, ds_tag, s_key, seq_key in groups:
        res = summary['results'][ds_tag]['test']
        single_vals.append(res[s_key]['variants']['raw']['f16_psnr'])
        iso_vals.append(res[seq_key]['isolate_f16']['f16_psnr'])
        full_vals.append(res[seq_key]['variants']['raw']['f16_psnr'])

    b_s = ax.bar(xg - wg, single_vals, wg, color='#95a5a6', label='Single-Frame Backbone F16')
    b_i = ax.bar(xg, iso_vals, wg, color='#f39c12', label='Seq Model (isolate_F16, no neighbors)')
    b_f = ax.bar(xg + wg, full_vals, wg, color='#009e73', label='Seq Model (Full 33-Frame Context)')
    for bars in (b_s, b_i, b_f):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f'{v:.2f}', ha='center', va='bottom', fontsize=7.5)
    for i in range(len(groups)):
        gain = full_vals[i] - iso_vals[i]
        ax.annotate(
            f'Δ={gain:+.3f}',
            xy=(xg[i] + wg, full_vals[i]),
            xytext=(xg[i] + 0.08, max(full_vals[i], iso_vals[i]) + 0.16),
            fontsize=8.0,
            fontweight='bold',
            color='#006b4f',
            ha='center',
        )
    ymin = min(single_vals + iso_vals + full_vals) - 0.35
    ymax = max(single_vals + iso_vals + full_vals) + 0.42
    ax.set_ylim(ymin, ymax)
    ax.set_xticks(xg)
    ax.set_xticklabels([g[0] for g in groups])
    ax.set_ylabel('Center Frame F16 PSNR (dB)')
    ax.set_title('Cross-Frame Causality Check: Full vs isolate_F16')
    ax.legend(loc='lower right', fontsize=8.0)

    fig.tight_layout()
    fig.savefig(fig_dir / 'fig04_ground_strip_profile_and_fusion_ablation.png')
    plt.close(fig)


def plot_fig05_paired_distributions(summary: dict, eval_dir: Path, fig_dir: Path) -> None:
    """图 5：396 条测试序列上的序列级配对增益分布（Seq - Single 胜率与 95% CI）。"""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.6))
    pairs = [
        ('04_V31_E2_WDSR', '01_A_init', '04_V31_E2_WDSR - 01_A_init (UCAN Family)', '#009e73'),
        ('05_V5_APStat_Best', '02_V5_Single', '05_V5_APStat_Best - 02_V5_Single (APStat Family)', '#d62728'),
    ]
    ds_list = [('q2', 'Fixed Q=2.0'), ('qh2p5_ql1p5', 'Mixed QH2.5/QL1.5')]

    for row, (ds_tag, ds_title) in enumerate(ds_list):
        for col, (ma, mb, title, color) in enumerate(pairs):
            ax = axes[row, col]
            rows_a = load_seq_csv(eval_dir / ds_tag / 'test' / ma / 'metrics_per_sequence.csv')
            rows_b = load_seq_csv(eval_dir / ds_tag / 'test' / mb / 'metrics_per_sequence.csv')
            d_mean = np.array([float(a['raw_psnr_mean']) - float(b['raw_psnr_mean']) for a, b in zip(rows_a, rows_b)])
            d_f16 = np.array([float(a['raw_f16_psnr']) - float(b['raw_f16_psnr']) for a, b in zip(rows_a, rows_b)])

            stats_m = summary['paired_comparisons'][f'{ds_tag}__test'][f'{ma}_vs_{mb}']['raw_mean_psnr']
            stats_f = summary['paired_comparisons'][f'{ds_tag}__test'][f'{ma}_vs_{mb}']['raw_f16_psnr']

            bins = np.linspace(
                min(np.percentile(d_mean, 1), np.percentile(d_f16, 1)) - 0.03,
                max(np.percentile(d_mean, 99), np.percentile(d_f16, 99)) + 0.03,
                32,
            )
            ax.hist(
                d_mean,
                bins=bins,
                alpha=0.55,
                color='#34495e',
                label=f'Mean-33: {stats_m["mean_delta"]:+.4f}±{stats_m["ci95_half"]:.4f} dB (Win {stats_m["win_rate"]*100:.1f}%)',
            )
            ax.hist(
                d_f16,
                bins=bins,
                alpha=0.55,
                color=color,
                label=f'F16 (L-center): {stats_f["mean_delta"]:+.4f}±{stats_f["ci95_half"]:.4f} dB (Win {stats_f["win_rate"]*100:.1f}%)',
            )
            ax.axvline(0.0, color='#111111', linestyle='--', linewidth=1.2)
            ax.axvline(stats_f['mean_delta'], color=color, linestyle='-', linewidth=1.8)
            ax.set_title(f'{ds_title} | {title}')
            ax.set_xlabel('Paired Per-Sequence ΔPSNR (dB, >0 favors Sequence Model)')
            ax.set_ylabel('Sequence Count (out of 396)')
            ax.legend(loc='upper left', fontsize=8.0)

    fig.suptitle(
        'Paired Sequence-Level Gain Distributions on Test Set (city1_histeq, N=396, 95% CI)',
        fontsize=12.5,
        fontweight='bold',
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(fig_dir / 'fig05_per_sequence_paired_distributions.png')
    plt.close(fig)


def plot_fig06_efficiency_and_generalization(summary: dict, fig_dir: Path) -> None:
    """图 6：RTX 5090 效率-性能 Pareto 散点图 & Val vs Test 泛化一致性对比。"""
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6))

    # 左图：RTX 5090 Latency vs qh2p5 F16 PSNR（气泡大小 = 参数量 M）
    ax = axes[0]
    res_hl_test = summary['results']['qh2p5_ql1p5']['test']
    callout_offsets = {
        '01_A_init': (-148, 12),
        '02_V5_Single': (18, 20),
        '04_V31_E2_WDSR': (-165, -24),
        '05_V5_APStat_Best': (18, -42),
    }
    for m_key in FOUR_MODELS:
        meta = MODEL_META[m_key]
        info = res_hl_test[m_key]
        lat = info['latency_memory'].get('net_p50_ms', 0.0)
        f16 = info['variants']['raw']['f16_psnr']
        mean_p = info['variants']['raw']['mean_33_psnr']
        params_m = info['total_params'] / 1e6
        vram = info['latency_memory'].get('peak_allocated_gib', 0.0)
        ax.scatter(
            lat,
            f16,
            s=max(120, params_m * 95),
            color=meta['color'],
            alpha=0.85,
            edgecolors='#222222',
            linewidth=1.2,
            label=f'{meta["short"]} ({params_m:.2f}M, {vram:.2f} GiB)',
        )
        dx, dy = callout_offsets.get(m_key, (10, 10))
        ax.annotate(
            f'{meta["short"]}\nF16={f16:.2f} / Mean={mean_p:.2f}\n{lat:.1f} ms | {params_m:.2f}M',
            xy=(lat, f16),
            xytext=(dx, dy),
            textcoords='offset points',
            fontsize=8.2,
            arrowprops=dict(arrowstyle='->', color=meta['color'], lw=1.0),
            bbox=dict(boxstyle='round,pad=0.25', fc='white', ec=meta['color'], alpha=0.92),
        )
    ax.set_xlabel('RTX 5090 Inference Latency P50 (ms per 33x128x128 sequence)')
    ax.set_ylabel('QH2.5/QL1.5 Test F16 PSNR (dB)')
    ax.set_title('(A) Efficiency vs Low-Rate Core Restoration (Bubble = Params)')
    ax.margins(x=0.18, y=0.20)
    ax.legend(loc='lower left', fontsize=8.0)

    # 右图：Val (sar_figure) vs Test (city1_histeq) 泛化一致性对比
    ax = axes[1]
    labels = []
    val_means, test_means = [], []
    colors = []
    for ds_tag, ds_short in [('q2', 'Q2'), ('qh2p5_ql1p5', 'HL')]:
        for m_key in FOUR_MODELS:
            labels.append(f'{ds_short}\n{MODEL_META[m_key]["short"]}')
            val_means.append(summary['results'][ds_tag]['val'][m_key]['variants']['raw']['mean_33_psnr'])
            test_means.append(summary['results'][ds_tag]['test'][m_key]['variants']['raw']['mean_33_psnr'])
            colors.append(MODEL_META[m_key]['color'])

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, val_means, w, color='#3498db', alpha=0.85, label='Val (sar_figure, 225 seqs)')
    b2 = ax.bar(x + w / 2, test_means, w, color='#2c3e50', alpha=0.88, label='Test (city1_histeq, 396 seqs)')
    for b, v in zip(b1, val_means):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.04, f'{v:.2f}', ha='center', va='bottom', fontsize=7.2, rotation=90)
    for b, v in zip(b2, test_means):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.04, f'{v:.2f}', ha='center', va='bottom', fontsize=7.2, rotation=90)
    ax.axvline(3.5, color='#7f8c8d', linestyle='--', linewidth=1.0)
    ymin = min(val_means + test_means) - 0.5
    ymax = max(val_means + test_means) + 1.45
    ax.set_ylim(ymin, ymax)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel('Mean-33 PSNR (dB)')
    ax.set_title('(B) Val vs Test Generalization Across All 8 Models')
    ax.legend(loc='upper right')

    fig.tight_layout()
    fig.savefig(fig_dir / 'fig06_efficiency_and_val_vs_test_generalization.png')
    plt.close(fig)


def _img_psnr_u8(pred: np.ndarray, gt: np.ndarray) -> float:
    diff = pred.astype(np.float64) - gt.astype(np.float64)
    mse = float(np.mean(diff * diff))
    return 99.99 if mse == 0.0 else float(10.0 * np.log10((255.0 * 255.0) / mse))


def plot_fig07_visual_comparison(eval_dir: Path, fig_dir: Path, ds_tag: str = 'qh2p5_ql1p5') -> None:
    """图 7：代表性测试序列 F16（纯低采样区）视觉恢复图 + 绝对误差热图对比。"""
    npz_path = eval_dir / 'vis_samples' / f'{ds_tag}_test_samples.npz'
    meta_path = eval_dir / 'vis_samples' / f'{ds_tag}_test_samples_meta.json'
    if not npz_path.is_file():
        return
    data = np.load(npz_path)
    metas = json.loads(meta_path.read_text(encoding='utf-8'))
    n_samples = len(metas)

    cols = [
        ('gt_f16', 'GT (Full Precision)'),
        ('lq_f16', 'LQ (1-bit QL=1.5)'),
        ('01_A_init_raw_f16', '01_A_init (UCAN-1F)'),
        ('02_V5_Single_raw_f16', '02_V5_Single (APStat-1F)'),
        ('04_V31_E2_WDSR_raw_f16', '04_V31_E2_WDSR (UCAN-Seq)'),
        ('05_V5_APStat_Best_raw_f16', '05_V5_APStat_Best (APStat-Seq)'),
    ]

    # 每个样本占 2 行：上行恢复图（灰度），下行 |Pred - GT| 误差图（inferno，0..45）
    fig, axes = plt.subplots(n_samples * 2, len(cols), figsize=(16.5, 4.6 * n_samples))
    for s_idx in range(n_samples):
        gt_img = data['gt_f16'][s_idx]
        seq_name = metas[s_idx]['sequence_name']
        r_img = s_idx * 2
        r_err = s_idx * 2 + 1

        for c_idx, (arr_key, col_title) in enumerate(cols):
            img = data[arr_key][s_idx]
            ax_im = axes[r_img, c_idx]
            ax_er = axes[r_err, c_idx]

            ax_im.imshow(img, cmap='gray', vmin=0, vmax=255)
            ax_im.set_xticks([])
            ax_im.set_yticks([])
            if s_idx == 0:
                ax_im.set_title(col_title, fontsize=10.0, fontweight='bold')
            if c_idx == 0:
                ax_im.set_ylabel(f'Sample {s_idx+1}\n{seq_name[-18:]}\n(Grayscale)', fontsize=8.2)
                ax_er.set_ylabel('|Pred - GT|\n(0..45 uint8)', fontsize=8.2)
            else:
                psnr_val = _img_psnr_u8(img, gt_img)
                ax_im.text(
                    0.04,
                    0.94,
                    f'{psnr_val:.2f} dB',
                    transform=ax_im.transAxes,
                    color='#ffff66',
                    fontsize=8.5,
                    fontweight='bold',
                    va='top',
                    bbox=dict(boxstyle='round,pad=0.18', fc='black', alpha=0.65, ec='none'),
                )

            if c_idx == 0:
                # 第一列下格放局部放大区域（中心 48x48）或提示框
                err_img = np.zeros_like(gt_img, dtype=np.float32)
                ax_er.imshow(gt_img[40:88, 40:88], cmap='gray', vmin=0, vmax=255)
                ax_er.text(
                    0.04,
                    0.94,
                    'GT Center Zoom\n(48x48)',
                    transform=ax_er.transAxes,
                    color='#ffffff',
                    fontsize=8.0,
                    fontweight='bold',
                    va='top',
                    bbox=dict(boxstyle='round,pad=0.18', fc='black', alpha=0.65, ec='none'),
                )
            else:
                err_img = np.abs(img.astype(np.float32) - gt_img.astype(np.float32))
                ax_er.imshow(err_img, cmap='inferno', vmin=0.0, vmax=45.0)
                mae = float(np.mean(err_img))
                ax_er.text(
                    0.04,
                    0.94,
                    f'MAE={mae:.2f}',
                    transform=ax_er.transAxes,
                    color='#ffffff',
                    fontsize=8.2,
                    fontweight='bold',
                    va='top',
                    bbox=dict(boxstyle='round,pad=0.18', fc='black', alpha=0.65, ec='none'),
                )
            ax_er.set_xticks([])
            ax_er.set_yticks([])

    fig.suptitle(
        f'Visual Comparison on {ds_tag} Test Center Frame F16 (Pure QL=1.5 Zone) & Absolute Error Maps',
        fontsize=13,
        fontweight='bold',
        y=1.005,
    )
    fig.tight_layout()
    fig.savefig(fig_dir / 'fig07_visual_comparison_f16.png')
    plt.close(fig)


def write_markdown_report(summary: dict, eval_dir: Path) -> None:
    """将完整评估结果与配对显著性写入 docs/33_step32_128/eval_groupA/eval_report_groupA.md。"""
    lines = [
        '# 33×128×128 Group A 统一评估报告（`q2` vs `qh2p5_ql1p5`）',
        '',
        f'- **评估设备**：`{summary.get("device", "GPU")}`',
        '- **测试集**：`city1_histeq`（396 序列 / 13,068 帧，场景隔离独立测试集）',
        '- **验证集**：`sar_figure`（225 序列 / 7,425 帧）',
        '',
        '## 一、Test 集（`city1_histeq`）全模型主指标表',
        '',
        '| 数据集 | 模型 | 权重 | Mean-33 PSNR/SSIM (Raw) | H_anc (F0,32) | L_core (F12..20) | F16 | V_depth | +Fusion Mean / F16 | MAD (Raw) | Params / P50 |',
        '| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]

    for ds_tag in summary['datasets']:
        res = summary['results'][ds_tag]['test']
        for m_key in MODEL_ORDER:
            info = res[m_key]
            rv = info['variants']['raw']
            fv = info['variants']['fusion']
            ckpt = info.get('resolved_checkpoint', '-')
            params_m = f'{info["total_params"]/1e6:.2f}M' if 'total_params' in info else '-'
            p50 = f'{info["latency_memory"]["net_p50_ms"]:.1f}ms' if info.get('latency_memory') else '-'
            lines.append(
                f'| `{ds_tag}` | `{m_key}` | `{ckpt}` | '
                f'{rv["mean_33_psnr"]:.4f} / {rv["mean_33_ssim"]:.4f} | '
                f'{rv["h_anchor_psnr"]:.4f} | {rv["l_core_psnr"]:.4f} | {rv["f16_psnr"]:.4f} | '
                f'{rv["v_depth_psnr"]:+.4f} | {fv["mean_33_psnr"]:.4f} / {fv["f16_psnr"]:.4f} | '
                f'{rv["overlap_mad"]:.2f} | {params_m} / {p50} |'
            )

    lines.extend([
        '',
        '## 二、`qh2p5_ql1p5` 相对 `q2` 的低采样区 Gap Closure（Test 集）',
        '',
        '| 模型 | ΔMean (dB) | ΔH_anc (dB) | ΔL_core (dB) | ΔF16 (dB) | L_core Gap Closure vs LQ | F16 Gap Closure vs LQ |',
        '| :--- | :---: | :---: | :---: | :---: | :---: | :---: |',
    ])
    if 'test' in summary.get('cross_dataset_gap', {}):
        for m_key in MODEL_ORDER:
            g = summary['cross_dataset_gap']['test'][m_key]['raw']
            lines.append(
                f'| `{m_key}` | {g["delta_mean_psnr"]:+.4f} | {g["delta_h_anchor_psnr"]:+.4f} | '
                f'{g["delta_l_core_psnr"]:+.4f} | {g["delta_f16_psnr"]:+.4f} | '
                f'{g["l_core_gap_closure_vs_lq_pct"]:.1f}% | {g["f16_gap_closure_vs_lq_pct"]:.1f}% |'
            )

    lines.extend([
        '',
        '## 三、序列模型 `isolate_F16` 跨帧消融与序列级配对检验（Test 集，N=396）',
        '',
        '| 数据集 | 序列模型 | Full F16 (dB) | isolate_F16 (dB) | 纯跨帧增益 (dB) | 对比单帧底座 ΔMean (95% CI, 胜率) | 对比单帧底座 ΔF16 (95% CI, 胜率) |',
        '| :--- | :--- | :---: | :---: | :---: | :---: | :---: |',
    ])
    for ds_tag in summary['datasets']:
        res = summary['results'][ds_tag]['test']
        pc = summary['paired_comparisons'][f'{ds_tag}__test']
        for seq_key, base_key in [('04_V31_E2_WDSR', '01_A_init'), ('05_V5_APStat_Best', '02_V5_Single')]:
            info = res[seq_key]
            iso = info['isolate_f16']
            pm = pc[f'{seq_key}_vs_{base_key}']['raw_mean_psnr']
            pf = pc[f'{seq_key}_vs_{base_key}']['raw_f16_psnr']
            lines.append(
                f'| `{ds_tag}` | `{seq_key}` | {info["variants"]["raw"]["f16_psnr"]:.4f} | '
                f'{iso["f16_psnr"]:.4f} | {iso["cross_frame_gain_psnr"]:+.4f} | '
                f'{pm["mean_delta"]:+.4f}±{pm["ci95_half"]:.4f} ({pm["win_rate"]*100:.1f}%) | '
                f'{pf["mean_delta"]:+.4f}±{pf["ci95_half"]:.4f} ({pf["win_rate"]*100:.1f}%) |'
            )

    lines.extend([
        '',
        '## 四、图表索引',
        '',
        '1. `figures/fig01_per_frame_psnr_ssim_curves.png` — 33 帧逐帧 PSNR/SSIM 曲线（Raw 与 +Fusion）',
        '2. `figures/fig02_ql1p5_vs_q2_convergence.png` — 混合采样 `QH2.5/QL1.5` 相对均匀 `Q=2.0` 的逼近与逐帧 Gap Closure',
        '3. `figures/fig03_model_summary_bars_and_vdepth.png` — 区域 PSNR 柱状图、V 型谷深压降与重叠一致性 MAD',
        '4. `figures/fig04_ground_strip_profile_and_fusion_ablation.png` — 48 条物理地面条带剖面、`+Fusion` 增益与 `isolate_F16` 消融',
        '5. `figures/fig05_per_sequence_paired_distributions.png` — 396 条测试序列上的配对增益直方图与胜率',
        '6. `figures/fig06_efficiency_and_val_vs_test_generalization.png` — RTX 5090 效率-性能 Pareto 与 Val/Test 泛化对比',
        '7. `figures/fig07_visual_comparison_f16.png` — 中心纯低采样帧 `F16` 的视觉恢复图与误差热图对比',
        '',
    ])

    (eval_dir / 'eval_report_groupA.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eval-dir', default='docs/33_step32_128/eval_groupA')
    args = parser.parse_args()

    eval_dir = Path(args.eval_dir)
    summary = json.loads((eval_dir / 'eval_summary_all.json').read_text(encoding='utf-8'))
    fig_dir = eval_dir / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)

    setup_style()
    plot_fig01_per_frame_curves(summary, fig_dir)
    plot_fig02_ql1p5_vs_q2_convergence(summary, fig_dir)
    plot_fig03_summary_bars_and_vdepth(summary, fig_dir)
    plot_fig04_ground_strips_and_ablations(summary, fig_dir)
    plot_fig05_paired_distributions(summary, eval_dir, fig_dir)
    plot_fig06_efficiency_and_generalization(summary, fig_dir)
    plot_fig07_visual_comparison(eval_dir, fig_dir, ds_tag='qh2p5_ql1p5')
    write_markdown_report(summary, eval_dir)
    print(f'[DONE] Generated 7 figures in {fig_dir} and report {eval_dir / "eval_report_groupA.md"}')


if __name__ == '__main__':
    main()
