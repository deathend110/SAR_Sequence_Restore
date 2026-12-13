"""生成单比特 SAR 序列恢复实验汇报用全套高清图表（300 DPI PNG + 矢量 PDF）。

所有数值严格读取自 docs/ 与 results/ 下已落盘的实测 JSON/CSV 与实验报告台账，
严禁编造或插值未测数据。输出目录：docs/report_figures/v3_1/{charts,visual}/。
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use('Agg')

import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

ROOT = Path(__file__).resolve().parents[1]
# 按版本与图表类型分层归档：定量图表写入 charts/，视觉拼图写入 visual/
OUT_DIR = ROOT / 'docs' / 'report_figures' / 'v3_1'

# 统一顶刊配色方案（高对比度、色盲友好、浅色学术背景适配）
PALETTE = {
    'navy': '#1B365D',
    'blue': '#2E6B9E',
    'sky': '#5DADE2',
    'teal': '#148F77',
    'red': '#C0392B',
    'coral': '#E67E22',
    'amber': '#D4AC0D',
    'purple': '#6C3483',
    'slate': '#566573',
    'light_gray': '#D5D8DC',
    'bg_h': '#EAF2F8',
    'bg_l': '#FDEDEC',
    'bg_m': '#FEF9E7',
}


def setup_matplotlib_style() -> None:
    """配置中英文混排清晰、去杂乱边框的科研出版风格。"""
    plt.rcParams.update({
        'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
        'font.family': 'sans-serif',
        'axes.unicode_minus': False,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'axes.edgecolor': '#2C3E50',
        'axes.linewidth': 0.9,
        'axes.grid': True,
        'grid.color': '#D5D8DC',
        'grid.linestyle': '--',
        'grid.linewidth': 0.6,
        'grid.alpha': 0.75,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'xtick.labelsize': 9.5,
        'ytick.labelsize': 9.5,
        'axes.labelsize': 10.5,
        'axes.titlesize': 11.5,
        'axes.titleweight': 'bold',
        'legend.fontsize': 8.8,
        'legend.frameon': True,
        'legend.framealpha': 0.92,
        'legend.edgecolor': '#BDC3C7',
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'pdf.fonttype': 42,
    })


def load_json(rel_path: str) -> dict:
    return json.loads((ROOT / rel_path).read_text(encoding='utf-8'))


def load_frame_csv(rel_path: str) -> Dict[str, np.ndarray]:
    """读取 frame_position_summary.csv，按 frame_idx=0..8 返回逐帧数组。"""
    rows = []
    with (ROOT / rel_path).open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            rows.append(row)
    rows.sort(key=lambda r: int(r['frame_idx']))
    return {
        'psnr': np.array([float(r['raw_psnr_mean']) for r in rows]),
        'ssim': np.array([float(r['raw_ssim_mean']) for r in rows]),
        'fusion_psnr': np.array([float(r['fusion_psnr_mean']) for r in rows]),
        'fusion_ssim': np.array([float(r['fusion_ssim_mean']) for r in rows]),
    }


def load_per_seq_csv(rel_path: str) -> Dict[str, Dict[str, float]]:
    """读取 metrics_per_sequence.csv，返回 sequence_name -> 指标字典。"""
    data = {}
    with (ROOT / rel_path).open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            data[row['sequence_name']] = {
                'raw_psnr_mean': float(row['raw_psnr_mean']),
                'raw_ssim_mean': float(row['raw_ssim_mean']),
                'raw_f4_psnr': float(row['raw_f4_psnr']),
                'raw_f4_center_psnr': float(row['raw_f4_center_psnr']),
            }
    return data


def save_figure(fig: plt.Figure, stem: str, subdir: str = 'charts') -> None:
    target_dir = OUT_DIR / subdir
    target_dir.mkdir(parents=True, exist_ok=True)
    png_path = target_dir / f'{stem}.png'
    pdf_path = target_dir / f'{stem}.pdf'
    fig.savefig(png_path, dpi=300, bbox_inches='tight')
    fig.savefig(pdf_path, bbox_inches='tight')
    plt.close(fig)
    print(f'[Saved] {png_path.relative_to(ROOT)} ({png_path.stat().st_size / 1024:.1f} KB)')


def plot_fig01_cross_gen_overview() -> None:
    """图 1：跨代演进总览（左：主测试集 9帧与 F4 PSNR 代际跃升；右：可训参数量 vs F4 PSNR 帕累托）。"""
    sig_v31 = load_json('docs/UCAN_exp3/results_v3_1/phase4_3seed_significance.json')
    v31_agg = sig_v31['three_seed_aggregate']
    c_v2a = load_json('docs/UCAN_exp2/results/v2_step2a/C_v2a_stabilize_s42/test_best/summary.json')['variants']['raw']
    hlr_v2 = load_json('docs/UCAN_exp2/results/v2_step3_hlr_v2_s42/test_best/summary.json')['variants']['raw']
    hlr_ex = load_json('docs/UCAN_exp2/results/v2_step3_hlr_v2_extra_losses_s42/test_best/summary.json')['variants']['raw']
    v31_e1 = load_json('docs/UCAN_exp3/results_v3_1/v31_e1_apcalib_s42_test/normal/summary.json')['variants']['raw']
    v31_e3 = load_json('docs/UCAN_exp3/results_v3_1/v31_e3_full_proto_s42_test/normal/summary.json')['variants']['raw']
    v31_cl1 = load_json('docs/UCAN_exp3/results_v3_1/v31_causal_l1_s42_test/normal/summary.json')['variants']['raw']
    v31_bilin = load_json('docs/UCAN_exp3/results_v3_1/v31_abl_bilinear_s42_test/normal/summary.json')['variants']['raw']
    v5_armA = load_json('docs/SAR_v5/results_v5/step1_armA_s42_test/summary.json')['variants']['raw']
    preexp = load_json('docs/SAR_v5/results_v5/step0_preexp.json')['flip_consistency']['orig']

    # 左图模型演进清单（全部基于主研发集 qh2p5_ql1p5 + scene_split_v1 test city1_histeq 484 seq）
    models = [
        ('A_init\n(单帧)', preexp['nine_frame_psnr'], preexp['f4_psnr'], PALETTE['slate']),
        ('v1 C\n(Token)', 23.8129, 23.4709, '#7F8C8D'),
        ('v2 C_v2a\n(止血)', c_v2a['nine_frame_psnr'], c_v2a['f4_psnr'], PALETTE['sky']),
        ('v2 HLR\n(检索)', hlr_v2['nine_frame_psnr'], hlr_v2['f4_psnr'], PALETTE['blue']),
        ('v2 HLR+\n(多损)', hlr_ex['nine_frame_psnr'], hlr_ex['f4_psnr'], PALETTE['teal']),
        ('v3.1 E1\n(APCal)', v31_e1['nine_frame_psnr'], v31_e1['f4_psnr'], PALETTE['coral']),
        ('v3.1 E2★\n(SOTA)', v31_agg['nine_frame_psnr']['mean'], v31_agg['f4_psnr']['mean'], PALETTE['red']),
        ('v3.1 CL1\n(流式)', v31_cl1['nine_frame_psnr'], v31_cl1['f4_psnr'], PALETTE['purple']),
        ('v5.1 A\n(30k)', v5_armA['nine_frame_psnr'], v5_armA['f4_psnr'], PALETTE['navy']),
    ]

    fig = plt.figure(figsize=(16.0, 6.0))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.25, 1.05], wspace=0.22)

    # Panel A：代际阶梯分组柱状图
    ax1 = fig.add_subplot(gs[0])
    x = np.arange(len(models))
    w = 0.37
    psnr_9f = [m[1] for m in models]
    psnr_f4 = [m[2] for m in models]

    bars_9f = ax1.bar(x - w / 2, psnr_9f, width=w, color=PALETTE['navy'], alpha=0.88, label='九帧平均 PSNR (dB)', edgecolor='white', linewidth=0.6)
    bars_f4 = ax1.bar(x + w / 2, psnr_f4, width=w, color=PALETTE['red'], alpha=0.88, label='中心低质量帧 F4 PSNR (dB)', edgecolor='white', linewidth=0.6)

    # 高亮 SOTA 柱
    bars_9f[6].set_edgecolor('#111111')
    bars_9f[6].set_linewidth(1.5)
    bars_f4[6].set_edgecolor('#111111')
    bars_f4[6].set_linewidth(1.5)

    # 单帧锚点基线虚线
    ax1.axhline(preexp['nine_frame_psnr'], color=PALETTE['navy'], linestyle=':', linewidth=1.1, alpha=0.7)
    ax1.axhline(preexp['f4_psnr'], color=PALETTE['red'], linestyle=':', linewidth=1.1, alpha=0.7)

    for i, (b9, b4) in enumerate(zip(bars_9f, bars_f4)):
        ax1.text(b9.get_x() + b9.get_width() / 2, b9.get_height() + 0.012, f'{psnr_9f[i]:.3f}',
                 ha='center', va='bottom', fontsize=7.6, rotation=90, color=PALETTE['navy'],
                 fontweight='bold' if i == 6 else 'normal')
        ax1.text(b4.get_x() + b4.get_width() / 2, b4.get_height() + 0.012, f'{psnr_f4[i]:.3f}',
                 ha='center', va='bottom', fontsize=7.6, rotation=90, color=PALETTE['red'],
                 fontweight='bold' if i == 6 else 'normal')

    # SOTA 跃升标注框
    ax1.annotate(
        'SOTA 相对 A_init\n9帧 +0.1517 dB\nF4  +0.1195 dB',
        xy=(6, v31_agg['nine_frame_psnr']['mean'] + 0.01),
        xytext=(3.2, 24.06),
        fontsize=8.8, fontweight='bold', color=PALETTE['red'],
        bbox=dict(boxstyle='round,pad=0.35', facecolor='#FDEDEC', edgecolor=PALETTE['red'], lw=1.0),
        arrowprops=dict(arrowstyle='->', color=PALETTE['red'], lw=1.3, connectionstyle='arc3,rad=-0.12'),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in models], fontsize=8.3)
    ax1.set_ylim(23.25, 24.22)
    ax1.set_ylabel('PSNR (dB)')
    ax1.set_title('(a) 主测试集（city1_histeq, 484 序列）跨代精度演进\n注：1-bit LQ 输入为 9帧 21.636 / F4 21.387 dB', pad=10)
    ax1.legend(loc='upper left', ncol=2)

    # Panel B：可训序列增量参数量 vs F4 PSNR 帕累托前沿（精细错位标注，零重叠）
    ax2 = fig.add_subplot(gs[1])
    # (label, trainable_M, f4_psnr, total_M, color, marker, text_xy, use_arrow)
    pareto_pts = [
        ('A_init\n(单帧底座)', 0.0, preexp['f4_psnr'], 0.684, PALETTE['slate'], 's', (-0.06, 23.453), False),
        ('v1 C_s42\n(全参)', 0.883, 23.4709, 0.883, '#7F8C8D', 'D', (0.98, 23.455), True),
        ('v2 C_v2a', 0.883, c_v2a['f4_psnr'], 0.883, PALETTE['sky'], 'o', (0.98, 23.495), True),
        ('v2 HLR_v2', 2.428, hlr_v2['f4_psnr'], 2.428, PALETTE['blue'], '^', (1.70, 23.519), True),
        ('v2 HLR_extra', 2.428, hlr_ex['f4_psnr'], 2.428, PALETTE['teal'], 'v', (1.72, 23.478), True),
        ('v3.1 E1_APCalib', 0.179, v31_e1['f4_psnr'], 0.863, PALETTE['coral'], 'P', (0.88, 23.532), True),
        ('v3.1 E2_WDSR (3-Seed SOTA)', 0.379, v31_agg['f4_psnr']['mean'], 1.062, PALETTE['red'], '*', (1.02, 23.612), True),
        ('v3.1 E3_Full_Proto', 0.450, v31_e3['f4_psnr'], 1.134, '#A93226', 'X', (1.08, 23.590), True),
        ('v3.1 Abl_Bilinear (反证)', 0.590, v31_bilin['f4_psnr'], 1.274, PALETTE['amber'], 'd', (1.12, 23.568), True),
        ('v3.1 Causal_L1 (在线因果)', 0.379, v31_cl1['f4_psnr'], 1.062, PALETTE['purple'], 'h', (1.08, 23.549), True),
    ]

    frontier_x = [0.0, 0.179, 0.379]
    frontier_y = [preexp['f4_psnr'], v31_e1['f4_psnr'], v31_agg['f4_psnr']['mean']]
    ax2.plot(frontier_x, frontier_y, linestyle='--', color=PALETTE['red'], linewidth=1.4, alpha=0.65, zorder=2, label='参数效率帕累托前沿')

    for lbl, tx, ty, tot, col, mk, (lx, ly), use_arrow in pareto_pts:
        sz = 270 if mk == '*' else 95 + tot * 36
        ax2.scatter(tx, ty, s=sz, c=col, marker=mk, edgecolor='white', linewidth=1.0, zorder=4)
        fontw = 'bold' if 'SOTA' in lbl else 'normal'
        txt = f'{lbl} ({tx:.3f}M, {ty:.4f})'
        if use_arrow:
            ax2.annotate(txt, xy=(tx, ty), xytext=(lx, ly), fontsize=7.8,
                         color=col if fontw == 'bold' else '#2C3E50', fontweight=fontw,
                         arrowprops=dict(arrowstyle='-', color=col, lw=0.85, alpha=0.75))
        else:
            ax2.text(lx, ly, txt, fontsize=7.8, color='#2C3E50')

    rect = patches.FancyBboxPatch((0.10, 23.548), 0.58, 0.068, boxstyle='round,pad=0.008',
                                  facecolor='#FDEDEC', edgecolor=PALETTE['red'], linestyle=':', alpha=0.45, zorder=1)
    ax2.add_patch(rect)
    ax2.text(0.05, 23.624, 'v3.1 全冻结高效区 (< 1/6 HLR_v2 可训参)', fontsize=8.3, color=PALETTE['red'], fontweight='bold')

    ax2.set_xlim(-0.15, 2.85)
    ax2.set_ylim(23.445, 23.642)
    ax2.set_xlabel('序列训练可训参数量 (Millions)')
    ax2.set_ylabel('Test F4 PSNR (dB)')
    ax2.set_title('(b) 可训参数效率 vs F4 恢复精度（气泡大小反映总参数量）', pad=10)
    ax2.legend(loc='lower right')

    fig.suptitle('单比特 SAR 序列恢复跨代演进总览（Test city1_histeq, 484 序列 / 4,356 帧）', fontsize=13.5, fontweight='bold', y=1.02)
    save_figure(fig, 'fig01_cross_gen_overview')


def plot_fig02_framewise_evolution() -> None:
    """图 2：跨代逐帧曲线（Panel A 绝对 PSNR；Panel B 相对 A_init 净增益 ΔPSNR；Panel C 逐帧 SSIM）。"""
    frames = np.arange(9)
    frame_labels = [f'F{i}' for i in frames]

    preexp = load_json('docs/SAR_v5/results_v5/step0_preexp.json')['flip_consistency']['orig']
    a_init_psnr = np.array(preexp['f0_f8_psnr'])
    a_init_9f_ssim = preexp['nine_frame_ssim']
    a_init_f4_ssim = preexp['f4_ssim']

    c_v2a = load_frame_csv('docs/UCAN_exp2/results/v2_step2a/C_v2a_stabilize_s42/test_best/frame_position_summary.csv')
    hlr_v2 = load_frame_csv('docs/UCAN_exp2/results/v2_step3_hlr_v2_s42/test_best/frame_position_summary.csv')
    hlr_ex = load_frame_csv('docs/UCAN_exp2/results/v2_step3_hlr_v2_extra_losses_s42/test_best/frame_position_summary.csv')
    e2_s42 = load_frame_csv('docs/UCAN_exp3/results_v3_1/v31_e2_wdsr_s42_test/normal/frame_position_summary.csv')
    e2_s123 = load_frame_csv('docs/UCAN_exp3/results_v3_1/v31_e2_wdsr_s123_test/normal/frame_position_summary.csv')
    e2_s2026 = load_frame_csv('docs/UCAN_exp3/results_v3_1/v31_e2_wdsr_s2026_test/normal/frame_position_summary.csv')
    e2_psnr_3s = np.mean([e2_s42['psnr'], e2_s123['psnr'], e2_s2026['psnr']], axis=0)
    e2_psnr_std = np.std([e2_s42['psnr'], e2_s123['psnr'], e2_s2026['psnr']], axis=0, ddof=1)
    e2_ssim_3s = np.mean([e2_s42['ssim'], e2_s123['ssim'], e2_s2026['ssim']], axis=0)

    causal_l1 = load_frame_csv('docs/UCAN_exp3/results_v3_1/v31_causal_l1_s42_test/normal/frame_position_summary.csv')
    v5_armA_json = load_json('docs/SAR_v5/results_v5/step1_armA_s42_test/summary.json')['variants']['raw']
    v5_armA_psnr = np.array(v5_armA_json['f0_f8_psnr'])
    v5_armA_ssim = np.array(v5_armA_json['f0_f8_ssim'])
    lq_csv = load_frame_csv('docs/UCAN_exp3/results_v3_1/v31_lq_input_test/normal/frame_position_summary.csv')

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.2), gridspec_kw={'wspace': 0.24})

    def add_zone_shading(ax: plt.Axes) -> None:
        ax.axvspan(-0.4, 0.5, color=PALETTE['bg_h'], alpha=0.65, zorder=0)
        ax.axvspan(7.5, 8.4, color=PALETTE['bg_h'], alpha=0.65, zorder=0)
        ax.axvspan(3.5, 4.5, color=PALETTE['bg_l'], alpha=0.80, zorder=0)

    # Panel A：绝对 PSNR（含右上角小注记说明 LQ V 谷形态）
    ax = axes[0]
    add_zone_shading(ax)
    ax.plot(frames, a_init_psnr, 'k--s', lw=1.6, ms=5.5, label='A_init (单帧基座)')
    ax.plot(frames, c_v2a['psnr'], color=PALETTE['sky'], marker='^', lw=1.4, ms=5.0, linestyle='-.', label='v2 C_v2a')
    ax.plot(frames, hlr_v2['psnr'], color=PALETTE['blue'], marker='o', lw=1.6, ms=5.2, label='v2 HLR_v2')
    ax.plot(frames, v5_armA_psnr, color=PALETTE['navy'], marker='d', lw=1.5, ms=5.0, linestyle=':', label='v5.1 Arm-A (30k 单帧)')
    ax.plot(frames, causal_l1['psnr'], color=PALETTE['purple'], marker='>', lw=1.7, ms=5.5, label='v3.1 Causal_L1 (在线因果)')
    ax.plot(frames, e2_psnr_3s, color=PALETTE['red'], marker='o', lw=2.4, ms=6.5, label='v3.1 E2_WDSR (3-Seed SOTA)')
    ax.fill_between(frames, e2_psnr_3s - e2_psnr_std, e2_psnr_3s + e2_psnr_std, color=PALETTE['red'], alpha=0.16)

    ax.text(0.0, 24.30, '纯H', ha='center', fontsize=8.2, color=PALETTE['blue'], fontweight='bold')
    ax.text(8.0, 24.30, '纯H', ha='center', fontsize=8.2, color=PALETTE['blue'], fontweight='bold')
    ax.text(4.0, 24.30, '纯L (F4)', ha='center', fontsize=8.2, color=PALETTE['red'], fontweight='bold')
    lq_v = 0.5 * (lq_csv['psnr'][0] + lq_csv['psnr'][8]) - lq_csv['psnr'][4]
    ax.text(4.0, 23.38, f'注：1-bit LQ 输入固有 V 谷深 = {lq_v:.3f} dB\n各模型恢复曲线均继承输入质量 V 形轮廓',
            ha='center', va='bottom', fontsize=8.0, color='#424949',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#BDC3C7', alpha=0.9))

    ax.set_xticks(frames)
    ax.set_xticklabels(frame_labels)
    ax.set_xlim(-0.4, 8.4)
    ax.set_ylim(23.34, 24.36)
    ax.set_xlabel('滑窗帧位')
    ax.set_ylabel('PSNR (dB)')
    ax.set_title('(a) F0–F8 逐帧绝对 PSNR 对比', pad=8)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 0.93), fontsize=7.8, ncol=1)

    # Panel B：核心亮点——相对 A_init 逐帧净增益 ΔPSNR
    ax = axes[1]
    add_zone_shading(ax)
    ax.axhline(0.0, color='black', linestyle='--', linewidth=1.2, label='A_init 单帧基准 (0.000 dB)')
    curves_delta = [
        ('v2 C_v2a', c_v2a['psnr'] - a_init_psnr, PALETTE['sky'], '^', '-.', 1.5),
        ('v2 HLR_v2', hlr_v2['psnr'] - a_init_psnr, PALETTE['blue'], 'o', '-', 1.7),
        ('v2 HLR_extra', hlr_ex['psnr'] - a_init_psnr, PALETTE['teal'], 'v', '--', 1.5),
        ('v5.1 Arm-A (30k)', v5_armA_psnr - a_init_psnr, PALETTE['navy'], 'd', ':', 1.5),
        ('v3.1 Causal_L1', causal_l1['psnr'] - a_init_psnr, PALETTE['purple'], '>', '-', 1.8),
        ('v3.1 E2_WDSR (3-Seed)', e2_psnr_3s - a_init_psnr, PALETTE['red'], 'o', '-', 2.5),
    ]
    for lbl, arr, col, mk, ls, lw in curves_delta:
        ax.plot(frames, arr, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=5.8 if lw > 2 else 5.0, label=lbl)

    # 标注 F4 与 F8 关键净增
    f4_gain = e2_psnr_3s[4] - a_init_psnr[4]
    ax.annotate(f'F4 净增\n+{f4_gain:.4f} dB', xy=(4, f4_gain), xytext=(4.6, f4_gain - 0.045),
                fontsize=8.4, fontweight='bold', color=PALETTE['red'],
                arrowprops=dict(arrowstyle='->', color=PALETTE['red'], lw=1.2))
    cl1_f4_gain = causal_l1['psnr'][4] - a_init_psnr[4]
    ax.annotate(f'流式因果 F4\n+{cl1_f4_gain:.4f} dB', xy=(4, cl1_f4_gain), xytext=(1.35, 0.098),
                fontsize=8.0, fontweight='bold', color=PALETTE['purple'],
                arrowprops=dict(arrowstyle='->', color=PALETTE['purple'], lw=1.1))

    ax.set_xticks(frames)
    ax.set_xticklabels(frame_labels)
    ax.set_xlim(-0.4, 8.4)
    ax.set_ylim(-0.125, 0.235)
    ax.set_xlabel('滑窗帧位')
    ax.set_ylabel('ΔPSNR vs A_init (dB)')
    ax.set_title('(b) 剥离 V 谷背景：相对 A_init 逐帧净增益', pad=8)
    ax.legend(loc='lower center', fontsize=7.4, ncol=2)

    # Panel C：跨代逐帧 SSIM（精确标出 A_init 9帧均值与 F4 实测锚点）
    ax = axes[2]
    add_zone_shading(ax)
    ax.plot(frames, c_v2a['ssim'], color=PALETTE['sky'], marker='^', lw=1.4, ms=5.0, linestyle='-.', label='v2 C_v2a')
    ax.plot(frames, hlr_v2['ssim'], color=PALETTE['blue'], marker='o', lw=1.6, ms=5.2, label='v2 HLR_v2')
    ax.plot(frames, hlr_ex['ssim'], color=PALETTE['teal'], marker='v', lw=1.9, ms=5.5, label='v2 HLR_extra (SSIM最优)')
    ax.plot(frames, causal_l1['ssim'], color=PALETTE['purple'], marker='>', lw=1.6, ms=5.2, label='v3.1 Causal_L1')
    ax.plot(frames, e2_ssim_3s, color=PALETTE['red'], marker='o', lw=2.2, ms=6.0, label='v3.1 E2_WDSR (3-Seed)')
    ax.plot(frames, v5_armA_ssim, color=PALETTE['navy'], marker='d', lw=1.4, ms=4.8, linestyle=':', label='v5.1 Arm-A (30k)')
    ax.scatter([4], [a_init_f4_ssim], color='black', marker='s', s=65, zorder=6, label=f'A_init F4 锚点 ({a_init_f4_ssim:.4f})')
    ax.axhline(a_init_9f_ssim, color='black', linestyle=':', linewidth=1.1, alpha=0.65, label=f'A_init 9帧均值 ({a_init_9f_ssim:.4f})')

    ax.set_xticks(frames)
    ax.set_xticklabels(frame_labels)
    ax.set_xlim(-0.4, 8.4)
    ax.set_ylim(0.740, 0.797)
    ax.set_xlabel('滑窗帧位')
    ax.set_ylabel('SSIM')
    ax.set_title('(c) F0–F8 逐帧 SSIM 对比', pad=8)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 0.99), fontsize=7.4, ncol=1)

    fig.suptitle('跨代逐帧恢复曲线与净增益拆解（Test city1_histeq, 484 序列）', fontsize=13.5, fontweight='bold', y=1.03)
    save_figure(fig, 'fig02_framewise_evolution')


def plot_fig03_v31_ablation() -> None:
    """图 3：v3.1 架构阶梯、机制反证消融与正交损失筛选四维柱状图。"""
    preexp = load_json('docs/SAR_v5/results_v5/step0_preexp.json')['flip_consistency']['orig']
    hlr_n = load_json('docs/UCAN_exp2/results/v2_step3_hlr_v2_s42/test_best/summary.json')
    hlr_iso = load_json('docs/UCAN_exp2/results/v2_interventions/hlr_v2_s42/isolate_f4/summary.json')

    def load_v31_pair(folder: str) -> Tuple[dict, dict]:
        n = load_json(f'docs/UCAN_exp3/results_v3_1/{folder}/normal/summary.json')
        iso = load_json(f'docs/UCAN_exp3/results_v3_1/{folder}/isolate_f4/summary.json')
        return n, iso

    e1_n, e1_iso = load_v31_pair('v31_e1_apcalib_s42_test')
    e2_n, e2_iso = load_v31_pair('v31_e2_wdsr_s42_test')
    e3_n, e3_iso = load_v31_pair('v31_e3_full_proto_s42_test')
    bil_n, bil_iso = load_v31_pair('v31_abl_bilinear_s42_test')
    sr_n, sr_iso = load_v31_pair('v31_abl_samerow_stepprior_s42_test')
    swt_n, swt_iso = load_v31_pair('v31_l_swt_s42_test')
    pv_n, pv_iso = load_v31_pair('v31_l_peakvalley_s42_test')

    items = [
        ('A_init\n(单帧)', preexp['f4_psnr'], 23.4005, 0.0, 25.34, 1.6156, PALETTE['slate']),
        ('HLR_v2\n(v2 最优)', hlr_n['variants']['raw']['f4_psnr'], hlr_n['variants']['raw']['f4_center_psnr'],
         hlr_n['variants']['raw']['f4_psnr'] - hlr_iso['variants']['raw']['f4_psnr'],
         hlr_n['variants']['raw']['scatter_roi']['peak_err'], hlr_n['overlap_consistency_mad']['raw'], PALETTE['blue']),
        ('v3.1 E1\nAPCalib', e1_n['variants']['raw']['f4_psnr'], e1_n['variants']['raw']['f4_center_psnr'],
         e1_n['variants']['raw']['f4_psnr'] - e1_iso['variants']['raw']['f4_psnr'],
         e1_n['variants']['raw']['scatter_roi']['peak_err'], e1_n['overlap_consistency_mad']['raw'], PALETTE['coral']),
        ('v3.1 E2\nWDSR★', e2_n['variants']['raw']['f4_psnr'], e2_n['variants']['raw']['f4_center_psnr'],
         e2_n['variants']['raw']['f4_psnr'] - e2_iso['variants']['raw']['f4_psnr'],
         e2_n['variants']['raw']['scatter_roi']['peak_err'], e2_n['overlap_consistency_mad']['raw'], PALETTE['red']),
        ('v3.1 E3\nFullProto', e3_n['variants']['raw']['f4_psnr'], e3_n['variants']['raw']['f4_center_psnr'],
         e3_n['variants']['raw']['f4_psnr'] - e3_iso['variants']['raw']['f4_psnr'],
         e3_n['variants']['raw']['scatter_roi']['peak_err'], e3_n['overlap_consistency_mad']['raw'], '#A93226'),
        ('反证1\nBilinear', bil_n['variants']['raw']['f4_psnr'], bil_n['variants']['raw']['f4_center_psnr'],
         bil_n['variants']['raw']['f4_psnr'] - bil_iso['variants']['raw']['f4_psnr'],
         bil_n['variants']['raw']['scatter_roi']['peak_err'], bil_n['overlap_consistency_mad']['raw'], PALETTE['amber']),
        ('反证2\nSameRow', sr_n['variants']['raw']['f4_psnr'], sr_n['variants']['raw']['f4_center_psnr'],
         sr_n['variants']['raw']['f4_psnr'] - sr_iso['variants']['raw']['f4_psnr'],
         sr_n['variants']['raw']['scatter_roi']['peak_err'], sr_n['overlap_consistency_mad']['raw'], '#B7950B'),
        ('损失1\n+SWT', swt_n['variants']['raw']['f4_psnr'], swt_n['variants']['raw']['f4_center_psnr'],
         swt_n['variants']['raw']['f4_psnr'] - swt_iso['variants']['raw']['f4_psnr'],
         swt_n['variants']['raw']['scatter_roi']['peak_err'], swt_n['overlap_consistency_mad']['raw'], PALETTE['teal']),
        ('损失2\n+PeakVal', pv_n['variants']['raw']['f4_psnr'], pv_n['variants']['raw']['f4_center_psnr'],
         pv_n['variants']['raw']['f4_psnr'] - pv_iso['variants']['raw']['f4_psnr'],
         pv_n['variants']['raw']['scatter_roi']['peak_err'], pv_n['overlap_consistency_mad']['raw'], '#1F618D'),
    ]

    labels = [it[0] for it in items]
    colors = [it[6] for it in items]
    x = np.arange(len(items))

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.2), gridspec_kw={'hspace': 0.34, 'wspace': 0.20})

    # (a) F4 与 F4 中心 PSNR
    ax = axes[0, 0]
    w = 0.38
    f4_vals = [it[1] for it in items]
    f4c_vals = [it[2] for it in items]
    b1 = ax.bar(x - w / 2, f4_vals, width=w, color=PALETTE['navy'], alpha=0.88, label='F4 整帧 PSNR')
    b2 = ax.bar(x + w / 2, f4c_vals, width=w, color=PALETTE['red'], alpha=0.85, label='F4 中心条带 (k=1,2) PSNR')
    b1[3].set_edgecolor('black'); b1[3].set_linewidth(1.5)
    b2[3].set_edgecolor('black'); b2[3].set_linewidth(1.5)
    ax.axhline(e2_n['variants']['raw']['f4_psnr'], color=PALETTE['red'], linestyle=':', lw=1.0, alpha=0.7)
    for i in range(len(items)):
        ax.text(x[i] - w / 2, f4_vals[i] + 0.005, f'{f4_vals[i]:.3f}', ha='center', va='bottom', fontsize=7.5, rotation=90)
        ax.text(x[i] + w / 2, f4c_vals[i] + 0.005, f'{f4c_vals[i]:.3f}', ha='center', va='bottom', fontsize=7.5, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylim(23.34, 23.68)
    ax.set_ylabel('PSNR (dB)')
    ax.set_title('(a) F4 整帧与中心条带（k=1,2）PSNR 阶梯与反证', pad=8)
    ax.legend(loc='upper left')

    # (b) 从 A_init 出发的两段式净增分解：单帧校准增量 + 跨帧检索增量 = 真实总净增
    ax = axes[0, 1]
    base_f4 = preexp['f4_psnr']
    iso_f4_list = [
        base_f4,
        hlr_iso['variants']['raw']['f4_psnr'],
        e1_iso['variants']['raw']['f4_psnr'],
        e2_iso['variants']['raw']['f4_psnr'],
        e3_iso['variants']['raw']['f4_psnr'],
        bil_iso['variants']['raw']['f4_psnr'],
        sr_iso['variants']['raw']['f4_psnr'],
        swt_iso['variants']['raw']['f4_psnr'],
        pv_iso['variants']['raw']['f4_psnr'],
    ]
    single_part = [iso - base_f4 for iso in iso_f4_list]
    cross_part = [it[1] - iso for it, iso in zip(items, iso_f4_list)]
    total_gain = [it[1] - base_f4 for it in items]

    # 画底段（单帧校准净增，负值表示单帧退化）和上段（从 isolate_f4 向上叠跨帧检索净增）
    b_single = ax.bar(x, single_part, width=0.56, color='#85C1E9', edgecolor='white', label='单帧隔离净增: isolate_f4 − A_init')
    b_cross = ax.bar(x, cross_part, bottom=single_part, width=0.56, color=PALETTE['red'], alpha=0.86, edgecolor='white', label='跨帧检索净增: normal − isolate_f4')
    b_cross[3].set_edgecolor('black'); b_cross[3].set_linewidth(1.5)
    ax.axhline(0.0, color='black', lw=1.0)
    ax.axhline(total_gain[3], color=PALETTE['red'], linestyle=':', lw=1.0, alpha=0.65)

    for i in range(len(items)):
        tot = total_gain[i]
        ax.text(x[i], max(tot, 0) + 0.004, f'总{tot:+.4f}' if i > 0 else '0.0000',
                ha='center', va='bottom', fontsize=7.8, fontweight='bold' if i in (3, 5, 6) else 'normal',
                color=PALETTE['red'] if i == 3 else '#2C3E50')
        if i == 1:
            ax.text(x[i], single_part[i] - 0.004, f'{single_part[i]:+.3f}\n(单帧退化)', ha='center', va='top', fontsize=7.0, color='#1F618D', fontweight='bold')
        elif i in (3, 5, 6):
            ax.text(x[i], single_part[i] + cross_part[i] * 0.5, f'+{cross_part[i]:.3f}', ha='center', va='center', fontsize=7.3, color='white', fontweight='bold')

    ax.annotate('反证2差值略长(+0.097)因起点塌缩\n总净增仍低于 E2 (-0.012 dB)',
                xy=(6, total_gain[6] + 0.012), xytext=(4.35, 0.143),
                fontsize=7.8, color='#7D6608', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.26', facecolor='#FEF9E7', edgecolor=PALETTE['amber']),
                arrowprops=dict(arrowstyle='->', color='#7D6608', lw=1.1))
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylim(-0.088, 0.172)
    ax.set_ylabel('相对 A_init 的 F4 净增分解 (dB)')
    ax.set_title('(b) F4 总净增两段拆解：单帧校准 + 跨帧检索', pad=8)
    ax.legend(loc='lower right', fontsize=7.5)

    # (c) 固定散射点峰值误差 peak_err (越低越好)
    ax = axes[1, 0]
    peaks = [it[4] for it in items]
    bars = ax.bar(x, peaks, color=colors, width=0.58, edgecolor='white')
    bars[3].set_edgecolor('black'); bars[3].set_linewidth(1.6)
    ax.axhline(25.34, color=PALETTE['slate'], linestyle='--', lw=1.1, label='A_init 基线 (25.34)')
    for i, p in enumerate(peaks):
        ax.text(x[i], p + 0.12, f'{p:.2f}', ha='center', va='bottom', fontsize=8.4,
                fontweight='bold' if i in (3, 8) else 'normal')
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylim(21.5, 27.2)
    ax.set_ylabel('散射点峰值误差 peak_err ↓')
    ax.set_title('(c) 强散射点峰值保真误差 peak_err（越低越好）', pad=8)
    ax.legend(loc='upper right')

    # (d) 重叠区一致性 MAD (越低越好)
    ax = axes[1, 1]
    mads = [it[5] for it in items]
    bars = ax.bar(x, mads, color=colors, width=0.58, edgecolor='white')
    bars[3].set_edgecolor('black'); bars[3].set_linewidth(1.6)
    for i, m in enumerate(mads):
        ax.text(x[i], m + 0.03, f'{m:.4f}', ha='center', va='bottom', fontsize=8.2,
                fontweight='bold' if i in (0, 3) else 'normal')
    ax.annotate('较 A_init 下降 55.8%', xy=(3, mads[3]), xytext=(3.8, 1.32),
                fontsize=8.6, fontweight='bold', color=PALETTE['red'],
                arrowprops=dict(arrowstyle='->', color=PALETTE['red'], lw=1.2))
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylim(0, 1.85)
    ax.set_ylabel('重叠区一致性 MAD (0–255) ↓')
    ax.set_title('(d) 滑窗重叠区无融合一致性 MAD（越低越好）', pad=8)

    fig.suptitle('UCAN-APWR v3.1 架构阶梯、机制反证消融与正交损失筛选（seed=42, Test city1_histeq）',
                 fontsize=13.5, fontweight='bold', y=0.995)
    save_figure(fig, 'fig03_v31_ablation_overview')


def plot_fig04_causal_and_significance() -> None:
    """图 4：V31_E2_WDSR 六维零训练因果干预验证图（精简版，聚焦物理因果机制）。"""
    modes = [
        ('normal\n(完整9帧)', 'normal', PALETTE['red']),
        ('permute\n(乱序等变)', 'permute_frames', PALETTE['teal']),
        ('mask_h_0_8\n(屏蔽F0/F8)', 'mask_h_0_8', PALETTE['blue']),
        ('mask_bridges\n(仅F0/4/8)', 'mask_bridges', PALETTE['sky']),
        ('isolate_f4\n(单帧隔离)', 'isolate_f4', PALETTE['coral']),
        ('mismatch_meta\n(错配先验)', 'mismatch_meta', '#4A235A'),
    ]
    causal_data = []
    for lbl, sub, col in modes:
        d = load_json(f'docs/UCAN_exp3/results_v3_1/v31_e2_wdsr_s42_test/{sub}/summary.json')
        raw = d['variants']['raw']
        causal_data.append((
            lbl, raw['f4_psnr'], raw['f4_center_psnr'],
            raw['scatter_roi']['peak_err'], d['overlap_consistency_mad']['raw'], col
        ))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.3), gridspec_kw={'wspace': 0.28})
    x = np.arange(len(causal_data))
    w = 0.36
    f4_vals = [c[1] for c in causal_data]
    f4c_vals = [c[2] for c in causal_data]
    pk_vals = [c[3] for c in causal_data]
    mad_vals = [c[4] for c in causal_data]
    cols = [c[5] for c in causal_data]

    # 左图：F4 整帧 & F4 中心 PSNR 因果干预对比
    ax1.bar(x - w / 2, f4_vals, width=w, color=cols, alpha=0.90, edgecolor='white', label='F4 整帧 PSNR')
    ax1.bar(x + w / 2, f4c_vals, width=w, color=cols, alpha=0.45, edgecolor='#2C3E50', linewidth=0.7, hatch='///', label='F4 中心 (k=1,2) PSNR')
    ax1.axhline(23.4819, color='black', linestyle='--', lw=1.2, label='A_init 单帧 F4 基线 (23.4819)')

    for i in range(len(causal_data)):
        ax1.text(x[i] - w / 2, f4_vals[i] + 0.006, f'{f4_vals[i]:.4f}', ha='center', va='bottom', fontsize=7.6, rotation=90,
                 fontweight='bold' if i in (0, 4, 5) else 'normal')
        ax1.text(x[i] + w / 2, f4c_vals[i] + 0.006, f'{f4c_vals[i]:.4f}', ha='center', va='bottom', fontsize=7.4, rotation=90, color='#34495E')

    ax1.annotate('跨帧净增 +0.0893 dB\n且 isolate 仍超 A_init', xy=(4 - w / 2, f4_vals[4] + 0.045), xytext=(2.85, 23.665),
                 fontsize=8.0, fontweight='bold', color=PALETTE['coral'],
                 bbox=dict(boxstyle='round,pad=0.28', facecolor='#FEF5E7', edgecolor=PALETTE['coral']),
                 arrowprops=dict(arrowstyle='->', color=PALETTE['coral'], lw=1.1))
    ax1.annotate('错配元数据崩塌\nF4 -0.1642 dB', xy=(5 - w / 2, f4_vals[5] + 0.055), xytext=(4.12, 23.585),
                 fontsize=8.0, fontweight='bold', color='#4A235A',
                 bbox=dict(boxstyle='round,pad=0.26', facecolor='#F5EEF8', edgecolor='#4A235A'),
                 arrowprops=dict(arrowstyle='->', color='#4A235A', lw=1.1))

    ax1.set_xticks(x); ax1.set_xticklabels([c[0] for c in causal_data], fontsize=8.2)
    ax1.set_ylim(23.28, 23.725)
    ax1.set_ylabel('PSNR (dB)')
    ax1.set_title('(a) F4 整帧与中心条带因果干预响应\n注：permute 乱序逆排全幅最大误差仅 5.81e-4', pad=9)
    ax1.legend(loc='lower left', fontsize=7.8)

    # 右图：散射峰误差 peak_err 与重叠一致性 MAD 联动响应
    ax2.bar(x, mad_vals, width=0.50, color=cols, alpha=0.82, edgecolor='white', label='重叠区一致性 MAD ↓ (左轴)')
    for i, m in enumerate(mad_vals):
        ax2.text(x[i], m + 0.035, f'{m:.4f}', ha='center', va='bottom', fontsize=8.0, color='#2C3E50',
                 fontweight='bold' if i in (0, 3, 5) else 'normal')

    ax2_r = ax2.twinx()
    ax2_r.spines['top'].set_visible(False)
    ax2_r.spines['right'].set_visible(True)
    ax2_r.spines['right'].set_color(PALETTE['navy'])
    ax2_r.plot(x, pk_vals, color=PALETTE['navy'], marker='D', lw=2.0, ms=6.2, label='散射点 peak_err ↓ (右轴)')
    for i, pk in enumerate(pk_vals):
        dy = -1.35 if i == 2 else (0.75 if i != 5 else 0.70)
        va = 'top' if i == 2 else 'bottom'
        ax2_r.text(x[i], pk + dy, f'{pk:.2f}', ha='center', va=va, fontsize=8.1, color=PALETTE['navy'], fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.14', facecolor='white', edgecolor='none', alpha=0.85))

    ax2.annotate('屏蔽桥梁帧后 MAD 上升\n说明桥梁帧维系重叠共识', xy=(3, mad_vals[3] + 0.09), xytext=(1.05, 1.55),
                 fontsize=8.0, fontweight='bold', color=PALETTE['blue'],
                 bbox=dict(boxstyle='round,pad=0.26', facecolor='#EBF5FB', edgecolor=PALETTE['blue']),
                 arrowprops=dict(arrowstyle='->', color=PALETTE['blue'], lw=1.1))

    ax2.set_xticks(x); ax2.set_xticklabels([c[0] for c in causal_data], fontsize=8.2)
    ax2.set_ylim(0, 2.08)
    ax2_r.set_ylim(18.0, 37.5)
    ax2.set_ylabel('重叠区一致性 MAD (0–255) ↓')
    ax2_r.set_ylabel('散射点峰值误差 peak_err ↓', color=PALETTE['navy'])
    ax2.set_title('(b) 散射峰保真误差与滑窗重叠一致性联动响应', pad=9)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc='upper left', fontsize=7.9)

    fig.suptitle('UCAN-APWR v3.1 (V31_E2_WDSR) 六维零训练因果干预验证（Test city1_histeq, 484 序列）',
                 fontsize=13.0, fontweight='bold', y=1.02)
    save_figure(fig, 'fig04_causal_intervention')


def plot_fig05_generalization_and_causal() -> None:
    """图 5：大对比度 ΔQ=2.0 双轨泛化、物理放大律及在线流式 Causal_L1 部署验证。"""
    # 读取 qh4_ql2 实测结果
    zs_a = load_json('docs/UCAN_exp2/results/v2_qh4_ql2/zeroshot_a_init/summary.json')['variants']['raw']
    zs_hlr = load_json('docs/UCAN_exp2/results/v2_qh4_ql2/zeroshot_hlr_v2_s42/summary.json')['variants']['raw']
    zs_v31 = load_json('docs/UCAN_exp3/results_v3_1/v31_qh4_ql2/zeroshot_v31_e2_wdsr_s42/summary.json')['variants']['raw']
    zs_v31_iso = load_json('docs/UCAN_exp3/results_v3_1/v31_qh4_ql2/zeroshot_v31_e2_wdsr_s42_isolate_f4/summary.json')['variants']['raw']
    in_a = load_json('docs/UCAN_exp3/results_v3_1/v31_qh4_ql2/indomain_a_qh4_ql2_s42/summary.json')['variants']['raw']
    in_v31 = load_json('docs/UCAN_exp3/results_v3_1/v31_qh4_ql2/indomain_v31_e2_wdsr_qh4_ql2_s42/normal/summary.json')['variants']['raw']
    in_v31_iso = load_json('docs/UCAN_exp3/results_v3_1/v31_qh4_ql2/indomain_v31_e2_wdsr_qh4_ql2_s42/isolate_f4/summary.json')['variants']['raw']

    # 主域数据用于放大律与 Causal_L1 对比
    e2_n = load_json('docs/UCAN_exp3/results_v3_1/v31_e2_wdsr_s42_test/normal/summary.json')['variants']['raw']
    e2_iso = load_json('docs/UCAN_exp3/results_v3_1/v31_e2_wdsr_s42_test/isolate_f4/summary.json')['variants']['raw']
    hlr_n = load_json('docs/UCAN_exp2/results/v2_step3_hlr_v2_s42/test_best/summary.json')['variants']['raw']
    cl1_n = load_json('docs/UCAN_exp3/results_v3_1/v31_causal_l1_s42_test/normal/summary.json')['variants']['raw']
    cl1_iso = load_json('docs/UCAN_exp3/results_v3_1/v31_causal_l1_s42_test/isolate_f4/summary.json')['variants']['raw']
    preexp = load_json('docs/SAR_v5/results_v5/step0_preexp.json')['flip_consistency']['orig']

    fig, axes = plt.subplots(1, 3, figsize=(18.2, 5.4), gridspec_kw={'wspace': 0.37})

    # Panel A：qh4_ql2 (ΔQ=2.0) 双轨 PSNR 与 peak_err
    ax = axes[0]
    track_items = [
        ('ZS\nA_init', zs_a['nine_frame_psnr'], zs_a['f4_psnr'], zs_a['scatter_roi']['peak_err']),
        ('ZS\nHLR_v2', zs_hlr['nine_frame_psnr'], zs_hlr['f4_psnr'], zs_hlr['scatter_roi']['peak_err']),
        ('ZS\nv3.1★', zs_v31['nine_frame_psnr'], zs_v31['f4_psnr'], zs_v31['scatter_roi']['peak_err']),
        ('域内\nA_qh4', in_a['nine_frame_psnr'], in_a['f4_psnr'], in_a['scatter_roi']['peak_err']),
        ('域内\nv3.1★', in_v31['nine_frame_psnr'], in_v31['f4_psnr'], in_v31['scatter_roi']['peak_err']),
    ]
    x = np.arange(len(track_items))
    w = 0.35
    ax.bar(x - w / 2, [t[1] for t in track_items], width=w, color=PALETTE['navy'], alpha=0.88, label='9帧 PSNR (左轴)')
    ax.bar(x + w / 2, [t[2] for t in track_items], width=w, color=PALETTE['red'], alpha=0.88, label='F4 PSNR (左轴)')
    ax.axvline(2.5, color='#7F8C8D', linestyle='--', lw=1.1)
    ax.text(1.0, 24.98, 'Track A: 零样本迁移', ha='center', fontsize=8.5, fontweight='bold', color=PALETTE['navy'])
    ax.text(3.5, 24.98, 'Track B: 域内热启', ha='center', fontsize=8.5, fontweight='bold', color=PALETTE['teal'])

    for i, t in enumerate(track_items):
        ax.text(x[i] - w / 2, t[1] + 0.012, f'{t[1]:.3f}', ha='center', va='bottom', fontsize=7.5, rotation=90)
        ax.text(x[i] + w / 2, t[2] + 0.012, f'{t[2]:.3f}', ha='center', va='bottom', fontsize=7.5, rotation=90)

    ax_r = ax.twinx()
    ax_r.spines['top'].set_visible(False)
    ax_r.spines['right'].set_visible(True)
    ax_r.plot(x, [t[3] for t in track_items], color=PALETTE['teal'], marker='D', lw=1.8, ms=5.8, label='peak_err ↓ (右轴)')
    for i, t in enumerate(track_items):
        dy = -0.95 if i == 4 else (0.55 if i == 1 else 0.48)
        ax_r.text(x[i], t[3] + dy, f'{t[3]:.2f}', ha='center', fontsize=7.9, color=PALETTE['teal'], fontweight='bold',
                  bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='none', alpha=0.82))

    ax.set_xticks(x); ax.set_xticklabels([t[0] for t in track_items], fontsize=8.4)
    ax.set_ylim(24.15, 25.08)
    ax_r.set_ylim(19.0, 28.5)
    ax.set_ylabel('PSNR (dB)')
    ax_r.set_ylabel('散射点 peak_err ↓', color=PALETTE['teal'])
    ax.set_title('(a) ΔQ=2.0 (qh4_ql2) 零样本与域内双轨验证', pad=9)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc='lower left', fontsize=7.4)

    # Panel B：跨对比度 ΔQ 物理增益放大律
    ax = axes[1]
    g_dq1 = e2_n['f4_psnr'] - e2_iso['f4_psnr']
    g_dq2_zs = zs_v31['f4_psnr'] - zs_v31_iso['f4_psnr']
    g_dq2_in = in_v31['f4_psnr'] - in_v31_iso['f4_psnr']
    amp_labels = ['主研发域\nΔQ = 1.0\n(qh2p5_ql1p5)', 'Track A 零样本\nΔQ = 2.0\n(qh4_ql2)', 'Track B 域内热启\nΔQ = 2.0\n(qh4_ql2)']
    amp_vals = [g_dq1, g_dq2_zs, g_dq2_in]
    amp_cols = [PALETTE['blue'], PALETTE['coral'], PALETTE['red']]

    bx = np.arange(3)
    bars = ax.bar(bx, amp_vals, width=0.48, color=amp_cols, edgecolor='white')
    ax.plot(bx, amp_vals, color='#2C3E50', marker='o', lw=1.6, linestyle='--')
    for i, v in enumerate(amp_vals):
        ratio = (v / g_dq1 - 1.0) * 100
        tag = f'+{v:.4f} dB\n(基准 1.00×)' if i == 0 else f'+{v:.4f} dB\n(+{ratio:.1f}% 放大)'
        ax.text(bx[i], v + 0.004, tag, ha='center', va='bottom', fontsize=8.8, fontweight='bold', color=amp_cols[i])

    ax.set_xticks(bx); ax.set_xticklabels(amp_labels, fontsize=8.8)
    ax.set_ylim(0, 0.145)
    ax.set_ylabel('纯跨帧因果净增 F4(normal) − F4(isolate_f4) (dB)')
    ax.set_title('(b) 随采样对比度 ΔQ 增大的物理增益放大律', pad=9)

    # Panel C：在线流式块因果部署 Causal_L1
    ax = axes[2]
    c_models = [
        ('A_init\n(单帧)', preexp['nine_frame_psnr'], preexp['f4_psnr'], PALETTE['slate']),
        ('HLR_v2\n(非因果 v2)', hlr_n['nine_frame_psnr'], hlr_n['f4_psnr'], PALETTE['blue']),
        ('v3.1 Causal_L1\n(在线因果 L=1)', cl1_n['nine_frame_psnr'], cl1_n['f4_psnr'], PALETTE['purple']),
        ('v3.1 E2_WDSR\n(全序列非因果)', e2_n['nine_frame_psnr'], e2_n['f4_psnr'], PALETTE['red']),
    ]
    cx = np.arange(len(c_models))
    w = 0.34
    ax.bar(cx - w / 2, [m[1] for m in c_models], width=w, color=PALETTE['navy'], alpha=0.86, label='9帧 PSNR')
    ax.bar(cx + w / 2, [m[2] for m in c_models], width=w, color=PALETTE['purple'], alpha=0.86, label='F4 PSNR')
    for i, m in enumerate(c_models):
        ax.text(cx[i] - w / 2, m[1] + 0.008, f'{m[1]:.4f}', ha='center', va='bottom', fontsize=7.6, rotation=90)
        ax.text(cx[i] + w / 2, m[2] + 0.008, f'{m[2]:.4f}', ha='center', va='bottom', fontsize=7.6, rotation=90)

    retain = (cl1_n['f4_psnr'] - preexp['f4_psnr']) / (e2_n['f4_psnr'] - preexp['f4_psnr']) * 100
    cl1_iso_gain = cl1_n['f4_psnr'] - cl1_iso['f4_psnr']
    ax.annotate(
        f'零未来泄漏（L=1 前瞻）\n保留 {retain:.1f}% 全序列 F4 净增\n超非因果 HLR_v2 +0.0582 dB\n因果净增 +{cl1_iso_gain:.4f} dB',
        xy=(2 + w / 2, cl1_n['f4_psnr'] + 0.04), xytext=(-0.22, 23.98),
        fontsize=7.9, fontweight='bold', color=PALETTE['purple'],
        bbox=dict(boxstyle='round,pad=0.3', facecolor='#F5EEF8', edgecolor=PALETTE['purple']),
        arrowprops=dict(arrowstyle='->', color=PALETTE['purple'], lw=1.2, connectionstyle='arc3,rad=0.15'),
    )

    ax.set_xticks(cx); ax.set_xticklabels([m[0] for m in c_models], fontsize=8.3)
    ax.set_ylim(23.40, 24.20)
    ax.set_ylabel('PSNR (dB)')
    ax.set_title('(c) 在线流式块因果部署（Causal_L1）验证', pad=9)
    ax.legend(loc='lower right', fontsize=8.0)

    fig.suptitle('UCAN-APWR v3.1 跨域大对比度泛化（ΔQ=2.0）与在线流式因果部署实证', fontsize=13.5, fontweight='bold', y=1.03)
    save_figure(fig, 'fig05_generalization_and_causal')


def plot_fig06_v5_apstat_progress() -> None:
    """图 6：v5.1 APStat-Former 前沿进展（Step 0 Oracle 潜力 + Step 1 三臂与 AffPSNR + 推理效率突破）。"""
    pre = load_json('docs/SAR_v5/results_v5/step0_preexp.json')['oracle_f4']
    armA = load_json('docs/SAR_v5/results_v5/step1_armA_s42_test/summary.json')['variants']['raw']
    armB = load_json('docs/SAR_v5/results_v5/step1_armB_s42_test/summary.json')['variants']['raw']
    armC = load_json('docs/SAR_v5/results_v5/step1_armC_s42_test/summary.json')['variants']['raw']
    smoke = load_json('docs/SAR_v5/results_v5/step0_bf16_smoke.json')

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4), gridspec_kw={'wspace': 0.27})

    # Panel A：Step 0-A 统计上界 Oracle 阶梯（F4 ΔPSNR vs A_init）
    ax = axes[0]
    oracle_items = [
        ('暴力硬矩匹配\n(F0/F8均值方差)', pre['oracle3_zero_train_moment_match_f08']['delta_vs_base_f4'], '#922B21'),
        ('纯径向幅谱\n暴力拉升', pre['oracle2_radial16_amp_match_standalone']['delta_vs_base_f4'], PALETTE['coral']),
        ('仅 F4 自身\n岭回归校准', pre['oracle3_cv_ridge_f4_only_affine']['delta_vs_base_f4'], PALETTE['sky']),
        ('16-bin 径向\nWiener 滤波', pre['oracle2_radial16_wiener_standalone']['delta_vs_base_f4'], PALETTE['blue']),
        ('可实现跨帧\nF0/8→F4 岭回归', pre['oracle3_cv_ridge_f08_to_f4_affine']['delta_vs_base_f4'], PALETTE['teal']),
        ('Oracle ①\nGT 标量仿射', pre['oracle1_gt_affine']['delta_vs_base_f4'], PALETTE['navy']),
        ('Oracle ①+②\n仿射+Wiener', pre['oracle1_plus_radial16_wiener']['delta_vs_base_f4'], PALETTE['red']),
    ]
    y = np.arange(len(oracle_items))
    vals = [o[1] for o in oracle_items]
    cols = [o[2] for o in oracle_items]
    bars = ax.barh(y, vals, color=cols, height=0.60, edgecolor='white')
    ax.axvline(0.0, color='black', lw=1.1)
    for i, v in enumerate(vals):
        offset = 0.015 if v >= 0 else -0.015
        ha = 'left' if v >= 0 else 'right'
        ax.text(v + offset, y[i], f'{v:+.4f} dB', va='center', ha=ha, fontsize=8.3,
                fontweight='bold' if i in (4, 5, 6) else 'normal', color=cols[i])

    ax.annotate('纯跨帧统计净增\n+0.1001 dB', xy=(vals[4], 4), xytext=(-0.56, 4.35),
                fontsize=8.1, fontweight='bold', color=PALETTE['teal'],
                bbox=dict(boxstyle='round,pad=0.25', facecolor='#E8F8F5', edgecolor=PALETTE['teal']),
                arrowprops=dict(arrowstyle='->', color=PALETTE['teal'], lw=1.1))

    ax.set_yticks(y); ax.set_yticklabels([o[0] for o in oracle_items], fontsize=8.2)
    ax.set_xlim(-0.88, 0.78)
    ax.set_xlabel('相对 A_init (23.4819 dB) 的 F4 ΔPSNR (dB)')
    ax.set_title('(a) v5.1 Step 0-A 零训练统计上界 Oracle 实测', pad=9)

    # Panel B：Step 1 骨干三臂短跑（30k）+ AffPSNR 去偏诊断
    ax = axes[1]
    # 分组柱：Val 9帧、Test 9帧、Test F4、以及 49 序列代表集 AffPSNR (来自实验报告 v5.1 §3.1 实测)
    arms = ['Arm-A\nOrthoAxial\n+2D-RoPE★', 'Arm-B\nOrthoAxial\n无PE', 'Arm-C\nPure-MDTA']
    x = np.arange(3)
    w = 0.25
    test_9f = [armA['nine_frame_psnr'], armB['nine_frame_psnr'], armC['nine_frame_psnr']]
    test_f4 = [armA['f4_psnr'], armB['f4_psnr'], armC['f4_psnr']]
    val_9f = [21.1884, 21.1676, 21.0530]  # 来自实验报告 v5.1 表 3（512×512 Val 最优）

    ax.bar(x - w, test_9f, width=w, color=PALETTE['navy'], label='Test 9帧 PSNR')
    ax.bar(x, test_f4, width=w, color=PALETTE['red'], label='Test F4 PSNR')
    ax.axhline(23.7846, color=PALETTE['navy'], linestyle=':', lw=1.1, alpha=0.75, label='A_init 60k (9帧 23.785)')
    ax.axhline(23.4819, color=PALETTE['red'], linestyle=':', lw=1.1, alpha=0.75, label='A_init 60k (F4 23.482)')

    for i in range(3):
        ax.text(x[i] - w, test_9f[i] + 0.008, f'{test_9f[i]:.4f}', ha='center', va='bottom', fontsize=7.8, rotation=90)
        ax.text(x[i], test_f4[i] + 0.008, f'{test_f4[i]:.4f}', ha='center', va='bottom', fontsize=7.8, rotation=90)

    # 角落清晰标注 Val 领先与 AffPSNR 结构上限实测（49 条代表序列）
    info_box = (
        'Step 1 (30k) 关键发现：\n'
        '• 2D-RoPE 净增益：Test 9帧 +0.080 / F4 +0.099 dB\n'
        '• Val 最优：Arm-A 21.1884 > Arm-C 21.0530 (+0.135)\n'
        '• 去偏结构上限 AffPSNR (仅30k已超A_init 60k)：\n'
        '   F0: 24.997 vs 24.911 (+0.086 dB)\n'
        '   F4: 24.236 vs 24.152 (+0.084 dB)'
    )
    ax.text(0.03, 0.04, info_box, transform=ax.transAxes, fontsize=7.6, va='bottom', ha='left',
            bbox=dict(boxstyle='round,pad=0.35', facecolor='#EBF5FB', edgecolor=PALETTE['blue'], alpha=0.95))

    ax.set_xticks(x - w / 2); ax.set_xticklabels(arms, fontsize=8.5)
    ax.set_ylim(23.02, 24.06)
    ax.set_ylabel('Test PSNR (dB)')
    ax.set_title('(b) Step 1 同参三臂短跑（~3.33M, 30k）', pad=9)
    ax.legend(loc='upper center', ncol=2, fontsize=7.2)

    # Panel C：U-Net Transformer (v5.1) vs UCAN 全分辨率架构推理效率突破
    ax = axes[2]
    eff_items = [
        ('UCAN\nA_init\n(0.68M)', 3.542, 8.90, PALETTE['slate']),
        ('UCAN\nHLR_v2\n(2.43M)', 3.654, 9.70, PALETTE['blue']),
        ('UCAN\nv3.1 E2\n(1.06M)', 3.672, 9.33, PALETTE['coral']),
        ('v5.1 S1\nSceneStat\n(3.39M)', smoke['stage2_9x512x512_bs1_ga2_ckpt14']['eval_fp32_sec_per_seq'],
         smoke['stage2_9x512x512_bs1_ga2_ckpt14']['eval_fp32_peak_allocated_gib'], PALETTE['teal']),
        ('v5.1 S2\n+Dict\n(3.45M)', smoke['stage2_dict_9x512x512_bs1_ga2_ckpt14']['eval_fp32_sec_per_seq'],
         smoke['stage2_dict_9x512x512_bs1_ga2_ckpt14']['eval_fp32_peak_allocated_gib'], PALETTE['red']),
    ]
    ex = np.arange(len(eff_items))
    w = 0.36
    lat = [e[1] for e in eff_items]
    mem = [e[2] for e in eff_items]
    ax.bar(ex - w / 2, lat, width=w, color=PALETTE['navy'], alpha=0.88, label='FP32 推理时延 (s/seq, 左轴)')
    for i, l_val in enumerate(lat):
        ax.text(ex[i] - w / 2, l_val + 0.08, f'{l_val:.2f}s', ha='center', va='bottom', fontsize=8.0, fontweight='bold')

    ax_r = ax.twinx()
    ax_r.spines['top'].set_visible(False)
    ax_r.spines['right'].set_visible(True)
    ax_r.bar(ex + w / 2, mem, width=w, color=PALETTE['teal'], alpha=0.80, label='推理峰值显存 Alloc (GiB, 右轴)')
    for i, m_val in enumerate(mem):
        ax_r.text(ex[i] + w / 2, m_val + 0.18, f'{m_val:.2f}G', ha='center', va='bottom', fontsize=7.9, color=PALETTE['teal'], fontweight='bold')

    ax.annotate('转向 U-Net Transformer\n参 3.2×，速 4.3–5.2×\n显存降 ~47%',
                xy=(3.55, 1.02), xytext=(2.58, 2.72),
                fontsize=7.8, fontweight='bold', color=PALETTE['red'],
                bbox=dict(boxstyle='round,pad=0.30', facecolor='#FDEDEC', edgecolor=PALETTE['red']),
                arrowprops=dict(arrowstyle='->', color=PALETTE['red'], lw=1.3))

    ax.set_xticks(ex); ax.set_xticklabels([e[0] for e in eff_items], fontsize=8.1)
    ax.set_ylim(0, 4.45)
    ax_r.set_ylim(0, 12.2)
    ax.set_ylabel('单序列推理耗时 (s / 9×512×512)')
    ax_r.set_ylabel('峰值分配显存 (GiB)', color=PALETTE['teal'])
    ax.set_title('(c) 架构代际效率突破：UCAN vs U-Net Transformer', pad=9)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc='upper right', fontsize=7.3)

    fig.suptitle('v5.1 APStat-Former（U-Net Transformer 路线）前沿进展与架构转向依据', fontsize=13.5, fontweight='bold', y=1.03)
    save_figure(fig, 'fig06_v5_apstat_progress')


def select_best_roi(gt_f4: np.ndarray, a_init_f4: np.ndarray, v31_f4: np.ndarray, size: int = 128) -> Tuple[int, int]:
    """在 F4 中心区域优先定位高纹理结构且存在清晰恢复差异的 ROI 窗口 (y0, x0)。"""
    h, w = gt_f4.shape
    # 计算局部梯度能量（代表清晰建筑/目标边缘与强散射）+ v3.1 改善幅度
    gy, gx = np.gradient(gt_f4.astype(np.float32))
    grad_mag = np.hypot(gy, gx)
    err_diff = np.abs(a_init_f4.astype(np.float32) - gt_f4.astype(np.float32)) - np.abs(v31_f4.astype(np.float32) - gt_f4.astype(np.float32))
    # 综合评分：强结构纹理为主 + 温和倾向 v3.1 改善区域
    score_map = uniform_filter(grad_mag, size=size) + 0.35 * uniform_filter(np.maximum(err_diff, 0.0), size=size)

    # 限制中心落在 F4 中部区域（避开极边缘，优先覆盖 k=1,2 中心条带）
    y_min, y_max = size // 2 + 24, h - size // 2 - 24
    x_min, x_max = 128, 384
    sub = score_map[y_min:y_max, x_min:x_max]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    cy, cx = y_min + int(iy), x_min + int(ix)
    y0 = max(0, min(h - size, cy - size // 2))
    x0 = max(0, min(w - size, cx - size // 2))
    return y0, x0


def compute_aff_psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    """去除全局标量亮度/对比度仿射偏移后的结构精度 AffPSNR（dB）。"""
    x = pred.astype(np.float64).ravel()
    y = gt.astype(np.float64).ravel()
    A = np.vstack([x, np.ones_like(x)]).T
    a, b = np.linalg.lstsq(A, y, rcond=None)[0]
    fit = np.clip(a * pred.astype(np.float64) + b, 0.0, 255.0)
    mse = float(np.mean((fit - gt.astype(np.float64)) ** 2))
    return float(10.0 * np.log10(255.0 ** 2 / mse)) if mse > 0 else 99.0


def plot_fig07_visual_comparisons() -> None:
    """图 7：基于 sampled_longstrips 生成全部 4 条真实长条带的 F4 视觉恢复、ROI 放大与残差热图对比。"""
    strip_root = ROOT / 'results' / 'sampled_longstrips'
    metrics_map: Dict[Tuple[str, str], Tuple[float, float]] = {}
    with (strip_root / 'metrics_summary.csv').open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            metrics_map[(row['sequence_name'], row['model_name'])] = (float(row['f4_psnr']), float(row['f4_ssim']))

    # 精选演进链（7 列）
    col_specs = [
        ('00_LQ', '1-bit 输入\n(LQ)'),
        ('04_A_init', 'A_init\n(单帧底座)'),
        ('05_v1_D1_best', 'v1 D1_best\n(跨帧Token)'),
        ('06_v2_HLR_v2_best', 'v2 HLR_v2\n(高频检索)'),
        ('08_v31_E2_WDSR', 'v3.1 E2_WDSR\n(SOTA 主力)'),
        ('14_v31_Causal_L1', 'v3.1 Causal_L1\n(在线流式)'),
        ('99_GT', '全精度真值\n(GT)'),
    ]

    scenes = [
        ('city1_histeq_rstart_001201_cstart_000001153', 'fig07_visual_city1_01', 'Test city1_histeq 样本 1（城区强散射结构）'),
        ('city1_histeq_rstart_005401_cstart_000004609', 'fig07_visual_city1_02', 'Test city1_histeq 样本 2（城区纹理与道路）'),
        ('sar_figure_rstart_001801_cstart_000004609', 'fig07_visual_sarfig_01', 'Val sar_figure 样本 1（大场景辐射偏移）'),
        ('sar_figure_rstart_003601_cstart_000000385', 'fig07_visual_sarfig_02', 'Val sar_figure 样本 2（低信噪困难区域）'),
    ]

    roi_size = 128
    # F4 位于 9 帧横向拼接图 [0..4608) 的第 4 帧 [2048, 2560)
    f4_x0, f4_x1 = 4 * 512, 5 * 512

    for seq_name, out_stem, scene_title in scenes:
        seq_dir = strip_root / seq_name
        imgs_f4 = {}
        for key, _ in col_specs:
            im = np.array(Image.open(seq_dir / f'{key}.png').convert('L'))
            imgs_f4[key] = im[:, f4_x0:f4_x1]

        gt_f4 = imgs_f4['99_GT']
        # sar_figure 样本 1 手动锁定在斜穿中部的清晰建筑/河岸带，避免落入右下角匀质草地
        if seq_name == 'sar_figure_rstart_001801_cstart_000004609':
            y0, x0 = 205, 145
        else:
            y0, x0 = select_best_roi(gt_f4, imgs_f4['04_A_init'], imgs_f4['08_v31_E2_WDSR'], size=roi_size)

        fig = plt.figure(figsize=(18.2, 8.6))
        gs = gridspec.GridSpec(3, 8, width_ratios=[1, 1, 1, 1, 1, 1, 1, 0.08], hspace=0.14, wspace=0.06)

        err_vmax = 40.0
        im_err_ref = None
        im_diff_ref = None

        row_titles = ['F4 整帧\n(512×512)', f'ROI 4× 放大\n({roi_size}×{roi_size})', '|Pred − GT|\n残差热图']

        for col_idx, (key, title) in enumerate(col_specs):
            arr = imgs_f4[key]
            roi = arr[y0:y0 + roi_size, x0:x0 + roi_size]

            # Row 0: F4 整帧 + ROI 框
            ax0 = fig.add_subplot(gs[0, col_idx])
            ax0.imshow(arr, cmap='gray', vmin=0, vmax=255)
            rect = patches.Rectangle((x0, y0), roi_size, roi_size, linewidth=1.6, edgecolor='#00E5FF', facecolor='none')
            ax0.add_patch(rect)
            if key == '99_GT':
                sub_lbl = f'GT μ={gt_f4.mean():.1f}'
            else:
                psnr_v, ssim_v = metrics_map[(seq_name, key)]
                aff_v = compute_aff_psnr(arr, gt_f4)
                sub_lbl = f'PSNR {psnr_v:.2f} | SSIM {ssim_v:.3f}\nAffPSNR {aff_v:.2f} dB'
            title_color = PALETTE['red'] if key == '08_v31_E2_WDSR' else ('#111111' if key == '99_GT' else '#2C3E50')
            ax0.set_title(f'{title}\n{sub_lbl}', fontsize=8.1, color=title_color,
                          fontweight='bold' if key in ('08_v31_E2_WDSR', '99_GT') else 'normal', pad=5)
            ax0.set_xticks([]); ax0.set_yticks([])
            for sp in ax0.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(PALETTE['red'] if key == '08_v31_E2_WDSR' else '#BDC3C7')
                sp.set_linewidth(2.0 if key == '08_v31_E2_WDSR' else 0.7)
            if col_idx == 0:
                ax0.set_ylabel(row_titles[0], fontsize=9.5, fontweight='bold')

            # Row 1: ROI 局部放大
            ax1 = fig.add_subplot(gs[1, col_idx])
            ax1.imshow(roi, cmap='gray', vmin=0, vmax=255)
            ax1.set_xticks([]); ax1.set_yticks([])
            for sp in ax1.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor('#00B8D4')
                sp.set_linewidth(1.4)
            if col_idx == 0:
                ax1.set_ylabel(row_titles[1], fontsize=9.5, fontweight='bold')

            # Row 2: 残差热图（GT 列展示 |A_init-GT| - |v3.1 E2-GT| 误差改善图）
            ax2 = fig.add_subplot(gs[2, col_idx])
            if key != '99_GT':
                err = np.abs(arr.astype(np.float32) - gt_f4.astype(np.float32))
                roi_err = err[y0:y0 + roi_size, x0:x0 + roi_size]
                im_err_ref = ax2.imshow(roi_err, cmap='inferno', vmin=0, vmax=err_vmax)
                mae_roi = float(roi_err.mean())
                ax2.set_xlabel(f'ROI MAE = {mae_roi:.2f}', fontsize=8.2,
                               color=PALETTE['red'] if key == '08_v31_E2_WDSR' else '#34495E',
                               fontweight='bold' if key == '08_v31_E2_WDSR' else 'normal')
            else:
                e_a = np.abs(imgs_f4['04_A_init'].astype(np.float32) - gt_f4.astype(np.float32))
                e_v = np.abs(imgs_f4['08_v31_E2_WDSR'].astype(np.float32) - gt_f4.astype(np.float32))
                diff_roi = (e_a - e_v)[y0:y0 + roi_size, x0:x0 + roi_size]
                im_diff_ref = ax2.imshow(diff_roi, cmap='RdBu_r', vmin=-15, vmax=15)
                ax2.set_xlabel('红=v3.1误差更小 | 蓝=A_init更小', fontsize=7.6, color=PALETTE['navy'], fontweight='bold')
            ax2.set_xticks([]); ax2.set_yticks([])
            for sp in ax2.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor('#BDC3C7')
                sp.set_linewidth(0.7)
            if col_idx == 0:
                ax2.set_ylabel(row_titles[2], fontsize=9.5, fontweight='bold')

        # 残差热图独立色条（右侧第 8 列）
        cax = fig.add_subplot(gs[2, 7])
        cbar = fig.colorbar(im_err_ref, cax=cax)
        cbar.set_label('|Pred − GT|\n(灰度级 0–40)', fontsize=8.3)
        cbar.ax.tick_params(labelsize=8.0)

        fig.suptitle(f'真实 SAR 序列中心低质量帧 F4 视觉恢复与残差对比 — {scene_title}\n序列：{seq_name}（ROI: y={y0}..{y0+roi_size}, x={x0}..{x0+roi_size}；AffPSNR 为去全局亮度偏移后的结构精度）',
                     fontsize=12.2, fontweight='bold', y=1.01)
        save_figure(fig, out_stem, subdir='visual')


def main() -> None:
    setup_matplotlib_style()
    plot_fig01_cross_gen_overview()
    plot_fig02_framewise_evolution()
    plot_fig03_v31_ablation()
    plot_fig04_causal_and_significance()
    plot_fig05_generalization_and_causal()
    plot_fig06_v5_apstat_progress()
    plot_fig07_visual_comparisons()
    print('All figures generated successfully.')


if __name__ == '__main__':
    main()
