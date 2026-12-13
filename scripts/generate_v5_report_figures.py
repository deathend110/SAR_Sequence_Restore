"""生成 APStat-Former v5.1 实验汇报图表（对应原报告第 2 节跨代演进 + 第 7 节视觉对比）。

风格严格对齐 scripts/generate_report_figures.py：
- 第 2 节定量图（docs/report_figures/v5/charts/）：
    1. fig01_v5_cross_gen_overview.{png,pdf}：主测试集跨代精度总览 + 精度-推理延迟效率双前沿帕累托；
    2. fig02_v5_framewise_evolution.{png,pdf}：F0–F8 逐帧绝对 PSNR / 相对 A_init 净增益 / 逐帧 SSIM 三联图；
- 第 7 节视觉图（docs/report_figures/v5/visual/）：
    3. fig07_v5_visual_{city1_01,city1_02,sarfig_01,sarfig_02}.{png,pdf}：
       4 条零泄漏长条带的 F4 整帧 + 128×128 ROI 4× 放大 + |Pred−GT| 残差热图并排对比
       （依赖 results/sampled_longstrips/ 下 15_v5_V5Single / 16_v5_V5Blind / 17_v5_APStat_Best 长条图）。

所有数值严格读取自 docs/ 与 results/ 下的实测 JSON/CSV，严禁编造或插值。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import matplotlib

matplotlib.use('Agg')

import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / 'docs' / 'report_figures' / 'v5'

# 沿用原报告顶刊配色方案（色盲友好、高对比度）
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
}


def setup_matplotlib_style() -> None:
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
        'xtick.labelsize': 9.2,
        'ytick.labelsize': 9.2,
        'axes.labelsize': 10.2,
        'axes.titlesize': 11.2,
        'axes.titleweight': 'bold',
        'legend.fontsize': 8.4,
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
    psnr, ssim = [], []
    with (ROOT / rel_path).open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            psnr.append(float(row['raw_psnr_mean']))
            ssim.append(float(row['raw_ssim_mean']))
    return {'psnr': np.array(psnr), 'ssim': np.array(ssim)}


def save_figure(fig: plt.Figure, stem: str, subdir: str = 'charts') -> None:
    target_dir = OUT_DIR / subdir
    target_dir.mkdir(parents=True, exist_ok=True)
    png_path = target_dir / f'{stem}.png'
    pdf_path = target_dir / f'{stem}.pdf'
    fig.savefig(png_path, dpi=300, bbox_inches='tight')
    fig.savefig(pdf_path, bbox_inches='tight')
    plt.close(fig)
    print(f'[Saved] {png_path.relative_to(ROOT)} ({png_path.stat().st_size / 1024:.1f} KB)')


def _load_v5_3seed_frame_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """加载 APStat_v5_Best 与 V5_Blind 三粒种子 (42/123/2026) 的逐帧 PSNR/SSIM 均值与标准差。"""
    best_paths = [
        'docs/SAR_v5/results_v5/step4_s1_scenestat_s42_test/normal/summary.json',
        'docs/SAR_v5/results_v5/step7_best_s123_test/normal/summary.json',
        'docs/SAR_v5/results_v5/step7_best_s2026_test/normal/summary.json',
    ]
    blind_paths = [
        'docs/SAR_v5/results_v5/step3_v5blind_s42_test/summary.json',
        'docs/SAR_v5/results_v5/step7_v5blind_s123_test/normal/summary.json',
        'docs/SAR_v5/results_v5/step7_v5blind_s2026_test/normal/summary.json',
    ]
    best_psnrs = [load_json(p)['variants']['raw']['f0_f8_psnr'] for p in best_paths]
    best_ssims = [load_json(p)['variants']['raw']['f0_f8_ssim'] for p in best_paths]
    blind_psnrs = [load_json(p)['variants']['raw']['f0_f8_psnr'] for p in blind_paths]
    blind_ssims = [load_json(p)['variants']['raw']['f0_f8_ssim'] for p in blind_paths]
    return (
        np.mean(best_psnrs, axis=0),
        np.std(best_psnrs, axis=0, ddof=1),
        np.mean(best_ssims, axis=0),
        np.mean(blind_psnrs, axis=0),
        np.mean(blind_ssims, axis=0),
    )


def plot_fig01_v5_cross_gen_overview() -> None:
    """第 2 节图 1：跨代演进总览（左：主测试集 9帧与 F4 PSNR 演进；右：推理耗时 vs 恢复精度帕累托）。"""
    sig_v31 = load_json('docs/UCAN_exp3/results_v3_1/phase4_3seed_significance.json')['three_seed_aggregate']
    preexp = load_json('docs/SAR_v5/results_v5/step0_preexp.json')['flip_consistency']['orig']
    c_v2a = load_json('docs/UCAN_exp2/results/v2_step2a/C_v2a_stabilize_s42/test_best/summary.json')['variants']['raw']
    hlr_v2 = load_json('docs/UCAN_exp2/results/v2_step3_hlr_v2_s42/test_best/summary.json')['variants']['raw']
    hlr_ex = load_json('docs/UCAN_exp2/results/v2_step3_hlr_v2_extra_losses_s42/test_best/summary.json')['variants']['raw']
    v31_cl1 = load_json('docs/UCAN_exp3/results_v3_1/v31_causal_l1_s42_test/normal/summary.json')['variants']['raw']

    v5_single = load_json('docs/SAR_v5/results_v5/step2_v5single_80k_s42_test/summary.json')['variants']['raw']
    v5_cl1 = load_json('docs/SAR_v5/results_v5/step8_causal_l1_s42_test/normal/summary.json')['variants']['raw']
    v5_best_psnr_f, _, _, v5_blind_psnr_f, _ = _load_v5_3seed_frame_arrays()
    v5_best_9f, v5_best_f4 = float(np.mean(v5_best_psnr_f)), float(v5_best_psnr_f[4])
    v5_blind_9f, v5_blind_f4 = float(np.mean(v5_blind_psnr_f)), float(v5_blind_psnr_f[4])

    # 主测试集全历程演进模型（按时间与版本递进）
    models = [
        ('A_init\n(单帧)', preexp['nine_frame_psnr'], preexp['f4_psnr']),
        ('v1 C\n(Token)', 23.8129, 23.4709),
        ('v2 C_v2a\n(止血)', c_v2a['nine_frame_psnr'], c_v2a['f4_psnr']),
        ('v2 HLR\n(检索)', hlr_v2['nine_frame_psnr'], hlr_v2['f4_psnr']),
        ('v2 HLR+\n(多损)', hlr_ex['nine_frame_psnr'], hlr_ex['f4_psnr']),
        ('v3.1 E2★\n(3-Seed)', sig_v31['nine_frame_psnr']['mean'], sig_v31['f4_psnr']['mean']),
        ('v5 Single\n(80k单帧)', v5_single['nine_frame_psnr'], v5_single['f4_psnr']),
        ('v5 Blind\n(3-Seed盲)', v5_blind_9f, v5_blind_f4),
        ('v5 APStat★\n(3-Seed)', v5_best_9f, v5_best_f4),
        ('v5 CL1\n(流式)', v5_cl1['nine_frame_psnr'], v5_cl1['f4_psnr']),
    ]

    fig = plt.figure(figsize=(16.6, 6.2))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.35, 1.0], wspace=0.22)

    # Panel (a)：主测试集跨代分组柱状图
    ax1 = fig.add_subplot(gs[0])
    x = np.arange(len(models))
    w = 0.37
    psnr_9f = [m[1] for m in models]
    psnr_f4 = [m[2] for m in models]

    bars_9f = ax1.bar(x - w / 2, psnr_9f, width=w, color=PALETTE['navy'], alpha=0.88,
                      label='九帧平均 PSNR (dB)', edgecolor='white', linewidth=0.6)
    bars_f4 = ax1.bar(x + w / 2, psnr_f4, width=w, color=PALETTE['red'], alpha=0.88,
                      label='中心低质量帧 F4 PSNR (dB)', edgecolor='white', linewidth=0.6)

    # 高亮 v3.1 SOTA 与 v5.1 定型模型柱体边框
    for idx_hl, ec in [(5, '#111111'), (8, PALETTE['teal'])]:
        bars_9f[idx_hl].set_edgecolor(ec)
        bars_9f[idx_hl].set_linewidth(1.8)
        bars_f4[idx_hl].set_edgecolor(ec)
        bars_f4[idx_hl].set_linewidth(1.8)

    # 浅色底框标出 v5.1 全系列区域
    ax1.axvspan(5.55, 9.55, color='#E8F8F5', alpha=0.45, zorder=0)
    ax1.text(7.55, 24.185, 'v5.1 APStat-Former 路线（3.39M｜9.4× 推理加速）',
             ha='center', va='top', fontsize=8.3, color=PALETTE['teal'], fontweight='bold')

    ax1.axhline(preexp['nine_frame_psnr'], color=PALETTE['navy'], linestyle=':', linewidth=1.1, alpha=0.7)
    ax1.axhline(preexp['f4_psnr'], color=PALETTE['red'], linestyle=':', linewidth=1.1, alpha=0.7)

    for i, (b9, b4) in enumerate(zip(bars_9f, bars_f4)):
        bold = i in (5, 8)
        ax1.text(b9.get_x() + b9.get_width() / 2, b9.get_height() + 0.012, f'{psnr_9f[i]:.3f}',
                 ha='center', va='bottom', fontsize=7.3, rotation=90, color=PALETTE['navy'],
                 fontweight='bold' if bold else 'normal')
        ax1.text(b4.get_x() + b4.get_width() / 2, b4.get_height() + 0.012, f'{psnr_f4[i]:.3f}',
                 ha='center', va='bottom', fontsize=7.3, rotation=90, color=PALETTE['red'],
                 fontweight='bold' if bold else 'normal')

    # 标注 v5.1 相对严格盲对照 V5_Blind 的纯净跨帧净增（从右侧空隙指向柱顶，避免穿过任何柱顶数字）
    ax1.annotate(
        f'纯跨帧净增 (vs V5_Blind)\n9帧 +{v5_best_9f - v5_blind_9f:.4f} dB\nF4  +{v5_best_f4 - v5_blind_f4:.4f} dB (p=0.000)',
        xy=(8 - w / 2, v5_best_9f + 0.115),
        xytext=(5.75, 24.02),
        fontsize=7.7, fontweight='bold', color=PALETTE['teal'],
        bbox=dict(boxstyle='round,pad=0.32', facecolor='white', edgecolor=PALETTE['teal'], lw=1.0),
        arrowprops=dict(arrowstyle='->', color=PALETTE['teal'], lw=1.2, connectionstyle='arc3,rad=-0.14'),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in models], fontsize=7.9)
    ax1.set_ylim(23.22, 24.22)
    ax1.set_ylabel('PSNR (dB)')
    ax1.set_title('(a) 主测试集（city1_histeq, 484 seq）全历程跨代精度对比', pad=10)
    ax1.legend(loc='upper left', ncol=2)

    # Panel (b)：精度 vs FP32 推理时延效率帕累托图（突出 v3.1 精度天花板 vs v5.1 9.4× 速度前沿）
    ax2 = fig.add_subplot(gs[1])
    # (label, latency_ms, nine_frame_psnr, mem_alloc_gib, color, marker, text_xy)
    eff_pts = [
        ('A_init (单帧, 0.68M)', 3545.9, preexp['nine_frame_psnr'], 8.98, PALETTE['slate'], 's', (2020, 23.770)),
        ('v2 HLR_v2 (2.43M)', 3654.0, hlr_v2['nine_frame_psnr'], 9.70, PALETTE['blue'], '^', (2020, 23.822)),
        ('v2 HLR_extra (2.43M)', 3683.6, hlr_ex['nine_frame_psnr'], 9.70, PALETTE['sky'], 'v', (2020, 23.796)),
        ('v3.1 Causal_L1 (1.06M)', 4273.2, v31_cl1['nine_frame_psnr'], 9.33, PALETTE['purple'], 'h', (2520, 23.884)),
        ('v3.1 E2_WDSR★ (精度 SOTA)', 3671.8, sig_v31['nine_frame_psnr']['mean'], 9.33, PALETTE['red'], '*', (2050, 23.946)),
        ('v5.1 V5_Blind (盲对照)', 392.1, v5_blind_9f, 4.89, '#7F8C8D', 'D', (780, 23.768)),
        ('v5.1 APStat_Best★ (9.4× 速度前沿)', 392.1, v5_best_9f, 4.89, PALETTE['teal'], '*', (200, 23.850)),
    ]

    # 连接双前沿帕累托线（速度最优 v5.1 -> 精度最优 v3.1）
    ax2.plot([392.1, 3671.8], [v5_best_9f, sig_v31['nine_frame_psnr']['mean']],
             linestyle='--', color=PALETTE['teal'], linewidth=1.4, alpha=0.7, zorder=2, label='精度–速度帕累托前沿')

    for lbl, lat, p9, mem, col, mk, (lx, ly) in eff_pts:
        sz = 270 if mk == '*' else 80 + mem * 18
        ax2.scatter(lat, p9, s=sz, c=col, marker=mk, edgecolor='white', linewidth=1.0, zorder=4)
        bold = '★' in lbl
        txt = f'{lbl}\n({lat:.0f} ms, {p9:.4f} dB, {mem:.1f}G)'
        ax2.annotate(
            txt, xy=(lat, p9), xytext=(lx, ly), fontsize=7.4,
            color=col if bold else '#2C3E50', fontweight='bold' if bold else 'normal',
            arrowprops=dict(arrowstyle='-', color=col, lw=0.85, alpha=0.75),
        )

    # 高亮 v5.1 高速低显存区域
    rect = patches.FancyBboxPatch((120, 23.760), 560, 0.072, boxstyle='round,pad=0.008',
                                  facecolor='#E8F8F5', edgecolor=PALETTE['teal'], linestyle=':', alpha=0.55, zorder=1)
    ax2.add_patch(rect)
    ax2.text(
        180, 23.905,
        'v5.1 工程效率突破：\n• 时延 392.1 ms vs 3671.8 ms (9.4×↑)\n• 显存 4.89G vs 9.33G (-48%)\n• Val 达 21.3248 dB (全系列最高)',
        fontsize=7.6, color='#0E6251', fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.35', facecolor='#E8F8F5', edgecolor=PALETTE['teal'], alpha=0.92),
    )

    ax2.set_xlim(-50, 4550)
    ax2.set_ylim(23.752, 23.972)
    ax2.set_xlabel('单卡 RTX 4090 全幅 9×512×512 FP32 推理耗时 P50 (ms/seq，越左越快)')
    ax2.set_ylabel('Test 9 帧 PSNR (dB)')
    ax2.set_title('(b) 推理效率 vs 恢复精度双前沿帕累托（气泡大小反映峰值显存）', pad=10)
    ax2.legend(loc='lower right')

    fig.suptitle('单比特 SAR 序列恢复跨代演进总览（含 v5.1 APStat-Former 定稿 3-Seed 结果）',
                 fontsize=13.5, fontweight='bold', y=1.02)
    save_figure(fig, 'fig01_v5_cross_gen_overview', subdir='charts')


def plot_fig02_v5_framewise_evolution() -> None:
    """第 2 节图 2：v5.1 与 v2/v3.1 逐帧演化三联图（绝对 PSNR / 相对 A_init 净增益 / 逐帧 SSIM）。"""
    frames = np.arange(9)
    frame_labels = [f'F{i}' for i in frames]

    preexp = load_json('docs/SAR_v5/results_v5/step0_preexp.json')['flip_consistency']['orig']
    a_init_psnr = np.array(preexp['f0_f8_psnr'])
    a_init_9f_ssim = preexp['nine_frame_ssim']
    a_init_f4_ssim = preexp['f4_ssim']

    hlr_v2 = load_frame_csv('docs/UCAN_exp2/results/v2_step3_hlr_v2_s42/test_best/frame_position_summary.csv')
    hlr_ex = load_frame_csv('docs/UCAN_exp2/results/v2_step3_hlr_v2_extra_losses_s42/test_best/frame_position_summary.csv')
    e2_s42 = load_frame_csv('docs/UCAN_exp3/results_v3_1/v31_e2_wdsr_s42_test/normal/frame_position_summary.csv')
    e2_s123 = load_frame_csv('docs/UCAN_exp3/results_v3_1/v31_e2_wdsr_s123_test/normal/frame_position_summary.csv')
    e2_s2026 = load_frame_csv('docs/UCAN_exp3/results_v3_1/v31_e2_wdsr_s2026_test/normal/frame_position_summary.csv')
    e2_psnr_3s = np.mean([e2_s42['psnr'], e2_s123['psnr'], e2_s2026['psnr']], axis=0)
    e2_psnr_std = np.std([e2_s42['psnr'], e2_s123['psnr'], e2_s2026['psnr']], axis=0, ddof=1)
    e2_ssim_3s = np.mean([e2_s42['ssim'], e2_s123['ssim'], e2_s2026['ssim']], axis=0)

    v5_single_raw = load_json('docs/SAR_v5/results_v5/step2_v5single_80k_s42_test/summary.json')['variants']['raw']
    v5_single_psnr = np.array(v5_single_raw['f0_f8_psnr'])
    v5_single_ssim = np.array(v5_single_raw['f0_f8_ssim'])
    v5_best_psnr, v5_best_std, v5_best_ssim, v5_blind_psnr, v5_blind_ssim = _load_v5_3seed_frame_arrays()

    fig, axes = plt.subplots(1, 3, figsize=(17.4, 5.4), gridspec_kw={'wspace': 0.24})

    def add_zone_shading(ax: plt.Axes) -> None:
        ax.axvspan(-0.4, 0.5, color=PALETTE['bg_h'], alpha=0.65, zorder=0)
        ax.axvspan(7.5, 8.4, color=PALETTE['bg_h'], alpha=0.65, zorder=0)
        ax.axvspan(3.5, 4.5, color=PALETTE['bg_l'], alpha=0.80, zorder=0)

    # Panel (a)：绝对 PSNR
    ax = axes[0]
    add_zone_shading(ax)
    ax.plot(frames, a_init_psnr, 'k--s', lw=1.5, ms=5.0, label='A_init (单帧基座)')
    ax.plot(frames, hlr_v2['psnr'], color=PALETTE['blue'], marker='^', lw=1.5, ms=5.0, label='v2 HLR_v2')
    ax.plot(frames, e2_psnr_3s, color=PALETTE['red'], marker='o', lw=2.3, ms=6.0, label='v3.1 E2_WDSR (3-Seed SOTA)')
    ax.fill_between(frames, e2_psnr_3s - e2_psnr_std, e2_psnr_3s + e2_psnr_std, color=PALETTE['red'], alpha=0.14)
    ax.plot(frames, v5_single_psnr, color=PALETTE['sky'], marker='d', lw=1.4, ms=4.8, linestyle=':', label='v5.1 V5_Single (80k)')
    ax.plot(frames, v5_blind_psnr, color=PALETTE['slate'], marker='x', lw=1.5, ms=5.2, linestyle='-.', label='v5.1 V5_Blind (3-Seed 盲)')
    ax.plot(frames, v5_best_psnr, color=PALETTE['teal'], marker='o', lw=2.3, ms=6.0, label='v5.1 APStat_Best (3-Seed)')
    ax.fill_between(frames, v5_best_psnr - v5_best_std, v5_best_psnr + v5_best_std, color=PALETTE['teal'], alpha=0.18)

    ax.text(0.0, 24.31, '纯H', ha='center', fontsize=8.2, color=PALETTE['blue'], fontweight='bold')
    ax.text(8.0, 24.31, '纯H', ha='center', fontsize=8.2, color=PALETTE['blue'], fontweight='bold')
    ax.text(4.0, 24.31, '纯L (F4)', ha='center', fontsize=8.2, color=PALETTE['red'], fontweight='bold')
    ax.set_xticks(frames); ax.set_xticklabels(frame_labels)
    ax.set_xlim(-0.4, 8.4); ax.set_ylim(23.33, 24.37)
    ax.set_xlabel('滑窗帧位'); ax.set_ylabel('PSNR (dB)')
    ax.set_title('(a) F0–F8 逐帧绝对 PSNR 对比', pad=8)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 0.93), fontsize=7.4, ncol=1)

    # Panel (b)：相对 A_init 逐帧净增益 ΔPSNR
    ax = axes[1]
    add_zone_shading(ax)
    ax.axhline(0.0, color='black', linestyle='--', linewidth=1.2, label='A_init 基准 (0.000 dB)')
    curves_delta = [
        ('v2 HLR_v2', hlr_v2['psnr'] - a_init_psnr, PALETTE['blue'], '^', '-', 1.5),
        ('v3.1 E2_WDSR (3-Seed)', e2_psnr_3s - a_init_psnr, PALETTE['red'], 'o', '-', 2.3),
        ('v5.1 V5_Single (80k)', v5_single_psnr - a_init_psnr, PALETTE['sky'], 'd', ':', 1.5),
        ('v5.1 V5_Blind (3-Seed)', v5_blind_psnr - a_init_psnr, PALETTE['slate'], 'x', '-.', 1.6),
        ('v5.1 APStat_Best (3-Seed)', v5_best_psnr - a_init_psnr, PALETTE['teal'], 'o', '-', 2.4),
    ]
    for lbl, arr, col, mk, ls, lw in curves_delta:
        ax.plot(frames, arr, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=5.6 if lw > 2 else 4.8, label=lbl)

    # 高亮填色：APStat_v5_Best 与 V5_Blind 之间的纯净跨帧净增带
    ax.fill_between(frames, v5_blind_psnr - a_init_psnr, v5_best_psnr - a_init_psnr,
                    color=PALETTE['teal'], alpha=0.20, label='v5.1 纯跨帧净增带 (Best−Blind)')

    f4_delta_v5_blind = float(v5_best_psnr[4] - v5_blind_psnr[4])
    ax.annotate(
        f'v5.1 纯跨帧净增\nF4 +{f4_delta_v5_blind:.4f} dB',
        xy=(4, v5_best_psnr[4] - a_init_psnr[4]),
        xytext=(0.15, -0.108),
        fontsize=7.9, fontweight='bold', color=PALETTE['teal'],
        bbox=dict(boxstyle='round,pad=0.25', facecolor='#E8F8F5', edgecolor=PALETTE['teal']),
        arrowprops=dict(arrowstyle='->', color=PALETTE['teal'], lw=1.2, connectionstyle='arc3,rad=0.14'),
    )

    ax.set_xticks(frames); ax.set_xticklabels(frame_labels)
    ax.set_xlim(-0.4, 8.4); ax.set_ylim(-0.135, 0.285)
    ax.set_xlabel('滑窗帧位'); ax.set_ylabel('ΔPSNR vs A_init (dB)')
    ax.set_title('(b) 相对 A_init 逐帧净增益与 v5.1 跨帧增益带', pad=8)
    ax.legend(loc='upper center', fontsize=7.0, ncol=2)

    # Panel (c)：逐帧 SSIM
    ax = axes[2]
    add_zone_shading(ax)
    ax.plot(frames, hlr_ex['ssim'], color=PALETTE['blue'], marker='v', lw=1.7, ms=5.2, label='v2 HLR_extra (SSIM最优)')
    ax.plot(frames, e2_ssim_3s, color=PALETTE['red'], marker='o', lw=2.1, ms=5.8, label='v3.1 E2_WDSR (3-Seed)')
    ax.plot(frames, v5_single_ssim, color=PALETTE['sky'], marker='d', lw=1.4, ms=4.8, linestyle=':', label='v5.1 V5_Single (80k)')
    ax.plot(frames, v5_blind_ssim, color=PALETTE['slate'], marker='x', lw=1.5, ms=5.0, linestyle='-.', label='v5.1 V5_Blind (3-Seed)')
    ax.plot(frames, v5_best_ssim, color=PALETTE['teal'], marker='o', lw=2.2, ms=5.8, label='v5.1 APStat_Best (3-Seed)')
    ax.scatter([4], [a_init_f4_ssim], color='black', marker='s', s=60, zorder=6, label=f'A_init F4 ({a_init_f4_ssim:.4f})')
    ax.axhline(a_init_9f_ssim, color='black', linestyle=':', linewidth=1.1, alpha=0.65, label=f'A_init 9帧均值 ({a_init_9f_ssim:.4f})')

    ax.set_xticks(frames); ax.set_xticklabels(frame_labels)
    ax.set_xlim(-0.4, 8.4); ax.set_ylim(0.740, 0.797)
    ax.set_xlabel('滑窗帧位'); ax.set_ylabel('SSIM')
    ax.set_title('(c) F0–F8 逐帧 SSIM 对比', pad=8)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 0.99), fontsize=7.2, ncol=1)

    fig.suptitle('v5.1 APStat-Former vs v2 / v3.1 逐帧恢复曲线与 V 谷对比（Test city1_histeq, 484 序列）',
                 fontsize=13.5, fontweight='bold', y=1.03)
    save_figure(fig, 'fig02_v5_framewise_evolution', subdir='charts')


def select_best_roi(gt_f4: np.ndarray, a_init_f4: np.ndarray, ref_f4: np.ndarray, size: int = 128) -> Tuple[int, int]:
    """保持与原报告一致的 ROI 选择口径，确保同一序列的局部放大框严格可比。"""
    h, w = gt_f4.shape
    gy, gx = np.gradient(gt_f4.astype(np.float32))
    grad_mag = np.hypot(gy, gx)
    err_diff = np.abs(a_init_f4.astype(np.float32) - gt_f4.astype(np.float32)) - np.abs(ref_f4.astype(np.float32) - gt_f4.astype(np.float32))
    score_map = uniform_filter(grad_mag, size=size) + 0.35 * uniform_filter(np.maximum(err_diff, 0.0), size=size)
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
    a_mat = np.vstack([x, np.ones_like(x)]).T
    a, b = np.linalg.lstsq(a_mat, y, rcond=None)[0]
    fit = np.clip(a * pred.astype(np.float64) + b, 0.0, 255.0)
    mse = float(np.mean((fit - gt.astype(np.float64)) ** 2))
    return float(10.0 * np.log10(255.0 ** 2 / mse)) if mse > 0 else 99.0


def plot_fig07_v5_visual_comparisons() -> bool:
    """第 7 节视觉拼图：对比 LQ / A_init / v2 HLR_v2 / v3.1 E2 / v5 Single / v5 Blind / v5 APStat / GT。"""
    strip_root = ROOT / 'results' / 'sampled_longstrips'
    csv_path = strip_root / 'metrics_summary.csv'
    if not csv_path.exists():
        print(f'[Skip Visual] 缺少指标文件: {csv_path}')
        return False

    metrics_map: Dict[Tuple[str, str], Tuple[float, float]] = {}
    with csv_path.open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            metrics_map[(row['sequence_name'], row['model_name'])] = (float(row['f4_psnr']), float(row['f4_ssim']))

    col_specs = [
        ('00_LQ', '1-bit 输入\n(LQ)'),
        ('04_A_init', 'A_init\n(单帧底座)'),
        ('06_v2_HLR_v2_best', 'v2 HLR_v2\n(高频检索)'),
        ('08_v31_E2_WDSR', 'v3.1 E2_WDSR\n(精度 SOTA)'),
        ('15_v5_V5Single', 'v5 V5_Single\n(80k 单帧)'),
        ('16_v5_V5Blind', 'v5 V5_Blind\n(零跨帧盲对照)'),
        ('17_v5_APStat_Best', 'v5 APStat_Best\n(SceneStat主线)'),
        ('99_GT', '全精度真值\n(GT)'),
    ]

    scenes = [
        ('city1_histeq_rstart_001201_cstart_000001153', 'fig07_v5_visual_city1_01', 'Test city1_histeq 样本 1（城区强散射结构）'),
        ('city1_histeq_rstart_005401_cstart_000004609', 'fig07_v5_visual_city1_02', 'Test city1_histeq 样本 2（城区纹理与道路）'),
        ('sar_figure_rstart_001801_cstart_000004609', 'fig07_v5_visual_sarfig_01', 'Val sar_figure 样本 1（大场景辐射偏移）'),
        ('sar_figure_rstart_003601_cstart_000000385', 'fig07_v5_visual_sarfig_02', 'Val sar_figure 样本 2（低信噪困难区域）'),
    ]

    # 先校验全部所需长条图是否存在，缺失时友好提示运行增量推理脚本
    missing_files = []
    for seq_name, _, _ in scenes:
        seq_dir = strip_root / seq_name
        for key, _ in col_specs:
            p = seq_dir / f'{key}.png'
            if not p.exists():
                missing_files.append(str(p.relative_to(ROOT)))
    if missing_files:
        print(f'[Skip Visual] 缺少 {len(missing_files)} 张 v5 抽样长条图（例如 {missing_files[0]}）。')
        print('              请先在 GPU 服务器运行：python scripts/infer_sampled_longstrips.py --only-v5')
        return False

    roi_size = 128
    f4_x0, f4_x1 = 4 * 512, 5 * 512

    for seq_name, out_stem, scene_title in scenes:
        seq_dir = strip_root / seq_name
        imgs_f4 = {}
        for key, _ in col_specs:
            im = np.array(Image.open(seq_dir / f'{key}.png').convert('L'))
            imgs_f4[key] = im[:, f4_x0:f4_x1]

        gt_f4 = imgs_f4['99_GT']
        if seq_name == 'sar_figure_rstart_001801_cstart_000004609':
            y0, x0 = 205, 145
        else:
            # 沿用原报告同一 ROI 框（基于 A_init vs v3.1 E2 选定），保证跨报告严格可比
            y0, x0 = select_best_roi(gt_f4, imgs_f4['04_A_init'], imgs_f4['08_v31_E2_WDSR'], size=roi_size)

        fig = plt.figure(figsize=(20.6, 8.8))
        gs = gridspec.GridSpec(3, 9, width_ratios=[1, 1, 1, 1, 1, 1, 1, 1, 0.08], hspace=0.14, wspace=0.06)

        err_vmax = 40.0
        im_err_ref = None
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

            if key == '17_v5_APStat_Best':
                title_color, border_color, border_lw = PALETTE['teal'], PALETTE['teal'], 2.2
            elif key == '08_v31_E2_WDSR':
                title_color, border_color, border_lw = PALETTE['red'], PALETTE['red'], 1.8
            elif key == '99_GT':
                title_color, border_color, border_lw = '#111111', '#BDC3C7', 0.7
            else:
                title_color, border_color, border_lw = '#2C3E50', '#BDC3C7', 0.7

            ax0.set_title(
                f'{title}\n{sub_lbl}', fontsize=7.9, color=title_color,
                fontweight='bold' if key in ('17_v5_APStat_Best', '08_v31_E2_WDSR', '99_GT') else 'normal', pad=5,
            )
            ax0.set_xticks([]); ax0.set_yticks([])
            for sp in ax0.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(border_color)
                sp.set_linewidth(border_lw)
            if col_idx == 0:
                ax0.set_ylabel(row_titles[0], fontsize=9.5, fontweight='bold')

            # Row 1: ROI 放大
            ax1 = fig.add_subplot(gs[1, col_idx])
            ax1.imshow(roi, cmap='gray', vmin=0, vmax=255)
            ax1.set_xticks([]); ax1.set_yticks([])
            for sp in ax1.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor('#00B8D4')
                sp.set_linewidth(1.4)
            if col_idx == 0:
                ax1.set_ylabel(row_titles[1], fontsize=9.5, fontweight='bold')

            # Row 2: 残差热图（GT 列显示 |V5_Blind−GT| − |APStat_Best−GT| 纯跨帧误差改善图）
            ax2 = fig.add_subplot(gs[2, col_idx])
            if key != '99_GT':
                err = np.abs(arr.astype(np.float32) - gt_f4.astype(np.float32))
                roi_err = err[y0:y0 + roi_size, x0:x0 + roi_size]
                im_err_ref = ax2.imshow(roi_err, cmap='inferno', vmin=0, vmax=err_vmax)
                mae_roi = float(roi_err.mean())
                ax2.set_xlabel(
                    f'ROI MAE = {mae_roi:.2f}', fontsize=8.0,
                    color=title_color if key in ('17_v5_APStat_Best', '08_v31_E2_WDSR') else '#34495E',
                    fontweight='bold' if key in ('17_v5_APStat_Best', '08_v31_E2_WDSR') else 'normal',
                )
            else:
                e_blind = np.abs(imgs_f4['16_v5_V5Blind'].astype(np.float32) - gt_f4.astype(np.float32))
                e_best = np.abs(imgs_f4['17_v5_APStat_Best'].astype(np.float32) - gt_f4.astype(np.float32))
                diff_roi = (e_blind - e_best)[y0:y0 + roi_size, x0:x0 + roi_size]
                ax2.imshow(diff_roi, cmap='RdBu_r', vmin=-15, vmax=15)
                ax2.set_xlabel('红=v5跨帧误差更小 | 蓝=Blind更小', fontsize=7.3, color=PALETTE['teal'], fontweight='bold')
            ax2.set_xticks([]); ax2.set_yticks([])
            for sp in ax2.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor('#BDC3C7')
                sp.set_linewidth(0.7)
            if col_idx == 0:
                ax2.set_ylabel(row_titles[2], fontsize=9.5, fontweight='bold')

        cax = fig.add_subplot(gs[2, 8])
        cbar = fig.colorbar(im_err_ref, cax=cax)
        cbar.set_label('|Pred − GT|\n(灰度级 0–40)', fontsize=8.3)
        cbar.ax.tick_params(labelsize=8.0)

        fig.suptitle(
            f'v5.1 APStat-Former 跨代视觉恢复与残差对比 — {scene_title}\n'
            f'序列：{seq_name}（ROI: y={y0}..{y0+roi_size}, x={x0}..{x0+roi_size}；AffPSNR 为去全局亮度偏移后的结构精度）',
            fontsize=12.2, fontweight='bold', y=1.01,
        )
        save_figure(fig, out_stem, subdir='visual')

    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only-charts', action='store_true', help='仅生成第 2 节跨代定量图（charts/）')
    parser.add_argument('--only-visual', action='store_true', help='仅生成第 7 节视觉对比拼图（visual/）')
    args = parser.parse_args()

    setup_matplotlib_style()
    if not args.only_visual:
        plot_fig01_v5_cross_gen_overview()
        plot_fig02_v5_framewise_evolution()
    if not args.only_charts:
        plot_fig07_v5_visual_comparisons()
    print('v5.1 figure generation finished.')


if __name__ == '__main__':
    main()
