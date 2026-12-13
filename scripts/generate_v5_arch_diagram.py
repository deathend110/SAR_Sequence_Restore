"""绘制与原版 UCAN 论文及 V1/V2/V3.1 架构图风格严格一致的 APStat-Former (v5.1) 网络架构图。

设计规范完全复刻 scripts/generate_arch_diagrams.py（白底 + 柔和粉彩虚线分组框 +
圆角算子块 + 3D 堆叠特征张量 + 标准算子圆圈 + 右侧统一图例栏）。
所有模块与参数量严格对齐 basicsr/archs/apstat_former_arch.py 与 apstat_seq_modules.py。
输出 300 DPI PNG 与矢量 PDF 至 docs/report_figures/v5/arch/arch_04_v5_apstat_former.{png,pdf}。
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate_arch_diagrams import (
    UCAN_STYLE,
    draw_arrow,
    draw_circle_op,
    draw_group,
    draw_legend_sidebar,
    draw_op,
    draw_poly_arrow,
    draw_tensor_stack,
    new_canvas,
    setup_style,
)

OUT_DIR = ROOT / 'docs' / 'report_figures' / 'v5' / 'arch'


def save_v5_arch(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUT_DIR / f'{stem}.png'
    pdf_path = OUT_DIR / f'{stem}.pdf'
    fig.savefig(png_path, dpi=300, bbox_inches='tight', pad_inches=0.08)
    fig.savefig(pdf_path, bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)
    print(f'[Saved] {png_path.relative_to(ROOT)} ({png_path.stat().st_size / 1024:.1f} KB)')


def draw_arch04_v5_apstat_former() -> None:
    """图 A4：APStat-Former v5.1（全宽孔径条件化多尺度场景统计 Transformer，3.394M）。"""
    fig, ax = new_canvas(17.8, 10.3, (0, 19.8), (0, 11.45))

    # =========================================================================
    # 上半区 (a)：APStat-Former v5.1 端到端宏观架构（4-Level U-Net Transformer）
    # =========================================================================
    draw_group(
        ax, 0.2, 5.25, 17.65, 5.95,
        title='(a) APStat-Former v5.1 宏架构：全宽 U-Net Transformer + 全层 ColumnAdaLN-Zero + SceneStat-AdaLN（总参 3.394M｜FP32 392.1 ms/seq, 9.4×↑）',
        bg=UCAN_STYLE['grp_white_bg'], bd=UCAN_STYLE['grp_white_bd'], fontsize=9.0,
    )

    # 输入张量与 600px 合成孔径先验
    y_top = 8.95
    y_mid = 7.40
    y_lat = 5.95

    draw_tensor_stack(ax, 0.85, y_top, fc='#C8E6C9', ec='#2E7D32', label='X', sublabel='9帧 LQ\n[B,9,1,H,W]')
    draw_op(
        ax, 0.95, y_mid - 0.15, 1.25, 0.92,
        '600px 合成孔径\n物理先验 P_ap\n[q_ap, |∂q_ap|]\n(L1~L4 多尺度)',
        fc=UCAN_STYLE['op_green'], ec='#2E7D32', fontsize=6.8, bold=True,
    )
    draw_circle_op(ax, 1.92, y_top, 'C', r=0.17, fontsize=9.5)
    draw_arrow(ax, (1.18, y_top), (1.75, y_top))
    draw_poly_arrow(ax, [(0.95, y_mid + 0.31), (0.95, y_top - 0.55), (1.92, y_top - 0.55), (1.92, y_top - 0.17)],
                    color='#2E7D32', ls='--')

    # Stem
    draw_op(ax, 2.85, y_top, 1.05, 0.72, 'Stem\nConv3×3\n3 → 32', fc=UCAN_STYLE['op_green'], fontsize=7.2, bold=True)
    draw_arrow(ax, (2.09, y_top), (2.32, y_top))

    # Encoder 分组框（左半 U-Net）
    draw_group(
        ax, 3.60, 5.45, 3.85, 4.55,
        title='Encoder（逐列 AdaLN-Zero: P_ap）',
        bg=UCAN_STYLE['grp_blue_bg'], bd=UCAN_STYLE['grp_blue_bd'], fontsize=7.6, title_pos='top_center',
    )
    draw_op(ax, 5.52, 9.10, 3.35, 0.62, 'Enc1 (1×, C=32, 2×GatedMDTA, h=2)', fc=UCAN_STYLE['op_blue'], fontsize=7.1, bold=True)
    draw_op(ax, 5.52, 8.05, 3.35, 0.62, 'Enc2 (1/2×, C=64, 3×GatedMDTA, h=4)', fc=UCAN_STYLE['op_blue'], fontsize=7.1, bold=True)
    draw_op(ax, 5.52, 7.00, 3.35, 0.62, 'Enc3 (1/4×, C=96, 3×OrthoAxial+RoPE, h=4)', fc=UCAN_STYLE['op_orange'], fontsize=6.9, bold=True)
    draw_op(ax, 5.52, 5.95, 3.35, 0.62, 'Latent_Pre (1/8×, C=160, 2×OrthoAxial+RoPE)', fc=UCAN_STYLE['op_orange'], fontsize=6.8, bold=True)

    draw_arrow(ax, (3.38, y_top), (3.84, 9.10))
    # Encoder 下采样箭头
    for y_from, y_to, lbl in [(8.79, 8.36, 'Down 2×'), (7.74, 7.31, 'Down 2×'), (6.69, 6.26, 'Down 2×')]:
        draw_arrow(ax, (5.52, y_from), (5.52, y_to))
        ax.text(5.62, (y_from + y_to) / 2, lbl, fontsize=6.3, color='#374151', va='center', ha='left')

    # Latent 跨帧场景统计中枢（中路，粉紫分组框）
    draw_group(
        ax, 7.72, 5.45, 3.15, 4.55,
        title='场景统计中枢 (1/8×)',
        bg=UCAN_STYLE['grp_purple_bg'], bd=UCAN_STYLE['grp_purple_bd'], fontsize=7.6, title_pos='top_center',
    )
    draw_op(
        ax, 9.30, 8.95, 2.75, 0.72,
        'IntraSceneStatEncoder\n4条带 FP32 [μ,σ,q10,q90]\n→ p_intra [B,T,4,128]',
        fc=UCAN_STYLE['op_yellow'], fontsize=6.7, bold=True,
    )
    draw_op(
        ax, 9.30, 7.65, 2.75, 0.88,
        'SceneStat-AdaLN (68.8K)\n去重可见H池 + 16-bin PSD\n+ 2层因果条带交互 → W_zero',
        fc=UCAN_STYLE['op_purple'], ec=UCAN_STYLE['causal_purple'], lw=1.25, fontsize=6.7, bold=True,
    )
    draw_circle_op(ax, 8.45, 6.72, '+', r=0.17, fontsize=10.0)
    ax.text(8.72, 6.72, 'p_scene = p_intra\n+ W_zero(p_cross)\n(热启恒等 <1e-6)', fontsize=5.9, color='#4C1D95', va='center', ha='left', linespacing=1.18)

    # 裁剪项虚线标注（实事求是展示 Step 5 裁剪决策）
    draw_op(
        ax, 9.30, 5.86, 2.75, 0.56,
        'SlotSceneHDict (M=16, 55.6K)\n[Step 5 已裁剪：有效秩 3.80 坍缩]',
        fc='#F3F4F6', ec='#9CA3AF', ls='--', fontsize=6.1, text_color='#6B7280',
    )

    # Latent_Pre -> 中枢
    draw_poly_arrow(ax, [(7.20, 5.95), (7.56, 5.95), (7.56, 8.95), (7.92, 8.95)], color=UCAN_STYLE['causal_purple'])
    draw_poly_arrow(ax, [(7.56, 7.65), (7.92, 7.65)], color=UCAN_STYLE['causal_purple'])
    draw_arrow(ax, (9.30, 8.59), (9.30, 8.09), color=UCAN_STYLE['causal_purple'])
    draw_poly_arrow(ax, [(8.45, 7.21), (8.45, 6.89)], color=UCAN_STYLE['causal_purple'])
    # p_intra 旁路直连 +
    draw_poly_arrow(ax, [(7.92, 8.80), (7.80, 8.80), (7.80, 6.72), (8.28, 6.72)], color='#6D28D9', ls=':')

    # Decoder 分组框（右半 U-Net）
    draw_group(
        ax, 11.15, 5.45, 3.85, 4.55,
        title='Decoder（全层 AdaLN-Zero: [P_ap, p_scene]）',
        bg=UCAN_STYLE['grp_yellow_bg'], bd=UCAN_STYLE['grp_yellow_bd'], fontsize=7.4, title_pos='top_center',
    )
    draw_op(ax, 13.08, 5.95, 3.35, 0.62, 'Latent_Post (1/8×, C=160, 2×OrthoAxial+RoPE)', fc=UCAN_STYLE['op_orange'], fontsize=6.8, bold=True)
    draw_op(ax, 13.08, 7.00, 3.35, 0.62, 'Dec3 (1/4×, C=96, 3×OrthoAxial+RoPE) + Skip3', fc=UCAN_STYLE['op_orange'], fontsize=6.7, bold=True)
    draw_op(ax, 13.08, 8.05, 3.35, 0.62, 'Dec2 (1/2×, C=64, 3×GatedMDTA) + Skip2', fc=UCAN_STYLE['op_blue'], fontsize=6.9, bold=True)
    draw_op(ax, 13.08, 9.10, 3.35, 0.62, 'Dec1 (1×, C=32, 2×GatedMDTA) + Skip1', fc=UCAN_STYLE['op_blue'], fontsize=6.9, bold=True)

    # Latent_Pre -> Latent_Post 主干流 + p_scene 注入全部 Decoder 级
    draw_poly_arrow(ax, [(7.20, 5.75), (7.48, 5.75), (7.48, 5.34), (13.08, 5.34), (13.08, 5.64)], color=UCAN_STYLE['arrow'], lw=1.2)
    draw_poly_arrow(ax, [(10.75, 6.72), (11.00, 6.72), (11.00, 9.10), (11.40, 9.10)], color=UCAN_STYLE['causal_purple'], ls='--')
    for yd in (5.95, 7.00, 8.05):
        draw_arrow(ax, (11.00, yd), (11.40, yd), color=UCAN_STYLE['causal_purple'], ls='--')

    # Decoder 上采样箭头
    for y_from, y_to, lbl in [(6.26, 6.69, 'Up 2×'), (7.31, 7.74, 'Up 2×'), (8.36, 8.79, 'Up 2×')]:
        draw_arrow(ax, (13.08, y_from), (13.08, y_to))
        ax.text(13.18, (y_from + y_to) / 2, lbl, fontsize=6.3, color='#374151', va='center', ha='left')

    # ApertureGatedSkip 跨接提示（顶部横跨，与大标题留足垂直间距）
    draw_poly_arrow(ax, [(5.52, 9.41), (5.52, 10.22), (13.08, 10.22), (13.08, 9.41)],
                    color='#2E86C1', ls=':', lw=1.15)
    ax.text(9.30, 10.30, 'ApertureGatedSkip (L1–L3)：g_skip = σ(Conv([f_enc, f_up, P_ap]) + 2·q_ap)，H 列直通、L 列抑噪',
            fontsize=6.6, color='#1D4ED8', ha='center', va='bottom', fontweight='bold')

    # 输出精炼头 + 质量自适应外层残差
    draw_op(
        ax, 16.12, 8.95, 1.55, 0.92,
        'FreqHistoRefiner\n6分箱辐射校准\n+ 正交列门控频谱\n(无全分辨率MDTA)',
        fc=UCAN_STYLE['op_pink'], ec='#C0392B', lw=1.15, fontsize=6.6, bold=True,
    )
    draw_arrow(ax, (14.76, 9.10), (15.34, 9.10))

    draw_op(
        ax, 16.12, 7.42, 1.55, 0.62,
        'OutConv 3×3\n32 → 1',
        fc=UCAN_STYLE['op_blue'], fontsize=6.9, bold=True,
    )
    draw_arrow(ax, (16.12, 8.49), (16.12, 7.73))

    draw_circle_op(ax, 16.12, 6.45, '+', r=0.17, fontsize=10.0)
    draw_arrow(ax, (16.12, 7.11), (16.12, 6.62))
    ax.text(15.54, 6.72, 'g_in(q_ap)·X', fontsize=6.2, color='#991B1B', ha='center', va='bottom', fontweight='bold')
    draw_arrow(ax, (15.20, 6.45), (15.95, 6.45), color='#C0392B', ls='--')

    draw_tensor_stack(ax, 17.15, 6.45, fc='#BBDEFB', ec='#1565C0', label='Ŷ', sublabel='9帧恢复\n[B,9,1,H,W]')
    draw_arrow(ax, (16.29, 6.45), (16.82, 6.45))

    # =========================================================================
    # 下半区 (b)(c)(d)：三大核心机制细粒度解剖卡
    # =========================================================================

    # Panel (b)：OrthoAxialRoPE2DBlock (Arm-A 胜出骨干块)
    draw_group(
        ax, 0.2, 0.35, 5.70, 4.45,
        title='(b) L3/L4 核心块：OrthoAxialRoPE2DBlock（Arm-A 胜出）',
        bg=UCAN_STYLE['grp_pink_bg'], bd=UCAN_STYLE['grp_pink_bd'], fontsize=8.3,
    )
    draw_op(ax, 1.35, 3.85, 1.95, 0.52, 'LN1 + ColumnAdaLN\n(1+γ1)·x + β1', fc=UCAN_STYLE['op_gray'], fontsize=6.7, bold=True)
    draw_op(ax, 3.95, 3.85, 2.35, 0.52, 'QKV Conv1×1 (C → 3C)\n均分两半头组 (H/2 ∥ H/2)', fc=UCAN_STYLE['op_yellow'], fontsize=6.7)
    draw_arrow(ax, (2.33, 3.85), (2.77, 3.85))

    draw_op(ax, 1.65, 2.85, 2.45, 0.62, '距离向头组 (前 H/2 头)\n沿高度 H 做 1D-RoPE + SDPA', fc=UCAN_STYLE['op_orange'], fontsize=6.7, bold=True)
    draw_op(ax, 4.45, 2.85, 2.45, 0.62, '方位向头组 (后 H/2 头)\n沿宽度 W 做 1D-RoPE + SDPA', fc=UCAN_STYLE['op_orange'], fontsize=6.7, bold=True)
    draw_poly_arrow(ax, [(3.50, 3.59), (3.50, 3.34), (1.65, 3.34), (1.65, 3.16)])
    draw_poly_arrow(ax, [(4.40, 3.59), (4.40, 3.34), (4.45, 3.34), (4.45, 3.16)])

    draw_circle_op(ax, 3.05, 2.02, 'C', r=0.16, fontsize=9.2)
    draw_poly_arrow(ax, [(1.65, 2.54), (1.65, 2.02), (2.89, 2.02)])
    draw_poly_arrow(ax, [(4.45, 2.54), (4.45, 2.02), (3.21, 2.02)])

    draw_op(ax, 1.65, 1.25, 2.40, 0.55, 'Post-SDPA Sigmoid Gate\n+ DWConv3×3 (2D 对角耦合)', fc=UCAN_STYLE['op_purple'], fontsize=6.6, bold=True)
    draw_op(ax, 4.45, 1.25, 2.40, 0.55, 'LN2 + ColumnAdaLN\n→ GDFN 门控前馈 + 残差', fc=UCAN_STYLE['op_blue'], fontsize=6.6, bold=True)
    draw_poly_arrow(ax, [(3.05, 1.86), (3.05, 1.65), (1.65, 1.65), (1.65, 1.53)])
    draw_arrow(ax, (2.85, 1.25), (3.25, 1.25))

    ax.text(
        3.05, 0.62,
        'Step 1 三臂短跑实测：2D-RoPE 带来 Test F4 +0.0988 dB（0 参数增量）\n较 Pure-MDTA 臂 Val 领先 +0.1354 dB、false_bright 降 24%',
        fontsize=6.2, color='#991B1B', ha='center', va='center', fontweight='bold', linespacing=1.22,
    )

    # Panel (c)：SceneStat-AdaLN 跨帧统计中枢
    draw_group(
        ax, 6.15, 0.35, 5.75, 4.45,
        title='(c) SceneStat-AdaLN 跨帧统计中枢（仅 68.8K 参数）',
        bg=UCAN_STYLE['grp_purple_bg'], bd=UCAN_STYLE['grp_purple_bd'], fontsize=8.3,
    )
    draw_op(ax, 7.62, 3.82, 2.55, 0.58, '可见外部 H 列掩膜 (q_ap ≥ 0.75)\n按物理地面去重：优先 F0/F8\n(缺失平滑回落 F1/F7；支持 Causal)', fc=UCAN_STYLE['op_green'], fontsize=6.5, bold=True)
    draw_op(ax, 10.42, 3.82, 2.45, 0.58, '全局场景物理摘要 (FP32)\n通道 [μ,σ,q10,q90] (640d)\n+ H区 LQ 16-bin 径向对数PSD', fc=UCAN_STYLE['op_yellow'], fontsize=6.5, bold=True)
    draw_arrow(ax, (8.90, 3.82), (9.19, 3.82))

    draw_op(ax, 9.02, 2.75, 5.15, 0.62, '2 层跨帧条带差分交互（_StripCrossFrameBlock, 36 tokens = 9帧×4条带）\nL1 掩膜允许 t\'≤t+1 ｜ L2 严格 t\'≤t（保障 Causal_L1 零二跳未来泄漏）', fc=UCAN_STYLE['op_purple'], fontsize=6.5, bold=True)
    draw_poly_arrow(ax, [(10.42, 3.53), (10.42, 3.06)], color=UCAN_STYLE['causal_purple'])
    draw_poly_arrow(ax, [(7.62, 3.53), (7.62, 3.06)], color=UCAN_STYLE['causal_purple'])

    draw_op(ax, 7.62, 1.55, 2.50, 0.66, 'Zero-Init 投影 W_zero\np_scene = p_intra + W_zero(p_cross)\n(Stage 1→2 恒等误差 <1e-6)', fc=UCAN_STYLE['op_orange'], fontsize=6.5, bold=True)
    draw_op(ax, 10.42, 1.55, 2.45, 0.66, '注入 Decoder L4→L1 全层\nColumnAdaLNZero + 输出头\n(盲对照 V5_Blind 锁死仅本帧)', fc=UCAN_STYLE['op_blue'], fontsize=6.5, bold=True)
    draw_poly_arrow(ax, [(9.02, 2.44), (9.02, 2.15), (7.62, 2.15), (7.62, 1.88)])
    draw_arrow(ax, (8.87, 1.55), (9.19, 1.55))

    ax.text(
        9.02, 0.62,
        '3-Seed Block Bootstrap：vs V5_Blind F4 +0.0507 dB (p=0.0000)\n95% CI [+0.0305, +0.0718]，重叠 MAD 压降 37.6%',
        fontsize=6.2, color='#4C1D95', ha='center', va='center', fontweight='bold', linespacing=1.22,
    )

    # Panel (d)：轻量化频空输出头与质量自适应残差
    draw_group(
        ax, 12.15, 0.35, 5.60, 4.45,
        title='(d) 轻量化频空输出精炼头与质量自适应残差',
        bg=UCAN_STYLE['grp_green_bg'], bd=UCAN_STYLE['grp_green_bd'], fontsize=8.3,
    )
    draw_op(ax, 13.55, 3.82, 2.35, 0.62, '6 强度分箱辐射校准\np_scene → 逐段非线性重标定\n对齐全局辐射/对比度偏置', fc=UCAN_STYLE['op_yellow'], fontsize=6.5, bold=True)
    draw_op(ax, 16.30, 3.82, 2.35, 0.62, 'OrthoSepSpectralMod\nFP32 rfft2/irfft2 (8×8 频带)\n列级门控抑制 L 区 1-bit 伪影', fc=UCAN_STYLE['op_blue'], fontsize=6.5, bold=True)
    draw_arrow(ax, (14.73, 3.82), (15.12, 3.82))

    draw_op(ax, 14.92, 2.68, 5.00, 0.62, '关键效率设计：彻底移除全分辨率 1× 尺度 2×GatedMDTA 精炼块\n单卡 RTX 4090 全幅 9×512×512 FP32 仅 392.1 ms/seq、显存 4.89 / 5.43 GiB', fc=UCAN_STYLE['op_pink'], ec='#C0392B', fontsize=6.6, bold=True)
    draw_poly_arrow(ax, [(16.30, 3.51), (16.30, 2.99)])

    draw_op(ax, 14.92, 1.50, 5.00, 0.72, '质量自适应门控外层残差：Ŷ = g_in · X_lq + OutConv(f_ref)\ng_in = 1 − 0.5 · (1 − q_ap) · σ(Conv([f_ref, P_ap]))\nH 列 (q_ap→1) 锁定高保真直通，L 列 (q_ap→0) 自主释放 1-bit 噪声剥离自由度', fc=UCAN_STYLE['op_green'], fontsize=6.5, bold=True)
    draw_arrow(ax, (14.92, 2.37), (14.92, 1.86))

    ax.text(
        14.95, 0.62,
        '效率对比 UCAN_v31_Best (3671.8 ms, 9.33 / 10.73 GiB)：\n全幅推理提速 9.4×，峰值显存压缩 49%',
        fontsize=6.2, color='#145A32', ha='center', va='center', fontweight='bold', linespacing=1.22,
    )

    # 右侧统一图例栏
    draw_legend_sidebar(
        ax, 18.12, 0.35, 1.45, 10.85,
        extra_items=[
            ('CAUSAL', 'Causal / AdaLN\n因果与场景调制'),
        ],
    )

    save_v5_arch(fig, 'arch_04_v5_apstat_former')


def main() -> None:
    setup_style()
    draw_arch04_v5_apstat_former()
    print('v5.1 architecture diagram generated successfully.')


if __name__ == '__main__':
    main()
