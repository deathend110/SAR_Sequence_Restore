"""绘制与原版 UCAN（CVPR 2026, arXiv:2603.11680）论文架构图风格严格一致的 V1/V2/V3.1 架构图。

设计规范完全对齐原论文 Detail_Arch.png：
- 白底 + 浅粉彩虚线圆角大分组框（浅粉红/冰蓝/暖黄/薰衣草紫/薄荷绿）
- 柔和粉彩实心圆角算子块 + 细深灰描边（#4B5563）
- 3D 堆叠特征张量切片 + 标准数学算子圆圈（⊕ ⊙ ⊗ © Ⓢ）+ 右侧统一图例栏
- 输出 300 DPI PNG 与矢量 PDF 至 docs/report_figures/v3_1/arch/
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import matplotlib

matplotlib.use('Agg')

import matplotlib.patches as patches
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
# 架构图统一归档至 v3.1 版本专属子目录，避免污染根目录
OUT_DIR = ROOT / 'docs' / 'report_figures' / 'v3_1' / 'arch'

# 严格复刻原版 UCAN 论文 Detail_Arch.png 的粉彩色系
UCAN_STYLE = {
    # 大分组框背景与虚线描边
    'grp_white_bg': '#FFFFFF',
    'grp_white_bd': '#374151',
    'grp_pink_bg': '#FDECEC',
    'grp_pink_bd': '#E09F9F',
    'grp_blue_bg': '#EAF4FC',
    'grp_blue_bd': '#96C2E6',
    'grp_yellow_bg': '#FEF8DF',
    'grp_yellow_bd': '#DEC372',
    'grp_purple_bg': '#EFEAF8',
    'grp_purple_bd': '#B5A2D6',
    'grp_green_bg': '#EBF7EF',
    'grp_green_bd': '#8CC4A1',
    # 原子算子块填充色与描边
    'op_yellow': '#FCEFB4',   # Linear / Token / MLP / Embed
    'op_blue': '#BCE3FA',     # ConvMLP / Spectral / WDSR / Output
    'op_green': '#C5E8C8',    # Prior / Stem / DWT / HPA
    'op_purple': '#D7C4EC',   # DiffAttn / Gate / CA / Proto
    'op_orange': '#FAD5A5',   # Cross-Attn / Retrieval / Top-K / HgA
    'op_pink': '#F8C6C8',     # Loss / Causal Mask / Highlight
    'op_gray': '#F3F4F6',     # LN / Conv / Frozen Backbone
    'op_frozen': '#E2E8F0',   # 永久冻结 UCAN 块
    'stroke': '#374151',
    'arrow': '#1F2937',
    'share_red': '#D9534F',
    'share_blue': '#2E86C1',
    'causal_purple': '#7D3C98',
}


def setup_style() -> None:
    plt.rcParams.update({
        'font.sans-serif': ['Microsoft YaHei', 'Arial', 'DejaVu Sans'],
        'font.family': 'sans-serif',
        'axes.unicode_minus': False,
        'figure.facecolor': 'white',
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'pdf.fonttype': 42,
    })


def new_canvas(w_in: float, h_in: float, xlim: Tuple[float, float], ylim: Tuple[float, float]):
    fig, ax = plt.subplots(figsize=(w_in, h_in))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect('equal')
    ax.axis('off')
    return fig, ax


def draw_group(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str = '',
    bg: str = UCAN_STYLE['grp_white_bg'],
    bd: str = UCAN_STYLE['grp_white_bd'],
    ls: str = '--',
    lw: float = 1.25,
    radius: float = 0.28,
    title_pos: str = 'top_left',
    fontsize: float = 9.2,
    title_color: str = '#111827',
    zorder: int = 1,
) -> None:
    """绘制原论文风格的圆角虚线分组容器。"""
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f'round,pad=0.0,rounding_size={radius}',
        facecolor=bg, edgecolor=bd, linestyle=ls, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(box)
    if title:
        if title_pos == 'top_left':
            ax.text(x + 0.18, y + h - 0.16, title, fontsize=fontsize, fontweight='bold',
                    color=title_color, va='top', ha='left', zorder=zorder + 1)
        elif title_pos == 'top_center':
            ax.text(x + w / 2, y + h - 0.16, title, fontsize=fontsize, fontweight='bold',
                    color=title_color, va='top', ha='center', zorder=zorder + 1)
        elif title_pos == 'above_left':
            ax.text(x + 0.05, y + h + 0.11, title, fontsize=fontsize, fontweight='bold',
                    color=title_color, va='bottom', ha='left', zorder=zorder + 1)


def draw_op(
    ax: plt.Axes,
    cx: float,
    cy: float,
    w: float,
    h: float,
    text: str,
    fc: str = UCAN_STYLE['op_yellow'],
    ec: str = UCAN_STYLE['stroke'],
    lw: float = 1.0,
    fontsize: float = 7.8,
    bold: bool = False,
    text_color: str = '#111827',
    ls: str = '-',
    radius: float = 0.14,
    zorder: int = 4,
) -> Tuple[float, float, float, float]:
    """绘制原论文风格粉彩实心圆角算子块，返回 (left, right, bottom, top)。"""
    x, y = cx - w / 2, cy - h / 2
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f'round,pad=0.0,rounding_size={radius}',
        facecolor=fc, edgecolor=ec, linestyle=ls, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(box)
    ax.text(cx, cy, text, fontsize=fontsize, fontweight='bold' if bold else 'normal',
            color=text_color, va='center', ha='center', linespacing=1.18, zorder=zorder + 1)
    return x, x + w, y, y + h


def draw_tensor_stack(
    ax: plt.Axes,
    cx: float,
    cy: float,
    w: float = 0.48,
    h: float = 0.56,
    n: int = 3,
    fc: str = '#C8E6C9',
    ec: str = '#388E3C',
    label: str = '',
    sublabel: str = '',
    fontsize: float = 7.2,
    zorder: int = 4,
) -> None:
    """绘制原论文风格 3D 堆叠特征张量切片。"""
    dx, dy = 0.065, -0.065
    x0 = cx - w / 2 - dx * (n - 1) / 2
    y0 = cy - h / 2 - dy * (n - 1) / 2
    for i in range(n):
        rect = patches.FancyBboxPatch(
            (x0 + i * dx, y0 + i * dy), w, h,
            boxstyle='round,pad=0.0,rounding_size=0.05',
            facecolor=fc, edgecolor=ec, linewidth=0.95, zorder=zorder + i * 0.1,
        )
        ax.add_patch(rect)
    if label:
        ax.text(cx + dx * (n - 1) / 2, cy + dy * (n - 1) / 2, label,
                fontsize=fontsize, fontweight='bold', color='#111827',
                va='center', ha='center', zorder=zorder + 1)
    if sublabel:
        ax.text(cx, cy - h / 2 - 0.24, sublabel, fontsize=6.9, color='#374151',
                va='top', ha='center', zorder=zorder + 1)


def draw_circle_op(
    ax: plt.Axes,
    cx: float,
    cy: float,
    symbol: str,
    r: float = 0.18,
    fc: str = '#FFFFFF',
    ec: str = '#1F2937',
    fontsize: float = 10.5,
    zorder: int = 5,
) -> None:
    """绘制标准算子圆圈（+、×、C、S、·）。"""
    circ = patches.Circle((cx, cy), r, facecolor=fc, edgecolor=ec, linewidth=1.05, zorder=zorder)
    ax.add_patch(circ)
    ax.text(cx, cy, symbol, fontsize=fontsize, fontweight='bold', color='#111827',
            va='center', ha='center', zorder=zorder + 1)


def draw_arrow(
    ax: plt.Axes,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    color: str = UCAN_STYLE['arrow'],
    lw: float = 1.05,
    ls: str = '-',
    rad: float = 0.0,
    zorder: int = 3,
) -> None:
    arr = patches.FancyArrowPatch(
        p0, p1,
        arrowstyle='-|>,head_length=4.8,head_width=2.8',
        connectionstyle=f'arc3,rad={rad}',
        color=color, linewidth=lw, linestyle=ls, zorder=zorder,
        shrinkA=0, shrinkB=0,
    )
    ax.add_patch(arr)


def draw_poly_arrow(
    ax: plt.Axes,
    pts: list[Tuple[float, float]],
    color: str = UCAN_STYLE['arrow'],
    lw: float = 1.05,
    ls: str = '-',
    zorder: int = 3,
) -> None:
    """绘制正交折线箭头（严格匹配原论文直角布线风格）。"""
    if len(pts) < 2:
        return
    if len(pts) > 2:
        xs = [p[0] for p in pts[:-1]]
        ys = [p[1] for p in pts[:-1]]
        ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, zorder=zorder, solid_joinstyle='round')
    draw_arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, zorder=zorder)


def draw_legend_sidebar(ax: plt.Axes, x: float, y: float, w: float, h: float, extra_items: list | None = None) -> None:
    """复刻原版 UCAN 论文右侧竖排数学算子图例栏。"""
    draw_group(ax, x, y, w, h, title='', bg='#FFFFFF', bd='#6B7280', ls='--', lw=1.1, radius=0.25)
    base_items = [
        ('+', 'Addition\n残差相加'),
        ('•', 'Elem-wise Mul\n逐元素门控'),
        ('×', 'MatMul / Attn\n矩阵注意力'),
        ('C', 'Concat\n特征拼接'),
        ('S', 'Split / DWT\n子带分解'),
    ]
    if extra_items:
        base_items.extend(extra_items)
    n = len(base_items)
    step = (h - 0.5) / n
    cx = x + w / 2
    for idx, item in enumerate(base_items):
        cy = y + h - 0.45 - idx * step
        sym, desc = item[0], item[1]
        if sym == 'FROZEN':
            draw_op(ax, cx, cy + 0.14, 0.92, 0.34, 'Frozen', fc=UCAN_STYLE['op_frozen'], ec='#64748B', ls='--', fontsize=7.0, bold=True)
            ax.text(cx, cy - 0.24, desc, fontsize=6.7, color='#374151', va='center', ha='center', linespacing=1.15)
        elif sym == 'CAUSAL':
            draw_op(ax, cx, cy + 0.14, 0.92, 0.34, 'Causal', fc=UCAN_STYLE['op_pink'], ec=UCAN_STYLE['causal_purple'], ls='--', fontsize=7.0, bold=True, text_color=UCAN_STYLE['causal_purple'])
            ax.text(cx, cy - 0.24, desc, fontsize=6.7, color='#374151', va='center', ha='center', linespacing=1.15)
        else:
            draw_circle_op(ax, cx, cy + 0.16, sym, r=0.17, fontsize=12.5 if sym == '•' else 10.2)
            ax.text(cx, cy - 0.22, desc, fontsize=6.7, color='#374151', va='center', ha='center', linespacing=1.15)


def save_arch(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUT_DIR / f'{stem}.png'
    pdf_path = OUT_DIR / f'{stem}.pdf'
    fig.savefig(png_path, dpi=300, bbox_inches='tight', pad_inches=0.08)
    fig.savefig(pdf_path, bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)
    print(f'[Saved] {png_path.relative_to(ROOT)} ({png_path.stat().st_size / 1024:.1f} KB)')


def draw_arch01_v1_v2_token_c() -> None:
    """图 A1：v1 C_s42 & v2 C_v2a（同构跨帧 Token 交互网络，0.883M）。"""
    fig, ax = new_canvas(16.2, 7.6, (0, 18.2), (0, 8.6))

    # 顶部主容器：(a) 宏观网络结构
    draw_group(ax, 0.2, 4.35, 16.0, 3.85,
               title='(a) v1 C_s42 / v2 C_v2a 宏架构：UCANSequence + CrossFrameTokenInteraction（总参 0.883M）',
               bg=UCAN_STYLE['grp_white_bg'], bd=UCAN_STYLE['grp_white_bd'], fontsize=9.4)

    ym = 6.15
    # 输入张量
    draw_tensor_stack(ax, 0.85, ym, fc='#C8E6C9', ec='#2E7D32', label='X', sublabel='9帧 LQ\n[B,9,1,H,W]')
    draw_op(ax, 2.05, ym, 1.05, 0.72, 'ConvFirst\n3×3 (C=48)', fc=UCAN_STYLE['op_green'], fontsize=7.5)
    draw_arrow(ax, (1.18, ym), (1.52, ym))

    # UCAN 前半段 RG1 -> RG2（带共享注意力虚线）
    draw_group(ax, 2.85, 5.15, 3.05, 2.15, title='UCAN 前半段 (逐帧共享)', bg=UCAN_STYLE['grp_blue_bg'],
               bd=UCAN_STYLE['grp_blue_bd'], fontsize=7.8, title_pos='top_center')
    draw_op(ax, 3.60, ym, 1.12, 0.76, 'RG1 (N)\nWMHSA+SDFL\n+LKSA(γ=4)', fc=UCAN_STYLE['op_gray'], fontsize=7.0)
    draw_op(ax, 5.15, ym, 1.12, 0.76, 'RG2 (F)\nSharedAttn\n+DFRL+LKSA', fc=UCAN_STYLE['op_gray'], fontsize=7.0)
    draw_arrow(ax, (2.58, ym), (3.04, ym))
    draw_arrow(ax, (4.16, ym), (4.59, ym))
    # 共享 A_map / A_qk 箭头
    draw_arrow(ax, (3.60, ym - 0.38), (5.15, ym - 0.38), color=UCAN_STYLE['share_red'], ls='--', lw=1.0, rad=0.25)
    ax.text(4.38, ym - 0.73, 'A_map, A_qk', fontsize=6.6, color=UCAN_STYLE['share_red'], ha='center', fontweight='bold')

    # RG2 -> RG3 交界插入跨帧 Token 交互模块
    draw_group(ax, 6.20, 5.05, 3.55, 2.35, title='RG2→RG3 跨帧 Token 交互 (+0.200M)', bg=UCAN_STYLE['grp_pink_bg'],
               bd=UCAN_STYLE['grp_pink_bd'], fontsize=7.8, title_pos='top_center')
    draw_op(ax, 7.12, ym, 1.38, 0.86, 'GridPatch\nTokenizer\n(4×4→144 Tok)', fc=UCAN_STYLE['op_yellow'], fontsize=7.2, bold=True)
    draw_op(ax, 8.85, ym, 1.38, 0.86, '2× CrossFrame\nTransformer\n+ FiLM 回注', fc=UCAN_STYLE['op_orange'], fontsize=7.2, bold=True)
    draw_arrow(ax, (5.71, ym), (6.43, ym))
    draw_arrow(ax, (7.81, ym), (8.16, ym))

    # UCAN 后半段 RG3 -> RG4
    draw_group(ax, 10.05, 5.15, 3.05, 2.15, title='UCAN 后半段 (逐帧解码)', bg=UCAN_STYLE['grp_blue_bg'],
               bd=UCAN_STYLE['grp_blue_bd'], fontsize=7.8, title_pos='top_center')
    draw_op(ax, 10.80, ym, 1.12, 0.76, 'RG3 (N)\nWMHSA+SDFL\n+LKSA(γ=4)', fc=UCAN_STYLE['op_gray'], fontsize=7.0)
    draw_op(ax, 12.35, ym, 1.12, 0.76, 'RG4 (F)\nSharedAttn\n+DFRL+LKSA', fc=UCAN_STYLE['op_gray'], fontsize=7.0)
    draw_arrow(ax, (9.54, ym), (10.24, ym))
    draw_arrow(ax, (11.36, ym), (11.79, ym))
    draw_arrow(ax, (10.80, ym - 0.38), (12.35, ym - 0.38), color=UCAN_STYLE['share_red'], ls='--', lw=1.0, rad=0.25)
    ax.text(11.58, ym - 0.73, 'A_map, A_qk', fontsize=6.6, color=UCAN_STYLE['share_red'], ha='center', fontweight='bold')

    # 重建残差头
    draw_op(ax, 13.75, ym, 0.92, 0.68, 'Conv\n3×3', fc=UCAN_STYLE['op_gray'], fontsize=7.3)
    draw_circle_op(ax, 14.48, ym, '+')
    draw_op(ax, 15.10, ym, 0.72, 0.68, 'Conv\nLast', fc=UCAN_STYLE['op_blue'], fontsize=7.2)
    draw_tensor_stack(ax, 15.80, ym, fc='#F8BBD0', ec='#AD1457', label='Ŷ', sublabel='9帧恢复')
    draw_arrow(ax, (12.91, ym), (13.29, ym))
    draw_arrow(ax, (14.21, ym), (14.30, ym))
    draw_arrow(ax, (14.66, ym), (14.74, ym))
    draw_arrow(ax, (15.46, ym), (15.52, ym))

    # 浅层长残差跳连（ConvFirst -> +）
    draw_poly_arrow(ax, [(2.66, ym), (2.66, 7.62), (14.48, 7.62), (14.48, ym + 0.18)], lw=1.0)
    ax.text(8.5, 7.72, '浅层特征长残差跳连 (x_first)', fontsize=7.2, color='#374151', ha='center')

    # 底部差异提示条（v1 C_s42 vs v2 C_v2a）
    draw_op(ax, 8.20, 4.66, 14.9, 0.40,
            '注：v1 C_s42 与 v2 C_v2a 网络拓扑 100% 同构（883,441 参） ｜ 差异仅在训练配方：v1 为全参 20k 续训；v2 C_v2a 为前 3k 冻结骨干 + 差异 lr (1e-5/1e-4) + EMA 止血',
            fc='#FEF9E7', ec='#D4AC0D', lw=0.9, fontsize=7.5, text_color='#7D6608', radius=0.10)

    # 下半区左：(b) GridPatchTokenizer & 元数据嵌入
    draw_group(ax, 0.2, 0.25, 7.35, 3.70,
               title='(b) GridPatchTokenizer 与空间-帧位位置编码',
               bg=UCAN_STYLE['grp_yellow_bg'], bd=UCAN_STYLE['grp_yellow_bd'], fontsize=9.0)
    yb = 2.05
    draw_tensor_stack(ax, 0.80, yb, fc='#C8E6C9', ec='#2E7D32', label='U', sublabel='[B,9,48,H,W]')
    draw_op(ax, 2.00, yb, 1.15, 0.85, '4×4 区域切分\n16 Patch/帧\n(共 144 块)', fc=UCAN_STYLE['op_green'], fontsize=7.2)
    draw_op(ax, 3.40, yb, 1.15, 0.85, 'DWConv3×3\n+ GELU\nAvgPool(2×4)', fc=UCAN_STYLE['op_blue'], fontsize=7.2)
    draw_op(ax, 4.78, yb, 1.08, 0.85, 'LN(384)\nLinear\n(384→96)', fc=UCAN_STYLE['op_yellow'], fontsize=7.2)
    draw_circle_op(ax, 5.75, yb, '+')
    draw_tensor_stack(ax, 6.72, yb, fc='#FFE0B2', ec='#E65100', label='$Z_0$', sublabel='[B,144,96]')
    draw_arrow(ax, (1.13, yb), (1.42, yb))
    draw_arrow(ax, (2.58, yb), (2.82, yb))
    draw_arrow(ax, (3.98, yb), (4.24, yb))
    draw_arrow(ax, (5.32, yb), (5.57, yb))
    draw_arrow(ax, (5.93, yb), (6.40, yb))

    draw_op(ax, 5.75, 0.88, 2.45, 0.58, 'Frame(9) + Row(4) + Col(4)\n物理位置嵌入 (17×96)', fc=UCAN_STYLE['op_purple'], fontsize=7.1)
    draw_arrow(ax, (5.75, 1.17), (5.75, yb - 0.18))

    # 下半区右：(c) 2× CrossFrame Transformer + FiLM 回注
    draw_group(ax, 7.80, 0.25, 8.40, 3.70,
               title='(c) 两层跨帧 Transformer 与零初始化空间 FiLM 回注',
               bg=UCAN_STYLE['grp_purple_bg'], bd=UCAN_STYLE['grp_purple_bd'], fontsize=9.0)
    yc = 2.25
    draw_op(ax, 8.48, yc, 0.82, 0.68, 'LN\nQ,K,V', fc=UCAN_STYLE['op_gray'], fontsize=7.2)
    draw_op(ax, 9.82, yc, 1.32, 0.88, 'MHSA (4 Heads)\n+ 帧距/地面\n相对几何偏置', fc=UCAN_STYLE['op_orange'], fontsize=7.1, bold=True)
    draw_circle_op(ax, 10.84, yc, '+')
    draw_op(ax, 11.75, yc, 1.02, 0.78, 'LN + FFN\n(96→192\n→96)', fc=UCAN_STYLE['op_yellow'], fontsize=7.1)
    draw_circle_op(ax, 12.60, yc, '+')

    # ×2 重复虚线框
    draw_group(ax, 7.98, 1.38, 4.92, 1.82, title='', bg='none', bd='#6C3483', ls=':', lw=1.0, radius=0.16, zorder=2)
    ax.text(12.75, 3.03, '×2 层', fontsize=7.4, fontweight='bold', color='#6C3483', ha='right')

    # FiLM 回注段
    draw_op(ax, 13.80, yc, 1.26, 0.82, 'Zero-Init\nLinear\nΔz → (γ, β)', fc=UCAN_STYLE['op_purple'], fontsize=7.1, bold=True)
    draw_op(ax, 15.32, yc, 1.32, 0.88, 'FiLM 调制\n$U \\odot (1+\\tanh\\gamma)$\n$+ \\beta$', fc=UCAN_STYLE['op_blue'], fontsize=7.0, bold=True)

    draw_arrow(ax, (8.89, yc), (9.16, yc))
    draw_arrow(ax, (10.48, yc), (10.66, yc))
    draw_arrow(ax, (11.02, yc), (11.24, yc))
    draw_arrow(ax, (12.26, yc), (12.42, yc))
    draw_arrow(ax, (12.78, yc), (13.17, yc))
    draw_arrow(ax, (14.43, yc), (14.70, yc))

    # 底部几何偏置与残差说明
    draw_op(ax, 9.82, 0.80, 2.30, 0.48, '相对地面距离 |Δs| 与帧距 |Δt| 偏置表', fc=UCAN_STYLE['op_green'], fontsize=6.9)
    draw_arrow(ax, (9.82, 1.04), (9.82, yc - 0.44))
    draw_op(ax, 14.35, 0.80, 3.25, 0.50, 'iter 0 严格恒等：$\\gamma=0, \\beta=0 \\Rightarrow U_{\\mathrm{out}} = U$', fc='#FFFFFF', ec='#6C3483', ls='--', fontsize=6.9)

    # 右侧统一图例栏
    draw_legend_sidebar(ax, 16.50, 0.25, 1.50, 7.95)
    save_arch(fig, 'arch_01_v1_v2_token_c')


def draw_arch02_v2_hlr_v2() -> None:
    """图 A2：v2 UCAN_HLR_v2 & HLR_v2_extra_losses（双阶段高频检索网络，2.428M）。"""
    fig, ax = new_canvas(16.8, 8.6, (0, 18.8), (0, 9.6))

    # (a) 顶部双阶段宏架构
    draw_group(ax, 0.2, 5.45, 16.5, 3.85,
               title='(a) v2 UCAN_HLR_v2 / HLR_v2_extra_losses 宏架构：RG2 后 Stage 1 校准 + RG4 后 Stage 2 高频检索（总参 2.428M）',
               bg=UCAN_STYLE['grp_white_bg'], bd=UCAN_STYLE['grp_white_bd'], fontsize=9.3)

    ym = 7.25
    draw_tensor_stack(ax, 0.78, ym, fc='#C8E6C9', ec='#2E7D32', label='X', sublabel='9帧 LQ')
    draw_op(ax, 1.85, ym, 0.96, 0.72, 'ConvFirst\n(C=48)', fc=UCAN_STYLE['op_green'], fontsize=7.3)
    draw_arrow(ax, (1.10, ym), (1.37, ym))

    # RG1 -> RG2
    draw_group(ax, 2.55, 6.28, 2.55, 2.02, title='UCAN RG1→RG2', bg=UCAN_STYLE['grp_blue_bg'], bd=UCAN_STYLE['grp_blue_bd'], fontsize=7.6, title_pos='top_center')
    draw_op(ax, 3.18, ym, 0.96, 0.72, 'RG1 (N)', fc=UCAN_STYLE['op_gray'], fontsize=7.3)
    draw_op(ax, 4.46, ym, 0.96, 0.72, 'RG2 (F)', fc=UCAN_STYLE['op_gray'], fontsize=7.3)
    draw_arrow(ax, (2.33, ym), (2.70, ym))
    draw_arrow(ax, (3.66, ym), (3.98, ym))
    draw_arrow(ax, (3.18, ym - 0.36), (4.46, ym - 0.36), color=UCAN_STYLE['share_red'], ls='--', lw=0.95, rad=0.25)

    # Stage 1 插入位（RG2 -> RG3）
    draw_group(ax, 5.35, 6.22, 2.35, 2.15, title='Stage 1 (RG2后)', bg=UCAN_STYLE['grp_pink_bg'], bd=UCAN_STYLE['grp_pink_bd'], fontsize=7.6, title_pos='top_center')
    draw_op(ax, 6.52, ym, 1.98, 0.92, 'Stage1Calibration\nRSD + 3×GD-CFA\n+ FraIR + Consensus', fc=UCAN_STYLE['op_yellow'], fontsize=7.0, bold=True)
    draw_arrow(ax, (4.94, ym), (5.53, ym))

    # RG3 -> RG4
    draw_group(ax, 7.95, 6.28, 2.55, 2.02, title='UCAN RG3→RG4', bg=UCAN_STYLE['grp_blue_bg'], bd=UCAN_STYLE['grp_blue_bd'], fontsize=7.6, title_pos='top_center')
    draw_op(ax, 8.58, ym, 0.96, 0.72, 'RG3 (N)', fc=UCAN_STYLE['op_gray'], fontsize=7.3)
    draw_op(ax, 9.86, ym, 0.96, 0.72, 'RG4 (F)', fc=UCAN_STYLE['op_gray'], fontsize=7.3)
    draw_arrow(ax, (7.51, ym), (8.10, ym))
    draw_arrow(ax, (9.06, ym), (9.38, ym))
    draw_arrow(ax, (8.58, ym - 0.36), (9.86, ym - 0.36), color=UCAN_STYLE['share_red'], ls='--', lw=0.95, rad=0.25)

    # Stage 2 插入位（RG4 后、重建头前）
    draw_group(ax, 10.75, 6.22, 2.65, 2.15, title='Stage 2 (RG4后, +1.25M)', bg=UCAN_STYLE['grp_purple_bg'], bd=UCAN_STYLE['grp_purple_bd'], fontsize=7.6, title_pos='top_center')
    draw_op(ax, 12.08, ym, 2.28, 0.92, 'Stage2HLRetrieval\n8×8 编码 + 原型蒸馏\n+ 同行检索 + 3×Bilinear', fc=UCAN_STYLE['op_orange'], fontsize=7.0, bold=True)
    draw_arrow(ax, (10.34, ym), (10.94, ym))

    # 重建头
    draw_op(ax, 14.12, ym, 0.88, 0.68, 'Conv\n3×3', fc=UCAN_STYLE['op_gray'], fontsize=7.2)
    draw_circle_op(ax, 14.84, ym, '+')
    draw_op(ax, 15.48, ym, 0.72, 0.68, 'Conv\nLast', fc=UCAN_STYLE['op_blue'], fontsize=7.2)
    draw_tensor_stack(ax, 16.22, ym, fc='#F8BBD0', ec='#AD1457', label='Ŷ', sublabel='9帧恢复')
    draw_arrow(ax, (13.22, ym), (13.68, ym))
    draw_arrow(ax, (14.56, ym), (14.66, ym))
    draw_arrow(ax, (15.02, ym), (15.12, ym))
    draw_arrow(ax, (15.84, ym), (15.94, ym))

    draw_poly_arrow(ax, [(2.42, ym), (2.42, 8.68), (14.84, 8.68), (14.84, ym + 0.18)], lw=1.0)
    ax.text(8.6, 8.78, '浅层特征长残差跳连 (x_first) ｜ 注：UCAN 主干在热身 1.5k 后解冻联合微调', fontsize=7.2, color='#374151', ha='center')

    # 同构与多损失对比注记
    draw_op(ax, 8.45, 5.76, 15.6, 0.40,
            'v2 消融对照：HLR_v2_s1only 关闭 Stage 2（1.18M） ｜ HLR_v2_extra_losses 与 HLR_v2 完全同构（2.428M），仅叠加合成孔径连续权重 + 6 项去直流物理损失',
            fc='#EBF7EF', ec='#148F77', lw=0.95, fontsize=7.5, text_color='#0E6251', radius=0.10)

    # (b) Stage 1 内部细节
    draw_group(ax, 0.2, 0.25, 7.65, 4.85,
               title='(b) Stage 1：尺度无关频域-空间联合校准（Stage1CalibrationModule）',
               bg=UCAN_STYLE['grp_yellow_bg'], bd=UCAN_STYLE['grp_yellow_bd'], fontsize=8.8)

    y1 = 3.25
    draw_tensor_stack(ax, 0.78, y1, fc='#C8E6C9', ec='#2E7D32', label='$U_2$', sublabel='[B,9,48,H,W]')
    draw_op(ax, 1.98, y1, 1.24, 0.96, 'RSDTokenizer\n4条带 均值/方差\n+ 4径向频带能量\n→ [B,36,128]', fc=UCAN_STYLE['op_green'], fontsize=6.8)
    draw_op(ax, 3.60, y1, 1.38, 0.96, '3× GD-CFA Block\n几何相对距离偏置\n+ 源质量 q 门控\n(4 Heads, D=128)', fc=UCAN_STYLE['op_orange'], fontsize=6.8, bold=True)
    draw_op(ax, 5.30, y1, 1.40, 0.96, 'FraIRLiteFilter\n8径向频带 FFT\n幅值门控 + FiLM\n空间调制', fc=UCAN_STYLE['op_blue'], fontsize=6.8, bold=True)
    draw_op(ax, 6.96, y1, 1.32, 0.96, 'MultiView\nStripConsensus\n同地面多视角\n质量加权共识', fc=UCAN_STYLE['op_purple'], fontsize=6.8, bold=True)

    draw_arrow(ax, (1.10, y1), (1.36, y1))
    draw_arrow(ax, (2.60, y1), (2.91, y1))
    draw_arrow(ax, (4.29, y1), (4.60, y1))
    draw_arrow(ax, (6.00, y1), (6.30, y1))

    # Stage 1 下方辅助说明流
    draw_op(ax, 2.35, 1.25, 3.55, 0.96,
            '条带物理先验输入：\nFrame Embed(9) + Col Embed(4) + 条带 H 覆盖率 q_strip\n（在每帧宽度切为 4 条带，对输入高度 H 完全无关）',
            fc='#FFFFFF', ec='#DEC372', ls='--', fontsize=6.9)
    draw_poly_arrow(ax, [(3.60, 1.73), (3.60, y1 - 0.48)], color=UCAN_STYLE['share_blue'], ls='--')

    draw_op(ax, 5.95, 1.25, 3.15, 0.96,
            '零初始化双出口：\nFraIR 频谱/FiLM 出口与共识门均零初始化\n（v2 新增 Kaiming Conv 初始化防塌缩）',
            fc='#FFFFFF', ec='#96C2E6', ls='--', fontsize=6.9)
    draw_poly_arrow(ax, [(5.30, 1.73), (5.30, y1 - 0.48)], color=UCAN_STYLE['share_blue'], ls='--')
    draw_poly_arrow(ax, [(6.96, 1.73), (6.96, y1 - 0.48)], color=UCAN_STYLE['share_blue'], ls='--')

    # (c) Stage 2 内部细节
    draw_group(ax, 8.10, 0.25, 8.60, 4.85,
               title='(c) Stage 2：物理高频检索与质量非对称门控（Stage2HLRetrievalModule）',
               bg=UCAN_STYLE['grp_purple_bg'], bd=UCAN_STYLE['grp_purple_bd'], fontsize=8.8)

    y_top, y_mid, y_bot = 3.72, 2.38, 1.05
    # 入口：高频差分 + 8×8 Stem
    draw_op(ax, 9.05, y_top, 1.62, 0.90, '高频差分拼接\n$[U_4,\\, U_4-\\mathrm{Up}(\\mathrm{Pool}_8)]$\n96ch → 8×8 Stem', fc=UCAN_STYLE['op_green'], fontsize=6.5)
    draw_op(ax, 10.74, y_top, 1.22, 0.84, '抽取纯 H 锚点\nF0 / F8 (兜底F1/7)\n质检 q>0.5', fc=UCAN_STYLE['op_yellow'], fontsize=6.6)
    draw_arrow(ax, (9.86, y_top), (10.13, y_top))

    # 双源 KV：全局原型蒸馏 + 同行局部 H Tokens
    draw_op(ax, 12.42, y_top + 0.34, 1.62, 0.56, '全局原型蒸馏 (M=128)\n2× ProtoDistillBlock', fc=UCAN_STYLE['op_purple'], fontsize=6.7, bold=True)
    draw_op(ax, 12.42, y_top - 0.42, 1.62, 0.52, '同行局部 H Tokens\n[B·Hp, 2·Wp, 128]', fc=UCAN_STYLE['op_blue'], fontsize=6.7)
    draw_circle_op(ax, 13.58, y_top - 0.04, 'C', r=0.16, fontsize=9.0)
    draw_arrow(ax, (11.29, y_top + 0.14), (11.61, y_top + 0.34))
    draw_arrow(ax, (11.29, y_top - 0.14), (11.61, y_top - 0.42))
    draw_arrow(ax, (13.23, y_top + 0.34), (13.44, y_top + 0.06))
    draw_arrow(ax, (13.23, y_top - 0.42), (13.44, y_top - 0.14))

    # 2× 同行交叉检索
    draw_op(ax, 15.10, y_top - 0.04, 2.25, 0.90, '2× 同行交叉检索 CrossAttn\nQuery: 各帧同行 [T·Wp, 128]\nKey/Val: [Proto(128) © RowH]', fc=UCAN_STYLE['op_orange'], fontsize=6.8, bold=True)
    draw_arrow(ax, (13.74, y_top - 0.04), (13.97, y_top - 0.04))

    # Query 从 8x8 Stem 直接送到 CrossAttn
    draw_poly_arrow(ax, [(9.02, y_top - 0.44), (9.02, y_mid + 0.25), (14.40, y_mid + 0.25), (14.40, y_top - 0.49)], lw=0.95)
    ax.text(11.35, y_mid + 0.36, '各帧 8×8 Patch Query Tokens (+Frame/Col Embed)', fontsize=6.7, color='#374151', ha='center')

    # 下排：3× Bilinear 上采样 -> 质量非对称阀门 -> 无偏置残差回注
    draw_op(ax, 14.95, y_bot + 0.22, 2.40, 0.88, '3× 逐倍上采样 (H/8→H)\nBilinear2× + GroupNorm\n+ DWConv3×3 (v2 修复塌缩)', fc=UCAN_STYLE['op_blue'], fontsize=6.8, bold=True)
    draw_poly_arrow(ax, [(15.60, y_top - 0.49), (15.60, y_bot + 0.66)], lw=1.05)

    draw_op(ax, 12.15, y_bot + 0.22, 2.45, 0.94, '质量非对称阀门 $\\times$ 内容门控\n$\\mathrm{valve}=\\alpha_h q + (1-q)$\n$\\mathrm{content\\_g}([U_4, \\mathrm{Up}, q, \\mathrm{hf}])$  L/H≈7.9×', fc=UCAN_STYLE['op_purple'], fontsize=6.4, bold=True)
    draw_circle_op(ax, 10.42, y_bot + 0.22, '•', r=0.17, fontsize=12.5)
    draw_op(ax, 9.26, y_bot + 0.22, 1.44, 0.80, 'Zero-Init Exit\nConv1×1 (无偏置)\n$U_4 + \\Delta U_4$', fc=UCAN_STYLE['op_pink'], fontsize=6.7, bold=True)

    draw_arrow(ax, (13.75, y_bot + 0.22), (13.38, y_bot + 0.22))
    draw_arrow(ax, (10.92, y_bot + 0.22), (10.59, y_bot + 0.22))
    draw_arrow(ax, (10.25, y_bot + 0.22), (9.98, y_bot + 0.22))
    # Up_feat 走上路绕入乘法门
    draw_poly_arrow(ax, [(13.55, y_bot + 0.22), (13.55, y_bot + 0.92), (10.42, y_bot + 0.92), (10.42, y_bot + 0.39)], lw=0.95)

    draw_legend_sidebar(ax, 17.00, 0.25, 1.58, 9.05)
    save_arch(fig, 'arch_02_v2_hlr_v2')


def draw_arch03_v31_apwr_family() -> None:
    """图 A3：v3.1 家族全览（V31_E1_APCalib / V31_E2_WDSR SOTA / V31_Causal_L1）。"""
    fig, ax = new_canvas(17.2, 9.2, (0, 19.2), (0, 10.2))

    # (a) 顶部 v3.1 统一宏架构（凸显全主干永久冻结 + E1/E2/Causal_L1 开关关系）
    draw_group(ax, 0.2, 5.95, 16.9, 3.95,
               title='(a) UCAN-APWR v3.1 家族统一宏架构：全单帧主干永久冻结 (0 可训) + RG2→RG3 交界统一物理校准与无损小波检索',
               bg=UCAN_STYLE['grp_white_bg'], bd=UCAN_STYLE['grp_white_bd'], fontsize=9.2)

    ym = 7.75
    draw_tensor_stack(ax, 0.78, ym, fc='#C8E6C9', ec='#2E7D32', label='X', sublabel='9帧 LQ')

    # 前段永久冻结框
    draw_group(ax, 1.32, 6.80, 3.65, 2.02, title='前段永久冻结 (no_grad, 0 可训)', bg='#F1F5F9', bd='#64748B', ls='--', fontsize=7.5, title_pos='top_center', title_color='#334155')
    draw_op(ax, 1.98, ym, 0.96, 0.72, 'ConvFirst\n(C=48)', fc=UCAN_STYLE['op_frozen'], ec='#64748B', ls='--', fontsize=7.1)
    draw_op(ax, 3.16, ym, 0.96, 0.72, 'RG1 (N)\nFrozen', fc=UCAN_STYLE['op_frozen'], ec='#64748B', ls='--', fontsize=7.1)
    draw_op(ax, 4.32, ym, 0.96, 0.72, 'RG2 (F)\nFrozen', fc=UCAN_STYLE['op_frozen'], ec='#64748B', ls='--', fontsize=7.1)
    draw_arrow(ax, (1.10, ym), (1.50, ym))
    draw_arrow(ax, (2.46, ym), (2.68, ym))
    draw_arrow(ax, (3.64, ym), (3.84, ym))
    draw_arrow(ax, (3.16, ym - 0.36), (4.32, ym - 0.36), color=UCAN_STYLE['share_red'], ls='--', lw=0.9, rad=0.25)

    # 核心可训区：RG2 -> RG3 交界统一注入 M2 + M3
    draw_group(ax, 5.18, 6.62, 6.32, 2.48, title='RG2→RG3 交界唯一可训区（总可训 0.179M / 0.379M）',
               bg=UCAN_STYLE['grp_pink_bg'], bd=UCAN_STYLE['grp_pink_bd'], fontsize=7.6, title_pos='top_left')
    draw_op(ax, 6.68, ym, 2.58, 0.96, 'M2 Stage 1: AP-Calib\n600px孔径先验 + 6档软分箱\n+ 正交频谱 + 重叠共识 (0.179M)',
            fc=UCAN_STYLE['op_yellow'], fontsize=6.7, bold=True)
    draw_op(ax, 9.90, ym, 2.78, 0.96, 'M3 Stage 2: WDSR-HLR\n无损2D Haar DWT/iDWT + 去重H-Bank\n+ 跨行可微 Top-6 差分检索 (+0.200M)',
            fc=UCAN_STYLE['op_orange'], fontsize=6.6, bold=True)
    draw_arrow(ax, (4.80, ym), (5.39, ym))
    draw_arrow(ax, (7.97, ym), (8.51, ym))

    # E1 旁路虚线（跳过 Stage 2，放置在 M3 正上方空白带，彻底避开左上标题）
    draw_poly_arrow(ax, [(8.24, ym), (8.24, 8.52), (11.66, 8.52), (11.66, ym)], color=UCAN_STYLE['share_blue'], ls='--', lw=1.1)
    ax.text(9.95, 8.60, 'V31_E1 旁路（关闭 Stage 2）', fontsize=6.7, color=UCAN_STYLE['share_blue'], ha='center', fontweight='bold')

    # Causal_L1 掩膜注入标识
    draw_op(ax, 8.34, 6.89, 5.75, 0.34,
            'V31_Causal_L1 开关：Stage 1/2 同步施加因果掩膜 $t_{\\mathrm{src}} \\leq \\min(t_{\\mathrm{tgt}}+1, T-1)$（零未来泄漏）',
            fc=UCAN_STYLE['op_pink'], ec=UCAN_STYLE['causal_purple'], ls='--', lw=0.95, fontsize=6.7, bold=True, text_color=UCAN_STYLE['causal_purple'], radius=0.08)

    # 后段永久冻结解码与重建框
    draw_group(ax, 11.72, 6.80, 4.45, 2.02, title='后段永久冻结解码重建 (0 可训)', bg='#F1F5F9', bd='#64748B', ls='--', fontsize=7.5, title_pos='top_center', title_color='#334155')
    draw_op(ax, 12.38, ym, 0.92, 0.72, 'RG3 (N)\nFrozen', fc=UCAN_STYLE['op_frozen'], ec='#64748B', ls='--', fontsize=7.1)
    draw_op(ax, 13.48, ym, 0.92, 0.72, 'RG4 (F)\nFrozen', fc=UCAN_STYLE['op_frozen'], ec='#64748B', ls='--', fontsize=7.1)
    draw_op(ax, 14.48, ym, 0.74, 0.68, 'Conv\n3×3', fc=UCAN_STYLE['op_frozen'], ec='#64748B', ls='--', fontsize=6.9)
    draw_circle_op(ax, 15.08, ym, '+', r=0.16)
    draw_op(ax, 15.68, ym, 0.72, 0.68, 'Conv\nLast', fc=UCAN_STYLE['op_frozen'], ec='#64748B', ls='--', fontsize=6.9)
    draw_tensor_stack(ax, 16.64, ym, fc='#F8BBD0', ec='#AD1457', label='Ŷ', sublabel='9帧恢复')

    draw_arrow(ax, (11.29, ym), (11.92, ym))
    draw_arrow(ax, (12.84, ym), (13.02, ym))
    draw_arrow(ax, (13.94, ym), (14.11, ym))
    draw_arrow(ax, (14.85, ym), (14.92, ym))
    draw_arrow(ax, (15.24, ym), (15.32, ym))
    draw_arrow(ax, (16.04, ym), (16.32, ym))
    draw_arrow(ax, (12.38, ym - 0.36), (13.48, ym - 0.36), color=UCAN_STYLE['share_red'], ls='--', lw=0.9, rad=0.25)

    # 浅层长残差
    draw_poly_arrow(ax, [(2.54, ym), (2.54, 9.28), (15.08, 9.28), (15.08, ym + 0.16)], lw=1.0)
    ax.text(8.8, 9.38, '冻结浅层长残差跳连 (x_first) ｜ iter 0 与单帧底座 A_init 严格恒等 (<1e-6)', fontsize=7.2, color='#374151', ha='center')

    # 底部家族对照条
    draw_op(ax, 8.65, 6.26, 16.1, 0.38,
            'v3.1 三主力对照：V31_E1_APCalib = 仅 M2 (0.179M) ｜ V31_E2_WDSR [SOTA] = M2 + M3 (0.379M) ｜ V31_Causal_L1 = M2 + M3 + L=1 严格因果掩膜 (0.379M)',
            fc='#FDEDEC', ec='#C0392B', lw=0.95, fontsize=7.4, bold=True, text_color='#922B21', radius=0.10)

    # (b) 左下：M2 Stage 1 AP-Calib 内部结构
    draw_group(ax, 0.2, 0.25, 7.95, 5.35,
               title='(b) M2 Stage 1：孔径物理辐射-频谱校准（AperturePhysicsCalibrator, 0.179M）',
               bg=UCAN_STYLE['grp_yellow_bg'], bd=UCAN_STYLE['grp_yellow_bd'], fontsize=8.6)

    # 上行：先验 + 条带统计 -> 2x Strip Attn
    yt1 = 4.25
    draw_op(ax, 1.38, yt1, 2.02, 0.90, '600px 合成孔径先验\n$P_{ap}=[q_{ap}, |\\partial q_{ap}|, q_{raw}]$\n(连续渐变, 替代 0/1 阶跃)', fc=UCAN_STYLE['op_green'], fontsize=6.5, bold=True)
    draw_op(ax, 3.68, yt1, 1.96, 0.90, '36 条带四阶统计编码\n$[\\mu, \\sigma, \\mathrm{low}_q, \\mathrm{high}_q, P_{ap}]$\n195d → LN → Linear(96)', fc=UCAN_STYLE['op_yellow'], fontsize=6.5)
    draw_op(ax, 6.22, yt1, 2.38, 0.92, '2× StripCrossFrameBlock\n几何相对偏置 + Frame/Col 嵌入\n(Causal_L1: 第0层L=1, 第1层L=0)', fc=UCAN_STYLE['op_orange'], fontsize=6.6, bold=True)
    draw_arrow(ax, (2.39, yt1), (2.70, yt1))
    draw_arrow(ax, (4.66, yt1), (5.03, yt1))

    # 下行：三步串行物理校准（6档软分箱 -> 正交可分离频谱门控 -> 重叠共识门）
    yb1 = 2.05
    draw_op(ax, 1.62, yb1, 2.32, 1.24, '① 6 档软强度分箱非线性校准\nΔz 线性插值至全宽 W + P_ap\n预测 6 组 (γ_m, β_m) 按像素幅度\nI_hat 软权重混合：暗区压噪+亮峰补顶', fc=UCAN_STYLE['op_purple'], fontsize=6.6, bold=True)
    draw_op(ax, 4.30, yb1, 2.36, 1.24, '② OrthoSepSpectralMod\n2D rFFT 距离(fy)/方位(fx)\n正交可分离幅值衰减滤波\n× 列级孔径频谱门控(保护纯H列)', fc=UCAN_STYLE['op_blue'], fontsize=6.6, bold=True)
    draw_op(ax, 6.82, yb1, 2.06, 1.24, '③ OverlapConsensusGate\n同地面多视角质量加权共识\n+ 单视角零掩膜 (s=0/11\n与 isolate_f4 严格零增量)', fc=UCAN_STYLE['op_green'], fontsize=6.6, bold=True)

    # 连接上行 Δz 到下行 ①②③
    draw_poly_arrow(ax, [(6.18, yt1 - 0.46), (6.18, 3.22), (1.62, 3.22), (1.62, yb1 + 0.62)], lw=1.05)
    ax.text(3.90, 3.31, 'Δz_strip [B, 9, 4, 96] 条件驱动辐射与频谱校准', fontsize=6.8, color='#374151', ha='center')
    draw_arrow(ax, (4.30, 3.22), (4.30, yb1 + 0.62), lw=0.95)
    draw_arrow(ax, (2.78, yb1), (3.12, yb1))
    draw_arrow(ax, (5.48, yb1), (5.79, yb1))

    # 消融反证 2 注释条
    draw_op(ax, 4.18, 0.72, 7.40, 0.56,
            '反证消融位点 [Abl_SameRow_StepPrior]：将连续 P_ap 退回二值 0/1 阶跃、6 档软分箱退回单线性 FiLM、关闭列频谱门控\n并锁回同行检索 → 单帧隔离起点塌缩 -0.0195 dB，Test F4 降 -0.0121 dB / F4 中心降 -0.0176 dB',
            fc='#FFFFFF', ec='#B7950B', ls=':', fontsize=6.5, text_color='#7D6608', radius=0.08)

    # (c) 右下：M3 Stage 2 WDSR-HLR 内部结构
    draw_group(ax, 8.40, 0.25, 8.70, 5.35,
               title='(c) M3 Stage 2：无损小波域跨行差分稀疏检索（WaveletDiffSparseRetriever, +0.200M）',
               bg=UCAN_STYLE['grp_blue_bg'], bd=UCAN_STYLE['grp_blue_bd'], fontsize=8.6)

    # 入口：2D Haar DWT
    draw_op(ax, 9.25, 3.95, 1.24, 1.02, '正交 2D Haar\nDWT (无损)\nF_cal →\n[LL,LH,HL,HH]', fc=UCAN_STYLE['op_green'], fontsize=6.8, bold=True)
    draw_circle_op(ax, 10.18, 3.95, 'S', r=0.16, fontsize=9.0)
    draw_arrow(ax, (9.87, 3.95), (10.02, 3.95))

    # 上路：粗路由键 + 物理地面去重 H-Bank + Top-6 跨行路由
    draw_op(ax, 11.65, 4.55, 2.25, 0.82, '粗结构路由键 (48d, L2-Norm)\nLL 均值 + LH/HL 方向能量\n(对全局灰度偏移天然不敏感)', fc=UCAN_STYLE['op_yellow'], fontsize=6.6)
    draw_op(ax, 14.32, 4.55, 2.40, 0.86, '物理地面去重 H-Bank\n每地面列仅留最高质量帧 (体量-49%)\n屏蔽同地面自检索｜Causal_L1 限左侧', fc=UCAN_STYLE['op_pink'], ec='#C0392B', fontsize=6.6, bold=True)
    draw_arrow(ax, (10.30, 4.08), (10.52, 4.55))
    draw_arrow(ax, (12.78, 4.55), (13.12, 4.55))

    # 中路：精细子带 Token + 保峰降采样 -> 可微 Top-6 双 Softmax 差分交叉注意力
    draw_op(ax, 11.72, 3.22, 2.40, 0.88, '保峰精细降采样 ($D_2=96$)\nSubbandProj([LL,LH,HL,HH])\n$\\mathrm{AvgPool}_2 + 0.1\\cdot\\mathrm{StrideDW}_2$', fc=UCAN_STYLE['op_blue'], fontsize=6.4, bold=True)
    draw_op(ax, 14.95, 3.22, 3.40, 0.96, '全 2D 跨行 Top-6 双 Softmax 差分检索\n_FineDiffCrossAttn ($\\tau=0.50$, 4 Heads)\n$\\mathrm{Attn}_1 - \\lambda\\cdot\\mathrm{Attn}_2$ + 可微偏置 coarse_bias', fc=UCAN_STYLE['op_orange'], fontsize=6.5, bold=True)
    draw_arrow(ax, (10.30, 3.82), (10.52, 3.22))
    draw_arrow(ax, (12.92, 3.22), (13.25, 3.22))
    # Top-6 路由结果与可微偏置向下注入差分检索
    draw_arrow(ax, (14.55, 4.12), (14.55, 3.70), color=UCAN_STYLE['share_red'], ls='--', lw=1.15)
    ax.text(15.72, 3.88, 'Top-6 索引 + coarse_bias', fontsize=6.5, color=UCAN_STYLE['share_red'], ha='center', fontweight='bold')

    # 下行：无损 2D Haar iDWT -> 质量非对称内容门控 -> Zero-Init 回注
    yb2 = 1.72
    draw_op(ax, 15.35, yb2, 2.38, 0.86, '正交 2D Haar iDWT\n残差 DWConv + 无损重构\n回原空间分辨率 [48, H, W]', fc=UCAN_STYLE['op_green'], fontsize=6.7, bold=True)
    draw_poly_arrow(ax, [(15.35, 2.74), (15.35, yb2 + 0.43)], lw=1.05)

    draw_op(ax, 12.22, yb2, 2.55, 0.88, '孔径质量非对称门控\nL 区高放行(0.58) / H 区低扰动(0.21)\n$\\odot$ 内容门控 gate_conv', fc=UCAN_STYLE['op_purple'], fontsize=6.5, bold=True)
    draw_circle_op(ax, 10.48, yb2, '•', r=0.16, fontsize=12.5)
    draw_op(ax, 9.36, yb2, 1.46, 0.80, 'Zero-Init Exit\n$F_{\\mathrm{dec}} = F_{\\mathrm{cal}}$\n$+ \\Delta F_{\\mathrm{wdsr}}$', fc=UCAN_STYLE['op_pink'], fontsize=6.6, bold=True)

    draw_arrow(ax, (14.16, yb2), (13.50, yb2))
    draw_arrow(ax, (10.94, yb2), (10.64, yb2))
    draw_arrow(ax, (10.32, yb2), (10.09, yb2))
    draw_poly_arrow(ax, [(13.86, yb2), (13.86, yb2 + 0.66), (10.48, yb2 + 0.66), (10.48, yb2 + 0.16)], lw=0.95)

    # 消融反证 1 & E3 原语库注记条
    draw_op(ax, 12.75, 0.72, 8.15, 0.56,
            '反证 1 [Abl_Bilinear]：撤掉 Haar DWT/iDWT 改回 8×8 Conv+3×Bilinear（参+56%）→ F4 暴跌 -0.0288 dB、跨帧净增腰斩\n扩展对比 [E3_Full_Proto]：附加 M=64 静态原语库（+0.072M）稀释 H-Bank 权重至 0.92，全指标略逊 E2 故未采纳',
            fc='#FFFFFF', ec='#2E6B9E', ls=':', fontsize=6.5, text_color='#1B4F72', radius=0.08)

    # 右侧统一图例栏（附 Frozen 与 Causal 徽章）
    draw_legend_sidebar(ax, 17.40, 0.25, 1.58, 9.65, extra_items=[
        ('FROZEN', '永久冻结主干\n0 可训参数'),
        ('CAUSAL', 'Causal_L1 掩膜\n零未来泄漏'),
    ])
    save_arch(fig, 'arch_03_v31_apwr_family')


def main() -> None:
    setup_style()
    draw_arch01_v1_v2_token_c()
    draw_arch02_v2_hlr_v2()
    draw_arch03_v31_apwr_family()
    print('All architecture diagrams generated successfully.')


if __name__ == '__main__':
    main()
