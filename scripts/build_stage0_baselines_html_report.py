#!/usr/bin/env python3
"""生成 Stage 0 多基准模型独立测试集对比高清晰逐帧图与离线自包含 HTML 报告。"""

from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import yaml


ROOT = Path("/data/cjz/SAR_Sequence_Restore")
STAGE0_JSON = ROOT / "docs/33_step32_128_v2/eval_stage0_qh4_ql2/eval_summary_v2.json"
ALL3_JSON = ROOT / "docs/33_step32_128_v2/eval_all3groups/eval_summary_v2.json"
FIG_DIR = ROOT / "docs/33_step32_128_v2/eval_stage0_qh4_ql2/report_figs"
OUT_HTML = ROOT / "docs/33_step32_128_v2/SAR_Stage0_Baselines_Test_Report.html"

# 严格限定报告对比的 5 个核心模型与测试集 split
MODELS_C = ["00_LQ", "01_A_init", "05_Restormer", "04_V31_v2", "06_BasicVSRPP"]
MODELS_B = ["00_LQ", "01_A_init", "04_V31_v2"]
REF_MODELS_C = ["00_LQ", "01_A_init", "04_V31_v2"]

# 实际用于 qh4_ql2 训练的模型记录目录（用于核验精确训练超参）
QH4_EXP_DIRS = {
    "01_A_init": ROOT / "experiments/sar33v2_qh4_ql2_01_a_init_s42",
    "05_Restormer": ROOT / "experiments/sar33v2_qh4_ql2_05_restormer_s42",
    "04_V31_v2": ROOT / "experiments/sar33v2_qh4_ql2_04_v31_v2_s42",
    "06_BasicVSRPP": ROOT / "experiments/sar33v2_qh4_ql2_06_basicvsrpp_s42",
}

MODEL_META = {
    "00_LQ": {
        "short": "00_LQ",
        "arch": "Identity (1-bit Input)",
        "color": "#64748B",
        "pill_bg": "#F1F5F9",
        "pill_fg": "#334155",
        "lw": 1.6,
        "marker": None,
        "zorder": 2,
    },
    "01_A_init": {
        "short": "01_A_init (UCAN)",
        "arch": "UCAN (Single-Frame)",
        "color": "#2E6B9E",
        "pill_bg": "#EBF3FA",
        "pill_fg": "#1B4F72",
        "lw": 1.9,
        "marker": "o",
        "zorder": 3,
    },
    "05_Restormer": {
        "short": "05_Restormer",
        "arch": "Restormer (Single-Frame)",
        "color": "#B7791F",
        "pill_bg": "#FEF5E7",
        "pill_fg": "#7E5109",
        "lw": 1.9,
        "marker": "s",
        "zorder": 4,
    },
    "04_V31_v2": {
        "short": "04_V31_v2 (UCANSeq)",
        "arch": "UCANSequence (Ours)",
        "color": "#C0392B",
        "pill_bg": "#FDEDEC",
        "pill_fg": "#922B21",
        "lw": 2.3,
        "marker": "^",
        "zorder": 6,
    },
    "06_BasicVSRPP": {
        "short": "06_BasicVSRPP",
        "arch": "BasicVSRPPForSAR",
        "color": "#148F77",
        "pill_bg": "#E8F8F5",
        "pill_fg": "#0E6251",
        "lw": 2.2,
        "marker": "D",
        "zorder": 5,
    },
}


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_actual_train_specs() -> dict[str, dict[str, Any]]:
    """从各实验目录实际落盘的 YAML 与权重软链中读取真实训练配置。"""
    specs: dict[str, dict[str, Any]] = {}
    for mk, exp_dir in QH4_EXP_DIRS.items():
        yml_files = sorted(exp_dir.glob("*.yml"))
        if not yml_files:
            raise FileNotFoundError(f"未找到训练配置 YAML: {exp_dir}")
        yml_path = yml_files[0]
        with yml_path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        tr = cfg.get("train", {})
        ds = cfg.get("datasets", {}).get("train", {})
        opt = tr.get("optim_g", {})
        sch = tr.get("scheduler", {})
        best_link = exp_dir / "models" / "net_g_best_psnr.pth"
        best_target = best_link.resolve().name if best_link.exists() else "-"
        bs = ds.get("batch_size_per_gpu")
        accum = tr.get("grad_accum_steps") or tr.get("accum_iter") or 1
        eff_bs = bs * accum if bs is not None else None
        extra_losses = [el.get("type") for el in tr.get("extra_losses", []) if isinstance(el, dict)]
        specs[mk] = {
            "yml_name": yml_path.name,
            "dataset_type": ds.get("type"),
            "bs": bs,
            "accum": accum,
            "eff_bs": eff_bs,
            "total_iter": tr.get("total_iter"),
            "warmup_iter": tr.get("warmup_iter"),
            "optim_type": opt.get("type"),
            "lr": opt.get("lr"),
            "scheduler_type": sch.get("type"),
            "pixel_loss": tr.get("pixel_opt", {}).get("type"),
            "extra_losses": extra_losses,
            "amp_dtype": tr.get("amp_dtype"),
            "ema_decay": tr.get("ema_decay"),
            "best_ckpt": best_target,
            "freeze_backbone_iters": tr.get("freeze_backbone_iters"),
            "backbone_lr": tr.get("backbone_lr"),
            "fix_flow_iters": tr.get("fix_flow_iters"),
            "flow_lr_mul": tr.get("flow_lr_mul"),
            "mse_loss_weight": tr.get("mse_loss_weight"),
            "l_region_weight": tr.get("l_region_weight"),
            "f4_frame_weight": tr.get("f4_frame_weight"),
        }
    return specs


def encode_png_b64(png_path: Path) -> str:
    """读取本地 PNG 并通过 PIL 重存优化后编码为 Base64 data URI 字符串。"""
    with Image.open(png_path) as img:
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        raw_bytes = buf.getvalue()
    return "data:image/png;base64," + base64.b64encode(raw_bytes).decode("ascii")


def plot_group_comparison(
    *,
    mixed_data: dict[str, Any],
    unif_data: dict[str, Any],
    mixed_tag: str,
    unif_tag: str,
    mixed_models: list[str],
    unif_models: list[str],
    title_text: str,
    out_path: Path,
) -> None:
    """绘制单组（混合采样实线 vs 均匀采样虚线）逐帧 PSNR & SSIM 对比图。"""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
        }
    )

    frames = list(range(33))
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=220)
    metric_specs = [
        ("f0_f32_psnr_mean", "PSNR (dB)", "Per-Frame PSNR across 33 Sliding Frames"),
        ("f0_f32_ssim_mean", "SSIM", "Per-Frame SSIM across 33 Sliding Frames"),
    ]

    for ax, (metric_key, ylabel, sub_title) in zip(axes, metric_specs):
        # 标注低比特核心区域 (F12..F20) 及中心最全 L 帧 (F16)
        ax.axvspan(12, 20, color="#EEF4FA", alpha=0.85, zorder=0)
        ax.axvline(16, color="#94A3B8", linestyle=":", linewidth=1.25, zorder=1)

        # 绘制均匀采样参考虚线
        for mk in unif_models:
            vals = unif_data[mk]["raw"][metric_key]
            meta = MODEL_META[mk]
            ax.plot(
                frames,
                vals,
                color=meta["color"],
                linestyle="--",
                linewidth=1.65,
                alpha=0.86,
                zorder=meta["zorder"],
                label=f"{meta['short']} [{unif_tag}, uniform]",
            )

        # 绘制混合采样主实线
        for mk in mixed_models:
            vals = mixed_data[mk]["raw"][metric_key]
            meta = MODEL_META[mk]
            ax.plot(
                frames,
                vals,
                color=meta["color"],
                linestyle="-",
                linewidth=meta["lw"],
                marker=meta["marker"],
                markersize=3.4,
                markevery=4,
                zorder=meta["zorder"] + 5,
                label=f"{meta['short']} [{mixed_tag}, mixed]",
            )

        ax.set_title(sub_title, fontsize=10.5, fontweight="bold", color="#1E293B", pad=8)
        ax.set_xlabel("Frame Index (F0..F32, 8px Step; F16 Center)", fontsize=9.2, color="#334155")
        ax.set_ylabel(ylabel, fontsize=9.5, color="#334155")
        ax.set_xlim(0, 32)
        ax.set_xticks([0, 4, 8, 12, 16, 20, 24, 28, 32])
        ax.margins(y=0.07)
        ax.grid(True, alpha=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # 在顶部留白区放置 L_core 与 F16 注释徽标，避免遮挡任何底部或中部曲线
        y0, y1 = ax.get_ylim()
        span = max(y1 - y0, 1e-6)
        ax.set_ylim(y0 - 0.02 * span, y1 + 0.14 * span)
        ax.text(
            16,
            y1 + 0.105 * span,
            "L-core (F12-F20) | Center F16",
            ha="center",
            va="top",
            fontsize=8.0,
            color="#475569",
            bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#CBD5E1", alpha=0.92),
        )

    handles, labels = axes[0].get_legend_handles_labels()
    n_cols = 4 if len(labels) <= 8 else 4
    fig.suptitle(title_text, fontsize=12.0, fontweight="bold", color="#0F172A", y=0.97)
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=n_cols,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=8.1,
        columnspacing=1.2,
        handlelength=2.4,
    )
    # 预留足够底部空间，确保多列外部图例完全不与坐标轴标签重叠
    bottom_pad = 0.20 if len(labels) <= 6 else 0.24
    fig.tight_layout(rect=[0.01, bottom_pad, 0.99, 0.92])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def fmt_psnr(val: float | None) -> str:
    return "-" if val is None else f"{val:.2f}"


def fmt_ssim(val: float | None) -> str:
    return "-" if val is None else f"{val:.4f}"


def fmt_signed(val: float | None, digits: int = 2) -> str:
    if val is None:
        return "-"
    return f"{val:+.{digits}f}"


def fmt_params_m(n_params: int | None) -> str:
    if not n_params:
        return "0"
    return f"{n_params / 1e6:.2f}M"


def fmt_ms_seq(entry: dict[str, Any]) -> str:
    el = entry.get("elapsed_s")
    n = entry.get("n_seqs")
    if el is None or not n:
        return "-"
    return f"{el * 1000.0 / n:.1f}"


def pill_model(mk: str) -> str:
    meta = MODEL_META[mk]
    return (
        f'<span class="pill" style="background:{meta["pill_bg"]};'
        f'color:{meta["pill_fg"]};border:1px solid {meta["color"]}40;">'
        f'{html.escape(meta["short"])}</span>'
    )


def render_delta_badge(val: float | None, digits: int = 2, unit: str = "") -> str:
    if val is None:
        return '<span class="muted">-</span>'
    cls = "badge-pos" if val > 0 else ("badge-neg" if val < 0 else "badge-neu")
    return f'<span class="delta-badge {cls}">{val:+.{digits}f}{unit}</span>'


def build_group_c_rows(
    qh4_test: dict[str, Any],
    q3_test: dict[str, Any],
) -> str:
    """构建 Group C (qh4_ql2 与 q3) 指标对比表 HTML 行，按主表+参考分组并高亮最佳值。"""
    qh4_mean_psnrs = [qh4_test[m]["raw"]["mean_33_psnr"] for m in MODELS_C if m != "00_LQ"]
    qh4_mean_ssims = [qh4_test[m]["raw"]["mean_33_ssim"] for m in MODELS_C if m != "00_LQ"]
    qh4_lcore_psnrs = [qh4_test[m]["raw"]["l_core_psnr"] for m in MODELS_C if m != "00_LQ"]
    qh4_lcore_ssims = [qh4_test[m]["raw"]["l_core_ssim"] for m in MODELS_C if m != "00_LQ"]
    qh4_f16_psnrs = [qh4_test[m]["raw"]["f16_psnr"] for m in MODELS_C if m != "00_LQ"]
    qh4_f16_ssims = [qh4_test[m]["raw"]["f16_ssim"] for m in MODELS_C if m != "00_LQ"]

    best_mp = max(qh4_mean_psnrs)
    best_ms = max(qh4_mean_ssims)
    best_lp = max(qh4_lcore_psnrs)
    best_ls = max(qh4_lcore_ssims)
    best_fp = max(qh4_f16_psnrs)
    best_fs = max(qh4_f16_ssims)

    def _cell_pair(p: float, s: float, bp: float | None, bs: float | None) -> str:
        p_txt = f"<strong>{p:.2f}</strong>" if bp is not None and abs(p - bp) < 1e-9 else f"{p:.2f}"
        s_txt = f"<strong>{s:.4f}</strong>" if bs is not None and abs(s - bs) < 1e-9 else f"{s:.4f}"
        return f"{p_txt} / {s_txt}"

    rows: list[str] = []
    for idx, mk in enumerate(MODELS_C):
        entry = qh4_test[mk]
        raw = entry["raw"]
        grp_cell = f'<td rowspan="{len(MODELS_C)}" class="grp-cell">qh4_ql2<br><span class="muted">混合 (avg Q=3.0)</span></td>' if idx == 0 else ""
        is_best = mk != "00_LQ"
        iso = entry.get("isolate_f16_psnr_gain")
        row_cls = ' class="row-ours"' if mk == "04_V31_v2" else ""
        rows.append(
            f"<tr{row_cls}>"
            f"{grp_cell}"
            f"<td>{pill_model(mk)}</td>"
            f'<td class="num">{fmt_params_m(entry.get("n_params"))}</td>'
            f'<td class="num">{_cell_pair(raw["mean_33_psnr"], raw["mean_33_ssim"], best_mp if is_best else None, best_ms if is_best else None)}</td>'
            f'<td class="num">{fmt_psnr(raw["h_anchor_psnr"])}</td>'
            f'<td class="num">{_cell_pair(raw["l_core_psnr"], raw["l_core_ssim"], best_lp if is_best else None, best_ls if is_best else None)}</td>'
            f'<td class="num">{_cell_pair(raw["f16_psnr"], raw["f16_ssim"], best_fp if is_best else None, best_fs if is_best else None)}</td>'
            f'<td class="num">{fmt_signed(raw["gH_minus_gL_psnr"], 2)} / {fmt_signed(raw["gH_minus_gL_ssim"], 4)}</td>'
            f'<td class="num">{raw["overlap_mad"]:.3f}</td>'
            f'<td class="num">{render_delta_badge(iso, 2, " dB") if iso is not None else "<span class=muted>-</span>"}</td>'
            f'<td class="num">{fmt_ms_seq(entry)}</td>'
            "</tr>"
        )

    for idx, mk in enumerate(REF_MODELS_C):
        entry = q3_test[mk]
        raw = entry["raw"]
        grp_cell = f'<td rowspan="{len(REF_MODELS_C)}" class="grp-cell ref-cell">q3<br><span class="muted">均匀参考 (Q=3.0)</span></td>' if idx == 0 else ""
        iso = entry.get("isolate_f16_psnr_gain")
        rows.append(
            f'<tr class="row-ref">'
            f"{grp_cell}"
            f"<td>{pill_model(mk)}</td>"
            f'<td class="num">{fmt_params_m(entry.get("n_params"))}</td>'
            f'<td class="num">{raw["mean_33_psnr"]:.2f} / {raw["mean_33_ssim"]:.4f}</td>'
            f'<td class="num">{fmt_psnr(raw["h_anchor_psnr"])}</td>'
            f'<td class="num">{raw["l_core_psnr"]:.2f} / {raw["l_core_ssim"]:.4f}</td>'
            f'<td class="num">{raw["f16_psnr"]:.2f} / {raw["f16_ssim"]:.4f}</td>'
            f'<td class="num">{fmt_signed(raw["gH_minus_gL_psnr"], 2)} / {fmt_signed(raw["gH_minus_gL_ssim"], 4)}</td>'
            f'<td class="num">{raw["overlap_mad"]:.3f}</td>'
            f'<td class="num">{render_delta_badge(iso, 2, " dB") if iso is not None else "<span class=muted>-</span>"}</td>'
            f'<td class="num">{fmt_ms_seq(entry)}</td>'
            "</tr>"
        )
    return "\n".join(rows)


def build_group_b_rows(qh3_test: dict[str, Any], q2p5_test: dict[str, Any]) -> str:
    """构建 Group B (qh3_ql2 与 q2p5) 精简对比表。"""
    rows: list[str] = []
    for tag, tag_label, tdict, cls_name in [
        ("qh3_ql2", "qh3_ql2<br><span class='muted'>混合 (avg Q=2.5)</span>", qh3_test, ""),
        ("q2p5", "q2p5<br><span class='muted'>均匀参考 (Q=2.5)</span>", q2p5_test, "row-ref"),
    ]:
        for idx, mk in enumerate(MODELS_B):
            entry = tdict[mk]
            raw = entry["raw"]
            grp_cell = f'<td rowspan="{len(MODELS_B)}" class="grp-cell{" ref-cell" if tag=="q2p5" else ""}">{tag_label}</td>' if idx == 0 else ""
            iso = entry.get("isolate_f16_psnr_gain")
            row_cls = ' class="row-ours"' if (tag == "qh3_ql2" and mk == "04_V31_v2") else (f' class="{cls_name}"' if cls_name else "")
            rows.append(
                f"<tr{row_cls}>"
                f"{grp_cell}"
                f"<td>{pill_model(mk)}</td>"
                f'<td class="num">{raw["mean_33_psnr"]:.2f} / {raw["mean_33_ssim"]:.4f}</td>'
                f'<td class="num">{raw["h_anchor_psnr"]:.2f}</td>'
                f'<td class="num">{raw["l_core_psnr"]:.2f} / {raw["l_core_ssim"]:.4f}</td>'
                f'<td class="num">{raw["f16_psnr"]:.2f} / {raw["f16_ssim"]:.4f}</td>'
                f'<td class="num">{fmt_signed(raw["gH_minus_gL_psnr"], 2)} / {fmt_signed(raw["gH_minus_gL_ssim"], 4)}</td>'
                f'<td class="num">{raw["overlap_mad"]:.3f}</td>'
                f'<td class="num">{render_delta_badge(iso, 2, " dB") if iso is not None else "<span class=muted>-</span>"}</td>'
                "</tr>"
            )
    return "\n".join(rows)


def fmt_paired_cell(stat: dict[str, Any]) -> str:
    d = stat["mean_delta"]
    ci = stat["ci95_half"]
    wr = stat["win_rate"] * 100.0
    cls = "badge-pos" if d > 0 else "badge-neg"
    return (
        f'<span class="delta-badge {cls}">{d:+.2f} &plusmn; {ci:.2f} dB</span>'
        f' <span class="muted">({wr:.1f}%)</span>'
    )


def build_html(
    *,
    stage0: dict[str, Any],
    all3: dict[str, Any],
    train_specs: dict[str, dict[str, Any]],
    fig1_b64: str,
    fig2_b64: str,
) -> str:
    qh4_test = stage0["results"]["qh4_ql2"]["test"]
    q3_test = all3["results"]["q3"]["test"]
    qh3_test = all3["results"]["qh3_ql2"]["test"]
    q2p5_test = all3["results"]["q2p5"]["test"]

    n_seqs = qh4_test["04_V31_v2"]["n_seqs"]
    n_frames_total = n_seqs * 33

    v31_c = qh4_test["04_V31_v2"]["raw"]
    bvsr_c = qh4_test["06_BasicVSRPP"]["raw"]
    rest_c = qh4_test["05_Restormer"]["raw"]
    ainit_c = qh4_test["01_A_init"]["raw"]
    lq_c = qh4_test["00_LQ"]["raw"]

    q3_v31 = q3_test["04_V31_v2"]["raw"]
    q3_lq = q3_test["00_LQ"]["raw"]

    qh3_v31 = qh3_test["04_V31_v2"]["raw"]
    qh3_ainit = qh3_test["01_A_init"]["raw"]
    qh3_lq = qh3_test["00_LQ"]["raw"]
    q2p5_v31 = q2p5_test["04_V31_v2"]["raw"]
    q2p5_ainit = q2p5_test["01_A_init"]["raw"]
    q2p5_lq = q2p5_test["00_LQ"]["raw"]

    ps_c = qh4_test["_paired_stats"]
    ps_qh3 = qh3_test["_paired_stats"]
    ps_q2p5 = q2p5_test["_paired_stats"]

    # 提取关键训练超参，确保说明与真实实验记录完全一致
    s_a = train_specs["01_A_init"]
    s_r = train_specs["05_Restormer"]
    s_v = train_specs["04_V31_v2"]
    s_b = train_specs["06_BasicVSRPP"]
    rest_opt_steps = int(s_r["total_iter"]) // int(s_r["accum"])

    group_c_rows = build_group_c_rows(qh4_test, q3_test)
    group_b_rows = build_group_b_rows(qh3_test, q2p5_test)

    bvsr_psnr_lead = bvsr_c["mean_33_psnr"] - v31_c["mean_33_psnr"]
    v31_vs_q3_gap = v31_c["mean_33_psnr"] - q3_v31["mean_33_psnr"]
    v31_vs_q2p5_gap = qh3_v31["mean_33_psnr"] - q2p5_v31["mean_33_psnr"]
    v31_vs_q2p5_lcore_gap = qh3_v31["l_core_psnr"] - q2p5_v31["l_core_psnr"]
    qh3_vs_q2p5_lq_gap = qh3_lq["mean_33_psnr"] - q2p5_lq["mean_33_psnr"]
    q2p5_vs_q3_v31_diff = q2p5_v31["mean_33_psnr"] - q3_v31["mean_33_psnr"]

    # 仅保留严格限定模型：00_LQ, 01_A_init, 05_Restormer, 04_V31_v2, 06_BasicVSRPP
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>1-bit SAR 序列恢复 Stage 0 独立测试集对比报告</title>
  <style>
    :root {{
      --navy: #1B365D;
      --blue: #2E6B9E;
      --red: #C0392B;
      --teal: #148F77;
      --amber: #B7791F;
      --purple: #6C3483;
      --bg: #F6F8FA;
      --card: #FFFFFF;
      --border: #DCE3EB;
      --text: #1E293B;
      --muted: #64748B;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 24px 16px 48px;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      line-height: 1.58;
      font-size: 14px;
    }}
    .container {{
      max-width: 1220px;
      margin: 0 auto;
    }}
    header.hero {{
      background: linear-gradient(135deg, #162B4D 0%, #24477A 65%, #1B5E63 100%);
      color: #FFFFFF;
      border-radius: 12px;
      padding: 24px 28px;
      margin-bottom: 18px;
      box-shadow: 0 6px 20px rgba(27, 54, 93, 0.14);
    }}
    header.hero h1 {{
      margin: 0 0 8px;
      font-size: 22px;
      font-weight: 700;
      letter-spacing: 0.2px;
    }}
    header.hero .subtitle {{
      margin: 0 0 12px;
      color: #DCE8F7;
      font-size: 13.5px;
    }}
    .meta-pills {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }}
    .meta-pill {{
      background: rgba(255, 255, 255, 0.14);
      border: 1px solid rgba(255, 255, 255, 0.22);
      border-radius: 999px;
      padding: 3px 11px;
      font-size: 12px;
      color: #F8FAFC;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 14px;
      margin-bottom: 18px;
    }}
    .kpi-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-top: 4px solid var(--blue);
      border-radius: 10px;
      padding: 14px 16px;
      box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    }}
    .kpi-card.teal {{ border-top-color: var(--teal); }}
    .kpi-card.red {{ border-top-color: var(--red); }}
    .kpi-card.amber {{ border-top-color: var(--amber); }}
    .kpi-label {{
      font-size: 12px;
      color: var(--muted);
      font-weight: 600;
      margin-bottom: 4px;
    }}
    .kpi-value {{
      font-size: 21px;
      font-weight: 700;
      color: var(--navy);
      font-variant-numeric: tabular-nums;
      margin-bottom: 4px;
    }}
    .kpi-sub {{
      font-size: 12px;
      color: #475569;
    }}
    section.card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 20px 24px;
      margin-bottom: 18px;
      box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }}
    h2 {{
      margin: 0 0 12px;
      font-size: 17px;
      color: var(--navy);
      border-bottom: 2px solid #E8EEF5;
      padding-bottom: 7px;
    }}
    h3 {{
      margin: 16px 0 8px;
      font-size: 14.5px;
      color: #243B53;
    }}
    .callout {{
      background: #F8FAFC;
      border-left: 4px solid var(--blue);
      border-radius: 6px;
      padding: 11px 14px;
      margin: 12px 0;
      font-size: 13.2px;
    }}
    .callout.warn {{
      background: #FFFBF0;
      border-left-color: var(--amber);
    }}
    .callout.critical {{
      background: #FDF4F3;
      border-left-color: var(--red);
    }}
    .table-wrap {{
      overflow-x: auto;
      margin: 10px 0 12px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 12.8px;
    }}
    th, td {{
      border: 1px solid var(--border);
      padding: 7px 9px;
      vertical-align: middle;
    }}
    th {{
      background: #F1F5F9;
      color: #1E293B;
      font-weight: 600;
      text-align: left;
      white-space: nowrap;
    }}
    th.num, td.num {{
      text-align: right;
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
    }}
    td.grp-cell {{
      font-weight: 700;
      background: #F8FAFC;
      color: var(--navy);
      white-space: nowrap;
    }}
    td.ref-cell {{
      background: #F8FAFC;
      color: #475569;
    }}
    tr.row-ours td {{
      background: #FFFDFC;
    }}
    tr.row-ref td {{
      background: #FAFCFE;
      color: #334155;
    }}
    .pill {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-weight: 600;
      font-size: 12px;
      white-space: nowrap;
    }}
    .delta-badge {{
      display: inline-block;
      padding: 1px 6px;
      border-radius: 4px;
      font-weight: 600;
      font-size: 12px;
      font-variant-numeric: tabular-nums;
    }}
    .badge-pos {{ background: #E8F8F5; color: #0E6251; }}
    .badge-neg {{ background: #FDEDEC; color: #922B21; }}
    .badge-neu {{ background: #F1F5F9; color: #475569; }}
    .muted {{
      color: var(--muted);
      font-size: 12px;
    }}
    .footnote {{
      font-size: 12.2px;
      color: #475569;
      margin: 6px 0 12px;
    }}
    figure {{
      margin: 14px 0 8px;
      padding: 10px;
      background: #FAFBFD;
      border: 1px solid var(--border);
      border-radius: 8px;
      text-align: center;
    }}
    figure img {{
      max-width: 100%;
      height: auto;
      cursor: zoom-in;
      border-radius: 4px;
    }}
    figcaption {{
      margin-top: 8px;
      font-size: 12.5px;
      color: #475569;
      text-align: left;
    }}
    ul.takeaways {{
      margin: 8px 0 0;
      padding-left: 20px;
    }}
    ul.takeaways li {{
      margin-bottom: 6px;
    }}
    .glossary-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px 18px;
    }}
    .gloss-item {{
      border-bottom: 1px dashed #E2E8F0;
      padding-bottom: 6px;
      font-size: 12.8px;
    }}
    .gloss-term {{
      font-weight: 700;
      color: var(--navy);
    }}
    .lightbox {{
      display: none;
      position: fixed;
      inset: 0;
      background: rgba(15, 23, 42, 0.88);
      z-index: 9999;
      align-items: center;
      justify-content: center;
      padding: 24px;
      cursor: zoom-out;
    }}
    .lightbox.open {{ display: flex; }}
    .lightbox img {{
      max-width: 96vw;
      max-height: 92vh;
      background: #FFFFFF;
      border-radius: 8px;
      padding: 6px;
    }}
    code {{
      background: #F1F5F9;
      padding: 1px 5px;
      border-radius: 4px;
      font-size: 12.3px;
      color: #0F172A;
    }}
    @media (max-width: 920px) {{
      .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .glossary-grid {{ grid-template-columns: 1fr; }}
    }}
    @media print {{
      body {{ background: #FFFFFF; padding: 0; }}
      section.card, .kpi-card {{ box-shadow: none; break-inside: avoid; }}
    }}
  </style>
</head>
<body>
<div class="container">
  <header class="hero">
    <h1>1-bit SAR 滑窗序列恢复：Stage 0 多基准模型独立测试集对比报告</h1>
    <p class="subtitle">仅统计未见过场景独立测试集 <code>city1_histeq</code>（Raw 原生评估模式，不含任何验证集或后处理分支）</p>
    <div class="meta-pills">
      <span class="meta-pill">测试规模：{n_seqs} 条序列 / {n_frames_total:,} 帧</span>
      <span class="meta-pill">序列规格：33 帧 &times; 128&times;128 px（步进 8 px）</span>
      <span class="meta-pill">对比模型：00_LQ / 01_A_init / 05_Restormer / 04_V31_v2 / 06_BasicVSRPP</span>
      <span class="meta-pill">重点实验组：Group C (avg Q=3.0) &amp; Group B (avg Q=2.5)</span>
    </div>
  </header>

  <div class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-label">独立测试集基准规模</div>
      <div class="kpi-value">{n_seqs} seqs</div>
      <div class="kpi-sub"><code>city1_histeq</code> 共 {n_frames_total:,} 帧；<code>qh4_ql2</code> 原始输入 {lq_c["mean_33_psnr"]:.2f} dB / {lq_c["mean_33_ssim"]:.4f}</div>
    </div>
    <div class="kpi-card teal">
      <div class="kpi-label">qh4_ql2 最佳 PSNR（时序循环基准）</div>
      <div class="kpi-value">{bvsr_c["mean_33_psnr"]:.2f} dB</div>
      <div class="kpi-sub"><code>06_BasicVSRPP</code>（7.21M）；L 核心 {bvsr_c["l_core_psnr"]:.2f} dB；<code>iso_F16</code> {qh4_test["06_BasicVSRPP"]["isolate_f16_psnr_gain"]:+.2f} dB</div>
    </div>
    <div class="kpi-card red">
      <div class="kpi-label">qh4_ql2 最佳 SSIM（轻量序列方案）</div>
      <div class="kpi-value">{v31_c["mean_33_ssim"]:.4f}</div>
      <div class="kpi-sub"><code>04_V31_v2</code>（仅 1.07M）；Mean {v31_c["mean_33_psnr"]:.2f} dB；相对 <code>01_A_init</code> 胜率 {ps_c["V31_vs_01_A_init_mean_raw"]["win_rate"]*100:.1f}%</div>
    </div>
    <div class="kpi-card amber">
      <div class="kpi-label">混合采样 vs 均匀参考核心落差</div>
      <div class="kpi-value">未追平</div>
      <div class="kpi-sub"><code>04_V31_v2</code>: <code>qh4_ql2</code> 低于 <code>q3</code> {abs(v31_vs_q3_gap):.2f} dB；<code>qh3_ql2</code> 低于 <code>q2p5</code> {abs(v31_vs_q2p5_gap):.2f} dB</div>
    </div>
  </div>

  <!-- Section 1 -->
  <section class="card">
    <h2>1. 模型来源、结构定位与训练设定</h2>
    <div class="callout">
      <strong>核心结构纠偏：</strong><code>01_A_init</code> 是<strong>纯单帧 UCAN 模型</strong>（0.68M 参数，<code>SARSingleDataset</code> 单帧随机裁剪训练），网络内部<strong>不包含任何跨帧交互或序列对齐模块</strong>。序列建模是从 <code>04_V31_v2</code> 才开始引入的：<code>04_V31_v2</code> 以 <code>01_A_init</code> 最佳权重为骨干，<strong>永久冻结编码器</strong>（前 {s_v["freeze_backbone_iters"]} iter 冻结全骨干后，解冻解码器以低学习率微调），仅在残差组 <code>RG2</code> 与 <code>RG3</code> 之间嵌入物理孔径校准与小波稀疏检索序列模块。
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>模型标识</th>
            <th>网络类型</th>
            <th class="num">参数量</th>
            <th>输入粒度</th>
            <th>来源与核心机理</th>
            <th><code>qh4_ql2</code> 实际训练设定（核验自实验配置）</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>{pill_model("00_LQ")}</td>
            <td>恒等映射（无模型）</td>
            <td class="num">0</td>
            <td>1 帧 / 序列</td>
            <td>模拟低比特量化并反量化后的原始退化 SAR 输入基线（未经过任何神经网络重建）。</td>
            <td>无需训练；直接用于度量混合量化与平滑滑动窗带来的初始失真基线。</td>
          </tr>
          <tr>
            <td>{pill_model("01_A_init")}</td>
            <td><code>UCAN</code></td>
            <td class="num">{fmt_params_m(qh4_test["01_A_init"]["n_params"])}</td>
            <td>单帧（128&times;128）</td>
            <td>源自开源基线 <code>hokiyoshi/UCAN</code>（Apache-2.0），采用 Hedgehog 线性注意力、RoPE 旋转位置编码与 LKSA 大核空间注意力；无时序分支。</td>
            <td>单帧数据集 <code>bs={s_a["bs"]}</code>，{s_a["optim_type"]}(<code>lr={s_a["lr"]:.1e}</code>)，Cosine 调度 {s_a["total_iter"]:,} iter（最佳 ckpt <code>{s_a["best_ckpt"]}</code>），{s_a["pixel_loss"]}，<code>{s_a["amp_dtype"]}</code> + EMA。</td>
          </tr>
          <tr>
            <td>{pill_model("05_Restormer")}</td>
            <td><code>Restormer</code></td>
            <td class="num">{fmt_params_m(qh4_test["05_Restormer"]["n_params"])}</td>
            <td>单帧（128&times;128）</td>
            <td>CVPR 2022 经典单图恢复 Transformer（1 通道 SAR 适配版，4 级编解码 <code>[4,6,6,8]</code> + <code>Ref=4</code>），含 MDTA 通道注意力与 GDFN 门控前馈网络，无跨帧通信。</td>
            <td>单帧数据集 <code>bs={s_r["bs"]}&times;accum={s_r["accum"]}</code>（等效 <code>{s_r["eff_bs"]}</code>），{s_r["optim_type"]}(<code>lr={s_r["lr"]:.1e}</code>)，{s_r["total_iter"]:,} micro-iters（= {rest_opt_steps:,} 更新步，最佳 <code>{s_r["best_ckpt"]}</code>），<code>{s_r["pixel_loss"]}</code>，<code>{s_r["amp_dtype"]}</code> + EMA。</td>
          </tr>
          <tr class="row-ours">
            <td>{pill_model("04_V31_v2")}</td>
            <td><code>UCANSequence</code></td>
            <td class="num">{fmt_params_m(qh4_test["04_V31_v2"]["n_params"])}</td>
            <td>33 帧序列（全帧联合）</td>
            <td>本仓库轻量序列方案：继承并永久冻结 <code>01_A_init</code> 编码器，在 <code>RG2-RG3</code> 间串接 Stage 1 <code>AP-Calib</code>（150px 物理孔径先验、6 档强度校准、谱调制、重叠门控）与 Stage 2 <code>WDSR-HLR</code>（Haar 小波分解 + Top-K 稀疏 H-Bank 差分检索）。</td>
            <td>序列数据集 <code>bs={s_v["bs"]}&times;accum={s_v["accum"]}</code>（等效 <code>{s_v["eff_bs"]}</code>），{s_v["optim_type"]}(<code>lr={s_v["lr"]:.1e}</code>，解码器 <code>{s_v["backbone_lr"]:.1e}</code>)，{s_v["total_iter"]:,} iter（最佳 <code>{s_v["best_ckpt"]}</code>），Charbonnier + {s_v["mse_loss_weight"]}&times;MSE + 方向性重叠损失（L 区 {s_v["l_region_weight"]}&times; / F16 {s_v["f4_frame_weight"]}&times;）。</td>
          </tr>
          <tr>
            <td>{pill_model("06_BasicVSRPP")}</td>
            <td><code>BasicVSRPPForSAR</code></td>
            <td class="num">{fmt_params_m(qh4_test["06_BasicVSRPP"]["n_params"])}</td>
            <td>33 帧序列（全帧联合）</td>
            <td>CVPR 2022 经典双向循环视频恢复基准 SAR 适配版（<code>mid=64, blocks=7</code>，2&times;内部尺度桥接）：结合 Sintel 预训练 <code>SpyNet</code> 光流（1.44M）与二阶可变形对齐、4 路双向循环特征传播汇聚多帧信息。</td>
            <td>序列数据集 <code>bs={s_b["bs"]}</code>（<code>accum={s_b["accum"]}</code>），{s_b["optim_type"]}(<code>lr={s_b["lr"]:.1e}</code>，前 {s_b["fix_flow_iters"]} iter 固定光流后以 <code>{s_b["flow_lr_mul"]}&times;lr</code> 微调)，{s_b["total_iter"]:,} iter（最佳 <code>{s_b["best_ckpt"]}</code>），<code>{s_b["pixel_loss"]}</code>，<code>{s_b["amp_dtype"]}</code> + EMA。</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>

  <!-- Section 2 -->
  <section class="card">
    <h2>2. Group C (avg Q = 3.0) 测试集量化结果与逐帧曲线：<code>qh4_ql2</code> vs <code>q3</code></h2>
    <p class="footnote">
      下表汇报测试集 <code>city1_histeq</code>（396 条序列）原生评估（Raw）指标；<code>qh4_ql2</code> 已完成全部 5 个模型评测，<code>q3</code> 提供 3 个既有基准（<code>00_LQ / 01_A_init / 04_V31_v2</code>）作为同平均比特率均匀量化参照。<code>qh4_ql2</code> 各列最优恢复结果已<strong>加粗</strong>。
    </p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>数据组</th>
            <th>模型</th>
            <th class="num">参数量</th>
            <th class="num">Mean-33 (PSNR / SSIM)</th>
            <th class="num">H_anc PSNR</th>
            <th class="num">L_core (PSNR / SSIM)</th>
            <th class="num">F16 (PSNR / SSIM)</th>
            <th class="num">gH-gL (&Delta;PSNR / &Delta;SSIM)</th>
            <th class="num">MAD</th>
            <th class="num">iso_F16</th>
            <th class="num">耗时 (ms/seq)</th>
          </tr>
        </thead>
        <tbody>
          {group_c_rows}
        </tbody>
      </table>
    </div>
    <p class="footnote">
      <strong>统计口径与耗时说明：</strong>序列推理单序列耗时由评估日志总秒数换算（<code>elapsed_s &times; 1000 / 396</code>）。其中序列模型（<code>04_V31_v2</code>、<code>06_BasicVSRPP</code>）在评估脚本中每条序列均执行了<strong>两次完整前向推理</strong>（全序列正常推理 + <code>isolate_F16</code> 屏蔽邻帧消融），因此表内 <code>ms/seq</code> 包含 2&times; 推理开销；单帧模型（<code>01_A_init</code>、<code>05_Restormer</code>）仅执行 1 次推理（且 <code>05_Restormer</code> 为逐帧批处理并在含其他进程的 GPU 上测得）。
    </p>

    <h3>2.1 <code>qh4_ql2</code> 序列级配对统计显著性检验（N = {n_seqs} 条测试序列，04_V31_v2 减去对比模型）</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>配对比较（A - B）</th>
            <th>Mean-33 &Delta;PSNR &plusmn; CI95 (胜率)</th>
            <th>L_core &Delta;PSNR &plusmn; CI95 (胜率)</th>
            <th>F16 中心帧 &Delta;PSNR &plusmn; CI95 (胜率)</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>04_V31_v2 &minus; 01_A_init</strong>（序列模块相对单帧 UCAN 净增益）</td>
            <td>{fmt_paired_cell(ps_c["V31_vs_01_A_init_mean_raw"])}</td>
            <td>{fmt_paired_cell(ps_c["V31_vs_01_A_init_lcore_raw"])}</td>
            <td>{fmt_paired_cell(ps_c["V31_vs_01_A_init_f16_raw"])}</td>
          </tr>
          <tr>
            <td><strong>04_V31_v2 &minus; 05_Restormer</strong>（轻量序列 vs 重型单帧）</td>
            <td>{fmt_paired_cell(ps_c["V31_vs_05_Restormer_mean_raw"])}</td>
            <td>{fmt_paired_cell(ps_c["V31_vs_05_Restormer_lcore_raw"])}</td>
            <td>{fmt_paired_cell(ps_c["V31_vs_05_Restormer_f16_raw"])}</td>
          </tr>
          <tr>
            <td><strong>04_V31_v2 &minus; 06_BasicVSRPP</strong>（轻量物理稀疏 vs 双向光流循环）</td>
            <td>{fmt_paired_cell(ps_c["V31_vs_06_BasicVSRPP_mean_raw"])}</td>
            <td>{fmt_paired_cell(ps_c["V31_vs_06_BasicVSRPP_lcore_raw"])}</td>
            <td>{fmt_paired_cell(ps_c["V31_vs_06_BasicVSRPP_f16_raw"])}</td>
          </tr>
        </tbody>
      </table>
    </div>

    <figure>
      <img src="{fig1_b64}" alt="Group C Per-Frame PSNR and SSIM Test Comparison" onclick="openLightbox(this.src)" />
      <figcaption>
        <strong>图 1：Group C（avg Q=3.0）测试集 33 帧逐帧 PSNR 与 SSIM 曲线（<code>qh4_ql2</code> 混合采样实线 vs <code>q3</code> 均匀采样虚线）。</strong>
        浅蓝阴影标注 L 区核心帧 <code>F12..F20</code>，灰点划线标记最深低比特中心帧 <code>F16</code>（点击图片可放大查看）。
      </figcaption>
    </figure>

    <ul class="takeaways">
      <li><strong>循环光流对齐显著拔高 PSNR 上限，但 SSIM 与序列胜率呈分化：</strong><code>06_BasicVSRPP</code> 在 <code>qh4_ql2</code> 上取得最高 Mean-33 PSNR（{bvsr_c["mean_33_psnr"]:.2f} dB）与最低帧间不连续度（MAD {bvsr_c["overlap_mad"]:.3f}），相对 <code>04_V31_v2</code> 平均领先 {bvsr_psnr_lead:+.2f} dB（<code>iso_F16 = {qh4_test["06_BasicVSRPP"]["isolate_f16_psnr_gain"]:+.2f} dB</code> 证明其高度依赖相邻高比特帧传递信息）；但 <code>04_V31_v2</code> 的 Mean SSIM（{v31_c["mean_33_ssim"]:.4f} vs {bvsr_c["mean_33_ssim"]:.4f}）与 L_core SSIM（{v31_c["l_core_ssim"]:.4f} vs {bvsr_c["l_core_ssim"]:.4f}）仍小幅占优，且在 396 条序列中仍有 {(ps_c["V31_vs_06_BasicVSRPP_mean_raw"]["win_rate"]*100):.1f}% 的样本是 <code>04_V31_v2</code> 均值更高（配对差值标准差达 {ps_c["V31_vs_06_BasicVSRPP_mean_raw"]["std_delta"]:.2f} dB）。</li>
      <li><strong>所有模型均未消除“V 型质量凹谷”与均匀采样差异：</strong>图 1 清晰显示五个模型在 <code>qh4_ql2</code> 实线中部均向下凹陷；即便是全序列 PSNR 最高的 <code>06_BasicVSRPP</code>，其 <code>H_anc</code> 与 <code>L_core</code> 仍相差 {bvsr_c["h_anchor_psnr"] - bvsr_c["l_core_psnr"]:.2f} dB，地面反演条带 <code>gH-gL</code> 达 {bvsr_c["gH_minus_gL_psnr"]:+.2f} dB（SSIM {bvsr_c["gH_minus_gL_ssim"]:+.4f}）。<code>04_V31_v2</code> 在混合组上的 <code>L_core</code>（{v31_c["l_core_psnr"]:.2f} dB / {v31_c["l_core_ssim"]:.4f}）仍显著落后于自身在均匀 <code>q3</code> 的表现（{q3_v31["l_core_psnr"]:.2f} dB / {q3_v31["l_core_ssim"]:.4f}）。</li>
      <li><strong>轻量外挂模块的多帧聚焦瓶颈暴露：</strong><code>04_V31_v2</code> 在 <code>qh4_ql2</code> 相对单帧 <code>01_A_init</code> 稳定提升 {ps_c["V31_vs_01_A_init_mean_raw"]["mean_delta"]:+.2f} dB（胜率 {ps_c["V31_vs_01_A_init_mean_raw"]["win_rate"]*100:.1f}%）、领先 26M 单帧 <code>05_Restormer</code> {ps_c["V31_vs_05_Restormer_mean_raw"]["mean_delta"]:+.2f} dB；然而其 <code>iso_F16</code> 为 {qh4_test["04_V31_v2"]["isolate_f16_psnr_gain"]:+.2f} dB，说明通过 <code>masked_source_frames</code> 屏蔽其他帧 H 源时中心帧 PSNR 不降反微升，反映出在 <code>qh4_ql2</code> 上现有序列增量尚未有效提取高比特邻帧的高频互补信息。</li>
    </ul>
  </section>

  <!-- Section 3 -->
  <section class="card">
    <h2>3. Group B (avg Q = 2.5) 测试集对比与逐帧曲线：<code>qh3_ql2</code> vs <code>q2p5</code></h2>
    <p class="footnote">
      下表总结 <code>Group B</code>（平均 2.5-bit：<code>qh3_ql2</code> 混合采样 vs <code>q2p5</code> 均匀采样）测试集结果，当前包含既有 3 个核心对比对象（该组尚未运行 <code>Restormer</code> 与 <code>BasicVSR++</code>）。
    </p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>数据组</th>
            <th>模型</th>
            <th class="num">Mean-33 (PSNR / SSIM)</th>
            <th class="num">H_anc PSNR</th>
            <th class="num">L_core (PSNR / SSIM)</th>
            <th class="num">F16 (PSNR / SSIM)</th>
            <th class="num">gH-gL (&Delta;PSNR / &Delta;SSIM)</th>
            <th class="num">MAD</th>
            <th class="num">iso_F16</th>
          </tr>
        </thead>
        <tbody>
          {group_b_rows}
        </tbody>
      </table>
    </div>

    <h3>3.1 Group B 配对检验（04_V31_v2 &minus; 01_A_init，N = {n_seqs} 序列）</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>子数据集</th>
            <th>Mean-33 &Delta;PSNR &plusmn; CI95 (胜率)</th>
            <th>L_core &Delta;PSNR &plusmn; CI95 (胜率)</th>
            <th>F16 中心帧 &Delta;PSNR &plusmn; CI95 (胜率)</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>qh3_ql2</strong>（混合：H=3-bit, L=2-bit）</td>
            <td>{fmt_paired_cell(ps_qh3["V31_vs_01_A_init_mean_raw"])}</td>
            <td>{fmt_paired_cell(ps_qh3["V31_vs_01_A_init_lcore_raw"])}</td>
            <td>{fmt_paired_cell(ps_qh3["V31_vs_01_A_init_f16_raw"])}</td>
          </tr>
          <tr>
            <td><strong>q2p5</strong>（均匀：全区 2.5-bit）</td>
            <td>{fmt_paired_cell(ps_q2p5["V31_vs_01_A_init_mean_raw"])}</td>
            <td>{fmt_paired_cell(ps_q2p5["V31_vs_01_A_init_lcore_raw"])}</td>
            <td>{fmt_paired_cell(ps_q2p5["V31_vs_01_A_init_f16_raw"])}</td>
          </tr>
        </tbody>
      </table>
    </div>

    <figure>
      <img src="{fig2_b64}" alt="Group B Per-Frame PSNR and SSIM Test Comparison" onclick="openLightbox(this.src)" />
      <figcaption>
        <strong>图 2：Group B（avg Q=2.5）测试集 33 帧逐帧 PSNR 与 SSIM 曲线（<code>qh3_ql2</code> 混合采样实线 vs <code>q2p5</code> 均匀采样虚线）。</strong>
      </figcaption>
    </figure>

    <ul class="takeaways">
      <li><strong>混合采样曲线全程受抑，无法追平均匀采样：</strong>在图 2 中，<code>qh3_ql2</code>（实线）全序列均明显处于对应 <code>q2p5</code>（虚线）下方。对 <code>04_V31_v2</code> 而言，<code>Mean-33</code> 存在 {v31_vs_q2p5_gap:+.2f} dB 落差，<code>L_core</code> 落差达 {v31_vs_q2p5_lcore_gap:+.2f} dB；即便是边缘全 H 锚点 <code>H_anc</code>（{qh3_v31["h_anchor_psnr"]:.2f} dB），也未能摸到 <code>q2p5</code> 均匀基线（{q2p5_v31["h_anchor_psnr"]:.2f} dB）。</li>
      <li><strong>输入起点已存在非对称退化：</strong>查看原始输入 <code>00_LQ</code> 可知，<code>qh3_ql2</code> 原始 PSNR（{qh3_lq["mean_33_psnr"]:.2f} dB / SSIM {qh3_lq["mean_33_ssim"]:.4f}）在未输入模型前即已落后 <code>q2p5</code>（{q2p5_lq["mean_33_psnr"]:.2f} dB / SSIM {q2p5_lq["mean_33_ssim"]:.4f}）达 {qh3_vs_q2p5_lq_gap:+.2f} dB，表明 3/2 混合量化方案与 2.5-bit 均匀量化方案在初始量化噪底上并不等强。</li>
      <li><strong>需如实讨论的跨组异常现象（q2p5 &gt; q3）：</strong>虽然原始输入 <code>00_LQ</code> 满足单调关系 <code>q3 ({q3_lq["mean_33_psnr"]:.2f}) &gt; q2p5 ({q2p5_lq["mean_33_psnr"]:.2f})</code>，但经过网络恢复后，无论是单帧 <code>01_A_init</code>（{q2p5_ainit["mean_33_psnr"]:.2f} vs {q3_test["01_A_init"]["raw"]["mean_33_psnr"]:.2f} dB）还是序列 <code>04_V31_v2</code>（{q2p5_v31["mean_33_psnr"]:.2f} vs {q3_v31["mean_33_psnr"]:.2f} dB，反超 {q2p5_vs_q3_v31_diff:+.2f} dB），均为均匀 <code>q2p5</code> 高于 <code>q3</code>，而混合组保持 <code>qh4_ql2 ({v31_c["mean_33_psnr"]:.2f}) &gt; qh3_ql2 ({qh3_v31["mean_33_psnr"]:.2f})</code>。该差异提示与导师确认 <code>q2p5</code>（0.5 分数比特）的量化实现方式及 <code>01_A_init</code> 各组训练步数差异是否导致了组间可比性偏差。</li>
    </ul>
  </section>

  <!-- Section 4 -->
  <section class="card">
    <h2>4. 导师讨论要点：口径调整与下一步研发路线建议</h2>
    <div class="callout critical">
      <strong>必须调整的实验口径：</strong>基于 Stage 0 五模型及 Group B/C 的独立测试集实证，<strong>“混合采样通过序列恢复就能抹平 L 区塌陷，甚至追平或反超同均值均匀采样”的初始假设已被证伪</strong>。不仅 <code>04_V31_v2</code> 未能实现，即便是拥有 7.21M 参数、双向可变形对齐且具备极强多帧依赖（<code>iso_F16 = +1.31 dB</code>）的 <code>06_BasicVSRPP</code>，在 <code>qh4_ql2</code> 中仍然保留着明显的中部质量谷（<code>H_anc - L_core = {bvsr_c["h_anchor_psnr"] - bvsr_c["l_core_psnr"]:.2f} dB</code>，<code>gH-gL = {bvsr_c["gH_minus_gL_psnr"]:+.2f} dB</code>）。同时，<code>04_V31_v2</code> 在 <code>qh4_ql2</code> 上的 PSNR 已被外部强基准 <code>06_BasicVSRPP</code> 反超 {bvsr_psnr_lead:.2f} dB。
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>备选讨论路线</th>
            <th>核心定位与叙事调整</th>
            <th>建议补齐的实验与工程动作</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>路线 A：稳定投稿口径<br><span class="muted">（高参数效率 + 结构保真叙事）</span></strong></td>
            <td>将问题重新界定为<strong>“面向非均匀滑窗 1-bit/低比特 SAR 序列的轻量化物理感知恢复”</strong>：主张在极低额外参数代价（1.07M vs Restormer 26.11M / BasicVSR++ 7.21M）下，稳定击败单帧基准（<code>04_V31_v2 vs 01_A_init</code> 均稳定正增益，胜率 76%&ndash;82%）并维持最高 SSIM（{v31_c["mean_33_ssim"]:.4f}），承认受物理采样下界与不可逆比特缺失约束，“追平同均值均匀采样”并非当前方法声称目标。</td>
            <td>1. 补跑 <code>05_Restormer</code> 与 <code>06_BasicVSRPP</code> 在 <code>Group B (qh3_ql2)</code>（及必要时 <code>q3 / q2p5</code>）上的对照，完成完整三组跨模型表格。<br>2. 对比分析 <code>06_BasicVSRPP</code> 高 PSNR / 低 SSIM（是否因双向平滑牺牲 SAR 纹理与点目标锐度）的视觉差异。<br>3. 核查 <code>q2p5 &gt; q3</code> 原因，确定最终用于论文主对比的均匀基线。</td>
          </tr>
          <tr>
            <td><strong>路线 B：架构深挖升级<br><span class="muted">（先打赢外部视频基准再投稿）</span></strong></td>
            <td>正视当前 <code>04_V31_v2</code> 在 <code>qh4_ql2</code> 落后 <code>06_BasicVSRPP</code> {bvsr_psnr_lead:.2f} dB、且 <code>iso_F16 = -0.11 dB</code> 的现实瓶颈——仅在冻结编码器的 <code>RG2-RG3</code> 单点挂载轻量模块，信息带宽不足以抗衡全尺度双向循环对齐传播。先提升模型自身跨帧能力至全面超越 <code>BasicVSR++</code>，再决定论文叙事高度。</td>
            <td>1. 诊断为何 <code>04_V31_v2</code> 在 <code>qh4_ql2</code> 出现负向 <code>iso_F16</code>（对比 <code>qh3_ql2</code> 的 <code>+0.19 dB</code>，检查 <code>WDSR-HLR</code> 路由器阈值 <code>h_quality_threshold=0.75</code> 与 <code>DirectionalOverlapLoss</code> 权重）。<br>2. 解除单点插入与编码器永久冻结限制，引入多尺度/渐进式双向循环状态传播或局部精确亚像素对齐与物理先验结合。</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>

  <!-- Section 5 -->
  <section class="card">
    <h2>5. 缩写、指标与技术术语表（Glossary）</h2>
    <div class="glossary-grid">
      <div class="gloss-item"><span class="gloss-term">SAR (Synthetic Aperture Radar)</span>：合成孔径雷达；本文面向其回波/成像经低比特或 1-bit 量化后的序列图像恢复。</div>
      <div class="gloss-item"><span class="gloss-term">1-bit / Low-bit Quantization</span>：极低比特采样量化；丢弃幅度动态范围或仅保留粗糙电平，造成强噪声与细节坍塌。</div>
      <div class="gloss-item"><span class="gloss-term">Q / qh_ql / q*</span>：量化比特率标记。<code>qh4_ql2</code> 表示高比特 H 区 4-bit、低比特 L 区 2-bit 交替滑窗混合序列（空间平均 <code>avg Q=3.0</code>）；<code>q3 / q2p5</code> 分别为全序列均匀 3.0 / 2.5-bit 量化。</div>
      <div class="gloss-item"><span class="gloss-term">Sliding Window Sequence (33 帧, 步进 8 px)</span>：成像窗以 8 像素步进滑过逻辑总长 384 px 的地物（<code>H-L-H</code> 三段各 128 px），生成 <code>F0..F32</code> 共 33 帧 128&times;128 序列。</div>
      <div class="gloss-item"><span class="gloss-term">H_anc (High-Quality Anchor Frames)</span>：序列首尾两帧锚点（<code>F0</code> 与 <code>F32</code>）的指标均值；它们完全位于全 H 区间，初始观测质量最高。</div>
      <div class="gloss-item"><span class="gloss-term">L_core (Low-Quality Core Frames, F12..F20)</span>：序列中段核心 9 帧（<code>F12..F20</code>），主要或完全落入低比特 L 区，是混合采样下质量退化最严重的“谷底区”。</div>
      <div class="gloss-item"><span class="gloss-term">F16 (Center Frame)</span>：第 17 帧（0-indexed 为 <code>F16</code>），正对序列中央且 100% 处于最匮乏的 L 区正中。</div>
      <div class="gloss-item"><span class="gloss-term">Mean-33</span>：整条序列 <code>F0..F32</code> 全部 33 帧图像各自与全精度真值计算指标后的算术平均值。</div>
      <div class="gloss-item"><span class="gloss-term">gH-gL (Ground H-band minus L-band)</span>：将序列重投影为 12 条 32 px 物理地面条带后，地面 H 区（8 条）与 L 区（4 条）条带的平均指标差值；正值越大说明“V 型空间不均”越显著。</div>
      <div class="gloss-item"><span class="gloss-term">MAD (Overlap Mean Absolute Difference)</span>：同一地面条带在所有重叠观测帧对之间的像素平均绝对差（<code>uint8 [0, 255]</code> 灰度尺度）；越小说明多帧重建在重叠地面上的一致性越平稳。</div>
      <div class="gloss-item"><span class="gloss-term">iso_F16 (Isolate-F16 PSNR Gain)</span>：跨帧依赖消融指标，定义为正常全序列推理的 <code>F16 PSNR</code> 减去隔离邻帧信息后的 <code>F16 PSNR</code>（对 <code>UCANSequence</code> 遮蔽非中心帧 H 源，对 <code>BasicVSR++</code> 复制 <code>F16</code> 填充 33 帧输入）；正值越大说明模型越有效利用了邻帧信息。</div>
      <div class="gloss-item"><span class="gloss-term">PSNR / SSIM</span>：峰值信噪比（dB，侧重像素误差 MSE，越高越好）与结构相似性指数（0&ndash;1，侧重局部亮度/对比度/结构保真，越高越好）。</div>
      <div class="gloss-item"><span class="gloss-term">CI95 &amp; Win Rate</span>：基于 <code>N=396</code> 条测试序列配对差值计算的 95% 置信区间半宽，以及模型 A 单序列优于模型 B 的比例（胜率）。</div>
      <div class="gloss-item"><span class="gloss-term">Raw Evaluation Mode</span>：直接评测模型逐帧原始输出与真值的误差，不引入外部滑动加权或额外后处理步骤。</div>
      <div class="gloss-item"><span class="gloss-term">city1_histeq (test split)</span>：经过直方图均衡化的未见城市独立测试区域，与训练子集在空间与场景分布上严格隔离。</div>
      <div class="gloss-item"><span class="gloss-term">UCAN / UCANSequence</span>：<code>UCAN</code> 为基于 Hedgehog 线性注意力、RoPE 旋转位置编码与 LKSA 大核空间注意力的纯单帧恢复网络；<code>UCANSequence</code> 在其 <code>RG2-RG3</code> 残差组之间挂载序列协同模块。</div>
      <div class="gloss-item"><span class="gloss-term">AP-Calib &amp; WDSR-HLR</span>：分别为 <code>04_V31_v2</code> Stage 1 孔径物理校准器（AperturePhysicsCalibrator）与 Stage 2 小波差分稀疏检索器（WaveletDiffSparseRetriever，利用 2D Haar DWT 小波分离低/高频并从高比特 H-Bank 跨帧稀疏检索）。</div>
      <div class="gloss-item"><span class="gloss-term">Restormer (MDTA / GDFN)</span>：CVPR 2022 经典单图恢复网络，核心为多头转置通道自注意力（MDTA）与门控深层特征前馈网络（GDFN）。</div>
      <div class="gloss-item"><span class="gloss-term">BasicVSR++ / SpyNet / Deformable Alignment</span>：CVPR 2022 视频恢复网络，利用 <code>SpyNet</code> 估计相邻帧光流并指导二阶可变形卷积对齐，通过四路双向循环传播聚合全序列信息。</div>
      <div class="gloss-item"><span class="gloss-term">EMA / AMP (bf16) / Charbonnier / DirectionalOverlapLoss</span>：指数移动平均权重平滑（0.999）；BFloat16 混合精度训练；平滑 L1 损失（Charbonnier）；以及约束相邻帧地理重叠区一致性的方向性重叠损失。</div>
    </div>
  </section>
</div>

<div id="lightbox" class="lightbox" onclick="closeLightbox()">
  <img id="lightbox-img" src="" alt="Enlarged figure" />
</div>
<script>
  function openLightbox(src) {{
    document.getElementById('lightbox-img').src = src;
    document.getElementById('lightbox').classList.add('open');
  }}
  function closeLightbox() {{
    document.getElementById('lightbox').classList.remove('open');
  }}
  document.addEventListener('keydown', function(e) {{
    if (e.key === 'Escape') closeLightbox();
  }});
</script>
</body>
</html>
"""


def main() -> None:
    stage0 = load_json(STAGE0_JSON)
    all3 = load_json(ALL3_JSON)
    train_specs = load_actual_train_specs()

    fig1_path = FIG_DIR / "fig1_qh4_ql2_vs_q3_per_frame_test.png"
    fig2_path = FIG_DIR / "fig2_qh3_ql2_vs_q2p5_per_frame_test.png"

    plot_group_comparison(
        mixed_data=stage0["results"]["qh4_ql2"]["test"],
        unif_data=all3["results"]["q3"]["test"],
        mixed_tag="qh4_ql2",
        unif_tag="q3",
        mixed_models=MODELS_C,
        unif_models=REF_MODELS_C,
        title_text="Group C (avg Q=3.0) Independent Test Set (city1_histeq): qh4_ql2 vs q3",
        out_path=fig1_path,
    )
    plot_group_comparison(
        mixed_data=all3["results"]["qh3_ql2"]["test"],
        unif_data=all3["results"]["q2p5"]["test"],
        mixed_tag="qh3_ql2",
        unif_tag="q2p5",
        mixed_models=MODELS_B,
        unif_models=MODELS_B,
        title_text="Group B (avg Q=2.5) Independent Test Set (city1_histeq): qh3_ql2 vs q2p5",
        out_path=fig2_path,
    )

    fig1_b64 = encode_png_b64(fig1_path)
    fig2_b64 = encode_png_b64(fig2_path)
    html_text = build_html(
        stage0=stage0,
        all3=all3,
        train_specs=train_specs,
        fig1_b64=fig1_b64,
        fig2_b64=fig2_b64,
    )

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html_text, encoding="utf-8")
    print(f"Generated figures: {fig1_path} , {fig2_path}")
    print(f"Generated report : {OUT_HTML} ({OUT_HTML.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
