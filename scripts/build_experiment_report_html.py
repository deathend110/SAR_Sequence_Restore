"""构建单比特 SAR 序列恢复完整实验结果单文件自包含 HTML 报告。

所有图片自动从 docs/report_figures/v3_1/{arch,charts,visual}/ 读取并经优化压缩后以 Base64 内嵌，
不依赖任何外部 CDN 或本地路径，生成单文件 docs/UCAN_exp3/SAR_Experiment_Results_Report_v3_1.html，
双击即可离线完整打开汇报。
"""

from __future__ import annotations

import base64
import io
from datetime import datetime
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / 'docs' / 'report_figures' / 'v3_1'
OUT_HTML = ROOT / 'docs' / 'UCAN_exp3' / 'SAR_Experiment_Results_Report_v3_1.html'


def encode_image_b64(rel_path: str, max_width: int = 2200, quality: int = 88) -> str:
    """将高清图表优化缩放后转为 Base64 data URI（统计图用 PNG 保持锐利文字，视觉拼图用高质 WebP/JPEG 控体积）。"""
    path = FIG_DIR / rel_path
    if not path.exists():
        raise FileNotFoundError(f'缺少图表文件: {path}')

    im = Image.open(path)
    if im.width > max_width:
        new_h = int(round(im.height * (max_width / im.width)))
        im = im.resize((max_width, new_h), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    if Path(rel_path).name.startswith('fig07_'):
        # 真实灰度/热图拼图采用 WebP 高质量压缩，清晰度几乎无损且体积缩小 ~75%
        im.convert('RGB').save(buf, format='WEBP', quality=quality, method=5)
        mime = 'image/webp'
    else:
        # 统计折线/柱状图保留 PNG 无损压缩，保证小字与公式绝对锐利
        im.save(buf, format='PNG', optimize=True)
        mime = 'image/png'

    b64 = base64.b64encode(buf.getvalue()).decode('ascii')
    print(f'[Embed] {rel_path:42s} -> {len(buf.getvalue()) / 1024:6.1f} KB ({mime})')
    return f'data:{mime};base64,{b64}'


def build_html() -> str:
    figs = {
        'fig01': encode_image_b64('charts/fig01_cross_gen_overview.png', max_width=2200),
        'fig02': encode_image_b64('charts/fig02_framewise_evolution.png', max_width=2300),
        'fig03': encode_image_b64('charts/fig03_v31_ablation_overview.png', max_width=2200),
        'fig04': encode_image_b64('charts/fig04_causal_intervention.png', max_width=2200),
        'fig05': encode_image_b64('charts/fig05_generalization_and_causal.png', max_width=2300),
        'fig06': encode_image_b64('charts/fig06_v5_apstat_progress.png', max_width=2300),
        'fig07_c1': encode_image_b64('visual/fig07_visual_city1_01.png', max_width=2400, quality=90),
        'fig07_c2': encode_image_b64('visual/fig07_visual_city1_02.png', max_width=2400, quality=90),
        'fig07_s1': encode_image_b64('visual/fig07_visual_sarfig_01.png', max_width=2400, quality=90),
        'fig07_s2': encode_image_b64('visual/fig07_visual_sarfig_02.png', max_width=2400, quality=90),
        'arch00': encode_image_b64('arch/arch_00_ucan_original_paper.png', max_width=2400),
        'arch01': encode_image_b64('arch/arch_01_v1_v2_token_c.png', max_width=2400),
        'arch02': encode_image_b64('arch/arch_02_v2_hlr_v2.png', max_width=2400),
        'arch03': encode_image_b64('arch/arch_03_v31_apwr_family.png', max_width=2400),
    }
    gen_date = datetime.now().strftime('%Y-%m-%d')

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>单比特 SAR 序列恢复实验结果汇报报告</title>
<style>
  :root {{
    --navy: #1B365D;
    --navy-dark: #10243E;
    --blue: #2E6B9E;
    --red: #C0392B;
    --teal: #148F77;
    --amber: #B7791F;
    --purple: #6C3483;
    --text: #1F2937;
    --muted: #566573;
    --border: #DCE3EB;
    --bg: #F6F8FA;
    --card: #FFFFFF;
    --sidebar-w: 252px;
  }}
  * {{ box-sizing: border-box; }}
  html {{ scroll-behavior: smooth; }}
  body {{
    margin: 0;
    font-family: "Microsoft YaHei", "PingFang SC", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    color: var(--text);
    background: var(--bg);
    line-height: 1.68;
    font-size: 14.5px;
  }}

  /* 左侧固定目录导航 */
  .sidebar {{
    position: fixed;
    top: 0; left: 0; bottom: 0;
    width: var(--sidebar-w);
    background: var(--navy-dark);
    color: #E5E9F0;
    padding: 22px 16px;
    overflow-y: auto;
    z-index: 50;
    border-right: 1px solid rgba(255,255,255,0.08);
  }}
  .sidebar-brand {{
    font-size: 15px;
    font-weight: 700;
    color: #FFFFFF;
    letter-spacing: 0.3px;
    padding-bottom: 12px;
    margin-bottom: 14px;
    border-bottom: 1px solid rgba(255,255,255,0.14);
  }}
  .sidebar-brand span {{
    display: block;
    font-size: 11.5px;
    font-weight: 400;
    color: #9FB3C8;
    margin-top: 4px;
  }}
  .nav-list {{ list-style: none; padding: 0; margin: 0; }}
  .nav-list li {{ margin-bottom: 4px; }}
  .nav-list a {{
    display: block;
    padding: 8px 10px;
    border-radius: 6px;
    color: #CBD5E1;
    text-decoration: none;
    font-size: 13px;
    transition: all 0.16s ease;
    border-left: 3px solid transparent;
  }}
  .nav-list a:hover {{
    background: rgba(255,255,255,0.08);
    color: #FFFFFF;
  }}
  .nav-list a.active {{
    background: rgba(93,173,226,0.18);
    color: #FFFFFF;
    border-left-color: #5DADE2;
    font-weight: 600;
  }}
  .sidebar-meta {{
    margin-top: 22px;
    padding-top: 14px;
    border-top: 1px solid rgba(255,255,255,0.12);
    font-size: 11.5px;
    color: #94A3B8;
    line-height: 1.6;
  }}

  /* 主内容区 */
  .main {{
    margin-left: var(--sidebar-w);
    padding: 28px 36px 64px;
    max-width: 1380px;
  }}

  /* 顶部汇报横幅 */
  .hero {{
    background: linear-gradient(135deg, var(--navy) 0%, #244D7D 65%, #2E6B9E 100%);
    color: #FFFFFF;
    border-radius: 12px;
    padding: 28px 32px;
    margin-bottom: 22px;
    box-shadow: 0 6px 20px rgba(27, 54, 93, 0.14);
  }}
  .hero h1 {{
    margin: 0 0 8px;
    font-size: 24px;
    font-weight: 700;
    letter-spacing: 0.4px;
  }}
  .hero p {{
    margin: 0;
    color: #DCE8F5;
    font-size: 14px;
    max-width: 980px;
  }}
  .hero-tags {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 14px;
  }}
  .hero-tag {{
    background: rgba(255,255,255,0.14);
    border: 1px solid rgba(255,255,255,0.22);
    border-radius: 999px;
    padding: 3px 11px;
    font-size: 12px;
    color: #F1F5F9;
  }}

  /* KPI 核心卡片 */
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
    margin-bottom: 26px;
  }}
  .kpi-card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-top: 4px solid var(--navy);
    border-radius: 10px;
    padding: 16px 18px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
  }}
  .kpi-card.red {{ border-top-color: var(--red); }}
  .kpi-card.teal {{ border-top-color: var(--teal); }}
  .kpi-card.purple {{ border-top-color: var(--purple); }}
  .kpi-label {{ font-size: 12px; color: var(--muted); font-weight: 600; }}
  .kpi-value {{ font-size: 23px; font-weight: 700; color: var(--navy-dark); margin: 5px 0 4px; }}
  .kpi-card.red .kpi-value {{ color: var(--red); }}
  .kpi-card.teal .kpi-value {{ color: var(--teal); }}
  .kpi-card.purple .kpi-value {{ color: var(--purple); }}
  .kpi-sub {{ font-size: 12px; color: var(--muted); line-height: 1.45; }}

  /* 章节卡片 */
  section.card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 24px 28px;
    margin-bottom: 24px;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.035);
  }}
  section.card h2 {{
    margin: 0 0 14px;
    font-size: 19px;
    color: var(--navy);
    padding-bottom: 10px;
    border-bottom: 2px solid #E8EEF5;
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  .sec-num {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 28px; height: 28px;
    border-radius: 7px;
    background: var(--navy);
    color: #FFFFFF;
    font-size: 13.5px;
    font-weight: 700;
    flex-shrink: 0;
  }}
  section.card h3 {{
    margin: 20px 0 10px;
    font-size: 15.5px;
    color: #1E3A5F;
  }}

  /* 结论高亮框 */
  .callout {{
    border-left: 4px solid var(--blue);
    background: #F0F6FC;
    padding: 13px 16px;
    border-radius: 0 8px 8px 0;
    margin: 14px 0 16px;
    font-size: 13.8px;
  }}
  .callout.warn {{
    border-left-color: var(--amber);
    background: #FEF9E7;
  }}
  .callout.red {{
    border-left-color: var(--red);
    background: #FDEDEC;
  }}
  .callout.teal {{
    border-left-color: var(--teal);
    background: #E8F8F5;
  }}
  .callout strong {{ color: var(--navy-dark); }}

  /* 图表容器 */
  .fig-box {{
    margin: 16px 0 20px;
    padding: 12px;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    background: #FFFFFF;
    text-align: center;
  }}
  .fig-box img {{
    max-width: 100%;
    height: auto;
    border-radius: 6px;
    cursor: zoom-in;
    transition: transform 0.15s ease;
  }}
  .fig-box img:hover {{
    box-shadow: 0 4px 16px rgba(27,54,93,0.12);
  }}
  .fig-cap {{
    margin-top: 9px;
    font-size: 12.6px;
    color: var(--muted);
    text-align: left;
    padding: 0 6px;
    line-height: 1.55;
  }}
  .fig-cap b {{ color: var(--text); }}

  /* 表格 */
  .table-wrap {{
    overflow-x: auto;
    margin: 12px 0 16px;
    border-radius: 8px;
    border: 1px solid var(--border);
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    background: #FFFFFF;
  }}
  thead th {{
    background: #EDF2F7;
    color: var(--navy-dark);
    font-weight: 700;
    text-align: left;
    padding: 9px 11px;
    border-bottom: 2px solid #CBD5E1;
    white-space: nowrap;
  }}
  tbody td {{
    padding: 8px 11px;
    border-bottom: 1px solid #EAEFF5;
    vertical-align: top;
  }}
  tbody tr:hover {{ background: #F8FAFC; }}
  tbody tr.highlight {{
    background: #FFF5F5;
    font-weight: 600;
  }}
  tbody tr.highlight td {{ border-top: 1px solid #F5B7B1; border-bottom: 1px solid #F5B7B1; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  .good {{ color: var(--red); font-weight: 700; }}
  .teal-txt {{ color: var(--teal); font-weight: 700; }}
  .bad {{ color: #7F8C8D; }}
  code {{
    background: #F1F5F9;
    padding: 1.5px 5px;
    border-radius: 4px;
    font-family: Consolas, "Courier New", monospace;
    font-size: 12.2px;
    color: #1E3A5F;
  }}

  /* 徽章 */
  .badge {{
    display: inline-block;
    padding: 2px 7px;
    border-radius: 4px;
    font-size: 11.2px;
    font-weight: 700;
    vertical-align: middle;
  }}
  .badge-sota {{ background: #FADBD8; color: #922B21; }}
  .badge-keep {{ background: #D1F2EB; color: #0E6251; }}
  .badge-drop {{ background: #EBEDEF; color: #566573; }}
  .badge-new {{ background: #D6EAF8; color: #1B4F72; }}

  /* 指标卡片网格 */
  .metric-grid {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 12px;
    margin: 12px 0 16px;
  }}
  .metric-item {{
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 15px;
    background: #FAFBFD;
  }}
  .metric-item.featured {{
    border-color: #AED6F1;
    background: #F2F8FD;
  }}
  .metric-item h4 {{
    margin: 0 0 5px;
    font-size: 13.8px;
    color: var(--navy);
  }}
  .metric-item p {{
    margin: 0;
    font-size: 12.8px;
    color: #374151;
    line-height: 1.55;
  }}

  /* 场景 Tab 切换 */
  .tabs {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin: 12px 0 14px;
  }}
  .tab-btn {{
    padding: 8px 14px;
    border: 1px solid #CBD5E1;
    background: #F8FAFC;
    color: #334155;
    border-radius: 7px;
    cursor: pointer;
    font-size: 13px;
    font-weight: 600;
    transition: all 0.15s ease;
  }}
  .tab-btn:hover {{ background: #EBF5FB; border-color: var(--blue); }}
  .tab-btn.active {{
    background: var(--navy);
    color: #FFFFFF;
    border-color: var(--navy);
  }}
  .tab-panel {{ display: none; }}
  .tab-panel.active {{ display: block; }}

  /* 折叠明细 */
  details {{
    margin: 14px 0;
    border: 1px solid var(--border);
    border-radius: 8px;
    background: #FAFBFD;
    padding: 10px 14px;
  }}
  summary {{
    cursor: pointer;
    font-weight: 700;
    color: var(--navy);
    font-size: 13.8px;
    user-select: none;
  }}
  details[open] summary {{ margin-bottom: 10px; }}

  /* 双栏对比框 */
  .two-col {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 16px;
    margin: 14px 0;
  }}
  .panel-box {{
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 15px 18px;
    background: #FFFFFF;
  }}
  .panel-box h4 {{
    margin: 0 0 8px;
    font-size: 14.5px;
    color: var(--navy);
  }}
  .panel-box ul {{ margin: 0; padding-left: 18px; }}
  .panel-box li {{ margin-bottom: 6px; font-size: 13.4px; }}

  /* 灯箱放大 */
  .lightbox {{
    display: none;
    position: fixed;
    inset: 0;
    background: rgba(15, 23, 42, 0.88);
    z-index: 999;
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
    padding: 8px;
    box-shadow: 0 12px 40px rgba(0,0,0,0.45);
  }}
  .lightbox-tip {{
    position: fixed;
    top: 14px; right: 22px;
    color: #E2E8F0;
    font-size: 13px;
    background: rgba(0,0,0,0.5);
    padding: 5px 12px;
    border-radius: 999px;
  }}

  @media (max-width: 1120px) {{
    .kpi-grid {{ grid-template-columns: repeat(2, 1fr); }}
    .metric-grid, .two-col {{ grid-template-columns: 1fr; }}
  }}
  @media (max-width: 860px) {{
    .sidebar {{ position: static; width: 100%; height: auto; }}
    .main {{ margin-left: 0; padding: 18px; }}
  }}
  @media print {{
    .sidebar, .lightbox, .tabs {{ display: none !important; }}
    .main {{ margin-left: 0; padding: 0; max-width: 100%; }}
    .tab-panel {{ display: block !important; page-break-inside: avoid; }}
    section.card {{ box-shadow: none; break-inside: avoid; }}
  }}
</style>
</head>
<body>

<aside class="sidebar">
  <div class="sidebar-brand">
    单比特 SAR 序列恢复
    <span>全阶段实验结果汇报 · {gen_date}</span>
  </div>
  <ul class="nav-list">
    <li><a href="#sec-overview" class="active">0. 核心结果总览</a></li>
    <li><a href="#sec-metrics">1. 任务设定与指标（含 AffPSNR）</a></li>
    <li><a href="#sec-evolution">2. 全历程跨代演进对比</a></li>
    <li><a href="#sec-arch">3. 网络架构图谱（原版→v2/v3.1）</a></li>
    <li><a href="#sec-v31">4. v3.1 成果与消融模块解析</a></li>
    <li><a href="#sec-causal">5. 六维零训练因果干预</a></li>
    <li><a href="#sec-gen">6. ΔQ=2.0 泛化与流式因果</a></li>
    <li><a href="#sec-visual">7. 真实 SAR 视觉与残差对比</a></li>
    <li><a href="#sec-v5">8. v5.1 U-Net Transformer 进展</a></li>
    <li><a href="#sec-conclusion">9. 架构局限、物理边界与后续</a></li>
  </ul>
  <div class="sidebar-meta">
    <div><b>主研发集：</b>qh2p5_ql1p5</div>
    <div><b>零泄漏划分：</b>scene_split_v1</div>
    <div><b>主测试集：</b>city1_histeq (484 seq)</div>
    <div><b>验证集：</b>sar_figure (270 seq)</div>
    <div><b>操作提示：</b>任意图表支持点击放大</div>
  </div>
</aside>

<main class="main">

  <div class="hero" id="sec-overview">
    <h1>单比特条带 SAR 序列恢复：全阶段实验结果汇报</h1>
    <p>系统汇总从早期单帧基线（SwinIR / HINT / UCAN）、v1 跨帧 Token、v2 高频检索（HLR）、v3.1 完整闭环（UCAN-APWR）至 v5.1 U-Net Transformer（APStat-Former）的全部实证结果，重点呈现精度跃升、各消融模块物理含义、视觉对比、现有架构瓶颈及后续路线。</p>
    <div class="hero-tags">
      <span class="hero-tag">单文件离线自包含</span>
      <span class="hero-tag">9 帧滑窗 H→L→H 联合恢复</span>
      <span class="hero-tag">Test 484 序列 / 4,356 帧实测</span>
      <span class="hero-tag">全数据溯源至 JSON / CSV</span>
    </div>
  </div>

  <!-- 顶部核心结果 KPI 卡片 -->
  <div class="kpi-grid">
    <div class="kpi-card red">
      <div class="kpi-label">当前 SOTA · UCAN-APWR v3.1 (3-Seed)</div>
      <div class="kpi-value">23.9363 dB</div>
      <div class="kpi-sub">Test 9 帧 PSNR（<b>+0.1517 dB</b> vs 单帧 A_init；+Fusion 达 23.9424 dB）；SSIM 0.7699</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">中心低质量帧 F4 与参数效率</div>
      <div class="kpi-value">23.6014 dB</div>
      <div class="kpi-sub">F4 相对 A_init <b>+0.1195 dB</b>，仅 <b>0.379M</b> 可训参数（不足 v2 HLR 2.43M 的 1/6），peak_err 降 2.16</div>
    </div>
    <div class="kpi-card teal">
      <div class="kpi-label">ΔQ=2.0 大对比度放大 &amp; 在线因果</div>
      <div class="kpi-value">+30.0% 放大</div>
      <div class="kpi-sub">qh4_ql2 零样本/域内跨帧净增放大至 +0.1127 / +0.1161 dB；流式 Causal_L1 保留 71.2% F4 收益</div>
    </div>
    <div class="kpi-card purple">
      <div class="kpi-label">v5.1 U-Net Transformer 效率突破</div>
      <div class="kpi-value">4.3×–5.2× 提速</div>
      <div class="kpi-sub">参数扩容至 3.39M，9×512² 全幅推理反降至 <b>0.71–0.85 s</b>、显存减半；30k 结构上限已超 A_init</div>
    </div>
  </div>

  <!-- 第 1 节 -->
  <section class="card" id="sec-metrics">
    <h2><span class="sec-num">1</span>任务设定、数据划分与核心评价指标（含 AffPSNR 解释）</h2>
    <p>输入为无人机条带式 1-bit SAR 以 <code>512 px</code> 成像窗口、<code>128 px</code> 步进滑动生成的 9 帧序列（总地面跨度 <code>1536 px</code>，精确 H/L 边界位于逻辑列 <code>513</code> 与 <code>1025</code>）：两端 <code>F0</code>、<code>F8</code> 位于高采样率 <b>H 区</b>（信息最丰富），中间过渡帧 <code>F1–F3</code>、<code>F5–F7</code> 混合 H/L，中心帧 <code>F4</code> 完全落于低采样率 <b>L 区</b>（信息最匮乏）。所有主线实验统一采用严格零泄漏场景划分 <code>scene_split_v1</code>（7 场景互不相交：Train 5 场景 3,344 序列 / Val <code>sar_figure</code> 270 序列 / Test <code>city1_histeq</code> 484 序列），并额外在更大采样对比度数据集 <code>qh4_ql2</code>（ΔQ=2.0，484 序列）验证泛化。</p>

    <div class="metric-grid">
      <div class="metric-item featured">
        <h4>核心指标：AffPSNR（仿射对齐结构 PSNR）</h4>
        <p><b>数学定义：</b>对预测图像 <code>Ŷ</code> 拟合唯一一对全局标量仿射参数 <code>(a*, b*) = argmin ||aŶ + b − Y||₂²</code>，计算对齐后图像 <code>clip(a*Ŷ + b*, 0, 255)</code> 与真值 <code>Y</code> 之间的 PSNR。<br>
        <b>物理含义：</b>剥离未见场景下的<b>全局亮度平移（b）</b>与<b>全局对比度缩放（a）</b>，纯净度量模型对 SAR <b>空间结构、边缘与散射布局</b>的真实重建上限。若某未见场景原始 PSNR 偏低但 <code>AffPSNR</code> 大幅高于 1-bit LQ，即说明空间结构已有效恢复，误差主要源于跨场景绝对辐射标度漂移。</p>
      </div>
      <div class="metric-item">
        <h4>9 帧均值 / F4 / F4 中心条带 (k=1,2)</h4>
        <p><b>9 帧均值</b>反映全序列整体恢复精度；<b>F4</b> 衡量全 L 区最难帧表现；<b>F4 中心 (k=1,2)</b> 对应地面最深处的 <code>256 px</code> 中心条带，距离两端 H 区最远，最能检验远距离跨帧信息补偿是否真实生效。</p>
      </div>
      <div class="metric-item">
        <h4>V 谷深度 (F̄₀,₈ − F₄) 与 散射峰 peak_err ↓</h4>
        <p><b>V 谷深度</b>定义为两端高质量帧均值 <code>0.5×(F0+F8)</code> 与中心 <code>F4</code> 之差，衡量序列质量非均匀程度；<b>peak_err ↓</b> 在固定强散射目标 ROI 上计算峰值幅度误差（越低代表强散射点未被平滑压扁）。</p>
      </div>
      <div class="metric-item">
        <h4>滑窗重叠区一致性 MAD ↓（0–255 灰度级）</h4>
        <p>相邻帧存在 <code>384 px</code> 重叠地面，1-bit LQ 自身重叠 MAD 仅 <code>9×10⁻⁵</code>。单帧模型逐帧独立恢复会导致同一地物在不同帧中灰度跳变（<code>A_init MAD = 1.6156</code>）；跨帧模型无融合 MAD 越低，说明多帧协同一致性越强。</p>
      </div>
    </div>
  </section>

  <!-- 第 2 节 -->
  <section class="card" id="sec-evolution">
    <h2><span class="sec-num">2</span>全历程跨代演进总览（单帧基线 → v1 → v2 → v3.1 → v5.1）</h2>
    <div class="callout">
      <b>核心结论：</b>在严格零泄漏测试集 <code>city1_histeq</code>（484 序列）上，序列恢复历经四代演进，最终 <b>UCAN-APWR v3.1 (<code>V31_E2_WDSR</code>)</b> 仅用 <b>0.379M</b> 可训参数实现全系列 SOTA：9 帧 PSNR 达 <b>23.9363 dB</b>（相对单帧 <code>A_init</code> <b>+0.1517 dB</b>）、F4 达 <b>23.6014 dB</b>（<b>+0.1195 dB</b>）、散射峰误差降至 <b>23.18–23.75</b>、重叠 MAD 压降 <b>55.8%</b>；而最新 <b>v5.1 U-Net Transformer</b> 以 <code>3.33M</code> 容量将推理提速 <b>4.3×–5.2×</b>，并在仅 30k 短跑时于去偏结构上限 <code>AffPSNR</code> 上超越 <code>A_init (60k)</code>。
    </div>

    <div class="fig-box">
      <img src="{figs['fig01']}" alt="跨代演进总览图" onclick="openLightbox(this)">
      <div class="fig-cap"><b>图 1：跨代精度演进与参数效率帕累托前沿（Test city1_histeq, 484 序列）。</b>左图对比各代代表模型的 9 帧平均与 F4 PSNR；右图展示序列训练可训参数量与 F4 精度的权衡，v3.1 全冻结高效区以不到 v2 HLR 1/6 的可训参数形成绝对帕累托优势。</div>
    </div>

    <div class="fig-box">
      <img src="{figs['fig02']}" alt="跨代逐帧演化图" onclick="openLightbox(this)">
      <div class="fig-cap"><b>图 2：F0–F8 逐帧绝对曲线与相对单帧 <code>A_init</code> 的净增益拆解。</b>(a) 1-bit LQ 输入固有 V 谷深为 <code>0.4894 dB</code>，各代模型恢复曲线均保持输入质量主导的 V 形轮廓；(b) 剥离 V 谷后可见，<code>v3.1 E2_WDSR</code> 在全部 9 帧上均实现大幅正净增（<code>+0.12 ~ +0.20 dB</code>），在线流式 <code>Causal_L1</code> 亦全线稳居非因果 <code>HLR_v2</code> 之上；(c) 逐帧 SSIM 同步保持高位。</div>
    </div>

    <h3>主测试集（<code>city1_histeq</code>，484 序列 / 4,356 帧）跨代代表模型总榜</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>阶段 / 模型</th>
            <th class="num">总参 / 可训参</th>
            <th class="num">9 帧 PSNR / SSIM</th>
            <th class="num">F4 PSNR / SSIM</th>
            <th class="num">F4 中心 (k=1,2)</th>
            <th class="num">V 谷深</th>
            <th class="num">peak_err ↓</th>
            <th class="num">重叠 MAD ↓</th>
            <th class="num">推理时延 (s/seq)</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><code>1-bit LQ</code> 原始输入</td>
            <td class="num">—</td>
            <td class="num">21.6359 / 0.7187</td>
            <td class="num">21.3869 / 0.6969</td>
            <td class="num">21.3107</td>
            <td class="num">0.4894</td>
            <td class="num">—</td>
            <td class="num">0.0001</td>
            <td class="num">—</td>
          </tr>
          <tr>
            <td><b>单帧底座</b> <code>A_init (UCAN 60k)</code></td>
            <td class="num">0.684M / 0</td>
            <td class="num">23.7846 / 0.7681</td>
            <td class="num">23.4819 / 0.7473</td>
            <td class="num">23.4005</td>
            <td class="num">0.5933</td>
            <td class="num">25.34</td>
            <td class="num">1.6156</td>
            <td class="num">3.54</td>
          </tr>
          <tr>
            <td>零训练平均 <code>A_init + Fusion</code></td>
            <td class="num">0.684M / 0</td>
            <td class="num">23.8120 / 0.7686</td>
            <td class="num">23.4875 / 0.7480</td>
            <td class="num">23.3923</td>
            <td class="num">0.5877</td>
            <td class="num">25.69</td>
            <td class="num">0.0000</td>
            <td class="num">3.55</td>
          </tr>
          <tr>
            <td><b>v1</b> <code>C_s42</code> (跨帧 Token 全参续训)</td>
            <td class="num">0.883M / 0.883M</td>
            <td class="num">23.8129 / 0.7655</td>
            <td class="num">23.4709 / 0.7452</td>
            <td class="num">23.3694</td>
            <td class="num">0.6794</td>
            <td class="num">30.84</td>
            <td class="num">0.9981</td>
            <td class="num">3.58</td>
          </tr>
          <tr>
            <td><b>v2</b> <code>C_v2a</code> (冻结热身+EMA 止血)</td>
            <td class="num">0.883M / 0.883M</td>
            <td class="num">23.8263 / 0.7690</td>
            <td class="num">23.4829 / 0.7486</td>
            <td class="num">23.3969</td>
            <td class="num">0.6802</td>
            <td class="num">25.92</td>
            <td class="num">1.0321</td>
            <td class="num">3.58</td>
          </tr>
          <tr>
            <td><b>v2</b> <code>UCAN_HLR_v2</code> (高频检索)</td>
            <td class="num">2.428M / 2.428M</td>
            <td class="num">23.8104 / 0.7702</td>
            <td class="num">23.5058 / 0.7485</td>
            <td class="num">23.4170</td>
            <td class="num">0.5939</td>
            <td class="num">26.14</td>
            <td class="num">0.5297</td>
            <td class="num">3.65</td>
          </tr>
          <tr>
            <td><b>v2</b> <code>HLR_v2_extra_losses</code> (+物理多损)</td>
            <td class="num">2.428M / 2.428M</td>
            <td class="num">23.8060 / <span class="teal-txt">0.7713</span></td>
            <td class="num">23.5054 / <span class="teal-txt">0.7497</span></td>
            <td class="num">23.4161</td>
            <td class="num"><span class="teal-txt">0.5828</span></td>
            <td class="num">24.86</td>
            <td class="num">0.6395</td>
            <td class="num">3.68</td>
          </tr>
          <tr>
            <td><b>v3.1</b> <code>V31_E1_APCalib</code> (仅 Stage1)</td>
            <td class="num">0.863M / 0.179M</td>
            <td class="num">23.9041 / 0.7699</td>
            <td class="num">23.5586 / 0.7484</td>
            <td class="num">23.4705</td>
            <td class="num">0.6773</td>
            <td class="num">23.22</td>
            <td class="num">0.7466</td>
            <td class="num">~3.6</td>
          </tr>
          <tr class="highlight">
            <td><b>v3.1</b> <code>V31_E2_WDSR</code> <span class="badge badge-sota">3-Seed SOTA</span></td>
            <td class="num">1.062M / <span class="good">0.379M</span></td>
            <td class="num"><span class="good">23.9363</span> / 0.7699</td>
            <td class="num"><span class="good">23.6014</span> / 0.7489</td>
            <td class="num"><span class="good">23.5081</span></td>
            <td class="num">0.6446</td>
            <td class="num"><span class="good">23.75</span> (s42: 23.18)</td>
            <td class="num">0.7110</td>
            <td class="num">3.67</td>
          </tr>
          <tr>
            <td><b>v3.1</b> <code>V31_Causal_L1</code> (在线流式 L=1)</td>
            <td class="num">1.062M / 0.379M</td>
            <td class="num">23.8844 / 0.7697</td>
            <td class="num">23.5640 / 0.7477</td>
            <td class="num">23.4760</td>
            <td class="num">0.6149</td>
            <td class="num">25.10</td>
            <td class="num">1.1141</td>
            <td class="num">4.27</td>
          </tr>
          <tr>
            <td><b>v5.1</b> <code>Arm-A</code> (U-Net Transformer 30k 单帧) <span class="badge badge-new">进行中</span></td>
            <td class="num">3.326M / 3.326M</td>
            <td class="num">23.7840 / 0.7657</td>
            <td class="num">23.4177 / 0.7431</td>
            <td class="num">23.3536</td>
            <td class="num">0.7204</td>
            <td class="num">25.23</td>
            <td class="num">—</td>
            <td class="num"><span class="teal-txt">0.71–0.85</span> (S1/S2)</td>
          </tr>
        </tbody>
      </table>
    </div>

    <details>
      <summary>展开查阅：早期单帧基线对比（SwinIR / HINT / UCAN）及 v1 / v2 关键诊断教训</summary>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>早期单帧基线（旧随机划分历史验证）</th>
              <th class="num">参数量</th>
              <th class="num">最佳 Val PSNR (dB)</th>
              <th class="num">最佳 SSIM</th>
              <th>关键定位结论</th>
            </tr>
          </thead>
          <tbody>
            <tr><td><code>SwinIR</code></td><td class="num">11.498 M</td><td class="num">24.1864</td><td class="num">0.7849</td><td>体量大、窗口注意力在 SAR 1-bit 上精度偏弱</td></tr>
            <tr><td><code>HINT</code></td><td class="num">24.871 M</td><td class="num">24.8042</td><td class="num">0.7939</td><td>单帧精度最高，但参数量达 24.9M 难以扩展 9 帧联合训练</td></tr>
            <tr><td><code>UCAN</code></td><td class="num">0.684 M</td><td class="num">24.6824</td><td class="num">0.7913</td><td>仅占 HINT 2.75% 参数量、精度差 0.12 dB；Q=2 失稳通过 LKSA 有界门控 <code>gamma=4.0</code> 彻底修复</td></tr>
          </tbody>
        </table>
      </div>
      <ul style="margin:6px 0 4px; padding-left:20px; font-size:13.2px;">
        <li><b>v1（A/B/C/D0/D1）核心发现：</b>同参数下跨帧 Token <code>C</code> 相对帧内 <code>B</code> 净增 <code>+0.1100 dB</code>，且 F4 注意力自发学出对称 U 形权重（<code>F0/F8</code> 约占自身 <code>2.4×</code>）；但全参 <code>64×512</code> 微调导致单帧底座退化（<code>A_init→A_s42</code> 降 <code>-0.0955 dB</code>、<code>peak_err</code> 恶化至 <code>30.84</code>）。</li>
        <li><b>v2 <code>canvas1536</code> 整画布诊断：</b>零训练拼成 <code>512×1536</code> 推理提速 <code>2.66×</code> 且改善 H 边界，但对 <code>F4</code> 中心无增益（<code>-0.0008 dB</code>），证明仅靠扩大感受野不能解决 L 区信息缺失。</li>
        <li><b>v2 止血与 HLR 演进：</b><code>C_v2a</code> 冻结热身+EMA 止住退化；<code>C_v2b</code> 重权重 SSIM+Grad 引发 SSIM 涨/PSNR 跌剪刀差；<code>HLR_v2</code> 修复 Stage 2 塌缩后首次突破 <code>F4 23.5058 dB</code>，但解冻全主干仍使 <code>isolate_f4</code> 退化至 <code>23.4173 dB</code>（低于 <code>A_init</code> <code>-0.0646 dB</code>），直接催生了 v3.1 的全主干永久冻结架构。</li>
      </ul>
    </details>
  </section>

  <!-- 第 3 节：网络架构图谱（原版 UCAN + v1/v2/v3.1 各消融模型） -->
  <section class="card" id="sec-arch">
    <h2><span class="sec-num">3</span>网络架构图谱（原版 UCAN 论文架构 → v1 / v2 / v3.1 各模型拓扑）</h2>
    <p>严格对照 <b>UCAN 原论文（CVPR 2026, arXiv:2603.11680）官方架构图</b>与本仓库实测源码，采用与原论文一致的浅粉彩分组框 + 算子图例风格，完整展示主表所列全部模型的网络拓扑演进：从单帧底座（原版 UCAN）→ <code>v1 C_s42 / v2 C_v2a</code> → <code>v2 UCAN_HLR_v2 / HLR_v2_extra_losses</code> → <code>v3.1 V31_E1_APCalib / V31_E2_WDSR / V31_Causal_L1</code>。点击下方标签切换各代架构图，点击图片可全屏放大。</p>

    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab(event, 'arch-orig')">原版 UCAN（CVPR 2026 论文原图）</button>
      <button class="tab-btn" onclick="switchTab(event, 'arch-v12c')">v1 C_s42 &amp; v2 C_v2a（跨帧 Token）</button>
      <button class="tab-btn" onclick="switchTab(event, 'arch-v2hlr')">v2 UCAN_HLR_v2 &amp; extra_losses</button>
      <button class="tab-btn" onclick="switchTab(event, 'arch-v31')">v3.1 家族（E1 / E2_WDSR / Causal_L1）</button>
    </div>

    <div id="arch-orig" class="tab-panel active">
      <div class="fig-box">
        <img src="{figs['arch00']}" alt="原版 UCAN CVPR 2026 论文官方架构图" onclick="openLightbox(this)">
        <div class="fig-cap"><b>图 A0：原版 UCAN（CVPR 2026, arXiv:2603.11680, <code>Detail_Arch.png</code>）官方网络结构图。</b>展示核心 <code>BERFG</code> 残差组内的 <code>Shared/Received WMHSA</code> 与 <code>SFRL/DFRL</code>（共享 <code>A_map</code> 与 <code>A_qk</code>），以及底部三大子模块：(b) <code>Hedgehog Attention (HgA)</code>、(c) <code>Channel Attention (CA)</code> 与 (d) <code>Large Kernel Distillation (LKD / LKSA)</code>。本仓库单帧底座 <code>A_init</code>（0.684M）采用 <code>upscale=1, C=48, share=[N,F,N,F]</code> 构成 <code>RG1→RG2</code> 与 <code>RG3→RG4</code> 两对共享残差组，并引入 LKSA 有界门控 <code>γ=4.0</code> 解决数值失稳。</div>
      </div>
    </div>

    <div id="arch-v12c" class="tab-panel">
      <div class="fig-box">
        <img src="{figs['arch01']}" alt="v1 C_s42 与 v2 C_v2a 跨帧 Token 架构图" onclick="openLightbox(this)">
        <div class="fig-cap"><b>图 A1：<code>v1 C_s42</code> 与 <code>v2 C_v2a</code> 同构网络架构（0.883M）。</b>在 <code>RG2 → RG3</code> 交界插入 <code>CrossFrameTokenInteraction</code>（+0.200M）：每帧划分为 4×4 区域经 <code>DWConv3×3 + AvgPool(2×4)</code> 编码为 144 个 96 维 Token，叠加物理帧/行/列位置嵌入后经 2 层带几何距离偏置的跨帧 Transformer 交互，再由零初始化 <code>FiLM</code> 空间调制回注特征。<code>v1 C_s42</code> 与 <code>v2 C_v2a</code> 结构完全相同，差异在于后者引入“前 3k 冻结骨干 + 差异学习率 + EMA”止血配方。</div>
      </div>
    </div>

    <div id="arch-v2hlr" class="tab-panel">
      <div class="fig-box">
        <img src="{figs['arch02']}" alt="v2 UCAN_HLR_v2 与 HLR_v2_extra_losses 架构图" onclick="openLightbox(this)">
        <div class="fig-cap"><b>图 A2：<code>v2 UCAN_HLR_v2</code> 与 <code>HLR_v2_extra_losses</code> 双阶段架构（2.428M）。</b>采用双点插入：(b) <code>RG2</code> 后接入 <code>Stage 1</code> 尺度无关频域-空间联合校准（<code>RSDTokenizer + 3×GD-CFA + FraIRLiteFilter + MultiViewStripConsensus</code>）；(c) <code>RG4</code> 后接入 <code>Stage 2</code> 物理高频检索（8×8 高频差分编码 → 128 全局原型蒸馏 + 同行局部 H 检索 → 3× Bilinear 上采样 + 质量非对称阀门 <code>L/H≈7.9×</code>）。<code>HLR_v2_extra_losses</code> 与其拓扑 100% 同构，仅叠加合成孔径权重与 6 项去直流物理损失。</div>
      </div>
    </div>

    <div id="arch-v31" class="tab-panel">
      <div class="fig-box">
        <img src="{figs['arch03']}" alt="UCAN-APWR v3.1 家族网络架构图" onclick="openLightbox(this)">
        <div class="fig-cap"><b>图 A3：<code>UCAN-APWR v3.1</code> 家族统一架构（<code>V31_E1_APCalib</code> / <code>V31_E2_WDSR</code> / <code>V31_Causal_L1</code>）。</b>全单帧 UCAN 主干永久冻结（0 可训，彻底消除单帧退化），所有增量模块统一置于 <code>RG2→RG3</code> 交界处：① <code>V31_E1_APCalib</code> 仅启用 <code>M2 AP-Calib</code>（0.179M，600px 合成孔径连续先验 + 6 档软强度分箱 + 正交可分离频谱门控 + 单视角零掩膜重叠共识）；② <code>V31_E2_WDSR</code> [SOTA] 串联 <code>M2 + M3 WDSR-HLR</code>（0.379M 可训，无损 2D Haar DWT/iDWT + 物理地面去重 H-Bank + 保峰降采样 + 全 2D 跨行可微 Top-6 双 Softmax 差分检索）；③ <code>V31_Causal_L1</code> 在 <code>E2</code> 上同步开启严格因果掩膜 <code>t_src ≤ min(t_tgt+1, T-1)</code>，实现零未来泄漏在线流式部署。</div>
      </div>
    </div>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>模型拓扑</th>
            <th>主干冻结策略</th>
            <th>插入位置</th>
            <th>核心跨帧 / 检索机制</th>
            <th class="num">总参 / 可训参</th>
          </tr>
        </thead>
        <tbody>
          <tr><td><b>原版 UCAN (<code>A_init</code>)</b></td><td>单帧预训练</td><td>无跨帧模块</td><td><code>RG1→RG2</code> &amp; <code>RG3→RG4</code> 共享 <code>WMHSA/SFRL-DFRL</code> + <code>LKSA(γ=4)</code></td><td class="num">0.684M / 0</td></tr>
          <tr><td><code>v1 C_s42</code> / <code>v2 C_v2a</code></td><td>全参续训 / 热身解冻</td><td><code>RG2 → RG3</code></td><td>4×4 <code>GridPatchTokenizer</code> → 2× 跨帧 Transformer → <code>FiLM</code> 回注</td><td class="num">0.883M / 0.883M</td></tr>
          <tr><td><code>v2 UCAN_HLR_v2</code> / <code>extra</code></td><td>热身 1.5k 后全解冻</td><td><code>RG2后</code> + <code>RG4后</code></td><td>Stage1 <code>RSD+GD-CFA+FraIR</code> + Stage2 <code>8×8 原型/同行检索 + 3×Bilinear</code></td><td class="num">2.428M / 2.428M</td></tr>
          <tr><td><code>v3.1 V31_E1_APCalib</code></td><td><b>全主干永久冻结</b></td><td><code>RG2 → RG3</code></td><td>仅 <code>M2 AP-Calib</code>（600px 孔径先验 + 6 档软分箱 + 正交频谱 + 重叠共识）</td><td class="num">0.863M / 0.179M</td></tr>
          <tr class="highlight"><td><code>v3.1 V31_E2_WDSR</code> <span class="badge badge-sota">SOTA</span></td><td><b>全主干永久冻结</b></td><td><code>RG2 → RG3</code></td><td><code>M2 AP-Calib</code> + <code>M3 WDSR-HLR</code>（无损 Haar DWT + 去重 H-Bank + 跨行差分检索）</td><td class="num">1.062M / <span class="good">0.379M</span></td></tr>
          <tr><td><code>v3.1 V31_Causal_L1</code></td><td><b>全主干永久冻结</b></td><td><code>RG2 → RG3</code></td><td>与 <code>E2_WDSR</code> 同构 + Stage1/2 全链路 <code>L=1</code> 前瞻因果掩膜（零未来泄漏）</td><td class="num">1.062M / 0.379M</td></tr>
        </tbody>
      </table>
    </div>
  </section>

  <!-- 第 4 节 -->
  <section class="card" id="sec-v31">
    <h2><span class="sec-num">4</span>UCAN-APWR v3.1 完整闭环结果与消融模块含义解析</h2>
    <p>针对 v2 暴露的“解冻主干退化、8×8 下采样与双线性插值磨平散射峰、二值阶跃先验失真”三大根因，<b>v3.1</b> 采取<b>全单帧主干永久冻结（0 可训）</b>策略，将全部 <code>0.379M</code> 可训容量精准投入解码器前的物理校准（Stage 1）与无损小波域检索（Stage 2）。</p>

    <h3>核心架构与全部消融变体：具体含义与验证目标</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>模型 / 消融代号</th>
            <th>所属分组</th>
            <th>具体结构改动与实际物理含义</th>
            <th>实验结论与去留判定</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><code>V3_E0_DecAdapt</code></td>
            <td>v3.0 失败反例</td>
            <td>冻结编码段，在解码段注入高学习率 LoRA 与 2D 轴向 RoPE 混合门，企图微调解码器适应序列分布。</td>
            <td><span class="badge badge-drop">废弃</span> 仅 2k 步 Val 跌破 <code>A_init</code>，证实小切片解冻解码器仍破坏单帧先验，促使 v3.1 改为全主干永久冻结。</td>
          </tr>
          <tr>
            <td><code>V31_E1_APCalib</code></td>
            <td>架构阶梯 Stage 1</td>
            <td><b>孔径物理校准模块（M2 AP-Calib）</b>：输入 600 px 合成孔径连续质量先验，经 6 档软强度分箱非线性映射（同步压暗底噪、拉亮目标）+ 距离/方位正交频谱调制 + 列级孔径频谱门控 + 单视角零掩膜重叠共识门。</td>
            <td><span class="badge badge-keep">核心保留</span> 仅 0.179M 参数即令 Test 9 帧涨 <code>+0.1195 dB</code>、F4 涨 <code>+0.0767 dB</code>、<code>peak_err</code> 骤降 <code>-2.12</code>，且 <code>isolate_f4</code> 零退化。</td>
          </tr>
          <tr class="highlight">
            <td><code>V31_E2_WDSR</code></td>
            <td>架构阶梯 Stage 1+2</td>
            <td><b>无损小波差分检索模块（M3 WDSR-HLR）</b>：在 E1 基础上，用无损 2D Haar 小波分解/重构替代模糊插值；构建物理地面去重 H-Bank（体量减 49%、屏蔽自检索）；按 LL/LH/HL 结构键做全 2D 跨行 Top-6 可微粗路由 + 双 Softmax 差分注意力，将远端 H 帧高频细节回注至 L 区。</td>
            <td><span class="badge badge-sota">最终定型 SOTA</span> 0.379M 可训参，F4 再跃升 <code>+0.0385 dB</code> 至 <b>23.5971</b>（3-Seed <b>23.6014 dB</b>），跨帧因果净增达 <b>+0.0893 dB</b>。</td>
          </tr>
          <tr>
            <td><code>V31_E3_Full_Proto</code></td>
            <td>架构阶梯 + 原语库</td>
            <td>在 E2 基础上新增 <code>M=64</code> 个可学习静态正交散射原语字典（配独立解耦门控），期望作为高频缺失时的通用先验补充。</td>
            <td><span class="badge badge-drop">未采纳</span> 静态字典将真实 H-Bank 注意力权重从 1.00 稀释至 0.92，全指标略逊于更精简的 E2（F4 降 <code>-0.0126 dB</code>）。</td>
          </tr>
          <tr>
            <td><code>V31_Abl_Bilinear</code></td>
            <td>机制反证 1</td>
            <td>基于 E2，<b>撤掉无损 2D Haar DWT/iDWT 与保峰降采样</b>，退回 v2 风格的 <code>8×8 卷积下采样 + 3 次双线性上采样</code>（参数反增 +56% 至 0.590M）。</td>
            <td><span class="badge badge-drop">反证有效</span> F4 暴跌 <code>-0.0288 dB</code>（抹去 Stage 2 约 75% 收益），纯跨帧净增从 <code>+0.0893</code> 腰斩至 <code>+0.0403 dB</code>，实证无损小波域检索不可替代。</td>
          </tr>
          <tr>
            <td><code>V31_Abl_SameRow_StepPrior</code></td>
            <td>机制反证 2</td>
            <td>基于 E2，<b>将全 2D 跨行检索锁回仅限同行检索</b>，同时将连续孔径先验退回二值 0/1 阶跃先验、去除列频谱门控改回单线性 FiLM。</td>
            <td><span class="badge badge-drop">反证有效</span> 单帧校准起点 <code>isolate_f4</code> 塌缩 <code>-0.0195 dB</code>，最终 F4 降 <code>-0.0121 dB</code>、F4 中心降 <code>-0.0176 dB</code>、V 谷加深 <code>+0.0223 dB</code>，实证跨行检索与连续孔径建模必要性。</td>
          </tr>
          <tr>
            <td><code>V31_L_SWT</code></td>
            <td>正交损失筛选 1</td>
            <td>在基准损失 <code>L_base</code>（孔径加权 Charbonnier + 2.0 MSE + 0.05 方向性重叠损失）上叠加 <b>Haar 平稳小波高频子带损失（0.06）</b>，验证是否进一步拉升 SSIM 与高频纹理。</td>
            <td><span class="badge badge-drop">不采纳</span> 辅助占比满足 ≤15% 红线，但 Test PSNR 微降 <code>-0.0023 dB</code> 且 SSIM/peak_err 无提升。</td>
          </tr>
          <tr>
            <td><code>V31_L_PeakValley</code></td>
            <td>正交损失筛选 2</td>
            <td>在 <code>L_base</code> 上叠加 <b>局部分布散射峰保真损失 LDL（0.005）+ V 谷平衡约束损失（0.10）</b>，验证是否能进一步压低 <code>peak_err</code> 与 V 谷深。</td>
            <td><span class="badge badge-drop">不采纳</span> <code>peak_err</code> 仅微降 <code>-0.05</code>（远低于 0.8 门槛）、V 谷仅降 <code>-0.0003 dB</code>，说明 v3.1 架构本身已在极简 <code>L_base</code> 下充分释放潜力。</td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="fig-box">
      <img src="{figs['fig03']}" alt="v3.1 架构阶梯与反证消融对比" onclick="openLightbox(this)">
      <div class="fig-cap"><b>图 3：UCAN-APWR v3.1 架构阶梯、机制反证消融与损失筛选四维实测（seed=42, Test city1_histeq）。</b>(b) 子图将相对 <code>A_init</code> 的总净增拆解为“单帧隔离校准增量（蓝）+ 跨帧检索增量（红）”，直观暴露 <code>HLR_v2</code> 单帧退化（<code>-0.065 dB</code>）以及反证 2 因起点塌缩才显得红段略长、但总净增明显落后于 <code>E2_WDSR</code>（<b>+0.1152 dB</b>）的本质事实。</div>
    </div>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>模型方案（seed=42，均 Test city1_histeq 484 seq）</th>
            <th class="num">可训参</th>
            <th class="num">9 帧 PSNR / SSIM</th>
            <th class="num">F4 PSNR / SSIM</th>
            <th class="num">F4 中心</th>
            <th class="num">isolate_f4 (单帧)</th>
            <th class="num">跨帧净增 ΔF4</th>
            <th class="num">peak_err ↓</th>
            <th class="num">重叠 MAD ↓</th>
          </tr>
        </thead>
        <tbody>
          <tr><td><code>A_init</code>（单帧锚点）</td><td class="num">0</td><td class="num">23.7846 / 0.7681</td><td class="num">23.4819 / 0.7473</td><td class="num">23.4005</td><td class="num">23.4819</td><td class="num">0.0000</td><td class="num">25.34</td><td class="num">1.6156</td></tr>
          <tr><td><code>HLR_v2</code>（v2 最优对照）</td><td class="num">2.428M</td><td class="num">23.8104 / 0.7702</td><td class="num">23.5058 / 0.7485</td><td class="num">23.4170</td><td class="num">23.4173</td><td class="num">+0.0884</td><td class="num">26.14</td><td class="num">0.5297</td></tr>
          <tr><td><code>V31_E1_APCalib</code></td><td class="num">0.179M</td><td class="num">23.9041 / 0.7699</td><td class="num">23.5586 / 0.7484</td><td class="num">23.4705</td><td class="num">23.5322</td><td class="num">+0.0264</td><td class="num">23.22</td><td class="num">0.7466</td></tr>
          <tr class="highlight"><td><code>V31_E2_WDSR</code>（seed=42）</td><td class="num">0.379M</td><td class="num"><span class="good">23.9288</span> / 0.7701</td><td class="num"><span class="good">23.5971</span> / 0.7491</td><td class="num"><span class="good">23.5062</span></td><td class="num">23.5078</td><td class="num"><span class="good">+0.0893</span></td><td class="num"><span class="good">23.18</span></td><td class="num">0.7141</td></tr>
          <tr class="highlight"><td><code>V31_E2_WDSR</code>（<b>3-Seed 均值±标准差</b>）</td><td class="num">0.379M</td><td class="num"><span class="good">23.9363 ± 0.0071</span></td><td class="num"><span class="good">23.6014 ± 0.0063</span></td><td class="num"><span class="good">23.5081 ± 0.0042</span></td><td class="num">—</td><td class="num">—</td><td class="num">23.75 ± 0.49</td><td class="num">0.7110</td></tr>
          <tr><td><code>V31_E3_Full_Proto</code></td><td class="num">0.450M</td><td class="num">23.9185 / 0.7697</td><td class="num">23.5845 / 0.7485</td><td class="num">23.4943</td><td class="num">23.4984</td><td class="num">+0.0861</td><td class="num">23.59</td><td class="num">0.7035</td></tr>
          <tr><td><code>V31_Abl_Bilinear</code>（反证 1）</td><td class="num">0.590M</td><td class="num">23.9110 / 0.7698</td><td class="num">23.5683 / 0.7483</td><td class="num">23.4786</td><td class="num">23.5280</td><td class="num">+0.0403</td><td class="num">23.71</td><td class="num">0.7062</td></tr>
          <tr><td><code>V31_Abl_SameRow_StepPrior</code>（反证 2）</td><td class="num">0.363M</td><td class="num">23.9247 / 0.7704</td><td class="num">23.5850 / 0.7490</td><td class="num">23.4886</td><td class="num">23.4883</td><td class="num">+0.0967</td><td class="num">23.48</td><td class="num">0.7028</td></tr>
          <tr><td><code>V31_L_SWT</code>（损失 1）</td><td class="num">0.379M</td><td class="num">23.9265 / 0.7700</td><td class="num">23.5958 / 0.7491</td><td class="num">23.5053</td><td class="num">23.5097</td><td class="num">+0.0861</td><td class="num">23.33</td><td class="num">0.7202</td></tr>
          <tr><td><code>V31_L_PeakValley</code>（损失 2）</td><td class="num">0.379M</td><td class="num">23.9283 / 0.7701</td><td class="num">23.5970 / 0.7492</td><td class="num">23.5064</td><td class="num">23.5016</td><td class="num">+0.0955</td><td class="num">23.13</td><td class="num">0.7159</td></tr>
        </tbody>
      </table>
    </div>
    <p style="font-size:12.8px; color:var(--muted); margin-top:4px;">* 3-Seed（42 / 123 / 2026）独立复现高度稳定（F4 标准差仅 <code>0.0063 dB</code>），在 484 条测试序列上相对 <code>A_init</code> 与 <code>HLR_v2</code> 的 9 帧、F4 及 F4 中心配对提升均达到 <code>p &lt; 10⁻⁸</code>（9 帧胜率相对 <code>A_init</code> 达 83.3%）。</p>
  </section>

  <!-- 第 5 节 -->
  <section class="card" id="sec-causal">
    <h2><span class="sec-num">5</span>六维零训练因果干预验证（机制真实性审计）</h2>
    <p>在不修改任何权重的前提下，对定型模型 <code>V31_E2_WDSR</code> 在测试集全幅 <code>512×512</code> 上实施六种物理干预，直接检验跨帧增益是否真正源于物理滑窗几何与远端高质量参考，而非参数记忆或顺序投机。</p>

    <div class="fig-box">
      <img src="{figs['fig04']}" alt="六维因果干预验证图" onclick="openLightbox(this)">
      <div class="fig-cap"><b>图 4：<code>V31_E2_WDSR</code> 六维零训练因果干预响应（Test city1_histeq, 484 序列）。</b>左图对比 F4 整帧与 F4 中心 PSNR，右图呈现重叠 MAD 与散射点 <code>peak_err</code> 的联动变化。</div>
    </div>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>干预模式</th>
            <th>干预操作含义</th>
            <th class="num">9 帧 PSNR</th>
            <th class="num">F4 PSNR (Δ)</th>
            <th class="num">F4 中心</th>
            <th class="num">peak_err ↓</th>
            <th class="num">重叠 MAD ↓</th>
            <th>实证机理结论</th>
          </tr>
        </thead>
        <tbody>
          <tr class="highlight">
            <td><code>normal</code></td>
            <td>正常输入完整 9 帧</td>
            <td class="num">23.9288</td>
            <td class="num"><b>23.5971</b></td>
            <td class="num"><b>23.5062</b></td>
            <td class="num"><b>23.18</b></td>
            <td class="num"><b>0.7141</b></td>
            <td>基准态（H-Bank = 5,760 tokens，Stage 2 高度激活）</td>
          </tr>
          <tr>
            <td><code>permute_frames</code></td>
            <td>乱序输入 <code>[4,0,8,2,6,1,7,3,5]</code> 再逆排</td>
            <td class="num">23.9288</td>
            <td class="num">23.5971 (0.0000)</td>
            <td class="num">23.5062</td>
            <td class="num">23.18</td>
            <td class="num">0.7141</td>
            <td>全幅最大逐像素绝对差仅 <b>5.81×10⁻⁴</b>，严格满足置换等变性</td>
          </tr>
          <tr>
            <td><code>mask_h_0_8</code></td>
            <td>屏蔽两端纯 H 帧 <code>F0, F8</code></td>
            <td class="num">23.9370</td>
            <td class="num">23.6012 (+0.0041)</td>
            <td class="num">23.5103</td>
            <td class="num">23.99 (+0.81)</td>
            <td class="num">0.7130</td>
            <td>去重 H-Bank 自动平滑回落至含 75% H 区的 <code>F1/F7</code>（tokens 5760→3712），全局 PSNR 稳健，但失去纯 H 帧导致散射峰误差恶化 +0.81</td>
          </tr>
          <tr>
            <td><code>mask_bridges</code></td>
            <td>屏蔽全部中间过渡帧，仅留 <code>F0, F4, F8</code></td>
            <td class="num">23.9056</td>
            <td class="num">23.5853 (-0.0118)</td>
            <td class="num">23.5052</td>
            <td class="num">22.17</td>
            <td class="num">0.8884 (+0.17)</td>
            <td><b>清晰解耦两阶段分工</b>：F4 中心仅微降 <code>-0.0010 dB</code>，保留了 <b>86.7%</b> 跨帧净增（由远距直连 H→L 贡献）；但重叠 MAD 跃升，证实桥梁帧负责维系多帧重叠共识</td>
          </tr>
          <tr>
            <td><code>isolate_f4</code></td>
            <td>屏蔽其余 8 帧（纯单帧推理）</td>
            <td class="num">23.8651</td>
            <td class="num">23.5078 (<b>-0.0893</b>)</td>
            <td class="num">23.4235</td>
            <td class="num">26.12 (+2.94)</td>
            <td class="num">1.0869</td>
            <td>单帧下仍超 <code>A_init +0.0259 dB</code>（彻底终结单帧退化），同时验证跨帧交互提供 <b>+0.0893 dB</b> 净增与 <code>-2.94</code> 散射峰改善</td>
          </tr>
          <tr>
            <td><code>mismatch_meta</code></td>
            <td>图像不变，错配物理帧位与质量先验</td>
            <td class="num">23.7564</td>
            <td class="num">23.4329 (<b>-0.1642</b>)</td>
            <td class="num">23.3271</td>
            <td class="num">33.83 (<b>+10.65</b>)</td>
            <td class="num">1.7785</td>
            <td>全指标全面崩塌且显著劣于 <code>A_init</code>，确证收益因果依赖于真实滑窗几何与孔径质量先验</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>

  <!-- 第 6 节 -->
  <section class="card" id="sec-gen">
    <h2><span class="sec-num">6</span>大对比度泛化（ΔQ=2.0）与在线流式块因果（Causal_L1）</h2>
    <div class="callout teal">
      <b>核心发现：</b>① 在更大采样率落差数据集 <code>qh4_ql2</code>（ΔQ=2.0，结构 H−L 落差 +1.56 dB）上，<code>UCAN_v31_Best</code> 呈现出清晰的<b>物理增益放大律</b>——纯跨帧因果净增从主域（ΔQ=1.0）的 <code>+0.0893 dB</code> 自动放大至零样本 <b>+0.1127 dB (+26.2%)</b> 与域内热启 <b>+0.1161 dB (+30.0%)</b>；② 严格禁用未来帧的在线流式 <code>Causal_L1</code>（仅 L=1 帧前瞻）仍保留 <b>71.2%</b> 全序列 F4 净增，并超越非因果 <code>HLR_v2</code>。
    </div>

    <div class="fig-box">
      <img src="{figs['fig05']}" alt="ΔQ=2.0 泛化与在线流式因果对比" onclick="openLightbox(this)">
      <div class="fig-cap"><b>图 5：跨域大对比度双轨验证、物理增益放大律与在线流式 <code>Causal_L1</code> 部署表现。</b>(a) <code>qh4_ql2</code> 零样本迁移即达全场最高绝对 PSNR（9 帧 24.8851 / F4 24.4397 dB），域内热启进一步将 <code>peak_err</code> 压至 20.92、SSIM 推至 0.8097；(b) 跨帧净增随 ΔQ 增大同步放大；(c) 在线流式部署零未来泄漏且稳健超越非因果 v2 基线。</div>
    </div>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>场景与模型轨道</th>
            <th class="num">9 帧 PSNR / SSIM</th>
            <th class="num">F4 PSNR / SSIM</th>
            <th class="num">F4 中心</th>
            <th class="num">跨帧净增 ΔF4</th>
            <th class="num">peak_err ↓</th>
            <th class="num">重叠 MAD ↓</th>
          </tr>
        </thead>
        <tbody>
          <tr><td><b>ΔQ=2.0 Track A（零样本）</b> <code>A_init</code></td><td class="num">24.7273 / 0.8014</td><td class="num">24.3273 / 0.7779</td><td class="num">24.1989</td><td class="num">0.0000</td><td class="num">24.40</td><td class="num">1.5611</td></tr>
          <tr><td><b>ΔQ=2.0 Track A（零样本）</b> <code>HLR_v2</code></td><td class="num">24.7739 / 0.8037</td><td class="num">24.3485 / 0.7786</td><td class="num">24.2116</td><td class="num">—</td><td class="num">26.46</td><td class="num">0.5121</td></tr>
          <tr class="highlight"><td><b>ΔQ=2.0 Track A（零样本）</b> <code>UCAN_v31_Best</code></td><td class="num"><span class="good">24.8851</span> / 0.8032</td><td class="num"><span class="good">24.4397</span> / 0.7788</td><td class="num"><span class="good">24.3127</span></td><td class="num"><span class="good">+0.1127</span> (+26.2%)</td><td class="num">23.02</td><td class="num">0.6789</td></tr>
          <tr><td><b>ΔQ=2.0 Track B（域内热启）</b> <code>A_qh4_ql2</code></td><td class="num">24.6303 / 0.8082</td><td class="num">24.2776 / 0.7848</td><td class="num">24.1609</td><td class="num">0.0000</td><td class="num">23.78</td><td class="num">1.9835</td></tr>
          <tr class="highlight"><td><b>ΔQ=2.0 Track B（域内热启）</b> <code>UCAN_v31_qh4_ql2</code></td><td class="num">24.7970 / <span class="teal-txt">0.8097</span></td><td class="num">24.3418 / <span class="teal-txt">0.7859</span></td><td class="num">24.2232</td><td class="num"><span class="good">+0.1161</span> (+30.0%)</td><td class="num"><span class="good">20.92</span></td><td class="num">0.8008</td></tr>
          <tr><td><b>主域在线流式（L=1 前瞻）</b> <code>V31_Causal_L1</code></td><td class="num">23.8844 / 0.7697</td><td class="num">23.5640 / 0.7477</td><td class="num">23.4760</td><td class="num">+0.0455 (保留 71.2%)</td><td class="num">25.10</td><td class="num">1.1141</td></tr>
        </tbody>
      </table>
    </div>
  </section>

  <!-- 第 7 节 -->
  <section class="card" id="sec-visual">
    <h2><span class="sec-num">7</span>真实 SAR 序列中心低质量帧（F4）视觉恢复与残差热图对比</h2>
    <p>从 <code>results/sampled_longstrips/</code> 抽取 4 条真实 9 帧长条带（2 条主测试集 <code>city1_histeq</code> + 2 条验证集 <code>sar_figure</code>），按演进链 <code>LQ → A_init → v1 D1 → v2 HLR_v2 → v3.1 E2_WDSR → v3.1 Causal_L1 → GT</code> 三行精排展示 F4 整帧、中心区域 <code>128×128</code> ROI 4× 放大及统一色阶残差热图 <code>|Pred − GT|</code>（最右侧 GT 列下方为误差改善热图：红色表示 v3.1 误差更小）。点击下方按钮切换 4 个场景，点击图片可全屏放大。</p>

    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab(event, 'vis-c1')">Test city1 样本 1（城区强散射）</button>
      <button class="tab-btn" onclick="switchTab(event, 'vis-c2')">Test city1 样本 2（城区纹理道路）</button>
      <button class="tab-btn" onclick="switchTab(event, 'vis-s1')">Val sar_figure 样本 1（未见场景偏移）</button>
      <button class="tab-btn" onclick="switchTab(event, 'vis-s2')">Val sar_figure 样本 2（低信噪辐射偏移）</button>
    </div>

    <div id="vis-c1" class="tab-panel active">
      <div class="fig-box">
        <img src="{figs['fig07_c1']}" alt="Test city1 样本 1 视觉对比" onclick="openLightbox(this)">
        <div class="fig-cap"><b>图 7a（Test city1_histeq 样本 1）：</b>在城区强散射结构区，所有恢复模型均较 1-bit LQ（21.36 dB）显著压制量化噪点并拉清建筑边缘（PSNR 23.78–24.25 dB，AffPSNR 24.38–24.44 dB）。</div>
      </div>
    </div>
    <div id="vis-c2" class="tab-panel">
      <div class="fig-box">
        <img src="{figs['fig07_c2']}" alt="Test city1 样本 2 视觉对比" onclick="openLightbox(this)">
        <div class="fig-cap"><b>图 7b（Test city1_histeq 样本 2）：</b>道路与街区暗带纹理恢复清晰，残差热图显示从 LQ（ROI MAE 16.00）降至恢复模型（ROI MAE ~12.93–13.01），<code>v3.1</code> 在暗区杂波抑制与边界锐度间取得稳健平衡。</div>
      </div>
    </div>
    <div id="vis-s1" class="tab-panel">
      <div class="fig-box">
        <img src="{figs['fig07_s1']}" alt="Val sar_figure 样本 1 视觉对比" onclick="openLightbox(this)">
        <div class="fig-cap"><b>图 7c（Val sar_figure 样本 1）：</b>ROI 聚焦斜穿河岸与建筑带。可见去全局亮度偏移后的结构精度 <b>AffPSNR 从 LQ 21.35 dB 跃升至 v3.1 E2 22.36 dB（+1.01 dB）</b>，下方详析为何该局部样本原始 PSNR/SSIM 低于 LQ。</div>
      </div>
    </div>
    <div id="vis-s2" class="tab-panel">
      <div class="fig-box">
        <img src="{figs['fig07_s2']}" alt="Val sar_figure 样本 2 视觉对比" onclick="openLightbox(this)">
        <div class="fig-cap"><b>图 7d（Val sar_figure 样本 2）：</b>极暗背景（GT 均值仅 20.5），<code>AffPSNR</code> 从 LQ 27.38 dB 大幅升至 <b>28.93–29.13 dB（+1.55 dB）</b>，但跨场景绝对亮度偏差导致像素级残差整体偏亮。</div>
      </div>
    </div>

    <div class="callout warn">
      <b>关键视觉诊断：为何 <code>sar_figure</code> 样本 1 的原始 PSNR/SSIM 低于 1-bit LQ？（附 SSIM 三分量拆解）</b><br>
      该现象并非全集趋势（<code>sar_figure</code> 270 条验证集平均 PSNR 由 19.63 升至 <b>21.15 dB</b>，SSIM 由 0.6421 升至 <b>0.7034</b>），而是零泄漏划分下该高亮度高对比度局部块（排第 94/270 位）遭遇<b>跨场景全局对比度/亮度标度偏移</b>所致。对样本 1 的 F4 做 SSIM 三分量拆解（<code>SSIM = L × C × S</code>）实测如下：
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>sar_figure 样本 1（F4，GT μ=60.74, σ=43.14）</th>
            <th class="num">原始 PSNR</th>
            <th class="num">去偏 AffPSNR</th>
            <th class="num">总 SSIM</th>
            <th class="num">亮度项 L</th>
            <th class="num">对比度项 C</th>
            <th class="num">纯结构项 S</th>
            <th class="num">去偏 AffSSIM</th>
          </tr>
        </thead>
        <tbody>
          <tr><td><code>00_LQ</code>（1-bit 输入）</td><td class="num">20.48</td><td class="num">21.35</td><td class="num">0.7260</td><td class="num">0.9769</td><td class="num"><b>0.9808</b></td><td class="num">0.7567</td><td class="num">0.7352</td></tr>
          <tr><td><code>03_ucan_single</code>（旧随机划分，训练集见过该场景）</td><td class="num">22.26</td><td class="num">22.39</td><td class="num">0.7550</td><td class="num">0.9933</td><td class="num">0.9469</td><td class="num">0.7973</td><td class="num">0.7597</td></tr>
          <tr><td><code>04_A_init</code>（零泄漏划分）</td><td class="num">20.28</td><td class="num">22.38</td><td class="num">0.6974</td><td class="num">0.9632</td><td class="num">0.8964</td><td class="num">0.8009</td><td class="num">0.7572</td></tr>
          <tr class="highlight"><td><code>08_v31_E2_WDSR</code>（零泄漏划分）</td><td class="num">20.04</td><td class="num"><span class="good">22.36 (+1.01)</span></td><td class="num">0.6860</td><td class="num">0.9549</td><td class="num">0.8867 (-0.094)</td><td class="num"><span class="good">0.8019 (+0.045)</span></td><td class="num"><span class="good">0.7546 (+0.019)</span></td></tr>
        </tbody>
      </table>
    </div>
    <p style="font-size:13px; color:#374151; margin-top:4px;"><b>诊断结论：</b><code>v3.1 E2_WDSR</code> 的纯结构相关性 <b>S = 0.8019</b> 远高于 LQ（<code>0.7567</code>），甚至高于有场景泄漏的旧模型（<code>0.7973</code>）；总 PSNR 与 SSIM 下滑纯粹源于对比度项 C 从 0.9808 跌至 0.8867。这直接印证了 <b>v5.1 引入跨帧辐射统计校准（SceneStat-AdaLN）</b> 的必要性。</p>
  </section>

  <!-- 第 8 节 -->
  <section class="card" id="sec-v5">
    <h2><span class="sec-num">8</span>v5.1 APStat-Former（U-Net Transformer 新路线）前沿进展</h2>
    <p>为突破 UCAN 架构容量与推理速度双重天花板，v5.1 全面转向 <b>4 级层次化 U-Net Transformer（<code>APStat-Former</code>）</b>：先通过 Step 0-A 量化统计校准的真实理论潜力，再于 Step 1 在精确同参（<code>~3.33M</code>）下短跑筛选最优单帧底座，为 Stage 2 跨帧统计校准与槽字典筑底。</p>

    <div class="fig-box">
      <img src="{figs['fig06']}" alt="v5.1 APStat-Former 前沿进展图" onclick="openLightbox(this)">
      <div class="fig-cap"><b>图 6：v5.1 <code>APStat-Former</code> 预实验上界、骨干三臂筛选与架构效率代际突破。</b>(a) Step 0-A 证实单靠一二阶辐射仿射校准即有 <code>+0.5406 dB</code> 上界，可实现的 <code>F0/F8→F4</code> 跨帧岭回归净增 <code>+0.1001 dB</code>；(b) Step 1 同参三臂短跑中 <code>Arm-A (OrthoAxial+2D-RoPE)</code> 全面胜出，且仅 30k 时去偏结构上限 <code>AffPSNR</code> 已全面超越 <code>UCAN A_init (60k)</code>；(c) 转向 U-Net Transformer 后，参数量增至 3.2× 但全幅推理反而提速 <b>4.3×–5.2×</b>、显存减半。</div>
    </div>

    <h3>Step 1 单帧骨干三臂短跑（<code>30k = 25k@256×512 + 5k@512×512</code>，严格同参 ~3.33M）</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>骨干臂</th>
            <th>结构含义</th>
            <th class="num">参数量</th>
            <th class="num">Val 最优 (512²)</th>
            <th class="num">Test 9 帧 PSNR (+Fusion)</th>
            <th class="num">Test F4 PSNR</th>
            <th class="num">false_bright ↓</th>
            <th>选型判定</th>
          </tr>
        </thead>
        <tbody>
          <tr class="highlight">
            <td><code>Arm-A</code></td>
            <td>距离/方位正交轴向注意力 + <b>2D-RoPE</b> 相对位置编码</td>
            <td class="num">3.326M</td>
            <td class="num"><span class="good">21.1884</span></td>
            <td class="num"><span class="good">23.7840</span> (<b>23.8126</b>)</td>
            <td class="num"><span class="good">23.4177</span></td>
            <td class="num"><span class="good">0.0464</span></td>
            <td><span class="badge badge-sota">胜出锁定</span> 仅 30k 时 <code>AffPSNR</code> 已超 <code>A_init 60k</code>（F0 +0.086 / F4 +0.084 dB）</td>
          </tr>
          <tr>
            <td><code>Arm-B</code></td>
            <td>与 Arm-A 精确 0 参数差，仅<b>去掉 2D-RoPE</b></td>
            <td class="num">3.326M</td>
            <td class="num">21.1676</td>
            <td class="num">23.7042 (23.7367)</td>
            <td class="num">23.3189</td>
            <td class="num">0.0612</td>
            <td><span class="badge badge-drop">淘汰</span> 缺 2D-RoPE 令 Test 9 帧掉 <code>-0.080</code>、F4 掉 <code>-0.099 dB</code>，实证轴向相对位置编码不可或缺</td>
          </tr>
          <tr>
            <td><code>Arm-C</code></td>
            <td>纯通道注意力 <b>Pure-MDTA</b>（Restormer 风格，无空间轴向交互）</td>
            <td class="num">3.347M</td>
            <td class="num">21.0530</td>
            <td class="num">23.7588 (23.7807)</td>
            <td class="num">23.4134</td>
            <td class="num">0.0613</td>
            <td><span class="badge badge-drop">淘汰</span> Val 落后 Arm-A <code>-0.135 dB</code>，Test 假亮点高 32%，收敛显著更慢</td>
          </tr>
        </tbody>
      </table>
    </div>
    <p style="font-size:12.8px; color:var(--muted); margin-top:4px;">* Step 0-A 翻转一致性实测同步确认：垂直距离翻转会令 <code>A_init</code> Test F4 掉 <code>-0.0564 dB</code>，因此 v5.1 全线关闭垂直翻转，仅启用物理严格对称的 <code>2×</code> 水平方位镜像 + 帧倒序增强。</p>
  </section>

  <!-- 第 9 节：用户指定核心结尾论述 -->
  <section class="card" id="sec-conclusion">
    <h2><span class="sec-num">9</span>阶段总结、UCAN 架构局限、V 谷物理边界与后续计划</h2>

    <div class="callout red">
      <b>核心判断总结：</b>① 现有 <b>UCAN 架构存在明显结构与效率缺陷</b>，v5.1 全面转向 <b>U-Net Transformer（APStat-Former）</b> 是突破上限的必然选择；② 从当前全部实证数据来看，<b>序列恢复很难将 F0–F8 的 PSNR / SSIM 曲线中间（F4 附近）拉成接近水平</b>——网络恢复质量在物理上高度依赖于输入图像本身的信息量。
    </div>

    <div class="two-col">
      <div class="panel-box">
        <h4>一、UCAN 架构的固有缺陷与转向 U-Net Transformer 的必然性</h4>
        <ul>
          <li><b>全分辨率计算与显存瓶颈：</b>UCAN 虽仅 <code>0.684M</code> 参数，但全分辨率注意力导致 9×512² 全幅推理需 <b>3.54–3.67 s/seq</b>、峰值显存 <b>8.9–9.7 GiB</b>，既难以扩大单帧容量，也制约 9 帧全幅端到端联合训练。</li>
          <li><b>底座表征天花板与微调脆弱：</b><code>A_init</code> 在 60k 步后即停滞，且小切片解冻微调极易引发单帧退化（v1 降 <code>-0.096 dB</code>，v2 <code>HLR_v2</code> 的 <code>isolate_f4</code> 掉 <code>-0.065 dB</code>），迫使 v3.1 永久冻结主干，限制了协同表征空间的上限。</li>
          <li><b>v5.1 U-Net Transformer 的代际优势：</b>4 级层次化 <code>APStat-Former</code> 将参数扩容至 <code>3.33–3.45M</code>（约 5×），全幅推理耗时反而骤降至 <b>0.71–0.85 s/seq（提速 4.3×–5.2×）</b>、峰值显存减半至 <b>4.97 GiB</b>，且仅 30k 短跑时去偏结构上限 <code>AffPSNR</code> 已全面超越 <code>UCAN 60k</code>（<code>+0.084 ~ +0.086 dB</code>）。</li>
        </ul>
      </div>
      <div class="panel-box">
        <h4>二、为何恢复曲线中间难以拉平（输入质量主导的物理边界）</h4>
        <ul>
          <li><b>中心 L 区从未被高采样率直接观测：</b>滑窗相邻帧 <code>384 px</code> 重叠区的 1-bit LQ 几乎恒等（<code>MAD ≈ 9×10⁻⁵</code>），地面中心纯 L 区 <code>[513, 1025)</code> 在全部 9 帧中均处于低采样模式；原始 <code>LQ</code> 本身携带 <b>0.4894 dB</b> 的固有 V 谷深，剔除全局仿射后的真实结构 H−L 落差更高达 <b>+1.17 dB</b>（<code>qh4_ql2</code> 达 <b>+1.56 dB</b>）。</li>
          <li><b>跨帧只能提供统计与非局部参考，无法替代同坐标观测：</b>两端 H 帧可向 F4 提供场景辐射统计先验与非局部相似散射结构，但无法凭空补回 F4 处缺失的真实同坐标高频测量值；同时 H 帧自身输入信息更充分，经序列协同后同样获得大幅增益（<code>F0/F8 +0.16 dB</code>），因此恢复曲线必然整体继承输入质量决定的 V 形轮廓（见图 2a/c）。</li>
          <li><b>合理的研究与评价导向：</b>不宜将“把中间曲线硬拉平”作为硬目标，而应聚焦于<b>① 用强 U-Net Transformer 单帧底座整体抬高全序列曲线基线；② 通过跨帧统计校准与非局部结构补偿，最大化 F4 及全 9 帧相对同底座单帧的净增益</b>。</li>
        </ul>
      </div>
    </div>

    <h3>三、下一步实验推进节点（v5.1 主线）</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>推进阶段</th>
            <th>核心内容</th>
            <th>预期验证目标</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><b>Step 2</b> 强单帧底座充分预训</td>
            <td>基于胜出臂 <code>Arm-A (OrthoAxial + 2D-RoPE, 3.326M)</code> 完成 <code>80k</code> 全阶段训练（含末段平滑学习率 <code>512×512</code> 全幅精调）</td>
            <td>消除 30k 欠收敛阶段的全局辐射偏置，使单帧 <code>V5_Single</code> 在原始 PSNR 与 <code>AffPSNR</code> 上全面超越 <code>UCAN A_init</code></td>
          </tr>
          <tr>
            <td><b>Step 4</b> Stage 2 跨帧统计校准</td>
            <td>接入轻量 <code>SceneStat-AdaLN</code>（仅 +0.069M 参数），利用 <code>F0/F8</code> 与邻帧全局/列级统计自适应调制 <code>F4</code> 及未见场景辐射标度</td>
            <td>收割 Step 0-A 揭示的 <code>+0.54 dB</code> 辐射校准红利与 <code>+0.10 dB</code> 纯跨帧统计增益，同步缓解 <code>sar_figure</code> 类未见场景亮度漂移</td>
          </tr>
          <tr>
            <td><b>Step 5</b> 条件检验非局部槽字典</td>
            <td>在 Step 4 通关后，单变量验证 <code>SlotSceneHDict</code>（<code>+0.056M</code>，竞争槽字典）与流式/跨域泛化闭环</td>
            <td>确认 U-Net Transformer 底座下“统计校准 + 非局部检索”组合能否刷新当前 <code>UCAN_v31_Best (23.9363 / F4 23.6014 dB)</code> 纪录</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>

</main>

<!-- 全屏灯箱 -->
<div class="lightbox" id="lightbox" onclick="closeLightbox()">
  <div class="lightbox-tip">点击任意处或按 ESC 关闭</div>
  <img id="lightbox-img" src="" alt="放大预览">
</div>

<script>
  function openLightbox(imgEl) {{
    const lb = document.getElementById('lightbox');
    document.getElementById('lightbox-img').src = imgEl.src;
    lb.classList.add('open');
  }}
  function closeLightbox() {{
    document.getElementById('lightbox').classList.remove('open');
  }}
  document.addEventListener('keydown', function(e) {{
    if (e.key === 'Escape') closeLightbox();
  }});

  function switchTab(evt, panelId) {{
    const parent = evt.target.closest('section');
    parent.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    parent.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
    evt.target.classList.add('active');
    document.getElementById(panelId).classList.add('active');
  }}

  // 左侧目录滚动高亮
  const navLinks = Array.from(document.querySelectorAll('.nav-list a'));
  const sections = navLinks.map(a => document.querySelector(a.getAttribute('href'))).filter(Boolean);
  window.addEventListener('scroll', () => {{
    let current = sections[0];
    const scrollY = window.scrollY + 120;
    for (const sec of sections) {{
      if (sec.offsetTop <= scrollY) current = sec;
    }}
    navLinks.forEach(a => {{
      a.classList.toggle('active', a.getAttribute('href') === '#' + current.id);
    }});
  }}, {{ passive: true }});
</script>
</body>
</html>
"""
    return html


def main() -> None:
    html = build_html()
    OUT_HTML.write_text(html, encoding='utf-8')
    size_mb = OUT_HTML.stat().st_size / (1024 * 1024)
    print(f'[Done] Generated {OUT_HTML.relative_to(ROOT)} ({size_mb:.2f} MB)')


if __name__ == '__main__':
    main()
