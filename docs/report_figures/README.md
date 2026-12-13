# 汇报图表归档目录规范（`docs/report_figures/`）

本目录按**实验版本 + 图表类别**分层管理，禁止直接将图片平铺在 `docs/report_figures/` 根目录。

## 目录结构

```text
docs/report_figures/
├── v3_1/                  # UCAN-APWR v3.1 阶段汇总汇报图表（含 v1/v2/v3.1 对比与 v5 早期进度）
│   ├── arch/              # 网络架构图（arch_00..03），由 scripts/generate_arch_diagrams.py 生成
│   ├── charts/            # 定量分析图表（fig01..06），由 scripts/generate_report_figures.py 生成
│   └── visual/            # 视觉恢复与残差热图（fig07_*），由 scripts/generate_report_figures.py 生成
└── v5/                    # APStat-Former v5.1 定稿汇报图表（预留标准结构）
    ├── arch/              # v5.1 网络架构图
    ├── charts/            # v5.1 定量曲线、消融、3-Seed Block Bootstrap 与跨代对比图
    └── visual/            # v5.1 视觉恢复与残差对比拼图
```

## 对应 HTML 汇报报告与生成脚本

| 版本 | 图表目录 | 对应 HTML 汇报报告 | 生成脚本 |
|---|---|---|---|
| **v3.1** | `docs/report_figures/v3_1/{arch,charts,visual}/` | `docs/UCAN_exp3/SAR_Experiment_Results_Report_v3_1.html` | `scripts/generate_arch_diagrams.py`、`scripts/generate_report_figures.py`、`scripts/build_experiment_report_html.py` |
| **v5.1** | `docs/report_figures/v5/{arch,charts,visual}/` | `docs/SAR_v5/SAR_Experiment_Results_Report_v5.html` *(建议路径)* | `scripts/generate_v5_arch_diagram.py`、`scripts/generate_v5_report_figures.py`（视觉图前置：`scripts/infer_sampled_longstrips.py --only-v5`） |

> 说明：
> 1. MATLAB 生成的 v3.1 逐帧曲线图独立归档在 `docs/UCAN_exp3/figures_v3_1/`（由 `scripts/matlab_scripts/plot_v31_frame_curves.m` 生成）。
> 2. `.gitignore` 已忽略 `*.png / *.pdf / *.html / *.fig`，图像与 HTML 产物仅保留在本地工作区，目录规范与脚本变更纳入 Git 版本控制。
