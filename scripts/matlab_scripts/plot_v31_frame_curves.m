function plot_v31_frame_curves(repoRoot, outDir, showFigures)
% PLOT_V31_FRAME_CURVES 绘制 UCAN-APWR v3.1 逐帧 (0-8) PSNR 与 SSIM 曲线（含 LQ-GT 基线）
%
% 功能说明：
%   1. 自动读取 docs/UCAN_exp3/results_v3_1 目录下各 v3.1 模型 normal 模式及
%      1-bit LQ 输入基线的 frame_position_summary.csv（统一采用 raw_psnr_mean
%      与 raw_ssim_mean 口径）。
%   2. 主研发域（qh2p5_ql1p5，Test 484 序列）：
%      - 单模型图（10 个模型目录 x 2 指标 = 20 张独立图）：每个单模型均叠画
%        1-bit Input (LQ) 基线曲线，并在 0-8 帧数据点旁标注数值、不画误差带，
%        直观展示单模型相对 1-bit 输入的逐帧恢复增益。
%      - 汇总图（4 张独立图）：
%          * 纯 V3.1 细粒度对比图（PSNR / SSIM 各 1 张，8 条曲线，E2 取 3-Seed
%            均值高亮），避免因 LQ 跨度过大压缩模型间 ~0.04 dB 的细微差异；
%          * 含 LQ 输入全景对比图（PSNR / SSIM 各 1 张，8 个 V3.1 模型 + LQ 基线），
%            直观展现相对 1-bit 原始输入约 +2.3 dB 的整体恢复跃升。
%   3. 大对比度跨域（qh4_ql2，Delta Q = 2.0，Test 484 序列）：
%      - 单独成组，生成 3 个模型的单模型图（叠画 qh4_ql2 LQ 基线，共 6 张），
%        以及纯 V3.1 汇总图（2 张）与含 LQ 输入全景汇总图（2 张）。
%   4. 全部 34 张图采用英文学术论文风格（Times New Roman），自动导出 600 dpi
%      PNG、矢量 PDF 与可二次编辑的 MATLAB .fig 文件。
%
% 用法示例：
%   plot_v31_frame_curves();                              % 自动定位仓库根目录
%   plot_v31_frame_curves('G:\VSCODE-G\SAR_Sequence_Restore');
%   plot_v31_frame_curves([], [], true);                  % 同步弹出图窗预览

    %% 1. 路径初始化与运行选项
    if nargin < 1 || isempty(repoRoot)
        repoRoot = resolveRepoRoot();
    end
    resultsRoot = fullfile(repoRoot, 'docs', 'UCAN_exp3', 'results_v3_1');
    if ~isfolder(resultsRoot)
        error('plot_v31_frame_curves:MissingResultsDir', ...
            '未找到结果目录: %s\n请传入正确的仓库根目录 repoRoot。', resultsRoot);
    end

    if nargin < 2 || isempty(outDir)
        outDir = fullfile(repoRoot, 'docs', 'UCAN_exp3', 'figures_v3_1');
    end

    % 默认静默生成 34 张图，避免连续弹出大量窗口卡顿；如需屏幕预览可传入 true
    if nargin < 3 || isempty(showFigures)
        showFigures = false;
    end

    % 创建分类输出目录
    dirMainIndiv = fullfile(outDir, 'main_domain', 'individual');
    dirMainSum   = fullfile(outDir, 'main_domain', 'summary');
    dirQh4Indiv  = fullfile(outDir, 'qh4_ql2', 'individual');
    dirQh4Sum    = fullfile(outDir, 'qh4_ql2', 'summary');
    ensureDirs({dirMainIndiv, dirMainSum, dirQh4Indiv, dirQh4Sum});

    %% 2. 定义主研发域 (qh2p5_ql1p5) 与跨域 (qh4_ql2) 模型及 LQ 基线清单
    % 字段: key(文件名标识), label(英文图例/标题), relPath(相对 results_v3_1 路径),
    %       color(RGB), lineStyle, marker, lineWidth, isHighlight
    mainLqSpec = makeModelSpec('v31_lq_input', ...
        '1-bit Input (LQ)', ...
        fullfile('v31_lq_input_test', 'normal', 'frame_position_summary.csv'), ...
        [0.20, 0.20, 0.20], '--', 'x', 1.8, false);

    mainModels = [
        makeModelSpec('v31_e1_apcalib_s42', ...
            'V3.1-E1-APCalib', ...
            fullfile('v31_e1_apcalib_s42_test', 'normal', 'frame_position_summary.csv'), ...
            [0.00, 0.45, 0.70], '-',  's', 1.6, false)
        makeModelSpec('v31_e2_wdsr_s42', ...
            'V3.1-E2-WDSR (seed=42)', ...
            fullfile('v31_e2_wdsr_s42_test', 'normal', 'frame_position_summary.csv'), ...
            [0.82, 0.12, 0.16], '-',  'o', 2.2, true)
        makeModelSpec('v31_e2_wdsr_s123', ...
            'V3.1-E2-WDSR (seed=123)', ...
            fullfile('v31_e2_wdsr_s123_test', 'normal', 'frame_position_summary.csv'), ...
            [0.82, 0.12, 0.16], '-',  'o', 2.2, true)
        makeModelSpec('v31_e2_wdsr_s2026', ...
            'V3.1-E2-WDSR (seed=2026)', ...
            fullfile('v31_e2_wdsr_s2026_test', 'normal', 'frame_position_summary.csv'), ...
            [0.82, 0.12, 0.16], '-',  'o', 2.2, true)
        makeModelSpec('v31_e3_full_proto_s42', ...
            'V3.1-E3-Full-Proto', ...
            fullfile('v31_e3_full_proto_s42_test', 'normal', 'frame_position_summary.csv'), ...
            [0.00, 0.62, 0.45], '-.', '^', 1.6, false)
        makeModelSpec('v31_abl_bilinear_s42', ...
            'V3.1-Abl-Bilinear', ...
            fullfile('v31_abl_bilinear_s42_test', 'normal', 'frame_position_summary.csv'), ...
            [0.90, 0.55, 0.00], '--', 'd', 1.6, false)
        makeModelSpec('v31_abl_samerow_stepprior_s42', ...
            'V3.1-Abl-SameRow-StepPrior', ...
            fullfile('v31_abl_samerow_stepprior_s42_test', 'normal', 'frame_position_summary.csv'), ...
            [0.58, 0.30, 0.68], '--', 'v', 1.6, false)
        makeModelSpec('v31_l_swt_s42', ...
            'V3.1-L-SWT', ...
            fullfile('v31_l_swt_s42_test', 'normal', 'frame_position_summary.csv'), ...
            [0.35, 0.70, 0.90], ':',  'p', 1.7, false)
        makeModelSpec('v31_l_peakvalley_s42', ...
            'V3.1-L-PeakValley', ...
            fullfile('v31_l_peakvalley_s42_test', 'normal', 'frame_position_summary.csv'), ...
            [0.80, 0.47, 0.65], ':',  'h', 1.7, false)
        makeModelSpec('v31_causal_l1_s42', ...
            'V3.1-Causal-L1', ...
            fullfile('v31_causal_l1_s42_test', 'normal', 'frame_position_summary.csv'), ...
            [0.55, 0.34, 0.14], '-.', '>', 1.6, false)
    ];

    qh4LqSpec = makeModelSpec('qh4_lq_input', ...
        '1-bit Input (LQ)', ...
        fullfile('v31_qh4_ql2', 'lq_input_qh4_ql2', 'frame_position_summary.csv'), ...
        [0.20, 0.20, 0.20], '--', 'x', 1.8, false);

    qh4Models = [
        makeModelSpec('qh4_indomain_a_s42', ...
            'A-qh4-ql2 (In-Domain)', ...
            fullfile('v31_qh4_ql2', 'indomain_a_qh4_ql2_s42', 'frame_position_summary.csv'), ...
            [0.85, 0.50, 0.05], '--', 's', 1.8, false)
        makeModelSpec('qh4_indomain_v31_e2_wdsr_s42', ...
            'V3.1-E2-WDSR (In-Domain)', ...
            fullfile('v31_qh4_ql2', 'indomain_v31_e2_wdsr_qh4_ql2_s42', 'normal', 'frame_position_summary.csv'), ...
            [0.00, 0.45, 0.70], '-.', '^', 2.0, false)
        makeModelSpec('qh4_zeroshot_v31_e2_wdsr_s42', ...
            'V3.1-E2-WDSR (Zero-Shot)', ...
            fullfile('v31_qh4_ql2', 'zeroshot_v31_e2_wdsr_s42', 'frame_position_summary.csv'), ...
            [0.82, 0.12, 0.16], '-',  'o', 2.2, true)
    ];

    %% 3. 加载全部 CSV 原始指标并输出控制台核对摘要
    fprintf('\n================ UCAN-APWR v3.1 Frame Metrics Summary ================\n');
    fprintf('%-28s | %9s | %9s | %8s | %8s\n', ...
        'Model', '9F PSNR', 'F4 PSNR', '9F SSIM', 'F4 SSIM');
    fprintf('%s\n', repmat('-', 1, 74));

    mainLqData = loadModelGroup(resultsRoot, mainLqSpec);
    mainData   = loadModelGroup(resultsRoot, mainModels);
    qh4LqData  = loadModelGroup(resultsRoot, qh4LqSpec);
    qh4Data    = loadModelGroup(resultsRoot, qh4Models);

    % 计算主研发域 V3.1-E2-WDSR 的 3-Seed (42 / 123 / 2026) 逐帧均值用于汇总图
    idxS42   = find(strcmp({mainData.key}, 'v31_e2_wdsr_s42'), 1);
    idxS123  = find(strcmp({mainData.key}, 'v31_e2_wdsr_s123'), 1);
    idxS2026 = find(strcmp({mainData.key}, 'v31_e2_wdsr_s2026'), 1);

    e2ThreeSeed = mainData(idxS42);
    e2ThreeSeed.key   = 'v31_e2_wdsr_3seed_mean';
    e2ThreeSeed.label = 'V3.1-E2-WDSR (3-Seed Mean)';
    e2ThreeSeed.psnr  = mean([mainData(idxS42).psnr; mainData(idxS123).psnr; mainData(idxS2026).psnr], 1);
    e2ThreeSeed.ssim  = mean([mainData(idxS42).ssim; mainData(idxS123).ssim; mainData(idxS2026).ssim], 1);
    e2ThreeSeed.lineWidth   = 2.3;
    e2ThreeSeed.isHighlight = true;

    fprintf('%-28s | %9.4f | %9.4f | %8.4f | %8.4f\n', ...
        e2ThreeSeed.label, mean(e2ThreeSeed.psnr), e2ThreeSeed.psnr(5), ...
        mean(e2ThreeSeed.ssim), e2ThreeSeed.ssim(5));
    fprintf('%s\n\n', repmat('=', 1, 74));

    % 构造主研发域汇总曲线集合（8 个主域方案，E2 放首位作为图例首项）
    summaryKeys = {
        'v31_e1_apcalib_s42'
        'v31_e3_full_proto_s42'
        'v31_abl_bilinear_s42'
        'v31_abl_samerow_stepprior_s42'
        'v31_l_swt_s42'
        'v31_l_peakvalley_s42'
        'v31_causal_l1_s42'
    };
    mainSummaryData = e2ThreeSeed;
    for k = 1:numel(summaryKeys)
        idx = find(strcmp({mainData.key}, summaryKeys{k}), 1);
        mainSummaryData(end + 1) = mainData(idx); %#ok<AGROW>
    end
    mainSummaryWithLq = [mainSummaryData, mainLqData];

    %% 4. 绘制主研发域单模型图（10 模型 x 2 指标 = 20 张独立图，均叠画 LQ 基线）
    fprintf('正在生成主研发域单模型曲线图 (%d 个模型 x 2 指标，含 LQ 基线)...\n', numel(mainData));
    for i = 1:numel(mainData)
        m = mainData(i);
        plotSingleModelCurve(m, mainLqData, 'psnr', dirMainIndiv, showFigures);
        plotSingleModelCurve(m, mainLqData, 'ssim', dirMainIndiv, showFigures);
    end

    %% 5. 绘制主研发域汇总图（纯 V3.1 细粒度版 2 张 + 含 LQ 全景版 2 张）
    fprintf('正在生成主研发域汇总曲线图 (纯 V3.1 版 + 含 LQ 基线全景版)...\n');
    plotSummaryCurves(mainSummaryData, 'psnr', ...
        'UCAN-APWR v3.1 Frame-wise PSNR Comparison (Main Domain)', ...
        fullfile(dirMainSum, 'summary_main_v31_psnr'), 2, showFigures);
    plotSummaryCurves(mainSummaryData, 'ssim', ...
        'UCAN-APWR v3.1 Frame-wise SSIM Comparison (Main Domain)', ...
        fullfile(dirMainSum, 'summary_main_v31_ssim'), 2, showFigures);

    plotSummaryCurves(mainSummaryWithLq, 'psnr', ...
        'UCAN-APWR v3.1 vs. 1-bit Input PSNR Comparison (Main Domain)', ...
        fullfile(dirMainSum, 'summary_main_v31_with_lq_psnr'), 2, showFigures);
    plotSummaryCurves(mainSummaryWithLq, 'ssim', ...
        'UCAN-APWR v3.1 vs. 1-bit Input SSIM Comparison (Main Domain)', ...
        fullfile(dirMainSum, 'summary_main_v31_with_lq_ssim'), 2, showFigures);

    %% 6. 绘制大对比度跨域 (qh4_ql2) 单模型图与汇总图
    fprintf('正在生成 qh4_ql2 跨域单模型图 (%d 个模型 x 2 指标，含 LQ 基线) 与汇总图...\n', numel(qh4Data));
    for i = 1:numel(qh4Data)
        m = qh4Data(i);
        plotSingleModelCurve(m, qh4LqData, 'psnr', dirQh4Indiv, showFigures);
        plotSingleModelCurve(m, qh4LqData, 'ssim', dirQh4Indiv, showFigures);
    end

    % 汇总图把高亮模型放首位，LQ 基线放末位
    qh4SummaryData   = [qh4Data(3), qh4Data(2), qh4Data(1)];
    qh4SummaryWithLq = [qh4SummaryData, qh4LqData];

    plotSummaryCurves(qh4SummaryData, 'psnr', ...
        'UCAN-APWR v3.1 Frame-wise PSNR Comparison (qh4_ql2 Domain)', ...
        fullfile(dirQh4Sum, 'summary_qh4_ql2_v31_psnr'), 1, showFigures);
    plotSummaryCurves(qh4SummaryData, 'ssim', ...
        'UCAN-APWR v3.1 Frame-wise SSIM Comparison (qh4_ql2 Domain)', ...
        fullfile(dirQh4Sum, 'summary_qh4_ql2_v31_ssim'), 1, showFigures);

    plotSummaryCurves(qh4SummaryWithLq, 'psnr', ...
        'UCAN-APWR v3.1 vs. 1-bit Input PSNR Comparison (qh4_ql2 Domain)', ...
        fullfile(dirQh4Sum, 'summary_qh4_ql2_v31_with_lq_psnr'), 2, showFigures);
    plotSummaryCurves(qh4SummaryWithLq, 'ssim', ...
        'UCAN-APWR v3.1 vs. 1-bit Input SSIM Comparison (qh4_ql2 Domain)', ...
        fullfile(dirQh4Sum, 'summary_qh4_ql2_v31_with_lq_ssim'), 2, showFigures);

    fprintf('全部 34 张图表（PNG 600dpi / PDF 矢量 / .fig）已导出至:\n  %s\n', outDir);
end


%% =========================================================================
%  辅助函数区
% =========================================================================

function repoRoot = resolveRepoRoot()
% 根据当前脚本路径向上定位仓库根目录；若在命令行直接粘贴运行则退回 pwd
    thisFile = mfilename('fullpath');
    if ~isempty(thisFile)
        scriptDir = fileparts(thisFile);
        repoRoot  = fileparts(fileparts(scriptDir));
    else
        repoRoot = pwd;
    end
end

function ensureDirs(dirList)
    for i = 1:numel(dirList)
        if ~isfolder(dirList{i})
            mkdir(dirList{i});
        end
    end
end

function s = makeModelSpec(key, label, relPath, color, lineStyle, marker, lineWidth, isHighlight)
    s = struct( ...
        'key',         key, ...
        'label',       label, ...
        'relPath',     relPath, ...
        'color',       color, ...
        'lineStyle',   lineStyle, ...
        'marker',      marker, ...
        'lineWidth',   lineWidth, ...
        'isHighlight', isHighlight, ...
        'frames',      0:8, ...
        'psnr',        zeros(1, 9), ...
        'ssim',        zeros(1, 9));
end

function dataList = loadModelGroup(resultsRoot, specList)
% 读取组内全部模型的 frame_position_summary.csv 并严格校验 0-8 帧顺序
    dataList = specList;
    for i = 1:numel(specList)
        csvPath = fullfile(resultsRoot, specList(i).relPath);
        if ~isfile(csvPath)
            error('plot_v31_frame_curves:MissingCSV', '缺少结果文件: %s', csvPath);
        end
        T = readtable(csvPath, 'TextType', 'string');
        [~, order] = sort(T.frame_idx);
        T = T(order, :);

        frames = double(T.frame_idx(:))';
        if ~isequal(frames, 0:8)
            error('plot_v31_frame_curves:InvalidFrames', ...
                '文件 %s 的 frame_idx 不是完整的 0:8。', csvPath);
        end

        dataList(i).frames = frames;
        dataList(i).psnr   = double(T.raw_psnr_mean(:))';
        dataList(i).ssim   = double(T.raw_ssim_mean(:))';

        fprintf('%-28s | %9.4f | %9.4f | %8.4f | %8.4f\n', ...
            dataList(i).label, mean(dataList(i).psnr), dataList(i).psnr(5), ...
            mean(dataList(i).ssim), dataList(i).ssim(5));
    end
end

function plotSingleModelCurve(m, lqBase, metricType, outDir, showFigures)
% 绘制单个模型的独立 PSNR 或 SSIM 曲线，同时叠加 1-bit Input (LQ) 基线与逐点数值标注
    if strcmpi(metricType, 'psnr')
        yModel   = m.psnr;
        yLq      = lqBase.psnr;
        yLabel   = 'PSNR (dB)';
        valFmt   = '%.2f';
        titleStr = sprintf('%s vs. 1-bit Input - Frame-wise PSNR', m.label);
        outBase  = fullfile(outDir, sprintf('%s_psnr', m.key));
    else
        yModel   = m.ssim;
        yLq      = lqBase.ssim;
        yLabel   = 'SSIM';
        valFmt   = '%.4f';
        titleStr = sprintf('%s vs. 1-bit Input - Frame-wise SSIM', m.label);
        outBase  = fullfile(outDir, sprintf('%s_ssim', m.key));
    end

    visFlag = 'off';
    if showFigures
        visFlag = 'on';
    end

    % 16 cm x 11 cm 适合单栏/双栏论文插图与 PPT 直接嵌入
    fig = figure('Visible', visFlag, 'Color', 'w', ...
        'Units', 'centimeters', 'Position', [2, 2, 16, 11]);
    ax = axes(fig);
    hold(ax, 'on');

    % 先画底层 1-bit LQ 输入基线，再画上层恢复模型曲线
    hLq = plot(ax, lqBase.frames, yLq, ...
        'Color',           lqBase.color, ...
        'LineStyle',       lqBase.lineStyle, ...
        'LineWidth',       lqBase.lineWidth, ...
        'Marker',          lqBase.marker, ...
        'MarkerSize',      6.5, ...
        'MarkerEdgeColor', lqBase.color);

    hModel = plot(ax, m.frames, yModel, ...
        'Color',           m.color, ...
        'LineStyle',       '-', ...
        'LineWidth',       2.1, ...
        'Marker',          m.marker, ...
        'MarkerSize',      7.0, ...
        'MarkerEdgeColor', m.color, ...
        'MarkerFaceColor', m.color);

    % 统一根据双曲线包络扩展纵轴，为上下数值标注与顶部图例留足无遮挡空间
    yMin  = min([yModel, yLq]);
    yMax  = max([yModel, yLq]);
    ySpan = max(yMax - yMin, 1e-4);
    ylim(ax, [yMin - 0.14 * ySpan, yMax + 0.24 * ySpan]);
    xlim(ax, [-0.45, 8.45]);

    % 数值标注：恢复模型统一标于点上方（F4 标于下方避免压线），LQ 统一标于点下方
    for idx = 1:numel(m.frames)
        xPos = m.frames(idx);

        yPosM = yModel(idx);
        if xPos == 4
            yTextM = yPosM - 0.032 * ySpan;
            vAlignM = 'top';
        else
            yTextM = yPosM + 0.028 * ySpan;
            vAlignM = 'bottom';
        end
        text(ax, xPos, yTextM, sprintf(valFmt, yPosM), ...
            'FontName',            'Times New Roman', ...
            'FontSize',            9.0, ...
            'Color',               [0.10, 0.10, 0.10], ...
            'HorizontalAlignment', 'center', ...
            'VerticalAlignment',   vAlignM, ...
            'Interpreter',         'none');

        yPosL = yLq(idx);
        text(ax, xPos, yPosL - 0.032 * ySpan, sprintf(valFmt, yPosL), ...
            'FontName',            'Times New Roman', ...
            'FontSize',            8.5, ...
            'Color',               [0.35, 0.35, 0.35], ...
            'HorizontalAlignment', 'center', ...
            'VerticalAlignment',   'top', ...
            'Interpreter',         'none');
    end

    applyAcademicAxesStyle(ax, yLabel, titleStr, metricType);

    lgd = legend(ax, [hModel, hLq], {m.label, lqBase.label}, ...
        'Location',    'north', ...
        'NumColumns',  2, ...
        'FontName',    'Times New Roman', ...
        'FontSize',    9.5, ...
        'Interpreter', 'none', ...
        'Box',         'on');
    lgd.Color     = [1, 1, 1];
    lgd.EdgeColor = [0.75, 0.75, 0.75];

    saveFigureAll(fig, outBase);

    if ~showFigures
        close(fig);
    end
end

function plotSummaryCurves(modelList, metricType, titleStr, outBase, legendCols, showFigures)
% 绘制同域多模型汇总对比曲线（纯净主坐标轴，无 inset；高亮模型置顶绘制）
    if strcmpi(metricType, 'psnr')
        yLabel = 'PSNR (dB)';
    else
        yLabel = 'SSIM';
    end

    visFlag = 'off';
    if showFigures
        visFlag = 'on';
    end

    fig = figure('Visible', visFlag, 'Color', 'w', ...
        'Units', 'centimeters', 'Position', [2, 2, 18, 12]);
    ax = axes(fig);
    hold(ax, 'on');

    nModels = numel(modelList);
    handles = gobjects(nModels, 1);
    labels  = cell(nModels, 1);

    % 先绘制非高亮曲线，最后绘制高亮主力模型以确保视觉不被遮挡
    drawOrder = [find(~[modelList.isHighlight]), find([modelList.isHighlight])];
    allY = [];

    for k = 1:nModels
        idx = drawOrder(k);
        m   = modelList(idx);
        if strcmpi(metricType, 'psnr')
            yVals = m.psnr;
        else
            yVals = m.ssim;
        end
        allY = [allY, yVals]; %#ok<AGROW>

        if m.isHighlight
            faceColor  = m.color;
            markerSize = 7.0;
        elseif strcmp(m.marker, 'x') || strcmp(m.marker, '+') || strcmp(m.marker, '*')
            faceColor  = 'none';
            markerSize = 6.5;
        else
            faceColor  = 'w';
            markerSize = 6.0;
        end

        handles(idx) = plot(ax, m.frames, yVals, ...
            'Color',           m.color, ...
            'LineStyle',       m.lineStyle, ...
            'LineWidth',       m.lineWidth, ...
            'Marker',          m.marker, ...
            'MarkerSize',      markerSize, ...
            'MarkerEdgeColor', m.color, ...
            'MarkerFaceColor', faceColor);
        labels{idx} = m.label;
    end

    % 利用 V 型曲线上方空白区放置图例，并按图例行数自适应顶部裕量
    yMin  = min(allY);
    yMax  = max(allY);
    ySpan = max(yMax - yMin, 1e-4);
    nLegendRows = ceil(nModels / max(legendCols, 1));
    topPad = max(0.28, 0.095 * nLegendRows + 0.06) * ySpan;
    ylim(ax, [yMin - 0.10 * ySpan, yMax + topPad]);
    xlim(ax, [-0.35, 8.35]);

    applyAcademicAxesStyle(ax, yLabel, titleStr, metricType);

    lgd = legend(ax, handles, labels, ...
        'Location',    'north', ...
        'NumColumns',  legendCols, ...
        'FontName',    'Times New Roman', ...
        'FontSize',    9.5, ...
        'Interpreter', 'none', ...
        'Box',         'on');
    lgd.Color     = [1, 1, 1];
    lgd.EdgeColor = [0.75, 0.75, 0.75];

    saveFigureAll(fig, outBase);

    if ~showFigures
        close(fig);
    end
end

function applyAcademicAxesStyle(ax, yLabel, titleStr, metricType)
% 统一英文学术论文坐标轴样式（Times New Roman、刻度 0-8、精细虚线网格）
    set(ax, ...
        'FontName',      'Times New Roman', ...
        'FontSize',      11, ...
        'LineWidth',     1.0, ...
        'Box',           'on', ...
        'TickDir',       'in', ...
        'XTick',         0:8, ...
        'XMinorTick',    'off', ...
        'YMinorTick',    'on', ...
        'GridLineStyle', '--', ...
        'GridAlpha',     0.25, ...
        'XColor',        [0.15, 0.15, 0.15], ...
        'YColor',        [0.15, 0.15, 0.15]);

    grid(ax, 'on');
    xlabel(ax, 'Frame Index', 'FontName', 'Times New Roman', 'FontSize', 12, 'FontWeight', 'bold');
    ylabel(ax, yLabel,        'FontName', 'Times New Roman', 'FontSize', 12, 'FontWeight', 'bold');
    title(ax,  titleStr,      'FontName', 'Times New Roman', 'FontSize', 12.5, 'FontWeight', 'bold', ...
        'Interpreter', 'none');

    if strcmpi(metricType, 'psnr')
        ytickformat(ax, '%.2f');
    else
        ytickformat(ax, '%.3f');
    end
end

function saveFigureAll(fig, outBase)
% 同步导出 600 dpi PNG、矢量 PDF 与 MATLAB .fig（兼容 R2020a+ 及旧版 MATLAB）
    pngPath = [outBase, '.png'];
    pdfPath = [outBase, '.pdf'];
    figPath = [outBase, '.fig'];

    if exist('exportgraphics', 'file') == 2
        exportgraphics(fig, pngPath, 'Resolution', 600);
        exportgraphics(fig, pdfPath, 'ContentType', 'vector');
    else
        % 兼容 R2020a 之前版本：同步纸张尺寸与图窗尺寸以防 PDF 裁切
        set(fig, 'PaperPositionMode', 'auto');
        figPos = get(fig, 'Position');
        set(fig, 'PaperUnits', 'centimeters', 'PaperSize', [figPos(3), figPos(4)]);
        print(fig, pngPath, '-dpng', '-r600');
        print(fig, pdfPath, '-dpdf', '-painters');
    end

    savefig(fig, figPath);
end
