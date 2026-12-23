# `33×128×128` UCAN-V3.1 渐进解冻消融与三组全矩阵自动化实验设计指导书（RTX 4090 × 2）

> **文档版本**：v2.0（面向 Antigravity Goal Mode 全自动闭环执行）  
> **适用分支**：`feat/33_step32_128`（严禁使用 `git worktree`，全部在当前工作区推进，保持对旧 `9×512×512` 与原 `33_step32_128` 配置 100% 向后兼容）  
> **目标硬件**：`2 × NVIDIA GeForce RTX 4090 (24 GB)`（默认绑定同 NUMA 1 的 `CUDA_VISIBLE_DEVICES=2,3`，严禁触碰他人在用的 `GPU0` 或占满全部 4 卡）  
> **前序依据**：[Define.md](../Define.md)、[V31_Retrain_Plan_Guide.md](../33_step32_128/V31_Retrain_Plan_Guide.md)、[eval_report_groupA.md](../33_step32_128/eval_groupA/eval_report_groupA.md)、[eval_summary_all.json](../33_step32_128/eval_groupA/eval_summary_all.json)

---

## 0. 核心研究目标、定量验收口径与隔离规范

### 0.1 问题定义与双层定量验收口径

面向固定参数无人机条带式单比特 SAR（33 帧 × `128×128`，滑窗步长 `8 px`，逻辑画布 `384 px`，三段 H-L-H 物理区间 `[0,128) / [128,256) / [256,384)`，有效合成孔径 `150 px`），核心命题为：

> **在相同平均量化采样率下（Group A `avg Q=2.0`、Group B `avg Q=2.5`、Group C `avg Q=3.0`），混合非均匀 H-L-H 采样结合 `UCAN-V3.1 (V31_E2_WDSR)` 跨帧序列恢复，可将低采样核心区 `L_core (F12..20) / F16` 的恢复质量推升至追平并反超同平均采样率的均匀单帧恢复基线（`01_A_init` 与带孔径先验的 `02_V5_Single`），同时显著收窄物理地面带 `H_band - L_band` 落差、保持强纯跨帧因果贡献，并使同架构跨数据集 PSNR/SSIM Gap Closure 全面转正。**

为避免 Group A 首轮报告中帧级 `V_depth` 受边界拱形偏置干扰的盲区，本轮全部阶段**强制同时考核以下五项核心验收口径（独立测试集 `city1_histeq`，396 序列 / 13,068 帧）**：

| 维度 | 核心指标 | Group A (`qh2p5_ql1p5`) 初版基线 (`04_V31` 冻结 1k) | 本轮 `V31_v2_Best` 验收门禁（Group A 标杆） | 统计说明 |
|---|---|---|---|---|
| **1. 反超均匀单帧基线（主口径）** | `L_core` / `F16` / `Mean-33` PSNR | `30.81 / 30.79 / 30.80 dB`（略落后 `q2 V5_Single` `30.99 dB`） | **反超同源 `q2 01_A_init` 与 `q2 02_V5_Single`**（目标 `Mean ≥ 31.15`, `L_core ≥ 31.05`, `F16 ≥ 31.02 dB`） | 同步比较同源 4090 新训的 `q2 01_A_init` 与 `q2 02_V5_Single` |
| **2. 专治 SSIM V 谷** | `L_core` / `F16` SSIM & 物理带 `gH - gL` SSIM | `F16 SSIM = 0.9325`；物理 `gH - gL = +0.0085` | **`F16 SSIM ≥ 0.9360`**（较初版 `+0.0035+`）；物理 `gH - gL` SSIM 较 `00_LQ (+0.0123)` 压降 **≥ 45%** | 严盯物理地面 12 条带 `[0,128)∪[256,384)` vs `[128,256)` |
| **3. 物理地面带均衡（去伪平谷）** | 物理 12 条带 `gH_band - gL_band` PSNR | `+0.1407 dB`（与 `00_LQ +0.1482 dB` 基本持平） | 物理 `gH_band - gL_band` 显著小于 `02_V5_Single (+0.445 dB)`，且 **`L_band` 较同源 `A_init` 净增益 ≥ +0.70 dB** | 绝不单独用帧级 `V_depth` 宣称平谷 |
| **4. 同架构跨数据集 Gap Closure** | `HLH V31` vs `FixedQ V31` 在 `L_core / F16` 的 Gap Closure | PSNR `-41.4% / -38.7%`（负值）；SSIM `+33.6%` | **PSNR Gap Closure 由负转正（> 0%，目标 ≥ +15%）**，**SSIM Gap Closure ≥ +45%** | 衡量混合采样相对均匀采样的差距收窄率 |
| **5. 真实跨帧因果性 & 一致性** | `isolate_F16` 纯跨帧增益 & 重叠 `MAD` | `iso_F16 = +0.4798 dB`, `MAD = 1.24` | **`iso_F16 ≥ +0.35 dB`**（防解冻骨干吞噬跨帧分支），**`MAD ≤ 1.30`**，序列级胜率 **≥ 75%** | 保证性能跃升由“底座重校准 + 跨帧补全”共同驱动 |

> **向 Group B (`avg Q=2.5`: `qh3_ql2` vs `q2p5`) 与 Group C (`avg Q=3.0`: `qh4_ql2` vs `q3`) 推广时的统一验收原则**：均以同源训练的对应均匀单帧基线（`01_A_init` / `02_V5_Single`）和同源均匀 `V31_v2_Best` 为锚点，满足上述 5 维检验框架。

### 0.2 资源、文件与路径完全隔离规范

为确保与旧 `9×512×512` 实验及原 `33_step32_128` 产物 100% 隔离、支持中断自动续跑（`--auto_resume`），本计划使用全新独立命名空间：

| 资产类别 | 本轮 v2 独立路径 / 命名规范 | 说明 |
|---|---|---|
| 文档与实验台账目录 | `docs/33_step32_128_v2/` | 本指导书、划分 manifest、4090 显存探针 JSON、评测结果与实时 `progress_report.md` |
| 空间无重叠划分文件 | `docs/33_step32_128_v2/splits/{train_sub,val_id,val_ood,test,buffer_excluded}.txt` | `val_id` 与 `train_sub` 严格间隔 600 px（> 512 px 帧高），`test`（`city1_histeq`）绝对零泄露 |
| 数据集零解码缓存（主） | `/dev/shm/sar33_npy_cache/` | 7 个连续 uint8 `.npy`（总 11.63 GiB，占 439 GiB 空闲 tmpfs 的 2.6%）+ `index.json` |
| 数据集零解码缓存（NVMe 备） | `/var/tmp/cjz_sar33_npy_cache/` | 位于 393 GiB 空闲 NVMe `/` 分区，防止宿主机重启丢失 `/dev/shm`；**严禁向 97% 满的 `/data` 解压小文件** |
| YAML 配置目录 | `options/SAR/33_step32_128_v2/` | 按 `ablation_qh2p5/` 与 6 个数据集子目录分放，DDP 端口锁定 `29800–29899` |
| 实验输出目录 | `experiments/sar33v2_*` | 与历史 `experiments/33_step32_128_*` 零冲突 |
| 默认 GPU 分配 | `CUDA_VISIBLE_DEVICES=2,3`（2× RTX 4090） | 同属 NUMA node 1（`NODE` 直连），避让 `GPU0` 存量作业；任何 GPU 任务启动前必须先 `nvidia-smi` 校验两张卡空闲 |

---

## 1. 深度原理分析：瓶颈溯源与架构/训练/验证联合改造

### 1.1 为何“渐进解冻 `A_init`”是当前最高杠杆的突破点？

核查 [ucan_sequence_arch.py](file:///data/cjz/SAR_Sequence_Restore/basicsr/archs/ucan_sequence_arch.py#L134-L144) 与初版 `qh2p5_ql1p5/04_V31_E2_WDSR_s42.yml` 可确认三个关键事实：

1. **初版“冻结编码器”实际锁死了全部 `0.684M` 编解码骨干**：当 `freeze_encoder_forever: true` 且 `dec_adapt_opt.enabled: false, tune_tail_conv: false` 时，不仅锁死了编码端 `conv_first → patch_embed → RG1 → RG2`，还同时锁死了解码端 `RG3 → RG4 → norm → conv_after_body → conv_last`。仅夹在中间的 `Stage 1 (0.179M) + Stage 2 (0.200M)` 共 `0.379M` 参数可训。
2. **`01_A_init` 在混合采样上存在严重“无孔径盲区”**：`UCAN` 单帧底座不含任何孔径位置先验，无法区分混在训练集中的 `QH=2.5` 与 `QL=1.5` 两种量化分布（且 JointHL 全局分位归一化带来了两端约 `-0.265 dB` 的基准偏移），导致其在 `qh2p5_ql1p5` 上连高采样锚区 `H_anc` 都比 `q2 01_A_init` 暴跌 **`-0.5847 dB`**（`30.3068 vs 30.8915 dB`），而带 `AP-AdaLN` 孔径先验的 `02_V5_Single` 在 `H_anc` 反超 `q2` 达 `+0.0554 dB`（`31.0402 dB`）。
3. **骨干锁死双重压制了上限**：
   - **解码端被锁死**：无法适配经 `Stage 1` 频空校准 + `Stage 2` 小波稀疏检索融合后的新特征分布；
   - **编码端被锁死**：既卡死了两端 `QH=2.5` 锚区天花板，又让输入 `Stage 2 WDSR` `H-Bank` 的参考特征本身带偏（参考源被污染，跨帧补全天花板同步受限）。

**为什么采用“渐进两级解冻（先解码端半解冻 → 再全骨干解冻）+ 冻结热身 + 骨干学习率线性爬坡”，而不是直接从零训或 iter 0 无保护同 LR 全解冻？**
- **不从零训**：33 帧序列骨干全解冻每步开销大，冷启动期 `H-Bank` 全是随机噪声会导致 `Stage 2` Top-K 路由塌缩；
- **不 iter 0 同 LR 全放开**：零初始化的 `Stage 1/2` 早期梯度噪声会冲坏预训练 `A_init`，或使骨干单帧容量过快吞噬跨帧检索分支（导致 `iso_F16` 暴跌）；
- **两级解冻的干净科学归因**：
  - **Level 1（仅解冻解码端 `RG3+RG4+norm+tail`，编码端保持 `no_grad`）**：代码在 [ucan_sequence_arch.py](file:///data/cjz/SAR_Sequence_Restore/basicsr/archs/ucan_sequence_arch.py#L244-L266) 已天然支持编码端走 `torch.no_grad()`，**吞吐比全解冻高 54%（`0.50 vs 0.38 seq/s`）且可开到 `bs=8/卡`**，专门衡量“只解放解码适配”能带来多少增益；
  - **Level 2（全骨干解冻 `RG1–RG4`）**：前 `freeze_backbone_iters=300` 步保持骨干梯度清零（DDP `static_graph` 安全）让 `Stage 1/2` 稳定起势，随后在 `backbone_warmup_iters=300` 步内将骨干学习率从 `0` 线性爬坡至低学习率 `backbone_lr=2.0e-5`（主序列模块 `lr=1.5e-4` 的 `1/7.5`），既释放 `H_anc` 与 `H-Bank` 纯净度上限，又彻底避免解冻瞬间 LR 阶跃冲击。

### 1.2 复合损失设计：专治 `L_core` SSIM V 谷并规避三处历史坑

初版 `04_V31` 在 `qh2p5_ql1p5` 上仅用 `Charbonnier (1.0) + 2.0×MSE + 0.05×DirOverlap`，像素能量均方误差虽把浅 PSNR 谷拉平，但在高频散射纹理与局部结构相关性（SSIM）上仍残留 `+0.0085` 的物理地面带落差。本轮 **Exp-3** 引入正交复合损失：

$$\mathcal{L}_{\text{v2}} = \mathcal{L}_{\text{ap-Charb}}(\hat{Y}, Y) + 2.0 \cdot \mathcal{L}_{\text{ap-MSE}}(\hat{Y}, Y) + 0.05 \cdot \mathcal{L}_{\text{DirOverlap}}(\hat{Y}) + 0.08 \cdot \mathcal{L}_{\text{ap-SSIM}}(\hat{Y}, Y) + 0.018 \cdot \mathcal{L}_{\text{ap-SWT-HF}}(\hat{Y}, Y)$$

**设计机理与避坑核查（已逐行核对源码）：**
1. **使用注册类 [SSIMLoss](file:///data/cjz/SAR_Sequence_Restore/basicsr/losses/structural_loss.py#L129-L209) 而非内置 `_compute_ssim_loss`**：
   - `ucan_sequence_model.py` 内置 `ssim_loss_weight` 采用无 padding 卷积（图幅由 128 缩至 118）且仅按帧级 `f4_frame_weight` 加权，无法利用像素列级孔径权重 `1 - q_ap`；
   - `LOSS_REGISTRY` 已原生注册的 `SSIMLoss` 采用 reflect padding 保持全分辨率 `128×128`，且支持 `use_spatial_weight: true`，能直接将 SSIM 梯度聚焦到 `L_core` 低采样列（同时保持 `ssim_loss_weight: 0.0` 避免重复计算）。
2. **去直流 2 级 `Haar SWTLoss`（[wavelet_loss.py](file:///data/cjz/SAR_Sequence_Restore/basicsr/losses/wavelet_loss.py#L59-L173)）**：
   - 设 `loss_weight_ll: 0.0`、`lh/hl/hh: 1.0`、`levels: 2`、`use_spatial_weight: true`，与 `Stage 2 WDSR` 内部的 2D Haar 小波域严格同构，只强化高频散射边缘与点目标纹理，绝不干扰低频直流辐射均值。
3. **严格避开原指导书中的 3 处配置坑**：
   - **坑 A（已修正）**：[DirectionalOverlapLoss](file:///data/cjz/SAR_Sequence_Restore/basicsr/losses/sar_loss.py#L202-L331) 在全部 **HLH 混合采样数据集**（`qh2p5_ql1p5` / `qh3_ql2` / `qh4_ql2`）上**严禁**设 `symmetric: true`，必须严格保持 **`symmetric: false`**（高质量侧 `detach` 单向蒸馏低质量侧）；仅在 **均匀固定 Q 数据集**（`q2` / `q2p5` / `q3`）上设 `symmetric: true`。
   - **坑 B（已修正）**：初版 `qh2p5_ql1p5` 本来就已经启用 `l_region_weight: 1.5, f4_frame_weight: 1.25`，本轮只做温和微调（Exp-1/2 维持 `1.5 / 1.25`，Exp-3 微调至 `1.6 / 1.25`；均匀固定 Q 严格维持 `1.0 / 1.0`），避免过度加权压低 `H_anc`。
   - **坑 C（已修正）**：`checkpoint_rg_pair: true` 在 `train_frame_chunk_size=11 < B×33` 时实际不会进入 `_run_rg_pair` 分支，属于空操作；显存由实测探针精确锁定 `batch_size_per_gpu` 与 `train_frame_chunk_size=11` 控制。

### 1.3 根治 `sar_figure` Val/Test 域偏移选优陷阱：严格无重叠双轨验证体系

核查 [eval_summary_all.json](file:///data/cjz/SAR_Sequence_Restore/docs/33_step32_128/eval_groupA/eval_summary_all.json) 暴露的严重漏洞：
- 原验证集 `sar_figure`（225 序列）基线 LQ PSNR 仅 `~23.7 dB`（SSIM `0.787`），与训练集及独立测试集 `city1_histeq`（LQ `~27.8 dB`, SSIM `0.907`）存在 `> 4 dB` 域偏移；
- 在 `sar_figure` 上，测试集大涨 `+0.57 dB` 的 `04_V31` 与 `+0.59 dB` 的 `02_V5_Single` 反而均**低于** `01_A_init`（`-0.03 dB` 与 `-0.34 dB`），导致自动选优把 `04_V31` 早早卡死在 `1k` checkpoint 并删光了后续权重。

**本轮零泄露无重叠双轨验证设计（已核实 `train.txt` 空间坐标步长）：**
实测 `docs/33_step32_128/splits/train.txt` 5 个场景的原始切片网格发现：
- 距离向步长 **`r_step = 300 px`**，但单帧原始高度为 **`512 px`**（相邻两行垂直重叠 `212 px`）；
- 方位向步长 **`c_step = 480 px`**，但 33 帧序列逻辑宽度为 **`1,536 px`**（相邻列水平重叠 `1,056 px`）。
- **结论**：绝不能随机划分 `val_id`，而必须沿距离向（`rstart`）整行切分并在 `train_sub` 与 `val_id` 之间**强制丢弃 1 行缓冲区（buffer row）**——因为 `2 × 300 = 600 px > 512 px`，可从数学上严格保证 `train_sub` 与 `val_id` 之间存在 **`88 px` 物理安全间隙、0 像素重叠**！

| 场景名 | 总行数 × 列数 | `train_sub` 行数（序列数） | `buffer` 隔离行（丢弃） | `val_id` 末尾行数（序列数） | 物理间距校验 |
|---|---:|---:|---:|---:|---|
| `bangkok` | 16 × 34 | 前 13 行（442） | 第 14 行（34） | 末 2 行（68） | `600 > 512 px`（0 重叠） |
| `city2_histeq` | 22 × 18 | 前 19 行（342） | 第 20 行（18） | 末 2 行（36） | `600 > 512 px`（0 重叠） |
| `filed` | 29 × 19 | 前 25 行（475） | 第 26 行（19） | 末 3 行（57） | `600 > 512 px`（0 重叠） |
| `port` | 23 × 29 | 前 20 行（580） | 第 21 行（29） | 末 2 行（58） | `600 > 512 px`（0 重叠） |
| `suburb` | 18 × 29 | 前 15 行（435） | 第 16 行（29） | 末 2 行（58） | `600 > 512 px`（0 重叠） |
| **合计** | **2,680 序列** | **`2,274` 序列（84.85% / 75,042 帧）** | **`129` 序列（4.81%）** | **`277` 序列（10.34% / 9,141 帧）** | **100% 像素隔离** |

- **双轨验证与零泄露铁律**：
  1. `01_A_init`、`02_V5_Single` 与全部 `V31` 模型**统一仅在 `train_sub.txt`（2,274 序列）上训练**，确保 `val_id`（277 序列）对底座和序列模型均 100% 未见；
  2. 训练验证同时挂载 `datasets.val_id`（同分布 5 场景无重叠验证，**主选优依据**）与 `datasets.val_ood`（`sar_figure`，225 序列，**跨域鲁棒性副监控**）；
  3. **`test.txt`（`city1_histeq`，396 序列）在整个训练与调参阶段绝对封存**，仅用于阶段完成后的统一客观评测；
  4. **彻底取消训练后删除 `.pth` 权重的危险操作**：`V31` 单个 `net_g_*.pth` 仅 ~8.5 MB，保留全部周期 `.pth`（仅清理占空间的 `training_states/*.state`），并在 `val_id` 上自动生成 `net_g_best_psnr.pth`、`net_g_best_ssim.pth`、`net_g_best_lcore.pth` 三个软链。

---

## 2. RTX 4090 × 2 训练 Infra 深度优化与数据集零解码方案

### 2.1 本机硬件审计与数据集加载最优解

实测本机硬件环境：
- **CPU / 内存**：64 核 Intel Xeon Gold 6326 @ 2.90 GHz，**881 GiB 物理内存（835 GiB 空闲）**，**`/dev/shm` tmpfs 空闲 439 GiB**；
- **存储差异**：`/` 为 4TB NVMe SSD（空闲 393 GiB）；**`/data` 为 7.3TB 机械硬盘 `sda` 且已用 97%（仅剩 253 GiB）**；
- **原始数据包**：`/data/cjz/dataset_range_2dsft_seg512_step32_stride480_128x128_archives/` 共 7 个 `.tar.gz`（11 GB），含 `7 × 108,933 = 762,531` 张 `128×128` 灰度 PNG。

**最优存储与加载架构：流式打包为 `/dev/shm` 连续 `uint8` `.npy` + `mmap_mode='r'`**
- **体量核算**：单套数据集 `3301 × 33 × 128 × 128 × 1 byte = 1.66 GiB`；全部 7 套（`GT` + 6 套 `LQ`）合计仅 **`11.63 GiB`**（仅占 `/dev/shm` 空闲空间的 **2.6%**）；
- **为何全面碾压“解压 PNG 到磁盘”与“解压 PNG 到 `/dev/shm`”**：
  1. 避开 97% 满的机械盘 `/data`，零磁盘随机 I/O、零 76 万小文件 inode 膨胀；
  2. 彻底消除训练/验证期每秒数百至数千次的 `cv2.imread` zlib PNG 解码与 `open/stat/close` 系统调用（`SARSingleDataset.__init__` 启动耗时由十余秒降至 `< 10 ms`）；
  3. PyTorch 多 worker `DataLoader` + 双卡 DDP 使用 `np.load(..., mmap_mode='r')` 共享同一份 `/dev/shm` 物理内存页，内存开销零翻倍；
  4. 同步缓存一份在 NVMe `/var/tmp/cjz_sar33_npy_cache/`（11.63 GiB，占 `/` 空闲 3%），启动脚本自动检测 `/dev/shm` 若缺失则 3 秒从 NVMe 拷入内存盘。

### 2.2 空闲 RTX 4090 实测显存与吞吐基准（含优化前后对照）

在空闲 RTX 4090 (24 GB) 上开启 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 的真实测量结果：

| 模型 / 解冻档位 | 优化配置 | 单卡 `bs` | 峰值 Alloc / Resv | 单卡步时 / 吞吐 | 2×4090 全局 `bs` / 吞吐 | `train_sub` 等效轮数与单次预估耗时 |
|---|---|---:|---:|---:|---:|---|
| `01_A_init` | 现状（FP32，无 TF32） | 6 | 17.90 / 19.30 GB | 589 ms (`10.2 img/s`) | 12 (`~20 img/s`) | 100k iter → ~16.4 h |
| **`01_A_init`** | **BF16 + TF32 + 去同步** | **7**（稳）<br>8（极限） | **18.30 / 20.14 GB**<br>20.88 / 22.96 GB | **364 ms (`19.2 img/s`, +88%)** | **14 (`~38 img/s`)** | **65k iter (12.1 ep) → ~6.6 h** |
| **`02_V5_Single`** | **BF16 + TF32 + bench** | **56** | **21.16 / 21.31 GB** | **372 ms (`150.7 img/s`)** | **112 (`~300 img/s`)** | **18k iter (26.9 ep) → ~1.9 h** |
| `V31` 全冻结（对照） | 现状 | 6 | 15.90 / 17.96 GB | 10.39 s (`0.58 seq/s`) | 12 (`~1.16 seq/s`) | 2,000 iter → ~5.8 h |
| **`V31` 仅解冻解码端** | **BF16 + TF32 + 去同步 + `enc no_grad`** | **8** | **20.04 / 20.87 GB** | **16.04 s (`0.50 seq/s`, +54% vs 全解冻)** | **16 (`~1.00 seq/s`)** | **2,000 iter (14.1 ep) → ~8.9 h** |
| **`V31` 全骨干解冻** | **BF16 + TF32 + 去同步** | **7** | **20.41 / 22.19 GB** | **18.30 s (`0.383 seq/s`, +18% vs 现状)** | **14 (`~0.76 seq/s`)** | **2,200 iter (13.5 ep) → ~11.2 h** |

> **关键设计结论**：所有三类模型均稳定将单卡 RTX 4090 峰值显存吃满在 **`20.1 ~ 22.2 GB / 24.0 GB`（84%–92%）**，兼顾极限利用率与 DDP 零 OOM 安全边际（正式开训前 Phase 0 会再跑一次 `scripts/probe_vram_4090_v2.py` 实测微调最终值）。

### 2.3 六项源码级 Infra 升级（精确到文件、位置与完整代码）

以下 6 项代码改造均为**向后兼容的增量升级**（默认关闭或由新 YAML 键开启，不破坏任何既有测试或旧实验配置）：

#### 改造 1：`basicsr/train.py` 开启 Ada TF32 与非有限损失兜底保护
在 [train.py](file:///data/cjz/SAR_Sequence_Restore/basicsr/train.py#L99) `torch.backends.cudnn.benchmark = True` 后追加：
```python
    torch.backends.cudnn.benchmark = True
    # 启用 RTX 4090 (Ada) TF32 矩阵与卷积加速（不影响 BF16 路径，显著提速 FP32 算子与线性注意）
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision('high')
```

#### 改造 2：消除 `UCAN` 与 `ucan_v3_modules` 内部 GPU→CPU 同步点
1. 在 [ucan_arch.py](file:///data/cjz/SAR_Sequence_Restore/basicsr/archs/ucan_arch.py#L19-L22) 增加环境变量/类开关（训练热循环默认关闭每块 2 次的 `has_nan_or_inf` CUDA 同步，改为在模型 loss 出口统一检查一次；保留 `UCAN_STRICT_NAN_CHECK=1` 供调试随时开启）：
```python
import os

_ENABLE_BLOCK_NAN_CHECK = os.environ.get('UCAN_STRICT_NAN_CHECK', '0') == '1'


def has_nan_or_inf(tensor: torch.Tensor) -> bool:
    """默认关闭高频块内 GPU->CPU 同步；调试时设置 UCAN_STRICT_NAN_CHECK=1 可恢复逐块校验。"""
    if not _ENABLE_BLOCK_NAN_CHECK:
        return False
    return not torch.isfinite(tensor).all()
```
2. 在 [ucan_v3_modules.py](file:///data/cjz/SAR_Sequence_Restore/basicsr/archs/ucan_v3_modules.py#L590-L620) 的 `OrthoSepSpectralMod.forward`（L618）与 `AperturePhysicsCalibrator.forward`（L925）中，给 `rms` / `histo_rms` 的 `.item()` 调用加上 `return_telemetry` 守卫，避免每步前向触发额外同步：
```python
# OrthoSepSpectralMod.forward 增加参数 return_telemetry: bool = False：
        out = f_rad + delta
        rms = float(delta.detach().float().square().mean().sqrt().item()) if return_telemetry else 0.0
        return out, rms

# AperturePhysicsCalibrator.forward（L925 & L929）：
        histo_rms = (
            float((f_rad.detach().float() - f_enc.detach().float()).square().mean().sqrt().item())
            if return_telemetry
            else 0.0
        )
        frame_cond = torch.cat([delta_z.mean(dim=2), ap_strip.mean(dim=2).to(delta_z.dtype)], dim=-1)
        f_spec, spec_rms = self.spectral_mod(f_rad, frame_cond, p_ap=p_ap, return_telemetry=return_telemetry)
```

#### 改造 3：[ucan_model.py](file:///data/cjz/SAR_Sequence_Restore/basicsr/models/ucan_model.py) 支持可选 `BF16 AMP`、`ema_warmup` 与 `grad_clip_norm`
保留旧配置（无 `amp_dtype` 时 100% 沿用 FP32 行为），为新 `01_A_init` 提供 **+88%** 提速：
```python
"""UCAN 的单帧 SAR 适配：支持可选 BF16 AMP、梯度裁剪、EMA warmup 与整帧分布式验证。"""
from collections import OrderedDict
from contextlib import nullcontext

import torch
from torch.nn.parallel import DistributedDataParallel

from basicsr.utils import get_root_logger
from basicsr.utils.registry import MODEL_REGISTRY
from .distributed_validation import DistributedValidationMixin
from .sr_model import SRModel


@MODEL_REGISTRY.register()
class UCANModel(DistributedValidationMixin, SRModel):

    def init_training_settings(self):
        super().init_training_settings()
        train_opt = self.opt['train']
        logger = get_root_logger()
        amp_raw = train_opt.get('amp_dtype', None)
        if amp_raw is None or str(amp_raw).lower() in ('none', 'null', 'fp32', 'float32', ''):
            self.amp_dtype = None
        elif str(amp_raw).lower() in ('bf16', 'bfloat16'):
            self.amp_dtype = torch.bfloat16
        else:
            raise ValueError(f'Unsupported amp_dtype: {amp_raw}')
        self.ema_warmup = bool(train_opt.get('ema_warmup', False))
        self.grad_clip_norm = float(train_opt.get('grad_clip_norm', 0.0))
        if self.amp_dtype is not None:
            logger.info(f'UCANModel enabled autocast amp_dtype={self.amp_dtype} (loss in FP32).')

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()
        amp_dtype = getattr(self, 'amp_dtype', None)
        use_amp = (amp_dtype is not None) and (self.lq.device.type == 'cuda')
        amp_ctx = torch.amp.autocast('cuda', dtype=amp_dtype) if use_amp else nullcontext()
        with amp_ctx:
            self.output = self.net_g(self.lq)
        out_f32 = self.output.float() if use_amp else self.output
        gt_f32 = self.gt.float() if use_amp else self.gt

        l_total = 0
        loss_dict = OrderedDict()
        if self.cri_pix:
            l_pix = self.cri_pix(out_f32, gt_f32)
            l_total = l_total + l_pix
            loss_dict['l_pix'] = l_pix
        if self.cri_perceptual:
            l_percep, l_style = self.cri_perceptual(out_f32, gt_f32)
            if l_percep is not None:
                l_total = l_total + l_percep
                loss_dict['l_percep'] = l_percep
            if l_style is not None:
                l_total = l_total + l_style
                loss_dict['l_style'] = l_style
        for log_key, cri_extra, _ in getattr(self, 'extra_losses', ()):
            l_ext = cri_extra(out_f32, gt_f32)
            l_total = l_total + l_ext
            loss_dict[log_key] = l_ext

        l_total.backward()
        if getattr(self, 'grad_clip_norm', 0.0) > 0.0:
            torch.nn.utils.clip_grad_norm_(self.net_g.parameters(), self.grad_clip_norm)
        self.optimizer_g.step()
        self.log_dict = self.reduce_loss_dict(loss_dict)

        if self.ema_decay > 0:
            eff_decay = (
                min(self.ema_decay, (1.0 + float(current_iter)) / (10.0 + float(current_iter)))
                if getattr(self, 'ema_warmup', False)
                else self.ema_decay
            )
            self.model_ema(decay=eff_decay)

    def test(self):
        net = self.net_g_ema if hasattr(self, 'net_g_ema') else self.net_g
        if isinstance(net, DistributedDataParallel):
            net = self.get_bare_model(net)
        was_training = net.training
        net.eval()
        try:
            with torch.no_grad():
                self.output = net(self.lq)
        finally:
            net.train(was_training)
```

#### 改造 4：渐进解冻与平滑骨干 LR 爬坡（[ucan_sequence_arch.py](file:///data/cjz/SAR_Sequence_Restore/basicsr/archs/ucan_sequence_arch.py) & [ucan_sequence_model.py](file:///data/cjz/SAR_Sequence_Restore/basicsr/models/ucan_sequence_model.py)）
1. 在 `UCANSequence.__init__`（L85 & L134–L144）新增可选 `v3_opt.backbone_freeze_mode`（支持 `'all' | 'encoder_only' | 'none'`，缺省按旧 `freeze_encoder_forever` 推理，100% 向后兼容）：
```python
            freeze_mode_raw = v3_opt.get('backbone_freeze_mode', None)
            if freeze_mode_raw is None:
                self.backbone_freeze_mode = 'all' if bool(v3_opt.get('freeze_encoder_forever', True)) else 'none'
            else:
                self.backbone_freeze_mode = str(freeze_mode_raw).lower()
                if self.backbone_freeze_mode not in ('all', 'encoder_only', 'none'):
                    raise ValueError(f'Unsupported backbone_freeze_mode: {self.backbone_freeze_mode}')
            # 当为 all 或 encoder_only 时编码端均永久冻结，在 forward 中走 no_grad 省显存提速 54%
            self.freeze_encoder_forever = self.backbone_freeze_mode in ('all', 'encoder_only')
```
```python
            if self.backbone_freeze_mode == 'all':
                for p in self.backbone.parameters():
                    p.requires_grad = False
                if tune_tail_conv:
                    for tail_name in ('conv_after_body', 'conv_last'):
                        tail_mod = getattr(self.backbone, tail_name, None)
                        if tail_mod is not None:
                            for p in tail_mod.parameters():
                                p.requires_grad = True
            elif self.backbone_freeze_mode == 'encoder_only':
                # 仅冻结编码端 (conv_first, patch_embed, rg_1, rg_2)，放开解码端 (rg_3, rg_4, norm, conv_after_body, conv_last)
                for enc_mod in (self.backbone.conv_first, self.backbone.patch_embed, self.backbone.rg_1, self.backbone.rg_2):
                    for p in enc_mod.parameters():
                        p.requires_grad = False
```
2. 在 `UCANSequenceModel` 中新增 `backbone_warmup_iters` 与 `self._backbone_group_idx`，确保在 `freeze_backbone_iters` 结束之后骨干学习率从 `0` 线性爬坡至当前余弦调度目标，杜绝解冻阶跃震荡：
```python
# init_training_settings 中：
        self.freeze_backbone_iters = int(train_opt.get('freeze_backbone_iters', 0))
        self.backbone_warmup_iters = int(train_opt.get('backbone_warmup_iters', 0))
        self._backbone_group_idx: int | None = None
        # 仅收集需要梯度的 backbone 参数（encoder_only 模式下仅含解码端）
        self._backbone_params = [
            p for k, p in bare.named_parameters() if k.startswith('backbone.') and p.requires_grad
        ]

# setup_optimizers 中记录 backbone_group_idx：
            if backbone_params:
                self._backbone_group_idx = len(param_groups)
                param_groups.append({'params': backbone_params, 'lr': float(backbone_lr)})

# 新增方法 update_learning_rate：
    def update_learning_rate(self, current_iter, warmup_iter=-1):
        """标准余弦退火 + 解冻后骨干学习率平滑线性爬坡（避免解冻瞬间 LR 阶跃冲击）。"""
        super().update_learning_rate(current_iter, warmup_iter=warmup_iter)
        if (
            self._backbone_group_idx is not None
            and self.backbone_warmup_iters > 0
            and current_iter > self.freeze_backbone_iters
            and current_iter <= self.freeze_backbone_iters + self.backbone_warmup_iters
        ):
            ramp = float(current_iter - self.freeze_backbone_iters) / float(self.backbone_warmup_iters)
            self.optimizer_g.param_groups[self._backbone_group_idx]['lr'] *= ramp
```
3. 在 `UCANSequenceModel.optimize_parameters` 末段加一次低开销非有限损失检查（替代已被移除的 192 次/步逐块同步）：
```python
        if not torch.isfinite(l_total):
            raise FloatingPointError(f'Non-finite loss detected at iter {current_iter}: {loss_dict}')
```

#### 改造 5：`.npy` 内存映射零解码数据集支持（[sar_sequence_dataset.py](file:///data/cjz/SAR_Sequence_Restore/basicsr/data/sar_sequence_dataset.py) & [sar_single_dataset.py](file:///data/cjz/SAR_Sequence_Restore/basicsr/data/sar_single_dataset.py) & [basicsr/data/\_\_init\_\_.py](file:///data/cjz/SAR_Sequence_Restore/basicsr/data/__init__.py)）
1. 在 `basicsr/data/__init__.py` 的 `build_dataloader` 中新增透传 `prefetch_factor`（当 `num_workers > 0` 时生效）：
```python
    if dataloader_args.get('num_workers', 0) > 0 and dataset_opt.get('prefetch_factor') is not None:
        dataloader_args['prefetch_factor'] = int(dataset_opt['prefetch_factor'])
```
2. 在 `SARSequenceDataset.__init__` 与 `SARSingleDataset.__init__` 中增加 `.npy` 自动探测分支（**懒打开 `mmap_mode='r'` 避免 fork 进程共享句柄异常**）：
```python
        # 自动检测 .npy 零解码缓存模式（dataroot_lq/gt 指向 <tag>.npy，同目录需有 index.json）
        self._use_npy = (root_lq.suffix == '.npy' and root_gt.suffix == '.npy')
        self._lq_npy_path = str(root_lq) if self._use_npy else None
        self._gt_npy_path = str(root_gt) if self._use_npy else None
        self._lq_mmap = None
        self._gt_mmap = None
        if self._use_npy:
            import json
            idx_path = root_gt.parent / 'index.json'
            if not idx_path.is_file():
                raise FileNotFoundError(f'Missing index.json beside {root_gt}')
            meta = json.loads(idx_path.read_text(encoding='utf-8'))
            name_to_idx = {name: i for i, name in enumerate(meta['sequence_names'])}
            if split_file:
                with open(split_file, encoding='utf-8') as stream:
                    sequence_names = [line.strip() for line in stream if line.strip()]
            else:
                sequence_names = list(meta['sequence_names'])
            # SARSequenceDataset 存 (seq_name, seq_idx)；SARSingleDataset 展开为 (seq_idx, seq_name, frame_idx)
```
在 `__getitem__` 顶部懒加载：
```python
        if self._use_npy:
            if self._lq_mmap is None:
                self._lq_mmap = np.load(self._lq_npy_path, mmap_mode='r')
                self._gt_mmap = np.load(self._gt_npy_path, mmap_mode='r')
            # SARSequenceDataset: arr_lq = self._lq_mmap[seq_idx]  # [33, 128, 128] uint8
            # 转 tensor 一步完成，无需逐帧循环 cv2.imread：
            # lq_seq = torch.from_numpy(np.ascontiguousarray(arr_lq[:, crop_top:crop_top+crop_height, :])).unsqueeze(1).float().div_(255.0)
```
> **兼容性承诺**：若 `dataroot_lq` 为普通目录（旧 PNG 模式），完全走原有分支，所有既有测试与配置零改动。

#### 改造 6：高速批量/多线程验证 + 全物理指标日志 + 防误杀选优（[distributed_validation.py](file:///data/cjz/SAR_Sequence_Restore/basicsr/models/distributed_validation.py)、[sequence_validation.py](file:///data/cjz/SAR_Sequence_Restore/basicsr/models/sequence_validation.py)、[apstat_single_model.py](file:///data/cjz/SAR_Sequence_Restore/basicsr/models/apstat_single_model.py)、[prune_checkpoints.py](file:///data/cjz/SAR_Sequence_Restore/scripts/prune_checkpoints.py)）
1. **单帧验证提速（`DistributedValidationMixin` 与 `APStatSingleModel._run_single_validation`）**：
   - 将 `batch_size=1, num_workers=0` 升级为可配置 `val_batch_size`（默认 `32` 当 `not save_img`，`num_workers=4`），`self.test()` 一次推理 32 张 `128×128`，CPU 端用 `concurrent.futures.ThreadPoolExecutor(max_workers=8)` 并行计算 `calculate_metric`（与逐帧口径数值完全等价，`01_A_init` 在 `val_id + val_ood` 共 16,566 帧验证耗时由 ~8 分钟压降至 **~25 秒**）；
   - 同时为 `DistributedValidationMixin` 补齐 `nondist_validation` 复用，并记录逐帧指标至 `val_history.json`。
2. **序列验证提速与物理指标全覆盖（`SequenceDistributedValidationMixin`）**：
   - `num_workers=4`、`pin_memory=True`，去掉循环内每 8 条序列一次的 `torch.cuda.empty_cache()`，使用 `ThreadPoolExecutor(max_workers=8)` 并行计算当前序列 33 帧的 `calculate_metric(PSNR/SSIM)`、12 条 32px 物理地面带 `gH_band / gL_band` 及全帧对重叠一致性 `MAD`；
   - 在 `val_history.json` 与 TensorBoard 中按 `dataset_name`（区分 `sar_seq_val_id` 与 `sar_seq_val_ood`）同时记录：`mean_psnr / mean_ssim / h_anchor_psnr / l_core_psnr / l_core_ssim / f16_psnr / f16_ssim / v_depth_psnr / gH_minus_gL_psnr / gH_minus_gL_ssim / overlap_mad`。
3. **防误杀存盘与精准选优（[prune_checkpoints.py](file:///data/cjz/SAR_Sequence_Restore/scripts/prune_checkpoints.py)）**：
   - 新增 `--select-dataset`（默认优先匹配含 `val_id` 的记录，兼容旧单验证集）与 `--keep-all-models`（**仅删除体积较大的优化器状态 `training_states/*.state`，永久保留全部 `net_g_*.pth`**，同时在 `models/` 下创建 `net_g_best_psnr.pth`、`net_g_best_ssim.pth`、`net_g_best_lcore.pth` 三个软链）。

---

## 3. 分步骤实验消融表与三组全矩阵执行路线

### 总览时间轴（`2 × RTX 4090`, `CUDA_VISIBLE_DEVICES=2,3`）

```mermaid
flowchart LR
    P0["Phase 0 (~0.5h)<br/>Infra升级 + /dev/shm .npy<br/>+ 4090显存探针 + 单测"] --> P1["Phase 1 (~18.4h)<br/>Group A 同源双底座<br/>(qh2p5 & q2: A_init + V5_Single)"]
    P1 --> P2["Phase 2 (~31.3h)<br/>qh2p5 V31 三档渐进消融<br/>Exp-1解码解冻 → Exp-2全解冻 → Exp-3复合损失"]
    P2 --> G2{"Gate 2 定型<br/>V31_v2_Best"}
    G2 --> P3A["Phase 3A (~11.2h)<br/>补齐 Group A q2 V31_v2"]
    P3A --> P3B["Phase 3B (~40.8h)<br/>Group B (avg Q=2.5)<br/>qh3_ql2 vs q2p5 全套"]
    P3B --> P3C["Phase 3C (~40.8h)<br/>Group C (avg Q=3.0)<br/>qh4_ql2 vs q3 全套"]
    P3C --> P4["Phase 4 (~1.5h)<br/>三组全量统一评测<br/>+ 物理带/GapClosure/图表总报告"]
```

### 3.1 Phase 0：基础设施、缓存与 4090 实测标定（~0.5 h）

1. 生成空间隔离划分 `docs/33_step32_128_v2/splits/`，断言 `train_sub ∩ val_id = ∅` 且最小 `rstart` 距离 `>= 600 px > 512 px`；
2. 运行流式打包脚本将 7 个 `.tar.gz` 转为 `/dev/shm/sar33_npy_cache/*.npy`（同步备份至 `/var/tmp/cjz_sar33_npy_cache/`），随机抽检 20 帧与原 PNG 逐像素 `max_abs_diff == 0`；
3. 落地 Section 2.3 的 6 项代码升级并运行全量 CPU 回归单测 + GPU 2 步冒烟（验证 `encoder_only` 与 `full_unfreeze` 两种模式的 `iter 0` 恒等性、梯度流、DDP `static_graph` 安全与双轨验证）；
4. 运行 `scripts/probe_vram_4090_v2.py` 在单卡 RTX 4090 上标定 4 档模型（`01_A_init`、`02_V5_Single`、`V31_DecOnly`、`V31_FullUnfreeze`）在 `20.0–22.5 GB` 区间内的最优 `batch_size_per_gpu` 并保存至 `docs/33_step32_128_v2/vram_probe_4090.json`。

### 3.2 Phase 1：Group A 同源单帧双底座训练（~18.4 h）

全部在 `train_sub.txt`（2,274 序列 / 75,042 帧）上从零统一训练，彻底消除跨机器/跨精度/跨划分混杂：

| 序号 | 实验名（`experiments/`） | 数据集 | 架构与精度 | 单卡 `bs` / 全局 `bs` | LR / 调度 / Iter（等效轮数） | 验证与存盘频率 | 4090×2 预估耗时 |
|---:|---|---|---|---:|---|---|---:|
| P1-1 | `sar33v2_qh2p5_01_a_init_s42` | `qh2p5_ql1p5` | `UCANModel` (`BF16+TF32`) | `7` / **`14`** | `Adam 3.2e-4`, warmup `1k`, Cosine `65k`（`12.1 ep`） | 每 `10k` + `65k` | ~6.6 h |
| P1-2 | `sar33v2_q2_01_a_init_s42` | `q2` | `UCANModel` (`BF16+TF32`) | `7` / **`14`** | `Adam 3.2e-4`, warmup `1k`, Cosine `65k`（`12.1 ep`） | 每 `10k` + `65k` | ~6.6 h |
| P1-3 | `sar33v2_qh2p5_02_v5_single_s42` | `qh2p5_ql1p5` | `APStatSingleModel` (`BF16+TF32`) | `56` / **`112`** | `AdamW 8.4e-4`, warmup `500`, Cosine `18k`（`26.9 ep`） | 每 `3k` | ~1.9 h |
| P1-4 | `sar33v2_q2_02_v5_single_s42` | `q2` | `APStatSingleModel` (`BF16+TF32`) | `56` / **`112`** | `AdamW 8.4e-4`, warmup `500`, Cosine `18k`（`26.9 ep`） | 每 `3k` | ~1.9 h |

> **Gate 1（Phase 1 完结核验）**：4 套底座在 `val_id` 上均平滑收敛无 NaN，且在 `qh2p5_ql1p5` `val_id` 上 `01_A_init` 明显高于 `00_LQ`（`+2.0 dB` 以上），`net_g_best_psnr.pth`（按 `val_id` 选优）已软链就位。

### 3.3 Phase 2：`qh2p5_ql1p5` 上 `V31_E2_WDSR` 三档渐进解冻与策略消融表（~31.3 h）

统一热启自同源 `experiments/sar33v2_qh2p5_01_a_init_s42/models/net_g_best_psnr.pth`（`params_ema`），单步控制唯一核心变量，避免拆得过碎同时实现严格科学归因：

| 档位 | 实验名 | 骨干解冻范围 (`backbone_freeze_mode`) | 冻结热身 / 骨干爬坡 (`freeze / bb_warm`) | 学习率 `seq_lr / bb_lr` | 损失组合 (`extra_losses`) | 空间加权 (`l_w / f16_w`) | 单卡 `bs` / 全局 `bs` | 总 `iter`（等效轮数） | 验证/存盘点 | 预估耗时 (2×4090) | 核心验证命题 |
|---|---|---|---|---|---|---|---|---|---|---:|---|
| *(参考 Exp-0)* | *5090 初版 `04_V31`* | *`all`（全冻结，0.38M 可训）* | *`0 / 0`* | *`3.35e-4 / -`* | *`Charb + 2×MSE + 0.05×DirOverlap(sym=False)`* | *`1.5 / 1.25`* | *`11` / `11`* | *`3000` (best @1k)* | *每 1k* | *历史基线* | *初版冻结上限参考（Test `L_core=30.81`, `F16 SSIM=0.9325`）* |
| **Exp-1** | `sar33v2_abl_qh2p5_e1_deconly_s42` | **`encoder_only`**（仅解冻解码端 `RG3+RG4+norm+tail`，编码端 `no_grad`，0.73M 可训） | `300 / 300` | **`1.5e-4 / 2.5e-5`** | **`L_base`**（`Charb + 2×MSE + 0.05×DirOverlap(sym=False)`） | `1.5 / 1.25` | `8` / **`16`** | **`2000`** (`14.1 ep`) | 每 `400` (`400..2000`) | **~8.9 h** | 独立验证**解码端适配**对跨帧融合特征的净增益，以及编码冻结下是否已能反超单帧基线 |
| **Exp-2** | `sar33v2_abl_qh2p5_e2_fullunfrz_s42` | **`none`**（**全骨干解冻 `RG1–RG4`**，全部 1.06M 可训） | `300 / 300` | **`1.5e-4 / 2.0e-5`** | **`L_base`**（同上，严格单变量对比 Exp-1） | `1.5 / 1.25` | `7` / **`14`** | **`2200`** (`13.5 ep`) | 每 `400` + `2200` | **~11.2 h** | 独立归因**释放编码端**修复 `H_anc` 短板 + 净化 `H-Bank` 参考特征的增量收益，并检验 `iso_F16` 是否被骨干吞噬 |
| **Exp-3** | `sar33v2_abl_qh2p5_e3_full_loss_s42` | **继承 Exp-1 / Exp-2 胜出解冻策略**（预期为 `none`） | `300 / 300` | 继承胜出档位 | **`L_base` + `SSIMLoss(0.08, spatial_w=True)` + `SWTLoss(0.018, haar, L2, ll=0, spatial_w=True)`** | **`1.6 / 1.25`** | 继承胜出档位（`7` 或 `8`） | 继承胜出档位（`2200` 或 `2000`） | 每 `400` + 末点 | **~11.2 h** | 专治 `L_core` SSIM V 谷（`+0.0085`）与高频微纹理模糊，定型最终主力方案 **`V31_v2_Best`** |

> **学习率校准说明**：原指导书以 `global_bs=8` 设 `seq_lr=1.2e-4, bb_lr=2.0e-5`；按 $\sqrt{\text{bs}}$ 规则折算到 `global_bs=14~16` 约为 `1.58e-4~1.70e-4`，此处取偏稳健的 **`seq_lr=1.5e-4`**（避开初版 `3.35e-4` 过拟合陷阱），`bb_lr=2.0e-5`（全解冻）/`2.5e-5`（仅解码端），并配 `warmup_iter=150` + `ema_decay=0.999` + `ema_warmup=true` + `grad_clip_norm=1.0`。

#### 【Gate 2：Phase 2 自动化决策树与防异常修正规则】
每跑完一档立即用 `scripts/eval_33_step32_128_v2.py` 在 **`val_id`（主决策）+ `val_ood`（鲁棒监控）** 上生成消融对比表（**注意：严禁拿 `test` 做调参；仅在 Phase 2 全部 3 档结束定型后跑一次 `test` 验收报告**）：

1. **Exp-1 vs Exp-2 选型规则（决定 Exp-3 底座）**：
   - 若 Exp-2 在 `val_id` 上 **`L_core PSNR` 高于 Exp-1 ≥ +0.05 dB**（或 `Mean-33` 高 ≥ +0.08 dB）且 `iso_F16 ≥ +0.30 dB` → **Exp-2 胜出**，Exp-3 采用全骨干解冻（`backbone_freeze_mode: none`）；
   - 若 Exp-2 出现 `iso_F16 < +0.25 dB`（骨干过快吞噬跨帧增益）或 `val_id L_core` 反不如 Exp-1 → **执行 1 次自动纠偏**：将全解冻 `backbone_lr` 下调至 `1.0e-5`、`freeze_backbone_iters` 提高至 `500` 或改以 Exp-1（仅解码解冻）作为 Exp-3 底座继续推进。
2. **Exp-3 选型与微调规则（定型 `V31_v2_Best`）**：
   - 若 Exp-3 在 `val_id` 上 **`L_core / F16 SSIM` 提升 ≥ +0.0015** 且 **`L_core PSNR` 不退化（相对 Exp-2 差值 ≥ -0.03 dB）** → **Exp-3 正式定型为 `V31_v2_Best`**；
   - 若 Exp-3 导致 `L_core PSNR` 下降 > 0.05 dB（说明 `SSIMLoss` 均值项与 MSE 冲突）→ 自动追加 1 档轻量修正 **`Exp-3b`**：将 `SSIMLoss` 的 `cs_only` 设为 `true`（剥离亮度直流项仅优对比度-结构）并将 `loss_weight` 降至 `0.05`，对比后择优定型 `V31_v2_Best`。

### 3.4 Phase 3：完整三组（6 套）混合-均匀对照矩阵推广（~92.8 h）

将 Phase 2 定型的 `V31_v2_Best` 配方无损推广到全部 3 对等效平均采样率数据集，**按 Group A → Group B → Group C 顺序逐组闭环推进（每完成一组即产出该组阶段评测报告）**：

| 组别（等效均率） | 数据集标签 | 采样模式 | 本组需运行模型（均在 `train_sub` 上训练） | `V31_v2_Best` 域专属配置差异 | 本组预估总耗时 (2×4090) |
|---|---|---|---|---|---:|
| **Group A (`avg Q=2.0`)** | `qh2p5_ql1p5` | `hlh` | `01_A_init` *(P1已完成)* + `02_V5_Single` *(P1已完成)* + `V31_v2_Best` *(P2已完成)* | `symmetric: false`, `l_region_weight: 1.6`, `f4_frame_weight: 1.25` | 已在 P1/P2 完成 |
| | **`q2`** | `fixed_q` | `01_A_init` *(P1已完成)* + `02_V5_Single` *(P1已完成)* + **`V31_v2_Best`**（本阶段补齐） | **`symmetric: true`, `l_region_weight: 1.0`, `f4_frame_weight: 1.0`** | **~11.2 h** |
| **Group B (`avg Q=2.5`)** | **`qh3_ql2`** | `hlh` | `01_A_init` (6.6h) + `02_V5_Single` (1.9h) + `V31_v2_Best` (11.2h) | `symmetric: false`, `l_region_weight: 1.6`, `f4_frame_weight: 1.25` | **~19.7 h** |
| | **`q2p5`** | `fixed_q` | `01_A_init` (6.6h) + `02_V5_Single` (1.9h) + `V31_v2_Best` (11.2h) | `symmetric: true`, `l_region_weight: 1.0`, `f4_frame_weight: 1.0` | **~19.7 h** |
| **Group C (`avg Q=3.0`)** | **`qh4_ql2`** | `hlh` | `01_A_init` (6.6h) + `02_V5_Single` (1.9h) + `V31_v2_Best` (11.2h) | `symmetric: false`, `l_region_weight: 1.6`, `f4_frame_weight: 1.25` | **~19.7 h** |
| | **`q3`** | `fixed_q` | `01_A_init` (6.6h) + `02_V5_Single` (1.9h) + `V31_v2_Best` (11.2h) | `symmetric: true`, `l_region_weight: 1.0`, `f4_frame_weight: 1.0` | **~19.7 h** |

> **关键防错约束**：Group B (`q2p5` / `qh3_ql2`) 与 Group C (`q3` / `qh4_ql2`) 的 6 个 `V31_v2_Best` 必须严格热启自各自对应数据集的同源 `01_A_init`（禁止跨数据集混用底座）；且所有 3 个 `fixed_q` 均匀数据集上必须锁定 `symmetric: true, l_region_weight: 1.0, f4_frame_weight: 1.0`。

### 3.5 Phase 4：全三组统一评测、因果验证与论文级出图总报告（~1.5 h）

在全部 3 组（6 套数据 × 3 核心模型 = 18 个正式模型 + Phase 2 消融模型）训练完成后，执行统一评测脚本 `scripts/eval_33_step32_128_v2.py` 与绘图脚本 `scripts/plot_33_step32_128_v2.py`，一次性输出：
1. **Phase 2 渐进解冻消融表**（`00_LQ`、`01_A_init`、`02_V5_Single`、历史 `Exp-0`、`Exp-1`、`Exp-2`、`Exp-3` 在 `test` / `val_id` / `val_ood` 上的全指标与 `iso_F16`）；
2. **Group A / B / C 三组全矩阵主表**（Mean-33、`H_anc`、`L_core`、`F16`、`+Fusion`、物理地面 12 条带 `gH_band / gL_band / gH-gL`、重叠 `MAD`、`iso_F16` 跨帧增益、396 序列配对 95% CI 与胜率）；
3. **跨采样档位 PSNR & SSIM Gap Closure 趋势图**（横轴 `avg Q ∈ {2.0, 2.5, 3.0}`，清晰展示混合采样在不同采样比下相对均匀单帧反超幅度与相对均匀序列的差距收窄率）；
4. **最终实验总报告**保存至 `docs/33_step32_128_v2/final_report_all3groups.md`。

---

## 4. 配套自动化脚本与配置完整实现规格

以下脚本均在 Phase 0 阶段写入 `scripts/` 并纳入 `git commit`，供 Goal Mode 全自动调用。

### 4.1 空间无重叠划分脚本：`scripts/build_33_step32_128_v2_splits.py`

```python
"""基于 docs/33_step32_128/splits/train.txt 生成严格像素无重叠（600px > 512px 缓冲隔离）的 train_sub / val_id 划分。"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

SRC_DIR = Path('docs/33_step32_128/splits')
OUT_DIR = Path('docs/33_step32_128_v2/splits')
# 各场景末尾划给 val_id 的行数（总计 277 序列，约 10.34%）；紧邻其前的 1 行作 600px 物理隔离缓冲丢弃
VAL_ID_ROWS_PER_SCENE = {
    'bangkok': 2,
    'city2_histeq': 2,
    'filed': 3,
    'port': 2,
    'suburb': 2,
}
MIN_RANGE_GAP_PX = 512  # 原始 seg512 帧高；相邻 rstart 步长 300，隔 1 行即 600 >= 512


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_lines = [l.strip() for l in (SRC_DIR / 'train.txt').read_text(encoding='utf-8').splitlines() if l.strip()]
    val_ood_lines = [l.strip() for l in (SRC_DIR / 'val.txt').read_text(encoding='utf-8').splitlines() if l.strip()]
    test_lines = [l.strip() for l in (SRC_DIR / 'test.txt').read_text(encoding='utf-8').splitlines() if l.strip()]

    by_scene_row: dict[str, dict[int, list[str]]] = defaultdict(lambda: defaultdict(list))
    for seq in train_lines:
        scene, rest = seq.split('_rstart_')
        rstart = int(rest.split('_cstart_')[0])
        by_scene_row[scene][rstart].append(seq)

    train_sub, val_id, buffer_rows = [], [], []
    scene_report = {}
    for scene, row_map in sorted(by_scene_row.items()):
        r_sorted = sorted(row_map.keys())
        n_val = VAL_ID_ROWS_PER_SCENE[scene]
        val_r = r_sorted[-n_val:]
        buf_r = [r_sorted[-(n_val + 1)]]
        trn_r = r_sorted[:-(n_val + 1)]
        gap = min(val_r) - max(trn_r)
        assert gap >= MIN_RANGE_GAP_PX, f'{scene}: gap={gap} < {MIN_RANGE_GAP_PX}'

        t_seqs = sorted(s for r in trn_r for s in row_map[r])
        b_seqs = sorted(s for r in buf_r for s in row_map[r])
        v_seqs = sorted(s for r in val_r for s in row_map[r])
        train_sub.extend(t_seqs)
        buffer_rows.extend(b_seqs)
        val_id.extend(v_seqs)
        scene_report[scene] = {
            'train_sub_seqs': len(t_seqs),
            'buffer_seqs': len(b_seqs),
            'val_id_seqs': len(v_seqs),
            'range_gap_px': gap,
        }

    # 硬断言零交集
    sets = [set(train_sub), set(buffer_rows), set(val_id), set(val_ood_lines), set(test_lines)]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            assert sets[i].isdisjoint(sets[j]), f'Split overlap detected between {i} and {j}!'

    outputs = {
        'train_sub.txt': sorted(train_sub),
        'val_id.txt': sorted(val_id),
        'buffer_excluded.txt': sorted(buffer_rows),
        'val_ood.txt': val_ood_lines,
        'test.txt': test_lines,
    }
    hashes = {}
    for fname, seqs in outputs.items():
        p = OUT_DIR / fname
        p.write_text('\n'.join(seqs) + '\n', encoding='utf-8')
        hashes[fname] = sha256_file(p)

    manifest = {
        'split_scheme': 'v2: Pixel-disjoint range-buffered val_id (gap=600px>512px) + sar_figure val_ood + locked city1_histeq test',
        'counts': {k: len(v) for k, v in outputs.items()},
        'scenes': scene_report,
        'sha256': hashes,
    }
    (OUT_DIR / 'split_manifest_v2.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(manifest['counts'], indent=2))


if __name__ == '__main__':
    main()
```

### 4.2 流式零解码 `.npy` 打包脚本：`scripts/pack_33_step32_128_npy.py`

```python
"""从 .tar.gz 直接流式多核解码为连续 uint8 .npy 内存映射缓存（不落地 76 万小 PNG 文件）。"""
from __future__ import annotations

import argparse
import json
import shutil
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ARCHIVE_ROOT = Path('/data/cjz/dataset_range_2dsft_seg512_step32_stride480_128x128_archives')
REGISTRY_PATH = Path('docs/33_step32_128/dataset_registry.json')
NUM_FRAMES = 33
IMG_H, IMG_W = 128, 128


def _decode_chunk(items: list[tuple[int, int, bytes]]) -> list[tuple[int, int, np.ndarray]]:
    out = []
    for s_idx, f_idx, raw in items:
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is None or img.shape != (IMG_H, IMG_W):
            raise ValueError(f'Bad PNG decode at seq={s_idx} frame={f_idx}: shape={None if img is None else img.shape}')
        out.append((s_idx, f_idx, img))
    return out


def load_all_sequence_names() -> list[str]:
    names = []
    for sp in ('train.txt', 'val.txt', 'test.txt'):
        names.extend(
            l.strip() for l in (Path('docs/33_step32_128/splits') / sp).read_text(encoding='utf-8').splitlines() if l.strip()
        )
    names = sorted(set(names))
    assert len(names) == 3301, f'Expected 3301 sequences, got {len(names)}'
    return names


def pack_one_archive(tar_path: Path, out_npy: Path, name_to_idx: dict[str, int], workers: int = 16) -> None:
    if out_npy.is_file():
        arr = np.load(out_npy, mmap_mode='r')
        if arr.shape == (len(name_to_idx), NUM_FRAMES, IMG_H, IMG_W) and arr.dtype == np.uint8:
            print(f'[SKIP] Already valid: {out_npy}')
            return

    t0 = time.perf_counter()
    tmp_npy = out_npy.with_suffix('.tmp.npy')
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    mm = np.lib.format.open_memmap(tmp_npy, mode='w+', dtype=np.uint8, shape=(len(name_to_idx), NUM_FRAMES, IMG_H, IMG_W))
    seen = np.zeros((len(name_to_idx), NUM_FRAMES), dtype=np.bool_)

    batch: list[tuple[int, int, bytes]] = []
    BATCH_LIMIT = 4096

    def _flush(pool: ProcessPoolExecutor, buf: list[tuple[int, int, bytes]]) -> None:
        if not buf:
            return
        step = max(1, (len(buf) + workers - 1) // workers)
        chunks = [buf[i:i + step] for i in range(0, len(buf), step)]
        for res in pool.map(_decode_chunk, chunks):
            for s_idx, f_idx, img in res:
                mm[s_idx, f_idx] = img
                seen[s_idx, f_idx] = True

    with ProcessPoolExecutor(max_workers=workers) as pool, tarfile.open(tar_path, 'r:gz') as tf:
        for member in tf:
            if not member.isfile() or not member.name.endswith('.png'):
                continue
            parts = Path(member.name).parts
            seq_name = parts[-2]
            if seq_name not in name_to_idx:
                continue
            f_idx = int(parts[-1].split('.')[0])
            f_obj = tf.extractfile(member)
            assert f_obj is not None
            batch.append((name_to_idx[seq_name], f_idx, f_obj.read()))
            if len(batch) >= BATCH_LIMIT:
                _flush(pool, batch)
                batch.clear()
        _flush(pool, batch)

    mm.flush()
    del mm
    missing = int((~seen).sum())
    if missing != 0:
        tmp_npy.unlink(missing_ok=True)
        raise RuntimeError(f'Incomplete archive {tar_path.name}: missing {missing} frames!')
    tmp_npy.replace(out_npy)
    print(f'[OK] Packed {tar_path.name} -> {out_npy} ({out_npy.stat().st_size / 1024**3:.2f} GiB) in {time.perf_counter() - t0:.1f}s')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-root', default=str(ARCHIVE_ROOT))
    parser.add_argument('--shm-dir', default='/dev/shm/sar33_npy_cache')
    parser.add_argument('--nvme-backup-dir', default='/var/tmp/cjz_sar33_npy_cache')
    parser.add_argument('--tags', default='all', help='all 或逗号分隔的 tag（含 GT）')
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()

    seq_names = load_all_sequence_names()
    name_to_idx = {n: i for i, n in enumerate(seq_names)}
    registry = json.loads(REGISTRY_PATH.read_text(encoding='utf-8'))

    archive_root = Path(args.archive_root)
    shm_dir = Path(args.shm_dir)
    nvme_dir = Path(args.nvme_backup_dir) if args.nvme_backup_dir else None
    shm_dir.mkdir(parents=True, exist_ok=True)

    meta = {'sequence_names': seq_names, 'num_frames': NUM_FRAMES, 'height': IMG_H, 'width': IMG_W, 'dtype': 'uint8'}
    (shm_dir / 'index.json').write_text(json.dumps(meta, ensure_ascii=False), encoding='utf-8')

    jobs = [('GT', archive_root / 'GT.tar.gz')]
    sel = list(registry.keys()) if args.tags == 'all' else [t.strip() for t in args.tags.split(',') if t.strip() and t.strip() != 'GT']
    for tag in sel:
        jobs.append((tag, archive_root / registry[tag]['archive_found']))

    for tag, tar_path in jobs:
        shm_npy = shm_dir / f'{tag}.npy'
        if nvme_dir and (nvme_dir / f'{tag}.npy').is_file() and not shm_npy.is_file():
            print(f'[RESTORE] Copying {tag}.npy from NVMe backup -> /dev/shm ...')
            shutil.copy2(nvme_dir / f'{tag}.npy', shm_npy)
        else:
            pack_one_archive(tar_path, shm_npy, name_to_idx, workers=args.workers)
            if nvme_dir:
                nvme_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(shm_dir / 'index.json', nvme_dir / 'index.json')
                if not (nvme_dir / f'{tag}.npy').is_file():
                    shutil.copy2(shm_npy, nvme_dir / f'{tag}.npy')


if __name__ == '__main__':
    main()
```

### 4.3 通用双卡 RTX 4090 DDP 启动包装器：`scripts/run_ddp_4090.sh`

```bash
#!/usr/bin/env bash
# RTX 4090 x2 (NUMA 1: GPU 2,3) 标准化 DDP 训练 + 自动验证选优软链（不删 .pth，仅清 .state）
# 用法：bash scripts/run_ddp_4090.sh <CONFIG_YML> [MASTER_PORT] [GPU_IDS]
set -euo pipefail

CONFIG_YML="${1:?Usage: run_ddp_4090.sh <CONFIG_YML> [MASTER_PORT] [GPU_IDS]}"
MASTER_PORT="${2:-29850}"
GPU_IDS="${3:-2,3}"
NPROC=$(echo "${GPU_IDS}" | awk -F',' '{print NF}')

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

# 1. 启动前确保 /dev/shm .npy 缓存就绪（若重启丢失则自动从 NVMe 秒级恢复）
if [[ ! -f /dev/shm/sar33_npy_cache/index.json ]]; then
  echo "[INFO] /dev/shm/sar33_npy_cache missing, restoring via pack_33_step32_128_npy.py ..."
  .venv/bin/python scripts/pack_33_step32_128_npy.py
fi

# 2. 启动前实时校验目标 GPU 显存空闲（防止误撞他人任务）
echo "[INFO] Target GPUs: ${GPU_IDS} (NPROC=${NPROC}, PORT=${MASTER_PORT})"
nvidia-smi --id="${GPU_IDS}" --query-gpu=index,name,memory.used,memory.free --format=csv,noheader

export CUDA_VISIBLE_DEVICES="${GPU_IDS}"
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export NCCL_IB_DISABLE=1
export PYTHONUNBUFFERED=1

.venv/bin/python -m torch.distributed.run \
  --nproc_per_node="${NPROC}" \
  --master_port="${MASTER_PORT}" \
  basicsr/train.py \
  -opt "${CONFIG_YML}" \
  --launcher pytorch \
  --auto_resume

# 3. 训练完毕：仅清理 .state 优化器状态，完整保留全部 net_g_*.pth，按 val_id 自动建软链
EXP_NAME=$(.venv/bin/python -c "import yaml; print(yaml.safe_load(open('${CONFIG_YML}', encoding='utf-8'))['name'])")
if [[ -d "experiments/${EXP_NAME}/models" ]]; then
  echo "[INFO] Linking best checkpoints on val_id (keep all .pth, prune .state) for experiments/${EXP_NAME} ..."
  .venv/bin/python scripts/prune_checkpoints.py \
    --exp-dir "experiments/${EXP_NAME}" \
    --select-dataset val_id \
    --keep-all-models
fi
```

### 4.4 配置生成器与显存探针要点（`scripts/generate_33_step32_128_v2_configs.py` & `scripts/probe_vram_4090_v2.py`）

1. **`scripts/probe_vram_4090_v2.py`**（基于原 `probe_vram_33_step32_128.py` 适配 24 GB RTX 4090）：
   - 开启 `TF32` + `cudnn.benchmark` + 跳过 `has_nan_or_inf` 同步，探测安全红线默认 **`--max-vram-gb 22.5`**（目标锁定 `20.0–22.5 GB`）；
   - 一次性探测 4 类模型：`01_A_init`（BF16）、`02_V5_Single`（BF16）、`V31_DecOnly`（`encoder_only` + `SSIMLoss` + `SWTLoss`）、`V31_FullUnfreeze`（`none` + `SSIMLoss` + `SWTLoss`）；
   - 输出 `docs/33_step32_128_v2/vram_probe_4090.json` 并按实际最优 `bs` 复核写入 YAML。
2. **`scripts/generate_33_step32_128_v2_configs.py`**（统一生成 `options/SAR/33_step32_128_v2/` 下全部 YAML）：
   - **DataLoader 统一黄金设置**：`dataroot_lq: /dev/shm/sar33_npy_cache/<tag>.npy`、`dataroot_gt: /dev/shm/sar33_npy_cache/GT.npy`、`num_worker_per_gpu: 6`、`pin_memory: true`、`persistent_workers: true`、`prefetch_factor: 2`；
   - **双轨验证统一配置**：
     ```yaml
     datasets:
       train:
         split_file: docs/33_step32_128_v2/splits/train_sub.txt
         # ...
       val_id:
         name: sar_val_id
         split_file: docs/33_step32_128_v2/splits/val_id.txt
         # ...
       val_ood:
         name: sar_val_ood
         split_file: docs/33_step32_128_v2/splits/val_ood.txt
         # ...
     ```
   - **Exp-3 复合损失核心 YAML 片段（`qh2p5_ql1p5` / `qh3_ql2` / `qh4_ql2` 模板）**：
     ```yaml
     network_g:
       type: UCANSequence
       # ... backbone_opt 不变 ...
       v3_opt:
         enabled: true
         backbone_freeze_mode: none   # 若 Phase 2 中 Exp-1 胜出则自动切换为 encoder_only
         freeze_encoder_forever: false
         causal_mode: full
         dec_adapt_opt: {enabled: false, tune_tail_conv: false}
         # ... stage1_opt / stage2_opt 与初版一致 ...
       checkpoint_rg_pair: false
       train_frame_chunk_size: 11
       eval_frame_batch_size: 33

     train:
       total_iter: 2200
       warmup_iter: 150
       freeze_backbone_iters: 300
       backbone_warmup_iters: 300
       ema_decay: 0.999
       ema_warmup: true
       amp_dtype: bf16
       grad_clip_norm: 1.0
       backbone_lr: 2.0e-05
       mse_loss_weight: 2.0
       l_region_weight: 1.6      # 均匀 q2/q2p5/q3 自动置为 1.0
       f4_frame_weight: 1.25     # 均匀 q2/q2p5/q3 自动置为 1.0
       spatial_weight_mode: aperture
       overlap_consistency_weight: 0.0
       grad_loss_weight: 0.0
       ssim_loss_weight: 0.0     # 关闭无空间加权内置 SSIM，改用下方注册 SSIMLoss
       optim_g: {type: Adam, lr: 0.00015, weight_decay: 0, betas: [0.9, 0.99]}
       scheduler: {type: CosineAnnealingRestartLR, periods: [2200], restart_weights: [1], eta_min: 1.0e-06}
       pixel_opt: {type: CharbonnierLoss, loss_weight: 1.0, reduction: mean, eps: 1.0e-09}
       extra_losses:
         - type: DirectionalOverlapLoss
           log_key: l_dir_overlap
           loss_weight: 0.05
           symmetric: false      # 严禁在 HLH 改 true；仅均匀 q2/q2p5/q3 为 true
           num_frames: 33
           frame_height: 128
           frame_width: 128
           frame_step: 8
           grid_w: 16
           logic_length: 384.0
           valid_margin: 86.0
           aperture_length: 150.0
           h_intervals: [[0, 128], [256, 384]]
         - type: SSIMLoss
           log_key: l_ssim
           loss_weight: 0.08
           window_size: 11
           sigma: 1.5
           data_range: 1.0
           cs_only: false
           use_spatial_weight: true
         - type: SWTLoss
           log_key: l_swt
           loss_weight: 0.018
           wavelet: haar
           levels: 2
           loss_weight_ll: 0.0
           loss_weight_lh: 1.0
           loss_weight_hl: 1.0
           loss_weight_hh: 1.0
           use_spatial_weight: true
     ```

3. **`scripts/eval_33_step32_128_v2.py` 与 `scripts/plot_33_step32_128_v2.py`**（基于现有 `eval_33_step32_128.py` 扩展）：
   - 直接读取 `/dev/shm/sar33_npy_cache/*.npy`（加载速度从分钟级降至 `< 1s`）；
   - 同时支持 3 组 6 套数据（`q2,qh2p5_ql1p5,q2p5,qh3_ql2,q3,qh4_ql2`）与 Phase 2 消融列表；
   - 完整输出 3 个 split（`test`, `val_id`, `val_ood`）的 Raw / `+Fusion` / `isolate_F16` / 物理 12 条带 `gH_band - gL_band`（PSNR & SSIM）/ 跨数据集 PSNR & SSIM Gap Closure / 396 序列配对 95% CI 与胜率，并自动生成高分辨率对比图集与 Markdown 报告。

---

## 5. Goal Mode 自动化执行可勾选检查清单

> **Goal Mode 执行纪律**：每完成一个勾选框即同步更新本文档对应 `[ ] → [x]` 与 `docs/33_step32_128_v2/progress_report.md` 实测台账；代码与关键配置改动后按阶段执行中文 `git commit`；遇到单测失败、NaN 或未达门禁时严格按 Gate 诊断树自愈，禁止静默跳过。

### Phase 0：Infra 升级、零解码缓存与 4090 显存探针
- [x] **0.1** 编写并运行 `scripts/build_33_step32_128_v2_splits.py`，产出 `docs/33_step32_128_v2/splits/` 并断言 `train_sub=2274`、`val_id=277`、`gap=600px > 512px`、与 `val_ood/test` 零交集。
- [x] **0.2** 编写并运行 `scripts/pack_33_step32_128_npy.py`，流式打包全部 7 套 `.npy` 至 `/dev/shm/sar33_npy_cache/`（及 NVMe 备份 `/var/tmp/cjz_sar33_npy_cache/`），抽检 20 帧与原 PNG 逐像素误差为 `0`。
- [x] **0.3** 落地 Section 2.3 的 6 项向后兼容源码升级（`train.py` TF32、`ucan_arch.py` 去块内同步、`ucan_v3_modules.py` 遥测守卫、`ucan_model.py` 可选 BF16、`ucan_sequence_arch.py` `backbone_freeze_mode`、`ucan_sequence_model.py` `backbone_warmup_iters` + loss finiteness、`sar_*_dataset.py` `.npy` mmap、`basicsr/data/__init__.py` `prefetch_factor`、高速双轨验证 + `prune_checkpoints.py` `--select-dataset/--keep-all-models`）。
- [x] **0.4** 编写并运行回归单测与 GPU 2 步冒烟测试（验证旧 `9×512` 协议、`.npy` vs PNG 数据一致、`encoder_only` & `none` 两种解冻模式 `iter 0` 恒等 `< 1e-6`、DDP `static_graph` 双卡 2 步无报错、双轨验证写库正常）。
- [x] **0.5** 编写并运行 `scripts/probe_vram_4090_v2.py`（空闲单卡 4090，`max_vram_gb=22.5`），将实测 4 档最优 `bs`（目标单卡 `20–22.5 GB`）写入 `docs/33_step32_128_v2/vram_probe_4090.json`。
- [x] **0.6** 编写 `scripts/generate_33_step32_128_v2_configs.py` 与 `scripts/run_ddp_4090.sh`，一键生成 Phase 1 & Phase 2 全部 YAML，并提交一次阶段 `git commit`。

### Phase 1：Group A 同源双底座训练（`CUDA_VISIBLE_DEVICES=2,3`）
- [x] **1.1** 训练 `sar33v2_qh2p5_01_a_init_s42`（`qh2p5_ql1p5`, `65k iter`, `bs=7×2`），核验 `val_id` 收敛并确认 `net_g_best_psnr.pth` 软链有效。
- [x] **1.2** 训练 `sar33v2_q2_01_a_init_s42`（`q2`, `65k iter`, `bs=7×2`），核验 `val_id` 收敛并确认软链有效。
- [x] **1.3** 训练 `sar33v2_qh2p5_02_v5_single_s42`（`qh2p5_ql1p5`, `18k iter`, `bs=56×2`）。
- [x] **1.4** 训练 `sar33v2_q2_02_v5_single_s42`（`q2`, `18k iter`, `bs=56×2`）。
- [x] **1.5** 记录 Phase 1 四底座在 `val_id` 与 `val_ood` 上的汇总表至 `progress_report.md`（**Gate 1 验收通过**）。

### Phase 2：`qh2p5_ql1p5` 三档渐进解冻与策略消融
- [x] **2.1** 训练 **Exp-1**（`sar33v2_abl_qh2p5_e1_deconly_s42`：`encoder_only` 解码端解冻，`2000 iter`, `bs=8×2`, `L_base`），完整保留每 400 iter `.pth` 并在 `val_id / val_ood` 上评测全轨迹与 `iso_F16`。
- [x] **2.2** 训练 **Exp-2**（`sar33v2_abl_qh2p5_e2_fullunfrz_s42`：`none` 全骨干解冻，`2200 iter`, `bs=7×2`, `L_base`），在 `val_id / val_ood` 上评测并与 Exp-1 对比（按 Gate 2 规则择优或触发 1 次 `bb_lr` 纠偏）。
- [x] **2.3** 训练 **Exp-3**（`sar33v2_abl_qh2p5_e3_full_loss_s42`：胜出解冻策略 + `SSIMLoss 0.08` + 去直流 `Haar SWTLoss 0.018` + `1.6/1.25` 孔径加权 + `symmetric: false`），在 `val_id / val_ood` 上评测（若 PSNR 跌 > 0.05 dB 则自动执行 `Exp-3b` `cs_only: true` 修正）。
- [x] **2.4** 在独立测试集 `city1_histeq` 上运行 Phase 2 阶段统一评测，产出 `docs/33_step32_128_v2/eval_phase2_ablation/` 消融对照表与图表，正式定型 **`V31_v2_Best`** 配方并 `git commit` 阶段报告。

### Phase 3：三组完整（6 套）混合-均匀对照矩阵推广
- [ ] **3.1（Group A 闭环）**：按 `V31_v2_Best` 配方（固定 Q 模式：`symmetric: true, l_region_weight: 1.0, f4_frame_weight: 1.0`）训练 `sar33v2_q2_04_v31_v2_s42`，补齐 Group A 完整双域对照并更新 `progress_report.md`。
- [x] **3.2（Group B `avg Q=2.5` 底座）**：依次训练 `sar33v2_qh3_ql2_01_a_init_s42`、`sar33v2_q2p5_01_a_init_s42`、`sar33v2_qh3_ql2_02_v5_single_s42`、`sar33v2_q2p5_02_v5_single_s42`。
- [ ] **3.3（Group B `V31_v2_Best`）**：热启自各自同源底座，依次训练 `sar33v2_qh3_ql2_04_v31_v2_s42`（`symmetric: false`）与 `sar33v2_q2p5_04_v31_v2_s42`（`symmetric: true`），完成 Group B 阶段评测入账。
- [ ] **3.4（Group C `avg Q=3.0` 底座）**：依次训练 `sar33v2_qh4_ql2_01_a_init_s42`、`sar33v2_q3_01_a_init_s42`、`sar33v2_qh4_ql2_02_v5_single_s42`、`sar33v2_q3_02_v5_single_s42`。
- [ ] **3.5（Group C `V31_v2_Best`）**：热启自各自同源底座，依次训练 `sar33v2_qh4_ql2_04_v31_v2_s42`（`symmetric: false`）与 `sar33v2_q3_04_v31_v2_s42`（`symmetric: true`），完成 Group C 阶段评测入账。

### Phase 4：全三组统一评测、图表与论文支撑总报告
- [ ] **4.1** 编写并运行 `scripts/eval_33_step32_128_v2.py`，一次性在 `test` (`city1_histeq`)、`val_id`、`val_ood` (`sar_figure`) 上完成全部 3 组 6 套 × 3 模型 + Phase 2 消融模型的全指标评估（含 Raw / `+Fusion` / 物理 12 条带 `gH-gL` / `MAD` / `iso_F16` / 396 序列配对 95% CI & 胜率 / 跨数据集 PSNR & SSIM Gap Closure）。
- [ ] **4.2** 编写并运行 `scripts/plot_33_step32_128_v2.py`，生成全套高分辨率分析图集并输出 `docs/33_step32_128_v2/final_report_all3groups.md`。
- [ ] **4.3** 核查 `git status`（不提交二进制权重与 `.npy` 缓存），提交最终代码、配置与文档总报告的中文 `git commit`，向用户汇总完整量化结论。

---

## 6. 附录：Antigravity `/goal` 模式一键启动 Prompt 模板

当你准备正式启动自动化实验时，直接在新对话中使用 `/goal` 并粘贴下方指令即可：

```text
/goal
请严格阅读并遵守 AGENTS.md、GEMINI.md 以及实验设计指导书 `docs/33_step32_128_v2/V31_4090_Automation_Experiment_Guide.md`，全自动完成从 Phase 0 到 Phase 4 的全部代码升级、数据打包、4090 显存探针标定、Group A 渐进解冻三档消融、三组（6 套）混合-均匀全矩阵训练与统一评测报告。

硬性执行铁律：
1. 任何 GPU 任务启动前必须先用 `nvidia-smi` 检查卡况，默认绑定 `CUDA_VISIBLE_DEVICES=2,3`（2× RTX 4090，严禁碰 GPU0 或占满全部 4 卡）；确保每档训练单卡峰值显存稳定吃满 20–22.5 GB。
2. 严禁往 `/data` 解压小 PNG 文件；全部数据集按指导书流式打包为 `/dev/shm/sar33_npy_cache/*.npy`（同步备份至 `/var/tmp/cjz_sar33_npy_cache/`）。
3. 严守 `city1_histeq` Test 零泄露：训练与选型仅依据 `val_id`（及 `val_ood` 副监控），禁用训练后删除 `net_g_*.pth`（仅删 `.state`），严格执行 HLH `symmetric: false` / 均匀 `symmetric: true`。
4. 每完成一项 Checklist 立即勾选 `docs/33_step32_128_v2/V31_4090_Automation_Experiment_Guide.md` 并更新 `docs/33_step32_128_v2/progress_report.md` 实测数据；每个阶段完成后提交一次明确的中文 `git commit`（不提交二进制权重与缓存）。
5. 若 Phase 2 遇 Gate 2 异常条件，按指导书诊断决策树自动执行最多 1 轮靶向修正并记录；全部 4 阶段全部通过验收并产出 `docs/33_step32_128_v2/final_report_all3groups.md` 后，向我提交精炼的最终量化汇总报告。
```
