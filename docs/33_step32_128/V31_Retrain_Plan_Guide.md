# `33×128×128` 序列恢复 `V31best` 完整重训计划指导书

> **适用分支**：`feat/33_step32_128`
> **前置基线**：Group A（`q2` vs `qh2p5_ql1p5`）首次完整训练与统一测试评估（详见 `docs/33_step32_128/eval_groupA/eval_report_groupA.md`）
> **用途**：迁移至新算力环境后，指导 `04_V31_E2_WDSR`（`UCANSequence`）在混合采样数据集（首站 `qh2p5_ql1p5`，后续可无缝推广至 `qh3_ql2`、`qh4_ql2`）上进行完整重训与统一评测。

---

## 一、核心研究目标与定量验收指标

### 1.1 目标叙事口径
> **混合非均匀 1-bit 采样（平均 `Q=2.0`）借助可靠的跨帧序列恢复模型，可在 `QL=1.5` 核心低采样区实现平滑无明显断层，且整体与 `L_core` 指标追平/反超均匀 `Q=2.0` 单帧恢复基线（同时两端 `QH=2.5` 锚区进一步占优）。**

### 1.2 Group A 独立测试集（`city1_histeq`，396 序列 / 13,068 帧）基线与重训目标

| 对比对象 | Mean-33 PSNR / SSIM | `H_anc` (F0,32) | `L_core` (F12..20) | `F16` | `V_depth` (PSNR / SSIM) | `MAD` | `iso_F16` 跨帧增益 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `q2` `01_A_init`（单帧基线 1） | 30.91 / 0.9379 | 30.89 / 0.9379 | 30.92 / 0.9379 | 30.93 / 0.9381 | -0.039 / -0.0002 | 1.77 | - |
| `q2` `02_V5_Single`（单帧基线 2） | 31.00 / 0.9390 | 30.98 / 0.9388 | 30.99 / 0.9387 | 30.99 / 0.9387 | -0.004 / +0.0001 | 1.50 | - |
| `qh2p5` `04_V31`（**当前初版**，仅 1k + 冻结底座） | 30.80 / 0.9367 | 30.78 / 0.9407 | 30.81 / 0.9331 | 30.79 / 0.9325 | -0.009 / +0.0082 | 1.24 | +0.480 dB |
| **`qh2p5` `V31_v2`（本次重训预期目标）** | **≥ 31.10 / ≥ 0.939** | **≥ 31.15 / ≥ 0.942** | **≥ 31.05 / ≥ 0.9365** | **≥ 31.02 / ≥ 0.9360** | **≤ +0.15 dB / ≤ 0.0055** | **≤ 1.30** | **≥ +0.40 dB** |

> 注：解冻编码器释放两端 `QH=2.5` 潜力后，`H_anc` 有望从 `30.78` 跃升至 `31.15+ dB`，因此出现轻微正向 `V_depth`（`~0.1 dB`）属于健康的高采样优势兑现，关键是 **`L_core` 与 `Mean-33` 追平并反超 `Q=2.0` 单帧基线，同时 SSIM V 谷大幅收窄**。

---

## 二、首轮 Group A 暴露的四大瓶颈

1. **编码器永久冻结且底座无孔径先验**：初版 `04_V31` 设定 `freeze_encoder_forever: true`，冻结了盲于 H/L 分区的 `qh2p5` `01_A_init` 编码器（其 `H_anc` 起跑线比 `q2` `A_init` 低 `-0.585 dB`），不仅压低了两端 `QH=2.5` 上限，也限制了 `Stage 2` WDSR 跨帧检索 `H-bank` 的特征纯净度。
2. **学习率偏高导致 `1k` 早早过拟合**：`bs=11` 下线性缩放的 `lr = 3.351e-4` 对全量微调偏激进，`q2` 与 `qh2p5` 均在 `1,000 iter`（约 4.1 epoch）达峰，到 `2k/3k` 持续回落，`Stage 1 + Stage 2` 跨帧模块未获充分精调。
3. **缺少结构与高频损失项**：初版仅用 `Charbonnier (1.0) + MSE (2.0)`，关闭了 `ssim_loss_weight: 0.0` 与 `SWTLoss`，导致 PSNR 虽被拉平（`-0.009 dB`），但 `F16` 中心区高频微纹理与 SSIM 仍留有 `0.0082` 的 V 谷。
4. **未启用 `L_core` 空间倾斜加权**：初版配置了 `spatial_weight_mode: aperture`，但 `l_region_weight: 1.0`、`f4_frame_weight: 1.0`，实际处于等权状态，未对 `QL=1.5` 核心低采样区施加额外优化倾斜。

---

## 三、四项核心修改建议（已逐项核对源码接口）

以下所有配置键均已在 `basicsr/models/ucan_sequence_model.py` 与 `basicsr/archs/ucan_sequence_arch.py` 中原生实现，**无需改写模型代码，仅修改 YAML 即可生效**。

### 修改 1：解除编码器永久冻结 + 差异化学习率（最关键提点）
- **配置改动**：
  - `network_g.v3_opt.freeze_encoder_forever: false`（由 `true` 改为 `false`，放开 `RG1 + RG2` 梯度）
  - `train.freeze_backbone_iters: 500`（前 500 iter 冻结 `backbone.*` 梯度，让 `Stage 1 + Stage 2` 零初始化分支先平稳起势，避免冲坏预训练底座）
  - `train.backbone_lr: 2.0e-5`（对 `backbone.*` 使用低学习率精细适配 H/L 区域幅值与特征分布）
  - 可选增强（Plan B）：开启解码适配 `network_g.v3_opt.dec_adapt_opt.enabled: true`、`tune_tail_conv: true`，配合 `train.lora_lr: 8.0e-5`
- **显存控制注意**：
  - 取消 `freeze_encoder_forever` 后，`RG1 + RG2` 将开启反向传播激活保存；务必同时开启 `network_g.checkpoint_rg_pair: true` 并保持 `network_g.train_frame_chunk_size: 11`（源码会自动对每个 11 帧块做 `torch.utils.checkpoint`）。
  - 实测显存需在新卡上重新压测确定最大 `batch_size_per_gpu`（32GB 显存建议从 `bs=4~6` 起测；48GB/80GB 显存可上 `bs=8~16`）。

### 修改 2：引入结构与高频复合损失（专治 SSIM V 谷）
- **配置改动**：
  - 保留主像素损失 `CharbonnierLoss (loss_weight: 1.0)` + `mse_loss_weight: 2.0`
  - 开启原生 SSIM 损失：`train.ssim_loss_weight: 0.08`（范围建议 `0.05 ~ 0.10`；与 BasicSR 11×11 高斯核口径完全一致）
  - 在 `train.extra_losses` 中追加去直流 Haar 小波高频损失 `SWTLoss`（强化 `LH/HL/HH` 高频边缘与散射纹理，不干扰 `LL` 直流均值）：
    ```yaml
    extra_losses:
      - type: DirectionalOverlapLoss
        log_key: l_dir_overlap
        loss_weight: 0.05
        symmetric: true
        num_frames: 33
        frame_height: 128
        frame_width: 128
        frame_step: 8
        grid_w: 16
        logic_length: 384.0
        valid_margin: 86.0
        aperture_length: 150.0
        h_intervals: *id001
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

### 修改 3：下调学习率、拉长有效训练周期并加密验证点
- **配置改动**（以单卡有效全局 `batch_size = 8` 为基准；若换卡调整总 batch，按 `lr_new = lr_base * sqrt(bs_new / 8)` 微调）：
  - `train.optim_g.lr: 1.2e-4`（序列模块主学习率，由 `3.35e-4` 大幅下调，避免前期震荡过拟合）
  - `train.backbone_lr: 2.0e-5`（底座差异化学习率）
  - `train.total_iter: 4000`（`bs=8` 下约 `11.9 epoch`，`scheduler.periods: [4000]`，`eta_min: 1.0e-6`）
  - `train.warmup_iter: 200`
  - `val.val_iters: [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000]`（加密至每 `500 iter` 验证一次，精准捕捉峰值并配合 `prune_checkpoints.py` 自动保留最佳 `net_g_best_psnr.pth`）
  - `logger.save_checkpoint_iters: [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000]`

### 修改 4：开启孔径感知 `L_core` 空间倾斜加权
- **配置改动**：
  - `train.spatial_weight_mode: aperture`（按连续合成孔径质量 `1 - q_ap` 自动给低采样像素更高权重，且均值严格归一化为 `1.0`）
  - `train.l_region_weight: 1.8`（稳健推荐 `1.5 ~ 2.0`，直接把像素损失与 `SWTLoss` 的优化重心向 `QL=1.5` 中心带倾斜）
  - `train.f4_frame_weight: 1.2`（注意源码中该参数自动作用于 `self.center_frame`，在 33 帧几何下即中心纯 L 帧 `F16`）

---

## 四、推荐两档实验方案对照（优先跑 Plan A）

建议新环境优先以 **Plan A（稳健核心版）** 跑通 `qh2p5_ql1p5`；若预算充裕，可并行/接续跑 **Plan B（全开冲顶版）** 或同步重训 `q2` 作为严格同口径上限对照。

| 配置项 | 初版 `04_V31`（已跑） | **Plan A：稳健核心版（首选）** | **Plan B：全开冲顶版（可选）** |
| :--- | :---: | :---: | :---: |
| 新建 YAML 建议名 | `04_V31_E2_WDSR_s42.yml` | `04b_V31_Retrain_PlanA_s42.yml` | `04c_V31_Retrain_PlanB_s42.yml` |
| `freeze_encoder_forever` | `true` | **`false`** | **`false`** |
| `checkpoint_rg_pair` | `false` | **`true`** | **`true`** |
| `dec_adapt_opt.enabled` | `false` | `false` | **`true`**（`lora_lr: 8.0e-5`） |
| `freeze_backbone_iters` | `0` | **`500`** | **`500`** |
| `optim_g.lr` (seq) | `3.351e-4` | **`1.2e-4`** | **`1.2e-4`** |
| `backbone_lr` | `null` | **`2.0e-5`** | **`2.0e-5`** |
| `ssim_loss_weight` | `0.0` | **`0.08`** | **`0.10`** |
| `SWTLoss` (`extra_losses`) | 无 | **`0.018`**（`use_spatial_weight: true`） | **`0.020`**（`use_spatial_weight: true`） |
| `l_region_weight` / `f4_frame_weight` | `1.0` / `1.0` | **`1.8` / `1.2`** | **`2.0` / `1.3`** |
| `total_iter` / `val_iters` | `3000` / 每 `1k` | **`4000` / 每 `500`** | **`5000` / 每 `500`** |

### Plan A 关键增量 YAML 片段（基于 `options/SAR/33_step32_128/qh2p5_ql1p5/04_V31_E2_WDSR_s42.yml` 修改）

```yaml
name: 33_step32_128_qh2p5_ql1p5_04b_v31_retrain_planA_s42

network_g:
  # ... 其余字段保持不变 ...
  v3_opt:
    enabled: true
    freeze_encoder_forever: false
    # ... stage1_opt / stage2_opt / dec_adapt_opt 保持不变 ...
  checkpoint_rg_pair: true
  train_frame_chunk_size: 11
  eval_frame_batch_size: 33

path:
  # 复用已训好的 01_A_init 最优权重热启（避免从零重训单帧底座）
  pretrain_backbone_g: experiments/33_step32_128_qh2p5_ql1p5_01_a_init_s42/models/net_g_best_psnr.pth
  strict_load_g: true
  param_key_g: params_ema

train:
  total_iter: 4000
  warmup_iter: 200
  ema_decay: 0.999
  ema_warmup: true
  amp_dtype: bf16
  freeze_backbone_iters: 500
  grad_clip_norm: 1.0
  backbone_lr: 2.0e-05
  mse_loss_weight: 2.0
  l_region_weight: 1.8
  f4_frame_weight: 1.2
  spatial_weight_mode: aperture
  overlap_consistency_weight: 0.0
  grad_loss_weight: 0.0
  ssim_loss_weight: 0.08
  optim_g:
    type: Adam
    lr: 0.00012
    weight_decay: 0
    betas: [0.9, 0.99]
  scheduler:
    type: CosineAnnealingRestartLR
    periods: [4000]
    restart_weights: [1]
    eta_min: 1.0e-06
  extra_losses:
    - type: DirectionalOverlapLoss
      log_key: l_dir_overlap
      loss_weight: 0.05
      symmetric: true
      num_frames: 33
      frame_height: 128
      frame_width: 128
      frame_step: 8
      grid_w: 16
      logic_length: 384.0
      valid_margin: 86.0
      aperture_length: 150.0
      h_intervals: *id001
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

val:
  val_freq: 4000
  val_iters: [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000]
```

---

## 五、新算力环境迁移与执行清单

### 5.1 必带走的最小文件包（换机零重复工作）
1. **代码仓库**：当前分支 `feat/33_step32_128`（包含完整通用几何、划分文件 `docs/33_step32_128/splits/{train,val,test}.txt`、统一评估脚本 `scripts/eval_33_step32_128.py` 与出图脚本 `scripts/plot_33_step32_128_eval.py`）。
2. **数据集压缩包**（位于 `/data/home/dg007034/dataset_range_2dsft_seg512_step32_stride480_128x128/`）：
   - 共享 GT：`GT.tar.gz`（1.6 GB）
   - Group A 对应 LQ：`range_2d_sft_q2_s0_fr1p3_fa0p4_phi0_lp0p99_hp99p9_roi600.tar.gz` 与 `range_2d_sft_qh2p5_ql1p5_s1_fr0p9_fa0p5_phi0_lp0p99_hp99p9_roi600_eb64.tar.gz`（各 ~1.6 GB）
   - 若后续扩展 Group B/C，一并拷贝其余 4 个 `.tar.gz`
3. **热启权重与对照组最佳权重**（总计仅 ~1.25 GB，位于 `experiments/33_step32_128_*/models/net_g_best_psnr.pth`）：
   - **必带热启底座**：`experiments/33_step32_128_qh2p5_ql1p5_01_a_init_s42/models/net_g_60000.pth`（及软链 `net_g_best_psnr.pth`），免去重跑 13 小时的 `01_A_init`；
   - 其余 7 个 Group A 权重建议一并带走，以便新环境直接复现与新模型同屏对比评估。

### 5.2 新环境运行前检查与显存/I/O 要点
1. **避免共享盘小文件 I/O 瓶颈**：如新环境有本地 NVMe SSD 或足够大的 `/dev/shm`（至少 10 GB 空闲），优先解压至本地盘或 `/dev/shm` 训练（可参考 `scripts/slurm/33_step32_128/run_train_single_gpu.slurm` 的 `USE_SHM=1` 逻辑）。
2. **不同 GPU 显存的 `batch_size_per_gpu` 建议起点**（解冻编码器 + `checkpoint_rg_pair: true` + `train_frame_chunk_size: 11`）：
   - **24 GB 卡**（如 3090/4090）：`bs = 3 ~ 4`，可配 `grad_accum_steps` 或按 `sqrt(bs/8)` 缩放学习率；
   - **32 GB 卡**（如 5090/V100）：`bs = 5 ~ 7`；
   - **48 GB / 80 GB 卡**（如 A6000/L40S/A100/H100）：`bs = 10 ~ 16`（同时可把 `eval_frame_batch_size` 保持 `33`，单卡约 4–6 小时即可跑完 `4000 iter`）。
   - 若多卡 DDP 训练，注意保持 `train_frame_chunk_size: 11` 与 `freeze_backbone_iters: 500`（`UCANSequenceModel` 已自动启用 `_set_static_graph()` 保障 DDP 安全）。

### 5.3 训练后统一评测与对比出图
训练完成后，执行：
1. 自动挑优剪枝与软链：
   ```bash
   python scripts/prune_checkpoints.py --exp-dir experiments/<新实验名>
   ```
2. 将新模型加入 `scripts/eval_33_step32_128.py`（或替换 `04_V31_E2_WDSR` 指向新权重），一键运行独立测试集 `city1_histeq` + 验证集 `sar_figure` 评估并重新生成全套 7 张图表：
   ```bash
   python -u scripts/eval_33_step32_128.py --out-dir docs/33_step32_128/eval_groupA_v2 --datasets q2,qh2p5_ql1p5 --splits test,val
   python -u scripts/plot_33_step32_128_eval.py --eval-dir docs/33_step32_128/eval_groupA_v2
   ```

### 5.4 后续向 Group B / C 推广
当 `Plan A` 在 `qh2p5_ql1p5` 上验证达标后，可直接按同一套超参模板复用至：
- **Group B（平均 `Q=2.5`）**：`q2p5` vs `qh3_ql2`
- **Group C（平均 `Q=3.0`）**：`q3` vs `qh4_ql2`
每组仅需训 `01_A_init`（热启底座）与 `V31_PlanA`（加选 `02_V5_Single` / `05_V5_APStat_Best` 作跨架构对照），即可形成完整三档平均采样率对照实验矩阵。
