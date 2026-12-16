# `33_step32_128` 多数据集训练准备与操作指南

> **分支**：`feat/33_step32_128`（保持对旧 `9×512×512` 协议 100% 向后兼容）  
> **硬件配置**：单作业 `1 × RTX 5090 (32GB) + 16 CPU (80GB RAM)`，默认 `USE_SHM=1` 启动时 15 秒将共享 `GT.tar.gz` 与对应 `LQ` 包解压至计算节点 `/dev/shm` 内存盘，彻底消除 GPFS 小文件随机读瓶颈（也可传 `USE_SHM=0` 直读 `unpacked/`）。

---

## 1. 运行环境

- 项目虚拟环境：`.venv`（通过 `uv venv --system-site-packages` 继承超算已验证的 `~/.conda/envs/torch-cu130`，复用 **`Python 3.12.12` + `PyTorch 2.14.0+cu130` + `torchvision 0.29.0+cu130`** 适配 RTX 5090，并在 `.venv` 中独立补齐 `basicsr` 可编辑安装及 `opencv-python-headless`、`scipy`、`scikit-image`、`einops`、`tensorboard` 等依赖）。

---

## 2. 通用几何口径（`33 × 128 × 128`）

由 [sar_geometry.py](file:///data/home/dg007034/SAR_Sequence_Restore/basicsr/utils/sar_geometry.py) 统一管理，全部 5 个核心模型严格 1:1 整数对齐：

| 参数 | 取值 | 说明 |
|---|---|---|
| `num_frames` | `33` | `000.png`–`032.png`，中心帧 `F16`，右锚阈 `>= 17` |
| `frame_height × frame_width` | `128 × 128` | 原生全帧输入，不截高 |
| `frame_step` | `8 px` | 原 `step=32` 下采样 4×，重叠 `120 px`（`15/16`） |
| `grid_w` | `16` | 全分辨率条带宽 `8 px` = 1 步长；V3.1 WDSR `bw=16` 步长 `1`；V5 Latent `w_l=16` 步长 `1` |
| `logic_length` | `384.0` | `128 + 32 × 8`，三段 H-L-H 区间 `[0, 128) / [128, 256) / [256, 384)` |
| `valid_margin` / `aperture_length` | `86.0` / `150.0` | 与原 `344.0 / 600.0` 同比例缩放 4× |

---

## 3. 共享划分与 6 数据集三组对照

共享划分（见 [split_manifest.json](file:///data/home/dg007034/SAR_Sequence_Restore/docs/33_step32_128/splits/split_manifest.json)）：
- **总计**：`3,301` 序列（`108,933` 帧）
- **Train**（5 场景）：`2,680` 序列（`88,440` 帧，81.19%）
- **Val**（`sar_figure`）：`225` 序列（`7,425` 帧，6.82%）
- **Test**（`city1_histeq`）：`396` 序列（`13,068` 帧，12.00%）

三组等效平均采样率对照（配置目录 `options/SAR/33_step32_128/<tag>/`）：

| 对照组 | 等效均率 | H-L-H（`mode=hlh`） | 固定 Q（`mode=fixed_q`） | 压缩包状态 |
|---|---:|---|---|---|
| Group A | 2.0 | `qh2p5_ql1p5` | `q2` | 均已到位 |
| Group B | 2.5 | `qh3_ql2` | `q2p5` | 均已到位 |
| Group C | 3.0 | `qh4_ql2` | `q3` | 均已到位 |

> 全部 6 个数据集压缩包与共享 `GT.tar.gz` 均已落盘并登记至 [dataset_registry.json](file:///data/home/dg007034/SAR_Sequence_Restore/docs/33_step32_128/dataset_registry.json)；如后续增补新包，重新运行 `.venv/bin/python scripts/generate_33_step32_128_configs.py --datasets all` 即可刷新。

---

## 4. 每数据集 5 个核心代表模型

1. `01_A_init_s42.yml`：`UCANModel` 单帧底座（`120k` iter）
2. `02_V5_Single_s42.yml`：`APStatSingleModel` 原生 `128×128` 单阶段底座（`100k` iter）
3. `03_V2_HLR_v2_s42.yml`：`UCANSequenceModel` + 纯 `HLR_v2`（热启自 `01_A_init`，`20k` iter）
4. `04_V31_E2_WDSR_s42.yml`：`UCANSequenceModel` + `V31_E2_WDSR`（热启自 `01_A_init`，`20k` iter）
5. `05_V5_APStat_Best_s42.yml`：`APStatSequenceModel` + `S1_SceneStat`（热启自 `02_V5_Single`，`30k` 纯优化步）

---

## 5. 正式启动显卡后的执行命令清单（当前均未提交）

> **超算登录节点使用规范**：严禁在登录节点运行 PyTorch 程序、冒烟测试、显存探针、解压大压缩包或 >2 核编译；下述全部计算任务均通过 `sbatch` 提交到 `dg50` 计算节点执行。

### Step A：一键运行计算节点联合预检（5 模型 GPU 冒烟验证 + 5090 显存打满标定）
```bash
mkdir -p logs/slurm
sbatch scripts/slurm/33_step32_128/run_probe_vram.slurm
```
该短作业会先在 5090 上验证全部 5 个核心模型的 33×128×128 前向/反向/热启恒等与 33 帧分帧验证，通过后立即二分探测各模型最大安全 `batch_size`（峰值显存锁定 26–29 GB / 32 GB），并把推荐 `batch_size` 与按 $\sqrt{\text{bs}}$ 缩放的 `lr` 写入 `docs/33_step32_128/vram_probe_5090.json` 且自动回填到 `options/SAR/33_step32_128/` 下全部 YAML。

### Step B/C：一键按数据集编排提交（支持 `--dry-run` 预演或 `afterok` 自动串联底座与序列）
```bash
# 先干跑核对命令（默认不提交）
bash scripts/slurm/33_step32_128/submit_dataset.sh q2

# 确认后提交（方式 1：先交底座，方式 2：--chain 直接用 SLURM afterok 自动串联）
bash scripts/slurm/33_step32_128/submit_dataset.sh q2 --stage1 --submit
bash scripts/slurm/33_step32_128/submit_dataset.sh q2 --chain --submit
```
*(若某重型序列任务希望双卡提速，可改用 `scripts/slurm/33_step32_128/run_train_multi_gpu.slurm`。)*
