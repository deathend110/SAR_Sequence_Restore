# `33×128×128` UCAN-V3.1 v2 自动化实验实时台账

> **执行环境**：`2 × RTX 4090 (24 GB)`，按用户指令绑定 `CUDA_VISIBLE_DEVICES=1,2`（避让 `GPU0`，预留 `GPU3`）  
> **数据缓存**：`/dev/shm/sar33_npy_cache/*.npy`（同步备份 `/var/tmp/cjz_sar33_npy_cache/`），7 套总计 `11.63 GiB`，随机抽检 `max_abs_diff = 0`  
> **划分方案**：严格无重叠空间划分（`train_sub=2274`、`buffer_excluded=129`、`val_id=277`、`val_ood=225`、`test=396`，最小距离向间距 `600 px > 512 px`，五集合两两零交集）  
> **零泄露铁律**：训练与选型仅依据 `val_id`（`val_ood` 作跨域鲁棒副监控），`city1_histeq` (`test.txt`) 绝对封存至阶段验收评测。

---

## Phase 0：基础设施、零解码缓存与 4090 显存标定

### 0.1 划分校验（`split_manifest_v2.json`）

| 场景 | `train_sub` | `buffer`（丢弃） | `val_id` | `range_gap_px` |
|---|---:|---:|---:|---:|
| `bangkok` | 442 | 34 | 68 | 600 |
| `city2_histeq` | 342 | 18 | 36 | 600 |
| `filed` | 475 | 19 | 57 | 600 |
| `port` | 580 | 29 | 58 | 600 |
| `suburb` | 435 | 29 | 58 | 600 |
| **合计** | **2,274** | **129** | **277** | **600 > 512** |

### 0.2 RTX 4090 显存探针标定实测（`vram_probe_4090.json`, ceiling=22.50 GB）

| 档位 | 最优单卡 `bs` | 2×4090 全局 `bs` | 峰值 Alloc / Resv | 单卡步时 / 吞吐 | 安全边际备注 |
|---|---:|---:|---:|---:|---|
| `01_A_init` (`BF16+TF32`) | **7** | **14** | **18.34 / 20.17 GB** | 456.5 ms (`15.34 img/s`) | `bs=8` 达 `23.01 GB [OVER]` |
| `02_V5_Single` (`BF16+TF32`) | **56** | **112** | **21.16 / 21.39 GB** | 464.7 ms (`120.51 img/s`) | `bs=60` 达 `22.89 GB [OVER]` |
| `V31_DecOnly` (`encoder_only`) | **8** | **16** | **20.04 / 22.06 GB** | 13.52 s (`0.59 seq/s`) | `bs=9` 达 `22.76 GB [OVER]` |
| `V31_FullUnfreeze` (`none`) | **7** | **14** | **20.40 / 21.53 GB** | 18.28 s (`0.38 seq/s`) | `bs=8` OOM |

### 0.3 回归单测与 DDP 冒烟记录

- `iter 0` 恒等误差：`all = 0.00e+00 (0.383M)`, `encoder_only = 0.00e+00 (0.735M)`, `none = 0.00e+00 (1.067M)`
- `backbone_lr` 解冻后爬坡：`iter15 = 9.985e-06 < iter20 = 1.988e-05`
- `.npy` mmap 数据集加载：`SARSequenceDataset val_id = 277`, `SARSingleDataset val_id = 9141`
- `prune_checkpoints.py --select-dataset val_id --keep-all-models`：通过（正确忽略 `val_ood` 干扰项，保留全部 `.pth` 并清理 `.state`）
- 双卡 DDP `static_graph` 冒烟（`CUDA_VISIBLE_DEVICES=1,2`）：**PASS**（`encoder_only` 与 `none` 两种模式 + `SSIMLoss + SWTLoss + DirectionalOverlapLoss` + 双轨验证 `val_id / val_ood` 全 15 项指标正常落盘，耗时 44s）

---

## Phase 1：Group A 同源双底座训练（进行中）

| 实验名 | 数据集 | 最优 Iter (`val_id`) | `val_id` PSNR / SSIM | `val_ood` PSNR / SSIM | 耗时 | 状态 |
|---|---|---:|---:|---:|---:|---|
| `sar33v2_qh2p5_ql1p5_01_a_init_s42` | `qh2p5_ql1p5` | - | - | - | - | Running |
| `sar33v2_q2_01_a_init_s42` | `q2` | - | - | - | - | Pending |
| `sar33v2_qh2p5_ql1p5_02_v5_single_s42` | `qh2p5_ql1p5` | - | - | - | - | Pending |
| `sar33v2_q2_02_v5_single_s42` | `q2` | - | - | - | - | Pending |

---

## Phase 2：`qh2p5_ql1p5` 渐进解冻三档消融（待更新）

（完成后记录 `val_id` / `val_ood` 决策数据、Gate 2 选型结论及最终 `test` 消融表）

---

## Phase 3：三组全矩阵（6 套 × 3 模型）（待更新）

---

## Phase 4：统一评测与论文级图表（待更新）
