"""33x128x128 (step=8, canvas=384) 单比特 SAR 序列统一评估脚本。

支持在单一 GPU 作业内对 Group A（q2 与 qh2p5_ql1p5）的 LQ 基线及 4 个核心模型
（01_A_init, 02_V5_Single, 04_V31_E2_WDSR, 05_V5_APStat_Best）执行完全一致的评估：
  - 逐帧 F0..F32 PSNR / SSIM（raw 与 +Fusion）及区域分解（H_anchor / H_edge / Transition / L_core / F16 / V_depth）；
  - 48 条 8px 物理地面条带 PSNR 与 12 条 32px 物理地面条带 PSNR/SSIM；
  - 精确全帧对重叠区一致性 MAD（基于排序恒等式向量化）；
  - 序列模型 isolate_F16 跨帧隔离消融（屏蔽除 F16 外全部 32 帧，验证纯跨帧增益）；
  - 按序列配对差值、95% 置信区间与胜率统计，以及 qh2p5_ql1p5 相对 q2 的逐帧 Gap Closure；
  - RTX 5090 推理时延（P50/P95）、峰值显存与参数量；
  - 自动导出代表性测试序列的 F16 / F0 可视化样本（供后续绘图脚本直接渲染）。
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from basicsr.archs import build_network
from basicsr.data.sar_sequence_dataset import compute_grid_quality_tensor
from basicsr.metrics import calculate_metric
from basicsr.utils import img2tensor, tensor2img
from basicsr.utils.options import yaml_load
from basicsr.utils.sar_geometry import SARGeometry, resolve_geometry_from_opt

MODELS_SPEC = [
    {
        'key': '01_A_init',
        'label': '01_A_init (UCAN Single)',
        'short': 'A_init',
        'cfg_name': '01_A_init_s42.yml',
        'kind': 'ucan_single',
        'is_sequence': False,
    },
    {
        'key': '02_V5_Single',
        'label': '02_V5_Single (APStat Single)',
        'short': 'V5_Single',
        'cfg_name': '02_V5_Single_s42.yml',
        'kind': 'apstat_single',
        'is_sequence': False,
    },
    {
        'key': '04_V31_E2_WDSR',
        'label': '04_V31_E2_WDSR (UCAN Seq)',
        'short': 'V31_WDSR',
        'cfg_name': '04_V31_E2_WDSR_s42.yml',
        'kind': 'ucan_seq',
        'is_sequence': True,
    },
    {
        'key': '05_V5_APStat_Best',
        'label': '05_V5_APStat_Best (APStat Seq)',
        'short': 'V5_Best',
        'cfg_name': '05_V5_APStat_Best_s42.yml',
        'kind': 'apstat_seq',
        'is_sequence': True,
    },
]

SPLIT_FILES = {
    'test': Path('docs/33_step32_128/splits/test.txt'),
    'val': Path('docs/33_step32_128/splits/val.txt'),
}

PSNR_OPT = dict(type='calculate_psnr', crop_border=0, test_y_channel=False)
SSIM_OPT = dict(type='calculate_ssim', crop_border=0, test_y_channel=False)


def overlap_fuse_float(pred_float: np.ndarray, geom: SARGeometry) -> np.ndarray:
    """将 [T, H, W] 浮点预测按步长 frame_step 在全局画布上等权平均并裁回 T 帧。"""
    t_count, height, width = pred_float.shape
    canvas_w = int(round(geom.logic_length))
    step = geom.frame_step
    canvas_sum = np.zeros((height, canvas_w), dtype=np.float64)
    canvas_cnt = np.zeros((height, canvas_w), dtype=np.float64)
    for t in range(t_count):
        c0 = step * t
        canvas_sum[:, c0:c0 + width] += pred_float[t].astype(np.float64)
        canvas_cnt[:, c0:c0 + width] += 1.0
    fused = canvas_sum / np.maximum(canvas_cnt, 1.0)
    out = np.empty_like(pred_float, dtype=np.float64)
    for t in range(t_count):
        c0 = step * t
        out[t] = fused[:, c0:c0 + width]
    return out


def overlap_consistency_mad(frames_uint8: np.ndarray, geom: SARGeometry) -> float:
    """计算同地面条带在所有观测帧对 (t1 < t2) 间的精确平均绝对差（uint8 0-255 尺度）。

    利用排序恒等式 sum_{i<j} |x_i - x_j| = sum_r (2r - K + 1) x_(r) 将复杂度由 O(K^2) 降至 O(K log K)。
    """
    arr = frames_uint8.astype(np.float64)
    t_count, height, width = arr.shape
    step = geom.frame_step
    strips_per_frame = width // step
    num_global_strips = t_count + strips_per_frame - 1

    total_abs = 0.0
    total_pairs = 0
    for s in range(num_global_strips):
        t_start = max(0, s - strips_per_frame + 1)
        t_end = min(t_count, s + 1)
        k_obs = t_end - t_start
        if k_obs < 2:
            continue
        patches = np.stack(
            [arr[t, :, (s - t) * step:(s - t + 1) * step] for t in range(t_start, t_end)],
            axis=0,
        )  # [K, H, step]
        patches.sort(axis=0)
        weights = (2.0 * np.arange(k_obs, dtype=np.float64) - (k_obs - 1.0)).reshape(k_obs, 1, 1)
        total_abs += float(np.sum(weights * patches))
        total_pairs += (k_obs * (k_obs - 1) // 2) * height * step
    return total_abs / total_pairs if total_pairs > 0 else 0.0


def float_seq_to_uint8(pred_float: np.ndarray) -> np.ndarray:
    """与 BasicSR tensor2img 完全一致的 [0, 1] -> uint8 量化。"""
    t_count = pred_float.shape[0]
    out = np.empty_like(pred_float, dtype=np.uint8)
    for t in range(t_count):
        tensor = torch.from_numpy(np.ascontiguousarray(pred_float[t], dtype=np.float32)).unsqueeze(0).unsqueeze(0)
        out[t] = tensor2img([tensor])
    return out


def fast_psnr_u8(pred_u8: np.ndarray, gt_u8: np.ndarray) -> float:
    """与 calculate_psnr(crop_border=0) 数值等价的快速 PSNR。"""
    diff = pred_u8.astype(np.float64) - gt_u8.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse == 0.0:
        return float('inf')
    return 10.0 * math.log10((255.0 * 255.0) / mse)


def load_eval_checkpoint(net: torch.nn.Module, ckpt_path: Path, opt: dict) -> str:
    """按训练验证完全一致的优先级加载权重（ema_decay > 0 时优先 params_ema）。"""
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    param_key = (opt.get('path') or {}).get('param_key_g', 'params')
    prefer_ema = float((opt.get('train') or {}).get('ema_decay', 0) or 0) > 0

    used_key = str(param_key)
    if isinstance(ckpt, dict):
        if prefer_ema and 'params_ema' in ckpt:
            used_key = 'params_ema'
            state = ckpt['params_ema']
        elif param_key in ckpt:
            state = ckpt[param_key]
        elif 'params' in ckpt:
            used_key = 'params'
            state = ckpt['params']
        else:
            used_key = 'raw'
            state = ckpt
    else:
        used_key = 'raw'
        state = ckpt

    # 兼容可能残留的 module. 前缀
    if any(k.startswith('module.') for k in state.keys()):
        state = {k[7:] if k.startswith('module.') else k: v for k, v in state.items()}
    net.load_state_dict(state, strict=True)
    return used_key


def infer_model_sequence(
    net: torch.nn.Module,
    model_kind: str,
    lq_seq: torch.Tensor,
    frame_ids: torch.Tensor,
    token_quality: torch.Tensor,
    masked_source_frames: list[int] | None = None,
) -> np.ndarray:
    """对单条 [1, 33, 1, 128, 128] 序列执行推理，返回 [33, 128, 128] float32。"""
    if model_kind == 'ucan_single':
        # UCAN / Restormer 单帧底座：一次处理 33 帧 batch [33, 1, 128, 128]
        out = net(lq_seq[0])
        return out[:, 0].detach().float().cpu().numpy()
    if model_kind == 'apstat_single':
        # APStatFormer 单帧底座（use_scene_stat=False）：传入真实 frame_ids 生成孔径先验
        out = net(lq_seq, frame_ids=frame_ids)
        return out[0, :, 0].detach().float().cpu().numpy()
    if model_kind == 'video_baseline':
        # 通用视频/序列恢复基线（如 BasicVSRPPForSAR）：isolate_F16 时仅重复中心帧构造孤立序列输入
        if masked_source_frames is not None:
            center = lq_seq.shape[1] // 2
            lq_in = lq_seq[:, center:center + 1].expand_as(lq_seq).contiguous()
        else:
            lq_in = lq_seq
        out = net(lq_in)
        return out[0, :, 0].detach().float().cpu().numpy()
    # 序列模型（UCANSequence / APStatFormer+SceneStat）
    out = net(
        lq_seq,
        frame_ids=frame_ids,
        token_quality=token_quality,
        masked_source_frames=masked_source_frames,
    )
    return out[0, :, 0].detach().float().cpu().numpy()


def compute_regional_summary(per_frame_psnr: list[float], per_frame_ssim: list[float], geom: SARGeometry) -> dict:
    """按 33 帧物理区域（H_anchor / H_edge / Transition / L_core / F16）汇总指标。"""
    t_count = geom.num_frames
    c = geom.center_frame  # 16
    p = np.asarray(per_frame_psnr, dtype=np.float64)
    s = np.asarray(per_frame_ssim, dtype=np.float64)

    idx_h_anc = [0, t_count - 1]
    idx_h_edge = list(range(0, 5)) + list(range(t_count - 5, t_count))
    idx_trans = list(range(5, 12)) + list(range(21, 28))
    idx_l_core = list(range(12, 21))

    h_anc_p = float(np.mean(p[idx_h_anc]))
    f16_p = float(p[c])
    return {
        'mean_33_psnr': float(np.mean(p)),
        'mean_33_ssim': float(np.mean(s)),
        'h_anchor_psnr': h_anc_p,
        'h_anchor_ssim': float(np.mean(s[idx_h_anc])),
        'h_edge_psnr': float(np.mean(p[idx_h_edge])),
        'h_edge_ssim': float(np.mean(s[idx_h_edge])),
        'transition_psnr': float(np.mean(p[idx_trans])),
        'transition_ssim': float(np.mean(s[idx_trans])),
        'l_core_psnr': float(np.mean(p[idx_l_core])),
        'l_core_ssim': float(np.mean(s[idx_l_core])),
        'f16_psnr': f16_p,
        'f16_ssim': float(s[c]),
        'v_depth_psnr': float(h_anc_p - f16_p),
        'v_depth_lcore_psnr': float(h_anc_p - float(np.mean(p[idx_l_core]))),
    }


def evaluate_frames_metrics(
    imgs_u8: np.ndarray,
    gt_u8: np.ndarray,
    geom: SARGeometry,
) -> dict:
    """计算单条序列在指定输出（raw 或 fusion 或 LQ）上的全套逐帧与地面条带指标。"""
    t_count = geom.num_frames
    step = geom.frame_step
    strips_per_frame = geom.frame_width // step  # 16
    num_fine_strips = t_count + strips_per_frame - 1  # 48

    p_list, s_list = [], []
    # 48 条 8px 物理地面条带（直接计算 PSNR）
    fine_psnr_sum = np.zeros(num_fine_strips, dtype=np.float64)
    fine_psnr_cnt = np.zeros(num_fine_strips, dtype=np.float64)
    # 12 条 32px 物理地面条带（每条宽 32px >= 11px，可同时算 PSNR 与 SSIM）
    coarse_w = 32
    num_coarse = int(round(geom.logic_length)) // coarse_w  # 12
    coarse_psnr_sum = np.zeros(num_coarse, dtype=np.float64)
    coarse_ssim_sum = np.zeros(num_coarse, dtype=np.float64)
    coarse_cnt = np.zeros(num_coarse, dtype=np.float64)

    for t in range(t_count):
        pred_t = imgs_u8[t]
        gt_t = gt_u8[t]
        p_t = float(calculate_metric(dict(img=pred_t, img2=gt_t), PSNR_OPT))
        s_t = float(calculate_metric(dict(img=pred_t, img2=gt_t), SSIM_OPT))
        p_list.append(p_t)
        s_list.append(s_t)

        for k in range(strips_per_frame):
            gs = t + k
            c0 = k * step
            c1 = c0 + step
            fine_psnr_sum[gs] += fast_psnr_u8(pred_t[:, c0:c1], gt_t[:, c0:c1])
            fine_psnr_cnt[gs] += 1.0

        # 仅当帧起点对齐 32px 网格时（t % 4 == 0，覆盖 0..32 共 9 个锚位）累计 32px 粗条带，完全无偏覆盖全部 12 条
        if (t * step) % coarse_w == 0:
            base_cs = (t * step) // coarse_w
            for ck in range(geom.frame_width // coarse_w):
                cs = base_cs + ck
                c0 = ck * coarse_w
                c1 = c0 + coarse_w
                coarse_psnr_sum[cs] += fast_psnr_u8(pred_t[:, c0:c1], gt_t[:, c0:c1])
                coarse_ssim_sum[cs] += float(calculate_metric(dict(img=pred_t[:, c0:c1], img2=gt_t[:, c0:c1]), SSIM_OPT))
                coarse_cnt[cs] += 1.0

    return {
        'p_list': p_list,
        's_list': s_list,
        'fine_psnr': fine_psnr_sum / np.maximum(fine_psnr_cnt, 1.0),
        'coarse_psnr': coarse_psnr_sum / np.maximum(coarse_cnt, 1.0),
        'coarse_ssim': coarse_ssim_sum / np.maximum(coarse_cnt, 1.0),
        'mad': overlap_consistency_mad(imgs_u8, geom),
    }


def benchmark_model_latency(
    net: torch.nn.Module,
    model_kind: str,
    geom: SARGeometry,
    device: torch.device,
) -> dict:
    """在 RTX 5090 上测量单条 33x128x128 序列的纯网络与端到端(+Fusion) P50/P95 时延与峰值显存。"""
    if device.type != 'cuda':
        return {}
    dummy = torch.rand(1, geom.num_frames, 1, geom.frame_height, geom.frame_width, device=device)
    fids = torch.arange(geom.num_frames, dtype=torch.long, device=device).unsqueeze(0)
    tq = compute_grid_quality_tensor(
        fids[0],
        grid_h=4,
        grid_w=geom.grid_w,
        frame_width=geom.frame_width,
        stride=geom.frame_step,
        h_intervals=geom.h_intervals,
    ).unsqueeze(0).to(device)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for _ in range(5):
            _ = infer_model_sequence(net, model_kind, dummy, fids, tq)
    torch.cuda.synchronize()

    net_times, e2e_times = [], []
    with torch.no_grad():
        for _ in range(25):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred_f = infer_model_sequence(net, model_kind, dummy, fids, tq)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            _ = overlap_fuse_float(pred_f, geom)
            t2 = time.perf_counter()
            net_times.append((t1 - t0) * 1000.0)
            e2e_times.append((t2 - t0) * 1000.0)

    return {
        'net_p50_ms': float(np.percentile(net_times, 50)),
        'net_p95_ms': float(np.percentile(net_times, 95)),
        'fusion_e2e_p50_ms': float(np.percentile(e2e_times, 50)),
        'fusion_e2e_p95_ms': float(np.percentile(e2e_times, 95)),
        'peak_allocated_gib': float(torch.cuda.max_memory_allocated(device) / (1024 ** 3)),
        'peak_reserved_gib': float(torch.cuda.max_memory_reserved(device) / (1024 ** 3)),
    }


def paired_delta_stats(a: np.ndarray, b: np.ndarray) -> dict:
    """计算序列级配对差值 (a - b) 的均值、标准差、95% 正态/t 置信区间半宽与胜率。"""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    mean = float(np.mean(diff))
    std = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    ci95 = float(1.96 * std / math.sqrt(max(n, 1)))
    win_rate = float(np.mean(diff > 0.0))
    return {
        'n': int(n),
        'mean_delta': mean,
        'std_delta': std,
        'ci95_half': ci95,
        'win_rate': win_rate,
        'median_delta': float(np.median(diff)),
        'p10_delta': float(np.percentile(diff, 10)),
        'p90_delta': float(np.percentile(diff, 90)),
    }


def load_sequence_arrays(dataroot_lq: Path, dataroot_gt: Path, seq_name: str, num_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """读取单条序列的全部 33 帧 LQ 与 GT 灰度 uint8 数组 [33, H, W]。"""
    lq_frames, gt_frames = [], []
    for t in range(num_frames):
        lq_img = cv2.imread(str(dataroot_lq / seq_name / f'{t:03d}.png'), cv2.IMREAD_GRAYSCALE)
        gt_img = cv2.imread(str(dataroot_gt / seq_name / f'{t:03d}.png'), cv2.IMREAD_GRAYSCALE)
        if lq_img is None or gt_img is None:
            raise FileNotFoundError(f'Missing frame {t:03d}.png in {seq_name} ({dataroot_lq} / {dataroot_gt})')
        lq_frames.append(lq_img)
        gt_frames.append(gt_img)
    return np.stack(lq_frames, axis=0), np.stack(gt_frames, axis=0)


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def aggregate_model_records(
    seq_names: list[str],
    records_by_variant: dict[str, list[dict]],
    gt_mads: list[float],
    lq_mads: list[float],
    geom: SARGeometry,
) -> tuple[dict, list[dict], list[dict]]:
    """把单条序列指标列表聚合为模型级 summary、逐序列 CSV 与逐帧 CSV。"""
    t_count = geom.num_frames
    variants = list(records_by_variant.keys())
    variants_summary = {}
    for v in variants:
        recs = records_by_variant[v]
        p_mat = np.asarray([r['p_list'] for r in recs], dtype=np.float64)  # [N, 33]
        s_mat = np.asarray([r['s_list'] for r in recs], dtype=np.float64)  # [N, 33]
        fine_mat = np.asarray([r['fine_psnr'] for r in recs], dtype=np.float64)  # [N, 48]
        coarse_p_mat = np.asarray([r['coarse_psnr'] for r in recs], dtype=np.float64)  # [N, 12]
        coarse_s_mat = np.asarray([r['coarse_ssim'] for r in recs], dtype=np.float64)  # [N, 12]
        mads = np.asarray([r['mad'] for r in recs], dtype=np.float64)

        f_psnr_mean = p_mat.mean(axis=0).tolist()
        f_psnr_std = p_mat.std(axis=0).tolist()
        f_ssim_mean = s_mat.mean(axis=0).tolist()
        f_ssim_std = s_mat.std(axis=0).tolist()
        reg = compute_regional_summary(f_psnr_mean, f_ssim_mean, geom)
        variants_summary[v] = {
            **reg,
            'overlap_mad': float(np.mean(mads)),
            'f0_f32_psnr_mean': f_psnr_mean,
            'f0_f32_psnr_std': f_psnr_std,
            'f0_f32_ssim_mean': f_ssim_mean,
            'f0_f32_ssim_std': f_ssim_std,
            'ground_48strips_psnr': fine_mat.mean(axis=0).tolist(),
            'ground_12strips_psnr': coarse_p_mat.mean(axis=0).tolist(),
            'ground_12strips_ssim': coarse_s_mat.mean(axis=0).tolist(),
        }

    # 逐序列 CSV（用于配对差值、置信区间和分布绘图）
    seq_rows = []
    c = geom.center_frame
    for i, seq_name in enumerate(seq_names):
        row = {'sequence_name': seq_name, 'scene': seq_name.split('_rstart_')[0]}
        for v in variants:
            rec = records_by_variant[v][i]
            p = np.asarray(rec['p_list'], dtype=np.float64)
            s = np.asarray(rec['s_list'], dtype=np.float64)
            h_anc = 0.5 * (p[0] + p[t_count - 1])
            l_core = float(np.mean(p[12:21]))
            f16 = float(p[c])
            row[f'{v}_psnr_mean'] = float(np.mean(p))
            row[f'{v}_ssim_mean'] = float(np.mean(s))
            row[f'{v}_h_anc_psnr'] = float(h_anc)
            row[f'{v}_l_core_psnr'] = l_core
            row[f'{v}_f16_psnr'] = f16
            row[f'{v}_f16_ssim'] = float(s[c])
            row[f'{v}_v_depth'] = float(h_anc - f16)
            row[f'{v}_mad'] = float(rec['mad'])
        seq_rows.append(row)

    # 逐帧 CSV
    frame_rows = []
    for t in range(t_count):
        row = {'frame_idx': t, 'count': len(seq_names)}
        for v in variants:
            vs = variants_summary[v]
            row[f'{v}_psnr_mean'] = vs['f0_f32_psnr_mean'][t]
            row[f'{v}_psnr_std'] = vs['f0_f32_psnr_std'][t]
            row[f'{v}_ssim_mean'] = vs['f0_f32_ssim_mean'][t]
            row[f'{v}_ssim_std'] = vs['f0_f32_ssim_std'][t]
        frame_rows.append(row)

    overlap_mads = {
        'GT': float(np.mean(gt_mads)),
        'LQ': float(np.mean(lq_mads)),
        **{v: variants_summary[v]['overlap_mad'] for v in variants},
    }
    return {'variants': variants_summary, 'overlap_consistency_mad': overlap_mads}, seq_rows, frame_rows


def parse_lq_map(raw: str | None) -> dict[str, Path]:
    if not raw:
        return {}
    out = {}
    for item in raw.split(','):
        item = item.strip()
        if not item:
            continue
        k, v = item.split('=', 1)
        out[k.strip()] = Path(v.strip())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', default='docs/33_step32_128/eval_groupA')
    parser.add_argument('--datasets', default='q2,qh2p5_ql1p5')
    parser.add_argument('--splits', default='test,val')
    parser.add_argument('--dataroot-gt', default=None, help='覆盖 GT 路径（如计算节点 /dev/shm/GT）')
    parser.add_argument('--dataroot-lq-map', default=None, help='覆盖 LQ 路径，格式 tag=path,tag=path')
    parser.add_argument('--num-vis-samples', type=int, default=3)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets = [d.strip() for d in args.datasets.split(',') if d.strip()]
    splits = [s.strip() for s in args.splits.split(',') if s.strip()]
    lq_override_map = parse_lq_map(args.dataroot_lq_map)
    gt_override = Path(args.dataroot_gt) if args.dataroot_gt else None

    registry = json.loads(Path('docs/33_step32_128/dataset_registry.json').read_text(encoding='utf-8'))
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'[INFO] Unified 33x128x128 evaluation started on {device} | datasets={datasets} | splits={splits}')

    master_summary = {
        'geometry_tag': '33_step32_128',
        'device': torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu',
        'datasets': datasets,
        'splits': splits,
        'models': [m['key'] for m in MODELS_SPEC],
        'results': {},
        'paired_comparisons': {},
        'cross_dataset_gap': {},
    }

    # 缓存 per-sequence CSV 数据用于配对统计
    seq_table_cache: dict[tuple[str, str, str], list[dict]] = {}

    for ds_tag in datasets:
        master_summary['results'][ds_tag] = {}
        first_opt = yaml_load(f'options/SAR/33_step32_128/{ds_tag}/{MODELS_SPEC[0]["cfg_name"]}')
        geom = resolve_geometry_from_opt(first_opt)
        ds_first = next(iter(first_opt['datasets'].values()))
        dataroot_gt = gt_override or Path(ds_first['dataroot_gt'])
        dataroot_lq = lq_override_map.get(ds_tag) or Path(ds_first['dataroot_lq'])
        print(f'\n==================== Dataset: {ds_tag} ({registry[ds_tag]["mode"]}) ====================')
        print(f'[INFO] GT={dataroot_gt} | LQ={dataroot_lq}')

        base_fids = torch.arange(geom.num_frames, dtype=torch.long, device=device).unsqueeze(0)
        base_tq = compute_grid_quality_tensor(
            base_fids[0],
            grid_h=4,
            grid_w=geom.grid_w,
            frame_width=geom.frame_width,
            stride=geom.frame_step,
            h_intervals=geom.h_intervals,
        ).unsqueeze(0).to(device)
        isolate_mask_f16 = [t for t in range(geom.num_frames) if t != geom.center_frame]

        for split_name in splits:
            split_file = SPLIT_FILES[split_name]
            seq_names = [line.strip() for line in split_file.read_text(encoding='utf-8').splitlines() if line.strip()]
            print(f'\n--- Split: {split_name} ({len(seq_names)} seqs, {len(seq_names) * geom.num_frames} frames) ---')
            master_summary['results'][ds_tag][split_name] = {}

            # 预加载当前 (dataset, split) 的全部序列到内存（396*33*128*128*2 字节 ≈ 430 MB，极大提速）
            t_load = time.perf_counter()
            lq_cache: list[np.ndarray] = []
            gt_cache: list[np.ndarray] = []
            gt_mads: list[float] = []
            lq_mads: list[float] = []
            lq_recs: list[dict] = []
            lq_fus_recs: list[dict] = []
            for seq_name in seq_names:
                lq_u8, gt_u8 = load_sequence_arrays(dataroot_lq, dataroot_gt, seq_name, geom.num_frames)
                lq_cache.append(lq_u8)
                gt_cache.append(gt_u8)
                gt_mads.append(overlap_consistency_mad(gt_u8, geom))
                rec_lq = evaluate_frames_metrics(lq_u8, gt_u8, geom)
                lq_mads.append(rec_lq['mad'])
                lq_recs.append(rec_lq)
                # LQ 直接重叠融合基线（不含神经网络）
                lq_fus_f = overlap_fuse_float(lq_u8.astype(np.float32) / 255.0, geom)
                lq_fus_u8 = float_seq_to_uint8(lq_fus_f)
                lq_fus_recs.append(evaluate_frames_metrics(lq_fus_u8, gt_u8, geom))

            lq_agg, lq_seq_rows, lq_frame_rows = aggregate_model_records(
                seq_names, {'raw': lq_recs, 'fusion': lq_fus_recs}, gt_mads, lq_mads, geom
            )
            lq_out_dir = out_dir / ds_tag / split_name / '00_LQ'
            lq_out_dir.mkdir(parents=True, exist_ok=True)
            save_csv(lq_out_dir / 'metrics_per_sequence.csv', lq_seq_rows)
            save_csv(lq_out_dir / 'frame_position_summary.csv', lq_frame_rows)
            (lq_out_dir / 'summary.json').write_text(json.dumps(lq_agg, ensure_ascii=False, indent=2), encoding='utf-8')
            master_summary['results'][ds_tag][split_name]['00_LQ'] = lq_agg
            seq_table_cache[(ds_tag, split_name, '00_LQ')] = lq_seq_rows

            lq_raw_v = lq_agg['variants']['raw']
            print(
                f'[LQ    ] loaded+eval in {time.perf_counter() - t_load:.1f}s | '
                f'mean={lq_raw_v["mean_33_psnr"]:.4f}/{lq_raw_v["mean_33_ssim"]:.4f} | '
                f'H_anc={lq_raw_v["h_anchor_psnr"]:.4f} | L_core={lq_raw_v["l_core_psnr"]:.4f} | '
                f'F16={lq_raw_v["f16_psnr"]:.4f} | V_dep={lq_raw_v["v_depth_psnr"]:+.4f} | MAD={lq_raw_v["overlap_mad"]:.2f}'
            )

            # 为 test 集挑选 3 条代表性可视化序列（按 LQ F16 PSNR 20%/50%/80% 分位）
            vis_indices: list[int] = []
            vis_store: dict[str, np.ndarray] = {}
            vis_meta: list[dict] = []
            if split_name == 'test' and args.num_vis_samples > 0:
                lq_f16_arr = np.asarray([r['raw_f16_psnr'] for r in lq_seq_rows], dtype=np.float64)
                order = np.argsort(lq_f16_arr)
                quantiles = np.linspace(0.20, 0.80, args.num_vis_samples)
                vis_indices = [int(order[min(len(order) - 1, int(round(q * (len(order) - 1))))]) for q in quantiles]
                for vi in vis_indices:
                    vis_meta.append({
                        'seq_idx': vi,
                        'sequence_name': seq_names[vi],
                        'lq_f16_psnr': float(lq_f16_arr[vi]),
                    })
                vis_store['gt_f16'] = np.stack([gt_cache[vi][geom.center_frame] for vi in vis_indices], axis=0)
                vis_store['gt_f0'] = np.stack([gt_cache[vi][0] for vi in vis_indices], axis=0)
                vis_store['lq_f16'] = np.stack([lq_cache[vi][geom.center_frame] for vi in vis_indices], axis=0)
                vis_store['lq_f0'] = np.stack([lq_cache[vi][0] for vi in vis_indices], axis=0)

            # 依次评估 4 个训练好的模型
            for spec in MODELS_SPEC:
                m_key = spec['key']
                opt_path = Path(f'options/SAR/33_step32_128/{ds_tag}/{spec["cfg_name"]}')
                opt = yaml_load(str(opt_path))
                exp_name = opt['name']
                ckpt_path = Path(f'experiments/{exp_name}/models/net_g_best_psnr.pth')
                if not ckpt_path.is_file():
                    raise FileNotFoundError(f'Missing best checkpoint: {ckpt_path}')
                resolved_ckpt = ckpt_path.resolve().name

                net = build_network(opt['network_g']).to(device)
                loaded_key = load_eval_checkpoint(net, ckpt_path, opt)
                net.eval()
                total_params = sum(p.numel() for p in net.parameters())

                t_m0 = time.perf_counter()
                raw_recs, fus_recs = [], []
                iso_f16_psnrs, iso_f16_ssims = [], []
                vis_raw_f16, vis_fus_f16, vis_raw_f0 = [], [], []
                vis_idx_set = set(vis_indices)

                with torch.no_grad():
                    for idx, seq_name in enumerate(seq_names):
                        lq_u8 = lq_cache[idx]
                        gt_u8 = gt_cache[idx]
                        lq_t = torch.stack(
                            [img2tensor(np.ascontiguousarray(lq_u8[t, :, :, None]), bgr2rgb=False).div_(255.0) for t in range(geom.num_frames)],
                            dim=0,
                        ).unsqueeze(0).to(device)

                        pred_f = infer_model_sequence(net, spec['kind'], lq_t, base_fids, base_tq)
                        fus_f = overlap_fuse_float(pred_f, geom)
                        raw_u8 = float_seq_to_uint8(pred_f)
                        fus_u8 = float_seq_to_uint8(fus_f)

                        raw_recs.append(evaluate_frames_metrics(raw_u8, gt_u8, geom))
                        fus_recs.append(evaluate_frames_metrics(fus_u8, gt_u8, geom))

                        if idx in vis_idx_set:
                            vis_raw_f16.append((idx, raw_u8[geom.center_frame]))
                            vis_fus_f16.append((idx, fus_u8[geom.center_frame]))
                            vis_raw_f0.append((idx, raw_u8[0]))

                        # 对序列模型在 test 集上额外执行 isolate_F16（屏蔽全部其余 32 帧），测量纯跨帧贡献
                        if split_name == 'test' and spec['is_sequence']:
                            iso_f = infer_model_sequence(
                                net, spec['kind'], lq_t, base_fids, base_tq, masked_source_frames=isolate_mask_f16
                            )
                            iso_f16_u8 = float_seq_to_uint8(iso_f[geom.center_frame:geom.center_frame + 1])[0]
                            gt_f16 = gt_u8[geom.center_frame]
                            iso_f16_psnrs.append(float(calculate_metric(dict(img=iso_f16_u8, img2=gt_f16), PSNR_OPT)))
                            iso_f16_ssims.append(float(calculate_metric(dict(img=iso_f16_u8, img2=gt_f16), SSIM_OPT)))

                # 按 vis_indices 顺序存可视化帧
                if vis_indices:
                    m_raw_map = dict(vis_raw_f16)
                    m_fus_map = dict(vis_fus_f16)
                    m_f0_map = dict(vis_raw_f0)
                    vis_store[f'{m_key}_raw_f16'] = np.stack([m_raw_map[vi] for vi in vis_indices], axis=0)
                    vis_store[f'{m_key}_fusion_f16'] = np.stack([m_fus_map[vi] for vi in vis_indices], axis=0)
                    vis_store[f'{m_key}_raw_f0'] = np.stack([m_f0_map[vi] for vi in vis_indices], axis=0)

                latency_info = benchmark_model_latency(net, spec['kind'], geom, device) if split_name == 'test' else {}
                agg, seq_rows, frame_rows = aggregate_model_records(
                    seq_names, {'raw': raw_recs, 'fusion': fus_recs}, gt_mads, lq_mads, geom
                )
                agg.update({
                    'model_key': m_key,
                    'label': spec['label'],
                    'exp_name': exp_name,
                    'opt': str(opt_path),
                    'checkpoint': str(ckpt_path),
                    'resolved_checkpoint': resolved_ckpt,
                    'loaded_param_key': loaded_key,
                    'total_params': int(total_params),
                    'latency_memory': latency_info,
                    'eval_elapsed_sec': float(time.perf_counter() - t_m0),
                })
                if iso_f16_psnrs:
                    full_f16_p = agg['variants']['raw']['f16_psnr']
                    full_f16_s = agg['variants']['raw']['f16_ssim']
                    iso_p_mean = float(np.mean(iso_f16_psnrs))
                    iso_s_mean = float(np.mean(iso_f16_ssims))
                    agg['isolate_f16'] = {
                        'f16_psnr': iso_p_mean,
                        'f16_ssim': iso_s_mean,
                        'cross_frame_gain_psnr': float(full_f16_p - iso_p_mean),
                        'cross_frame_gain_ssim': float(full_f16_s - iso_s_mean),
                    }

                m_out_dir = out_dir / ds_tag / split_name / m_key
                m_out_dir.mkdir(parents=True, exist_ok=True)
                save_csv(m_out_dir / 'metrics_per_sequence.csv', seq_rows)
                save_csv(m_out_dir / 'frame_position_summary.csv', frame_rows)
                (m_out_dir / 'summary.json').write_text(json.dumps(agg, ensure_ascii=False, indent=2), encoding='utf-8')
                master_summary['results'][ds_tag][split_name][m_key] = agg
                seq_table_cache[(ds_tag, split_name, m_key)] = seq_rows

                rv = agg['variants']['raw']
                fv = agg['variants']['fusion']
                iso_str = ''
                if 'isolate_f16' in agg:
                    iso_str = f' | iso_F16_gain={agg["isolate_f16"]["cross_frame_gain_psnr"]:+.4f}'
                print(
                    f'[{spec["short"]:9s}] {resolved_ckpt} ({loaded_key}) in {agg["eval_elapsed_sec"]:.1f}s | '
                    f'raw={rv["mean_33_psnr"]:.4f}/{rv["mean_33_ssim"]:.4f} '
                    f'(H={rv["h_anchor_psnr"]:.4f}, Lc={rv["l_core_psnr"]:.4f}, F16={rv["f16_psnr"]:.4f}, V={rv["v_depth_psnr"]:+.4f}) | '
                    f'fus={fv["mean_33_psnr"]:.4f} (F16={fv["f16_psnr"]:.4f}) | MAD={rv["overlap_mad"]:.2f}{iso_str}'
                )

                del net
                gc.collect()
                if device.type == 'cuda':
                    torch.cuda.empty_cache()

            # 写出可视化样本 npz + 元信息
            if vis_indices:
                vis_dir = out_dir / 'vis_samples'
                vis_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(vis_dir / f'{ds_tag}_test_samples.npz', **vis_store)
                (vis_dir / f'{ds_tag}_test_samples_meta.json').write_text(
                    json.dumps(vis_meta, ensure_ascii=False, indent=2), encoding='utf-8'
                )

            # 计算当前 (dataset, split) 的核心序列级配对统计（V31 vs A_init, V5_Best vs V5_Single, V31 vs V5_Best）
            pair_key = f'{ds_tag}__{split_name}'
            master_summary['paired_comparisons'][pair_key] = {}
            pairs_to_compare = [
                ('04_V31_E2_WDSR_vs_01_A_init', '04_V31_E2_WDSR', '01_A_init'),
                ('05_V5_APStat_Best_vs_02_V5_Single', '05_V5_APStat_Best', '02_V5_Single'),
                ('04_V31_E2_WDSR_vs_05_V5_APStat_Best', '04_V31_E2_WDSR', '05_V5_APStat_Best'),
                ('01_A_init_vs_02_V5_Single', '01_A_init', '02_V5_Single'),
            ]
            for cname, ma, mb in pairs_to_compare:
                rows_a = seq_table_cache[(ds_tag, split_name, ma)]
                rows_b = seq_table_cache[(ds_tag, split_name, mb)]
                master_summary['paired_comparisons'][pair_key][cname] = {
                    'raw_mean_psnr': paired_delta_stats(
                        [r['raw_psnr_mean'] for r in rows_a], [r['raw_psnr_mean'] for r in rows_b]
                    ),
                    'raw_l_core_psnr': paired_delta_stats(
                        [r['raw_l_core_psnr'] for r in rows_a], [r['raw_l_core_psnr'] for r in rows_b]
                    ),
                    'raw_f16_psnr': paired_delta_stats(
                        [r['raw_f16_psnr'] for r in rows_a], [r['raw_f16_psnr'] for r in rows_b]
                    ),
                    'fusion_mean_psnr': paired_delta_stats(
                        [r['fusion_psnr_mean'] for r in rows_a], [r['fusion_psnr_mean'] for r in rows_b]
                    ),
                    'fusion_f16_psnr': paired_delta_stats(
                        [r['fusion_f16_psnr'] for r in rows_a], [r['fusion_f16_psnr'] for r in rows_b]
                    ),
                }

    # 计算跨数据集 Gap Closure：qh2p5_ql1p5 相对 q2 的差距收窄比例
    if 'q2' in master_summary['results'] and 'qh2p5_ql1p5' in master_summary['results']:
        for split_name in splits:
            gap_block = {}
            lq_q2 = master_summary['results']['q2'][split_name]['00_LQ']['variants']['raw']
            lq_hl = master_summary['results']['qh2p5_ql1p5'][split_name]['00_LQ']['variants']['raw']
            lq_lcore_gap = abs(lq_hl['l_core_psnr'] - lq_q2['l_core_psnr'])
            lq_f16_gap = abs(lq_hl['f16_psnr'] - lq_q2['f16_psnr'])
            lq_mean_gap = abs(lq_hl['mean_33_psnr'] - lq_q2['mean_33_psnr'])

            for m_key in ['00_LQ'] + [m['key'] for m in MODELS_SPEC]:
                gap_block[m_key] = {}
                for v in ('raw', 'fusion'):
                    q2_v = master_summary['results']['q2'][split_name][m_key]['variants'][v]
                    hl_v = master_summary['results']['qh2p5_ql1p5'][split_name][m_key]['variants'][v]
                    pf_diff = (
                        np.asarray(hl_v['f0_f32_psnr_mean']) - np.asarray(q2_v['f0_f32_psnr_mean'])
                    ).tolist()
                    d_mean = float(hl_v['mean_33_psnr'] - q2_v['mean_33_psnr'])
                    d_lcore = float(hl_v['l_core_psnr'] - q2_v['l_core_psnr'])
                    d_f16 = float(hl_v['f16_psnr'] - q2_v['f16_psnr'])
                    d_hanc = float(hl_v['h_anchor_psnr'] - q2_v['h_anchor_psnr'])
                    gap_block[m_key][v] = {
                        'delta_mean_psnr': d_mean,
                        'delta_h_anchor_psnr': d_hanc,
                        'delta_l_core_psnr': d_lcore,
                        'delta_f16_psnr': d_f16,
                        'per_frame_delta_psnr': pf_diff,
                        'l_core_gap_closure_vs_lq_pct': float((1.0 - abs(d_lcore) / max(lq_lcore_gap, 1e-9)) * 100.0),
                        'f16_gap_closure_vs_lq_pct': float((1.0 - abs(d_f16) / max(lq_f16_gap, 1e-9)) * 100.0),
                        'mean_gap_closure_vs_lq_pct': float((1.0 - abs(d_mean) / max(lq_mean_gap, 1e-9)) * 100.0),
                    }
            master_summary['cross_dataset_gap'][split_name] = gap_block

    summary_path = out_dir / 'eval_summary_all.json'
    summary_path.write_text(json.dumps(master_summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\n[DONE] Saved unified evaluation summary to {summary_path}')


if __name__ == '__main__':
    main()
