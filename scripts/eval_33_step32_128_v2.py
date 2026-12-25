"""33x128x128 v2 统一高速评测脚本（直接读取 /dev/shm .npy 内存映射缓存）。

支持：
1. Phase 2 消融轨迹评测（val_id / val_ood，严格不碰 test）与定型后独立 test 评测；
2. Group A / B / C 全三组（6 套数据）× 3 核心模型（01_A_init, 02_V5_Single, 04_V31_v2）统一评测；
3. 输出 Raw / +Fusion、物理 12 条带 gH_band / gL_band / gH-gL (PSNR & SSIM)、重叠 MAD、
   isolate_F16 纯跨帧增益、396 序列配对 95% CI 与胜率、以及跨数据集 PSNR & SSIM Gap Closure。
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from basicsr.archs import build_network
from basicsr.data.sar_sequence_dataset import compute_grid_quality_tensor
from basicsr.metrics import calculate_metric
from basicsr.utils import tensor2img
from basicsr.utils.sar_geometry import SARGeometry, resolve_geometry_from_opt
from scripts.eval_33_step32_128 import (
    PSNR_OPT,
    SSIM_OPT,
    compute_regional_summary,
    fast_psnr_u8,
    float_seq_to_uint8,
    infer_model_sequence,
    load_eval_checkpoint,
    overlap_consistency_mad,
    overlap_fuse_float,
    paired_delta_stats,
)

SHM_ROOT = Path('/dev/shm/sar33_npy_cache')
SPLIT_PATHS = {
    'val_id': Path('docs/33_step32_128_v2/splits/val_id.txt'),
    'val_ood': Path('docs/33_step32_128_v2/splits/val_ood.txt'),
    'test': Path('docs/33_step32_128_v2/splits/test.txt'),
}
H_STRIP_IDX = [0, 1, 2, 3, 8, 9, 10, 11]
L_STRIP_IDX = [4, 5, 6, 7]


def load_split_indices(split_name: str, index_meta: dict) -> tuple[list[str], list[int]]:
    seqs = [l.strip() for l in SPLIT_PATHS[split_name].read_text(encoding='utf-8').splitlines() if l.strip()]
    name_to_idx = {n: i for i, n in enumerate(index_meta['sequence_names'])}
    return seqs, [name_to_idx[s] for s in seqs]


def eval_sequence_cpu(imgs_u8: np.ndarray, gt_u8: np.ndarray, geom: SARGeometry) -> dict:
    t_count = geom.num_frames
    step = geom.frame_step
    coarse_w = 32
    num_coarse = int(round(geom.logic_length)) // coarse_w  # 12
    p_list = np.empty(t_count, dtype=np.float64)
    s_list = np.empty(t_count, dtype=np.float64)
    c_psnr_sum = np.zeros(num_coarse, dtype=np.float64)
    c_ssim_sum = np.zeros(num_coarse, dtype=np.float64)
    c_cnt = np.zeros(num_coarse, dtype=np.float64)

    for t in range(t_count):
        pt, gt = imgs_u8[t], gt_u8[t]
        p_list[t] = fast_psnr_u8(pt, gt)
        s_list[t] = float(calculate_metric({'img': pt, 'img2': gt}, SSIM_OPT))
        if (t * step) % coarse_w == 0:
            base_cs = (t * step) // coarse_w
            for ck in range(geom.frame_width // coarse_w):
                cs = base_cs + ck
                c0, c1 = ck * coarse_w, (ck + 1) * coarse_w
                c_psnr_sum[cs] += fast_psnr_u8(pt[:, c0:c1], gt[:, c0:c1])
                c_ssim_sum[cs] += float(calculate_metric({'img': pt[:, c0:c1], 'img2': gt[:, c0:c1]}, SSIM_OPT))
                c_cnt[cs] += 1.0

    return {
        'p_list': p_list,
        's_list': s_list,
        'coarse_psnr': c_psnr_sum / np.maximum(c_cnt, 1.0),
        'coarse_ssim': c_ssim_sum / np.maximum(c_cnt, 1.0),
        'mad': overlap_consistency_mad(imgs_u8, geom),
    }


def summarize_variant(recs: list[dict], geom: SARGeometry) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    p_mat = np.stack([r['p_list'] for r in recs], axis=0)  # [N, 33]
    s_mat = np.stack([r['s_list'] for r in recs], axis=0)
    cp_mat = np.stack([r['coarse_psnr'] for r in recs], axis=0)  # [N, 12]
    cs_mat = np.stack([r['coarse_ssim'] for r in recs], axis=0)
    mads = np.asarray([r['mad'] for r in recs], dtype=np.float64)

    f_p = p_mat.mean(axis=0).tolist()
    f_s = s_mat.mean(axis=0).tolist()
    cp_m = cp_mat.mean(axis=0)
    cs_m = cs_mat.mean(axis=0)
    reg = compute_regional_summary(f_p, f_s, geom)
    gH_p = float(np.mean(cp_m[H_STRIP_IDX]))
    gL_p = float(np.mean(cp_m[L_STRIP_IDX]))
    gH_s = float(np.mean(cs_m[H_STRIP_IDX]))
    gL_s = float(np.mean(cs_m[L_STRIP_IDX]))

    summary = {
        **reg,
        'gH_band_psnr': gH_p,
        'gL_band_psnr': gL_p,
        'gH_minus_gL_psnr': gH_p - gL_p,
        'gH_band_ssim': gH_s,
        'gL_band_ssim': gL_s,
        'gH_minus_gL_ssim': gH_s - gL_s,
        'overlap_mad': float(np.mean(mads)),
        'f0_f32_psnr_mean': f_p,
        'f0_f32_ssim_mean': f_s,
        'ground_12strips_psnr': cp_m.tolist(),
        'ground_12strips_ssim': cs_m.tolist(),
    }
    seq_mean_p = p_mat.mean(axis=1)
    seq_lcore_p = p_mat[:, 12:21].mean(axis=1)
    seq_f16_p = p_mat[:, 16]
    return summary, seq_mean_p, seq_lcore_p, seq_f16_p


def eval_lq_baseline(lq_arr: np.ndarray, gt_arr: np.ndarray, seq_indices: list[int], geom: SARGeometry, workers: int = 8) -> dict:
    def _one(idx: int) -> dict:
        return eval_sequence_cpu(lq_arr[idx], gt_arr[idx], geom)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        recs = list(pool.map(_one, seq_indices))
    summary, seq_mean_p, seq_lcore_p, seq_f16_p = summarize_variant(recs, geom)
    return {
        'raw': summary,
        '_seq_raw_mean_p': seq_mean_p.tolist(),
        '_seq_raw_lcore_p': seq_lcore_p.tolist(),
        '_seq_raw_f16_p': seq_f16_p.tolist(),
    }


def _infer_chunked(
    net: torch.nn.Module,
    model_kind: str,
    lq_t: torch.Tensor,
    fids: torch.Tensor,
    tq: torch.Tensor,
    eval_chunk: int = 0,
    masked_source_frames: list[int] | None = None,
) -> np.ndarray:
    """支持对单帧 UCAN 分块推理以控制共享显卡峰值显存，数值与整批等价。"""
    if model_kind == 'ucan_single' and eval_chunk > 0 and lq_t.shape[1] > eval_chunk:
        outs = []
        for s0 in range(0, lq_t.shape[1], eval_chunk):
            outs.append(net(lq_t[0, s0:s0 + eval_chunk])[:, 0].detach().float().cpu().numpy())
        return np.concatenate(outs, axis=0)
    return infer_model_sequence(net, model_kind, lq_t, fids, tq, masked_source_frames=masked_source_frames)


def eval_one_model(
    *,
    cfg_path: Path,
    ckpt_path: Path,
    model_kind: str,
    is_sequence: bool,
    lq_arr: np.ndarray,
    gt_arr: np.ndarray,
    seq_indices: list[int],
    device: torch.device,
    workers: int = 8,
    run_isolate_f16: bool = True,
    max_seqs: int = 0,
    eval_chunk: int = 0,
) -> dict:
    opt = yaml.safe_load(cfg_path.read_text(encoding='utf-8'))
    geom = resolve_geometry_from_opt(opt)
    net_opt = dict(opt['network_g'])
    if eval_chunk > 0 and model_kind == 'ucan_seq':
        net_opt['eval_frame_batch_size'] = int(eval_chunk)
    net = build_network(net_opt).to(device).eval()
    used_key = load_eval_checkpoint(net, ckpt_path, opt)
    n_params = sum(p.numel() for p in net.parameters())

    sel = seq_indices[:max_seqs] if max_seqs > 0 else seq_indices
    fids = torch.arange(geom.num_frames, dtype=torch.long, device=device).unsqueeze(0)
    tq = compute_grid_quality_tensor(
        fids[0],
        grid_h=4,
        grid_w=geom.grid_w,
        frame_width=geom.frame_width,
        stride=geom.frame_step,
        h_intervals=geom.h_intervals,
    ).unsqueeze(0).to(device)
    masked_except_f16 = [t for t in range(geom.num_frames) if t != geom.center_frame]

    raw_recs: list[dict] = []
    fus_recs: list[dict] = []
    iso_f16_deltas: list[float] = []
    iso_f16_ssim_deltas: list[float] = []

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs_raw, futs_fus = [], []
        with torch.no_grad():
            for idx in sel:
                lq_u8 = lq_arr[idx]
                gt_u8 = gt_arr[idx]
                lq_t = torch.from_numpy(np.array(lq_u8, copy=True)).unsqueeze(0).unsqueeze(2).float().div_(255.0).to(device)
                pred_f = _infer_chunked(net, model_kind, lq_t, fids, tq, eval_chunk=eval_chunk)
                pred_u8 = float_seq_to_uint8(pred_f)
                fus_u8 = float_seq_to_uint8(overlap_fuse_float(pred_f, geom))
                futs_raw.append(pool.submit(eval_sequence_cpu, pred_u8, gt_u8, geom))
                futs_fus.append(pool.submit(eval_sequence_cpu, fus_u8, gt_u8, geom))

                if is_sequence and run_isolate_f16:
                    pred_iso = _infer_chunked(
                        net, model_kind, lq_t, fids, tq,
                        eval_chunk=eval_chunk, masked_source_frames=masked_except_f16,
                    )
                    iso_u8 = tensor2img([torch.from_numpy(np.ascontiguousarray(pred_iso[geom.center_frame], dtype=np.float32)).unsqueeze(0).unsqueeze(0)])
                    gt_c = gt_u8[geom.center_frame]
                    full_c = pred_u8[geom.center_frame]
                    iso_f16_deltas.append(fast_psnr_u8(full_c, gt_c) - fast_psnr_u8(iso_u8, gt_c))
                    iso_f16_ssim_deltas.append(
                        float(calculate_metric({'img': full_c, 'img2': gt_c}, SSIM_OPT))
                        - float(calculate_metric({'img': iso_u8, 'img2': gt_c}, SSIM_OPT))
                    )
        raw_recs = [f.result() for f in futs_raw]
        fus_recs = [f.result() for f in futs_fus]

    elapsed = time.perf_counter() - t0
    raw_sum, seq_raw_m, seq_raw_l, seq_raw_f = summarize_variant(raw_recs, geom)
    fus_sum, seq_fus_m, seq_fus_l, seq_fus_f = summarize_variant(fus_recs, geom)

    out = {
        'config': str(cfg_path),
        'checkpoint': str(ckpt_path),
        'used_param_key': used_key,
        'n_params': int(n_params),
        'n_seqs': len(sel),
        'elapsed_s': round(elapsed, 2),
        'raw': raw_sum,
        'fusion': fus_sum,
        'isolate_f16_psnr_gain': float(np.mean(iso_f16_deltas)) if iso_f16_deltas else None,
        'isolate_f16_ssim_gain': float(np.mean(iso_f16_ssim_deltas)) if iso_f16_ssim_deltas else None,
        '_seq_raw_mean_p': seq_raw_m.tolist(),
        '_seq_raw_lcore_p': seq_raw_l.tolist(),
        '_seq_raw_f16_p': seq_raw_f.tolist(),
        '_seq_fus_mean_p': seq_fus_m.tolist(),
        '_seq_fus_lcore_p': seq_fus_l.tolist(),
        '_seq_fus_f16_p': seq_fus_f.tolist(),
    }
    del net
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return out


def compute_gap_closure(hlh_val: float, fixed_val: float, lq_hlh_val: float, lq_fixed_val: float) -> float | None:
    denom = lq_fixed_val - lq_hlh_val
    if abs(denom) < 1e-9:
        return None
    return float((1.0 - (fixed_val - hlh_val) / denom) * 100.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', required=True, choices=['ablation', 'matrix'])
    parser.add_argument('--tags', default='qh2p5_ql1p5')
    parser.add_argument('--splits', default='val_id,val_ood')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--max-seqs', type=int, default=0)
    parser.add_argument('--all-ckpts', action='store_true', help='消融模式：评测每档全部 numbered .pth')
    parser.add_argument('--exp-list', default='', help='逗号分隔的 label=cfg_path:ckpt_path')
    parser.add_argument('--no-isolate', action='store_true')
    parser.add_argument('--eval-batch-chunk', type=int, default=0, help='共享显卡低显存推理分块（如 11），默认 0 表示整序列 33 帧')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index_meta = json.loads((SHM_ROOT / 'index.json').read_text(encoding='utf-8'))
    gt_arr = np.load(SHM_ROOT / 'GT.npy', mmap_mode='r')

    splits = [s.strip() for s in args.splits.split(',') if s.strip()]
    tags = [t.strip() for t in args.tags.split(',') if t.strip()]

    summary_all: dict = {'mode': args.mode, 'splits': splits, 'tags': tags, 'results': {}}

    for tag in tags:
        lq_arr = np.load(SHM_ROOT / f'{tag}.npy', mmap_mode='r')
        summary_all['results'][tag] = {}
        ref_cfg = yaml.safe_load(Path(f'options/SAR/33_step32_128_v2/{tag}/01_A_init_s42.yml').read_text(encoding='utf-8'))
        geom = resolve_geometry_from_opt(ref_cfg)

        jobs: list[tuple[str, Path, Path, str, bool]] = []
        if args.mode == 'matrix':
            specs = [
                ('01_A_init', Path(f'options/SAR/33_step32_128_v2/{tag}/01_A_init_s42.yml'), Path(f'experiments/sar33v2_{tag}_01_a_init_s42/models/net_g_best_psnr.pth'), 'ucan_single', False),
                ('02_V5_Single', Path(f'options/SAR/33_step32_128_v2/{tag}/02_V5_Single_s42.yml'), Path(f'experiments/sar33v2_{tag}_02_v5_single_s42/models/net_g_best_psnr.pth'), 'apstat_single', False),
                ('04_V31_v2', Path(f'options/SAR/33_step32_128_v2/{tag}/04_V31_v2_s42.yml'), Path(f'experiments/sar33v2_{tag}_04_v31_v2_s42/models/net_g_best_psnr.pth'), 'ucan_seq', True),
                ('05_Restormer', Path(f'options/SAR/33_step32_128_v2/{tag}/05_Restormer_s42.yml'), Path(f'experiments/sar33v2_{tag}_05_restormer_s42/models/net_g_best_psnr.pth'), 'ucan_single', False),
                ('06_BasicVSRPP', Path(f'options/SAR/33_step32_128_v2/{tag}/06_BasicVSRPP_s42.yml'), Path(f'experiments/sar33v2_{tag}_06_basicvsrpp_s42/models/net_g_best_psnr.pth'), 'video_baseline', True),
            ]
            for label, cfg_p, ckpt_p, kind, is_seq in specs:
                if ckpt_p.exists():
                    jobs.append((label, cfg_p, ckpt_p, kind, is_seq))
                else:
                    print(f'[WARN] Missing ckpt: {ckpt_p}', flush=True)
        else:
            for item in [x.strip() for x in args.exp_list.split(',') if x.strip()]:
                label, rest = item.split('=', 1)
                cfg_s, ckpt_s = rest.split(':', 1)
                cfg_p = Path(cfg_s)
                opt = yaml.safe_load(cfg_p.read_text(encoding='utf-8'))
                mt = opt['model_type']
                net_type = str((opt.get('network_g') or {}).get('type', ''))
                if mt == 'UCANModel' or (mt == 'APStatSingleModel' and net_type == 'Restormer'):
                    kind = 'ucan_single'
                elif mt == 'APStatSingleModel':
                    kind = 'apstat_single'
                elif mt == 'SARVideoBaselineModel':
                    kind = 'video_baseline'
                else:
                    kind = 'ucan_seq'
                is_seq = kind in ('ucan_seq', 'video_baseline')
                ckpt_p = Path(ckpt_s)
                if args.all_ckpts and ckpt_p.is_dir():
                    numbered = sorted(
                        (p for p in ckpt_p.iterdir() if re.fullmatch(r'net_g_(\d+)\.pth', p.name)),
                        key=lambda p: int(re.fullmatch(r'net_g_(\d+)\.pth', p.name).group(1)),
                    )
                    for npth in numbered:
                        it = re.fullmatch(r'net_g_(\d+)\.pth', npth.name).group(1)
                        jobs.append((f'{label}@{it}', cfg_p, npth, kind, is_seq))
                elif ckpt_p.exists():
                    jobs.append((label, cfg_p, ckpt_p, kind, is_seq))
                else:
                    print(f'[WARN] Missing ckpt: {ckpt_p}', flush=True)

        for sp in splits:
            seq_names, seq_idxs = load_split_indices(sp, index_meta)
            sel = seq_idxs[:args.max_seqs] if args.max_seqs > 0 else seq_idxs
            print(f'=== [{tag} | {sp}] LQ baseline ({len(sel)} seqs) ===', flush=True)
            sp_res = {'00_LQ': eval_lq_baseline(lq_arr, gt_arr, sel, geom, workers=args.workers)}
            lq_r = sp_res['00_LQ']['raw']
            print(
                f"  00_LQ      Mean={lq_r['mean_33_psnr']:.4f}/{lq_r['mean_33_ssim']:.4f} "
                f"L_core={lq_r['l_core_psnr']:.4f}/{lq_r['l_core_ssim']:.4f} "
                f"F16={lq_r['f16_psnr']:.4f}/{lq_r['f16_ssim']:.4f} "
                f"gH-gL={lq_r['gH_minus_gL_psnr']:+.4f}/{lq_r['gH_minus_gL_ssim']:+.4f}",
                flush=True,
            )

            for label, cfg_p, ckpt_p, kind, is_seq in jobs:
                print(f'--- [{tag} | {sp}] {label} ({ckpt_p.name}) ---', flush=True)
                res = eval_one_model(
                    cfg_path=cfg_p,
                    ckpt_path=ckpt_p,
                    model_kind=kind,
                    is_sequence=is_seq,
                    lq_arr=lq_arr,
                    gt_arr=gt_arr,
                    seq_indices=sel,
                    device=device,
                    workers=args.workers,
                    run_isolate_f16=(not args.no_isolate),
                    eval_chunk=args.eval_batch_chunk,
                )
                sp_res[label] = res
                r = res['raw']
                iso_s = f"{res['isolate_f16_psnr_gain']:+.4f}" if res['isolate_f16_psnr_gain'] is not None else 'n/a'
                print(
                    f"  {label:18s} Mean={r['mean_33_psnr']:.4f}/{r['mean_33_ssim']:.4f} "
                    f"H_anc={r['h_anchor_psnr']:.4f} L_core={r['l_core_psnr']:.4f}/{r['l_core_ssim']:.4f} "
                    f"F16={r['f16_psnr']:.4f}/{r['f16_ssim']:.4f} "
                    f"gH-gL={r['gH_minus_gL_psnr']:+.4f}/{r['gH_minus_gL_ssim']:+.4f} "
                    f"MAD={r['overlap_mad']:.3f} iso={iso_s} ({res['elapsed_s']:.1f}s)",
                    flush=True,
                )

            # 配对统计（若存在 04_V31_v2 与各对照基准）
            paired = {}
            if '04_V31_v2' in sp_res:
                v31 = sp_res['04_V31_v2']
                for ref_k in ('01_A_init', '02_V5_Single', '05_Restormer', '06_BasicVSRPP'):
                    if ref_k in sp_res:
                        paired[f'V31_vs_{ref_k}_mean_raw'] = paired_delta_stats(v31['_seq_raw_mean_p'], sp_res[ref_k]['_seq_raw_mean_p'])
                        paired[f'V31_vs_{ref_k}_lcore_raw'] = paired_delta_stats(v31['_seq_raw_lcore_p'], sp_res[ref_k]['_seq_raw_lcore_p'])
                        paired[f'V31_vs_{ref_k}_f16_raw'] = paired_delta_stats(v31['_seq_raw_f16_p'], sp_res[ref_k]['_seq_raw_f16_p'])
            if paired:
                sp_res['_paired_stats'] = paired

            # 清理体积较大的逐序列数组仅保留摘要（写入单独文件避免 JSON 膨胀）
            summary_all['results'][tag][sp] = {
                k: ({sk: sv for sk, sv in v.items() if not sk.startswith('_seq_')} if isinstance(v, dict) else v)
                for k, v in sp_res.items()
            }

    # 计算三组跨数据集 Gap Closure（若成对存在）
    pairs = [('qh2p5_ql1p5', 'q2', 'GroupA_avg2p0'), ('qh3_ql2', 'q2p5', 'GroupB_avg2p5'), ('qh4_ql2', 'q3', 'GroupC_avg3p0')]
    gap_closures = {}
    for hlh, fix, gname in pairs:
        if hlh in summary_all['results'] and fix in summary_all['results']:
            gap_closures[gname] = {}
            for sp in splits:
                rh = summary_all['results'][hlh].get(sp, {})
                rf = summary_all['results'][fix].get(sp, {})
                if '00_LQ' not in rh or '00_LQ' not in rf:
                    continue
                g_sp = {}
                for mk in ('01_A_init', '02_V5_Single', '04_V31_v2', '05_Restormer', '06_BasicVSRPP'):
                    if mk in rh and mk in rf:
                        g_sp[mk] = {
                            'l_core_psnr_gc_pct': compute_gap_closure(
                                rh[mk]['raw']['l_core_psnr'], rf[mk]['raw']['l_core_psnr'],
                                rh['00_LQ']['raw']['l_core_psnr'], rf['00_LQ']['raw']['l_core_psnr'],
                            ),
                            'f16_psnr_gc_pct': compute_gap_closure(
                                rh[mk]['raw']['f16_psnr'], rf[mk]['raw']['f16_psnr'],
                                rh['00_LQ']['raw']['f16_psnr'], rf['00_LQ']['raw']['f16_psnr'],
                            ),
                            'l_core_ssim_gc_pct': compute_gap_closure(
                                rh[mk]['raw']['l_core_ssim'], rf[mk]['raw']['l_core_ssim'],
                                rh['00_LQ']['raw']['l_core_ssim'], rf['00_LQ']['raw']['l_core_ssim'],
                            ),
                            'f16_ssim_gc_pct': compute_gap_closure(
                                rh[mk]['raw']['f16_ssim'], rf[mk]['raw']['f16_ssim'],
                                rh['00_LQ']['raw']['f16_ssim'], rf['00_LQ']['raw']['f16_ssim'],
                            ),
                        }
                gap_closures[gname][sp] = g_sp
    if gap_closures:
        summary_all['gap_closures'] = gap_closures

    out_json = out_dir / 'eval_summary_v2.json'
    out_json.write_text(json.dumps(summary_all, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Saved evaluation summary to {out_json}', flush=True)


if __name__ == '__main__':
    main()
