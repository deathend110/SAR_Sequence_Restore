"""v5.1 Step 0-A 零训练预实验脚本（基于 A_init 在 city1_histeq 484 seq 上执行，支持 torchrun 双卡并行）。

包含两项先于代码开发的实证检验：
1. 三项零训练统计上界 Oracle（F4 逐帧 GT 仿射拟合、GT 2D/径向 PSD Wiener 匹配、
   F0/F8 统计预测 F4 仿射参数的可实现版）；
2. 翻转一致性实测（在未用翻转训过的 A_init 上分别测水平方位镜像+帧倒序、
   垂直距离翻转的全 9 帧与 F4 PSNR/SSIM 跌幅）。

结果完整落盘至 docs/SAR_v5/results_v5/step0_preexp.json，不侵入既有评测代码。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import timedelta
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import distributed as dist

from basicsr.archs import build_network
from basicsr.metrics import calculate_metric
from basicsr.utils import img2tensor, tensor2img
from basicsr.utils.options import yaml_load


def float_to_u8(arr: np.ndarray) -> np.ndarray:
    """与 BasicSR tensor2img 完全对齐的 [0, 1] float -> uint8 转换。"""
    t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).unsqueeze(0).unsqueeze(0)
    return tensor2img([t])


def calc_psnr_ssim(pred_f: np.ndarray, gt_u8: np.ndarray) -> tuple[float, float]:
    """按 BasicSR 评测口径（uint8, crop_border=0）计算 PSNR 与 SSIM。"""
    pred_u8 = float_to_u8(pred_f)
    psnr_opt = dict(type='calculate_psnr', crop_border=0, test_y_channel=False)
    ssim_opt = dict(type='calculate_ssim', crop_border=0, test_y_channel=False)
    p = float(calculate_metric(dict(img=pred_u8, img2=gt_u8), psnr_opt))
    s = float(calculate_metric(dict(img=pred_u8, img2=gt_u8), ssim_opt))
    return p, s


def calc_psnr_only(pred_f: np.ndarray, gt_u8: np.ndarray) -> float:
    pred_u8 = float_to_u8(pred_f)
    psnr_opt = dict(type='calculate_psnr', crop_border=0, test_y_channel=False)
    return float(calculate_metric(dict(img=pred_u8, img2=gt_u8), psnr_opt))


def fit_affine(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float, np.ndarray]:
    """逐帧最优标量仿射拟合 min_{a,b} ||a * pred + b - gt||_2^2。"""
    p = pred.astype(np.float64)
    g = gt.astype(np.float64)
    pm = float(p.mean())
    gm = float(g.mean())
    dp = p - pm
    dg = g - gm
    var_p = float((dp * dp).mean())
    cov_pg = float((dp * dg).mean())
    a = cov_pg / (var_p + 1e-12)
    b = gm - a * pm
    out = np.clip(a * p + b, 0.0, 1.0).astype(np.float32)
    return float(a), float(b), out


def build_radial_bins(height: int, width: int, num_bins: int) -> np.ndarray:
    """构造 rfft2 频率网格对应的径向分箱索引 [H, W//2+1]。"""
    fy = np.fft.fftfreq(height, d=1.0)
    fx = np.fft.rfftfreq(width, d=1.0)
    gy, gx = np.meshgrid(fy, fx, indexing='ij')
    rad = np.sqrt(gy * gy + gx * gx)
    rad_max = float(np.sqrt(0.5 * 0.5 + 0.5 * 0.5))
    idx = np.floor(np.clip(rad / (rad_max + 1e-12), 0.0, 1.0) * num_bins).astype(np.int64)
    return np.clip(idx, 0, num_bins - 1)


def radial_wiener_oracle(
    pred: np.ndarray,
    gt: np.ndarray,
    bin_idx: np.ndarray,
    num_bins: int,
    preserve_dc: bool = False,
) -> np.ndarray:
    """给定 GT 的最优径向分箱实数 Wiener 频域滤波 Oracle。"""
    p = pred.astype(np.float64)
    g = gt.astype(np.float64)
    fp = np.fft.rfft2(p)
    fg = np.fft.rfft2(g)

    cross = np.real(fg * np.conj(fp))
    power = fp.real * fp.real + fp.imag * fp.imag

    flat_idx = bin_idx.reshape(-1)
    num = np.bincount(flat_idx, weights=cross.reshape(-1), minlength=num_bins)
    den = np.bincount(flat_idx, weights=power.reshape(-1), minlength=num_bins)
    gains = num / (den + 1e-12)
    gain_map = gains[bin_idx]
    if preserve_dc:
        gain_map = gain_map.copy()
        gain_map[0, 0] = 1.0

    rec = np.fft.irfft2(fp * gain_map, s=pred.shape)
    return np.clip(rec, 0.0, 1.0).astype(np.float32)


def radial_amp_match_oracle(
    pred: np.ndarray,
    gt: np.ndarray,
    bin_idx: np.ndarray,
    num_bins: int,
) -> np.ndarray:
    """基于 GT 径向功率谱幅度比 sqrt(PSD_GT(r) / PSD_pred(r)) 的纯幅谱匹配 Oracle（保留 DC）。"""
    p = pred.astype(np.float64)
    g = gt.astype(np.float64)
    fp = np.fft.rfft2(p)
    fg = np.fft.rfft2(g)

    pow_p = fp.real * fp.real + fp.imag * fp.imag
    pow_g = fg.real * fg.real + fg.imag * fg.imag
    flat_idx = bin_idx.reshape(-1)
    sp = np.bincount(flat_idx, weights=pow_p.reshape(-1), minlength=num_bins)
    sg = np.bincount(flat_idx, weights=pow_g.reshape(-1), minlength=num_bins)
    gains = np.sqrt((sg + 1e-12) / (sp + 1e-12))
    gain_map = gains[bin_idx]
    gain_map[0, 0] = 1.0
    rec = np.fft.irfft2(fp * gain_map, s=pred.shape)
    return np.clip(rec, 0.0, 1.0).astype(np.float32)


def separable_2d_wiener_oracle(pred: np.ndarray, gt: np.ndarray, bins_y: int = 8, bins_x: int = 8) -> np.ndarray:
    """8x8 正交二维频域分块最优 Wiener 滤波 Oracle。"""
    h, w = pred.shape
    fy = np.abs(np.fft.fftfreq(h, d=1.0)) * 2.0
    fx = np.fft.rfftfreq(w, d=1.0) * 2.0
    iy = np.clip(np.floor(fy * bins_y).astype(np.int64), 0, bins_y - 1)
    ix = np.clip(np.floor(fx * bins_x).astype(np.int64), 0, bins_x - 1)
    bin_2d = iy[:, None] * bins_x + ix[None, :]
    return radial_wiener_oracle(pred, gt, bin_2d, bins_y * bins_x, preserve_dc=False)


def extract_stats(arr: np.ndarray) -> np.ndarray:
    """提取一二阶与分位数统计量 [mu, std, q10, q50, q90]。"""
    flat = arr.astype(np.float64).reshape(-1)
    q10, q50, q90 = np.percentile(flat, [10.0, 50.0, 90.0])
    return np.array([float(flat.mean()), float(flat.std()), float(q10), float(q50), float(q90)], dtype=np.float64)


def _init_dist():
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    if world_size <= 1:
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        return False, 0, 1, device
    if not dist.is_initialized():
        backend = 'nccl' if torch.cuda.is_available() else 'gloo'
        dist.init_process_group(backend=backend, timeout=timedelta(seconds=7200))
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get('LOCAL_RANK', str(rank)))
    torch.cuda.set_device(local_rank)
    return True, rank, world_size, torch.device(f'cuda:{local_rank}')


def run_preexp(opt_path: Path, ckpt_path: Path, split_file: Path, out_path: Path):
    is_dist, rank, world_size, device = _init_dist()
    try:
        t0 = time.perf_counter()
        opt = yaml_load(str(opt_path))
        ds_opt = opt['datasets']['val']
        dataroot_lq = Path(ds_opt['dataroot_lq'])
        dataroot_gt = Path(ds_opt['dataroot_gt'])

        names = [line.strip() for line in split_file.read_text(encoding='utf-8').splitlines() if line.strip()]
        local_indices = list(range(rank, len(names), world_size))
        if rank == 0:
            print(
                f'[Step 0-A] Loading A_init from {ckpt_path}, world_size={world_size}, '
                f'{len(names)} sequences total ({len(local_indices)} on rank 0)...',
                flush=True,
            )

        net = build_network(opt['network_g']).to(device)
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        state = ckpt['params'] if isinstance(ckpt, dict) and 'params' in ckpt else ckpt
        net.load_state_dict(state, strict=True)
        net.eval()

        bin16 = build_radial_bins(512, 512, 16)
        bin64 = build_radial_bins(512, 512, 64)
        flip_modes = ('orig', 'hflip_rev', 'vflip')

        local_records = []

        with torch.no_grad():
            for local_pos, idx in enumerate(local_indices):
                seq_name = names[idx]
                lq_imgs = []
                gt_u8s = []
                for t in range(9):
                    p_lq = dataroot_lq / seq_name / f'{t:03d}.png'
                    p_gt = dataroot_gt / seq_name / f'{t:03d}.png'
                    im_l = cv2.imread(str(p_lq), cv2.IMREAD_GRAYSCALE)
                    im_g = cv2.imread(str(p_gt), cv2.IMREAD_GRAYSCALE)
                    if im_l is None or im_g is None:
                        raise RuntimeError(f'Failed to read {p_lq} or {p_gt}')
                    lq_imgs.append(img2tensor(np.ascontiguousarray(im_l[:, :, None]), bgr2rgb=False).div_(255.0))
                    gt_u8s.append(im_g)

                lq_batch = torch.stack(lq_imgs, dim=0).to(device)  # [9, 1, 512, 512]

                def _infer_chunked(x: torch.Tensor) -> torch.Tensor:
                    outs = [net(x[i:i + 1]).clamp(0.0, 1.0) for i in range(x.shape[0])]
                    return torch.cat(outs, dim=0)

                # 1) 原始前向
                pred_orig = _infer_chunked(lq_batch).cpu().numpy()[:, 0]
                # 2) 水平方位镜像 + 帧倒序
                lq_h = torch.flip(lq_batch, dims=[-1]).flip(dims=[0])
                pred_h = _infer_chunked(lq_h).flip(dims=[0]).flip(dims=[-1]).cpu().numpy()[:, 0]
                # 3) 垂直距离翻转
                lq_v = torch.flip(lq_batch, dims=[-2])
                pred_v = _infer_chunked(lq_v).flip(dims=[-2]).cpu().numpy()[:, 0]

                preds_by_mode = {'orig': pred_orig, 'hflip_rev': pred_h, 'vflip': pred_v}
                mode_psnr = {}
                mode_ssim = {}
                for m, p_arr in preds_by_mode.items():
                    ps_list, ss_list = [], []
                    for t in range(9):
                        pv, sv = calc_psnr_ssim(p_arr[t], gt_u8s[t])
                        ps_list.append(pv)
                        ss_list.append(sv)
                    mode_psnr[m] = ps_list
                    mode_ssim[m] = ss_list

                # ---- F4 统计上界 Oracle ----
                p0, p4, p8 = pred_orig[0], pred_orig[4], pred_orig[8]
                g4_u8 = gt_u8s[4]
                g4_f = g4_u8.astype(np.float32) / 255.0

                a_star, b_star, p4_aff = fit_affine(p4, g4_f)
                p_aff, s_aff = calc_psnr_ssim(p4_aff, g4_u8)

                p4_w16_only = radial_wiener_oracle(p4, g4_f, bin16, 16, preserve_dc=True)
                p4_amp_only = radial_amp_match_oracle(p4, g4_f, bin16, 16)
                p4_aff_w16 = radial_wiener_oracle(p4_aff, g4_f, bin16, 16, preserve_dc=False)
                p_aw16, s_aw16 = calc_psnr_ssim(p4_aff_w16, g4_u8)
                p4_aff_amp = radial_amp_match_oracle(p4_aff, g4_f, bin16, 16)
                p4_aff_w64 = radial_wiener_oracle(p4_aff, g4_f, bin64, 64, preserve_dc=False)
                p4_aff_2d = separable_2d_wiener_oracle(p4_aff, g4_f, 8, 8)

                # Oracle 3a: 零训练直接矩匹配（用 F0/F8 预测均值与标准差对齐 F4）
                mu_h = 0.5 * (float(p0.mean()) + float(p8.mean()))
                sd_h = 0.5 * (float(p0.std()) + float(p8.std()))
                mu_4, sd_4 = float(p4.mean()), float(p4.std())
                a_mm = sd_h / (sd_4 + 1e-8)
                b_mm = mu_h - a_mm * mu_4
                p4_mm = np.clip(a_mm * p4 + b_mm, 0.0, 1.0).astype(np.float32)
                p_mm, s_mm = calc_psnr_ssim(p4_mm, g4_u8)

                # 统计特征（用于跨序列 5-fold 块交叉验证预测 F4 仿射参数）
                s0 = extract_stats(p0)
                s8 = extract_stats(p8)
                s4 = extract_stats(p4)
                sh_mean = 0.5 * (s0 + s8)
                slq_h = 0.5 * (extract_stats(lq_imgs[0][0].numpy()) + extract_stats(lq_imgs[8][0].numpy()))
                slq_4 = extract_stats(lq_imgs[4][0].numpy())
                feat = np.concatenate([
                    [1.0],
                    sh_mean,
                    s4,
                    sh_mean - s4,
                    [sh_mean[1] / (s4[1] + 1e-6), sh_mean[0] / (s4[0] + 1e-6)],
                    slq_h - slq_4,
                ]).tolist()

                # 缓存 F4 pred 与 gt 的二阶充分统计量（避免跨 rank 传大图，同时精确计算任意仿射下的 MSE/PSNR）
                # 为保证与 uint8 BasicSR PSNR 完全一致，同时保存 uint8 量化后的 p4 与 g4 以便 rank 0 算精确 CV PSNR
                local_records.append({
                    'idx': idx,
                    'mode_psnr': mode_psnr,
                    'mode_ssim': mode_ssim,
                    'oracle_psnr': {
                        'base_f4': mode_psnr['orig'][4],
                        'oracle1_gt_affine': p_aff,
                        'oracle2_radial16_wiener_standalone': calc_psnr_only(p4_w16_only, g4_u8),
                        'oracle2_radial16_amp_match_standalone': calc_psnr_only(p4_amp_only, g4_u8),
                        'oracle1_plus_radial16_wiener': p_aw16,
                        'oracle1_plus_radial16_amp_match': calc_psnr_only(p4_aff_amp, g4_u8),
                        'oracle1_plus_radial64_wiener': calc_psnr_only(p4_aff_w64, g4_u8),
                        'oracle1_plus_2d_8x8_wiener': calc_psnr_only(p4_aff_2d, g4_u8),
                        'oracle3_zero_train_moment_match_f08': p_mm,
                    },
                    'oracle_ssim': {
                        'base_f4': mode_ssim['orig'][4],
                        'oracle1_gt_affine': s_aff,
                        'oracle1_plus_radial16_wiener': s_aw16,
                        'oracle3_zero_train_moment_match_f08': s_mm,
                    },
                    'feat': feat,
                    'ab_star': [a_star, b_star],
                    'p4_f16': p4.astype(np.float16),
                })

                if rank == 0 and ((local_pos + 1) % 30 == 0 or (local_pos + 1) == len(local_indices)):
                    elapsed = time.perf_counter() - t0
                    f4_base_now = np.mean([r['oracle_psnr']['base_f4'] for r in local_records])
                    f4_aff_now = np.mean([r['oracle_psnr']['oracle1_gt_affine'] for r in local_records])
                    f4_aw_now = np.mean([r['oracle_psnr']['oracle1_plus_radial16_wiener'] for r in local_records])
                    print(
                        f'  [rank0 {local_pos + 1}/{len(local_indices)}] elapsed={elapsed:.1f}s '
                        f'orig_F4={f4_base_now:.4f} aff_F4={f4_aff_now:.4f} aff+w16={f4_aw_now:.4f}',
                        flush=True,
                    )

        # 汇总各 rank 结果到 rank 0
        if is_dist:
            gathered = [None for _ in range(world_size)] if rank == 0 else None
            dist.gather_object(local_records, gathered, dst=0)
            if rank != 0:
                return
            all_records = [rec for part in gathered for rec in part]
        else:
            all_records = local_records

        all_records.sort(key=lambda r: r['idx'])
        assert len(all_records) == len(names)

        # Oracle 3b: 5-fold 空间块交叉验证岭回归预测 F4 仿射参数
        X = np.asarray([r['feat'] for r in all_records], dtype=np.float64)
        Y = np.asarray([r['ab_star'] for r in all_records], dtype=np.float64)
        n_seq = len(names)
        fold_ids = np.floor(np.arange(n_seq) * 5 / n_seq).astype(np.int64)
        ridge_lambda = 1e-2

        pred_ab_cv = np.zeros_like(Y)
        for f in range(5):
            tr, va = fold_ids != f, fold_ids == f
            xtr, ytr = X[tr], Y[tr]
            reg = ridge_lambda * np.eye(xtr.shape[1], dtype=np.float64)
            reg[0, 0] = 0.0
            w = np.linalg.solve(xtr.T @ xtr + reg, xtr.T @ ytr)
            pred_ab_cv[va] = X[va] @ w

        X_f4only = np.concatenate([X[:, :1], X[:, 6:11]], axis=1)
        pred_ab_f4only = np.zeros_like(Y)
        for f in range(5):
            tr, va = fold_ids != f, fold_ids == f
            xtr, ytr = X_f4only[tr], Y[tr]
            reg = ridge_lambda * np.eye(xtr.shape[1], dtype=np.float64)
            reg[0, 0] = 0.0
            w = np.linalg.solve(xtr.T @ xtr + reg, xtr.T @ ytr)
            pred_ab_f4only[va] = X_f4only[va] @ w

        cv_psnrs, cv_ssims, cv_f4only_psnrs = [], [], []
        for i, rec in enumerate(all_records):
            g4_u8 = cv2.imread(str(dataroot_gt / names[i] / '004.png'), cv2.IMREAD_GRAYSCALE)
            p4_f = rec['p4_f16'].astype(np.float32)
            a_hat, b_hat = pred_ab_cv[i]
            p_hat = np.clip(a_hat * p4_f + b_hat, 0.0, 1.0).astype(np.float32)
            pv, sv = calc_psnr_ssim(p_hat, g4_u8)
            cv_psnrs.append(pv)
            cv_ssims.append(sv)

            a0, b0 = pred_ab_f4only[i]
            p0_hat = np.clip(a0 * p4_f + b0, 0.0, 1.0).astype(np.float32)
            cv_f4only_psnrs.append(calc_psnr_only(p0_hat, g4_u8))

        # 汇总翻转一致性结果
        flip_summary = {}
        orig_9 = float(np.mean([v for r in all_records for v in r['mode_psnr']['orig']]))
        orig_f4 = float(np.mean([r['mode_psnr']['orig'][4] for r in all_records]))
        orig_f08 = 0.5 * (
            float(np.mean([r['mode_psnr']['orig'][0] for r in all_records]))
            + float(np.mean([r['mode_psnr']['orig'][8] for r in all_records]))
        )

        for m in flip_modes:
            p9 = float(np.mean([v for r in all_records for v in r['mode_psnr'][m]]))
            s9 = float(np.mean([v for r in all_records for v in r['mode_ssim'][m]]))
            pf4 = float(np.mean([r['mode_psnr'][m][4] for r in all_records]))
            sf4 = float(np.mean([r['mode_ssim'][m][4] for r in all_records]))
            pf08 = 0.5 * (
                float(np.mean([r['mode_psnr'][m][0] for r in all_records]))
                + float(np.mean([r['mode_psnr'][m][8] for r in all_records]))
            )
            flip_summary[m] = {
                'nine_frame_psnr': p9,
                'nine_frame_ssim': s9,
                'delta_nine_frame_psnr': p9 - orig_9,
                'f4_psnr': pf4,
                'f4_ssim': sf4,
                'delta_f4_psnr': pf4 - orig_f4,
                'f08_mean_psnr': pf08,
                'delta_f08_psnr': pf08 - orig_f08,
                'f0_f8_psnr': [float(np.mean([r['mode_psnr'][m][t] for r in all_records])) for t in range(9)],
            }

        # 汇总 Oracle 结果
        base_f4_mean = float(np.mean([r['oracle_psnr']['base_f4'] for r in all_records]))
        oracle_keys = list(all_records[0]['oracle_psnr'].keys())
        oracle_summary = {}
        for k in oracle_keys:
            m_val = float(np.mean([r['oracle_psnr'][k] for r in all_records]))
            s_val = (
                float(np.mean([r['oracle_ssim'][k] for r in all_records]))
                if k in all_records[0]['oracle_ssim']
                else None
            )
            oracle_summary[k] = {
                'f4_psnr': m_val,
                'delta_vs_base_f4': m_val - base_f4_mean,
                'f4_ssim': s_val,
            }
        oracle_summary['oracle3_cv_ridge_f08_to_f4_affine'] = {
            'f4_psnr': float(np.mean(cv_psnrs)),
            'delta_vs_base_f4': float(np.mean(cv_psnrs)) - base_f4_mean,
            'f4_ssim': float(np.mean(cv_ssims)),
            'corr_a': float(np.corrcoef(Y[:, 0], pred_ab_cv[:, 0])[0, 1]),
            'corr_b': float(np.corrcoef(Y[:, 1], pred_ab_cv[:, 1])[0, 1]),
        }
        oracle_summary['oracle3_cv_ridge_f4_only_affine'] = {
            'f4_psnr': float(np.mean(cv_f4only_psnrs)),
            'delta_vs_base_f4': float(np.mean(cv_f4only_psnrs)) - base_f4_mean,
            'delta_f08_over_f4only': float(np.mean(cv_psnrs)) - float(np.mean(cv_f4only_psnrs)),
        }
        oracle_summary['gt_affine_param_stats'] = {
            'a_mean': float(np.mean(Y[:, 0])),
            'a_std': float(np.std(Y[:, 0])),
            'b_mean': float(np.mean(Y[:, 1])),
            'b_std': float(np.std(Y[:, 1])),
        }

        aff_psd_gain = oracle_summary['oracle1_plus_radial16_wiener']['delta_vs_base_f4']
        vflip_drop_9 = orig_9 - flip_summary['vflip']['nine_frame_psnr']
        vflip_drop_f4 = orig_f4 - flip_summary['vflip']['f4_psnr']
        vflip_max_drop = max(vflip_drop_9, vflip_drop_f4)

        skip_step5_dict = bool(aff_psd_gain < 0.05)
        enable_range_flip = bool(vflip_max_drop <= 0.02)

        result = {
            'meta': {
                'opt': str(opt_path),
                'checkpoint': str(ckpt_path),
                'split_file': str(split_file),
                'num_sequences': len(names),
                'world_size': world_size,
                'elapsed_sec': round(time.perf_counter() - t0, 2),
            },
            'oracle_f4': oracle_summary,
            'flip_consistency': flip_summary,
            'decisions': {
                'oracle_affine_plus_radial16_wiener_gain_db': aff_psd_gain,
                'skip_step5_dict': skip_step5_dict,
                'vflip_drop_nine_frame_db': vflip_drop_9,
                'vflip_drop_f4_db': vflip_drop_f4,
                'vflip_max_drop_db': vflip_max_drop,
                'enable_range_flip': enable_range_flip,
                'aug_policy': '4x (horizontal azimuth mirror + frame reverse + vertical range flip)'
                if enable_range_flip
                else '2x (horizontal azimuth mirror + frame reverse only)',
            },
        }

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    finally:
        if is_dist and dist.is_initialized():
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--opt', default='options/SAR/train_ucan_a_init_scene_v1.yml')
    parser.add_argument('--ckpt', default='experiments/ucan_a_init_scene_v1/models/net_g_best_psnr.pth')
    parser.add_argument('--split-file', default='docs/UCAN_exp1/splits/scene_split_v1/test.txt')
    parser.add_argument('--out', default='docs/SAR_v5/results_v5/step0_preexp.json')
    args = parser.parse_args()
    run_preexp(Path(args.opt), Path(args.ckpt), Path(args.split_file), Path(args.out))


if __name__ == '__main__':
    main()
