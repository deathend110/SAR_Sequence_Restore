"""SAR 序列模型专用高速分布式验证：按完整序列分片、多线程逐帧拆解计算 PSNR/SSIM、物理地面带与重叠 MAD。"""

from concurrent.futures import ThreadPoolExecutor
import json
import math
import time
from os import path as osp
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist
from torch.utils.data import DataLoader

from basicsr.metrics import calculate_metric
from basicsr.utils import get_root_logger, imwrite, tensor2img


def _fast_psnr_u8(pred_u8: np.ndarray, gt_u8: np.ndarray) -> float:
    diff = pred_u8.astype(np.float64) - gt_u8.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse == 0.0:
        return 100.0
    return 10.0 * math.log10((255.0 * 255.0) / mse)


def _overlap_consistency_mad(frames_uint8: np.ndarray, step: int) -> float:
    """利用排序恒等式向量化计算全帧对重叠区精确平均绝对差（uint8 尺度）。"""
    arr = frames_uint8.astype(np.float64)
    t_count, height, width = arr.shape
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
        )
        patches.sort(axis=0)
        weights = (2.0 * np.arange(k_obs, dtype=np.float64) - (k_obs - 1.0)).reshape(k_obs, 1, 1)
        total_abs += float(np.sum(weights * patches))
        total_pairs += (k_obs * (k_obs - 1) // 2) * height * step
    return total_abs / total_pairs if total_pairs > 0 else 0.0


class SequenceDistributedValidationMixin:
    """按完整序列分片的分布式验证（禁止拼图，每帧位置与物理带独立归约）。"""

    def _run_sequence_inference(self, net, lq_seq, frame_ids, token_quality):
        """支持整帧与纵向同步切片两种推理模式。"""
        val_opt = self.opt.get('val', {})
        slice_h = val_opt.get('slice_eval_height')
        slice_stride = val_opt.get('slice_eval_stride') or slice_h

        if not slice_h or slice_h >= lq_seq.shape[-2]:
            return net(lq_seq, frame_ids=frame_ids, token_quality=token_quality)

        bsz, t_count, ch, height, width = lq_seq.shape
        acc = torch.zeros_like(lq_seq, dtype=torch.float32)
        cnt = torch.zeros((1, 1, 1, height, 1), dtype=torch.float32, device=lq_seq.device)

        starts = list(range(0, height - slice_h + 1, slice_stride))
        if starts[-1] + slice_h < height:
            starts.append(height - slice_h)

        for y0 in starts:
            y1 = y0 + slice_h
            pred_patch = net(lq_seq[:, :, :, y0:y1, :], frame_ids=frame_ids, token_quality=token_quality)
            acc[:, :, :, y0:y1, :] += pred_patch.float()
            cnt[:, :, :, y0:y1, :] += 1.0
        return acc / cnt

    def dist_validation(self, dataloader, current_iter, tb_logger, save_img):
        dataset = dataloader.dataset
        dataset_name = dataset.opt['name']
        rank, world_size = dist.get_rank(), dist.get_world_size()
        self._run_sequence_validation(dataset, dataset_name, current_iter, tb_logger, save_img, rank, world_size, is_dist=True)

    def nondist_validation(self, dataloader, current_iter, tb_logger, save_img):
        dataset = dataloader.dataset
        dataset_name = dataset.opt['name']
        self._run_sequence_validation(dataset, dataset_name, current_iter, tb_logger, save_img, rank=0, world_size=1, is_dist=False)

    def _run_sequence_validation(self, dataset, dataset_name, current_iter, tb_logger, save_img, rank, world_size, is_dist):
        logger = get_root_logger()
        exp_root = self.opt['path'].get('experiments_root')
        train_opt = self.opt.get('train') or {}
        val_opt = self.opt.get('val') or {}
        total_iter = train_opt.get('total_iter')
        val_freq = val_opt.get('val_freq')
        val_iters = {int(v) for v in (val_opt.get('val_iters') or [])}
        already_validated_at_total = (
            total_iter is not None
            and (
                (int(total_iter) in val_iters)
                if val_iters
                else (bool(val_freq) and int(total_iter) % int(val_freq) == 0)
            )
        )
        if (
            self.opt.get('is_train')
            and not save_img
            and total_iter is not None
            and int(current_iter) > int(total_iter)
            and already_validated_at_total
        ):
            if rank == 0:
                logger.info(f'Skip duplicate end-of-training validation at iter {current_iter}.')
            return

        metric_opts = self.opt['val'].get('metrics')
        metric_names = list(metric_opts) if metric_opts is not None else []
        n_metrics = len(metric_names)

        num_workers = int(val_opt.get('val_num_workers', 4)) if (self.device.type == 'cuda' and len(dataset) >= 16) else 0
        local_loader = DataLoader(
            dataset,
            batch_size=1,
            sampler=range(rank, len(dataset), world_size),
            num_workers=num_workers,
            pin_memory=(self.device.type == 'cuda' and num_workers > 0),
        )

        num_frames = int(getattr(dataset, 'num_frames', 9))
        geom = getattr(dataset, 'geom', None)
        can_compute_bands = (
            geom is not None
            and metric_opts is not None
            and 'psnr' in metric_opts
            and 'ssim' in metric_opts
            and num_frames == 33
            and geom.frame_width == 128
            and geom.frame_step == 8
            and int(round(geom.logic_length)) == 384
        )
        coarse_w = 32
        num_coarse = 12 if can_compute_bands else 0

        frame_sums = torch.zeros((num_frames, n_metrics), dtype=torch.float64, device=self.device)
        frame_counts = torch.zeros((num_frames, 1), dtype=torch.float64, device=self.device)
        # 物理 12 条带与 MAD 累加器（仅 33×128×128 协议启用，不影响旧 9×512）
        band_psnr_sums = np.zeros(num_coarse, dtype=np.float64)
        band_ssim_sums = np.zeros(num_coarse, dtype=np.float64)
        band_counts = np.zeros(num_coarse, dtype=np.float64)
        mad_sum = 0.0
        seq_count = 0

        start = time.perf_counter()
        if rank == 0:
            logger.info(
                f'Start sequence validation {dataset_name}: {len(dataset)} sequences '
                f'({len(dataset) * num_frames} frames), {world_size} ranks, workers={num_workers}.'
            )

        cpu_workers = int(val_opt.get('val_metric_workers', 8))
        pool = ThreadPoolExecutor(max_workers=cpu_workers) if (not save_img and cpu_workers > 1) else None
        try:
            for val_data in local_loader:
                seq_name = val_data['sequence_name'][0]
                self.feed_data(val_data)
                self.test()

                pred_seq = self.output[0].detach().cpu()  # [T, 1, H, W]
                gt_seq = self.gt[0].detach().cpu() if hasattr(self, 'gt') else None
                frame_ids = val_data['frame_ids'][0].tolist()
                del self.lq, self.output
                if hasattr(self, 'gt'):
                    del self.gt

                def _score_slot(slot_t):
                    slot, t = slot_t
                    sr_img = tensor2img([pred_seq[slot]])
                    gt_img = tensor2img([gt_seq[slot]]) if gt_seq is not None else None
                    metric_data = {'img': sr_img}
                    if gt_img is not None:
                        metric_data['img2'] = gt_img
                    vals = [float(calculate_metric(metric_data, metric_opts[name])) for name in metric_names]
                    c_updates = None
                    if can_compute_bands and gt_img is not None and (t * geom.frame_step) % coarse_w == 0:
                        base_cs = (t * geom.frame_step) // coarse_w
                        c_updates = []
                        for ck in range(geom.frame_width // coarse_w):
                            cs = base_cs + ck
                            c0 = ck * coarse_w
                            c1 = c0 + coarse_w
                            cp = _fast_psnr_u8(sr_img[:, c0:c1], gt_img[:, c0:c1])
                            cs_val = float(calculate_metric({'img': sr_img[:, c0:c1], 'img2': gt_img[:, c0:c1]}, metric_opts['ssim']))
                            c_updates.append((cs, cp, cs_val))
                    return t, sr_img, vals, c_updates

                slots = list(enumerate(frame_ids))
                results = list(pool.map(_score_slot, slots)) if pool is not None else [_score_slot(s) for s in slots]

                pred_u8_seq = np.empty((num_frames, pred_seq.shape[-2], pred_seq.shape[-1]), dtype=np.uint8) if can_compute_bands else None
                for t, sr_img, vals, c_updates in results:
                    if save_img:
                        if self.opt['is_train']:
                            save_img_path = osp.join(
                                self.opt['path']['visualization'], seq_name, f'{t:03d}_{current_iter}.png'
                            )
                        else:
                            suffix = self.opt['val'].get('suffix') or self.opt['name']
                            save_img_path = osp.join(
                                self.opt['path']['visualization'], dataset_name, seq_name, f'{t:03d}_{suffix}.png'
                            )
                        imwrite(sr_img, save_img_path)
                    for m_idx in range(n_metrics):
                        frame_sums[t, m_idx] += vals[m_idx]
                    frame_counts[t, 0] += 1.0
                    if pred_u8_seq is not None:
                        pred_u8_seq[t] = sr_img
                    if c_updates is not None:
                        for cs, cp, cs_val in c_updates:
                            band_psnr_sums[cs] += cp
                            band_ssim_sums[cs] += cs_val
                            band_counts[cs] += 1.0

                if pred_u8_seq is not None:
                    mad_sum += _overlap_consistency_mad(pred_u8_seq, geom.frame_step)
                    seq_count += 1
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

        packed = torch.cat([frame_sums, frame_counts], dim=1)
        if is_dist:
            dist.all_reduce(packed)

        extra_stats = {}
        if can_compute_bands:
            band_pack = torch.tensor(
                np.concatenate([band_psnr_sums, band_ssim_sums, band_counts, np.array([mad_sum, float(seq_count)])]),
                dtype=torch.float64,
                device=self.device,
            )
            if is_dist:
                dist.all_reduce(band_pack)
            bp = band_pack.cpu().numpy()
            bps = bp[:num_coarse] / np.maximum(bp[2 * num_coarse:3 * num_coarse], 1.0)
            bss = bp[num_coarse:2 * num_coarse] / np.maximum(bp[2 * num_coarse:3 * num_coarse], 1.0)
            mad_all = float(bp[-2] / max(bp[-1], 1.0))
            h_idx = [0, 1, 2, 3, 8, 9, 10, 11]
            l_idx = [4, 5, 6, 7]
            extra_stats = {
                'gH_band_psnr': float(np.mean(bps[h_idx])),
                'gL_band_psnr': float(np.mean(bps[l_idx])),
                'gH_minus_gL_psnr': float(np.mean(bps[h_idx]) - np.mean(bps[l_idx])),
                'gH_band_ssim': float(np.mean(bss[h_idx])),
                'gL_band_ssim': float(np.mean(bss[l_idx])),
                'gH_minus_gL_ssim': float(np.mean(bss[h_idx]) - np.mean(bss[l_idx])),
                'overlap_mad': mad_all,
            }

        total_counts = packed[:, -1]
        total_frames = int(total_counts.sum().item())

        if metric_opts is not None:
            per_frame_metrics = {}
            overall = {}
            for m_idx, name in enumerate(metric_names):
                vals = []
                for t in range(num_frames):
                    cnt_t = total_counts[t].item()
                    vals.append(packed[t, m_idx].item() / cnt_t if cnt_t > 0 else 0.0)
                per_frame_metrics[name] = vals
                overall[name] = float(packed[:, m_idx].sum().item() / max(total_frames, 1))

            regional_stats = {}
            if num_frames == 33 and 'psnr' in per_frame_metrics and 'ssim' in per_frame_metrics:
                p_arr = np.asarray(per_frame_metrics['psnr'], dtype=np.float64)
                s_arr = np.asarray(per_frame_metrics['ssim'], dtype=np.float64)
                h_anc = float(np.mean(p_arr[[0, 32]]))
                l_core_p = float(np.mean(p_arr[12:21]))
                l_core_s = float(np.mean(s_arr[12:21]))
                f16_p = float(p_arr[16])
                f16_s = float(s_arr[16])
                regional_stats = {
                    'mean_psnr': float(overall['psnr']),
                    'mean_ssim': float(overall['ssim']),
                    'h_anchor_psnr': h_anc,
                    'l_core_psnr': l_core_p,
                    'l_core_ssim': l_core_s,
                    'f16_psnr': f16_p,
                    'f16_ssim': f16_s,
                    'v_depth_psnr': float(h_anc - f16_p),
                    **extra_stats,
                }

            self.metric_results = overall
            self.per_frame_metric_results = per_frame_metrics

            if rank == 0:
                self._initialize_best_metric_results(dataset_name)
                for name, value in self.metric_results.items():
                    self._update_best_metric_result(dataset_name, name, value, current_iter)
                self._log_validation_metric_values(current_iter, dataset_name, tb_logger)

                if tb_logger and regional_stats:
                    for rk, rv in regional_stats.items():
                        if rk not in ('mean_psnr', 'mean_ssim'):
                            tb_logger.add_scalar(f'metrics/{dataset_name}/{rk}', rv, current_iter)

                primary_vals = per_frame_metrics[metric_names[0]]
                if num_frames <= 12:
                    show_indices = list(range(num_frames))
                else:
                    center = (num_frames - 1) // 2
                    show_indices = sorted({0, center // 2, center, center + (num_frames - 1 - center) // 2, num_frames - 1})
                f_str = ' | '.join(f'F{t}:{primary_vals[t]:.4f}' for t in show_indices)
                logger.info(f'Sequence per-frame {metric_names[0]} @ iter {current_iter}: {f_str}')
                if regional_stats:
                    logger.info(
                        f'[{dataset_name}] L_core={regional_stats["l_core_psnr"]:.4f}/{regional_stats["l_core_ssim"]:.4f} '
                        f'F16={regional_stats["f16_psnr"]:.4f}/{regional_stats["f16_ssim"]:.4f} '
                        f'H_anc={regional_stats["h_anchor_psnr"]:.4f} '
                        f'gH-gL={regional_stats.get("gH_minus_gL_psnr", 0.0):+.4f}dB/{regional_stats.get("gH_minus_gL_ssim", 0.0):+.4f} '
                        f'MAD={regional_stats.get("overlap_mad", 0.0):.3f}'
                    )

                if exp_root is not None:
                    hist_path = Path(exp_root) / 'val_history.json'
                    history = []
                    if hist_path.is_file():
                        history = json.loads(hist_path.read_text(encoding='utf-8'))
                    entry = {
                        'iter': int(current_iter),
                        'dataset': dataset_name,
                        'total_frames': total_frames,
                        'metrics': overall,
                        'per_frame': per_frame_metrics,
                    }
                    if regional_stats:
                        entry['regional'] = regional_stats
                    history.append(entry)
                    hist_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding='utf-8')

        if rank == 0:
            logger.info(
                f'End sequence validation {dataset_name}: {total_frames} frames, '
                f'{time.perf_counter() - start:.2f} seconds.'
            )
