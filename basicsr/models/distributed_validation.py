"""SAR 模型共用的高速批量/多线程分片验证：每张图仅处理一次，结束后归约全体指标。"""
from concurrent.futures import ThreadPoolExecutor
import json
import time
from os import path as osp
from pathlib import Path

import torch
from torch import distributed as dist
from torch.utils.data import DataLoader
from tqdm import tqdm

from basicsr.metrics import calculate_metric
from basicsr.utils import get_root_logger, imwrite, tensor2img


class DistributedValidationMixin:

    def dist_validation(self, dataloader, current_iter, tb_logger, save_img):
        rank, world_size = dist.get_rank(), dist.get_world_size()
        self._run_dist_or_nondist_validation(dataloader, current_iter, tb_logger, save_img, rank, world_size, True)

    def nondist_validation(self, dataloader, current_iter, tb_logger, save_img):
        self._run_dist_or_nondist_validation(dataloader, current_iter, tb_logger, save_img, 0, 1, False)

    def _run_dist_or_nondist_validation(
        self, dataloader, current_iter, tb_logger, save_img, rank, world_size, is_dist
    ):
        train_opt = self.opt.get('train')
        val_opt = self.opt.get('val')
        logger = get_root_logger()
        # BasicSR train.py 在结束全部 epoch 循环后可能以 total_iter + 1 或 +2 再次触发验证；
        # 若已在 total_iter 完成验证且无需保存图像，则直接跳过重复推理。
        val_iters = {int(v) for v in (val_opt.get('val_iters') or [])} if val_opt is not None else set()
        val_freq = val_opt.get('val_freq') if val_opt is not None else None
        already_validated_at_total = (
            (train_opt is not None and train_opt.get('total_iter') is not None)
            and (
                (int(train_opt['total_iter']) in val_iters)
                if val_iters
                else (bool(val_freq) and int(train_opt['total_iter']) % int(val_freq) == 0)
            )
        )
        if (
            self.opt.get('is_train')
            and not save_img
            and train_opt is not None
            and val_opt is not None
            and train_opt.get('total_iter') is not None
            and int(current_iter) > int(train_opt['total_iter'])
            and already_validated_at_total
        ):
            if rank == 0:
                logger.info(f'Skip duplicate end-of-training validation at iter {current_iter}.')
            return

        dataset = dataloader.dataset
        dataset_name = dataset.opt['name']
        metric_opts = val_opt.get('metrics') if val_opt is not None else None
        metric_names = list(metric_opts) if metric_opts is not None else []
        # 不使用会补齐样本的 DistributedSampler，保证每张图只统计一次。
        val_bs = 1 if save_img else int((val_opt or {}).get('val_batch_size', 32))
        num_workers = int((val_opt or {}).get('val_num_workers', 4)) if (self.device.type == 'cuda' and len(dataset) >= 64) else 0
        local_loader = DataLoader(
            dataset,
            batch_size=val_bs,
            sampler=range(rank, len(dataset), world_size),
            num_workers=num_workers,
            pin_memory=(self.device.type == 'cuda' and num_workers > 0),
            collate_fn=dataloader.collate_fn,
        )
        metric_sums = [0.0] * len(metric_names)
        count = 0
        start = time.perf_counter()
        if rank == 0:
            logger.info(
                f'Start distributed validation {dataset_name}: {len(dataset)} images, '
                f'{world_size} ranks, bs={val_bs}, workers={num_workers}.'
            )
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
        use_pbar = self.opt['val'].get('pbar', False) and rank == 0
        if use_pbar:
            pbar = tqdm(total=len(local_loader), unit='batch', desc='Validation rank 0')

        def _score_one(item_tuple):
            sr_t, gt_t = item_tuple
            sr_img = tensor2img([sr_t])
            metric_data = {'img': sr_img}
            if gt_t is not None:
                metric_data['img2'] = tensor2img([gt_t])
            vals = [float(calculate_metric(metric_data, metric_opts[name])) for name in metric_names]
            return sr_img, vals

        cpu_workers = int((val_opt or {}).get('val_metric_workers', 8))
        pool = ThreadPoolExecutor(max_workers=cpu_workers) if (not save_img and val_bs > 1 and cpu_workers > 1) else None
        try:
            for val_data in local_loader:
                self.feed_data(val_data)
                self.test()
                preds = self.output.detach().cpu()
                gts = self.gt.detach().cpu() if hasattr(self, 'gt') else None
                bsz = preds.shape[0]
                if hasattr(self, 'gt'):
                    del self.gt
                del self.lq, self.output

                if save_img:
                    img_name = osp.splitext(osp.basename(val_data['lq_path'][0]))[0]
                    sr_img, vals = _score_one((preds[0], gts[0] if gts is not None else None))
                    if self.opt['is_train']:
                        save_img_path = osp.join(self.opt['path']['visualization'], img_name,
                                                 f'{img_name}_{current_iter}.png')
                    else:
                        suffix = self.opt['val']['suffix'] or self.opt['name']
                        save_img_path = osp.join(self.opt['path']['visualization'], dataset_name,
                                                 f'{img_name}_{suffix}.png')
                    imwrite(sr_img, save_img_path)
                    for index in range(len(metric_names)):
                        metric_sums[index] += vals[index]
                    count += 1
                else:
                    tasks = [(preds[i], gts[i] if gts is not None else None) for i in range(bsz)]
                    results = pool.map(_score_one, tasks) if pool is not None else map(_score_one, tasks)
                    for _, vals in results:
                        for index in range(len(metric_names)):
                            metric_sums[index] += vals[index]
                        count += 1
                if use_pbar:
                    pbar.update(1)
        finally:
            if pool is not None:
                pool.shutdown(wait=True)
        if use_pbar:
            pbar.close()

        # 连同实际样本数一次归约；空分片也参与，无指标时仍协调验证结束。
        totals = torch.tensor(metric_sums + [count], dtype=torch.float64, device=self.device)
        if is_dist:
            dist.all_reduce(totals)
        totals = totals.tolist()
        if metric_opts is not None:
            self.metric_results = {name: totals[index] / max(totals[-1], 1.0) for index, name in enumerate(metric_names)}
            if rank == 0:
                self._initialize_best_metric_results(dataset_name)
                for name, value in self.metric_results.items():
                    self._update_best_metric_result(dataset_name, name, value, current_iter)
                self._log_validation_metric_values(current_iter, dataset_name, tb_logger)
                exp_root = self.opt['path'].get('experiments_root')
                if exp_root is not None:
                    hist_path = Path(exp_root) / 'val_history.json'
                    history = json.loads(hist_path.read_text(encoding='utf-8')) if hist_path.is_file() else []
                    history.append({
                        'iter': int(current_iter),
                        'dataset': dataset_name,
                        'total_frames': int(totals[-1]),
                        'metrics': dict(self.metric_results),
                    })
                    hist_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding='utf-8')
        if rank == 0:
            logger.info(f'End distributed validation {dataset_name}: {int(totals[-1])} images, '
                        f'{time.perf_counter() - start:.2f} seconds.')
