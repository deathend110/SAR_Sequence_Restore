"""训练结束后按指定验证集自动创建最优检查点软链，支持仅清理优化器 .state 并保留全部 .pth。"""

import argparse
import json
import os
import re
from pathlib import Path


def _parse_val_history(exp_dir: Path, select_dataset: str | None = None) -> list[dict]:
    """优先读取 val_history.json（支持按 dataset 子串筛选，如 val_id）；若无则解析最新 train_*.log。"""
    hist_file = exp_dir / 'val_history.json'
    if hist_file.is_file():
        data = json.loads(hist_file.read_text(encoding='utf-8'))
        # 若指定 select_dataset，优先只保留匹配记录；若无匹配则回退全部记录保证向后兼容
        if select_dataset:
            matched = [e for e in data if select_dataset in str(e.get('dataset', ''))]
            if matched:
                data = matched
        records = []
        for entry in data:
            metrics = entry.get('metrics', {})
            per_frame = entry.get('per_frame', {})
            regional = entry.get('regional', {}) if isinstance(entry.get('regional'), dict) else {}
            psnr_list = per_frame.get('psnr') if isinstance(per_frame, dict) else None
            # 兼容 9 帧 (中心 F4) 与 33 帧 (中心 F16) 等任意奇数帧序列
            center_idx = (len(psnr_list) // 2) if isinstance(psnr_list, list) and len(psnr_list) > 0 else None
            f4_psnr = float(psnr_list[center_idx]) if center_idx is not None else None
            lcore_psnr = regional.get('l_core_psnr')
            if lcore_psnr is None and isinstance(psnr_list, list) and len(psnr_list) == 33:
                lcore_psnr = sum(psnr_list[12:21]) / 9.0
            records.append({
                'iter': int(entry['iter']),
                'dataset': str(entry.get('dataset', '')),
                'psnr': float(metrics.get('psnr', float('-inf'))),
                'ssim': float(metrics.get('ssim', float('-inf'))),
                'f4_psnr': f4_psnr,
                'lcore_psnr': float(lcore_psnr) if lcore_psnr is not None else None,
            })
        return records

    # 回退：从最新的 train_*.log 中直接解析每个 Validation 区块并优先使用最后一个区块内记录的 Best @ iter
    logs = sorted(exp_dir.glob('train_*.log'), key=lambda p: p.stat().st_mtime)
    if not logs:
        raise FileNotFoundError(f'Neither val_history.json nor train_*.log found in {exp_dir}')
    text = logs[-1].read_text(encoding='utf-8', errors='replace')
    lines = text.splitlines()
    records = []
    last_iter = None
    best_psnr_from_log = None
    best_ssim_from_log = None
    i = 0
    while i < len(lines):
        m_iter = re.search(r'iter:\s*(\d[\d,]*)', lines[i])
        if m_iter:
            last_iter = int(m_iter.group(1).replace(',', ''))
        if re.search(r'Validation\s+\S+', lines[i]) and i + 2 < len(lines):
            m_p = re.search(r'#\s*psnr:\s*([0-9.+-]+)\s+Best:\s*([0-9.+-]+)\s*@\s*(\d+)\s*iter', lines[i + 1])
            m_s = re.search(r'#\s*ssim:\s*([0-9.+-]+)\s+Best:\s*([0-9.+-]+)\s*@\s*(\d+)\s*iter', lines[i + 2])
            if m_p and m_s:
                best_psnr_from_log = (int(m_p.group(3)), float(m_p.group(2)))
                best_ssim_from_log = (int(m_s.group(3)), float(m_s.group(2)))
                if last_iter is not None:
                    records.append({
                        'iter': int(last_iter),
                        'dataset': '',
                        'psnr': float(m_p.group(1)),
                        'ssim': float(m_s.group(1)),
                        'f4_psnr': None,
                        'lcore_psnr': None,
                    })
                i += 3
                continue
        i += 1

    if best_psnr_from_log is not None and best_ssim_from_log is not None:
        records.append({'iter': best_psnr_from_log[0], 'dataset': '', 'psnr': best_psnr_from_log[1], 'ssim': float('-inf'), 'f4_psnr': None, 'lcore_psnr': None})
        records.append({'iter': best_ssim_from_log[0], 'dataset': '', 'psnr': float('-inf'), 'ssim': best_ssim_from_log[1], 'f4_psnr': None, 'lcore_psnr': None})
    return records


def prune_experiment(
    exp_dir: Path,
    dry_run: bool = False,
    select_dataset: str | None = None,
    keep_all_models: bool = False,
) -> dict:
    """创建最优软链；keep_all_models=True 时永久保留全部 net_g_*.pth 仅删除 .state。"""
    models_dir = exp_dir / 'models'
    states_dir = exp_dir / 'training_states'
    if not models_dir.is_dir():
        raise FileNotFoundError(f'Models directory not found: {models_dir}')

    iter_to_pth = {}
    for p in models_dir.iterdir():
        if p.is_symlink() or not p.is_file():
            continue
        m = re.fullmatch(r'net_g_(\d+)\.pth', p.name)
        if m:
            iter_to_pth[int(m.group(1))] = p

    if not iter_to_pth:
        raise FileNotFoundError(f'No numbered net_g_<iter>.pth found in {models_dir}')

    records = _parse_val_history(exp_dir, select_dataset=select_dataset)
    saved_records = [r for r in records if r['iter'] in iter_to_pth]
    if not saved_records:
        saved_records = records

    last_iter = max(iter_to_pth.keys())
    best_psnr_rec = max(saved_records, key=lambda r: (r['psnr'], r['iter']))
    best_ssim_rec = max(saved_records, key=lambda r: (r['ssim'], r['iter']))

    best_psnr_iter = best_psnr_rec['iter'] if best_psnr_rec['iter'] in iter_to_pth else last_iter
    best_ssim_iter = best_ssim_rec['iter'] if best_ssim_rec['iter'] in iter_to_pth else last_iter

    f4_records = [r for r in saved_records if r.get('f4_psnr') is not None]
    best_f4_rec = max(f4_records, key=lambda r: (r['f4_psnr'], r['iter'])) if f4_records else None
    best_f4_iter = (
        best_f4_rec['iter'] if (best_f4_rec is not None and best_f4_rec['iter'] in iter_to_pth) else None
    )

    lcore_records = [r for r in saved_records if r.get('lcore_psnr') is not None]
    best_lcore_rec = max(lcore_records, key=lambda r: (r['lcore_psnr'], r['iter'])) if lcore_records else None
    best_lcore_iter = (
        best_lcore_rec['iter'] if (best_lcore_rec is not None and best_lcore_rec['iter'] in iter_to_pth) else None
    )

    keep_iters = {best_psnr_iter, best_ssim_iter, last_iter}
    if best_f4_iter is not None:
        keep_iters.add(best_f4_iter)
    if best_lcore_iter is not None:
        keep_iters.add(best_lcore_iter)
    latest_path = models_dir / 'net_g_latest.pth'

    removed_models = []
    removed_states = []
    bytes_freed = 0

    if not keep_all_models:
        for p in sorted(models_dir.iterdir()):
            if p.name in ('net_g_best_psnr.pth', 'net_g_best_ssim.pth', 'net_g_best_f4.pth', 'net_g_best_lcore.pth'):
                continue
            if p.name == 'net_g_latest.pth':
                continue
            m = re.fullmatch(r'net_g_(\d+)\.pth', p.name)
            if m and int(m.group(1)) in keep_iters:
                continue
            if p.is_file() or p.is_symlink():
                bytes_freed += p.stat().st_size if p.is_file() and not p.is_symlink() else 0
                removed_models.append(p.name)
                if not dry_run:
                    p.unlink()

    if states_dir.is_dir():
        for p in sorted(states_dir.iterdir()):
            m = re.fullmatch(r'(\d+)\.state', p.name)
            if (not keep_all_models) and m and int(m.group(1)) in keep_iters:
                continue
            if p.is_file() or p.is_symlink():
                bytes_freed += p.stat().st_size if p.is_file() and not p.is_symlink() else 0
                removed_states.append(p.name)
                if not dry_run:
                    p.unlink()

    if not dry_run:
        links = [
            ('net_g_best_psnr.pth', best_psnr_iter),
            ('net_g_best_ssim.pth', best_ssim_iter),
        ]
        if best_f4_iter is not None:
            links.append(('net_g_best_f4.pth', best_f4_iter))
        if best_lcore_iter is not None:
            links.append(('net_g_best_lcore.pth', best_lcore_iter))
        for alias, target_iter in links:
            alias_path = models_dir / alias
            if alias_path.exists() or alias_path.is_symlink():
                alias_path.unlink()
            os.symlink(f'net_g_{target_iter}.pth', alias_path)

    manifest = {
        'exp_dir': str(exp_dir),
        'dry_run': dry_run,
        'select_dataset': select_dataset,
        'keep_all_models': keep_all_models,
        'best_psnr': {'iter': best_psnr_iter, 'val': best_psnr_rec['psnr']},
        'best_ssim': {'iter': best_ssim_iter, 'val': best_ssim_rec['ssim']},
        'best_f4_psnr': (
            {'iter': best_f4_iter, 'val': best_f4_rec['f4_psnr']} if best_f4_iter is not None else None
        ),
        'best_lcore_psnr': (
            {'iter': best_lcore_iter, 'val': best_lcore_rec['lcore_psnr']} if best_lcore_iter is not None else None
        ),
        'last_iter': last_iter,
        'has_latest_file': latest_path.exists(),
        'kept_iters': sorted(iter_to_pth.keys()) if keep_all_models else sorted(keep_iters),
        'removed_models': removed_models,
        'removed_states': removed_states,
        'bytes_freed': bytes_freed,
    }
    if not dry_run:
        (exp_dir / 'checkpoint_manifest.json').write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8'
        )
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exp-dir', required=True, help='实验输出目录，如 experiments/ucan_seq_C_s42')
    parser.add_argument('--select-dataset', default='val_id', help='优先按该 dataset 子串选优（无匹配则回退全部）')
    parser.add_argument('--keep-all-models', action='store_true', help='保留全部 net_g_*.pth，仅清理优化器 .state')
    parser.add_argument('--dry-run', action='store_true', help='仅打印将删除的文件，不实际删除')
    args = parser.parse_args()
    manifest = prune_experiment(
        Path(args.exp_dir),
        dry_run=args.dry_run,
        select_dataset=args.select_dataset,
        keep_all_models=args.keep_all_models,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
