"""零泄漏多场景抽样推理脚本：为基线与 V1/V2/V3.1/V5.1 模型生成 9 帧横向拼接长图（512x4608）及指标汇总。"""

import argparse
import csv
import gc
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from basicsr.archs import build_network
from basicsr.data.sar_sequence_dataset import compute_grid_quality_tensor
from basicsr.metrics import calculate_metric
from basicsr.utils import img2tensor, tensor2img
from basicsr.utils.options import yaml_load
from scripts.eval_sar_sequence import _load_eval_checkpoint, float_to_uint8, infer_sequence_float


DATAROOT_LQ = Path(
    '/data/cjz/SAR_Transformer/dataset_range_2dsft/'
    'range_2d_sft_qh2p5_ql1p5_s1_fr0p9_fa0p5_phi0_lp0p99_hp99p9_roi600_eb64/LQ'
)
DATAROOT_GT = Path(
    '/data/cjz/SAR_Transformer/dataset_range_2dsft/'
    'range_2d_sft_qh2p5_ql1p5_s1_fr0p9_fa0p5_phi0_lp0p99_hp99p9_roi600_eb64/GT'
)

# 全部 17 个模型清单：4 个单帧基线 + V1 最优 + V2 最优 + V3.1 全部 8 个 s42 模型 + V5.1 三个核心对照模型
# 元组格式：(输出名, 推理模式 'single'|'sequence', YAML 配置路径, 权重路径)
MODEL_SPECS = [
    (
        '01_swinir_single',
        'single',
        'options/SAR/test_swinir_single.yml',
        'experiments/swinir_sar_single/models/net_g_493358.pth',
    ),
    (
        '02_hint_single',
        'single',
        'options/SAR/test_hint_single.yml',
        'experiments/hint_sar_single_archived_20261021_151605/models/net_g_813496.pth',
    ),
    (
        '03_ucan_single',
        'single',
        'options/SAR/test_ucan_single.yml',
        'experiments/ucan_sar_single/models/net_g_300000.pth',
    ),
    (
        '04_A_init',
        'sequence',
        'options/SAR/cross_frame_v1/eval_a_init.yml',
        'experiments/ucan_a_init_scene_v1/models/net_g_best_psnr.pth',
    ),
    (
        '05_v1_D1_best',
        'sequence',
        'options/SAR/cross_frame_v1/D1_s42.yml',
        'experiments/ucan_seq_D1_s42/models/net_g_best_psnr.pth',
    ),
    (
        '06_v2_HLR_v2_best',
        'sequence',
        'options/SAR/v2_step3/UCAN_HLR_v2_s42.yml',
        'experiments/ucan_seq_HLR_v2_s42/models/net_g_best_psnr.pth',
    ),
    (
        '07_v31_E1_APCalib',
        'sequence',
        'options/SAR/v3_1/UCAN_v3_1_E1_APCalib_s42.yml',
        'experiments/ucan_seq_v31_e1_apcalib_s42/models/net_g_best_psnr.pth',
    ),
    (
        '08_v31_E2_WDSR',
        'sequence',
        'options/SAR/v3_1/UCAN_v3_1_E2_WDSR_s42.yml',
        'experiments/ucan_seq_v31_e2_wdsr_s42/models/net_g_best_psnr.pth',
    ),
    (
        '09_v31_E3_Full_Proto',
        'sequence',
        'options/SAR/v3_1/UCAN_v3_1_E3_Full_Proto_s42.yml',
        'experiments/ucan_seq_v31_e3_full_proto_s42/models/net_g_best_psnr.pth',
    ),
    (
        '10_v31_Abl_Bilinear',
        'sequence',
        'options/SAR/v3_1/UCAN_v3_1_Abl_Bilinear_s42.yml',
        'experiments/ucan_seq_v31_abl_bilinear_s42/models/net_g_best_psnr.pth',
    ),
    (
        '11_v31_Abl_SameRow_StepPrior',
        'sequence',
        'options/SAR/v3_1/UCAN_v3_1_Abl_SameRow_StepPrior_s42.yml',
        'experiments/ucan_seq_v31_abl_samerow_stepprior_s42/models/net_g_best_psnr.pth',
    ),
    (
        '12_v31_L_SWT',
        'sequence',
        'options/SAR/v3_1/UCAN_v3_1_L_SWT_s42.yml',
        'experiments/ucan_seq_v31_l_swt_s42/models/net_g_best_psnr.pth',
    ),
    (
        '13_v31_L_PeakValley',
        'sequence',
        'options/SAR/v3_1/UCAN_v3_1_L_PeakValley_s42.yml',
        'experiments/ucan_seq_v31_l_peakvalley_s42/models/net_g_best_psnr.pth',
    ),
    (
        '14_v31_Causal_L1',
        'sequence',
        'options/SAR/v3_1/UCAN_v3_1_Causal_L1_s42.yml',
        'experiments/ucan_seq_v31_causal_l1_s42/models/net_g_best_psnr.pth',
    ),
    (
        '15_v5_V5Single',
        'sequence',
        'options/SAR/v5/APStat_v5_Step2_V5Single_512x512_s42.yml',
        'experiments/sar_v5_step2_v5single_512x512_s42/models/net_g_best_psnr.pth',
    ),
    (
        '16_v5_V5Blind',
        'sequence',
        'options/SAR/v5/APStat_v5_Step3_V5Blind_s42.yml',
        'experiments/sar_v5_step3_v5blind_s42/models/net_g_best_psnr.pth',
    ),
    (
        '17_v5_APStat_Best',
        'sequence',
        'options/SAR/v5/APStat_v5_Step4_S1SceneStat_s42.yml',
        'experiments/sar_v5_step4_s1_scenestat_s42/models/net_g_best_psnr.pth',
    ),
]


def _read_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def _extract_spatial_key(seq_name: str) -> tuple[int, int, str]:
    """按起始行列号 (rstart, cstart) 排序，确保分层抽样在空间位置上分散。"""
    rstart, cstart = 0, 0
    if '_rstart_' in seq_name:
        tail = seq_name.rsplit('_rstart_', 1)[1]
        if '_cstart_' in tail:
            r_str, c_str = tail.split('_cstart_', 1)
            rstart, cstart = int(r_str), int(c_str)
        else:
            rstart = int(tail)
    return (rstart, cstart, seq_name)


def sample_zero_leak_sequences(seed: int = 42) -> list[tuple[str, str]]:
    """在 scene_split_v1 与 sar_single_seed42/test 的零泄漏交集中，从两个未见场景各分散抽 2 条。"""
    single_test = set(_read_lines(ROOT / 'docs/splits/sar_single_seed42/test.txt'))
    v1_test = set(_read_lines(ROOT / 'docs/UCAN_exp1/splits/scene_split_v1/test.txt'))
    v1_val = set(_read_lines(ROOT / 'docs/UCAN_exp1/splits/scene_split_v1/val.txt'))

    rng = np.random.default_rng(seed)
    sampled: list[tuple[str, str]] = []
    for split_source, pool in [
        ('scene_split_v1/test', sorted(v1_test & single_test, key=_extract_spatial_key)),
        ('scene_split_v1/val', sorted(v1_val & single_test, key=_extract_spatial_key)),
    ]:
        if len(pool) < 2:
            raise ValueError(f'{split_source} 零泄漏交集样本数不足 2 条：{len(pool)}')
        mid = len(pool) // 2
        first_pick = pool[int(rng.integers(0, mid))]
        second_pick = pool[int(rng.integers(mid, len(pool)))]
        sampled.append((split_source, first_pick))
        sampled.append((split_source, second_pick))
    return sampled


def save_longstrip_png(frames_u8: np.ndarray, out_path: Path) -> None:
    """将 [9, 512, 512] uint8 序列按 F0..F8 横向无重叠拼为 512x4608 无损 PNG。"""
    if frames_u8.shape != (9, 512, 512) or frames_u8.dtype != np.uint8:
        raise ValueError(f'期望输入 shape=(9, 512, 512) uint8，实际为 {frames_u8.shape} {frames_u8.dtype}')
    strip = np.concatenate([frames_u8[t] for t in range(9)], axis=1)
    assert strip.shape == (512, 512 * 9)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_path), strip)
    if not ok:
        raise RuntimeError(f'写入图片失败：{out_path}')


def compute_metrics_row(
    seq_name: str,
    split_source: str,
    model_name: str,
    loaded_param_key: str,
    pred_u8: np.ndarray,
    gt_u8: np.ndarray,
) -> dict:
    """使用官方 uint8 口径（crop_border=0, test_y_channel=False）计算逐帧与均值 PSNR/SSIM。"""
    psnr_opt = dict(type='calculate_psnr', crop_border=0, test_y_channel=False)
    ssim_opt = dict(type='calculate_ssim', crop_border=0, test_y_channel=False)
    psnrs, ssims = [], []
    for t in range(9):
        psnrs.append(float(calculate_metric(dict(img=pred_u8[t], img2=gt_u8[t]), psnr_opt)))
        ssims.append(float(calculate_metric(dict(img=pred_u8[t], img2=gt_u8[t]), ssim_opt)))
    row = {
        'sequence_name': seq_name,
        'split_source': split_source,
        'model_name': model_name,
        'loaded_param_key': loaded_param_key,
        'nine_frame_psnr': float(np.mean(psnrs)),
        'nine_frame_ssim': float(np.mean(ssims)),
        'f4_psnr': psnrs[4],
        'f4_ssim': ssims[4],
    }
    for t in range(9):
        row[f'f{t}_psnr'] = psnrs[t]
    for t in range(9):
        row[f'f{t}_ssim'] = ssims[t]
    return row


def infer_single_frame_model(
    opt: dict,
    ckpt_path: Path,
    sequences_lq: dict[str, np.ndarray],
    device: torch.device,
) -> tuple[str, dict[str, np.ndarray]]:
    """逐帧推理单帧基线模型（SwinIR / HINT / UCAN），遵循对应模型的官方 test 协议。"""
    net = build_network(opt['network_g']).to(device)
    param_key = opt.get('path', {}).get('param_key_g', 'params')
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    if isinstance(ckpt, dict) and param_key in ckpt:
        state = ckpt[param_key]
        used_key = param_key
    elif isinstance(ckpt, dict) and 'params' in ckpt:
        state = ckpt['params']
        used_key = 'params'
    else:
        state = ckpt
        used_key = 'raw'
    net.load_state_dict(state, strict=True)
    net.eval()

    is_swinir = opt['network_g'].get('type') == 'SwinIR'
    window_size = int(opt['network_g'].get('window_size', 8))
    scale = int(opt.get('scale', 1))

    outputs: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for seq_name, lq_u8 in sequences_lq.items():
            pred_frames = []
            for t in range(9):
                lq_t = img2tensor(np.ascontiguousarray(lq_u8[t, :, :, None]), bgr2rgb=False).div_(255.0)
                lq_t = lq_t.unsqueeze(0).to(device)
                if is_swinir:
                    _, _, h, w = lq_t.size()
                    pad_h = (window_size - h % window_size) % window_size
                    pad_w = (window_size - w % window_size) % window_size
                    inp = F.pad(lq_t, (0, pad_w, 0, pad_h), 'reflect') if (pad_h or pad_w) else lq_t
                    out = net(inp)
                    if pad_h or pad_w:
                        out = out[:, :, : out.size(2) - pad_h * scale, : out.size(3) - pad_w * scale]
                else:
                    out = net(lq_t)
                pred_frames.append(tensor2img([out]))
            outputs[seq_name] = np.stack(pred_frames, axis=0)

    del net
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    gc.collect()
    return used_key, outputs


def infer_sequence_model_batch(
    opt: dict,
    ckpt_path: Path,
    sequences_lq: dict[str, np.ndarray],
    device: torch.device,
) -> tuple[str, dict[str, np.ndarray]]:
    """整幅推理序列模型（A_init / V1 / V2 / V3.1），复用 eval_sar_sequence 权重加载与推理协议。"""
    net = build_network(opt['network_g']).to(device)
    param_key = opt.get('path', {}).get('param_key_g', 'params')
    prefer_ema = float(opt.get('train', {}).get('ema_decay', 0) or 0) > 0
    used_key = _load_eval_checkpoint(net, ckpt_path, param_key, prefer_ema=prefer_ema)
    net.eval()

    frame_ids = torch.arange(9, dtype=torch.long, device=device).unsqueeze(0)
    token_quality = compute_grid_quality_tensor(frame_ids[0], 4, 4).unsqueeze(0).to(device)

    outputs: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for seq_name, lq_u8 in sequences_lq.items():
            lq_t = torch.stack(
                [img2tensor(np.ascontiguousarray(lq_u8[t, :, :, None]), bgr2rgb=False).div_(255.0) for t in range(9)],
                dim=0,
            ).unsqueeze(0).to(device)
            pred_float, _ = infer_sequence_float(
                net,
                lq_t,
                frame_ids=frame_ids,
                token_quality=token_quality,
                slice_height=None,
                slice_stride=None,
                return_telemetry=False,
            )
            outputs[seq_name] = np.stack([float_to_uint8(pred_float[t]) for t in range(9)], axis=0)

    del net
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    gc.collect()
    return used_key, outputs


def load_longstrip_png(strip_path: Path) -> np.ndarray:
    """将已保存的 512x4608 横向拼接无损 PNG 拆回 [9, 512, 512] uint8。"""
    strip = cv2.imread(str(strip_path), cv2.IMREAD_GRAYSCALE)
    if strip is None or strip.shape != (512, 512 * 9):
        raise ValueError(f'无法读取或尺寸不符的拼接图：{strip_path}')
    return np.stack([strip[:, t * 512 : (t + 1) * 512] for t in range(9)], axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'results/sampled_longstrips')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument(
        '--only-v5',
        action='store_true',
        help='仅增量推理 V5.1 模型（15_v5_V5Single / 16_v5_V5Blind / 17_v5_APStat_Best），并合并更新 metrics_summary.csv',
    )
    parser.add_argument(
        '--models',
        nargs='+',
        default=None,
        help='仅推理指定 model_name 列表，并与现有 metrics_summary.csv 合并去重',
    )
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 选择待推理的模型子集
    if args.models:
        selected_names = set(args.models)
        active_specs = [spec for spec in MODEL_SPECS if spec[0] in selected_names]
        incremental = True
    elif args.only_v5:
        active_specs = [spec for spec in MODEL_SPECS if spec[0].startswith(('15_v5_', '16_v5_', '17_v5_'))]
        incremental = True
    else:
        active_specs = list(MODEL_SPECS)
        incremental = False

    if not active_specs:
        raise ValueError('未匹配到任何待推理模型，请检查 --models 或 --only-v5 参数。')

    sampled = sample_zero_leak_sequences(seed=args.seed)
    seq_lines = [f'{seq_name}\t{split_source}' for split_source, seq_name in sampled]
    (out_dir / 'sampled_sequences.txt').write_text('\n'.join(seq_lines) + '\n', encoding='utf-8')
    print('抽样序列（严格零泄漏交集，seed=%d）：' % args.seed)
    for split_source, seq_name in sampled:
        print(f'  - {seq_name}  ({split_source})')

    sequences_lq: dict[str, np.ndarray] = {}
    sequences_gt: dict[str, np.ndarray] = {}
    # 增量模式下保留已有 CSV 中其他模型的记录，按 (sequence_name, model_name) 去重更新
    merged_rows: dict[tuple[str, str], dict] = {}
    csv_path = out_dir / 'metrics_summary.csv'
    if incremental and csv_path.exists():
        with csv_path.open(encoding='utf-8', newline='') as f:
            for row in csv.DictReader(f):
                merged_rows[(row['sequence_name'], row['model_name'])] = row

    for split_source, seq_name in sampled:
        seq_dir = out_dir / seq_name
        raw_lq_dir = DATAROOT_LQ / seq_name
        raw_gt_dir = DATAROOT_GT / seq_name
        if raw_lq_dir.exists() and raw_gt_dir.exists():
            lq_u8 = np.stack([cv2.imread(str(raw_lq_dir / f'{t:03d}.png'), cv2.IMREAD_GRAYSCALE) for t in range(9)])
            gt_u8 = np.stack([cv2.imread(str(raw_gt_dir / f'{t:03d}.png'), cv2.IMREAD_GRAYSCALE) for t in range(9)])
            save_longstrip_png(lq_u8, seq_dir / '00_LQ.png')
            save_longstrip_png(gt_u8, seq_dir / '99_GT.png')
        elif (seq_dir / '00_LQ.png').exists() and (seq_dir / '99_GT.png').exists():
            # 数据集路径不可达时，支持直接从已归档的无损 00_LQ.png / 99_GT.png 恢复输入帧
            lq_u8 = load_longstrip_png(seq_dir / '00_LQ.png')
            gt_u8 = load_longstrip_png(seq_dir / '99_GT.png')
        else:
            raise FileNotFoundError(f'既未找到原始数据目录 {raw_lq_dir}，也未找到已归档长图 {seq_dir}/00_LQ.png')

        sequences_lq[seq_name] = lq_u8
        sequences_gt[seq_name] = gt_u8
        if (seq_name, '00_LQ') not in merged_rows:
            merged_rows[(seq_name, '00_LQ')] = compute_metrics_row(seq_name, split_source, '00_LQ', '-', lq_u8, gt_u8)

    for idx, (model_name, mode, opt_rel, ckpt_rel) in enumerate(active_specs, start=1):
        opt_path = ROOT / opt_rel
        ckpt_path = ROOT / ckpt_rel
        opt = yaml_load(str(opt_path))
        print(f'[{idx:02d}/{len(active_specs)}] 推理 {model_name} ({mode}) ...', flush=True)
        if mode == 'single':
            used_key, outputs = infer_single_frame_model(opt, ckpt_path, sequences_lq, device)
        else:
            used_key, outputs = infer_sequence_model_batch(opt, ckpt_path, sequences_lq, device)

        cur_rows = []
        for split_source, seq_name in sampled:
            pred_u8 = outputs[seq_name]
            save_longstrip_png(pred_u8, out_dir / seq_name / f'{model_name}.png')
            row = compute_metrics_row(seq_name, split_source, model_name, used_key, pred_u8, sequences_gt[seq_name])
            merged_rows[(seq_name, model_name)] = row
            cur_rows.append(row)
        avg_9f = float(np.mean([r['nine_frame_psnr'] for r in cur_rows]))
        avg_f4 = float(np.mean([r['f4_psnr'] for r in cur_rows]))
        print(f'    完成 ({used_key}) | 4-seq均值 9f={avg_9f:.4f} dB, F4={avg_f4:.4f} dB', flush=True)

    # 按序列与模型顺序写出汇总指标 CSV
    seq_order = {seq_name: i for i, (_, seq_name) in enumerate(sampled)}
    metric_rows = list(merged_rows.values())
    metric_rows.sort(key=lambda r: (seq_order.get(r['sequence_name'], 999), r['model_name']))
    fieldnames = [
        'sequence_name', 'split_source', 'model_name', 'loaded_param_key',
        'nine_frame_psnr', 'nine_frame_ssim', 'f4_psnr', 'f4_ssim',
        *[f'f{t}_psnr' for t in range(9)],
        *[f'f{t}_ssim' for t in range(9)],
    ]
    with csv_path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metric_rows)
    print(f'全部完成！结果保存在：{out_dir}')


if __name__ == '__main__':
    main()
