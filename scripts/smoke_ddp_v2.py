"""双卡 DDP static_graph 2步冒烟测试（验证 encoder_only/none、复合损失与双轨验证）。"""
from __future__ import annotations

import copy
import json
import os
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import yaml

from basicsr.data import build_dataset
from basicsr.models import build_model
from torch.utils.data import DataLoader


def main() -> None:
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dist.init_process_group(backend='nccl')
    local_rank = int(os.environ['LOCAL_RANK'])
    rank = dist.get_rank()
    torch.cuda.set_device(local_rank)

    shm = Path('/dev/shm/sar33_npy_cache')
    for mode, cfg_name in [
        ('encoder_only', 'options/SAR/33_step32_128_v2/ablation_qh2p5/e1_deconly_s42.yml'),
        ('none', 'options/SAR/33_step32_128_v2/ablation_qh2p5/e3_full_loss_s42.yml'),
    ]:
        with tempfile.TemporaryDirectory() as td:
            opt = yaml.safe_load(Path(cfg_name).read_text(encoding='utf-8'))
            opt['is_train'] = True
            opt['dist'] = True
            opt['rank'] = rank
            opt['world_size'] = dist.get_world_size()
            opt['num_gpu'] = 1
            opt['path']['pretrain_backbone_g'] = None
            opt['path']['pretrain_network_g'] = None
            opt['path']['resume_state'] = None
            opt['path']['experiments_root'] = td
            opt['path']['models'] = str(Path(td) / 'models')
            opt['path']['training_states'] = str(Path(td) / 'training_states')
            opt['path']['log'] = str(Path(td) / 'log')
            opt['train']['total_iter'] = 2
            opt['train']['freeze_backbone_iters'] = 1
            opt['train']['backbone_warmup_iters'] = 1
            opt['datasets']['train']['batch_size_per_gpu'] = 2
            opt['val']['val_iters'] = [2]

            model = build_model(opt)
            batch = {
                'lq_seq': torch.rand(2, 33, 1, 128, 128),
                'gt_seq': torch.rand(2, 33, 1, 128, 128),
                'frame_ids': torch.arange(33, dtype=torch.long).unsqueeze(0).expand(2, 33).clone(),
            }
            for step in (1, 2):
                model.update_learning_rate(step, warmup_iter=1)
                model.feed_data(batch)
                model.optimize_parameters(step)

            # 在 4 条真实 val_id / val_ood 样本上测试双轨分布式验证写入 val_history.json
            if (shm / 'index.json').is_file():
                for vk in ('val_id', 'val_ood'):
                    ds_opt = copy.deepcopy(opt['datasets'][vk])
                    ds_opt['phase'] = 'val'
                    ds = build_dataset(ds_opt)
                    ds.sequences = ds.sequences[:4]
                    vl = DataLoader(ds, batch_size=1, num_workers=0)
                    model.validation(vl, 2, tb_logger=None, save_img=False)

            dist.barrier()
            if rank == 0:
                hist = json.loads((Path(td) / 'val_history.json').read_text(encoding='utf-8'))
                assert len(hist) == 2 and 'val_id' in hist[0]['dataset'] and 'val_ood' in hist[1]['dataset']
                assert 'regional' in hist[0] and 'gH_minus_gL_psnr' in hist[0]['regional']
                print(f'[DDP PASS] mode={mode} | datasets={[h["dataset"] for h in hist]} | reg_keys={list(hist[0]["regional"].keys())}', flush=True)
            del model
            torch.cuda.empty_cache()

    dist.destroy_process_group()


if __name__ == '__main__':
    main()
