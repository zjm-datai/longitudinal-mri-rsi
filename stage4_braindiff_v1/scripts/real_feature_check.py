"""One-update engineering checks on real frozen 3D features. Not a trained model."""
import argparse
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path('/data/workspace/zhujunmiao/longitudinal-mri-rsi')
GPU = 'GPU-38254df3-77d1-cc59-a66d-7654ad1ca955'
PLAN = '1bbd7f801adaa5a64eef28260f0809c1237cde7e403b96e3be4a1c6f502e70e7'


def gpu_state(own=False):
    def call(args):
        return subprocess.run(args, capture_output=True, text=True, check=True, timeout=15).stdout.strip()
    uuid, used, free, temp, util = [v.strip() for v in call([
        'nvidia-smi', '-i', '0', '--query-gpu=uuid,memory.used,memory.free,temperature.gpu,utilization.gpu',
        '--format=csv,noheader,nounits']).split(',')]
    pids = [int(p.strip()) for p in call(['nvidia-smi', '-i', '0', '--query-compute-apps=pid',
                                          '--format=csv,noheader,nounits']).splitlines() if p.strip()]
    if uuid != GPU or int(used) >= 16384 or int(free) < 8192 or int(temp) >= 85:
        raise RuntimeError('GPU safety limit exceeded')
    if any(p != os.getpid() for p in pids) or not own and pids:
        raise RuntimeError('GPU 0 has an unexpected compute process')
    return dict(used_mib=int(used), free_mib=int(free), temp_c=int(temp), util=int(util))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--modes', nargs='+', default=['independent', 'shared', 'shared_difference'])
    args = ap.parse_args()
    os.umask(0o077)
    os.environ['CUDA_VISIBLE_DEVICES'] = GPU
    os.environ['HF_HUB_OFFLINE'] = '1'
    if Path.cwd().resolve() != ROOT or Path('.project-lock').exists():
        raise RuntimeError('Wrong root or project busy')
    raw = (ROOT / 'data/training/atlas-plan.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != PLAN or shutil.disk_usage(ROOT).free < 50_100_000_000:
        raise RuntimeError('Data drift or insufficient free space')
    plan = json.loads(raw)
    features = ROOT / 'cache/3d_neurovfm_v1'
    rows = []
    for case in plan['cases']:
        path = features / (case['case_id'] + '.npz')
        if not path.is_file() or path.is_symlink() or path.resolve() != path:
            raise RuntimeError('Missing or unsafe feature cache')
        rows.append(dict(path=str(path), label=case['change'], case_id=case['case_id'],
                         patient_uid=case['patient_uid'], partition=case['partition']))
    train_rows = [r for r in rows if r['partition'] == 'train']
    if len(train_rows) != 70 or len({r['patient_uid'] for r in train_rows}) != 70:
        raise RuntimeError('Train cohort mismatch')
    lock = ROOT / '.project-lock'
    lock.mkdir()
    try:
        sys.path.insert(0, str(ROOT / 'stage4_braindiff_v1'))
        import torch
        from braindiff_rsi.train import LABELS, TrainConfig, _load_feature_pair, train

        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        if torch.cuda.device_count() != 1:
            raise RuntimeError('Single-GPU isolation failed')
        torch.cuda.set_per_process_memory_fraction(13 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        initial = gpu_state()
        # Check every shard losslessly and verify that positive support is useable.
        finite = 0
        for r in rows:
            x, mask = _load_feature_pair(r['path'])
            if x.shape != (2, 2016, 768) or not torch.isfinite(x[mask]).all():
                raise RuntimeError('Invalid stored real feature tensor')
            finite += int(mask.sum())
        results = {}
        for mode in args.modes:
            out = ROOT / 'runs/engineering_real_v1' / mode
            if out.exists():
                raise RuntimeError('Refusing to overwrite engineering checkpoint')
            torch.manual_seed(17)
            torch.cuda.manual_seed_all(17)
            torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            before = gpu_state(own=True)
            result = train(train_rows, mode=mode, output_dir=out, device='cuda',
                           config=TrainConfig(epochs=1, accumulation=4, max_steps=1, seed=17))
            torch.cuda.synchronize()
            elapsed = time.monotonic() - started
            after = gpu_state(own=True)
            model = result['model']
            checkpoint = out / 'partial_0001.pt'
            if result['steps'] != 1 or not checkpoint.is_file() or not checkpoint.resolve().is_relative_to(out.resolve()):
                raise RuntimeError('Engineering update did not complete')
            results[mode] = dict(trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                                 steps=result['steps'], loss=result['history'][0]['loss'], elapsed_s=round(elapsed, 3),
                                 allocated_mib=torch.cuda.max_memory_allocated() // 2**20,
                                 reserved_mib=torch.cuda.max_memory_reserved() // 2**20,
                                 device_peak_mib=max(before['used_mib'], after['used_mib']),
                                 device_max_c=max(before['temp_c'], after['temp_c']),
                                 checkpoint=str(checkpoint.relative_to(ROOT)), checkpoint_bytes=checkpoint.stat().st_size)
            del result, model
            gc.collect()
            torch.cuda.empty_cache()
        summary = dict(kind='one_optimizer_step_on_real_frozen_neurovfm_features_not_formal_training',
                       labels=LABELS, train_patients=70, shards_checked=100, finite_valid_values=finite,
                       modes=results, weights_preserved='frozen features, only compressor updated',
                       backend='pure_pytorch_neurovfm_feature_cache_v1')
        with (ROOT / 'state/real_feature_training_v1.json').open('x') as f:
            json.dump(summary, f, indent=2)
        print(json.dumps(summary))
    finally:
        if lock.exists():
            lock.rmdir()


if __name__ == '__main__':
    main()
