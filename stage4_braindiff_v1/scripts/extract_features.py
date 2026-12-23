"""Extract frozen NeuroVFM features from verified project-local atlas MRI."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path('/data/workspace/zhujunmiao/longitudinal-mri-rsi')
GPU_UUID = 'GPU-38254df3-77d1-cc59-a66d-7654ad1ca955'
PLAN = '1bbd7f801adaa5a64eef28260f0809c1237cde7e403b96e3be4a1c6f502e70e7'
WEIGHT = '744cf058edf34be85118dd2b5410da6fa50dc0ebad648c73ead86eceb1398fc7'
MAX_PROJECT = 8_000_000_000
ESTIMATE_PER_PAIR = 6_250_000


def sha_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def guard(expect_own=False):
    import subprocess
    def read(args):
        return subprocess.run(args, check=True, capture_output=True, text=True, timeout=15).stdout.strip()
    uuid, used, free, temp, util = [v.strip() for v in read(
        ['nvidia-smi', '-i', '0', '--query-gpu=uuid,memory.used,memory.free,temperature.gpu,utilization.gpu',
         '--format=csv,noheader,nounits']).split(',')]
    pids = {int(p.strip()) for p in read(['nvidia-smi', '-i', '0', '--query-compute-apps=pid',
                                         '--format=csv,noheader,nounits']).splitlines() if p.strip()}
    if uuid != GPU_UUID or int(used) >= 16384 or int(free) < 8192 or int(temp) >= 85:
        raise RuntimeError('GPU 0 limit exceeded')
    if (not expect_own and pids) or (expect_own and any(p != os.getpid() for p in pids)):
        raise RuntimeError('Unexpected GPU 0 compute process')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=100)
    ap.add_argument('--case-id', default=None)
    args = ap.parse_args(argv)
    os.umask(0o077)
    if Path.cwd().resolve() != ROOT or not 1 <= args.limit <= 100:
        raise ValueError('Wrong project root or case limit')
    real = lambda p: p.resolve() == p
    if not all(real(ROOT / n) for n in ('state', 'cache', 'data/training/images/atlas', 'models/neurovfm-encoder-v1')):
        raise ValueError('Project paths changed or symlinked')
    plan_path = ROOT / 'data/training/atlas-plan.json'
    raw = plan_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PLAN:
        raise ValueError('Plan digest mismatch')
    cases = json.loads(raw)['cases']
    entries = {(e['study_uid'], e['series_id']): e for e in json.loads(raw)['entries']}
    if len(cases) != 100 or len(entries) != 200 or len({r['patient_uid'] for r in cases}) != 100:
        raise ValueError('Cohort identity mismatch')
    if args.case_id:
        cases = [r for r in cases if r['case_id'] == args.case_id]
        if len(cases) != 1:
            raise ValueError('Case not found')
    else:
        cases = cases[:args.limit]
    cache = ROOT / 'cache/3d_neurovfm_v1'
    if not real(cache.parent):
        raise ValueError('Unsafe cache')
    # Must be set before importing torch; only the explicitly authorized device is visible.
    os.environ['CUDA_VISIBLE_DEVICES'] = GPU_UUID
    cache.mkdir(exist_ok=True)
    if not real(cache) or cache.is_symlink():
        raise ValueError('Unsafe cache')
    lock = ROOT / '.project-lock'
    try:
        lock.mkdir()
    except FileExistsError:
        raise RuntimeError('Project busy; inspect existing lock before continuing') from None
    try:
        import numpy as np
        sys.path.extend([str(ROOT / 'stage4_braindiff_v1'), str(ROOT / 'vendor/data-pydeps')])
        import nibabel as nib
        import torch
        from braindiff_rsi.data import prepare_volume
        from braindiff_rsi.neurovfm_pure import load_pure_encoder

        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        if shutil.disk_usage(ROOT).free < 50_100_000_000 or torch.cuda.device_count() != 1:
            raise RuntimeError('Disk floor or single-device isolation failed')
        torch.cuda.set_per_process_memory_fraction(13 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        project_bytes = 0
        # Fixed project root, bounded, no following symlinks; measured before creation.
        for base, dirs, files in os.walk(ROOT, followlinks=False):
            project_bytes += sum((Path(base) / f).stat().st_size for f in files)
        assert project_bytes < MAX_PROJECT
        written = 0
        guard()
        model = None
        started = time.monotonic()
        completed = skipped = 0
        for i, case in enumerate(cases):
            target = cache / (case['case_id'] + '.npz')
            if target.exists():
                if target.is_symlink() or not real(target):
                    raise RuntimeError('Unsafe existing output')
                with np.load(target, allow_pickle=False) as stored:
                    if (stored['features_bits'].shape != (2, 2016, 768)
                            or stored['features_bits'].dtype != np.uint16
                            or stored['valid'].shape != (2, 2016) or stored['valid'].dtype != np.bool_
                            or stored['weights_sha256'].item() != WEIGHT
                            or stored['preprocess_version'].item() != 'braindiff-48x224x192-grid-2016x1024'
                            or stored['source_hashes'].tolist() != [json.loads(
                                Path(str(ROOT / entries[(case[f'study_{t}'], case[f'series_{t}'])]['local_image'])
                                     + '.receipt.json').read_text())['sha256'] for t in ('t0','t1')]):
                        raise RuntimeError('Existing feature shard provenance differs')
                skipped += 1
                continue
            if args.limit - skipped - completed <= 0:
                break
            if project_bytes + written + ESTIMATE_PER_PAIR > MAX_PROJECT:
                raise RuntimeError('Project 8 GB working ceiling would be exceeded')
            if shutil.disk_usage(ROOT).free < 50_100_000_000:
                raise RuntimeError('Disk floor')
            source_hashes = []
            volumes = []
            valid = []
            affine = None
            for phase in ('t0', 't1'):
                entry = entries[(case[f'study_{phase}'], case[f'series_{phase}'])]
                path = ROOT / entry['local_image']
                receipt = Path(str(path) + '.receipt.json')
                if (not real(path) or not path.is_relative_to(ROOT / 'data/training/images/atlas')
                        or not real(receipt) or path.is_symlink()):
                    raise RuntimeError('Unexpected source path')
                record = json.loads(receipt.read_text())
                digest = sha_file(path)
                if (digest != record['sha256'] or record['source_zip_sha256'] != entry['sha256']
                        or record['member'] != entry['member'] or record['revision'] != entry['revision']
                        or record['size'] != path.stat().st_size):
                    raise RuntimeError('Source receipt mismatch')
                image = nib.load(str(path))
                if not np.isfinite(image.affine).all() or not np.allclose(image.header.get_zooms(), 1, atol=1e-5):
                    raise RuntimeError('Geometry failure')
                if phase == 't0':
                    affine = image.affine.copy()
                elif not np.allclose(affine, image.affine, rtol=0, atol=1e-4):
                    raise RuntimeError('Paired affine differs')
                tokens, mask = prepare_volume(image.get_fdata(dtype=np.float32), nib.aff2axcodes(image.affine))
                volumes.append(tokens)
                valid.append(mask)
                source_hashes.append(digest)
                del tokens, mask
            if model is None:
                model = load_pure_encoder(ROOT / 'models/neurovfm-encoder-v1', sha_file).cuda().eval()
            out = []
            with torch.inference_mode():
                for volume in volumes:
                    guard(expect_own=True)
                    result = model(torch.from_numpy(volume.astype(np.float32)).cuda())
                    if result.shape != (2016, 768) or not torch.isfinite(result).all():
                        raise RuntimeError('Invalid feature output')
                    out.append(result.to(torch.bfloat16))
                    guard(expect_own=True)
            features = torch.stack(out).view(torch.int16).cpu().numpy().view(np.uint16)
            valid_array = np.stack(valid)
            guard(expect_own=True)
            import tempfile
            fd, tmp_name = tempfile.mkstemp(dir=cache, prefix='partial-', suffix='.npz')
            os.close(fd)
            try:
                np.savez(tmp_name, features_bits=features, valid=valid_array,
                         weights_sha256=np.array(WEIGHT), source_hashes=np.array(source_hashes),
                         preprocess_version=np.array('braindiff-48x224x192-grid-2016x1024'))
                os.replace(tmp_name, target)
            except BaseException:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
                raise
            written += target.stat().st_size
            completed += 1
            if completed % 10 == 0 or i == 0:
                print(json.dumps(dict(completed=completed, skipped=skipped, seconds=round(time.monotonic()-started, 1),
                                      written_bytes=written, project_bytes_est=project_bytes+written)), flush=True)
        summary = dict(completed_this_run=completed, reused=skipped, total_present=completed+skipped,
                       written_bytes=written, elapsed_s=round(time.monotonic()-started, 1),
                       project_bytes_estimate=project_bytes+written, working_ceiling=MAX_PROJECT,
                       gpu=GPU_UUID, weights_sha256=WEIGHT, backend='pure_pytorch_reference_structure_not_official_flash_kernels')
        receipt_dir = ROOT / 'state'
        name = 'features_' + (args.case_id or str(args.limit)) + f'_c{completed}_r{skipped}.json'
        dest = receipt_dir / name
        if dest.is_symlink():
            raise RuntimeError('Unsafe receipt')
        if dest.exists():
            if json.loads(dest.read_text()) != summary:
                raise RuntimeError('Existing run receipt differs')
        else:
            with dest.open('x') as f:
                json.dump(summary, f, indent=2)
        print('SUMMARY', json.dumps(summary), flush=True)
    finally:
        lock.rmdir()


if __name__ == '__main__':
    main()
