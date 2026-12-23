"""Frozen 70/15 exploratory pilot. Call from the server project root."""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

from check_decoder import guard
from preflight import ROOT, GPU_UUID, command

PLAN = '1bbd7f801adaa5a64eef28260f0809c1237cde7e403b96e3be4a1c6f502e70e7'
WEIGHT = '744cf058edf34be85118dd2b5410da6fa50dc0ebad648c73ead86eceb1398fc7'
RUN = ROOT / 'runs/spatial_pilot_v1'
CODE = ROOT / 'stage4_braindiff_v1'


def store(path, value):
    with path.open('x') as f:
        json.dump(value, f, allow_nan=False, indent=2)


def space():
    size = int(command('du', '-sb', str(ROOT)).split()[0])
    if size > 7_950_000_000 or shutil.disk_usage(ROOT).free < 50_200_000_000:
        raise RuntimeError('Disk headroom exhausted')
    return size


def checked(path):
    if not path.is_relative_to(ROOT) or path.resolve(strict=True) != path:
        raise ValueError('Unsafe path')
    return path


def data(torch, np, digest, check):
    from braindiff_rsi.train import _load_feature_pair, LABELS
    raw = checked(ROOT/'data/training/atlas-plan.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != PLAN:
        raise ValueError('Frozen plan mismatch')
    plan = json.loads(raw)
    cases = plan['cases']
    entries = {(r['study_uid'],r['series_id']):r for r in plan['entries']}
    if (Counter(c['partition'] for c in cases) != {'train':70,'validation':15,'test':15}
            or any(len({c[k] for c in cases}) != 100 for k in ('patient_uid','case_id'))
            or len({c['study_'+t] for c in cases for t in ('t0','t1')}) != 200):
        raise ValueError('Patient/study isolation failed')
    rows, cache, hashes = [], {}, {}
    for c in cases:
        if c['partition']=='test':
            continue
        check()
        key = c['case_id']
        if c['series_t0'] != c['series_t1'] or c['date_t0'] >= c['date_t1'] or c['change'] not in LABELS:
            raise ValueError('Pair definition differs')
        source = []
        for t in ('t0','t1'):
            entry = entries[c['study_'+t], c['series_'+t]]
            rec = json.loads(checked(ROOT/(entry['local_image']+'.receipt.json')).read_text())
            if rec['source_zip_sha256'] != entry['sha256'] or rec['member'] != entry['member']:
                raise ValueError('Source mismatch')
            source.append(rec['sha256'])
        p = checked(ROOT/'cache/3d_neurovfm_v1'/(key+'.npz'))
        with np.load(p,allow_pickle=False) as shard:
            if (set(shard.files) != {'source_hashes','weights_sha256','valid','features_bits','preprocess_version'}
                    or shard['weights_sha256'].item() != WEIGHT or shard['source_hashes'].tolist()!=source
                    or shard['valid'].dtype != np.bool_ or shard['preprocess_version'].item()!='braindiff-48x224x192-grid-2016x1024'):
                raise ValueError('Feature provenance mismatch')
        x, v = _load_feature_pair(p)
        if x.shape != (2,2016,768) or not torch.isfinite(x).all() or int(v.all(0).sum()) < 2:
            raise ValueError('Corrupt or unevaluable pair; stop instead of removing it')
        hashes[key] = digest(p)
        cache[key] = (x.bfloat16().cuda(), v.cuda())
        rows.append({k:c[k] for k in ('partition','case_id','patient_uid','change')})
    return [r for r in rows if r['partition']=='train'], [r for r in rows if r['partition']=='validation'], cache, hashes


def run(check, stats):
    import torch
    import numpy as np
    from braindiff_rsi.spatial_pilot import SEEDS, ARMS, SHUFFLES, fit, evaluate
    from braindiff_rsi.train import TrainConfig, manifest_digest, LABELS, build_model
    from braindiff_rsi.metrics import majority, score
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if torch.cuda.device_count()!=1:
        raise RuntimeError('Not isolated')
    torch.cuda.set_per_process_memory_fraction(1_500_000_000/torch.cuda.get_device_properties(0).total_memory)
    torch.use_deterministic_algorithms(True)
    train, val, cache, hashes = data(torch, np, manifest_digest, check)
    check()
    run_spec = dict(plan=PLAN,encoder=WEIGHT,features=hashes,device=GPU_UUID,torch=str(torch.__version__),
        labels=LABELS, arms=ARMS,configs=[vars(TrainConfig(seed=s)) for s in SEEDS], permutations=SHUFFLES,
        code={str(p.relative_to(CODE)):manifest_digest(p) for p in [Path(__file__), *sorted((CODE/'braindiff_rsi').glob('*.py'))]},
        training=Counter(r['change'] for r in train),validation=Counter(r['change'] for r in val),
        score_at_epoch=10, test_features_read=0, direction='sensitivity only; no verified inverse labels')
    RUN.mkdir(mode=0o700)
    store(RUN/'spec.json',run_spec)
    baseline = majority(train)
    base = score(val,{r['case_id']:baseline for r in val})
    base.pop('errors')
    summary = dict(majority=baseline, reference=base,results=[])
    print('pilot ready',run_spec['training'],run_spec['validation'],flush=True)
    for seed in SEEDS:
        for arm in ARMS:
            check()
            guard(stats)
            tag = f'{arm}_{seed}'
            start = time.monotonic()
            model, steps, history = fit(train,cache,arm,TrainConfig(seed=seed),check)
            if steps!=180 or len(history)!=10:
                raise ValueError('Incomplete training schedule')
            checkpoint = RUN/(tag+'.pt')
            with checkpoint.open('xb') as f:
                torch.save(model.state_dict(),f)
            # Score the saved parameters. Check against the original unoptimized class.
            model.load_state_dict(torch.load(checkpoint,map_location='cuda',weights_only=True),strict=True)
            ref = build_model(arm).cuda().eval()
            ref.load_state_dict(model.state_dict(),strict=True)
            with torch.no_grad():
                x,v = cache[train[0]['case_id']]
                torch.testing.assert_close(model(x,v).logits,ref(x.float(),v).logits,rtol=2e-5,atol=2e-6)
            train_score,_ = evaluate(model,train,cache)
            metrics,detail = evaluate(model,val,cache,probes=True)
            check()
            rec = dict(mode=arm,seed=seed,params=sum(p.numel() for p in model.parameters()),steps=steps,
                weighted_loss=history,train=train_score,validation=metrics,seconds=round(time.monotonic()-start,3),
                weights_sha256=manifest_digest(checkpoint))
            store(RUN/(tag+'.json'),dict(summary=rec,predictions=detail))
            summary['results'].append(rec)
            print(tag,steps,metrics['macro_f1'],metrics['correct'],metrics['predictions'],rec['seconds'],flush=True)
            del model,ref
    check()
    guard(stats)
    stats.update(allocated_mib=torch.cuda.max_memory_allocated()//2**20,reserved_mib=torch.cuda.max_memory_reserved()//2**20)
    return summary


def guarded_run(destination, experiment):
    os.umask(0o077)
    if (Path.cwd().resolve()!=ROOT or destination.parent != ROOT/'runs'
            or destination.exists() or destination.is_symlink()):
        raise RuntimeError('Invalid root or existing run')
    for d in (destination.parent,ROOT/'tmp',CODE):
        checked(d)
    stats = dict(project_before=space())
    guard(stats,initial=True)
    lock = ROOT/'.project-lock'
    with lock.open('x') as f:
        json.dump(dict(pid=os.getpid(),stage=destination.name),f)
    try:
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp',prefix='pilot-') as work:
            os.environ.update(CUDA_VISIBLE_DEVICES=GPU_UUID,HF_HUB_OFFLINE='1',HF_HOME=work,TMPDIR=work,
                XDG_CACHE_HOME=work,CUDA_CACHE_PATH=work,TRITON_CACHE_DIR=work,TORCHINDUCTOR_CACHE_DIR=work,
                OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
            stop, failed = threading.Event(),threading.Event()
            def check():
                if failed.is_set():
                    raise RuntimeError('GPU or disk guard interrupted pilot')
            def watch():
                while not stop.wait(3):
                    try:
                        guard(stats)
                        if stats['max_used_mib'] >= 2048 or shutil.disk_usage(ROOT).free < 50_100_000_000:
                            raise RuntimeError('Resource limit')
                    except Exception:
                        failed.set()
                        return
            worker = threading.Thread(target=watch,daemon=True)
            worker.start()
            start = time.monotonic()
            try:
                summary = experiment(check,stats)
            finally:
                stop.set()
                worker.join()
            check()
        stats.update(elapsed_s=round(time.monotonic()-start,2),project_before_summary=space())
        store(destination/'summary.json',dict(**summary,resources=stats))
        print('finished',stats,flush=True)
    finally:
        lock.unlink()


def main():
    guarded_run(RUN, run)


if __name__ == '__main__':
    main()
