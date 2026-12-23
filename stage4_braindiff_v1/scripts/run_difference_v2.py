"""Regularization follow-up: smaller widths and variance-reducing global pooling."""
import json
import time
from collections import Counter
from pathlib import Path

from run_spatial_pilot import CODE, ROOT, PLAN, WEIGHT, GPU_UUID, guard, guarded_run, store, data

RUN=ROOT/'runs/difference_v2'
BALANCE=ROOT/'runs/balance_v1'
BALANCE_SHA='48ccb963e840e8e37c3c4d5976c7c2ef9b80a839bfdcc7d966b2a34478661681'
VARIANTS=('difference_global','difference_only_32','difference_only_16')
SEEDS=(17,29,41)


def run(check,stats):
    import torch
    import numpy as np
    from braindiff_rsi.spatial_pilot import fit,evaluate
    from braindiff_rsi.train import TrainConfig,manifest_digest,LABELS
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if torch.cuda.device_count()!=1:
        raise RuntimeError('Isolation failed')
    torch.cuda.set_per_process_memory_fraction(1_500_000_000/torch.cuda.get_device_properties(0).total_memory)
    torch.use_deterministic_algorithms(True)
    if manifest_digest(BALANCE/'summary.json')!=BALANCE_SHA:
        raise ValueError('Baseline changed')
    baseline=json.loads((BALANCE/'summary.json').read_text())
    train,val,cache,hashes=data(torch,np,manifest_digest,check)
    controls={}
    for seed in SEEDS:
        old=json.loads((BALANCE/f'latest_only_{seed}_balanced_ce_30.json').read_text())
        if old['summary']['weights_sha256']!=next(r['weights_sha256'] for r in baseline['results']
               if r['mode']=='latest_only' and r['policy']=='balanced_ce' and r['epoch']==30 and r['seed']==seed):
            raise ValueError('Control mismatch')
        controls[seed]=old
    RUN.mkdir(mode=0o700)
    store(RUN/'spec.json',dict(plan=PLAN,encoder=WEIGHT,features=hashes,device=GPU_UUID,torch=str(torch.__version__),
        labels=LABELS,variants=VARIANTS,seeds=SEEDS,epochs=30,balanced_sampling=True,uniform_ce=True,
        rationale='difference_only_64 fits train 69-70/70; reduce projected width and spatial variance',
        baseline_summary_sha256=BALANCE_SHA,
        gate='at least 2/3 seeds beat T1-only control in both macro-F1 and balanced accuracy; both mean gains >=0.03',
        code={str(p.relative_to(CODE)):manifest_digest(p) for p in [Path(__file__),CODE/'scripts/run_spatial_pilot.py',
              *sorted((CODE/'braindiff_rsi').glob('*.py'))]}))
    results=[]
    for seed in SEEDS:
        for mode in VARIANTS:
            guard(stats);check()
            start=time.monotonic()
            model,steps,history=fit(train,cache,mode,TrainConfig(epochs=30,seed=seed),check,balanced=True,uniform_loss=True)
            if steps!=540 or len(history)!=30:
                raise RuntimeError('Schedule mismatch')
            checkpoint=RUN/f'{mode}_{seed}.pt'
            with checkpoint.open('xb') as f:
                torch.save(model.state_dict(),f)
            train_score,_=evaluate(model,train,cache)
            metrics,detail=evaluate(model,val,cache,probes=True)
            truth={r['case_id']:r['change'] for r in val}; old=controls[seed]['predictions']
            gain=[];loss=[]
            for key in sorted(detail):
                new_right=detail[key]['normal']['label']==truth[key]
                old_right=old[key]['normal']['label']==truth[key]
                if new_right and not old_right:gain.append(key)
                if old_right and not new_right:loss.append(key)
            rec=dict(mode=mode,seed=seed,params=sum(p.numel() for p in model.parameters()),steps=steps,
                     weighted_loss=history,train=train_score,validation=metrics,
                     versus_t1_only=dict(gained_correct=gain,lost_correct=loss,net=len(gain)-len(loss)),
                     seconds=round(time.monotonic()-start,3),checkpoint_sha256=manifest_digest(checkpoint))
            store(RUN/f'{mode}_{seed}.json',dict(summary=rec,predictions=detail))
            results.append(rec)
            print(mode,seed,'params',rec['params'],'train',train_score['correct'],'val',metrics['correct'],
                  round(metrics['macro_f1'],3),round(metrics['balanced_accuracy'],3),'hit',metrics['predictions'],
                  'gain/loss',len(gain),len(loss),'permChange',metrics['perm_changed'],flush=True)
            del model
    guard(stats)
    stats.update(allocated_mib=torch.cuda.max_memory_allocated()//2**20,reserved_mib=torch.cuda.max_memory_reserved()//2**20)
    return dict(training=Counter(r['change'] for r in train),validation=Counter(r['change'] for r in val),
                variants=VARIANTS,results=results,labels=LABELS)


if __name__=='__main__':
    guarded_run(RUN,run)
