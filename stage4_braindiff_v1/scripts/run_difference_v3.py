"""Feature-dropout and weight-decay regularization of the overfitting diff model."""
import json
import time
from collections import Counter
from pathlib import Path

from run_spatial_pilot import CODE, ROOT, PLAN, WEIGHT, GPU_UUID, guard, guarded_run, store, data

RUN=ROOT/'runs/difference_v3'
BALANCE=ROOT/'runs/balance_v1'
BALANCE_SHA='48ccb963e840e8e37c3c4d5976c7c2ef9b80a839bfdcc7d966b2a34478661681'
SETTINGS=(
    dict(mode='difference_drop20',weight_decay=0.01,label='drop20_wd01'),
    dict(mode='difference_drop40',weight_decay=0.01,label='drop40_wd01'),
    dict(mode='difference_drop20_wd100',weight_decay=0.1,label='drop20_wd100'),
)
SEEDS=(17,29,41)


def run(check,stats):
    import torch
    import numpy as np
    from braindiff_rsi.spatial_pilot import fit,evaluate
    from braindiff_rsi.train import TrainConfig,manifest_digest,LABELS
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    if torch.cuda.device_count()!=1:raise RuntimeError('Isolation failed')
    torch.cuda.set_per_process_memory_fraction(1_500_000_000/torch.cuda.get_device_properties(0).total_memory)
    torch.use_deterministic_algorithms(True)
    if manifest_digest(BALANCE/'summary.json')!=BALANCE_SHA:raise ValueError('Baseline changed')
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
        labels=LABELS,settings=SETTINGS,seeds=SEEDS,epochs=30,balanced_sampling=True,uniform_ce=True,
        diagnosis='difference_only training loss 1.616 -> 0.058, train70/70 val10/15; test_input_dropout and stronger decay',
        primary_epoch=30, curves_are_diagnostic_not_for_checkpoint_selection=True,
        gate='at least 2/3 seeds beat T1-only control in both macro-F1 and balanced accuracy; both mean gains >=0.03',
        code={str(p.relative_to(CODE)):manifest_digest(p) for p in [Path(__file__),
              CODE/'scripts/run_spatial_pilot.py',*sorted((CODE/'braindiff_rsi').glob('*.py'))]}))
    results=[]
    for seed in SEEDS:
        for setting in SETTINGS:
            guard(stats);check()
            start=time.monotonic();curve=[]
            def record(epoch,steps,model):
                if epoch%5==0:
                    model.eval()
                    ts,_=evaluate(model,train,cache)
                    vs,_=evaluate(model,val,cache,probes=True)
                    curve.append(dict(epoch=epoch,steps=steps,train_correct=ts['correct'],val_correct=vs['correct'],
                                      val_f1=vs['macro_f1'],val_balanced=vs['balanced_accuracy']))
                return False
            mode=setting['mode'];wd=setting['weight_decay'];tag=setting['label']
            cfg=TrainConfig(epochs=30,seed=seed,weight_decay=wd)
            model,steps,history=fit(train,cache,mode,cfg,check,balanced=True,uniform_loss=True,after_epoch=record)
            if steps!=540 or len(history)!=30:raise RuntimeError('Schedule mismatch')
            checkpoint=RUN/f'{tag}_{seed}.pt'
            with checkpoint.open('xb') as f:torch.save(model.state_dict(),f)
            train_score,_=evaluate(model,train,cache);metrics,detail=evaluate(model,val,cache,probes=True)
            truth={r['case_id']:r['change'] for r in val};old=controls[seed]['predictions'];gain=[];loss=[]
            for key in sorted(detail):
                new_right=detail[key]['normal']['label']==truth[key];old_right=old[key]['normal']['label']==truth[key]
                if new_right and not old_right:gain.append(key)
                if old_right and not new_right:loss.append(key)
            rec=dict(mode=mode,label=tag,weight_decay=wd,seed=seed,params=sum(p.numel() for p in model.parameters()),
                     steps=steps,weighted_loss=history,train=train_score,validation=metrics,curve=curve,
                     versus_t1_only=dict(gained_correct=gain,lost_correct=loss,net=len(gain)-len(loss)),
                     seconds=round(time.monotonic()-start,3),checkpoint_sha256=manifest_digest(checkpoint))
            store(RUN/f'{tag}_{seed}.json',dict(summary=rec,predictions=detail))
            results.append(rec)
            print(tag,seed,'train',train_score['correct'],'loss',round(history[-1],3),'val',metrics['correct'],
                  round(metrics['macro_f1'],3),round(metrics['balanced_accuracy'],3),'hit',metrics['predictions'],
                  'curve',[(r['epoch'],r['train_correct'],r['val_correct']) for r in curve],flush=True)
            del model
    guard(stats)
    stats.update(allocated_mib=torch.cuda.max_memory_allocated()//2**20,reserved_mib=torch.cuda.max_memory_reserved()//2**20)
    return dict(training=Counter(r['change'] for r in train),validation=Counter(r['change'] for r in val),
                settings=SETTINGS,results=results,labels=LABELS)


if __name__=='__main__':
    guarded_run(RUN,run)
