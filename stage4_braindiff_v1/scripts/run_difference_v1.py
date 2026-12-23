"""Development comparison of two difference-only models with fixed baselines."""
import json
import time
from collections import Counter
from pathlib import Path

from run_spatial_pilot import (CODE, ROOT, PLAN, WEIGHT, GPU_UUID, guard, guarded_run,
                               checked, store, data, RUN as SPATIAL_PREVIOUS)

RUN = ROOT/'runs/difference_v1'
BALANCE_RUN = ROOT/'runs/balance_v1'
BALANCE_SHA = '48ccb963e840e8e37c3c4d5976c7c2ef9b80a839bfdcc7d966b2a34478661681'
SPATIAL_SPEC = 'e1ab1a62b34e492a5aabd41871234cc06c64c9781de1a82d4801ec6c62c4a2e2'

# Fixed before observing new results. Validation development only, not a clinical gate.
GATE = dict(seeds=[17,29,41], epochs=30,
            control='T1-only balanced sampling plain CE epoch 30 saved baseline',
            superiority='at least 2/3 seeds strictly exceed control macro-F1 and balanced accuracy; mean both gains >=0.03',
            sensitivity='descriptive permutation and wrong-patient results; not proof',
            test='only apply once to fixed selected candidate if superiority holds; report all seeds')


def run(check,stats):
    import torch
    import numpy as np
    from braindiff_rsi.temporal_contrast import DIFFERENCE_ARMS
    from braindiff_rsi.spatial_pilot import SEEDS, fit, evaluate
    from braindiff_rsi.metrics import INVERSE
    from braindiff_rsi.train import TrainConfig, manifest_digest, LABELS

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if torch.cuda.device_count()!=1:
        raise RuntimeError('Device isolation failed')
    torch.cuda.set_per_process_memory_fraction(1_500_000_000/torch.cuda.get_device_properties(0).total_memory)
    torch.use_deterministic_algorithms(True)
    if manifest_digest(BALANCE_RUN/'summary.json')!=BALANCE_SHA:
        raise ValueError('Saved baseline changed')
    baseline=json.loads((BALANCE_RUN/'summary.json').read_text())
    train,val,cache,hashes=data(torch,np,manifest_digest,check)
    old_spec=json.loads((SPATIAL_PREVIOUS/'spec.json').read_text())
    if hashes!=old_spec['features']:
        raise ValueError('Feature drift')
    plans={r['case_id']:r for r in json.loads((ROOT/'data/training/atlas-plan.json').read_text())['cases']}
    cfgs=[TrainConfig(epochs=30,seed=s) for s in SEEDS]
    RUN.mkdir(mode=0o700)
    store(RUN/'spec.json',dict(plan=PLAN,encoder=WEIGHT,features=hashes,device=GPU_UUID,torch=str(torch.__version__),
        labels=LABELS,arms=DIFFERENCE_ARMS,configs=[vars(c) for c in cfgs],balanced_sampling=True,uniform_ce=True,
        baseline_summary_sha256=BALANCE_SHA,gate=GATE,
        code={str(p.relative_to(CODE)):manifest_digest(p) for p in [Path(__file__),CODE/'scripts/run_spatial_pilot.py',*sorted((CODE/'braindiff_rsi').glob('*.py'))]}))
    # Same-modality, different-patient cyclic donor for a gross pairing probe.
    donors={}
    for modality in set(r['modality'] for r in plans.values()):
        pool=sorted([r for r in val if plans[r['case_id']]['modality']==modality],key=lambda r:r['case_id'])
        if len(pool)<2:
            raise ValueError('Need two validation patients per modality for wrong-patient probe')
        for i,r in enumerate(pool):
            donor=pool[(i+1)%len(pool)]
            if donor['patient_uid']==r['patient_uid'] or plans[donor['case_id']]['series_t1']!=plans[r['case_id']]['series_t1']:
                raise ValueError('Invalid donor')
            donors[r['case_id']]=donor['case_id']

    controls={}
    for seed in SEEDS:
        old=json.loads((BALANCE_RUN/f'latest_only_{seed}_balanced_ce_30.json').read_text())
        if old['summary']['weights_sha256']!=next(r['weights_sha256'] for r in baseline['results']
               if r['mode']=='latest_only' and r['policy']=='balanced_ce' and r['epoch']==30 and r['seed']==seed):
            raise ValueError('Baseline record mismatch')
        controls[seed]=old
    results=[]
    for cfg in cfgs:
        for arm in DIFFERENCE_ARMS:
            guard(stats)
            check()
            start=time.monotonic()
            model,steps,history=fit(train,cache,arm,cfg,check,balanced=True,uniform_loss=True)
            if steps!=540 or len(history)!=30:
                raise RuntimeError('Incomplete schedule')
            checkpoint=RUN/f'{arm}_{cfg.seed}.pt'
            with checkpoint.open('xb') as f:
                torch.save(model.state_dict(),f)
            train_score,_=evaluate(model,train,cache)
            metrics,detail=evaluate(model,val,cache,probes=True)
            inverse_match=sum(rec['swap']['label']==INVERSE[rec['normal']['label']] for rec in detail.values())
            wrong={}
            with torch.no_grad():
                for row in val:
                    key=row['case_id']; donor=donors[key]
                    x0,v0=cache[key]; x1,v1=cache[donor]
                    pair=torch.stack([x0[0],x1[1]])
                    mask=torch.stack([v0[0],v1[1]])
                    z=model(pair,mask).logits
                    if not torch.isfinite(z).all():
                        raise RuntimeError('Non-finite wrong-patient score')
                    wrong[key]=dict(label=LABELS[int(z.argmax())],probs=z.softmax(-1).tolist())
            metrics.update(inverse_rule_matches=inverse_match,wrong_patient_changed=sum(
                wrong[key]['label']!=detail[key]['normal']['label'] for key in detail),
                wrong_patient_predictions=dict(Counter(v['label'] for v in wrong.values())))
            ctrl=controls[cfg.seed]['predictions']
            # Explicit paired patient outcomes versus the T1-only control.
            truthtable={r['case_id']:r['change'] for r in val}
            gain=[]; loss=[]
            for key in sorted(detail):
                new_right=detail[key]['normal']['label']==truthtable[key]
                old_right=ctrl[key]['normal']['label']==truthtable[key]
                if new_right and not old_right: gain.append(key)
                if old_right and not new_right: loss.append(key)
            record=dict(mode=arm,seed=cfg.seed,params=sum(p.numel() for p in model.parameters()),
                trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
                steps=steps,weighted_loss=history,train=train_score,validation=metrics,
                versus_t1_only=dict(gained_correct=gain,lost_correct=loss,net=len(gain)-len(loss)),
                seconds=round(time.monotonic()-start,3),checkpoint_sha256=manifest_digest(checkpoint))
            store(RUN/f'{arm}_{cfg.seed}.json',dict(summary=record,predictions=detail,wrong_patient=wrong))
            results.append(record)
            print(arm,cfg.seed,'val',metrics['correct'],round(metrics['macro_f1'],3),round(metrics['balanced_accuracy'],3),
                  'hit',metrics['predictions'],'gain/loss',len(gain),len(loss),'inverse rule',inverse_match,
                  'perm change',metrics['perm_changed'],flush=True)
            del model
    guard(stats)
    stats.update(allocated_mib=torch.cuda.max_memory_allocated()//2**20,reserved_mib=torch.cuda.max_memory_reserved()//2**20)
    return dict(training=Counter(r['change'] for r in train),validation=Counter(r['change'] for r in val),
                gate=GATE,results=results,labels=LABELS)


if __name__=='__main__':
    guarded_run(RUN,run)
