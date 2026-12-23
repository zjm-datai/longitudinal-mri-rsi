"""Run from the shared project root; do not copy any features off the server."""
import json
import time
from collections import Counter
from pathlib import Path

from run_spatial_pilot import (CODE, ROOT, PLAN, WEIGHT, GPU_UUID, guard, guarded_run,
                               checked, store, RUN as PREVIOUS)

RUN = ROOT / 'runs/memorize10_v1'
SPEC_SHA = 'e1ab1a62b34e492a5aabd41871234cc06c64c9781de1a82d4801ec6c62c4a2e2'


def run(check, stats):
    import torch
    from braindiff_rsi.memorize import select, monitor, stable_fit, MAX_EPOCHS, MIN_EPOCHS, INTERVAL
    from braindiff_rsi.spatial_pilot import fit, ARMS, SEEDS, evaluate
    from braindiff_rsi.train import LABELS, TrainConfig, _load_feature_pair, manifest_digest, build_model
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if torch.cuda.device_count()!=1:
        raise RuntimeError('Device isolation failed')
    torch.cuda.set_per_process_memory_fraction(1_500_000_000/torch.cuda.get_device_properties(0).total_memory)
    torch.use_deterministic_algorithms(True)
    def pinned(path,expected):
        if manifest_digest(checked(path)) != expected:
            raise ValueError('Input digest mismatch')
        return json.loads(path.read_text())
    prev = pinned(PREVIOUS/'spec.json',SPEC_SHA)
    cases = pinned(ROOT/'data/training/atlas-plan.json',PLAN)['cases']
    if (prev['plan']!=PLAN or prev['encoder']!=WEIGHT or prev['labels']!=list(LABELS)
            or prev['arms']!=list(ARMS) or prev['configs']!=[vars(TrainConfig(seed=s)) for s in SEEDS]
            or Counter(r['partition'] for r in cases)!={'train':70,'validation':15,'test':15}):
        raise ValueError('Cohort or pilot drift')
    rows = select(cases)
    cache, digests = {}, {}
    for row in rows:
        check()
        key = row['case_id']
        p = checked(ROOT/'cache/3d_neurovfm_v1'/(key+'.npz'))
        digests[key] = manifest_digest(p)
        if digests[key]!=prev['features'][key]:
            raise ValueError('Feature changed since pilot')
        x,v = _load_feature_pair(p)
        if x.shape!=(2,2016,768) or not torch.isfinite(x).all() or not v.all(0).any():
            raise ValueError('Invalid pair')
        cache[key] = (x.bfloat16().cuda(),v.cuda())
    if len(set(digests.values()))!=10:
        raise ValueError('Duplicate inputs')
    cfgs = [TrainConfig(seed=s, epochs=MAX_EPOCHS) for s in SEEDS]
    RUN.mkdir(mode=0o700)
    store(RUN/'spec.json',dict(previous=SPEC_SHA,plan=PLAN,device=GPU_UUID,torch=str(torch.__version__),
          training_rows=rows,features=digests,arms=ARMS,configs=[vars(c) for c in cfgs],
          code={str(p.relative_to(CODE)):manifest_digest(p) for p in
                [Path(__file__),CODE/'scripts/run_spatial_pilot.py',*sorted((CODE/'braindiff_rsi').glob('*.py'))]}))
    results = []
    print('Train-only capacity check: 10 different patients, two per label',flush=True)
    for cfg in cfgs:
        for arm in ARMS:
            guard(stats)
            check()
            start = time.monotonic()
            curve = []
            tag = f'{arm}_{cfg.seed}'
            model, steps, losses = fit(rows,cache,arm,cfg,check,after_epoch=monitor(rows,cache,curve))
            if (not stable_fit(curve) and len(losses)!=MAX_EPOCHS) or steps!=len(losses)*3:
                raise RuntimeError('Unexpected stopping point')
            checkpoint = RUN/(tag+'.pt')
            with checkpoint.open('xb') as f:
                torch.save(model.state_dict(),f)
            # Independent replay with original (unpacked) CPU implementation.
            torch.manual_seed(cfg.seed)
            ref = build_model(arm).eval()
            weights = torch.load(checkpoint,map_location='cpu',weights_only=True)
            move = float(sum((w-weights[k]).square().sum() for k,w in ref.state_dict().items()).sqrt())
            if not move>0:
                raise RuntimeError('Weights did not update')
            ref.load_state_dict(weights,strict=True)
            metrics,detail = evaluate(model,rows,cache)
            diffs = []
            with torch.no_grad():
                for key,(x,v) in cache.items():
                    probs = ref(x.float().cpu(),v.cpu()).logits.softmax(-1)
                    expected = detail[key]['normal']
                    if LABELS[int(probs.argmax())]!=expected['label']:
                        raise RuntimeError('CPU replay label mismatch')
                    diffs.append(float((probs-torch.tensor(expected['probs'])).abs().max()))
            if max(diffs)>1e-4 or metrics['correct']!=curve[-1]['correct']:
                raise RuntimeError('Replay mismatch')
            rec = dict(arm=arm,seed=cfg.seed,first_observed_perfect=next((c['epoch'] for c in curve if c['correct']==10),None),
                       stable_fit=stable_fit(curve),epochs=len(losses),steps=steps,curve=curve,final=metrics,
                       loss_first=losses[0],loss_last=losses[-1],weight_change=move,replay_max_error=max(diffs),
                       seconds=round(time.monotonic()-start,3),checkpoint_sha256=manifest_digest(checkpoint))
            store(RUN/(tag+'.json'),dict(summary=rec,losses=losses,predictions=detail))
            results.append(rec)
            print(tag,'10/60/final:',curve[0]['correct'],curve[5]['correct'],metrics['correct'],
                  'first perfect:',rec['first_observed_perfect'],'stop:',len(losses),'stable:',stable_fit(curve),flush=True)
    guard(stats)
    stats.update(allocated_mib=torch.cuda.max_memory_allocated()//2**20,reserved_mib=torch.cuda.max_memory_reserved()//2**20)
    return dict(training_only=True, validation_features_read=0,test_features_read=0,
                per_class=2,labels=LABELS,selection='first two per class by SHA256(memorize10-v1:case_id)',
                interval=INTERVAL,minimum_epochs=MIN_EPOCHS,maximum_epochs=MAX_EPOCHS,
                configs=[vars(c) for c in cfgs],results=results)


if __name__=='__main__':
    guarded_run(RUN,run)
