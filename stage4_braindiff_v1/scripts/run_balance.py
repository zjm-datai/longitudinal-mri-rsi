"""Fixed 10/30 epoch comparison with natural, balanced, and balanced + plain CE."""
import json
import time
from collections import Counter
from pathlib import Path

from run_spatial_pilot import (CODE, ROOT, PLAN, WEIGHT, GPU_UUID, guard, guarded_run,
                               checked, store, data, RUN as PREVIOUS)

RUN = ROOT/'runs/balance_v1'
POLICIES = ('natural','balanced','balanced_ce')


def run(check,stats):
    import torch
    import numpy as np
    from braindiff_rsi.balance import prior_adjust, balanced_epochs
    from braindiff_rsi.spatial_pilot import SEEDS, ARMS, fit, evaluate
    from braindiff_rsi.train import TrainConfig, manifest_digest, LABELS, build_model
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if torch.cuda.device_count()!=1:
        raise RuntimeError('Not isolated')
    torch.cuda.set_per_process_memory_fraction(1_500_000_000/torch.cuda.get_device_properties(0).total_memory)
    torch.use_deterministic_algorithms(True)
    train,val,cache,hashes = data(torch,np,manifest_digest,check)
    spec = checked(PREVIOUS/'spec.json')
    if (manifest_digest(spec)!='e1ab1a62b34e492a5aabd41871234cc06c64c9781de1a82d4801ec6c62c4a2e2'
            or hashes!=json.loads(spec.read_text())['features']):
        raise RuntimeError('Feature drift')
    counts = Counter(r['change'] for r in train)
    configs = [TrainConfig(epochs=30,seed=s) for s in SEEDS]
    RUN.mkdir(mode=0o700)
    store(RUN/'spec.json',dict(plan=PLAN,encoder=WEIGHT,features=hashes,device=GPU_UUID,torch=str(torch.__version__),
        labels=LABELS, arms=ARMS,configs=[vars(c) for c in configs],policies=POLICIES,
        code={str(p.relative_to(CODE)):manifest_digest(p) for p in [Path(__file__),CODE/'scripts/run_spatial_pilot.py',*sorted((CODE/'braindiff_rsi').glob('*.py'))]},
        training=counts,validation=Counter(r['change'] for r in val),score_epochs=[10,30],test_features_read=0))
    results=[]
    def snapshot(epoch,steps,model):
        if epoch not in (10,30):
            return False
        check()
        tag=f'{arm}_{cfg.seed}_{policy}_{epoch}'
        checkpoint=RUN/(tag+'.pt')
        with checkpoint.open('xb') as f:
            torch.save(model.state_dict(),f)
        train_score,_ = evaluate(model,train,cache)
        metrics,detail = evaluate(model,val,cache,probes=True)
        adjusted = prior_adjust(val,detail,counts,policy)
        replay=None
        if policy=='natural' and epoch==10:
            old = torch.load(checked(PREVIOUS/f'{arm}_{cfg.seed}.pt'),map_location='cuda',weights_only=True)
            replay = max(float((v-old[k]).abs().max()) for k,v in model.state_dict().items())
            if replay>1e-5:
                raise RuntimeError('Original pilot not reproduced')
        # Check saved weights with original unoptimized class; no update in eval.
        ref=build_model(arm).cuda().eval()
        ref.load_state_dict(torch.load(checkpoint,map_location='cuda',weights_only=True),strict=True)
        x,v=cache[train[0]['case_id']]
        torch.testing.assert_close(model(x,v).logits,ref(x.float(),v).logits,rtol=3e-5,atol=5e-6)
        record=dict(mode=arm,seed=cfg.seed,policy=policy,epoch=epoch,steps=steps,
                    train=train_score,validation=metrics,adjusted=adjusted,original_max_diff=replay,
                    weights_sha256=manifest_digest(checkpoint))
        store(RUN/(tag+'.json'),dict(summary=record,predictions=detail))
        results.append(record)
        print(tag,train_score['correct'],metrics['correct'],round(metrics['macro_f1'],3),metrics['predictions'],flush=True)
        return False

    for cfg in configs:
        schedule=balanced_epochs(train,cfg.seed)
        exposure=Counter()
        for _ in range(30):
            order=next(schedule)
            if Counter(r['change'] for r in order)!={k:14 for k in LABELS}:
                raise ValueError('Incorrect class balance')
            exposure.update(r['case_id'] for r in order)
        if len(exposure)!=70:
            raise ValueError('Patient excluded from balanced exposure')
        store(RUN/f'exposures_{cfg.seed}.json',exposure)
        for arm in ARMS:
            for policy in POLICIES:
                guard(stats)
                check()
                start=time.monotonic()
                _,steps,history=fit(train,cache,arm,cfg,check,after_epoch=snapshot,
                                     balanced=policy!='natural',uniform_loss=policy=='balanced_ce')
                if steps!=540 or len(history)!=30:
                    raise ValueError('Unexpected schedule')
                store(RUN/f'loss_{arm}_{cfg.seed}_{policy}.json',dict(loss=history,seconds=time.monotonic()-start))
    guard(stats)
    stats.update(allocated_mib=torch.cuda.max_memory_allocated()//2**20,reserved_mib=torch.cuda.max_memory_reserved()//2**20)
    return dict(training=counts,results=results,labels=LABELS)


if __name__=='__main__':
    guarded_run(RUN,run)
