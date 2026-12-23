"""One-time locked evaluation of the validation-selected simple baseline.

CPU only; no fitting, no checkpoint selection on test, no label edits.
"""
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
ROOT = Path('/data/workspace/zhujunmiao/longitudinal-mri-rsi')
sys.path.insert(0, str(ROOT/'stage4_braindiff_v1'))
import torch
from braindiff_rsi.metrics import score
from braindiff_rsi.train import LABELS, _load_feature_pair, build_model, manifest_digest

PLAN = '1bbd7f801adaa5a64eef28260f0809c1237cde7e403b96e3be4a1c6f502e70e7'
BALANCE = '48ccb963e840e8e37c3c4d5976c7c2ef9b80a839bfdcc7d966b2a34478661681'
CANDIDATE = dict(mode='latest_only', policy='balanced_ce', epoch=30, epochs=30, accumulation=4,
                 learning_rate=3e-4, weight_decay=0.01, seed_order=(17,29,41))


def main():
    os.umask(0o077)
    if Path.cwd().resolve()!=ROOT or (ROOT/'.project-lock').exists():
        raise RuntimeError('Wrong root or project busy')
    torch.set_num_threads(2)
    plan_path = ROOT/'data/training/atlas-plan.json'
    if manifest_digest(plan_path)!=PLAN:
        raise ValueError('Frozen plan mismatch')
    summary_path = ROOT/'runs/balance_v1/summary.json'
    if manifest_digest(summary_path)!=BALANCE:
        raise ValueError('Finalist source changed')
    report = json.loads(summary_path.read_text())
    if report['training']!={'increased':10,'stable':38,'decreased':12,'new':6,'resolved':4}:
        raise ValueError('Training counts differ')
    cases = json.loads(plan_path.read_text())['cases']
    test = sorted([r for r in cases if r['partition']=='test'],key=lambda r:r['case_id'])
    other = [r for r in cases if r['partition']!='test']
    other_studies={s for r in other for s in (r['study_t0'],r['study_t1'])}
    test_studies={s for r in test for s in (r['study_t0'],r['study_t1'])}
    if (len(test)!=15 or len(other)!=85 or {r['patient_uid'] for r in test}&{r['patient_uid'] for r in other}
            or len({r['patient_uid'] for r in test})!=15 or len(test_studies)!=30 or other_studies&test_studies):
        raise ValueError('Test isolation failed')
    cache={}
    for r in test:
        p=ROOT/'cache/3d_neurovfm_v1'/(r['case_id']+'.npz')
        if p.is_symlink() or p.resolve()!=p:
            raise ValueError('Unsafe feature path')
        x,v=_load_feature_pair(p)
        if x.shape!=(2,2016,768) or not torch.isfinite(x).all():
            raise ValueError('Invalid held-out feature')
        cache[r['case_id']]=(x,v)
    dest=ROOT/'runs/finalist_test_v1'
    dest.mkdir(mode=0o700)
    baseline=score(test,{r['case_id']:'stable' for r in test})
    baseline.pop('errors')
    baseline['predictions']={'stable':15}
    runs=[]
    for seed in CANDIDATE['seed_order']:
        record=next(r for r in report['results'] if r['mode']==CANDIDATE['mode'] and r['policy']==CANDIDATE['policy']
                    and r['epoch']==CANDIDATE['epoch'] and r['seed']==seed)
        checkpoint=ROOT/'runs/balance_v1'/f"{CANDIDATE['mode']}_{seed}_{CANDIDATE['policy']}_{CANDIDATE['epoch']}.pt"
        if manifest_digest(checkpoint)!=record['weights_sha256']:
            raise ValueError('Weight receipt differs')
        torch.manual_seed(seed)
        model=build_model(CANDIDATE['mode']).eval()
        model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
        pred={}; probabilities={}
        with torch.no_grad():
            for r in test:
                z=model(*cache[r['case_id']]).logits
                if not torch.isfinite(z).all():
                    raise ValueError('Invalid logits')
                p=LABELS[int(z.argmax())]
                pred[r['case_id']]=p
                probabilities[r['case_id']]=z.softmax(-1).tolist()
        result=score(test,pred)
        result.pop('errors')
        result['correct']=sum(pred[r['case_id']]==r['change'] for r in test)
        result['predictions']=dict(Counter(pred.values()))
        result['validation_selected_score']=record['validation']
        with (dest/f'seed_{seed}_predictions.json').open('x') as f:
            json.dump(probabilities,f,indent=2)
        runs.append(dict(seed=seed,test=result,weights_sha256=record['weights_sha256']))
    output=dict(candidate=CANDIDATE,selection='validation only; one-time locked test of all three saved seeds',
                limitation='weak automatically extracted report labels; historically seen test cohort, not pristine external benchmark',
                baseline_stable=baseline,runs=runs)
    with (dest/'summary.json').open('x') as f:
        json.dump(output,f,indent=2)
    print(json.dumps(output))
    print('digest',manifest_digest(dest/'summary.json'))


if __name__=='__main__':
    main()
