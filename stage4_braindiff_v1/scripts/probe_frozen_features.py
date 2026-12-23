"""Train-only hyperparameter selection for a simple linear-kernel probe.

This tests accessibility of frozen feature information, not a new model result.
No GPU, no fitting of NeuroVFM or any task network. Only train and validation
features are read; the held-out test partition remains untouched.
"""
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
ROOT = Path('/data/workspace/zhujunmiao/longitudinal-mri-rsi')
sys.path.insert(0, str(ROOT/'stage4_braindiff_v1'))

import numpy as np
import torch
from braindiff_rsi.metrics import score
from braindiff_rsi.temporal import _bin_ids
from braindiff_rsi.train import LABELS, _load_feature_pair, manifest_digest

PLAN = '1bbd7f801adaa5a64eef28260f0809c1237cde7e403b96e3be4a1c6f502e70e7'
ARMS = ('t1_only','t0_only','global_pair','spatial_pair','spatial_diff_abs')
GRID = (1e-6,1e-5,1e-4,1e-3,1e-2,0.1,1.,10.)


def descriptor(x, valid, name):
    x = x.float()
    common = valid[0]&valid[1]
    def glob(t):
        mask = common if name in ('global_pair','spatial_pair','spatial_diff_abs') else valid[t]
        return x[t,mask].mean(0).numpy().astype(np.float64)
    if name in ('t1_only','t0_only','global_pair'):
        return glob(1) if name=='t1_only' else glob(0) if name=='t0_only' else np.concatenate([glob(0),glob(1)])
    idx = common.nonzero().flatten()
    ids = _bin_ids((12,14,12),(4,4,4))[idx]
    a,b = [], []
    present = [[],[]]
    for t,reply in [(0,a),(1,b)]:
        for i in range(64):
            inside = ids==i
            if not inside.any():
                reply.append(np.zeros(x.shape[-1],dtype=np.float32))
                present[t].append(0.)
            else:
                reply.append(x[t,idx[inside]].mean(0).numpy())
                present[t].append(1.)
    a,b = np.concatenate(a).astype(np.float64),np.concatenate(b).astype(np.float64)
    occupancy = np.array(present[0]+present[1],dtype=np.float64)
    return np.concatenate([a,b,np.abs(b-a)]) if name=='spatial_diff_abs' else np.concatenate([a,b,occupancy])


def fit_kernel(train,labels,lam):
    counts = Counter(labels)
    w = np.array([len(labels)/(len(LABELS)*counts[y]) for y in labels],dtype=np.float64)
    gram = train@train.T
    dual = np.linalg.solve(gram + lam*np.diag(1/w), np.eye(len(LABELS))[[LABELS.index(y) for y in labels]])
    return dual


def predict(test,train,dual):
    return (test@train.T)@dual


def choose_lambda(train,labels):
    # Explicit leave-one-out on training only. Standardization was unsupervised
    # and estimated on the same fixed training set; reported validation is untouched.
    labels = np.asarray(labels)
    scores = {}
    for lam in GRID:
        loo = []
        for i in range(len(labels)):
            keep = np.arange(len(labels))!=i
            dual = fit_kernel(train[keep],labels[keep],lam)
            raw = predict(train[i:i+1],train[keep],dual)
            loo.append(LABELS[int(raw.argmax())])
        metrics = score([dict(case_id=str(i),patient_uid=str(i),partition='train',change=y) for i,y in enumerate(labels)],
                        {str(i):value for i,value in enumerate(loo)})
        scores[lam] = (metrics['macro_f1'],metrics['balanced_accuracy'] if metrics['balanced_accuracy'] is not None else 0.,
                       sum(a==b for a,b in zip(loo,labels)))
    best = max(GRID,key=lambda l:(scores[l][0],scores[l][1],-l))
    return best,scores


def main():
    os.umask(0o077)
    if Path.cwd().resolve()!=ROOT or (ROOT/'.project-lock').exists():
        raise RuntimeError('Unexpected root or active experiment')
    torch.set_num_threads(2)
    raw = (ROOT/'data/training/atlas-plan.json').read_bytes()
    if manifest_digest(ROOT/'data/training/atlas-plan.json')!=PLAN:
        raise ValueError('Plan mismatch')
    cases = json.loads(raw)['cases']
    train = sorted([r for r in cases if r['partition']=='train'],key=lambda r:r['case_id'])
    val = sorted([r for r in cases if r['partition']=='validation'],key=lambda r:r['case_id'])
    assert len(train)==70 and len(val)==15
    dest = ROOT/'runs/feature_probe_v1'
    dest.mkdir(mode=0o700)
    started = time.monotonic()
    data = {a:[] for a in ARMS}
    for row in train+val:
        x,v = _load_feature_pair(ROOT/'cache/3d_neurovfm_v1'/(row['case_id']+'.npz'))
        for arm in ARMS:
            data[arm].append(descriptor(x,v,arm))
    tlabels = [r['change'] for r in train]
    report = dict(kind='simple_linear_kernel_ridge_diagnostic_not_neural_model',train_n=70,validation_n=15,
                  test_n=0,labels=LABELS,grid=GRID,arms={},seconds=None)
    for arm in ARMS:
        a = np.stack(data[arm]); tr,te = a[:70],a[70:]
        mean,sd = tr.mean(0),tr.std(0)
        keep = sd>1e-10
        if not keep.all(): print('constant dimensions',arm,int((~keep).sum()),flush=True)
        scale = np.sqrt(len(tr[0])) # divide features by sqrt(width), kernel diagonal about unit
        tr = ((tr[:,keep]-mean[keep])/sd[keep])/scale
        te = ((te[:,keep]-mean[keep])/sd[keep])/scale
        lam,loo = choose_lambda(tr,tlabels)
        dual = fit_kernel(tr,tlabels,lam)
        pred = {}
        for row,raws in zip(val,predict(te,tr,dual)):
            pred[row['case_id']] = LABELS[int(raws.argmax())]
        result = score(val,pred)
        result.pop('errors')
        result['correct'] = sum(pred[r['case_id']]==r['change'] for r in val)
        report['arms'][arm] = dict(input_dimensions=int(keep.sum()),lambda_selected=lam,
            train_loo={str(k):dict(macro_f1=v[0],balanced_accuracy=v[1],correct=v[2]) for k,v in loo.items()},
            validation=result,predicted_counts=dict(Counter(pred.values())))
        print(arm,'LOO',round(loo[lam][0],3),'val',round(result['macro_f1'],3),result['correct'],dict(Counter(pred.values())),flush=True)
    report['seconds'] = round(time.monotonic()-started,2)
    with (dest/'summary.json').open('x') as f: json.dump(report,f,indent=2)
    print('digest',manifest_digest(dest/'summary.json'))


if __name__=='__main__':
    main()
