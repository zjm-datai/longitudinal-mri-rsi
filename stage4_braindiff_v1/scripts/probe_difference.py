"""CPU-only train-tuned kernels on signed differences of raw frozen features."""
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
sys.path.insert(0,'/data/workspace/zhujunmiao/longitudinal-mri-rsi/stage4_braindiff_v1/scripts')
from probe_frozen_features import ROOT, PLAN, LABELS, fit_kernel, predict, choose_lambda

import numpy as np
import torch
from braindiff_rsi.metrics import score
from braindiff_rsi.temporal import _bin_ids
from braindiff_rsi.train import _load_feature_pair, manifest_digest

ARMS=('global_delta','global_delta_abs','spatial_delta','spatial_delta_abs')


def descriptor(x,valid,name):
    x=x.float()
    common=valid[0]&valid[1]
    if name.startswith('global'):
        d=(x[1,common].mean(0)-x[0,common].mean(0)).numpy().astype(np.float64)
        return np.concatenate([d,np.abs(d)]) if name.endswith('abs') else d
    idx=common.nonzero().flatten()
    ids=_bin_ids((12,14,12),(4,4,4))[idx]
    result=[]
    for i in range(64):
        inside=ids==i
        if inside.any():
            d=(x[1,idx[inside]].mean(0)-x[0,idx[inside]].mean(0)).numpy()
            result.append(np.concatenate([d,np.abs(d)]) if name.endswith('abs') else d)
        else:
            dim=768*(2 if name.endswith('abs') else 1)
            result.append(np.zeros(dim,dtype=np.float32))
    return np.concatenate(result).astype(np.float64)


def main():
    os.umask(0o077)
    if Path.cwd().resolve()!=ROOT or (ROOT/'.project-lock').exists():
        raise RuntimeError('Wrong root or active experiment')
    torch.set_num_threads(2)
    if manifest_digest(ROOT/'data/training/atlas-plan.json')!=PLAN:
        raise ValueError('Plan drift')
    cases=json.loads((ROOT/'data/training/atlas-plan.json').read_text())['cases']
    train=sorted([r for r in cases if r['partition']=='train'],key=lambda r:r['case_id'])
    val=sorted([r for r in cases if r['partition']=='validation'],key=lambda r:r['case_id'])
    dest=ROOT/'runs/difference_probe_v1'
    dest.mkdir(mode=0o700)
    started=time.monotonic()
    data={a:[] for a in ARMS}
    for row in train+val:
        x,v=_load_feature_pair(ROOT/'cache/3d_neurovfm_v1'/(row['case_id']+'.npz'))
        for arm in ARMS:
            data[arm].append(descriptor(x,v,arm))
    labels=[r['change'] for r in train]
    report=dict(kind='linear_kernel_ridge_using_only_signed_feature_differences',train_n=70,validation_n=15,test_n=0,arms={})
    for arm in ARMS:
        a=np.stack(data[arm]);tr,te=a[:70],a[70:]
        mean,sd=tr.mean(0),tr.std(0);keep=sd>1e-12
        scale=np.sqrt(len(tr[0]))
        tr=((tr[:,keep]-mean[keep])/sd[keep])/scale
        te=((te[:,keep]-mean[keep])/sd[keep])/scale
        lam,loo=choose_lambda(tr,labels)
        dual=fit_kernel(tr,labels,lam)
        pred={}
        for row,raw in zip(val,predict(te,tr,dual)):
            pred[row['case_id']]=LABELS[int(raw.argmax())]
        result=score(val,pred);result.pop('errors');result['correct']=sum(pred[r['case_id']]==r['change'] for r in val)
        report['arms'][arm]=dict(input_dimensions=int(keep.sum()),lambda_selected=lam,
            train_loo={str(k):dict(macro_f1=v[0],balanced_accuracy=v[1],correct=v[2]) for k,v in loo.items()},
            validation=result,predicted_counts=dict(Counter(pred.values())))
        print(arm,lam,'trainLOO',tuple(round(x,3) for x in loo[lam]),'val',result['correct'],round(result['macro_f1'],3),
              round(result['balanced_accuracy'],3),dict(Counter(pred.values())),flush=True)
    report['seconds']=round(time.monotonic()-started,2)
    with (dest/'summary.json').open('x') as f:json.dump(report,f,indent=2)
    print('digest',manifest_digest(dest/'summary.json'))


if __name__=='__main__':
    main()
