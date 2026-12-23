"""CPU-only locked-test check of the validation-selected two-image ridge model.

Primary candidate was fixed from the earlier probe: raw global T0/T1 means,
linear kernel ridge, lambda=1 selected on training LOO. No test tuning.
"""
import json
import os
import sys
from collections import Counter
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
sys.path.insert(0,'/data/workspace/zhujunmiao/longitudinal-mri-rsi/stage4_braindiff_v1/scripts')
from probe_frozen_features import ROOT,PLAN,LABELS,descriptor,fit_kernel,predict

import numpy as np
import torch
from braindiff_rsi.metrics import score
from braindiff_rsi.train import _load_feature_pair,manifest_digest


def main():
    os.umask(0o077)
    if Path.cwd().resolve()!=ROOT or (ROOT/'.project-lock').exists():
        raise RuntimeError('Wrong root or active experiment')
    torch.set_num_threads(2)
    if manifest_digest(ROOT/'data/training/atlas-plan.json')!=PLAN:
        raise ValueError('Plan drift')
    cases=json.loads((ROOT/'data/training/atlas-plan.json').read_text())['cases']
    parts={k:sorted([r for r in cases if r['partition']==k],key=lambda r:r['case_id'])
           for k in ('train','validation','test')}
    assert tuple(len(parts[k]) for k in ('train','validation','test'))==(70,15,15)
    dest=ROOT/'runs/kernel_pair_test_v1'
    dest.mkdir(mode=0o700)
    output=dict(candidate='global_pair_linear_kernel_ridge',lambda_fixed=1.0,
                selection='validation and training-only LOO fixed candidate; single locked test pass',
                limitation='weak report labels; test cohort historically seen by other experiments',
                arms={})
    for arm in ('t1_only','t0_only','global_pair'):
        arrays={}
        for part,rows in parts.items():
            vals=[]
            for row in rows:
                x,v=_load_feature_pair(ROOT/'cache/3d_neurovfm_v1'/(row['case_id']+'.npz'))
                vals.append(descriptor(x,v,arm))
            arrays[part]=np.stack(vals)
        tr=arrays['train'];mean,sd=tr.mean(0),tr.std(0);keep=sd>1e-10
        scale=np.sqrt(len(tr[0]))
        def transform(a):return ((a[:,keep]-mean[keep])/sd[keep])/scale
        tr=transform(tr);labels=[r['change'] for r in parts['train']]
        dual=fit_kernel(tr,labels,1.0)
        arm_result={}
        for part in ('validation','test'):
            raw=predict(transform(arrays[part]),tr,dual)
            pred={r['case_id']:LABELS[int(z.argmax())] for r,z in zip(parts[part],raw)}
            metrics=score(parts[part],pred)
            metrics.pop('errors')
            metrics['correct']=sum(pred[r['case_id']]==r['change'] for r in parts[part])
            metrics['predictions']=dict(Counter(pred.values()))
            arm_result[part]=metrics
            if part=='test':
                with (dest/f'{arm}_test_predictions.json').open('x') as f:json.dump(pred,f,indent=2)
        output['arms'][arm]=arm_result
        print(arm,'val',arm_result['validation']['correct'],round(arm_result['validation']['macro_f1'],3),
              round(arm_result['validation']['balanced_accuracy'],3),'test',arm_result['test']['correct'],
              round(arm_result['test']['macro_f1'],3),round(arm_result['test']['balanced_accuracy'],3),
              arm_result['test']['predictions'],flush=True)
    with (dest/'summary.json').open('x') as f:json.dump(output,f,indent=2)
    print('digest',manifest_digest(dest/'summary.json'))


if __name__=='__main__':
    main()
