"""Read back experiment outputs; publish only aggregate information."""
from collections import Counter
from math import isfinite
from pathlib import Path
from mri_exp.experiment_3a import ROOT, OLD_PILOT, CORRECTED_PILOT, UUID, VARIANT, _arm_summary, _incremental
from mri_exp import CONDITIONS, INVERSE
from mri_exp.core import Project, file_hash, read_json, read_rows, configure_environment
from mri_exp.evaluation import parse_prediction
from mri_exp.training import load_pilot_rows
from mri_exp.vllm_backend import _gpu_inventory

p=Project(ROOT)
configure_environment(p)
frozen=read_json(p.path('stage3a_v1/freeze.json'))
for path,h in frozen['digests'].items():
    assert file_hash(p.path(path))==h
public,private=load_pilot_rows(p,VARIANT)
truth=[r for r in private if r['partition']=='validation']
train={r['case_id'] for r in private if r['partition']=='train'}
assert not set(frozen['test_ids']).intersection(train|{r['case_id'] for r in truth})
ev='qwen35_validation_3a_v2'
directory='results/'+ev
stats={}
for name in ('qwen35_parity_3a_v2',CORRECTED_PILOT,ev):
    run=read_json(p.path('results/'+name+'/run.json'))
    assert not Path('/proc',str(run['pid'])).exists()
    assert run['gpu']['uuid']==UUID
    assert run['status']==('trained_pending_evaluation' if name==CORRECTED_PILOT else 'completed')
    stats[name]={k:v for k,v in run.items() if k in ('status','completed','seconds','max_temperature_c','max_device_used_mib','max_peak_allocated_bytes','completed_epochs','completed_optimizer_steps','elapsed_seconds','maximum_temperature_c','minimum_device_free_mib','old_adapter_tensor_count','corrected_adapter_tensor_count')}
    if name==CORRECTED_PILOT:
        stats['weights_sha256']=file_hash(p.path(run['adapter']['path']+'/adapter_model.safetensors'))
    if 'states' in run:
        for arm,s in run['states'].items():
            print('parity',arm,s['hidden']['corrected_vs_standard']['max_abs'],s['target_logits']['corrected_vs_standard']['max_abs'],s['target_logits']['legacy_vs_standard']['max_abs'],s['loss'])
            assert s['parity_passed']
    print(name,stats[name])
steps=read_rows(p.path('results/'+CORRECTED_PILOT+'/steps.jsonl'))
oldsteps=read_rows(p.path('results/'+OLD_PILOT+'/steps.jsonl'))
assert len(steps)==75 and [s['case_ids'] for s in steps]==[s['case_ids'] for s in oldsteps] and all(isfinite(s['gradient_norm_before_clip']) and isfinite(s['loss']) for s in steps)
used=set(k for s in steps for k in s['case_ids'])
assert used<=train
stats['unique_train']=len(used)
print('training_unique',len(used),'seconds',sum(s['elapsed_seconds'] for s in steps))
epochs=read_rows(p.path('results/'+CORRECTED_PILOT+'/epochs.jsonl'))
assert len(epochs)==5 and all(isfinite(r['validation_loss']) for r in epochs)
print('epochs',epochs)
pr=read_rows(p.path(directory+'/predictions.jsonl'))
m=read_json(p.path(directory+'/metrics.json'))
assert len(pr)==270 and {(r['arm'],r['condition'],r['case_id']) for r in pr}=={(a,c,t['case_id']) for a in ('base','old_lora','corrected_lora') for c in CONDITIONS for t in truth}
audits={}
for r in pr:
    assert audits.setdefault((r['case_id'],r['condition']),r['audit'])==r['audit']
    assert r['parsed']==parse_prediction(r['raw_output'])
print('support',m['support'])
for a,v in m['arms'].items():
    assert _arm_summary(pr,truth,a)['metrics']==v['metrics']
    print(a,'valid',v['valid_json'],'swap',v['metrics']['time_swap']['inverse_consistency_all_cases'],v['metrics']['time_swap']['both_directions_correct'],v['swap'],'gain',v['metrics']['no_image']['complete_minus_condition_macro_f1'])
    print('recalls',v['metrics']['complete']['per_class_recall'],'no_image',v['predictions_per_condition']['no_image'],'wrong_patient',v['paired']['wrong_patient'])
    for c,val in v['metrics'].items():
        print(c,val['correct'],round(val['macro_f1'],5),round(val['balanced_accuracy'],5))
for a,b in [('base','old_lora'),('base','corrected_lora'),('old_lora','corrected_lora')]:
    diff=_incremental(pr,truth,a,b)
    assert diff==m['incremental_case_details'][a+'_'+b]
    print(a,b,'gains/losses',diff['complete_gains_n'],len(diff['complete']['lost_case_ids']),diff['complete_gains_retained_as_correct'])
stats['after']=_gpu_inventory()
assert not next(r for r in stats['after'] if r['uuid']==UUID)['pids']
stats.update(old_files_unchanged=True,validated_predictions=len(pr),validated_paired_inputs=len(audits),training_order_matched=True)
p.write_json(directory+'/verification.json',stats)
print('AUDIT_OK',p.guard())
