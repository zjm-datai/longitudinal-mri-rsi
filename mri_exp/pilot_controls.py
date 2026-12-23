"""Offline, paired six-condition evaluation of the frozen QLoRA pilot."""
import argparse
import collections
import contextlib
import os
from pathlib import Path
import signal
import sys
import time

from . import CHANGES, CONDITIONS, INVERSE
from .core import Project, StopExperiment, configure_environment, digest, file_hash, read_json, read_rows, safe_id
from .evaluation import evaluate, parse_prediction
from .inputs import build_items, model_content, SYSTEM_PROMPT
from .training import (load_pilot_rows, check_versions, validate_training_config, protocol_digest,
                       _load_images, check_gpu_identity_and_inventory, _model_runtime)
from .vllm_backend import gpu_check, _gpu_inventory, image_processor_kwargs

ROOT = Path('/data/workspace/zhujunmiao/longitudinal-mri-rsi')
PILOT = 'qwen35_qlora_pilot_v2'
UUID = 'GPU-38254df3-77d1-cc59-a66d-7654ad1ca955'
ARMS = ('base', 'lora')
VARIANT = 'axial8_mosaic'


def require(ok, reason):
    if not ok:
        raise StopExperiment(reason)


def requests(rows, partition='test'):
    by_id = {r['case_id']: r for r in rows}
    require(len(by_id) == len(rows) == len({r['patient_uid'] for r in rows}), 'Duplicate case or patient')
    tasks = []
    for condition in CONDITIONS:
        for item in build_items(rows, condition, VARIANT):
            r = by_id[item['case_id']]
            require(r['partition'] == partition and r['structural_qc_passed'] and not item.get('error'), 'Invalid case partition or missing donor')
            donor = by_id.get(item.get('donor_case_id'))
            if condition == 'wrong_patient':
                require(donor and donor['patient_uid'] != r['patient_uid'] and donor['modality'] == r['modality']
                        and donor['partition'] == partition and donor['layout_digest'] == r['layout_digest']
                        and donor['sha256s_t1'] != r['sha256s_t1'], 'Invalid donor')
            else:
                require(donor is None, 'Unexpected donor')
            expected = {'complete': [(r,'t0'),(r,'t1')], 'image_only': [(r,'t0'),(r,'t1')],
                        'time_swap': [(r,'t1'),(r,'t0')], 'latest_only': [(r,'t1')],
                        'no_image': [], 'wrong_patient': [(r,'t0'),(donor,'t1')]}[condition]
            for key, prefix in [('images','images_'),('image_hashes','sha256s_')]:
                require(item[key] == [src[prefix+phase][0] for src, phase in expected], 'Image identity/order mismatch')
            require(item['display_labels'] == ['T0','T1'][2-len(expected):], 'Incorrect time labels')
            prior = condition not in ('image_only','time_swap')
            require(item['include_prior'] == prior and item.get('prior_report') == (r['prior_report'] if prior else None)
                    and ('interval_days' in item) == prior, 'Unexpected prior information')
            tasks.append(item)
    return tasks


def encode(project, processor, item):
    images = _load_images(project, item)
    try:
        messages = [{'role':'system','content':SYSTEM_PROMPT}, {'role':'user','content':model_content(item)}]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        require(('Prior report (T0):' in prompt) == item['include_prior'], 'Report mismatch')
        if item['include_prior']:
            require(item['prior_report'].strip() in prompt, 'Truncated report')
        kwargs = dict(images=images, **image_processor_kwargs(project)) if images else {}
        data = processor(text=[prompt], return_tensors='pt', **kwargs)
        grid = data.get('image_grid_thw')
        require((len(grid) if grid is not None else 0) == len(images) and ('pixel_values' in data) == bool(images), 'Processor images mismatch')
        length = data['input_ids'].shape[-1]
        require(length + 192 <= 8192, 'Context exceeded')
        audit = {'image_hashes':item['image_hashes'], 'labels':item['display_labels'], 'image_count':len(images),
                 'prior':item['include_prior'], 'donor':item.get('donor_case_id'), 'tokens':length,
                 'ids_digest':digest(data['input_ids'].tolist()), 'grid':grid.tolist() if grid is not None else []}
        return data, audit
    finally:
        for image in images:
            image.close()


def summarize(preds, truth, old):
    report = {}
    baseline = {(r['condition'],r['case_id']): r for r in old}
    for arm in ARMS:
        rows = [r for r in preds if r['arm'] == arm]
        result = evaluate(rows, truth)
        values = result['partitions']['test']
        lookup = {(r['case_id'],r['condition']):parse_prediction(r['raw_output']) for r in rows}
        def change(k, c):
            return (lookup.get((k,c)) or {}).get('change')
        def paired_counts(controls):
            counts = collections.Counter()
            for r in truth:
                key = r['case_id']
                main = change(key,'complete')
                other = change(key,controls)
                counts['same_change'] += int(main is not None and main == other)
                counts['complete_only_correct'] += int(main == r['change'] and other != r['change'])
                counts['control_only_correct'] += int(main != r['change'] and other == r['change'])
            return dict(counts)
        swaps = collections.Counter()
        for r in truth:
            k, ref = r['case_id'], r['change']
            a, b = change(k,'image_only'), change(k,'time_swap')
            swaps['both_stable'] += int(a == b == 'stable')
            swaps['nonstable_n'] += int(ref != 'stable')
            swaps['nonstable_both_correct'] += int(ref != 'stable' and a == ref and b == INVERSE[ref])
            swaps['changed_output'] += int(bool(a and b and a != b))
        previous = {r['case_id']:parse_prediction(baseline[arm+'_4bit_complete',r['case_id']]['raw_output']) for r in truth}
        report[arm] = {'metrics':values, 'paired':{c:paired_counts(c) for c in CONDITIONS if c != 'complete'},
                       'swap':dict(swaps), 'prior_change_reproduced':sum(change(k,'complete') == v['change'] for k,v in previous.items()),
                       'prior_json_reproduced':sum(lookup.get((k,'complete')) == v for k,v in previous.items()),
                       'errors':result['errors']}
    report['delta_f1'] = {c:report['lora']['metrics'][c]['macro_f1'] - report['base']['metrics'][c]['macro_f1'] for c in CONDITIONS}
    return report


def run(p, out):
    cfg = read_json(p.path('training.json'))
    profile = validate_training_config(p,cfg,'pilot')
    versions = check_versions(p,cfg)
    require(Path(sys.prefix) == ROOT/'.venv-train' and cfg['model_path'] == '/data/models/Qwen3.5-4B', 'Wrong runtime')
    public, private = load_pilot_rows(p, VARIANT)
    old = read_json(p.path(f'results/{PILOT}/run.json'))
    protocol = protocol_digest(p,cfg,'pilot',public,private,versions)
    require(old['status'] == 'completed' and old['protocol_digest'] == protocol and old['gpu']['uuid'] == UUID, 'Pilot protocol changed')
    test = [r for r in public if r['partition'] == 'test']
    truth = [r for r in private if r['partition'] == 'test']
    require(set(r['change'] for r in truth) == set(CHANGES), 'Incomplete references')
    tasks = requests(test)
    require(len(tasks) == 90, 'Incorrect task count')
    adapter = p.path(f'checkpoints/{PILOT}/adapter')
    require(adapter == p.path(old['adapter']['path']), 'Adapter path mismatch')
    hashes = {}
    for f in old['adapter']['files']:
        path = p.path(adapter/f['name'])
        require(path.stat().st_size == f['bytes'], 'Adapter size mismatch')
        hashes[f['name']] = file_hash(path)
    earlier = read_rows(p.path(f'results/{PILOT}/evaluation_predictions.jsonl'))
    require(len(earlier) == 30, 'Incomplete original predictions')
    snapshot = gpu_check(p,0,expected_uuid=UUID)
    check_gpu_identity_and_inventory(snapshot,cfg)
    require(not snapshot['pids'] and snapshot['utilization_gpu'] <= 5 and snapshot['index']==0, 'GPU 0 busy')
    p.guard(100_000_000)
    p.path(out).mkdir(mode=0o700,exist_ok=False)
    record = {'pilot':PILOT,'digest':protocol,'adapter_hashes':hashes,'gpu':snapshot,'versions':versions,'pid':os.getpid(),
              'source':file_hash(Path(__file__)), 'status':'starting','start':time.time(),'conditions':CONDITIONS,
              'max_new_tokens':192,'greedy':True,'thinking':False,'batch':1,'limit_mib':16384,'before':_gpu_inventory()}
    p.write_json(out+'/run.json',record)
    try:
        import torch
        from transformers import AutoProcessor
        from transformers.utils import logging
        from peft import set_peft_model_state_dict, get_peft_model_state_dict
        from safetensors.torch import load_file
        logging.disable_progress_bar()
        torch.set_num_threads(2)
        require(torch.cuda.device_count()==1 and str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')==UUID[4:], 'CUDA mismatch')
        cfg['resources']['process_memory_fraction'] = 13*2**30/torch.cuda.get_device_properties(0).total_memory
        processor = AutoProcessor.from_pretrained(cfg['model_path'],local_files_only=True)
        check_gpu_identity_and_inventory(snapshot,cfg,os.getpid())
        model = _model_runtime(p,cfg,profile,out,total_optimizer_steps=75)['model']
        weights = load_file(str(adapter/'adapter_model.safetensors'),device='cpu')
        set_peft_model_state_dict(model,weights)
        loaded = get_peft_model_state_dict(model)
        require(loaded.keys()==weights.keys() and all(torch.equal(t.cpu(),weights[k]) for k,t in loaded.items()), 'Adapter tensors differ')
        record['verified_adapter_tensors'] = len(weights)
        del weights, loaded
        model.gradient_checkpointing_disable()
        model.requires_grad_(False).eval()
        record['status']='running'
        print('Ready:',len(tasks),'requests per arm; adapter tensors verified',flush=True)
        preds, audits = [], {}
        def check():
            row,temp = check_gpu_identity_and_inventory(snapshot,cfg,os.getpid())
            used = row['total_mib']-row['free_mib']
            record['max_device_used_mib'] = max(record.get('max_device_used_mib',0),used)
            record['max_temp_c'] = max(record.get('max_temp_c',0),temp)
            record['peak_torch_mib'] = torch.cuda.max_memory_allocated()/2**20
            require(used < 16384 and row['free_mib']>=8192 and temp<85, 'Resource guard')
        check()
        with torch.no_grad():
            for arm in ARMS:
                with (model.disable_adapter() if arm=='base' else contextlib.nullcontext()):
                    for item in tasks:
                        start = time.monotonic()
                        data,audit = encode(p,processor,item)
                        key = item['case_id'],item['condition']
                        require(audits.setdefault(key,audit)==audit,'Unpaired input')
                        inputs = {k:v.to('cuda:0') for k,v in data.items() if hasattr(v,'to')}
                        eos = processor.tokenizer.eos_token_id
                        output = model.generate(**inputs, max_new_tokens=192, do_sample=False, use_cache=True,
                                                eos_token_id=eos,pad_token_id=processor.tokenizer.pad_token_id or eos)
                        tail=output[0,audit['tokens']:]
                        raw=processor.tokenizer.decode(tail,skip_special_tokens=True).strip()
                        pred={'arm':arm,'case_id':key[0],'condition':key[1],'audit':audit,'raw_output':raw,
                              'parsed':parse_prediction(raw),'output_tokens':len(tail),'elapsed_seconds':time.monotonic()-start}
                        del inputs,output,tail,data
                        check()
                        p.append(out+'/predictions.jsonl',pred)
                        preds.append(pred)
                        if len(preds)%15==0 or len(preds)==1:
                            record['completed']=len(preds)
                            p.write_json(out+'/run.json',record)
                            print('progress',len(preds),arm,key[1],record['max_device_used_mib'],'MiB',flush=True)
        require(len({(r['arm'],r['case_id'],r['condition']) for r in preds})==180,'Incomplete matrix')
        result=summarize(preds,truth,earlier)
        p.write_json(out+'/metrics.json',result)
        record.update(status='completed',valid=sum(r['parsed'] is not None for r in preds))
        for arm in ARMS:
            group = result[arm]
            print(arm, 'prior match',group['prior_change_reproduced'],group['prior_json_reproduced'],group['swap'])
            for c,v in group['metrics'].items():
                print(c,v['correct'],round(v['macro_f1'],5),round(v['balanced_accuracy'],5),v['valid_json_rate'],group['paired'].get(c,''))
                if c=='time_swap':
                    print('inverse, joint',v['inverse_consistency_all_cases'],v['both_directions_correct'])
    except BaseException as exc:
        record.update(status='failed',error_type=type(exc).__name__)
        raise
    finally:
        record['seconds']=time.time()-record['start']
        p.write_json(out+'/run.json',record)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--confirm-gpu-0',action='store_true',required=True)
    args=parser.parse_args()
    require(Path.cwd()==ROOT and ROOT.resolve()==ROOT,'Unexpected working directory')
    os.environ.update(CUDA_VISIBLE_DEVICES=UUID,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    project=Project(ROOT)
    configure_environment(project)
    def interrupt(*_):
        raise StopExperiment('Time limit or interruption')
    for sig in (signal.SIGTERM,signal.SIGALRM,signal.SIGHUP):
        signal.signal(sig,interrupt)
    signal.alarm(1800)
    with project.lock():
        run(project,'results/'+safe_id(args.run_id))
