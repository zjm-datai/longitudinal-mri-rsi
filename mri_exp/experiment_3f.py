"""Experiment 3F: representation study on the frozen 12-case development cohort."""
import argparse
import gc
import json
import os
import signal
import sys
import time
from pathlib import Path

from .core import Project, StopExperiment, configure_environment, digest, file_hash, read_json, read_rows, safe_id
from .evaluation import change_metrics, parse_prediction
from .experiment_3d import _encode, _generate
from .experiment_3e import oracle_prompt
from .inputs import SYSTEM_PROMPT
from .pilot_controls import ROOT, UUID, require
from .training import _model_runtime, check_gpu_identity_and_inventory, check_versions
from .vllm_backend import gpu_check

VARIANTS = ("axial8_mosaic", "axial16_mosaic", "triplane16_mosaic")
CORRECTED_RUN = "qwen35_qlora_3a_v2"


def _load_variant(project, variant, private_by_id):
    path = project.path(f"data/manifests/public_cases_{variant}.jsonl")
    rows = [row for row in read_rows(path) if row["partition"] == "development"]
    by_id = {row["case_id"]: row for row in rows}
    require(set(by_id) == set(private_by_id), f"{variant} cohort differs from development labels.")
    for case_id, row in by_id.items():
        private = private_by_id[case_id]
        require(row["prior_report"] == private["prior_report"], "Report mismatch across manifests.")
        require(row["render_variant"] == variant, "Variant mismatch.")
        require(row["structural_qc_passed"] is True, "Structural QC failed.")
    return by_id


def _prompt(row, locator=None):
    text = (
        "Identify the principal focal lesion and its anatomical location and classify its change from display T0 to display T1. "
        "Use exactly these fields: {\"finding\":\"...\",\"location\":\"...\",\"change\":\"...\"}. "
        "The change must be new, resolved, increased, decreased or stable. "
        "Do not interpret a finding being unmentioned as disappearance. "
        "Compare both images yourself."
    )
    if locator is not None:
        text += (
            " The following is a baseline locator only; it does not give the interval change. "
            "If it conflicts with the images, follow the images.\nOracle baseline locator:\n"
            + json.dumps(locator, ensure_ascii=False, separators=(",", ":"))
        )
    return text


def run(project, run_id, confirm):
    safe_id(run_id); require(confirm, "Explicit GPU authorization is required."); require(Path(sys.prefix) == ROOT / ".venv-train", "Use the project training environment.")
    config = read_json(project.path("training.json")); versions = check_versions(project, config)
    private = {row["case_id"]: row for row in read_rows(project.path("data/private/selected_cases.jsonl")) if row["partition"] == "development"}
    require(len(private) == 12, "Expected 12 development cases.")
    manifests = {variant: _load_variant(project, variant, private) for variant in VARIANTS}
    corrected = read_json(project.path(f"results/{CORRECTED_RUN}/run.json")); require(corrected["status"] == "trained_pending_evaluation", "Corrected adapter not ready.")
    adapter_path = project.path(corrected["adapter"]["path"]); snapshot = gpu_check(project, 0, expected_uuid=UUID); check_gpu_identity_and_inventory(snapshot, config); require(not snapshot["pids"] and snapshot["utilization_gpu"] <= 5, "GPU 0 is occupied.")
    output = f"results/{run_id}"; require(not project.path(output).exists(), "Run ID already exists."); project.guard(20_000_000); project.path(output).mkdir(parents=True, exist_ok=False)
    record = {"run_id":run_id,"status":"starting","scope":"three_representation_image_vs_oracle_locator_development","variants":VARIANTS,"cohort_size":12,"adapter_sha256":file_hash(adapter_path/'adapter_model.safetensors'),"gpu":snapshot,"versions":versions,"pid":os.getpid(),"started_epoch":time.time(),"claim_limit":"12-case development representation diagnostic; not validation or generalization"}; project.write_json(f"{output}/run.json",record)
    try:
        import torch
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        from safetensors.torch import load_file
        from transformers import AutoProcessor
        from transformers.utils import logging
        logging.disable_progress_bar(); torch.set_num_threads(2); require(torch.cuda.device_count()==1,"Expected one visible GPU."); require(str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")==UUID.removeprefix("GPU-"),"CUDA UUID mismatch.")
        cfg=dict(config); cfg["resources"]=dict(config["resources"]); cfg["resources"]["process_memory_fraction"]=13*2**30/torch.cuda.get_device_properties(0).total_memory
        processor=AutoProcessor.from_pretrained(config["model_path"],local_files_only=True); runtime=_model_runtime(project,cfg,{"seed":20261219,"learning_rate":1e-4,"weight_decay":0,"warmup_fraction":0.1,"max_optimizer_steps":75,"max_length":4096},output,total_optimizer_steps=75); model=runtime["model"]; base_model=model.get_base_model(); model.gradient_checkpointing_disable(); model.requires_grad_(False); model.eval()
        weights=load_file(str(adapter_path/'adapter_model.safetensors'),device='cpu'); set_peft_model_state_dict(model,weights); loaded=get_peft_model_state_dict(model); require(set(loaded)==set(weights) and all(torch.equal(loaded[k].detach().cpu(),weights[k].detach().cpu()) for k in weights),"Adapter reload mismatch."); del weights,loaded
        predictions=[]; record["status"]="running"; project.write_json(f"{output}/run.json",record)
        case_ids=sorted(private)
        for variant in VARIANTS:
            for condition in ("image_only","oracle_locator"):
                for case_id in case_ids:
                    row=manifests[variant][case_id]; label=private[case_id]; locator=None if condition=="image_only" else {"finding":str(label["finding"]).strip(),"location":str(label["location"]).strip()}; prompt=_prompt(row,locator); locator_tail=prompt.split("Oracle baseline locator:",1)[1] if locator else ""; require(label["change"] not in locator_tail,"Change leaked into locator.")
                    encoded,audit=_encode(project,processor,prompt,row); generated=_generate(model,base_model,processor,encoded,torch); parsed=parse_prediction(generated["raw_output"]); prediction={"variant":variant,"condition":condition,"case_id":case_id,"audit":audit,"locator":locator,"raw_output":generated["raw_output"],"parsed":parsed,"output_tokens":generated["output_tokens"],"elapsed_seconds":generated["elapsed_seconds"],"error":None}; project.append(f"{output}/predictions.jsonl",prediction); predictions.append(prediction); del encoded
                    gpu_row,temp=check_gpu_identity_and_inventory(snapshot,config,os.getpid()); used=gpu_row["total_mib"]-gpu_row["free_mib"]; record["max_device_used_mib"]=max(record.get("max_device_used_mib",0),used); record["max_temperature_c"]=max(record.get("max_temperature_c",0),temp); record["peak_allocated_bytes"]=int(torch.cuda.max_memory_allocated(0)); require(used<16384 and gpu_row["free_mib"]>=8192 and temp<85,"Resource guard.")
                    if len(predictions)%15==0 or len(predictions)==1: record["completed"]=len(predictions); project.write_json(f"{output}/run.json",record); print(f"REP {len(predictions)}/72 {variant} {condition} json={parsed is not None} gpu={used}MiB",flush=True)
        truth={case_id:private[case_id]["change"] for case_id in case_ids}; metrics={"cohort_size":12,"variants":{},"valid_json":sum(r["parsed"] is not None for r in predictions),"prediction_count":len(predictions),"claim_limit":record["claim_limit"]}
        for variant in VARIANTS:
            metrics["variants"][variant]={}
            for condition in ("image_only","oracle_locator"):
                rows={r["case_id"]:r for r in predictions if r["variant"]==variant and r["condition"]==condition}; metrics["variants"][variant][condition]=change_metrics([truth[c] for c in case_ids],[(rows[c]["parsed"] or {}).get("change") for c in case_ids])
        project.write_json(f"{output}/metrics.json",metrics); record.update(status="completed",completed=len(predictions),seconds=time.time()-record["started_epoch"],completed_epoch=time.time()); project.write_json(f"{output}/run.json",record); print(json.dumps(metrics,ensure_ascii=False,indent=2)); return metrics
    except BaseException as exc:
        record.update(status="failed",error_type=type(exc).__name__,error=str(exc)[:1200]); project.write_json(f"{output}/run.json",record); raise
    finally:
        try:
            import torch
            if torch.cuda.is_initialized(): torch.cuda.synchronize(0); torch.cuda.empty_cache()
        except Exception: pass
        gc.collect()


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--run-id",required=True); parser.add_argument("--confirm-gpu-use",action="store_true"); args=parser.parse_args(); require(Path.cwd()==ROOT and ROOT.resolve()==ROOT,"Run from project root."); os.environ.update({"CUDA_VISIBLE_DEVICES":UUID,"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","PYTORCH_CUDA_ALLOC_CONF":"expandable_segments:True","OMP_NUM_THREADS":"2","MKL_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"2","NUMEXPR_NUM_THREADS":"2"}); project=Project(ROOT); configure_environment(project)
    def stop(*_args): raise StopExperiment("Interrupted or timed out")
    for sig in (signal.SIGALRM,signal.SIGTERM,signal.SIGHUP): signal.signal(sig,stop)
    signal.alarm(2400)
    with project.lock(): run(project,args.run_id,args.confirm_gpu_use)


if __name__=="__main__": main()
