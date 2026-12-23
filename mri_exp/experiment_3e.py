"""Experiment 3E: oracle lesion/location locator plus longitudinal MRI.

This is an upper-bound diagnostic: finding and location come from the frozen
report-supported label record, while the change label and current report never
enter the model prompt.
"""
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
from .experiment_3d import _encode, _generate, SOURCE_RUN, CORRECTED_RUN, TASK
from .inputs import SYSTEM_PROMPT
from .pilot_controls import ROOT, UUID, VARIANT, require
from .training import _model_runtime, check_gpu_identity_and_inventory, check_versions, load_pilot_rows, protocol_digest, validate_training_config
from .vllm_backend import gpu_check

ORACLE_TASK = (
    TASK + "\n"
    "The following locator is an oracle baseline description extracted from the "
    "report-supported record. It gives only the lesion type and T0 anatomical "
    "location; it does not give the interval change. Use it as a location cue "
    "and verify the change from both images."
)


def oracle_prompt(finding, location, interval_days):
    locator = json.dumps({"finding": finding, "location": location}, ensure_ascii=False, separators=(",", ":"))
    return ORACLE_TASK + f"\nObserved interval: {interval_days} days.\nOracle baseline locator:\n{locator}"


def run(project, run_id, confirm):
    safe_id(run_id)
    require(confirm, "Explicit GPU authorization is required.")
    require(Path(sys.prefix) == ROOT / ".venv-train", "Use the project training environment.")
    config = read_json(project.path("training.json")); profile = validate_training_config(project, config, "pilot"); versions = check_versions(project, config)
    public_rows, private_rows = load_pilot_rows(project, VARIANT)
    public = {row["case_id"]: row for row in public_rows if row["partition"] == "validation"}
    private = {row["case_id"]: row for row in private_rows if row["partition"] == "validation"}
    case_ids = sorted(private)
    require(len(public) == len(private) == 15, "Expected 15 validation patients.")
    corrected = read_json(project.path(f"results/{CORRECTED_RUN}/run.json"))
    require(corrected["status"] == "trained_pending_evaluation", "Corrected adapter not ready.")
    require(corrected["protocol_digest"] == protocol_digest(project, config, "pilot", public_rows, private_rows, versions), "Training protocol differs.")
    source = {(row["arm"], row["case_id"], row["condition"]): row for row in read_rows(project.path(f"results/{SOURCE_RUN}/predictions.jsonl"))}
    image_only = {case_id: (parse_prediction(source["corrected_lora", case_id, "image_only"]["raw_output"]) or {}).get("change") for case_id in case_ids}
    require(all(image_only.values()), "Invalid image-only baseline.")
    adapter_path = project.path(corrected["adapter"]["path"]); snapshot = gpu_check(project, 0, expected_uuid=UUID); check_gpu_identity_and_inventory(snapshot, config); require(not snapshot["pids"] and snapshot["utilization_gpu"] <= 5, "GPU 0 is occupied.")
    output = f"results/{run_id}"; require(not project.path(output).exists(), "Run ID already exists."); project.guard(20_000_000); project.path(output).mkdir(parents=True, exist_ok=False)
    record = {"run_id": run_id, "status": "starting", "scope": "oracle_finding_location_plus_image_pair", "source_run": SOURCE_RUN, "adapter_sha256": file_hash(adapter_path / "adapter_model.safetensors"), "gpu": snapshot, "versions": versions, "pid": os.getpid(), "started_epoch": time.time(), "claim_limit": "oracle extraction upper bound on same 15 validation patients; not deployable evaluation"}; project.write_json(f"{output}/run.json", record)
    try:
        import torch
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        from safetensors.torch import load_file
        from transformers import AutoProcessor
        from transformers.utils import logging
        logging.disable_progress_bar(); torch.set_num_threads(2); require(torch.cuda.device_count() == 1, "Expected one visible GPU."); require(str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-") == UUID.removeprefix("GPU-"), "CUDA UUID mismatch.")
        cfg = dict(config); cfg["resources"] = dict(config["resources"]); cfg["resources"]["process_memory_fraction"] = 13 * 2**30 / torch.cuda.get_device_properties(0).total_memory
        processor = AutoProcessor.from_pretrained(config["model_path"], local_files_only=True); runtime = _model_runtime(project, cfg, profile, output, total_optimizer_steps=75); model = runtime["model"]; base_model = model.get_base_model(); model.gradient_checkpointing_disable(); model.requires_grad_(False); model.eval()
        weights = load_file(str(adapter_path / "adapter_model.safetensors"), device="cpu"); set_peft_model_state_dict(model, weights); loaded = get_peft_model_state_dict(model); require(set(loaded) == set(weights) and all(torch.equal(loaded[k].detach().cpu(), weights[k].detach().cpu()) for k in weights), "Adapter reload mismatch."); del weights, loaded
        preds=[]; locators=[]; record["status"]="running"; project.write_json(f"{output}/run.json",record)
        for index, case_id in enumerate(case_ids, 1):
            row, label = public[case_id], private[case_id]
            finding, location = str(label["finding"]).strip(), str(label["location"]).strip()
            require(finding and location, "Oracle locator is empty.")
            prompt = oracle_prompt(finding, location, row["interval_days"])
            locator_text = prompt.split("Oracle baseline locator:", 1)[1]
            require(label["change"] not in locator_text, "Change label leaked into oracle locator.")
            for forbidden in (label.get("current_report", ""), label.get("evidence_quote", "")):
                if forbidden: require(forbidden not in locator_text, "Private report field leaked into locator.")
            encoded, audit = _encode(project, processor, prompt, row); generated = _generate(model, base_model, processor, encoded, torch); parsed = parse_prediction(generated["raw_output"])
            pred={"case_id":case_id,"condition":"oracle_locator","audit":audit,"locator":{"finding":finding,"location":location},"raw_output":generated["raw_output"],"parsed":parsed,"output_tokens":generated["output_tokens"],"elapsed_seconds":generated["elapsed_seconds"],"error":None}; project.append(f"{output}/predictions.jsonl",pred); preds.append(pred); locators.append({"case_id":case_id,"finding":finding,"location":location,"prompt_digest":audit["prompt_digest"]}); del encoded
            gpu_row,temp=check_gpu_identity_and_inventory(snapshot,config,os.getpid()); used=gpu_row["total_mib"]-gpu_row["free_mib"]; record["max_device_used_mib"]=max(record.get("max_device_used_mib",0),used); record["max_temperature_c"]=max(record.get("max_temperature_c",0),temp); record["peak_allocated_bytes"]=int(torch.cuda.max_memory_allocated(0)); require(used<16384 and gpu_row["free_mib"]>=8192 and temp<85,"Resource guard.")
            if index%5==0 or index==1: record["completed"]=index; project.write_json(f"{output}/run.json",record); print(f"ORACLE {index}/15 json={parsed is not None} gpu={used}MiB",flush=True)
        project.write_json(f"{output}/locators.json",{"method":"frozen report-supported finding/location fields; change excluded","cases":locators})
        expected=[private[c]["change"] for c in case_ids]; pred_by={r["case_id"]:(r["parsed"] or {}).get("change") for r in preds}; metrics={"image_only":change_metrics(expected,[image_only[c] for c in case_ids]),"oracle_locator":change_metrics(expected,[pred_by[c] for c in case_ids]),"valid_json":sum(r["parsed"] is not None for r in preds),"prediction_count":len(preds),"claim_limit":record["claim_limit"]}; project.write_json(f"{output}/metrics.json",metrics); record.update(status="completed",completed=15,seconds=time.time()-record["started_epoch"],completed_epoch=time.time()); project.write_json(f"{output}/run.json",record); print(json.dumps(metrics,ensure_ascii=False,indent=2)); return metrics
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
