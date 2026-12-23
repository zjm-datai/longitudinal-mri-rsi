"""Experiment 3D: deterministic report evidence sentence plus longitudinal MRI."""
import argparse
import collections
import gc
import json
import os
import re
import signal
import sys
import time
from pathlib import Path

from .core import Project, StopExperiment, configure_environment, digest, file_hash, read_json, read_rows, safe_id
from .evaluation import change_metrics, parse_prediction
from .inputs import SYSTEM_PROMPT
from .pilot_controls import ROOT, UUID, VARIANT, require
from .training import _model_runtime, check_gpu_identity_and_inventory, check_versions, load_pilot_rows, protocol_digest, validate_training_config
from .vllm_backend import gpu_check, image_processor_kwargs

SOURCE_RUN = "qwen35_validation_3a_v2"
CORRECTED_RUN = "qwen35_qlora_3a_v2"

LESION_TERMS = (
    "lesion", "infarct", "infarcts", "ischemic", "gliotic", "gliosis", "focus", "foci",
    "plaque", "demyelinating", "mass", "tumor", "tumour", "metastatic", "metastasis",
    "meningioma", "cavernoma", "hemangioma", "angioma", "cyst", "nodule", "abnormality",
    "necrosis", "lacunar", "edema", "oedema", "involvement",
)
LOCATION_TERMS = (
    "frontal", "temporal", "parietal", "occipital", "thalam", "basal ganglia", "caudate",
    "putamen", "centrum semiovale", "corona radiata", "internal capsule", "external capsule",
    "white matter", "subcortical", "periventricular", "juxtacortical", "cerebell", "brainstem",
    "pons", "medulla", "mesencephalon", "midbrain", "corpus callosum", "ventricle", "watershed",
    "hippocamp", "insul", "gyrus", "hemisphere", "parenchyma", "cortical",
)
NEGATIVE_PATTERNS = (
    r"\bno\b", r"\bnot\b", r"without", r"absent", r"normal", r"unremarkable", r"negative",
    r"not detected", r"was not observed", r"were not observed", r"no evidence",
)
COMPARISON_ONLY = re.compile(
    r"\b(compared with|compared to|comparison|interval|previous|prior|new examination|current examination)\b",
    re.IGNORECASE,
)

TASK = (
    "Identify the principal focal lesion and its anatomical location and classify its change from display T0 to display T1. "
    "Use exactly these fields: {\"finding\":\"...\",\"location\":\"...\",\"change\":\"...\"}. "
    "The change must be new, resolved, increased, decreased or stable. "
    "Do not interpret a finding being unmentioned as disappearance. "
    "The following is a report evidence snippet describing baseline anatomy only. "
    "It is a locator, not an interval-change answer. Compare both images yourself; if it conflicts with the images, follow the images."
)


def _sentences(report):
    text = re.sub(r"\s+", " ", str(report)).strip()
    text = re.sub(r"\s*[•▪●]\s*", ". ", text)
    parts = re.split(r"(?<=[.!?])\s+|\s+-\s+|\s*;\s*", text)
    return [re.sub(r"\s+", " ", part).strip(" \t\r\n-•▪●") for part in parts if part.strip()]


def _positive(sentence):
    low = sentence.lower()
    if any(re.search(pattern, low) for pattern in NEGATIVE_PATTERNS):
        return False
    return any(term in low for term in LESION_TERMS) and any(term in low for term in LOCATION_TERMS)


def extract_report_evidence(report, max_sentences=2):
    """Select report sentences by fixed lexical rules; never uses the target label."""
    candidates = []
    for index, sentence in enumerate(_sentences(report)):
        low = sentence.lower()
        lesion_hits = sum(term in low for term in LESION_TERMS)
        location_hits = sum(term in low for term in LOCATION_TERMS)
        if _positive(sentence):
            # Prefer a concrete lesion/location description. Comparative prose is
            # retained when it also names a positive lesion and location.
            score = 4 * lesion_hits + 3 * location_hits - int(bool(COMPARISON_ONLY.search(sentence)))
            candidates.append((score, -index, index, sentence))
    candidates.sort(reverse=True)
    chosen = sorted(candidates[:max_sentences], key=lambda item: item[2])
    return {
        "sentences": [item[3] for item in chosen],
        "candidate_count": len(candidates),
        "candidate_indices": [item[2] for item in chosen],
        "method": "lexical_positive_lesion_location_sentence_v1",
    }


def prompt_for(evidence):
    text = TASK + "\nBaseline report evidence snippet:\n"
    return text + " ".join(evidence["sentences"])


def _encode(project, processor, prompt, row):
    from PIL import Image
    images, image_hashes, labels = [], [], []
    try:
        for timepoint, label in (("t0", "T0"), ("t1", "T1")):
            paths, hashes = row["images_" + timepoint], row["sha256s_" + timepoint]
            require(len(paths) == len(hashes) and paths, "Invalid image manifest.")
            for path, expected in zip(paths, hashes):
                target = project.path(path)
                require(file_hash(target) == expected, "Image checksum changed.")
                with Image.open(target) as source:
                    images.append(source.convert("RGB"))
                image_hashes.append(expected)
                labels.append(label)
        content = []
        for label in labels:
            content.extend([{"type": "text", "text": f"Display {label}:"}, {"type": "image"}])
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]
        rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        encoded = processor(text=[rendered], images=images, return_tensors="pt", **image_processor_kwargs(project))
        require(encoded["input_ids"].shape[-1] + 192 <= 8192, "Context limit exceeded.")
        audit = {"image_hashes": image_hashes, "display_labels": labels, "image_count": len(images), "prompt_chars": len(rendered), "prompt_digest": digest(rendered), "input_ids_digest": digest(encoded["input_ids"].tolist())}
        return encoded, audit
    finally:
        for image in images:
            image.close()


def _generate(model, base_model, processor, data, torch):
    started = time.monotonic()
    input_length = int(data["input_ids"].shape[-1])
    inputs = {name: value.to("cuda:0") for name, value in data.items() if hasattr(value, "to")}
    base_model.model.rope_deltas = None
    eos = processor.tokenizer.eos_token_id
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=192, do_sample=False, use_cache=True, eos_token_id=eos, pad_token_id=processor.tokenizer.pad_token_id or eos)
    tail = output_ids[0, input_length:]
    result = {"raw_output": processor.tokenizer.decode(tail, skip_special_tokens=True).strip(), "output_tokens": int(len(tail)), "elapsed_seconds": time.monotonic() - started}
    del inputs, output_ids, tail
    return result


def run(project, run_id, confirm):
    safe_id(run_id)
    require(confirm, "Explicit GPU authorization is required.")
    require(Path(sys.prefix) == ROOT / ".venv-train", "Use the project training environment.")
    config = read_json(project.path("training.json"))
    profile = validate_training_config(project, config, "pilot")
    versions = check_versions(project, config)
    public_rows, private_rows = load_pilot_rows(project, VARIANT)
    val_public = sorted([row for row in public_rows if row["partition"] == "validation"], key=lambda row: row["case_id"])
    truth = {row["case_id"]: row for row in private_rows if row["partition"] == "validation"}
    case_ids = sorted(truth)
    require(len(val_public) == len(truth) == 15, "Expected 15 validation patients.")
    corrected_run = read_json(project.path(f"results/{CORRECTED_RUN}/run.json"))
    require(corrected_run["status"] == "trained_pending_evaluation", "Corrected adapter is not ready.")
    require(corrected_run["protocol_digest"] == protocol_digest(project, config, "pilot", public_rows, private_rows, versions), "Training protocol differs.")
    existing = read_rows(project.path(f"results/{SOURCE_RUN}/predictions.jsonl"))
    lookup = {(row["arm"], row["case_id"], row["condition"]): row for row in existing}
    image_only = {case_id: (parse_prediction(lookup["corrected_lora", case_id, "image_only"]["raw_output"]) or {}).get("change") for case_id in case_ids}
    require(all(value in {"new", "resolved", "increased", "decreased", "stable"} for value in image_only.values()), "Invalid image-only baseline.")
    adapter_path = project.path(corrected_run["adapter"]["path"])
    snapshot = gpu_check(project, 0, expected_uuid=UUID)
    check_gpu_identity_and_inventory(snapshot, config)
    require(not snapshot["pids"] and snapshot["utilization_gpu"] <= 5, "GPU 0 is occupied.")
    output = f"results/{run_id}"
    if project.path(output).exists():
        raise StopExperiment("Run ID already exists.")
    project.guard(20_000_000)
    project.path(output).mkdir(parents=True, exist_ok=False)
    record = {"run_id": run_id, "status": "starting", "scope": "deterministic_report_evidence_sentence_plus_image_pair", "source_run": SOURCE_RUN, "adapter_sha256": file_hash(adapter_path / "adapter_model.safetensors"), "gpu": snapshot, "versions": versions, "pid": os.getpid(), "started_epoch": time.time(), "claim_limit": "same 15 validation patients; diagnostic interface comparison"}
    project.write_json(f"{output}/run.json", record)
    try:
        import torch
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        from safetensors.torch import load_file
        from transformers import AutoProcessor
        from transformers.utils import logging
        logging.disable_progress_bar(); torch.set_num_threads(2)
        require(torch.cuda.device_count() == 1, "Expected one visible GPU.")
        require(str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-") == UUID.removeprefix("GPU-"), "CUDA UUID mismatch.")
        cfg = dict(config); cfg["resources"] = dict(config["resources"]); cfg["resources"]["process_memory_fraction"] = 13 * 2**30 / torch.cuda.get_device_properties(0).total_memory
        processor = AutoProcessor.from_pretrained(config["model_path"], local_files_only=True)
        runtime = _model_runtime(project, cfg, profile, output, total_optimizer_steps=75)
        model = runtime["model"]; base_model = model.get_base_model(); model.gradient_checkpointing_disable(); model.requires_grad_(False); model.eval()
        weights = load_file(str(adapter_path / "adapter_model.safetensors"), device="cpu"); set_peft_model_state_dict(model, weights)
        loaded = get_peft_model_state_dict(model); require(set(loaded) == set(weights) and all(torch.equal(loaded[key].detach().cpu(), weights[key].detach().cpu()) for key in weights), "Adapter reload mismatch.")
        del weights, loaded
        record["status"] = "running"; project.write_json(f"{output}/run.json", record)
        predictions = []
        evidence_rows = []
        for row in val_public:
            evidence = extract_report_evidence(row["prior_report"])
            evidence_rows.append({"case_id": row["case_id"], "report_sha256": digest(row["prior_report"]), "evidence": evidence})
            prompt = prompt_for(evidence)
            encoded, audit = _encode(project, processor, prompt, row)
            generated = _generate(model, base_model, processor, encoded, torch)
            parsed = parse_prediction(generated["raw_output"])
            prediction = {"case_id": row["case_id"], "condition": "deterministic_evidence", "audit": audit, "evidence": evidence, "raw_output": generated["raw_output"], "parsed": parsed, "output_tokens": generated["output_tokens"], "elapsed_seconds": generated["elapsed_seconds"], "error": None}
            project.append(f"{output}/predictions.jsonl", prediction); predictions.append(prediction)
            del encoded
            gpu_row, temperature = check_gpu_identity_and_inventory(snapshot, config, os.getpid())
            used = gpu_row["total_mib"] - gpu_row["free_mib"]
            record["max_device_used_mib"] = max(record.get("max_device_used_mib", 0), used); record["max_temperature_c"] = max(record.get("max_temperature_c", 0), temperature); record["peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated(0))
            require(used < 16384 and gpu_row["free_mib"] >= 8192 and temperature < 85, "Resource guard.")
            if len(predictions) % 5 == 0 or len(predictions) == 1:
                record["completed"] = len(predictions); project.write_json(f"{output}/run.json", record); print(f"EVIDENCE {len(predictions)}/15 json={parsed is not None} gpu={used}MiB", flush=True)
        project.write_json(f"{output}/evidence.json", {"method": "deterministic lexical sentence selection", "cases": evidence_rows})
        expected = [truth[case_id]["change"] for case_id in case_ids]
        pred_by_id = {row["case_id"]: (row["parsed"] or {}).get("change") for row in predictions}
        metrics = {"image_only": change_metrics(expected, [image_only[case_id] for case_id in case_ids]), "deterministic_evidence": change_metrics(expected, [pred_by_id[case_id] for case_id in case_ids]), "valid_json": sum(row["parsed"] is not None for row in predictions), "prediction_count": len(predictions), "claim_limit": record["claim_limit"], "evidence_sentence_counts": collections.Counter(len(item["evidence"]["sentences"]) for item in evidence_rows)}
        project.write_json(f"{output}/metrics.json", metrics)
        record.update(status="completed", completed=15, seconds=time.time() - record["started_epoch"], completed_epoch=time.time()); project.write_json(f"{output}/run.json", record)
        print(json.dumps(metrics, ensure_ascii=False, indent=2)); return metrics
    except BaseException as exc:
        record.update(status="failed", error_type=type(exc).__name__, error=str(exc)[:1200]); project.write_json(f"{output}/run.json", record); raise
    finally:
        try:
            import torch
            if torch.cuda.is_initialized(): torch.cuda.synchronize(0); torch.cuda.empty_cache()
        except Exception: pass
        gc.collect()


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--run-id", required=True); parser.add_argument("--confirm-gpu-use", action="store_true"); args = parser.parse_args()
    require(Path.cwd() == ROOT and ROOT.resolve() == ROOT, "Run from project root.")
    os.environ.update({"CUDA_VISIBLE_DEVICES": UUID, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "NUMEXPR_NUM_THREADS": "2"})
    project = Project(ROOT); configure_environment(project)
    def stop(*_args): raise StopExperiment("Interrupted or timed out")
    for sig in (signal.SIGALRM, signal.SIGTERM, signal.SIGHUP): signal.signal(sig, stop)
    signal.alarm(2400)
    with project.lock(): run(project, args.run_id, args.confirm_gpu_use)


if __name__ == "__main__": main()
