"""Experiment 3B: test report-constrained interfaces on validation predictions."""
import argparse
import collections
import contextlib
import gc
import json
import os
import random
import re
import signal
import sys
import time
from pathlib import Path

from . import CHANGES, CONDITIONS, INVERSE
from .core import Project, StopExperiment, configure_environment, digest, file_hash, read_json, read_rows, safe_id
from .evaluation import change_metrics, parse_prediction
from .inputs import build_items, SYSTEM_PROMPT
from .pilot_controls import ROOT, UUID, VARIANT, require
from .training import (
    _model_runtime,
    check_gpu_identity_and_inventory,
    check_versions,
    load_pilot_rows,
    protocol_digest,
    validate_training_config,
)
from .vllm_backend import _gpu_inventory, gpu_check, image_processor_kwargs

SOURCE_RUN = "qwen35_validation_3a_v2"
CORRECTED_RUN = "qwen35_qlora_3a_v2"
NEW_CONDITIONS = (
    "guarded_report_complete",
    "structured_hint_complete",
    "structured_hint_wrong_patient",
    "image_first_verification",
)

TASK = (
    "Identify the principal focal lesion and its anatomical location and classify its change from display T0 to display T1. "
    "Use exactly these fields: {\"finding\":\"...\",\"location\":\"...\",\"change\":\"...\"}. "
    "The change must be new, resolved, increased, decreased or stable. "
    "Do not interpret a finding being unmentioned as disappearance."
)
GUARD = (
    "The prior report below describes T0 only. It is baseline context and cannot establish the interval change. "
    "Determine the change by comparing the T0 and T1 images. If the prior report and image evidence conflict, follow the images."
)
STRUCTURED_RULE = (
    "The following baseline locator was extracted from the prior T0 report only. It does not encode the T0-to-T1 answer. "
    "Use it only as a baseline cue, then determine the change by comparing the displayed T0 and T1 images."
)
VERIFY_RULE = (
    "A preliminary candidate was produced from the images without the prior report. "
    "Independently check that candidate against both displayed images and the baseline-only report below. "
    "Keep or correct it according to image evidence; do not automatically preserve the candidate."
)


def _clean(value, limit=240):
    value = re.sub(r"\s+", " ", str(value)).strip()
    require(0 < len(value) <= limit, "Generated structured hint is empty or too long.")
    return value


def prompt_for(item):
    condition = item["condition"]
    text = TASK
    if condition == "guarded_report_complete":
        text += f"\n{GUARD}\nObserved interval: {item['interval_days']} days.\nPrior report (T0):\n{item['prior_report']}"
    elif condition == "structured_hint_complete":
        text += (
            f"\n{STRUCTURED_RULE}\nObserved interval: {item['interval_days']} days."
            f"\nBaseline locator from the prior report: {json.dumps(item['structured_hint'], ensure_ascii=False, separators=(',', ':'))}"
        )
    elif condition == "structured_hint_wrong_patient":
        text += (
            f"\n{STRUCTURED_RULE}\nObserved interval: {item['interval_days']} days."
            f"\nBaseline locator from the prior report: {json.dumps(item['structured_hint'], ensure_ascii=False, separators=(',', ':'))}"
        )
    elif condition == "image_first_verification":
        candidate = json.dumps(item["image_first_candidate"], ensure_ascii=False, separators=(",", ":"))
        text += (
            f"\n{VERIFY_RULE}\nPreliminary image-only candidate: {candidate}"
            f"\nObserved interval: {item['interval_days']} days.\nPrior report (T0):\n{item['prior_report']}"
        )
    else:
        raise StopExperiment("Unknown report-interface condition.")
    return text


def _content(item):
    result = []
    for label in item["display_labels"]:
        result.extend([
            {"type": "text", "text": f"Display {label}:"},
            {"type": "image"},
        ])
    result.append({"type": "text", "text": prompt_for(item)})
    return result


def _encode(project, processor, item):
    from PIL import Image

    images = []
    try:
        for path, expected in zip(item["images"], item["image_hashes"]):
            target = project.path(path)
            require(file_hash(target) == expected, "Image checksum changed.")
            with Image.open(target) as source:
                images.append(source.convert("RGB"))
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _content(item)},
        ]
        prompt = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        if item["condition"] in ("structured_hint_complete", "structured_hint_wrong_patient"):
            require(item["prior_report"] not in prompt, "Raw prior report leaked into structured hint.")
        else:
            require(item["prior_report"] in prompt, "Full prior report missing from guarded/verification prompt.")
        encoded = processor(
            text=[prompt],
            images=images,
            return_tensors="pt",
            **image_processor_kwargs(project),
        )
        require(encoded["input_ids"].shape[-1] + 192 <= 8192, "Context limit exceeded.")
        audit = {
            "condition": item["condition"],
            "image_hashes": item["image_hashes"],
            "display_labels": item["display_labels"],
            "image_count": len(images),
            "full_report_included": item["condition"] in ("guarded_report_complete", "image_first_verification"),
            "prompt_chars": len(prompt),
            "prompt_digest": digest(prompt),
            "input_ids_digest": digest(encoded["input_ids"].tolist()),
            "donor_case_id": item.get("donor_case_id"),
            "structured_hint": item.get("structured_hint"),
            "image_first_candidate": item.get("image_first_candidate"),
        }
        return encoded, audit
    finally:
        for image in images:
            image.close()


def _items(public_rows, existing):
    by_case = {row["case_id"]: row for row in public_rows}
    wrong_by_case = {
        item["case_id"]: item
        for item in build_items(public_rows, "wrong_patient", VARIANT)
    }
    lookup = {
        (row["arm"], row["case_id"], row["condition"]): row
        for row in existing
    }
    tasks = []
    for row in sorted(public_rows, key=lambda item: item["case_id"]):
        case_id = row["case_id"]
        complete = next(build_items([by_case[case_id]], "complete", VARIANT))
        wrong = wrong_by_case[case_id]
        require("error" not in wrong, "Missing wrong-patient donor.")
        no_image = parse_prediction(lookup["corrected_lora", case_id, "no_image"]["raw_output"])
        image_only = parse_prediction(lookup["corrected_lora", case_id, "image_only"]["raw_output"])
        require(no_image and image_only, "Missing valid stage-one output.")
        hint = {
            "finding": _clean(no_image["finding"]),
            "location": _clean(no_image["location"]),
        }
        candidate = {
            "finding": _clean(image_only["finding"]),
            "location": _clean(image_only["location"]),
            "change": image_only["change"],
        }
        base = {
            "case_id": case_id,
            "patient_uid": row["patient_uid"],
            "interval_days": row["interval_days"],
            "prior_report": row["prior_report"],
            "modality": row["modality"],
            "partition": row["partition"],
            "structured_hint": hint,
            "image_first_candidate": candidate,
        }
        tasks.append({
            **base,
            "condition": "guarded_report_complete",
            "images": complete["images"],
            "image_hashes": complete["image_hashes"],
            "display_labels": complete["display_labels"],
        })
        tasks.append({
            **base,
            "condition": "structured_hint_complete",
            "images": complete["images"],
            "image_hashes": complete["image_hashes"],
            "display_labels": complete["display_labels"],
        })
        tasks.append({
            **base,
            "condition": "structured_hint_wrong_patient",
            "images": wrong["images"],
            "image_hashes": wrong["image_hashes"],
            "display_labels": wrong["display_labels"],
            "donor_case_id": wrong["donor_case_id"],
        })
        tasks.append({
            **base,
            "condition": "image_first_verification",
            "images": complete["images"],
            "image_hashes": complete["image_hashes"],
            "display_labels": complete["display_labels"],
        })
    require(len(tasks) == 4 * len(public_rows), "Expected four interface requests per case.")
    return tasks


def _existing_metrics(existing, truth):
    metrics = {}
    for arm in ("base", "old_lora", "corrected_lora"):
        rows = [row for row in existing if row["arm"] == arm]
        lookup = {
            (row["case_id"], row["condition"]): (parse_prediction(row["raw_output"]) or {}).get("change")
            for row in rows
        }
        pair = {}
        for before, after in (("image_only", "complete"), ("no_image", "complete"), ("latest_only", "complete")):
            counts = collections.Counter()
            for row in truth:
                case_id = row["case_id"]
                old, new = lookup[case_id, before], lookup[case_id, after]
                old_ok, new_ok = old == row["change"], new == row["change"]
                counts["agree"] += int(old == new)
                counts["both_right"] += int(old_ok and new_ok)
                counts["before_only_right"] += int(old_ok and not new_ok)
                counts["after_only_right"] += int(new_ok and not old_ok)
                counts["both_wrong_agree"] += int(old == new and not old_ok)
            pair[f"{before}_to_{after}"] = dict(counts)
        all_metrics = {}
        for condition in CONDITIONS:
            expected = [
                INVERSE[row["change"]] if condition == "time_swap" else row["change"]
                for row in truth
            ]
            predicted = [lookup[row["case_id"], condition] for row in truth]
            all_metrics[condition] = change_metrics(expected, predicted)
        metrics[arm] = {"metrics": all_metrics, "report_transitions": pair}
    return metrics


def _paired(before_rows, after_rows, truth):
    before = {row["case_id"]: (parse_prediction(row["raw_output"]) or {}).get("change") for row in before_rows}
    after = {row["case_id"]: (parse_prediction(row["raw_output"]) or {}).get("change") for row in after_rows}
    counts = collections.Counter()
    changed = []
    for row in truth:
        key = row["case_id"]
        a, b = before[key], after[key]
        a_ok, b_ok = a == row["change"], b == row["change"]
        counts["agree"] += int(a == b)
        counts["both_right"] += int(a_ok and b_ok)
        counts["before_only_right"] += int(a_ok and not b_ok)
        counts["after_only_right"] += int(b_ok and not a_ok)
        counts["both_wrong_agree"] += int(a == b and not a_ok)
        if a != b:
            changed.append({
                "case_id": key,
                "before": a,
                "after": b,
                "true_change": row["change"],
            })
    return {"counts": dict(counts), "changed": changed}


def _bootstrap_diff(pred_a, pred_b, truth, condition="complete", draws=10000):
    """Paired patient bootstrap for a descriptive Macro-F1 difference."""
    lookup_a = {row["case_id"]: (parse_prediction(row["raw_output"]) or {}).get("change") for row in pred_a}
    lookup_b = {row["case_id"]: (parse_prediction(row["raw_output"]) or {}).get("change") for row in pred_b}
    rng = random.Random(20261219)

    def score(rows, lookup):
        expected = [INVERSE[row["change"]] if condition == "time_swap" else row["change"] for row in rows]
        return change_metrics(expected, [lookup[row["case_id"]] for row in rows])["macro_f1"]

    delta = score(truth, lookup_b) - score(truth, lookup_a)
    boot = sorted(
        score(sample, lookup_b) - score(sample, lookup_a)
        for sample in ([rng.choice(truth) for _ in truth] for _ in range(draws))
    )
    return {
        "delta": delta,
        "ci95": [boot[int(draws * 0.025)], boot[int(draws * 0.975) - 1]],
    }


def run(project, run_id, confirm):
    safe_id(run_id)
    require(confirm, "Explicit GPU authorization is required.")
    require(Path(sys.prefix) == ROOT / ".venv-train", "Use the project training environment.")
    config = read_json(project.path("training.json"))
    profile = validate_training_config(project, config, "pilot")
    versions = check_versions(project, config)
    public_rows, private_rows = load_pilot_rows(project, VARIANT)
    val_public = [row for row in public_rows if row["partition"] == "validation"]
    truth = [row for row in private_rows if row["partition"] == "validation"]
    require(len(val_public) == len(truth) == 15, "Expected 15 validation patients.")
    corrected_run = read_json(project.path(f"results/{CORRECTED_RUN}/run.json"))
    require(corrected_run["status"] == "trained_pending_evaluation", "Corrected adapter run is not ready.")
    require(
        corrected_run["protocol_digest"] == protocol_digest(project, config, "pilot", public_rows, private_rows, versions),
        "Corrected training protocol differs from current source.",
    )
    source_dir = project.path(f"results/{SOURCE_RUN}")
    existing = read_rows(source_dir / "predictions.jsonl")
    require(len(existing) == 270, "Source validation prediction matrix is incomplete.")
    tasks = _items(val_public, existing)
    existing_metrics = _existing_metrics(existing, truth)
    output = f"results/{run_id}"
    if project.path(output).exists():
        raise StopExperiment("3B run ID already exists.")
    adapter_path = project.path(corrected_run["adapter"]["path"])
    adapter_hash = file_hash(adapter_path / "adapter_model.safetensors")
    snapshot = gpu_check(project, 0, expected_uuid=UUID)
    check_gpu_identity_and_inventory(snapshot, config)
    require(not snapshot["pids"] and snapshot["utilization_gpu"] <= 5, "GPU 0 is occupied.")
    project.guard(20_000_000)
    project.path(output).mkdir(parents=True, exist_ok=False)
    record = {
        "run_id": run_id,
        "status": "starting",
        "scope": "report_interface_and_verification_on_validation",
        "source_run": SOURCE_RUN,
        "corrected_adapter": corrected_run["adapter"]["path"],
        "adapter_sha256": adapter_hash,
        "conditions": NEW_CONDITIONS,
        "existing_metrics": existing_metrics,
        "gpu": snapshot,
        "versions": versions,
        "pid": os.getpid(),
        "started_epoch": time.time(),
        "reference_status": "automatic_report_supported_exploratory_not_expert_gold",
        "claim_limit": "15-patient diagnostic; the test partition was already inspected and is not used.",
    }
    project.write_json(f"{output}/run.json", record)
    try:
        import torch
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        from safetensors.torch import load_file
        from transformers import AutoProcessor
        from transformers.utils import logging

        logging.disable_progress_bar()
        torch.set_num_threads(2)
        require(torch.cuda.device_count() == 1, "Expected exactly one visible GPU.")
        require(
            str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-") == UUID.removeprefix("GPU-"),
            "CUDA UUID mismatch.",
        )
        cfg = dict(config)
        cfg["resources"] = dict(config["resources"])
        cfg["resources"]["process_memory_fraction"] = 13 * 2**30 / torch.cuda.get_device_properties(0).total_memory
        processor = AutoProcessor.from_pretrained(config["model_path"], local_files_only=True)
        runtime = _model_runtime(project, cfg, profile, output, total_optimizer_steps=75)
        model = runtime["model"]
        base_model = model.get_base_model()
        model.gradient_checkpointing_disable()
        model.requires_grad_(False)
        model.eval()
        weights = load_file(str(adapter_path / "adapter_model.safetensors"), device="cpu")
        set_peft_model_state_dict(model, weights)
        loaded = get_peft_model_state_dict(model)
        require(
            set(loaded) == set(weights)
            and all(torch.equal(loaded[k].detach().cpu(), weights[k].detach().cpu()) for k in weights),
            "Adapter tensor reload mismatch.",
        )
        record["adapter_tensor_count"] = len(weights)
        del weights, loaded
        record["status"] = "running"
        project.write_json(f"{output}/run.json", record)
        predictions = []
        audits = {}

        def check_resources():
            row, temperature = check_gpu_identity_and_inventory(snapshot, config, os.getpid())
            used = row["total_mib"] - row["free_mib"]
            record["max_device_used_mib"] = max(record.get("max_device_used_mib", 0), used)
            record["max_temperature_c"] = max(record.get("max_temperature_c", 0), temperature)
            record["peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated(0))
            require(used < 16384 and row["free_mib"] >= 8192 and temperature < 85, "Resource guard.")

        with torch.no_grad():
            gpu_started = time.time()
            for item in tasks:
                started = time.monotonic()
                data, audit = _encode(project, processor, item)
                input_length = int(data["input_ids"].shape[-1])
                key = item["case_id"], item["condition"]
                require(audits.setdefault(key, audit) == audit, "Audit mismatch.")
                inputs = {name: value.to("cuda:0") for name, value in data.items() if hasattr(value, "to")}
                base_model.model.rope_deltas = None
                eos = processor.tokenizer.eos_token_id
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=192,
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=eos,
                    pad_token_id=processor.tokenizer.pad_token_id or eos,
                )
                tail = output_ids[0, input_length:]
                raw = processor.tokenizer.decode(tail, skip_special_tokens=True).strip()
                prediction = {
                    "arm": "corrected_lora",
                    "case_id": key[0],
                    "condition": key[1],
                    "audit": audit,
                    "raw_output": raw,
                    "parsed": parse_prediction(raw),
                    "output_tokens": int(len(tail)),
                    "elapsed_seconds": time.monotonic() - started,
                    "error": None,
                }
                del inputs, output_ids, tail, data
                check_resources()
                project.append(f"{output}/predictions.jsonl", prediction)
                predictions.append(prediction)
                if len(predictions) % 15 == 0 or len(predictions) == 1:
                    record["completed"] = len(predictions)
                    project.write_json(f"{output}/run.json", record)
                    print(
                        f"INTERFACE {len(predictions)}/60 condition={key[1]} "
                        f"json={prediction['parsed'] is not None} gpu={record['max_device_used_mib']}MiB",
                        flush=True,
                    )
        require(len(predictions) == 60, "Incomplete interface run.")
        new_metrics = {}
        for condition in NEW_CONDITIONS:
            expected = [row["change"] for row in truth]
            predicted = [
                (next(row for row in predictions if row["case_id"] == t["case_id"] and row["condition"] == condition)["parsed"] or {}).get("change")
                for t in truth
            ]
            new_metrics[condition] = change_metrics(expected, predicted)
        old_by_condition = {
            condition: [
                row for row in existing
                if row["arm"] == "corrected_lora" and row["condition"] == condition
            ]
            for condition in CONDITIONS
        }
        paired = {}
        for condition in NEW_CONDITIONS:
            new_rows = [row for row in predictions if row["condition"] == condition]
            paired[condition] = {
                "vs_complete": _paired(old_by_condition["complete"], new_rows, truth),
                "vs_image_only": _paired(old_by_condition["image_only"], new_rows, truth),
                "vs_no_image": _paired(old_by_condition["no_image"], new_rows, truth),
            }
        bootstrap = {}
        for condition in NEW_CONDITIONS:
            new_rows = [row for row in predictions if row["condition"] == condition]
            bootstrap[condition] = {
                "minus_image_only": _bootstrap_diff(old_by_condition["image_only"], new_rows, truth),
                "minus_complete": _bootstrap_diff(old_by_condition["complete"], new_rows, truth),
            }
        structured_wrong = [
            row for row in predictions if row["condition"] == "structured_hint_wrong_patient"
        ]
        structured_real = [
            row for row in predictions if row["condition"] == "structured_hint_complete"
        ]
        require(len(structured_wrong) == len(structured_real) == 15, "Wrong-patient sensitivity pair incomplete.")
        sensitivity = _paired(structured_real, structured_wrong, truth)
        metrics = {
            "existing_metrics": existing_metrics,
            "new_metrics": new_metrics,
            "paired_transitions": paired,
            "bootstrap_macro_f1": bootstrap,
            "wrong_patient_sensitivity": sensitivity,
            "support": dict(collections.Counter(row["change"] for row in truth)),
            "valid_json": sum(row["parsed"] is not None for row in predictions),
            "prediction_count": len(predictions),
            "reference_status": record["reference_status"],
            "claim_limit": record["claim_limit"],
        }
        project.write_json(f"{output}/metrics.json", metrics)
        record.update(
            status="completed",
            completed=60,
            seconds=time.time() - record["started_epoch"],
            inference_seconds=time.time() - gpu_started,
            completed_epoch=time.time(),
        )
        project.write_json(f"{output}/run.json", record)
        print(json.dumps({
            "existing_complete": existing_metrics["corrected_lora"]["metrics"]["complete"],
            "existing_image_only": existing_metrics["corrected_lora"]["metrics"]["image_only"],
            "new": new_metrics,
            "bootstrap": bootstrap,
            "sensitivity": sensitivity["counts"],
        }, ensure_ascii=False, indent=2))
        return metrics
    except BaseException as exc:
        record.update(status="failed", error_type=type(exc).__name__, error=str(exc)[:1200])
        project.write_json(f"{output}/run.json", record)
        raise
    finally:
        try:
            import torch
            if torch.cuda.is_initialized():
                torch.cuda.synchronize(0)
                torch.cuda.empty_cache()
        except Exception:
            pass
        gc.collect()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--confirm-gpu-use", action="store_true")
    args = parser.parse_args()
    require(Path.cwd() == ROOT and ROOT.resolve() == ROOT, "Run from the project root.")
    os.environ.update({
        "CUDA_VISIBLE_DEVICES": UUID,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "NUMEXPR_NUM_THREADS": "2",
    })
    project = Project(ROOT)
    configure_environment(project)
    def stop(*_args):
        raise StopExperiment("Interrupted or timed out")
    for sig in (signal.SIGALRM, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    signal.alarm(2400)
    with project.lock():
        run(project, args.run_id, args.confirm_gpu_use)


if __name__ == "__main__":
    main()
