"""Experiment 3A: audit multimodal training parity, retrain, and evaluate on validation."""
import argparse
import collections
import contextlib
import gc
import json
import os
import signal
import sys
import time
from pathlib import Path

from . import CHANGES, CONDITIONS, INVERSE
from .core import Project, StopExperiment, configure_environment, digest, file_hash, read_json, read_rows, safe_id
from .evaluation import evaluate, parse_prediction
from .inputs import build_items
from .pilot_controls import ROOT, UUID, VARIANT, encode, requests, require
from .training import (
    _encoded_sample,
    _target_loss,
    _model_runtime,
    canonical_target,
    check_gpu_identity_and_inventory,
    check_versions,
    load_pilot_rows,
    protocol_digest,
    run_pilot,
    target_text,
    validate_training_config,
)
from .vllm_backend import _gpu_inventory, gpu_check


OLD_PILOT = "qwen35_qlora_pilot_v2"
CORRECTED_PILOT = "qwen35_qlora_3a_v2"


def _set_adapter(model, adapter_dir, torch, set_state, get_state, load_file):
    weights = load_file(str(adapter_dir / "adapter_model.safetensors"), device="cpu")
    result = set_state(model, weights)
    loaded = get_state(model)
    require(not getattr(result, "unexpected_keys", []), "Adapter has unexpected tensors.")
    require(not any('lora_' in k for k in getattr(result, 'missing_keys', ())), 'Adapter loading incomplete')
    require(
        set(loaded) == set(weights)
        and all(torch.equal(loaded[key].detach().cpu(), weights[key].detach().cpu()) for key in weights),
        "Loaded adapter tensors differ from the file.",
    )
    return len(weights)


def _capture_forward(base_model, batch, image_features, variant):
    import torch

    base_model.model.rope_deltas = None
    captured = {}

    def capture_position(_module, _args, kwargs):
        captured["position_ids"] = kwargs.get("position_ids")

    handle = base_model.model.language_model.register_forward_pre_hook(capture_position, with_kwargs=True)
    try:
        common = {
            "input_ids": batch["input_ids"],
            "attention_mask": batch["attention_mask"],
            "use_cache": False,
        }
        if variant == "legacy_training":
            output = base_model.model(
                **common,
                mm_encoder_outputs={"image": image_features},
            )
        elif variant == "corrected_training":
            prompt_len = int((batch['labels'] == -100).sum().item())
            _, output, *_ = _target_loss(None, base_model, dict(batch, mm_encoder_outputs={'image': image_features}), prompt_len, torch)
        elif variant == "standard_inference":
            output = base_model.model(
                **common,
                pixel_values=batch["pixel_values"],
                image_grid_thw=batch["image_grid_thw"],
                mm_token_type_ids=batch["mm_token_type_ids"],
            )
        else:
            raise StopExperiment("Unknown forward path.")
        return output.last_hidden_state, captured.get("position_ids"), "position_ids" in captured
    finally:
        handle.remove()


def _tensor_comparison(left, right):
    import torch
    import torch.nn.functional as functional

    a = left.detach().float().reshape(-1)
    b = right.detach().float().reshape(-1)
    delta = (a - b).abs()
    cosine = functional.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0), dim=-1).item()
    return {
        "max_abs": float(delta.max().item()),
        "mean_abs": float(delta.mean().item()),
        "cosine": float(cosine),
        "element_count": int(a.numel()),
        "different_elements": int((a != b).sum().item()),
    }


def _position_summary(position, torch):
    if not position or position[0] is None:
        return {"position_ids_passed": False}
    tensor = position[0]
    result = {
        "position_ids_passed": True,
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "min": int(tensor.min().item()),
        "max": int(tensor.max().item()),
    }
    if position[1] is not None:
        result["max_abs_difference_to_standard"] = int(
            (position[0].long() - position[1].long()).abs().max().item()
        )
        result["token_axes_differing_to_standard"] = int(
            (position[0].long() != position[1].long()).any(dim=0).sum().item()
        )
    return result


def parity_check(project: Project, run_id: str, confirm_gpu_use: bool):
    safe_id(run_id)
    require(confirm_gpu_use, "Parity check requires --confirm-gpu-use.")
    config = read_json(project.root / "training.json")
    profile = validate_training_config(project, config, "pilot")
    versions = check_versions(project, config)
    require(Path(sys.prefix) == ROOT / ".venv-train", "Run under the project training environment.")
    public_rows, private_rows = load_pilot_rows(project, VARIANT)
    public_by_id = {row["case_id"]: row for row in public_rows}
    private_by_id = {row["case_id"]: row for row in private_rows}
    validation_ids = sorted(row["case_id"] for row in private_rows if row["partition"] == "validation")
    require(len(validation_ids) == 15, "Expected the frozen 15 validation cases.")
    case_id = validation_ids[0]
    old_run = read_json(project.path(f"results/{OLD_PILOT}/run.json"))
    require(old_run.get("status") == "completed", "Old pilot adapter is not complete.")
    adapter_dir = project.path(old_run["adapter"]["path"])
    snapshot = gpu_check(project, 0, expected_uuid=UUID)
    check_gpu_identity_and_inventory(snapshot, config)
    require(not snapshot["pids"] and snapshot["utilization_gpu"] <= 5, "GPU 0 is occupied.")
    run_dir = f"results/{run_id}"
    if project.path(run_dir).exists():
        raise StopExperiment("Diagnostic run ID already exists.")
    project.guard(4_000_000)
    project.path(run_dir).mkdir(parents=True, exist_ok=False)
    record = {
        "run_id": run_id,
        "case_id": case_id,
        "scope": "training_inference_multimodal_position_parity",
        "status": "starting",
        "gpu": snapshot,
        "versions": versions,
        "old_adapter": old_run["adapter"]["path"],
        "old_protocol_digest": old_run["protocol_digest"],
        "current_digest": protocol_digest(project, config, "pilot", public_rows, private_rows, versions),
        "source_sha256": {
            "training.py": file_hash(Path(__file__).with_name("training.py")),
            "experiment_3a.py": file_hash(Path(__file__)),
        },
        "pid": os.getpid(),
        "started_epoch": time.time(),
    }
    project.write_json(f"{run_dir}/run.json", record)
    try:
        import torch
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        from safetensors.torch import load_file
        from transformers import AutoProcessor
        from transformers.utils import logging

        logging.disable_progress_bar()
        torch.set_num_threads(2)
        require(torch.cuda.device_count() == 1, "Parity check must see exactly one GPU.")
        actual = str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
        require(actual == UUID.removeprefix("GPU-"), "CUDA UUID differs from GPU 0.")
        cfg = dict(config)
        cfg["resources"] = dict(config["resources"])
        cfg["resources"]["process_memory_fraction"] = 13 * 2**30 / torch.cuda.get_device_properties(0).total_memory
        processor = AutoProcessor.from_pretrained(config["model_path"], local_files_only=True)
        runtime = _model_runtime(project, cfg, profile, run_dir, total_optimizer_steps=75)
        model = runtime["model"]
        base_model = model.get_base_model()
        model.gradient_checkpointing_disable()
        model.requires_grad_(False)
        model.eval()
        record["zero_init_adapter_lora_b_zero"] = all(
            torch.count_nonzero(value).item() == 0
            for key, value in runtime["model"].state_dict().items()
            if "lora_B" in key
        )
        item = next(build_items([public_by_id[case_id]], "complete", VARIANT))
        target = target_text(canonical_target(private_by_id[case_id]))
        encoded, audit = _encoded_sample(project, processor, item, target, profile)
        batch = {key: value.to("cuda:0") for key, value in encoded.items() if hasattr(value, "to")}
        record["sample_audit"] = audit
        record["processor_tensor_keys"] = sorted(batch)
        record["mm_token_types_unique"] = [int(x) for x in batch["mm_token_type_ids"].unique().cpu().tolist()]
        with torch.no_grad():
            image_features = base_model.model.get_image_features(
                batch["pixel_values"], batch["image_grid_thw"], return_dict=True
            )
            states = {}
            for state_name in ("zero_init_reference", "old_adapter"):
                if state_name == "old_adapter":
                    record["loaded_adapter_tensors"] = _set_adapter(
                        model,
                        adapter_dir,
                        torch,
                        set_peft_model_state_dict,
                        get_peft_model_state_dict,
                        load_file,
                    )
                results = {}
                for variant in ("legacy_training", "corrected_training", "standard_inference"):
                    hidden, positions, captured = _capture_forward(base_model, batch, image_features, variant)
                    prompt_len = int(audit["prompt_tokens"])
                    seq_len = int(batch["input_ids"].shape[-1])
                    target_hidden = hidden[:, prompt_len - 1:seq_len - 1, :]
                    target_labels = batch["labels"][:, prompt_len:seq_len]
                    logits = base_model.lm_head(target_hidden).float()
                    loss = torch.nn.functional.cross_entropy(
                        logits.reshape(-1, logits.shape[-1]),
                        target_labels.reshape(-1),
                        ignore_index=-100,
                        reduction="mean",
                    )
                    results[variant] = {
                        "hidden": hidden,
                        "logits": logits,
                        "loss": float(loss.item()),
                        "positions": (positions, None),
                        "position_captured": captured,
                        "top1_ids": logits.argmax(dim=-1).cpu(),
                    }
                legacy = results["legacy_training"]
                corrected = results["corrected_training"]
                standard = results["standard_inference"]
                standard_positions = standard["positions"][0]
                corrected["positions"] = (
                    corrected["positions"][0],
                    standard_positions if corrected["position_captured"] else None,
                )
                state_result = {
                    "legacy_leak_gate": bool(
                        corrected["positions"][0] is not None
                        and corrected["positions"][1] is not None
                        and torch.equal(corrected["positions"][0], corrected["positions"][1])
                    ),
                    "position_ids": {
                        "legacy_training": _position_summary(legacy["positions"], torch),
                        "corrected_training": _position_summary(corrected["positions"], torch),
                        "standard_inference": _position_summary(standard["positions"], torch),
                    },
                    "hidden": {
                        "legacy_vs_standard": _tensor_comparison(legacy["hidden"], standard["hidden"]),
                        "corrected_vs_standard": _tensor_comparison(corrected["hidden"], standard["hidden"]),
                        "legacy_vs_corrected": _tensor_comparison(legacy["hidden"], corrected["hidden"]),
                    },
                    "target_logits": {
                        "legacy_vs_standard": _tensor_comparison(legacy["logits"], standard["logits"]),
                        "corrected_vs_standard": _tensor_comparison(corrected["logits"], standard["logits"]),
                        "legacy_vs_corrected": _tensor_comparison(legacy["logits"], corrected["logits"]),
                    },
                    "loss": {name: values["loss"] for name, values in results.items()},
                    "teacher_forced_top1_agreement": {
                        "legacy_vs_standard": float(
                            (legacy["top1_ids"] == standard["top1_ids"]).float().mean().item()
                        ),
                        "corrected_vs_standard": float(
                            (corrected["top1_ids"] == standard["top1_ids"]).float().mean().item()
                        ),
                    },
                }
                standard_hidden_delta = state_result["hidden"]["corrected_vs_standard"]
                standard_logit_delta = state_result["target_logits"]["corrected_vs_standard"]
                state_result["parity_passed"] = bool(
                    state_result["legacy_leak_gate"]
                    and state_result["teacher_forced_top1_agreement"]["corrected_vs_standard"] == 1.0
                    and standard_hidden_delta["max_abs"] <= 0.02
                    and standard_logit_delta["max_abs"] <= 0.1
                )
                states[state_name] = state_result
                record["states"] = states
                print(
                    state_name,
                    {name: values["loss"] for name, values in results.items()},
                    state_result["parity_passed"],
                )
                del results
        record.update(
            status="completed",
            completed_epoch=time.time(),
            peak_allocated_bytes=int(torch.cuda.max_memory_allocated(0)),
            peak_reserved_bytes=int(torch.cuda.max_memory_reserved(0)),
            elapsed_seconds=time.time() - record["started_epoch"],
        )
        require(all(s['parity_passed'] for s in states.values()), 'Failed numerical parity')
        project.write_json(f"{run_dir}/run.json", record)
        project.write_json(f"{run_dir}/parity.json", record)
        for key,s in states.items():
            print(key, s['position_ids'], s['target_logits'], s['teacher_forced_top1_agreement'], flush=True)
        print(json.dumps({"run_id": run_id, "parity": {k: v["parity_passed"] for k, v in record["states"].items()}}, indent=2))
        return record
    except BaseException as exc:
        record.update(status="failed", error_type=type(exc).__name__, error=str(exc)[:1000])
        project.write_json(f"{run_dir}/run.json", record)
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


def _arm_summary(predictions, truth, arm):
    rows = [row for row in predictions if row["arm"] == arm]
    result = evaluate(rows, truth, conditions=CONDITIONS)
    metrics = result["partitions"]["validation"]
    lookup = {
        (row["case_id"], row["condition"]): parse_prediction(row["raw_output"])
        for row in rows
    }

    def answer(case_id, condition):
        value = lookup.get((case_id, condition))
        return value.get("change") if value else None

    paired = {}
    for condition in CONDITIONS:
        if condition in ('complete','time_swap'):
            continue
        counts = collections.Counter()
        for row in truth:
            case_id = row["case_id"]
            main = answer(case_id, "complete")
            other = answer(case_id, condition)
            counts["same_change"] += int(main is not None and main == other)
            counts["complete_only_correct"] += int(main == row["change"] and other != row["change"])
            counts["control_only_correct"] += int(main != row["change"] and other == row["change"])
            counts["both_correct"] += int(main == row["change"] and other == row["change"])
        paired[condition] = dict(counts)
    swaps = collections.Counter()
    for row in truth:
        case_id, reference = row["case_id"], row["change"]
        normal = answer(case_id, "image_only")
        swapped = answer(case_id, "time_swap")
        swaps["normal_stable"] += int(normal == "stable")
        swaps["swapped_stable"] += int(swapped == "stable")
        swaps["nonstable_n"] += int(reference != "stable")
        swaps["nonstable_both_correct"] += int(
            reference != "stable" and normal == reference and swapped == INVERSE[reference]
        )
    predictions_per_condition = {
        condition: dict(collections.Counter(
            (parse_prediction(row["raw_output"]) or {}).get("change")
            for row in rows if row["condition"] == condition
        ))
        for condition in CONDITIONS
    }
    return {
        "metrics": metrics,
        "paired": paired,
        "swap": dict(swaps),
        "predictions_per_condition": predictions_per_condition,
        "valid_json": sum(parse_prediction(row["raw_output"]) is not None for row in rows),
        "n_predictions": len(rows),
        "latency_seconds": sum(row["elapsed_seconds"] for row in rows),
    }


def _incremental(predictions, truth, before_arm, after_arm):
    lookup = {
        (row["arm"], row["case_id"], row["condition"]): parse_prediction(row["raw_output"])
        for row in predictions
    }
    reference_by_case = {row["case_id"]: row["change"] for row in truth}
    result = {}
    for condition in CONDITIONS:
        changed, before_correct, after_correct = 0, 0, 0
        gained, lost = [], []
        for row in truth:
            case_id, reference = row["case_id"], row["change"]
            scored_reference = INVERSE[reference] if condition == "time_swap" else reference
            old = lookup.get((before_arm, case_id, condition))
            new = lookup.get((after_arm, case_id, condition))
            old_guess = (old or {}).get("change")
            new_guess = (new or {}).get("change")
            changed += int(old_guess != new_guess)
            old_ok = old_guess == scored_reference
            new_ok = new_guess == scored_reference
            before_correct += int(old_ok)
            after_correct += int(new_ok)
            if old_ok and not new_ok:
                lost.append(case_id)
            if new_ok and not old_ok:
                gained.append(case_id)
        result[condition] = {
            "changed_predictions": changed,
            "old_correct": before_correct,
            "corrected_correct": after_correct,
            "gained_n": len(gained),
            "gained_case_ids": sorted(gained),
            "lost_case_ids": sorted(lost),
        }
    complete_gains = set(result["complete"]["gained_case_ids"])
    result['complete_gains_retained_as_correct'] = {}
    for condition in CONDITIONS:
        if condition == "complete":
            continue
        result["complete_gains_retained_as_correct"][condition] = sum(
            (lookup.get((after_arm, case_id, condition)) or {}).get("change")
            == (INVERSE[reference_by_case[case_id]] if condition == "time_swap" else reference_by_case[case_id])
            for case_id in complete_gains
        )
    result["complete_gains_n"] = len(complete_gains)
    return result


def evaluate_validation(project: Project, run_id: str, confirm_gpu_use: bool):
    safe_id(run_id)
    require(confirm_gpu_use, "Validation evaluation requires --confirm-gpu-use.")
    config = read_json(project.root / "training.json")
    profile = validate_training_config(project, config, "pilot")
    versions = check_versions(project, config)
    require(Path(sys.prefix) == ROOT / ".venv-train", "Run under the project training environment.")
    public_rows, private_rows = load_pilot_rows(project, VARIANT)
    validation_public = [row for row in public_rows if row["partition"] == "validation"]
    truth = [row for row in private_rows if row["partition"] == "validation"]
    require(len(validation_public) == len(truth) == 15, "Expected 15 validation patients.")
    old_run = read_json(project.path(f"results/{OLD_PILOT}/run.json"))
    new_run = read_json(project.path(f"results/{CORRECTED_PILOT}/run.json"))
    require(old_run["status"] == "completed", "Old adapter run is not complete.")
    require(new_run["status"] == "trained_pending_evaluation", "Corrected adapter run is not trained.")
    this_run_dir = f"results/{run_id}"
    if project.path(this_run_dir).exists():
        raise StopExperiment("Validation evaluation run ID already exists.")
    tasks = requests(validation_public, partition="validation")
    require(len(tasks) == 90, "Expected 90 validation-condition requests.")
    p0 = project.path(old_run["adapter"]["path"])
    p1 = project.path(new_run["adapter"]["path"])
    require(p0 != p1 and p0.is_dir() and p1.is_dir(), "Adapter directories differ from recorded paths.")
    snapshot = gpu_check(project, 0, expected_uuid=UUID)
    check_gpu_identity_and_inventory(snapshot, config)
    require(not snapshot["pids"] and snapshot["utilization_gpu"] <= 5, "GPU 0 is occupied.")
    project.guard(20_000_000)
    project.path(this_run_dir).mkdir(parents=True, exist_ok=False)
    record = {
        "run_id": run_id,
        "status": "starting",
        "evaluation_partition": "validation",
        "old_pilot": OLD_PILOT,
        "corrected_pilot": CORRECTED_PILOT,
        "old_adapter_path": old_run["adapter"]["path"],
        "corrected_adapter_path": new_run["adapter"]["path"],
        "conditions": CONDITIONS,
        "arms": ("base", "old_lora", "corrected_lora"),
        "gpu": snapshot,
        "versions": versions,
        "source_sha256": file_hash(Path(__file__)),
        "pid": os.getpid(),
        "started_epoch": time.time(),
        "max_new_tokens": 192,
        "greedy": True,
        "thinking": False,
        "batch_size": 1,
        "memory_ceiling_mib": 16384,
    }
    project.write_json(f"{this_run_dir}/run.json", record)
    try:
        import torch
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        from safetensors.torch import load_file
        from transformers import AutoProcessor
        from transformers.utils import logging

        logging.disable_progress_bar()
        torch.set_num_threads(2)
        require(torch.cuda.device_count() == 1, "Evaluation must see exactly one GPU.")
        actual = str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
        require(actual == UUID.removeprefix("GPU-"), "CUDA UUID differs from GPU 0.")
        cfg = dict(config)
        cfg["resources"] = dict(config["resources"])
        cfg["resources"]["process_memory_fraction"] = 13 * 2**30 / torch.cuda.get_device_properties(0).total_memory
        processor = AutoProcessor.from_pretrained(config["model_path"], local_files_only=True)
        runtime = _model_runtime(project, cfg, profile, this_run_dir, total_optimizer_steps=75)
        model = runtime["model"]
        base_model = model.get_base_model()
        model.gradient_checkpointing_disable()
        model.requires_grad_(False)
        model.eval()
        record["status"] = "running"
        project.write_json(f"{this_run_dir}/run.json", record)
        predictions, audits = [], {}

        def check_resources():
            row, temperature = check_gpu_identity_and_inventory(snapshot, config, os.getpid())
            used = row["total_mib"] - row["free_mib"]
            record["max_device_used_mib"] = max(record.get("max_device_used_mib", 0), used)
            record["max_temperature_c"] = max(record.get("max_temperature_c", 0), temperature)
            record["peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated(0))
            record["peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved(0))
            require(used < 16384 and row["free_mib"] >= 8192 and temperature < 85, "Resource guard tripped.")

        check_resources()
        with torch.no_grad():
            for arm in ("base", "old_lora", "corrected_lora"):
                if arm == "base":
                    context = model.disable_adapter()
                    record["base_adapter_disabled"] = True
                elif arm == "old_lora":
                    record["old_adapter_tensor_count"] = _set_adapter(
                        model, p0, torch, set_peft_model_state_dict, get_peft_model_state_dict, load_file
                    )
                    context = contextlib.nullcontext()
                else:
                    record["corrected_adapter_tensor_count"] = _set_adapter(
                        model, p1, torch, set_peft_model_state_dict, get_peft_model_state_dict, load_file
                    )
                    context = contextlib.nullcontext()
                with context:
                    for item in tasks:
                        started = time.monotonic()
                        data, audit = encode(project, processor, item)
                        key = item["case_id"], item["condition"]
                        require(audits.setdefault(key, audit) == audit, "Input changed between arms.")
                        inputs = {name: value.to("cuda:0") for name, value in data.items() if hasattr(value, "to")}
                        base_model.model.rope_deltas = None
                        eos = processor.tokenizer.eos_token_id
                        output = model.generate(
                            **inputs,
                            max_new_tokens=192,
                            do_sample=False,
                            use_cache=True,
                            eos_token_id=eos,
                            pad_token_id=processor.tokenizer.pad_token_id or eos,
                        )
                        tail = output[0, int(audit["tokens"]):]
                        raw = processor.tokenizer.decode(tail, skip_special_tokens=True).strip()
                        prediction = {
                            "arm": arm,
                            "case_id": key[0],
                            "condition": key[1],
                            "audit": audit,
                            "raw_output": raw,
                            "parsed": parse_prediction(raw),
                            "output_tokens": int(len(tail)),
                            "elapsed_seconds": time.monotonic() - started,
                            "error": None,
                        }
                        del inputs, output, tail, data
                        check_resources()
                        project.append(f"{this_run_dir}/predictions.jsonl", prediction)
                        predictions.append(prediction)
                        if len(predictions) % 15 == 0 or len(predictions) == 1:
                            record["completed"] = len(predictions)
                            project.write_json(f"{this_run_dir}/run.json", record)
                            print(
                                f"VALIDATION_EVAL {len(predictions)}/270 arm={arm} condition={key[1]} "
                                f"json={prediction['parsed'] is not None} "
                                f"gpu_used={record['max_device_used_mib']}MiB",
                                flush=True,
                            )
        require(
            len({(row["arm"], row["case_id"], row["condition"]) for row in predictions}) == 270,
            "Incomplete validation evaluation matrix.",
        )
        summaries = {arm: _arm_summary(predictions, truth, arm) for arm in ("base", "old_lora", "corrected_lora")}
        incremental = {}
        old_rows = [row for row in predictions if row["arm"] in ("base", "old_lora")]
        new_rows = [row for row in predictions if row["arm"] in ("base", "corrected_lora")]
        for label, use_old, use_new in (("old_vs_base", "base", "old_lora"), ("corrected_vs_base", "base", "corrected_lora")):
            incremental[label] = {
                condition: {
                    "old_correct": summaries[use_old]["metrics"][condition]["correct"],
                    "new_correct": summaries[use_new]["metrics"][condition]["correct"],
                    "correct_delta": summaries[use_new]["metrics"][condition]["correct"] - summaries[use_old]["metrics"][condition]["correct"],
                    "macro_f1_delta": summaries[use_new]["metrics"][condition]["macro_f1"] - summaries[use_old]["metrics"][condition]["macro_f1"],
                }
                for condition in CONDITIONS
            }
        changed_old_new = {
            condition: {
                "changed": sum(
                    (next(r["parsed"] for r in predictions if r["arm"] == "old_lora" and r["case_id"] == truth_row["case_id"] and r["condition"] == condition) or {}).get("change")
                    != (next(r["parsed"] for r in predictions if r["arm"] == "corrected_lora" and r["case_id"] == truth_row["case_id"] and r["condition"] == condition) or {}).get("change")
                    for truth_row in truth
                )
            }
            for condition in CONDITIONS
        }
        metrics = {
            "arms": summaries,
            "incremental": incremental,
            "old_vs_corrected_changed": changed_old_new,
            'incremental_case_details': {a+'_'+b:_incremental(predictions,truth,a,b) for a,b in [('base','old_lora'),('base','corrected_lora'),('old_lora','corrected_lora')]},
            "support": dict(collections.Counter(row["change"] for row in truth)),
            "reference_status": "automatic_report_supported_exploratory_not_expert_gold",
            "protocol": "same model, same validation patients, same six conditions, paired adapters",
            "claim_limit": "Exploratory 15-patient training-contract audit; not population or clinical validation.",
        }
        project.write_json(f"{this_run_dir}/metrics.json", metrics)
        record.update(
            status="completed",
            completed=270,
            completed_epoch=time.time(),
            seconds=time.time() - record["started_epoch"],
        )
        project.write_json(f"{this_run_dir}/run.json", record)
        for arm in ("base", "old_lora", "corrected_lora"):
            print(arm)
            for condition in CONDITIONS:
                value = summaries[arm]["metrics"][condition]
                print(condition, value["correct"], round(value["macro_f1"], 5), round(value["balanced_accuracy"], 5))
            print("swap", summaries[arm]["swap"])
        for arm,s in summaries.items():
            print(arm,s['valid_json'],s['metrics']['complete']['per_class_recall'],s['predictions_per_condition']['no_image'],s['paired']['wrong_patient'],s['metrics']['time_swap']['both_directions_correct'])
        for pair,s in metrics['incremental_case_details'].items():
            print(pair,s['complete_gains_n'],len(s['complete']['lost_case_ids']),s['complete_gains_retained_as_correct'])
        return metrics
    except BaseException as exc:
        record.update(status="failed", error_type=type(exc).__name__, error=str(exc)[:1200])
        project.write_json(f"{this_run_dir}/run.json", record)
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
    parser.add_argument("command", choices=("parity", "train", "evaluate"))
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
    def stop(*args):
        raise StopExperiment('Interrupted or timed out')
    for sig in (signal.SIGALRM,signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,stop)
    signal.alarm(2400)
    with project.lock():
        cfg = read_json(project.path('training.json'))
        require(cfg['resources']['gpu_uuid']==UUID and Path(sys.prefix)==ROOT/'.venv-train', 'Device or runtime mismatch')
        require(cfg['model_path']=='/data/models/Qwen3.5-4B','Wrong model')
        rows,refs=load_pilot_rows(project,VARIANT)
        original=read_json(project.path(f'results/{OLD_PILOT}/run.json'))
        from .training import build_balanced_epochs
        require(build_balanced_epochs([r for r in refs if r['partition']=='train'],5,12,20261219)==original['epoch_sample_plan'],'Sampling differs')
        require(original['training_config']==cfg and original['versions']==check_versions(project,cfg),'Training config changed')
        require(len(requests([r for r in rows if r['partition']=='validation'],'validation'))==90,'Missing tasks')
        if args.command!='parity':
            gate=read_json(project.path('results/qwen35_parity_3a_v2/parity.json'))
            require(gate['current_digest']==protocol_digest(project,cfg,'pilot',rows,refs,original['versions']) and all(gate['states'][name]['parity_passed'] for name in ('zero_init_reference','old_adapter')), 'Parity gate')
        if args.command == "parity":
            result = parity_check(project, args.run_id, args.confirm_gpu_use)
        elif args.command == "train":
            result = run_pilot(project, args.run_id, args.confirm_gpu_use, skip_evaluation=True)
        else:
            result = evaluate_validation(project, args.run_id, args.confirm_gpu_use)
        print('Finished',args.command,flush=True)


if __name__ == "__main__":
    main()
