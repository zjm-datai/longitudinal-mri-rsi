"""Experiment 3C: evaluate a strict, image-anchored report gate."""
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

from .core import (
    Project,
    StopExperiment,
    configure_environment,
    digest,
    file_hash,
    read_json,
    read_rows,
    safe_id,
)
from .evaluation import change_metrics, parse_prediction
from .inputs import SYSTEM_PROMPT
from .pilot_controls import ROOT, UUID, VARIANT, require
from .training import (
    _model_runtime,
    check_gpu_identity_and_inventory,
    check_versions,
    load_pilot_rows,
    protocol_digest,
    validate_training_config,
)
from .vllm_backend import gpu_check, image_processor_kwargs

SOURCE_RUN = "qwen35_validation_3a_v2"
INTERFACE_RUN = "qwen35_report_interface_3b_v1"
CORRECTED_RUN = "qwen35_qlora_3a_v2"

CARD_FIELDS = {"status", "finding", "location", "evidence_quote"}
GATE_FIELDS = {"verdict", "visible_finding", "visible_location", "reason"}
CARD_STATUSES = {"eligible", "ineligible", "uncertain"}
GATE_VERDICTS = {"supported", "not_supported", "uncertain"}
CHANGE_TERMS = re.compile(
    r"\b(new|resolved|increased|decreased|stable|unchanged|improved|worsened|"
    r"progression|progressive|regression|regressed|no interval change)\b",
    re.IGNORECASE,
)

EXTRACTION_TASK = (
    "Read the T0 report only. Extract at most one principal focal intracranial "
    "brain-parenchyma lesion that is explicitly described as present at this T0 "
    "examination. Return exactly one JSON object with these fields: "
    '{"status":"eligible|ineligible|uncertain","finding":"...","location":"...",'
    '"evidence_quote":"..."}. '
    "Set status to eligible only when one focal lesion and its anatomical location "
    "are explicit, and evidence_quote is copied verbatim from the report. "
    "Set status to ineligible when no such lesion is explicit, multiple possible "
    "lesions are described, the location is absent, or the sentence relies on an "
    "interval-change comparison. Use uncertain when the text is ambiguous. "
    "For ineligible or uncertain, return empty strings for the three text fields. "
    "Do not infer a T0-to-T1 change and do not output any other fields."
)
GATE_TASK = (
    "Verify only the baseline T0 evidence card against the supplied T0 image. "
    "Do not classify interval change and do not guess from the text alone. "
    "Return exactly one JSON object with these fields: "
    '{"verdict":"supported|not_supported|uncertain","visible_finding":"...",'
    '"visible_location":"...","reason":"..."}. '
    "Use supported only when the named focal lesion and its anatomical location "
    "are both visually supported in the displayed T0 image. Use not_supported "
    "when the image contradicts the card. Use uncertain when the relevant region "
    "is unreadable or not covered. If no image is attached, return uncertain."
)
SOLVER_TASK = (
    "Identify the principal focal lesion and its anatomical location and classify "
    "its change from display T0 to display T1. Use exactly these fields: "
    '{"finding":"...","location":"...","change":"..."}. '
    "The change must be new, resolved, increased, decreased or stable. "
    "Do not interpret a finding being unmentioned as disappearance. "
    "The following baseline locator came from the T0 report and passed a strict "
    "baseline-only gate. It does not state the interval change. Use it only as "
    "a baseline cue, then determine the change by comparing both images. If the "
    "images and locator conflict, follow the images."
)


def _json_object(raw, required):
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if text.startswith("```json\n") and text.endswith("```"):
        text = text[8:-3].strip()
    try:
        def unique_keys(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("Duplicate field")
                result[key] = value
            return result
        value = json.loads(text, object_pairs_hook=unique_keys)
    except (TypeError, ValueError):
        return None
    if not isinstance(value, dict) or set(value) != required:
        return None
    if any(not isinstance(item, str) for item in value.values()):
        return None
    return value


def parse_extraction(raw):
    value = _json_object(raw, CARD_FIELDS)
    if value is None or value["status"] not in CARD_STATUSES:
        return None
    value = {key: re.sub(r"\s+", " ", item).strip() for key, item in value.items()}
    if any(len(value[key]) > limit for key, limit in (
        ("finding", 240), ("location", 240), ("evidence_quote", 320)
    )):
        return None
    if value["status"] == "eligible":
        if not value["finding"] or not value["location"] or not value["evidence_quote"]:
            return None
    return value


def parse_gate(raw):
    value = _json_object(raw, GATE_FIELDS)
    if value is None or value["verdict"] not in GATE_VERDICTS:
        return None
    value = {key: re.sub(r"\s+", " ", item).strip() for key, item in value.items()}
    if len(value["reason"]) > 320 or any(
        len(value[key]) > 240 for key in ("visible_finding", "visible_location")
    ):
        return None
    if value["verdict"] == "supported":
        if not value["visible_finding"] or not value["visible_location"] or not value["reason"]:
            return None
    return value


def _normalize_text(value):
    return re.sub(r"\s+", " ", str(value)).strip()


def text_gate(card, report):
    if card is None:
        return {"allowed": False, "reason": "invalid_or_missing_card"}
    if card["status"] != "eligible":
        return {"allowed": False, "reason": "extractor_" + card["status"]}
    if not report or _normalize_text(card["evidence_quote"]) not in _normalize_text(report):
        return {"allowed": False, "reason": "quote_not_verbatim"}
    evidence = " ".join([
        card["finding"], card["location"], card["evidence_quote"]
    ])
    if CHANGE_TERMS.search(evidence):
        return {"allowed": False, "reason": "change_term_in_baseline_evidence"}
    return {
        "allowed": True,
        "reason": "eligible_baseline_with_verified_quote",
        "locator": {
            "finding": card["finding"],
            "location": card["location"],
        },
    }


def extraction_prompt(report):
    return EXTRACTION_TASK + "\nPrior report (T0):\n" + report


def gate_prompt(card, image_attached=True):
    visible = json.dumps(
        {
            "finding": card["finding"],
            "location": card["location"],
            "evidence_quote": card["evidence_quote"],
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
    note = (
        "A T0 image is attached."
        if image_attached
        else "No image is attached. Return uncertain."
    )
    return GATE_TASK + "\n" + note + "\nBaseline evidence card: " + visible


def solver_prompt(interval_days, card):
    locator = json.dumps(
        {"finding": card["finding"], "location": card["location"]},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return (
        SOLVER_TASK
        + f"\nObserved interval: {interval_days} days."
        + "\nAccepted baseline locator: "
        + locator
    )


def _encode(project, processor, prompt, image_rows, expected_count=None):
    from PIL import Image

    images = []
    image_hashes = []
    display_labels = []
    try:
        for row, timepoint, label in image_rows:
            paths = row["images_" + timepoint]
            hashes = row["sha256s_" + timepoint]
            require(len(paths) == len(hashes) and paths, "Invalid image manifest.")
            for path, expected in zip(paths, hashes):
                target = project.path(path)
                require(file_hash(target) == expected, "Image checksum changed.")
                with Image.open(target) as source:
                    images.append(source.convert("RGB"))
                image_hashes.append(expected)
                display_labels.append(label)
        if expected_count is not None:
            require(len(images) == expected_count, "Unexpected image count.")
        content = []
        for label in display_labels:
            content.extend([
                {"type": "text", "text": f"Display {label}:"},
                {"type": "image"},
            ])
        content.append({"type": "text", "text": prompt})
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ]
        rendered = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        encoded = processor(
            text=[rendered],
            return_tensors="pt",
            **({"images": images, **image_processor_kwargs(project)} if images else {}),
        )
        require(encoded["input_ids"].shape[-1] + 192 <= 8192, "Context limit exceeded.")
        audit = {
            "image_hashes": image_hashes,
            "display_labels": display_labels,
            "image_count": len(images),
            "prompt_chars": len(rendered),
            "prompt_digest": digest(rendered),
            "input_ids_digest": digest(encoded["input_ids"].tolist()),
        }
        return encoded, audit
    finally:
        for image in images:
            image.close()


def _generate(model, base_model, processor, data, torch):
    started = time.monotonic()
    input_length = int(data["input_ids"].shape[-1])
    inputs = {
        name: value.to("cuda:0")
        for name, value in data.items()
        if hasattr(value, "to")
    }
    base_model.model.rope_deltas = None
    eos = processor.tokenizer.eos_token_id
    with torch.no_grad():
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
    result = {
        "raw_output": raw,
        "output_tokens": int(len(tail)),
        "elapsed_seconds": time.monotonic() - started,
    }
    del inputs, output_ids, tail
    return result


def _policy_metrics(case_ids, truth_by_id, predictions):
    expected = [truth_by_id[case_id]["change"] for case_id in case_ids]
    predicted = [predictions[case_id] for case_id in case_ids]
    return change_metrics(expected, predicted)


def _paired(case_ids, truth_by_id, before, after):
    counts = collections.Counter()
    changes = []
    for case_id in case_ids:
        truth = truth_by_id[case_id]["change"]
        old, new = before[case_id], after[case_id]
        old_ok, new_ok = old == truth, new == truth
        counts["agree"] += int(old == new)
        counts["both_right"] += int(old_ok and new_ok)
        counts["before_only_right"] += int(old_ok and not new_ok)
        counts["after_only_right"] += int(new_ok and not old_ok)
        counts["both_wrong_agree"] += int(old == new and not old_ok)
        if old != new:
            changes.append({
                "case_id": case_id,
                "before": old,
                "after": new,
                "true_change": truth,
            })
    return {"counts": dict(counts), "changed": changes}


def _choose_donors(public_rows, allowed_cards):
    donors = {}
    for row in public_rows:
        candidates = [
            other for other in public_rows
            if other["patient_uid"] != row["patient_uid"]
            and other["case_id"] in allowed_cards
        ]
        candidates.sort(key=lambda other: digest([row["case_id"], other["case_id"]]))
        if candidates:
            donors[row["case_id"]] = candidates[0]["case_id"]
    return donors


def run(project, run_id, confirm):
    safe_id(run_id)
    require(confirm, "Explicit GPU authorization is required.")
    require(Path(sys.prefix) == ROOT / ".venv-train", "Use the project training environment.")
    config = read_json(project.path("training.json"))
    profile = validate_training_config(project, config, "pilot")
    versions = check_versions(project, config)
    public_rows, private_rows = load_pilot_rows(project, VARIANT)
    val_public = sorted(
        [row for row in public_rows if row["partition"] == "validation"],
        key=lambda row: row["case_id"],
    )
    truth = [row for row in private_rows if row["partition"] == "validation"]
    truth_by_id = {row["case_id"]: row for row in truth}
    require(len(val_public) == len(truth_by_id) == 15, "Expected 15 validation patients.")
    corrected_run = read_json(project.path(f"results/{CORRECTED_RUN}/run.json"))
    require(corrected_run["status"] == "trained_pending_evaluation", "Corrected adapter is not ready.")
    require(
        corrected_run["protocol_digest"]
        == protocol_digest(project, config, "pilot", public_rows, private_rows, versions),
        "Corrected training protocol differs from current source.",
    )
    source_predictions = read_rows(project.path(f"results/{SOURCE_RUN}/predictions.jsonl"))
    source_lookup = {
        (row["condition"], row["case_id"]): row
        for row in source_predictions
        if row["arm"] == "corrected_lora"
    }
    require(len(source_lookup) == 90, "Corrected source matrix is incomplete.")
    image_only = {
        case_id: (parse_prediction(source_lookup["image_only", case_id]["raw_output"]) or {}).get("change")
        for case_id in truth_by_id
    }
    require(all(value in {"new", "resolved", "increased", "decreased", "stable"} for value in image_only.values()),
            "Frozen image-only baseline contains invalid output.")
    interface_predictions = read_rows(project.path(f"results/{INTERFACE_RUN}/predictions.jsonl"))
    interface_lookup = {
        (row["condition"], row["case_id"]): row
        for row in interface_predictions
    }
    structured_3b = {
        case_id: (interface_lookup["structured_hint_complete", case_id]["parsed"] or {}).get("change")
        for case_id in truth_by_id
    }
    adapter_path = project.path(corrected_run["adapter"]["path"])
    adapter_hash = file_hash(adapter_path / "adapter_model.safetensors")
    snapshot = gpu_check(project, 0, expected_uuid=UUID)
    check_gpu_identity_and_inventory(snapshot, config)
    require(not snapshot["pids"] and snapshot["utilization_gpu"] <= 5, "GPU 0 is occupied.")
    output = f"results/{run_id}"
    if project.path(output).exists():
        raise StopExperiment("3C run ID already exists.")
    project.guard(20_000_000)
    project.path(output).mkdir(parents=True, exist_ok=False)
    record = {
        "run_id": run_id,
        "status": "starting",
        "scope": "strict_text_gate_plus_t0_visual_anchor_gate",
        "source_run": SOURCE_RUN,
        "interface_run": INTERFACE_RUN,
        "corrected_adapter": corrected_run["adapter"]["path"],
        "adapter_sha256": adapter_hash,
        "gpu": snapshot,
        "versions": versions,
        "pid": os.getpid(),
        "started_epoch": time.time(),
        "reference_status": "automatic_report_supported_exploratory_not_expert_gold",
        "claim_limit": "same 15 validation patients; gate feasibility diagnostic, not generalization",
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
        torch.manual_seed(int(profile["seed"]))
        require(torch.cuda.device_count() == 1, "Expected exactly one visible GPU.")
        require(
            str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
            == UUID.removeprefix("GPU-"),
            "CUDA UUID mismatch.",
        )
        cfg = dict(config)
        cfg["resources"] = dict(config["resources"])
        cfg["resources"]["process_memory_fraction"] = (
            13 * 2**30 / torch.cuda.get_device_properties(0).total_memory
        )
        processor = AutoProcessor.from_pretrained(config["model_path"], local_files_only=True)
        runtime = _model_runtime(
            project, cfg, profile, output, total_optimizer_steps=75
        )
        model = runtime["model"]
        base_model = model.get_base_model()
        model.gradient_checkpointing_disable()
        model.requires_grad_(False)
        model.eval()
        record["status"] = "running"
        record["stage"] = "base_report_extraction_and_visual_gate"
        project.write_json(f"{output}/run.json", record)

        stage_rows = []

        def check_resources():
            row, temperature = check_gpu_identity_and_inventory(
                snapshot, config, os.getpid()
            )
            used = row["total_mib"] - row["free_mib"]
            record["max_device_used_mib"] = max(
                record.get("max_device_used_mib", 0), used
            )
            record["max_temperature_c"] = max(
                record.get("max_temperature_c", 0), temperature
            )
            record["peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated(0))
            require(
                used < 16384 and row["free_mib"] >= 8192 and temperature < 85,
                "Resource guard.",
            )

        def append_stage(row):
            project.append(f"{output}/stages.jsonl", row)
            stage_rows.append(row)
            check_resources()
            if len(stage_rows) % 10 == 0 or len(stage_rows) == 1:
                record["completed_stage_calls"] = len(stage_rows)
                project.write_json(f"{output}/run.json", record)
                print(
                    f"GATE {len(stage_rows)} stage={row['stage']} "
                    f"case={row['case_id']} gpu={record.get('max_device_used_mib')}MiB",
                    flush=True,
                )

        extraction_stages = {}
        with model.disable_adapter(), torch.no_grad():
            for row in val_public:
                case_id = row["case_id"]
                prompt = extraction_prompt(row["prior_report"])
                require(
                    row["prior_report"] in prompt,
                    "Report extraction did not receive the report.",
                )
                encoded, audit = _encode(
                    project, processor, prompt, [], expected_count=0
                )
                generated = _generate(
                    model, base_model, processor, encoded, torch
                )
                parsed = parse_extraction(generated["raw_output"])
                decision = text_gate(parsed, row["prior_report"])
                stage = {
                    "stage": "report_extraction",
                    "case_id": case_id,
                    "audit": audit,
                    "report_sha256": digest(row["prior_report"]),
                    "raw_output": generated["raw_output"],
                    "parsed": parsed,
                    "elapsed_seconds": generated["elapsed_seconds"],
                    "output_tokens": generated["output_tokens"],
                    "error": None,
                }
                append_stage(stage)
                extraction_stages[case_id] = {
                    "row": row,
                    "card": parsed,
                    "decision": decision,
                }
                del encoded

            allowed_cards = {
                case_id: value
                for case_id, value in extraction_stages.items()
                if value["decision"]["allowed"]
            }
            donors = _choose_donors(val_public, allowed_cards)
            visual_gate_stages = {}
            for row in val_public:
                case_id = row["case_id"]
                entry = extraction_stages[case_id]
                if entry["decision"]["allowed"]:
                    card = entry["card"]
                    for stage_name, image_rows, attached in (
                        ("visual_gate_true_report", [(row, "t0", "T0")], True),
                        ("visual_gate_no_image", [], False),
                    ):
                        prompt = gate_prompt(card, image_attached=attached)
                        encoded, audit = _encode(project, processor, prompt, image_rows)
                        generated = _generate(
                            model, base_model, processor, encoded, torch
                        )
                        parsed_gate = parse_gate(generated["raw_output"])
                        stage = {
                            "stage": stage_name,
                            "case_id": case_id,
                            "audit": audit,
                            "card": card,
                            "raw_output": generated["raw_output"],
                            "parsed": parsed_gate,
                            "elapsed_seconds": generated["elapsed_seconds"],
                            "output_tokens": generated["output_tokens"],
                            "error": None,
                        }
                        append_stage(stage)
                        visual_gate_stages[stage_name, case_id] = stage
                        del encoded

                donor_id = donors.get(case_id)
                if donor_id is not None:
                    donor_card = allowed_cards[donor_id]["card"]
                    prompt = gate_prompt(donor_card, image_attached=True)
                    encoded, audit = _encode(
                        project, processor, prompt, [(row, "t0", "T0")]
                    )
                    generated = _generate(
                        model, base_model, processor, encoded, torch
                    )
                    parsed_gate = parse_gate(generated["raw_output"])
                    stage = {
                        "stage": "visual_gate_wrong_patient_card",
                        "case_id": case_id,
                        "donor_case_id": donor_id,
                        "audit": audit,
                        "card": donor_card,
                        "raw_output": generated["raw_output"],
                        "parsed": parsed_gate,
                        "elapsed_seconds": generated["elapsed_seconds"],
                        "output_tokens": generated["output_tokens"],
                        "error": None,
                    }
                    append_stage(stage)
                    visual_gate_stages["visual_gate_wrong_patient_card", case_id] = stage
                    del encoded

        weights = load_file(
            str(adapter_path / "adapter_model.safetensors"), device="cpu"
        )
        set_peft_model_state_dict(model, weights)
        loaded = get_peft_model_state_dict(model)
        require(
            set(loaded) == set(weights)
            and all(
                torch.equal(loaded[key].detach().cpu(), weights[key].detach().cpu())
                for key in weights
            ),
            "Adapter tensor reload mismatch.",
        )
        record["adapter_tensor_count"] = len(weights)
        del weights, loaded
        record["stage"] = "corrected_adapter_card_solver"
        project.write_json(f"{output}/run.json", record)

        solver_stages = {}
        with torch.no_grad():
            for row in val_public:
                case_id = row["case_id"]
                entry = extraction_stages[case_id]
                if not entry["decision"]["allowed"]:
                    continue
                prompt = solver_prompt(row["interval_days"], entry["card"])
                encoded, audit = _encode(
                    project,
                    processor,
                    prompt,
                    [(row, "t0", "T0"), (row, "t1", "T1")],
                    expected_count=len(row["images_t0"]) + len(row["images_t1"]),
                )
                generated = _generate(
                    model, base_model, processor, encoded, torch
                )
                parsed = parse_prediction(generated["raw_output"])
                stage = {
                    "stage": "corrected_adapter_card_solver",
                    "case_id": case_id,
                    "audit": audit,
                    "card": entry["card"],
                    "raw_output": generated["raw_output"],
                    "parsed": parsed,
                    "elapsed_seconds": generated["elapsed_seconds"],
                    "output_tokens": generated["output_tokens"],
                    "error": None,
                }
                append_stage(stage)
                solver_stages[case_id] = stage
                del encoded

        true_gates = {
            row["case_id"]: row
            for row in stage_rows
            if row["stage"] == "visual_gate_true_report"
        }
        wrong_gates = {
            row["case_id"]: row
            for row in stage_rows
            if row["stage"] == "visual_gate_wrong_patient_card"
        }
        no_image_gates = {
            row["case_id"]: row
            for row in stage_rows
            if row["stage"] == "visual_gate_no_image"
        }
        case_ids = sorted(truth_by_id)

        text_gate_policy = {}
        full_gate_policy = {}
        for case_id in case_ids:
            entry = extraction_stages[case_id]
            if not entry["decision"]["allowed"]:
                text_gate_policy[case_id] = image_only[case_id]
                full_gate_policy[case_id] = image_only[case_id]
                continue
            solver = solver_stages[case_id]["parsed"]
            solver_change = (solver or {}).get("change")
            text_gate_policy[case_id] = solver_change
            visual = true_gates.get(case_id, {}).get("parsed")
            supported = visual is not None and visual["verdict"] == "supported"
            full_gate_policy[case_id] = (
                solver_change if supported else image_only[case_id]
            )

        baseline_conditions = {}
        for condition in (
            "complete",
            "image_only",
            "no_image",
            "latest_only",
            "wrong_patient",
            "time_swap",
        ):
            values = [
                (parse_prediction(source_lookup[condition, case_id]["raw_output"]) or {}).get("change")
                for case_id in case_ids
            ]
            expected = [
                (
                    {
                        "new": "resolved",
                        "resolved": "new",
                        "increased": "decreased",
                        "decreased": "increased",
                        "stable": "stable",
                    }[truth_by_id[case_id]["change"]]
                    if condition == "time_swap"
                    else truth_by_id[case_id]["change"]
                )
                for case_id in case_ids
            ]
            baseline_conditions[condition] = change_metrics(expected, values)

        metrics = {
            "claim_limit": record["claim_limit"],
            "reference_status": record["reference_status"],
            "baseline_metrics": baseline_conditions,
            "structured_prompt_3b": _policy_metrics(
                case_ids, truth_by_id, structured_3b
            ),
            "text_gate_only_policy": _policy_metrics(
                case_ids, truth_by_id, text_gate_policy
            ),
            "full_gate_policy": _policy_metrics(
                case_ids, truth_by_id, full_gate_policy
            ),
            "paired_full_gate_vs_image_only": _paired(
                case_ids, truth_by_id, image_only, full_gate_policy
            ),
            "paired_text_gate_vs_image_only": _paired(
                case_ids, truth_by_id, image_only, text_gate_policy
            ),
            "gate_counts": {
                "extraction_valid_json": sum(
                    extraction_stages[case_id]["card"] is not None
                    for case_id in case_ids
                ),
                "extraction_status": dict(collections.Counter(
                    (
                        extraction_stages[case_id]["card"] or {}
                    ).get("status", "invalid_json")
                    for case_id in case_ids
                )),
                "text_gate_reasons": dict(collections.Counter(
                    extraction_stages[case_id]["decision"]["reason"]
                    for case_id in case_ids
                )),
                "text_gate_allowed": len(allowed_cards),
                "visual_true_total": len(true_gates),
                "visual_true_verdicts": dict(collections.Counter(
                    (row["parsed"] or {}).get("verdict", "invalid_json")
                    for row in true_gates.values()
                )),
                "visual_no_image_verdicts": dict(collections.Counter(
                    (row["parsed"] or {}).get("verdict", "invalid_json")
                    for row in no_image_gates.values()
                )),
                "visual_wrong_patient_total": len(wrong_gates),
                "visual_wrong_patient_verdicts": dict(collections.Counter(
                    (row["parsed"] or {}).get("verdict", "invalid_json")
                    for row in wrong_gates.values()
                )),
                "full_gate_accepted": sum(
                    (
                        (true_gates.get(case_id, {}).get("parsed") or {})
                        .get("verdict")
                        == "supported"
                    )
                    for case_id in case_ids
                ),
            },
            "solver_valid_json": sum(
                row["parsed"] is not None for row in solver_stages.values()
            ),
            "solver_attempted": len(solver_stages),
        }
        if allowed_cards:
            paired_gate = collections.Counter()
            for case_id, donor_id in donors.items():
                true_visual = true_gates.get(case_id, {}).get("parsed")
                wrong_visual = wrong_gates.get(case_id, {}).get("parsed")
                true_ok = true_visual is not None and true_visual["verdict"] == "supported"
                wrong_ok = wrong_visual is not None and wrong_visual["verdict"] == "supported"
                paired_gate["both_accepted"] += int(true_ok and wrong_ok)
                paired_gate["true_only_accepted"] += int(true_ok and not wrong_ok)
                paired_gate["wrong_only_accepted"] += int(not true_ok and wrong_ok)
                paired_gate["neither_accepted"] += int(not true_ok and not wrong_ok)
            metrics["paired_true_vs_wrong_patient_gate"] = dict(paired_gate)

        project.write_json(f"{output}/metrics.json", metrics)
        record.update(
            status="completed",
            completed_stage_calls=len(stage_rows),
            seconds=time.time() - record["started_epoch"],
            completed_epoch=time.time(),
        )
        project.write_json(f"{output}/run.json", record)
        print(json.dumps({
            "image_only": baseline_conditions["image_only"],
            "text_gate_only": metrics["text_gate_only_policy"],
            "full_gate": metrics["full_gate_policy"],
            "gate_counts": metrics["gate_counts"],
            "paired_gate": metrics.get("paired_true_vs_wrong_patient_gate"),
            "paired_policy": metrics["paired_full_gate_vs_image_only"]["counts"],
        }, ensure_ascii=False, indent=2))
        return metrics
    except BaseException as exc:
        record.update(
            status="failed",
            error_type=type(exc).__name__,
            error=str(exc)[:1200],
        )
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
    require(Path.cwd() == ROOT and ROOT.resolve() == ROOT, "Run from project root.")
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
