"""Independently audit experiment 3C without publishing report text."""
import collections
import json
import re
from pathlib import Path

from mri_exp import CHANGES
from mri_exp.core import Project, configure_environment, file_hash, read_json, read_rows
from mri_exp.evaluation import change_metrics, parse_prediction
from mri_exp.experiment_3c import (
    GATE_FIELDS,
    INTERFACE_RUN,
    ROOT,
    SOURCE_RUN,
    UUID,
    VARIANT,
    parse_gate,
    text_gate,
)
from mri_exp.pilot_controls import require
from mri_exp.training import load_pilot_rows
from mri_exp.vllm_backend import _gpu_inventory

RUN_ID = "qwen35_gate_3c_v1"
DIRECTORY = "results/" + RUN_ID
PROTECTED = {
    "stage3a_v2/mri_exp/training.py":
        "d57a5f9d799dbd17c78772d2ce2e2252e449c11e32d5622ad6be3c7a929659ad",
    "results/qwen35_validation_3a_v2/predictions.jsonl":
        "ad277fdd9f7a524c05d43617451b07058641d5f7560721b31dba6187e5a82944",
    "checkpoints/qwen35_qlora_3a_v2/adapter/adapter_model.safetensors":
        "3f46228cd6fe11c70c98164af947f2aeed5dc0f3490539e00d0a3708e0ac245f",
}


def diagnose_gate(raw):
    if not isinstance(raw, str):
        return "not_string"
    text = raw.strip()
    if text.startswith("```json\n") and text.endswith("```"):
        text = text[8:-3].strip()
    try:
        def unique_keys(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("duplicate")
                result[key] = value
            return result
        value = json.loads(text, object_pairs_hook=unique_keys)
    except (TypeError, ValueError):
        return "json_decode_error"
    if not isinstance(value, dict):
        return "not_object"
    if set(value) != GATE_FIELDS:
        return "field_set_mismatch"
    if any(not isinstance(item, str) for item in value.values()):
        return "non_string_field"
    if value["verdict"] not in {"supported", "not_supported", "uncertain"}:
        return "invalid_verdict"
    if value["verdict"] == "supported" and (
        not value["visible_finding"].strip()
        or not value["visible_location"].strip()
        or not value["reason"].strip()
    ):
        return "supported_missing_visual_evidence"
    if len(value["reason"].strip()) > 320:
        return "reason_too_long"
    if any(len(value[key].strip()) > 240 for key in ("visible_finding", "visible_location")):
        return "visual_field_too_long"
    if parse_gate(raw) is None:
        return "other_parse_failure"
    return "valid"


def intended_verdict(raw):
    """Recover only the categorical intent, ignoring policy-level length limits."""
    if not isinstance(raw, str):
        return "not_string"
    text = raw.strip()
    if text.startswith("```json\n") and text.endswith("```"):
        text = text[8:-3].strip()
    try:
        value = json.loads(text)
    except (TypeError, ValueError):
        return "json_decode_error"
    if not isinstance(value, dict):
        return "not_object"
    verdict = value.get("verdict")
    if verdict not in {"supported", "not_supported", "uncertain"}:
        return "invalid_verdict"
    return verdict


def main():
    project = Project(ROOT)
    configure_environment(project)
    for path, expected in PROTECTED.items():
        require(file_hash(project.path(path)) == expected, "Protected artifact changed: " + path)
    public, private = load_pilot_rows(project, VARIANT)
    public_rows = sorted(
        [row for row in public if row["partition"] == "validation"],
        key=lambda row: row["case_id"],
    )
    public_by_id = {row["case_id"]: row for row in public_rows}
    truth_rows = [row for row in private if row["partition"] == "validation"]
    truth_by_id = {row["case_id"]: row for row in truth_rows}
    case_ids = sorted(truth_by_id)
    require(len(public_rows) == len(truth_rows) == 15, "Validation cohort mismatch.")

    source = {
        (row["condition"], row["case_id"]): parse_prediction(row["raw_output"])
        for row in read_rows(project.path(f"results/{SOURCE_RUN}/predictions.jsonl"))
        if row["arm"] == "corrected_lora"
    }
    image_only = {case_id: source["image_only", case_id]["change"] for case_id in case_ids}
    stages = read_rows(project.path(f"{DIRECTORY}/stages.jsonl"))
    run = read_json(project.path(f"{DIRECTORY}/run.json"))
    metrics = read_json(project.path(f"{DIRECTORY}/metrics.json"))
    require(len(stages) == 45 and run["completed_stage_calls"] == 45, "Stage matrix incomplete.")

    grouped = collections.defaultdict(dict)
    for row in stages:
        key = row["case_id"]
        require(key not in grouped[row["stage"]], "Duplicate stage/case.")
        grouped[row["stage"]][key] = row
    require(set(grouped["report_extraction"]) == set(case_ids), "Extraction matrix mismatch.")
    require(len(grouped["visual_gate_true_report"]) == 5, "True visual gate count mismatch.")
    require(len(grouped["visual_gate_no_image"]) == 5, "No-image gate count mismatch.")
    require(len(grouped["visual_gate_wrong_patient_card"]) == 15, "Wrong-card matrix mismatch.")
    require(len(grouped["corrected_adapter_card_solver"]) == 5, "Solver matrix mismatch.")

    decisions = {}
    for case_id in case_ids:
        row = grouped["report_extraction"][case_id]
        decision = text_gate(row["parsed"], public_by_id[case_id]["prior_report"])
        decisions[case_id] = decision
    allowed = {case_id for case_id in case_ids if decisions[case_id]["allowed"]}
    require(len(allowed) == 5, "Text gate reconstruction mismatch.")
    require(set(grouped["visual_gate_true_report"]) == allowed, "Visual gate cohort differs.")
    require(set(grouped["corrected_adapter_card_solver"]) == allowed, "Solver cohort differs from text gate.")

    for case_id, row in grouped["visual_gate_no_image"].items():
        require(row["audit"]["image_count"] == 0, "No-image control included an image.")
    for case_id, row in grouped["visual_gate_true_report"].items():
        require(row["audit"]["image_hashes"] == public_by_id[case_id]["sha256s_t0"], "Gate T0 image mismatch.")
    for case_id, row in grouped["visual_gate_wrong_patient_card"].items():
        donor_id = row["donor_case_id"]
        donor = public_by_id[donor_id]
        require(donor["patient_uid"] != public_by_id[case_id]["patient_uid"], "Wrong-card donor is same patient.")
        require(row["audit"]["image_hashes"] == public_by_id[case_id]["sha256s_t0"], "Wrong-card image is not target T0.")

    text_policy, full_policy = {}, {}
    for case_id in case_ids:
        if case_id not in allowed:
            text_policy[case_id] = image_only[case_id]
            full_policy[case_id] = image_only[case_id]
            continue
        solver = grouped["corrected_adapter_card_solver"][case_id]["parsed"]
        text_change = (solver or {}).get("change")
        text_policy[case_id] = text_change
        visual = grouped["visual_gate_true_report"].get(case_id, {}).get("parsed")
        full_policy[case_id] = (
            text_change
            if visual is not None and visual["verdict"] == "supported"
            else image_only[case_id]
        )

    expected = [truth_by_id[case_id]["change"] for case_id in case_ids]
    recomputed_text = change_metrics(expected, [text_policy[case_id] for case_id in case_ids])
    recomputed_full = change_metrics(expected, [full_policy[case_id] for case_id in case_ids])
    require(recomputed_text == metrics["text_gate_only_policy"], "Text policy metric mismatch.")
    require(recomputed_full == metrics["full_gate_policy"], "Full gate metric mismatch.")

    gate_diagnosis = {}
    gate_intended = {}
    for stage in (
        "visual_gate_true_report",
        "visual_gate_no_image",
        "visual_gate_wrong_patient_card",
    ):
        gate_diagnosis[stage] = dict(collections.Counter(
            diagnose_gate(row["raw_output"]) for row in grouped[stage].values()
        ))
        gate_intended[stage] = dict(collections.Counter(
            intended_verdict(row["raw_output"]) for row in grouped[stage].values()
        ))
    true_supported = sum(
        (row["parsed"] or {}).get("verdict") == "supported"
        for row in grouped["visual_gate_true_report"].values()
    )
    require(true_supported == 0, "This audit expects a zero-admission prototype.")

    require(run["status"] == "completed", "Run did not complete.")
    require(run["gpu"]["uuid"] == UUID, "Authorized GPU mismatch.")
    require(run["max_device_used_mib"] < 16384, "Device memory guard exceeded.")
    require(run["max_temperature_c"] < 85, "Temperature guard exceeded.")
    require(not Path("/proc", str(run["pid"])).exists(), "Experiment process still exists.")
    after = _gpu_inventory()
    gpu_after = next(row for row in after if row["uuid"] == UUID)
    require(not gpu_after["pids"], "GPU 0 still has a compute process.")

    verification = {
        "audit_ok": True,
        "stage_calls": len(stages),
        "counts_by_stage": {key: len(value) for key, value in grouped.items()},
        "text_gate_allowed": len(allowed),
        "gate_diagnosis": gate_diagnosis,
        "gate_intended_verdict_before_length_policy": gate_intended,
        "true_gate_supported": true_supported,
        "full_gate_equals_image_only": full_policy == image_only,
        "text_gate_metrics_recomputed": True,
        "full_gate_metrics_recomputed": True,
        "protected_artifacts_unchanged": True,
        "resources": {
            key: run[key]
            for key in (
                "seconds",
                "max_device_used_mib",
                "max_temperature_c",
                "peak_allocated_bytes",
            )
        },
        "gpu_after": gpu_after,
    }
    project.write_json(DIRECTORY + "/verification.json", verification)
    print(json.dumps(verification, ensure_ascii=False, indent=2))
    print("PROJECT_GUARD", project.guard())


if __name__ == "__main__":
    main()
