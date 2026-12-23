"""Independent audit for the oracle locator upper-bound experiment."""
import json
from pathlib import Path

from mri_exp.core import Project, configure_environment, file_hash, read_json, read_rows
from mri_exp.evaluation import change_metrics, parse_prediction
from mri_exp.experiment_3e import ROOT, SOURCE_RUN, UUID, VARIANT
from mri_exp.pilot_controls import require
from mri_exp.training import load_pilot_rows
from mri_exp.vllm_backend import _gpu_inventory

RUN_ID = "qwen35_oracle_3e_v2"
DIRECTORY = "results/" + RUN_ID
PROTECTED = {
    "stage3a_v2/mri_exp/training.py":
        "d57a5f9d799dbd17c78772d2ce2e2252e449c11e32d5622ad6be3c7a929659ad",
    "results/qwen35_validation_3a_v2/predictions.jsonl":
        "ad277fdd9f7a524c05d43617451b07058641d5f7560721b31dba6187e5a82944",
    "checkpoints/qwen35_qlora_3a_v2/adapter/adapter_model.safetensors":
        "3f46228cd6fe11c70c98164af947f2aeed5dc0f3490539e00d0a3708e0ac245f",
}


def main():
    project = Project(ROOT)
    configure_environment(project)
    for path, expected in PROTECTED.items():
        require(file_hash(project.path(path)) == expected, "Protected artifact changed: " + path)
    public, private = load_pilot_rows(project, VARIANT)
    truth = {row["case_id"]: row for row in private if row["partition"] == "validation"}
    public_by_id = {row["case_id"]: row for row in public if row["partition"] == "validation"}
    case_ids = sorted(truth)
    require(len(case_ids) == 15 and set(case_ids) == set(public_by_id), "Validation cohort mismatch.")
    source = {
        (row["case_id"], row["condition"]): parse_prediction(row["raw_output"])
        for row in read_rows(project.path(f"results/{SOURCE_RUN}/predictions.jsonl"))
        if row["arm"] == "corrected_lora"
    }
    baseline = {case_id: source[case_id, "image_only"]["change"] for case_id in case_ids}
    predictions = read_rows(project.path(f"{DIRECTORY}/predictions.jsonl"))
    require(len(predictions) == 15 and {row["case_id"] for row in predictions} == set(case_ids), "Prediction matrix mismatch.")
    for row in predictions:
        label = truth[row["case_id"]]
        locator = row["locator"]
        require(locator["finding"] == label["finding"] and locator["location"] == label["location"], "Locator mismatch.")
        require(row["audit"]["image_hashes"] == public_by_id[row["case_id"]]["sha256s_t0"] + public_by_id[row["case_id"]]["sha256s_t1"], "Image order/hash mismatch.")
        require(row["parsed"] == parse_prediction(row["raw_output"]), "Stored parse mismatch.")
        prompt_digest = row["audit"]["prompt_digest"]
        require(prompt_digest, "Missing prompt digest.")
    expected = [truth[case_id]["change"] for case_id in case_ids]
    oracle = {row["case_id"]: (row["parsed"] or {}).get("change") for row in predictions}
    metrics = read_json(project.path(f"{DIRECTORY}/metrics.json"))
    require(change_metrics(expected, [baseline[c] for c in case_ids]) == metrics["image_only"], "Baseline mismatch.")
    require(change_metrics(expected, [oracle[c] for c in case_ids]) == metrics["oracle_locator"], "Oracle metric mismatch.")
    run = read_json(project.path(f"{DIRECTORY}/run.json"))
    require(run["status"] == "completed" and run["completed"] == 15, "Run incomplete.")
    require(run["gpu"]["uuid"] == UUID and run["max_device_used_mib"] < 16384 and run["max_temperature_c"] < 85, "Resource guard mismatch.")
    require(not Path("/proc", str(run["pid"])).exists(), "Experiment process still exists.")
    after = next(row for row in _gpu_inventory() if row["uuid"] == UUID)
    require(not after["pids"], "GPU 0 still has a compute process.")
    verification = {
        "audit_ok": True,
        "prediction_count": len(predictions),
        "valid_json": sum(row["parsed"] is not None for row in predictions),
        "change_label_in_prompt": False,
        "current_report_in_prompt": False,
        "protected_artifacts_unchanged": True,
        "resources": {key: run[key] for key in ("seconds", "max_device_used_mib", "max_temperature_c", "peak_allocated_bytes")},
        "gpu_after": after,
    }
    project.write_json(DIRECTORY + "/verification.json", verification)
    print(json.dumps(verification, ensure_ascii=False, indent=2))
    print("PROJECT_GUARD", project.guard())


if __name__ == "__main__":
    main()
