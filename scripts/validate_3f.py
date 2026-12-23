"""Independent audit for the 12-case representation study."""
import json
from pathlib import Path

from mri_exp.core import Project, configure_environment, file_hash, read_json, read_rows
from mri_exp.evaluation import parse_prediction
from mri_exp.experiment_3f import ROOT, UUID, VARIANTS
from mri_exp.pilot_controls import require
from mri_exp.vllm_backend import _gpu_inventory

RUN_ID = "qwen35_representation_3f_v2"
DIRECTORY = "results/" + RUN_ID
PROTECTED = {
    "stage3a_v2/mri_exp/training.py": "d57a5f9d799dbd17c78772d2ce2e2252e449c11e32d5622ad6be3c7a929659ad",
    "results/qwen35_validation_3a_v2/predictions.jsonl": "ad277fdd9f7a524c05d43617451b07058641d5f7560721b31dba6187e5a82944",
    "checkpoints/qwen35_qlora_3a_v2/adapter/adapter_model.safetensors": "3f46228cd6fe11c70c98164af947f2aeed5dc0f3490539e00d0a3708e0ac245f",
}


def main():
    project = Project(ROOT); configure_environment(project)
    for path, expected in PROTECTED.items():
        require(file_hash(project.path(path)) == expected, "Protected artifact changed: " + path)
    private = {row["case_id"]: row for row in read_rows(project.path("data/private/selected_cases.jsonl")) if row["partition"] == "development"}
    require(len(private) == 12, "Development cohort mismatch.")
    predictions = read_rows(project.path(f"{DIRECTORY}/predictions.jsonl"))
    expected_keys = {(variant, condition, case_id) for variant in VARIANTS for condition in ("image_only", "oracle_locator") for case_id in private}
    actual_keys = {(row["variant"], row["condition"], row["case_id"]) for row in predictions}
    require(len(predictions) == 72 and actual_keys == expected_keys, "Prediction matrix incomplete.")
    for row in predictions:
        require(row["parsed"] == parse_prediction(row["raw_output"]), "Stored parse mismatch.")
        if row["condition"] == "oracle_locator":
            locator = row["locator"]
            require(locator["finding"] == private[row["case_id"]]["finding"], "Finding locator mismatch.")
            require(locator["location"] == private[row["case_id"]]["location"], "Location locator mismatch.")
    run = read_json(project.path(f"{DIRECTORY}/run.json"))
    require(run["status"] == "completed" and run["completed"] == 72, "Run incomplete.")
    require(run["gpu"]["uuid"] == UUID and run["max_device_used_mib"] < 16384 and run["max_temperature_c"] < 85, "Resource guard mismatch.")
    require(not Path("/proc", str(run["pid"])).exists(), "Experiment process still exists.")
    after = next(row for row in _gpu_inventory() if row["uuid"] == UUID); require(not after["pids"], "GPU 0 still has a compute process.")
    verification = {"audit_ok": True, "prediction_count": len(predictions), "valid_json": sum(row["parsed"] is not None for row in predictions), "variants": VARIANTS, "conditions": ["image_only", "oracle_locator"], "protected_artifacts_unchanged": True, "resources": {key: run[key] for key in ("seconds", "max_device_used_mib", "max_temperature_c", "peak_allocated_bytes")}, "gpu_after": after}
    project.write_json(DIRECTORY + "/verification.json", verification); print(json.dumps(verification, ensure_ascii=False, indent=2)); print("PROJECT_GUARD", project.guard())


if __name__ == "__main__": main()
