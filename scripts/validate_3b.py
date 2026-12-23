"""Independently audit experiment 3B outputs and publish an aggregate receipt."""
import json
import re
from collections import Counter
from pathlib import Path

from mri_exp import CONDITIONS, INVERSE
from mri_exp.core import Project, configure_environment, file_hash, read_json, read_rows
from mri_exp.evaluation import change_metrics, parse_prediction
from mri_exp.experiment_3b import (
    CORRECTED_RUN,
    NEW_CONDITIONS,
    ROOT,
    SOURCE_RUN,
    UUID,
    VARIANT,
    _clean,
)
from mri_exp.pilot_controls import require
from mri_exp.training import load_pilot_rows
from mri_exp.vllm_backend import _gpu_inventory

RUN_ID = "qwen35_report_interface_3b_v1"
DIRECTORY = "results/" + RUN_ID
PROTECTED = {
    "stage3a_v2/mri_exp/training.py":
        "d57a5f9d799dbd17c78772d2ce2e2252e449c11e32d5622ad6be3c7a929659ad",
    "results/qwen35_validation_3a_v2/predictions.jsonl":
        "ad277fdd9f7a524c05d43617451b07058641d5f7560721b31dba6187e5a82944",
    "checkpoints/qwen35_qlora_3a_v2/adapter/adapter_model.safetensors":
        "3f46228cd6fe11c70c98164af947f2aeed5dc0f3490539e00d0a3708e0ac245f",
}
CHANGE_TERMS = re.compile(
    r"\b(new|resolved|increased|decreased|stable|unchanged|improved|worsened)\b",
    re.IGNORECASE,
)


def main():
    project = Project(ROOT)
    configure_environment(project)
    for path, expected in PROTECTED.items():
        require(file_hash(project.path(path)) == expected, "Protected artifact changed: " + path)

    public, private = load_pilot_rows(project, VARIANT)
    public_by_id = {
        row["case_id"]: row for row in public if row["partition"] == "validation"
    }
    truth = [row for row in private if row["partition"] == "validation"]
    truth_by_id = {row["case_id"]: row for row in truth}
    require(len(public_by_id) == len(truth_by_id) == 15, "Validation cohort mismatch.")

    source = read_rows(project.path(f"results/{SOURCE_RUN}/predictions.jsonl"))
    old = {
        (row["condition"], row["case_id"]): parse_prediction(row["raw_output"])
        for row in source
        if row["arm"] == "corrected_lora"
    }
    require(len(old) == 90, "Corrected source matrix is incomplete.")

    run = read_json(project.path(f"{DIRECTORY}/run.json"))
    metrics = read_json(project.path(f"{DIRECTORY}/metrics.json"))
    predictions = read_rows(project.path(f"{DIRECTORY}/predictions.jsonl"))
    expected_keys = {
        (condition, case_id)
        for condition in NEW_CONDITIONS
        for case_id in public_by_id
    }
    actual_keys = {
        (row["condition"], row["case_id"]) for row in predictions
    }
    require(len(predictions) == 60 and actual_keys == expected_keys, "Incomplete or duplicate prediction matrix.")

    recomputed = {}
    hint_change_terms = []
    for condition in NEW_CONDITIONS:
        rows = [row for row in predictions if row["condition"] == condition]
        condition_rows = {row["case_id"]: row for row in rows}
        expected = [truth_by_id[case_id]["change"] for case_id in sorted(truth_by_id)]
        predicted = [
            (condition_rows[case_id]["parsed"] or {}).get("change")
            for case_id in sorted(truth_by_id)
        ]
        recomputed[condition] = change_metrics(expected, predicted)
        require(recomputed[condition] == metrics["new_metrics"][condition], "Metric recomputation mismatch.")
        for row in rows:
            require(row["parsed"] == parse_prediction(row["raw_output"]), "Stored parse mismatch.")
            require(row["error"] is None, "Recorded prediction error.")
            case_id = row["case_id"]
            audit = row["audit"]
            public_row = public_by_id[case_id]
            expected_images = public_row["images_t0"] + public_row["images_t1"]
            expected_hashes = public_row["sha256s_t0"] + public_row["sha256s_t1"]
            if condition == "structured_hint_wrong_patient":
                donor_id = audit["donor_case_id"]
                donor = public_by_id[donor_id]
                require(donor["patient_uid"] != public_row["patient_uid"], "Wrong-patient donor is the same patient.")
                require(donor["modality"] == public_row["modality"], "Wrong-patient modality differs.")
                require(audit["image_hashes"][: len(public_row["sha256s_t0"])] == public_row["sha256s_t0"], "Wrong-patient T0 changed.")
                require(audit["image_hashes"][len(public_row["sha256s_t0"]):] == donor["sha256s_t1"], "Wrong-patient T1 is not the donor T1.")
                require(audit["full_report_included"] is False, "Structured wrong-patient included raw report.")
            else:
                require(audit["image_hashes"] == expected_hashes, "Case image identity/order changed.")
                expected_report_flag = condition in (
                    "guarded_report_complete",
                    "image_first_verification",
                )
                require(audit["full_report_included"] is expected_report_flag, "Report inclusion flag mismatch.")

            if condition in (
                "structured_hint_complete",
                "structured_hint_wrong_patient",
            ):
                prior = old["no_image", case_id]
                expected_hint = {
                    "finding": _clean(prior["finding"]),
                    "location": _clean(prior["location"]),
                }
                require(audit["structured_hint"] == expected_hint, "Structured hint differs from frozen no-image output.")
                text = audit["structured_hint"]["finding"] + " " + audit["structured_hint"]["location"]
                if CHANGE_TERMS.search(text):
                    hint_change_terms.append(
                        {"case_id": case_id, "condition": condition}
                    )
            if condition == "image_first_verification":
                prior = old["image_only", case_id]
                expected_candidate = {
                    "finding": _clean(prior["finding"]),
                    "location": _clean(prior["location"]),
                    "change": prior["change"],
                }
                require(audit["image_first_candidate"] == expected_candidate, "Verification candidate differs from frozen image-only output.")

    changed_on_wrong = []
    for case_id in sorted(public_by_id):
        real = next(
            row["parsed"]["change"]
            for row in predictions
            if row["case_id"] == case_id
            and row["condition"] == "structured_hint_complete"
        )
        wrong = next(
            row["parsed"]["change"]
            for row in predictions
            if row["case_id"] == case_id
            and row["condition"] == "structured_hint_wrong_patient"
        )
        if real != wrong:
            changed_on_wrong.append(case_id)
    require(len(changed_on_wrong) == metrics["wrong_patient_sensitivity"]["changed"].__len__(), "Sensitivity count mismatch.")

    require(run["status"] == "completed" and run["completed"] == 60, "Run did not complete.")
    require(run["gpu"]["uuid"] == UUID, "Authorized GPU mismatch.")
    require(run["max_device_used_mib"] < 16384, "Device memory guard exceeded.")
    require(run["max_temperature_c"] < 85, "Temperature guard exceeded.")
    require(run["peak_allocated_bytes"] < 13 * 2**30, "Allocator ceiling exceeded.")
    require(not Path("/proc", str(run["pid"])).exists(), "Experiment process still exists.")
    after = _gpu_inventory()
    require(
        not next(row for row in after if row["uuid"] == UUID)["pids"],
        "GPU 0 still has a compute process.",
    )

    verification = {
        "audit_ok": True,
        "prediction_count": len(predictions),
        "unique_requests": len(actual_keys),
        "valid_json": sum(row["parsed"] is not None for row in predictions),
        "conditions": dict(Counter(row["condition"] for row in predictions)),
        "metrics_recomputed": True,
        "wrong_patient_prediction_changes": len(changed_on_wrong),
        "structured_hint_change_terms": hint_change_terms,
        "protected_artifacts_unchanged": True,
        "resources": {
            key: run[key]
            for key in (
                "seconds",
                "inference_seconds",
                "max_device_used_mib",
                "max_temperature_c",
                "peak_allocated_bytes",
            )
        },
        "gpu_after": next(row for row in after if row["uuid"] == UUID),
    }
    project.write_json(DIRECTORY + "/verification.json", verification)
    print(json.dumps(verification, ensure_ascii=False, indent=2))
    print("PROJECT_GUARD", project.guard())


if __name__ == "__main__":
    main()
