import random

from .core import StopExperiment, digest, read_json, read_rows, safe_id
from .evaluation import change_metrics, evaluate, parse_prediction
from .inputs import SYSTEM_PROMPT, QUESTION


def _run_data(project, run_id):
    safe_id(run_id)
    run = read_json(project.path(f"results/{run_id}/run.json"))
    path = project.path(f"results/{run_id}/predictions.jsonl")
    predictions = read_rows(path) if path.exists() else []
    labels = {
        row["case_id"]: row
        for row in read_rows(project.path("data/private/selected_cases.jsonl"))
        if row["case_id"] in set(run["case_ids"])
    }
    if set(labels) != set(run["case_ids"]):
        raise StopExperiment("Comparison labels are missing.")
    metrics = evaluate(predictions, list(labels.values()), run["conditions"])["partitions"][run["partition"]]
    return {
        "run_id": run_id,
        "run": run,
        "predictions": predictions,
        "labels": labels,
        "reviews": run.get("review_snapshot", {}),
        "metrics": metrics,
    }


def _prediction(lookup, case_id, condition):
    row = lookup.get((case_id, condition))
    if not row or row.get("error"):
        return None
    return parse_prediction(row.get("raw_output"))


def _bootstrap_delta(labels, first, second, condition, seed, iterations=4000):
    rng = random.Random(seed)
    lookup_first = {(row["case_id"], row["condition"]): row for row in first["predictions"]}
    lookup_second = {(row["case_id"], row["condition"]): row for row in second["predictions"]}
    values = []
    for _ in range(iterations):
        expected, predicted_first, predicted_second = [], [], []
        case_ids = [rng.choice(sorted(labels)) for _ in labels]
        for case_id in case_ids:
            actual = labels[case_id]["change"]
            expected_value = actual
            if condition == "time_swap":
                expected_value = {"new": "resolved", "resolved": "new", "increased": "decreased", "decreased": "increased", "stable": "stable"}[actual]
            expected.append(expected_value)
            first_value = _prediction(lookup_first, case_id, condition)
            second_value = _prediction(lookup_second, case_id, condition)
            predicted_first.append(first_value["change"] if first_value else None)
            predicted_second.append(second_value["change"] if second_value else None)
        values.append(
            change_metrics(expected, predicted_second)["macro_f1"]
            - change_metrics(expected, predicted_first)["macro_f1"]
        )
    values.sort()
    low = values[int(0.025 * (len(values) - 1))]
    high = values[int(0.975 * (len(values) - 1))]
    return {"low": low, "high": high, "iterations": iterations}


def compare_input_runs(project, comparison_id, run_ids):
    safe_id(comparison_id)
    if len(run_ids) < 2 or len(set(run_ids)) != len(run_ids):
        raise StopExperiment("Input comparison requires at least two unique runs.")
    runs = [_run_data(project, run_id) for run_id in run_ids]
    common_conditions = sorted(set.intersection(*(set(row["run"]["conditions"]) for row in runs)))
    if "complete" not in common_conditions:
        raise StopExperiment("Every compared run must include the complete condition.")
    partitions = {row["run"]["partition"] for row in runs}
    case_sets = {tuple(row["run"]["case_ids"]) for row in runs}
    if len(partitions) != 1 or len(case_sets) != 1:
        raise StopExperiment("Compared runs must use the same partition and case order.")
    labels = runs[0]["labels"]
    fixed = [{
        "model": row["run"]["model"], "backend": row["run"]["backend"],
        "inference": row["run"]["config"]["inference"], "prompts": row["run"].get("prompts"),
        "case_input_digest": row["run"].get("case_input_digest"),
        "review_mode": row["run"].get("review_mode", "human_review"),
        "execution_policy": row["run"]["config"].get("execution_policy"),
    } for row in runs]
    if not fixed[0]["case_input_digest"] or fixed[0]["prompts"] != [SYSTEM_PROMPT, QUESTION] or any(row != fixed[0] for row in fixed[1:]):
        raise StopExperiment("Compared runs must share model, input reports, prompts, backend versions and inference settings.")
    shared_no_image = runs[0]["metrics"].get("no_image")
    if len({row["run"]["render_variant"] for row in runs}) != len(runs):
        raise StopExperiment("Compared runs unexpectedly share a render variant.")
    floor = int(project.config["render"]["review_change_judgeable_floor"])
    summaries = []
    for entry in runs:
        run = entry["run"]
        judgeable = sum(row.get("change_judgeable") == "change_judgeable" for row in entry["reviews"].values())
        auto_mode = run.get("review_mode") == "automatic_unverified"
        resources_ok = run.get("status") == "completed" and run.get("gpu_processes_released") is True and not run.get("cleanup_error_type") and run.get("max_observed_gpu_memory_mib", float("inf")) < project.config["gpu_memory_limit_gib"] * 1024
        summaries.append({
            "run_id": entry["run_id"],
            "variant": run["render_variant"],
            "protocol_digest": run["protocol_digest"],
            "partition": run["partition"],
            "case_count": len(entry["labels"]),
            "change_judgeable": None if auto_mode else judgeable,
            "change_judgeable_rate": None if auto_mode else judgeable / len(entry["labels"]),
            "coverage_gate_passed": None if auto_mode else judgeable >= floor,
            "structural_qc_passed": bool(run.get("auto_qc_digest")) if auto_mode else None,
            "review_mode": "automatic_unverified" if auto_mode else "human_review",
            "coverage_status": "unverified" if auto_mode else "reviewed",
            "auto_qc_required": auto_mode,
            "resource_gate_passed": resources_ok,
            "coverage_counts": {status: sum(review.get("coverage") == status for review in entry["reviews"].values()) for status in ("visible", "not_visible", "uncertain", "unverified")},
            "gpu_uuid": run.get("gpu", {}).get("uuid"),
            "max_observed_gpu_memory_mib": run.get("max_observed_gpu_memory_mib"),
            "total_request_seconds": sum(row.get("elapsed_seconds", 0) for row in entry["predictions"]),
            "input_token_counts": [row.get("input_tokens") for row in entry["predictions"]],
            "image_token_counts": [(row.get("input_budget") or {}).get("visual_tokens") for row in entry["predictions"]],
            "complete_minus_shared_no_image_macro_f1": entry["metrics"]["complete"]["macro_f1"] - shared_no_image["macro_f1"] if shared_no_image else None,
            "conditions": {
                condition: entry["metrics"][condition]
                for condition in common_conditions
                if condition in entry["metrics"]
            },
        })
    baseline = runs[0]
    comparisons = []
    for candidate in runs[1:]:
        row = {
            "baseline_run_id": baseline["run_id"],
            "candidate_run_id": candidate["run_id"],
            "baseline_variant": baseline["run"]["render_variant"],
            "candidate_variant": candidate["run"]["render_variant"],
            "complete_macro_f1_delta": candidate["metrics"]["complete"]["macro_f1"] - baseline["metrics"]["complete"]["macro_f1"],
            "complete_accuracy_delta": candidate["metrics"]["complete"]["accuracy"] - baseline["metrics"]["complete"]["accuracy"],
        }
        row["paired_macro_f1_delta_ci"] = _bootstrap_delta(
            labels, baseline, candidate, "complete", project.config["inference"]["seed"],
        )
        if "time_swap" in common_conditions and "image_only" in common_conditions:
            row["time_swap_inverse_consistency_delta"] = (
                candidate["metrics"]["time_swap"]["inverse_consistency_all_cases"]
                - baseline["metrics"]["time_swap"]["inverse_consistency_all_cases"]
            )
        comparisons.append(row)
    eligible = [row for row in summaries if (row["structural_qc_passed"] if row["review_mode"] == "automatic_unverified" else row["coverage_gate_passed"]) and row["resource_gate_passed"]]
    ranking = sorted(
        eligible,
        key=lambda row: (
            row["conditions"]["complete"]["macro_f1"],
            row["conditions"].get("time_swap", {}).get("inverse_consistency_all_cases", -1),
        ),
        reverse=True,
    )
    conclusive = [
        row for row in comparisons
        if row["complete_macro_f1_delta"] >= 0.10
        and row["paired_macro_f1_delta_ci"]["low"] > 0
        and row["candidate_variant"] in {item["variant"] for item in eligible}
    ]
    payload = {
        "comparison_id": comparison_id,
        "input_runs": run_ids,
        "labels_digest": digest(labels),
        "common_conditions": common_conditions,
        "review_change_judgeable_floor": floor,
        "shared_no_image": {"source_run_id": runs[0]["run_id"], "metrics": shared_no_image},
        "runs": summaries,
        "paired_comparisons": comparisons,
        "ranking": [row["variant"] for row in ranking],
        "conclusive_improvements_over_baseline": [row["candidate_variant"] for row in conclusive],
        "selection_policy": "Exploratory ranking after structural/resource checks; coverage is unverified for automatic runs. No automatic training-protocol freeze.",
        "note": "Development-only report-supported references. Automated checks do not verify lesion visibility or clinical correctness; error cause remains unresolved without such verification.",
    }
    if project.path(f"results/{comparison_id}/run.json").exists() or project.path(f"results/{comparison_id}/comparison.json").exists():
        raise StopExperiment("Comparison output exists; use a fresh comparison ID.")
    project.write_json(f"results/{comparison_id}/comparison.json", payload)
    error_rows = []
    for entry in runs:
        full = evaluate(entry["predictions"], list(entry["labels"].values()), entry["run"]["conditions"])
        for error in full["errors"]:
            review = entry["reviews"].get(error["case_id"], {})
            cause = "undetermined"
            if error["predicted"] is None:
                cause = "missing_or_invalid_output"
            elif review.get("coverage") == "not_visible":
                cause = "lesion_not_visible"
            elif review.get("change_judgeable") == "not_judgeable":
                cause = "change_not_judgeable"
            elif review.get("change_judgeable") == "change_judgeable":
                cause = "classification_error_on_reviewed_judgeable_input"
            error_rows.append({**error, "run_id": entry["run_id"], "variant": entry["run"]["render_variant"], "provisional_error_category": cause})
    project.write_rows(f"results/{comparison_id}/errors.jsonl", error_rows)
    lines = [
        "# MRI input representation comparison", "",
        "Development-only report-supported labels. Invalid or missing outputs remain failures.", "",
        "| Run | Variant | Judgeable | Complete Macro-F1 | Complete accuracy | Time-swap consistency | Peak GPU MiB |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        time_swap = row["conditions"].get("time_swap", {})
        judgeable_text = "unverified" if row["change_judgeable"] is None else f"{row['change_judgeable']}/{row['case_count']}"
        lines.append(
            f"| {row['run_id']} | {row['variant']} | {judgeable_text} | "
            f"{row['conditions']['complete']['macro_f1']:.4f} | {row['conditions']['complete']['accuracy']:.4f} | "
            f"{time_swap.get('inverse_consistency_all_cases', float('nan')):.4f} | "
            f"{row['max_observed_gpu_memory_mib'] or 0} |"
        )
    lines.extend(["", "## Paired differences versus baseline", ""])
    for row in comparisons:
        interval = row["paired_macro_f1_delta_ci"]
        lines.append(
            f"- {row['candidate_variant']} - {row['baseline_variant']}: "
            f"Macro-F1 {row['complete_macro_f1_delta']:+.4f}, "
            f"95% bootstrap [{interval['low']:+.4f}, {interval['high']:+.4f}]."
        )
    lines.extend([
        "",
        f"Ranking after gates: {', '.join(payload['ranking']) or 'none'}.",
        f"Conclusive improvements: {', '.join(payload['conclusive_improvements_over_baseline']) or 'none'}.",
        "",
        payload["note"],
    ])
    target = project.path(f"results/{comparison_id}/summary.md")
    target.parent.mkdir(parents=True, exist_ok=True)
    data = ("\n".join(lines) + "\n").encode()
    project.guard(len(data))
    target.write_bytes(data)
    return {"comparison_id": comparison_id, "ranking": payload["ranking"], "conclusive": payload["conclusive_improvements_over_baseline"]}
