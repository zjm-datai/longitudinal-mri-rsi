import json
import re
from collections import Counter

from . import CHANGES, CONDITIONS, INVERSE
from .core import StopExperiment, read_rows


def parse_prediction(raw):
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
    except (ValueError, TypeError):
        return None
    if not isinstance(value, dict) or set(value) != {"finding", "location", "change"}:
        return None
    if any(not isinstance(value[key], str) or not value[key].strip() for key in value):
        return None
    if value["change"].strip().lower() not in CHANGES:
        return None
    return {key: content.strip().lower() if key == "change" else content.strip() for key, content in value.items()}


def change_metrics(expected, predicted):
    if len(expected) != len(predicted) or any(item not in CHANGES for item in expected):
        raise StopExperiment("Metric input length or ground-truth labels invalid.")
    matrix = {actual: {guess: 0 for guess in (*CHANGES, "invalid_or_missing")} for actual in CHANGES}
    for actual, guess in zip(expected, predicted):
        matrix[actual][guess if guess in CHANGES else "invalid_or_missing"] += 1
    recalls, scores, supports = {}, {}, {}
    for change in CHANGES:
        supports[change] = sum(matrix[change].values())
        true = matrix[change][change]
        false_positive = sum(matrix[other][change] for other in CHANGES if other != change)
        false_negative = supports[change] - true
        recalls[change] = true / supports[change] if supports[change] else None
        scores[change] = 2 * true / (2 * true + false_positive + false_negative) if 2 * true + false_positive + false_negative else 0
    present = [value for value in recalls.values() if value is not None]
    correct = sum(matrix[label][label] for label in CHANGES)
    return {"n": len(expected), "correct": correct, "accuracy": correct / len(expected) if expected else None,
            "macro_f1": sum(scores.values()) / 5, "macro_f1_fixed_classes": 5,
            "balanced_accuracy": sum(present) / len(present) if present else None,
            "all_five_classes_present": len(present) == 5, "class_support": supports,
            "per_class_recall": recalls, "confusion_matrix": matrix}


def evaluate(predictions, labels, conditions=CONDITIONS):
    truth = {row["case_id"]: row for row in labels}
    if len(truth) != len(labels):
        raise StopExperiment("Duplicate label case IDs.")
    lookup = {}
    for row in predictions:
        key = (row["case_id"], row["condition"])
        if key in lookup or key[0] not in truth or key[1] not in conditions:
            raise StopExperiment("Duplicate, unexpected case, or unknown condition in predictions.")
        lookup[key] = row
    partitions = sorted({row["partition"] for row in labels})
    summary = {}
    errors = []
    for partition in partitions:
        cases = sorted((row for row in labels if row["partition"] == partition), key=lambda row: row["case_id"])
        result = {}
        for condition in conditions:
            expected, predicted, exact_finding, exact_location = [], [], 0, 0
            delivered, valid = 0, 0
            for label in cases:
                expected_label = INVERSE[label["change"]] if condition == "time_swap" else label["change"]
                row = lookup.get((label["case_id"], condition))
                parsed = parse_prediction(row.get("raw_output")) if row and not row.get("error") else None
                delivered += int(row is not None)
                valid += int(parsed is not None)
                guess = parsed["change"] if parsed else None
                expected.append(expected_label)
                predicted.append(guess)
                if parsed:
                    norm = lambda text: re.sub(r"\W+", " ", text.lower()).strip()
                    exact_finding += int(norm(parsed["finding"]) == norm(label["finding"]))
                    exact_location += int(norm(parsed["location"]) == norm(label["location"]))
                if guess != expected_label:
                    errors.append({"case_id": label["case_id"], "partition": partition, "condition": condition, "expected": expected_label,
                                   "predicted": guess, "error": row.get("error") if row else "missing_prediction"})
            metrics = change_metrics(expected, predicted)
            metrics.update({"delivered": delivered, "missing": len(cases) - delivered, "valid_json_rate": valid / len(cases),
                            "finding_exact_rate": exact_finding / len(cases), "location_exact_rate": exact_location / len(cases),
                            "semantic_finding_location_review": "not_performed", "interpretation": "input_sensitivity_only" if condition == "wrong_patient" else "report_supported_reference"})
            result[condition] = metrics
        for condition in ("latest_only", "no_image", "wrong_patient"):
            if "complete" in result and condition in result:
                result[condition]["complete_minus_condition_macro_f1"] = result["complete"]["macro_f1"] - result[condition]["macro_f1"]
        consistent = joint_correct = 0
        for label in cases:
            normal = lookup.get((label["case_id"], "image_only"), {})
            reverse = lookup.get((label["case_id"], "time_swap"), {})
            normal = parse_prediction(normal.get("raw_output")) if not normal.get("error") else None
            reverse = parse_prediction(reverse.get("raw_output")) if not reverse.get("error") else None
            if normal and reverse:
                consistent += int(INVERSE[normal["change"]] == reverse["change"])
                joint_correct += int(normal["change"] == label["change"] and reverse["change"] == INVERSE[label["change"]])
        if "time_swap" in result and "image_only" in result:
            result["time_swap"].update({"inverse_consistency_all_cases": consistent / len(cases), "both_directions_correct": joint_correct / len(cases)})
        summary[partition] = result
    return {"partitions": summary, "errors": errors, "note": "Missing/invalid outputs count as failures; wrong-patient has no counterfactual clinical ground truth."}
