import csv
import re
from collections import Counter, defaultdict
from datetime import datetime

from . import CHANGES
from .core import StopExperiment, digest, read_rows, read_json


PATTERNS = {
    "new": r"\b(new|newly|appeared)\b",
    "resolved": r"\b(resolved|disappeared|no longer (seen|visible|present))\b",
    "increased": r"\b(increased|enlarged|enlargement|progressed|progression|worsened)\b",
    "decreased": r"\b(decreased|reduced|smaller|regressed|regression|improved)\b",
    "stable": r"\b(stable|unchanged|no significant (interval )?change)\b",
}
COMPARISON = re.compile(r"\b(compared|comparison|prior|previous|interval|since|previously|follow-up|stable|unchanged)\b", re.I)
LESION = re.compile(r"\b(lesion|mass|nodule|focus|infarct|hemorrhage|haemorrhage|hematoma|cyst|meningioma|metastas\w*|tumou?r|abscess|plaque)\b", re.I)


def csv_rows(path, required=()):
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if set(required).difference(reader.fieldnames or []):
            raise StopExperiment("Missing required columns in " + path.name)
        yield from reader


def parse_date(value):
    for pattern in ("%Y-%m-%d", "%Y%m%d"):
        try:
            return datetime.strptime(str(value)[:10] if pattern == "%Y-%m-%d" else str(value), pattern).date()
        except ValueError:
            pass
    return None


def exclusions(project):
    folder = "data/sources/BrainTRACE/cohort/"
    patients = list(csv_rows(project.path(folder + "braintrace_cohort_patients_1778.csv")))
    studies = list(csv_rows(project.path(folder + "braintrace_cohort_studies_7299.csv"), ("study_uid",)))
    if not patients or not studies:
        raise StopExperiment("BrainTRACE exclusion manifests are empty.")
    patient_key = next((name for name in ("patient_uid", "patient_id_anon") if name in patients[0]), None)
    if patient_key is None:
        raise StopExperiment("Unrecognized BrainTRACE patient identifier column.")
    patient_ids = {row[patient_key] for row in patients}
    study_ids = {row["study_uid"] for row in studies}
    if len(patient_ids) != 1778 or len(study_ids) != 7299:
        raise StopExperiment("BrainTRACE cohort size changed; review identifier mapping before selecting patients.")
    return patient_ids, study_ids


def suggested_evidence(report):
    if not COMPARISON.search(report):
        return []
    result = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", report):
        if not LESION.search(sentence):
            continue
        directions = [name for name, pattern in PATTERNS.items() if re.search(pattern, sentence, re.I)]
        if len(directions) == 1:
            result.append({"change": directions[0], "text": sentence.strip()})
    return result


def build_candidates(project):
    excluded_patients, excluded_studies = exclusions(project)
    splits = {}
    patient_splits = defaultdict(set)
    for row in csv_rows(project.path("data/sources/MR-RATE/splits.csv"), ("study_uid", "patient_uid", "split")):
        patient_splits[row["patient_uid"]].add(row["split"])
        splits[row["study_uid"]] = row
    if any(len(values) > 1 for values in patient_splits.values()):
        raise StopExperiment("Upstream split is not patient-disjoint.")
    eligible_counts = Counter(row["patient_uid"] for row in splits.values() if row["split"] == "train")
    index = {}
    metadata = sorted(project.path("data/sources/MR-RATE/metadata").glob("batch*_metadata.csv"))
    reports = sorted(project.path("data/sources/MR-RATE/reports").glob("batch*_reports.csv"))
    if len(metadata) != 28 or len(reports) != 28:
        raise StopExperiment("All 28 metadata/report shards are required to pair cross-batch studies.")
    for shard in metadata:
        for row in csv_rows(shard, ("patient_uid", "study_uid", "series_id", "anon_study_date", "classified_modality", "acquisition_plane")):
            patient, study = row["patient_uid"], row["study_uid"]
            split = splits.get(study, {})
            if split.get("patient_uid") not in (None, patient):
                raise StopExperiment("Metadata and split patient identifiers disagree.")
            if split.get("split") != "train" or eligible_counts[patient] < 2 or patient in excluded_patients or study in excluded_studies:
                continue
            date = parse_date(row["anon_study_date"])
            if date is None:
                continue
            item = index.setdefault(study, {"patient_uid": patient, "date": date, "batch": shard.name.split("_")[0], "series": {}, "study": study})
            if item["date"] != date or item["patient_uid"] != patient:
                raise StopExperiment("Conflicting date/patient within study.")
            modality = row["classified_modality"]
            if modality not in ("FLAIR", "T2w") or row["acquisition_plane"].upper() != "AXIAL":
                continue
            if any(str(row.get(key, "false")).lower() in ("true", "1") for key in ("is_derived", "is_localizer", "is_subtraction")):
                continue
            current = item["series"].get(modality)
            candidate = {"series_id": row["series_id"], "description": row.get("SeriesDescription", ""), "study_description": row.get("StudyDescription", "")}
            if current is None or candidate["series_id"] < current["series_id"]:
                item["series"][modality] = candidate
    for shard in reports:
        for row in csv_rows(shard, ("study_uid", "report", "findings", "impression")):
            if row["study_uid"] in index:
                index[row["study_uid"]]["report"] = row["report"].strip()
    by_patient = defaultdict(list)
    for item in index.values():
        by_patient[item["patient_uid"]].append(item)
    candidates, excluded = [], []
    for patient, studies in sorted(by_patient.items()):
        studies.sort(key=lambda row: (row["date"], row["study"]))
        for position in range(1, len(studies)):
            previous, current = studies[position - 1], studies[position]
            interval = (current["date"] - previous["date"]).days
            if not project.config["interval_days"][0] <= interval <= project.config["interval_days"][1]:
                continue
            modality = next((name for name in ("FLAIR", "T2w") if name in previous["series"] and name in current["series"]), None)
            if not modality or not previous.get("report") or not current.get("report"):
                continue
            evidence = suggested_evidence(current["report"])
            if not evidence:
                continue
            case_id = digest([patient, previous["study"], current["study"]])[:20]
            candidates.append({
                "case_id": case_id, "patient_uid": patient, "study_t0": previous["study"], "study_t1": current["study"],
                "date_t0": previous["date"].isoformat(), "date_t1": current["date"].isoformat(), "interval_days": interval,
                "batch_t0": previous["batch"], "batch_t1": current["batch"], "modality": modality,
                "series_t0": previous["series"][modality]["series_id"], "series_t1": current["series"][modality]["series_id"],
                "sequence_metadata_t0": previous["series"][modality], "sequence_metadata_t1": current["series"][modality],
                "prior_report": previous["report"], "current_report": current["report"], "suggested_evidence": evidence,
                "status": "candidate_only", "other_study_dates": [row["date"].isoformat() for row in studies],
            })
    project.write_rows("data/private/candidates.jsonl", candidates)
    project.write_json("data/private/candidate_summary.json", {"candidates": len(candidates), "accepted": 0, "braintrace_patients_excluded": len(excluded_patients)})
    return {"candidates": len(candidates), "accepted": 0, "next": "Human decisions required, including evidence connecting exact T0 to comparison."}


def review_candidates(project, decisions_path):
    candidates = {row["case_id"]: row for row in read_rows(project.path("data/private/candidates.jsonl"))}
    excluded_patients, excluded_studies = exclusions(project)
    accepted, rejected, seen = [], [], set()
    for decision in read_rows(decisions_path):
        case_id = decision.get("case_id")
        if case_id not in candidates or case_id in seen:
            raise StopExperiment("Unknown or duplicate reviewed case_id.")
        seen.add(case_id)
        candidate = candidates[case_id]
        if decision.get("status") not in ("accepted", "excluded", "uncertain"):
            raise StopExperiment("A review status must be explicitly accepted, excluded or uncertain.")
        if decision["status"] != "accepted":
            rejected.append({"case_id": case_id, "status": decision["status"], "reason": decision.get("reason", "unspecified")})
            continue
        if candidate["patient_uid"] in excluded_patients or any(candidate[key] in excluded_studies for key in ("study_t0", "study_t1")):
            raise StopExperiment("Reviewed candidate overlaps BrainTRACE.")
        for flag in ("comparison_target_verified", "single_lesion_verified", "brain_verified", "sequence_appropriate_verified"):
            if decision.get(flag) is not True:
                raise StopExperiment("Accepted review missing confirmation: " + flag)
        for key in ("finding", "location", "reviewer", "comparison_basis", "t0_evidence", "t1_evidence"):
            if not isinstance(decision.get(key), str) or not decision[key].strip():
                raise StopExperiment("Accepted review missing nonempty field: " + key)
        if decision.get("change") not in CHANGES:
            raise StopExperiment("Invalid reviewed change class.")
        if decision["t0_evidence"] not in candidate["prior_report"] or decision["t1_evidence"] not in candidate["current_report"]:
            raise StopExperiment("Evidence must quote the source reports verbatim.")
        labels = {key: decision[key] for key in ("finding", "location", "change", "t0_evidence", "t1_evidence", "reviewer", "comparison_basis")}
        accepted.append({**candidate, **labels, "status": "accepted", "reference_kind": "report_supported_single_review"})
    existing_path = project.path("data/private/selected_cases.jsonl")
    existing = read_rows(existing_path) if existing_path.exists() else []
    accepted_by_id = {row["case_id"]: row for row in accepted}
    for row in existing:
        new = accepted_by_id.get(row["case_id"])
        if new is None or digest({key: value for key, value in row.items() if key != "partition"}) != digest(new):
            raise StopExperiment("Retain all previously accepted cases in cumulative decisions; do not silently relabel or remove them.")
    selected, used = list(existing), {row["patient_uid"] for row in existing}
    selected_ids = {row["case_id"] for row in existing}
    for change in CHANGES:
        group = sorted((row for row in accepted if row["change"] == change), key=lambda row: row["case_id"])
        for row in group:
            if row["case_id"] in selected_ids:
                continue
            if row["patient_uid"] in used:
                rejected.append({"case_id": row["case_id"], "reason": "one_pair_per_patient"})
                continue
            count = sum(item["change"] == change for item in selected)
            if count >= project.config["target_per_class"]:
                continue
            row["partition"] = "development" if count < project.config["development_per_class"] else "pilot"
            selected.append(row)
            used.add(row["patient_uid"])
    if existing_path.exists():
        if project.path("data/manifests/protocol_freeze.json").exists() and digest(existing) != digest(selected):
            raise StopExperiment("Patient/label selection is frozen; no further edits or additions allowed.")
        by_id = {row["case_id"]: row for row in selected}
        if any(row["case_id"] not in by_id or digest(row) != digest(by_id[row["case_id"]]) for row in existing):
            raise StopExperiment("Accepted cases or their partition changed; retain previous decisions and only append before freeze.")
    project.write_rows("data/private/selected_cases.jsonl", selected, replace=True)
    project.write_rows("data/private/review_exclusions.jsonl", rejected, replace=True)
    project.write_json("data/private/review_provenance.json", {
        "decisions_digest": digest(read_rows(decisions_path)), "independent_review_completed": False,
        "counts": {change: sum(row["change"] == change for row in selected) for change in CHANGES},
    })
    return {"accepted_pairs": len(selected), "development": sum(row["partition"] == "development" for row in selected), "pilot": sum(row["partition"] == "pilot" for row in selected)}


def independent_review(project, path):
    labels = {row["case_id"]: row for row in read_rows(project.path("data/private/selected_cases.jsonl"))}
    rows = read_rows(path)
    if len({row["case_id"] for row in rows}) != len(rows):
        raise StopExperiment("Duplicate independent review.")
    correct = 0
    coverage = set()
    for row in rows:
        source = labels.get(row.get("case_id"))
        if source is None or row.get("change") not in CHANGES or not row.get("reviewer") or row["reviewer"] == source["reviewer"]:
            raise StopExperiment("Independent review requires another reviewer and a valid case/label.")
        correct += int(source["change"] == row["change"])
        coverage.add(source["change"])
    agreement = correct / len(rows) if rows else 0
    result = {"reviewed": len(rows), "initial_change_agreement": agreement, "classes": sorted(coverage),
              "minimum_gate_passed": len(rows) >= 20 and len(coverage) == 5 and agreement >= 0.85}
    project.write_rows("data/private/independent_review.jsonl", rows)
    project.write_json("data/private/independent_review_summary.json", result)
    return result
