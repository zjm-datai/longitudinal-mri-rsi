import hashlib
import csv
import json
import os
import random
import re
import stat
import threading
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import PurePosixPath

from . import CHANGES
from .core import Project, StopExperiment, digest, file_hash, read_json, read_rows, safe_id
from .inputs import PUBLIC_FIELDS
from .labels import LESION
from .shortlist import evaluate_candidate
from .network import download, resolve_url, tree
from .render import (
    _shared_window,
    load_volume,
    render_timepoint,
    render_variant_digest,
    runtime_project,
    variant_settings,
)


HARD_REPORT_FLAGS = {
    "mixed_or_unclear_direction", "comparison_cue_missing", "prior_lesion_missing",
    "negated_change_phrase", "explicitly_multifocal", "not_clearly_single_lesion",
    "non_parenchymal_target", "non_focal_or_postoperative_target",
}
CLASS_PRIORITY = {"resolved": 0, "new": 1, "increased": 2, "decreased": 3, "stable": 4}


class TrainingProject(Project):
    """Project with separate, cumulative accounting for the QLoRA training-data phase."""

    def __init__(self, root, training_config, base_config=None):
        super().__init__(root, config=base_config)
        self._state_lock = threading.RLock()
        data = training_config["data"]
        self.download_limit = int(data["transfer_limit_bytes"])
        self.disk_limit = min(int(data["storage_limit_bytes"]), 20_000_000_000)
        self.min_free = max(int(self.config["min_free_disk_bytes"]), 50_000_000_000)
        if self.download_limit <= self.accounting()["observed_bytes"]:
            raise StopExperiment("Training download limit must exceed already observed transfers.")

    def accounting(self):
        path = self.path("state/training-downloads.json")
        if not path.exists():
            prior = super().accounting()
            state = {
                "charged_bytes": int(prior["observed_bytes"]),
                "observed_bytes": int(prior["observed_bytes"]),
                "prior_project_observed_bytes": int(prior["observed_bytes"]),
                "attempts": [],
            }
            self.write_json("state/training-downloads.json", state)
            return state
        return read_json(path)

    def reserve_download(self, label, size):
        with self._state_lock:
            state = self.accounting()
            if size < 0 or state["charged_bytes"] + size > self.download_limit:
                raise StopExperiment("Training cumulative transfer budget exhausted.")
            state["charged_bytes"] += size
            state["attempts"].append({
                "label": label,
                "reserved_bytes": size,
                "observed_bytes": 0,
                "complete": False,
            })
            self.write_json("state/training-downloads.json", state)
            return len(state["attempts"]) - 1

    def finish_download(self, index, observed, complete):
        with self._state_lock:
            state = self.accounting()
            attempt = state["attempts"][index]
            state["observed_bytes"] += observed - attempt["observed_bytes"]
            attempt["observed_bytes"] = observed
            attempt["complete"] = complete
            state["charged_bytes"] -= attempt["reserved_bytes"] - observed
            attempt["reserved_bytes"] = observed
            self.write_json("state/training-downloads.json", state)


def _sentence_with(report, pattern):
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", report):
        if pattern.search(sentence):
            return sentence.strip()
    return None


def clean_report_pool(project):
    existing = read_rows(project.path("data/private/selected_cases.jsonl"))
    used_patients = {row["patient_uid"] for row in existing}
    used_cases = {row["case_id"] for row in existing}
    clean = []
    for raw in read_rows(project.path("data/private/candidates.jsonl")):
        row = evaluate_candidate(raw)
        if row["shortlist_change"] not in CHANGES:
            continue
        if set(row["shortlist_flags"]).intersection(HARD_REPORT_FLAGS):
            continue
        if row["patient_uid"] in used_patients or row["case_id"] in used_cases:
            continue
        if not row.get("shortlist_finding") or not row.get("shortlist_evidence"):
            continue
        clean.append(row)
    return clean


def selected_record(row, partition):
    evidence = row["shortlist_evidence"]
    if len(evidence) != 1 or evidence[0] not in row["current_report"]:
        raise StopExperiment("Selected report evidence is not verbatim.")
    t0_evidence = _sentence_with(row["prior_report"], LESION)
    if not t0_evidence or t0_evidence not in row["prior_report"]:
        raise StopExperiment("Selected prior report lacks the supporting lesion sentence.")
    location = row.get("shortlist_location") or "unspecified in report"
    return {
        "case_id": row["case_id"],
        "patient_uid": row["patient_uid"],
        "study_t0": row["study_t0"],
        "study_t1": row["study_t1"],
        "date_t0": row["date_t0"],
        "date_t1": row["date_t1"],
        "interval_days": row["interval_days"],
        "modality": row["modality"],
        "series_t0": row["series_t0"],
        "series_t1": row["series_t1"],
        "sequence_metadata_t0": row["sequence_metadata_t0"],
        "sequence_metadata_t1": row["sequence_metadata_t1"],
        "batch_t0": row["batch_t0"],
        "batch_t1": row["batch_t1"],
        "prior_report": row["prior_report"],
        "current_report": row["current_report"],
        "finding": row["shortlist_finding"],
        "location": location,
        "change": row["shortlist_change"],
        "t0_evidence": t0_evidence,
        "t1_evidence": evidence[0],
        "comparison_basis": "automatic report-level comparison cue; exact T0 linkage unverified",
        "reviewer": "automatic_report_evidence_unverified",
        "reference_kind": "automatic_report_supported_exploratory",
        "partition": partition,
        "status": "selected_for_automatic_training_pilot",
    }


def select_training_candidates(project, config):
    data = config["data"]
    target = int(data["target_pairs"])
    if target != 100 or data.get("one_pair_per_patient") is not True:
        raise StopExperiment("Training pilot requires the frozen 100-pair patient-disjoint selection.")
    pool = clean_report_pool(project)
    by_patient = defaultdict(list)
    for row in pool:
        by_patient[row["patient_uid"]].append(row)
    chosen_by_patient = []
    for patient, rows in by_patient.items():
        rows.sort(key=lambda row: (
            CLASS_PRIORITY[row["shortlist_change"]],
            row["shortlist_flags"],
            row["modality"] != "FLAIR",
            -float(row["shortlist_score"]),
            row["case_id"],
        ))
        chosen_by_patient.append(rows[0])
    rare = sorted(
        (row for row in chosen_by_patient if row["shortlist_change"] != "stable"),
        key=lambda row: (CLASS_PRIORITY[row["shortlist_change"]], -float(row["shortlist_score"]), row["case_id"]),
    )
    stable = sorted(
        (row for row in chosen_by_patient if row["shortlist_change"] == "stable"),
        key=lambda row: (row["modality"] != "FLAIR", -float(row["shortlist_score"]), row["case_id"]),
    )
    selected = rare[:target]
    selected.extend(stable[:target - len(selected)])
    selected = selected[:target]
    if len(selected) != target or len({row["patient_uid"] for row in selected}) != target:
        raise StopExperiment(
            f"Insufficient patient-disjoint automatic report candidates: only {len(selected)} of {target}."
        )
    if {row["shortlist_change"] for row in selected} != set(CHANGES):
        raise StopExperiment("Selected training candidates do not cover all five change classes.")

    fractions = data["partition_fraction"]
    if set(fractions) != {"train", "validation", "test"} or abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise StopExperiment("Training partition fractions are invalid.")
    partition_names = ("train", "validation", "test")
    grouped = defaultdict(list)
    for row in selected:
        grouped[row["shortlist_change"]].append(row)
    seed = int(data["seed"])
    assigned = {name: [] for name in partition_names}
    quota_receipt, ordered_rows = {}, {}
    for change in CHANGES:
        rows = grouped[change]
        rows.sort(key=lambda row: digest([seed, "partition", row["case_id"]]))
        ordered_rows[change] = rows
        raw = {name: len(rows) * float(fractions[name]) for name in partition_names}
        quota = {name: int(raw[name]) for name in partition_names}
        remaining = len(rows) - sum(quota.values())
        order = sorted(partition_names, key=lambda name: (-(raw[name] - quota[name]), partition_names.index(name)))
        for name in order[:remaining]:
            quota[name] += 1
        if len(rows) >= 3:
            for name in ("validation", "test"):
                if quota[name] == 0:
                    donor = max(("train", "validation", "test"), key=lambda item: quota[item])
                    if quota[donor] <= 1:
                        raise StopExperiment("Cannot allocate rare classes across all three patient partitions.")
                    quota[donor] -= 1
                    quota[name] += 1
        quota_receipt[change] = quota

    target_totals = {name: int(target * float(fractions[name])) for name in partition_names}
    target_remaining = target - sum(target_totals.values())
    target_order = sorted(
        partition_names,
        key=lambda name: (-(target * float(fractions[name]) - target_totals[name]), partition_names.index(name)),
    )
    for name in target_order[:target_remaining]:
        target_totals[name] += 1
    actual_totals = {
        name: sum(quota_receipt[change][name] for change in CHANGES)
        for name in partition_names
    }
    while actual_totals != target_totals:
        recipient = max(partition_names, key=lambda name: target_totals[name] - actual_totals[name])
        donor = max(partition_names, key=lambda name: actual_totals[name] - target_totals[name])
        if target_totals[recipient] - actual_totals[recipient] <= 0 or actual_totals[donor] - target_totals[donor] <= 0:
            raise StopExperiment("Training partition totals cannot be reconciled with class coverage.")
        movable = [change for change in CHANGES if quota_receipt[change][donor] > 1]
        if not movable:
            raise StopExperiment("No class has spare cases for partition balancing.")
        change = max(movable, key=lambda item: quota_receipt[item][donor])
        quota_receipt[change][donor] -= 1
        quota_receipt[change][recipient] += 1
        actual_totals[donor] -= 1
        actual_totals[recipient] += 1

    for change in CHANGES:
        rows = ordered_rows[change]
        quota = quota_receipt[change]
        position = 0
        for name in partition_names:
            assigned[name].extend(rows[position:position + quota[name]])
            position += quota[name]
        if position != len(rows):
            raise StopExperiment("Internal partition allocation count mismatch.")

    output = []
    for partition in partition_names:
        for row in sorted(assigned[partition], key=lambda item: item["case_id"]):
            output.append(selected_record(row, partition))
    summary = {
        "target_pairs": target,
        "selected_pairs": len(output),
        "unique_patients": len({row["patient_uid"] for row in output}),
        "counts": dict(Counter(row["change"] for row in output)),
        "modalities": dict(Counter(row["modality"] for row in output)),
        "partitions": dict(Counter(row["partition"] for row in output)),
        "partition_class_counts": quota_receipt,
        "unspecified_location_pairs": sum(row["location"] == "unspecified in report" for row in output),
        "policy": data["selection_policy"],
        "selection_digest": digest(output),
    }
    project.write_rows("data/training/selected.jsonl", output, replace=True)
    project.write_json("data/training/selection_summary.json", summary)
    return summary


def plan_training_atlas(project, config):
    rows = read_rows(project.path("data/training/selected.jsonl"))
    if len(rows) != int(config["data"]["target_pairs"]):
        raise StopExperiment("Training selection is incomplete.")
    source = read_json(project.path("state/source-plan.json"))["repositories"]["atlas"]
    entries = {}
    prior_entries = {}
    plan_path = project.path("data/training/atlas-plan.json")
    if plan_path.exists():
        prior_entries = {row["study_uid"]: row for row in read_json(plan_path).get("entries", [])}
    batch_cache = {}
    for row in rows:
        for phase in ("t0", "t1"):
            batch = safe_id(row["batch_" + phase])
            study = safe_id(row["study_" + phase])
            series = safe_id(row["series_" + phase])
            prior = prior_entries.get(study)
            if (
                prior
                and prior.get("batch_id") == batch
                and prior.get("remote_path") == f"mri/{batch}/{study}_atlas.zip"
            ):
                entries[study] = {
                    **prior,
                    "series_id": series,
                    "member": f"{study}/atlas_img/{study}_atlas_{series}.nii.gz",
                    "local_image": f"data/training/images/atlas/{study}/{study}_atlas_{series}.nii.gz",
                }
                continue
            if batch not in batch_cache:
                batch_cache[batch] = {
                    item["path"]: item
                    for item in tree(project, source["repo"], source["revision"], f"mri/{batch}")
                    if item.get("type") == "file"
                }
            remote_path = f"mri/{batch}/{study}_atlas.zip"
            upstream = batch_cache[batch].get(remote_path)
            if upstream is None:
                raise StopExperiment("Selected training atlas archive is absent from the pinned tree.")
            checksum = (upstream.get("lfs") or {}).get("oid")
            if not checksum or not re.fullmatch(r"[0-9a-f]{64}", checksum):
                raise StopExperiment("Selected training atlas lacks an upstream SHA256.")
            entries[study] = {
                "repo": source["repo"],
                "revision": source["revision"],
                "remote_path": remote_path,
                "study_uid": study,
                "series_id": series,
                "batch_id": batch,
                "member": f"{study}/atlas_img/{study}_atlas_{series}.nii.gz",
                "local_image": f"data/training/images/atlas/{study}/{study}_atlas_{series}.nii.gz",
                "size": int(upstream["size"]),
                "sha256": checksum,
            }
    plan = {
        "cases": rows,
        "entries": sorted(entries.values(), key=lambda row: row["study_uid"]),
        "compressed_bytes": sum(row["size"] for row in entries.values()),
    }
    observed = project.accounting()["observed_bytes"]
    remaining_bytes = sum(
        row["size"] for row in plan["entries"]
        if not (
            project.path(row["local_image"] + ".receipt.json").exists()
            and project.path(row["local_image"]).exists()
        )
    )
    if observed + remaining_bytes > project.download_limit:
        raise StopExperiment("Training atlas plan exceeds the cumulative transfer limit.")
    project.write_json("data/training/atlas-plan.json", plan)
    return {
        "pairs": len(rows),
        "studies": len(entries),
        "compressed_bytes": plan["compressed_bytes"],
        "remaining_bytes": remaining_bytes,
        "projected_cumulative_bytes": observed + remaining_bytes,
        "transfer_limit_bytes": project.download_limit,
    }


def repair_training_selection(project, config, failed_studies):
    failed = set(failed_studies)
    if not failed or len(failed) > 12:
        raise StopExperiment("Repair requires between one and twelve explicitly failed studies.")
    current = read_rows(project.path("data/training/selected.jsonl"))
    affected = [row for row in current if row["study_t0"] in failed or row["study_t1"] in failed]
    if not affected:
        raise StopExperiment("None of the listed failed studies belongs to the selected pairs.")
    keep = [row for row in current if row not in affected]
    used_patients = {row["patient_uid"] for row in keep}
    used_cases = {row["case_id"] for row in keep}
    pool = [
        row for row in clean_report_pool(project)
        if row["patient_uid"] not in used_patients
        and row["case_id"] not in used_cases
        and row["study_t0"] not in failed and row["study_t1"] not in failed
    ]
    replacements = []
    for target in sorted(affected, key=lambda row: row["case_id"]):
        eligible = [
            row for row in pool
            if row["shortlist_change"] == target["change"]
            and row["patient_uid"] not in used_patients
            and row["case_id"] not in used_cases
        ]
        if not eligible:
            raise StopExperiment("No same-class replacement patient is available for a failed atlas pair.")
        eligible.sort(key=lambda row: (
            row["modality"] != "FLAIR",
            -float(row["shortlist_score"]),
            row["case_id"],
        ))
        chosen = eligible[0]
        replacements.append(selected_record(chosen, target["partition"]))
        used_patients.add(chosen["patient_uid"])
        used_cases.add(chosen["case_id"])
    repaired = sorted(keep + replacements, key=lambda row: (
        ("train", "validation", "test").index(row["partition"]),
        row["case_id"],
    ))
    if len(repaired) != 100 or len({row["patient_uid"] for row in repaired}) != 100:
        raise StopExperiment("Repair did not preserve 100 patient-disjoint pairs.")
    original_summary = read_json(project.path("data/training/selection_summary.json"))
    summary = {
        **original_summary,
        "counts": dict(Counter(row["change"] for row in repaired)),
        "modalities": dict(Counter(row["modality"] for row in repaired)),
        "partitions": dict(Counter(row["partition"] for row in repaired)),
        "unspecified_location_pairs": sum(row["location"] == "unspecified in report" for row in repaired),
        "selection_digest": digest(repaired),
        "repaired_failed_studies": sorted(failed),
        "replaced_case_ids": sorted(row["case_id"] for row in affected),
        "replacement_case_ids": sorted(row["case_id"] for row in replacements),
    }
    project.write_rows("data/training/selected.jsonl", repaired, replace=True)
    project.write_json("data/training/selection_summary.json", summary)
    plan = plan_training_atlas(project, config)
    return {
        "replaced_pairs": len(affected),
        "replacement_pairs": len(replacements),
        "summary": {key: summary[key] for key in ("selected_pairs", "unique_patients", "counts", "partitions")},
        "atlas_plan": plan,
    }


def _metadata_series(project, batch, study, series):
    path = project.path(f"data/sources/MR-RATE/metadata/{batch}_metadata.csv")
    matches = []
    with open(path, newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row.get("study_uid") == study and row.get("series_id") == series:
                matches.append(row)
    if len(matches) != 1:
        raise StopExperiment("Fallback series is absent or ambiguous in the pinned metadata.")
    row = matches[0]
    if row.get("classified_modality") != "T2w" or row.get("acquisition_plane", "").upper() != "AXIAL":
        raise StopExperiment("Fallback series is not a classified axial T2w sequence.")
    if any(str(row.get(key, "false")).lower() in ("true", "1") for key in ("is_derived", "is_localizer", "is_subtraction")):
        raise StopExperiment("Fallback T2w series is derived, localizer, or subtraction.")
    return {
        "series_id": row["series_id"],
        "description": row.get("SeriesDescription", ""),
        "study_description": row.get("StudyDescription", ""),
    }


def fallback_training_pair_to_t2(project, config, case_id, series_t0="t2w-raw-axi", series_t1="t2w-raw-axi"):
    rows = read_rows(project.path("data/training/selected.jsonl"))
    match = [row for row in rows if row["case_id"] == case_id]
    if len(match) != 1:
        raise StopExperiment("Fallback case is absent or duplicated.")
    row = match[0]
    if row["modality"] != "FLAIR":
        raise StopExperiment("Only a failed FLAIR pair may fall back to a common T2w sequence.")
    metadata_t0 = _metadata_series(project, row["batch_t0"], row["study_t0"], series_t0)
    metadata_t1 = _metadata_series(project, row["batch_t1"], row["study_t1"], series_t1)
    row.update({
        "modality": "T2w",
        "series_t0": series_t0,
        "series_t1": series_t1,
        "sequence_metadata_t0": metadata_t0,
        "sequence_metadata_t1": metadata_t1,
        "fallback_reason": "pinned atlas archive lacks the metadata-classified FLAIR member at one timepoint; common axial T2w exists at both timepoints",
    })
    rows.sort(key=lambda item: (("train", "validation", "test").index(item["partition"]), item["case_id"]))
    project.write_rows("data/training/selected.jsonl", rows, replace=True)
    summary = read_json(project.path("data/training/selection_summary.json"))
    summary.update({
        "modalities": dict(Counter(item["modality"] for item in rows)),
        "selection_digest": digest(rows),
        "t2_fallback_case_ids": sorted(set(summary.get("t2_fallback_case_ids", [])) | {case_id}),
    })
    project.write_json("data/training/selection_summary.json", summary)
    plan = plan_training_atlas(project, config)
    return {"case_id": case_id, "modality": "T2w", "series_t0": series_t0, "series_t1": series_t1, "atlas_plan": plan}


def _verified_training_image(project, entry):
    receipt = project.path(entry["local_image"] + ".receipt.json")
    image = project.path(entry["local_image"])
    if not receipt.exists() or not image.exists():
        return False
    value = read_json(receipt)
    if value["revision"] != entry["revision"] or value["member"] != entry["member"] or value["sha256"] != file_hash(image):
        raise StopExperiment("Previously extracted training image failed provenance validation.")
    return True


def fetch_training_atlas(project, max_new=None):
    plan = read_json(project.path("data/training/atlas-plan.json"))
    pending = [entry for entry in plan["entries"] if not _verified_training_image(project, entry)]
    if max_new is not None:
        if max_new <= 0:
            raise StopExperiment("Fetch limit must be positive.")
        pending = pending[:max_new]
    remaining = project.download_limit - project.accounting()["charged_bytes"]
    if sum(entry["size"] for entry in pending) > remaining:
        raise StopExperiment("Selected training atlas files exceed the remaining cumulative transfer limit.")
    completed = 0
    progress_lock = threading.Lock()

    def fetch_one(entry):
        relative = f"data/training/raw/atlas/{entry['batch_id']}/{entry['study_uid']}_atlas.zip"
        archive = download(project, resolve_url(entry), relative, entry["size"], entry["sha256"])
        destination = project.path(entry["local_image"])
        if destination.exists():
            raise StopExperiment("Unreceipted training image already exists; refusing overwrite.")
        with zipfile.ZipFile(archive) as zipped:
            if len(zipped.namelist()) != len(set(zipped.namelist())):
                raise StopExperiment("Training atlas archive has duplicate members.")
            for member in zipped.infolist():
                path = PurePosixPath(member.filename)
                if path.is_absolute() or ".." in path.parts or "\\" in member.filename or stat.S_ISLNK(member.external_attr >> 16):
                    raise StopExperiment("Training atlas archive contains unsafe paths or symlinks.")
            try:
                member = zipped.getinfo(entry["member"])
            except KeyError:
                raise StopExperiment("Selected sequence is absent from a training atlas archive.") from None
            project.guard(member.file_size + 8192)
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = project.path(entry["local_image"] + ".extract")
            checksum = hashlib.sha256()
            written = 0
            with zipped.open(member) as source, open(temporary, "xb") as target:
                while chunk := source.read(1024 * 1024):
                    project.guard_free(len(chunk) + 8192)
                    written += len(chunk)
                    if written > member.file_size:
                        raise StopExperiment("Training atlas member expanded beyond its declared size.")
                    target.write(chunk)
                    checksum.update(chunk)
            if written != member.file_size:
                raise StopExperiment("Extracted training image size mismatch.")
            os.replace(temporary, destination)
        project.write_json(entry["local_image"] + ".receipt.json", {
            "revision": entry["revision"],
            "source_zip_sha256": file_hash(archive),
            "member": entry["member"],
            "sha256": checksum.hexdigest(),
            "size": written,
        })
        archive.unlink()
        with project._state_lock:
            project.append("state/training-cleanup.jsonl", {
                "removed": relative,
                "reason": "verified selected training sequence extracted",
                "recoverable": "upstream pinned revision",
            })
        return entry["study_uid"], entry["size"]

    if pending:
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="training-atlas") as executor:
            futures = {executor.submit(fetch_one, entry): entry for entry in pending}
            for future in as_completed(futures):
                study_uid, size = future.result()
                with progress_lock:
                    completed += 1
                    print(
                        f"TRAINING_ATLAS {completed}/{len(pending)} study={study_uid} size={size}",
                        flush=True,
                    )
    remaining_entries = sum(not _verified_training_image(project, entry) for entry in plan["entries"])
    return {
        "downloaded_now": completed,
        "verified_images": len(plan["entries"]) - remaining_entries,
        "studies_total": len(plan["entries"]),
        "remaining": remaining_entries,
        "accounting": {
            "observed_bytes": project.accounting()["observed_bytes"],
            "charged_bytes": project.accounting()["charged_bytes"],
            "limit_bytes": project.download_limit,
        },
    }


def render_training_cases(project, config):
    from PIL import Image
    import numpy as np
    from nibabel.processing import resample_from_to

    variant = config["render_variant"]
    name, settings = variant_settings(project, variant)
    layout = render_variant_digest(project, name)
    rows = read_rows(project.path("data/training/selected.jsonl"))
    entries = {row["study_uid"]: row for row in read_json(project.path("data/training/atlas-plan.json"))["entries"]}
    public_rows, qc_rows = [], []
    for index, row in enumerate(sorted(
        rows,
        key=lambda item: (("train", "validation", "test").index(item["partition"]), item["case_id"]),
    ), 1):
        case_id = safe_id(row["case_id"])
        source_paths = {phase: entries[row["study_" + phase]]["local_image"] for phase in ("t0", "t1")}
        if not all(project.path(path).exists() for path in source_paths.values()):
            raise StopExperiment("Render requested before all selected training MRI images were fetched.")
        earlier, earlier_header = load_volume(project, source_paths["t0"])
        later, later_header = load_volume(project, source_paths["t1"])
        resampled = later.shape != earlier.shape or not np.allclose(earlier.affine, later.affine, atol=1e-3)
        if resampled:
            later = resample_from_to(later, (earlier.shape, earlier.affine), order=1, mode="constant", cval=0)
        earlier_data = earlier.get_fdata(dtype=np.float32, caching="unchanged")
        later_data = later.get_fdata(dtype=np.float32, caching="unchanged")
        windows = {
            "t0": _shared_window(project, (earlier_data,)),
            "t1": _shared_window(project, (later_data,)),
        }
        public = {
            key: row[key]
            for key in ("case_id", "patient_uid", "study_t0", "study_t1", "interval_days", "modality", "partition", "prior_report")
        }
        public.update({
            "render_variant": name,
            "layout_digest": layout,
            "qc_approved": False,
            "qc_mode": "automatic_unverified",
        })
        base = f"data/training/rendered/{layout[:12]}/{case_id}/{name}"
        timepoint_outputs, slices_by_phase = {}, {}
        for phase, image in (("t0", earlier), ("t1", later)):
            rendered = render_timepoint(project, image, f"{base}/{phase}", row["modality"], name, windows[phase])
            timepoint_outputs[phase] = rendered
            slices_by_phase[phase] = rendered["slices"]
            public["images_" + phase] = rendered["images"]
            public["sha256s_" + phase] = rendered["sha256s"]
        public_rows.append(public)
        qc_rows.append({
            "case_id": case_id,
            "partition": row["partition"],
            "render_variant": name,
            "layout_digest": layout,
            "resampled_t1": resampled,
            "header_t0": earlier_header,
            "header_t1": later_header,
            "slices_t0": slices_by_phase["t0"],
            "slices_t1": slices_by_phase["t1"],
            "source_sha256_t0": file_hash(project.path(source_paths["t0"])),
            "source_sha256_t1": file_hash(project.path(source_paths["t1"])),
            "windows": {phase: list(value) for phase, value in windows.items()},
        })
        if index % 10 == 0 or index == len(rows):
            print(f"TRAINING_RENDER {index}/{len(rows)}", flush=True)
    project.write_rows(f"data/training/public_cases_{name}.jsonl", sorted(public_rows, key=lambda row: row["case_id"]), replace=True)
    project.write_rows(f"data/training/render_qc_{name}.jsonl", qc_rows, replace=True)
    return {"rendered": len(public_rows), "variant": name, "layout_digest": layout}


def run_training_qc(project, config):
    from PIL import Image
    variant = config["render_variant"]
    name, settings = variant_settings(project, variant)
    rows = read_rows(project.path(f"data/training/public_cases_{name}.jsonl"))
    selected = {row["case_id"]: row for row in read_rows(project.path("data/training/selected.jsonl"))}
    qc = {row["case_id"]: row for row in read_rows(project.path(f"data/training/render_qc_{name}.jsonl"))}
    if len(rows) != len(selected) or {row["case_id"] for row in rows} != set(selected):
        raise StopExperiment("Training public manifest and selected cases differ.")
    if len({row["patient_uid"] for row in rows}) != len(rows):
        raise StopExperiment("Training manifest is not patient-disjoint.")
    results = []
    for row in sorted(rows, key=lambda item: item["case_id"]):
        if set(row).difference(PUBLIC_FIELDS):
            raise StopExperiment("Training public manifest contains fields outside the public allowlist.")
        case = qc[row["case_id"]]
        label = selected[row["case_id"]]
        interval = (date.fromisoformat(label["date_t1"]) - date.fromisoformat(label["date_t0"])).days
        image_records = []
        image_ok = True
        for phase in ("t0", "t1"):
            for relative, expected in zip(row["images_" + phase], row["sha256s_" + phase]):
                path = project.path(relative)
                ok = file_hash(path) == expected
                try:
                    with Image.open(path) as image:
                        image.load()
                        dimensions = [image.width, image.height]
                        ok = ok and image.width * image.height <= project.config["inference"]["max_pixels_per_image"]
                except Exception:
                    dimensions = None
                    ok = False
                image_ok = image_ok and ok
                image_records.append({"phase": phase, "path": relative, "sha256": expected, "dimensions": dimensions, "valid": ok})
        checks = {
            "selected_case": row["case_id"] in selected,
            "patient_pair": all(row[key] == label[key] for key in ("patient_uid", "study_t0", "study_t1", "modality", "interval_days", "prior_report")),
            "time_order": interval == row["interval_days"] and 30 <= interval <= 730 and row["study_t0"] != row["study_t1"],
            "same_sequence": label["modality"] in ("FLAIR", "T2w") and all(label["sequence_metadata_" + phase]["series_id"] == label["series_" + phase] for phase in ("t0", "t1")),
            "orientation": case["header_t0"].get("orientation") == ["R", "A", "S"] and case["header_t1"].get("orientation") == ["R", "A", "S"],
            "source_hashes": all(file_hash(project.path(next(
                entry["local_image"] for entry in read_json(project.path("data/training/atlas-plan.json"))["entries"]
                if entry["study_uid"] == label["study_" + phase]
            ))) == case["source_sha256_" + phase] for phase in ("t0", "t1")),
            "verbatim_evidence": label["t0_evidence"] in label["prior_report"] and label["t1_evidence"] in label["current_report"],
            "slice_coordinate_identity": [(x["plane"], x["mm"], x["voxel"]) for x in case["slices_t0"]] == [(x["plane"], x["mm"], x["voxel"]) for x in case["slices_t1"]],
            "nonempty_timepoints": all(any(x.get("positive_pixels", 0) > 0 for x in case["slices_" + phase]) for phase in ("t0", "t1")),
            "no_answer_fields": not any(key in row for key in ("change", "finding", "location", "current_report", "t1_evidence")),
            "prior_report_only": bool(row.get("prior_report", "").strip()),
            "image_hashes_and_decode": image_ok,
            "expected_render_files": len(row["images_t0"]) == 1 and len(row["images_t1"]) == 1,
        }
        warnings = []
        for phase in ("t0", "t1"):
            if any(x.get("positive_pixels", 0) == 0 for x in case["slices_" + phase]):
                warnings.append("partial_empty_axial_panels_" + phase)
        results.append({
            "case_id": row["case_id"],
            "partition": row["partition"],
            "checks": checks,
            "structural_qc_passed": all(checks.values()),
            "images": image_records,
            "lesion_visibility": "unverified",
            "change_judgeability": "unverified",
            "clinical_review": "not_performed",
            "warnings": warnings,
        })
    for row in rows:
        item = next(result for result in results if result["case_id"] == row["case_id"])
        row["structural_qc_passed"] = item["structural_qc_passed"]
    project.write_rows(f"data/training/public_cases_{name}.jsonl", rows, replace=True)
    receipt = {
        "variant": name,
        "mode": "automatic_unverified",
        "case_count": len(results),
        "all_structural_checks_passed": all(row["structural_qc_passed"] for row in results),
        "cases": results,
        "warning_case_count": sum(bool(row["warnings"]) for row in results),
        "manifest_digest": digest(rows),
        "selected_digest": digest(read_rows(project.path("data/training/selected.jsonl"))),
        "coverage": "unverified",
        "change_judgeable": "unverified",
    }
    project.write_json(f"state/training-qc-{name}.json", receipt)
    if not receipt["all_structural_checks_passed"]:
        raise StopExperiment("Automatic structural QC failed for at least one training case.")
    return {
        "cases": len(results),
        "all_structural_checks_passed": True,
        "warning_case_count": receipt["warning_case_count"],
        "coverage": "unverified",
    }


def prepare_training_dataset(root, config):
    project = TrainingProject(root, config)
    # The CLI already holds the project lock for this mutating command.
    selection = select_training_candidates(project, config)
    plan = plan_training_atlas(project, config)
    return {"selection": selection, "atlas_plan": plan}
