from datetime import date
from pathlib import Path

from .core import StopExperiment, digest, file_hash, read_json, read_rows
from .inputs import PUBLIC_FIELDS
from .render import public_manifest_path, render_variant_digest, variant_settings


def run_auto_qc(project, variant):
    from PIL import Image

    name, settings = variant_settings(project, variant)
    manifest_path = project.path(public_manifest_path(name))
    rows = read_rows(manifest_path)
    selected = read_rows(project.path("data/private/selected_cases.jsonl"))
    if len(rows) != 12 or {row["case_id"] for row in rows} != {row["case_id"] for row in selected}:
        raise StopExperiment("Automatic QC requires the same 12 development cases as the selected manifest.")
    if any(set(row).difference(PUBLIC_FIELDS) for row in rows):
        raise StopExperiment("Manifest contains fields outside the explicitly public input schema.")
    qc_path = f"data/private/render_qc_{name}.jsonl"
    qc_rows = read_rows(project.path(qc_path)) if project.path(qc_path).exists() else []
    qc_by_case = {row["case_id"]: row for row in qc_rows if row.get("render_variant") == name}
    selected_by_case = {row["case_id"]: row for row in selected}
    atlas = {row["case_id"]: row for row in read_rows(project.path("data/private/atlas_cases.jsonl"))}
    if len({row["patient_uid"] for row in selected}) != len(selected) or {row["change"] for row in selected} != {"new", "resolved", "increased", "decreased", "stable"}:
        raise StopExperiment("Automatic QC requires patient isolation and all five reference labels.")
    results = []
    for row in sorted(rows, key=lambda item: item["case_id"]):
        case = qc_by_case.get(row["case_id"])
        source = selected_by_case[row["case_id"]]
        source_image = atlas[row["case_id"]]
        checks = {}
        checks["case_selection"] = row["case_id"] in {item["case_id"] for item in selected}
        checks["layout_digest"] = row["layout_digest"] == render_variant_digest(project, name)
        checks["patient_pair"] = all(row[key] == source[key] == source_image[key] for key in ("patient_uid", "study_t0", "study_t1", "modality", "interval_days", "prior_report"))
        interval = (date.fromisoformat(source["date_t1"]) - date.fromisoformat(source["date_t0"])).days
        checks["time_order"] = interval == row["interval_days"] and 30 <= interval <= 730 and source["study_t0"] != source["study_t1"]
        checks["same_sequence_source"] = source["modality"] in ("FLAIR", "T2w") and all(source["sequence_metadata_" + phase]["series_id"] == source["series_" + phase] for phase in ("t0", "t1"))
        checks["t0_t1_same_grid"] = bool(case and not case.get("resampled_t1") and case["header_t0"] == case["header_t1"])
        checks["orientation"] = bool(case and case["header_t0"].get("orientation") == ["R", "A", "S"] and case["header_t1"].get("orientation") == ["R", "A", "S"])
        checks["source_hashes"] = bool(case and all(file_hash(project.path(source_image["path_" + phase])) == case["source_sha256_" + phase] for phase in ("t0", "t1")))
        checks["verbatim_report_evidence"] = all(isinstance(source.get(key), str) and bool(source[key]) and source[key] in source[report] for key, report in (("t0_evidence", "prior_report"), ("t1_evidence", "current_report")))
        checks["comparison_basis_present"] = bool(source.get("comparison_basis"))
        checks["slice_coordinate_identity"] = bool(case and case.get("slices_t0") and case.get("slices_t1") and [
            (item["plane"], item["mm"], item["voxel"]) for item in case["slices_t0"]
        ] == [(item["plane"], item["mm"], item["voxel"]) for item in case["slices_t1"]])
        checks["nonempty_timepoints"] = bool(case and all(any(item.get("positive_pixels", 0) > 0 for item in case["slices_" + phase]) for phase in ("t0", "t1")))
        empty_panels = {phase: [{"plane": item["plane"], "mm": item["mm"]} for item in case["slices_" + phase] if item.get("positive_pixels", 0) == 0] for phase in ("t0", "t1")} if case else {}
        checks["no_current_answer_fields"] = not any(key in row for key in ("change", "finding", "location", "t1_evidence", "current_report"))
        checks["prior_report_only"] = isinstance(row.get("prior_report"), str) and bool(row["prior_report"].strip())
        images = []
        file_checks = []
        for timepoint in ("t0", "t1"):
            paths, hashes = row["images_" + timepoint], row["sha256s_" + timepoint]
            file_checks.append(len(paths) == len(hashes) and bool(paths))
            for relative, expected in zip(paths, hashes):
                target = project.path(relative)
                digest_ok = target.is_file() and file_hash(target) == expected
                try:
                    with Image.open(target) as image:
                        image.load()
                        dimensions = [image.width, image.height]
                        pixel_ok = image.width * image.height <= project.config["inference"]["max_pixels_per_image"]
                except Exception:
                    digest_ok = False
                    dimensions = None
                    pixel_ok = False
                file_checks.append(digest_ok and pixel_ok)
                images.append({"timepoint": timepoint, "path": relative, "sha256": expected, "dimensions": dimensions, "valid": digest_ok and pixel_ok})
        checks["image_hashes_and_decode"] = bool(file_checks) and all(file_checks)
        expected_panels = 2 * len(settings["panels"])
        checks["expected_panel_count"] = len(images) == (expected_panels if settings["kind"] == "independent" else 2)
        structural_pass = all(checks.values())
        results.append({
            "case_id": row["case_id"], "render_variant": name, "layout_digest": row["layout_digest"],
            "checks": checks, "images": images, "structural_qc_passed": structural_pass,
            "lesion_visibility": "unverified", "change_judgeability": "unverified",
            "registration": "not_independently_reviewed",
            "clinical_review": "not_performed",
            "empty_panels": empty_panels,
            "warnings": ["partial_empty_panels_at_fixed_coordinates"] if any(empty_panels.values()) else [],
        })
    all_pass = all(row["structural_qc_passed"] for row in results)
    receipt = {
        "variant": name, "mode": "automatic_unverified", "all_structural_checks_passed": all_pass,
        "case_count": len(results), "cases": results,
        "coverage": "unverified", "change_judgeable": "unverified",
        "interpretation": "Structural checks only; not lesion visibility, local registration, or clinical judgment.",
        "empty_panel_case_count": sum(bool(row["warnings"]) for row in results),
    }
    for row in rows:
        match = next((item for item in results if item["case_id"] == row["case_id"]), None)
        row["qc_mode"] = "automatic_unverified"
        row["structural_qc_passed"] = bool(match and match["structural_qc_passed"])
        row["qc_approved"] = False
    project.write_rows(public_manifest_path(name), rows, replace=True)
    receipt["manifest_digest"] = digest(rows)
    receipt["labels_digest"] = digest(selected)
    receipt["auto_qc_code_sha256"] = file_hash(Path(__file__))
    project.write_json(f"state/auto-qc-{name}.json", receipt)
    return {"variant": name, "all_structural_checks_passed": all_pass, "cases": len(results), "coverage": "unverified", "change_judgeable": "unverified"}


def check_auto_qc(project, variant, cases):
    receipt = read_json(project.path(f"state/auto-qc-{variant}.json"))
    if not receipt.get("all_structural_checks_passed") or receipt.get("manifest_digest") != digest(cases) or receipt.get("labels_digest") != digest(read_rows(project.path("data/private/selected_cases.jsonl"))) or receipt.get("auto_qc_code_sha256") != file_hash(Path(__file__)):
        raise StopExperiment("Automatic QC failed or its inputs/code changed.")
    return receipt
