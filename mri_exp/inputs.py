from pathlib import Path

from .core import StopExperiment, digest, file_hash
from .render import runtime_project, variant_settings


SYSTEM_PROMPT = "Analyze the supplied longitudinal brain MRI evidence for research evaluation. Return exactly one JSON object, without reasoning or other prose."
QUESTION = ('Identify the principal focal lesion and its anatomical location and classify its change from display T0 to display T1. '
            'If only a prior report is available, make your best prediction from that evidence. '
            'Use exactly these fields: {"finding":"...","location":"...","change":"..."}. '
            'The change must be new, resolved, increased, decreased or stable. '
            'Do not interpret a finding being unmentioned as disappearance.')
PUBLIC_FIELDS = {"case_id", "patient_uid", "study_t0", "study_t1", "interval_days", "modality", "partition", "prior_report",
                 "render_variant", "layout_digest", "qc_approved", "qc_review_digest",
                 "qc_mode", "structural_qc_passed",
                 "images_t0", "images_t1", "sha256s_t0", "sha256s_t1"}


def protocol_digest(project, variant=None):
    source = Path(__file__).parent
    model_path = Path(project.config["model_path"])
    name, settings = variant_settings(project, variant)
    project = runtime_project(project, name)
    processor_hashes = {name: file_hash(model_path / name) for name in ("preprocessor_config.json", "processor_config.json", "tokenizer_config.json", "chat_template.jinja") if (model_path / name).is_file()}
    return digest({"render_variant": {"name": name, "settings": settings},
                   "render_policy": {key: project.config["render"][key] for key in ("percentiles", "orientation", "max_volume_voxels")},
                   "inference": project.config["inference"],
                   "backend": project.config["backend"], "model": {"path": str(model_path), "config_sha256": file_hash(model_path / "config.json")},
                   "execution_policy": project.config.get("execution_policy"),
                   "processor_files": processor_hashes,
                   "prompt": [SYSTEM_PROMPT, QUESTION],
                   "scoring_hash": file_hash(source / "evaluation.py"), "input_hash": file_hash(source / "inputs.py"),
                   "render_hash": file_hash(source / "render.py"), "inference_hash": file_hash(source / "inference.py"),
                   "backend_hash": file_hash(source / "vllm_backend.py"), "budget_hash": file_hash(source / "input_budget.py"),
                   "auto_qc_hash": file_hash(source / "auto_qc.py")})


def build_items(cases, condition, variant=None):
    for row in cases:
        if set(row).difference(PUBLIC_FIELDS):
            raise StopExperiment("Unexpected private or unknown field in public model-input manifest.")
        if variant is not None and row.get("render_variant") != variant:
            raise StopExperiment("Input manifest contains a different render variant.")
        for timepoint in ("t0", "t1"):
            paths, hashes = row["images_" + timepoint], row["sha256s_" + timepoint]
            if not isinstance(paths, list) or not isinstance(hashes, list) or not paths or len(paths) != len(hashes):
                raise StopExperiment("Input manifest contains invalid image lists.")
    ordered = sorted(cases, key=lambda row: row["case_id"])
    for row in ordered:
        row_variant = row.get("render_variant", variant)
        item = {key: row[key] for key in ("case_id", "patient_uid", "partition", "modality")}
        item["render_variant"] = row_variant
        item.update({"condition": condition, "images": [], "display_labels": [], "image_hashes": [], "include_prior": False})
        image_source = []
        if condition in ("complete", "latest_only", "no_image", "wrong_patient"):
            item["include_prior"] = True
            item["prior_report"] = row["prior_report"]
            item["interval_days"] = row["interval_days"]
        if condition in ("complete", "image_only"):
            image_source = [(row, "t0", "T0"), (row, "t1", "T1")]
        elif condition == "latest_only":
            image_source = [(row, "t1", "T1")]
        elif condition == "no_image":
            pass
        elif condition == "time_swap":
            image_source = [(row, "t1", "T0"), (row, "t0", "T1")]
        elif condition == "wrong_patient":
            donors = [other for other in ordered if other["patient_uid"] != row["patient_uid"] and other["modality"] == row["modality"] and other["partition"] == row["partition"] and (other.get("qc_approved") is True or (other.get("qc_mode") == "automatic_unverified" and other.get("structural_qc_passed") is True)) and other.get("layout_digest") == row.get("layout_digest") and other.get("render_variant") == row.get("render_variant")]
            donors.sort(key=lambda other: digest([row["case_id"], other["case_id"]]))
            if not donors:
                item["error"] = "no_same_sequence_different_patient_donor"
            else:
                image_source = [(row, "t0", "T0"), (donors[0], "t1", "T1")]
                item["donor_case_id"] = donors[0]["case_id"]
        else:
            raise StopExperiment("Unknown condition.")
        for source, timepoint, display in image_source:
            paths = source["images_" + timepoint]
            hashes = source["sha256s_" + timepoint]
            if not paths or len(paths) != len(hashes):
                raise StopExperiment("Input manifest has inconsistent rendered image lists.")
            item["images"].extend(paths)
            item["image_hashes"].extend(hashes)
            item["display_labels"].extend([display] * len(paths))
        yield item


def model_content(item):
    content = []
    for path, display in zip(item["images"], item["display_labels"]):
        content.extend([{"type": "text", "text": f"Display {display}:"}, {"type": "image"}])
    text = QUESTION
    if item["include_prior"]:
        text += f"\nObserved interval: {item['interval_days']} days.\nPrior report (T0):\n{item['prior_report']}"
    else:
        text += "\nCompare display T0 to display T1 in the displayed order. No report is provided."
    content.append({"type": "text", "text": text})
    return content
