from .core import StopExperiment, digest, file_hash, read_json, read_rows
from .render import build_review_gallery, public_manifest_path, render_cases, render_variant_digest, review_status
from .vllm_backend import cuda_preflight, gpu_check
from .auto_qc import run_auto_qc


VARIANTS = ("axial8_mosaic", "axial16_mosaic", "triplane16_mosaic", "axial8_independent")


def protected_hashes(project):
    paths = []
    for run in ("qwen35_dev_v1", "qwen35_smoke_v1"):
        directory = project.path(f"results/{run}")
        if directory.exists():
            paths.extend(path for path in directory.rglob("*") if path.is_file())
    for name in ("data/manifests/public_cases.jsonl", "data/private/selected_cases.jsonl", "data/private/atlas_cases.jsonl", "state/smoke-approved.json"):
        if project.path(name).is_file():
            paths.append(project.path(name))
    return {str(path.relative_to(project.root)): file_hash(path) for path in sorted(paths)}


def prepare_study(project):
    cases = read_rows(project.path("data/private/selected_cases.jsonl"))
    if len(cases) != 12 or {row["partition"] for row in cases} != {"development"}:
        raise StopExperiment("Input study is restricted to the existing 12 development pairs.")
    record_path = "state/input-study-qwen35_input_v1.json"
    resources = project.guard(500_000_000)
    before = protected_hashes(project)
    record = read_json(project.path(record_path)) if project.path(record_path).exists() else {
        "study_id": "qwen35_input_v1", "case_ids": sorted(row["case_id"] for row in cases),
        "selected_digest": digest(cases), "protected_sha256": before,
        "download_bytes_before": project.accounting()["observed_bytes"],
    }
    if record["protected_sha256"] != before or record["selected_digest"] != digest(cases):
        raise StopExperiment("Original experiment or case selection changed.")
    record["status"] = "preparing"
    project.write_json(record_path, record)
    rendered = []
    for variant in VARIANTS:
        rendered.append(render_cases(project, "development", 12, variant))
        if (project.config.get("execution_policy") or {}).get("review_mode") == "automatic_unverified":
            run_auto_qc(project, variant)
        else:
            build_review_gallery(project, variant)
    if protected_hashes(project) != before:
        raise StopExperiment("Preparation altered protected baseline artifacts.")
    record.update({
        "status": "rendered_pending_review_and_inference", "variants": rendered,
        "resources": project.guard(), "project_growth_bytes": project.usage() - resources["used_bytes"],
        "download_bytes_added": project.accounting()["observed_bytes"] - record["download_bytes_before"],
        "baseline_unchanged": True,
    })
    project.write_json(record_path, record)
    return record


def study_status(project):
    from .input_budget import check_budget
    record = read_json(project.path("state/input-study-qwen35_input_v1.json"))
    status = {"study_id": record["study_id"], "variants": {}, "resources": project.guard(), "baseline_unchanged": protected_hashes(project) == record["protected_sha256"]}
    for variant in VARIANTS:
        cases = read_rows(project.path(public_manifest_path(variant)))
        reviews = review_status(project, variant, cases)
        auto_path = project.path(f"state/auto-qc-{variant}.json")
        auto = read_json(auto_path) if auto_path.exists() else None
        row = {
            "cases": len(cases), "images": sum(len(case["images_t0"]) + len(case["images_t1"]) for case in cases),
            "render_digest_current": all(case["layout_digest"] == render_variant_digest(project, variant) for case in cases),
            "human_reviews": len(reviews),
            "change_judgeable": None if auto else sum(review["change_judgeable"] == "change_judgeable" for review in reviews.values()),
            "structural_qc_passed": bool(auto and auto.get("all_structural_checks_passed")),
            "auto_qc_mode": auto.get("mode") if auto else None,
            "coverage": "unverified" if auto else "not_reviewed",
            "empty_panel_case_count": auto.get("empty_panel_case_count") if auto else None,
        }
        try:
            audit = check_budget(project, cases, variant)
            row.update({"budget_passed": True, "max_prompt_tokens": audit["max_prompt_tokens"]})
        except StopExperiment as exc:
            row.update({"budget_passed": False, "budget_reason": str(exc)})
        status["variants"][variant] = row
    try:
        status["eligible_gpu"] = gpu_check(project, str(project.config["execution_policy"]["gpu_index"]) if project.config.get("execution_policy") else "auto")
    except StopExperiment as exc:
        status["eligible_gpu"] = None
        status["gpu_blocker"] = str(exc)
    auto_mode = (project.config.get("execution_policy") or {}).get("review_mode") == "automatic_unverified"
    status["ready_for_inference"] = bool(status["eligible_gpu"]) and status["baseline_unchanged"] and all(
        row["budget_passed"] and row["render_digest_current"] and
        ((row["structural_qc_passed"] and row["auto_qc_mode"] == "automatic_unverified") if auto_mode else (row["human_reviews"] == 12 and row["change_judgeable"] >= 10))
        for row in status["variants"].values()
    )
    cuda_path = project.path("state/cuda-preflight-gpu0.json")
    cuda_status = read_json(cuda_path) if cuda_path.exists() else None
    status["cuda_preflight_passed"] = cuda_status["passed"] if cuda_status else None
    if cuda_status and not cuda_status["passed"]:
        status["ready_for_inference"] = False
        status["gpu_blocker"] = "CUDA initialization failed; current probe required before running."
    project.write_json("state/input-study-readiness.json", status)
    return status


def run_study(project, gpu, authorize):
    from .inference import record_smoke, run_inference, score_run
    if not authorize:
        raise StopExperiment("Study execution requires --confirm-gpu-use.")
    snapshot = gpu_check(project, gpu)
    cuda_preflight(project, snapshot)
    if not study_status(project)["ready_for_inference"]:
        raise StopExperiment("Study readiness checks failed before GPU model loading.")
    for variant in VARIANTS:
        prefix = "qwen35_input_auto_v3_" if project.config.get("execution_policy") else "qwen35_input_v1_"
        smoke_id = prefix + variant + "_smoke"
        run_path = project.path(f"results/{smoke_id}/run.json")
        if run_path.exists() and read_json(run_path)["gpu"]["uuid"] != snapshot["uuid"]:
            raise StopExperiment("Study resume cannot switch GPU UUID.")
        if not run_path.exists() or read_json(run_path)["status"] != "completed":
            run_inference(project, smoke_id, str(snapshot["index"]), True, limit=1, conditions=("complete",), resume=run_path.exists(), variant=variant, technical_smoke=True)
        record_smoke(project, smoke_id, "automated_technical_checks_not_clinical_review")
    readiness = study_status(project)
    if not readiness["ready_for_inference"]:
        raise StopExperiment("Technical smoke finished; clinical review/resource gates still block full comparison.")
    runs = []
    for variant in VARIANTS:
        if gpu_check(project, str(snapshot["index"]))["uuid"] != snapshot["uuid"]:
            raise StopExperiment("Study GPU identity changed.")
        run_id = prefix + variant
        conditions = ["complete", "image_only", "time_swap"]
        if variant == "axial8_mosaic":
            conditions.append("no_image")
        run_inference(project, run_id, str(snapshot["index"]), True, limit=12, conditions=conditions, resume=project.path(f"results/{run_id}/run.json").exists(), variant=variant)
        score_run(project, run_id)
        runs.append(run_id)
    from .comparison import compare_input_runs
    return compare_input_runs(project, prefix + "comparison", runs)
