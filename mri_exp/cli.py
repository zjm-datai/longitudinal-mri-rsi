import argparse
import json
import sys
from pathlib import Path

from . import CONDITIONS
from .core import Project, StopExperiment, configure_environment


def parser():
    root = argparse.ArgumentParser(description="Bounded MR-RATE longitudinal MRI pilot")
    root.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    commands = root.add_subparsers(dest="command", required=True)
    for name in ("status", "preflight", "fetch-tables", "candidates", "shortlist", "fetch-atlas", "prepare-cpu", "install-cpu", "check-backend", "prepare-inference", "probe-inference-sizes", "install-inference", "recover-lock", "reconcile-accounting"):
        commands.add_parser(name)
    for name in ("review", "independent-review"):
        command = commands.add_parser(name)
        command.add_argument("--decisions", required=True)
    image_review = commands.add_parser("image-review")
    image_review.add_argument("--decisions", required=True)
    image_review.add_argument("--variant")
    gallery = commands.add_parser("review-gallery")
    gallery.add_argument("--variant")
    audit = commands.add_parser("audit-input-budget")
    audit.add_argument("--variant", required=True)
    auto_qc = commands.add_parser("auto-qc")
    auto_qc.add_argument("--variant", required=True)
    cuda = commands.add_parser("cuda-preflight")
    cuda.add_argument("--gpu", required=True)
    cuda.add_argument("--confirm-gpu-use", action="store_true")
    serve = commands.add_parser("serve-review")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--seconds", type=int, default=1200)
    commands.add_parser("prepare-input-study")
    commands.add_parser("input-study-status")
    study = commands.add_parser("run-input-study")
    study.add_argument("--gpu", required=True)
    study.add_argument("--confirm-gpu-use", action="store_true")
    shortlist = commands.choices["shortlist"]
    shortlist.add_argument("--per-class", type=int, default=12)
    shortlist.add_argument("--exact-two-studies", action="store_true")
    shortlist.add_argument("--name", default="shortlist")
    for name in ("atlas-plan", "render"):
        command = commands.add_parser(name)
        command.add_argument("--partition", choices=("development", "pilot"), default="development")
        command.add_argument("--limit", type=int, default=1)
        command.add_argument("--variant")
    freeze = commands.add_parser("freeze-layout")
    freeze.add_argument("--reviewer", required=True)
    freeze.add_argument("--variant")
    smoke = commands.add_parser("record-smoke")
    smoke.add_argument("--run-id", required=True)
    smoke.add_argument("--reviewer", required=True)
    run = commands.add_parser("run")
    run.add_argument("--run-id", required=True)
    run.add_argument("--partition", choices=("development", "pilot"), default="development")
    run.add_argument("--limit", type=int, default=1)
    run.add_argument("--conditions", default="complete")
    run.add_argument("--variant")
    run.add_argument("--gpu", type=str)
    run.add_argument("--confirm-gpu-use", action="store_true")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--technical-smoke", action="store_true")
    score = commands.add_parser("score")
    score.add_argument("--run-id", required=True)
    compare = commands.add_parser("compare-inputs")
    compare.add_argument("--comparison-id", required=True)
    compare.add_argument("--run-ids", required=True)
    train_smoke = commands.add_parser("train-smoke")
    train_smoke.add_argument("--run-id", required=True)
    train_smoke.add_argument("--confirm-gpu-use", action="store_true")
    train_pilot = commands.add_parser("train-pilot")
    train_pilot.add_argument("--run-id", required=True)
    train_pilot.add_argument("--confirm-gpu-use", action="store_true")
    commands.add_parser("prepare-training-data")
    repair_training = commands.add_parser("repair-training-data")
    repair_training.add_argument("--failed-studies", required=True)
    fallback_training = commands.add_parser("fallback-training-t2")
    fallback_training.add_argument("--case-id", required=True)
    fetch_training = commands.add_parser("fetch-training-atlas")
    fetch_training.add_argument("--max-new", type=int)
    commands.add_parser("render-training-data")
    commands.add_parser("qc-training-data")
    return root


def dispatch(project, args):
    name = args.command
    if getattr(args, "limit", 1) <= 0:
        raise StopExperiment("Limit must be positive.")
    if name == "status":
        return {"root": str(project.root), "resources": project.guard(), "download_accounting": project.accounting()}
    if name == "recover-lock":
        return project.recover_stale_lock()
    if name == "reconcile-accounting":
        return project.reconcile_accounting()
    if name == "check-backend":
        from .vllm_backend import check_backend
        return check_backend(project)
    if name == "audit-input-budget":
        import os
        import subprocess
        from .render import variant_settings
        from .vllm_backend import backend_versions
        backend_versions(project)
        variant, _ = variant_settings(project, args.variant)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
        result = subprocess.run([project.config["backend"]["python"], "-m", "mri_exp.input_budget", "--root", str(project.root), "--variant", variant], cwd=project.root, env=env, capture_output=True, text=True, timeout=600)
        if result.returncode:
            project.write_json(f"state/budget-error-{variant}.json", {"return_code": result.returncode, "stderr": result.stderr[-4000:]})
            raise StopExperiment("CPU input budget audit failed; see the project budget-error log.")
        return json.loads(result.stdout.strip().splitlines()[-1])
    if name == "auto-qc":
        from .auto_qc import run_auto_qc
        return run_auto_qc(project, args.variant)
    if name == "cuda-preflight":
        from .vllm_backend import cuda_preflight, gpu_check
        if not args.confirm_gpu_use:
            raise StopExperiment("CUDA preflight requires explicit GPU authorization.")
        return cuda_preflight(project, gpu_check(project, args.gpu))
    if name in ("prepare-input-study", "input-study-status", "run-input-study"):
        from .input_study import prepare_study, study_status, run_study
        if name == "prepare-input-study":
            return prepare_study(project)
        if name == "input-study-status":
            return study_status(project)
        return run_study(project, args.gpu, args.confirm_gpu_use)
    if name == "serve-review":
        from .input_study import VARIANTS
        from .review_server import serve_review
        return serve_review(project, VARIANTS, args.port, args.seconds)
    if name in ("prepare-cpu", "install-cpu", "prepare-inference", "probe-inference-sizes", "install-inference"):
        if name in ("prepare-inference", "probe-inference-sizes", "install-inference"):
            raise StopExperiment("Legacy in-project inference installation is disabled for the Qwen3.5 vLLM backend.")
        from .environment import prepare_cpu, prepare_inference, install_plan, probe_inference_sizes
        if name == "prepare-cpu":
            return prepare_cpu(project)
        if name == "prepare-inference":
            return prepare_inference(project)
        if name == "probe-inference-sizes":
            return probe_inference_sizes(project)
        return install_plan(project, "state/cpu-environment-plan.json" if name == "install-cpu" else "state/inference-environment-plan.json")
    if name in ("preflight", "fetch-tables"):
        from .network import preflight, fetch_tables
        return preflight(project) if name == "preflight" else fetch_tables(project)
    if name in ("candidates", "review", "independent-review"):
        from .labels import build_candidates, review_candidates, independent_review
        if name == "candidates":
            return build_candidates(project)
        path = Path(args.decisions).expanduser().resolve()
        return review_candidates(project, path) if name == "review" else independent_review(project, path)
    if name == "shortlist":
        from .shortlist import build_shortlist
        if args.per_class <= 0 or args.per_class > 60:
            raise StopExperiment("Shortlist size must be between 1 and 60 per class.")
        return build_shortlist(project, args.per_class, args.exact_two_studies, args.name)
    if name in ("atlas-plan", "fetch-atlas"):
        from .atlas import atlas_plan, fetch_atlas
        return atlas_plan(project, args.partition, args.limit) if name == "atlas-plan" else fetch_atlas(project)
    if name in ("render", "image-review", "freeze-layout", "review-gallery"):
        from .render import render_cases, review_images, freeze_layout, build_review_gallery
        if name == "render":
            return render_cases(project, args.partition, args.limit, args.variant)
        if name == "image-review":
            return review_images(project, project.path(args.decisions), args.variant)
        if name == "review-gallery":
            return build_review_gallery(project, args.variant)
        return freeze_layout(project, args.reviewer, args.variant)
    if name in ("run", "record-smoke", "score"):
        from .inference import run_inference, record_smoke, score_run
        if name == "run":
            conditions = CONDITIONS if args.conditions == "all" else args.conditions.split(",")
            return run_inference(project, args.run_id, args.gpu, args.confirm_gpu_use, args.partition, args.limit, conditions, args.resume, args.variant, args.technical_smoke)
        if name == "record-smoke":
            return record_smoke(project, args.run_id, args.reviewer)
        return score_run(project, args.run_id)
    if name == "compare-inputs":
        from .comparison import compare_input_runs
        run_ids = [value.strip() for value in args.run_ids.split(",") if value.strip()]
        return compare_input_runs(project, args.comparison_id, run_ids)
    if name == "train-smoke":
        from .training import run_smoke
        return run_smoke(project, args.run_id, args.confirm_gpu_use)
    if name == "train-pilot":
        from .training import run_pilot
        return run_pilot(project, args.run_id, args.confirm_gpu_use)
    if name in ("prepare-training-data", "repair-training-data", "fallback-training-t2", "fetch-training-atlas", "render-training-data", "qc-training-data"):
        from .core import configure_environment, Project
        from .training_data import (
            TrainingProject,
            fallback_training_pair_to_t2,
            fetch_training_atlas,
            prepare_training_dataset,
            repair_training_selection,
            render_training_cases,
            run_training_qc,
        )
        training_config = __import__("json").loads((project.root / "training.json").read_text())
        project = TrainingProject(project.root, training_config)
        configure_environment(project)
        if name == "prepare-training-data":
            return prepare_training_dataset(project.root, training_config)
        if name == "repair-training-data":
            failed = [value.strip() for value in args.failed_studies.split(",") if value.strip()]
            return repair_training_selection(project, training_config, failed)
        if name == "fallback-training-t2":
            return fallback_training_pair_to_t2(project, training_config, args.case_id)
        # The root dispatcher already holds the project lock for mutating commands.
        if name == "fetch-training-atlas":
            return fetch_training_atlas(project, args.max_new)
        if name == "render-training-data":
            return render_training_cases(project, training_config)
        return run_training_qc(project, training_config)
    raise StopExperiment("Unsupported command.")


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        project = Project(args.root)
        project.guard()
        configure_environment(project)
        if args.command in ("recover-lock", "serve-review", "audit-input-budget"):
            result = dispatch(project, args)
        else:
            with project.lock():
                result = dispatch(project, args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (StopExperiment, FileNotFoundError, ImportError) as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
