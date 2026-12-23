import os
import signal
import time

from . import CONDITIONS
from .core import StopExperiment, digest, file_hash, read_json, read_rows, safe_id
from .evaluation import evaluate, parse_prediction
from .inputs import SYSTEM_PROMPT, QUESTION, build_items, model_content, protocol_digest
from .render import freeze_path, public_manifest_path, render_variant_digest, review_status, runtime_project, variant_settings
from .vllm_backend import (
    VLLMServer,
    backend_versions,
    chat_payload,
    check_backend,
    gpu_check,
    gpu_memory_used,
    image_data_url,
    model_spec,
)


def _alarm(_signum, _frame):
    raise StopExperiment("Experiment wall-clock budget expired; stopping this process only.")


def request_content(project, item):
    content = []
    image_index = 0
    texts = []
    for part in model_content(item):
        if part["type"] == "text":
            texts.append(part["text"])
            content.append(part)
        elif part["type"] == "image":
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": image_data_url(project, item["images"][image_index], item["image_hashes"][image_index])
                },
            })
            image_index += 1
        else:
            raise StopExperiment("Unknown model-content part.")
    if image_index != len(item["images"]):
        raise StopExperiment("Image count does not match the reviewed manifest.")
    if image_index > int(project.config["backend"]["image_limit"]):
        raise StopExperiment("Image count exceeds the authorized multimodal prompt limit.")
    text = "\n".join(texts)
    if len(text) > project.config["inference"]["max_text_chars"]:
        raise StopExperiment("Text exceeds the frozen character budget; do not truncate the prior report.")
    return content, text


def response_fields(response):
    choices = response.get("choices") if isinstance(response, dict) else None
    if not isinstance(choices, list) or len(choices) != 1:
        raise StopExperiment("vLLM returned an unexpected number of choices.")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        content = "\n".join(part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text")
    if not isinstance(content, str):
        raise StopExperiment("vLLM response is missing text content.")
    usage = response.get("usage") or {}
    return {
        "raw_output": content,
        "parsed": parse_prediction(content),
        "input_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "finish_reason": choices[0].get("finish_reason"),
    }


def run_inference(project, run_id, gpu, authorize, partition="development", limit=1, conditions=("complete",), resume=False, variant=None, technical_smoke=False):
    safe_id(run_id)
    if not authorize or gpu is None:
        raise StopExperiment("User must explicitly authorize one GPU; supply --gpu INDEX|auto --confirm-gpu-use.")
    if not conditions or len(set(conditions)) != len(conditions) or any(condition not in CONDITIONS for condition in conditions):
        raise StopExperiment("Unknown inference condition.")
    variant_name, _ = variant_settings(project, variant)
    project = runtime_project(project, variant_name)
    if technical_smoke and (limit != 1 or partition != "development" or list(conditions) != ["complete"]):
        raise StopExperiment("Technical smoke is limited to one development complete-input request.")
    all_cases = read_rows(project.path(public_manifest_path(variant_name)))
    cases = sorted((row for row in all_cases if row["partition"] == partition), key=lambda row: row["case_id"])[:limit]
    layout = render_variant_digest(project, variant_name)
    auto_review = (project.config.get("execution_policy") or {}).get("review_mode") == "automatic_unverified"
    if not cases or any((not auto_review and not technical_smoke and not row["qc_approved"]) or row.get("render_variant") != variant_name or row["layout_digest"] != layout for row in cases):
        raise StopExperiment("All selected cases require image review before inference.")
    if auto_review and any(row.get("qc_mode") != "automatic_unverified" or row.get("structural_qc_passed") is not True for row in cases):
        raise StopExperiment("Automatic execution requires the matching structural QC receipt.")
    case_input_digest = digest([{key: row[key] for key in ("case_id", "patient_uid", "study_t0", "study_t1", "prior_report", "modality", "interval_days")} for row in cases])
    reviews = review_status(project, variant_name, cases)
    if not auto_review and not technical_smoke and len(cases) > 1 and len(reviews) != len(cases):
        raise StopExperiment("Every selected case needs a current review record.")
    if not auto_review and len(cases) > 1:
        judgeable = sum(row.get("change_judgeable") == "change_judgeable" for row in reviews.values())
        if judgeable < int(project.config["render"]["review_change_judgeable_floor"]):
            raise StopExperiment("Change-judgeable coverage is below the reviewed floor.")
    if auto_review:
        if partition != "development":
            raise StopExperiment("Automatic unverified execution is restricted to the development study.")
        from .auto_qc import check_auto_qc
        auto = check_auto_qc(project, variant_name, all_cases)
        reviews = {row["case_id"]: {"coverage": "unverified", "change_judgeable": "unverified", "reviewer": "automatic_structural_qc"} for row in cases}
    else:
        auto = None
    frozen = project.path(freeze_path(variant_name))
    if partition == "pilot":
        if not frozen.exists() or read_json(frozen).get("variant") != variant_name or read_json(frozen)["protocol_digest"] != protocol_digest(project, variant_name):
            raise StopExperiment("Frozen protocol missing or changed.")
        if not {row["case_id"] for row in cases}.issubset(set(read_json(frozen)["pilot_case_ids"])):
            raise StopExperiment("Pilot cases differ from the frozen selection.")
        second_review = project.path("data/private/independent_review_summary.json")
        if second_review.exists() and not read_json(second_review)["minimum_gate_passed"]:
            raise StopExperiment("Independent label check did not pass.")
    if len(cases) > 1:
        smoke = project.path(f"state/smoke-approved-{variant_name}.json")
        if not smoke.exists() or read_json(smoke)["protocol_digest"] != protocol_digest(project, variant_name):
            raise StopExperiment("A reviewed single-case smoke run is required before expansion.")

    model = model_spec(project)
    versions = backend_versions(project)
    from .input_budget import check_budget
    budget = check_budget(project, all_cases, variant_name)
    backend = {"kind": project.config["backend"]["kind"], "versions": versions, "model_config_sha256": model["config_sha256"]}
    run_dir = f"results/{run_id}"
    run_path = project.path(run_dir + "/run.json")
    prediction_path = project.path(run_dir + "/predictions.jsonl")
    expected_uuid = None
    if run_path.exists():
        if not resume:
            raise StopExperiment("Run ID already exists; use --resume only for an interrupted matching run.")
        run = read_json(run_path)
        public_manifest = all_cases
        if run.get("public_manifest_digest") != digest(public_manifest):
            raise StopExperiment("Resume public manifest changed.")
        if run.get("case_ids") != [row["case_id"] for row in cases] or run.get("conditions") != list(conditions) or run.get("partition") != partition:
            raise StopExperiment("Resume changes the selected cases, conditions, or partition.")
        if run.get("render_variant") != variant_name:
            raise StopExperiment("Resume changes the render variant.")
        if run.get("technical_smoke", False) != technical_smoke:
            raise StopExperiment("Resume changes the smoke/review scope.")
        if run.get("auto_qc_digest") != (digest(auto) if auto else None):
            raise StopExperiment("Resume changes the QC evidence.")
        if run.get("protocol_digest") != protocol_digest(project, variant_name) or run.get("backend") != backend:
            raise StopExperiment("Resume changes the frozen protocol or backend.")
        expected_uuid = run["gpu"]["uuid"]
    else:
        run = {
            "run_id": run_id,
            "case_ids": [row["case_id"] for row in cases],
            "conditions": list(conditions),
            "partition": partition,
            "render_variant": variant_name,
            "case_input_digest": case_input_digest,
            "prompts": [SYSTEM_PROMPT, QUESTION],
            "technical_smoke": technical_smoke,
            "budget_digest": budget["digest"],
            "review_snapshot": {key: {field: value for field, value in row.items() if field in ("coverage", "change_judgeable", "reviewer")} for key, row in reviews.items()},
            "review_mode": "automatic_unverified" if auto_review else "human_review",
            "auto_qc_digest": digest(auto) if auto else None,
            "auto_qc_snapshot": [{key: value for key, value in row.items() if key in ("case_id", "checks", "warnings", "empty_panels", "lesion_visibility", "change_judgeability")} for row in auto["cases"]] if auto else None,
            "model": model,
            "backend": backend,
            "protocol_digest": protocol_digest(project, variant_name),
            "public_manifest_digest": digest(all_cases),
            "status": "starting",
            "config": project.config,
            "resume_count": 0,
        }
    wanted = {(row["case_id"], condition) for row in cases for condition in conditions}
    items = [
        item
        for condition in conditions
        for item in build_items(all_cases, condition, variant_name)
        if item["case_id"] in {row["case_id"] for row in cases}
    ]
    completed = set()
    if prediction_path.exists():
        for row in read_rows(prediction_path):
            key = (row.get("case_id"), row.get("condition"))
            if key in completed or key not in wanted:
                raise StopExperiment("Existing predictions contain duplicate or unexpected requests.")
            completed.add(key)
    elif resume:
        completed = set()
    pending = [item for item in items if (item["case_id"], item["condition"]) not in completed]
    if not pending:
        return {"run_id": run_id, "status": run["status"], "cases": len(cases), "conditions": list(conditions), "resumed_items": 0}

    snapshot = gpu_check(project, gpu, expected_uuid=expected_uuid)
    if not run_path.exists():
        project.path(run_dir).mkdir(parents=True, exist_ok=False)
    run["gpu"] = snapshot
    run["pid"] = os.getpid()
    run["status"] = "starting"
    if resume:
        run["resume_count"] = int(run.get("resume_count", 0)) + 1
    project.write_json(run_dir + "/run.json", run)

    server = VLLMServer(project, snapshot["uuid"], run_id, snapshot.get("pids", []))
    previous_term_handler = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _alarm)
    if hasattr(signal, "setitimer"):
        signal.signal(signal.SIGALRM, _alarm)
        signal.setitimer(signal.ITIMER_REAL, project.config["inference"]["max_seconds"])
    try:
        print(f"START {run_id}: {len(pending)} requests on GPU {snapshot['index']}", flush=True)
        server.start()
        run.update({"server_pid": server.process.pid, "server_port": server.port, "server_command": server.command, "server_log": str(server.log_path.relative_to(project.root))})
        loaded = server.sample_memory() if project.config.get("execution_policy") else gpu_memory_used(project, snapshot["uuid"])
        experiment_loaded = loaded
        if loaded > project.config["gpu_memory_limit_gib"] * 1024:
            raise StopExperiment("vLLM loaded above the authorized GPU memory limit.")
        if experiment_loaded > (project.config.get("execution_policy") or {}).get("max_experiment_mib", float("inf")):
            raise StopExperiment("Experiment-owned VRAM exceeded the shared-GPU ceiling.")
        run.update({"status": "running", "gpu_memory_after_start_mib": loaded, "experiment_gpu_memory_after_start_mib": experiment_loaded, "max_observed_gpu_memory_mib": loaded})
        project.write_json(run_dir + "/run.json", run)
        for item in pending:
            key = (item["case_id"], item["condition"])
            public = {field: value for field, value in item.items() if field != "prior_report"}
            if item.get("error"):
                project.append(run_dir + "/predictions.jsonl", {
                    **public, "raw_output": "", "parsed": None, "input_tokens": None, "output_tokens": None,
                    "finish_reason": None, "error": item["error"], "elapsed_seconds": 0, "max_observed_gpu_memory_mib": 0,
                })
                completed.add(key)
                continue
            content, text = request_content(project, item)
            payload = chat_payload(project, item, content)
            started = time.monotonic()
            try:
                response = server.chat(payload)
            except Exception as exc:
                run.setdefault("attempt_errors", []).append({
                    "case_id": item["case_id"], "condition": item["condition"], "error_type": type(exc).__name__,
                })
                project.write_json(run_dir + "/run.json", run)
                raise
            elapsed = time.monotonic() - started
            result = response_fields(response)
            used = server.sample_memory() if project.config.get("execution_policy") else gpu_memory_used(project, snapshot["uuid"])
            experiment_used = used
            run["max_observed_gpu_memory_mib"] = max(int(run["max_observed_gpu_memory_mib"]), used)
            run["max_experiment_gpu_memory_mib"] = max(int(run.get("max_experiment_gpu_memory_mib", 0)), experiment_used)
            project.append(run_dir + "/predictions.jsonl", {
                **public, **result, "error": None, "elapsed_seconds": elapsed,
                "max_observed_gpu_memory_mib": used, "text_chars": len(text),
                "experiment_gpu_memory_mib": experiment_used,
                "image_count": len(item["images"]),
                "request_audit": {"prior_report_included": item["include_prior"], "display_labels": item["display_labels"], "public_fields_only": True},
                "input_budget": next((row for row in budget["requests"] if row["case_id"] == item["case_id"] and row["condition"] == item["condition"]), None),
                "prompt_digest": digest({"content": [part for part in content if part["type"] == "text"]}),
            })
            completed.add(key)
            print(f"PROGRESS {run_id}: {len(completed)}/{len(wanted)}; condition={item['condition']}; valid_json={result['parsed'] is not None}; gpu_mib={used}", flush=True)
            if used > project.config["gpu_memory_limit_gib"] * 1024:
                raise StopExperiment("Observed GPU memory exceeded the authorized limit.")
        run["status"] = "completed"
        run["completed_items"] = len(completed)
    except BaseException as exc:
        run["status"] = "failed"
        run["error_type"] = type(exc).__name__
        raise
    finally:
        if hasattr(signal, "setitimer"):
            signal.setitimer(signal.ITIMER_REAL, 0)
        cleanup_error = None
        try:
            server.stop()
        except Exception as exc:
            cleanup_error = type(exc).__name__
        run["server_exit_code"] = server.process.poll() if server.process else None
        run["gpu_processes_released"] = server.gpu_processes_released
        run["max_observed_gpu_memory_mib"] = max(run.get("max_observed_gpu_memory_mib", 0), server.max_memory_mib)
        run["max_experiment_gpu_memory_mib"] = max(run.get("max_experiment_gpu_memory_mib", 0), server.max_memory_mib)
        run["memory_sampling_seconds"] = 1
        run["memory_limit_hit"] = server.memory_limit_hit
        run["memory_monitor_error"] = server.monitor_error
        if project.config.get("execution_policy"):
            run["memory_scope"] = "experiment_process_group_only"
            run["max_device_gpu_memory_mib"] = server.max_device_memory_mib
            run["min_device_free_mib"] = server.min_free_mib
            run["owned_gpu_pids"] = sorted(server.owned_pids)
            run["other_gpu_pids_after"] = server.remaining_gpu_pids
            run["baseline_pids_survived"] = server.baseline_pids_survived
        if server.memory_limit_hit or server.monitor_error:
            run["status"] = "failed"
        if cleanup_error:
            run["cleanup_error_type"] = cleanup_error
            run["status"] = "failed"
        project.write_json(run_dir + "/run.json", run)
        signal.signal(signal.SIGTERM, previous_term_handler)
    if run.get("cleanup_error_type"):
        raise StopExperiment("vLLM process cleanup failed.")
    if run.get("memory_limit_hit") or run.get("memory_monitor_error"):
        raise StopExperiment("Memory monitor stopped the run; inspect the resource record.")
    if run.get("gpu_processes_released") is not True:
        raise StopExperiment("GPU worker cleanup was not confirmed.")
    print(f"FINISHED {run_id}: status={run['status']}; GPU workers released", flush=True)
    return {"run_id": run_id, "status": run["status"], "cases": len(cases), "conditions": list(conditions), "attempted_items": len(pending)}


def record_smoke(project, run_id, reviewer):
    safe_id(run_id)
    run = read_json(project.path(f"results/{run_id}/run.json"))
    variant_name = run.get("render_variant")
    if run["status"] != "completed" or len(run["case_ids"]) != 1 or run["protocol_digest"] != protocol_digest(project, variant_name):
        raise StopExperiment("Smoke approval requires one completed case using the current protocol.")
    predictions = read_rows(project.path(f"results/{run_id}/predictions.jsonl"))
    if len(predictions) != 1 or predictions[0].get("condition") != "complete" or predictions[0].get("error") or not predictions[0].get("parsed"):
        raise StopExperiment("Smoke approval requires one valid JSON complete-input prediction.")
    expected_images = runtime_project(project, variant_name).config["backend"]["image_limit"]
    audit = predictions[0].get("request_audit", {})
    if predictions[0].get("image_count") != expected_images or not audit.get("prior_report_included") or not audit.get("public_fields_only"):
        raise StopExperiment("Smoke request audit is incomplete.")
    if run.get("cleanup_error_type") or run.get("server_exit_code") not in (0, -15) or run.get("gpu_processes_released") is not True:
        raise StopExperiment("Smoke server cleanup was not verified.")
    if run.get("max_observed_gpu_memory_mib", float("inf")) >= project.config["gpu_memory_limit_gib"] * 1024:
        raise StopExperiment("Smoke exceeded GPU memory bounds.")
    receipt = {
        "run_id": run_id, "reviewer": reviewer, "render_variant": variant_name, "protocol_digest": run["protocol_digest"],
        "gpu_uuid": run["gpu"]["uuid"], "model_config_sha256": run["model"]["config_sha256"],
    }
    project.write_json(f"state/smoke-approved-{variant_name}.json", receipt)
    return receipt


def score_run(project, run_id):
    safe_id(run_id)
    run = read_json(project.path(f"results/{run_id}/run.json"))
    labels = [row for row in read_rows(project.path("data/private/selected_cases.jsonl")) if row["case_id"] in run["case_ids"]]
    if {row["case_id"] for row in labels} != set(run["case_ids"]):
        raise StopExperiment("Run labels missing.")
    path = project.path(f"results/{run_id}/predictions.jsonl")
    predictions = read_rows(path) if path.exists() else []
    result = evaluate(predictions, labels, conditions=run["conditions"])
    result["run_status"] = run["status"]
    result["render_variant"] = run.get("render_variant")
    result["review_snapshot"] = run.get("review_snapshot", {})
    review_path = project.path("data/private/independent_review_summary.json")
    result["label_review"] = read_json(review_path) if review_path.exists() else {"independent_review_completed": False, "status": "single_reviewer_report_supported"}
    if run.get("review_mode") == "automatic_unverified":
        result["label_review"] = {"independent_review_completed": False, "status": "report_supported_labels_automatic_structural_qc_only"}
    latencies = [row["elapsed_seconds"] for row in predictions if row.get("elapsed_seconds") is not None and not row.get("error")]
    result["resources"] = {
        "max_observed_gpu_memory_mib": run.get("max_observed_gpu_memory_mib"),
        "latency_seconds": sorted(latencies),
        "gpu_uuid": run.get("gpu", {}).get("uuid"),
    }
    project.write_json(f"results/{run_id}/metrics.json", result)
    project.write_rows(f"results/{run_id}/errors.jsonl", result["errors"], replace=True)
    lines = [
        "# Qwen3.5-4B baseline results", "",
        "Report-supported references. Missing/invalid predictions count as failures.", "",
        "| Partition | Condition | n | Macro-F1 | Balanced accuracy | JSON validity |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for partition, values in result["partitions"].items():
        for condition, metrics in values.items():
            lines.append(f"| {partition} | {condition} | {metrics['n']} | {metrics['macro_f1']:.4f} | {metrics['balanced_accuracy']:.4f} | {metrics['valid_json_rate']:.4f} |")
    payload = ("\n".join(lines) + "\n").encode()
    project.guard(len(payload))
    project.path(f"results/{run_id}/summary.md").write_bytes(payload)
    return {"run_id": run_id, "metrics": f"results/{run_id}/metrics.json", "error_rows": len(result["errors"])}
