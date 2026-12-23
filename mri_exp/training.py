import gc
import contextlib
import importlib.metadata
import json
import os
import random
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from .core import Project, StopExperiment, digest, file_hash, read_json, read_rows, safe_id
from .inputs import QUESTION, SYSTEM_PROMPT, build_items, model_content
from .render import public_manifest_path, runtime_project
from .vllm_backend import _gpu_inventory, gpu_check


TARGET_FIELDS = {"finding", "location", "change"}
REQUIRED_VERSIONS = ("torch", "transformers", "peft", "bitsandbytes", "accelerate")


def canonical_target(row):
    missing = TARGET_FIELDS.difference(row)
    if missing:
        raise StopExperiment("Training reference is missing required target fields.")
    target = {name: row[name] for name in ("finding", "location", "change")}
    if any(not isinstance(value, str) or not value.strip() for value in target.values()):
        raise StopExperiment("Training reference contains an empty target field.")
    if target["change"] not in ("new", "resolved", "increased", "decreased", "stable"):
        raise StopExperiment("Training reference contains an invalid change label.")
    return target


def target_text(target):
    return json.dumps(target, ensure_ascii=False, separators=(",", ":"))


def validate_training_config(project, config, profile_name):
    if Path(config.get("project_root", "")) != project.root or config.get("schema_version") != 1:
        raise StopExperiment("Training configuration root or schema is invalid.")
    if config.get("model_path") != project.config["model_path"] or profile_name not in config.get("profiles", {}):
        raise StopExperiment("Training model or profile differs from the frozen model.")
    runtime = config["runtime"]
    if Path(runtime.get("python", "")).resolve() != Path(sys.executable).resolve():
        raise StopExperiment("Training must run under the project-local training interpreter.")
    if not Path(runtime.get("shared_site_packages", "")).is_dir():
        raise StopExperiment("Read-only shared runtime site-packages directory is missing.")
    resources = config["resources"]
    if resources.get("gpu_index") != 0 or not 0.5 <= float(resources.get("process_memory_fraction", 0)) <= 0.92:
        raise StopExperiment("Training is authorized only on GPU 0 with a bounded allocator fraction.")
    if resources.get("minimum_device_free_mib", 0) < 3072 or resources.get("maximum_temperature_c", 100) > 90:
        raise StopExperiment("Training device safety floors are invalid.")
    if not config["quantization"].get("load_in_4bit") or config["quantization"].get("compute_dtype") != "bfloat16":
        raise StopExperiment("This pilot requires 4-bit base loading with BF16 compute.")
    lora = config["lora"]
    if lora.get("rank") != 16 or lora.get("alpha") != 32 or lora.get("freeze_visual") is not True:
        raise StopExperiment("Smoke LoRA configuration changed from the frozen pilot.")
    if not lora.get("target_modules_regex", "").startswith(".*language_model"):
        raise StopExperiment("LoRA targets must remain restricted to the language model.")
    profile = config["profiles"][profile_name]
    if profile_name == "smoke":
        if profile.get("max_optimizer_steps") != 20 or profile.get("gradient_accumulation_steps") != 1:
            raise StopExperiment("Smoke must use exactly 20 optimizer steps and one micro-batch per step.")
        if profile.get("scope") != "existing_development_overfit_smoke":
            raise StopExperiment("Smoke scope is not marked as development overfit only.")
    if profile_name == "pilot":
        if profile.get("scope") != "100_pair_patient_disjoint_automatic_report_pilot":
            raise StopExperiment("Pilot scope changed from the frozen 100-pair exploratory design.")
        if not 1 <= int(profile.get("epochs", 0)) <= 10:
            raise StopExperiment("Pilot epoch count is outside the accepted exploratory range.")
        if not 1 <= int(profile.get("samples_per_class_per_epoch", 0)) <= 20:
            raise StopExperiment("Pilot class sampling count is outside the accepted exploratory range.")
        if not 1 <= int(profile.get("gradient_accumulation_steps", 0)) <= 8:
            raise StopExperiment("Pilot gradient accumulation is outside the accepted range.")
        if not 0 < float(profile.get("learning_rate", 0)) <= 0.0002:
            raise StopExperiment("Pilot learning rate exceeds the frozen LoRA safety range.")
        if int(profile.get("evaluation_max_new_tokens", 0)) != 192:
            raise StopExperiment("Pilot generation budget changed.")
    return profile


def protocol_digest(project, config, profile_name, public_rows, private_rows, versions):
    training_source = Path(__file__).resolve()
    return digest({
        "training_config": config,
        "profile": profile_name,
        "model_path": config["model_path"],
        "model_config_sha256": file_hash(Path(config["model_path"]) / "config.json"),
        "processor_files": {
            name: file_hash(Path(config["model_path"]) / name)
            for name in ("preprocessor_config.json", "tokenizer_config.json", "tokenizer.json", "chat_template.jinja")
            if (Path(config["model_path"]) / name).is_file()
        },
        "versions": versions,
        "prompt": [SYSTEM_PROMPT, QUESTION],
        "target_fields": sorted(TARGET_FIELDS),
        "public_manifest_digest": digest(public_rows),
        "private_reference_digest": digest([
            {key: row.get(key) for key in ("case_id", "patient_uid", *sorted(TARGET_FIELDS))}
            for row in private_rows
        ]),
        "training_source_sha256": file_hash(training_source),
        "inputs_source_sha256": file_hash(training_source.parent / "inputs.py"),
        "core_source_sha256": file_hash(training_source.parent / "core.py"),
    })


def check_versions(project, config):
    observed = {}
    for package in REQUIRED_VERSIONS:
        try:
            observed[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            raise StopExperiment(f"Required isolated training package is missing: {package}") from None
    expected = config["runtime"]["versions"]
    if observed != expected:
        raise StopExperiment(f"Training runtime versions changed: observed={observed}, expected={expected}")
    return observed


def check_gpu_identity_and_inventory(snapshot, config, process_pid=None):
    if snapshot["uuid"] != config["resources"]["gpu_uuid"]:
        raise StopExperiment("GPU UUID differs from the frozen training device.")
    row = next((value for value in _gpu_inventory() if value["uuid"] == snapshot["uuid"]), None)
    if row is None:
        raise StopExperiment("Authorized training GPU disappeared.")
    permitted = {str(process_pid)} if process_pid is not None else set()
    unexpected = set(row.get("pids", [])).difference(permitted)
    if unexpected:
        raise StopExperiment("Another process appeared on GPU 0; stopping this experiment without touching it.")
    temperatures = subprocess.run(
        ["nvidia-smi", "-i", str(snapshot["index"]), "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=10,
    ).stdout.strip()
    try:
        temperature = int(temperatures.splitlines()[0])
    except (ValueError, IndexError):
        raise StopExperiment("Unable to read training GPU temperature.") from None
    if temperature > int(config["resources"]["maximum_temperature_c"]):
        raise StopExperiment("Training GPU temperature exceeded the safety ceiling.")
    return row, temperature


def load_training_rows(project, variant):
    public_rows = read_rows(project.path(public_manifest_path(variant)))
    private_rows = read_rows(project.path("data/private/selected_cases.jsonl"))
    if len({row["case_id"] for row in public_rows}) != len(public_rows):
        raise StopExperiment("Duplicate public training case IDs.")
    if len({row["case_id"] for row in private_rows}) != len(private_rows):
        raise StopExperiment("Duplicate private training case IDs.")
    public_by_id = {row["case_id"]: row for row in public_rows}
    private_by_id = {row["case_id"]: row for row in private_rows}
    if set(public_by_id) != set(private_by_id) or len(public_rows) != 12:
        raise StopExperiment("Smoke requires the exact frozen set of 12 development pairs.")
    for case_id, row in public_by_id.items():
        if row.get("render_variant") != variant or row.get("structural_qc_passed") is not True:
            raise StopExperiment("Smoke input manifest is not structurally approved for this variant.")
        if row.get("patient_uid") != private_by_id[case_id].get("patient_uid"):
            raise StopExperiment("Public and private patient identities differ.")
        canonical_target(private_by_id[case_id])
    return public_rows, private_rows


def smoke_order(private_rows, steps, seed):
    if steps <= 0:
        raise StopExperiment("Training step count must be positive.")
    generator = random.Random(seed)
    ids = sorted(row["case_id"] for row in private_rows)
    order = []
    while len(order) < steps:
        epoch = list(ids)
        generator.shuffle(epoch)
        order.extend(epoch)
    return order[:steps]


def mask_prompt_prefix(prompt_ids, full_ids):
    prompt_len = int(prompt_ids.shape[-1])
    if prompt_len >= int(full_ids.shape[-1]) or not (full_ids[:, :prompt_len] == prompt_ids).all():
        raise StopExperiment("Assistant completion does not follow the exact frozen prompt prefix.")
    labels = full_ids.clone()
    labels[:, :prompt_len] = -100
    if int((labels != -100).sum()) <= 0:
        raise StopExperiment("No supervised target tokens remain after prompt masking.")
    return labels, prompt_len


def summarize_steps(rows):
    losses = [float(row["loss"]) for row in rows]
    if not losses:
        raise StopExperiment("No completed training steps were recorded.")
    elapsed = sum(float(row["elapsed_seconds"]) for row in rows)
    return {
        "optimizer_steps_completed": len(rows),
        "first_loss": losses[0],
        "last_loss": losses[-1],
        "minimum_loss": min(losses),
        "mean_loss": sum(losses) / len(losses),
        "total_step_seconds": elapsed,
        "mean_seconds_per_step": elapsed / len(rows),
    }


def _load_images(project, item):
    from PIL import Image

    images = []
    try:
        for relative, expected in zip(item["images"], item["image_hashes"]):
            path = project.path(relative)
            if file_hash(path) != expected:
                raise StopExperiment("Training image hash changed.")
            with Image.open(path) as source:
                images.append(source.convert("RGB"))
        return images
    except BaseException:
        for image in images:
            image.close()
        raise


def _encoded_sample(project, processor, item, target, profile):
    images = _load_images(project, item)
    try:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": model_content(item)},
        ]
        prompt_text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        full_text = processor.apply_chat_template(
            messages + [{"role": "assistant", "content": target}],
            tokenize=False, add_generation_prompt=False, enable_thinking=False,
        )
        image_kwargs = {"size": {"longest_edge": 1300000, "shortest_edge": 65536}}
        prompt = processor(text=[prompt_text], images=images, return_tensors="pt", **image_kwargs)
        full = processor(text=[full_text], images=images, return_tensors="pt", **image_kwargs)
        labels, prompt_len = mask_prompt_prefix(prompt["input_ids"], full["input_ids"])
        full["labels"] = labels
        length = int(full["input_ids"].shape[-1])
        if length > int(profile["max_length"]):
            raise StopExperiment("Training sample exceeds the frozen maximum sequence length.")
        return full, {
            "sequence_tokens": length,
            "prompt_tokens": prompt_len,
            "supervised_tokens": int((labels != -100).sum()),
            "image_count": len(images),
        }
    finally:
        for image in images:
            image.close()


def multimodal_position_kwargs(batch):
    """Require processor-produced M-RoPE inputs for multimodal training."""
    missing = [key for key in ("image_grid_thw", "mm_token_type_ids") if batch.get(key) is None]
    if missing:
        raise StopExperiment(
            "Multimodal training batch is missing position inputs: " + ", ".join(missing)
        )
    return {
        "image_grid_thw": batch["image_grid_thw"],
        "mm_token_type_ids": batch["mm_token_type_ids"],
    }


def _target_loss(model, base_model, batch, prompt_len, torch):
    # Compute LM logits only where the causal shift predicts supervised
    # answer tokens.  The complete prompt remains visible to the language
    # model, while the full vocabulary head is not run for prompt positions.
    position_kwargs = multimodal_position_kwargs(batch)
    encoder_output = base_model.model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        mm_encoder_outputs=batch["mm_encoder_outputs"],
        image_grid_thw=position_kwargs["image_grid_thw"],
        mm_token_type_ids=position_kwargs["mm_token_type_ids"],
        use_cache=False,
    )
    sequence_len = int(batch["input_ids"].shape[-1])
    if prompt_len <= 0 or sequence_len <= prompt_len:
        raise StopExperiment("Training target has no causal prediction positions.")
    target_hidden = encoder_output.last_hidden_state[:, prompt_len - 1:sequence_len - 1, :]
    target_labels = batch["labels"][:, prompt_len:sequence_len]
    logits = base_model.lm_head(target_hidden).float()
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        target_labels.reshape(-1),
        ignore_index=-100,
        reduction="mean",
    )
    return loss, encoder_output, target_hidden, target_labels, logits


def _model_runtime(project, config, profile, run_dir, total_optimizer_steps=None):
    # Import after validation and CUDA environment setup.
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForImageTextToText, BitsAndBytesConfig, get_cosine_schedule_with_warmup
    import torch

    torch.manual_seed(int(profile["seed"]))
    torch.cuda.manual_seed_all(int(profile["seed"]))
    torch.cuda.set_per_process_memory_fraction(float(config["resources"]["process_memory_fraction"]), 0)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=config["quantization"]["quant_type"],
        bnb_4bit_use_double_quant=bool(config["quantization"]["double_quant"]),
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        config["model_path"],
        local_files_only=True,
        quantization_config=quantization,
        dtype=torch.bfloat16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    for name, parameter in model.named_parameters():
        if ".visual." in name or ".vision_" in name:
            parameter.requires_grad_(False)
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    lora = config["lora"]
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(lora["rank"]),
        lora_alpha=int(lora["alpha"]),
        lora_dropout=float(lora["dropout"]),
        target_modules=lora["target_modules_regex"],
        bias="none",
    )
    model = get_peft_model(model, peft_config)
    trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not trainable:
        raise StopExperiment("LoRA injection produced no trainable parameters.")
    bad_visual = [name for name, _ in trainable if ".visual." in name or ".vision_" in name]
    if bad_visual:
        raise StopExperiment("Visual encoder unexpectedly contains trainable parameters.")
    trainable_count = sum(parameter.numel() for _, parameter in trainable)
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    if not 1_000_000 <= trainable_count <= 100_000_000:
        raise StopExperiment("Trainable parameter count is outside the frozen LoRA safety range.")
    optimizer = torch.optim.AdamW(
        [parameter for _, parameter in trainable],
        lr=float(profile["learning_rate"]),
        weight_decay=float(profile["weight_decay"]),
    )
    steps = int(total_optimizer_steps if total_optimizer_steps is not None else profile["max_optimizer_steps"])
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(steps * float(profile["warmup_fraction"]))),
        num_training_steps=steps,
    )
    return {
        "model": model,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "torch": torch,
        "trainable_parameter_count": trainable_count,
        "total_parameter_count": total_parameters,
        "trainable_parameter_names_first": [name for name, _ in trainable[:8]],
    }


def run_smoke(project: Project, run_id: str, confirm_gpu_use: bool):
    safe_id(run_id)
    if not confirm_gpu_use:
        raise StopExperiment("QLoRA smoke requires explicit --confirm-gpu-use.")
    config = read_json(project.root / "training.json")
    profile_name = "smoke"
    profile = validate_training_config(project, config, profile_name)
    versions = check_versions(project, config)
    variant = config["render_variant"]
    project = runtime_project(project, variant)
    public_rows, private_rows = load_training_rows(project, variant)
    public_by_id = {row["case_id"]: row for row in public_rows}
    private_by_id = {row["case_id"]: row for row in private_rows}
    snapshot = gpu_check(project, 0)
    check_gpu_identity_and_inventory(snapshot, config)
    if snapshot.get("pids") or snapshot.get("utilization_gpu", 100) > 5:
        raise StopExperiment("GPU 0 must be idle before the exclusive smoke process starts.")
    run_dir = f"results/{run_id}"
    if project.path(run_dir).exists():
        raise StopExperiment("Training run ID already exists; preserve prior artifacts and use a new ID.")
    protocol = protocol_digest(project, config, profile_name, public_rows, private_rows, versions)
    project.guard(64_000_000)
    os.environ["CUDA_VISIBLE_DEVICES"] = snapshot['uuid']
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(config["resources"]["cpu_threads"])

    run = {
        "run_id": run_id,
        "status": "starting",
        "scope": profile["scope"],
        "claim_limit": "development_overfit_smoke_only_not_generalization",
        "profile": profile_name,
        "profile_config": profile,
        "training_config": config,
        "protocol_digest": protocol,
        "versions": versions,
        "gpu": snapshot,
        "pid": os.getpid(),
        "attempted_steps": 0,
        "completed_steps": 0,
    }
    project.write_json(f"{run_dir}/run.json", run)
    model_holder = None
    previous_term = None
    try:
        import torch
        from transformers import AutoProcessor

        torch.set_num_threads(int(config["resources"]["cpu_threads"]))
        properties = torch.cuda.get_device_properties(0)
        actual_uuid = str(properties.uuid)
        expected = config["resources"]["gpu_uuid"]
        if actual_uuid.removeprefix("GPU-") != expected.removeprefix("GPU-"):
            raise StopExperiment("CUDA process sees a different GPU UUID than the frozen device.")
        run["gpu"]["cuda_name"] = properties.name
        run["gpu"]["cuda_uuid"] = actual_uuid
        run["gpu"]["cuda_total_memory_bytes"] = int(properties.total_memory)
        run["gpu_memory_fraction"] = float(config["resources"]["process_memory_fraction"])
        run["status"] = "running"
        project.write_json(f"{run_dir}/run.json", run)
        processor = AutoProcessor.from_pretrained(config["model_path"], local_files_only=True)
        runtime = _model_runtime(project, config, profile, run_dir)
        model_holder = runtime
        model = runtime["model"]
        base_model = model.get_base_model()
        optimizer = runtime["optimizer"]
        scheduler = runtime["scheduler"]
        trainable_count = runtime["trainable_parameter_count"]
        total_parameters = runtime["total_parameter_count"]
        run.update({
            "trainable_parameter_count": trainable_count,
            "total_parameter_count": total_parameters,
            "trainable_fraction": trainable_count / total_parameters,
            "trainable_parameter_names_first": runtime["trainable_parameter_names_first"],
            "vision_encoder_graph": "frozen_then_detached_before_language_forward",
        })
        torch.cuda.reset_peak_memory_stats(0)
        run["gpu_memory_after_model_load"] = {
            "allocated_bytes": int(torch.cuda.memory_allocated(0)),
            "reserved_bytes": int(torch.cuda.memory_reserved(0)),
            "device_free_bytes": int(torch.cuda.mem_get_info(0)[0]),
        }
        project.write_json(f"{run_dir}/run.json", run)
        order = smoke_order(private_rows, profile["max_optimizer_steps"], profile["seed"])
        optimizer.zero_grad(set_to_none=True)
        for index, case_id in enumerate(order, start=1):
            public = public_by_id[case_id]
            target = target_text(canonical_target(private_by_id[case_id]))
            item = next(build_items([public], "complete", variant))
            if set(item).difference({
                "case_id", "patient_uid", "partition", "modality", "render_variant", "condition",
                "images", "display_labels", "image_hashes", "include_prior", "prior_report",
                "interval_days",
            }):
                raise StopExperiment("Unexpected training input field could leak private supervision.")
            encoded, audit = _encoded_sample(project, processor, item, target, profile)
            batch = {
                name: value.to("cuda:0")
                for name, value in encoded.items()
                if hasattr(value, "to")
            }
            pixel_values = batch.pop("pixel_values", None)
            image_grid_thw = batch.pop("image_grid_thw", None)
            if pixel_values is None or image_grid_thw is None:
                raise StopExperiment("A training sample is missing processor-produced image tensors.")
            batch["image_grid_thw"] = image_grid_thw
            # The visual tower is intentionally frozen.  Encoding it under no_grad
            # keeps its activation graph out of the language-only LoRA backward
            # pass while preserving the exact visual features used by inference.
            with torch.no_grad():
                image_features = base_model.model.get_image_features(
                    pixel_values, image_grid_thw, return_dict=True
                )
            batch["mm_encoder_outputs"] = {"image": image_features}
            started = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            prompt_len = int(audit["prompt_tokens"])
            loss, encoder_output, target_hidden, target_labels, logits = _target_loss(
                model, base_model, batch, prompt_len, torch
            )
            if not torch.isfinite(loss):
                raise StopExperiment("Training loss is missing or non-finite.")
            loss.backward()
            gradient_norm = float(torch.nn.utils.clip_grad_norm_(
                [parameter for parameter in model.parameters() if parameter.requires_grad], 1.0
            ))
            optimizer.step()
            scheduler.step()
            elapsed = time.monotonic() - started
            free_bytes = int(torch.cuda.mem_get_info(0)[0])
            free_mib = free_bytes // (1024 * 1024)
            if free_mib < int(config["resources"]["minimum_device_free_mib"]):
                raise StopExperiment("GPU device free memory fell below the training safety floor.")
            row, temperature = check_gpu_identity_and_inventory(snapshot, config, os.getpid())
            step = {
                "step": index,
                "case_id": case_id,
                "loss": float(loss.detach().cpu()),
                "elapsed_seconds": elapsed,
                "learning_rate": float(scheduler.get_last_lr()[0]),
                "gradient_norm_before_clip": gradient_norm,
                "allocated_bytes": int(torch.cuda.memory_allocated(0)),
                "reserved_bytes": int(torch.cuda.memory_reserved(0)),
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(0)),
                "device_free_mib": free_mib,
                "device_inventory_free_mib": int(row.get("free_mib")),
                "temperature_c": temperature,
                **audit,
            }
            project.append(f"{run_dir}/steps.jsonl", step)
            run["attempted_steps"] = index
            run["completed_steps"] = index
            run["last_step"] = {key: step[key] for key in (
                "step", "case_id", "loss", "elapsed_seconds", "peak_allocated_bytes",
                "peak_reserved_bytes", "device_free_mib", "temperature_c",
            )}
            project.write_json(f"{run_dir}/run.json", run)
            print(
                f"TRAIN {run_id} step={index}/{profile['max_optimizer_steps']} "
                f"loss={step['loss']:.6f} seconds={elapsed:.3f} "
                f"peak_alloc={step['peak_allocated_bytes']/2**30:.2f}GiB "
                f"free={free_mib}MiB temp={temperature}C",
                flush=True,
            )
            del (
                batch, encoded, encoder_output, target_hidden, target_labels, logits, loss,
                pixel_values, image_grid_thw, image_features,
            )
        rows = read_rows(project.path(f"{run_dir}/steps.jsonl"))
        summary = summarize_steps(rows)
        if summary["optimizer_steps_completed"] != profile["max_optimizer_steps"]:
            raise StopExperiment("Training stopped before completing the frozen smoke step count.")
        adapter_bytes = sum(parameter.numel() * parameter.element_size() for parameter in model.parameters() if parameter.requires_grad)
        project.guard(adapter_bytes * 2 + 32_000_000)
        checkpoint_dir = project.path(f"checkpoints/{run_id}/adapter")
        if checkpoint_dir.exists():
            raise StopExperiment("Training adapter path already exists.")
        checkpoint_dir.parent.mkdir(parents=True, exist_ok=False)
        model.save_pretrained(checkpoint_dir, safe_serialization=True)
        adapter_files = sorted(
            ({"name": path.name, "bytes": path.stat().st_size}
             for path in checkpoint_dir.iterdir() if path.is_file()),
            key=lambda row: row["name"],
        )
        run["adapter"] = {
            "path": str(checkpoint_dir.relative_to(project.root)),
            "files": adapter_files,
            "trainable_parameter_count": trainable_count,
        }
        run["summary"] = summary
        run["max_peak_allocated_bytes"] = max(row["peak_allocated_bytes"] for row in rows)
        run["max_peak_reserved_bytes"] = max(row["peak_reserved_bytes"] for row in rows)
        run["minimum_device_free_mib"] = min(row["device_free_mib"] for row in rows)
        run["maximum_temperature_c"] = max(row["temperature_c"] for row in rows)
        run["status"] = "completed"
        run["completed_at_epoch"] = time.time()
        project.write_json(f"{run_dir}/run.json", run)
        return {
            "run_id": run_id,
            "status": "completed",
            "summary": summary,
            "max_peak_allocated_gib": run["max_peak_allocated_bytes"] / 2**30,
            "max_peak_reserved_gib": run["max_peak_reserved_bytes"] / 2**30,
            "minimum_device_free_mib": run["minimum_device_free_mib"],
            "maximum_temperature_c": run["maximum_temperature_c"],
            "adapter": run["adapter"]["path"],
        }
    except BaseException as exc:
        run["status"] = "failed"
        run["error_type"] = type(exc).__name__
        run["error"] = str(exc)[:2000]
        run["failed_at_epoch"] = time.time()
        project.write_json(f"{run_dir}/run.json", run)
        raise
    finally:
        try:
            import torch
            if torch.cuda.is_initialized():
                torch.cuda.synchronize(0)
                torch.cuda.empty_cache()
        except Exception:
            pass
        model_holder = None
        gc.collect()


def load_pilot_rows(project, variant):
    public_rows = read_rows(project.path(f"data/training/public_cases_{variant}.jsonl"))
    private_rows = read_rows(project.path("data/training/selected.jsonl"))
    receipt = read_json(project.path(f"state/training-qc-{variant}.json"))
    if len(public_rows) != 100 or len(private_rows) != 100:
        raise StopExperiment("Pilot requires the frozen 100 training pairs.")
    if receipt.get("manifest_digest") != digest(public_rows) or receipt.get("selected_digest") != digest(private_rows):
        raise StopExperiment("Pilot training manifests changed after automatic structural QC.")
    if receipt.get("all_structural_checks_passed") is not True:
        raise StopExperiment("Pilot automatic structural QC did not pass.")
    public_by_id = {row["case_id"]: row for row in public_rows}
    private_by_id = {row["case_id"]: row for row in private_rows}
    if len(public_by_id) != 100 or len(private_by_id) != 100 or set(public_by_id) != set(private_by_id):
        raise StopExperiment("Pilot public and private case sets differ or contain duplicates.")
    if len({row["patient_uid"] for row in private_rows}) != 100:
        raise StopExperiment("Pilot training pairs are not patient-disjoint.")
    partitions = Counter(row["partition"] for row in private_rows)
    if partitions != {"train": 70, "validation": 15, "test": 15}:
        raise StopExperiment("Pilot patient partitions differ from 70/15/15.")
    for case_id, public in public_by_id.items():
        private = private_by_id[case_id]
        if public.get("structural_qc_passed") is not True or public.get("render_variant") != variant:
            raise StopExperiment("Pilot contains a case without passing structural QC.")
        for key in ("patient_uid", "study_t0", "study_t1", "modality", "interval_days", "prior_report", "partition"):
            if public[key] != private[key]:
                raise StopExperiment("Pilot public/private identity or input fields differ.")
        canonical_target(private)
    return public_rows, private_rows


def build_balanced_epochs(train_rows, epochs, samples_per_class, seed):
    grouped = {}
    for change in ("new", "resolved", "increased", "decreased", "stable"):
        rows = sorted((row for row in train_rows if row["change"] == change), key=lambda row: row["case_id"])
        if not rows:
            raise StopExperiment("Pilot training partition lacks a required change class.")
        grouped[change] = rows
    generator = random.Random(seed)
    result = []
    for _ in range(epochs):
        epoch_ids = []
        for change in ("new", "resolved", "increased", "decreased", "stable"):
            pool = grouped[change]
            if len(pool) >= samples_per_class:
                selected = generator.sample(pool, samples_per_class)
            else:
                selected = [generator.choice(pool) for _ in range(samples_per_class)]
            epoch_ids.extend(row["case_id"] for row in selected)
        generator.shuffle(epoch_ids)
        result.append(epoch_ids)
    return result


def _model_batch(project, processor, item, target, profile, torch, base_model):
    encoded, audit = _encoded_sample(project, processor, item, target, profile)
    batch = {name: value.to("cuda:0") for name, value in encoded.items() if hasattr(value, "to")}
    pixel_values = batch.pop("pixel_values", None)
    image_grid_thw = batch.pop("image_grid_thw", None)
    if pixel_values is None or image_grid_thw is None:
        raise StopExperiment("A pilot training sample is missing image tensors.")
    batch["image_grid_thw"] = image_grid_thw
    with torch.no_grad():
        image_features = base_model.model.get_image_features(pixel_values, image_grid_thw, return_dict=True)
    batch["mm_encoder_outputs"] = {"image": image_features}
    return batch, audit, pixel_values, image_grid_thw, image_features


def _validation_loss(model, base_model, project, processor, variant, public_by_id, private_by_id, rows, profile, torch):
    model.eval()
    weighted_loss, supervised_total = 0.0, 0
    try:
        with torch.no_grad():
            for row in sorted(rows, key=lambda item: item["case_id"]):
                case_id = row["case_id"]
                item = next(build_items([public_by_id[case_id]], "complete", variant))
                target = target_text(canonical_target(private_by_id[case_id]))
                batch, audit, pixel_values, image_grid_thw, image_features = _model_batch(
                    project, processor, item, target, profile, torch, base_model
                )
                loss, encoder_output, target_hidden, target_labels, logits = _target_loss(
                    model, base_model, batch, int(audit["prompt_tokens"]), torch
                )
                count = int((target_labels != -100).sum())
                weighted_loss += float(loss.detach().cpu()) * count
                supervised_total += count
                del batch, audit, pixel_values, image_grid_thw, image_features
                del loss, encoder_output, target_hidden, target_labels, logits
        return weighted_loss / supervised_total
    finally:
        model.train()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()


def _generate_predictions(model, base_model, project, processor, variant, public_rows, private_by_id, condition, use_adapter, profile, torch):
    from .evaluation import parse_prediction

    model.eval()
    predictions = []
    context = contextlib.nullcontext() if use_adapter else model.disable_adapter()
    with context, torch.no_grad():
        for row in sorted(public_rows, key=lambda item: item["case_id"]):
            case_id = row["case_id"]
            item = next(build_items([row], "complete", variant))
            images = _load_images(project, item)
            started = time.monotonic()
            error, raw_output = None, ""
            try:
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": model_content(item)},
                ]
                prompt_text = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                encoded = processor(
                    text=[prompt_text],
                    images=images,
                    return_tensors="pt",
                    size={"longest_edge": 1300000, "shortest_edge": 65536},
                )
                input_length = int(encoded["input_ids"].shape[-1])
                inputs = {name: value.to("cuda:0") for name, value in encoded.items() if hasattr(value, "to")}
                eos = processor.tokenizer.eos_token_id
                generated = model.generate(
                    **inputs,
                    max_new_tokens=int(profile["evaluation_max_new_tokens"]),
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=eos,
                    pad_token_id=processor.tokenizer.pad_token_id or eos,
                )
                raw_output = processor.tokenizer.decode(
                    generated[0, input_length:], skip_special_tokens=True
                ).strip()
                del generated, inputs, encoded
            except Exception as exc:
                error = type(exc).__name__
                if torch.cuda.is_initialized():
                    torch.cuda.empty_cache()
            finally:
                for image in images:
                    image.close()
            elapsed = time.monotonic() - started
            predictions.append({
                "case_id": case_id,
                "condition": condition,
                "raw_output": raw_output,
                "parsed": parse_prediction(raw_output) if error is None else None,
                "error": error,
                "elapsed_seconds": elapsed,
                "adapter_enabled": use_adapter,
            })
            print(
                f"PILOT_EVAL {condition} {len(predictions)}/{len(public_rows)} "
                f"valid={predictions[-1]['parsed'] is not None} seconds={elapsed:.2f}",
                flush=True,
            )
    return predictions


def run_pilot(project: Project, run_id: str, confirm_gpu_use: bool, skip_evaluation: bool = False):
    from .evaluation import evaluate

    safe_id(run_id)
    if not confirm_gpu_use:
        raise StopExperiment("Pilot training requires explicit --confirm-gpu-use.")
    config = read_json(project.root / "training.json")
    profile_name = "pilot"
    profile = validate_training_config(project, config, profile_name)
    versions = check_versions(project, config)
    variant = config["render_variant"]
    project = runtime_project(project, variant)
    public_rows, private_rows = load_pilot_rows(project, variant)
    public_by_id = {row["case_id"]: row for row in public_rows}
    private_by_id = {row["case_id"]: row for row in private_rows}
    train_rows = [row for row in private_rows if row["partition"] == "train"]
    validation_rows = [row for row in private_rows if row["partition"] == "validation"]
    test_rows = [row for row in private_rows if row["partition"] == "test"]
    test_public = [public_by_id[row["case_id"]] for row in test_rows]
    epochs = build_balanced_epochs(
        train_rows,
        int(profile["epochs"]),
        int(profile["samples_per_class_per_epoch"]),
        int(profile["seed"]),
    )
    samples_per_epoch = int(profile["samples_per_class_per_epoch"]) * 5
    accumulation = int(profile["gradient_accumulation_steps"])
    if samples_per_epoch % accumulation:
        raise StopExperiment("Pilot samples per epoch must divide evenly across gradient accumulation.")
    total_optimizer_steps = len(epochs) * samples_per_epoch // accumulation

    snapshot = gpu_check(project, 0)
    check_gpu_identity_and_inventory(snapshot, config)
    if snapshot.get("pids") or snapshot.get("utilization_gpu", 100) > 5:
        raise StopExperiment("GPU 0 must be idle before the exclusive pilot process starts.")
    run_dir = f"results/{run_id}"
    if project.path(run_dir).exists():
        raise StopExperiment("Pilot run ID already exists; preserve prior artifacts and use a new ID.")
    protocol = protocol_digest(project, config, profile_name, public_rows, private_rows, versions)
    project.guard(256_000_000)
    os.environ["CUDA_VISIBLE_DEVICES"] = snapshot['uuid']
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(config["resources"]["cpu_threads"])

    run = {
        "run_id": run_id,
        "status": "starting",
        "scope": profile["scope"],
        "claim_limit": "exploratory_automatic_report_reference_not_clinical_or_generalization",
        "profile": profile_name,
        "profile_config": profile,
        "training_config": config,
        "protocol_digest": protocol,
        "versions": versions,
        "gpu": snapshot,
        "pid": os.getpid(),
        "total_optimizer_steps": total_optimizer_steps,
        "completed_optimizer_steps": 0,
        "completed_epochs": 0,
        "training_class_multiplicity_per_epoch": {
            change: int(profile["samples_per_class_per_epoch"])
            for change in ("new", "resolved", "increased", "decreased", "stable")
        },
        "validation_distribution": dict(Counter(row["change"] for row in validation_rows)),
        "test_distribution": dict(Counter(row["change"] for row in test_rows)),
    }
    project.write_json(f"{run_dir}/run.json", run)
    model_holder = None
    try:
        import torch
        from transformers import AutoProcessor

        torch.set_num_threads(int(config["resources"]["cpu_threads"]))
        properties = torch.cuda.get_device_properties(0)
        actual_uuid = str(properties.uuid)
        expected = config["resources"]["gpu_uuid"]
        if actual_uuid.removeprefix("GPU-") != expected.removeprefix("GPU-"):
            raise StopExperiment("CUDA process sees a different GPU UUID than the frozen device.")
        run["gpu"]["cuda_name"] = properties.name
        run["gpu"]["cuda_uuid"] = actual_uuid
        run["gpu"]["cuda_total_memory_bytes"] = int(properties.total_memory)
        run["gpu_memory_fraction"] = float(config["resources"]["process_memory_fraction"])
        run["status"] = "running"
        project.write_json(f"{run_dir}/run.json", run)
        processor = AutoProcessor.from_pretrained(config["model_path"], local_files_only=True)
        if torch.cuda.device_count() != 1:
            raise StopExperiment('Expected only GPU 0')
        bounded = {**config, 'resources':dict(config['resources'], process_memory_fraction=min(config['resources']['process_memory_fraction'],20*2**30/properties.total_memory))}
        run['gpu_memory_fraction'] = bounded['resources']['process_memory_fraction']
        runtime = _model_runtime(
            project, bounded, profile, run_dir, total_optimizer_steps=total_optimizer_steps
        )
        model_holder = runtime
        model = runtime["model"]
        base_model = model.get_base_model()
        optimizer = runtime["optimizer"]
        scheduler = runtime["scheduler"]
        run.update({
            "trainable_parameter_count": runtime["trainable_parameter_count"],
            "total_parameter_count": runtime["total_parameter_count"],
            "trainable_fraction": runtime["trainable_parameter_count"] / runtime["total_parameter_count"],
            "trainable_parameter_names_first": runtime["trainable_parameter_names_first"],
            "vision_encoder_graph": "frozen_then_detached_before_language_forward",
            "optimizer_steps_planned": total_optimizer_steps,
            "epoch_sample_plan": epochs,
        })
        torch.cuda.reset_peak_memory_stats(0)
        project.write_json(f"{run_dir}/run.json", run)
        optimizer_step = 0
        max_peak_allocated = 0
        max_peak_reserved = 0
        minimum_free_mib = 999999
        maximum_temperature = 0
        for epoch_index, epoch_ids in enumerate(epochs, 1):
            model.train()
            for start in range(0, len(epoch_ids), accumulation):
                chunk = epoch_ids[start:start + accumulation]
                optimizer.zero_grad(set_to_none=True)
                losses = []
                step_started = time.monotonic()
                for case_id in chunk:
                    item = next(build_items([public_by_id[case_id]], "complete", variant))
                    target = target_text(canonical_target(private_by_id[case_id]))
                    batch, audit, pixel_values, image_grid_thw, image_features = _model_batch(
                        project, processor, item, target, profile, torch, base_model
                    )
                    loss, encoder_output, target_hidden, target_labels, logits = _target_loss(
                        model, base_model, batch, int(audit["prompt_tokens"]), torch
                    )
                    if not torch.isfinite(loss):
                        raise StopExperiment("Pilot training loss is missing or non-finite.")
                    (loss / len(chunk)).backward()
                    if torch.cuda.mem_get_info(0)[0] < 8*2**30:
                        raise StopExperiment('Device reserve below 8 GiB')
                    losses.append(float(loss.detach().cpu()))
                    del batch, audit, pixel_values, image_grid_thw, image_features
                    del loss, encoder_output, target_hidden, target_labels, logits
                gradient_norm = float(torch.nn.utils.clip_grad_norm_(
                    [parameter for parameter in model.parameters() if parameter.requires_grad], 1.0
                ))
                if not __import__('math').isfinite(gradient_norm):
                    raise StopExperiment('Nonfinite gradient')
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_step += 1
                elapsed = time.monotonic() - step_started
                free_bytes = int(torch.cuda.mem_get_info(0)[0])
                free_mib = free_bytes // (1024 * 1024)
                if free_mib < int(config["resources"]["minimum_device_free_mib"]):
                    raise StopExperiment("GPU device free memory fell below the pilot safety floor.")
                row, temperature = check_gpu_identity_and_inventory(snapshot, config, os.getpid())
                peak_allocated = int(torch.cuda.max_memory_allocated(0))
                peak_reserved = int(torch.cuda.max_memory_reserved(0))
                max_peak_allocated = max(max_peak_allocated, peak_allocated)
                max_peak_reserved = max(max_peak_reserved, peak_reserved)
                minimum_free_mib = min(minimum_free_mib, free_mib)
                maximum_temperature = max(maximum_temperature, temperature)
                step = {
                    "optimizer_step": optimizer_step,
                    "epoch": epoch_index,
                    "case_ids": chunk,
                    "loss": sum(losses) / len(losses),
                    "elapsed_seconds": elapsed,
                    "learning_rate": float(scheduler.get_last_lr()[0]),
                    "gradient_norm_before_clip": gradient_norm,
                    "peak_allocated_bytes": peak_allocated,
                    "peak_reserved_bytes": peak_reserved,
                    "device_free_mib": free_mib,
                    "device_inventory_free_mib": int(row.get("free_mib")),
                    "temperature_c": temperature,
                }
                project.append(f"{run_dir}/steps.jsonl", step)
                run["completed_optimizer_steps"] = optimizer_step
                run["last_step"] = {key: step[key] for key in (
                    "optimizer_step", "epoch", "loss", "elapsed_seconds", "peak_allocated_bytes",
                    "device_free_mib", "temperature_c",
                )}
                project.write_json(f"{run_dir}/run.json", run)
                print(
                    f"PILOT {run_id} epoch={epoch_index}/{len(epochs)} step={optimizer_step}/{total_optimizer_steps} "
                    f"loss={step['loss']:.6f} seconds={elapsed:.2f} "
                    f"peak_alloc={peak_allocated/2**30:.2f}GiB free={free_mib}MiB temp={temperature}C",
                    flush=True,
                )
            validation_loss = _validation_loss(
                model, base_model, project, processor, variant, public_by_id, private_by_id,
                validation_rows, profile, torch,
            )
            epoch_row = {
                "epoch": epoch_index,
                "mean_training_loss": sum(
                    float(row["loss"]) for row in read_rows(project.path(f"{run_dir}/steps.jsonl"))
                    if row["epoch"] == epoch_index
                ) / (samples_per_epoch // accumulation),
                "validation_loss": validation_loss,
            }
            if not __import__('math').isfinite(validation_loss):
                raise StopExperiment('Nonfinite validation loss')
            project.append(f"{run_dir}/epochs.jsonl", epoch_row)
            run["completed_epochs"] = epoch_index
            run["last_validation_loss"] = validation_loss
            project.write_json(f"{run_dir}/run.json", run)
            print(
                f"PILOT_VALIDATION epoch={epoch_index} loss={validation_loss:.6f}",
                flush=True,
            )
        adapter_bytes = sum(
            parameter.numel() * parameter.element_size()
            for parameter in model.parameters() if parameter.requires_grad
        )
        project.guard(adapter_bytes * 2 + 64_000_000)
        checkpoint_dir = project.path(f"checkpoints/{run_id}/adapter")
        if checkpoint_dir.exists():
            raise StopExperiment("Pilot adapter path already exists.")
        checkpoint_dir.parent.mkdir(parents=True, exist_ok=False)
        model.save_pretrained(checkpoint_dir, safe_serialization=True)
        adapter_files = sorted(
            ({"name": path.name, "bytes": path.stat().st_size}
             for path in checkpoint_dir.iterdir() if path.is_file()),
            key=lambda row: row["name"],
        )
        run["adapter"] = {
            "path": str(checkpoint_dir.relative_to(project.root)),
            "files": adapter_files,
            "trainable_parameter_count": runtime["trainable_parameter_count"],
        }
        run["max_peak_allocated_bytes"] = max_peak_allocated
        run["max_peak_reserved_bytes"] = max_peak_reserved
        run["minimum_device_free_mib"] = minimum_free_mib
        run["maximum_temperature_c"] = maximum_temperature
        run["status"] = "trained_pending_evaluation"
        project.write_json(f"{run_dir}/run.json", run)
        if skip_evaluation:
            return {
                "run_id": run_id,
                "status": "trained_pending_evaluation",
                "optimizer_steps": optimizer_step,
                "epochs": len(epochs),
                "adapter": run["adapter"]["path"],
            }

        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        torch.cuda.empty_cache()
        base_predictions = _generate_predictions(
            model, base_model, project, processor, variant, test_public, private_by_id,
            "base_4bit_complete", False, profile, torch,
        )
        tuned_predictions = _generate_predictions(
            model, base_model, project, processor, variant, test_public, private_by_id,
            "lora_4bit_complete", True, profile, torch,
        )
        predictions = base_predictions + tuned_predictions
        project.write_rows(f"{run_dir}/evaluation_predictions.jsonl", predictions, replace=True)
        metrics = evaluate(
            predictions,
            test_rows,
            conditions=("base_4bit_complete", "lora_4bit_complete"),
        )
        metrics.update({
            "run_status": run["status"],
            "reference_status": "automatic_report_supported_exploratory_not_expert_gold",
            "evaluation_scope": "15 held-out patients from the automatic 100-pair pilot",
            "backend_scope": "same project-local 4-bit Transformers runtime with adapter disabled/enabled",
            "claim_limit": "No clinical or population generalization claim.",
            "test_class_support": dict(Counter(row["change"] for row in test_rows)),
            "paired_macro_f1_delta_lora_minus_base": (
                metrics["partitions"]["test"]["lora_4bit_complete"]["macro_f1"]
                - metrics["partitions"]["test"]["base_4bit_complete"]["macro_f1"]
            ),
            "resources": {
                "max_peak_allocated_bytes": max_peak_allocated,
                "max_peak_reserved_bytes": max_peak_reserved,
                "minimum_device_free_mib": minimum_free_mib,
                "maximum_temperature_c": maximum_temperature,
            },
        })
        project.write_json(f"{run_dir}/metrics.json", metrics)
        project.write_rows(f"{run_dir}/evaluation_errors.jsonl", metrics["errors"], replace=True)
        lines = [
            "# Qwen3.5-4B QLoRA pilot results",
            "",
            "Automatic report-supported exploratory references; no independent expert review.",
            "",
            "| Condition | n | Macro-F1 | Balanced accuracy | Accuracy | JSON validity |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for condition in ("base_4bit_complete", "lora_4bit_complete"):
            value = metrics["partitions"]["test"][condition]
            lines.append(
                f"| {condition} | {value['n']} | {value['macro_f1']:.4f} | "
                f"{value['balanced_accuracy']:.4f} | {value['accuracy']:.4f} | {value['valid_json_rate']:.4f} |"
            )
        lines.extend([
            "",
            f"Paired Macro-F1 delta (LoRA - base): {metrics['paired_macro_f1_delta_lora_minus_base']:.4f}",
            "",
            "This 15-patient held-out result is an exploratory engineering and learnability signal,",
            "not a population generalization or clinical claim.",
        ])
        project.path(f"{run_dir}/summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        run["status"] = "completed"
        run["completed_at_epoch"] = time.time()
        run["evaluation_metrics"] = f"{run_dir}/metrics.json"
        project.write_json(f"{run_dir}/run.json", run)
        return {
            "run_id": run_id,
            "status": "completed",
            "optimizer_steps": optimizer_step,
            "epochs": len(epochs),
            "metrics": f"{run_dir}/metrics.json",
            "adapter": run["adapter"]["path"],
            "paired_macro_f1_delta_lora_minus_base": metrics["paired_macro_f1_delta_lora_minus_base"],
        }
    except BaseException as exc:
        run["status"] = "failed"
        run["error_type"] = type(exc).__name__
        run["error"] = str(exc)[:2000]
        run["failed_at_epoch"] = time.time()
        project.write_json(f"{run_dir}/run.json", run)
        raise
    finally:
        try:
            import torch
            if torch.cuda.is_initialized():
                torch.cuda.synchronize(0)
                torch.cuda.empty_cache()
        except Exception:
            pass
        model_holder = None
        gc.collect()
