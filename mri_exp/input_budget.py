import argparse
import json
from pathlib import Path

from .core import Project, StopExperiment, configure_environment, digest, file_hash, read_json, read_rows
from .inputs import SYSTEM_PROMPT, build_items, model_content, protocol_digest
from .render import public_manifest_path, runtime_project


AUDIT_CONDITIONS = ("complete", "image_only", "time_swap", "latest_only", "no_image", "wrong_patient")


def budget_digest(project, cases, variant):
    return digest({
        "protocol": protocol_digest(project, variant),
        "inputs": [{key: value for key, value in row.items() if key not in ("qc_approved", "qc_review_digest")} for row in cases],
    })


def check_budget(project, cases, variant):
    path = project.path(f"state/input-budget-{variant}.json")
    if not path.exists():
        raise StopExperiment("CPU input-budget audit is required before GPU inference.")
    audit = read_json(path)
    if audit.get("digest") != budget_digest(project, cases, variant) or not audit.get("all_inputs_fit"):
        raise StopExperiment("Input budget changed or exceeds the context/image limits.")
    return audit


def audit_budget(project, variant):
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    from .vllm_backend import backend_versions, model_spec, image_processor_kwargs

    project = runtime_project(project, variant)
    backend_versions(project)
    model_spec(project)
    torch.set_num_threads(project.config["cpu_threads"])
    cases = read_rows(project.path(public_manifest_path(variant)))
    processor = AutoProcessor.from_pretrained(project.config["model_path"], local_files_only=True)
    image_config = processor.image_processor.to_dict()
    image_kwargs = image_processor_kwargs(project)
    results = []
    for case in cases:
        images = []
        hashes = []
        sizes = []
        try:
            for timepoint in ("t0", "t1"):
                for relative, expected in zip(case["images_" + timepoint], case["sha256s_" + timepoint]):
                    path = project.path(relative)
                    if file_hash(path) != expected:
                        raise StopExperiment("Input-budget image hash mismatch.")
                    with Image.open(path) as source:
                        image = source.convert("RGB")
                    if image.width * image.height > project.config["inference"]["max_pixels_per_image"]:
                        raise StopExperiment("Image exceeds the explicit pixel budget.")
                    images.append(image)
                    hashes.append(expected)
                    sizes.append(list(image.size))
            item = next(build_items([case], "complete", variant))
            messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": model_content(item)}]
            prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            encoded = processor(text=[prompt], images=images, return_tensors="np", **image_kwargs)
            grids = encoded["image_grid_thw"].tolist()
            visual_tokens = [int(time * height * width // processor.image_processor.merge_size ** 2) for time, height, width in grids]
            complete_tokens = int(encoded["input_ids"].shape[-1])
            unexpanded = len(processor.tokenizer(prompt, add_special_tokens=False)["input_ids"])
            adjustment = complete_tokens - unexpanded
            processed_sizes = [[width * processor.image_processor.patch_size, height * processor.image_processor.patch_size] for _, height, width in grids]
            results.append({
                "case_id": case["case_id"], "image_hashes": hashes, "original_sizes": sizes,
                "processor_grid_thw": grids, "processor_sizes": processed_sizes,
                "visual_tokens": visual_tokens, "expansion_tokens": adjustment, "complete_tokens": complete_tokens,
            })
            del encoded
        finally:
            for image in images:
                image.close()
    by_case = {row["case_id"]: row for row in results}
    prepared = [{**row, "qc_approved": True} for row in cases]
    requests = []
    for condition in AUDIT_CONDITIONS:
        for item in build_items(prepared, condition, variant):
            if item.get("error"):
                continue
            lookup = {}
            for row in results:
                lookup.update(dict(zip(row["image_hashes"], row["visual_tokens"])))
            content = model_content(item)
            messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]
            prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            tokens = len(processor.tokenizer(prompt, add_special_tokens=False)["input_ids"])
            visual = sum(lookup[sha] for sha in item["image_hashes"])
            prompt_tokens = tokens - len(item["images"]) + visual
            if condition == "complete" and prompt_tokens != by_case[item["case_id"]]["complete_tokens"]:
                raise StopExperiment("Visual token expansion disagrees with the actual processor output.")
            text_chars = sum(len(part["text"]) for part in content if part["type"] == "text")
            fits = (
                prompt_tokens + project.config["inference"]["max_new_tokens"] <= project.config["backend"]["max_model_len"]
                and len(item["images"]) <= project.config["backend"]["image_limit"]
                and text_chars <= project.config["inference"]["max_text_chars"]
                and tokens - len(item["images"]) <= project.config["inference"]["max_text_tokens"]
            )
            requests.append({"case_id": item["case_id"], "condition": condition, "image_count": len(item["images"]), "prompt_tokens": prompt_tokens, "visual_tokens": visual, "fits": fits})
    receipt = {
        "variant": variant, "digest": budget_digest(project, cases, variant),
        "source": "pinned_local_processor_cpu_preflight_not_a_gpu_measurement",
        "image_processor": type(processor.image_processor).__name__, "processor_config": image_config,
        "processor_kwargs": image_kwargs,
        "all_inputs_fit": bool(requests) and all(row["fits"] for row in requests),
        "images": results, "requests": requests,
        "max_prompt_tokens": max(row["prompt_tokens"] for row in requests),
    }
    project.write_json(f"state/input-budget-{variant}.json", receipt)
    return {key: receipt[key] for key in ("variant", "all_inputs_fit", "max_prompt_tokens", "source")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--variant", required=True)
    args = parser.parse_args()
    project = Project(args.root)
    configure_environment(project)
    with project.lock():
        result = audit_budget(project, args.variant)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
