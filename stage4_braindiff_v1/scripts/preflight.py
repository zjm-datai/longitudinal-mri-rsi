"""Read-only environment preflight for the 3D BrainDiff-RSI development."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path("/data/workspace/zhujunmiao/longitudinal-mri-rsi")
GPU_UUID = "GPU-38254df3-77d1-cc59-a66d-7654ad1ca955"


def command(*args):
    return subprocess.run(args, check=True, text=True, capture_output=True, timeout=15).stdout.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if root != ROOT:
        raise ValueError("Unexpected project root.")
    if (root / ".project-lock").exists():
        raise RuntimeError("Another project task holds the lock.")
    free = shutil.disk_usage(root).free
    if free < 50_000_000_000:
        raise RuntimeError("The /data free-space floor is not met.")
    query = command(
        "nvidia-smi", "--query-gpu=index,uuid,memory.total,memory.free,temperature.gpu,utilization.gpu",
        "--format=csv,noheader,nounits",
    )
    devices = {}
    for line in query.splitlines():
        index, uuid, total, free_mib, temperature, utilization = [x.strip() for x in line.split(",")]
        devices[index] = {
            "uuid": uuid, "total_mib": int(total), "free_mib": int(free_mib),
            "temperature_c": int(temperature), "utilization_gpu": int(utilization),
        }
    if devices.get("0", {}).get("uuid") != GPU_UUID:
        raise RuntimeError("GPU 0 identity mismatch.")
    apps = command("nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader")
    gpu0_pids = [
        line.split(",")[1].strip() for line in apps.splitlines()
        if line.split(",")[0].strip() == GPU_UUID
    ]
    config = json.loads(Path("/data/models/Qwen3.5-4B/config.json").read_text())
    text_config = config["text_config"]
    hf_name = None
    hf_error = None
    try:
        from huggingface_hub import HfApi
        hf_name = HfApi().whoami().get("name")
    except Exception as exc:
        hf_error = type(exc).__name__
    report = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "root": str(root),
        "project_bytes": int(sum(p.stat().st_size for p in root.rglob("*") if p.is_file() and not p.is_symlink())),
        "data_free_bytes": int(free),
        "gpu0": devices["0"],
        "gpu0_compute_pids": gpu0_pids,
        "qwen_text_hidden_size": int(text_config["hidden_size"]),
        "qwen_text_layers": int(text_config["num_hidden_layers"]),
        "packages": {
            name: bool(importlib.util.find_spec(name))
            for name in ("torch", "transformers", "peft", "huggingface_hub", "neurovfm", "flash_attn", "nibabel", "monai")
        },
        "hf_authenticated": hf_name is not None,
        "hf_auth_error": hf_error,
        "encoder_status": "not_downloaded",
        "training_started": False,
        "gpu_workload_started": False,
    }
    encoded = json.dumps(report, indent=2)
    print(encoded)
    if args.write:
        target = root / "state/pretrain_environment.json"
        if target.is_symlink():
            raise ValueError("Refusing symlink output.")
        if target.exists() and json.loads(target.read_text()) != report:
            raise RuntimeError("Existing preflight receipt differs.")
        if not target.exists():
            with target.open("x") as handle:
                handle.write(encoded)


if __name__ == "__main__":
    main()
