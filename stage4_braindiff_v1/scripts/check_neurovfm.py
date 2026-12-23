"""Single-pair GPU verification of the pure-PyTorch NeuroVFM inference path.

Saves aggregate measurements only. No training, no features moved off server.
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time

ROOT = "/data/workspace/zhujunmiao/longitudinal-mri-rsi"
GPU_UUID = "GPU-38254df3-77d1-cc59-a66d-7654ad1ca955"
SAMPLE = "cache/3d_braindiff_v1/032ae0485ca6aa6becde.npz"
WEIGHTS = "models/neurovfm-encoder-v1"


def main():
    from pathlib import Path
    root = Path(ROOT)
    os.umask(0o077)
    if Path.cwd().resolve() != root or any(
            p.is_symlink() or p.resolve() != p for p in (root / "state", root / WEIGHTS, root / SAMPLE)):
        raise ValueError("Unsafe project paths")
    if int(shutil.disk_usage(root).free) < 50_100_000_000:
        raise RuntimeError("Below disk floor")
    lock = root / ".project-lock"
    lock.mkdir()
    try:
        with tempfile.TemporaryDirectory(dir=root / "tmp", prefix="neurovfm-") as work:
            os.environ.update(CUDA_VISIBLE_DEVICES=GPU_UUID, HF_HUB_OFFLINE="1", HF_HOME=work,
                              XDG_CACHE_HOME=work, TMPDIR=work, CUDA_CACHE_PATH=work,
                              TRITON_CACHE_DIR=work, TORCHINDUCTOR_CACHE_DIR=work,
                              OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1",
                              TOKENIZERS_PARALLELISM="false")
            stats = {}
            guard(stats, initial=True)
            stop = threading.Event()
            watcher = threading.Thread(target=watch, args=(stop, stats), daemon=True)
            watcher.start()
            try:
                run(root, stats)
            finally:
                stop.set()
                watcher.join()
        dest = root / "state/neurovfm_encoder_smoke_v1.json"
        with dest.open("x") as handle:
            json.dump(stats, handle, indent=2)
        print("RECEIPT", json.dumps(stats))
    finally:
        lock.rmdir()


def tty(*args, timeout=15):
    import subprocess
    return subprocess.run(args, check=True, text=True, capture_output=True, timeout=timeout).stdout


def guard(stats, initial=False):
    line = tty("nvidia-smi", "-i", "0", "--query-gpu=uuid,memory.used,memory.free,temperature.gpu,utilization.gpu",
               "--format=csv,noheader,nounits").strip()
    uuid, *numbers = [x.strip() for x in line.split(",")]
    used, free, temp, util = map(int, numbers)
    raw = tty("nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader,nounits")
    pids = [int(x.strip()) for x in raw.splitlines() if x.strip()]
    if (uuid != GPU_UUID or used >= 16384 or free < 8192 or temp >= 85
            or any(pid != os.getpid() for pid in pids)
            or (initial and (free < 30720 or util != 0))):
        raise RuntimeError("GPU 0 safety check failed")
    stats["device_max_used_mib"] = max(used, stats.get("device_max_used_mib", 0))
    stats["device_max_c"] = max(temp, stats.get("device_max_c", 0))


def watch(stop, stats):
    while not stop.wait(1):
        try:
            guard(stats)
        except Exception:
            print("GPU guard stopped encoder check", file=sys.stderr, flush=True)
            os._exit(75)


def run(root, stats):
    import numpy as np
    import torch
    sys.path.insert(0, str(root / "stage4_braindiff_v1"))
    sys.path.insert(0, str(root / "vendor/neurovfm-pydeps"))
    from braindiff_rsi.neurovfm_pure import load_pure_encoder, positional_grid
    from positional_encodings.torch_encodings import PositionalEncoding3D

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Device isolation failed")
    torch.cuda.set_per_process_memory_fraction(13 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    # Compare our compact lookup to the exact package used by the official wrapper.
    with torch.no_grad():
        ref = PositionalEncoding3D(30)(torch.zeros(1, 12, 14, 12, 30))[0].reshape(-1, 30)
        ours = positional_grid()
        torch.testing.assert_close(ref, ours, rtol=0, atol=0)
    stats["position_encoding_exact_match"] = True
    started = time.monotonic()
    model = load_pure_encoder(root / WEIGHTS, lambda p: hashlib.sha256(p.read_bytes()).hexdigest())
    stats["parameter_count"] = sum(p.numel() for p in model.parameters())
    stats["checkpoint_keys"] = len(model.state_dict())
    stats["load_cpu_s"] = round(time.monotonic() - started, 3)
    with np.load(root / SAMPLE, allow_pickle=False) as pair:
        tokens = torch.from_numpy(pair["tokens"]).float()
        valid = torch.from_numpy(pair["valid"])
    if tokens.shape != (2, 2016, 1024) or not torch.isfinite(tokens).all():
        raise ValueError("Invalid preprocessed input")
    model.cuda().eval()
    results = []
    with torch.inference_mode():
        for index in (0, 1, 0, 1):  # Observe steady-state repeatability after warmup.
            torch.manual_seed(17)
            torch.cuda.synchronize()
            t = time.monotonic()
            output = model(tokens[index].cuda())
            torch.cuda.synchronize()
            if output.shape != (2016, 768) or not torch.isfinite(output).all():
                raise RuntimeError("Invalid encoder output")
            results.append(output)
            stats.setdefault("seconds_by_call", []).append(round(time.monotonic() - t, 3))
            guard(stats)
        stats["repeat_max_abs_diff_t0"] = float((results[0] - results[2]).abs().max())
        stats["repeat_max_abs_diff_t1"] = float((results[1] - results[3]).abs().max())
        # Exchange order, with fresh calls rather than cached outputs.
        swapped = (model(tokens[1].cuda()), model(tokens[0].cuda()))
        stats["exchange_max_abs_diff"] = max(float((results[0] - swapped[1]).abs().max()),
                                             float((results[1] - swapped[0]).abs().max()))
        stats["valid_token_counts"] = valid.sum(dim=1).tolist()
        stats["common_valid_tokens"] = int((valid[0] & valid[1]).sum())
        both = torch.stack([results[0].float(), results[1].float()])
        stats["output_std_min_max"] = [float(both.std()), float(both.std(dim=0, unbiased=False).min()),
                                       float(both.std(dim=0, unbiased=False).max())]
        stats["finite"] = bool(torch.isfinite(both).all())
    stats.update(kind="pure_pytorch_reference_structure_not_official_flash_kernels",
                 official_flash_attn=False, trained=False, weights_sha256=hashlib.sha256((root / WEIGHTS / "pytorch_model.bin").read_bytes()).hexdigest(),
                 gpu=GPU_UUID, allocated_mib=torch.cuda.max_memory_allocated() // 2**20,
                 reserved_mib=torch.cuda.max_memory_reserved() // 2**20,
                 torch=torch.__version__, cuda=torch.version.cuda)
    guard(stats)


if __name__ == "__main__":
    main()
