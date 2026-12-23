import contextlib
import hashlib
import json
import os
import shutil
import time
from pathlib import Path


class StopExperiment(RuntimeError):
    pass


def read_json(path):
    with open(path, encoding="utf-8-sig") as handle:
        return json.load(handle)


def read_rows(path):
    with open(path, encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def redact(value):
    return str(value).replace(os.getenv("HF_TOKEN", ""), "[REDACTED]") if os.getenv("HF_TOKEN") else str(value)


def file_hash(path):
    result = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def safe_id(value):
    import re
    value = str(value)
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,120}", value):
        raise StopExperiment("Unexpected identifier; refusing to construct a path.")
    return value


class Project:
    def __init__(self, root, config=None):
        original = Path(root).absolute()
        self.root = original.resolve()
        if original != self.root:
            raise StopExperiment("Project root or its parents are symlinks; use a physical directory.")
        self.config = config or read_json(self.root / "experiment.json")
        self.disk_limit = min(int(self.config["disk_limit_bytes"]), 20_000_000_000)
        self.download_limit = min(int(self.config["download_limit_bytes"]), 15_000_000_000)
        self.min_free = max(int(self.config["min_free_disk_bytes"]), 50_000_000_000)
        if not 0 < self.config["download_bytes_per_second"] <= 5_242_880:
            raise StopExperiment("Download rate must be positive and at most 5 MiB/s.")
        if not 1 <= self.config["cpu_threads"] <= 2 or self.config["download_workers"] != 1:
            raise StopExperiment("This pilot uses at most two CPU cores and one download worker.")
        if not 1 <= self.config["gpu_memory_limit_gib"] <= 28:
            raise StopExperiment("GPU allocator limit must not exceed 28 GiB.")
        if self.config["min_available_ram_bytes"] < 32_000_000_000 or self.config["min_gpu_free_mib"] < 30720:
            raise StopExperiment("RAM/GPU safety floors cannot be reduced.")
        backend = self.config.get("backend", {})
        if backend.get("kind") != "vllm" or backend.get("dtype") != "bfloat16":
            raise StopExperiment("This experiment requires the pinned BF16 vLLM backend.")
        if not 0 < float(backend.get("gpu_memory_utilization", 0)) <= 0.6:
            raise StopExperiment("vLLM GPU utilization must be positive and at most 0.60.")
        if not 4096 <= int(backend.get("max_model_len", 0)) <= 16384:
            raise StopExperiment("vLLM context length must be between 4096 and 16384.")
        if int(backend.get("max_num_seqs", 0)) != 1 or not 2 <= int(backend.get("image_limit", 0)) <= 16:
            raise StopExperiment("The baseline allows one sequence and between two and sixteen images per prompt.")
        if not 60 <= int(backend.get("startup_seconds", 0)) <= 600 or not 30 <= int(backend.get("request_seconds", 0)) <= 300:
            raise StopExperiment("Backend startup/request timeouts are outside the authorized bounds.")
        if not 0 < int(self.config["inference"]["max_seconds"]) <= 21600:
            raise StopExperiment("Whole-run wall-clock budget is outside the authorized bound.")
        policy = self.config.get("execution_policy")
        if policy:
            if policy.get("review_mode") != "automatic_unverified" or policy.get("gpu_mode") != "shared_explicit" or policy.get("gpu_index") != 0:
                raise StopExperiment("This shared execution exception is authorized only for GPU 0 and automated exploratory QC.")
            if policy.get("min_device_free_mib", 0) < 8192 or not 1 <= policy.get("max_experiment_mib", 0) <= 24576:
                raise StopExperiment("Shared GPU reserves cannot be relaxed.")
            if backend["gpu_memory_utilization"] > 0.40:
                raise StopExperiment("Shared GPU execution is limited to 40 percent model allocation.")

    def path(self, relative):
        candidate = self.root / relative
        resolved = candidate.resolve()
        if not resolved.is_relative_to(self.root) or resolved == self.root:
            raise StopExperiment("Path escapes the experiment directory.")
        cursor = candidate
        while cursor != self.root:
            if cursor.is_symlink():
                raise StopExperiment("Symlinks are not allowed in experiment data paths.")
            cursor = cursor.parent
        return candidate

    def usage(self):
        total = 0
        for directory, folders, filenames in os.walk(self.root, followlinks=False):
            folders[:] = [name for name in folders if not (Path(directory) / name).is_symlink()]
            for filename in filenames:
                target = Path(directory) / filename
                if not target.is_symlink():
                    total += target.stat().st_size
        return total

    def guard(self, additional=0):
        usage = self.usage()
        free = shutil.disk_usage(self.root).free
        if additional < 0 or usage + additional + 64_000_000 > self.disk_limit:
            raise StopExperiment(redact(f"Disk budget: used={usage}, requested={additional}, limit={self.disk_limit}."))
        if free - additional < self.min_free:
            raise StopExperiment(redact(f"Free disk floor: free={free}, requested={additional}, floor={self.min_free}."))
        return {"used_bytes": usage, "free_bytes": free, "limit_bytes": self.disk_limit}

    def guard_free(self, additional=0):
        if shutil.disk_usage(self.root).free - additional < self.min_free:
            raise StopExperiment("Free disk floor reached while writing a reserved file.")

    def write_json(self, relative, value):
        payload = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()
        self.guard(len(payload))
        target = self.path(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".writing")
        if temporary.exists():
            raise StopExperiment(f"Interrupted write needs review: {temporary.name}")
        with open(temporary, "xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)

    def write_rows(self, relative, rows, replace=False):
        payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
        self.guard(len(payload))
        target = self.path(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.read_bytes() == payload:
            return
        if target.exists() and not replace:
            raise StopExperiment(f"Output already exists: {relative}; use a new output name.")
        temporary = self.path(relative + ".writing")
        with open(temporary, "xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)

    def append(self, relative, row):
        payload = (json.dumps(row, ensure_ascii=False) + "\n").encode()
        self.guard(len(payload))
        target = self.path(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "ab") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())

    def accounting(self):
        target = self.path("state/downloads.json")
        return read_json(target) if target.exists() else {"charged_bytes": 0, "observed_bytes": 0, "attempts": []}

    def reserve_download(self, label, size):
        state = self.accounting()
        if size < 0 or state["charged_bytes"] + size > self.download_limit:
            raise StopExperiment("Cumulative transfer budget exhausted; deleting files does not reset it.")
        state["charged_bytes"] += size
        state["attempts"].append({"label": label, "reserved_bytes": size, "observed_bytes": 0, "complete": False})
        self.write_json("state/downloads.json", state)
        return len(state["attempts"]) - 1

    def finish_download(self, index, observed, complete):
        state = self.accounting()
        attempt = state["attempts"][index]
        state["observed_bytes"] += observed - attempt["observed_bytes"]
        attempt["observed_bytes"] = observed
        attempt["complete"] = complete
        state["charged_bytes"] -= attempt["reserved_bytes"] - observed
        attempt["reserved_bytes"] = observed
        self.write_json("state/downloads.json", state)

    def reconcile_accounting(self):
        state = self.accounting()
        actual = int(state["observed_bytes"])
        for attempt in state["attempts"]:
            attempt["reserved_bytes"] = int(attempt["observed_bytes"])
        state["charged_bytes"] = actual
        self.write_json("state/downloads.json", state)
        return {"charged_bytes": actual, "observed_bytes": actual}

    def recover_stale_lock(self):
        target = self.path(".project-lock")
        if not target.exists():
            return {"status": "no_lock"}
        record = read_json(target)
        pid = int(record["pid"])
        process = Path(f"/proc/{pid}/cmdline")
        if process.exists():
            alive = True
        else:
            try:
                os.kill(pid, 0)
                alive = True
            except ProcessLookupError:
                alive = False
            except PermissionError:
                alive = True
            except OSError:
                alive = False
        if alive:
            raise StopExperiment("Lock owner is still alive; refusing to remove a live experiment lock.")
        target.unlink()
        self.write_json("state/recovery.json", {"removed_stale_lock_pid": pid, "reason": "process no longer exists"})
        return {"status": "removed_stale_lock", "pid": pid}

    @contextlib.contextmanager
    def lock(self):
        target = self.path(".project-lock")
        try:
            handle = open(target, "x", encoding="utf-8")
        except FileExistsError:
            raise StopExperiment("An experiment command is running, or a stale lock needs manual inspection.") from None
        try:
            with handle:
                json.dump({"pid": os.getpid(), "created": time.time()}, handle)
            yield
        finally:
            target.unlink(missing_ok=True)


def configure_environment(project):
    for name, subdir in {
        "HF_HOME": "cache/huggingface", "HF_HUB_CACHE": "cache/huggingface/hub",
        "HF_ASSETS_CACHE": "cache/huggingface/assets", "XDG_CACHE_HOME": "cache",
        "TORCH_HOME": "cache/torch", "TRITON_CACHE_DIR": "cache/triton",
        "TORCHINDUCTOR_CACHE_DIR": "cache/torchinductor", "VLLM_CACHE_ROOT": "cache/vllm",
        "CUDA_CACHE_PATH": "cache/cuda", "PIP_CACHE_DIR": "cache/pip", "TMPDIR": "tmp",
        "TEMP": "tmp", "TMP": "tmp", "PYTHONPYCACHEPREFIX": "cache/pycache"
    }.items():
        destination = project.path(subdir)
        destination.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(destination)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(min(project.config["cpu_threads"], 2))
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    os.environ["PYTHONNOUSERSITE"] = "1"
    sys = __import__("sys")
    sys.pycache_prefix = str(project.path("cache/pycache"))
    if os.name == "posix":
        os.umask(0o077)
    import tempfile
    tempfile.tempdir = str(project.path("tmp"))
    if hasattr(os, "nice"):
        os.nice(10)
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
    if os.name == "posix" and shutil.which("ionice"):
        import subprocess
        subprocess.run(["ionice", "-c", "3", "-p", str(os.getpid())], check=True, capture_output=True)
