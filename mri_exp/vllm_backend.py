import base64
import json
import os
import signal
import socket
import subprocess
import time
import threading
import urllib.error
import urllib.request
from pathlib import Path

from .core import StopExperiment, file_hash, read_json
from .inputs import SYSTEM_PROMPT


MODEL_PATH = Path("/data/models/Qwen3.5-4B")
MODEL_TYPE = "qwen3_5"
MODEL_ARCHITECTURE = "Qwen3_5ForConditionalGeneration"
_NVSMI_LOCK = threading.Lock()


def model_spec(project):
    model_path = Path(project.config["model_path"])
    if model_path.resolve() != MODEL_PATH.resolve() or not (model_path / "config.json").is_file():
        raise StopExperiment("Only the authorized local Qwen3.5-4B model may be loaded.")
    config = read_json(model_path / "config.json")
    if config.get("model_type") != MODEL_TYPE or MODEL_ARCHITECTURE not in (config.get("architectures") or []):
        raise StopExperiment("Unexpected Qwen3.5 model architecture.")
    if not config.get("vision_config") or not config.get("image_token_id"):
        raise StopExperiment("The model is not configured as a vision-language model.")
    return {
        "path": str(model_path),
        "config_sha256": file_hash(model_path / "config.json"),
        "model_type": MODEL_TYPE,
        "architecture": MODEL_ARCHITECTURE,
    }


def backend_versions(project):
    backend = project.config["backend"]
    python = Path(backend["python"])
    if python.resolve() != Path("/data/venvs/vllm/bin/python").resolve() or not python.is_file():
        raise StopExperiment("Only the pinned read-only vLLM Python environment may be used.")
    code = (
        "import importlib.metadata as m, json; "
        "print(json.dumps({k:m.version(k) for k in ('torch','transformers','vllm')}, sort_keys=True))"
    )
    env = dict(os.environ)
    env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONNOUSERSITE": "1"})
    try:
        result = subprocess.run(
            [str(python), "-c", code],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
            env=env,
        )
        versions = json.loads(result.stdout)
    except (subprocess.SubprocessError, OSError, ValueError):
        raise StopExperiment("Unable to read pinned vLLM environment versions.") from None
    if versions != backend["versions"]:
        raise StopExperiment("Pinned vLLM environment versions changed; refusing to run.")
    return versions


def check_backend(project):
    return {"model": model_spec(project), "versions": backend_versions(project), "backend": project.config["backend"]}


def cuda_preflight(project, snapshot):
    backend_versions(project)
    code = (
        "import json, torch; "
        "torch.cuda.init(); "
        "device=torch.cuda.get_device_properties(0); "
        "print(json.dumps({'name':device.name,'uuid':str(getattr(device,'uuid','')),'device_count':torch.cuda.device_count()}))"
    )
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=snapshot["uuid"], PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2")
    result = subprocess.run([project.config["backend"]["python"], "-c", code], capture_output=True, text=True, env=env, timeout=45)
    receipt = {
        "gpu_index": snapshot["index"], "gpu_uuid": snapshot["uuid"],
        "timestamp": time.time(), "return_code": result.returncode,
        "passed": result.returncode == 0, "stdout": result.stdout[-2000:], "stderr": result.stderr[-4000:],
        "scope": "fresh_process_cuda_initialization_no_model",
    }
    if receipt["passed"]:
        properties = json.loads(result.stdout.strip().splitlines()[-1])
        receipt["identity_matches"] = properties["device_count"] == 1 and bool(properties["uuid"]) and properties["uuid"].removeprefix("GPU-") == snapshot["uuid"].removeprefix("GPU-")
        receipt["passed"] = receipt["identity_matches"]
    project.write_json("state/cuda-preflight-gpu0.json", receipt)
    if receipt.get("identity_matches") is False:
        raise StopExperiment("CUDA preflight device identity differs from the authorized GPU.")
    if not receipt["passed"]:
        raise StopExperiment("GPU 0 CUDA initialization failed before model load; see state/cuda-preflight-gpu0.json.")
    return receipt


def _gpu_inventory():
    command = [
        "nvidia-smi",
        "--query-gpu=index,uuid,memory.total,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    for attempt in range(4):
        try:
            with _NVSMI_LOCK:
                result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=10)
                processes = subprocess.run(
                    ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
            break
        except (subprocess.SubprocessError, OSError):
            if attempt == 3:
                raise StopExperiment("Unable to inspect GPU state.") from None
            time.sleep(0.25)
    occupied = {}
    for line in processes.stdout.splitlines():
        values = [value.strip() for value in line.split(",")]
        if len(values) == 2:
            occupied.setdefault(values[0], []).append(values[1])
    rows = []
    for line in result.stdout.splitlines():
        values = [value.strip() for value in line.split(",")]
        if len(values) != 5:
            continue
        index, uuid, total, free, usage = values
        rows.append({
            "index": int(index),
            "uuid": uuid,
            "total_mib": int(total),
            "free_mib": int(free),
            "utilization_gpu": int(usage),
            "pids": occupied.get(uuid, []),
        })
    return rows


def gpu_check(project, gpu, expected_uuid=None):
    rows = _gpu_inventory()
    policy = project.config.get("execution_policy")
    shared = policy and policy.get("gpu_mode") == "shared_explicit"
    if shared and str(gpu) != str(policy["gpu_index"]):
        raise StopExperiment("Shared execution requires the explicitly authorized GPU 0; auto is disabled.")
    if expected_uuid:
        rows = [row for row in rows if row["uuid"] == expected_uuid]
        if len(rows) != 1:
            raise StopExperiment("Previously authorized GPU identity is no longer present.")
    elif str(gpu) == "auto":
        eligible = [
            row for row in rows
            if not row["pids"]
            and row["utilization_gpu"] <= 5
            and row["free_mib"] >= project.config["min_gpu_free_mib"]
        ]
        if not eligible:
            raise StopExperiment("No idle GPU satisfies the authorization and memory floors.")
        rows = [min(eligible, key=lambda row: row["index"])]
    elif str(gpu).isdigit():
        rows = [row for row in rows if row["index"] == int(gpu)]
        if len(rows) != 1:
            raise StopExperiment("Authorized GPU not found.")
    else:
        raise StopExperiment("GPU must be an index or auto.")
    row = rows[0]
    if shared:
        if row["index"] != policy["gpu_index"]:
            raise StopExperiment("Shared execution is authorized only for the configured GPU index.")
        allocation = int(row["total_mib"] * project.config["backend"]["gpu_memory_utilization"])
        if row["free_mib"] < max(project.config["min_gpu_free_mib"], allocation + policy["min_device_free_mib"]):
            raise StopExperiment("Shared GPU does not preserve the required free-memory reserve.")
    elif row["pids"] or row["utilization_gpu"] > 5:
        raise StopExperiment("Authorized GPU is occupied.")
    if not shared and row["free_mib"] < project.config["min_gpu_free_mib"]:
        raise StopExperiment("Authorized GPU does not meet the free-memory floor.")
    if Path("/proc/meminfo").is_file():
        available = next(
            int(line.split()[1]) * 1024
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemAvailable:")
        )
        if available < project.config["min_available_ram_bytes"]:
            raise StopExperiment("Host available RAM is below the experiment floor.")
    project.guard()
    return row


def gpu_memory_used(project, uuid):
    for row in _gpu_inventory():
        if row["uuid"] == uuid:
            return row["total_mib"] - row["free_mib"]
    raise StopExperiment("Authorized GPU disappeared during the run.")


def gpu_process_memory(project, uuid, pids):
    command = ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory", "--format=csv,noheader,nounits"]
    for attempt in range(4):
        try:
            with _NVSMI_LOCK:
                result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=10)
            break
        except (subprocess.SubprocessError, OSError):
            if attempt == 3:
                raise StopExperiment("Unable to inspect GPU process memory.") from None
            time.sleep(0.25)
    wanted = None if pids is None else {str(pid) for pid in pids}
    used = 0
    found = set()
    for line in result.stdout.splitlines():
        values = [value.strip() for value in line.split(",")]
        if len(values) == 3 and values[0] == uuid and (wanted is None or values[1] in wanted):
            used += int(values[2])
            found.add(values[1])
    return {"used_mib": used, "pids": sorted(found), "all_found": wanted is None or found == wanted}


def owned_gpu_pids(project, uuid, group):
    observed = gpu_process_memory(project, uuid, None)["pids"]
    owned = []
    for pid in observed:
        try:
            if os.getpgid(int(pid)) == group:
                owned.append(pid)
        except ProcessLookupError:
            continue
    return owned


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as handle:
        handle.bind(("127.0.0.1", 0))
        return handle.getsockname()[1]


def server_command(project, port):
    backend = project.config["backend"]
    return [
        backend["command"],
        "serve",
        project.config["model_path"],
        "--served-model-name",
        "qwen35-4b",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        backend["dtype"],
        "--max-model-len",
        str(backend["max_model_len"]),
        "--max-num-seqs",
        str(backend["max_num_seqs"]),
        "--limit-mm-per-prompt",
        json.dumps({"image": backend["image_limit"]}, separators=(",", ":")),
        "--gpu-memory-utilization",
        str(backend["gpu_memory_utilization"]),
        "--mm-processor-kwargs",
        json.dumps(image_processor_kwargs(project), separators=(",", ":")),
        "--enforce-eager",
    ]


def image_processor_kwargs(project):
    longest = 82944 if project.config["backend"]["image_limit"] > 2 else 1300000
    return {"size": {"longest_edge": longest, "shortest_edge": 65536}}


class VLLMServer:
    def __init__(self, project, uuid, run_id, baseline_pids=None):
        self.project = project
        self.uuid = uuid
        self.run_id = run_id
        self.port = None
        self.process = None
        self.log_path = project.path(f"results/{run_id}/vllm-server.log")
        self.log = None
        self.command = None
        self.max_memory_mib = 0
        self.memory_limit_hit = False
        self.monitor_error = None
        self.monitor_stop = threading.Event()
        self.monitor_thread = None
        self.gpu_processes_released = False
        self.owned_pids = set()
        self.baseline_pids = set(str(pid) for pid in (baseline_pids or []))
        self.max_device_memory_mib = 0
        self.min_free_mib = None
        self.remaining_gpu_pids = []
        self.baseline_pids_survived = None

    def sample_memory(self):
        policy = self.project.config.get("execution_policy")
        if not policy:
            used = gpu_memory_used(self.project, self.uuid)
            self.max_memory_mib = max(self.max_memory_mib, used)
            return used
        if self.process is None:
            return 0
        owned = owned_gpu_pids(self.project, self.uuid, self.process.pid)
        self.owned_pids.update(owned)
        used = gpu_process_memory(self.project, self.uuid, owned)["used_mib"]
        devices = [row for row in _gpu_inventory() if row["uuid"] == self.uuid]
        if len(devices) != 1:
            raise StopExperiment("Authorized GPU disappeared.")
        device = devices[0]
        self.max_memory_mib = max(self.max_memory_mib, used)
        self.max_device_memory_mib = max(self.max_device_memory_mib, device["total_mib"] - device["free_mib"])
        self.min_free_mib = min(self.min_free_mib or device["free_mib"], device["free_mib"])
        if used >= policy["max_experiment_mib"] or device["free_mib"] < policy["min_device_free_mib"]:
            self.memory_limit_hit = True
            raise StopExperiment("Shared GPU reserve or experiment memory ceiling exceeded.")
        return used

    def _watch_memory(self):
        while not self.monitor_stop.wait(1):
            try:
                used = self.sample_memory()
                policy = self.project.config.get("execution_policy")
                limit_mib = policy["max_experiment_mib"] if policy else self.project.config["gpu_memory_limit_gib"] * 1024
                if used >= limit_mib:
                    self.memory_limit_hit = True
                    if self.process and self.process.poll() is None:
                        os.killpg(self.process.pid, signal.SIGTERM)
                    return
            except Exception as exc:
                self.monitor_error = type(exc).__name__
                if self.process and self.process.poll() is None:
                    os.killpg(self.process.pid, signal.SIGTERM)
                return

    def start(self):
        backend = self.project.config["backend"]
        self.port = _free_port()
        self.command = server_command(self.project, self.port)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if self.log_path.exists():
            self.log_path = self.log_path.with_name(f"vllm-server-{time.time_ns()}.log")
        self.log = open(self.log_path, "xb")
        env = dict(os.environ)
        env.update({
            "CUDA_VISIBLE_DEVICES": self.uuid,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "OMP_NUM_THREADS": str(self.project.config["cpu_threads"]),
            "VLLM_LOGGING_LEVEL": "INFO",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
        })

        def child_setup():
            if hasattr(os, "nice"):
                os.nice(10)
            try:
                import ctypes
                ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)
            except Exception:
                pass

        self.process = subprocess.Popen(
            self.command,
            cwd=self.project.root,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=self.log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            preexec_fn=child_setup,
        )
        self.monitor_thread = threading.Thread(target=self._watch_memory, daemon=True)
        self.monitor_thread.start()
        deadline = time.monotonic() + backend["startup_seconds"]
        url = f"http://127.0.0.1:{self.port}/health"
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise StopExperiment("vLLM exited during startup; inspect the run log.")
            if self.memory_limit_hit or self.monitor_error:
                raise StopExperiment("GPU memory monitor stopped the experiment.")
            try:
                with urllib.request.urlopen(url, timeout=3) as response:
                    if response.status == 200:
                        self.sample_memory()
                        if self.project.config.get("execution_policy") and not self.owned_pids:
                            raise StopExperiment("No GPU worker belonging to this server was identified.")
                        return self
            except (urllib.error.URLError, TimeoutError, OSError):
                pass
            time.sleep(2)
        raise StopExperiment("vLLM did not become healthy within the startup timeout.")

    def chat(self, payload):
        if self.memory_limit_hit or self.monitor_error:
            raise StopExperiment("GPU memory monitor stopped the experiment.")
        body = json.dumps(payload).encode()
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            data=body,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.project.config["backend"]["request_seconds"]) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            detail = exc.read(4096).decode("utf-8", errors="replace")
            raise StopExperiment(f"vLLM request failed with HTTP {exc.code}: {detail[:500]}") from None
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            raise StopExperiment("vLLM request failed or timed out.") from None

    def stop(self):
        self.monitor_stop.set()
        if self.monitor_thread:
            self.monitor_thread.join(timeout=25)
        if self.process:
            group = self.process.pid
            try:
                os.killpg(group, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(group, signal.SIGKILL)
                self.process.wait(timeout=10)
            group_alive = True
            for _ in range(20):
                try:
                    os.killpg(group, 0)
                except ProcessLookupError:
                    group_alive = False
                    break
                time.sleep(0.25)
            if group_alive:
                raise StopExperiment("vLLM process group survived cleanup.")
        if self.log:
            self.log.close()
            self.log = None
        if self.process:
            devices = [row for row in _gpu_inventory() if row["uuid"] == self.uuid]
            self.remaining_gpu_pids = devices[0]["pids"] if len(devices) == 1 else []
            self.baseline_pids_survived = self.baseline_pids.issubset(set(self.remaining_gpu_pids))
            policy = self.project.config.get("execution_policy")
            if policy:
                self.gpu_processes_released = len(devices) == 1 and not owned_gpu_pids(self.project, self.uuid, self.process.pid)
            else:
                self.gpu_processes_released = len(devices) == 1 and not devices[0]["pids"]

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, traceback):
        self.stop()
        return False


def image_data_url(project, relative, expected_sha256):
    path = project.path(relative)
    if file_hash(path) != expected_sha256:
        raise StopExperiment("Image differs from the reviewed manifest.")
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def chat_payload(project, item, content):
    inference = project.config["inference"]
    return {
        "model": "qwen35-4b",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
        "max_tokens": inference["max_new_tokens"],
        "temperature": 0,
        "top_p": 1,
        "seed": inference["seed"],
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
