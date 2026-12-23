import os
import platform
import subprocess
import sys
import zipfile
from pathlib import Path

from .core import StopExperiment, read_json
from .network import download, get_json, open_url


CPU_PACKAGES = {"numpy": "2.2.6", "scipy": "1.15.3", "pillow": "11.3.0", "nibabel": "5.3.2", "packaging": "25.0", "typing_extensions": "4.15.0", "importlib_resources": "6.5.2"}


def prepare_cpu(project):
    if sys.platform != "linux" or platform.machine() != "x86_64" or sys.version_info[:2] != (3, 11):
        raise StopExperiment("CPU preparation requires server Linux x86_64 / Python 3.11.")
    previous_path = project.path("state/cpu-environment-plan.json")
    previous = {row["name"]: row for row in read_json(previous_path)["wheels"]} if previous_path.exists() else {}
    wheels = []
    for name, version in CPU_PACKAGES.items():
        if name in previous and previous[name]["version"] == version:
            wheels.append(previous[name])
            continue
        metadata = get_json(project, f"https://pypi.org/pypi/{name}/{version}/json", limit=4_000_000)
        candidates = []
        for item in metadata["urls"]:
            filename = item["filename"]
            if not filename.endswith(".whl") or item.get("yanked"):
                continue
            pure = filename.endswith(("py3-none-any.whl", "py2.py3-none-any.whl"))
            binary = "-cp311-cp311-" in filename and "manylinux" in filename and filename.endswith("x86_64.whl") and any(tag in filename for tag in ("manylinux_2_17", "manylinux2014", "manylinux_2_27", "manylinux_2_28"))
            if pure or binary:
                candidates.append(item)
        if not candidates:
            raise StopExperiment("No compatible pinned CPU wheel: " + name)
        item = sorted(candidates, key=lambda row: row["filename"])[0]
        wheels.append({"name": name, "version": version, "filename": item["filename"], "url": item["url"], "size": item["size"], "sha256": item["digests"]["sha256"]})
    plan = {"kind": "cpu", "wheels": wheels, "compressed_bytes": sum(item["size"] for item in wheels), "base_python": sys.executable}
    project.write_json("state/cpu-environment-plan.json", plan)
    return {"packages": CPU_PACKAGES, "compressed_bytes": plan["compressed_bytes"], "installs_now": False}


def install_plan(project, plan_relative):
    plan = read_json(project.path(plan_relative))
    wheels = plan["wheels"]
    if plan["kind"] == "inference":
        size_path = project.path("state/inference-size-plan.json")
        if not size_path.exists():
            raise StopExperiment("Probe wheel expansion sizes before any inference package download.")
        from .core import digest
        sizes = read_json(size_path)
        if not sizes.get("complete") or sizes["plan_digest"] != digest(plan):
            raise StopExperiment("Wheel size plan is stale; re-probe the exact pinned plan.")
        return install_inference_sequentially(project, plan, sizes)
    venv = project.path(".venv")
    if not (venv / "pyvenv.cfg").exists():
        project.guard(100_000_000)
        subprocess.run([sys.executable, "-m", "venv", "--symlinks", str(venv)], check=True, timeout=120)
    if "include-system-site-packages = false" not in (venv / "pyvenv.cfg").read_text():
        raise StopExperiment("Project venv must not inherit shared service packages.")
    python = venv / "bin/python"
    total = sum(item["size"] for item in wheels if not project.path("cache/wheels/" + item["filename"]).exists())
    project.guard(total * 2 + 100_000_000)
    if project.accounting()["charged_bytes"] + total > project.download_limit:
        raise StopExperiment("Dependency wheels exceed cumulative transfer budget.")
    paths, unpacked = [], 0
    for item in wheels:
        path = download(project, item["url"], "cache/wheels/" + item["filename"], item["size"], item["sha256"])
        with zipfile.ZipFile(path) as zipped:
            unpacked += sum(member.file_size for member in zipped.infolist())
        paths.append(str(path))
    project.guard(unpacked * 2 + 100_000_000)
    command = [str(python), "-m", "pip", "install", "--no-index", "--no-deps", "--no-compile", "--no-cache-dir", "--disable-pip-version-check", *paths]
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600, env=os.environ)
    project.write_json("state/installation.json", {"kind": plan["kind"], "returncode": result.returncode, "uncompressed_wheel_bytes": unpacked, "output": result.stdout})
    if result.returncode:
        raise StopExperiment("Isolated dependency install failed; inspect state/installation.json.")
    checked = subprocess.run([str(python), "-m", "pip", "check"], text=True, capture_output=True, timeout=60)
    if checked.returncode:
        raise StopExperiment("Isolated dependency check failed: " + checked.stdout.strip())
    installed = subprocess.run([str(python), "-m", "pip", "freeze"], text=True, capture_output=True, check=True, timeout=60)
    project.write_json("state/environment-lock.json", {"python": str(python), "packages": installed.stdout.splitlines(), "isolated": True})
    return {"kind": plan["kind"], "installed": len(paths), "project_usage": project.guard(), "inference_ready": plan["kind"] == "inference"}


def prepare_inference(project):
    from packaging.markers import default_environment
    from packaging.requirements import Requirement
    from packaging.tags import sys_tags
    from packaging.utils import canonicalize_name
    from packaging.version import Version
    if sys.platform != "linux" or sys.version_info[:2] != (3, 11):
        raise StopExperiment("Resolve dependencies in isolated Linux Python 3.11 venv.")
    existing = project.path("state/inference-environment-plan.json")
    if existing.exists():
        plan = read_json(existing)
        return {"packages": len(plan["wheels"]), "compressed_bytes": plan["compressed_bytes"], "installs_now": False, "reused_pinned_plan": True}
    requested = ["torch==2.9.1", "torchvision==0.24.1", "transformers==4.57.3", "bitsandbytes==0.48.2", "accelerate==1.12.0"]
    requested += [f"{name}=={version}" for name, version in CPU_PACKAGES.items()]
    ranks = {tag: position for position, tag in enumerate(sys_tags())}
    constraints, resolved = {}, {}
    pending = [Requirement(value) for value in requested]
    environment = {**default_environment(), "extra": ""}
    while pending:
        requirement = pending.pop(0)
        if requirement.marker and not requirement.marker.evaluate(environment):
            continue
        if requirement.url or requirement.extras:
            raise StopExperiment("Dependency extras/direct references require explicit review: " + requirement.name)
        name = canonicalize_name(requirement.name)
        constraints.setdefault(name, []).append(requirement.specifier)
        if name in resolved:
            if not all(Version(resolved[name]["version"]) in spec for spec in constraints[name]):
                raise StopExperiment("Dependency version conflict; no packages installed: " + name)
            continue
        fixed = next((specifier.version for spec in constraints[name] for specifier in spec if specifier.operator == "=="), None)
        index = get_json(project, f"https://pypi.org/pypi/{name}/{fixed}/json" if fixed else f"https://pypi.org/pypi/{name}/json", limit=12_000_000)
        version, entry = select_release(index, constraints[name], ranks, platform.python_version())
        if version != index["info"]["version"]:
            index = get_json(project, f"https://pypi.org/pypi/{name}/{version}/json", limit=12_000_000)
        resolved[name] = {"name": name, "version": version, "filename": entry["filename"], "url": entry["url"], "size": entry["size"], "sha256": entry["digests"]["sha256"]}
        pending.extend(Requirement(value) for value in index["info"].get("requires_dist") or [])
        if len(resolved) > 90:
            raise StopExperiment("Dependency graph exceeded bounded plan size.")
    wheels = list(resolved.values())
    plan = {"kind": "inference", "wheels": wheels, "compressed_bytes": sum(row["size"] for row in wheels)}
    project.write_json("state/inference-environment-plan.json", plan)
    return {"packages": len(wheels), "compressed_bytes": plan["compressed_bytes"], "installs_now": False, "note": "Actual wheel expansion is checked before install; stop instead of exceeding the authorized budget."}


def select_release(index, constraints, ranks, python_version):
    from packaging.specifiers import SpecifierSet
    from packaging.utils import parse_wheel_filename
    from packaging.version import Version, InvalidVersion
    releases = index.get("releases", {index["info"]["version"]: index["urls"]})
    candidates = []
    for name in releases:
        try:
            version = Version(name)
        except InvalidVersion:
            continue
        if not version.is_prerelease and all(version in spec for spec in constraints):
            candidates.append((version, name))
    for _, version in sorted(candidates, reverse=True):
        compatible = []
        for entry in releases[version]:
            if not entry["filename"].endswith(".whl") or entry.get("yanked"):
                continue
            if entry.get("requires_python") and Version(python_version) not in SpecifierSet(entry["requires_python"]):
                continue
            _, _, _, wheel_tags = parse_wheel_filename(entry["filename"])
            rank = min((ranks[tag] for tag in wheel_tags if tag in ranks), default=None)
            if rank is not None:
                compatible.append((rank, entry))
        if compatible:
            return version, sorted(compatible, key=lambda pair: (pair[0], pair[1]["filename"]))[0][1]
    raise StopExperiment("No compatible wheel within constraints; source builds forbidden: " + index["info"].get("name", "unknown"))


class RemoteZipDirectory:
    def __init__(self, project, item):
        self.project, self.item = project, item
        self.position = 0
        self.cached_ranges = []
        self.transferred = 0
        start = max(0, item["size"] - 65557)
        self._range(start, item["size"] - start)

    def _range(self, start, size):
        if size > 2_000_000 or self.transferred + size > 8_000_000:
            raise StopExperiment("Wheel directory metadata exceeds bounded probe budget.")
        attempt = self.project.reserve_download("wheel-directory:" + self.item["filename"], size)
        observed, complete = 0, False
        try:
            with open_url(self.item["url"], headers={"Range": f"bytes={start}-{start + size - 1}"}) as response:
                if response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
                    raise StopExperiment("Wheel server ignored range request; abort without fetching full wheel.")
                data = response.read(size)
                observed = len(data)
                if observed != size:
                    raise StopExperiment("Incomplete wheel directory range response.")
            complete = True
        finally:
            self.project.finish_download(attempt, observed, complete)
        self.transferred += observed
        self.cached_ranges.append((start, data))
        return data

    def seek(self, offset, whence=0):
        self.position = offset + (self.position if whence == 1 else self.item["size"] if whence == 2 else 0)
        if self.position < 0:
            raise ValueError("Negative seek")
        return self.position

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def read(self, size=-1):
        size = min(size if size >= 0 else self.item["size"] - self.position, self.item["size"] - self.position)
        if size <= 0:
            return b""
        start = self.position
        data = next((payload[start - offset:start - offset + size] for offset, payload in self.cached_ranges if offset <= start and start + size <= offset + len(payload)), None)
        if data is None:
            data = self._range(start, size)
        self.position += len(data)
        return data


def probe_inference_sizes(project):
    from .core import digest
    plan = read_json(project.path("state/inference-environment-plan.json"))
    previous_path = project.path("state/inference-size-plan.json")
    previous = read_json(previous_path) if previous_path.exists() else {}
    known = {row["filename"]: row for row in previous.get("wheels", [])} if previous.get("plan_digest") == digest(plan) else {}
    rows = []
    for item in plan["wheels"]:
        if item["filename"] in known:
            rows.append(known[item["filename"]])
            continue
        local = project.path("cache/wheels/" + item["filename"])
        reader = str(local) if local.exists() else RemoteZipDirectory(project, item)
        with zipfile.ZipFile(reader) as zipped:
            expanded = sum(member.file_size for member in zipped.infolist())
        rows.append({"filename": item["filename"], "expanded_bytes": expanded, "compressed_bytes": item["size"]})
        project.write_json("state/inference-size-plan.json", {"plan_digest": digest(plan), "wheels": rows, "complete": False})
    pending = sum(item["size"] for item in plan["wheels"] if not project.path("cache/wheels/" + item["filename"]).exists())
    expanded = sum(row["expanded_bytes"] for row in rows)
    peak = pending + 2 * expanded + 100_000_000
    current = project.guard()
    strategy = sequential_budget(project, plan, rows)
    result = {"plan_digest": digest(plan), "wheels": rows, "complete": True, "expanded_bytes": expanded,
              "compressed_bytes": plan["compressed_bytes"], "additional_peak_bytes": peak,
              "projected_peak_bytes": current["used_bytes"] + peak,
              "fits_project_limit": current["used_bytes"] + peak + 64_000_000 <= project.disk_limit,
              "package_payload_downloaded": False, "sequential_install": strategy}
    project.write_json("state/inference-size-plan.json", result)
    return {key: value for key, value in result.items() if key != "wheels"}


def installed_packages(project):
    python = project.path(".venv") / "bin/python"
    result = subprocess.run([str(python), "-m", "pip", "list", "--format=json"], check=True, text=True, capture_output=True, timeout=60)
    import json
    from packaging.utils import canonicalize_name
    return {canonicalize_name(row["name"]): row["version"] for row in json.loads(result.stdout)}


def sequential_budget(project, plan, sizes):
    from packaging.utils import canonicalize_name
    installed = installed_packages(project)
    expansion = {row["filename"]: row["expanded_bytes"] for row in sizes}
    pending = []
    for item in plan["wheels"]:
        current = installed.get(canonicalize_name(item["name"]))
        if current is not None and current != item["version"]:
            raise StopExperiment("Isolated environment contains a different pinned version; review before replacing " + item["name"])
        if current != item["version"]:
            pending.append(item)
    pending.sort(key=lambda row: row["size"] + expansion[row["filename"]], reverse=True)
    used = project.guard()["used_bytes"]
    peak = used
    download_bytes = 0
    for item in pending:
        cached = project.path("cache/wheels/" + item["filename"]).exists()
        compressed = 0 if cached else item["size"]
        download_bytes += compressed
        unpacked = expansion[item["filename"]]
        peak = max(peak, used + compressed + 2 * unpacked + 100_000_000)
        used += unpacked - (item["size"] if cached else 0)
    return {"order": [item["filename"] for item in pending], "pending_packages": len(pending),
            "additional_download_bytes": download_bytes, "projected_peak_bytes": peak,
            "projected_final_bytes": used, "remaining_for_data_bytes": max(0, project.disk_limit - used - 64_000_000),
            "fits_project_limit": peak + 64_000_000 <= project.disk_limit}


def install_inference_sequentially(project, plan, size_plan):
    budget = sequential_budget(project, plan, size_plan["wheels"])
    if not budget["fits_project_limit"]:
        raise StopExperiment("Even sequential inference installation exceeds the project budget; no package payload downloaded.")
    if project.accounting()["charged_bytes"] + budget["additional_download_bytes"] > project.download_limit:
        raise StopExperiment("Inference installation exceeds cumulative transfer budget.")
    expansion = {row["filename"]: row["expanded_bytes"] for row in size_plan["wheels"]}
    by_file = {row["filename"]: row for row in plan["wheels"]}
    python = project.path(".venv") / "bin/python"
    if "include-system-site-packages = false" not in project.path(".venv/pyvenv.cfg").read_text():
        raise StopExperiment("Only a fully isolated experiment environment may be modified.")
    for filename in budget["order"]:
        item = by_file[filename]
        relative = "cache/wheels/" + filename
        cached = project.path(relative).exists()
        project.guard((0 if cached else item["size"]) + 2 * expansion[filename] + 100_000_000)
        path = download(project, item["url"], relative, item["size"], item["sha256"])
        with zipfile.ZipFile(path) as zipped:
            if sum(member.file_size for member in zipped.infolist()) != expansion[filename]:
                raise StopExperiment("Wheel expansion differs from the preflight size record.")
        result = subprocess.run([str(python), "-m", "pip", "install", "--no-index", "--no-deps", "--no-compile", "--no-cache-dir", "--disable-pip-version-check", str(path)],
                                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600, env=os.environ)
        project.append("state/inference-installation.jsonl", {"package": item["name"], "version": item["version"], "returncode": result.returncode, "output": result.stdout})
        if result.returncode:
            raise StopExperiment("Isolated sequential install failed; preserve this wheel and inspect installation log.")
        path.unlink()
        project.append("state/cleanup.jsonl", {"removed": relative, "reason": "verified wheel installed; network accounting retained", "recoverable": "pinned PyPI URL and SHA256"})
        project.guard()
    checked = subprocess.run([str(python), "-m", "pip", "check"], text=True, capture_output=True, timeout=60)
    if checked.returncode:
        raise StopExperiment("Sequential install dependency check failed: " + checked.stdout.strip())
    packages = installed_packages(project)
    project.write_json("state/environment-lock.json", {"python": str(python), "packages": packages, "isolated": True})
    return {"installed_now": len(budget["order"]), "project_usage": project.guard(), "dependencies_installed": True, "gpu_inference_validated": False}
