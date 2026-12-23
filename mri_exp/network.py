import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from .core import StopExperiment, file_hash, read_json, redact


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        redirected = super().redirect_request(request, response, code, message, headers, new_url)
        if redirected:
            if urllib.parse.urlparse(new_url).scheme != "https":
                raise StopExperiment("Refusing non-HTTPS redirect.")
            if urllib.parse.urlparse(new_url).netloc != urllib.parse.urlparse(request.full_url).netloc:
                redirected.remove_header("Authorization")
        return redirected


def open_url(url, method="GET", headers=None):
    if urllib.parse.urlparse(url).scheme != "https":
        raise StopExperiment("Only HTTPS downloads are supported.")
    request = urllib.request.Request(url, method=method, headers={"User-Agent": "longitudinal-mri-pilot/1", **(headers or {})})
    if urllib.parse.urlparse(url).hostname == "huggingface.co" and os.getenv("HF_TOKEN"):
        request.add_header("Authorization", "Bearer " + os.environ["HF_TOKEN"])
    try:
        return urllib.request.build_opener(SafeRedirect()).open(request, timeout=30)
    except urllib.error.HTTPError as exc:
        raise StopExperiment(redact(f"HTTP {exc.code} at {urllib.parse.urlparse(url).hostname}; check access/network. Credentials omitted.")) from None
    except (urllib.error.URLError, TimeoutError, OSError):
        raise StopExperiment(redact(f"Network/TLS unavailable at {urllib.parse.urlparse(url).hostname}; no retry loop started.")) from None


def get_json(project, url, limit=4_000_000):
    result, _ = get_json_page(project, url, limit)
    return result


def get_json_page(project, url, limit=4_000_000):
    index = project.reserve_download("api:" + urllib.parse.urlparse(url).hostname, limit)
    observed = 0
    complete = False
    try:
        with open_url(url) as response:
            payload = response.read(limit + 1)
            link = response.headers.get("Link", "")
        observed = len(payload)
        if observed > limit:
            raise StopExperiment("API response exceeds its bounded metadata budget.")
        result = json.loads(payload)
        complete = True
        match = re.search(r'<([^>]+)>;\s*rel="next"', link)
        return result, match.group(1) if match else None
    finally:
        project.finish_download(index, observed, complete)


def download(project, url, relative, size, sha256=None):
    size = int(size)
    target = project.path(relative)
    record = project.path(relative + ".receipt.json")
    if target.exists():
        receipt = read_json(record) if record.exists() else {}
        if receipt.get("size") == size and target.stat().st_size == size and receipt.get("sha256") == file_hash(target) and (not sha256 or receipt["sha256"] == sha256):
            return target
        raise StopExperiment("Existing download lacks a matching receipt; refusing to overwrite.")
    partial = project.path(relative + ".part")
    prior = partial.stat().st_size if partial.exists() else 0
    if prior > size:
        raise StopExperiment("Partial download exceeds declared file size.")
    project.guard(size - prior + 8192)
    index = project.reserve_download(relative, size - prior)
    target.parent.mkdir(parents=True, exist_ok=True)
    headers = {"Range": f"bytes={prior}-"} if prior else {}
    observed = 0
    complete = False
    started = time.monotonic()
    last_report = started
    print(f"DOWNLOAD {relative} total={size} resume={prior}", flush=True)
    try:
        if prior != size:
            with open_url(url, headers=headers) as response:
                if prior and (response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {prior}-")):
                    raise StopExperiment("Server did not honor resume offset; refusing a duplicate full transfer.")
                length = response.headers.get("Content-Length")
                if length is not None and int(length) != size - prior:
                    raise StopExperiment("Download size differs from the pinned manifest.")
                with open(partial, "ab" if prior else "xb") as handle:
                    while observed < size - prior:
                        if time.monotonic() - started > 900:
                            raise StopExperiment("File download exceeded 15 minutes; partial file retained for explicit resume.")
                        chunk = response.read(min(64 * 1024, size - prior - observed))
                        if not chunk:
                            break
                        project.guard_free(len(chunk) + 8192)
                        handle.write(chunk)
                        observed += len(chunk)
                        elapsed = time.monotonic() - started
                        if time.monotonic() - last_report >= 30:
                            print(f"PROGRESS {relative} bytes={prior + observed}/{size} bytes_per_sec={observed / max(elapsed, 0.01):.0f}", flush=True)
                            last_report = time.monotonic()
                        delay = observed / project.config["download_bytes_per_second"] - elapsed
                        if delay > 0:
                            time.sleep(min(delay, 1))
                    handle.flush()
                    os.fsync(handle.fileno())
        if not partial.exists() or partial.stat().st_size != size:
            raise StopExperiment("Incomplete transfer; retained .part for a future explicit resume.")
        checksum = file_hash(partial)
        if sha256 and checksum != sha256:
            raise StopExperiment("SHA256 verification failed; no extraction or installation attempted.")
        os.replace(partial, target)
        project.write_json(relative + ".receipt.json", {"size": size, "sha256": checksum})
        complete = True
        print(f"VERIFIED {relative} size={size} seconds={time.monotonic() - started:.1f}", flush=True)
    except (TimeoutError, OSError):
        raise StopExperiment("Transfer timed out or disconnected; partial file retained and transferred bytes recorded.") from None
    finally:
        project.finish_download(index, observed, complete)
    return target


def repo_info(project, repo):
    return get_json(project, f"https://huggingface.co/api/datasets/{repo}?expand[]=sha&expand[]=gated", limit=65536)


def tree(project, repo, revision, folder):
    url = f"https://huggingface.co/api/datasets/{repo}/tree/{revision}/{folder}?recursive=false&expand=false"
    prefix = f"https://huggingface.co/api/datasets/{repo}/tree/{revision}/"
    result = []
    pages = 0
    while url:
        pages += 1
        if pages > 100:
            raise StopExperiment("Repository tree has too many pages.")
        page, url = get_json_page(project, url)
        if not isinstance(page, list):
            raise StopExperiment("Repository tree page is not a list.")
        result.extend(page)
        if len(result) > 100_000:
            raise StopExperiment("Repository tree has too many entries.")
        if url is not None:
            parsed = urllib.parse.urlparse(url)
            if parsed.scheme != "https" or parsed.netloc != "huggingface.co" or not url.startswith(prefix):
                raise StopExperiment("Repository tree pagination returned an unexpected URL.")
    return result


def file_entry(repo, revision, entry, kind):
    checksum = (entry.get("lfs") or {}).get("oid")
    if checksum is not None and not re.fullmatch(r"[a-f0-9]{64}", checksum):
        checksum = None
    return {"repo": repo, "revision": revision, "remote_path": entry["path"], "size": entry["size"],
            "sha256": checksum, "kind": kind}


def resolve_url(entry):
    return f"https://huggingface.co/datasets/{entry['repo']}/resolve/{entry['revision']}/{entry['remote_path']}"


def preflight(project):
    plan_path = project.path("state/source-plan.json")
    if plan_path.exists() and project.path("data/sources").exists():
        previous = read_json(plan_path)
        if previous.get("files"):
            raise StopExperiment("Source revision is already pinned with local data; do not overwrite preflight.")
    result = {"resources": project.guard(), "hf_token_present": bool(os.getenv("HF_TOKEN")), "repositories": {}, "files": [], "errors": []}
    repos = project.config["source_repositories"]
    for role, repo in repos.items():
        try:
            info = repo_info(project, repo)
            revision = info["sha"]
            result["repositories"][role] = {"repo": repo, "revision": revision, "gated": info.get("gated"), "file_access": "unverified"}
            if role == "primary":
                for folder in ("metadata", "reports", ""):
                    for item in tree(project, repo, revision, folder):
                        if item["type"] == "file" and (item["path"].endswith("_metadata.csv") or item["path"].endswith("_reports.csv") or item["path"] == "splits.csv"):
                            result["files"].append(file_entry(repo, revision, item, "table"))
            elif role == "braintrace":
                for item in tree(project, repo, revision, "cohort"):
                    if item["type"] == "file" and item["path"].rsplit("/", 1)[-1] in ("braintrace_cohort_patients_1778.csv", "braintrace_cohort_studies_7299.csv"):
                        result["files"].append(file_entry(repo, revision, item, "exclusion"))
            if role == "primary":
                access_target = "splits.csv"
            elif role == "atlas":
                images = tree(project, repo, revision, "mri/batch00")
                access_target = next((row["path"] for row in images if row["type"] == "file" and row["path"].endswith("_atlas.zip")), None)
                if not access_target:
                    raise StopExperiment("No atlas file available for a HEAD-only permission probe.")
            else:
                access_target = "cohort/braintrace_cohort_patients_1778.csv"
            with open_url(f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{access_target}", method="HEAD"):
                result["repositories"][role]["file_access"] = "readable"
        except StopExperiment as exc:
            result["errors"].append({"role": role, "message": str(exc)})
    result["table_download_bytes"] = sum(item["size"] for item in result["files"])
    project.write_json("state/source-plan.json", result)
    return {key: value for key, value in result.items() if key != "files"} | {"file_count": len(result["files"])}


def fetch_tables(project):
    plan = read_json(project.path("state/source-plan.json"))
    if set(plan["repositories"]) != {"primary", "atlas", "braintrace"} or plan["errors"] or any(item["file_access"] != "readable" for item in plan["repositories"].values()):
        raise StopExperiment("Source preflight did not verify all repository access; complete access/network setup first.")
    files = plan["files"]
    if sum(item["kind"] == "exclusion" for item in files) != 2 or sum(item["kind"] == "table" for item in files) != 57:
        raise StopExperiment("Unexpected source layout; expected 28 metadata, 28 reports, splits, and two cohort files.")
    new_bytes = sum(item["size"] for item in files if not project.path("data/sources/" + item["repo"].split("/")[-1] + "/" + item["remote_path"]).exists())
    project.guard(new_bytes)
    if new_bytes + project.accounting()["charged_bytes"] > project.download_limit:
        raise StopExperiment("Table download exceeds the remaining cumulative transfer budget.")
    for entry in files:
        relative = "data/sources/" + entry["repo"].split("/")[-1] + "/" + entry["remote_path"]
        download(project, resolve_url(entry), relative, entry["size"], entry["sha256"])
    return {"downloaded_files": len(files), "accounting": project.accounting()}
