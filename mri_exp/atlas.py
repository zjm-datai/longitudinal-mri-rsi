import hashlib
import os
import stat
import zipfile
from pathlib import PurePosixPath

from .core import StopExperiment, file_hash, read_json, read_rows, safe_id
from .network import download, open_url, resolve_url, tree


def atlas_plan(project, partition="development", limit=1):
    cases = read_rows(project.path("data/private/selected_cases.jsonl"))
    cases = [row for row in cases if row["partition"] == partition][:limit]
    if not cases:
        raise StopExperiment("No manually accepted cases in the selected partition.")
    if partition == "pilot":
        from .inputs import protocol_digest
        frozen = project.path("data/manifests/protocol_freeze.json")
        if not frozen.exists() or read_json(frozen)["protocol_digest"] != protocol_digest(project):
            raise StopExperiment("Freeze the development protocol before acquiring pilot images.")
    source = read_json(project.path("state/source-plan.json"))["repositories"]["atlas"]
    entries = {}
    batch_files = {}
    for row in cases:
        for timepoint in ("t0", "t1"):
            batch = safe_id(row["batch_" + timepoint])
            study = safe_id(row["study_" + timepoint])
            series = safe_id(row["series_" + timepoint])
            if batch not in batch_files:
                batch_files[batch] = {
                    item["path"]: item
                    for item in tree(project, source["repo"], source["revision"], f"mri/{batch}")
                    if item.get("type") == "file"
                }
            remote_path = f"mri/{batch}/{study}_atlas.zip"
            upstream = batch_files[batch].get(remote_path)
            if upstream is None:
                raise StopExperiment("Atlas archive is absent from the pinned repository tree.")
            entry = {
                "repo": source["repo"], "revision": source["revision"],
                "remote_path": remote_path, "study_uid": study,
                "series_id": series, "batch_id": batch,
                "member": f"{study}/atlas_img/{study}_atlas_{series}.nii.gz",
                "local_image": f"data/images/atlas/{study}/{study}_atlas_{series}.nii.gz",
            }
            with open_url(resolve_url(entry), method="HEAD") as response:
                length = response.headers.get("X-Linked-Size") or response.headers.get("Content-Length")
            if length is None or int(length) <= 0:
                raise StopExperiment("Atlas HEAD did not provide a reliable size; no file was downloaded.")
            if int(length) != int(upstream["size"]):
                raise StopExperiment("Atlas HEAD size disagrees with the pinned repository tree.")
            entry["size"] = int(length)
            checksum = (upstream.get("lfs") or {}).get("oid")
            if checksum is None or len(checksum) != 64 or any(char not in "0123456789abcdef" for char in checksum):
                raise StopExperiment("Atlas tree entry lacks a valid upstream SHA256.")
            entry["sha256"] = checksum
            entries[study] = entry
    result = {"cases": cases, "entries": list(entries.values()), "compressed_bytes": sum(row["size"] for row in entries.values())}
    project.write_json("state/atlas-plan.json", result)
    return {"pairs": len(cases), "studies": len(entries), "compressed_bytes": result["compressed_bytes"]}


def _verified_extraction(project, entry):
    receipt_path = project.path(entry["local_image"] + ".receipt.json")
    image = project.path(entry["local_image"])
    if not receipt_path.exists() or not image.exists():
        return False
    receipt = read_json(receipt_path)
    if receipt["revision"] != entry["revision"] or receipt["member"] != entry["member"] or receipt["sha256"] != file_hash(image):
        raise StopExperiment("Previously extracted atlas image failed provenance validation.")
    return True


def fetch_atlas(project):
    plan = read_json(project.path("state/atlas-plan.json"))
    entries = [entry for entry in plan["entries"] if not _verified_extraction(project, entry)]
    if sum(entry["size"] for entry in entries) + project.accounting()["charged_bytes"] > project.download_limit:
        raise StopExperiment("Selected atlas files exceed the remaining cumulative transfer budget.")
    for entry in entries:
        relative = f"data/raw/atlas/{entry['batch_id']}/{entry['study_uid']}_atlas.zip"
        archive = download(project, resolve_url(entry), relative, entry["size"], entry.get("sha256"))
        destination = project.path(entry["local_image"])
        if destination.exists():
            raise StopExperiment("Unreceipted existing image needs review; refusing overwrite.")
        with zipfile.ZipFile(archive) as zipped:
            if len(zipped.namelist()) != len(set(zipped.namelist())):
                raise StopExperiment("Archive has duplicate member names.")
            for member in zipped.infolist():
                path = PurePosixPath(member.filename)
                if path.is_absolute() or ".." in path.parts or "\\" in member.filename or stat.S_ISLNK(member.external_attr >> 16):
                    raise StopExperiment("Archive contains unsafe paths or symlinks.")
            try:
                member = zipped.getinfo(entry["member"])
            except KeyError:
                raise StopExperiment("Expected selected sequence is absent from atlas archive.") from None
            project.guard(member.file_size + 8192)
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = project.path(entry["local_image"] + ".extract")
            checksum = hashlib.sha256()
            written = 0
            with zipped.open(member) as source, open(temporary, "xb") as target:
                while chunk := source.read(1024 * 1024):
                    project.guard_free(len(chunk) + 8192)
                    written += len(chunk)
                    if written > member.file_size:
                        raise StopExperiment("Archive expanded beyond its declared size.")
                    target.write(chunk)
                    checksum.update(chunk)
            if written != member.file_size:
                raise StopExperiment("Extracted image size mismatch.")
            os.replace(temporary, destination)
        project.write_json(entry["local_image"] + ".receipt.json", {
            "revision": entry["revision"], "source_zip_sha256": file_hash(archive), "member": entry["member"],
            "sha256": checksum.hexdigest(), "size": written,
        })
        archive.unlink()
        project.append("state/cleanup.jsonl", {"removed": relative, "reason": "verified selected sequence extracted", "recoverable": "upstream pinned revision"})
    manifest_path = project.path("data/private/atlas_cases.jsonl")
    completed = {row["case_id"]: row for row in read_rows(manifest_path)} if manifest_path.exists() else {}
    entries_by_study = {entry["study_uid"]: entry for entry in plan["entries"]}
    for row in plan["cases"]:
        completed[row["case_id"]] = {
            **row,
            "path_t0": entries_by_study[row["study_t0"]]["local_image"],
            "path_t1": entries_by_study[row["study_t1"]]["local_image"],
        }
    project.write_rows("data/private/atlas_cases.jsonl", sorted(completed.values(), key=lambda row: row["case_id"]), replace=True)
    return {"completed_pairs_total": len(completed), "new_studies": len(entries), "accounting": project.accounting()}
