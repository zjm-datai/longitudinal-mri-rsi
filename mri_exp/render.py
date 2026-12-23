import html
import io
import math
import os
from pathlib import Path

from .core import StopExperiment, digest, file_hash, read_json, read_rows, safe_id


PLANE_CODES = {"axial": "z", "coronal": "y", "sagittal": "x"}
PLANE_ORIENTATION = {
    "axial": "axial, neurological: left on left",
    "coronal": "coronal: left on left",
    "sagittal": "sagittal: anterior left",
}


def variant_settings(project, variant=None):
    render = project.config["render"]
    name = variant or render["default_variant"]
    safe_id(name)
    settings = render["variants"].get(name)
    if settings is None:
        raise StopExperiment("Unknown MRI input variant.")
    panels = settings.get("panels") or []
    if not 1 <= len(panels) <= 16 or any(panel.get("plane") not in PLANE_CODES for panel in panels):
        raise StopExperiment("MRI input variant has invalid panels.")
    if any(not isinstance(panel.get("mm"), (int, float)) or not math.isfinite(panel["mm"]) for panel in panels):
        raise StopExperiment("Slice coordinates must be finite numbers.")
    if len({(panel["plane"], panel["mm"]) for panel in panels}) != len(panels):
        raise StopExperiment("Duplicate slice coordinates.")
    if not isinstance(settings.get("columns"), int) or not 1 <= settings["columns"] <= 4:
        raise StopExperiment("Invalid mosaic columns.")
    if settings.get("kind") not in ("mosaic", "independent"):
        raise StopExperiment("MRI input variant has an unsupported render kind.")
    if settings.get("window_mode") not in ("shared", "per_timepoint"):
        raise StopExperiment("MRI input variant has an unsupported window mode.")
    if not 64 <= int(settings.get("tile_pixels", 0)) <= 512:
        raise StopExperiment("MRI input tile size is outside the reviewed range.")
    return name, settings


def render_variant_digest(project, variant=None):
    render = project.config["render"]
    name, settings = variant_settings(project, variant)
    return digest({
        "schema": 2,
        "variant": name,
        "settings": settings,
        "percentiles": render["percentiles"],
        "orientation": render["orientation"],
        "renderer_sha256": file_hash(Path(__file__)),
    })


def public_manifest_path(variant):
    return f"data/manifests/public_cases_{safe_id(variant)}.jsonl"


def freeze_path(variant):
    return f"data/manifests/protocol_freeze_{safe_id(variant)}.json"


def runtime_project(project, variant):
    import copy
    from .core import Project
    _, settings = variant_settings(project, variant)
    config = copy.deepcopy(project.config)
    config["backend"]["image_limit"] = 2 * len(settings["panels"]) if settings["kind"] == "independent" else 2
    if config["backend"]["image_limit"] > 16:
        raise StopExperiment("Independent images exceed the 16-image authorization.")
    return Project(project.root, config)


def load_volume(project, relative):
    import nibabel as nib
    import numpy as np
    image = nib.load(str(project.path(relative)))
    if len(image.shape) != 3 or min(image.shape) < 2 or math.prod(image.shape) > project.config["render"]["max_volume_voxels"]:
        raise StopExperiment("Unexpected volume shape or voxel count.")
    affine = image.affine
    if not np.isfinite(affine).all() or abs(np.linalg.det(affine[:3, :3])) < 1e-8:
        raise StopExperiment("Invalid NIfTI affine.")
    source = {"shape": list(image.shape), "affine": affine.tolist(), "orientation": list(nib.aff2axcodes(affine)), "spacing": [float(value) for value in image.header.get_zooms()]}
    image = nib.as_closest_canonical(image)
    if not np.allclose(image.affine[:3, :3], np.diag(np.diag(image.affine[:3, :3])), atol=1e-3):
        raise StopExperiment("Atlas remains oblique after canonicalization; review rather than silently slicing it.")
    return image, source


def mosaic(project, image, relative, modality):
    import numpy as np
    from PIL import Image, ImageDraw
    settings = project.config["render"]
    data = image.get_fdata(dtype=np.float32, caching="unchanged")
    if not np.isfinite(data).all():
        raise StopExperiment("Volume contains nonfinite intensities.")
    positive = data[data > 0]
    if positive.size < 32:
        raise StopExperiment("No usable signal in volume.")
    low, high = np.percentile(positive, settings["percentiles"])
    if high <= low:
        raise StopExperiment("Degenerate intensity window.")
    size, columns = settings["tile_pixels"], settings["columns"]
    canvas = Image.new("RGB", (columns * size, math.ceil(len(settings["z_mm"]) / columns) * size + 32), "black")
    ImageDraw.Draw(canvas).text((8, 8), modality + " | axial, neurological: left on left", fill="white")
    slices = []
    for index, z_mm in enumerate(settings["z_mm"]):
        voxel = int(round((z_mm - image.affine[2, 3]) / image.affine[2, 2]))
        if not 0 <= voxel < data.shape[2]:
            raise StopExperiment("Fixed physical slice position falls outside atlas coverage.")
        slab = np.rot90(data[:, :, voxel])
        pixels = (np.clip((slab - low) / (high - low), 0, 1) * 255).astype(np.uint8)
        tile = Image.fromarray(pixels).convert("RGB")
        width_mm = slab.shape[1] * float(image.header.get_zooms()[0])
        height_mm = slab.shape[0] * float(image.header.get_zooms()[1])
        factor = (size - 24) / max(width_mm, height_mm)
        tile = tile.resize((max(1, round(width_mm * factor)), max(1, round(height_mm * factor))), Image.Resampling.LANCZOS)
        x_offset, y_offset = (index % columns) * size, 32 + (index // columns) * size
        canvas.paste(tile, (x_offset + (size - tile.width) // 2, y_offset + 24))
        ImageDraw.Draw(canvas).text((x_offset + 4, y_offset + 4), f"z={z_mm:g}mm L | R", fill="white")
        slices.append({"z_mm": z_mm, "voxel_z": voxel, "positive_pixels": int((slab > 0).sum())})
    saved = _save_png(project, relative, canvas)
    return {**saved, "slices": slices, "window": [float(low), float(high)]}


def _shared_window(project, images):
    import numpy as np
    positive = []
    for data in images:
        if not np.isfinite(data).all():
            raise StopExperiment("Volume contains nonfinite intensities.")
        values = data[data > 0]
        if values.size < 32:
            raise StopExperiment("No usable signal in volume.")
        positive.append(values)
    low, high = np.percentile(np.concatenate(positive), project.config["render"]["percentiles"])
    if high <= low:
        raise StopExperiment("Degenerate intensity window.")
    return float(low), float(high)


def _voxel_index(image, plane, coordinate_mm):
    axis = {"sagittal": 0, "coronal": 1, "axial": 2}[plane]
    origin = float(image.affine[axis, 3])
    spacing = float(image.affine[axis, axis])
    if spacing == 0:
        raise StopExperiment("Zero spacing in selected MRI axis.")
    voxel = int(round((float(coordinate_mm) - origin) / spacing))
    if not 0 <= voxel < image.shape[axis]:
        raise StopExperiment(f"{plane} coordinate falls outside atlas coverage.")
    return voxel


def _plane_slab(data, plane, voxel):
    import numpy as np
    if plane == "axial":
        return np.rot90(data[:, :, voxel]), (0, 1)
    if plane == "coronal":
        return np.flipud(data[:, voxel, :].T), (0, 2)
    if plane == "sagittal":
        return np.flipud(np.fliplr(data[voxel, :, :].T)), (1, 2)
    raise StopExperiment("Unsupported slice plane.")


def _render_tile(image, slab, plane, coordinate_mm, voxel, width_axis, height_axis, low, high, size, modality):
    import numpy as np
    from PIL import Image, ImageDraw
    low, high = np.float64(low), np.float64(high)
    pixels = (np.clip((slab - low) / (high - low), 0, 1) * 255).astype(np.uint8)
    tile = Image.fromarray(pixels).convert("RGB")
    zooms = image.header.get_zooms()
    width_mm = slab.shape[1] * float(zooms[width_axis])
    height_mm = slab.shape[0] * float(zooms[height_axis])
    factor = (size - 24) / max(width_mm, height_mm)
    tile = tile.resize(
        (max(1, round(width_mm * factor)), max(1, round(height_mm * factor))),
        Image.Resampling.LANCZOS,
    )
    canvas = Image.new("RGB", (size, size), "black")
    canvas.paste(tile, ((size - tile.width) // 2, 24))
    draw = ImageDraw.Draw(canvas)
    side_labels = "A | P" if plane == "sagittal" else "L | R"
    draw.text((4, 4), f"{PLANE_CODES[plane]}={coordinate_mm:g}mm {side_labels}", fill="white")
    metadata = {
        "plane": plane,
        "mm": float(coordinate_mm),
        "voxel": int(voxel),
        "positive_pixels": int((slab > 0).sum()),
    }
    return canvas, metadata


def _save_png(project, relative, canvas):
    buffer = io.BytesIO()
    canvas.save(buffer, format="PNG")
    payload = buffer.getvalue()
    project.guard(len(payload))
    target = project.path(relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.read_bytes() != payload:
            raise StopExperiment("Existing rendering differs; use a new variant version.")
        return {"path": relative, "sha256": file_hash(target), "pixels": list(canvas.size)}
    with open(target, "xb") as handle:
        handle.write(payload)
    return {"path": relative, "sha256": file_hash(target), "pixels": list(canvas.size)}


def render_timepoint(project, image, relative_base, modality, variant, window):
    import numpy as np
    from PIL import Image, ImageDraw
    _, settings = variant_settings(project, variant)
    data = image.get_fdata(dtype=np.float32, caching="unchanged")
    size = int(settings["tile_pixels"])
    tiles, slices = [], []
    for panel in settings["panels"]:
        plane, coordinate = panel["plane"], float(panel["mm"])
        voxel = _voxel_index(image, plane, coordinate)
        slab, (width_axis, height_axis) = _plane_slab(data, plane, voxel)
        tile, metadata = _render_tile(
            image, slab, plane, coordinate, voxel, width_axis, height_axis,
            window[0], window[1], size, modality,
        )
        tiles.append(tile)
        slices.append(metadata)
    if settings["kind"] == "independent":
        outputs = []
        for index, tile in enumerate(tiles):
            relative = f"{relative_base}_{index:02d}_{slices[index]['plane']}.png"
            outputs.append(_save_png(project, relative, tile))
        return {
            "images": [row["path"] for row in outputs],
            "sha256s": [row["sha256"] for row in outputs],
            "slices": slices,
            "window": list(window),
        }

    columns = int(settings["columns"])
    rows = math.ceil(len(tiles) / columns)
    canvas = Image.new("RGB", (columns * size, rows * size + 32), "black")
    planes = {panel["plane"] for panel in settings["panels"]}
    description = "axial, neurological: left on left" if planes == {"axial"} else "x=sagittal A|P; y=coronal L|R; z=axial L|R"
    ImageDraw.Draw(canvas).text((8, 8), modality + " | " + description, fill="white")
    for index, tile in enumerate(tiles):
        canvas.paste(tile, ((index % columns) * size, 32 + (index // columns) * size))
    output = _save_png(project, f"{relative_base}.png", canvas)
    return {
        "images": [output["path"]],
        "sha256s": [output["sha256"]],
        "slices": slices,
        "window": list(window),
    }


def render_cases(project, partition="development", limit=20, variant=None):
    import numpy as np
    from nibabel.processing import resample_from_to
    name, _ = variant_settings(project, variant)
    cases = sorted((row for row in read_rows(project.path("data/private/atlas_cases.jsonl")) if row["partition"] == partition), key=lambda row: row["case_id"])[:limit]
    layout = render_variant_digest(project, name)
    frozen_path = project.path(freeze_path(name))
    if partition == "pilot":
        if not frozen_path.exists() or read_json(frozen_path).get("variant") != name or read_json(frozen_path)["layout_digest"] != layout:
            raise StopExperiment("Freeze the matching development variant before rendering pilot cases.")
    elif frozen_path.exists() and read_json(frozen_path).get("variant", name) == name and read_json(frozen_path)["layout_digest"] != layout:
        raise StopExperiment("Cannot change a frozen development rendering variant.")
    public_path = project.path(public_manifest_path(name))
    public = {row["case_id"]: row for row in read_rows(public_path)} if public_path.exists() else {}
    if any(row["layout_digest"] != layout for row in public.values()):
        raise StopExperiment("A variant manifest already exists with another rendering; use a new variant name.")
    qc_path = f"data/private/render_qc_{name}.jsonl"
    previous_qc = read_rows(project.path(qc_path)) if project.path(qc_path).exists() else []
    qc_rows = []
    for row in cases:
        case_id = safe_id(row["case_id"])
        if case_id in public and public[case_id]["layout_digest"] == layout:
            for timepoint in ("t0", "t1"):
                for path, expected_hash in zip(public[case_id]["images_" + timepoint], public[case_id]["sha256s_" + timepoint]):
                    if file_hash(project.path(path)) != expected_hash:
                        raise StopExperiment("Rendered file failed checksum verification.")
            continue
        project.guard(20_000_000)
        earlier, earlier_header = load_volume(project, row["path_t0"])
        later, later_header = load_volume(project, row["path_t1"])
        resampled = later.shape != earlier.shape or not np.allclose(earlier.affine, later.affine, atol=1e-3)
        if resampled:
            later = resample_from_to(later, (earlier.shape, earlier.affine), order=1, mode="constant", cval=0)
        earlier_data = earlier.get_fdata(dtype=np.float32, caching="unchanged")
        later_data = later.get_fdata(dtype=np.float32, caching="unchanged")
        _, settings = variant_settings(project, name)
        if settings["window_mode"] == "shared":
            window_t0 = window_t1 = _shared_window(project, (earlier_data, later_data))
        else:
            window_t0 = _shared_window(project, (earlier_data,))
            window_t1 = _shared_window(project, (later_data,))
        entry = {
            key: row[key]
            for key in ("case_id", "patient_uid", "study_t0", "study_t1", "interval_days", "modality", "partition", "prior_report")
        }
        entry.update({"render_variant": name, "layout_digest": layout, "qc_approved": False})
        base = f"data/rendered/{layout[:12]}/{case_id}/{name}"
        rendered_by_timepoint = {}
        windows = {"t0": window_t0, "t1": window_t1}
        for timepoint, image in (("t0", earlier), ("t1", later)):
            rendered = render_timepoint(project, image, f"{base}/{timepoint}", row["modality"], name, windows[timepoint])
            if name == "axial8_mosaic" and project.path("data/manifests/public_cases.jsonl").exists():
                legacy = {record["case_id"]: record for record in read_rows(project.path("data/manifests/public_cases.jsonl"))}
                if case_id not in legacy or rendered["sha256s"][0] != legacy[case_id]["sha256_" + timepoint]:
                    raise StopExperiment("R0 must be byte-identical to the original baseline image.")
            rendered_by_timepoint[timepoint] = rendered
            entry["images_" + timepoint] = rendered["images"]
            entry["sha256s_" + timepoint] = rendered["sha256s"]
        public[case_id] = entry
        qc_rows.append({
            "case_id": case_id,
            "render_variant": name,
            "header_t0": earlier_header,
            "header_t1": later_header,
            "resampled_t1": resampled,
            "layout_digest": layout,
            "windows": {timepoint: list(windows[timepoint]) for timepoint in ("t0", "t1")},
            "slices_t0": rendered_by_timepoint["t0"]["slices"],
            "slices_t1": rendered_by_timepoint["t1"]["slices"],
            "source_sha256_t0": file_hash(project.path(row["path_t0"])),
            "source_sha256_t1": file_hash(project.path(row["path_t1"])),
        })
    project.write_rows(public_manifest_path(name), sorted(public.values(), key=lambda row: row["case_id"]), replace=True)
    if qc_rows:
        project.write_rows(qc_path, previous_qc + qc_rows, replace=True)
    return {"rendered_now": len(qc_rows), "public_cases": len(public), "layout_digest": layout, "variant": name}


def review_images(project, decisions_path, variant=None):
    name, _ = variant_settings(project, variant)
    rows = read_rows(project.path(public_manifest_path(name)))
    decisions = read_rows(decisions_path)
    by_id = {row["case_id"]: row for row in decisions}
    if len(by_id) != len(decisions) or not set(by_id).issubset({row["case_id"] for row in rows}):
        raise StopExperiment("Unknown or duplicate image review case.")
    for row in rows:
        decision = by_id.get(row["case_id"])
        if decision is None:
            continue
        if decision.get("layout_digest") != row["layout_digest"] or decision.get("render_variant") != name:
            raise StopExperiment("Review must identify the exact rendered variant and layout digest.")
        if not decision.get("reviewer"):
            raise StopExperiment("Image review requires a reviewer.")
        if decision.get("coverage") not in ("visible", "not_visible", "uncertain"):
            raise StopExperiment("Image review requires explicit lesion coverage status.")
        if decision.get("change_judgeable") not in ("change_judgeable", "not_judgeable", "uncertain"):
            raise StopExperiment("Image review requires explicit change-judgeable status.")
        for flag in ("time_order_correct", "sequence_correct", "orientation_correct"):
            if decision.get(flag) is not True:
                raise StopExperiment("Fix image/time/sequence QC before accepting the case: " + flag)
        row["qc_approved"] = True
        row["qc_review_digest"] = digest(decision)
    project.write_rows(public_manifest_path(name), rows, replace=True)
    path = f"data/private/image_reviews_{name}.jsonl"
    existing = read_rows(project.path(path)) if project.path(path).exists() else []
    project.write_rows(path, existing + decisions, replace=True)
    return {
        "qc_reviewed": len(decisions),
        "variant": name,
        "change_judgeable": sum(row.get("change_judgeable") == "change_judgeable" for row in decisions),
        "coverage_policy": "Keep not_visible/not_judgeable/uncertain; report limitations without answer-guided crops.",
    }


def build_review_gallery(project, variant=None):
    name, settings = variant_settings(project, variant)
    rows = read_rows(project.path(public_manifest_path(name)))
    labels = {row["case_id"]: row for row in read_rows(project.path("data/private/selected_cases.jsonl"))}
    sections, template = [], []
    for row in sorted(rows, key=lambda item: item["case_id"]):
        images = []
        for timepoint in ("t0", "t1"):
            images.extend(
                f'<figure><img loading="lazy" src="/{html.escape(path)}"><figcaption>{timepoint.upper()} {index + 1}</figcaption></figure>'
                for index, path in enumerate(row["images_" + timepoint])
            )
        label = labels[row["case_id"]]
        sections.append(
            f'<section><h2>{html.escape(row["case_id"])}</h2>'
            f'<p>Modality: {html.escape(row["modality"])}. Interval: {row["interval_days"]} days.</p>'
            f'<div class="images">{"".join(images)}</div>'
            '<details><summary>Report evidence: reveal after independently judging the images</summary>'
            f'<p><b>Report-supported reference:</b> {html.escape(label["change"])}; '
            f'{html.escape(label["finding"])}; {html.escape(label["location"])}</p>'
            f'<p><b>T0 report:</b> {html.escape(row["prior_report"])}</p></details></section>'
        )
        template.append({
            "case_id": row["case_id"],
            "render_variant": name,
            "layout_digest": row["layout_digest"],
            "reviewer": "",
            "coverage": "",
            "change_judgeable": "",
            "time_order_correct": None,
            "sequence_correct": None,
            "orientation_correct": None,
            "full_volume_judgeable": "uncertain",
            "registration_quality": "uncertain",
            "notes": "",
        })
    body = (
        "<!doctype html><meta charset='utf-8'><title>MRI input review</title>"
        "<style>body{font-family:system-ui;margin:24px;background:#111;color:#eee}"
        "section{border-top:1px solid #444;padding:18px 0}.images{display:flex;flex-wrap:wrap;gap:8px}"
        "figure{margin:0;background:#222;padding:6px}img{max-width:95vw;height:auto}"
        "figcaption{font-size:12px;color:#bbb}</style>"
        f"<h1>{html.escape(name)}</h1><p>Review without consulting model predictions. "
        "Record coverage, change judgeability, time order, sequence and orientation.</p>"
        + "".join(sections)
    )
    relative = f"data/review/{name}/index.html"
    target = project.path(relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = body.encode()
    project.guard(len(payload))
    if target.exists():
        if target.read_bytes() != payload:
            raise StopExperiment("Review gallery already exists with different content.")
    else:
        temporary = target.with_name(target.name + ".writing")
        with open(temporary, "xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    template_path = f"data/private/image_review_template_{name}.jsonl"
    if not project.path(template_path).exists():
        project.write_rows(template_path, template)
    return {"variant": name, "gallery": relative, "template": template_path, "cases": len(rows), "settings": settings}


def review_status(project, variant, cases):
    path = project.path(f"data/private/image_reviews_{safe_id(variant)}.jsonl")
    reviews = read_rows(path) if path.exists() else []
    latest = {row["case_id"]: row for row in reviews}
    matched = {}
    for case in cases:
        review = latest.get(case["case_id"])
        if review and review.get("layout_digest") == case["layout_digest"] and case.get("qc_review_digest") == digest(review):
            matched[case["case_id"]] = review
    return matched


def freeze_layout(project, reviewer, variant=None):
    from .inputs import protocol_digest
    name, _ = variant_settings(project, variant)
    cases = read_rows(project.path(public_manifest_path(name)))
    selected = read_rows(project.path("data/private/selected_cases.jsonl"))
    expected = {row["case_id"] for row in selected if row["partition"] == "development"}
    actual = {row["case_id"] for row in cases if row["partition"] == "development" and row["qc_approved"]}
    if not expected or expected != actual:
        raise StopExperiment("All selected development cases must be rendered and reviewed before protocol freeze.")
    reviewed = review_status(project, name, [row for row in cases if row["partition"] == "development"])
    gate = sum(row.get("change_judgeable") == "change_judgeable" for row in reviewed.values())
    if gate < int(project.config["render"]["review_change_judgeable_floor"]):
        raise StopExperiment("Change-judgeable coverage is below the frozen review floor.")
    receipt = {
        "variant": name,
        "layout_digest": render_variant_digest(project, name),
        "protocol_digest": protocol_digest(project, name),
        "development_case_ids": sorted(actual),
        "pilot_case_ids": sorted(row["case_id"] for row in selected if row["partition"] == "pilot"),
        "selected_digest": digest(selected),
        "reviewer": reviewer,
        "status": "frozen",
    }
    path = project.path(freeze_path(name))
    if path.exists() and read_json(path) != receipt:
        raise StopExperiment("Protocol already frozen; do not overwrite it after pilot evaluation.")
    project.write_json(freeze_path(name), receipt)
    return receipt
