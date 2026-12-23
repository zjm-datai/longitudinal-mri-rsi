"""Audit atlas volumes using the nibabel-only environment and build one cached pair."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import date
import shutil
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "stage4_braindiff_v1"))
from braindiff_rsi.data import TARGET_SHAPE, prepare_volume  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--case-id", default=None)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "cache/3d_braindiff_v1")
    args = parser.parse_args(argv)
    root = args.project_root.resolve(strict=True)
    if root != ROOT or root != Path('/data/workspace/zhujunmiao/longitudinal-mri-rsi'):
        raise ValueError('Wrong project root')
    os.umask(0o077)
    args.cache_dir = (
        args.cache_dir if args.cache_dir.is_absolute() else root / args.cache_dir
    ).resolve()
    for directory in (args.cache_dir, root/'state', root/'data/training'):
        if directory.resolve() != directory or not directory.is_relative_to(root):
            raise ValueError('Unsafe project directory')
    if shutil.disk_usage(root).free < 50_100_000_000 or (root/'.project-lock').exists():
        raise RuntimeError('Project busy or disk floor')
    manifest_path = args.manifest or root / "data/training/atlas-plan.json"
    plan = json.loads(manifest_path.read_text())
    entry_lookup = {}
    for entry in plan["entries"]:
        key = (entry["study_uid"], entry["series_id"])
        if key in entry_lookup:
            raise RuntimeError(f"Duplicate entry {key}")
        entry_lookup[key] = entry
    cases = plan["cases"]
    if {c["case_id"] for c in cases}.__len__() != len(cases):
        raise RuntimeError("Duplicate case ids in atlas plan.")

    selected_rows = [json.loads(line) for line in (root/'data/training/selected.jsonl').read_text().splitlines()]
    if len(cases) != 100 or len(entry_lookup) != 200 or len({c['patient_uid'] for c in cases}) != 100:
        raise ValueError('Cohort identity failure')
    if sorted(cases,key=lambda c:c['case_id']) != sorted(selected_rows,key=lambda c:c['case_id']):
        raise ValueError('Selection changed')
    if Counter(c['partition'] for c in cases) != {'train':70,'validation':15,'test':15}:
        raise ValueError('Partition drift')
    reconstructed = 0
    overlap = []
    flags = Counter()
    seen_study = Counter()
    series = Counter()
    shapes = Counter()
    orientations = Counter()
    zooms = Counter()
    missing = []
    hash_mismatch = []
    for i,case in enumerate(cases):
        gap = (date.fromisoformat(case['date_t1'])-date.fromisoformat(case['date_t0'])).days
        if gap != case['interval_days'] or not 30 <= gap <= 730:
            raise ValueError('Date mismatch')
        if case['series_t0'] != case['series_t1'] or case['series_t0'] != {'FLAIR':'flair-raw-axi','T2w':'t2w-raw-axi'}[case['modality']]:
            raise ValueError('Sequence mismatch')
        if case['change'] not in ('new','resolved','increased','decreased','stable'):
            raise ValueError('Invalid label')
        flags['unverified_link'] += int('unverified' in case['comparison_basis'].lower())
        flags['missing_description'] += int(not all(case.get(k) for k in ('finding','location','prior_report','current_report')))
        evidence = case.get('t1_evidence')
        flags['unmatched_comparison_quote'] += int(not isinstance(evidence,str) or not evidence.strip() or evidence.strip() not in case['current_report'])
        masks = []
        for timepoint in ("t0", "t1"):
            key = (case[f"study_{timepoint}"], case[f"series_{timepoint}"])
            entry = entry_lookup.get(key)
            if entry is None:
                missing.append({"case_id": case["case_id"], "timepoint": timepoint, "reason": "no_entry"})
                continue
            path = root / entry["local_image"]
            if not path.is_file():
                missing.append({"case_id": case["case_id"], "timepoint": timepoint, "reason": "missing_file"})
                continue
            receipt_path = Path(str(path)+'.receipt.json')
            if path.resolve() != path or not path.is_relative_to(root/'data/training/images/atlas') or receipt_path.is_symlink():
                raise ValueError('Unexpected source path')
            receipt = json.loads(receipt_path.read_text())
            reconstructed += int(bool(receipt.get('receipt_reconstructed_from_verified_plan')))
            actual_hash = sha256_file(path)
            if (actual_hash != receipt['sha256'] or receipt['source_zip_sha256'] != entry['sha256']
                    or receipt['member'] != entry['member'] or receipt['revision'] != entry['revision']
                    or receipt['size'] != path.stat().st_size):
                hash_mismatch.append({"case_id": case["case_id"], "timepoint": timepoint})
            image = nib.load(str(path))
            if not np.isfinite(image.affine).all() or not np.allclose(image.header.get_zooms(),1,atol=1e-5):
                raise ValueError('Voxel size or affine failure')
            if timepoint == 't0':
                affine = image.affine.copy()
            elif not np.allclose(affine,image.affine,atol=1e-4,rtol=0):
                raise ValueError('Pair affine mismatch')
            volume = image.get_fdata(dtype=np.float32)
            tokens, valid = prepare_volume(volume,nib.aff2axcodes(image.affine))
            if not valid.any() or not np.isfinite(tokens).all():
                raise ValueError('Empty or nonfinite image')
            masks.append(valid)
            del volume,tokens
            shapes[str(image.shape)] += 1
            orientations[str(nib.aff2axcodes(image.affine))] += 1
            zooms[str(tuple(round(float(v), 2) for v in image.header.get_zooms()))] += 1
            seen_study[case[f"study_{timepoint}"]] += 1
            series[case[f"series_{timepoint}"]] += 1
        if len(masks)==2:
            overlap.append(float((masks[0]&masks[1]).sum()/(masks[0]|masks[1]).sum()))
        if (i+1)%10==0:
            print('audited',i+1,'checksum failures',len(hash_mismatch),flush=True)
    if missing or hash_mismatch:
        raise RuntimeError(f"Data audit failed: {len(missing)} missing, {len(hash_mismatch)} hash mismatches.")
    if len(seen_study) != 200 or any(value != 1 for value in seen_study.values()):
        raise RuntimeError("Every source study must be used exactly once.")
    if set(shapes) != {str(TARGET_SHAPE)} or set(orientations) != {"('R', 'A', 'S')"}:
        raise RuntimeError(f"Unexpected source geometry: {shapes}, {orientations}")
    if set(zooms) != {"(1.0, 1.0, 1.0)"}:
        raise RuntimeError(f"Unexpected voxel spacing: {zooms}")
    audit = {
        "case_count": len(cases),
        "volume_count": sum(seen_study.values()),
        "unique_source_studies": len(seen_study),
        "source_shape": str(TARGET_SHAPE),
        "source_orientation": "RAS",
        "source_voxel_mm": "1.0 x 1.0 x 1.0",
        "series_counts": dict(series),
        "partitions": dict(Counter(c["partition"] for c in cases)),
        "hash_mismatches": 0,
        "missing_files": 0,
        "manifest_sha256": sha256_file(manifest_path),
        'reconstructed_receipts': reconstructed,
        'foreground_token_iou_min_median': [min(overlap),float(np.median(overlap))],
        'local_registration_and_lesion_visibility': 'unverified',
        'label_flags': dict(flags),
        'change_counts': dict(Counter(c['change'] for c in cases)),
    }
    (root / "state").mkdir(exist_ok=True)
    out = root / 'state' / ('stage4_audit_'+audit['manifest_sha256'][:12]+'.json')
    if out.is_symlink() or (out.exists() and json.loads(out.read_text()) != audit):
        raise RuntimeError('Conflicting audit')
    if not out.exists():
        with out.open('x') as stream:
            json.dump(audit,stream,indent=2)
    print(json.dumps(audit, indent=2))
    if args.audit_only:
        return
    selected = [c for c in cases if args.case_id is None or c["case_id"] == args.case_id]
    if args.case_id is not None and not selected:
        raise RuntimeError("Requested case not found.")
    # The CLI intentionally builds at most one requested pair; the default full
    # path is audit-only unless explicit cache-building is added after encoder smoke.
    if args.case_id is None:
        raise RuntimeError("Use --audit-only or specify --case-id for a bounded pair build.")
    case = selected[0]
    if case['partition']!='train' or not case['case_id'].isalnum():
        raise ValueError('Use train only')
    records = []
    arrays = []
    for timepoint in ("t0", "t1"):
        key = (case[f"study_{timepoint}"], case[f"series_{timepoint}"])
        entry = entry_lookup[key]
        path = root / entry["local_image"]
        image = nib.load(str(path))
        volume = image.get_fdata(dtype=np.float32)
        tokens, valid = prepare_volume(volume, nib.aff2axcodes(image.affine))
        arrays.append(tokens)
        records.append({
            "timepoint": timepoint,
            "source": entry["local_image"],
            "source_sha256": sha256_file(path),
            "nifti_shape": list(image.shape),
            "affine": image.affine.tolist(),
            "valid_tokens": int(valid.sum()),
        })
        if timepoint == "t0":
            valid0 = valid
        else:
            valid1 = valid
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    target = args.cache_dir / f"{case['case_id']}.npz"
    temporary = target.with_suffix(".tmp.npz")
    if any(f.exists() or f.is_symlink() for f in (temporary,target,target.with_suffix('.json'))):
        raise RuntimeError('Refusing overwrite')
    np.savez_compressed(
        temporary,
        tokens=np.stack(arrays, axis=0).astype(np.float16),
        valid=np.stack((valid0, valid1), axis=0),
    )
    os.replace(temporary, target)
    metadata = {
        "case_id": case["case_id"],
        "patient_uid": case["patient_uid"],
        "partition": case["partition"],
        "modality": case["modality"],
        "source_order": ["T0", "T1"],
        "token_shape": list(arrays[0].shape),
        "valid_tokens": [int(valid0.sum()), int(valid1.sum())],
        "common_valid_tokens": int((valid0 & valid1).sum()),
        "target": str(target.relative_to(root)),
        "records": records,
    }
    (args.cache_dir / f"{case['case_id']}.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps({k: metadata[k] for k in ("case_id", "token_shape", "valid_tokens", "common_valid_tokens", "target")}, indent=2))


if __name__ == "__main__":
    main()
