"""Link frozen train/validation pairs back to the complete local study index.

Only aggregates leave the server. Neither a unique earlier study in MR-RATE
nor a matching anatomical phrase verifies a clinical comparison.
"""
import csv
import hashlib
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from scripts.audit_linkage import ROOT, PLAN, MULTI, NEGATED, location

SOURCE = ROOT / 'data/sources/MR-RATE'
FOCAL = re.compile(r'\b(?:lesion|mass|nodule|focus|tumou?r|metastasis|infarct|hemorrhage|hematoma|cyst|glioma|enhancement|hyperintensity)\b', re.I)


def records(path):
    if not path.is_relative_to(ROOT) or path.resolve(strict=True) != path:
        raise ValueError('Unexpected source path')
    with path.open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def study_date(raw):
    value = raw.strip().split('T')[0].split(' ')[0]
    for fmt in ('%Y-%m-%d', '%Y%m%d', '%Y/%m/%d'):
        try:
            return datetime.strptime(value, fmt).date().isoformat()
        except ValueError:
            pass
    return None


def index_studies(patients, splits, metadata):
    owner = {}
    by_patient = defaultdict(dict)
    for row in splits:
        patient, study = row['patient_uid'], row['study_uid']
        if patient not in patients:
            continue
        if row['split'].lower() != 'train' or study in owner:
            raise ValueError('Split or study identity conflict')
        owner[study] = patient
        by_patient[patient][study] = set()
    for row in metadata:
        patient, study = row['patient_uid'], row['study_uid']
        if patient not in patients and study not in owner:
            continue
        if owner.get(study) != patient:
            raise ValueError('Metadata disagrees with split')
        by_patient[patient][study].add(study_date(row['anon_study_date']))
    return by_patient


def sites(report):
    all_sites, focal = set(), set()
    for sentence in re.split(r'(?<=[.!?])\s+|\n+|;', report):
        site = location(sentence)
        if not site:
            continue
        all_sites.add(site)
        if FOCAL.search(sentence) and not MULTI.search(sentence) and not NEGATED.search(sentence):
            focal.add(site)
    return all_sites, focal


def assess(row, studies):
    t0, t1 = row['study_t0'], row['study_t1']
    d0, d1 = row['date_t0'], row['date_t1']
    if d0 >= d1 or studies.get(t0) != {d0} or studies.get(t1) != {d1}:
        raise ValueError('Selected dates could not be reproduced from metadata')
    complete = all(len(ds) == 1 and None not in ds for ds in studies.values())
    alternatives = [next(iter(ds)) for uid, ds in studies.items() if uid not in (t0, t1)] if complete else []
    intervening = any(d0 < d < d1 for d in alternatives)
    tied = any(d in (d0, d1) for d in alternatives)
    unique = complete and not any(d <= d1 for d in alternatives)
    old, old_focal = sites(row['prior_report'])
    new, new_focal = sites(row['current_report'])
    evidence_site = location(row['t1_evidence'])
    linked = bool(evidence_site and old_focal == new_focal == {evidence_site})
    return dict(exactly_two_indexed=len(studies) == 2, incomplete_timeline=not complete,
                sole_earlier_indexed=unique, additional_earlier=any(d < d1 for d in alternatives),
                intervening_study=intervening, same_date_ambiguity=tied,
                any_shared_site=bool(old & new), shared_focal_site=bool(old_focal & new_focal),
                single_focal_site_matches_quote=linked, sole_prior_and_matching_site=unique and linked)


def main():
    os.umask(0o077)
    plan = ROOT / 'data/training/atlas-plan.json'
    state = ROOT / 'state'
    if Path.cwd().resolve() != ROOT or plan.resolve() != plan or state.resolve() != state:
        raise ValueError('Unexpected project path')
    raw = plan.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PLAN:
        raise ValueError('Selection changed')
    rows = [r for r in json.loads(raw)['cases'] if r['partition'] in ('train', 'validation')]
    patients = {str(r['patient_uid']) for r in rows}
    if len(patients) != 85 or Counter(r['partition'] for r in rows) != {'train':70,'validation':15}:
        raise ValueError('Partition drift')
    shards = sorted((SOURCE/'metadata').glob('batch*_metadata.csv'))
    study_index = index_studies(patients, records(SOURCE/'splits.csv'),
                                (r for shard in shards for r in records(shard)))
    groups = defaultdict(list)
    for row in rows:
        result = assess(row, study_index[str(row['patient_uid'])])
        groups[row['partition']].append(result)
        if row['change'] != 'stable':
            groups[row['partition'] + '_changed'].append(result)
    report = {'plan': PLAN, 'script':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'metadata_shards':len(shards), 'indexed_studies':sum(map(len, study_index.values())),
              'groups': {key:dict(n=len(items), **{k: sum(r[k] for r in items) for k in items[0]})
                         for key,items in groups.items()}, 'direction_swap_authorized':False}
    dest = state / 'stage4_history_screen_v1.json'
    if dest.is_symlink() or (ROOT/'.project-lock').exists() or shutil.disk_usage(ROOT).free < 50_001_000_000:
        raise RuntimeError('Project busy or unsafe output')
    if dest.exists():
        if json.loads(dest.read_text()) != report:
            raise ValueError('Existing receipt differs')
    else:
        with dest.open('x') as f:
            json.dump(report, f, indent=2)
    print(json.dumps(report))


if __name__ == '__main__':
    main()
