"""Offline, aggregate-only check of the evidence behind directional tasks.

Flags describe literal text matches, not lesion identity or expert review.
No input to a model is built here. Never modify the frozen reference rows.
"""
import hashlib
import json
import os
import re
import shutil
from collections import Counter
from datetime import date, datetime
from pathlib import Path

ROOT = Path('/data/workspace/zhujunmiao/longitudinal-mri-rsi')
PLAN = '1bbd7f801adaa5a64eef28260f0809c1237cde7e403b96e3be4a1c6f502e70e7'
DATE = re.compile(r'\b(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{4}|[a-z]{3,9}\s+\d{1,2},?\s+\d{4}|\d{1,2}\s+[a-z]{3,9}\s+\d{4})\b', re.I)
COMPARE = re.compile(r'\b(?:comparisons?|compared (?:to|with)|relative to|since|prior (?:exam|study|mri)|previous (?:exam|study|mri))\b', re.I)
DAYS = re.compile(r'\b(\d{1,4})[ -]days?\s+(?:earlier|ago|prior|before)\b', re.I)
SIDE = re.compile(r'\b(left|right|bilateral)\b', re.I)
REGION = re.compile(r'\b(frontal|temporal|parietal|occipital|thalam\w*|pons|pontine|cerebell\w*|insula\w*|basal ganglia|corpus callosum|midbrain|hippocamp\w*)\b', re.I)
MULTI = re.compile(r'\b(?:multiple|bilateral|several|numerous|multifocal|lesions|masses|foci|metastases|nodules)\b', re.I)
MEASURE = re.compile(r'\b\d+(?:\.\d+)?\s*(?:cm|mm)\b', re.I)
NEGATED = re.compile(r'\b(?:no|without|not|negative for|absence of)\b', re.I)


def dates(text):
    result = set()
    for item in DATE.findall(text):
        value = item.replace(',', '').replace('.', '/').replace('-', '/')
        for fmt in ('%Y/%m/%d', '%m/%d/%Y', '%d/%m/%Y', '%B %d %Y', '%b %d %Y', '%d %b %Y', '%d %B %Y'):
            try:
                result.add(datetime.strptime(value, fmt).date())
            except ValueError:
                continue
    return result


def location(text):
    side, region = set(SIDE.findall(text.lower())), set(REGION.findall(text.lower()))
    if len(side) == len(region) == 1 and 'bilateral' not in side:
        return next(iter(side)), next(iter(region))
    return None


def flags(row):
    old, new = row['t0_evidence'], row['t1_evidence']
    if not old or not new or old not in row['prior_report'] or new not in row['current_report']:
        raise ValueError('Evidence differs from frozen report')
    gap = (date.fromisoformat(row['date_t1']) - date.fromisoformat(row['date_t0'])).days
    if gap != row['interval_days'] or not 30 <= gap <= 730:
        raise ValueError('Invalid interval')
    clauses = re.split(r'(?<=[.!?])\s+|\n+', row['current_report'])
    comparison = ' '.join(c for c in clauses if COMPARE.search(c))
    candidate_dates = dates(comparison)
    candidate_days = set(map(int, DAYS.findall(comparison)))
    matches_date = candidate_dates == {date.fromisoformat(row['date_t0'])}
    matches_days = candidate_days == {gap}
    match = (matches_date or matches_days) and (not candidate_dates or matches_date) and (not candidate_days or matches_days)
    loc0, loc1 = location(old), location(new)
    matching_site = bool(loc1 and loc0 == loc1)
    multi = bool(MULTI.search(old + ' ' + new))
    negative = bool(NEGATED.search(old + ' ' + new))
    measurements = bool(MEASURE.search(old) and MEASURE.search(new))
    # This is a triage queue only. New/resolved require explicit absence evidence;
    # sentence overlap is not a substitute for that evidence.
    return dict(comparison_clause=bool(comparison), comparison_date_found=bool(candidate_dates),
                comparison_day_gap_found=bool(candidate_days), comparison_date_match=matches_date,
                comparison_day_gap_match=matches_days, unambiguous_time_hint=match,
                current_lateral_site=bool(loc1), shared_lateral_site=matching_site,
                paired_unit_measurements=measurements, plural_or_multifocal_cue=multi,
                negation_cue=negative, size_review_candidate=bool(match and matching_site and measurements
                    and not multi and not negative and row['change'] in ('increased', 'decreased')))


def summarize(rows):
    summary = {}
    for part in ('train', 'validation'):
        selected = [r for r in rows if r['partition'] == part]
        for subset in ('all', 'changed'):
            group = [r for r in selected if subset == 'all' or r['change'] != 'stable']
            checks = [flags(r) for r in group]
            summary[f'{part}_{subset}'] = {'n': len(group), **{
                k: sum(record[k] for record in checks) for k in checks[0]}}
    return summary


def main():
    os.umask(0o077)
    source = ROOT / 'data/training/atlas-plan.json'
    state = ROOT / 'state'
    if Path.cwd().resolve() != ROOT or source.resolve() != source or state.resolve() != state:
        raise ValueError('Unsafe project paths')
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PLAN:
        raise ValueError('Plan drift')
    rows = json.loads(raw)['cases']
    if len({r['patient_uid'] for r in rows}) != 100 or Counter(r['partition'] for r in rows) != {'train':70,'validation':15,'test':15}:
        raise ValueError('Cohort drift')
    report = dict(plan=PLAN, script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  aggregates=summarize(rows), authorization_for_direction_swap=False)
    dest = state / 'stage4_linkage_screen_v1.json'
    if dest.is_symlink() or (ROOT/'.project-lock').exists() or shutil.disk_usage(ROOT).free < 50_001_000_000:
        raise RuntimeError('Unsafe output or project busy')
    if dest.exists():
        if json.loads(dest.read_text()) != report:
            raise RuntimeError('Existing report differs')
    else:
        with dest.open('x') as out:
            json.dump(report, out, indent=2)
    print(json.dumps(report))


if __name__ == '__main__':
    main()
