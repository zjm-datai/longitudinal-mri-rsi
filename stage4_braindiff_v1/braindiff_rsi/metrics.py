"""Score a complete reference cohort, never just the successful predictions."""
import json
from collections import Counter

from .train import LABELS

INVERSE = dict(zip(LABELS, ('resolved', 'new', 'decreased', 'increased', 'stable')))


def parse_response(raw):
    try:
        obj = json.loads(raw, object_pairs_hook=list)
        if not isinstance(raw, str) or not raw.lstrip().startswith('{') or len(obj) != 3:
            return None
        fields = dict(obj)
        if set(fields) != {'finding', 'location', 'change'} or not all(
                isinstance(v, str) and v.strip() for v in fields.values()):
            return None
        return fields['change'] if fields['change'] in LABELS else None
    except (TypeError, ValueError):
        return None


def majority(rows):
    if not rows or any(r['partition'] != 'train' or r['change'] not in LABELS for r in rows):
        raise ValueError('Expected train only')
    counts = Counter(r['change'] for r in rows)
    return max(LABELS, key=lambda c: counts[c])


def score(rows, predictions, swapped=None, *, json_mode=False):
    ids = {r['case_id'] for r in rows}
    if (not rows or len(ids) != len(rows) or len({r['patient_uid'] for r in rows}) != len(rows)
            or len({r['partition'] for r in rows}) != 1 or (set(predictions) | set(swapped or {})) - ids):
        raise ValueError('Invalid evaluation cohort or prediction IDs')
    parse = parse_response if json_mode else lambda x: x if x in LABELS else None
    matrix = [[0] * 6 for _ in LABELS]
    eligible = both = consistent = flips = missing = 0
    errors = []
    for row in rows:
        key, truth = row['case_id'], row['change']
        pred = parse(predictions.get(key))
        missing += key not in predictions
        matrix[LABELS.index(truth)][LABELS.index(pred) if pred else 5] += 1
        if pred != truth:
            errors.append({'case_id': key, 'expected': truth, 'actual': pred})
            flips += pred == INVERSE[truth]
        if swapped is not None and truth != 'stable' and row.get('direction_swap_verified') is True:
            eligible += 1
            rev = parse(swapped.get(key))
            both += pred == truth and rev == INVERSE[truth]
            consistent += pred is not None and rev == INVERSE[pred]
    support = [sum(r) for r in matrix]
    recall, f1 = {}, {}
    for i, name in enumerate(LABELS):
        count = support[i]
        recall[name] = matrix[i][i] / count if count else None
        f1[name] = 2 * matrix[i][i] / (count + sum(r[i] for r in matrix)) if count else 0.
    invalid = sum(r[-1] for r in matrix)
    return dict(labels=LABELS, columns=LABELS+('invalid',), confusion=matrix, support=support,
                recall=recall, f1=f1, macro_f1=sum(f1.values()) / 5,
                balanced_accuracy=sum(recall.values()) / 5 if all(support) else None,
                missing=missing, invalid_including_missing=invalid, inverse_errors=flips,
                json_valid_rate=1-invalid/len(rows) if json_mode else None,
                reversible_n=eligible, both_correct=both if eligible else None,
                inverse_consistency=consistent/eligible if eligible else None, errors=errors)
