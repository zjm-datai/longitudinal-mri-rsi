"""Fixed, train-only capacity diagnostic; no held-out performance estimates."""
import hashlib
from collections import Counter

from .spatial_pilot import evaluate
from .train import LABELS

INTERVAL = 10
MAX_EPOCHS = 300
MIN_EPOCHS = 60  # 180 optimizer steps, as in the original 70-patient pilot


def select(cases):
    if any(len({c[k] for c in cases}) != len(cases) for k in ('patient_uid','case_id')):
        raise ValueError('Patient or case overlap')
    pool = [c for c in cases if c['partition']=='train']
    if any(c['change'] not in LABELS for c in pool):
        raise ValueError('Unknown training label')
    def rank(row):
        return hashlib.sha256(('memorize10-v1:'+row['case_id']).encode()).hexdigest()
    selected = []
    for label in LABELS:
        choices = sorted((c for c in pool if c['change']==label),key=rank)
        if len(choices)<2:
            raise ValueError('Insufficient training examples')
        selected.extend(choices[:2])
    return [{k:c[k] for k in ('case_id','patient_uid','change','partition')} for c in sorted(selected,key=rank)]


def stable_fit(curve):
    return (len(curve)>=3 and curve[-1]['epoch']>=MIN_EPOCHS
            and all(row['correct']==10 for row in curve[-3:]))


def monitor(rows,cache,curve):
    if (Counter(r['change'] for r in rows) != {label:2 for label in LABELS}
            or any(r['partition']!='train' for r in rows)):
        raise ValueError('Expected exactly two training pairs per class')
    def record(epoch, steps, model):
        if epoch % INTERVAL:
            return False
        stats, detail = evaluate(model,rows,cache)
        probs = [detail[r['case_id']]['normal']['probs'][LABELS.index(r['change'])] for r in rows]
        curve.append(dict(epoch=epoch,steps=steps,correct=stats['correct'],
                          predicted=stats['predictions'],mean_target_probability=sum(probs)/len(probs)))
        return stable_fit(curve)
    return record
