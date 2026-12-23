"""Frozen training and evaluation policies for the class-collapse study."""
import random
from collections import Counter

from .metrics import score
from .train import LABELS


def balanced_epochs(rows, seed):
    if (len(rows)%len(LABELS) or {r['change'] for r in rows}!=set(LABELS)
            or any(r['partition']!='train' for r in rows)
            or len({r['patient_uid'] for r in rows})!=len(rows)):
        raise ValueError('Expected disjoint training cohort with all classes')
    rng = random.Random(seed)
    pools = {k:[r for r in rows if r['change']==k] for k in LABELS}
    # Rotate through each class before repeating a patient. Randomize a fresh
    # cycle without selecting the same patient twice before exhausting the rest.
    remaining = {k:[] for k in LABELS}
    while True:
        order = []
        for label in LABELS:
            for _ in range(len(rows)//len(LABELS)):
                if not remaining[label]:
                    remaining[label] = pools[label].copy()
                    rng.shuffle(remaining[label])
                order.append(remaining[label].pop())
        rng.shuffle(order)
        yield order


def prior_adjust(rows, detail, training_counts, policy):
    # Diagnostic only. Effective class mass = expected draws * original weight.
    # Uniform target prior, no fitted threshold or validation-dependent tuning.
    power = {'natural':.5, 'balanced':-.5, 'balanced_ce':0.}[policy]
    mass = [training_counts[k]**power for k in LABELS]
    out = {}
    for key, probes in detail.items():
        p = probes['normal']['probs']
        out[key] = LABELS[max(range(5),key=lambda j:p[j]/mass[j])]
    result = score(rows,out)
    result.pop('errors')
    result['correct'] = sum(out[r['case_id']]==r['change'] for r in rows)
    result['predictions'] = dict(Counter(out.values()))
    return result
