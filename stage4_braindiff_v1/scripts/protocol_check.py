"""Read the frozen manifest only on the server. Emit aggregate development metrics."""
import json
import sys
from collections import Counter
from preflight import ROOT

sys.path.insert(0, str(ROOT / 'stage4_braindiff_v1'))
from braindiff_rsi.metrics import majority, score
from braindiff_rsi.train import manifest_digest, LABELS, class_weights


def check():
    plan = ROOT / 'data/training/atlas-plan.json'
    if manifest_digest(plan) != '1bbd7f801adaa5a64eef28260f0809c1237cde7e403b96e3be4a1c6f502e70e7':
        raise ValueError('Plan changed')
    cohort = json.loads(plan.read_text())['cases']
    if len(set(r['patient_uid'] for r in cohort)) != len(cohort):
        raise ValueError('Duplicate patient')
    train = [r for r in cohort if r['partition']=='train']
    val = [r for r in cohort if r['partition']=='validation']
    label = majority(train)
    stats = score(val, {r['case_id']:label for r in val})
    del stats['errors']
    return dict(train=Counter(r['change'] for r in train), labels=LABELS,
                weights=class_weights([r['change'] for r in train]).tolist(),
                validation_constant=label, validation_stats=stats,
                verified_nonstable_validation=sum(r.get('direction_swap_verified') is True
                    and r['change']!='stable' for r in val))


if __name__ == '__main__':
    print(json.dumps(check()))
