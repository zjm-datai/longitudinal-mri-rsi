"""Safe task construction for a future longitudinal MRI RSI loop.

Only train cases are eligible. These functions do not invent clinical labels:
direction flips and status rewrites require already verified metadata.
"""
from __future__ import annotations

from collections import Counter
from math import isfinite

INVERSE = {'new':'resolved', 'resolved':'new', 'increased':'decreased',
           'decreased':'increased', 'stable':'stable'}


def training_index(cases):
    result = {}
    patients = set()
    ids = set()
    for row in cases:
        key, patient = row['case_id'], row['patient_uid']
        if not key or not patient or key in ids or patient in patients:
            raise ValueError('Expected one record per patient and case.')
        ids.add(key)
        patients.add(patient)
        if row['partition'] == 'train':
            if row['change'] not in INVERSE:
                raise ValueError('Unknown source label')
            result[key] = row
    return result


def donor(training, source):
    seq = source.get('modality')
    if seq not in ('FLAIR', 'T2w'):
        return None
    return min((key for key, other in training.items() if other['patient_uid'] != source['patient_uid']
                and other.get('modality') == seq and str(other.get('prior_report') or '').strip()), default=None)

TASK_TYPES = {
    "history_control",
    "direction_swap",
    "status_verified_rewrite",
    "stable_rehearsal",
}
ERROR_TYPES = {"history_harm", "direction_confusion", "status_text_conflict"}


def propose_tasks(cases, error_events, history_counts=None, *, max_tasks=32):
    history_counts = Counter(history_counts or {})
    cases = list(cases)
    training = training_index(cases)
    if not 0 <= max_tasks <= 128 or any(type(n) is not int or n < 0 for n in history_counts.values()):
        raise ValueError('Invalid task budget or history')
    priorities = []
    seen = set()
    for event in error_events:
        case_id = event.get("case_id")
        error_type = event.get("error_type")
        if case_id not in training or error_type not in ERROR_TYPES:
            continue
        row = training[case_id]
        kinds = []
        if error_type == "history_harm":
            kinds.append("history_control")
        elif error_type == "direction_confusion" and row.get("direction_swap_verified") is True:
            kinds.append("direction_swap")
        elif error_type == "status_text_conflict" and row.get("text_evidence_verified") is True:
            kinds.append("status_verified_rewrite")
        for kind in kinds:
            key = (kind, case_id)
            if key in seen:
                continue
            seen.add(key)
            severity = float(event.get("severity", 1.0))
            if not isfinite(severity) or severity <= 0:
                continue
            priority = severity / (1.0 + history_counts[key])
            priorities.append((priority, kind, case_id))
    # Rehearsal keeps easy stable examples in the stream, but has lower priority.
    for case_id, row in training.items():
        if row.get("change") == "stable":
            key = ("stable_rehearsal", case_id)
            if key not in seen:
                priorities.append((0.05 / (1.0 + history_counts[key]), key[0], case_id))
    # Deterministic descending priority, stable tie break by task type and case.
    priorities.sort(key=lambda value: (-value[0], value[1], value[2]))
    tasks = []
    for priority, kind, case_id in priorities[:max_tasks]:
        task = {
            "task_type": kind,
            "case_id": case_id,
            "partition": "train",
            "source_change": training[case_id].get("change"),
            "priority": priority,
        }
        if kind == "history_control":
            task["history_mask"] = "no_prior" if history_counts[(kind, case_id)] % 2 == 0 else "wrong_patient"
            if task['history_mask'] == 'wrong_patient':
                task['donor_case_id'] = donor(training, training[case_id])
                if task['donor_case_id'] is None:
                    continue
        elif kind == "direction_swap":
            task['expect_change'] = INVERSE[task['source_change']]
        elif kind == "status_verified_rewrite":
            task["constraint"] = "state_and_text_direction_must_agree_with_verified_evidence"
        tasks.append(task)
    validate_tasks(tasks, cases=cases)
    return tasks


def validate_tasks(tasks, *, cases):
    """Recheck proposals against the frozen cohort, not proposer-supplied flags."""
    training = training_index(cases)
    seen = set()
    if len(tasks) > 128:
        raise ValueError("Task batch exceeds the frozen preflight cap.")
    for task in tasks:
        case_id = task.get("case_id")
        if case_id not in training:
            raise ValueError("Only known training patients are allowed.")
        if task.get("partition") != "train":
            raise ValueError("Task partition must be train.")
        kind = task.get("task_type")
        if kind not in TASK_TYPES:
            raise ValueError("Unknown task type.")
        source = training[case_id]
        priority = task.get('priority')
        if ((case_id,kind) in seen or task.get('source_change') != source['change']
                or type(priority) not in (float,int) or not isfinite(priority) or priority <= 0):
            raise ValueError('Duplicate task, invalid priority or mismatched source')
        seen.add((case_id,kind))
        fields = {'task_type','case_id','source_change','partition','priority'}
        if kind == 'direction_swap':
            fields.add('expect_change')
            if (source.get('direction_swap_verified') is not True or
                    task.get('expect_change') != INVERSE[source['change']]):
                raise ValueError('Unverified or incorrect reversal')
        elif kind == 'status_verified_rewrite':
            fields.add('constraint')
            if source.get('text_evidence_verified') is not True:
                raise ValueError('Unverified text evidence')
        elif kind == 'stable_rehearsal' and source['change'] != 'stable':
            raise ValueError('Not a stable case')
        elif kind == 'history_control':
            fields.add('history_mask')
            if task.get('history_mask') == 'wrong_patient':
                fields.add('donor_case_id')
                expected = donor(training, source)
                if expected is None or task.get('donor_case_id') != expected:
                    raise ValueError('Wrong-patient history must come from a matched training donor')
        if set(task) != fields:
            raise ValueError('Unexpected or missing task fields')
        if kind == "history_control" and task.get("history_mask") not in {"no_prior", "wrong_patient"}:
            raise ValueError("Invalid history perturbation.")
        if kind == "status_verified_rewrite" and task.get("constraint") != "state_and_text_direction_must_agree_with_verified_evidence":
            raise ValueError("Status rewrite lacks the verification constraint.")
    return True
