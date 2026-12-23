import re
from collections import Counter

from . import CHANGES
from .core import StopExperiment, digest, read_rows, safe_id
from .labels import COMPARISON, LESION, PATTERNS


REGIONS = (
    "frontal lobe", "parietal lobe", "temporal lobe", "occipital lobe",
    "frontal region", "parietal region", "temporal region", "occipital region",
    "frontoparietal", "frontotemporal", "cerebellar hemisphere", "cerebellum",
    "brainstem", "pons", "midbrain", "medulla", "thalamus", "basal ganglia",
    "corpus callosum", "periventricular", "subcortical", "juxtacortical",
    "deep white matter", "white matter", "gray matter", "centrum semiovale",
    "lateral ventricle", "third ventricle", "fourth ventricle", "sella",
    "pituitary", "pineal", "optic nerve",
    "frontal", "parietal", "temporal", "occipital",
)
FINDINGS = (
    (r"\bmeningioma\b", "meningioma"),
    (r"\bmetasta\w*|\bmets?\b", "metastatic lesion"),
    (r"\babscess\b", "abscess"),
    (r"\binfarct\w*|\binfarction\b", "infarct"),
    (r"\bhemorrhag\w*|\bhaemorrhag\w*|\bhematoma\b|\bhaematoma\b", "hemorrhage"),
    (r"\bcyst\w*", "cyst"),
    (r"\bplaque\b|\bdemyelinat\w*", "demyelinating lesion"),
    (r"\bwhite matter (lesion|hyperintens\w*)", "white matter lesion"),
    (r"\benhanc\w* lesion|\benhancing lesion", "enhancing lesion"),
    (r"\bedema\b|\boedema\b", "edema"),
    (r"\bmass\b|\btumou?r\b|\bglioma\b", "mass lesion"),
    (r"\blesion\b|\bfocus\b|\bfocal\b", "focal lesion"),
)
NEGATIONS = {
    "new": re.compile(r"\b(no|without|absence of|free of)\b[^.!?]{0,80}\b(new|newly|appeared)\b", re.I),
    "resolved": re.compile(r"\b(not|without)\s+(completely\s+)?resolved\b", re.I),
    "increased": re.compile(r"\b(no|without|not|absence of)\s+(significant\s+)?increas\w*", re.I),
    "decreased": re.compile(r"\b(no|without|not|absence of)\s+(significant\s+)?decreas\w*", re.I),
    "stable": re.compile(r"\b(not|no longer)\s+stable\b", re.I),
}
EXTRACRANIAL_TARGET = re.compile(
    r"\b(scalp|calvarial|skull|diploic|temporalis|temporal muscle|paranasal sinus|mastoid|orbit|orbital|"
    r"leptomeningeal|meningeal|dural|pituitary|sella|pineal)\b",
    re.I,
)
MULTIPLE_TARGETS = re.compile(
    r"\b(two|three|multiple|several|numerous|bilateral|multifocal)\b[^.!?]{0,60}\b(lesions|foci|metastases|plaques)\b|"
    r"\b\d+\b[^.!?]{0,40}\b(lesions|foci|metastases|plaques)\b",
    re.I,
)
NON_TARGET_PROCESS = re.compile(
    r"\b(postoperative|post-operative|resection cavity|surgical cavity|tumou?r bed|treatment response|"
    r"diffuse edema|vasogenic edema)\b",
    re.I,
)


def location(text):
    lower = text.lower()
    region = next((item for item in REGIONS if item in lower), None)
    if not region:
        return None
    side = "bilateral" if "bilateral" in lower else "left" if re.search(r"\bleft\b", lower) else "right" if re.search(r"\bright\b", lower) else None
    if not side:
        return None
    if region.endswith(" region"):
        region = region.removesuffix(" region") + " lobe"
    elif region in ("frontal", "parietal", "temporal", "occipital"):
        region += " lobe"
    return side + " " + region


def finding(text):
    lower = text.lower()
    return next((label for pattern, label in FINDINGS if re.search(pattern, lower, re.I)), None)


def evaluate_candidate(row):
    evidence = row.get("suggested_evidence") or []
    directions = {item.get("change") for item in evidence}
    whole_directions = {
        change for change, pattern in PATTERNS.items()
        if re.search(pattern, row["current_report"], re.I)
    }
    flags = []
    if len(directions) != 1 or len(whole_directions) != 1:
        flags.append("mixed_or_unclear_direction")
    if not COMPARISON.search(row["current_report"]):
        flags.append("comparison_cue_missing")
    if not LESION.search(row["prior_report"]):
        flags.append("prior_lesion_missing")
    change = next(iter(directions)) if len(directions) == 1 else None
    evidence_text = " ".join(item["text"] for item in evidence)
    if any(pattern.search(evidence_text) for pattern in NEGATIONS.values()):
        flags.append("negated_change_phrase")
    lesion_mentions = len(LESION.findall(evidence_text))
    if lesion_mentions != 1:
        flags.append("not_clearly_single_lesion")
    if MULTIPLE_TARGETS.search(evidence_text):
        flags.append("explicitly_multifocal")
    if EXTRACRANIAL_TARGET.search(evidence_text):
        flags.append("non_parenchymal_target")
    if NON_TARGET_PROCESS.search(evidence_text):
        flags.append("non_focal_or_postoperative_target")
    location_value = location(evidence_text)
    finding_value = finding(evidence_text)
    if not location_value:
        flags.append("location_missing_from_evidence")
    if not finding_value:
        flags.append("finding_class_unknown")
    preferred_interval = 90 <= row["interval_days"] <= 365
    score = (
        100 * (len(evidence) == 1)
        + 30 * (row["modality"] == "FLAIR")
        + 20 * bool(location_value)
        + 20 * bool(finding_value)
        + 15 * preferred_interval
        + 10 * (lesion_mentions == 1)
        - 50 * len(flags)
    )
    return {
        **row,
        "shortlist_change": change,
        "shortlist_location": location_value,
        "shortlist_finding": finding_value,
        "shortlist_evidence": [item["text"] for item in evidence],
        "shortlist_score": score,
        "shortlist_flags": flags,
    }


def build_shortlist(project, per_class=12, exact_two_studies=False, name="shortlist"):
    safe_id(name)
    candidates = [evaluate_candidate(row) for row in read_rows(project.path("data/private/candidates.jsonl"))]
    candidates = [
        row for row in candidates
        if row["shortlist_change"] in CHANGES
        and not set(row["shortlist_flags"]).intersection({
            "mixed_or_unclear_direction", "comparison_cue_missing", "prior_lesion_missing",
            "negated_change_phrase", "explicitly_multifocal", "not_clearly_single_lesion",
            "non_parenchymal_target", "non_focal_or_postoperative_target",
        })
        and (not exact_two_studies or len(set(row.get("other_study_dates", []))) == 2)
    ]
    candidates.sort(key=lambda row: (
        -row["shortlist_score"], row["modality"] != "FLAIR",
        abs(row["interval_days"] - 180), row["case_id"],
    ))
    selected, patients = [], set()
    for row in candidates:
        count = sum(item["shortlist_change"] == row["shortlist_change"] for item in selected)
        if row["patient_uid"] in patients or count >= per_class:
            continue
        selected.append(row)
        patients.add(row["patient_uid"])
    selected.sort(key=lambda row: (CHANGES.index(row["shortlist_change"]), -row["shortlist_score"], row["case_id"]))
    project.write_rows(f"data/private/{name}.jsonl", selected)
    summary = {
        "shortlisted": len(selected),
        "per_class_requested": per_class,
        "exactly_two_candidate_studies_per_patient": exact_two_studies,
        "counts": dict(Counter(row["shortlist_change"] for row in selected)),
        "modality": dict(Counter(row["modality"] for row in selected)),
        "all_five_classes": all(any(row["shortlist_change"] == change for row in selected) for change in CHANGES),
        "shortlist_digest": digest(selected),
        "policy": "Report-level shortlist only; image visibility and final eligibility still require review.",
    }
    project.write_json(f"data/private/{name}_summary.json", summary)
    return summary
