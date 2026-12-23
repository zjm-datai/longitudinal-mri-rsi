# Frozen pilot protocol

Current authorized run: at most 20 development pairs, with a cap of five per label;
20 GB project disk and 15 GB cumulative transfer. No independent pilot cohort
is authorized in this batch. Any currently idle eligible GPU may be selected
automatically after an idle-state recheck.

## Model and backend

The baseline uses the existing read-only `/data/models/Qwen3.5-4B` weights and
`/data/venvs/vllm` with pinned `torch 2.13.0`, `transformers 5.20.2`, and
`vllm 0.31.0`. The backend runs in BF16 with a local ephemeral server, one
sequence, at most two images, an 8192-token context, and a 28 GiB device-memory
cap. Qwen3.5 thinking mode is disabled. No package in the shared environment
is installed or changed.

## Label policy

- `new`: the current report explicitly describes a focal lesion as new.
- `resolved`: it explicitly states the corresponding lesion resolved or is no longer seen.
- `increased`: it explicitly states the corresponding focal lesion enlarged or progressed.
- `decreased`: it explicitly states the corresponding focal lesion reduced or regressed.
- `stable`: it explicitly states the corresponding focal lesion is stable or unchanged.
- Silence is never resolution or stability.
- Mixed-direction cases are excluded, not assigned to one class.

## Comparability

Both studies must be brain MRI, 30 to 730 days apart, on the same selected
modality. FLAIR is preferred over T2. T1 and contrast timing are not used in this
pilot; the reviewer must verify that the reported change is evaluable on the
selected FLAIR or T2 sequence.

The current report must contain evidence connecting its comparison to the
selected T0, not merely "the prior examination." The reviewer records that
comparison basis and verbatim evidence.

## Rendering

Atlas NIfTI files are canonicalized to RAS. An oblique or anatomically
implausible volume stops review. Slices use fixed physical positions supplied to
the model, but labels show display order rather than dataset tuple order. T1 is
resampled only if the reviewed atlas grids differ.

Four input representations are evaluated as separate protocols:

| Variant | Representation | Window |
|---|---|---|
| `axial8_mosaic` | Eight axial panels in one mosaic per timepoint | Per-timepoint percentile window, preserving the original baseline |
| `axial16_mosaic` | Sixteen axial panels in one dense mosaic per timepoint | Same per-timepoint rule |
| `triplane16_mosaic` | Eight axial, four coronal and four sagittal panels per timepoint | Same per-timepoint rule |
| `axial8_independent` | The original eight axial PNG tiles per timepoint | Same per-timepoint rule |

The display uses RAS neurological convention and labels anatomical orientation.
Independent images retain a T0/T1 text label; the model receives no lesion mask,
centroid, answer-guided crop, current report, label, or evidence sentence.

Reviewers record lesion coverage and change judgeability for every variant.
A development run requires at least 10 of 12 cases to be change-judgeable.
Reference-mask-guided slice selection is excluded from autonomous lesion discovery
evaluation. It could only be used in a separately declared localization-assisted
task. Identical atlas grids do not certify lesion visibility or local registration.

## Evaluation

Development and pilot results are reported separately. Pilot assessment
follows a protocol freeze over selected cases, prompts, renderer, inference,
and scorer. Missing outputs remain in each condition's denominator.

Macro-F1 is fixed over all five labels. Balanced accuracy averages only classes
present in a partition and is accompanied by class support. Finding and
location exact rates are not treated as clinical semantic correctness.

The wrong-patient probe measures prediction sensitivity without asserting that
a score drop is correct causal grounding. Time-swap uses inverse references:
`new <-> resolved`, `increased <-> decreased`, and `stable <-> stable`.
