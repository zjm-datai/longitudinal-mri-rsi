# Experiment 3C: strict text gate plus T0 visual-anchor gate

## Goal

Experiment 3B showed that prompt wording alone did not prevent report context from degrading an image-only longitudinal MRI judgement. Experiment 3C tested a simple gating prototype on the same 15 validation patients:

1. A base-model, text-only extractor had to find one explicit focal T0 lesion, one location, and a verbatim report quote.
2. Deterministic rules had to confirm that the quote existed and contained no change language.
3. A base-model visual verifier saw only the T0 mosaic and that evidence card and had to return `supported`, `not_supported`, or `uncertain`.
4. Only a `supported` card could reach the frozen corrected LoRA for the final T0-to-T1 comparison. Any refusal, uncertainty, or invalid output fell back to the frozen image-only answer.

The experiment did not update parameters, download data, or use the test partition. The result is a feasibility diagnostic on an already inspected 15-patient validation cohort, not a new held-out evaluation.

## Safeguards and controls

- Only GPU 0 was used, with the project's isolated environment; no shared package or service was changed.
- The text extractor and visual gate used base weights with the LoRA adapter disabled.
- The final solver used the frozen corrected `qwen35_qlora_3a_v2` adapter.
- The negative control replaced the target patient's T0 report card with a card from another validation patient.
- The no-image control supplied a true card but no image; it tests whether the visual gate abstains without visual evidence.
- All gate decisions were audit logged, and the independent validator reconstructed the pass/reject policy and metrics.

## Results

### Gate behaviour

| Stage | Count | Outcome |
|---|---:|---|
| Reports sent to text extraction | 15 | All returned structurally valid JSON cards |
| Extractor status | 15 | 6 `eligible`, 9 `ineligible` |
| Deterministic text gate | 15 | 5 allowed, 9 extractor-ineligible, 1 rejected for change language |
| True cards sent to T0 visual gate | 5 | **0 supported**, 3 valid `not_supported`, 2 `not_supported` rejected only because the explanation exceeded the length limit |
| True cards with no image | 5 | 5 `uncertain` |
| Wrong-patient cards sent to T0 visual gate | 15 | 0 supported, all 15 `not_supported` |
| Cards admitted by the full gate | 15 cases | **0** |

The gate was conservative: it produced no false admissions on the controls, but also no true admissions. Five cards reached the final card-based solver because their text gate passed; the visual gate rejected every one, so none changed the final answer.

### Downstream performance

| Policy | Correct / 15 | Macro-F1 |
|---|---:|---:|
| Frozen image only | 11 | 0.4580 |
| 3B structured hint for all cases | 8 | 0.2933 |
| Text gate only, no visual gate | 10 | 0.4000 |
| Full text + visual gate | **11** | **0.4580** |

The full gate exactly reproduced the image-only outputs in all 15 cases because no report was admitted. Text-gate-only changed three predictions among the five cards it sent to the solver: one previously correct image-only answer became wrong, two wrong answers changed to other wrong answers, and no image-only error was corrected.

## Interpretation

The gate currently reduces to "never use the report." That is safe with respect to the negative controls but has no utility: it cannot improve the 11/15 image-only result. The experiment therefore does not show that evidence-constrained fusion works; it identifies the bottleneck as the visual-anchor verifier and its evidence standard.

The zero admissions must not be interpreted as proof that all five reports were wrong. A report-derived lesion may be absent from the fixed axial T0 mosaic, the base extractor may have selected an ambiguous finding, or the base visual verifier may be unable to confirm the described lesion and location. Without lesion masks or independent visibility adjudication, "supported" and "not_supported" do not provide a clinical gold standard. The conservative fallback is correct for safety, but a useful gate must eventually accept some trustworthy evidence while remaining sensitive to wrong-patient and wrong-location controls.

The text-gate-only result also argues against simply rewriting or shortening reports: even cards that passed quote verification and contained no change term did not produce a single new correct longitudinal judgement on these cases.

## Next decision

Do not train a fusion adapter or start RSI from this prototype. The next experiment should target the gate itself: establish an independent, lesion-level visual anchor (for example, lesion masks or a validated visual-grounding source), measure whether the report-described lesion is actually covered and visible at T0, and only then learn or tune a report-to-image fusion module. A gate that accepts zero true reports cannot support a useful fusion experiment.

## Artifacts

- `results/qwen35_gate_3c_v1/run.json`: execution record and resource observations
- `results/qwen35_gate_3c_v1/stages.jsonl`: per-stage raw outputs and gate decisions (server-local; contains report-derived text)
- `results/qwen35_gate_3c_v1/metrics.json`: aggregate metrics and gate counts
- `results/qwen35_gate_3c_v1/verification.json`: independent audit receipt
- `stage3c_v1/mri_exp/experiment_3c.py`: runnable experiment
- `stage3c_v1/scripts/validate_3c.py`: independent verifier
