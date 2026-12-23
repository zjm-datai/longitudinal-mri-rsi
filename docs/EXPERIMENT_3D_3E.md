# Experiments 3D and 3E: controlled report evidence tests

## Question

The earlier report-interface experiment let the model generate a baseline hint from the report. That did not answer the intended question: whether a carefully selected report description can help when the model sees the two MRI timepoints. Experiments 3D and 3E separate report selection from longitudinal reasoning.

## 3D: deterministic report sentence selection

For each T0 report, a fixed lexical rule selected up to two sentences that contained both a lesion term and a brain-location term. It removed technical-only sentences and sentences containing explicit negative language. The selected sentences were passed with the T0 and T1 mosaics to the frozen corrected QLoRA model. The model did not choose the text, and the change label was never included in the prompt.

Result:

| Input | Correct / 15 | Macro-F1 |
|---|---:|---:|
| Image only | 11 | 0.4580 |
| MRI pair + deterministic evidence sentences | 8 | 0.3200 |

The evidence input changed five cases relative to image-only: four image-only correct cases became wrong and one wrong case became correct. This particular lexical extraction rule therefore created a harmful anchor.

## 3E: oracle locator upper bound

To distinguish a bad extractor from useless locator information, 3E used the frozen report-supported `finding` and `location` fields directly. These fields were the strongest available lesion/location description in the data record. The prompt still excluded the `change` label, current report, and evidence sentence. This is an upper-bound diagnostic, not a deployable method, because the locator fields are not available at inference time without an extractor.

Result:

| Input | Correct / 15 | Macro-F1 |
|---|---:|---:|
| Image only | 11 | 0.4580 |
| MRI pair + oracle finding/location | 8 | 0.2603 |

The oracle locator changed five cases: three image-only correct cases became wrong, and no new correct case was created. Thus, on this 15-case validation set and the current axial8 representation, even an idealized lesion/location cue did not improve longitudinal change recognition.

## What this means

This result is stronger than the previous failure of the automatic sentence extractor. It suggests that the immediate problem is not only extracting text from the report. The model is being distracted by a lesion/location cue, or the cue does not consistently refer to the target lesion visible in the T0 mosaic. The current report-supported `finding/location` fields may also describe the report target rather than a lesion that is clearly visible in the fixed eight-slice input, so this is not evidence that reports are intrinsically useless.

The result does not justify training a report-fusion adapter yet. Training on these inputs could make the model rely more strongly on a misleading location anchor.

## Next experiment

Before fusion training, establish whether the target lesion is visible in the input representation. The next low-cost study should compare axial8, axial16, and triplane16 for the same 15 cases, using the locator only as an evaluation cue and recording whether adding it changes a previously correct image-only answer. If a richer representation makes the locator useful, use that representation for fusion. If it still hurts, proceed with image-only change training and treat report fusion as a later module.

## Safety and audit

- No new MRI or model download occurred.
- No parameters were updated.
- Only GPU 0 was used; peak observed device use was 6,276 MiB and peak temperature was 40°C for 3E.
- The failed first run (`qwen35_oracle_3e_v1`) was retained; the completed run is `qwen35_oracle_3e_v2`.
- The independent audit must verify 15 valid JSON outputs, image order, exclusion of the change label from the locator portion, protected artifact hashes, and GPU release.
