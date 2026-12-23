# Experiment 3F: MRI representation comparison

This was a 12-case development-only diagnostic. It used the same frozen corrected QLoRA adapter and the same oracle `finding + location` locator, while changing the displayed MRI representation. Each representation had a pure-image condition and an image-plus-locator condition. The 12 cases are not the 15-patient validation partition, so this result is not a generalization estimate.

| Representation | Pure image | Image + locator |
|---|---:|---:|
| Axial 8 mosaic | 4/12, Macro-F1 0.1455 | 4/12, Macro-F1 0.1923 |
| Axial 16 mosaic | 5/12, Macro-F1 0.2333 | 5/12, Macro-F1 0.2662 |
| Triplane 16 mosaic | 5/12, Macro-F1 0.2333 | 5/12, Macro-F1 0.2333 |

The locator did not increase the number of correct cases in any representation. It changed class-level scores slightly, but no representation showed a clear accuracy gain from adding the report-derived locator.

The 12-case result is consistent with the 15-case validation result in the important direction: adding a lesion/location cue has not yet produced extra correct longitudinal judgements. The axial16 result has a small descriptive Macro-F1 difference, but its correct count is unchanged and the cohort is too small for an inferential claim.

## Decision

Do not train a report-fusion adapter yet. The current evidence says that the report locator is not providing reliable additional information to this model and representation. Continue with image-only training and evaluation as the main path, while preserving report fusion as a later experiment that requires a better lesion-visible representation and independent grounding evidence.

No MRI or model data were downloaded. The 72 inferences ran only on GPU 0; observed device use peaked at 7,298 MiB and temperature at 46 C. The independent audit confirmed 72 valid prediction records, protected artifacts unchanged, and GPU 0 released.
