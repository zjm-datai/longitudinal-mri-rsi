# Experiment 3A: multimodal training parity and validation controls

## Scope and isolation

- Goal: verify whether the earlier QLoRA training path matched inference and whether
  retraining with the complete multimodal position input changed validation behavior.
- The previously inspected test partition remains diagnostic only. This experiment
  trains on the same 70-patient training partition and evaluates the 15 validation
  patients, with the same six conditions and a patient-disjoint split.
- The frozen test artifacts and original adapter were not modified. A corrected
  training/evaluation copy was staged under `stage3a_v2/`; the server root code and
  original artifacts remain unchanged.
- GPU 0 only, one process at a time; no MRI or model downloads were performed.

## Parity result

The processor emitted `image_grid_thw` and `mm_token_type_ids`. The old training
call omitted both, leaving the language model without the expected 3-D M-RoPE
position input. The corrected path uses precomputed visual features plus both
processor outputs.

On one validation sample, with the same weights:

| State | Path comparison | Hidden max abs diff | Target logit max abs diff |
|---|---|---:|---:|
| zero-init reference | old training vs standard inference | 23.1594 | 1.7580 |
| zero-init reference | corrected training vs standard inference | 0.0000 | 0.0000 |
| loaded old adapter | old training vs standard inference | 25.2219 | 1.2150 |
| loaded old adapter | corrected training vs standard inference | 0.0000 | 0.0000 |

The corrected path produced identical 3-D position IDs, hidden states, target
logits, and teacher-forced top-1 tokens to standard inference on this sample.
The old path omitted position IDs (1-D fallback); its teacher-forced top-1
agreement was still 1.0 on this particular example, so the defect is a real
representation mismatch but cannot alone explain all downstream differences.

## Training

- 4-bit NF4 Qwen3.5-4B, language-side LoRA rank 16/alpha 32.
- Same 75 optimizer steps, 5 epochs, class-balanced epoch order and seed as the
  earlier pilot; `steps.jsonl` confirms the case order is identical.
- 63 unique training cases were sampled across the balanced epoch schedule.
- Peak allocated GPU memory: 7.174 GiB. Minimum device free memory: 37,177 MiB.
  Maximum temperature: 53 C. Optimization steps summed to 615.35 s (model load
  and validation intervals are additional).
- Corrected adapter: `checkpoints/qwen35_qlora_3a_v2/adapter`,
  84,978,598 bytes and 256 tensors; tensor values verified after reload.

## Validation results

Validation support: stable 8, decreased 3, increased 2, new 1, resolved 1;
7 FLAIR and 8 T2w studies. All 270 outputs (3 arms x 15 cases x 6 conditions)
were valid JSON. This is an exploratory small-sample validation set, not an
independent final test set.

| Condition | Base correct / Macro-F1 | Old LoRA correct / Macro-F1 | Corrected LoRA correct / Macro-F1 |
|---|---:|---:|---:|
| Complete | 5 / 0.2467 | 7 / 0.3333 | 6 / 0.3031 |
| Latest-only | 6 / 0.2133 | 7 / 0.3897 | 8 / 0.4095 |
| No-image | 5 / 0.2333 | 4 / 0.1067 | 8 / 0.1600 |
| Wrong-patient | 3 / 0.1238 | 2 / 0.1244 | 4 / 0.2091 |
| Image-only | 4 / 0.2000 | 8 / 0.3443 | 11 / 0.4580 |
| Time-swap | 7 / 0.2876 | 7 / 0.2044 | 9 / 0.2807 |

Paired changes relative to Base:

- Corrected complete: +1 correct, Macro-F1 +0.0564; patient-bootstrap 95%
  interval [-0.1710, 0.2533].
- Corrected image-only: +7 correct, Macro-F1 +0.2580; bootstrap 95%
  interval [0.0303, 0.4625].
- Corrected minus old complete: -1 correct, Macro-F1 -0.0303; bootstrap 95%
  interval [-0.1987, 0.1214].
- Corrected minus old image-only: +3 correct, Macro-F1 +0.1137; bootstrap 95%
  interval [-0.1226, 0.2890].

These intervals are descriptive and use only 15 patients with sparse rare classes.

Behavioral observations:

- No-image corrected rows predict stable for 12/15 and get all 8 stable cases;
  Macro-F1 is only 0.1600. High no-image accuracy therefore reflects the class
  prior, not change recognition.
- Complete input is below latest-only and image-only for the corrected adapter;
  adding the prior report may introduce conflicting or shortcut signals.
- Time-reversal inverse consistency is 0.8000 for corrected versus 0.5333 old
  and 0.2000 Base, but both-direction correctness is only 0.6000 overall and
  2/7 on non-stable cases (old 1/7, Base 0/7). Stable predictions account for
  part of the consistency improvement.
- Among corrected cases newly correct on complete relative to Base (3 gained,
  2 lost), 2/3 also remain correct without images, so report-related evidence
  still explains a substantial part of the gain.

## Interpretation and next gate

The position-input defect is confirmed and fixed in the staged copy. Retraining
materially improves image-only performance and reduces some wrong-patient
sensitivity, but does not improve complete-input performance over the old adapter.
The evidence supports continuing with a visually grounded, evidence-aware
training study, not yet an RSI method comparison or a clinical/generalization
claim. A new untouched test partition is needed before the paper-level comparison.

## Artifacts

- `results/qwen35_parity_3a_v2/parity.json`
- `results/qwen35_qlora_3a_v2/run.json`, `steps.jsonl`, `epochs.jsonl`
- `results/qwen35_validation_3a_v2/predictions.jsonl`, `metrics.json`,
  `run.json`, `verification.json`
- `stage3a_v2/` corrected staged source, tests and validator copy
- `checkpoints/qwen35_qlora_3a_v2/adapter`
- Historical failed launch: `results/qwen35_qlora_3a_v1/` (before optimizer step)

Safety/verification: GPU 0 returned to 45,454 MiB free; original other-GPU
processes remained; project lock and temporary token file absent; 85 tests passed
in the staged code tree. Evaluation took 986.3 s, peak PyTorch allocation
5.444 GiB, maximum observed device memory 6,678 MiB, maximum temperature 46 C.
