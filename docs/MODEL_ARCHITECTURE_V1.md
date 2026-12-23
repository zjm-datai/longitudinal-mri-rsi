# Longitudinal MRI report generation architecture v1

> Historical proposal, superseded by [V2 design and source audit](MODEL_ARCHITECTURE_V2.md). Use V2 for implementation and citations. In particular, the 3C gate was identical to image-only by rejecting all reports, the 3E/3F locator came from target records, and independently compressed token slots do not guarantee spatial correspondence. Bibliographic entries below are preserved for provenance only.

## 1. Design decision

The current Qwen3.5-4B plus LoRA setup is a baseline solver, not a longitudinal MRI architecture. It places two MRI mosaics and a report in one prompt but has no explicit time correspondence, difference representation, or report reliability mechanism. The 3A–3F studies show why this matters on the current 15-case validation set:

- image-only: 11/15;
- full prior report: 6/15;
- structured or oracle lesion/location cues: 8/15;
- prompt guards and a hard gate did not recover the image-only result;
- on a separate 12-case development cohort, axial16 and triplane16 did not gain correct cases from adding a locator.

The next model should preserve an image-only path and add report information through a separate, image-conditioned fusion branch. The report must not be allowed to override the temporal visual representation by simple concatenation.

## 2. Evidence from related work

The following ideas are directly relevant and will be adapted at a smaller scale.

| Paper | Useful architectural idea | How it maps to our model |
|---|---|---|
| [HC-LLM, AAAI 2025](https://ojs.aaai.org/index.php/AAAI/article/download/32596/34751) | Shared and time-specific image/text encoders; intra-modal similarity, multimodal contrastive and structural constraints | Separate baseline report and temporal image representations; align them with auxiliary losses rather than concatenating prose |
| [MLRG, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Liu_Enhanced_Contrastive_Learning_with_Multi-view_Longitudinal_Data_for_Chest_X-ray_CVPR2025_paper.html) | Temporal and view embeddings, multi-view longitudinal fusion, missing-prior encoding, contrastive pretraining | Encode slice/sequence identity and time explicitly; represent missing reports with a null token; use contrastive alignment only after the image path works |
| [DDaTR, TMI 2025](https://doi.org/10.48550/arxiv.2505.03401) | Image-driven cross-attention from prior report to prior visual features; dynamic difference-aware residual module | Let difference/image tokens query report tokens. Report supplies context, while the image stream remains the residual backbone |
| [BiOTPrompt, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Liu_BiOTPrompt_Bidirectional_Optimal_Transport_Guided_Prompting_for_Disease_Evolution-aware_Radiology_CVPR2026_paper.html) | Bidirectional patch correspondence and asymmetric new/resolved regions | Use a lightweight cross-time correspondence block first; reserve full Sinkhorn optimal transport for a later ablation because the data and compute are limited |
| [BrainDiff, arXiv:2609.00593](https://arxiv.org/html/2609.00593v3) | Per-study visual token groups, temporal embeddings, Perceiver compression, change pretraining, report change-language control | Compress each MRI timepoint into a bounded token group, add explicit T0/T1 embeddings, train change classification before report generation |
| [Medic-AD, CVPR 2026](https://arxiv.org/html/2603.27176) | Staged anomaly token and difference Q-Former; difference tokens are appended to the multimodal sequence | Add a small Difference Q-Former that produces a learned longitudinal change token instead of asking the decoder to infer change from two static image blocks |
| [Time-Aware MRI benchmark, MICCAI 2026](https://papers.miccai.org/miccai-2026/0476-Paper3355.html) | Multi-view helps localization but can hurt temporal reasoning in compact VLMs | More slices alone are not the solution; the model needs an explicit temporal module and a direction-consistency test |

## 3. Proposed model: T-Bridge-Qwen

The working name is **T-Bridge-Qwen**. Qwen3.5-4B remains the report decoder, while a lightweight temporal bridge is trained around a frozen or mostly frozen vision-language backbone.

```text
T0 registered 2.5D MRI ─┐
                        ├─ shared visual encoder ── T0 tokens ─┐
T1 registered 2.5D MRI ─┘                                     │
                                                              ├─ temporal bridge
                    T0 report ─ report encoder ─ report tokens│   - correspondence
                                                              │   - difference Q-Former
                                                              │   - temporal gate
                                                              ↓
                                             change / location heads
                                                              ↓
                                             compressed evidence tokens
                                                              ↓
                                                   Qwen3.5-4B decoder
                                                              ↓
                                          structured result and full report
```

### 3.1 MRI input

The first implementation will use one common sequence per pair, preferably FLAIR and otherwise T2. Each timepoint is represented by a registered 2.5D stack rather than a single mosaic:

```text
T0: K adjacent axial slices at a physical coordinate
T1: K corresponding axial slices at the same coordinate
metadata: sequence, timepoint, interval, spatial coordinates
```

The visual encoder receives slice position, sequence and time embeddings. The renderer must preserve the same physical slice order at T0 and T1. A later variant can add coronal and sagittal groups, but the first model should avoid an uncontrolled explosion of image tokens.

### 3.2 Per-timepoint visual compression

Use the existing Qwen vision tower or a small frozen 2D encoder and a trainable Perceiver-style resampler. Compress each timepoint to a fixed number of tokens, for example 32–64 tokens, regardless of the number of input slices. This follows BrainDiff's bounded token groups and keeps the 4B decoder context manageable.

The output is:

```text
V0 = visual_tokens(T0)
V1 = visual_tokens(T1)
```

The image-only path must be able to produce a change prediction from `V0` and `V1` without any report tokens.

### 3.3 Temporal bridge

The temporal bridge has three small components.

**A. Cross-time correspondence.**

Use T1 tokens as queries over T0 tokens and T0 tokens as queries over T1 tokens. Add spatial coordinate embeddings and sequence identity so attention prefers the same physical region. A lightweight cross-attention block is the first implementation. Bidirectional optimal transport from BiOTPrompt is a later comparison, not a dependency.

**B. Difference Q-Former.**

Learn a small set of queries that attend to the paired visual tokens and produce a fixed number of difference tokens:

```text
D = DiffQFormer(V0, V1, V1 - V0)
```

These tokens explicitly represent progression evidence. They are the main input to the change head and the decoder. This follows the difference-token idea in Medic-AD and the change-focused path in BrainDiff.

**C. Temporal direction gate.**

The bridge has a direction embedding for T0→T1. When the pair is swapped, the expected change mapping is:

```text
new ↔ resolved
increased ↔ decreased
stable ↔ stable
```

The direction consistency loss makes the model represent change rather than memorize a static disease prior.

### 3.4 Report branch

The T0 report is encoded independently. The report branch should initially use the existing Qwen text embeddings followed by a small projection and compression layer. It should not pass the full report directly into the decoder context.

The fusion rule is image driven:

```text
report tokens → projected report evidence
difference tokens query report evidence
visual confidence → token gate
gated report evidence + difference tokens → decoder
```

The gate is a learned soft weight, not a hard hand-written accept/reject rule. It should be possible for the model to set the report contribution near zero. The image-only path remains a residual branch, so adding a report cannot erase the visual evidence by construction.

The training data should provide a report-dropout condition. In at least 30–50% of training steps, the report branch is absent or replaced by a null prior token. Wrong-patient and shuffled-report negatives are used only in the training/evaluation protocol, never as clinical labels.

### 3.5 Outputs

Use two linked outputs:

1. A structured change head:

```json
{"finding":"...","location":"...","change":"new|resolved|increased|decreased|stable"}
```

2. A report decoder output conditioned on the compressed evidence tokens.

The structured head gives a stable training target and a clear error signal. The decoder handles report wording after the temporal representation is already formed.

## 4. Training objective

The first version should use a staged objective rather than attempting RSI or full report generation immediately.

### Stage A: image-only temporal training

Train the temporal bridge and change head with:

```text
L_image = L_change + λ_dir L_direction + λ_swap L_time_swap
```

- `L_change`: five-class cross entropy;
- `L_direction`: consistency of the T0→T1 direction embedding;
- `L_time_swap`: swapped-input inverse consistency.

The model must first beat or clearly stabilize the current image-only baseline on the same patient-disjoint split.

### Stage B: report alignment and gated fusion

Add the report branch with:

```text
L_fusion = L_image
         + λ_align L_report_image_alignment
         + λ_gate L_report_dropout_consistency
         + λ_wrong L_wrong_report_sensitivity
```

The report alignment term should align baseline lesion/location evidence with the visual baseline representation, not with the change label. The dropout term requires the fused model to preserve the image-only answer when the report is absent. The wrong-report term prevents a mismatched report from improving the score through a text shortcut.

### Stage C: report generation

Only after Stage B is stable, add the decoder language loss:

```text
L_total = L_fusion + λ_lm L_report_generation
```

LoRA should be applied to a small, explicitly chosen set of Qwen attention projections. The temporal bridge, report gate and structured head are separate trainable modules and must remain identifiable in the checkpoint.

## 5. Resource plan for one 48GB RTX 4090

The design is intentionally modular:

- base Qwen3.5-4B: 4-bit inference/training loading, reused from `/data/models/Qwen3.5-4B`;
- vision tower: frozen in the first run;
- Perceiver resampler: trainable;
- temporal cross-attention and Difference Q-Former: trainable;
- report projection and gate: trainable;
- structured change head: trainable;
- Qwen decoder LoRA: added only in Stage C.

Use batch size 1, gradient accumulation, gradient checkpointing, BF16 compute and a hard GPU memory ceiling. The exact parameter count and peak memory must be measured in a one-case smoke run before expanding. The 4090 can support this small adapter architecture; it should not load a full 14B or 27B longitudinal model.

The first training run should use no new data download. It can reuse the existing patient-disjoint 70/15/15 split for a development implementation, with a separate untouched test split reserved for the final claim.

## 6. Evaluation protocol

Every model version must report:

- change macro-F1 and balanced accuracy;
- per-class recall and confusion matrix;
- finding and location exact/normalized scores;
- valid JSON rate;
- T0→T1 versus T1→T0 inverse consistency;
- image-only, report-only and image+report conditions;
- wrong-patient report sensitivity;
- report dropout sensitivity;
- whether a previously correct image-only case was changed to wrong after fusion.

The key acceptance rule is:

> A report-fusion model is not accepted if it improves report metrics while degrading image-only change accuracy or increasing wrong-history false positives.

This follows the failure observed in our current experiments and the source-control concerns raised by longitudinal CXR work such as [Source-Causal Control](https://neurips.cc/virtual/2026/loc/sydney/poster/154092).

## 7. RSI environment after the static model

RSI should be built around the fixed T-Bridge-Qwen solver only after Stages A–C are complete.

| RSI component | Longitudinal MRI role |
|---|---|
| Proposer | Selects cases and creates tasks emphasizing new, resolved, increased, decreased and stable changes; can vary sequence availability and report availability |
| Validator | Checks patient isolation, T0/T1 order, same sequence, registration, no current-report leakage, label support and image coverage flags |
| Solver | Runs the fixed T-Bridge-Qwen architecture |
| Judge | Scores structured change, temporal inverse consistency, grounding, JSON validity and report factuality |
| Reward | Weighted score with an explicit penalty for wrong-history sensitivity and image-only regression |
| History | Stores failure type, modality, sequence, change class and input representation so the proposer samples useful hard cases |

The first RSI run should update task selection and small adapter parameters while freezing the backbone and architecture. Architecture evolution is a later research question and should not be mixed with the first self-evolution experiment.

## 8. Concrete next milestone

The next implementation milestone is **T-Bridge-Qwen Stage A**, not RSI:

1. freeze the current 3A–3F baseline;
2. write a public/private manifest with physical slice coordinates and sequence IDs;
3. implement per-timepoint resampling and the Difference Q-Former;
4. train only the temporal bridge and five-class change head;
5. run one-case memory smoke, then the development split;
6. compare against the current image-only Qwen3.5-4B baseline;
7. add the report branch only if the image-only temporal model is stable.

This creates a real solver architecture first. RSI becomes the next layer around a model whose temporal representation and evaluation contract are already defined.
