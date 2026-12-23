# Longitudinal focal-lesion MRI pilot

This project evaluates whether the local Qwen3.5-4B vision-language model can identify one
focal lesion's interval status from two MR-RATE studies. The five labels are
`new`, `resolved`, `increased`, `decreased`, and `stable`.

The default project root is `/data/workspace/zhujunmiao/longitudinal-mri-rsi`.
All project data, caches, temporary files, logs, and results stay below that
directory. GPU inference uses the existing read-only
`/data/venvs/vllm` environment; no package in that environment is modified.

## Hard limits

- Project usage: 20 GB, including the virtual environment and downloaded wheels.
- Cumulative network accounting: 15 GB. Removing data does not reset it.
- Free-space floor: 50 GB.
- One download worker, at most 5 MiB/s, one reviewed study at a time.
- At most two CPU cores and low I/O priority.
- No full repository or batch download.
- One GPU only, explicitly authorized at invocation, at least 30 GB free.
- The baseline uses two image payloads; the independent-slice variant may use up to 16 after a separate smoke test.
- Model allocation is capped at 28 GiB; host RAM must have at least 32 GB available.
- No model download, system package, shared-environment edit, service restart, or process kill.

The tool stops instead of selecting another GPU, installing from a source
distribution, truncating an input, or exceeding a budget.

## MR-RATE access

MR-RATE is automatically approved after accepting its access terms while
logged into Hugging Face. Set a read token only for the current shell:

```bash
read -rsp 'Hugging Face read token: ' HF_TOKEN; printf '\n'
export HF_TOKEN
```

Do not place the token in a file, command history, or Git. `preflight` pins
repository revisions, checks all source manifests, and verifies actual
gated-file HEAD access.

## Isolated CPU environment

Use the approved server Python, not a shared service environment:

```bash
cd /data/workspace/zhujunmiao/longitudinal-mri-rsi
/data/python311/bin/python3.11 -m mri_exp.cli prepare-cpu
/data/python311/bin/python3.11 -m mri_exp.cli install-cpu
/data/workspace/zhujunmiao/longitudinal-mri-rsi/.venv/bin/python -m unittest discover -s tests -v
source .venv/bin/activate
```

`prepare-cpu` writes a pinned wheel plan. `install-cpu` rejects any wheel that
would push the project over 20 GB, installs no dependencies, creates no bytecode,
and records the resulting package lock.

## Data selection

```bash
export PYTHONPATH="$PWD"
python -m mri_exp.cli preflight
python -m mri_exp.cli fetch-tables
python -m mri_exp.cli candidates
```

`fetch-tables` downloads only 28 metadata shards, 28 report shards,
`splits.csv`, BrainTRACE's two cohort manifests, and bounded API metadata.
Candidate reports and target evidence are private under `data/private/`.

For unattended operation, place the read token in the mode-600 file
`state/.hf_token`, then launch:

```bash
nohup setsid bash scripts/pull_data_background.sh \
  >logs/data-pull.out 2>&1 < /dev/null &
```

The supervisor waits for an existing experiment, removes only dead locks,
retries resumable downloads with a bounded retry count, builds the candidate
manifest, and deletes the private token file when it exits.

Automated candidates are never treated as gold labels. A human must:

1. Confirm the current report explicitly compares with the exact selected T0.
2. Confirm there is one principal focal lesion.
3. Confirm both studies are brain MRI on the same appropriate sequence.
4. Quote verbatim T0 and T1 evidence.
5. Assign one of the five labels and laterality plus anatomical region.

Example decision:

```json
{"case_id":"candidate-id","status":"accepted","comparison_target_verified":true,"single_lesion_verified":true,"brain_verified":true,"sequence_appropriate_verified":true,"comparison_basis":"current report explicitly compares the selected T0; lesion evaluable on both FLAIR scans","finding":"FLAIR hyperintense lesion","location":"left frontal lobe","change":"increased","t0_evidence":"...","t1_evidence":"...","reviewer":"initials"}
```

Apply decisions:

```bash
python -m mri_exp.cli review --decisions /path/to/decisions.jsonl
```

The authorized first batch is at most 20 pairs: one pair per patient and four
development pairs per class. There is no independent pilot partition yet; later
expansion requires a new explicit scope. Claims are report-supported,
not an independent neuroradiology read.

## Images and QC

```bash
python -m mri_exp.cli atlas-plan --partition development --limit 1
python -m mri_exp.cli fetch-atlas
python -m mri_exp.cli render --partition development --limit 1
```

`atlas-plan` derives the exact pinned `study_uid` atlases and records their
compressed sizes. `fetch-atlas` rejects unknown-size files, symlinks and unsafe
archive members, extracts only the selected NIfTI member, verifies its digest,
and deletes only that verified zip.

Reviewer should inspect every T0/T1 rendering for time order, sequence,
orientation, lesion visibility, and whether the change is judgeable. Coverage is
recorded even when the lesion is not visible; there are no answer-guided crops.

Image review decisions use:

```json
{"case_id":"...","reviewer":"initials","coverage":"visible","change_judgeable":"change_judgeable","time_order_correct":true,"sequence_correct":true,"orientation_correct":true}
```

```bash
python -m mri_exp.cli image-review --decisions data/private/image-review.jsonl
```

## Input representation experiment

Execution and review instructions: [INPUT_STUDY.md](docs/INPUT_STUDY.md).
The archived `qwen35_dev_v1` predictions and original manifests remain unchanged.

The development comparison keeps the model, prompt, report, cases, and scoring
rule fixed while changing only the MRI representation:

- `axial8_mosaic`: current eight-slice axial mosaic baseline.
- `axial16_mosaic`: denser sixteen-slice axial mosaic.
- `triplane16_mosaic`: eight axial, four coronal, and four sagittal panels.
- `axial8_independent`: eight independent axial PNGs per timepoint.

Each variant has its own manifest, protocol digest, review file, smoke receipt,
and run ID. Raising slice density or adding independent images changes the visual
token budget, so those are retained as explicit representation variables rather
than treated as free improvements.

Render and create a read-only review gallery:

```bash
python -m mri_exp.cli render --partition development --limit 12 --variant axial8_mosaic
python -m mri_exp.cli review-gallery --variant axial8_mosaic
```

The gallery is written below `data/review/<variant>/index.html`. Use the bounded
read-only server, which exposes only these galleries and their image allowlist:

```bash
python -m mri_exp.cli serve-review --port 8765 --seconds 1200
ssh -N -L 127.0.0.1:8765:127.0.0.1:8765 gpu-server
```

Complete the generated review template, then apply it:

```bash
python -m mri_exp.cli image-review --variant axial8_mosaic --decisions data/private/image-review-axial8.jsonl
```

A full development run requires completed review on all 12 cases and at least
10 marked `change_judgeable` for that variant. Technical smoke uses the same
rendering and input path but only one case; it never certifies clinical visibility.
Review decisions also bind `render_variant` and `layout_digest`; start from the
generated template rather than reusing old review decisions.

After the first pair works, repeat atlas planning, download, rendering and
review with `--limit 20` to cover all development cases. Then freeze:

```bash
python -m mri_exp.cli freeze-layout --reviewer initials
python -m mri_exp.cli atlas-plan --partition pilot --limit 80
python -m mri_exp.cli fetch-atlas
python -m mri_exp.cli render --partition pilot --limit 80
python -m mri_exp.cli image-review --decisions data/private/pilot-image-review.jsonl
```

Freeze commits the selected cases, prompts, renderer, inference code, and scorer
hash. Pilot images and evaluation require this receipt.

The `pilot` commands are documented for a later expansion. The current
20-pair authorization uses only `development`; it must not be reported as an
independent test set.

## Independent label check

Without a second reviewer, results are explicitly labeled single-reviewer.
If a second reviewer checks at least 20 cases spanning all five classes:

```bash
python -m mri_exp.cli independent-review --decisions /path/to/second-review.jsonl
```

`minimum_gate_passed` requires 20 reviews, all five classes, a different reviewer,
and at least 85% initial agreement. Disagreements remain visible.

## Inference

The baseline uses the pinned local `/data/models/Qwen3.5-4B` weights and the
server's read-only vLLM environment. No GPU wheels are downloaded into the
project. Check the exact backend and model before inference:

```bash
python -m mri_exp.cli check-backend
```

The check requires `torch==2.13.0`, `transformers==5.20.2`, and
`vllm==0.31.0`. A version change stops the experiment instead of modifying the
shared environment. The legacy `prepare-inference`, `probe-inference-sizes`,
and `install-inference` commands are disabled for this backend.

GPU use still requires explicit authorization. `--gpu auto` chooses the lowest
numbered GPU that has no compute process, at most 5% utilization, and at least
30 GB free memory; the physical UUID is recorded. A numeric GPU index may be
used instead.

```bash
python -m mri_exp.cli run --run-id qwen35_axial8_smoke_v1 --variant axial8_mosaic --gpu auto --confirm-gpu-use --partition development --limit 1 --conditions complete
python -m mri_exp.cli record-smoke --run-id qwen35_axial8_smoke_v1 --reviewer initials
python -m mri_exp.cli run --run-id qwen35_axial8_dev_v1 --variant axial8_mosaic --gpu auto --confirm-gpu-use --partition development --limit 12 --conditions all
python -m mri_exp.cli score --run-id qwen35_axial8_dev_v1
python -m mri_exp.cli run --run-id qwen35_axial8_dev_v1 --variant axial8_mosaic --gpu auto --confirm-gpu-use --partition development --limit 12 --conditions all --resume
```

The runner starts one temporary loopback-only vLLM process with BF16,
`max_model_len=8192`, `gpu_memory_utilization=0.55`, one sequence and a
variant-specific image count. Qwen3.5 thinking mode is disabled. It uses greedy decoding and
records observed GPU memory, latency, and token usage. The process group is
terminated when the run ends. `--resume` is accepted only for the same run,
model, protocol, manifest, and GPU UUID; existing prediction rows are never
overwritten.

Conditions are:

- `complete`: T0 and T1 images plus T0 report.
- `latest_only`: T1 image plus T0 report.
- `no_image`: T0 report only.
- `wrong_patient`: T0 image and a deterministic different-patient T1.
- `image_only`: T0 and T1 images, no report.
- `time_swap`: image-only with display order reversed and no report.

Current reports and reference labels never enter model input. Image-file
hashes and the frozen protocol are checked; the input-manifest digest is logged.

## Results

`score` writes `metrics.json`, `summary.md`, and all error rows below the run
directory. Missing and invalid JSON count as failures. Finding/location scores
are normalized exact matches; clinical semantic correctness needs separate review.

The `wrong_patient` condition is an input-sensitivity probe, not a clinical
counterfactual with an accuracy threshold. Time-swap evaluation checks both
orientation consistency and whether both directions are correct.

The output supports an exploratory pilot. It does not by itself establish a
clinical claim or justify LoRA, GRPO, report generation, or RSI training.

After the four matching development runs are scored:

```bash
python -m mri_exp.cli compare-inputs \
  --comparison-id qwen35_input_compare_v1 \
  --run-ids qwen35_axial8_dev_v1,qwen35_axial16_dev_v1,qwen35_triplane16_dev_v1,qwen35_axial8ind_dev_v1
```
