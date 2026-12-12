---
name: update-decision-model
description: >
  Guides the user through the Data Flywheel / retraining workflow: analyzing errors on
  gold_cases or production fallbacks (FALLBACK_LOG_PATH), distilling updated playbook rules
  into zero-leakage synthetic examples, merging new labeled data into a new dated run,
  retraining ONNX INT8, and comparing Before vs After metrics before promoting to Docker.
  Use when updating, expanding, or fixing errors on an already trained decision model.
---

# Update / Expand a Decision Model (Data Flywheel)

Use this procedure to improve an existing model without losing apples-to-apples comparability or leaking evaluation data.

## Step 1 — Diagnose Current Errors First
1. Identify the base run (`--base-run YYYY-MM-DD_<slug>`) via:
   ```bash
   .venv/bin/python scripts/lab_cli.py list
   ```
2. Run error analysis on `val.jsonl`, `gold_cases.jsonl`, or collected production fallback logs (`FALLBACK_LOG_PATH`):
   - Group errors by `(true_label -> predicted_label)` confusion pairs.
   - Distinguish **3 root causes**:
     1. *Missing domain jargon / new playbook rules* → distill targeted synthetic examples from the updated playbook (never copying `gold_cases` or `test` phrases!).
     2. *Minority class under-prediction* → apply gentle upsampling (`--upsample-label <class>:2`) on real training rows only.
     3. *New production traffic / fallback drift* → label samples from `FALLBACK_LOG_PATH` and include them via `--new-data`.

## Step 2 — Keep Playbook Synthetic Data Strictly Local & Zero-Leakage
- Store any domain-specific synthetic generator or JSONL strictly inside `data/real/YYYY-MM-DD_<slug>_vN/` (git-ignored).
- Never peek at or copy phrasing from `gold_cases.jsonl`, `val.jsonl`, or `test.jsonl`.
- Note that `lab_cli.py update` **automatically blocks** any new or synthetic row whose normalized message matches `val`, `test`, or `gold_cases`.

## Step 3 — Run the Dated Flywheel Update
```bash
.venv/bin/python scripts/lab_cli.py update \
  --base-run YYYY-MM-DD_<slug> \
  --out-run YYYY-MM-DD_<slug>_v2 \
  --new-data data/real/YYYY-MM-DD_<slug>_v2/raw/fallbacks_labeled.jsonl \
  --synth data/real/YYYY-MM-DD_<slug>_v2/raw/playbook_synth.jsonl \
  --upsample-label <minority_class>:2 \
  --model bertimbau-base
```
This preserves the exact same `val`, `test`, `jev_test`, and `gold_cases` splits from `--base-run`, retrains cleanly, exports ONNX INT8, and prints the **Before vs After** comparison (`Macro-F1`, `Accuracy`, `ECE`).

## Step 4 — Promotion Gate
Promote the new bundle to Docker Compose ONLY if:
- Held-out `test` Macro-F1 does not regress (and `gold_cases` / target failure slices improve).
- Calibration (`ECE`) stays well-behaved (`< 0.05`) and ONNX FP32↔INT8 parity holds (`>= 95%`).
- Total Docker image size stays `<= 500 MB`.

Hot-swap into the Chat POC to smoke-test live:
```bash
.venv/bin/python scripts/lab_cli.py serve \
  --bundle artifacts/YYYY-MM-DD_<slug>_v2/bertimbau-base/bundle \
  --stack py
```
