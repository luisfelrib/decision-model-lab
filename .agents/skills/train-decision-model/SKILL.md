---
name: train-decision-model
description: >
  Guides the user step-by-step to onboard a new PT-BR intent/context routing dataset,
  run EDA & data hygiene checks, train a baseline + ONNX INT8 encoder (bertimbau-base
  or mmbert-small), calibrate thresholds strictly on val, verify <= 500 MB Docker size,
  and launch the CPU Chat POC. Use when the user asks to train a new decision model,
  onboard a new dataset, or benchmark models on private data.
---

# Train a New PT-BR Decision Model (`decision-model-lab`)

Follow this disciplined, domain-agnostic procedure whenever onboarding a new dataset.

## Step 1 — Create a Dated Private Workspace (Git-Ignored)
1. Ask the user for a short domain slug (e.g. `atendimento_eventos`, `suporte_saas`) and the raw JSONL path.
2. Run:
   ```bash
   .venv/bin/python scripts/lab_cli.py init --name <slug>
   ```
3. Place or copy raw files strictly inside `data/real/YYYY-MM-DD_<slug>/raw/`.
4. Verify immediately with `git status -s data/real/` that **zero** private data files are tracked.

## Step 2 — Run Mandatory EDA Before Training
Inspect the raw JSONL (aggregating counts only — never paste PII into tracked files) and check for:
- **Mode:** Single-turn (`text`, `label`) vs. Multi-turn (`session_id`, `message`, `current_context`, `recent_turns`, `expected`).
- **Temporal policy drift:** Did any class get introduced mid-window? If yes, compute `--cutoff-utc` when all active classes coexist, and identify any stable classes eligible for `--backfill-pre-cutoff-labels`.
- **Template / button bursts:** Check top 4-word prefixes per class. If a repetitive template dominates a class (> 20%), use `--max-prefix-count 300` (applied to `train` only, never `val`/`test`).
- **Class imbalance:** Note any minority class `< 3%` of `train`.
- **Held-out suites:** Confirm whether `gold_cases.jsonl` (hand-crafted) or remote-API replay fields (`jev_sample`, `jev_context`, `jev_ms`) exist.

## Step 3 — Prepare Splits & Train Baseline + Recommended Model
Run the end-to-end CLI pipeline (auto-detects GTX 16xx cards to pass `--no-fp16` FP32 for ~5x speedup):
```bash
.venv/bin/python scripts/lab_cli.py train \
  --run YYYY-MM-DD_<slug> \
  --mode multiturn \
  --model bertimbau-base \
  --epochs 3 --batch-size 8 --grad-accum 4 --max-length 256
```
- **Default recommendation:** `bertimbau-base` (`171.9 MB` bundle, best PT-BR Macro-F1 & INT8 parity).
- **Optional ultra-fast / 8K-context / multilingual alternative:** also train `mmbert-small` with `--quantize-embeddings` (`Gather INT8`, ~135 MB ONNX, ~5–14 ms CPU).

## Step 4 — Verify Production Gates
Before recommending the bundle:
1. Check `dataset_report.json`: `session_leakage_check` (or `leakage_check`) is **0** across all split pairs.
2. Check calibration on `val` → held-out `test`: ECE after Temperature Scaling is low (`< 0.05`) and auto-coverage @ target precision meets business goals.
3. Check ONNX FP32↔INT8 parity (`agreement >= 95%`), CPU p50/p95 latency, and bundle size (`<= 500 MB` Docker budget).
4. If `gold_cases.jsonl` or remote-API replay exists, inspect per-class F1 and Tier-1 Cascade operating points (`thr=0.80 / 0.85 / 0.90 / 0.95`).

## Step 5 — Launch Live CPU Chat POC
```bash
.venv/bin/python scripts/lab_cli.py serve \
  --bundle artifacts/YYYY-MM-DD_<slug>/bertimbau-base/bundle \
  --stack py
```
Verify `http://localhost:8000` (`/health`, `/v1/route` or `/v1/decide`, and the Chat UI).
