# AGENTS.md — Repository Guide for AI Coding Agents

`decision-model-lab` trains, calibrates, quantizes (**ONNX INT8**), and packages **PT-BR deterministic Decision / Intent Router models** designed to fit **<= 500 MB** inside production API Docker images (**zero PyTorch in production, zero external network dependency, ~5–12 ms CPU latency**).

## Project Context & Goal
- **Why this exists:** Replace or shield remote decision/classification APIs (e.g. JEV, Google Decisions API, LLM calls) that add network latency, cost, and outage risk.
- **Target architecture:**
  - **Tier 1 (Built & Validated):** Ultra-fast local ONNX INT8 Encoder embedded in the API Docker container (`runtime/python` or `runtime/node`). Routes 85–95% of common PT-BR messages deterministically in ~5–12 ms on CPU with **Temperature-Scaled calibrated confidence + margin gating**.
  - **Fallback & Data Flywheel:** Low-confidence / Out-Of-Domain (`OOD`) messages return `FALLBACK`, route to fallback (bigger LLM / external API / human), and are logged to JSONL (`FALLBACK_LOG_PATH`) to feed the next retraining cycle.
  - **Tier 2 (Phase 2 Planned):** Local `Qwen3.5-0.8B` via Unsloth `FastDecisionModel` (~500 MB Q4) for richer multi-field routing or local Tier-2 fallback (matching remote JEV latency with zero network risk).
- **Primary business focus:** Brazilian Portuguese (`PT-BR`) colloquial chat/support/routing conversations (including upcoming real historical JEV exports under `data/real/`, git-ignored).

## Core Constraints (Do Not Break)
- **Python dependency management:** Always use `.venv/bin/python` and `.venv/bin/pip` (never global `pip install`). Keep root `requirements.txt` for training/export and `runtime/python/requirements.txt` strictly minimal (**zero `torch`**, **zero `transformers`** in production).
- **TypeScript strict typing:** Always type all function inputs and outputs in `runtime/node/src/**/*.ts` (`strict: true`, `noImplicitAny: true`, `noImplicitReturns: true`).
- **Pin `onnxruntime-node` to `1.21.0`** in `runtime/node/package.json` to match `@huggingface/transformers`'s native binding version — upgrading it independently causes a dual `libonnxruntime.so.1` `ERR_DLOPEN_FAILED` collision.
- **Uniform ONNX contract:** Always pass ONLY `(input_ids, attention_mask)` (never require `token_type_ids`) so `BERTimbau`, `mmBERT`, and `EuroBERT` share the exact same Python & TypeScript runtime code.
- **Local GPU target (GTX 1660 SUPER 6 GB, Turing SM 7.5 — NO Tensor Cores):**
  - Never require Ampere+ FlashAttention 2 or native `bf16`; keep `attn_implementation="eager"`.
  - **CRITICAL speed finding:** On GTX 1660 SUPER (TU116, no Tensor Cores) under PyTorch CUDA 12.6, `--no-fp16` (pure FP32) is **4.5–5.6x FASTER** than `fp16` (`41–62 samp/s` vs `7–13 samp/s`) at the same VRAM! Always pass `--no-fp16` + `--group-by-length` (enabled by default via `LengthGroupedBatchSampler`) on GTX 16xx cards.
  - Always pass `use_kernels=False` when loading models under `transformers` v5 so custom Hub Triton/Liger kernels (e.g., EuroBERT RMSNorm) do not fail on hosts without `python3-dev` (`Python.h`).
- **ML discipline:**
  - Validate schema, deduplicate normalized text, and split (`stratified` or `chronological` via `--time-col`) **before** any vectorizer fitting, training, or calibration.
  - Fit Temperature Scaling and confidence/margin thresholds strictly on `val` — evaluate strictly on held-out `test` and `ood`.
  - Always keep the fast `TF-IDF + LogisticRegression` baseline (`make baseline`) in comparisons.
  - Always verify ONNX FP32 vs. INT8 parity (`agreement`, `f1_delta`, `max_abs_logit_diff`), CPU p50/p95 latency, and total bundle size against the `<= 500 MB` budget.
- **Privacy & deterministic Git gates (NEVER BYPASS):**
  - Never commit `data/real/`, `artifacts/`, `results/`, real customer logs, API keys, `.private-denylist`, or personal paths (`/home/...`, `/Users/...`).
  - **NEVER** run `git add -f` on `data/real/`, `artifacts/`, or `results/`, **NEVER** weaken `.gitignore`, and **NEVER** bypass `.githooks/pre-commit` or `.githooks/pre-push` with `--no-verify`.
  - Repo ships with deterministic Git hooks (`.githooks/pre-commit`, `.githooks/commit-msg`, `.githooks/pre-push` powered by `src/git_guard.py`), a server-side GitHub Action (`.github/workflows/privacy-guard.yml`), and Claude Code guardrails (`.claude/settings.json`) enforcing forbidden path prefixes, binary weight extensions, max file size, commit messages/author metadata, personal paths/secrets/PII, and optional local git-ignored `.private-denylist` rules (`literal:` obfuscation-aware + regex). Always run `make install-hooks` on fresh clones.

## Key Files
- `configs/models.json` — Model registry (`bertimbau-base`, `mmbert-small`, `eurobert-210m`, plus Phase 2 `qwen3.5-0.8b-decision`).
- `src/prepare_data.py` — Generates template-disjoint PT-BR digital events & ticketing SAC sample dataset (`--generate-sample`) OR cleans/deduplicates/splits real single-turn JSONL exports (`--input ... --time-col ... --ood-label ...`).
- `src/lab_cli.py` — Unified CLI (`init`, `train`, `update`, `list`, `serve`) for date-versioned private local runs, auto GTX 16xx FP32 detection, zero-leakage flywheel updates, and Docker Chat POC launch.
- `.agents/skills/train-decision-model/SKILL.md` & `.agents/skills/update-decision-model/SKILL.md` — Repo-local Agent Skills guiding new-domain training and Data Flywheel updates.
- `docs/DATASET_AND_TRAINING_GUIDE.md` — Domain-agnostic JSONL schemas, Mermaid training pipeline, and dated local workspace guide.
- `src/train_baseline.py` — `TF-IDF (word+char) + LogisticRegression` baseline (<1 MB, <1 ms).
- `src/train_encoder.py` — Fine-tunes any HF encoder on 6 GB GPU, saves best-val-F1 checkpoint + raw `val`/`test`/`ood` logits.
- `src/calibrate_and_eval.py` — Fits Temperature Scaling on `val`, computes ECE, bootstrap 95% CI, Precision@Coverage, OOD rejection, confusion matrix, and writes `decision_meta.json`.
- `src/prepare_jev_dataset.py` — Prepares multi-turn context-router datasets (`current_context`, `message`, `recent_turns` with idempotent PII masking) with temporal cutoff alignment, train-only template-burst capping, and zero session leakage.
- `src/eval_jev_suite.py` — Evaluates exported ONNX INT8 bundles (`batch=1` production mode) head-to-head against remote API replays and hand-crafted gold suites.
- `src/export_onnx.py` — Exports FP32 ONNX (`opset 17`, `dynamo=False`) → Dynamic INT8 (`MatMul`/`Gemm`, plus `--quantize-embeddings` for `Gather` INT8 shrinking large-vocab encoders ~3x), verifies FP32 vs INT8 parity, benchmarks CPU p50/p95, packages `artifacts/<model>/bundle/`.
- `src/compare_runs.py` — Prints Markdown comparison table across `results/*.json`.
- `runtime/python/` — Zero-PyTorch `onnxruntime` + `tokenizers` + FastAPI (`/v1/decide`, `/v1/route`, `/health`, `GET /` Chat POC UI) + slim `Dockerfile` (`454 MB` total with `bertimbau-base-v2`).
- `runtime/node/` — Zero-PyTorch TypeScript `onnxruntime-node` + `@huggingface/transformers` (`AutoTokenizer` offline) + native HTTP server (`/v1/decide`, `/v1/route`, `/health`, `GET /` Chat POC UI) + `smoke.ts` + slim `Dockerfile` (`484 MB` total with `bertimbau-base-v2`).
- `docker-compose.yml` — Spins up CPU Chat POC (`router-py` on `:8000`, optional `--profile node` for `router-node` on `:8080`).

## Current State & Verified Benchmarks
### Round 1 — Sample PT-BR 8-Intent + 40 OOD
All 4 models trained on GTX 1660 SUPER 6 GB and verified on CPU INT8:
- `bertimbau-base`: **92.5% Macro-F1**, **171.9 MB** bundle, **6.9 / 8.2 ms** CPU, **97.4% INT8 parity**, 2.1 GB peak VRAM.
- `mmbert-small`: **93.4% Macro-F1**, **0.028 ECE**, **5.2 / 6.1 ms** CPU, 2.7 GB VRAM.
- `eurobert-210m`: **92.3% Macro-F1**, **501.3 MB**, 9.3 / 11.0 ms CPU, 92.1% parity, 4.1 GB VRAM.
- `tfidf-logreg`: **97.3% Macro-F1**, **0.7 MB**, **0.9 ms** CPU.

### Round 2 — Real Production Multi-Turn Context Router (8 Classes, `data/real/` git-ignored)
- **Playbook Distillation (`v2`):** Adding ~1.5k zero-leakage synthetic examples distilled from the latest router playbook + 2x minority-class upsampling jumped `bertimbau-base-v2` on hand-crafted gold cases from **76.3% → 90.5% Acc** (**79.0% → 91.3% Macro-F1**, ECE **0.124 → 0.040**), with **90.7% Acc / 88.6% Macro-F1** on 10.4k real test turns (`89.3%` auto-cov @ `94.9%` prec).
- **Tier-1 Cascade (`bertimbau-base-v2` 171.9 MB INT8 → remote JEV fallback):** At `thr=0.90`, matches remote JEV within 0.1 pp while resolving **78.3%** locally (**3.2x lower latency**); at `thr=0.95`, **beats standalone JEV (+0.45 pp Acc / +0.58 pp F1)** while cutting **67.1%** of remote API calls.
- **`Gather` INT8 shrinking on `mmbert-small-v2`:** `--quantize-embeddings` shrank ONNX model from **416.3 MB → 135.0 MB (3.1x smaller)** with **99.1% agreement** on real test, **89.2% F1** on gold cases, and **5.0–14.3 ms** CPU p50.
- **Docker CPU images verified `<= 500 MB` + Live Chat POC (`docker compose up`):**
  - `decision-router-py:latest`: **454 MB** total (including `bertimbau-base-v2` INT8 + FastAPI + Chat UI), **7–15 ms CPU**.
  - `decision-router-node:latest`: **484 MB** total (pruning unused CUDA/non-linux binaries & browser WASM from 1.3 GB), **7–15 ms CPU**, 4-decimal confidence parity with Python.

## Next Priorities (Handoff Roadmap)
1. **Phase 2 — `Qwen3.5-0.8B` Decision Model (Unsloth `FastDecisionModel`):** Add `src/train_decision_llm.py` for richer multi-field decisions or local Tier-2 fallback, benchmarked on the exact same splits & latency/size budget.
2. **Optional production hardening:** Add Prometheus `/metrics` endpoint, shadow-mode logging, and CI check enforcing Docker image size `<= 500 MB`.

## Required Checks Before Commit / Push
1. `make check` (runs `src/git_guard.py --head`, `py_compile`, and `tsc` in `runtime/node`)
2. `make smoke-ts MODEL=bertimbau-base` (when an exported bundle exists in `artifacts/`)
3. Verify `git config core.hooksPath` is `.githooks` (otherwise run `make install-hooks`) and `git status` contains zero files from `data/real/`, `artifacts/`, `results/`, `.venv/`, or `node_modules/`.
