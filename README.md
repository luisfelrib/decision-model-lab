# decision-model-lab

**Domain-agnostic laboratory to train, calibrate, quantize (**ONNX INT8**), and embed deterministic Brazilian Portuguese (`PT-BR`) decision & intent routing models directly inside your API Docker image (**<= 500 MB** total, **zero PyTorch in production**, **~5–20 ms CPU latency**).**

> **Why this exists:** Calling a remote LLM or external decision API on every incoming user message adds ~200–1,500 ms of network latency, recurring token/API costs, and outage risk. `decision-model-lab` lets you train compact local **Tier-1 CPU routers** with calibrated confidence/margin gating (`FALLBACK` when uncertain), test them live in a Dockerized Chat POC, and evolve them privately via a **date-versioned Data Flywheel**.

---

## Quick Start

You can use this lab in **two ways**: directly via CLI commands, or by simply talking to an AI coding agent (the repo ships with built-in Agent Skills that orchestrate the entire workflow for you).

### Path A — Via `make` Commands (Public Sample Dataset — Digital Events & Ticketing SAC)

```bash
# 1. Create virtual environment & install dependencies
make setup

# 2. Generate the reproducible PT-BR sample dataset (8 intents + 40 OOD)
make data

# 3. Run TF-IDF baseline, then fine-tune & export BERTimbau to ONNX INT8
make baseline
make train MODEL=bertimbau-base
make export MODEL=bertimbau-base

# 4. Launch the CPU Chat POC UI (http://localhost:8000)
make poc
```

For your **own private domain data** (date-versioned locally and 100% git-ignored):
```bash
# Create a private dated workspace (data/real/YYYY-MM-DD_<domain>/)
make init NAME=my_domain

# Train end-to-end (splits + TF-IDF baseline + encoder + calibration + ONNX INT8)
make lab-train RUN=2026-12-12_my_domain MODE=multiturn MODEL=bertimbau-base

# Data Flywheel: merge new labeled fallbacks or playbook synthetics (zero leakage) & compare Before vs. After
make lab-update BASE=2026-12-12_my_domain OUT=2027-01-15_my_domain_v2 \
  NEW=data/real/2027-01-15_my_domain_v2/raw/labeled_fallbacks.jsonl

# List local dated datasets/bundles and launch the Docker Chat POC
make lab-list
make poc BUNDLE=artifacts/2026-12-12_my_domain/bertimbau-base/bundle
```
*(Run `make help` to see all shortcuts — under the hood they invoke `src/lab_cli.py` and the pipeline modules inside `src/`.)*

### Path B — Just Talk to Your AI Agent (Built-in Agent Skills)

This repository includes repo-local **Agent Skills** under `.agents/skills/` (compatible with **Antigravity**, **Claude Code**, **Codex**, and **Cursor**) plus [AGENTS.md](AGENTS.md). Open the repo and simply ask:
- **Train a new model:** *"Train a new decision model using my dataset at `~/Downloads/my_export.zip`"* → triggers [`.agents/skills/train-decision-model/SKILL.md`](.agents/skills/train-decision-model/SKILL.md) (runs EDA, checks temporal drift & template bursts, builds splits, trains, calibrates, validates `<= 500 MB`, and launches the Chat POC).
- **Expand / update an existing model:** *"Analyze errors and update the model with this week's fallbacks"* → triggers [`.agents/skills/update-decision-model/SKILL.md`](.agents/skills/update-decision-model/SKILL.md) (runs error analysis, distills updated rules with zero leakage, retrains in a new dated workspace, and reports Before vs. After metrics).

---

## Quick-Access Table of Contents

- [Production Architecture (Tier-1 + Fallback + Data Flywheel)](#production-architecture-tier-1--fallback--data-flywheel)
- [Base Models Evaluated](#base-models-evaluated)
- [Benchmarks (Public Sample, Real Multi-Turn, and Cascade vs. Remote API)](#benchmarks)
- [Which Model Should You Choose?](#which-model-should-you-choose)
- [Why Encoders Excel at Decision Routing (Theory: Encoder vs. Decoder, PEFT vs. Full FT, Calibration, INT8)](#why-encoders-excel-at-decision-routing-the-theory-behind-it)
- [CPU Chat POC Lab (Docker Compose <= 500 MB)](#cpu-chat-poc-lab-docker-compose--500-mb)
- [Pipeline, Date-Versioned Private Data & Hardware Notes](#pipeline-date-versioned-private-data--hardware-notes)
- [References & Papers](#references--papers)

---

## Production Architecture (Tier-1 + Fallback + Data Flywheel)

<p align="center">
  <img src="docs/assets/architecture-flywheel.svg" width="100%" alt="Tier-1 ONNX INT8 Production Architecture with Fallback and Data Flywheel" />
</p>

1. **75–90% of incoming messages** are routed deterministically inside your API container in **~5–20 ms on CPU** (zero external network hop, zero token billing).
2. **Ambiguous or Out-Of-Domain (`OOD`) messages** fall below `confidence_threshold` or `margin_threshold`, return `FALLBACK`, route to a remote API / Tier-2 LLM / human agent, and append to JSONL (`FALLBACK_LOG_PATH`).
3. **Data Flywheel:** collected fallbacks are labeled and fed into `lab_cli.py update` under a new dated workspace (`YYYY-MM-DD_<domain>_vN`) so accuracy improves continuously without losing reproducibility.

---

## Base Models Evaluated

All neural encoders share a **uniform ONNX contract** `(input_ids, attention_mask) -> logits`, so you can swap backbones in Python or Node/TypeScript with zero runtime code changes.

- **`bertimbau-base` (`neuralmind/bert-base-portuguese-cased`) — Recommended Tier-1 Default:** Native Brazilian Portuguese BERT encoder (~110M params, 30K PT-BR vocabulary). Excels at informal Brazilian chat, slang, typos, and negation traps; quantizes cleanly to **171.9 MB** ONNX INT8 with the highest FP32↔INT8 stability (**97.4%–99.2%** agreement).
- **`mmbert-small` (`jhu-clsp/mmBERT-small`) — Ultra-Fast / Multilingual / 8K-Context Alternative:** ModernBERT multilingual encoder (140M total params, only **42M non-embedding params**, **8,192-token** native context, 256K vocabulary). Fastest neural CPU inference (**5–14 ms**) and razor-sharp calibration (**ECE as low as 0.009**). With `--quantize-embeddings` (`Gather INT8`), its ONNX model shrinks **3.1x from `416.3 MB` to `135.0 MB`** at `99.1%` agreement.
- **`eurobert-210m` (`EuroBERT/EuroBERT-210m`):** Modern European/multilingual encoder (210M params, RoPE + GQA, 8K native context, 128K vocab). Solid initial Macro-F1 (`92.3%`), but heavier (`501.3 MB` without embedding quantization), slower on CPU (~9–11 ms on short text), lower INT8 stability (`92.1%`), and higher VRAM footprint (`4.1 GB`).
- **`tfidf-logreg` (`scikit-learn` word + char n-grams + Logistic Regression):** Ultra-lightweight linear baseline (`0.7–34 MB`, **< 1 ms** CPU). Great sanity check on simple single-turn phrases, but degrades sharply on multi-turn context switching, negation traps (*"não quero cancelar meu ingresso, só quero transferir"*), and semantic edge cases.
- **`Qwen3.5-0.8B` (Phase 2 — Planned Tier-2):** Compact decoder LLM fine-tuned via Unsloth `FastDecisionModel` QLoRA (~500 MB Q4) planned as a local Tier-2 fallback for the remaining 10–25% ambiguous turns or multi-field structured routing.

---

## Benchmarks

### Round 1 — Reproducible Public PT-BR Suite (`data/sample_ptbr/`, 8 intents + 40 OOD)
*Template-disjoint splits (`1,136 train / 189 val / 189 test + 40 OOD`), calibrated strictly on `val` and evaluated on held-out `test` (GTX 1660 SUPER 6 GB + CPU INT8).*

| Model | Macro-F1 (95% CI) | Acc | ECE (cal) | Auto Cov @ Prec | OOD Rej (`thr80`) | INT8 Parity | CPU p50 / p95 | Bundle | Train | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| **`bertimbau-base`** | **92.5%** (88.5–95.7) | 92.1% | 0.045 | 99% @ 92.0% *(92% @ 97.7% thr90)* | 52% | **97.4%** | 6.9 / 8.2 ms | **171.9 MB** | 233s* | **2.1 GB** |
| `mmbert-small` | **93.4%** (89.7–96.6) | 93.7% | **0.028** | **91% @ 98.3%** *(86% @ 100% thr80)* | 52% | 94.2% | **5.2 / 6.1 ms** | 449.1 MB** | **121s** | 2.7 GB |
| `eurobert-210m` | 92.3% (88.1–96.0) | 92.6% | 0.041 | 92% @ 96.0% | 50% | 92.1% | 9.3 / 11.0 ms | 501.3 MB | 318s | 4.1 GB |
| `tfidf-logreg` | 97.3% (95.0–99.5) | 97.4% | 0.048 | 99% @ 97.3% | 78% | — | 0.9 / 1.6 ms | 0.7 MB | 1s | CPU |

*\*With `--no-fp16` (pure FP32 on GTX 16xx), `bertimbau-base` trains on the public Events & Ticketing SAC sample (`data/sample_ptbr/`) in **44.7s**, reaching **95.2% Macro-F1** and **100.0% INT8 parity**.*
*\*\*`mmbert-small` shrinks to `135.0 MB` (ONNX) with `--quantize-embeddings` (`Gather INT8`).*

### Round 2 — Anonymized Real Production Multi-Turn Benchmark (8 classes, ~70k train / 10.4k test / 232 Gold)
*Evaluated in `batch=1` production CPU ONNX INT8 mode on session-disjoint real multi-turn logs, a balanced `1,342`-turn replay sample against a remote decision API (JEV-class, ~195 ms p50), and `232` hand-crafted gold cases (`gold_cases`, zero leakage).*

| Model | `gold_cases` (232) Acc / F1 | API Replay (1,342) Acc / F1 | Real `test` (10.4k) Acc / F1 | Auto Cov @ Prec (`test`) | Latency p50 (`gold` / multi-turn) | ONNX / Bundle Size |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: |
| Remote Decision API (JEV-class) | — | **93.3% / 92.2%** | — | — | — / 195.0 ms | remote |
| `tfidf-logreg` | 62.9% / 65.5% | 79.2% / 77.9% | 86.0% / 82.0% | 74.5% @ 94.3% | 1.0 ms | 33.7 MB |
| `bertimbau-base` (v1, real-only) | 76.3% / 79.0% | 88.5% / 87.2% | 90.7% / 88.5% | 88.0% @ 95.2% | 5.8 / 19.9 ms | 171.9 MB |
| `mmbert-small-v2` (real + playbook, Gather INT8) | 87.9% / 89.2% | **88.5% / 87.2%** | 90.6% / 88.2% | 87.7% @ 95.1% | **5.0 / 14.3 ms** | **135.0 MB** |
| **`bertimbau-base-v2` (real + playbook)** | **90.5% / 91.3%** | 88.2% / 86.8% | **90.7% / 88.6%** | **89.3% @ 94.9%** | **5.8 / 20.0 ms** | **171.9 MB** |

> **Impact of Playbook Distillation (`v1` → `v2`):** Adding ~1.5k zero-leakage synthetic examples distilled directly from routing playbook rules + 2x minority-class upsampling lifted `bertimbau-base` on `gold_cases` from **76.3% → 90.5% Acc (+14.2 pp)** and **79.0% → 91.3% Macro-F1 (+12.4 pp)**, while cutting calibration error (ECE) from `0.124` to `0.040`.

### Tier-1 Cascade (`bertimbau-base-v2` 171.9 MB) → Remote API Fallback

| Operating Mode | Acc | Macro-F1 | Resolved Locally (Tier 1) | Remote API Calls | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Remote API standalone | 93.29% | 92.24% | 0.0% | 100.0% | 202.7 ms |
| **Cascade `thr=0.80`** | **92.25%** | **91.32%** | **87.0%** | **13.0%** | **46.3 ms (4.4x faster)** |
| **Cascade `thr=0.90`** | **93.07%** | **92.13%** | **78.3%** | **21.7%** | **63.6 ms (3.2x faster)** |
| **Cascade `thr=0.95`** | **93.74%** | **92.82%** | **67.1%** | **32.9%** | **89.3 ms (beats standalone API!)** |

---

## Which Model Should You Choose?

- **Recommended default → `bertimbau-base`:**
  - Highest PT-BR quality overall (**90.5% Acc / 91.3% F1** on gold cases and **88.6% F1** on 10.4k real multi-turn tests).
  - Highest INT8 quantization stability (**97.4%–99.2%** FP32↔INT8 agreement).
  - Compact bundle (**171.9 MB**) fitting comfortably inside `<= 500 MB` Docker images (`454 MB` Python / `484 MB` Node).
  - Strongest Cascade ROI (**matches remote API within 0.1 pp at `thr=0.90` cutting 78% of remote calls**, and **beats the standalone remote API at `thr=0.95` cutting 67% of calls**).
- **When to prefer `mmbert-small` (with `--quantize-embeddings`):**
  - When absolute **lowest CPU latency** (`5–14 ms`), **long conversation contexts (> 512 up to 8,192 tokens)**, or heavy **multilingual / English technical vocabulary** are top priority.

---

## Why Encoders Excel at Decision Routing (The Theory Behind It)

Many teams treat an "LLM" as a monolithic black box, yet modern LLMs are actually a **stack of techniques built specifically for open-ended text generation** (decoder-only Transformer architecture, causal left-to-right masking, next-token pre-training, instruction tuning, RLHF, and autoregressive token-by-token KV-cache decoding).

For **closed-set $K$-class decision routing**, you do **not** need open-ended text generation — you need **fast discriminative comprehension and well-calibrated probabilities**.

<p align="center">
  <img src="docs/assets/encoder-vs-decoder.svg" width="100%" alt="Bidirectional Encoder vs Decoder LLM for Decision Routing" />
</p>

The 5 engineering pillars that enable a ~110M Encoder to hit ~90%+ accuracy in **5–20 ms on CPU**:

1. **Bidirectional Attention in 1 Forward Pass (Encoder vs. Decoder):**
   In a decoder-only LLM, each token can only attend to earlier tokens (*causal mask*), and outputs require multiple sequential decoding steps. In a **bidirectional encoder** (BERT / ModernBERT), every token attends to every other token simultaneously (crucial for negation traps like *"não quero cancelar meu ingresso, só quero transferir"*) and a single linear classification head outputs all $K$ logits in **one forward pass**.
2. **Full Fine-Tuning in Tier 1 vs. PEFT / LoRA in Tier 2:**
   On compact encoders (110M–140M params), we run **Full Fine-Tuning** instead of PEFT/LoRA: the entire model fits easily inside 6 GB VRAM (~3.6 GB peak in FP32), updates 100% of weights with zero low-rank bottleneck, and exports a clean ONNX graph with no adapter-merging step. **PEFT / QLoRA** shines as parameter count grows (e.g., **Phase 2 with `Qwen3.5-0.8B`** or larger decoders), where updating every weight becomes VRAM- or cost-prohibitive on entry-level GPUs.
3. **Playbook-to-Weights Distillation:**
   A remote LLM router must re-read ~15–20 KB of system instructions and class criteria on *every* API call. Distilling those rules into ~1–2k zero-leakage synthetic training examples compiles the playbook **directly into the neural weights** — eliminating prompt token overhead at inference time.
4. **Temperature Scaling Calibration + Margin Gating:**
   Deep neural networks are notoriously overconfident (outputting 99% softmax even on mistakes). Fitting a single scalar temperature $T > 0$ strictly on `val` by minimizing Negative Log-Likelihood — $\hat{p} = \text{softmax}(z / T)$ — preserves exact accuracy while turning raw logits into **trustworthy probabilities** (ECE `0.009–0.025`). Combining `confidence >= threshold` with `margin = p1 - p2 >= 0.15` reliably separates high-certainty local routes from `FALLBACK` cases.
5. **Dynamic INT8 Quantization (`MatMul`/`Gemm` + `Gather`):**
   Quantizing FP32 weights (4 bytes) to INT8 (1 byte) cuts memory/disk footprint 3–4x and accelerates matrix multiplications via CPU vector instructions (AVX2/VNNI) at `97–99%` agreement. For huge-vocabulary encoders (like `mmbert-small`'s 256K tokens), also quantizing embedding lookups (`Gather INT8` via `--quantize-embeddings`) shrinks the ONNX file from `416 MB → 135 MB` while maintaining `99.1%` agreement.

---

## CPU Chat POC Lab (Docker Compose <= 500 MB)

The repository includes a zero-CDN, 100% offline **Chat POC web interface** ([runtime/ui/index.html](runtime/ui/index.html)) served directly by both the Python (`:8000`) and Node/TypeScript (`:8080`) containers:
- Switch between **Multi-turn (`POST /v1/route`)** and **Direct single-turn (`POST /v1/decide`)**
- Automatically tracks `current_context` and the last 4 `recent_turns`
- Displays chosen context (or `FALLBACK`), calibrated confidence, margin, top-4 probabilities, and real CPU latency (ms)
- Live sidebar controls to tune `confidence_threshold`, override `current_context`, or reset the session

```bash
# Python FastAPI + Chat POC at http://localhost:8000
make poc BUNDLE=artifacts/bertimbau-base/bundle

# Python (:8000) + Node/TypeScript (:8080) together
make poc-all BUNDLE=artifacts/bertimbau-base/bundle

# Stop containers
make poc-down
```

| Stack | Docker Image | Total Image Size (OS + Runtime + ONNX INT8 + UI) | Live CPU Latency |
| :--- | :--- | :---: | :---: |
| Python 3.12 + FastAPI + `onnxruntime` | `decision-router-py:latest` | **454 MB** (`<= 500 MB`) | **7–15 ms** |
| Node 22 + TS + `onnxruntime-node` | `decision-router-node:latest` | **484 MB** (`<= 500 MB`) | **7–15 ms** |

---

## Pipeline, Date-Versioned Private Data & Hardware Notes

```mermaid
flowchart LR
    S1["1. Init & Hygiene<br/>lab_cli.py init / prepare"] --> S2["2. Baseline<br/>TF-IDF + LogReg"]
    S2 --> S3["3. Fine-Tuning<br/>train_encoder.py"]
    S3 --> S4["4. Calibration (val)<br/>Temperature Scaling"]
    S4 --> S5["5. ONNX INT8 Export<br/>Parity & CPU Latency"]
    S5 --> S6["6. Docker Chat POC<br/>lab_cli.py serve"]
    S6 -. "Fallback JSONL" .-> S7["7. Flywheel Update<br/>lab_cli.py update"]
    S7 -. "New YYYY-MM-DD run" .-> S3
```

- **Full JSONL schemas (single-turn, multi-turn, `gold_cases`, playbook synthetics) & date-versioned private local workspace guide (`data/real/YYYY-MM-DD_<domain>/`, 100% git-ignored):** 👉 **[docs/DATASET_AND_TRAINING_GUIDE.md](docs/DATASET_AND_TRAINING_GUIDE.md)**
- **Deterministic Git Privacy Gates (`pre-commit` & `pre-push`):** `make setup` (or `make install-hooks`) enables `.githooks/pre-commit` and `.githooks/pre-push` (`src/git_guard.py`), which hard-block `data/real/`, `artifacts/`, `results/`, model weights, oversized files, API keys/PII, and personal paths even against `git add -f`. You can also add a git-ignored `.private-denylist` file (one case-insensitive regex per line) to deterministically block private client/project names locally without storing them in Git.
- **GPU Hardware Note (GTX 16xx vs. Tensor Core GPUs):** On **GTX 1660 SUPER / GTX 16xx (Turing SM 7.5 without Tensor Cores)** under PyTorch CUDA 12.6, `--no-fp16` (pure FP32) is **4.5–5.6x faster** than FP16 at the exact same VRAM — `lab_cli.py` auto-detects this and enables `--no-fp16` automatically. On Tensor Core GPUs (RTX / T4 / L4), FP16 runs natively at full speed.

---

## References & Papers

- **Transformers:** Vaswani et al. (2017), *Attention Is All You Need*, NeurIPS 2017 — [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- **BERT (Bidirectional Encoders):** Devlin et al. (2019), *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*, NAACL 2019 — [arXiv:1810.04805](https://arxiv.org/abs/1810.04805)
- **BERTimbau (PT-BR):** Souza, Nogueira & Lotufo (2020), *BERTimbau: Pretrained BERT Models for Brazilian Portuguese*, BRACIS 2020 — [Springer Chapter](https://link.springer.com/chapter/10.1007/978-3-030-61377-8_28)
- **ModernBERT:** Warner et al. (2024), *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference* — [arXiv:2412.13663](https://arxiv.org/abs/2412.13663)
- **mmBERT:** Marone et al. (2025), *mmBERT: A Modern Multilingual Encoder with Annealed Language Learning*, JHU CLSP — [arXiv:2509.06888](https://arxiv.org/abs/2509.06888)
- **EuroBERT:** Boizard et al. (2025), *EuroBERT: Scaling Multilingual Encoders for European Languages* — [arXiv:2503.05500](https://arxiv.org/abs/2503.05500)
- **Calibration & Temperature Scaling:** Guo, Pleiss, Sun & Weinberger (2017), *On Calibration of Modern Neural Networks*, ICML 2017 — [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)
- **Knowledge Distillation:** Hinton, Vinyals & Dean (2015), *Distilling the Knowledge in a Neural Network* — [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)
- **PEFT / LoRA (Phase 2 — Tier-2 Decoder):** Hu et al. (2022), *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022 — [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)

---

## License

This project is licensed under the [MIT License](LICENSE).
