# Dataset, Training, Evaluation & Local Versioning Guide (Domain-Agnostic)

This guide explains how to structure your private datasets (single-turn or multi-turn conversations), create a hand-crafted `gold_cases` evaluation suite, optionally distill playbook rules into zero-leakage synthetic examples, run the end-to-end training & ONNX INT8 export pipeline, and organize date-versioned local runs **without ever leaking private data into Git**.

---

## 1. Date-Versioned Local Workspace (100% Private / Git-Ignored)

`data/real/`, `artifacts/`, and `results/` are all listed in `.gitignore`. Use a `YYYY-MM-DD_<domain>` prefix for every training or retraining cycle so you can compare versions side-by-side and roll back trivially:

```text
decision-model-lab/
├── data/
│   ├── sample_ptbr/                         # Public sample (Events & Ticketing SAC, committed)
│   └── real/                                # GIT-IGNORED (private & local only)
│       ├── 2026-12-12_support_v1/
│       │   ├── raw/
│       │   │   ├── turns.jsonl              # Exported historical interactions
│       │   │   ├── gold_cases.jsonl         # Hand-crafted gold evaluation suite
│       │   │   └── playbook.md              # (Optional) Active routing rules/criteria
│       │   └── split/                       # Output of prepare_jev_dataset.py / prepare_data.py
│       │       ├── train.jsonl
│       │       ├── val.jsonl
│       │       ├── test.jsonl
│       │       ├── jev_test.jsonl           # (Optional) Remote-API replay comparison slice
│       │       ├── gold_cases.jsonl
│       │       └── dataset_report.json
│       └── 2027-01-15_support_v2/           # Next flywheel cycle (lab_cli.py update)
├── artifacts/                               # GIT-IGNORED (checkpoints & ONNX bundles)
│   └── 2026-12-12_support_v1/
│       ├── tfidf-logreg/model.pkl
│       ├── bertimbau-base/
│       │   ├── checkpoint/                  # PyTorch training checkpoint
│       │   ├── model_fp32.onnx              # Intermediate FP32 export
│       │   └── bundle/                      # ONLY folder shipped to production / Docker!
│       │       ├── model_int8.onnx
│       │       ├── tokenizer.json
│       │       └── decision_meta.json
│       └── mmbert-small/bundle/
└── results/                                 # GIT-IGNORED (JSON benchmark reports)
    └── 2026-12-12_support_v1/
        ├── tfidf-logreg.json
        ├── bertimbau-base.json
        └── jev_suite_comparison.json
```

---

## 2. JSONL Data Formats & Field Attributes

All files use **JSON Lines (`.jsonl`)** — one valid UTF-8 JSON object per line.

### 2.1. Mode A — Single-Turn Classification (`src/prepare_data.py`)
Best when the user's message alone determines the route (e.g., ticket triage, email routing, single-message intent classification).

| Field | Type | Required | Description |
| :--- | :---: | :---: | :--- |
| `text` | `string` | Yes | User message in PT-BR (customizable via `--text-col`). |
| `label` | `string` | Yes | Target intent/class (customizable via `--label-col`). |
| `created_at` | `string` (ISO-8601) | Optional | Timestamp for chronological splitting via `--time-col` (prevents temporal leakage). |

Example (`raw/messages.jsonl` — illustrative Digital Events & Ticketing SAC domain):
```json
{"text": "ja paguei o pix do ingresso faz 2h e ainda consta como pendente", "label": "pagamento_pix_fatura", "created_at": "2026-12-01T14:22:00Z"}
{"text": "nao quero cancelar nao, so quero transferir pro nome da minha irma", "label": "transferencia_titularidade", "created_at": "2026-12-01T14:25:10Z"}
{"text": "qual a previsao do tempo em curitiba amanha?", "label": "OOD", "created_at": "2026-12-01T14:28:00Z"}
```
*(If your logs contain real Out-Of-Domain examples labeled `"OOD"` or `"fallback"`, pass `--ood-label OOD` to automatically generate `ood.jsonl`.)*

---

### 2.2. Mode B — Multi-Turn Context Router (`src/prepare_jev_dataset.py`)
Best for conversational assistants where short follow-ups (*"sim"*, *"no tamanho M"*, *"sexta às 15h"*) depend on the active context and recent dialogue history.

| Field | Type | Required | Description |
| :--- | :---: | :---: | :--- |
| `turn_id` | `string` | Recommended | Unique turn identifier (useful for tracing/observability joins). |
| `session_id` | `string` | **Yes** | Session hash. `train/val/test` splitting is strictly **session-disjoint** (zero conversation leakage). |
| `ts` | `string` (UTC) | Recommended | UTC timestamp (`YYYY-MM-DD HH:MM:SS`). Enables `--cutoff-utc` when new classes were launched mid-window. |
| `message` | `string` | **Yes** | Latest customer message. |
| `current_context` | `string \| null` | **Yes** | Active context prior to routing (`null`/empty defaults to `"general"`). |
| `recent_turns` | `array<{role, text}>` | **Yes** | Up to the 4 most recent prior turns (`role`: `"customer"` or `"assistant"`). Empty list `[]` on turn 1. |
| `expected` | `string` | **Yes** | Ground-truth target context for this turn. |
| `split` | `"train" \| "val" \| "test"` | Optional | Pre-assigned session split. If omitted, deterministically hashed 80/10/10 by `session_id`. |
| `jev_sample` | `boolean` | Optional | `true` on `val`/`test` rows replayed against a remote decision API for head-to-head comparison. |
| `jev_context` | `string \| null` | Optional | Context predicted by the remote API replay. |
| `jev_confidence` | `float \| null` | Optional | Confidence score returned by the remote API (`0.0`–`1.0`). |
| `jev_margin` | `float \| null` | Optional | Top-1 minus top-2 probability margin (`0.0`–`1.0`). |
| `jev_ms` | `int \| null` | Optional | Measured remote API latency in ms (used for Cascade latency simulation). |

Example (`raw/turns.jsonl`):
```json
{
  "turn_id": "t_001",
  "session_id": "sess_a91f02",
  "ts": "2026-12-05 18:10:00",
  "message": "e tem como parcelar no cartao?",
  "current_context": "duvida_evento_regras",
  "recent_turns": [
    {"role": "customer", "text": "qual a diferenca entre o passe pista e o vip?"},
    {"role": "assistant", "text": "O passe VIP inclui entrada antecipada e acesso ao lounge."}
  ],
  "expected": "pagamento_pix_fatura",
  "split": "test",
  "jev_sample": true,
  "jev_context": "pagamento_pix_fatura",
  "jev_confidence": 0.91,
  "jev_margin": 0.84,
  "jev_ms": 192
}
```

#### Deterministic Multi-Turn Serialization (Training ↔ Production Contract)
`src/prepare_jev_dataset.py`, `runtime/python/router_format.py`, and `runtime/node/src/routerFormat.ts` apply the **exact same idempotent PII mask** (`<email>`, `<cpf>`, `<tel>`, `<cep>`, `<num>`) and put the **highest-priority signal first** so truncation at `max_length=256` never drops the latest message or active context:

```text
contexto_atual: duvida_evento_regras
mensagem: e tem como parcelar no cartao?
historico: cliente: qual a diferenca entre o passe pista e o vip? | assistente: O passe VIP inclui entrada antecipada e acesso ao lounge.
```

---

### 2.3. Hand-Crafted Gold Evaluation Suite (`raw/gold_cases.jsonl`)
Production logs often contain label noise (hardcoded session locks, legacy routing versions, fallback timeouts). Keep a small, curated suite (**150–300 cases**) covering boundary rules, negation traps, domain jargon, and context switches.

| Field | Type | Required | Description |
| :--- | :---: | :---: | :--- |
| `id` | `string` | Yes | Unique test case ID (e.g., `"transf-001"`). |
| `message` | `string` | Yes | Test customer message. |
| `current_context` | `string \| null` | Yes | Prior active context (`null` = `"general"`). |
| `recent_turns` | `array<{role, text}>` | Yes | Short prior turns (`[]` for turn 1). |
| `expected` | `string` | Yes | Unambiguous expected context under the latest policy. |
| `note` | `string` | Optional | Short note describing the rule/edge case tested. |

Example (`raw/gold_cases.jsonl`):
```json
{"id": "transf-001", "current_context": "cancelamento_reembolso", "recent_turns": [], "message": "nao quero cancelar meu ingresso nao, so quero transferir pro nome da minha irma", "expected": "transferencia_titularidade", "note": "negation trap"}
{"id": "reagend-002", "current_context": "reagendamento_sessao", "recent_turns": [{"role": "customer", "text": "quero remarcar minha sessao do workshop"}, {"role": "assistant", "text": "Temos vaga quinta as 10h ou sexta as 15h. Qual prefere?"}], "message": "sexta as 15h fica perfeito", "expected": "reagendamento_sessao", "note": "short follow-up"}
```

> **Zero-Leakage Rule:** Never copy or reuse messages from `gold_cases.jsonl`, `val.jsonl`, or `test.jsonl` in synthetic data or training sets. `lab_cli.py update` automatically blocks normalized-text collisions against all held-out splits.

---

### 2.4. Playbook-to-Weights Synthetic Distillation (Optional — Big Boost on `gold_cases`)
When a remote API relies on a long system prompt with domain jargon and edge-case tie-breakers rarely seen in organic traffic, generate **~1,000–2,000 synthetic examples** (2–3% of train volume) strictly from the playbook and add them **only to `train.jsonl`** (leaving `val`, `test`, and `gold_cases` untouched):
1. Enumerate every boundary rule, disambiguation trap, and rare jargon cluster in your active playbook.
2. Generate natural PT-BR colloquial variations (with/without accents, varied `current_context`, short follow-ups).
3. Programmatically reject any example whose normalized text matches `val.jsonl`, `test.jsonl`, or `gold_cases.jsonl`.
4. For severely underrepresented classes (< 3% of train), apply gentle 2x real-row upsampling via `--upsample-label <class>:2`.

---

## 3. End-to-End Training & Retraining Workflow

```mermaid
flowchart TD
    A["Private Raw Export<br/>data/real/YYYY-MM-DD_domain/raw/"] --> B["Step 1: EDA & Hygiene<br/>Check class launch dates · template bursts · nulls"]
    B --> C["Step 2: Prepare Splits<br/>prepare_jev_dataset.py (or prepare_data.py)<br/>Verify session_leakage = 0"]
    C --> D["Step 3: Linear Baseline<br/>train_baseline.py (TF-IDF + LogReg)"]
    D --> E["Step 4: Neural Fine-Tuning<br/>train_encoder.py (bertimbau-base / mmbert-small)<br/>Best checkpoint by val_macro_f1"]
    E --> F["Step 5: Strict Val Calibration<br/>Temperature Scaling (NLL) + threshold grid<br/>Writes decision_meta.json"]
    F --> G["Step 6: ONNX INT8 Export & Parity<br/>export_onnx.py (+ --quantize-embeddings for mmBERT)<br/>Verify agreement >= 95% · CPU p50/p95 · <= 500 MB"]
    G --> H["Step 7: Head-to-Head & Cascade Eval<br/>eval_jev_suite.py<br/>test · test_organic · remote replay · gold_cases"]
    H --> I{"Meets quality gates?"}
    I -- "No (clustered errors)" --> J["Error Analysis → Playbook Synthetics<br/>or Cutoff / Upsampling adjustment"]
    J --> E
    I -- "Yes" --> K["Step 8: Docker Build <= 500 MB<br/>& Live CPU Chat POC Verification"]
```

---

## 4. Practical CLI Walkthrough

The fastest way is via the unified CLI (`src/lab_cli.py`):

```bash
# 1. Initialize a private dated workspace
.venv/bin/python src/lab_cli.py init --name my_domain
# Copy your raw turns.jsonl (and optional gold_cases.jsonl) into data/real/YYYY-MM-DD_my_domain/raw/

# 2. Train end-to-end (auto-enables --no-fp16 on GTX 16xx GPUs!)
.venv/bin/python src/lab_cli.py train \
  --run 2026-12-12_my_domain \
  --mode multiturn \
  --model bertimbau-base \
  --epochs 3 --batch-size 8 --grad-accum 4 --max-length 256

# Optional: also train mmbert-small with Gather INT8 (~135 MB ONNX, 5–14 ms CPU)
.venv/bin/python src/lab_cli.py train \
  --run 2026-12-12_my_domain \
  --mode multiturn \
  --model mmbert-small \
  --quantize-embeddings \
  --skip-prepare --skip-baseline

# 3. Launch the CPU Chat POC in Docker Compose (http://localhost:8000)
.venv/bin/python src/lab_cli.py serve \
  --bundle artifacts/2026-12-12_my_domain/bertimbau-base/bundle \
  --stack py

# 4. Data Flywheel update (merges labeled fallbacks + optional playbook synthetics with zero leakage)
.venv/bin/python src/lab_cli.py update \
  --base-run 2026-12-12_my_domain \
  --out-run 2027-01-15_my_domain_v2 \
  --new-data data/real/2027-01-15_my_domain_v2/raw/fallbacks_labeled.jsonl \
  --synth data/real/2027-01-15_my_domain_v2/raw/playbook_synth.jsonl \
  --upsample-label minority_class:2 \
  --model bertimbau-base
```

---

## 5. Pre-Commit Privacy Checklist
Before any `git commit` or `git push`:
- [ ] `git status` shows zero files from `data/real/`, `artifacts/`, `results/`, `.venv/`, or `node_modules/`.
- [ ] Zero customer names, PII, internal cloud project IDs, or personal paths (`/home/...`, `/Users/...`) in tracked files.
- [ ] `.venv/bin/python -m py_compile src/*.py runtime/python/*.py` passes cleanly.
- [ ] `cd runtime/node && npm run build` passes `tsc` with zero errors.
