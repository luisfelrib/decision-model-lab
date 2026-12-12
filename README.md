# decision-model-lab

**Laboratório agnóstico de domínio para treinar, calibrar, quantizar (**ONNX INT8**) e embarcar modelos determinísticos de decisão/roteamento em PT-BR diretamente na sua API Docker (**<= 500 MB** na imagem final, **zero PyTorch em produção**, **~5–20 ms em CPU**).**

> **Propósito:** Eliminar a dependência de chamadas remotas de LLM ou APIs externas de decisão a cada mensagem (que adicionam ~200–1.500 ms de latência, custo variável e risco de queda), substituindo-as por um **Tier-1 local determinístico em CPU** + **FALLBACK calibrado** + **Data Flywheel privado versionado por data**.

---

## Quick Start

Você pode operar este laboratório de **duas formas**: direto no terminal (CLI) ou simplesmente conversando com um agente de IA (as Agent Skills do repo já guiam todo o fluxo).

### Caminho A — Via CLI / Terminal (Dataset Público de Exemplo — SAC de Eventos & Ingressos)

```bash
# 1. Ambiente virtual Python 3.12+
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Gerar dataset público PT-BR de exemplo (8 intenções + 40 OOD)
make data

# 3. Rodar baseline linear (TF-IDF + LogReg) e treinar/exportar BERTimbau ONNX INT8
make baseline
.venv/bin/python scripts/train_encoder.py --model bertimbau-base --data-dir data/sample_ptbr --no-fp16
.venv/bin/python scripts/export_onnx.py --run-name bertimbau-base --data-dir data/sample_ptbr

# 4. Subir a interface de Chat POC em CPU (http://localhost:8000)
MODEL_BUNDLE=artifacts/bertimbau-base/bundle docker compose up --build
```

Para seus **próprios dados privados** (versionados por data e git-ignored):
```bash
# Criar workspace privado datado (data/real/YYYY-MM-DD_<dominio>/)
.venv/bin/python scripts/lab_cli.py init --name meu_dominio

# Treinar do zero (prepara splits + TF-IDF + encoder + calibra + ONNX INT8)
.venv/bin/python scripts/lab_cli.py train --run 2026-12-12_meu_dominio --mode multiturn --model bertimbau-base

# Expandir/atualizar com novos dados, fallbacks rotulados ou sintético (zero vazamento) + comparar antes/depois
.venv/bin/python scripts/lab_cli.py update \
  --base-run 2026-12-12_meu_dominio \
  --out-run 2027-01-15_meu_dominio_v2 \
  --new-data data/real/2027-01-15_meu_dominio_v2/raw/fallbacks_rotulados.jsonl

# Listar workspaces/bundles locais e subir Chat POC
.venv/bin/python scripts/lab_cli.py list
.venv/bin/python scripts/lab_cli.py serve --bundle artifacts/2026-12-12_meu_dominio/bertimbau-base/bundle --stack py
```

### Caminho B — Falando direto com a IA (Agent Skills)

Este repositório inclui **Agent Skills** em `.agents/skills/` (compatíveis com **Antigravity**, **Claude Code**, **Codex** e **Cursor**) + [AGENTS.md](AGENTS.md). Basta abrir o repo e pedir em linguagem natural:
- **Treinar um novo modelo:** *"Quero treinar um novo modelo de decisão com os dados que baixei em `~/Downloads/meu_export.zip`"* → o agente ativa automaticamente [`.agents/skills/train-decision-model/SKILL.md`](.agents/skills/train-decision-model/SKILL.md) (faz EDA, checa drift/templates, prepara splits, treina, calibra, valida `<= 500 MB` e sobe o Chat POC).
- **Atualizar/expandir um modelo existente:** *"Quero corrigir esses erros / atualizar o modelo com os fallbacks dessa semana"* → o agente ativa [`.agents/skills/update-decision-model/SKILL.md`](.agents/skills/update-decision-model/SKILL.md) (analisa confusões, destila regras em sintético zero-vazamento, retreina numa pasta datada nova e mostra o comparativo antes vs. depois).

---

## Sumário de Acesso Rápido

- [Arquitetura em Produção (Tier 1 + Fallback + Flywheel)](#arquitetura-em-produção-tier-1--fallback--flywheel)
- [Modelos Base Testados](#modelos-base-testados)
- [Comparativos de Benchmark (Público, Real Multi-Turno e Cascata)](#comparativos-de-benchmark)
- [Qual Modelo Escolher?](#qual-modelo-escolher)
- [Por que Encoders Performam Tão Bem? (Teoria: Encoder vs. Decoder, Calibração e INT8)](#por-que-encoders-performam-tão-bem-a-teoria-por-trás)
- [Lab de Chat POC em CPU (Docker Compose <= 500 MB)](#lab-de-chat-poc-em-cpu-docker-compose--500-mb)
- [Pipeline, Dados Privados por Data e Hardware](#pipeline-dados-privados-por-data-e-hardware)
- [Referências & Papers](#referências--papers)

---

## Arquitetura em Produção (Tier 1 + Fallback + Flywheel)

![Arquitetura Tier-1 ONNX INT8 com Fallback e Data Flywheel](docs/assets/architecture-flywheel.svg)

1. **75–90% das mensagens comuns** são resolvidas localmente dentro do container da API em **~5–20 ms em CPU** (zero rede, zero custo por token).
2. **Casos ambíguos ou fora de domínio (`OOD`)** ficam abaixo do `confidence_threshold` ou `margin_threshold`, retornam `FALLBACK`, seguem para uma API remota / LLM Tier-2 / humano e são salvos em JSONL (`FALLBACK_LOG_PATH`).
3. **Data Flywheel:** os fallbacks acumulados são rotulados e incorporados numa nova pasta datada (`lab_cli.py update`), evoluindo o modelo de forma controlada e auditável.

---

## Modelos Base Testados

Todos os encoders compartilham o **mesmo contrato ONNX uniforme** `(input_ids, attention_mask) -> logits`, permitindo trocar o modelo em Python ou Node/TypeScript sem mudar uma linha de código de inferência.

- **`bertimbau-base` (`neuralmind/bert-base-portuguese-cased`) — Recomendado (Padrão Tier 1):** Encoder BERT pré-treinado nativamente em português brasileiro (~110M params, vocabulário 30K PT-BR). Excelente compreensão de português coloquial, abreviações e negações; encolhe naturalmente para **171,9 MB** em ONNX INT8 com a maior estabilidade pós-quantização (**97,4%–99,2%** de paridade FP32↔INT8).
- **`mmbert-small` (`jhu-clsp/mmBERT-small`) — Alternativa Ultra-Rápida / Multilíngue / 8K:** Encoder ModernBERT multilíngue (140M params totais, apenas **42M fora dos embeddings**, contexto nativo de **8.192 tokens**, vocabulário 256K). Mais rápido em CPU (**5–14 ms**) e excelente calibração (**ECE até 0,009**). Com `--quantize-embeddings` (`Gather INT8`), o ONNX cai **3,1x de `416,3 MB` para `135,0 MB`** mantendo `99,1%` de concordância.
- **`eurobert-210m` (`EuroBERT/EuroBERT-210m`):** Encoder europeu/multilíngue moderno (210M params, RoPE + GQA, 8K contexto, vocabulário 128K). Boa acurácia inicial (`92,3%` Macro-F1), porém mais pesado (`501,3 MB` sem quantizar embeddings), mais lento em CPU (~9–11 ms em textos curtos), menor estabilidade INT8 (`92,1%`) e maior uso de VRAM (`4,1 GB`).
- **`tfidf-logreg` (`scikit-learn` word + char n-grams + Logistic Regression):** Baseline linear ultraleve (`0,7–34 MB`, **< 1 ms** CPU). Ótima régua inicial, mas sofre fortemente em conversas multi-turno, negações (*"não quero cancelar meu ingresso, só quero transferir"*) e nuances semânticas.
- **`Qwen3.5-0.8B` (Fase 2 — Planejado):** Pequeno modelo decoder via Unsloth `FastDecisionModel` (~500 MB Q4) planejado como **Tier-2 local** para substituir o fallback remoto nos 10–25% de casos ambíguos ou decisões multi-campo.

---

## Comparativos de Benchmark

### Rodada 1 — Suite Pública Reprodutível (`data/sample_ptbr/`, 8 intenções + 40 OOD)
*Splits disjuntos por template (`1.136 train / 189 val / 189 test + 40 OOD`), calibrados estritamente no `val` e avaliados no `test` (GTX 1660 SUPER 6 GB + CPU INT8).*

| Modelo | Macro-F1 (IC 95%) | Acc | ECE (cal) | Auto Cov @ Prec | OOD Rej (`thr80`) | Paridade INT8 | CPU p50 / p95 | Bundle | Treino | Pico VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| **`bertimbau-base`** | **92,5%** (88,5–95,7) | 92,1% | 0,045 | 99% @ 92,0% *(92% @ 97,7% thr90)* | 52% | **97,4%** | 6,9 / 8,2 ms | **171,9 MB** | 233s* | **2,1 GB** |
| `mmbert-small` | **93,4%** (89,7–96,6) | 93,7% | **0,028** | **91% @ 98,3%** *(86% @ 100% thr80)* | 52% | 94,2% | **5,2 / 6,1 ms** | 449,1 MB** | **121s** | 2,7 GB |
| `eurobert-210m` | 92,3% (88,1–96,0) | 92,6% | 0,041 | 92% @ 96,0% | 50% | 92,1% | 9,3 / 11,0 ms | 501,3 MB | 318s | 4,1 GB |
| `tfidf-logreg` | 97,3% (95,0–99,5) | 97,4% | 0,048 | 99% @ 97,3% | 78% | — | 0,9 / 1,6 ms | 0,7 MB | 1s | CPU |

*\*Com `--no-fp16` (FP32 puro em GTX 16xx), o `bertimbau-base` no dataset público de SAC de Eventos (`data/sample_ptbr/`) treina em apenas **44,7s** atingindo **95,2% Macro-F1** e **100,0% de paridade INT8**.*
*\*\*`mmbert-small` encolhe para `135,0 MB` (ONNX) usando `--quantize-embeddings` (`Gather INT8`).*

### Rodada 2 — Benchmark Real Multi-Turno Anonimizado (8 classes, ~70k treino / 10,4k teste / 232 Gold)
*Avaliado em produção `batch=1` (CPU ONNX INT8) sobre logs reais multi-turno (splits disjuntos por `session_id`), amostra balanceada de `1.342` turnos com replay de API remota de decisão (classe JEV, ~195 ms p50) e `232` casos de ouro escritos à mão (`gold_cases`, zero vazamento).*

| Modelo | `gold_cases` (232) Acc / F1 | Replay API (1.342) Acc / F1 | `test` Real (10,4k) Acc / F1 | Auto Cov @ Prec (`test`) | Latência p50 (`gold` / multi-turno) | Tamanho ONNX / Bundle |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: |
| API Remota (classe JEV) | — | **93,3% / 92,2%** | — | — | — / 195,0 ms | remoto |
| `tfidf-logreg` | 62,9% / 65,5% | 79,2% / 77,9% | 86,0% / 82,0% | 74,5% @ 94,3% | 1,0 ms | 33,7 MB |
| `bertimbau-base` (v1, só real) | 76,3% / 79,0% | 88,5% / 87,2% | 90,7% / 88,5% | 88,0% @ 95,2% | 5,8 / 19,9 ms | 171,9 MB |
| `mmbert-small-v2` (real + playbook, Gather INT8) | 87,9% / 89,2% | **88,5% / 87,2%** | 90,6% / 88,2% | 87,7% @ 95,1% | **5,0 / 14,3 ms** | **135,0 MB** |
| **`bertimbau-base-v2` (real + playbook)** | **90,5% / 91,3%** | 88,2% / 86,8% | **90,7% / 88,6%** | **89,3% @ 94,9%** | **5,8 / 20,0 ms** | **171,9 MB** |

> **Impacto da Destilação de Playbook (`v1` → `v2`):** Adicionar ~1,5k exemplos sintéticos (zero vazamento) destilados diretamente das regras do playbook + upsampling 2x da classe minoritária elevou o `bertimbau-base` nos `gold_cases` de **76,3% → 90,5% Acc (+14,2 pp)** e **79,0% → 91,3% Macro-F1 (+12,4 pp)**, reduzindo o ECE de `0,124` para `0,040`.

### Cascata Tier 1 (`bertimbau-base-v2` 171,9 MB) → Fallback (API Remota)

| Modo de Operação | Acc | Macro-F1 | Resolvido Local (Tier 1) | Chamadas API Remota | Latência Média |
| :--- | :---: | :---: | :---: | :---: | :---: |
| API Remota standalone | 93,29% | 92,24% | 0,0% | 100,0% | 202,7 ms |
| **Cascata `thr=0,80`** | **92,25%** | **91,32%** | **87,0%** | **13,0%** | **46,3 ms (4,4x mais rápido)** |
| **Cascata `thr=0,90`** | **93,07%** | **92,13%** | **78,3%** | **21,7%** | **63,6 ms (3,2x mais rápido)** |
| **Cascata `thr=0,95`** | **93,74%** | **92,82%** | **67,1%** | **32,9%** | **89,3 ms (supera a API sozinha!)** |

---

## Qual Modelo Escolher?

- **Escolha padrão recomendada → `bertimbau-base`:**
  - Maior qualidade em PT-BR (**90,5% Acc / 91,3% F1** em casos de ouro e **88,6% F1** no teste multi-turno).
  - Melhor estabilidade pós-quantização INT8 (**97,4%–99,2%** de concordância FP32↔INT8).
  - Bundle enxuto (**171,9 MB**) que fecha em imagens Docker **<= 500 MB** (`454 MB` Python / `484 MB` Node).
  - Melhor ROI na cascata contra API remota (**empata em `thr=0,90` cortando 78% das chamadas** e **supera a API sozinha em `thr=0,95` cortando 67% das chamadas**).
- **Quando preferir `mmbert-small` (com `--quantize-embeddings`):**
  - Quando a prioridade for **menor latência absoluta em CPU** (`5–14 ms`), **contextos longos (> 512 até 8.192 tokens)** ou alto volume de **vocabulário técnico multilíngue / inglês**.

---

## Por que Encoders Performam Tão Bem? (A Teoria por Trás)

Muita gente enxerga um "LLM" como uma caixa-preta monolítica, mas LLMs modernos são na verdade uma **junção de técnicas especializadas para geração aberta de texto** (arquitetura Transformer *decoder-only*, atenção causal unidirecional, pré-treino prevendo o próximo token, *instruction tuning*, RLHF e *decoding* token a token com KV-cache).

Para **tomar uma decisão fechada entre $K$ classes** (rotear intenção, triar chamado, classificar contexto), você **não precisa gerar texto** — você precisa de **compreensão discriminativa rápida e probabilidades bem calibradas**.

![Encoder Bidirecional vs LLM Decoder para Modelos de Decisão](docs/assets/encoder-vs-decoder.svg)

Os 5 pilares técnicos que fazem um Encoder de ~110M parâmetros entregar ~90%+ em **5–20 ms na CPU**:

1. **Atenção Bidirecional em 1 Único Forward Pass (Encoder vs. Decoder):**
   Num Transformer *decoder-only*, cada token só enxerga os tokens anteriores (*máscara causal*) e a resposta sai em múltiplos passos de geração (*autoregressivo*). Num **Encoder bidirecional** (BERT / ModernBERT), todas as palavras da frase se enxergam simultaneamente (crucial para negações como *"não quero cancelar, só quero transferir"*) e uma cabeça linear projeta a representação final diretamente nos $K$ logits em **uma única passada**.
2. **Full Fine-Tuning no Tier 1 vs. PEFT / LoRA no Tier 2:**
   Em encoders compactos (110M–140M parâmetros), fazemos **Full Fine-Tuning** em vez de PEFT/LoRA: o modelo inteiro cabe com folga em 6 GB de VRAM (~3,6 GB de pico em FP32), atualiza 100% dos pesos sem a limitação de rank de um adaptador e exporta um grafo ONNX limpo sem etapa extra de merge. Já **PEFT / QLoRA** brilha quando o modelo cresce (ex.: **Fase 2 com `Qwen3.5-0.8B`** ou decoders maiores), onde treinar todos os pesos em GPUs de entrada ficaria caro ou limitado por VRAM.
3. **Destilação de Prompt em Pesos (Playbook Distillation):**
   Um roteador baseado em LLM/API precisa reprocessar ~15–20 KB de instruções e critérios a *cada* requisição. Ao destilar essas regras em ~1–2k exemplos sintéticos variados (zero vazamento) durante o fine-tuning, o conhecimento sai do prompt e é **compilado nos pesos neurais** — zerando o overhead de prompt em inferência.
4. **Calibração por Temperature Scaling + Margin Gating:**
   Redes neurais profundas tendem a ser *overconfident* (dão 99% de softmax mesmo quando erram). Ajustando um único parâmetro escalar $T > 0$ no conjunto de validação (`val`) minimizando a Negative Log-Likelihood — $\hat{p} = \text{softmax}(z / T)$ — preservamos exatamente a acurácia do modelo enquanto transformamos a saída em **probabilidade confiável** (ECE `0,009–0,025`). Somando `confidence >= threshold` e `margin = p1 - p2 >= 0,15`, o sistema sabe exatamente quando decidir localmente e quando delegar ao `FALLBACK`.
5. **Quantização Dinâmica INT8 (`MatMul`/`Gemm` + `Gather`):**
   Converter matrizes de peso de `FP32` (4 bytes) para `INT8` (1 byte) reduz ~3–4x o consumo de RAM/disco e acelera a multiplicação de matrizes em instruções vetoriais de CPU (AVX2/VNNI) com perda mínima (`97–99%` de concordância). Em encoders de vocabulário gigante (como o `mmbert-small` de 256K tokens), quantizar também a tabela de embeddings (`Gather INT8` via `--quantize-embeddings`) encolhe o arquivo ONNX de `416 MB → 135 MB` mantendo `99,1%` de concordância.

---

## Lab de Chat POC em CPU (Docker Compose <= 500 MB)

O repositório inclui uma **interface web de Chat POC** (100% offline, em [runtime/ui/index.html](runtime/ui/index.html)) servida diretamente pelos containers Python (`:8000`) e Node/TypeScript (`:8080`):
- Alterna entre **Multi-turno (`POST /v1/route`)** e **Mensagem direta (`POST /v1/decide`)**
- Mantém `current_context` e os últimos 4 turnos (`recent_turns`) automaticamente
- Exibe o contexto escolhido (ou `FALLBACK`), confiança calibrada, margem, top-4 probabilidades e latência real em CPU (ms)
- Permite ajustar o `confidence_threshold` ao vivo na barra lateral

```bash
# Python FastAPI + Chat POC em http://localhost:8000
MODEL_BUNDLE=artifacts/bertimbau-base/bundle docker compose up --build

# Python (:8000) + Node/TypeScript (:8080) juntos
MODEL_BUNDLE=artifacts/bertimbau-base/bundle docker compose --profile node up --build
```

| Stack | Imagem Docker | Tamanho Total (OS + Runtime + ONNX INT8 + UI) | Latência CPU (ao vivo) |
| :--- | :--- | :---: | :---: |
| Python 3.12 + FastAPI + `onnxruntime` | `decision-router-py:latest` | **454 MB** (`<= 500 MB`) | **7–15 ms** |
| Node 22 + TS + `onnxruntime-node` | `decision-router-node:latest` | **484 MB** (`<= 500 MB`) | **7–15 ms** |

---

## Pipeline, Dados Privados por Data e Hardware

```mermaid
flowchart LR
    S1["1. Init & Higiene<br/>lab_cli.py init / prepare"] --> S2["2. Baseline<br/>TF-IDF + LogReg"]
    S2 --> S3["3. Fine-Tuning<br/>train_encoder.py"]
    S3 --> S4["4. Calibração (val)<br/>Temperature Scaling"]
    S4 --> S5["5. Export ONNX INT8<br/>Paridade & Latência"]
    S5 --> S6["6. Chat POC Docker<br/>lab_cli.py serve"]
    S6 -. "Fallbacks JSONL" .-> S7["7. Flywheel Update<br/>lab_cli.py update"]
    S7 -. "Nova data YYYY-MM-DD" .-> S3
```

- **Guia completo de schemas JSONL (turno único, multi-turno, `gold_cases`, sintético de playbook) e versionamento local por data (`data/real/YYYY-MM-DD_<dominio>/`, 100% git-ignored):** 👉 **[docs/DATASET_AND_TRAINING_GUIDE.md](docs/DATASET_AND_TRAINING_GUIDE.md)**
- **Nota de Hardware (GTX 16xx vs. Cloud):** Em GPUs **GTX 1660 SUPER / GTX 16xx (Turing SM 7.5 sem Tensor Cores)** sob CUDA 12.6, `--no-fp16` (FP32 puro) é **4,5–5,6x mais rápido** que FP16 usando a mesma VRAM — o `lab_cli.py` detecta isso automaticamente. Em GPUs com Tensor Cores (RTX / T4 / L4), FP16 roda nativamente em alta velocidade.

---

## Referências & Papers

- **Transformers:** Vaswani et al. (2017), *Attention Is All You Need*, NeurIPS 2017 — [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- **BERT (Encoders Bidirecionais):** Devlin et al. (2019), *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*, NAACL 2019 — [arXiv:1810.04805](https://arxiv.org/abs/1810.04805)
- **BERTimbau (PT-BR):** Souza, Nogueira & Lotufo (2020), *BERTimbau: Pretrained BERT Models for Brazilian Portuguese*, BRACIS 2020 — [Springer Chapter](https://link.springer.com/chapter/10.1007/978-3-030-61377-8_28)
- **ModernBERT:** Warner et al. (2024), *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference* — [arXiv:2412.13663](https://arxiv.org/abs/2412.13663)
- **mmBERT:** Marone et al. (2025), *mmBERT: A Modern Multilingual Encoder with Annealed Language Learning*, JHU CLSP — [arXiv:2509.06888](https://arxiv.org/abs/2509.06888)
- **EuroBERT:** Boizard et al. (2025), *EuroBERT: Scaling Multilingual Encoders for European Languages* — [arXiv:2503.05500](https://arxiv.org/abs/2503.05500)
- **Calibração & Temperature Scaling:** Guo, Pleiss, Sun & Weinberger (2017), *On Calibration of Modern Neural Networks*, ICML 2017 — [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)
- **Knowledge Distillation:** Hinton, Vinyals & Dean (2015), *Distilling the Knowledge in a Neural Network* — [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)
- **PEFT / LoRA (Fase 2 — Tier 2 Decoder):** Hu et al. (2022), *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022 — [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
