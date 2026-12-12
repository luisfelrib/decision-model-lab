# Guia de Dados, Treino, Avaliação e Versionamento Local (Agnóstico de Domínio)

Este guia documenta como estruturar seus próprios dados privados (turno único ou conversas multi-turno), criar uma suíte de ouro (`gold_cases`), destilar regras de playbook em exemplos sintéticos, rodar o pipeline completo de treino/calibração/ONNX INT8 e manter tudo organizado localmente por data **sem nunca vazar dados no Git**.

---

## 1. Estrutura de Pastas Local por Data (100% Privada / Git-Ignored)

As pastas `data/real/`, `artifacts/` e `results/` já estão listadas no `.gitignore`. Adote o prefixo `YYYY-MM-DD_<dominio>` em cada ciclo de treino ou atualização de regras para comparar versões lado a lado e fazer rollback trivial:

```text
decision-model-lab/
├── data/
│   ├── sample_ptbr/                         # Público (sintético de exemplo, versionado no Git)
│   └── real/                                # GIT-IGNORED (privado e local)
│       ├── 2026-12-12_suporte_v1/
│       │   ├── raw/
│       │   │   ├── turns.jsonl              # Logs históricos exportados
│       │   │   ├── gold_cases.jsonl         # Casos de ouro escritos à mão
│       │   │   └── playbook.md              # (Opcional) Regras/critérios atuais do roteador
│       │   ├── split/                       # Saída limpa do prepare_jev_dataset.py
│       │   │   ├── train.jsonl
│       │   │   ├── val.jsonl
│       │   │   ├── test.jsonl
│       │   │   ├── jev_test.jsonl           # (Opcional) Amostra com replay de API remota
│       │   │   ├── gold_cases.jsonl
│       │   │   └── dataset_report.json
│       │   └── split_v2_playbook/           # (Opcional) Real + sintético destilado do playbook
│       └── 2027-01-15_suporte_v2/           # Próximo ciclo com logs de fallback do Flywheel
├── artifacts/                               # GIT-IGNORED (pesos treinados e bundles ONNX)
│   └── 2026-12-12_suporte_v1/
│       ├── tfidf-logreg/model.pkl
│       ├── bertimbau-base/
│       │   ├── checkpoint/                  # Checkpoint PyTorch (só treino)
│       │   ├── model_fp32.onnx              # Intermediário FP32
│       │   └── bundle/                      # ÚNICA pasta que vai para produção / Docker!
│       │       ├── model_int8.onnx
│       │       ├── tokenizer.json
│       │       └── decision_meta.json
│       └── mmbert-small/bundle/
└── results/                                 # GIT-IGNORED (relatórios JSON por ciclo)
    └── 2026-12-12_suporte_v1/
        ├── tfidf-logreg.json
        ├── bertimbau-base.json
        └── jev_suite_comparison.json
```

---

## 2. Formatos de Dados (JSONL) e Atributos

Todos os arquivos são **JSON Lines (`.jsonl`)**, um objeto JSON válido por linha, codificados em UTF-8.

### 2.1. Modo A — Turno Único (`scripts/prepare_data.py`)
Ideal quando a mensagem atual sozinha já define a intenção (ex.: triagem de tickets, roteamento de e-mail, abertura de chat).

| Campo | Tipo | Obrigatório | Descrição |
| :--- | :---: | :---: | :--- |
| `text` | `string` | Sim | Mensagem do usuário em PT-BR (nome customizável via `--text-col`). |
| `label` | `string` | Sim | Classe/intenção esperada (nome customizável via `--label-col`). |
| `created_at` | `string` (ISO-8601) | Opcional | Timestamp para split cronológico via `--time-col` (evita vazamento temporal). |

Exemplo (`raw/messages.jsonl` — domínio ilustrativo de SAC de Eventos & Ingressos):
```json
{"text": "ja paguei o pix do ingresso faz 2h e ainda consta como pendente", "label": "pagamento_pix_fatura", "created_at": "2026-12-01T14:22:00Z"}
{"text": "nao quero cancelar nao, so quero transferir pro nome da minha irma", "label": "transferencia_titularidade", "created_at": "2026-12-01T14:25:10Z"}
{"text": "qual a previsao do tempo em curitiba amanha?", "label": "OOD", "created_at": "2026-12-01T14:28:00Z"}
```
*(Se você tiver exemplos reais fora de domínio rotulados como `"OOD"` ou `"fallback"`, passe `--ood-label OOD` para gerar `ood.jsonl` automaticamente.)*

---

### 2.2. Modo B — Roteador Multi-Turno com Contexto (`scripts/prepare_jev_dataset.py`)
Ideal para assistentes conversacionais onde respostas curtas (*"sim"*, *"no tamanho M"*, *"e em azul?"*) dependem do contexto ativo e dos turnos anteriores.

| Campo | Tipo | Obrigatório | Descrição |
| :--- | :---: | :---: | :--- |
| `turn_id` | `string` | Recomendado | Identificador único do turno (útil para auditoria / join com observabilidade). |
| `session_id` | `string` | **Sim** | Hash da sessão. O split `train/val/test` é feito **por sessão** (zero vazamento de conversa entre treino e teste). |
| `ts` | `string` (UTC) | Recomendado | Timestamp UTC (`YYYY-MM-DD HH:MM:SS`). Permite aplicar `--cutoff-utc` quando novas classes entraram em produção no meio da janela. |
| `message` | `string` | **Sim** | Última mensagem enviada pelo usuário. |
| `current_context` | `string \| null` | **Sim** | Contexto ativo antes da decisão (quando `null`/vazio, assume `"general"`). |
| `recent_turns` | `array<{role, text}>` | **Sim** | Até os 4 últimos turnos anteriores (`role`: `"customer"` ou `"assistant"`). Pode ser `[]` no 1º turno. |
| `expected` | `string` | **Sim** | Rótulo de ouro (contexto final correto para aquele turno). |
| `split` | `"train" \| "val" \| "test"` | Opcional | Split pré-calculado por sessão. Se omitido, o script faz hash determinístico 80/10/10 por `session_id`. |
| `jev_sample` | `boolean` | Opcional | `true` em linhas de `val`/`test` que tiveram replay contra uma API remota (ex.: JEV/LLM) para comparação cabeça-a-cabeça. |
| `jev_context` | `string \| null` | Opcional | Classe prevista pela API remota no replay. |
| `jev_confidence` | `float \| null` | Opcional | Confiança retornada pela API remota (`0.0`–`1.0`). |
| `jev_margin` | `float \| null` | Opcional | Diferença `top1 - top2` da API remota (`0.0`–`1.0`). |
| `jev_ms` | `int \| null` | Opcional | Latência medida na chamada remota (ms), usada na simulação de cascata. |

Exemplo (`raw/turns.jsonl`):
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

#### Como o texto multi-turno é serializado (Contrato Único Treino ↔ Produção)
Tanto `scripts/prepare_jev_dataset.py` quanto `runtime/python/router_format.py` e `runtime/node/src/routerFormat.ts` aplicam **exatamente a mesma máscara de PII** (`<email>`, `<cpf>`, `<tel>`, `<cep>`, `<num>`) e a **mesma serialização com sinal prioritário no início** (para que a truncagem em `max_length=256` nunca corte a última fala):

```text
contexto_atual: duvida_evento_regras
mensagem: e tem como parcelar no cartao?
historico: cliente: qual a diferenca entre o passe pista e o vip? | assistente: O passe VIP inclui entrada antecipada e acesso ao lounge.
```

---

### 2.3. Suíte de Ouro (`raw/gold_cases.jsonl`)
Logs reais de produção frequentemente contêm ruído de rótulo (ex.: regras de código que seguram contexto, quedas de API ou versões antigas do roteador). Mantenha uma suíte enxuta (**150–300 casos**) escritos à mão cobrindo regras de fronteira, negações, jargões do domínio e trocas de contexto.

| Campo | Tipo | Obrigatório | Descrição |
| :--- | :---: | :---: | :--- |
| `id` | `string` | Sim | Identificador único do caso (ex.: `"pagamento-001"`). |
| `message` | `string` | Sim | Mensagem de teste do usuário. |
| `current_context` | `string \| null` | Sim | Contexto prévio (`null` = `"general"`). |
| `recent_turns` | `array<{role, text}>` | Sim | Histórico curto (`[]` se for 1º turno). |
| `expected` | `string` | Sim | Rótulo de ouro indiscutível segundo a política atual. |
| `note` | `string` | Opcional | Regra/armadilha testada pelo caso (útil na análise de erro). |

Exemplo (`raw/gold_cases.jsonl`):
```json
{"id": "transf-001", "current_context": "cancelamento_reembolso", "recent_turns": [], "message": "nao quero cancelar meu ingresso nao, so quero transferir pro nome da minha irma", "expected": "transferencia_titularidade", "note": "armadilha de negacao"}
{"id": "reagend-002", "current_context": "reagendamento_sessao", "recent_turns": [{"role": "customer", "text": "quero remarcar minha sessao do workshop"}, {"role": "assistant", "text": "Temos vaga quinta as 10h ou sexta as 15h. Qual prefere?"}], "message": "sexta as 15h fica perfeito", "expected": "reagendamento_sessao", "note": "follow-up curto"}
```

> **Regra de ouro (Zero Leakage):** Nunca use textos de `gold_cases.jsonl`, `val.jsonl` ou `test.jsonl` para gerar dados sintéticos ou treinar o modelo. Bloqueie programaticamente qualquer colisão de texto normalizado entre sintético e splits de avaliação.

---

### 2.4. Destilação de Playbook em Sintético (Opcional — Alto Impacto em `gold_cases`)
Se sua API remota atual recebe um prompt/playbook grande com regras de fronteira e jargões raros no tráfego orgânico, você pode gerar **~1.000–2.000 exemplos sintéticos** (2–3% do volume do treino) derivados **exclusivamente** desse playbook e somá-los **apenas ao `train.jsonl`** (mantendo `val`, `test` e `gold_cases` 100% intactos):
1. Liste cada regra de fronteira e jargão do playbook atual.
2. Gere variações coloquiais em PT-BR (com e sem acento, prefixos/sufixos naturais, trocas de `current_context` e follow-ups curtos).
3. Descarte qualquer frase cujo texto normalizado apareça em `val.jsonl`, `test.jsonl` ou `gold_cases.jsonl`.
4. Se alguma classe real for muito minoritária (< 3% do treino), aplique upsampling leve (ex.: 2x) apenas nos exemplos reais daquela classe no `train.jsonl`.

---

## 3. Fluxo Completo de Treino, Calibração e Validação

```mermaid
flowchart TD
    A["Export Bruto Privado<br/>data/real/YYYY-MM-DD_dominio/raw/"] --> B["Step 1: EDA & Higiene<br/>Checar datas de novas classes · picos de template · nulos"]
    B --> C["Step 2: Preparação & Splits<br/>prepare_jev_dataset.py (ou prepare_data.py)<br/>Valida session_leakage = 0"]
    C --> D["Step 3: Baseline Linear<br/>train_baseline.py (TF-IDF + LogReg)"]
    D --> E["Step 4: Fine-Tuning Neural<br/>train_encoder.py (bertimbau-base / mmbert-small)<br/>Melhor checkpoint por val_macro_f1"]
    E --> F["Step 5: Calibração Estrita no Val<br/>Temperature Scaling (NLL) + Grid de confidence_threshold<br/>Gera decision_meta.json"]
    F --> G["Step 6: Export ONNX INT8 + Paridade<br/>export_onnx.py (+ --quantize-embeddings p/ mmBERT)<br/>Valida agreement >= 95% · latência CPU · <= 500 MB"]
    G --> H["Step 7: Avaliação Completa & Cascata<br/>eval_jev_suite.py<br/>test · test_organic · replay remoto · gold_cases"]
    H --> I{"Aprovado nos critérios?"}
    I -- "Não (erro concentrado)" --> J["Análise de Erro → Sintético de Playbook<br/>ou Ajuste de Cutoff / Upsampling"]
    J --> E
    I -- "Sim" --> K["Step 8: Build Docker <= 500 MB<br/>& Teste Interativo no Chat POC"]
```

---

## 4. Passo a Passo Prático (Comandos Prontos)

Defina uma tag datada para o ciclo atual (tudo fica isolado e git-ignored):

```bash
export RUN_TAG="2026-12-12_meu_dominio"
export RAW_DIR="data/real/${RUN_TAG}/raw"
export SPLIT_DIR="data/real/${RUN_TAG}/split"
export ART_DIR="artifacts/${RUN_TAG}"
export RES_DIR="results/${RUN_TAG}"
```

### Step 1 — Preparar splits limpos (Multi-Turno)
```bash
.venv/bin/python scripts/prepare_jev_dataset.py \
  --input-dir "${RAW_DIR}" \
  --out-dir "${SPLIT_DIR}" \
  --max-prefix-count 300
# Opcional: adicione --cutoff-utc "YYYY-MM-DD HH:MM:SS" se alguma classe entrou depois,
# e --backfill-pre-cutoff-labels <classe> para classes estáveis.
```
Verifique no `dataset_report.json` impresso:
- `session_leakage_check`: `train_val = 0`, `train_test = 0`, `val_test = 0`.
- Contagem mínima razoável por classe em `train`, `val` e `test`.

### Step 2 — Baseline rápido (`tfidf-logreg`)
```bash
.venv/bin/python scripts/train_baseline.py \
  --data-dir "${SPLIT_DIR}" \
  --out-dir "${ART_DIR}/tfidf-logreg" \
  --results-dir "${RES_DIR}" \
  --target-precision 0.95
```

### Step 3 — Treinar & Exportar `bertimbau-base` (Recomendado)
```bash
# Em GPUs GTX 16xx (sem Tensor Cores), passe --no-fp16 (FP32 é ~5x mais rápido!)
PYTHONUNBUFFERED=1 .venv/bin/python scripts/train_encoder.py \
  --model bertimbau-base \
  --data-dir "${SPLIT_DIR}" \
  --artifacts-dir "${ART_DIR}" \
  --no-fp16 \
  --epochs 3 \
  --batch-size 8 \
  --grad-accum 4 \
  --lr 3e-5 \
  --max-length 256 \
  --target-precision 0.95

PYTHONUNBUFFERED=1 .venv/bin/python scripts/export_onnx.py \
  --run-name bertimbau-base \
  --data-dir "${SPLIT_DIR}" \
  --artifacts-dir "${ART_DIR}" \
  --results-dir "${RES_DIR}" \
  --max-parity-samples 500
```

### Step 4 — (Opcional) Treinar & Exportar `mmbert-small` Compacto (`Gather INT8`)
```bash
PYTHONUNBUFFERED=1 .venv/bin/python scripts/train_encoder.py \
  --model mmbert-small \
  --data-dir "${SPLIT_DIR}" \
  --artifacts-dir "${ART_DIR}" \
  --no-fp16 \
  --epochs 3 \
  --batch-size 8 \
  --grad-accum 4 \
  --lr 5e-5 \
  --max-length 256 \
  --target-precision 0.95

# --quantize-embeddings encolhe a tabela de 256K tokens de ~416 MB -> ~135 MB!
PYTHONUNBUFFERED=1 .venv/bin/python scripts/export_onnx.py \
  --run-name mmbert-small \
  --data-dir "${SPLIT_DIR}" \
  --artifacts-dir "${ART_DIR}" \
  --results-dir "${RES_DIR}" \
  --quantize-embeddings \
  --max-parity-samples 500
```

### Step 5 — Avaliação Cabeça-a-Cabeça (`test`, `test_organic`, `jev_test`, `gold_cases`)
```bash
.venv/bin/python scripts/eval_jev_suite.py \
  --data-dir "${SPLIT_DIR}" \
  --artifacts-dir "${ART_DIR}" \
  --results-dir "${RES_DIR}" \
  --models tfidf-logreg bertimbau-base mmbert-small
```

### Step 6 — Subir Chat POC em CPU com Docker Compose
```bash
MODEL_BUNDLE="${ART_DIR}/bertimbau-base/bundle" docker compose up --build -d
# Abra http://localhost:8000 no navegador!
# Para testar também em Node/TypeScript (:8080):
MODEL_BUNDLE="${ART_DIR}/bertimbau-base/bundle" docker compose --profile node up --build -d
```

### Step 7 — Ciclo de Retreino Contínuo (Data Flywheel)
1. Em produção, colete o JSONL gravado em `FALLBACK_LOG_PATH` (mensagens com baixa confiança/margem).
2. Rotule uma amostra desses fallbacks (ou valide contra a resposta do fallback remoto/humano).
3. Crie uma nova pasta datada `data/real/YYYY-MM-DD_meu_dominio/` com os novos turnos + fallbacks rotulados.
4. Re-execute os Steps 1–6 e compare diretamente com o `results/<data_anterior>/` na mesma suíte fixa `gold_cases.jsonl` antes de promover a imagem Docker.

---

## 5. Checklist de Privacidade Antes de Qualquer Commit
Antes de fazer `git commit` ou `git push`:
- [ ] `git status` não mostra nenhum arquivo de `data/real/`, `artifacts/`, `results/`, `.venv/` ou `node_modules/`.
- [ ] Nenhum nome de cliente, CNPJ, CPF, e-mail, projeto cloud interno ou caminho local (`/home/...`, `/Users/...`) foi escrito nos scripts ou docs.
- [ ] `.venv/bin/python -m py_compile scripts/*.py runtime/python/*.py` passa sem erros.
- [ ] `cd runtime/node && npm run build` passa `tsc` com zero erros.
