# Datasets

## 1. Public PT-BR Sample Dataset (`data/sample_ptbr/`)

Generated via `make data` (`src/prepare_data.py --generate-sample`) on a public **Digital Events & Ticketing Platform SAC** domain:
- **8 colloquial Brazilian Portuguese intents:**
  - `acesso_qr_ingresso`
  - `pagamento_pix_fatura`
  - `cancelamento_reembolso`
  - `transferencia_titularidade`
  - `reagendamento_sessao`
  - `duvida_evento_regras`
  - `falar_com_humano`
  - `saudacao_encerramento`
- **Template-disjoint splits** (`train.jsonl`, `val.jsonl`, `test.jsonl`) with zero text overlap, Brazilian slang/typos, and negation traps (e.g., *"nao quero cancelar meu ingresso nao, so quero transferir pro nome da minha irma"*).
- **Explicit Out-Of-Domain (`ood.jsonl`) split** of 40 off-topic messages to benchmark `FALLBACK` rejection.

## 2. Private Date-Versioned Datasets (`data/real/`)

`data/real/` is git-ignored so real customer logs and private playbooks are **never** committed.

Create a dated private workspace via the unified CLI:
```bash
.venv/bin/python src/lab_cli.py init --name my_domain
```
This creates:
```text
data/real/YYYY-MM-DD_my_domain/
  raw/      # raw exports (turns.jsonl, gold_cases.jsonl)
  split/    # cleaned output of prepare_data.py or prepare_jev_dataset.py
artifacts/YYYY-MM-DD_my_domain/
results/YYYY-MM-DD_my_domain/
```

For full JSONL schemas (single-turn, multi-turn, `gold_cases`, remote API replay, and playbook synthetic distillation), see **[docs/DATASET_AND_TRAINING_GUIDE.md](../docs/DATASET_AND_TRAINING_GUIDE.md)**.
