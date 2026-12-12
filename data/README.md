# Datasets

## 1. Dataset Público de Exemplo (`data/sample_ptbr/`)

Gerado via `make data` (`scripts/prepare_data.py --generate-sample`) sobre um domínio público de **SAC de Plataforma Digital de Eventos & Ingressos**:
- **8 intenções coloquiais em PT-BR:**
  - `acesso_qr_ingresso`
  - `pagamento_pix_fatura`
  - `cancelamento_reembolso`
  - `transferencia_titularidade`
  - `reagendamento_sessao`
  - `duvida_evento_regras`
  - `falar_com_humano`
  - `saudacao_encerramento`
- **Splits disjuntos por template** (`train.jsonl`, `val.jsonl`, `test.jsonl`) com zero vazamento de texto, gírias brasileiras e armadilhas de negação (*"nao quero cancelar meu ingresso nao, so quero transferir pro nome da minha irma"*).
- **Split explícito de Out-Of-Domain (`ood.jsonl`)** com 40 mensagens fora de domínio para medir rejeição via `FALLBACK`.

## 2. Dados Privados Reais Versionados por Data (`data/real/`)

A pasta `data/real/` está no `.gitignore` para que dados de clientes e logs reais **nunca** sejam commitados no Git.

Organize seus ciclos localmente por data usando a CLI `scripts/lab_cli.py`:
```bash
.venv/bin/python scripts/lab_cli.py init --name meu_dominio
```
Isso cria automaticamente:
```text
data/real/YYYY-MM-DD_meu_dominio/
  raw/      # exports brutos (turns.jsonl, gold_cases.jsonl)
  split/    # saída limpa de prepare_data.py ou prepare_jev_dataset.py
artifacts/YYYY-MM-DD_meu_dominio/
results/YYYY-MM-DD_meu_dominio/
```

Para os schemas JSONL completos (turno único, multi-turno, `gold_cases`, replay de API remota e destilação de playbook), consulte **[docs/DATASET_AND_TRAINING_GUIDE.md](../docs/DATASET_AND_TRAINING_GUIDE.md)**.
