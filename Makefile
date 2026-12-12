PY := .venv/bin/python
PIP := .venv/bin/pip
DATA_DIR ?= data/sample_ptbr
MODEL ?= bertimbau-base
TARGET_PREC ?= 0.95
MODE ?= multiturn
BUNDLE ?= artifacts/$(MODEL)/bundle
STACK ?= py
EXTRA ?=

.PHONY: help setup install-hooks guard data baseline train export bench-all compare \
        init lab-train lab-update lab-list poc poc-all poc-down \
        runtime-py runtime-ts smoke-ts check

help:
	@echo "decision-model-lab — PT-BR Deterministic Decision Models (<= 500 MB Docker)"
	@echo ""
	@echo "Setup & Public Sample:"
	@echo "  make setup                                     Create .venv and install training dependencies"
	@echo "  make data                                      Generate PT-BR Events & Ticketing SAC sample (+ OOD)"
	@echo "  make baseline                                  Train & evaluate TF-IDF + LogReg baseline"
	@echo "  make train MODEL=bertimbau-base                Fine-tune encoder + calibrate on val"
	@echo "  make export MODEL=bertimbau-base               Export ONNX INT8 + parity + CPU latency"
	@echo "  make bench-all                                 Run full public benchmark across all encoders"
	@echo "  make compare                                   Print Markdown comparison table across results/"
	@echo ""
	@echo "Private Date-Versioned Workflow (git-ignored):"
	@echo "  make init NAME=my_domain                       Create data/real/YYYY-MM-DD_<name>/ + artifacts + results"
	@echo "  make lab-train RUN=2026-12-12_my_domain        Prepare + baseline + train + ONNX INT8 (MODE=multiturn|single MODEL=...)"
	@echo "  make lab-update BASE=<old> OUT=<new> NEW=<f>   Flywheel update with new/fallback/synth data (zero leakage)"
	@echo "  make lab-list                                  List local dated datasets and exported ONNX bundles"
	@echo ""
	@echo "CPU Chat POC (Docker Compose <= 500 MB):"
	@echo "  make poc [BUNDLE=artifacts/.../bundle]         Build & start Python FastAPI Chat POC (:8000)"
	@echo "  make poc-all [BUNDLE=artifacts/.../bundle]     Build & start Python (:8000) + Node/TS (:8080)"
	@echo "  make poc-down                                  Stop Chat POC containers"
	@echo ""
	@echo "Local Runtimes & Checks:"
	@echo "  make runtime-py MODEL=bertimbau-base           Run local Python FastAPI server (:8000)"
	@echo "  make runtime-ts MODEL=bertimbau-base           Build & run local Node/TS server (:8080)"
	@echo "  make smoke-ts MODEL=bertimbau-base             Run Node/TS ONNX smoke test"
	@echo "  make install-hooks                             Activate Git pre-commit & pre-push privacy/build gates"
	@echo "  make guard                                     Audit HEAD against forbidden paths, PII, secrets & .private-denylist"
	@echo "  make check                                     Run guard + py_compile + TypeScript build check"

setup:
	python3 -m venv .venv
	$(PIP) install -r requirements.txt
	$(MAKE) install-hooks

install-hooks:
	chmod +x .githooks/pre-commit .githooks/commit-msg .githooks/pre-push
	git config core.hooksPath .githooks
	@echo "[hooks] Activated .githooks/pre-commit, .githooks/commit-msg, and .githooks/pre-push"

guard:
	$(PY) src/git_guard.py --head

data:
	$(PY) src/prepare_data.py --generate-sample --out-dir $(DATA_DIR)

baseline:
	$(PY) src/train_baseline.py --data-dir $(DATA_DIR) --target-precision $(TARGET_PREC)

train:
	$(PY) src/train_encoder.py --model $(MODEL) --data-dir $(DATA_DIR) --target-precision $(TARGET_PREC) --no-fp16 $(EXTRA)

export:
	$(PY) src/export_onnx.py --run-name $(MODEL) --data-dir $(DATA_DIR) $(EXTRA)

bench-all: data baseline
	$(PY) src/train_encoder.py --model bertimbau-base --data-dir $(DATA_DIR) --target-precision $(TARGET_PREC) --no-fp16
	$(PY) src/export_onnx.py --run-name bertimbau-base --data-dir $(DATA_DIR)
	$(PY) src/train_encoder.py --model mmbert-small --data-dir $(DATA_DIR) --target-precision $(TARGET_PREC) --no-fp16
	$(PY) src/export_onnx.py --run-name mmbert-small --data-dir $(DATA_DIR) --quantize-embeddings
	$(PY) src/train_encoder.py --model eurobert-210m --data-dir $(DATA_DIR) --target-precision $(TARGET_PREC) --no-fp16
	$(PY) src/export_onnx.py --run-name eurobert-210m --data-dir $(DATA_DIR)
	$(PY) src/compare_runs.py

compare:
	$(PY) src/compare_runs.py

init:
	@test -n "$(NAME)" || (echo "Usage: make init NAME=my_domain" && exit 1)
	$(PY) src/lab_cli.py init --name "$(NAME)" $(EXTRA)

lab-train:
	@test -n "$(RUN)" || (echo "Usage: make lab-train RUN=2026-12-12_my_domain [MODE=multiturn|single] [MODEL=bertimbau-base]" && exit 1)
	$(PY) src/lab_cli.py train --run "$(RUN)" --mode "$(MODE)" --model "$(MODEL)" $(EXTRA)

lab-update:
	@test -n "$(BASE)" && test -n "$(OUT)" || (echo "Usage: make lab-update BASE=<old_run> OUT=<new_run> [NEW=file.jsonl] [SYNTH=file.jsonl] [MODEL=bertimbau-base]" && exit 1)
	$(PY) src/lab_cli.py update --base-run "$(BASE)" --out-run "$(OUT)" --model "$(MODEL)" \
		$(if $(NEW),--new-data $(NEW),) \
		$(if $(SYNTH),--synth $(SYNTH),) \
		$(EXTRA)

lab-list:
	$(PY) src/lab_cli.py list

poc:
	$(PY) src/lab_cli.py serve --bundle "$(BUNDLE)" --stack "$(STACK)"

poc-all:
	$(PY) src/lab_cli.py serve --bundle "$(BUNDLE)" --stack both

poc-down:
	$(PY) src/lab_cli.py serve --down

runtime-py:
	MODEL_BUNDLE_DIR=artifacts/$(MODEL)/bundle $(PY) -m uvicorn --app-dir runtime/python server:app --host 0.0.0.0 --port 8000

runtime-ts:
	cd runtime/node && npm run build && MODEL_BUNDLE_DIR=../../artifacts/$(MODEL)/bundle node dist/server.js

smoke-ts:
	cd runtime/node && npm run build && MODEL_BUNDLE_DIR=../../artifacts/$(MODEL)/bundle node dist/smoke.js

check: guard
	$(PY) -m py_compile src/*.py runtime/python/*.py
	cd runtime/node && npm run build
