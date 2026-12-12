PY := .venv/bin/python
DATA_DIR ?= data/sample_ptbr
MODEL ?= bertimbau-base
TARGET_PREC ?= 0.95

.PHONY: help setup data baseline train export bench-all compare runtime-py runtime-ts smoke-ts clean

help:
	@echo "decision-model-lab — PT-BR Deterministic Decision Models (<= 500 MB Docker)"
	@echo ""
	@echo "  make data                      Generate realistic PT-BR sample dataset (+ OOD)"
	@echo "  make baseline                  Train & evaluate TF-IDF + LogReg baseline"
	@echo "  make train MODEL=bertimbau-base Fine-tune encoder on GPU + calibrate on val"
	@echo "  make export MODEL=bertimbau-base Export ONNX FP32/INT8 + parity + CPU latency"
	@echo "  make bench-all                 Run baseline + bertimbau-base + mmbert-small + eurobert-210m"
	@echo "  make compare                   Print Markdown benchmark table across results/"
	@echo "  make runtime-py MODEL=...      Start Python zero-PyTorch FastAPI server (:8000)"
	@echo "  make runtime-ts MODEL=...      Build & start Node/TS onnxruntime-node server (:8080)"

data:
	$(PY) scripts/prepare_data.py --generate-sample --out-dir $(DATA_DIR)

baseline:
	$(PY) scripts/train_baseline.py --data-dir $(DATA_DIR) --target-precision $(TARGET_PREC)

train:
	$(PY) scripts/train_encoder.py --model $(MODEL) --data-dir $(DATA_DIR) --target-precision $(TARGET_PREC)

export:
	$(PY) scripts/export_onnx.py --run-name $(MODEL) --data-dir $(DATA_DIR)

bench-all: data baseline
	$(PY) scripts/train_encoder.py --model bertimbau-base --data-dir $(DATA_DIR) --target-precision $(TARGET_PREC)
	$(PY) scripts/export_onnx.py --run-name bertimbau-base --data-dir $(DATA_DIR)
	$(PY) scripts/train_encoder.py --model mmbert-small --data-dir $(DATA_DIR) --target-precision $(TARGET_PREC)
	$(PY) scripts/export_onnx.py --run-name mmbert-small --data-dir $(DATA_DIR)
	$(PY) scripts/train_encoder.py --model eurobert-210m --data-dir $(DATA_DIR) --target-precision $(TARGET_PREC)
	$(PY) scripts/export_onnx.py --run-name eurobert-210m --data-dir $(DATA_DIR)
	$(PY) scripts/compare_runs.py

compare:
	$(PY) scripts/compare_runs.py

runtime-py:
	MODEL_BUNDLE_DIR=artifacts/$(MODEL)/bundle $(PY) -m uvicorn --app-dir runtime/python server:app --host 0.0.0.0 --port 8000

runtime-ts:
	cd runtime/node && npm run build && MODEL_BUNDLE_DIR=../../artifacts/$(MODEL)/bundle node dist/server.js

smoke-ts:
	cd runtime/node && npm run build && MODEL_BUNDLE_DIR=../../artifacts/$(MODEL)/bundle node dist/smoke.js
