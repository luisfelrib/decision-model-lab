# Slim zero-PyTorch production image (<= 500 MB total including INT8 ONNX model!)
# Build from repo root:
#   docker build -f runtime/python/Dockerfile \
#     --build-arg MODEL_BUNDLE=artifacts/bertimbau-base/bundle \
#     -t decision-api-py:latest .

FROM python:3.12-slim

ARG MODEL_BUNDLE=artifacts/bertimbau-base/bundle

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_BUNDLE_DIR=/app/bundle \
    ORT_INTRA_THREADS=4

WORKDIR /app

COPY runtime/python/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt \
    && pip uninstall -y hf-xet >/dev/null 2>&1 || true \
    && rm -rf /usr/local/lib/python3.12/site-packages/onnxruntime/quantization \
              /usr/local/lib/python3.12/site-packages/onnxruntime/tools \
              /usr/local/lib/python3.12/site-packages/numpy/*/tests \
              /usr/local/lib/python3.12/site-packages/numpy/_core/tests \
              /root/.cache \
    && find /usr/local/lib/python3.12/site-packages -type d -name "__pycache__" -exec rm -rf {} +

COPY runtime/python/decision_engine.py runtime/python/router_format.py runtime/python/server.py ./
COPY runtime/ui/index.html ./ui/index.html
COPY ${MODEL_BUNDLE} /app/bundle

EXPOSE 8000
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
