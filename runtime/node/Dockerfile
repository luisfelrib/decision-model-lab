# Slim zero-PyTorch Node/TypeScript Docker image (<= 500 MB with INT8 ONNX model!)
# Build from repo root:
#   docker build -f runtime/node/Dockerfile \
#     --build-arg MODEL_BUNDLE=artifacts/bertimbau-base/bundle \
#     -t decision-api-node:latest .

FROM node:22-slim AS builder
WORKDIR /build
COPY runtime/node/package.json runtime/node/tsconfig.json ./
RUN npm install
COPY runtime/node/src ./src
RUN npm run build

FROM node:22-slim
ARG MODEL_BUNDLE=artifacts/bertimbau-base/bundle
ENV NODE_ENV=production \
    MODEL_BUNDLE_DIR=/app/bundle \
    ORT_INTRA_THREADS=4 \
    PORT=8080

WORKDIR /app
COPY runtime/node/package.json ./
RUN npm install --omit=dev \
    && rm -rf /app/node_modules/onnxruntime-node/bin/napi-v3/darwin \
              /app/node_modules/onnxruntime-node/bin/napi-v3/win32 \
              /app/node_modules/onnxruntime-node/bin/napi-v3/linux/arm64 \
              /app/node_modules/onnxruntime-node/bin/napi-v3/linux/x64/libonnxruntime_providers_cuda.so \
              /app/node_modules/onnxruntime-node/bin/napi-v3/linux/x64/libonnxruntime_providers_tensorrt.so \
              /app/node_modules/onnxruntime-web/dist \
              /app/node_modules/@huggingface/transformers/dist/*.wasm \
              /app/node_modules/@huggingface/transformers/dist/transformers.web.* \
              /root/.npm \
    && ln -sf libonnxruntime.so.1.21.0 /app/node_modules/onnxruntime-node/bin/napi-v3/linux/x64/libonnxruntime.so.1
COPY --from=builder /build/dist ./dist
COPY runtime/ui/index.html ./ui/index.html
COPY ${MODEL_BUNDLE} /app/bundle

EXPOSE 8080
CMD ["node", "dist/server.js"]
