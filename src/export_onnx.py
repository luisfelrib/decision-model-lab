#!/usr/bin/env python3
"""Export a fine-tuned encoder to ONNX FP32 + INT8, verify parity, and benchmark CPU latency.

Produces a self-contained production bundle in `artifacts/<run_name>/bundle/`:
  - model_int8.onnx      (quantized INT8 weights, typically 110–250 MB)
  - tokenizer.json       (fast HF tokenizer, works in Python & Node/TS)
  - decision_meta.json   (labels, temperature, confidence & margin thresholds)

Zero PyTorch or Transformers needed in production Docker images!
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import psutil
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import f1_score
from tokenizers import Tokenizer
from transformers import AutoModelForSequenceClassification


class LogitsWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def load_jsonl(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run_ort_inference(
    session: ort.InferenceSession,
    tokenizer: Tokenizer,
    texts: list[str],
    max_length: int,
) -> tuple[np.ndarray, list[float]]:
    logits_list: list[np.ndarray] = []
    latencies_ms: list[float] = []

    tokenizer.enable_truncation(max_length=max_length)
    tokenizer.no_padding()

    # Warmup (5 calls)
    for txt in texts[: min(5, len(texts))]:
        enc = tokenizer.encode(txt)
        ids = np.array([enc.ids], dtype=np.int64)
        mask = np.array([enc.attention_mask], dtype=np.int64)
        session.run(None, {"input_ids": ids, "attention_mask": mask})

    for txt in texts:
        t0 = time.perf_counter()
        enc = tokenizer.encode(txt)
        ids = np.array([enc.ids], dtype=np.int64)
        mask = np.array([enc.attention_mask], dtype=np.int64)
        out = session.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        logits_list.append(out[0])

    return np.stack(logits_list, axis=0), latencies_ms


def export_fp32_onnx(
    ckpt_dir: Path,
    fp32_path: Path,
    trust_remote_code: bool,
    attn_implementation: str,
) -> None:
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            ckpt_dir,
            trust_remote_code=trust_remote_code,
            attn_implementation=attn_implementation,
            use_kernels=False,
            dtype=torch.float32,
        )
    except (TypeError, ValueError):
        model = AutoModelForSequenceClassification.from_pretrained(
            ckpt_dir,
            trust_remote_code=trust_remote_code,
            dtype=torch.float32,
        )
    model.eval().cpu()
    wrapper = LogitsWrapper(model)

    dummy_ids = torch.ones((1, 16), dtype=torch.long)
    dummy_mask = torch.ones((1, 16), dtype=torch.long)

    # Use legacy TorchScript exporter (dynamo=False) for maximum compatibility with
    # onnxruntime dynamic quantization & onnxruntime-node opset 17.
    export_kwargs: dict[str, Any] = {
        "input_names": ["input_ids", "attention_mask"],
        "output_names": ["logits"],
        "dynamic_axes": {
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "logits": {0: "batch_size"},
        },
        "opset_version": 17,
        "do_constant_folding": True,
    }
    try:
        torch.onnx.export(
            wrapper,
            (dummy_ids, dummy_mask),
            str(fp32_path),
            dynamo=False,
            **export_kwargs,
        )
    except TypeError:
        torch.onnx.export(
            wrapper,
            (dummy_ids, dummy_mask),
            str(fp32_path),
            **export_kwargs,
        )


def dir_size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024 * 1024)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export encoder to ONNX INT8 bundle & benchmark CPU")
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/sample_ptbr"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--intra-threads", type=int, default=4, help="CPU threads for ONNX Runtime benchmark")
    parser.add_argument(
        "--max-parity-samples",
        type=int,
        default=500,
        help="Max test rows for sequential FP32 vs INT8 parity & latency check (0 = all)",
    )
    parser.add_argument(
        "--quantize-embeddings",
        action="store_true",
        help="Also quantize Gather (embedding tables) — shrinks large-vocab models ~3x",
    )
    parser.add_argument(
        "--quantize-int4",
        action="store_true",
        help="Use 4-bit weight-only MatMulNBits quantization (for Phase 2 Decision LLMs like Qwen3-0.6B)",
    )
    args = parser.parse_args()

    run_dir = args.artifacts_dir / args.run_name
    ckpt_dir = run_dir / "checkpoint"
    bundle_dir = run_dir / "bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    train_meta = json.loads((run_dir / "train_meta.json").read_text(encoding="utf-8"))
    decision_meta = json.loads((run_dir / "decision_meta.json").read_text(encoding="utf-8"))
    eval_report = json.loads((run_dir / "eval_report.json").read_text(encoding="utf-8"))

    # Use a dedicated subfolder for FP32 ONNX so >2GB models store external data cleanly
    fp32_dir = run_dir / "fp32_onnx"
    if fp32_dir.exists():
        shutil.rmtree(fp32_dir)
    fp32_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = fp32_dir / "model_fp32.onnx"
    quant_filename = "model_int4.onnx" if args.quantize_int4 else "model_int8.onnx"
    int8_path = bundle_dir / quant_filename

    print(f"[{args.run_name}] Exporting FP32 ONNX -> {fp32_path}")
    export_fp32_onnx(
        ckpt_dir=ckpt_dir,
        fp32_path=fp32_path,
        trust_remote_code=bool(train_meta.get("trust_remote_code", False)),
        attn_implementation=str(train_meta.get("attn_implementation", "eager")),
    )

    if args.quantize_int4:
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

        # Quantize MatMul to 4-bit (stays opset 17 valid!) and optionally Gather embeddings to INT8
        print(f"[{args.run_name}] Quantizing ONNX INT4 MatMulNBits (MatMul) -> {int8_path}")
        quant = MatMulNBitsQuantizer(
            model=str(fp32_path),
            bits=4,
            block_size=128,
            is_symmetric=True,
            op_types_to_quantize=("MatMul",),
        )
        quant.process()
        if args.quantize_embeddings:
            tmp_m4 = fp32_dir / "model_m4_tmp.onnx"
            quant.model.save_model_to_file(str(tmp_m4), use_external_data_format=False)
            print(f"[{args.run_name}] Quantizing Gather embeddings to INT8 -> {int8_path}")
            quantize_dynamic(
                model_input=str(tmp_m4),
                model_output=str(int8_path),
                weight_type=QuantType.QUInt8,
                op_types_to_quantize=["Gather"],
            )
            tmp_m4.unlink(missing_ok=True)
        else:
            quant.model.save_model_to_file(str(int8_path), use_external_data_format=False)
    else:
        op_types = ["MatMul", "Gemm", "Gather"] if args.quantize_embeddings else ["MatMul", "Gemm"]
        print(f"[{args.run_name}] Quantizing ONNX Dynamic INT8 ({'+'.join(op_types)}) -> {int8_path}")
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
            op_types_to_quantize=op_types,
            extra_options={"MatMulConstBOnly": True},
        )

    # Copy tokenizer.json and decision_meta.json into production bundle
    tok_src = ckpt_dir / "tokenizer.json"
    if not tok_src.exists():
        raise FileNotFoundError(f"Expected fast tokenizer at {tok_src}")
    shutil.copy2(tok_src, bundle_dir / "tokenizer.json")
    shutil.copy2(run_dir / "decision_meta.json", bundle_dir / "decision_meta.json")
    for optional_tok in ("tokenizer_config.json", "special_tokens_map.json"):
        src = ckpt_dir / optional_tok
        if src.exists():
            shutil.copy2(src, bundle_dir / optional_tok)

    # Verify parity on held-out test set & measure CPU latency
    test_rows = load_jsonl(args.data_dir / "test.jsonl")
    if args.max_parity_samples > 0 and len(test_rows) > args.max_parity_samples:
        # Deterministic evenly-spaced sample across test split
        idxs = np.linspace(0, len(test_rows) - 1, args.max_parity_samples, dtype=int)
        test_rows = [test_rows[i] for i in idxs]
    test_texts = [r["text"] for r in test_rows]
    label2id = {lbl: idx for idx, lbl in enumerate(train_meta["labels"])}
    test_y = np.array([label2id[r["label"]] for r in test_rows], dtype=np.int64)
    max_length = int(train_meta["max_length"])

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = args.intra_threads
    sess_opts.inter_op_num_threads = 1
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    tok = Tokenizer.from_file(str(bundle_dir / "tokenizer.json"))

    sess_fp32 = ort.InferenceSession(str(fp32_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    fp32_logits, fp32_lat = run_ort_inference(sess_fp32, tok, test_texts, max_length)
    del sess_fp32

    proc = psutil.Process(os.getpid())
    rss_before_mb = proc.memory_info().rss / (1024 * 1024)
    sess_int8 = ort.InferenceSession(str(int8_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    int8_logits, int8_lat = run_ort_inference(sess_int8, tok, test_texts, max_length)
    rss_after_mb = proc.memory_info().rss / (1024 * 1024)
    onnx_rss_delta_mb = max(0.0, rss_after_mb - rss_before_mb)

    fp32_preds = np.argmax(fp32_logits, axis=-1)
    int8_preds = np.argmax(int8_logits, axis=-1)
    agreement = float(np.mean(fp32_preds == int8_preds))
    fp32_f1 = float(f1_score(test_y, fp32_preds, average="macro", zero_division=0))
    int8_f1 = float(f1_score(test_y, int8_preds, average="macro", zero_division=0))
    max_abs_diff = float(np.max(np.abs(fp32_logits - int8_logits)))

    fp32_size_mb = dir_size_mb(fp32_dir)
    bundle_size_mb = dir_size_mb(bundle_dir)

    summary = {
        "run_name": args.run_name,
        "model_id": train_meta["hf_id"],
        "family": train_meta.get("family", "encoder"),
        "quant_mode": "int4" if args.quantize_int4 else "int8",
        "train_seconds": train_meta["train_seconds"],
        "peak_vram_mb": train_meta["peak_vram_mb"],
        "fp32_onnx_mb": round(fp32_size_mb, 2),
        "bundle_size_mb": round(bundle_size_mb, 2),
        "onnx_cpu_rss_delta_mb": round(onnx_rss_delta_mb, 1),
        "fits_500mb_budget": bundle_size_mb <= 500.0,
        "cpu_latency_ms": {
            "p50": round(float(np.percentile(int8_lat, 50)), 2),
            "p95": round(float(np.percentile(int8_lat, 95)), 2),
            "mean": round(float(np.mean(int8_lat)), 2),
            "fp32_p50": round(float(np.percentile(fp32_lat, 50)), 2),
            "threads": args.intra_threads,
        },
        "onnx_parity": {
            "int8_agreement": round(agreement, 4),
            "fp32_macro_f1": round(fp32_f1, 4),
            "int8_macro_f1": round(int8_f1, 4),
            "f1_delta": round(int8_f1 - fp32_f1, 4),
            "max_abs_logit_diff": round(max_abs_diff, 4),
        },
        "eval": eval_report,
    }

    (args.results_dir / f"{args.run_name}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(
        f"[{args.run_name}] ONNX INT8 bundle={bundle_size_mb:.1f} MB (FP32={fp32_size_mb:.1f} MB) | "
        f"parity={agreement*100:.1f}% (F1 {fp32_f1:.4f} -> {int8_f1:.4f}) | "
        f"CPU p50={summary['cpu_latency_ms']['p50']} ms / p95={summary['cpu_latency_ms']['p95']} ms"
    )


if __name__ == "__main__":
    main()
