"""Zero-PyTorch deterministic decision engine using ONNX Runtime + tokenizers."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


@dataclass(frozen=True)
class DecisionResult:
    decision: str
    top_label: str
    confidence: float
    margin: float
    is_fallback: bool
    fallback_reason: str | None
    latency_ms: float
    scores: dict[str, float]


class DecisionEngine:
    def __init__(
        self,
        bundle_dir: Path,
        intra_threads: int = 2,
        fallback_log_path: Path | None = None,
    ) -> None:
        self.bundle_dir = Path(bundle_dir)
        meta_path = self.bundle_dir / "decision_meta.json"
        model_path = self.bundle_dir / "model_int8.onnx"
        tok_path = self.bundle_dir / "tokenizer.json"

        self.meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        self.labels: list[str] = list(self.meta["labels"])
        self.temperature: float = float(self.meta["temperature"])
        self.confidence_threshold: float = float(self.meta["confidence_threshold"])
        self.margin_threshold: float = float(self.meta["margin_threshold"])
        self.fallback_label: str = str(self.meta.get("fallback_label", "FALLBACK"))
        self.max_length: int = int(self.meta.get("max_length", 256))
        self.fallback_log_path = fallback_log_path

        self.tokenizer = Tokenizer.from_file(str(tok_path))
        self.tokenizer.enable_truncation(max_length=self.max_length)
        self.tokenizer.no_padding()

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def _softmax(self, logits: np.ndarray) -> np.ndarray:
        scaled = logits / max(self.temperature, 1e-4)
        shifted = scaled - np.max(scaled)
        exp = np.exp(shifted)
        return exp / np.sum(exp)

    def decide(
        self,
        text: str,
        confidence_threshold: float | None = None,
        margin_threshold: float | None = None,
    ) -> DecisionResult:
        t0 = time.perf_counter()
        cleaned = text.strip()
        if not cleaned:
            return DecisionResult(
                decision=self.fallback_label,
                top_label=self.fallback_label,
                confidence=0.0,
                margin=0.0,
                is_fallback=True,
                fallback_reason="empty_input",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                scores={},
            )

        enc = self.tokenizer.encode(cleaned)
        input_ids = np.array([enc.ids], dtype=np.int64)
        attention_mask = np.array([enc.attention_mask], dtype=np.int64)
        logits = self.session.run(
            None, {"input_ids": input_ids, "attention_mask": attention_mask}
        )[0][0]
        probs = self._softmax(logits)

        order = np.argsort(probs)
        top1_idx = int(order[-1])
        top2_idx = int(order[-2]) if len(order) > 1 else top1_idx
        top1_prob = float(probs[top1_idx])
        top2_prob = float(probs[top2_idx]) if len(order) > 1 else 0.0
        margin = top1_prob - top2_prob
        top_label = self.labels[top1_idx]

        conf_thr = self.confidence_threshold if confidence_threshold is None else confidence_threshold
        marg_thr = self.margin_threshold if margin_threshold is None else margin_threshold

        fallback_reason: str | None = None
        if top1_prob < conf_thr:
            fallback_reason = f"low_confidence({top1_prob:.3f}<{conf_thr:.3f})"
        elif margin < marg_thr:
            fallback_reason = f"low_margin({margin:.3f}<{marg_thr:.3f})"

        is_fallback = fallback_reason is not None
        decision = self.fallback_label if is_fallback else top_label
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        scores = {
            self.labels[i]: round(float(probs[i]), 4)
            for i in reversed(order)
        }

        result = DecisionResult(
            decision=decision,
            top_label=top_label,
            confidence=round(top1_prob, 4),
            margin=round(margin, 4),
            is_fallback=is_fallback,
            fallback_reason=fallback_reason,
            latency_ms=latency_ms,
            scores=scores,
        )

        if is_fallback and self.fallback_log_path is not None:
            self._log_fallback(cleaned, result)

        return result

    def _log_fallback(self, text: str, result: DecisionResult) -> None:
        assert self.fallback_log_path is not None
        self.fallback_log_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "text": text,
            "suggested_label": result.top_label,
            "confidence": result.confidence,
            "margin": result.margin,
            "reason": result.fallback_reason,
        }
        with self.fallback_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_from_env() -> DecisionEngine:
    bundle_dir = Path(os.environ.get("MODEL_BUNDLE_DIR", "bundle"))
    threads = int(os.environ.get("ORT_INTRA_THREADS", "2"))
    fb_log = os.environ.get("FALLBACK_LOG_PATH")
    return DecisionEngine(
        bundle_dir=bundle_dir,
        intra_threads=threads,
        fallback_log_path=Path(fb_log) if fb_log else None,
    )
