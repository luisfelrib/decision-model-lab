#!/usr/bin/env python3
"""Train and evaluate a fast TF-IDF + LogisticRegression baseline.

Establishes a transparent non-neural baseline (size, latency, Macro-F1, ECE,
OOD rejection) on the exact same train/val/test/ood splits used by neural encoders.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from calibrate_and_eval import evaluate_decision_system


def load_jsonl(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TF-IDF + LogReg decision baseline")
    parser.add_argument("--data-dir", type=Path, default=Path("data/sample_ptbr"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/tfidf-logreg"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--target-precision", type=float, default=0.95)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_jsonl(args.data_dir / "train.jsonl")
    val_rows = load_jsonl(args.data_dir / "val.jsonl")
    test_rows = load_jsonl(args.data_dir / "test.jsonl")
    ood_path = args.data_dir / "ood.jsonl"
    ood_rows = load_jsonl(ood_path) if ood_path.exists() else []

    labels = sorted({r["label"] for r in train_rows})
    label2id = {lbl: idx for idx, lbl in enumerate(labels)}

    x_train = [r["text"] for r in train_rows]
    y_train = np.array([label2id[r["label"]] for r in train_rows], dtype=np.int64)
    x_val = [r["text"] for r in val_rows]
    y_val = np.array([label2id[r["label"]] for r in val_rows], dtype=np.int64)
    x_test = [r["text"] for r in test_rows]
    y_test = np.array([label2id[r["label"]] for r in test_rows], dtype=np.int64)
    x_ood = [r["text"] for r in ood_rows]

    t0 = time.perf_counter()
    # Fit vectorizer strictly on train split (zero leakage!)
    vectorizer = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)),
        ]
    )
    X_tr = vectorizer.fit_transform(x_train)
    X_va = vectorizer.transform(x_val)
    X_te = vectorizer.transform(x_test)
    X_oo = vectorizer.transform(x_ood) if x_ood else None

    clf = LogisticRegression(C=4.0, max_iter=1000, random_state=42)
    clf.fit(X_tr, y_train)
    train_seconds = time.perf_counter() - t0

    def _to_2d_logits(scores: np.ndarray) -> np.ndarray:
        if scores.ndim == 1:
            # Binary LogisticRegression returns log-odds z for class 1;
            # softmax([-z/2, z/2]) == [1 - sigmoid(z), sigmoid(z)].
            return np.column_stack([-0.5 * scores, 0.5 * scores])
        return scores

    val_logits = _to_2d_logits(clf.decision_function(X_va))
    test_logits = _to_2d_logits(clf.decision_function(X_te))
    ood_logits = _to_2d_logits(clf.decision_function(X_oo)) if X_oo is not None else None

    # Save pickle artifact to measure footprint
    model_file = args.out_dir / "model.pkl"
    with model_file.open("wb") as fh:
        pickle.dump({"vectorizer": vectorizer, "clf": clf, "labels": labels}, fh)
    size_mb = model_file.stat().st_size / (1024 * 1024)

    # Measure single-message CPU latency (realistic API traffic)
    latencies_ms: list[float] = []
    for txt in x_test[:100]:
        s = time.perf_counter()
        _ = clf.decision_function(vectorizer.transform([txt]))
        latencies_ms.append((time.perf_counter() - s) * 1000.0)

    eval_report = evaluate_decision_system(
        labels=labels,
        val_logits=val_logits,
        val_y=y_val,
        test_logits=test_logits,
        test_y=y_test,
        ood_logits=ood_logits,
        target_precision=args.target_precision,
    )

    summary: dict[str, Any] = {
        "run_name": "tfidf-logreg",
        "model_id": "sklearn:tfidf-word+char+logreg",
        "family": "baseline-linear",
        "train_seconds": round(train_seconds, 2),
        "peak_vram_mb": 0.0,
        "bundle_size_mb": round(size_mb, 2),
        "cpu_latency_ms": {
            "p50": round(float(np.percentile(latencies_ms, 50)), 2),
            "p95": round(float(np.percentile(latencies_ms, 95)), 2),
            "mean": round(float(np.mean(latencies_ms)), 2),
        },
        "onnx_parity": None,
        "eval": eval_report,
    }

    (args.results_dir / "tfidf-logreg.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
