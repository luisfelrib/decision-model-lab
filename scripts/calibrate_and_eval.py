#!/usr/bin/env python3
"""Temperature scaling calibration, ECE, precision/coverage & OOD evaluation.

Fits temperature T and routing thresholds strictly on `val_logits`, then
evaluates held-out `test_logits` and `ood_logits` with zero data leakage.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(temperature, 1e-4)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    confidences = np.max(probs, axis=-1)
    predictions = np.argmax(probs, axis=-1)
    accuracies = (predictions == y_true).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        count = int(np.sum(mask))
        if count > 0:
            ece += (count / n) * abs(float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask])))
    return float(ece)


def fit_temperature(val_logits: np.ndarray, val_y: np.ndarray) -> float:
    """Fit scalar temperature T > 0 by minimizing NLL strictly on val split."""

    def nll(params: np.ndarray) -> float:
        temp = float(np.exp(params[0]))
        probs = softmax(val_logits, temperature=temp)
        p_true = np.clip(probs[np.arange(len(val_y)), val_y], 1e-12, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize(nll, x0=np.array([0.0]), method="Nelder-Mead")
    temp = float(np.exp(res.x[0]))
    return float(np.clip(temp, 0.2, 10.0))


def top_two_stats(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(probs, axis=-1)
    top1_idx = order[:, -1]
    top1_prob = probs[np.arange(len(probs)), top1_idx]
    top2_prob = probs[np.arange(len(probs)), order[:, -2]]
    margin = top1_prob - top2_prob
    return top1_idx, top1_prob, margin


def select_routing_threshold(
    val_probs: np.ndarray,
    val_y: np.ndarray,
    target_precision: float = 0.95,
    margin_threshold: float = 0.15,
) -> dict[str, float]:
    """Select minimum confidence threshold on val achieving >= target_precision."""
    preds, confs, margins = top_two_stats(val_probs)
    correct = preds == val_y

    best_thresh = 0.85
    best_cov = 0.0
    best_prec = 0.0

    for thresh in np.linspace(0.50, 0.98, 49):
        accepted = (confs >= thresh) & (margins >= margin_threshold)
        cov = float(np.mean(accepted))
        if cov < 0.05:
            continue
        prec = float(np.mean(correct[accepted]))
        if prec >= target_precision and cov > best_cov:
            best_thresh = float(thresh)
            best_cov = cov
            best_prec = prec

    # If no threshold reached target_precision, pick threshold with highest precision (cov >= 0.30)
    if best_cov == 0.0:
        for thresh in np.linspace(0.50, 0.98, 49):
            accepted = (confs >= thresh) & (margins >= margin_threshold)
            cov = float(np.mean(accepted))
            if cov < 0.30:
                continue
            prec = float(np.mean(correct[accepted]))
            if prec > best_prec:
                best_thresh = float(thresh)
                best_cov = cov
                best_prec = prec

    return {
        "confidence_threshold": round(best_thresh, 3),
        "margin_threshold": round(margin_threshold, 3),
        "val_auto_coverage": round(best_cov, 4),
        "val_auto_precision": round(best_prec, 4),
    }


def evaluate_decision_system(
    labels: list[str],
    val_logits: np.ndarray,
    val_y: np.ndarray,
    test_logits: np.ndarray,
    test_y: np.ndarray,
    ood_logits: np.ndarray | None = None,
    target_precision: float = 0.95,
    margin_threshold: float = 0.15,
) -> dict[str, Any]:
    val_probs_raw = softmax(val_logits, 1.0)
    test_probs_raw = softmax(test_logits, 1.0)

    temperature = fit_temperature(val_logits, val_y)
    val_probs_cal = softmax(val_logits, temperature)
    test_probs_cal = softmax(test_logits, temperature)

    routing = select_routing_threshold(
        val_probs_cal,
        val_y,
        target_precision=target_precision,
        margin_threshold=margin_threshold,
    )
    conf_thr = routing["confidence_threshold"]
    marg_thr = routing["margin_threshold"]

    test_preds, test_confs, test_margins = top_two_stats(test_probs_cal)
    test_auto = (test_confs >= conf_thr) & (test_margins >= marg_thr)
    test_auto_cov = float(np.mean(test_auto))
    test_auto_prec = float(np.mean(test_preds[test_auto] == test_y[test_auto])) if np.any(test_auto) else 0.0

    # Fixed-threshold operating points (helpful for cross-model comparison)
    op_points: dict[str, dict[str, float]] = {}
    for thr in (0.70, 0.80, 0.90):
        acc_mask = (test_confs >= thr) & (test_margins >= marg_thr)
        cov = float(np.mean(acc_mask))
        prec = float(np.mean(test_preds[acc_mask] == test_y[acc_mask])) if np.any(acc_mask) else 0.0
        row: dict[str, float] = {"coverage": round(cov, 4), "precision": round(prec, 4)}
        if ood_logits is not None and len(ood_logits) > 0:
            ood_probs = softmax(ood_logits, temperature)
            _, ood_confs, ood_margins = top_two_stats(ood_probs)
            ood_rejected = ~((ood_confs >= thr) & (ood_margins >= marg_thr))
            row["ood_rejection_rate"] = round(float(np.mean(ood_rejected)), 4)
        op_points[f"thr_{int(thr * 100)}"] = row

    ood_summary: dict[str, float] | None = None
    if ood_logits is not None and len(ood_logits) > 0:
        ood_probs = softmax(ood_logits, temperature)
        _, ood_confs, ood_margins = top_two_stats(ood_probs)
        ood_rejected = ~((ood_confs >= conf_thr) & (ood_margins >= marg_thr))
        ood_summary = {
            "count": int(len(ood_logits)),
            "rejection_rate_at_selected_thr": round(float(np.mean(ood_rejected)), 4),
            "mean_max_confidence": round(float(np.mean(ood_confs)), 4),
        }

    # Bootstrap 95% CI on test macro-F1 (1000 resamples)
    rng = np.random.default_rng(42)
    boot_f1s = []
    n_test = len(test_y)
    for _ in range(500):
        idx = rng.integers(0, n_test, size=n_test)
        boot_f1s.append(f1_score(test_y[idx], test_preds[idx], average="macro", zero_division=0))
    ci_low, ci_high = np.percentile(boot_f1s, [2.5, 97.5])

    cm = confusion_matrix(test_y, test_preds, labels=list(range(len(labels)))).tolist()
    per_class = classification_report(
        test_y,
        test_preds,
        labels=list(range(len(labels))),
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )

    return {
        "temperature": round(temperature, 4),
        "val_ece_before": round(compute_ece(val_probs_raw, val_y), 4),
        "val_ece_after": round(compute_ece(val_probs_cal, val_y), 4),
        "test_accuracy": round(float(accuracy_score(test_y, test_preds)), 4),
        "test_macro_f1": round(float(f1_score(test_y, test_preds, average="macro", zero_division=0)), 4),
        "test_macro_f1_ci95": [round(float(ci_low), 4), round(float(ci_high), 4)],
        "test_ece_before": round(compute_ece(test_probs_raw, test_y), 4),
        "test_ece_after": round(compute_ece(test_probs_cal, test_y), 4),
        "routing": {
            **routing,
            "test_auto_coverage": round(test_auto_cov, 4),
            "test_auto_precision": round(test_auto_prec, 4),
        },
        "operating_points": op_points,
        "ood": ood_summary,
        "labels": labels,
        "confusion_matrix": cm,
        "per_class_f1": {lbl: round(float(per_class[lbl]["f1-score"]), 4) for lbl in labels},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate and evaluate saved logits")
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--target-precision", type=float, default=0.95)
    parser.add_argument("--margin-threshold", type=float, default=0.15)
    args = parser.parse_args()

    meta = json.loads((args.artifact_dir / "train_meta.json").read_text(encoding="utf-8"))
    val_logits = np.load(args.artifact_dir / "val_logits.npy")
    val_y = np.load(args.artifact_dir / "val_y.npy")
    test_logits = np.load(args.artifact_dir / "test_logits.npy")
    test_y = np.load(args.artifact_dir / "test_y.npy")
    ood_file = args.artifact_dir / "ood_logits.npy"
    ood_logits = np.load(ood_file) if ood_file.exists() else None

    report = evaluate_decision_system(
        labels=meta["labels"],
        val_logits=val_logits,
        val_y=val_y,
        test_logits=test_logits,
        test_y=test_y,
        ood_logits=ood_logits,
        target_precision=args.target_precision,
        margin_threshold=args.margin_threshold,
    )

    decision_meta = {
        "model_name": meta["run_name"],
        "hf_id": meta["hf_id"],
        "max_length": meta["max_length"],
        "labels": meta["labels"],
        "temperature": report["temperature"],
        "confidence_threshold": report["routing"]["confidence_threshold"],
        "margin_threshold": report["routing"]["margin_threshold"],
        "fallback_label": "FALLBACK",
    }
    (args.artifact_dir / "decision_meta.json").write_text(
        json.dumps(decision_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.artifact_dir / "eval_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
