#!/usr/bin/env python3
"""Head-to-head evaluation suite for the real JEV multi-turn context router.

Evaluates:
  - JEV (`jev-1.14.0`, remote replay ground-truth in `jev_test.jsonl`)
  - TF-IDF + LogReg baseline (`artifacts/jev/tfidf-logreg/model.pkl`)
  - ONNX INT8 production bundles (`artifacts/jev/<run>/bundle/`) with ZERO PyTorch

Slices evaluated:
  1. `test`         — full session-disjoint test set
  2. `test_organic` — test set excluding rows flagged as repetitive template bursts
  3. `jev_test`     — test rows replayed against a remote decision API (apples-to-apples)
  4. `gold_cases`   — hand-crafted gold test suite (zero pipeline-lock label noise)
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from sklearn.metrics import accuracy_score, classification_report, f1_score
from tokenizers import Tokenizer

from calibrate_and_eval import compute_ece, softmax, top_two_stats


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run_onnx_batched(
    session: ort.InferenceSession,
    tokenizer: Tokenizer,
    texts: list[str],
    max_length: int,
    batch_size: int = 1,
) -> np.ndarray:
    tokenizer.enable_truncation(max_length=max_length)
    if batch_size <= 1:
        tokenizer.no_padding()
        out_list: list[np.ndarray] = []
        for txt in texts:
            enc = tokenizer.encode(txt)
            logits = session.run(
                None,
                {
                    "input_ids": np.array([enc.ids], dtype=np.int64),
                    "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
                },
            )[0]
            out_list.append(logits[0])
        return np.stack(out_list, axis=0)

    pad_id = tokenizer.token_to_id("[PAD]")
    if pad_id is None:
        pad_id = tokenizer.token_to_id("<pad>") or 0
    tokenizer.enable_padding(pad_id=pad_id)

    # Sort by length to minimize padding distortion under dynamic INT8 quantization, then restore order
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    restored: list[np.ndarray | None] = [None] * len(texts)
    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        encs = tokenizer.encode_batch([texts[i] for i in idxs])
        ids = np.array([e.ids for e in encs], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        logits = session.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        for j, orig_idx in enumerate(idxs):
            restored[orig_idx] = logits[j]
    return np.stack([x for x in restored if x is not None], axis=0)


def measure_single_latency_ms(
    session: ort.InferenceSession,
    tokenizer: Tokenizer,
    texts: list[str],
    max_length: int,
    limit: int = 300,
) -> dict[str, float]:
    tokenizer.enable_truncation(max_length=max_length)
    tokenizer.no_padding()
    sample = texts[: min(limit, len(texts))]
    for txt in sample[:5]:
        enc = tokenizer.encode(txt)
        session.run(
            None,
            {
                "input_ids": np.array([enc.ids], dtype=np.int64),
                "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
            },
        )
    lats: list[float] = []
    for txt in sample:
        t0 = time.perf_counter()
        enc = tokenizer.encode(txt)
        session.run(
            None,
            {
                "input_ids": np.array([enc.ids], dtype=np.int64),
                "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
            },
        )
        lats.append((time.perf_counter() - t0) * 1000.0)
    return {
        "p50": round(float(np.percentile(lats, 50)), 2),
        "p95": round(float(np.percentile(lats, 95)), 2),
        "mean": round(float(np.mean(lats)), 2),
    }


def score_logits(
    logits: np.ndarray,
    y_true: np.ndarray,
    labels: list[str],
    temperature: float,
    conf_thr: float,
    marg_thr: float,
) -> dict[str, Any]:
    probs = softmax(logits, temperature=temperature)
    preds, confs, margins = top_two_stats(probs)
    auto = (confs >= conf_thr) & (margins >= marg_thr)
    auto_cov = float(np.mean(auto))
    auto_prec = float(np.mean(preds[auto] == y_true[auto])) if np.any(auto) else 0.0

    # Also compute precision@coverage at a few fixed confidence points (margin>=0.15)
    op: dict[str, dict[str, float]] = {}
    for thr in (0.60, 0.75, 0.85, 0.90):
        m = (confs >= thr) & (margins >= marg_thr)
        op[f"thr_{int(thr * 100)}"] = {
            "coverage": round(float(np.mean(m)), 4),
            "precision": round(float(np.mean(preds[m] == y_true[m])) if np.any(m) else 0.0, 4),
        }

    rep = classification_report(
        y_true,
        preds,
        labels=list(range(len(labels))),
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    return {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "macro_f1": round(float(f1_score(y_true, preds, average="macro", zero_division=0)), 4),
        "ece": round(compute_ece(probs, y_true), 4),
        "auto_coverage": round(auto_cov, 4),
        "auto_precision": round(auto_prec, 4),
        "operating_points": op,
        "per_class_f1": {lbl: round(float(rep[lbl]["f1-score"]), 4) for lbl in labels},
        "per_class_recall": {lbl: round(float(rep[lbl]["recall"]), 4) for lbl in labels},
    }


def eval_jev_baseline(jev_rows: list[dict[str, Any]], labels: list[str]) -> dict[str, Any]:
    label2id = {lbl: idx for idx, lbl in enumerate(labels)}
    y_true = np.array([label2id[r["label"]] for r in jev_rows], dtype=np.int64)
    y_pred = np.array([label2id.get(r["jev_context"], -1) for r in jev_rows], dtype=np.int64)
    confs = np.array([float(r.get("jev_confidence") or 0.0) for r in jev_rows], dtype=np.float64)
    margins = np.array([float(r.get("jev_margin") or 0.0) for r in jev_rows], dtype=np.float64)
    ms = [float(r["jev_ms"]) for r in jev_rows if r.get("jev_ms") is not None]

    # Compute ECE directly from top-1 confidences
    bins = np.linspace(0.0, 1.0, 11)
    correct = (y_pred == y_true).astype(np.float64)
    ece = 0.0
    for i in range(10):
        lo, hi = bins[i], bins[i + 1]
        mask = (confs >= lo) & (confs <= hi if i == 9 else confs < hi)
        if np.any(mask):
            ece += (np.sum(mask) / len(y_true)) * abs(float(np.mean(correct[mask])) - float(np.mean(confs[mask])))

    op: dict[str, dict[str, float]] = {}
    for thr in (0.60, 0.75, 0.85, 0.90):
        m = (confs >= thr) & (margins >= 0.15)
        op[f"thr_{int(thr * 100)}"] = {
            "coverage": round(float(np.mean(m)), 4),
            "precision": round(float(np.mean(correct[m])) if np.any(m) else 0.0, 4),
        }

    rep = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(labels))),
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    return {
        "model": "jev-1.14.0 (remote API replay)",
        "bundle_size_mb": None,
        "cpu_latency_ms": {
            "p50": round(float(np.percentile(ms, 50)), 2),
            "p95": round(float(np.percentile(ms, 95)), 2),
            "mean": round(float(np.mean(ms)), 2),
        },
        "suites": {
            "jev_test": {
                "n": int(len(y_true)),
                "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
                "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
                "ece": round(float(ece), 4),
                "operating_points": op,
                "per_class_f1": {lbl: round(float(rep[lbl]["f1-score"]), 4) for lbl in labels},
                "per_class_recall": {lbl: round(float(rep[lbl]["recall"]), 4) for lbl in labels},
            }
        },
    }


def dir_size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024 * 1024)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all models head-to-head on real JEV suites")
    parser.add_argument("--data-dir", type=Path, default=Path("data/real/split_jev"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts/jev"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/jev"))
    parser.add_argument("--models", nargs="+", default=["tfidf-logreg", "bertimbau-base", "mmbert-small"])
    parser.add_argument("--intra-threads", type=int, default=4)
    args = parser.parse_args()

    test_rows = load_jsonl(args.data_dir / "test.jsonl")
    test_org_rows = [r for r in test_rows if not r.get("is_template_burst")]
    jev_test_rows = load_jsonl(args.data_dir / "jev_test.jsonl")
    gold_rows = load_jsonl(args.data_dir / "gold_cases.jsonl")

    labels = sorted({r["label"] for r in test_rows})
    label2id = {lbl: idx for idx, lbl in enumerate(labels)}

    suites_data = {
        "test": (
            [r["text"] for r in test_rows],
            np.array([label2id[r["label"]] for r in test_rows], dtype=np.int64),
        ),
        "test_organic": (
            [r["text"] for r in test_org_rows],
            np.array([label2id[r["label"]] for r in test_org_rows], dtype=np.int64),
        ),
        "jev_test": (
            [r["text"] for r in jev_test_rows],
            np.array([label2id[r["label"]] for r in jev_test_rows], dtype=np.int64),
        ),
        "gold_cases": (
            [r["text"] for r in gold_rows],
            np.array([label2id[r["label"]] for r in gold_rows], dtype=np.int64),
        ),
    }

    report: dict[str, Any] = {
        "labels": labels,
        "suite_sizes": {k: len(v[0]) for k, v in suites_data.items()},
        "models": {},
    }
    report["models"]["jev-1.14.0"] = eval_jev_baseline(jev_test_rows, labels)

    for model_name in args.models:
        run_dir = args.artifacts_dir / model_name
        if not run_dir.exists():
            print(f"[skip] {model_name}: {run_dir} not found")
            continue

        if model_name == "tfidf-logreg":
            pkl_path = run_dir / "model.pkl"
            res_path = args.results_dir / "tfidf-logreg.json"
            with pkl_path.open("rb") as fh:
                blob = pickle.load(fh)
            vec = blob["vectorizer"]
            clf = blob["clf"]
            res_meta = json.loads(res_path.read_text(encoding="utf-8"))
            temp = float(res_meta["eval"]["temperature"])
            conf_thr = float(res_meta["eval"]["routing"]["confidence_threshold"])
            marg_thr = float(res_meta["eval"]["routing"]["margin_threshold"])

            suites_out: dict[str, Any] = {}
            for sname, (texts, y_true) in suites_data.items():
                logits = clf.decision_function(vec.transform(texts))
                suites_out[sname] = score_logits(logits, y_true, labels, temp, conf_thr, marg_thr)

            report["models"][model_name] = {
                "model": "tfidf-logreg (local CPU)",
                "bundle_size_mb": round(pkl_path.stat().st_size / (1024 * 1024), 2),
                "cpu_latency_ms": res_meta["cpu_latency_ms"],
                "temperature": temp,
                "confidence_threshold": conf_thr,
                "margin_threshold": marg_thr,
                "suites": suites_out,
            }
            continue

        bundle_dir = run_dir / "bundle"
        if not (bundle_dir / "model_int8.onnx").exists():
            print(f"[skip] {model_name}: ONNX bundle not found")
            continue

        dmeta = json.loads((bundle_dir / "decision_meta.json").read_text(encoding="utf-8"))
        temp = float(dmeta["temperature"])
        conf_thr = float(dmeta["confidence_threshold"])
        marg_thr = float(dmeta["margin_threshold"])
        max_length = int(dmeta["max_length"])

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = args.intra_threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(
            str(bundle_dir / "model_int8.onnx"),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        tok = Tokenizer.from_file(str(bundle_dir / "tokenizer.json"))

        print(f"[eval] Running ONNX INT8 {model_name} across 4 suites...", flush=True)
        lat = measure_single_latency_ms(sess, tok, suites_data["jev_test"][0], max_length, limit=300)
        suites_out = {}
        for sname, (texts, y_true) in suites_data.items():
            bs = 1 if sname in ("jev_test", "gold_cases") else 16
            logits = run_onnx_batched(sess, tok, texts, max_length=max_length, batch_size=bs)
            suites_out[sname] = score_logits(logits, y_true, labels, temp, conf_thr, marg_thr)

        report["models"][model_name] = {
            "model": f"{model_name} (ONNX INT8 local CPU)",
            "bundle_size_mb": round(dir_size_mb(bundle_dir), 2),
            "cpu_latency_ms": lat,
            "temperature": temp,
            "confidence_threshold": conf_thr,
            "margin_threshold": marg_thr,
            "suites": suites_out,
        }

    args.results_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.results_dir / "jev_suite_comparison.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Print clean summary table
    print("\n=== HEAD-TO-HEAD COMPARISON (REAL JEV ROUTER BENCHMARK) ===")
    print(
        "| Model | jev_test Acc / F1 | gold_cases Acc / F1 | test_org Acc / F1 | "
        "test Acc / F1 | jev_test ECE | Auto Cov @ Prec (jev_test) | Latency p50/p95 | Size |"
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |")
    for mkey, m in report["models"].items():
        s = m["suites"]
        def fmt(name: str) -> str:
            if name not in s:
                return "—"
            return f"{s[name]['accuracy']*100:.1f}% / {s[name]['macro_f1']*100:.1f}%"
        jt = s.get("jev_test", {})
        ece = f"{jt['ece']:.3f}" if "ece" in jt else "—"
        if "auto_coverage" in jt:
            cov = f"{jt['auto_coverage']*100:.1f}% @ {jt['auto_precision']*100:.1f}%"
        else:
            op75 = jt.get("operating_points", {}).get("thr_75", {})
            cov = f"{op75.get('coverage', 0)*100:.1f}% @ {op75.get('precision', 0)*100:.1f}% (thr75)"
        lat = m["cpu_latency_ms"]
        lat_str = f"{lat['p50']:.1f} / {lat['p95']:.1f} ms"
        sz = f"{m['bundle_size_mb']:.1f} MB" if m["bundle_size_mb"] is not None else "remote API"
        print(
            f"| `{mkey}` | {fmt('jev_test')} | {fmt('gold_cases')} | {fmt('test_organic')} | "
            f"{fmt('test')} | {ece} | {cov} | {lat_str} | {sz} |"
        )


if __name__ == "__main__":
    main()
