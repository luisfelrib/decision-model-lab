#!/usr/bin/env python3
"""Unified CLI for decision-model-lab: init, train, update (flywheel), list, and serve.

Manages date-versioned private local workspaces (all git-ignored):
  data/real/YYYY-MM-DD_<name>/
  artifacts/YYYY-MM-DD_<name>/
  results/YYYY-MM-DD_<name>/

Examples:
  .venv/bin/python scripts/lab_cli.py init --name atendimento_saas
  .venv/bin/python scripts/lab_cli.py train --run 2026-12-12_atendimento_saas --mode multiturn --model bertimbau-base
  .venv/bin/python scripts/lab_cli.py update --base-run 2026-12-12_atendimento_saas --out-run 2027-01-10_atendimento_saas_v2 --new-data fallbacks_rotulados.jsonl
  .venv/bin/python scripts/lab_cli.py list
  .venv/bin/python scripts/lab_cli.py serve --bundle artifacts/2026-12-12_atendimento_saas/bertimbau-base/bundle
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

from prepare_jev_dataset import format_router_input, mask_pii, normalize_ws

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_BIN = sys.executable


def _run(cmd: list[str], env_extra: dict[str, str] | None = None) -> None:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    if env_extra:
        env.update(env_extra)
    print(f"\n$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True)


def _should_force_fp32() -> bool:
    """Detect GTX 16xx (TU116/TU117 without Tensor Cores) where FP32 is ~5x faster."""
    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0).upper()
            if "GTX 16" in name or "1660" in name or "1650" in name:
                print(f"[lab-cli] Detected {name} (no Tensor Cores) -> enabling --no-fp16 (FP32, ~5x faster).")
                return True
    except Exception:
        pass
    return False


def _extract_norm_msg(text: str) -> str:
    for line in text.splitlines():
        if line.startswith("mensagem: "):
            return normalize_ws(mask_pii(line[len("mensagem: "):])).lower()
    return normalize_ws(mask_pii(text)).lower()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _normalize_incoming_row(obj: dict[str, Any]) -> dict[str, str] | None:
    """Accept either {text, label} or multi-turn {message, current_context, recent_turns, expected}."""
    if "text" in obj and ("label" in obj or "expected" in obj):
        text = str(obj["text"]).strip()
        label = str(obj.get("label") or obj.get("expected") or "").strip()
        if text and label:
            return {"text": text, "label": label}
        return None
    if "message" in obj and ("expected" in obj or "label" in obj):
        label = str(obj.get("expected") or obj.get("label") or "").strip()
        if not label:
            return None
        formatted = format_router_input(
            message=str(obj["message"]),
            current_context=obj.get("current_context"),
            recent_turns=obj.get("recent_turns"),
        )
        return {"text": formatted, "label": label}
    return None


def cmd_init(args: argparse.Namespace) -> None:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", args.name.strip()).strip("_").lower()
    if not slug:
        raise SystemExit("Invalid --name")
    day = args.date or date.today().isoformat()
    run_tag = f"{day}_{slug}"

    raw_dir = REPO_ROOT / "data" / "real" / run_tag / "raw"
    split_dir = REPO_ROOT / "data" / "real" / run_tag / "split"
    art_dir = REPO_ROOT / "artifacts" / run_tag
    res_dir = REPO_ROOT / "results" / run_tag

    for d in (raw_dir, split_dir, art_dir, res_dir):
        d.mkdir(parents=True, exist_ok=True)

    guide = (
        f"Local private workspace: {run_tag} (git-ignored)\n\n"
        "Place your raw JSONL files inside raw/:\n"
        "  - Single-turn mode: raw/messages.jsonl  ({\"text\": ..., \"label\": ..., \"created_at\": ...})\n"
        "  - Multi-turn mode : raw/turns.jsonl     ({\"session_id\", \"message\", \"current_context\", \"recent_turns\", \"expected\", ...})\n"
        "  - Optional gold   : raw/gold_cases.jsonl\n\n"
        "Next command:\n"
        f"  .venv/bin/python scripts/lab_cli.py train --run {run_tag} --mode multiturn --model bertimbau-base\n"
    )
    (raw_dir.parent / "README.txt").write_text(guide, encoding="utf-8")
    print(f"[init] Created local git-ignored workspace: {run_tag}")
    print(f"  raw      : {raw_dir.relative_to(REPO_ROOT)}")
    print(f"  split    : {split_dir.relative_to(REPO_ROOT)}")
    print(f"  artifacts: {art_dir.relative_to(REPO_ROOT)}")
    print(f"  results  : {res_dir.relative_to(REPO_ROOT)}")


def _train_and_export(
    run_tag: str,
    split_dir: Path,
    art_dir: Path,
    res_dir: Path,
    model: str,
    epochs: int,
    batch_size: int,
    grad_accum: int,
    lr: float | None,
    max_length: int,
    target_precision: float,
    force_fp32: bool,
    quantize_embeddings: bool,
    skip_baseline: bool,
) -> None:
    if not skip_baseline:
        _run(
            [
                PYTHON_BIN,
                "scripts/train_baseline.py",
                "--data-dir",
                str(split_dir),
                "--out-dir",
                str(art_dir / "tfidf-logreg"),
                "--results-dir",
                str(res_dir),
                "--target-precision",
                str(target_precision),
            ]
        )

    train_cmd = [
        PYTHON_BIN,
        "scripts/train_encoder.py",
        "--model",
        model,
        "--data-dir",
        str(split_dir),
        "--artifacts-dir",
        str(art_dir),
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch_size),
        "--grad-accum",
        str(grad_accum),
        "--max-length",
        str(max_length),
        "--target-precision",
        str(target_precision),
    ]
    if lr is not None:
        train_cmd.extend(["--lr", str(lr)])
    if force_fp32 or _should_force_fp32():
        train_cmd.append("--no-fp16")
    _run(train_cmd)

    export_cmd = [
        PYTHON_BIN,
        "scripts/export_onnx.py",
        "--run-name",
        model,
        "--data-dir",
        str(split_dir),
        "--artifacts-dir",
        str(art_dir),
        "--results-dir",
        str(res_dir),
        "--max-parity-samples",
        "500",
    ]
    if quantize_embeddings:
        export_cmd.append("--quantize-embeddings")
    _run(export_cmd)

    if (split_dir / "jev_test.jsonl").exists() and (split_dir / "gold_cases.jsonl").exists():
        eval_models = [model] if skip_baseline else ["tfidf-logreg", model]
        _run(
            [
                PYTHON_BIN,
                "scripts/eval_jev_suite.py",
                "--data-dir",
                str(split_dir),
                "--artifacts-dir",
                str(art_dir),
                "--results-dir",
                str(res_dir),
                "--models",
                *eval_models,
            ]
        )

    bundle = art_dir / model / "bundle"
    print(f"\n[done] Run '{run_tag}' finished! Production ONNX INT8 bundle: {bundle.relative_to(REPO_ROOT)}")
    print(f"       Test in Chat POC: MODEL_BUNDLE={bundle.relative_to(REPO_ROOT)} docker compose up --build")


def cmd_train(args: argparse.Namespace) -> None:
    run_tag = args.run
    base_data = REPO_ROOT / "data" / "real" / run_tag
    raw_dir = base_data / "raw"
    split_dir = base_data / "split"
    art_dir = REPO_ROOT / "artifacts" / run_tag
    res_dir = REPO_ROOT / "results" / run_tag

    if not args.skip_prepare:
        if args.mode == "multiturn":
            prep_cmd = [
                PYTHON_BIN,
                "scripts/prepare_jev_dataset.py",
                "--input-dir",
                str(raw_dir),
                "--out-dir",
                str(split_dir),
                "--max-prefix-count",
                str(args.max_prefix_count),
            ]
            if args.cutoff_utc:
                prep_cmd.extend(["--cutoff-utc", args.cutoff_utc])
            if args.backfill_pre_cutoff_labels:
                prep_cmd.extend(["--backfill-pre-cutoff-labels", *args.backfill_pre_cutoff_labels])
            if args.burst_prefixes:
                prep_cmd.extend(["--burst-prefixes", *args.burst_prefixes])
            _run(prep_cmd)
        else:
            input_file = args.input or (raw_dir / "messages.jsonl")
            prep_cmd = [
                PYTHON_BIN,
                "scripts/prepare_data.py",
                "--input",
                str(input_file),
                "--out-dir",
                str(split_dir),
                "--text-col",
                args.text_col,
                "--label-col",
                args.label_col,
            ]
            if args.time_col:
                prep_cmd.extend(["--time-col", args.time_col])
            if args.ood_label:
                prep_cmd.extend(["--ood-label", args.ood_label])
            _run(prep_cmd)

    _train_and_export(
        run_tag=run_tag,
        split_dir=split_dir,
        art_dir=art_dir,
        res_dir=res_dir,
        model=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        max_length=args.max_length,
        target_precision=args.target_precision,
        force_fp32=args.no_fp16,
        quantize_embeddings=args.quantize_embeddings,
        skip_baseline=args.skip_baseline,
    )


def cmd_update(args: argparse.Namespace) -> None:
    """Expand/update a previous dated run with new labeled data, fallbacks, or synthetic rules."""
    base_split = REPO_ROOT / "data" / "real" / args.base_run / "split"
    if not (base_split / "train.jsonl").exists():
        raise SystemExit(f"Base split not found: {base_split / 'train.jsonl'}")

    out_run = args.out_run
    out_split = REPO_ROOT / "data" / "real" / out_run / "split"
    art_dir = REPO_ROOT / "artifacts" / out_run
    res_dir = REPO_ROOT / "results" / out_run
    out_split.mkdir(parents=True, exist_ok=True)

    # Copy held-out evaluation splits identically so before vs after comparison is 100% honest
    forbidden_msgs: set[str] = set()
    for eval_file in ("val.jsonl", "test.jsonl", "ood.jsonl", "jev_test.jsonl", "gold_cases.jsonl"):
        src = base_split / eval_file
        if src.exists():
            shutil.copy2(src, out_split / eval_file)
            if eval_file in ("val.jsonl", "test.jsonl", "gold_cases.jsonl"):
                for r in _load_jsonl(src):
                    forbidden_msgs.add(_extract_norm_msg(r["text"]))

    base_train = _load_jsonl(base_split / "train.jsonl")
    seen_pairs = {(r["text"], r["label"]) for r in base_train}
    added_new: list[dict[str, str]] = []
    blocked_leakage = 0
    dups_skipped = 0

    for extra_path in list(args.new_data or []) + list(args.synth or []):
        for raw in _load_jsonl(Path(extra_path)):
            norm_row = _normalize_incoming_row(raw)
            if norm_row is None:
                continue
            if _extract_norm_msg(norm_row["text"]) in forbidden_msgs:
                blocked_leakage += 1
                continue
            key = (norm_row["text"], norm_row["label"])
            if key in seen_pairs:
                dups_skipped += 1
                continue
            seen_pairs.add(key)
            added_new.append(norm_row)

    # Optional gentle minority-class upsampling (e.g. --upsample-label returns:2)
    upsampled: list[dict[str, str]] = []
    for spec in args.upsample_label or []:
        lbl, _, mult_str = spec.partition(":")
        mult = max(1, int(mult_str or "2"))
        if mult > 1:
            matching = [r for r in base_train if r["label"] == lbl]
            for _ in range(mult - 1):
                upsampled.extend(matching)

    combined = list(base_train) + upsampled + added_new
    rng = random.Random(args.seed)
    rng.shuffle(combined)
    _write_jsonl(out_split / "train.jsonl", combined)

    update_report = {
        "mode": "flywheel_update",
        "base_run": args.base_run,
        "out_run": out_run,
        "base_train_rows": len(base_train),
        "new_rows_added": len(added_new),
        "upsampled_rows_added": len(upsampled),
        "leakage_rows_blocked": blocked_leakage,
        "duplicate_rows_skipped": dups_skipped,
        "total_train_rows": len(combined),
        "train_per_label": dict(sorted(Counter(r["label"] for r in combined).items())),
    }
    (out_split / "dataset_report.json").write_text(
        json.dumps(update_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(update_report, indent=2, ensure_ascii=False))

    if args.prepare_only:
        return

    _train_and_export(
        run_tag=out_run,
        split_dir=out_split,
        art_dir=art_dir,
        res_dir=res_dir,
        model=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        max_length=args.max_length,
        target_precision=args.target_precision,
        force_fp32=args.no_fp16,
        quantize_embeddings=args.quantize_embeddings,
        skip_baseline=args.skip_baseline,
    )

    # Print Before vs After delta when base result exists
    old_res_path = REPO_ROOT / "results" / args.base_run / f"{args.model}.json"
    new_res_path = res_dir / f"{args.model}.json"
    if old_res_path.exists() and new_res_path.exists():
        old_ev = json.loads(old_res_path.read_text(encoding="utf-8"))["eval"]
        new_ev = json.loads(new_res_path.read_text(encoding="utf-8"))["eval"]
        print("\n=== BEFORE vs AFTER UPDATE ===")
        print(
            f"  {args.base_run:32s} | Macro-F1={old_ev['test_macro_f1']*100:.2f}% | "
            f"Acc={old_ev['test_accuracy']*100:.2f}% | ECE={old_ev['test_ece_after']:.3f}"
        )
        print(
            f"  {out_run:32s} | Macro-F1={new_ev['test_macro_f1']*100:.2f}% | "
            f"Acc={new_ev['test_accuracy']*100:.2f}% | ECE={new_ev['test_ece_after']:.3f}"
        )


def cmd_list(_args: argparse.Namespace) -> None:
    print("=== LOCAL PRIVATE DATASETS (data/real/) ===")
    real_root = REPO_ROOT / "data" / "real"
    if real_root.exists():
        for d in sorted(p for p in real_root.iterdir() if p.is_dir()):
            rep_file = d / "split" / "dataset_report.json"
            if not rep_file.exists():
                rep_file = d / "dataset_report.json"
            info = ""
            if rep_file.exists():
                rep = json.loads(rep_file.read_text(encoding="utf-8"))
                counts = rep.get("counts") or {"train": rep.get("total_train_rows")}
                info = f" | counts={counts}"
            print(f"  - {d.name}{info}")
    else:
        print("  (none yet — run: lab_cli.py init --name <domain>)")

    print("\n=== EXPORTED ONNX BUNDLES (artifacts/) ===")
    art_root = REPO_ROOT / "artifacts"
    bundles = sorted(art_root.rglob("bundle")) if art_root.exists() else []
    if bundles:
        for b in bundles:
            if not (b / "model_int8.onnx").exists():
                continue
            size_mb = sum(f.stat().st_size for f in b.rglob("*") if f.is_file()) / (1024 * 1024)
            meta = json.loads((b / "decision_meta.json").read_text(encoding="utf-8"))
            print(
                f"  - {b.relative_to(REPO_ROOT)} | {size_mb:.1f} MB | "
                f"classes={len(meta['labels'])} | thr={meta['confidence_threshold']}"
            )
    else:
        print("  (none yet)")


def cmd_serve(args: argparse.Namespace) -> None:
    if args.down:
        _run(["docker", "compose", "--profile", "node", "down"])
        return

    bundle = Path(args.bundle)
    if not (REPO_ROOT / bundle / "model_int8.onnx").exists():
        raise SystemExit(f"ONNX bundle not found at {bundle}/model_int8.onnx")

    cmd = ["docker", "compose"]
    if args.stack in ("node", "both"):
        cmd.extend(["--profile", "node"])
    cmd.extend(["up", "--build", "-d"])
    if args.stack == "node":
        cmd.append("router-node")
    elif args.stack == "py":
        cmd.append("router-py")

    _run(cmd, env_extra={"MODEL_BUNDLE": str(bundle)})
    if args.stack in ("py", "both"):
        print("\nChat POC (Python FastAPI): http://localhost:8000")
    if args.stack in ("node", "both"):
        print("Chat POC (Node/TS)       : http://localhost:8080")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lab_cli.py",
        description="decision-model-lab CLI — manage dated datasets, train, update (flywheel), and serve CPU Chat POC.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Create a dated git-ignored private workspace")
    p_init.add_argument("--name", required=True, help="Domain/project slug (e.g. suporte_eventos)")
    p_init.add_argument("--date", default=None, help="Override date prefix (YYYY-MM-DD, defaults to today)")
    p_init.set_defaults(func=cmd_init)

    p_train = sub.add_parser("train", help="Prepare splits, train baseline + encoder, calibrate, and export ONNX INT8")
    p_train.add_argument("--run", required=True, help="Dated run folder name under data/real/ (e.g. 2026-12-12_suporte)")
    p_train.add_argument("--mode", choices=["single", "multiturn"], default="multiturn")
    p_train.add_argument("--model", default="bertimbau-base", help="Model key in configs/models.json")
    p_train.add_argument("--input", type=Path, default=None, help="Single-turn JSONL path (defaults to raw/messages.jsonl)")
    p_train.add_argument("--text-col", default="text")
    p_train.add_argument("--label-col", default="label")
    p_train.add_argument("--time-col", default=None)
    p_train.add_argument("--ood-label", default=None)
    p_train.add_argument("--cutoff-utc", default=None)
    p_train.add_argument("--max-prefix-count", type=int, default=300)
    p_train.add_argument("--backfill-pre-cutoff-labels", nargs="*", default=[])
    p_train.add_argument("--burst-prefixes", nargs="*", default=[])
    p_train.add_argument("--epochs", type=int, default=3)
    p_train.add_argument("--batch-size", type=int, default=8)
    p_train.add_argument("--grad-accum", type=int, default=4)
    p_train.add_argument("--lr", type=float, default=None)
    p_train.add_argument("--max-length", type=int, default=256)
    p_train.add_argument("--target-precision", type=float, default=0.95)
    p_train.add_argument("--no-fp16", action="store_true")
    p_train.add_argument("--quantize-embeddings", action="store_true")
    p_train.add_argument("--skip-prepare", action="store_true")
    p_train.add_argument("--skip-baseline", action="store_true")
    p_train.set_defaults(func=cmd_train)

    p_upd = sub.add_parser("update", help="Data Flywheel: expand a dated run with new labeled/fallback/synthetic data & retrain")
    p_upd.add_argument("--base-run", required=True, help="Existing run folder under data/real/")
    p_upd.add_argument("--out-run", required=True, help="New dated run folder name (e.g. 2027-01-15_suporte_v2)")
    p_upd.add_argument("--new-data", nargs="*", default=[], help="New labeled JSONL files (or labeled fallback logs)")
    p_upd.add_argument("--synth", nargs="*", default=[], help="Optional playbook-distilled synthetic JSONL files")
    p_upd.add_argument("--upsample-label", nargs="*", default=[], help="Optional minority upsample specs like 'classe:2'")
    p_upd.add_argument("--model", default="bertimbau-base")
    p_upd.add_argument("--epochs", type=int, default=3)
    p_upd.add_argument("--batch-size", type=int, default=8)
    p_upd.add_argument("--grad-accum", type=int, default=4)
    p_upd.add_argument("--lr", type=float, default=None)
    p_upd.add_argument("--max-length", type=int, default=256)
    p_upd.add_argument("--target-precision", type=float, default=0.95)
    p_upd.add_argument("--no-fp16", action="store_true")
    p_upd.add_argument("--quantize-embeddings", action="store_true")
    p_upd.add_argument("--skip-baseline", action="store_true")
    p_upd.add_argument("--prepare-only", action="store_true", help="Only build merged zero-leakage split without training")
    p_upd.add_argument("--seed", type=int, default=42)
    p_upd.set_defaults(func=cmd_update)

    p_list = sub.add_parser("list", help="List local dated datasets and exported ONNX bundles")
    p_list.set_defaults(func=cmd_list)

    p_srv = sub.add_parser("serve", help="Launch or stop the CPU Docker Compose Chat POC")
    p_srv.add_argument("--bundle", default="artifacts/bertimbau-base/bundle", help="Path to ONNX bundle dir")
    p_srv.add_argument("--stack", choices=["py", "node", "both"], default="py")
    p_srv.add_argument("--down", action="store_true", help="Stop running Chat POC containers")
    p_srv.set_defaults(func=cmd_serve)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
