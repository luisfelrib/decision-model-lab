#!/usr/bin/env python3
"""Phase 2: Fine-tune a compact Decoder LLM (Qwen3-0.6B / Qwen3.5-0.8B) as a
single-forward-pass deterministic Decision Model via 4-bit QLoRA.

Key design choices:
- Zero autoregressive generation, zero KV-cache: attaches a classification head
  (`score`) on top of the causal text backbone (automatically dropping vision
  weights on multimodal checkpoints such as `unsloth/Qwen3.5-0.8B`).
- 4-bit NF4 QLoRA + gradient checkpointing fits comfortably in 6 GB VRAM
  (NVIDIA GTX 1660 SUPER SM 7.5).
- Uses FP32 compute dtype by default on GTX 16xx (measured 4x faster than FP16
  on Turing GPUs without Tensor Cores); pass `--fp16` on RTX/T4/L4 GPUs.
- Uniform `(input_ids, attention_mask) -> logits` contract, strict val-only
  Temperature Scaling calibration (`calibrate_and_eval.py`), and optional LoRA
  merge into `checkpoint/` for ONNX INT8/Q4 export.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sysconfig
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch


def disable_triton_if_no_python_headers() -> None:
    """Prevent PyTorch 2.14+ native Triton bmm overrides from failing on hosts without python3-dev."""
    inc = sysconfig.get_path("include")
    if inc and (Path(inc) / "Python.h").exists():
        return
    try:
        import torch._native.registry as native_reg

        native_reg.deregister_op_overrides(disable_dsl_names="triton")
    except Exception:
        pass


disable_triton_if_no_python_headers()
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)

from calibrate_and_eval import compute_ece, evaluate_decision_system, softmax, top_two_stats
from train_encoder import LengthGroupedBatchSampler, TextDataset, load_jsonl, set_seed

CANDIDATE_LORA_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    # Qwen3.5 Gated DeltaNet (linear attention) projections
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
)


def detect_gpu_needs_fp32() -> bool:
    """GTX 16xx (Turing TU116, SM 7.5 without Tensor Cores) runs 4x faster in FP32."""
    if not torch.cuda.is_available():
        return True
    name = torch.cuda.get_device_name(0).upper()
    return "GTX 16" in name or "GTX 10" in name


def resolve_phase2_spec(model_key: str, registry_path: Path) -> dict[str, Any]:
    if registry_path.exists():
        raw = json.loads(registry_path.read_text(encoding="utf-8"))
        for section in ("phase2_models", "phase2_planned", "models"):
            table = raw.get(section, {})
            if model_key in table:
                return {"run_name": model_key, **table[model_key]}
    slug = model_key.replace("/", "__").lower()
    return {
        "run_name": slug,
        "hf_id": model_key,
        "family": "decision-llm",
        "max_length": 256,
        "batch_size": 4,
        "grad_accum": 4,
        "lr": 2e-4,
        "epochs": 4,
        "lora_r": 16,
        "lora_alpha": 32,
        "attn_implementation": "eager",
    }


def make_collate_fn(tokenizer: Any, max_length: int):
    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        texts = [b["text"] for b in batch]
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
            return_token_type_ids=False,
        )
        out: dict[str, torch.Tensor] = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
        }
        if "label" in batch[0]:
            out["labels"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        return out

    return collate


def load_base_decision_llm(
    hf_id: str,
    num_labels: int,
    label2id: dict[str, int],
    id2label: dict[int, str],
    compute_dtype: torch.dtype,
    quantize_4bit: bool,
    device_map: dict[str, Any] | None,
    attn_implementation: str = "eager",
) -> tuple[Any, torch.nn.Module]:
    tokenizer = AutoTokenizer.from_pretrained(hf_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    full_cfg = AutoConfig.from_pretrained(hf_id)
    is_qwen35_vl = getattr(full_cfg, "model_type", "") == "qwen3_5" and hasattr(full_cfg, "text_config")

    if is_qwen35_vl:
        from transformers import Qwen3_5TextForSequenceClassification

        cfg = full_cfg.text_config
        model_cls: Any = Qwen3_5TextForSequenceClassification
    else:
        cfg = full_cfg
        model_cls = AutoModelForSequenceClassification

    cfg.num_labels = num_labels
    cfg.label2id = label2id
    cfg.id2label = id2label
    cfg.pad_token_id = tokenizer.pad_token_id
    cfg.use_cache = False

    load_kwargs: dict[str, Any] = {
        "config": cfg,
        "attn_implementation": attn_implementation,
        "use_kernels": False,
        "dtype": compute_dtype,
    }
    if quantize_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    if device_map is not None:
        load_kwargs["device_map"] = device_map

    try:
        model = model_cls.from_pretrained(hf_id, **load_kwargs)
    except TypeError:
        load_kwargs.pop("use_kernels", None)
        model = model_cls.from_pretrained(hf_id, **load_kwargs)

    return tokenizer, model


def detect_lora_targets(model: torch.nn.Module) -> list[str]:
    found: set[str] = set()
    for name, module in model.named_modules():
        leaf = name.split(".")[-1]
        if leaf in CANDIDATE_LORA_MODULES and "Linear" in type(module).__name__:
            found.add(leaf)
    return sorted(found)


@torch.no_grad()
def predict_logits(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_fp16: bool,
) -> np.ndarray:
    model.eval()
    all_logits: list[np.ndarray] = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_fp16, dtype=torch.float16):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        all_logits.append(outputs.logits.detach().float().cpu().numpy())
    return np.concatenate(all_logits, axis=0)


@torch.no_grad()
def predict_logits_sorted(
    model: torch.nn.Module,
    texts: list[str],
    tokenizer: Any,
    max_length: int,
    batch_size: int,
    device: torch.device,
    use_fp16: bool,
) -> np.ndarray:
    """Sort by length for fast padded GPU inference, then restore original order."""
    model.eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    restored: list[np.ndarray | None] = [None] * len(texts)
    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        enc = tokenizer(
            [texts[i] for i in idxs],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
            return_token_type_ids=False,
        )
        input_ids = enc["input_ids"].to(device, non_blocking=True)
        attention_mask = enc["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_fp16, dtype=torch.float16):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits.detach().float().cpu().numpy()
        for j, orig_idx in enumerate(idxs):
            restored[orig_idx] = logits[j]
    return np.stack([x for x in restored if x is not None], axis=0)


def eval_extra_suite(
    name: str,
    rows: list[dict[str, Any]],
    logits: np.ndarray,
    labels: list[str],
    temperature: float,
    conf_thr: float,
    margin_thr: float,
) -> dict[str, Any]:
    label2id = {lbl: idx for idx, lbl in enumerate(labels)}
    y_true = np.array([label2id[r["label"]] for r in rows], dtype=np.int64)
    probs = softmax(logits / temperature)
    preds, conf, margin = top_two_stats(probs)
    acc = float(accuracy_score(y_true, preds))
    mf1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
    ece = float(compute_ece(probs, y_true))
    auto_mask = (conf >= conf_thr) & (margin >= margin_thr)
    auto_cov = float(np.mean(auto_mask))
    auto_prec = float(np.mean(preds[auto_mask] == y_true[auto_mask])) if np.any(auto_mask) else 0.0
    per_class = f1_score(y_true, preds, labels=list(range(len(labels))), average=None, zero_division=0)
    return {
        "suite": name,
        "n": len(rows),
        "accuracy": round(acc, 4),
        "macro_f1": round(mf1, 4),
        "ece": round(ece, 4),
        "auto_coverage": round(auto_cov, 4),
        "auto_precision": round(auto_prec, 4),
        "per_class_f1": {lbl: round(float(per_class[i]), 4) for i, lbl in enumerate(labels)},
    }


def dir_size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024 * 1024)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2: Fine-tune Qwen3/Qwen3.5 Decision LLM with 4-bit QLoRA")
    parser.add_argument("--model", type=str, required=True, help="Registry key or HF repo id (e.g. qwen3-0.6b-decision)")
    parser.add_argument("--run-name", type=str, default=None, help="Override artifact/result run directory name")
    parser.add_argument("--registry", type=Path, default=Path("configs/models.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/sample_ptbr"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--lora-r", type=int, default=None)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--max-train-samples", type=int, default=0, help="Optional cap on train rows for fast experiments (0 = all)")
    parser.add_argument(
        "--priority-jsonl",
        type=Path,
        default=None,
        help="Optional JSONL rows to always retain 100%% when --max-train-samples subsamples train.jsonl",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true", help="Use FP16 compute dtype (recommended only on Tensor Core GPUs)")
    parser.add_argument("--group-by-length", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--target-precision", type=float, default=0.95)
    parser.add_argument(
        "--merge-checkpoint",
        action="store_true",
        help="After training, merge LoRA weights into FP32 checkpoint/ for ONNX export",
    )
    parser.add_argument(
        "--eval-suite",
        action="append",
        default=[],
        help="Extra JSONL evaluation suites as name=path (can be repeated, e.g. gold_cases=data/real/.../gold_cases.jsonl)",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    spec = resolve_phase2_spec(args.model, args.registry)
    run_name = args.run_name or spec["run_name"]
    hf_id = spec["hf_id"]
    epochs = args.epochs or int(spec.get("epochs", 4))
    batch_size = args.batch_size or int(spec.get("batch_size", 4))
    grad_accum = args.grad_accum or int(spec.get("grad_accum", 4))
    lr = args.lr or float(spec.get("lr", 2e-4))
    max_length = args.max_length or int(spec.get("max_length", 256))
    lora_r = args.lora_r or int(spec.get("lora_r", 16))
    lora_alpha = args.lora_alpha or int(spec.get("lora_alpha", 32))
    attn_impl = str(spec.get("attn_implementation", "eager"))

    use_fp16 = bool(args.fp16) and torch.cuda.is_available()
    compute_dtype = torch.float16 if use_fp16 else torch.float32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = args.artifacts_dir / run_name
    adapter_dir = out_dir / "adapter"
    ckpt_dir = out_dir / "checkpoint"
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_jsonl(args.data_dir / "train.jsonl")
    val_rows = load_jsonl(args.data_dir / "val.jsonl")
    test_rows = load_jsonl(args.data_dir / "test.jsonl")
    ood_path = args.data_dir / "ood.jsonl"
    ood_rows = load_jsonl(ood_path) if ood_path.exists() else []

    if args.max_train_samples > 0 and len(train_rows) > args.max_train_samples:
        rng = random.Random(args.seed)
        priority_texts: set[str] = set()
        kept_priority: list[dict[str, str]] = []
        if args.priority_jsonl is not None and args.priority_jsonl.exists():
            p_rows = load_jsonl(args.priority_jsonl)
            priority_texts = {r["text"] for r in p_rows}
            kept_priority = [r for r in train_rows if r["text"] in priority_texts]
        remaining_pool = [r for r in train_rows if r["text"] not in priority_texts]
        budget = max(0, args.max_train_samples - len(kept_priority))
        by_lbl: dict[str, list[dict[str, str]]] = {}
        for r in remaining_pool:
            by_lbl.setdefault(r["label"], []).append(r)
        sampled: list[dict[str, str]] = list(kept_priority)
        frac = budget / max(1, len(remaining_pool))
        for lbl, grp in sorted(by_lbl.items()):
            k = max(1, int(round(len(grp) * frac)))
            rng.shuffle(grp)
            sampled.extend(grp[:k])
        rng.shuffle(sampled)
        train_rows = sampled
        print(
            f"[{run_name}] Stratified train subsample -> {len(train_rows)} rows "
            f"(retained {len(kept_priority)} priority rows)"
        )

    labels = sorted({r["label"] for r in train_rows})
    label2id = {lbl: idx for idx, lbl in enumerate(labels)}
    id2label = {idx: lbl for idx, lbl in enumerate(labels)}

    print(
        f"[{run_name}] Loading {hf_id} (4-bit QLoRA, compute={compute_dtype}, "
        f"r={lora_r}, max_len={max_length}, bs={batch_size}x{grad_accum}, epochs={epochs})..."
    )
    tokenizer, base_model = load_base_decision_llm(
        hf_id=hf_id,
        num_labels=len(labels),
        label2id=label2id,
        id2label=id2label,
        compute_dtype=compute_dtype,
        quantize_4bit=(device.type == "cuda"),
        device_map={"": 0} if device.type == "cuda" else None,
        attn_implementation=attn_impl,
    )

    if device.type == "cuda":
        base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)

    target_modules = detect_lora_targets(base_model)
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="SEQ_CLS",
        target_modules=target_modules,
        modules_to_save=["score"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    collate_fn = make_collate_fn(tokenizer, max_length=max_length)
    pin_mem = device.type == "cuda"
    train_texts = [r["text"] for r in train_rows]
    train_ds = TextDataset(train_texts, [label2id[r["label"]] for r in train_rows])
    if args.group_by_length:
        train_sampler = LengthGroupedBatchSampler([len(t) for t in train_texts], batch_size=batch_size, seed=args.seed)
        train_loader = DataLoader(train_ds, batch_sampler=train_sampler, collate_fn=collate_fn, pin_memory=pin_mem)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, pin_memory=pin_mem)

    eval_bs = max(batch_size * 2, 8)
    val_loader = DataLoader(
        TextDataset([r["text"] for r in val_rows], [label2id[r["label"]] for r in val_rows]),
        batch_size=eval_bs,
        shuffle=False,
        collate_fn=collate_fn,
        pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        TextDataset([r["text"] for r in test_rows], [label2id[r["label"]] for r in test_rows]),
        batch_size=eval_bs,
        shuffle=False,
        collate_fn=collate_fn,
        pin_memory=pin_mem,
    )
    ood_loader = (
        DataLoader(
            TextDataset([r["text"] for r in ood_rows]),
            batch_size=eval_bs,
            shuffle=False,
            collate_fn=collate_fn,
            pin_memory=pin_mem,
        )
        if ood_rows
        else None
    )

    val_y = np.array([label2id[r["label"]] for r in val_rows], dtype=np.int64)
    test_y = np.array([label2id[r["label"]] for r in test_rows], dtype=np.int64)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps = steps_per_epoch * epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(total_steps * 0.08)),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    best_val_f1 = -1.0
    history: list[dict[str, float]] = []
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        valid_steps = 0
        log_every = min(400, max(1, len(train_loader) // 4))
        ep_t0 = time.perf_counter()

        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            target = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_fp16, dtype=torch.float16):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=target)
                loss = outputs.loss / grad_accum

            if torch.isnan(loss) or torch.isinf(loss):
                raise FloatingPointError(f"NaN/Inf loss at epoch {epoch} step {step}")

            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * grad_accum
            valid_steps += 1

            if step % grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if (not use_fp16) or (scaler.get_scale() >= scale_before):
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if len(train_loader) >= 100 and step % log_every == 0 and step < len(train_loader):
                elapsed = time.perf_counter() - ep_t0
                sps = (step * batch_size) / max(elapsed, 1e-6)
                vram = torch.cuda.memory_allocated() / (1024 * 1024) if device.type == "cuda" else 0.0
                print(
                    f"[{run_name}] epoch {epoch}/{epochs} step {step}/{len(train_loader)} "
                    f"| loss={running_loss / valid_steps:.4f} | {sps:.1f} samp/s | vram={vram:.0f}MB",
                    flush=True,
                )

        val_logits_ep = predict_logits_sorted(
            model, [r["text"] for r in val_rows], tokenizer, max_length, eval_bs, device, use_fp16
        )
        val_preds_ep = np.argmax(val_logits_ep, axis=-1)
        val_f1 = float(f1_score(val_y, val_preds_ep, average="macro", zero_division=0))
        avg_loss = running_loss / max(valid_steps, 1)
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 4), "val_macro_f1": round(val_f1, 4)})
        print(
            f"[{run_name}] epoch {epoch}/{epochs} | train_loss={avg_loss:.4f} | "
            f"val_macro_f1={val_f1:.4f} | elapsed={time.perf_counter()-ep_t0:.1f}s",
            flush=True,
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            model.save_pretrained(adapter_dir)
            tokenizer.save_pretrained(adapter_dir)

    train_seconds = time.perf_counter() - t0
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if device.type == "cuda" else 0.0

    # Reload best LoRA adapter on top of clean 4-bit base model for final logits
    del model, base_model, optimizer, scheduler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    _, eval_base = load_base_decision_llm(
        hf_id=hf_id,
        num_labels=len(labels),
        label2id=label2id,
        id2label=id2label,
        compute_dtype=compute_dtype,
        quantize_4bit=(device.type == "cuda"),
        device_map={"": 0} if device.type == "cuda" else None,
        attn_implementation=attn_impl,
    )
    best_model = PeftModel.from_pretrained(eval_base, adapter_dir)
    best_model.eval()

    val_logits = predict_logits_sorted(
        best_model, [r["text"] for r in val_rows], tokenizer, max_length, eval_bs, device, use_fp16
    )
    test_logits = predict_logits_sorted(
        best_model, [r["text"] for r in test_rows], tokenizer, max_length, eval_bs, device, use_fp16
    )
    ood_logits = (
        predict_logits_sorted(best_model, [r["text"] for r in ood_rows], tokenizer, max_length, eval_bs, device, use_fp16)
        if ood_rows
        else None
    )

    np.save(out_dir / "val_logits.npy", val_logits)
    np.save(out_dir / "val_y.npy", val_y)
    np.save(out_dir / "test_logits.npy", test_logits)
    np.save(out_dir / "test_y.npy", test_y)
    if ood_logits is not None:
        np.save(out_dir / "ood_logits.npy", ood_logits)

    eval_report = evaluate_decision_system(
        labels=labels,
        val_logits=val_logits,
        val_y=val_y,
        test_logits=test_logits,
        test_y=test_y,
        ood_logits=ood_logits,
        target_precision=args.target_precision,
    )

    # Evaluate optional extra suites (e.g. gold_cases, jev_test, slang_suite)
    extra_suite_reports: dict[str, Any] = {}
    temp = float(eval_report["temperature"])
    conf_thr = float(eval_report["routing"]["confidence_threshold"])
    margin_thr = float(eval_report["routing"]["margin_threshold"])
    for item in args.eval_suite:
        if "=" not in item:
            raise ValueError(f"--eval-suite must be name=path, got: {item}")
        sname, spath_str = item.split("=", 1)
        srows = load_jsonl(Path(spath_str))
        slogits = predict_logits_sorted(
            best_model, [r["text"] for r in srows], tokenizer, max_length, eval_bs, device, use_fp16
        )
        np.save(out_dir / f"{sname}_logits.npy", slogits)
        srep = eval_extra_suite(sname, srows, slogits, labels, temp, conf_thr, margin_thr)
        extra_suite_reports[sname] = srep
        print(
            f"[{run_name}] suite={sname} (n={srep['n']}) | acc={srep['accuracy']*100:.2f}% | "
            f"macro_f1={srep['macro_f1']*100:.2f}% | ece={srep['ece']:.4f} | "
            f"auto_cov={srep['auto_coverage']*100:.1f}% @ prec={srep['auto_precision']*100:.1f}%"
        )

    # Measure single-message GPU latency on 50 test samples
    gpu_lats: list[float] = []
    if device.type == "cuda":
        sample_texts = [r["text"] for r in test_rows[:50]]
        for txt in sample_texts[:5]:
            enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=max_length).to(device)
            with torch.no_grad():
                _ = best_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        torch.cuda.synchronize()
        for txt in sample_texts:
            enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=max_length).to(device)
            t_s = time.perf_counter()
            with torch.no_grad():
                _ = best_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            torch.cuda.synchronize()
            gpu_lats.append((time.perf_counter() - t_s) * 1000.0)

    # Optional: merge LoRA adapter into full FP32 weights on CPU for ONNX export
    merged_size_mb: float | None = None
    if args.merge_checkpoint:
        del best_model, eval_base
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[{run_name}] Merging LoRA into FP32 CPU checkpoint -> {ckpt_dir}")
        _, cpu_base = load_base_decision_llm(
            hf_id=hf_id,
            num_labels=len(labels),
            label2id=label2id,
            id2label=id2label,
            compute_dtype=torch.float32,
            quantize_4bit=False,
            device_map=None,
            attn_implementation=attn_impl,
        )
        peft_cpu = PeftModel.from_pretrained(cpu_base, adapter_dir)
        merged = peft_cpu.merge_and_unload()
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(ckpt_dir)
        tokenizer.save_pretrained(ckpt_dir)
        merged_size_mb = round(dir_size_mb(ckpt_dir), 2)
        del merged, peft_cpu, cpu_base
        gc.collect()

    train_meta = {
        "run_name": run_name,
        "hf_id": hf_id,
        "family": "decision-llm",
        "trust_remote_code": False,
        "attn_implementation": attn_impl,
        "max_length": max_length,
        "labels": labels,
        "fp16_used": use_fp16,
        "qlora": {"r": lora_r, "alpha": lora_alpha, "target_modules": target_modules},
        "train_rows": len(train_rows),
        "train_seconds": round(train_seconds, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "adapter_size_mb": round(dir_size_mb(adapter_dir), 2),
        "merged_checkpoint_mb": merged_size_mb,
        "gpu_q4_latency_ms": {
            "p50": round(float(np.percentile(gpu_lats, 50)), 2) if gpu_lats else 0.0,
            "p95": round(float(np.percentile(gpu_lats, 95)), 2) if gpu_lats else 0.0,
        },
        "history": history,
    }
    decision_meta = {
        "model_name": run_name,
        "hf_id": hf_id,
        "max_length": max_length,
        "labels": labels,
        "temperature": eval_report["temperature"],
        "confidence_threshold": eval_report["routing"]["confidence_threshold"],
        "margin_threshold": eval_report["routing"]["margin_threshold"],
        "fallback_label": "FALLBACK",
    }

    (out_dir / "train_meta.json").write_text(
        json.dumps(train_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "decision_meta.json").write_text(
        json.dumps(decision_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "eval_report.json").write_text(
        json.dumps(eval_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if extra_suite_reports:
        (out_dir / "extra_suites.json").write_text(
            json.dumps(extra_suite_reports, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    # Also write a results/<run>.json summary (updated by export_onnx.py if exported)
    summary = {
        "run_name": run_name,
        "model_id": hf_id,
        "family": "decision-llm",
        "train_seconds": train_meta["train_seconds"],
        "peak_vram_mb": train_meta["peak_vram_mb"],
        "bundle_size_mb": train_meta["adapter_size_mb"],
        "fits_500mb_budget": False,
        "cpu_latency_ms": {"p50": 0.0, "p95": 0.0, "mean": 0.0},
        "gpu_q4_latency_ms": train_meta["gpu_q4_latency_ms"],
        "onnx_parity": None,
        "eval": eval_report,
        "extra_suites": extra_suite_reports,
        "rss_mb": round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1),
    }
    (args.results_dir / f"{run_name}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(
        f"[{run_name}] DONE in {train_seconds:.1f}s (peak VRAM {peak_vram_mb:.0f} MB) | "
        f"test_macro_f1={eval_report['test_macro_f1']:.4f} | "
        f"ECE={eval_report['test_ece_before']:.3f}->{eval_report['test_ece_after']:.3f} | "
        f"auto_cov={eval_report['routing']['test_auto_coverage']*100:.1f}% @ "
        f"prec={eval_report['routing']['test_auto_precision']*100:.1f}%"
    )


if __name__ == "__main__":
    main()
