#!/usr/bin/env python3
"""Fine-tune a Hugging Face encoder (BERTimbau, mmBERT, EuroBERT, etc.) for PT-BR decisions.

Designed for 6 GB consumer GPUs (NVIDIA GTX 1660 SUPER SM 7.5) and cloud T4/L4 GPUs:
- Uniform (input_ids, attention_mask) interface across BERT, ModernBERT/mmBERT, and EuroBERT.
- Cosine LR schedule with warmup, weight decay, gradient clipping, and best-val-F1 checkpointing.
- Exports raw val/test/ood logits so calibration (Temperature Scaling) is fit strictly on val.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import BatchSampler, DataLoader, Dataset, Sampler
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

from calibrate_and_eval import evaluate_decision_system


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class TextDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int] | None = None) -> None:
        self.texts = texts
        self.labels = labels

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {"text": self.texts[idx]}
        if self.labels is not None:
            item["label"] = self.labels[idx]
        return item


class LengthGroupedBatchSampler(Sampler[list[int]]):
    """Groups similarly-sized texts into batches to minimize padding waste (2-3x faster)."""

    def __init__(self, lengths: list[int], batch_size: int, seed: int = 42, mega_mult: int = 64) -> None:
        self.lengths = lengths
        self.batch_size = batch_size
        self.seed = seed
        self.mega_size = batch_size * mega_mult
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        indices = list(range(len(self.lengths)))
        rng.shuffle(indices)
        batches: list[list[int]] = []
        for start in range(0, len(indices), self.mega_size):
            chunk = indices[start : start + self.mega_size]
            chunk.sort(key=lambda i: self.lengths[i], reverse=True)
            for b_start in range(0, len(chunk), self.batch_size):
                batches.append(chunk[b_start : b_start + self.batch_size])
        rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)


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


def load_hf_model(
    hf_id: str,
    num_labels: int,
    label2id: dict[str, int],
    id2label: dict[int, str],
    trust_remote_code: bool,
    attn_implementation: str,
) -> tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=trust_remote_code, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.sep_token

    config = AutoConfig.from_pretrained(
        hf_id,
        num_labels=num_labels,
        label2id=label2id,
        id2label=id2label,
        trust_remote_code=trust_remote_code,
    )
    if getattr(config, "pad_token_id", None) is None and tokenizer.pad_token_id is not None:
        config.pad_token_id = tokenizer.pad_token_id

    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            hf_id,
            config=config,
            trust_remote_code=trust_remote_code,
            attn_implementation=attn_implementation,
            use_kernels=False,
            dtype=torch.float32,
        )
    except (TypeError, ValueError):
        model = AutoModelForSequenceClassification.from_pretrained(
            hf_id,
            config=config,
            trust_remote_code=trust_remote_code,
            dtype=torch.float32,
        )
    return tokenizer, model


def resolve_model_spec(model_key: str, registry_path: Path) -> dict[str, Any]:
    if registry_path.exists():
        reg = json.loads(registry_path.read_text(encoding="utf-8")).get("models", {})
        if model_key in reg:
            return {"run_name": model_key, **reg[model_key]}
    # Allow passing a raw Hugging Face ID directly
    slug = model_key.replace("/", "__").lower()
    return {
        "run_name": slug,
        "hf_id": model_key,
        "family": "encoder",
        "trust_remote_code": True,
        "max_length": 256,
        "batch_size": 16,
        "grad_accum": 1,
        "lr": 3e-5,
        "epochs": 6,
        "attn_implementation": "eager",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune PT-BR decision encoder")
    parser.add_argument("--model", type=str, required=True, help="Registry key in configs/models.json or HF repo id")
    parser.add_argument("--run-name", type=str, default=None, help="Optional override for output run directory name")
    parser.add_argument("--registry", type=Path, default=Path("configs/models.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/sample_ptbr"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-fp16", action="store_true", help="Force FP32 training (5x faster on GTX 16xx without Tensor Cores)")
    parser.add_argument("--group-by-length", action=argparse.BooleanOptionalAction, default=True, help="Group batches by text length to cut padding waste")
    parser.add_argument("--label-smoothing", type=float, default=0.0, help="Cross-entropy label smoothing (e.g. 0.05 helps against noisy historical labels)")
    parser.add_argument("--target-precision", type=float, default=0.95)
    args = parser.parse_args()

    set_seed(args.seed)
    spec = resolve_model_spec(args.model, args.registry)
    run_name = args.run_name or spec["run_name"]
    hf_id = spec["hf_id"]
    epochs = args.epochs or int(spec["epochs"])
    batch_size = args.batch_size or int(spec["batch_size"])
    grad_accum = args.grad_accum or int(spec["grad_accum"])
    lr = args.lr or float(spec["lr"])
    max_length = args.max_length or int(spec["max_length"])
    trust_remote_code = bool(spec.get("trust_remote_code", False))
    attn_impl = str(spec.get("attn_implementation", "eager"))

    out_dir = args.artifacts_dir / run_name
    ckpt_dir = out_dir / "checkpoint"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_jsonl(args.data_dir / "train.jsonl")
    val_rows = load_jsonl(args.data_dir / "val.jsonl")
    test_rows = load_jsonl(args.data_dir / "test.jsonl")
    ood_path = args.data_dir / "ood.jsonl"
    ood_rows = load_jsonl(ood_path) if ood_path.exists() else []

    labels = sorted({r["label"] for r in train_rows})
    label2id = {lbl: idx for idx, lbl in enumerate(labels)}
    id2label = {idx: lbl for idx, lbl in enumerate(labels)}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = (device.type == "cuda") and (not args.no_fp16)

    print(f"[{run_name}] Loading {hf_id} on {device} (fp16={use_fp16}, max_len={max_length})...")
    tokenizer, model = load_hf_model(
        hf_id=hf_id,
        num_labels=len(labels),
        label2id=label2id,
        id2label=id2label,
        trust_remote_code=trust_remote_code,
        attn_implementation=attn_impl,
    )
    model.to(device)

    collate_fn = make_collate_fn(tokenizer, max_length=max_length)
    pin_mem = device.type == "cuda"
    train_texts = [r["text"] for r in train_rows]
    train_ds = TextDataset(train_texts, [label2id[r["label"]] for r in train_rows])
    if args.group_by_length:
        train_sampler = LengthGroupedBatchSampler([len(t) for t in train_texts], batch_size=batch_size, seed=args.seed)
        train_loader = DataLoader(train_ds, batch_sampler=train_sampler, collate_fn=collate_fn, pin_memory=pin_mem)
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            pin_memory=pin_mem,
        )
    val_loader = DataLoader(
        TextDataset([r["text"] for r in val_rows], [label2id[r["label"]] for r in val_rows]),
        batch_size=batch_size * 2,
        shuffle=False,
        collate_fn=collate_fn,
        pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        TextDataset([r["text"] for r in test_rows], [label2id[r["label"]] for r in test_rows]),
        batch_size=batch_size * 2,
        shuffle=False,
        collate_fn=collate_fn,
        pin_memory=pin_mem,
    )
    ood_loader = (
        DataLoader(
            TextDataset([r["text"] for r in ood_rows]),
            batch_size=batch_size * 2,
            shuffle=False,
            collate_fn=collate_fn,
            pin_memory=pin_mem,
        )
        if ood_rows
        else None
    )

    val_y = np.array([label2id[r["label"]] for r in val_rows], dtype=np.int64)
    test_y = np.array([label2id[r["label"]] for r in test_rows], dtype=np.int64)

    def run_training(fp16_flag: bool) -> tuple[float, float, list[dict[str, float]]]:
        nonlocal model
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
        total_steps = steps_per_epoch * epochs
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=max(1, int(total_steps * 0.10)),
            num_training_steps=total_steps,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=fp16_flag)

        best_val_f1 = -1.0
        history: list[dict[str, float]] = []
        t0 = time.perf_counter()

        for epoch in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0
            valid_steps = 0

            log_every = min(500, max(1, len(train_loader) // 4))
            ep_t0 = time.perf_counter()
            for step, batch in enumerate(train_loader, start=1):
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                target = batch["labels"].to(device, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=fp16_flag, dtype=torch.float16):
                    if args.label_smoothing > 0.0:
                        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                        raw_loss = torch.nn.functional.cross_entropy(
                            outputs.logits, target, label_smoothing=args.label_smoothing
                        )
                    else:
                        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=target)
                        raw_loss = outputs.loss
                    loss = raw_loss / grad_accum

                if torch.isnan(loss) or torch.isinf(loss):
                    raise FloatingPointError("NaN/Inf loss encountered under FP16")

                scaler.scale(loss).backward()
                running_loss += float(loss.item()) * grad_accum
                valid_steps += 1

                if step % grad_accum == 0 or step == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scale_before = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if (not fp16_flag) or (scaler.get_scale() >= scale_before):
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                if len(train_loader) >= 200 and step % log_every == 0 and step < len(train_loader):
                    elapsed = time.perf_counter() - ep_t0
                    sps = (step * batch_size) / max(elapsed, 1e-6)
                    vram = torch.cuda.memory_allocated() / (1024 * 1024) if device.type == "cuda" else 0.0
                    print(
                        f"[{run_name}] epoch {epoch}/{epochs} step {step}/{len(train_loader)} "
                        f"| loss={running_loss / valid_steps:.4f} | {sps:.1f} samp/s | vram={vram:.0f}MB",
                        flush=True,
                    )

            val_logits_ep = predict_logits(model, val_loader, device, fp16_flag)
            val_preds_ep = np.argmax(val_logits_ep, axis=-1)
            val_f1 = float(f1_score(val_y, val_preds_ep, average="macro", zero_division=0))
            avg_loss = running_loss / max(valid_steps, 1)
            history.append({"epoch": epoch, "train_loss": round(avg_loss, 4), "val_macro_f1": round(val_f1, 4)})
            print(f"[{run_name}] epoch {epoch}/{epochs} | train_loss={avg_loss:.4f} | val_macro_f1={val_f1:.4f}")

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                model.save_pretrained(ckpt_dir)
                tokenizer.save_pretrained(ckpt_dir)

        train_seconds = time.perf_counter() - t0
        peak_vram_mb = (
            torch.cuda.max_memory_allocated() / (1024 * 1024) if device.type == "cuda" else 0.0
        )
        return train_seconds, peak_vram_mb, history

    try:
        train_seconds, peak_vram_mb, history = run_training(use_fp16)
    except FloatingPointError:
        if not use_fp16:
            raise
        print(f"[{run_name}] FP16 overflow detected — retrying cleanly in FP32...")
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        set_seed(args.seed)
        use_fp16 = False
        _, model = load_hf_model(
            hf_id=hf_id,
            num_labels=len(labels),
            label2id=label2id,
            id2label=id2label,
            trust_remote_code=trust_remote_code,
            attn_implementation=attn_impl,
        )
        model.to(device)
        train_seconds, peak_vram_mb, history = run_training(False)

    # Reload best validation checkpoint for final logit extraction
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    try:
        best_model = AutoModelForSequenceClassification.from_pretrained(
            ckpt_dir,
            trust_remote_code=trust_remote_code,
            attn_implementation=attn_impl,
            use_kernels=False,
            dtype=torch.float32,
        ).to(device)
    except (TypeError, ValueError):
        best_model = AutoModelForSequenceClassification.from_pretrained(
            ckpt_dir,
            trust_remote_code=trust_remote_code,
            dtype=torch.float32,
        ).to(device)

    val_logits = predict_logits(best_model, val_loader, device, False)
    test_logits = predict_logits(best_model, test_loader, device, False)
    ood_logits = predict_logits(best_model, ood_loader, device, False) if ood_loader is not None else None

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

    train_meta = {
        "run_name": run_name,
        "hf_id": hf_id,
        "family": spec.get("family", "encoder"),
        "trust_remote_code": trust_remote_code,
        "attn_implementation": attn_impl,
        "max_length": max_length,
        "labels": labels,
        "fp16_used": use_fp16,
        "label_smoothing": args.label_smoothing,
        "train_seconds": round(train_seconds, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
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

    print(
        f"[{run_name}] DONE in {train_seconds:.1f}s (peak VRAM {peak_vram_mb:.0f} MB) | "
        f"test_macro_f1={eval_report['test_macro_f1']:.4f} | "
        f"ECE={eval_report['test_ece_before']:.3f}->{eval_report['test_ece_after']:.3f} | "
        f"auto_cov={eval_report['routing']['test_auto_coverage']*100:.1f}% @ "
        f"prec={eval_report['routing']['test_auto_precision']*100:.1f}%"
    )


if __name__ == "__main__":
    main()
