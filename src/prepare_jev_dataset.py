#!/usr/bin/env python3
"""Prepare a multi-turn context-router dataset (JSONL) for training and evaluation.

Applies a uniform, domain-agnostic multi-turn input contract:
  - current_context (defaults to 'general' when null/empty)
  - message (latest user message, with idempotent PII regex masking)
  - recent_turns (up to 4 prior turns, concisely capped so 99%+ fit in 256 tokens)

Built-in data hygiene features:
  1. Optional temporal cutoff (`--cutoff-utc`) to align training/eval with the
     active routing policy version when classes were introduced mid-window.
  2. Preserves session-disjoint `train` / `val` / `test` splits (or creates a
     deterministic hash-based session split if `split` is absent) and verifies
     zero session leakage across splits.
  3. Train-only template-burst capping (`--max-prefix-count`) so repetitive
     button/bot templates never drown out organic phrasing, while leaving `val`
     and `test` completely unmodified.
  4. Optional pre-cutoff backfill (`--backfill-pre-cutoff-labels`) in `train`
     only for stable classes whose semantics did not change across versions.
  5. Optional head-to-head remote-API replay slice (`jev_test.jsonl`) and
     hand-crafted `gold_cases.jsonl` formatted with the exact same formatter.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_CPF_RE = re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b")
_TEL_RE = re.compile(r"\b\(?\d{2}\)?\s?9?\d{4}-?\d{4}\b")
_CEP_RE = re.compile(r"\b\d{5}-?\d{3}\b")
_NUM_RE = re.compile(r"\d{6,}")
_WS_RE = re.compile(r"\s+")


def mask_pii(text: str) -> str:
    """Idempotent PII regex masking (email, CPF, phone, CEP, 6+ digit numbers)."""
    s = _EMAIL_RE.sub("<email>", text)
    s = _CPF_RE.sub("<cpf>", s)
    s = _TEL_RE.sub("<tel>", s)
    s = _CEP_RE.sub("<cep>", s)
    s = _NUM_RE.sub("<num>", s)
    return s


def normalize_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def truncate_chars(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(1, limit - 1)].rstrip() + "…"


def format_router_input(
    message: str,
    current_context: str | None,
    recent_turns: list[dict[str, str]] | None,
    max_customer_turn_chars: int = 140,
    max_assistant_turn_chars: int = 200,
) -> str:
    """Format multi-turn context deterministically with highest-priority signal first."""
    ctx = (current_context or "general").strip().lower() or "general"
    msg = normalize_ws(mask_pii(message or ""))
    lines = [f"contexto_atual: {ctx}", f"mensagem: {msg}"]
    turns = recent_turns or []
    if turns:
        hist_parts: list[str] = []
        for turn in turns[-4:]:
            role_raw = str(turn.get("role", "")).strip().lower()
            role = "cliente" if role_raw in ("customer", "user", "cliente") else "assistente"
            cap = max_customer_turn_chars if role == "cliente" else max_assistant_turn_chars
            t_text = truncate_chars(normalize_ws(mask_pii(str(turn.get("text", "")))), cap)
            if t_text:
                hist_parts.append(f"{role}: {t_text}")
        if hist_parts:
            lines.append("historico: " + " | ".join(hist_parts))
    return "\n".join(lines)


def is_template_burst(message: str, burst_prefixes: tuple[str, ...]) -> bool:
    if not burst_prefixes:
        return False
    norm = normalize_ws(mask_pii(message or "")).lower()
    return any(norm.startswith(p) for p in burst_prefixes)


def prefix_key(message: str, n_words: int = 4) -> str:
    words = normalize_ws(mask_pii(message or "")).lower().split()
    return " ".join(words[:n_words])


def resolve_split(row: dict[str, Any], session_id: str) -> str:
    existing = row.get("split")
    if existing in ("train", "val", "test"):
        return str(existing)
    bucket = int(hashlib.sha1(session_id.encode("utf-8")).hexdigest()[:8], 16) % 10
    if bucket == 0:
        return "test"
    if bucket == 1:
        return "val"
    return "train"


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare multi-turn context-router dataset")
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing turns.jsonl (and optional gold_cases.jsonl)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for prepared splits (e.g. data/real/2026-12-12_domain_split)",
    )
    parser.add_argument(
        "--cutoff-utc",
        type=str,
        default=None,
        help="Optional ISO/UTC timestamp cutoff (e.g. '2026-11-26 19:02:35') for active policy alignment",
    )
    parser.add_argument(
        "--max-prefix-count",
        type=int,
        default=300,
        help="Max rows per (label, 4-word prefix) in train split only (0 disables)",
    )
    parser.add_argument(
        "--backfill-pre-cutoff-labels",
        nargs="*",
        default=[],
        help="Optional list of stable labels to backfill into train from before --cutoff-utc",
    )
    parser.add_argument(
        "--burst-prefixes",
        nargs="*",
        default=[],
        help="Optional normalized message prefixes flagged as is_template_burst for organic slice eval",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    turns_path = args.input_dir / "turns.jsonl"
    gold_path = args.input_dir / "gold_cases.jsonl"
    burst_prefixes = tuple(p.strip().lower() for p in args.burst_prefixes if p.strip())
    backfill_labels = set(args.backfill_pre_cutoff_labels)

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    jev_test_rows: list[dict[str, Any]] = []
    session_ids: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}

    pre_cutoff_backfilled = 0
    total_read = 0
    post_cutoff_read = 0
    raw_train_rows: list[dict[str, Any]] = []

    with turns_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            total_read += 1
            r = json.loads(line)
            session_id = str(r.get("session_id") or f"row_{idx}")
            split = resolve_split(r, session_id)
            label = str(r["expected"]).strip()
            ts = str(r.get("ts") or "")
            msg = str(r.get("message") or "")
            burst = is_template_burst(msg, burst_prefixes)

            if args.cutoff_utc and ts and ts < args.cutoff_utc:
                if split == "train" and label in backfill_labels and not burst:
                    text = format_router_input(msg, r.get("current_context"), r.get("recent_turns"))
                    raw_train_rows.append(
                        {
                            "text": text,
                            "label": label,
                            "_prefix": prefix_key(msg),
                            "_session": session_id,
                        }
                    )
                    pre_cutoff_backfilled += 1
                continue

            post_cutoff_read += 1
            text = format_router_input(msg, r.get("current_context"), r.get("recent_turns"))
            session_ids[split].add(session_id)

            if split == "train":
                raw_train_rows.append(
                    {
                        "text": text,
                        "label": label,
                        "_prefix": prefix_key(msg),
                        "_session": session_id,
                    }
                )
            elif split == "val":
                splits["val"].append({"text": text, "label": label, "is_template_burst": burst})
            elif split == "test":
                rec: dict[str, Any] = {
                    "text": text,
                    "label": label,
                    "turn_id": r.get("turn_id"),
                    "is_template_burst": burst,
                    "jev_sample": bool(r.get("jev_sample")),
                }
                if r.get("jev_sample") and r.get("jev_context"):
                    rec["jev_context"] = r["jev_context"]
                    rec["jev_confidence"] = r.get("jev_confidence")
                    rec["jev_margin"] = r.get("jev_margin")
                    rec["jev_ms"] = r.get("jev_ms")
                    jev_test_rows.append(rec)
                splits["test"].append(rec)

    # Cap repetitive prefixes in train ONLY (deterministic seeded sampling)
    capped_removed = 0
    if args.max_prefix_count > 0:
        buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for item in raw_train_rows:
            buckets[(item["label"], item["_prefix"])].append(item)
        kept_train: list[dict[str, Any]] = []
        for key in sorted(buckets.keys()):
            items = buckets[key]
            if len(items) > args.max_prefix_count:
                rng.shuffle(items)
                capped_removed += len(items) - args.max_prefix_count
                items = items[: args.max_prefix_count]
            for it in items:
                session_ids["train"].add(it["_session"])
                kept_train.append({"text": it["text"], "label": it["label"]})
        rng.shuffle(kept_train)
        splits["train"] = kept_train
    else:
        for it in raw_train_rows:
            session_ids["train"].add(it["_session"])
            splits["train"].append({"text": it["text"], "label": it["label"]})
        rng.shuffle(splits["train"])

    # Format optional hand-crafted gold cases with the exact same formatter
    gold_rows: list[dict[str, Any]] = []
    if gold_path.exists():
        with gold_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                g = json.loads(line)
                gold_rows.append(
                    {
                        "id": g.get("id"),
                        "text": format_router_input(
                            g["message"],
                            g.get("current_context"),
                            g.get("recent_turns"),
                        ),
                        "label": str(g["expected"]).strip(),
                    }
                )

    write_jsonl(args.out_dir / "train.jsonl", splits["train"])
    write_jsonl(args.out_dir / "val.jsonl", splits["val"])
    write_jsonl(args.out_dir / "test.jsonl", splits["test"])
    if jev_test_rows:
        write_jsonl(args.out_dir / "jev_test.jsonl", jev_test_rows)
    if gold_rows:
        write_jsonl(args.out_dir / "gold_cases.jsonl", gold_rows)

    labels = sorted({r["label"] for r in splits["train"]})
    session_overlap = {
        "train_val": len(session_ids["train"] & session_ids["val"]),
        "train_test": len(session_ids["train"] & session_ids["test"]),
        "val_test": len(session_ids["val"] & session_ids["test"]),
    }

    report = {
        "mode": "multiturn_context_router",
        "cutoff_utc": args.cutoff_utc,
        "max_prefix_count_train": args.max_prefix_count,
        "backfill_pre_cutoff_labels": sorted(backfill_labels),
        "seed": args.seed,
        "total_turns_read": total_read,
        "post_cutoff_turns_read": post_cutoff_read,
        "pre_cutoff_backfilled_train": pre_cutoff_backfilled,
        "train_prefix_cap_removed": capped_removed,
        "labels": labels,
        "num_labels": len(labels),
        "counts": {
            "train": len(splits["train"]),
            "val": len(splits["val"]),
            "test": len(splits["test"]),
            "test_organic": sum(1 for r in splits["test"] if not r["is_template_burst"]),
            "jev_test": len(jev_test_rows),
            "gold_cases": len(gold_rows),
        },
        "per_label_counts": {
            "train": dict(sorted(Counter(r["label"] for r in splits["train"]).items())),
            "val": dict(sorted(Counter(r["label"] for r in splits["val"]).items())),
            "test": dict(sorted(Counter(r["label"] for r in splits["test"]).items())),
            "test_organic": dict(
                sorted(Counter(r["label"] for r in splits["test"] if not r["is_template_burst"]).items())
            ),
            "jev_test": dict(sorted(Counter(r["label"] for r in jev_test_rows).items())),
            "gold_cases": dict(sorted(Counter(r["label"] for r in gold_rows).items())),
        },
        "session_leakage_check": session_overlap,
    }

    (args.out_dir / "dataset_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
