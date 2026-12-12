"""Deterministic multi-turn router input formatter + idempotent PII masking.

Matches scripts/prepare_jev_dataset.py byte-for-byte so production inference
receives the exact same representation seen during fine-tuning.
"""

from __future__ import annotations

import re
from typing import Mapping, Sequence

_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_CPF_RE = re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b")
_TEL_RE = re.compile(r"\b\(?\d{2}\)?\s?9?\d{4}-?\d{4}\b")
_CEP_RE = re.compile(r"\b\d{5}-?\d{3}\b")
_NUM_RE = re.compile(r"\d{6,}")
_WS_RE = re.compile(r"\s+")


def mask_pii(text: str) -> str:
    """Idempotent PII regex masking matching training data preprocessing."""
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
    current_context: str | None = None,
    recent_turns: Sequence[Mapping[str, str]] | None = None,
    max_customer_turn_chars: int = 140,
    max_assistant_turn_chars: int = 200,
) -> str:
    """Format multi-turn context deterministically with highest-priority signal first."""
    ctx = (current_context or "general").strip().lower() or "general"
    msg = normalize_ws(mask_pii(message or ""))
    lines = [f"contexto_atual: {ctx}", f"mensagem: {msg}"]
    turns = list(recent_turns or [])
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
