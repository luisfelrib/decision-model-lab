"""Minimal FastAPI server wrapping the zero-PyTorch ONNX DecisionEngine + Chat POC UI."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from decision_engine import DecisionEngine, load_from_env
from router_format import format_router_input

app = FastAPI(title="decision-model-lab Runtime (Python ONNX)", version="0.2.0")
engine: DecisionEngine | None = None

_UI_CANDIDATES = (
    Path(__file__).resolve().parent / "ui" / "index.html",
    Path(__file__).resolve().parent.parent / "ui" / "index.html",
)


def _load_ui_html() -> str:
    for path in _UI_CANDIDATES:
        if path.exists():
            return path.read_text(encoding="utf-8")
    return "<html><body><h1>decision-model-lab API</h1><p>UI file not bundled.</p></body></html>"


class DecideRequest(BaseModel):
    text: str = Field(..., description="Raw text input in PT-BR")
    confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    margin_threshold: float | None = Field(default=None, ge=0.0, le=1.0)


class ConversationTurn(BaseModel):
    role: str = Field(..., description="customer or assistant")
    text: str = Field(..., description="Turn message text")


class RouteRequest(BaseModel):
    message: str = Field(..., description="Latest customer message in PT-BR")
    current_context: str | None = Field(default="general", description="Current active conversation context")
    recent_turns: list[ConversationTurn] = Field(default_factory=list, description="Last up to 4 conversation turns")
    confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    margin_threshold: float | None = Field(default=None, ge=0.0, le=1.0)


@app.on_event("startup")
def _startup() -> None:
    global engine
    engine = load_from_env()


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(content=_load_ui_html())


@app.get("/health")
def health() -> dict[str, Any]:
    assert engine is not None
    return {
        "status": "ok",
        "model": engine.meta.get("model_name"),
        "labels": engine.labels,
        "confidence_threshold": engine.confidence_threshold,
        "margin_threshold": engine.margin_threshold,
    }


@app.post("/v1/decide")
def decide(req: DecideRequest) -> dict[str, Any]:
    assert engine is not None
    res = engine.decide(
        text=req.text,
        confidence_threshold=req.confidence_threshold,
        margin_threshold=req.margin_threshold,
    )
    return asdict(res)


@app.post("/v1/route")
def route(req: RouteRequest) -> dict[str, Any]:
    assert engine is not None
    current_ctx = (req.current_context or "general").strip().lower() or "general"
    formatted = format_router_input(
        message=req.message,
        current_context=current_ctx,
        recent_turns=[{"role": t.role, "text": t.text} for t in req.recent_turns],
    )
    res = engine.decide(
        text=formatted,
        confidence_threshold=req.confidence_threshold,
        margin_threshold=req.margin_threshold,
    )
    payload = asdict(res)
    payload["formatted_input"] = formatted
    payload["next_context"] = current_ctx if res.is_fallback else res.decision
    return payload
