#!/usr/bin/env python3
"""Render a Markdown comparison table across all benchmark JSONs in results/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_results(results_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(results_dir.glob("*.json")):
        if path.name == "comparison.json":
            continue
        try:
            rows.append(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            continue
    return rows


def format_markdown(rows: list[dict[str, Any]]) -> str:
    header = (
        "| Model | Macro-F1 (95% CI) | Acc | ECE (cal) | Auto Cov @ Prec | OOD Rej @ thr80 | "
        "INT8 Parity | CPU p50 / p95 | Size (MB) | Train (s) | Peak VRAM |"
    )
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |"
    lines = [header, sep]

    for r in rows:
        ev = r["eval"]
        ci = ev.get("test_macro_f1_ci95", [0, 0])
        f1_str = f"**{ev['test_macro_f1']*100:.1f}%** ({ci[0]*100:.1f}–{ci[1]*100:.1f})"
        acc_str = f"{ev['test_accuracy']*100:.1f}%"
        ece_str = f"{ev['test_ece_after']:.3f}"
        rt = ev["routing"]
        cov_prec = f"{rt['test_auto_coverage']*100:.0f}% @ {rt['test_auto_precision']*100:.1f}%"
        thr80 = ev.get("operating_points", {}).get("thr_80", {})
        ood80 = f"{thr80['ood_rejection_rate']*100:.0f}%" if "ood_rejection_rate" in thr80 else "—"
        parity = r.get("onnx_parity")
        par_str = f"{parity['int8_agreement']*100:.1f}%" if parity else "—"
        lat = r.get("cpu_latency_ms", {})
        lat_str = f"{lat.get('p50', 0):.1f} / {lat.get('p95', 0):.1f} ms"
        size_mb = r.get("bundle_size_mb", 0.0)
        size_str = f"{size_mb:.1f} MB"
        train_s = f"{r.get('train_seconds', 0):.1f}s"
        vram = f"{r.get('peak_vram_mb', 0):.0f} MB" if r.get("peak_vram_mb", 0) > 0 else "CPU"
        lines.append(
            f"| `{r['run_name']}` | {f1_str} | {acc_str} | {ece_str} | {cov_prec} | {ood80} | "
            f"{par_str} | {lat_str} | {size_str} | {train_s} | {vram} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare benchmark results")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    rows = load_results(args.results_dir)
    if not rows:
        print("No benchmark JSON files found in", args.results_dir)
        return
    print(format_markdown(rows))


if __name__ == "__main__":
    main()
