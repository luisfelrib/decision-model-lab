#!/usr/bin/env python3
"""Deterministic privacy, path, and size guard for Git pre-commit and pre-push hooks.

Prevents accidental commits or pushes of:
  1. Private local directories (data/real/, artifacts/, results/, .venv/, node_modules/)
     even if staged with `git add -f` or if `.gitignore` is modified.
  2. Binary model weights and secrets (*.onnx, *.safetensors, *.pt, *.pkl, .env, *.pem, *.key).
  3. Oversized files (> 2 MB by default, configurable via GUARD_MAX_FILE_BYTES).
  4. Universal leak patterns (personal paths /home/<user>/, API keys, raw CPFs).
  5. Optional local git-ignored `.private-denylist` (one case-insensitive regex per line)
     so private client/project/brand names can be hard-blocked locally without ever
     writing those names into the public repository.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MAX_FILE_BYTES = int(os.environ.get("GUARD_MAX_FILE_BYTES", str(2 * 1024 * 1024)))

FORBIDDEN_PATH_PREFIXES = (
    "data/real/",
    "artifacts/",
    "results/",
    ".venv/",
    "node_modules/",
    "runtime/node/node_modules/",
    "runtime/node/dist/",
)

FORBIDDEN_EXACT_NAMES = {
    ".env",
    ".private-denylist",
}

FORBIDDEN_EXTENSIONS = (
    ".onnx",
    ".onnx.data",
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".gguf",
    ".pkl",
    ".pickle",
    ".pem",
    ".key",
    ".p12",
)

# Universal secret / personal-path / raw PII detectors (100% domain-agnostic)
UNIVERSAL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("personal_home_path", re.compile(r"/(?:home|Users)/(?!\.\.\.)[A-Za-z0-9._-]+/")),
    ("openai_or_stripe_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("formatted_cpf", re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b")),
]

# Files allowed to mention placeholder patterns or lockfile hashes
SKIP_CONTENT_PATHS = {
    "runtime/node/package-lock.json",
    "src/git_guard.py",
}


def _git(*args: str) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout


def _load_local_denylist() -> list[tuple[str, re.Pattern[str]]]:
    denylist_path = REPO_ROOT / ".private-denylist"
    if not denylist_path.exists():
        return []
    patterns: list[tuple[str, re.Pattern[str]]] = []
    for line_no, raw in enumerate(denylist_path.read_text(encoding="utf-8").splitlines(), start=1):
        entry = raw.strip()
        if not entry or entry.startswith("#"):
            continue
        patterns.append((f"private-denylist:L{line_no}", re.compile(entry, re.IGNORECASE)))
    return patterns


def check_path(rel_path: str) -> list[str]:
    norm = rel_path.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    errors: list[str] = []
    for prefix in FORBIDDEN_PATH_PREFIXES:
        if norm.startswith(prefix) or f"/{prefix}" in norm:
            errors.append(f"[FORBIDDEN PATH] '{norm}' matches private/ignored prefix '{prefix}'")
    base = Path(norm).name
    if base in FORBIDDEN_EXACT_NAMES or base.startswith(".env."):
        errors.append(f"[FORBIDDEN FILE] '{norm}' is a local-only secret/config file")
    for ext in FORBIDDEN_EXTENSIONS:
        if norm.lower().endswith(ext):
            errors.append(f"[FORBIDDEN BINARY/KEY] '{norm}' has blocked extension '{ext}'")
    return errors


def check_content(
    rel_path: str,
    raw_bytes: bytes,
    local_patterns: list[tuple[str, re.Pattern[str]]],
) -> list[str]:
    errors: list[str] = []
    if len(raw_bytes) > MAX_FILE_BYTES:
        mb = len(raw_bytes) / (1024 * 1024)
        errors.append(f"[OVERSIZED FILE] '{rel_path}' is {mb:.2f} MB (limit {MAX_FILE_BYTES / (1024 * 1024):.1f} MB)")
        return errors

    if rel_path in SKIP_CONTENT_PATHS:
        return errors

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return errors  # Binary assets (e.g. PNG) already checked by extension & size

    for line_no, line in enumerate(text.splitlines(), start=1):
        for label, pat in UNIVERSAL_PATTERNS:
            if pat.search(line):
                errors.append(f"[CONTENT BLOCK:{label}] {rel_path}:{line_no}")
        for label, pat in local_patterns:
            if pat.search(line):
                errors.append(f"[CONTENT BLOCK:{label}] {rel_path}:{line_no} (matched local .private-denylist)")
    return errors


def _git_blob_bytes(spec: str) -> bytes:
    res = subprocess.run(["git", "cat-file", "-p", spec], cwd=REPO_ROOT, capture_output=True, check=True)
    return res.stdout


def scan_staged(local_patterns: list[tuple[str, re.Pattern[str]]]) -> list[str]:
    out = _git("diff", "--cached", "--name-only", "--diff-filter=ACMR")
    files = [line.strip() for line in out.splitlines() if line.strip()]
    errors: list[str] = []
    for rel_path in files:
        errors.extend(check_path(rel_path))
        blob = _git_blob_bytes(f":{rel_path}")
        errors.extend(check_content(rel_path, blob, local_patterns))
    return errors


def scan_commits(rev_range: str, local_patterns: list[tuple[str, re.Pattern[str]]]) -> list[str]:
    commits = [c.strip() for c in _git("rev-list", rev_range).splitlines() if c.strip()]
    errors: list[str] = []
    for sha in commits:
        out = _git("diff-tree", "--no-commit-id", "--name-only", "-r", "--diff-filter=ACMR", sha)
        files = [line.strip() for line in out.splitlines() if line.strip()]
        for rel_path in files:
            for err in check_path(rel_path):
                errors.append(f"commit {sha[:8]}: {err}")
            blob = _git_blob_bytes(f"{sha}:{rel_path}")
            for err in check_content(rel_path, blob, local_patterns):
                errors.append(f"commit {sha[:8]}: {err}")
    return errors


def scan_head(local_patterns: list[tuple[str, re.Pattern[str]]]) -> list[str]:
    files = [line.strip() for line in _git("ls-tree", "-r", "--name-only", "HEAD").splitlines() if line.strip()]
    errors: list[str] = []
    for rel_path in files:
        errors.extend(check_path(rel_path))
        blob = _git_blob_bytes(f"HEAD:{rel_path}")
        errors.extend(check_content(rel_path, blob, local_patterns))
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic privacy and path guard for Git hooks")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--staged", action="store_true", help="Check staged index (pre-commit)")
    group.add_argument("--commits", metavar="REV_RANGE", help="Check commit range (pre-push)")
    group.add_argument("--head", action="store_true", help="Audit all tracked files in HEAD")
    args = parser.parse_args()

    local_patterns = _load_local_denylist()
    if args.staged:
        errors = scan_staged(local_patterns)
    elif args.commits:
        errors = scan_commits(args.commits, local_patterns)
    else:
        errors = scan_head(local_patterns)

    if errors:
        print("\n[git-guard] BLOCKED! Privacy/hygiene violations detected:\n", file=sys.stderr)
        for err in errors[:50]:
            print(f"  - {err}", file=sys.stderr)
        if len(errors) > 50:
            print(f"  ... and {len(errors) - 50} more violation(s).", file=sys.stderr)
        print(
            "\nFix the issues above before committing/pushing. Never bypass with --no-verify.",
            file=sys.stderr,
        )
        sys.exit(1)

    scope = "staged index" if args.staged else (f"commits {args.commits}" if args.commits else "HEAD")
    extra = f" (+{len(local_patterns)} local denylist rules)" if local_patterns else ""
    print(f"[git-guard] OK ({scope}{extra}).")


if __name__ == "__main__":
    main()
