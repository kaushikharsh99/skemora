#!/usr/bin/env python3
"""Repository hygiene, security, and dist bundle budget verification."""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import tomllib

ROOT = pathlib.Path(__file__).resolve().parents[1]

EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF\u24C2-\u24FF\u25C8]")
HOME_PATH_RE = re.compile(r"(/home/[A-Za-z0-9._-]+/|C:\\Users\\[A-Za-z0-9._-]+\\)")
CONFLICT_RE = re.compile(r"^(<{7}\s|={7}$|>{7}\s)", re.MULTILINE)


def collect_files(dirs: list[pathlib.Path], exts: set[str]) -> list[pathlib.Path]:
    out: list[pathlib.Path] = []
    skip = {"node_modules", "dist", "__pycache__", ".git", ".venv", ".pytest_cache"}
    for base in dirs:
        if not base.exists():
            continue
        if base.is_file():
            if base.suffix in exts or base.name in exts:
                out.append(base)
            continue
        for p in base.rglob("*"):
            if any(part in skip for part in p.parts):
                continue
            if p.is_file() and (p.suffix in exts or p.name in exts):
                out.append(p)
    return sorted(out)


def check_emojis() -> list[str]:
    errs: list[str] = []
    targets = collect_files(
        [ROOT / "frontend" / "src", ROOT / "backend" / "app"],
        {".ts", ".tsx", ".py", ".css", ".html"},
    )
    for f in targets:
        for i, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if f.name == "App.test.tsx" and "const emojiRe" in line:
                continue
            if EMOJI_RE.search(line):
                errs.append(f"Emoji found in {f.relative_to(ROOT)}:{i}")
    return errs


def check_personal_paths_and_conflicts() -> list[str]:
    errs: list[str] = []
    targets = collect_files(
        [
            ROOT / "frontend" / "src",
            ROOT / "frontend" / "vite.config.ts",
            ROOT / "backend" / "app",
            ROOT / "backend" / "tests",
            ROOT / "backend" / "pyproject.toml",
            ROOT / "scripts",
            ROOT / ".github",
            ROOT / "README.md",
            ROOT / "CONTRIBUTING.md",
            ROOT / "docs",
            ROOT / "package.json",
            ROOT / "frontend" / "package.json",
            ROOT / "vercel.json",
            ROOT / "docker-compose.yml",
            ROOT / "start.sh",
        ],
        {".ts", ".tsx", ".py", ".css", ".html", ".md", ".yml", ".yaml", ".json", ".sh", ".toml"},
    )
    for f in targets:
        txt = f.read_text(encoding="utf-8", errors="replace")
        if CONFLICT_RE.search(txt):
            errs.append(f"Git conflict marker in {f.relative_to(ROOT)}")
        for i, line in enumerate(txt.splitlines(), 1):
            if HOME_PATH_RE.search(line):
                errs.append(f"Hardcoded local home path in {f.relative_to(ROOT)}:{i}")
    return errs


def check_configs() -> list[str]:
    errs: list[str] = []
    json_files = [
        ROOT / "package.json",
        ROOT / "frontend" / "package.json",
        ROOT / "frontend" / "tsconfig.json",
        ROOT / "vercel.json",
        *sorted((ROOT / "backend" / "tests" / "fixtures").glob("*.json")),
    ]
    for jf in json_files:
        try:
            json.loads(jf.read_text(encoding="utf-8"))
        except Exception as exc:
            errs.append(f"Invalid JSON in {jf.relative_to(ROOT)}: {exc}")
    toml_file = ROOT / "backend" / "pyproject.toml"
    try:
        tomllib.loads(toml_file.read_text(encoding="utf-8"))
    except Exception as exc:
        errs.append(f"Invalid TOML in {toml_file.relative_to(ROOT)}: {exc}")
    return errs


def check_dist_bundle(max_chunk_kb: int = 750) -> list[str]:
    errs: list[str] = []
    dist = ROOT / "frontend" / "dist"
    index = dist / "index.html"
    assets = dist / "assets"
    if not index.exists() or not assets.exists():
        return ["Missing frontend/dist/index.html or assets (run npm run build first)"]
    js_files = sorted(assets.glob("*.js"))
    if not js_files:
        return ["No JS bundles found inside frontend/dist/assets"]
    for jf in js_files:
        size_kb = jf.stat().st_size / 1024.0
        if size_kb > max_chunk_kb:
            errs.append(f"Bundle budget exceeded: {jf.name} is {size_kb:.1f} kB (> {max_chunk_kb} kB)")
    return errs


def main() -> int:
    parser = argparse.ArgumentParser(description="Run repository hygiene and bundle checks.")
    parser.add_argument("--verify-dist", action="store_true", help="Also verify built frontend/dist assets and chunk budgets.")
    args = parser.parse_args()

    errors: list[str] = []
    errors.extend(check_emojis())
    errors.extend(check_personal_paths_and_conflicts())
    errors.extend(check_configs())
    if args.verify_dist:
        errors.extend(check_dist_bundle())

    if errors:
        print("HYGIENE CHECK FAILED:")
        for e in errors:
            print(f"  - {e}")
        return 1

    scope = "emojis, paths, conflicts, JSON/TOML configs" + (", dist bundle" if args.verify_dist else "")
    print(f"HYGIENE CHECK PASSED ({scope})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
