#!/usr/bin/env python3
"""Offline visual regression, axe-core WCAG 2.1 AA contrast, and keyboard-focus CI audit.

Captures Desktop (1440x900), Tablet (768x1024), and Mobile (390x844) across Light and Dark
themes (Home, Gallery, 2D Studio, 3D Atlas, Tour), compares against compact baselines in
`tests/visual-baselines/`, runs bundled `axe-core`, and verifies Tab focus traversal.

Usage:
  python3 scripts/visual_a11y_audit.py                     # check baselines + axe + keyboard
  python3 scripts/visual_a11y_audit.py --update-baselines  # regenerate tests/visual-baselines/
  python3 scripts/visual_a11y_audit.py --strict-a11y       # fail on serious/critical axe issues
  python3 scripts/visual_a11y_audit.py --strict-visual     # fail on screenshot pixel drift
"""
from __future__ import annotations

import argparse
import io
import json
import os
import pathlib
import signal
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from contextlib import contextmanager

from PIL import Image, ImageChops
from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
BASELINES = ROOT / "tests" / "visual-baselines"
ARTIFACTS = ROOT / "tests" / "visual-artifacts"
AXE_PATH = ROOT / "frontend" / "node_modules" / "axe-core" / "axe.min.js"

VIEWPORTS = {
    "desktop": (1440, 900, 0.5),
    "tablet": (768, 1024, 0.5),
    "mobile": (390, 844, 0.5),
}

# Representative matrix covering all 5 views x 2 themes across Desktop, Tablet, and Mobile.
CASES = [
    ("home", "desktop", "light", "/"),
    ("home", "desktop", "dark", "/"),
    ("gallery", "desktop", "light", "/?view=gallery"),
    ("gallery", "desktop", "dark", "/?view=gallery"),
    ("studio2d", "desktop", "light", "/?model=Qwen/Qwen3-0.6B&view=2d&preset=2"),
    ("studio2d", "desktop", "dark", "/?model=Qwen/Qwen3-0.6B&view=2d&preset=2"),
    ("studio3d", "desktop", "light", "/?model=Qwen/Qwen3-0.6B&view=3d&preset=2"),
    ("studio3d", "desktop", "dark", "/?model=Qwen/Qwen3-0.6B&view=3d&preset=2"),
    ("tour3d", "desktop", "light", "/?model=Qwen/Qwen3-0.6B&view=3d&preset=2&tour=1"),
    ("tour3d", "desktop", "dark", "/?model=Qwen/Qwen3-0.6B&view=3d&preset=2&tour=1"),
    ("home", "tablet", "light", "/"),
    ("home", "tablet", "dark", "/"),
    ("gallery", "tablet", "light", "/?view=gallery"),
    ("studio2d", "tablet", "dark", "/?model=Qwen/Qwen3-0.6B&view=2d&preset=2"),
    ("home", "mobile", "light", "/"),
    ("home", "mobile", "dark", "/"),
    ("studio2d", "mobile", "light", "/?model=Qwen/Qwen3-0.6B&view=2d&preset=2"),
    ("studio2d", "mobile", "dark", "/?model=Qwen/Qwen3-0.6B&view=2d&preset=2"),
]

# Axe checks focus on WCAG 2.1 AA contrast & semantic controls; skip rules noisy on SVG/WebGL canvases.
AXE_RULES = ["color-contrast", "button-name", "image-alt", "label", "aria-required-attr", "aria-valid-attr-value", "document-title", "html-has-lang"]


def _make_st_header(entries: dict[str, tuple[str, list[int]]]) -> bytes:
    raw = {k: {"dtype": dt, "shape": sh, "data_offsets": [0, 64]} for k, (dt, sh) in entries.items()}
    jb = json.dumps(raw, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(jb)) + jb


def _build_qwen_mock():
    cfg = json.loads((FIXTURES / "qwen3_06b.json").read_text(encoding="utf-8"))
    st_entries = {
        "model.embed_tokens.weight": ("BF16", [151936, 1024]),
        "model.layers.0.self_attn.q_proj.weight": ("BF16", [2048, 1024]),
        "model.layers.0.self_attn.k_proj.weight": ("BF16", [1024, 1024]),
        "model.layers.0.self_attn.v_proj.weight": ("BF16", [1024, 1024]),
        "model.layers.0.self_attn.o_proj.weight": ("BF16", [1024, 2048]),
        "model.layers.0.mlp.gate_proj.weight": ("BF16", [3072, 1024]),
        "model.norm.weight": ("BF16", [1024]),
    }
    idx = {"metadata": {"total_size": 1_200_000_000}, "weight_map": {k: "s1.safetensors" for k in st_entries}}
    return cfg, idx, _make_st_header(st_entries)


@contextmanager
def preview_server(port: int = 4187):
    log_file = tempfile.TemporaryFile(mode="w+", encoding="utf-8")
    proc = subprocess.Popen(
        ["npm", "--prefix", str(ROOT / "frontend"), "run", "preview", "--", "--port", str(port), "--strictPort"],
        stdout=log_file, stderr=subprocess.STDOUT, text=True, start_new_session=True,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.time() + 20
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(url, timeout=1.5) as resp:
                    if resp.status < 500:
                        break
            except Exception:
                time.sleep(0.25)
        yield url
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
        log_file.close()


def _compare_images(current: Image.Image, baseline: Image.Image, channel_tol: int = 18) -> tuple[float, Image.Image]:
    if current.size != baseline.size:
        baseline = baseline.resize(current.size, Image.Resampling.BILINEAR)
    diff = ImageChops.difference(current.convert("RGB"), baseline.convert("RGB"))
    pixels = list(diff.get_flattened_data() if hasattr(diff, "get_flattened_data") else diff.getdata())
    changed = sum(1 for r, g, b in pixels if r > channel_tol or g > channel_tol or b > channel_tol)
    ratio = changed / max(1, len(pixels))
    return ratio, diff


def _check_keyboard_focus(page, label: str) -> list[str]:
    issues: list[str] = []
    seen = set()
    for step in range(4):
        page.keyboard.press("Tab")
        active = page.evaluate(
            """() => {
              const el = document.activeElement;
              if (!el || el === document.body) return null;
              const cs = getComputedStyle(el);
              return {
                tag: el.tagName,
                text: (el.getAttribute('aria-label') || el.textContent || '').trim().slice(0, 32),
                hasRing: cs.outlineStyle !== 'none' || cs.boxShadow !== 'none',
              };
            }"""
        )
        if not active:
            if step == 0:
                issues.append(f"{label}: Tab did not move focus off document.body")
            break
        seen.add((active["tag"], active["text"]))
    if len(seen) < 2:
        issues.append(f"{label}: Fewer than 2 distinct keyboard focus stops reached ({len(seen)})")
    return issues


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--update-baselines", action="store_true")
    parser.add_argument("--strict-a11y", action="store_true")
    parser.add_argument("--strict-visual", action="store_true")
    args = parser.parse_args()

    if not AXE_PATH.exists():
        print(f"ERROR: Missing axe-core at {AXE_PATH}. Run `npm --prefix frontend install -D axe-core`.", file=sys.stderr)
        return 1

    BASELINES.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    q_cfg, q_idx, q_st = _build_qwen_mock()

    visual_failures: list[str] = []
    a11y_findings: list[dict] = []
    kb_issues: list[str] = []
    page_errors: list[str] = []

    with preview_server() as base_url:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
            )

            for view, vp_name, theme, route in CASES:
                vw, vh, scale = VIEWPORTS[vp_name]
                case_id = f"{view}_{vp_name}_{theme}"
                context = browser.new_context(viewport={"width": vw, "height": vh}, reduced_motion="reduce")
                page = context.new_page()
                page.on("pageerror", lambda err, cid=case_id: page_errors.append(f"{cid}: {err}"))

                def handle_hf(r):
                    url = r.request.url
                    if "Qwen/Qwen3-0.6B" in url:
                        if url.endswith("/config.json"):
                            r.fulfill(status=200, content_type="application/json", body=json.dumps(q_cfg)); return
                        if url.endswith("/model.safetensors.index.json"):
                            r.fulfill(status=200, content_type="application/json", body=json.dumps(q_idx)); return
                        if ".safetensors" in url:
                            rng = r.request.headers.get("range", "")
                            if rng.startswith("bytes="):
                                s, e = rng[6:].split("-", 1)
                                s = int(s) if s else 0
                                e = min(int(e) if e else len(q_st) - 1, len(q_st) - 1)
                                chunk = q_st[s:e + 1]
                                r.fulfill(status=206, headers={"Content-Range": f"bytes {s}-{s + len(chunk) - 1}/{len(q_st) + 1024}"}, content_type="application/octet-stream", body=chunk); return
                            r.fulfill(status=200, content_type="application/octet-stream", body=q_st); return
                    r.fulfill(status=404, content_type="text/plain", body="offline")

                page.route("https://huggingface.co/**", handle_hf)
                page.route("**/*.googleapis.com/**", lambda r: r.abort())
                page.route("**/*.gstatic.com/**", lambda r: r.abort())
                page.route("**/_vercel/**", lambda r: r.fulfill(status=204))

                page.goto(f"{base_url}{route}", wait_until="domcontentloaded")
                if view == "studio2d":
                    page.locator(".svg-viewport-wrapper svg").first.wait_for(state="visible", timeout=20000)
                elif view in ("studio3d", "tour3d"):
                    page.locator(".scene3d-root canvas").first.wait_for(state="visible", timeout=20000)
                    page.wait_for_timeout(1200)
                elif view == "gallery":
                    page.locator("main").first.wait_for(state="visible", timeout=15000)
                else:
                    page.wait_for_timeout(600)

                if theme == "dark":
                    sw = page.locator(".theme-switch").first
                    if sw.is_visible():
                        sw.click()
                        page.wait_for_timeout(250)
                    else:
                        page.evaluate("() => { document.documentElement.dataset.theme = 'dark'; window.dispatchEvent(new Event('themechange')); }")
                        page.wait_for_timeout(250)
                else:
                    page.wait_for_timeout(150)

                # Wait out WebGL canvas draw after theme switch
                if view in ("studio3d", "tour3d"):
                    page.wait_for_timeout(700)

                # 1. Visual screenshot capture + baseline diff
                raw_bytes = page.screenshot(animations="disabled")
                full_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                thumb_size = (max(1, int(vw * scale)), max(1, int(vh * scale)))
                thumb = full_img.resize(thumb_size, Image.Resampling.LANCZOS)
                baseline_path = BASELINES / f"{case_id}.png"

                if args.update_baselines or not baseline_path.exists():
                    thumb.save(baseline_path, optimize=True)
                else:
                    base_img = Image.open(baseline_path).convert("RGB")
                    diff_ratio, diff_img = _compare_images(thumb, base_img)
                    threshold = 0.08 if view in ("studio3d", "tour3d") else 0.035
                    if diff_ratio > threshold:
                        diff_img.save(ARTIFACTS / f"{case_id}_diff.png")
                        thumb.save(ARTIFACTS / f"{case_id}_actual.png")
                        visual_failures.append(f"{case_id}: {diff_ratio * 100:.2f}% pixels changed (> {threshold * 100:.1f}%)")

                # 2. Automated axe-core WCAG 2.1 AA audit (desktop light/dark + mobile light)
                if vp_name == "desktop" or (vp_name == "mobile" and theme == "light" and view in ("home", "studio2d")):
                    page.add_script_tag(path=str(AXE_PATH))
                    axe_res = page.evaluate(
                        """async (rules) => {
                          const opts = { runOnly: { type: 'rule', values: rules } };
                          const res = await window.axe.run(document, opts);
                          return res.violations.map(v => ({
                            id: v.id,
                            impact: v.impact,
                            help: v.help,
                            nodes: v.nodes.slice(0, 3).map(n => n.target.join(' ')),
                          }));
                        }""",
                        AXE_RULES,
                    )
                    for v in axe_res:
                        a11y_findings.append({"case": case_id, **v})

                # 3. Keyboard focus traversal check on desktop light core views
                if vp_name == "desktop" and theme == "light" and view in ("home", "gallery", "studio2d"):
                    kb_issues.extend(_check_keyboard_focus(page, case_id))

                context.close()

            browser.close()

    serious = [f for f in a11y_findings if f.get("impact") in ("serious", "critical")]
    summary = [
        "## Visual & Accessibility Audit",
        "",
        f"- **Cases checked:** {len(CASES)}",
        f"- **Page errors:** {len(page_errors)}",
        f"- **Visual drifts:** {len(visual_failures)}",
        f"- **axe-core findings:** {len(a11y_findings)} total ({len(serious)} serious/critical)",
        f"- **Keyboard focus issues:** {len(kb_issues)}",
        "",
    ]
    if page_errors:
        summary.extend(["### Page Errors", *[f"- {e}" for e in page_errors], ""])
    if visual_failures:
        summary.extend(["### Visual Regressions", *[f"- {e}" for e in visual_failures], ""])
    if serious:
        summary.append("### Serious/Critical axe-core Findings")
        for f in serious[:20]:
            summary.append(f"- `{f['case']}` **{f['id']}** ({f['impact']}): {f['help']} — `{'; '.join(f['nodes'])}`")
        summary.append("")
    if kb_issues:
        summary.extend(["### Keyboard Focus Issues", *[f"- {e}" for e in kb_issues], ""])

    report_md = "\n".join(summary)
    print(report_md)
    (ARTIFACTS / "audit-report.json").write_text(
        json.dumps(
            {
                "cases": len(CASES),
                "page_errors": page_errors,
                "visual_failures": visual_failures,
                "a11y_findings": a11y_findings,
                "keyboard_issues": kb_issues,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    gh_summary = os.getenv("GITHUB_STEP_SUMMARY")
    if gh_summary:
        with open(gh_summary, "a", encoding="utf-8") as fh:
            fh.write(report_md + "\n")

    if page_errors:
        return 1
    if args.strict_visual and visual_failures:
        return 1
    if args.strict_a11y and serious:
        return 1
    if kb_issues:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
