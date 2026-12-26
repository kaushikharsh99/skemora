#!/usr/bin/env python3
"""Offline-friendly Playwright WebGL2 E2E smoke test against the built frontend preview."""
from __future__ import annotations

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

from playwright.sync_api import expect, sync_playwright

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"

def _make_st_header(entries: dict[str, tuple[str, list[int]]]) -> bytes:
    raw = {k: {"dtype": dt, "shape": sh, "data_offsets": [0, 64]} for k, (dt, sh) in entries.items()}
    jb = json.dumps(raw, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(jb)) + jb

def _build_st_payloads(fixtures: dict[str, dict]) -> dict[str, tuple[dict, bytes]]:
    payloads: dict[str, tuple[dict, bytes]] = {}
    for mid, cfg in fixtures.items():
        header_tensors: dict[str, tuple[str, list[int]]] = {}
        weight_map: dict[str, str] = {}
        if "vit" in mid.lower():
            header_tensors = {
                "vit.embeddings.patch_embeddings.projection.weight": ("F32", [768, 3, 16, 16]),
                "vit.encoder.layer.0.attention.attention.query.weight": ("F32", [768, 768]),
                "classifier.weight": ("F32", [1000, 768]),
            }
            for k in header_tensors:
                weight_map[k] = "model-00001.safetensors"
            for layer_idx in range(int(cfg.get("num_hidden_layers", 12))):
                weight_map[f"vit.encoder.layer.{layer_idx}.attention.attention.query.weight"] = "model-00001.safetensors"
        elif "vl" in mid.lower():
            header_tensors = {
                "visual.patch_embed.proj.weight": ("BF16", [1280, 3, 2, 14, 14]),
                "visual.blocks.0.attn.qkv.weight": ("BF16", [3840, 1280]),
                "visual.merger.mlp.0.weight": ("BF16", [5120, 5120]),
                "visual.merger.mlp.2.weight": ("BF16", [3584, 5120]),
                "model.embed_tokens.weight": ("BF16", [152064, 3584]),
                "model.layers.0.self_attn.q_proj.weight": ("BF16", [3584, 3584]),
            }
            for k in header_tensors:
                weight_map[k] = "model-00001.safetensors"
            for v_idx in range(int(cfg.get("vision_config", {}).get("depth", 32))):
                weight_map[f"visual.blocks.{v_idx}.attn.qkv.weight"] = "model-00001.safetensors"
            for t_idx in range(int(cfg.get("num_hidden_layers", 28))):
                weight_map[f"model.layers.{t_idx}.self_attn.q_proj.weight"] = "model-00001.safetensors"
        else:
            h = int(cfg.get("hidden_size", 1024))
            v = int(cfg.get("vocab_size", 32000))
            inter = int(cfg.get("intermediate_size", h * 3))
            n_layers = int(cfg.get("num_hidden_layers", 24))
            n_heads = int(cfg.get("num_attention_heads", 16))
            h_dim = int(cfg.get("head_dim", h // n_heads))
            q_dim = n_heads * h_dim
            kv_dim = int(cfg.get("num_key_value_heads", 8)) * h_dim
            header_tensors = {
                "model.embed_tokens.weight": ("BF16", [v, h]),
                "model.layers.0.self_attn.q_proj.weight": ("BF16", [q_dim, h]),
                "model.layers.0.self_attn.k_proj.weight": ("BF16", [kv_dim, h]),
                "model.layers.0.self_attn.v_proj.weight": ("BF16", [kv_dim, h]),
                "model.layers.0.self_attn.o_proj.weight": ("BF16", [h, q_dim]),
                "model.layers.0.mlp.gate_proj.weight": ("BF16", [inter, h]),
                "model.layers.3.self_attn.q_proj.weight": ("BF16", [q_dim, h]),
                "model.norm.weight": ("BF16", [h]),
            }
            if not cfg.get("tie_word_embeddings"):
                header_tensors["lm_head.weight"] = ("BF16", [v, h])
            for k in header_tensors:
                weight_map[k] = "model-00001.safetensors"
            for layer_idx in range(n_layers):
                weight_map[f"model.layers.{layer_idx}.self_attn.q_proj.weight"] = "model-00001.safetensors"
                weight_map[f"model.layers.{layer_idx}.mlp.gate_proj.weight"] = "model-00001.safetensors"
        idx = {"metadata": {"total_size": 1_200_000_000}, "weight_map": weight_map}
        payloads[mid] = (idx, _make_st_header(header_tensors))
    return payloads

MODEL_FIXTURES = {
    "allenai/Olmo-3-7B-Instruct": FIXTURES / "olmo3_7b.json",
    "HuggingFaceTB/SmolLM3-3B": FIXTURES / "smollm3_3b.json",
    "Qwen/Qwen3-0.6B": FIXTURES / "qwen3_06b.json",
    "google/vit-base-patch16-224": FIXTURES / "vit_base.json",
    "Qwen/Qwen2.5-VL-7B-Instruct": FIXTURES / "qwen2_5_vl_7b.json",
}


def wait_for_server(url: str, timeout_s: float = 20.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if resp.status < 500:
                    return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"Preview server did not become ready at {url}")


def diagram_node_ids(page) -> list[str]:
    return page.locator("[data-node-id][role='button']").evaluate_all(
        "(nodes) => nodes.map(node => node.getAttribute('data-node-id'))"
    )


@contextmanager
def preview_server(port: int = 4179):
    base_url = os.getenv("E2E_BASE_URL")
    if base_url:
        yield base_url
        return

    dist_index = ROOT / "frontend" / "dist" / "index.html"
    if not dist_index.exists():
        raise RuntimeError("frontend/dist is missing. Run `npm --prefix frontend run build` first.")

    log_file = tempfile.TemporaryFile(mode="w+", encoding="utf-8")
    proc = subprocess.Popen(
        ["npm", "--prefix", str(ROOT / "frontend"), "run", "preview", "--", "--port", str(port), "--strictPort"],
        stdout=log_file,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    url = f"http://127.0.0.1:{port}/"
    try:
        try:
            wait_for_server(url)
        except Exception:
            log_file.seek(0)
            output = log_file.read()[-2000:]
            if output:
                print(f"Preview server output:\n{output}", file=sys.stderr)
            raise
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
            proc.wait(timeout=2)
        finally:
            log_file.close()


def main() -> int:
    loaded_fixtures = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in MODEL_FIXTURES.items()}
    st_payloads = _build_st_payloads(loaded_fixtures)
    console_errors: list[str] = []
    page_errors: list[str] = []

    with preview_server() as base_url:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                args=[
                    "--use-gl=angle",
                    "--use-angle=swiftshader",
                    "--enable-webgl",
                    "--ignore-gpu-blocklist",
                ],
            )
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.context.tracing.start(screenshots=True, snapshots=True, sources=False)
            trace_stopped = False

            def handle_hf(route):
                url = route.request.url
                if url.startswith("https://huggingface.co/api/models"):
                    route.fulfill(
                        status=200,
                        content_type="application/json",
                        body=json.dumps([{"id": m, "author": m.split("/")[0], "downloads": 1000} for m in loaded_fixtures]),
                    )
                    return
                for model_id, cfg in loaded_fixtures.items():
                    if model_id in url and url.endswith("/config.json"):
                        route.fulfill(status=200, content_type="application/json", body=json.dumps(cfg))
                        return
                    if model_id in url and url.endswith("/model.safetensors.index.json"):
                        idx_obj, _ = st_payloads[model_id]
                        route.fulfill(status=200, content_type="application/json", body=json.dumps(idx_obj))
                        return
                    if model_id in url and ".safetensors" in url:
                        _, blob = st_payloads[model_id]
                        rng = route.request.headers.get("range", "")
                        if rng.startswith("bytes="):
                            spec_str = rng[6:].strip()
                            if "," in spec_str or "-" not in spec_str:
                                route.fulfill(
                                    status=416,
                                    headers={"Content-Range": f"bytes */{len(blob)}"},
                                    content_type="text/plain",
                                    body="Unsupported Range header",
                                )
                                return
                            start_s, end_s = spec_str.split("-", 1)
                            try:
                                if not start_s and end_s:
                                    suffix_len = int(end_s)
                                    if suffix_len <= 0:
                                        raise ValueError("empty suffix")
                                    start = max(0, len(blob) - suffix_len)
                                    end = len(blob) - 1
                                else:
                                    start = int(start_s) if start_s else 0
                                    end = int(end_s) if end_s else len(blob) - 1
                                if start < 0 or start >= len(blob) or end < start:
                                    raise ValueError("out of bounds")
                                end = min(end, len(blob) - 1)
                            except ValueError:
                                route.fulfill(
                                    status=416,
                                    headers={"Content-Range": f"bytes */{len(blob)}"},
                                    content_type="text/plain",
                                    body="Range Not Satisfiable",
                                )
                                return
                            chunk = blob[start : end + 1]
                            route.fulfill(
                                status=206,
                                headers={"Content-Range": f"bytes {start}-{start + len(chunk) - 1}/{len(blob) + 1024}"},
                                content_type="application/octet-stream",
                                body=chunk,
                            )
                        else:
                            route.fulfill(status=200, content_type="application/octet-stream", body=blob)
                        return
                if url.endswith("/config.json"):
                    page_errors.append(f"Unexpected unmocked /config.json request: {url}")
                    route.fulfill(status=404, content_type="text/plain", body=f"Unexpected config fixture request: {url}")
                    return
                if "safetensors" in url:
                    route.fulfill(status=404, content_type="text/plain", body="Not present in offline fixture")
                    return
                route.fulfill(status=200, content_type="application/json", body="{}")

            page.route("https://huggingface.co/**", handle_hf)
            page.on("pageerror", lambda exc: page_errors.append(str(exc)))

            def on_console(msg):
                txt = msg.text
                loc_url = getattr(msg, "location", {}).get("url", "")
                if "status of 404" in txt and loc_url.startswith("https://huggingface.co/"):
                    return
                if msg.type == "error" or "THREE.WebGLProgram" in txt or "Shader Error" in txt:
                    console_errors.append(txt)

            page.on("console", on_console)

            # 1. Home page & modality filter tabs
            page.goto(base_url, wait_until="domcontentloaded")
            page.locator("h1").wait_for(timeout=10000)
            page.get_by_role("tab", name="Vision", exact=True).click()
            assert page.locator(".example-chip").count() >= 2, "Expected Vision chips"

            # 1b. Nested model URL with dots (#117) boots cleanly from production preview
            page.goto(f"{base_url}Qwen/Qwen3-0.6B", wait_until="domcontentloaded")
            page.locator(".brand").wait_for(state="visible", timeout=15000)
            page.locator(".inspector-model-overview").wait_for(state="visible", timeout=15000)

            # 2. Load ViT in 3D Deep and check layout invariants
            page.goto(f"{base_url}?model=google/vit-base-patch16-224&view=3d&preset=3", wait_until="domcontentloaded")
            page.locator(".inspector-model-overview").wait_for(timeout=10000)
            canvas = page.locator(".scene3d-host canvas")
            canvas.wait_for(state="visible", timeout=10000)
            page.wait_for_timeout(450)

            metrics = page.evaluate("""() => {
              const scrubber = document.querySelectorAll('.flow-sim-scrubber').length;
              const liveCta = document.querySelector('.stage-live-cta')?.getBoundingClientRect();
              const stage = document.querySelector('.interactive-stage')?.getBoundingClientRect();
              const cvs = document.querySelector('.scene3d-host canvas')?.getBoundingClientRect();
              const bar = document.querySelector('.diagram-workspace-toolbar')?.getBoundingClientRect();
              return {
                scrubber,
                overflowX: document.documentElement.scrollWidth > window.innerWidth,
                liveInTopRightCorner: Boolean(
                  liveCta && stage &&
                  liveCta.top >= stage.top &&
                  liveCta.top <= stage.top + 32 &&
                  liveCta.right <= stage.right &&
                  liveCta.right >= stage.right - 32 &&
                  liveCta.height >= 42
                ),
                toolbarH: bar ? bar.height : 0,
                canvasW: cvs ? cvs.width : 0,
                canvasH: cvs ? cvs.height : 0,
              };
            }""")
            assert metrics["scrubber"] == 0, f"Removed scrubber still rendered: {metrics}"
            assert not metrics["overflowX"], f"Horizontal overflow detected: {metrics}"
            assert metrics["liveInTopRightCorner"], f"Watch Live Explanation should sit in top-right canvas corner: {metrics}"
            assert 0 < metrics["toolbarH"] < 60, f"Workspace toolbar should be a single row: {metrics}"
            assert metrics["canvasW"] > 300 and metrics["canvasH"] > 200, f"Invalid 3D canvas size: {metrics}"

            # Check layer-specific position encoding and the section camera controls.
            page.goto(f"{base_url}?model=HuggingFaceTB/SmolLM3-3B&view=3d&preset=3")
            page.locator("#diagram-layer-select").select_option("3")
            shortcuts = page.get_by_role("navigation", name="3D camera shortcuts")
            attention = shortcuts.get_by_role("button", name="Layer 3 · Attention")
            spacing = page.get_by_role("group", name="Tensor spacing")
            for name in ("Compact", "Spread", "Standard"):
                button = spacing.get_by_role("button", name=name)
                button.click(timeout=10000)
                assert button.get_attribute("aria-pressed") == "true"
                assert page.locator(".scene3d-host canvas").count() == 1
                page.get_by_role("button", name="Share view link").click()
                page.reload()
                button.wait_for(timeout=10000)
                assert button.get_attribute("aria-pressed") == "true", f"Shared view lost {name} spacing"
            attention.click(timeout=10000)
            assert "NoPE" in attention.get_attribute("title")
            shortcuts.get_by_role("button", name="Fit model").click()

            # 3. Load Qwen3-0.6B 3D Deep, start Live Explanation from top-right canvas CTA, step walkthrough, open Compare
            try:
                page.goto(f"{base_url}?model=Qwen/Qwen3-0.6B&view=3d&preset=3", wait_until="domcontentloaded")
                page.locator(".inspector-model-overview").wait_for(state="visible", timeout=15000)
                page.locator(".scene3d-host canvas").wait_for(state="visible", timeout=15000)
                page.wait_for_timeout(450)
                assert page.locator(".flow-sim-bar").count() == 0, "Main 3D view should not show the playback bar"
                assert page.locator(".scene3d-start-tour").count() == 0, "Duplicate internal 3D button should be gone"
                live_cta = page.locator(".stage-live-cta")
                live_cta.wait_for(state="visible", timeout=10000)
                live_cta.scroll_into_view_if_needed()
                assert live_cta.count() == 1
                live_cta.click()
                tour = page.locator("dialog.inference-dialog[open]")
                # Poll via timer rather than rAF because SwiftShader WebGL2 init can starve rAF visibility checks.
                page.wait_for_function(
                    """() => {
                      const d = document.querySelector('dialog.inference-dialog[open]');
                      if (!d || !d.open) return false;
                      const cs = getComputedStyle(d);
                      const r = d.getBoundingClientRect();
                      if (cs.display === 'none' || cs.visibility !== 'visible' || Number(cs.opacity) <= 0 || r.width <= 0 || r.height <= 0) {
                        return false;
                      }
                      const c = d.querySelector('.tour3d-stage canvas');
                      if (!c) return false;
                      const cr = c.getBoundingClientRect();
                      return cr.width > 0 && cr.height > 0;
                    }""",
                    polling=250,
                    timeout=45000,
                )
            except Exception:
                trace_path = pathlib.Path(tempfile.gettempdir()) / "skemora-e2e-tour-trace.zip"
                try:
                    page.context.tracing.stop(path=str(trace_path))
                    trace_stopped = True
                    print(f"Saved Playwright trace to {trace_path}")
                except Exception:
                    pass
                diag = page.evaluate("""() => {
                    const d = document.querySelector('dialog.inference-dialog');
                    if (!d) return { exists: false };
                    const cs = getComputedStyle(d);
                    const r = d.getBoundingClientRect();
                    return {
                        exists: true,
                        open: d.open,
                        attrOpen: d.hasAttribute('open'),
                        display: cs.display,
                        visibility: cs.visibility,
                        opacity: cs.opacity,
                        w: Math.round(r.width),
                        h: Math.round(r.height),
                        tourCanvas: d.querySelectorAll('.tour3d-stage canvas').length,
                    };
                }""")
                print(
                    f"E2E DIAGNOSTIC (step 3): url={page.url} "
                    f"dialog={page.locator('dialog.inference-dialog').count()} "
                    f"skeleton={page.locator('.inference-skeleton-backdrop').count()} "
                    f"state={diag}"
                )
                for err in page_errors:
                    print(f"  [pageerror] {err}")
                for err in console_errors:
                    print(f"  [console] {err}")
                raise
            next_step = tour.get_by_role("button", name="Next step")
            # Step to the first attention stage and verify Issue #13 Head & GQA group isolation controls.
            for _ in range(5):
                next_step.click()
                page.wait_for_timeout(120)
                if tour.locator(".scene3d-head-filter").count() > 0:
                    break
            head_filter = tour.locator(".scene3d-head-filter")
            head_filter.wait_for(state="visible", timeout=5000)
            head_select = head_filter.get_by_label("Isolate attention head")
            group_select = head_filter.get_by_label("Filter GQA KV group")
            head_select.select_option("1")
            assert group_select.input_value() == "0"
            head_select.select_option("7")
            page.wait_for_timeout(150)
            assert group_select.input_value() == "3"
            group_select.select_option("2")
            assert head_select.input_value() == "all"
            head_filter.get_by_role("button", name="All").click()
            assert head_select.input_value() == "all" and group_select.input_value() == "all"
            assert "Step " in tour.locator(".inference-step-counter").inner_text()
            before_counter = tour.locator(".inference-step-counter").inner_text().strip()
            assert tour.get_by_text("Live Tensor Execution").count() == 0
            tour.get_by_role("tab", name="Step cards").click()
            page.wait_for_timeout(200)
            after_counter = tour.locator(".inference-step-counter").inner_text().strip()
            assert after_counter == before_counter, (
                f"Views must share one step index: {before_counter!r} != {after_counter!r}"
            )
            tour.locator(".sc-visual svg").wait_for(state="visible", timeout=4000)
            assert tour.get_by_text("Watch in 3D").count() == 0
            tour.get_by_role("button", name="Close").first.click()
            page.wait_for_timeout(150)

            page.locator(".stage-live-cta").click()
            page.locator("dialog.inference-dialog").wait_for(state="visible", timeout=15000)
            page.locator("dialog.inference-dialog").get_by_role("button", name="Close").first.click()
            page.wait_for_timeout(150)

            compare_button = page.locator(".btn-compare")
            compare_button.click()
            compare_dialog = page.get_by_role("dialog", name="Side-by-Side Architecture Comparison")
            compare_input = compare_dialog.get_by_role("combobox", name="Compare with Model:")
            compare_close = compare_dialog.get_by_role("button", name="Close Comparison")
            expect(compare_input).to_be_focused()
            for keys, sequence in (
                ("Shift+Tab", (compare_close, compare_input, compare_close)),
                ("Tab", (compare_input, compare_close, compare_input, compare_close)),
            ):
                for control in sequence:
                    page.keyboard.press(keys)
                    expect(control).to_be_focused()
            page.keyboard.press("Escape")
            expect(compare_dialog).not_to_be_visible()
            expect(compare_button).to_be_focused()

            # Editing can start a search without displaying a listbox.
            compare_button.click()
            expect(compare_input).to_be_focused()
            compare_input.fill(" ")
            expect(compare_input).to_have_attribute("aria-expanded", "false")
            expect(compare_dialog.get_by_role("listbox")).not_to_be_visible()
            compare_input.press("Escape")
            expect(compare_dialog).not_to_be_visible()
            expect(compare_button).to_be_focused()

            # A visible listbox gets the first Escape; the dialog gets the next.
            compare_button.click()
            compare_input.fill("qwen")
            expect(compare_dialog.get_by_role("listbox")).to_be_visible()
            compare_input.press("Escape")
            expect(compare_dialog.get_by_role("listbox")).not_to_be_visible()
            expect(compare_dialog).to_be_visible()
            expect(compare_input).to_be_focused()
            compare_input.press("Escape")
            expect(compare_dialog).not_to_be_visible()
            expect(compare_button).to_be_focused()

            # 4. VLM stage filtering, layer selectors, canvas switching, and preset updates
            page.goto(
                f"{base_url}?model=Qwen/Qwen2.5-VL-7B-Instruct&view=2d&preset=3",
                wait_until="domcontentloaded",
            )
            stage_filter = page.get_by_role("group", name="VLM Stage Filter")
            stage_filter.wait_for(timeout=10000)
            all_node_ids = diagram_node_ids(page)
            assert (
                "vision_layer_0_attention" in all_node_ids
                and "vision_projector" in all_node_ids
                and "layer_0_attention" in all_node_ids
                and "embed_tokens" in all_node_ids
                and "vision_layer_0_qkv_fused" in all_node_ids
                and "proj_fc1" in all_node_ids
                and "layer_0_q_proj" in all_node_ids
            ), f"Unexpected initial VLM components: {all_node_ids}"

            for stage_name in ("Vision", "Projector", "Text"):
                stage_filter.get_by_role("button", name=stage_name, exact=True).click()
                page.wait_for_function(
                    """previous => {
                      const current = Array.from(document.querySelectorAll("[data-node-id][role='button']"))
                        .map(node => node.getAttribute("data-node-id")).sort()
                      return current.length > 0 && JSON.stringify(current) !== JSON.stringify(previous)
                    }""",
                    arg=sorted(all_node_ids),
                    timeout=10000,
                )
                stage_node_ids = diagram_node_ids(page)
                assert stage_node_ids, f"{stage_name} stage rendered no components"
                assert set(stage_node_ids) != set(all_node_ids), (
                    f"{stage_name} stage did not filter components: {stage_node_ids}"
                )
                if stage_name == "Vision":
                    assert "vision_layer_0_qkv_fused" in stage_node_ids
                    assert (
                        "proj_fc1" not in stage_node_ids
                        and "layer_0_q_proj" not in stage_node_ids
                    ), f"Unexpected non-vision nodes in stage: {stage_node_ids}"
                elif stage_name == "Projector":
                    assert "proj_fc1" in stage_node_ids
                    assert (
                        "vision_layer_0_qkv_fused" not in stage_node_ids
                        and "layer_0_q_proj" not in stage_node_ids
                    ), f"Unexpected non-projector nodes in stage: {stage_node_ids}"
                else:
                    assert "layer_0_q_proj" in stage_node_ids and "embed_tokens" in stage_node_ids
                    assert (
                        "vision_layer_0_qkv_fused" not in stage_node_ids and "proj_fc1" not in stage_node_ids
                    ), f"Unexpected non-text nodes in stage: {stage_node_ids}"

            stage_filter.get_by_role("button", name="All", exact=True).click()
            page.wait_for_function(
                """expected => {
                  const current = Array.from(document.querySelectorAll("[data-node-id][role='button']"))
                    .map(node => node.getAttribute("data-node-id")).sort()
                  return JSON.stringify(current) === JSON.stringify(expected)
                }""",
                arg=sorted(all_node_ids),
                timeout=10000,
            )
            assert set(diagram_node_ids(page)) == set(all_node_ids)
            page.get_by_label("Vision Layer:").select_option("1")
            page.get_by_label("Text Layer:").select_option("1")
            assert page.get_by_label("Vision Layer:").input_value() == "1"
            assert page.get_by_label("Text Layer:").input_value() == "1"

            view_switch = page.get_by_role("group", name="Diagram view")
            view_switch.get_by_role("button", name="3D", exact=True).click()
            canvas_region = page.get_by_role("region", name="3D architecture canvas")
            canvas_region.locator("canvas").wait_for(state="visible", timeout=10000)
            detail_presets = page.get_by_role("radiogroup", name="Detail Preset")
            for preset_name in ("1 · Overview", "2 · Modules", "3 · Deep"):
                preset = detail_presets.get_by_role("radio", name=preset_name, exact=True)
                preset.click()
                assert preset.get_attribute("aria-checked") == "true", f"{preset_name} did not activate"
                page.wait_for_timeout(450)

            view_switch.get_by_role("button", name="2D", exact=True).click()
            page.get_by_role("group", name="VLM Stage Filter").wait_for()
            assert page.locator("[data-node-id][role='button']").count() > 0

            # 5. Search expands a collapsed q_proj ancestor and selects it in the Inspector
            page.goto(f"{base_url}?model=Qwen/Qwen3-0.6B&view=2d&preset=1", wait_until="domcontentloaded")
            search = page.get_by_role("combobox", name="Search architecture components")
            search.wait_for(timeout=10000)
            page.locator("[data-node-id][role='button']").first.wait_for(timeout=10000)
            assert page.locator("[data-node-id*='q_proj'][role='button']").count() == 0
            search.fill("q_proj")
            results = page.get_by_role("listbox", name="Component search results")
            results.get_by_role("option").first.click()
            selected_node = page.locator("[data-node-id][aria-pressed='true']")
            selected_node.wait_for(state="visible", timeout=5000)
            selected_id = selected_node.get_attribute("data-node-id") or ""
            assert "q_proj" in selected_id, f"Search selected the wrong component: {selected_id}"
            inspector_heading = page.get_by_role("complementary").get_by_role("heading", level=3)
            inspector_heading.wait_for()
            assert "Query" in inspector_heading.inner_text(), "Inspector did not select the query projection"

            # 6. Mobile & tablet responsive layout invariants (Issue #102)
            page.set_viewport_size({"width": 390, "height": 844})
            page.wait_for_function(
                """() => {
                  const panel = document.querySelector('.contextual-inspector-panel');
                  return Boolean(panel && panel.getBoundingClientRect().top >= window.innerHeight - 4);
                }""",
                polling=100,
                timeout=5000,
            )
            mob = page.evaluate("""() => {
              const stage = document.querySelector('.interactive-stage')?.getBoundingClientRect();
              const bar = document.querySelector('.diagram-workspace-toolbar')?.getBoundingClientRect();
              const panel = document.querySelector('.contextual-inspector-panel')?.getBoundingClientRect();
              const dock = document.querySelector('.mobile-stage-dock')?.getBoundingClientRect();
              return {
                overflowX: document.documentElement.scrollWidth > window.innerWidth,
                stageH: stage ? stage.height : 0,
                toolbarH: bar ? bar.height : 0,
                panelTop: panel ? panel.top : 0,
                innerH: window.innerHeight,
                dockVisible: Boolean(dock && dock.height >= 32),
              };
            }""")
            assert not mob["overflowX"], f"Mobile horizontal overflow detected: {mob}"
            assert mob["stageH"] >= 500, f"Mobile 2D stage collapsed: {mob}"
            assert 0 < mob["toolbarH"] <= 56, f"Mobile toolbar wrapped past single row: {mob}"
            assert mob["panelTop"] >= mob["innerH"] - 4, f"Mobile inspector should start collapsed off-canvas: {mob}"
            assert mob["dockVisible"], f"Mobile bottom action dock missing: {mob}"

            page.locator(".mobile-dock-btn:not(.is-primary)").first.click()
            page.wait_for_timeout(300)
            open_top = page.evaluate("document.querySelector('.contextual-inspector-panel')?.getBoundingClientRect().top ?? 9999")
            assert open_top < mob["innerH"] - 80, f"Mobile inspector sheet did not slide up: top={open_top}"
            page.locator(".mobile-inspector-close").click()
            page.wait_for_timeout(250)

            page.set_viewport_size({"width": 768, "height": 1024})
            page.wait_for_timeout(250)
            tab = page.evaluate("""() => ({
              overflowX: document.documentElement.scrollWidth > window.innerWidth,
              stageH: document.querySelector('.interactive-stage')?.getBoundingClientRect().height ?? 0,
            })""")
            assert not tab["overflowX"] and tab["stageH"] >= 600, f"Tablet 2D layout invariant failed: {tab}"

            if not trace_stopped:
                page.context.tracing.stop()
            browser.close()

    if page_errors or console_errors:
        print("E2E SMOKE FAILED due to runtime errors:")
        for err in page_errors:
            print(f"  [pageerror] {err}")
        for err in console_errors:
            print(f"  [console] {err}")
        return 1

    print("E2E WEBGL2 SMOKE PASSED (0 page errors, 0 console/shader errors, layout invariants verified)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
