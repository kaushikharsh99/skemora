# Skemora Design System — Tungsten Optical Observatory

A unified visual specification governing Skemora's homepage, Model Gallery, 2D vector diagrams, 3D WebGL tensor atlas, Architecture Tour, and walkthrough prose from a single source of truth (`frontend/src/styles/tokens.ts` + `frontend/src/styles/theme.css`).

## Aesthetic Direction

Think anodized optical hardware (Leica / Hasselblad) resting under a calibrated warm tungsten bench lamp:

- **Zero muddy dark mode:** Dark canvas surfaces are strictly neutral, low-chroma matte carbon graphite (`#0C0D10` -> `#13161C` -> `#1B1F28` -> `#242936`). Warmth belongs strictly in the tungsten key light, warm alabaster display headlines, fine brass calibration accents, and focal highlights.
- **Architectural monograph light mode:** Sunlit archival rag paper (`#F7F5F0` -> `#FFFFFF` -> `#EFECE5` -> `#E5E0D6`) with razor-sharp obsidian ink (`#14161A`).
- **Editorial typography:** Clean geometric sans (`Inter`), **trailing-italic serif punchlines** (`Instrument Serif` italic) reserved for the closing phrase of major act headlines, and tabular monospace (`IBM Plex Mono`) for tensor shapes, dtypes, and telemetry.
- **Precision chrome:** `6px–10px` radii on controls, `12px` on cards, `1px` hairlines, `+` corner registration marks on observatory panels, and theme-aware thin custom scrollbars (`scrollbar-width: thin`).

## Surface & Ink Roles

| Role Token | Darkroom Graphite | Warm Rag Paper | Target APCA |
| --- | --- | --- | --- |
| `--surface-0` (canvas) | `#0C0D10` | `#F7F5F0` | — |
| `--surface-1` (card / glass) | `#13161C` | `#FFFFFF` | — |
| `--surface-2` (inset well / toolbar) | `#1B1F28` | `#EFECE5` | — |
| `--surface-3` (elevated / active) | `#242936` | `#E5E0D6` | — |
| `--ink-display` (display headlines) | `#F4EFE6` | `#14161A` | `|Lc| >= 96` |
| `--ink-primary` (headings / active UI) | `#F0F2F5` | `#14161A` | `|Lc| >= 95` |
| `--ink-secondary` (body prose) | `#D0D7E2` | `#434A58` | `|Lc| >= 75` |
| `--ink-muted` (telemetry / meta) | `#B0BCCC` | `#5E6574` | `|Lc| >= 60` |
| `--ink-rule` (decorative ticks only) | `#6B7485` | `#88909E` | decorative |
| `--accent-cta` / `--accent-cta-ink` | `#F2A93B` / `#0C0D10` | `#14161A` / `#FFFFFF` | high contrast |
| `--accent-bone` / ink | `#F4EFE6` / `#0C0D10` | `#FFFFFF` / `#14161A` | high contrast |

## Unified 6-Role Semantic Tensor Taxonomy

Every 3D wafer, Fresnel rim, spline conduit, 2D SVG block, legend dot, and walkthrough label uses the exact same semantic role mapping:

| Role | Dark | Light | Examples |
| --- | --- | --- | --- |
| `weight` (Cobalt Blue) | `#5B9AFF` | `#1D5BD6` | `W_E`, `W_Q`, `W_K`, `W_V`, `W_O`, `gate/up/down` |
| `act` (Optical Cyan) | `#38D3E8` | `#0B7285` | Hidden states, residual highway, token columns |
| `agg` (Tungsten / Burnt Amber) | `#F5A623` | `#B45309` | `RMSNorm`, `QK-Norm`, `RoPE`, `SiLU`, mask wall |
| `vision` (Spectral Violet) | `#A78BFA` | `#6D28D9` | Patchify, ViT blocks, registers |
| `adapter` (Signal Coral) | `#FB7185` | `#BE123C` | Projectors, Top-K router, output winner |
| `io` (Titanium / Slate) | `#B8C0CC` | `#475569` | Input prompt tiles, vocab IDs, metadata scaffolding |

**Badge legibility rule:** Semantic hues tint 3D edges, Fresnel rims, dots, conduits, and subtle borders; small text badges always pair those tints with high-contrast neutral ink (`|Lc| >= 75`).

## 5-Plane Optical Observatory Stage

1. **Plane 0 — Calibrated Studio Dome:** Radial tungsten key wash falling off to `#0C0D10` (dark) or sunlit drafting vellum (light) with procedural hash dithering (`±0.5/255`) in GLSL and subtle surface grain (`opacity: 0.03`).
2. **Plane 1 — Etched Optical Bench & Calipers:** Hairline millimeter floor grid, contact occlusion pool, `L00 → L27` elevation calipers, and quiet Zeiss-style framing reticles.
3. **Plane 2 — Parallax Silhouettes:** Low-opacity wireframe ghosts (`ViT`, `MoE`, `U-Net`) drifting behind the hero spire with scroll/pointer parallax.
4. **Plane 3 — Chamfered Optical-Wafer Tensors:** Smoked mineral glass (dark) / frosted ceramic (light) cuboids with `fwidth()` procedural `every 256 cells` UV etching, role-tinted Fresnel rims, instanced cubic-bezier signal packets, and notched log-compression breaks on 151k-row vocab slabs.
5. **Plane 4 — Non-Overlapping Narrative Overlay:** Single continuous `GSAP ScrollTrigger` + `Lenis` master progress (`0 -> 1`), left-rail frosted cards (`max-width: 370px`), right-side vertical chapter scrubber rail, collapsible Live Tensor Telemetry HUD, and global `Human ↔ Matrix` lens toggle.

## SafeTensors Local Inspection Contract

All local `.safetensors` drops are parsed exclusively via `File.slice()` in browser memory with zero code execution: 8-byte unsigned little-endian `uint64` header length `N` -> `N`-byte UTF-8 JSON header beginning with `{` (capped at `100 MB`) -> contiguous, hole-free, non-overlapping little-endian row-major tensor buffer. Optional `__metadata__` string-to-string pairs are surfaced strictly as unverified creator labels.
