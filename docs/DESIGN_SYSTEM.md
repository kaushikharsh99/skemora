# Skemora Design System (Tungsten Optical Observatory)

One unified visual guideline governing the Deep Zoom homepage film (`FilmStory`), Model Gallery, Studio chrome, 2D SVG diagrams, WebGL2 3D Tensor Atlas, Live Explanation walkthrough, and Theme Guide (`?view=theme`).

Every color token originates from [tokens.ts](../frontend/src/styles/tokens.ts), is mirrored in CSS variables inside [theme.css](../frontend/src/styles/theme.css), and drives `ATLAS_COLORS` in [core.ts](../frontend/src/visualization/diagram/atlas/core.ts) as well as the homepage film palette in [filmPalette.ts](../frontend/src/components/film/filmPalette.ts).

---

## 1. Core Principles

- **Darkroom Graphite & Architectural Warm Paper:** Dark canvas surfaces use strictly neutral, low-chroma matte carbon graphite (`#0C0D10` shell, `#08090B` film stage). Warmth is reserved for display ink (`#F4EFE6`), incandescent tungsten accents (`#F2A93B`), and focal highlights. Light mode uses sunlit warm rag paper (`#F7F5F0`) with obsidian ink (`#14161A`).
- **Zero Gradients in Brand Marks & 2D Diagrams:** The 3-bar Skemora mark ([Icons.tsx](../frontend/src/shared/ui/Icons.tsx), [favicon.svg](../frontend/public/favicon.svg), `docs/media/logo-*.svg`) uses three flat rising bars stepped in opacity (`0.34`, `0.66`, `1.0`) — `#F1EEDB` on `#101011` in dark mode and `#14161A` on `#F7F5F0` in light mode.
- **Zero Unicode Emojis in Source:** All interface iconography uses monoline SVGs from `frontend/src/shared/ui/Icons.tsx` (enforced by `scripts/check_repo_hygiene.py`).
- **Editorial Typography:** `Inter` (display/UI), `Instrument Serif` italic (closing cadence inside major headlines), and `IBM Plex Mono` (repo IDs, code, tensor shapes, and tabular numeric columns).
- **Reduced Motion First:** Transitions collapse gracefully under `prefers-reduced-motion: reduce`, and theme fades skip view transitions when reduced motion is enabled.

---

## 2. Surfaces, Inks & Primary Actions

| Role Token | Light Mode (Warm Paper) | Dark Mode (Darkroom Graphite) | Usage |
| --- | --- | --- | --- |
| `--surface-0` | `#F7F5F0` | `#0C0D10` | Primary page canvas (`#08090B` for film stage backdrop) |
| `--surface-1` | `#FFFFFF` | `#13161C` | Cards, panels, modals, glass surfaces |
| `--surface-2` | `#EFECE5` | `#1B1F28` | Inset wells, toolbars, segmented tracks |
| `--surface-3` | `#E5E0D6` | `#242936` | Elevated controls and active rows |
| `--border-subtle` | `rgba(20, 22, 26, 0.11)` | `rgba(255, 255, 255, 0.09)` | Structural 1px hairlines |
| `--border-strong` | `rgba(20, 22, 26, 0.22)` | `rgba(255, 255, 255, 0.18)` | Inputs, frames, outlines |
| `--border-warm` | `rgba(180, 83, 9, 0.30)` | `rgba(242, 169, 59, 0.28)` | Active tungsten highlight border |
| `--ink-display` | `#14161A` | `#F4EFE6` | Display headlines |
| `--ink-primary` | `#14161A` | `#F0F2F5` | Headings and active UI text |
| `--ink-secondary` | `#434A58` | `#D0D7E2` | Body prose |
| `--ink-muted` | `#5E6574` | `#B0BCCC` | Metadata and telemetry |
| `--accent-cta` / `--accent-cta-ink` | `#14161A` / `#FFFFFF` | `#F2A93B` / `#0C0D10` | Primary call-to-action controls |
| `--accent-tungsten` | `#B45309` | `#F2A93B` | Focus rings, highlights, active film spark |

---

## 3. Unified Six-Role Semantic Tensor Taxonomy

All 2D SVG blocks, 3D WebGL slabs, legend dots, badges, and walkthrough visuals share these six roles (defined in `TENSOR_ROLES` inside `tokens.ts`):

| Role | Name | CSS Variable | Light Hex | Dark Hex | Semantic Usage |
| --- | --- | --- | --- | --- | --- |
| **Weights** | Cobalt Blue | `--tensor-weight` | `#1D5BD6` | `#5B9AFF` | Learned matrices (`W_E`, `W_Q`, `W_K`, `W_V`, `W_O`, MLP) |
| **Activations** | Optical Cyan | `--tensor-act` | `#0B7285` | `#38D3E8` | Per-token states, residual streams, verified pills |
| **Norm / Gate / Softmax** | Tungsten Amber | `--tensor-agg` | `#B45309` | `#F5A623` | `RMSNorm`, `QK-Norm`, `RoPE`, `SiLU`, causal masks |
| **Vision** | Spectral Violet | `--tensor-vision` | `#6D28D9` | `#A78BFA` | Patch embeddings, ViT blocks, vision registers |
| **Projector / Router** | Signal Coral | `--tensor-adapter` | `#BE123C` | `#FB7185` | Cross-modal projectors, MoE Top-K routers |
| **Tokens / IO** | Titanium Silver | `--tensor-io` | `#475569` | `#B8C0CC` | Input prompt tokens, vocab IDs, neutral scaffolding |

---

## 4. Radii, Elevation & Custom Scrollbars

| Token | Value | Use |
| --- | --- | --- |
| `--radius-xs` | `4px` | Micro badges, inline code tags |
| `--radius-sm` | `6px` | Compact buttons, chips |
| `--radius-md` | `8px` | Inputs, toolbar controls, nav pills |
| `--radius-lg` | `12px` | Cards, panels, preview frames |
| `--radius-xl` | `14px` | Large modals and showcase containers |
| `--radius-pill` | `9999px` | Theme switch, pills |

Scrollbars use theme-matched tokens (`--scroll-track`, `--scroll-thumb`, `--scroll-thumb-hover`) with `scrollbar-width: thin` so Dark Mode never displays native light scrollbars.

---

## 5. Homepage Film Palette (`frontend/src/components/film/filmPalette.ts`)

The scroll-driven `Qwen3-0.6B` film mirrors the same semantic roles against a seamless canvas backdrop (`--film-bg` in `film.css` must match `bg` in `filmPalette.ts`):

- **Dark:** `bg: #08090B`, `blue: #5B9AFF`, `cyan: #38D3E8`, `amber: #F2A93B`, `card: #13161C`
- **Light:** `bg: #F7F5F0`, `blue: #3F7DF0`, `cyan: #1AA3BC`, `amber: #A84A06` (`amberFill: #EE9A2B`), `card: #FFFFFF`

---

## 6. Top Bar, Theme Switch & Shared Type (`frontend/src/styles/shell.css`)

- `shell.css` loads last and holds the top bar layout, the light/dark switch, and shared gallery type sizes.
- The switch is a `role="switch"` button named "Dark mode". Its state tracks `data-theme` on `document.documentElement` before React mounts (`index.html`), and `switchTheme()` in `theme.ts` applies a short View Transition fade when supported and motion is allowed.
- Non-CSS renderers (WebGL2 3D Atlas, `FilmStage`) listen for the `themechange` window event and repaint live.
- Use `Inter` for prose and UI, `Instrument Serif` italic only for headline emphasis, and `IBM Plex Mono` for code, model IDs, and tensor shapes. Keep `tabular-nums` strictly on aligned numeric columns.
- Visit **`?view=theme`** directly to inspect `ATLAS_COLORS` swatches and copy CSS variables live (no longer linked in the top navbar or homepage footer).
