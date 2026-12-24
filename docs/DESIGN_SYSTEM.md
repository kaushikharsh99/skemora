# Skemora Design System (Archival Paper & Moss)

One universal visual guideline governing the poster-horizon landing page, dedicated **Theme Guide** (`?view=theme`), 2D SVG diagrams, inspector chrome, modals, loading skeletons, and live forward-pass walkthrough.

Every color token is anchored directly to the six botanical mineral tensor roles rendered in the WebGL2 3D Tensor Atlas ([atlas/core.ts](../frontend/src/visualization/diagram/atlas/core.ts)) and implemented once inside [theme.css](../frontend/src/styles/theme.css).

---

## 1. Core Principles

- **Archival Paper & Quiet Olive Dusk:** Warm cream drafting paper (`#f3f1e2`) in light mode and olive-graphite dusk (`#10140f`) in dark mode, with subtle dot-grid canvases and crisp 1px hairlines. Both modes share the exact same hero image (`/media/hero-field-light.webp`); dark mode applies a twilight CSS filter.
- **Zero Gradients in Brand Marks & 2D Diagrams:** The 3-strata Skemora mark ([Icons.tsx](../frontend/src/shared/ui/Icons.tsx), [favicon.svg](../frontend/public/favicon.svg), `docs/media/logo-*.svg`) uses flat rising horizontal bars in single `currentColor`.
- **Zero Unicode Emojis in Source:** Use monoline SVG icons from `frontend/src/shared/ui/Icons.tsx` (enforced by `scripts/check_repo_hygiene.py`).
- **Editorial Typography:** `Bricolage Grotesque` (display), `IBM Plex Sans` (UI/body), and `IBM Plex Mono` (shapes/repo IDs/tabular numerals) with offline-safe system fallbacks.
- **Reduced Motion First:** Transitions and shimmer animations collapse instantly under `prefers-reduced-motion: reduce`.

---

## 2. Primary UI Accent & Six Tensor Roles

All **interactive chrome** (primary buttons, `Export 2D/3D`, `2D/3D` toggle, `Watch Live` play/scrubber/active step numbers, tabs, focus rings, and top-bar **Gallery** pill) uses **one single accent (`--ui-primary`)** — Forest Moss in light mode and Warm Cream in dark mode:

| Token | Light Mode | Dark Mode | Usage |
| --- | --- | --- | --- |
| `--ui-primary` | `#2d4a1d` | `#d8dab9` | Primary buttons, active switches, active step badges, play CTA |
| `--ui-primary-hover` | `#3a5c26` | `#e7e9cc` | Hover state for primary controls |
| `--ui-primary-soft` | `#e4e8d4` | `rgba(186, 201, 140, 0.12)` | Selected step rows, active pills, subtle focus rings |
| `--ui-primary-ink` | `#233b16` | `#cdd8a7` | Eyebrows, active tab text, step counters, monospace highlights |
| `--ui-on-primary` | `#f5f3e2` | `#141b10` | Foreground ink on `--ui-primary` |

Semantic color roles stay strictly reserved for **neural tensor roles & status badges** (1:1 with `ATLAS_COLORS` in `atlas/core.ts`):

| Role | CSS Variable | Base Hex | Deep / Bevel | Light Tint | Dark Tint | Semantic Usage |
| --- | --- | --- | --- | --- | --- | --- |
| **Weights (learned)** | `--tensor-weight` | `#3d6338` | `#264222` | `#e4ede1` | `rgba(61, 99, 56, 0.22)` | Projections, linear layers, LLM badges |
| **Activations** | `--tensor-act` | `#3b8c7a` | `#1f5e50` | `#e0f0ec` | `rgba(59, 140, 122, 0.2)` | Per-token states, `SafeTensors Verified` pills |
| **Norm / Softmax** | `--tensor-agg` | `#cf973c` | `#8f6118` | `#f6edd9` | `rgba(207, 151, 60, 0.2)` | RMSNorm, Softmax, MoE gates, `Partial Shards` notices |
| **Vision input** | `--tensor-vision` | `#5c6a8e` | `#3b4766` | `#e5e9f2` | `rgba(92, 106, 142, 0.24)` | Patch embeddings, ViT blocks, Pure Vision chips |
| **Projector** | `--tensor-adapter` | `#b36b58` | `#804435` | `#f4e6e2` | `rgba(179, 107, 88, 0.22)` | Cross-modal connectors, spatial mergers, VLM chips |
| **Tokens / IO** | `--tensor-io` | `#939686` | `#636658` | `#f0efe7` | `rgba(147, 150, 134, 0.16)` | Token streams, neutral drafting chrome, config badges |

---

## 3. Surfaces, Drafting Grids & Deep Field Chamber

| Token | Light Mode (`STUDIO_BG`) | Dark Mode (Olive Dusk) | Usage |
| --- | --- | --- | --- |
| `--bg-app` | `#f3f1e2` | `#10140f` | Primary page canvas (dot-matrix drafting background) |
| `--bg-surface` | `#fbfaf0` | `#151b13` | Specimen cards, inspector panels, hardware frames |
| `--bg-surface-subtle` | `#e9e6d3` | `#222a1f` | Recessed tab bars, secondary surfaces, code backgrounds |
| `--bg-chamber` | `#131c0e` | `#0c100b` | Full-bleed shadowed moss chamber |
| `--border-subtle` | `rgba(27, 36, 21, 0.1)` | `rgba(241, 239, 220, 0.08)` | 1px structural hairline rules |
| `--border-strong` | `rgba(27, 36, 21, 0.2)` | `rgba(241, 239, 220, 0.16)` | Inputs, outer viewport frames, tactile buttons |

---

## 4. Rounded-Box Geometry & Elevation

| Token | Value | Use |
| --- | --- | --- |
| `--radius-xs` | `6px` | Micro badges, `kbd`, mono chips |
| `--radius-sm` | `10px` | Buttons, inputs, menu rows |
| `--radius-md` | `14px` | Modals, nested blocks, specimen chips |
| `--radius-lg` | `20px` | Feature panels, story cards, Theme Guide tiles |
| `--radius-xl` | `28px` | Showcase viewport frames, Theme callout container |
| `--radius-pill` | `9999px` | Segmented switchers, status pills, progress rails |

---

## 5. Typography & Motion

- **Display (`--font-display`):** `Bricolage Grotesque`, weight `400–600`, tight `-0.025em` to `-0.03em` tracking.
- **Body (`--font-sans`):** `IBM Plex Sans`, `14px–16px`, `line-height: 1.5–1.6`, constrained to `< 72ch`.
- **Mono (`--font-mono`):** `IBM Plex Mono`, reserved for tensor shapes (`[1, 16, 5, 128]`), repo IDs, and CSS tokens with `font-variant-numeric: tabular-nums`.
- **Motion:** Standard curve `--ease-snap: cubic-bezier(0.22, 1, 0.36, 1)`. No continuous pulse or scroll-linked parallax clutter.

---

## 6. Interactive Reference

Open **`?view=theme`** inside Skemora to inspect every swatch live in both light and dark modes (wired directly to `ATLAS_COLORS`), copy CSS variables in one click, and verify UI primitives.

---

## Top Bar, Theme Switch & Shared Type (`frontend/src/styles/shell.css`)

- `shell.css` loads last and holds the top bar layout, the light/dark switch and the gallery type sizes.
- The switch is a `role="switch"` button named "Dark mode". Its look follows `data-theme` on the page, so it is correct before React starts. `switchTheme()` in `theme.ts` fades the whole page where the browser supports view transitions, and changes at once under reduced motion.
- Anything drawn outside CSS (WebGL, canvas) must listen for the `themechange` event and repaint.
- Use Inter for words and IBM Plex Mono only for code, model IDs and tensor values. Avoid text under 12.5px on the homepage and gallery. Set `tabular-nums` only where figures line up in columns: across prose it widens hyphens.
