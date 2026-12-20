# Skemora Design System ("Tensor Specimen")

One universal visual guideline governing the storytelling landing page, dedicated **Theme Guide** (`?view=theme`), 2D SVG diagrams, inspector chrome, modals, and live forward-pass walkthrough.

Every color token is anchored directly to the six rounded-box tensor roles rendered in the WebGL2 3D Tensor Atlas ([atlas/core.ts](../frontend/src/visualization/diagram/atlas/core.ts)) and implemented once inside [theme.css](../frontend/src/styles/theme.css).

---

## 1. Core Principles

- **Match the 3D Tensor World:** Use crisp flat rounded rectangles (`10px`–`28px`), 1px structural hairline borders, solid bottom bevel lips (`--shadow-block`), and subtle dot-grid drafting backgrounds rather than generic SaaS shadows or glowing card grids.
- **Zero Gradients in SVGs & 2D Diagrams:** All icons, logos, and 2D diagram fills stay flat solid matte colors.
- **Zero Unicode Emojis in Source:** Use crisp monoline SVG icons from `frontend/src/shared/ui/Icons.tsx` (enforced by `scripts/check_repo_hygiene.py`).
- **Offline-Safe Typography:** Display and UI sans use system geometric stacks paired with tabular monospace for tensor shapes—zero external CDN font requests.
- **Reduced Motion First:** Scroll parallax and tensor settle transitions collapse instantly under `prefers-reduced-motion: reduce`.

---

## 2. Primary UI Accent & Six Tensor Roles

All **interactive chrome** (primary buttons, `Export 2D/3D`, `2D/3D` toggle, `Watch Live` play/scrubber/active step numbers, tabs, focus rings, and top-bar **Gallery** pill) uses **one single accent — 3D-Atlas Cobalt (`--ui-primary`)**, matched directly to the 3D WebGL2 weight volumes (`#527bee` in `atlas/core.ts`):

| Token | Light Mode | Dark Mode | Contrast (`--ui-on-primary` / Surface) | Usage |
| --- | --- | --- | --- | --- |
| `--ui-primary` | `#355cd4` | `#3f68e5` | `5.78:1` (`#fff`) / `4.82:1` (`#fff`) | Primary buttons, active switches, active step badges, play CTA |
| `--ui-primary-hover` | `#294bb8` | `#527bee` | — | Hover state for primary cobalt controls |
| `--ui-primary-soft` | `#e6edff` | `#16244b` | — | Selected step rows, active pills, subtle focus tints |
| `--ui-primary-ink` | `#2240a3` | `#a8beff` | `8.0+:1` / `10.5+:1` | Eyebrows, active tab text, step counters, monospace highlights |

Semantic color roles stay strictly reserved for **neural tensor roles & status badges**:

| Role | CSS Variable | Base Hex | Deep / Bevel | Light Tint | Dark Tint | Semantic Usage |
| --- | --- | --- | --- | --- | --- | --- |
| **Weights (learned)** | `--tensor-weight` | `#527bee` | `#2646a4` | `#e3e8ff` | `#162247` | Projections, linear layers, LLM badges |
| **Activations** | `--tensor-act` | `#23bf98` | `#067660` | `#e2fbef` | `#0d2f29` | Per-token states, `SafeTensors Verified` pills |
| **Norm / Softmax** | `--tensor-agg` | `#ffb447` | `#bf6a13` | `#fff3da` | `#33240e` | RMSNorm, Softmax, MoE gates, `Partial Shards` notices |
| **Vision input** | `--tensor-vision` | `#9d78df` | `#7a55c2` | `#f1eaff` | `#241a3d` | Patch embeddings, ViT blocks, Pure Vision chips |
| **Projector** | `--tensor-adapter` | `#e36ea3` | `#c24a84` | `#ffe6f2` | `#381728` | Cross-modal connectors, spatial mergers, VLM chips |
| **Tokens / IO** | `--tensor-io` | `#a3b0c2` | `#748297` | `#eef2f7` | `#1b2638` | Token streams, neutral drafting chrome, config badges |

---

## 3. Surfaces, Drafting Grids & Deep Atlas Chamber

| Token | Light Mode (`STUDIO_BG`) | Dark Mode (Blueprint Night) | Usage |
| --- | --- | --- | --- |
| `--bg-app` | `#f5f7fb` | `#0b1120` | Primary page canvas (dot-matrix drafting background) |
| `--bg-surface` | `#ffffff` | `#10192b` | Specimen cards, inspector panels, hardware frames |
| `--bg-surface-subtle` | `#eaf0f8` | `#19263f` | Recessed tab bars, secondary surfaces, code backgrounds |
| `--bg-chamber` | `#0d1526` | `#060b16` | Full-bleed dark storytelling chamber & closing skyline |
| `--border-subtle` | `#dce4f0` | `#24344d` | 1px structural hairline rules |
| `--border-strong` | `#b6c4d8` | `#465c7d` | Inputs, outer viewport frames, tactile buttons |

---

## 4. Rounded-Box Geometry & Elevation

| Token | Value | Use |
| --- | --- | --- |
| `--radius-xs` | `6px` | Micro badges, `kbd`, mono chips |
| `--radius-sm` | `10px` | Buttons, inputs, menu rows |
| `--radius-md` | `14px` | Modals, nested blocks, specimen chips |
| `--radius-lg` | `20px` | Feature panels, story cards, Theme Guide tiles |
| `--radius-xl` | `28px` | Hero studio bezel frame, Theme callout container |
| `--radius-pill` | `9999px` | Segmented switchers, status pills, progress rails |

Use `--shadow-block` (`0 3px 0 <border>, 0 10px 24px -14px rgba(...)`) to evoke the chamfered solid lip of the 3D rounded tensor blocks.

---

## 5. Typography & Motion

- **Display (`--font-display`):** Bold `800`, tight `-0.035em` to `-0.04em` tracking, `line-height: 1.04–1.12`.
- **Body (`--font-sans`):** `14.5px–16px`, `line-height: 1.55–1.62`, constrained to `< 72ch`.
- **Mono (`--font-mono`):** Reserved for tensor shapes (`[1, 16, 5, 128]`), repo IDs, and CSS tokens with `font-variant-numeric: tabular-nums`.
- **Motion:** Standard curve `--ease-snap: cubic-bezier(0.22, 1, 0.36, 1)` (`150ms` micro, `280ms` state swap, `620ms` scroll reveal). Scroll parallax uses CSS custom properties updated via `requestAnimationFrame`.

---

## 6. Interactive Reference

Open **`?view=theme`** (linked quietly in the homepage footer) inside Skemora to inspect every swatch live in both light and dark modes, copy CSS variables in one click, test UI primitives, and replay tensor-block motion.
