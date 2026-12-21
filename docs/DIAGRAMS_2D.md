# 2D Semantic Diagrams (`solvers/`, `engine/semantic/` & `engine/render/`)

This document explains how **Skemora** constructs and renders interactive, flat, non-gradient 2D SVG architecture diagrams from `ModelEvidence` / `ArchSpec`.

---

## 1. Module Responsibilities

| File / Directory | Role | Key Exports |
| --- | --- | --- |
| `frontend/src/modular/solvers/` | **5 reusable 2D macro Layout Solvers** (`spineSolver`, `cycleSolver`, `dualColumnSolver`, `multiBranchSolver`, `hourglassSolver`) + shared `geometry.ts` port/rail engine | Solver registry & layout dispatch |
| `frontend/src/engine/semantic/types.ts` | Defines `SemanticNodeKind`, `DetailPreset` (`1\|2\|3`), `DiagramStage`, `SemanticNode`, `LayoutedNode`, `MagnifiedInset`, `DiagramLayout` | Shared semantic contracts |
| `frontend/src/engine/semantic/tree.ts` | Builds hierarchical semantic node tree (delegating migrated mechanisms to vertical `BlockPlugin`s under `modular/blocks/`) | `buildSemanticTree` |
| `frontend/src/engine/semantic/layout.ts` | Thin dispatch facade delegating Standard/MLA/Parallel/Post/Sandwich LLM, Pure Vision, Concat VLM, Cross-Attn VLM, Composable Domains, Focus Mode, and stacked `MagnifiedInset` panels to `modular/solvers/` | `computeDiagramLayout` |
| `frontend/src/engine/domains/composableRenderer.ts` | Renders all `268` composable domain subfamilies in the unified Raschka 2D grammar (`520/480px` single and `410px` dual boxes, `boxH = 94`, curly-brace repeat blocks, residual rails, side conditioning pills, branching columns, and `620px` magnified insets) | `buildComposableSemanticTree`, `computeComposableDiagramLayout` |
| `frontend/src/engine/semantic/render.ts` | Emits flat non-gradient `<svg>` with curly braces, `wrapLinesToWidth` typography, sibling-avoiding inset corridor routing (`corridorY`), semantic pill styling, orthogonal wires + halo wire labels, and MoE inset | `renderSemanticDiagram` |
| `frontend/src/engine/render/svg.ts` | Low-level SVG vector builder (`rect`, `text`, `richText`, `arrow`, `leader`, `plusNode`, `otimesNode`, `curlyBrace`, `fmtParams`, keyframe `skemora-in`) | `SVG` class & primitives |
| `frontend/src/engine/render/tokens.ts` | Model-family color accents (`accentFor`), cohesive non-yellow pill tint helper (`pillTint`), theme-aware SVG CSS (`stylesheet` using CSS variables + `light-dark(...)` with light fallbacks), scope IDs (`skemora-*`) | Theme tokens & CSS |

---

## 2. Progressive Disclosure & Layout Modes

### Detail Presets (`1 · Overview`, `2 · Modules`, `3 · Deep`)
- **Preset 1 (`Overview`):** Collapsed macro blocks (`Attention`, `Feed forward` / `MoE` / `Projector`). Sparse MoE LLMs display `drawMoeInset` beside the spine with numbered expert badges (`1 .. N`), converging combine node, shared expert callout, and `Active / Total` summary. Flagship side branches (e.g., `MTP Lookahead Head`, `N-Gram Memory Table`) mount cleanly off the backbone.
- **Preset 2 (`Modules`):** Expands module blocks into right-hand `MagnifiedInset` panels (`Q/K/V/O Projections`, `RoPE` / `QK-Norm`, `SwiGLU` / `2-Layer MLP`, `Projector`, `Vision Attention` / `Vision FFN`), plus stage-filtered expansion in VLMs (`activeStage`).
- **Preset 3 (`Deep`):** Adds atomic math steps inside insets (`Scaled Dot-Product`, `Causal/Sliding/Bidirectional/Prefix Mask + Softmax`, `Value Aggregation`, `SiLU/GELU`, `Elementwise Product`, `MLA` 11-node graph).
- **Focus Mode (`focusedNodeId`):** Isolates any expandable module centered with breadcrumb return bar and synced layer dropdowns.

On Qwen 4 Text 1, token IDs address the n-gram table, feeding gated injection alongside the incoming residual stream; the first skip connection starts after injection.

On Qwen 4 and 3.5, a linear layer expands into fused QKV, causal convolution, a recurrent update, gated normalization, and output projection. The attention heatmap is omitted for recurrent layers and for Qwen 4 sparse selection (input-dependent).

The selected decoder layer controls the RoPE pill, rotary operation, and sliding-window callout. Compare layers 2 and 3 in SmolLM3 to see rotation disappear, or in OLMo 3 to see the switch to full causal attention. Model-wide static diagrams label mixed rotation schedules as `RoPE / NoPE`.

### Tower Geometries (`modular/solvers/`)
- **Single-Tower LLM (`spineSolver` / `cycleSolver`):** Centers spine at `cx = 470` (`blkW = 460`, `totalWidth = 1100` collapsed / `1600` magnified), placing `{ N ×` curly braces on the bottom-left of `repeatedBlockContainer`, `RoPE` pill left of `Attention` (when `positional === 'rope'`), and non-overlapping `heads` / `vocab` / `context` callouts.
- **Pure Vision (`spineSolver`):** Renders `Patchify -> [CLS] / Registers -> Pos Embed -> Bidirectional Vision Block -> Vision Post-Norm -> Classifier/MAP Head`.
- **Concat VLM (`dualColumnSolver`, `!isCrossAttn`):** Upper LLM decoder (`llmCx = 520`) -> `Multimodal Token Fusion` (`mm_fusion`, `450px` wide) -> forked lower branches (`visCx = 255` Vision + Projector on left, `txtCx = 785` Text Embed + Tokens on right), magnified insets starting at `insetX = 1040`.
- **Cross-Attention VLM (`dualColumnSolver`, `isCrossAttn`, e.g. Mllama):** Offset Vision side tower (`visCx = 250`) wired via dashed horizontal `K_vis, V_vis (Cross-Attn Bus)` into upper LLM (`llmCx = 740`) and `insetX = 1060`.
- **Composable Multi-Column & U-Net (`multiBranchSolver` / `hourglassSolver`):** Handles DiT, U-Net skip pyramids, audio cascades, and all 18 domain families.

---

## 3. Visual Standards & Anti-Overlap Rules

1. **Flat Non-Gradient Palette & Theme Support (`tokens.ts`, `render.ts`, `style.css`):**
   - **Never** use `<linearGradient>`, `<radialGradient>`, gradients on 2D UI pills/step-card visuals, or bright yellow (`#fef9c3` / `#fffbeb` / `#eab308`) for activation or attention-core pills.
   - Derive light/dark text colors (`isDarkComposable`) directly from the resolved pill class (`attnbox`, `crossattnbox`, `visionbox`) so light emerald (`fusionbox`) or lavender (`projectorbox`) containers never receive white text.
   - Use `pillTint(accent, weight)` so `.pill-act` and `.pill-router` harmonize with each model's family accent, `.pill-attn-core` uses mineral sage-teal (`var(--tensor-act-tint)` / `var(--tensor-act-ink)`), `.pill-norm` uses `var(--bg-surface-subtle)`, and Linear/Projection pills use `var(--bg-surface)`. Keep `.tagdark` and `.tagaccent` dark enough for crisp `#ffffff` badge text.
2. **Spacious Base Boxes, Multi-Line Wrapping & Clearance:**
   - Composable single-column boxes use `520px` (repeat) / `480px` width (`410px` on dual columns, `boxH = 94px`, `rowGap = 104px`, `insetW = 620px`, `childH = 54px`), while repeated container headers stay inside the top-left quadrant (`< 0.44 * width`) above residual add nodes.
   - Long box titles wrap onto 2 lines via `wrapLinesToWidth` instead of shrinking below readable sizes, reserving right clearance for `+`, `−`, and `DETAIL` controls.
   - Re-fit viewport zoom (`fitKey` includes `preset`) when switching between Presets `1..3`.
3. **Unobstructed Internal Attention & SwiGLU Wiring:**
   - Keep `vLn` (`cx + 212`) straight vertically into `ctxLn` (`vTarget.cx + 212`), clearing `Scaled Dot-Product` and `Causal Mask + Softmax` by **>= 100 px**.
   - `drawDetailEdges` draws rounded orthogonal elbows and haloed edge labels (`Q`, `K`, `V`, `Attn Matrix`, `Normalized Q, K`).
4. **Non-Crossing Inset Corridor Routing (`render.ts`):**
   - Left-tower VLM insets (`inset.sourceX < 600`) and blocked dual-column siblings route orthogonal dashed leaders around neighboring boxes via `corridorY` / `laneX` rather than crossing diagonally.
5. **Interactive DOM & Test Contracts:**
   - Interactive nodes carry `data-node-id`, `data-expandable`, `data-expanded`, `role="button"`, `aria-pressed`.
   - Verified by `semantic.test.ts`, `modular/__tests__/layout-solvers.test.ts`, `modular/__tests__/fidelity-and-visuals.test.ts`, and `domainPipeline.test.ts`.
