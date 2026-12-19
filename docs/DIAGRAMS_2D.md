# 2D Semantic Diagrams (`engine/semantic/` & `engine/render/`)

This document explains how **Skemora** constructs and renders interactive publication-grade 2D SVG architecture diagrams from `ArchSpec`.

---

## 1. Module Responsibilities

| File | Role | Key Exports |
| --- | --- | --- |
| `frontend/src/engine/semantic/types.ts` | Defines `SemanticNodeKind`, `DetailPreset` (`1\|2\|3`), `DiagramStage`, `SemanticNode`, `LayoutedNode`, `MagnifiedInset`, `DiagramLayout` | Shared semantic contracts |
| `frontend/src/engine/semantic/tree.ts` | Builds hierarchical semantic node tree (preferring `subfamilyGraph` composable topologies before raw structural folders, respecting layer indices, MoE dense-prefix rules, hybrid attention mode, and VLM fusion type) | `buildSemanticTree` |
| `frontend/src/engine/semantic/layout.ts` | Computes coordinates for Standard/MLA/Parallel/Post/Sandwich LLM, Pure Vision, Concat VLM, Cross-Attn VLM, Composable Domains, Focus Mode, and stacked right-hand `MagnifiedInset` panels | `computeDiagramLayout` |
| `frontend/src/engine/domains/composableRenderer.ts` | Renders all `268` composable domain subfamilies in the unified Raschka 2D grammar (large `520/480px` single and `410px` dual boxes, `boxH = 94`, curly-brace repeat blocks, residual rails, side conditioning pills, branching columns, and `620px` magnified insets) | `buildComposableSemanticTree`, `computeComposableDiagramLayout` |
| `frontend/src/engine/semantic/render.ts` | Emits flat non-gradient `<svg>` with curly braces, `wrapLinesToWidth` multi-line typography, sibling-avoiding inset corridor routing (`corridorY`), semantic pill styling, orthogonal wires + halo wire labels, and MoE inset | `renderSemanticDiagram` |
| `frontend/src/engine/render/svg.ts` | Low-level SVG vector builder (`rect`, `text`, `richText`, `arrow`, `leader`, `plusNode`, `otimesNode`, `curlyBrace`, `fmtParams`) | `SVG` class & primitives |
| `frontend/src/engine/render/tokens.ts` | Model-family color accents (`accentFor`), cohesive non-yellow pill tint helper (`pillTint`), theme-aware SVG CSS (`stylesheet` using CSS variables + `light-dark(...)` with light fallbacks) | Theme tokens & CSS |

---

## 2. Progressive Disclosure & Layout Modes

### Detail Presets (`1 · Overview`, `2 · Modules`, `3 · Deep`)
- **Preset 1 (`Overview`):** Collapsed macro blocks (`Attention`, `Feed forward` / `MoE` / `Projector`). If LLM is sparse MoE, displays `drawMoeInset` directly beside the spine with numbered expert index badges (`1 .. N`), converging combine `⊕`, shared expert callout, and `Active / Total` parameter summary.
- **Preset 2 (`Modules`):** Expands module blocks into right-hand `MagnifiedInset` boxes (`Q/K/V/O Projections`, `RoPE` / `QK-Norm`, `SwiGLU` / `2-Layer MLP`, `Projector`, `Vision Attention` / `Vision FFN`), plus stage-filtered expansion in VLMs (`activeStage`).
- **Preset 3 (`Deep`):** Adds atomic math steps inside insets (`Scaled Dot-Product`, `Causal/Sliding/Bidirectional/Prefix Mask + Softmax`, `Value Aggregation`, `SiLU/GELU`, `Elementwise Product`, `MLA` 11-node graph).
- **Focus Mode (`focusedNodeId`):** Isolates any expandable module cleanly centered with breadcrumb return bar and synced layer dropdowns.

On Qwen 4 Text 1, token IDs address the n-gram table. The table feeds gated injection alongside the incoming residual stream. The first skip connection starts after injection.

On Qwen 4 and 3.5, a linear layer expands into fused QKV, causal convolution, a recurrent update, gated normalization and output projection. The attention heatmap is omitted for recurrent layers and for Qwen 4 sparse selection, which depends on the input.

The selected decoder layer controls the RoPE pill, rotary operation and sliding-window callout. Compare layers 2 and 3 in SmolLM3 to see the rotation disappear, or in OLMo 3 to see the switch to full causal attention. Model-wide static diagrams label mixed rotation schedules as RoPE / NoPE.

### Tower Geometries (`layout.ts`)
- **Single-Tower LLM (`computeDiagramLayout`):** Centers spine at `cx = 470` (`blkW = 460`, `totalWidth = 1100` collapsed / `1600` magnified), placing `{ N ×` curly braces on the bottom-left of `repeatedBlockContainer`, `RoPE` pill left of `Attention` (when `positional === 'rope'`), and non-overlapping `heads` / `vocab` / `context` callouts. Note: when `hasMagnified = true`, left-side `heads` callout is positioned above `attnLayouted.y - headLines.length * 20 - 16` to clear the `RoPE` pill.
- **Pure Vision (`computePureVisionLayout`):** Renders `Patchify -> [CLS] / Registers -> Pos Embed -> Bidirectional Vision Block -> Vision Post-Norm -> Classifier/MAP Head` (`visionblockc` indigo-tinted container).
- **Concat VLM (`computeVlmLayout`, `!isCrossAttn`):** Upper LLM decoder (`llmCx = 520`) -> `Multimodal Token Fusion` (`mm_fusion`, `450px` wide) -> forked lower branches (`visCx = 255` Vision + Projector on left, `txtCx = 785` Text Embed + Tokens on right), magnified insets starting at `insetX = 1040`.
- **Cross-Attention VLM (`computeVlmLayout`, `isCrossAttn`, e.g. Mllama):** Offset Vision side tower (`visCx = 250`, leaving clean left margin for `{ N ×` braces) wired via dashed horizontal `K_vis, V_vis (Cross-Attn Bus)` into upper LLM (`llmCx = 740`) and `insetX = 1060`.

---

## 3. Visual Standards & Anti-Overlap Rules

1. **Flat Non-Gradient Palette & Theme Support (`tokens.ts`, `render.ts`, `style.css`):**
   - **Never** use `<linearGradient>`, `<radialGradient>`, gradients on 2D UI pills/step-card visuals, or bright yellow (`#fef9c3` / `#fffbeb` / `#eab308`) for activation or attention-core pills.
   - Derive light/dark text colors (`isDarkComposable`) directly from the resolved pill class (`attnbox`, `crossattnbox`, `visionbox`) so light emerald (`fusionbox`) or lavender (`projectorbox`) containers never receive white text.
   - Use `pillTint(accent, weight)` so `.pill-act` and `.pill-router` harmonize subtly with each model's own family accent, `.pill-attn-core` uses cool ice-cyan (`light-dark(#f0f9ff, #153347)`), `.pill-norm` uses `var(--bg-surface-subtle, #f1f5f9)`, and Linear/Projection pills use `var(--bg-surface, #ffffff)` so both light and dark modes stay crisp while preserving `#ffffff` fallbacks for standalone vector exports. Keep `.tagdark` (`#000000`) and `.tagaccent` (`${accent}`) dark enough for `.white` (`#ffffff`) badge text even on `#000000`-accent MoE models.
2. **Spacious Base Boxes, Multi-Line Wrapping & Clearance (`composableRenderer.ts`, `render.ts`):**
   - Composable single-column boxes use `520px` (repeat) / `480px` width (`410px` on dual columns, `boxH = 94px`, `rowGap = 104px`, `insetW = 620px`, `childH = 54px`), while repeated container headers (`compactContainerTitle`) stay inside the top-left quadrant (`< 0.44 * width`) cleanly above `⊕` residual nodes.
   - Long box titles wrap onto 2 lines via `wrapLinesToWidth` instead of shrinking below readable sizes, reserving explicit right clearance for `+`, `−`, and `DETAIL ▶` controls and using compact `SHORT_OP_BADGE` tags inside insets.
   - Re-fit viewport zoom (`fitKey` includes `preset`) whenever switching between Presets `1..3` so revealed right-hand magnified insets frame cleanly without clipping.
3. **Unobstructed Internal Attention & SwiGLU Wiring (`layoutAttentionInternals`, `drawDetailEdges`):**
   - Align `scoresLn` and `softmaxLn` (`cx - 105`, `w = 420`) with `ropeLn`/`qkNormLn` (`cx - 105`), and wire `vLn` (`cx + 212`) straight vertically into `ctxLn` (`vTarget.cx + 212`), keeping **>= 100 px clear** of `Scaled Dot-Product` and `Causal Mask + Softmax`.
   - `drawDetailEdges` draws rounded orthogonal elbows and renders edge labels (`Q`, `K`, `V`, `Attn Matrix`, `Normalized Q, K`) with a surface halo (`stroke="var(--bg-surface, #ffffff)"`, `paint-order="stroke"`).
4. **Non-Crossing Inset Corridor Routing (`render.ts`):**
   - For unobstructed right-column insets, draw subtle `0.022` fill trapezoid wedges + straight corner leaders.
   - For left-tower VLM insets (`spec.modality === 'vlm' && inset.sourceX < 600`) and any dual-column sibling blocked horizontally by another node (`srcNode && blocker`), **do not** draw diagonal trapezoids across neighboring boxes. Route orthogonal dashed leaders (`corridorY` below `rightTowerClearY` or above the blocking sibling row -> `laneX`) cleanly around adjacent boxes.
5. **Interactive DOM & Test Contracts:**
   - Interactive nodes carry `data-node-id`, `data-expandable`, `data-expanded`, `role="button"`, `aria-pressed`.
   - Preserve layout invariants checked by `semantic.test.ts`, `layout.test.ts`, and `domainPipeline.test.ts` (`assertNoInsetOverlap`, non-overlapping callouts & `⊕` nodes, zero gradients, `<circle` sibling corridor routing, non-null finite node coords).
