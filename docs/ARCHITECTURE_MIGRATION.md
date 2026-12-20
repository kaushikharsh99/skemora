# Modular Architecture & Layer Map (`frontend/src/modular/`)

This document records the modular architecture running on `main`, unifying dual-source evidence, vertical `BlockPlugin`s, `BlockGraphIR`, 5 reusable 2D Layout Solvers, declarative `defineArchitecture()` composition, and lazy-loaded subfamilies and showcases with zero visual or WebGL2 regression.

---

## 1. Directory Architecture

```text
frontend/src/modular/
├── evidence/                  # Unified dual-source loader + BlockScheduleIR + Shape Algebra
│   ├── types.ts               # ModelEvidence, BlockScheduleIR, ShapeAlgebraMetrics, CompiledModelScene
│   ├── topology.ts            # Deterministic layer fingerprint clustering & name-agnostic Shape Algebra
│   ├── loader.ts              # Cached parallel loader: config.json (+ subconfigs) + SafeTensors Range headers
│   ├── classifier.ts          # Cascading classifier & ArchetypeEngine selector
│   └── domainClassifier.ts    # 18-domain 268-subfamily classifier & SubfamilyEngineIR builder
├── primitives/                # Layer 0: 24 reusable foundation component micro-engines
│   ├── attention.ts           # prim.attention, prim.mla
│   ├── ssm.ts                 # prim.mamba, prim.gated_deltanet, prim.rwkv
│   ├── ffn.ts                 # prim.mlp, prim.moe
│   ├── norms_io.ts            # prim.norm, prim.embed, prim.output_head
│   ├── multimodal.ts          # prim.vision_tower, prim.projector
│   ├── generative.ts          # prim.vae, prim.dit_block, prim.unet_stage, prim.conv_stage
│   ├── audio.ts               # prim.audio_frontend, prim.audio_codec
│   ├── specialized.ts         # prim.graph_mp, prim.spatial_3d, prim.bio_structure, prim.time_series,
│   │                          # prim.tabular_tree, prim.world_dynamics
│   └── composableExpander.ts  # Modular expander replacing legacy componentLibrary.ts
├── blocks/                    # 14 self-contained vertical BlockPlugin folders (+ lazy atlas3d.ts)
│   ├── attention/, audio/, dit/, io/, mla/, mlp/, moe/, norm/,
│   │   projector/, specialized/, ssm/, unet/, vae/, vision-tower/
│   ├── registry.ts, runner.ts, types.ts
│   └── atlas3dRegistry.ts, atlas3dTypes.ts
├── graph/                     # Canonical BlockGraphIR shared by 2D solvers, 3D Atlas & walkthrough
│   ├── types.ts, compiler.ts, index.ts
├── solvers/                   # 5 reusable 2D macro Layout Solvers + shared geometry/port routing
│   ├── spineSolver.ts, cycleSolver.ts, dualColumnSolver.ts,
│   │   multiBranchSolver.ts, hourglassSolver.ts
│   └── geometry.ts, registry.ts, types.ts, index.ts
├── choreography/              # Typed motion primitives & DataProbe Editorial Director
│   └── (stage transitions, noveltyScore / isSignatureInnovation, tensor-shape pills)
├── grammar/                   # Declarative defineArchitecture() + side-branch mounting (MTP, N-gram)
│   └── define.ts, builtins.ts, types.ts, index.ts
├── archetypes/                # 10 Level-1 Archetype Engines preserving specialized 2D/3D renderers
│   ├── llm/                   # decoderLLM, hybridSSM, encoderOnly, encoderDecoder
│   ├── vlm/                   # vlmDualTower (VisionTower + Projector + DecoderLLM over computeVlmLayout)
│   ├── vision/                # visionBackbone, diffusionDiT, diffusionUNet
│   ├── audio/                 # audioCascade
│   └── composableDomain.ts    # Multi-column 18-domain composable engine
├── subfamilies/               # 268 lazy-loaded domain subfamilies across 18 domains
│   ├── <domain>/subfamilies.ts
│   ├── registry.ts            # Lazy domain loader + runtime cache
│   └── index.generated.ts     # Compact O(1) matcher index + dynamic () => import() loaders
├── custom/                    # 9 sparse flagship polish/bespoke showcases (no metadata-only stubs)
│   ├── showcases/*.ts         # deepseek-v3, qwen2-5-1-5b, qwen2-5-vl-7b, qwen3-30b-a3b,
│   │                          # gemma-3-4b-it, smollm2-1-7b, flux-1-dev, sdxl-base-1-0, chattts
│   ├── featured.ts            # Landing-page quick-pick IDs
│   ├── registry.ts
│   └── index.generated.ts
└── compiler.ts                # Single entrypoint: compileModelScene(evidence) -> CompiledModelScene
```

---

## 2. Hard Invariants Enforced by CI

1. **Zero 2D Visual Regression:** Preserves native Raschka transformers, dual-tower VLMs (`computeVlmLayout`), ViTs (`computePureVisionLayout`), encoder-decoders, multi-column Diffusion DiT/UNet layouts, `innerBlocks`, residual rails, and magnified insets.
2. **100% Live 3D Atlas Flow Binding:** Every `FlowStage.id` emitted for Live Explanation exists in `atlas.flows` (`atlas.flows.has(stage.id) === true`).
3. **100% Live 2D Step Card Visuals:** Preserves all 13 `ComponentStepVisuals` `visualKind`s plus `attentionMatrix`, `moeRouting`, and `topPredictions`.
4. **Dual-Source Ground Truth Fused Once:** Parallel `loadModelEvidence()` fetches `config.json` (attention head counts, `experts_per_tok`, `rope_theta`, `context_length`, `sliding_window`, `vision_config`, `patch_size`) and SafeTensors headers (physical layers, shapes, heterogeneous cycles, QK-Norm, tied embeddings, expert counts, FP8 `weight_scale_inv`) without duplicate HF shard fetches.
5. **Single `CompiledModelScene` Everywhere:** `DiagramView`, Focus Mode, Weight Inspector, 4-mode SVG/PNG export, Step Cards, and 3D `Scene3DCanvas` all read the same compiled scene.
6. **Lean Lazy Bundle (`<= 750 kB` per chunk):**
   - `vendor-three` (`~572 kB`) is strictly lazy-loaded (never preloaded in `dist/index.html`).
   - Non-`atlas3d.ts` files inside `frontend/src/modular/` never import `three` or `visualization/`.
   - Subfamily chunks and flagship showcases load dynamically via `import()`.

---

## 3. Automated Generators & CI Test Gates

- `scripts/build_subfamily_index.ts` (via `predev` / `prebuild`): generates `frontend/src/modular/subfamilies/index.generated.ts` and syncs `backend/app/engine/subfamilies.generated.json`.
- `scripts/build_catalog_index.ts` (via `predev` / `prebuild`): generates `frontend/src/modular/custom/index.generated.ts`.
- `frontend/src/modular/__tests__/` (11 dedicated Vitest suites):
  - `evidence-and-scene.test.ts` — dual-source fusion, HTTP Range safety, zero duplicate fetches
  - `layout-solvers.test.ts` — 5 layout solvers & port routing contracts
  - `blockgraph-and-atlas.test.ts` — unified `BlockGraphIR` & 100% `atlas.flows` binding
  - `vertical-blocks-poc.test.ts` & `all-vertical-blocks.test.ts` — 14 vertical `BlockPlugin`s
  - `declarative-grammar-and-day0.test.ts` — `defineArchitecture()`, side branches, Day-0 unseen models
  - `milestone2-llm-archetypes.test.ts` & `milestone3-vlm-vision.test.ts` — native archetypes
  - `all-268-subfamilies.test.ts` — all 268 subfamilies end-to-end
  - `fidelity-and-visuals.test.ts` — multi-column DiT/UNet, layer switches, 4-mode export, all 13 `visualKind`s
  - `custom-showcases.test.ts` — No-Empty-Stubs gate for the 9 sparse showcases
