# Skemora — Modular 3-Level Archetype & Component Architecture

This document records the modular architecture implemented on branch `feat/modular-archetype-engine` with zero visual, 3D animation, or live-explanation regression.

## 1. Directory Architecture (`frontend/src/modular/`)

```text
frontend/src/modular/
├── evidence/                  # Unified dual-source loader + BlockScheduleIR + Shape Algebra
│   ├── types.ts               # ModelEvidence, BlockScheduleIR, ShapeAlgebraMetrics, CompiledModelScene
│   ├── topology.ts            # Deterministic layer fingerprint clustering (uniform / staged_warmup / periodic_cycle / multi_component)
│   ├── loader.ts              # Parallel cached loader: config.json (+ subconfigs) + SafeTensors index / HTTP Range headers
│   ├── classifier.ts          # Cascading 3-level classifier & ArchetypeEngine selector
│   └── domainClassifier.ts    # 18-domain 268-subfamily classification engine & SubfamilyEngineIR builder
├── primitives/                # Layer 0: Reusable Foundation Component Micro-Engines (24 primitives + composable expander)
│   ├── types.ts, registry.ts
│   ├── attention.ts           # prim.attention (MHA/GQA/MQA/Sliding/QK-Norm/RoPE), prim.mla (Decoupled RoPE MLA)
│   ├── ssm.ts                 # prim.mamba, prim.gated_deltanet, prim.rwkv
│   ├── ffn.ts                 # prim.mlp (Dense/SwiGLU/GeGLU), prim.moe (Sparse / Shared+Routed)
│   ├── norms_io.ts            # prim.norm, prim.embed, prim.output_head
│   ├── multimodal.ts          # prim.vision_tower, prim.projector
│   ├── generative.ts          # prim.vae, prim.dit_block, prim.unet_stage, prim.conv_stage + generative blueprints
│   ├── audio.ts               # prim.audio_frontend, prim.audio_codec + audio/RVQ/vocoder blueprints
│   ├── specialized.ts         # prim.graph_mp, prim.spatial_3d, prim.bio_structure, prim.time_series, prim.tabular_tree, prim.world_dynamics
│   └── composableExpander.ts  # Modular replacement for monolithic engine/domains/componentLibrary.ts
├── archetypes/                # Layer 1: 10 Level-1 Archetype Engines preserving specialized 2D/3D renderers
│   ├── llm/                   # decoderLLM, hybridSSM, encoderOnly, encoderDecoder (+ shared pipeline helper)
│   ├── vlm/                   # vlmDualTower (recursively composes VisionTower + Projector + DecoderLLM over computeVlmLayout)
│   ├── vision/                # visionBackbone (computePureVisionLayout), diffusionDiT (flow_trajectory), diffusionUNet (hourglass_unet)
│   ├── audio/                 # audioCascade
│   └── composableDomain.ts    # Multi-column 18-domain composable engine
├── subfamilies/               # Layer 2: 268 lazy-loaded domain sub-families across 18 domains
│   ├── <domain>/subfamilies.ts
│   ├── registry.ts            # Lazy domain loader + runtime cache
│   └── index.generated.ts     # Compact O(1) matcher index (55.87 kB raw, 18 kB gz) + () => import() loaders
├── custom/                    # Layer 3: Sparse high-signal flagship showcases
│   ├── showcases/*.ts         # 9 flagship polish / bespoke modules (zero metadata-only stubs)
│   ├── featured.ts            # Lightweight landing-page quick-pick IDs
│   ├── registry.ts            # Lazy showcase cache + applyCustomShowcaseToSpec
│   └── index.generated.ts     # Compact O(1) showcase index (4.12 kB) + () => import() loaders
└── compiler.ts                # Single entrypoint compileModelScene(evidence) -> CompiledModelScene
```

## 2. Hard Invariants Enforced by CI

1. **Zero 2D Visual Regression**: Preserves high-craft native Raschka transformers, dual-tower VLMs (`computeVlmLayout`), ViTs (`computePureVisionLayout`), encoder-decoders (`computeEncoderDecoderLayout`), multi-column (`left/center/right`) Diffusion DiT/UNet, `innerBlocks`, residual rails, and magnified insets.
2. **100% Live 3D Atlas Flow Binding**: Every `FlowStage.id` generated for Live Explanation exists in `atlas.flows` (`atlas.flows.has(stage.id) === true`).
3. **100% Live 2D Step Card Visuals**: Preserves all 13 specialized `ComponentStepVisuals` `visualKind`s plus `attentionMatrix`, `moeRouting`, and `topPredictions`.
4. **Dual-Source Ground Truth Fused Once**: Parallel `loadModelEvidence()` fetches `config.json` (owning `num_attention_heads`, `num_key_value_heads`, `head_dim`, `experts_per_tok`, `rope_theta`, `context_length`, `sliding_window`, `vision_config`, `patch_size`) and SafeTensors headers (owning physical layers, shapes, heterogeneous cycles, QK-Norm, tied embeddings, routed/shared expert counts, FP8 `weight_scale_inv`) without duplicate HF shard fetches.
5. **Single `CompiledModelScene` Everywhere**: `DiagramView` (Layer `0` & `selectedLayer > 0`), Focus Mode, Weight Inspector, 4-Mode SVG/PNG Export, Step Cards, and 3D `Scene3DCanvas` all read the same compiled scene.
6. **Lean Initial Bundle**:
   - Eliminated eager `694 kB` subfamily JSON chunks (`engine/domains/subfamilies/*.json`) from initial HTML preload (`dist/index.html`: `1.10 kB`, down from `1.21 kB`).
   - Eliminated eager `172 kB` legacy family manifests (`engine/models/families/*.json`) and `engine/models/customizers/`.
   - Retired dead ELK graph layout (`graph/{topology,layout,export}.ts`, `layout.test.ts`, and `elkjs` dependency).

## 3. Automated Generators & CI Gates

- `scripts/build_subfamily_index.ts` (run automatically via `predev` / `prebuild`): Generates `frontend/src/modular/subfamilies/index.generated.ts` and syncs `backend/app/engine/subfamilies.generated.json`.
- `scripts/build_catalog_index.ts` (run automatically via `predev` / `prebuild`): Generates `frontend/src/modular/custom/index.generated.ts`.
- `frontend/src/modular/__tests__/`:
  - `evidence-and-scene.test.ts` (dual-source fusion, HTTP Range safety, zero duplicate fetches)
  - `milestone2-llm-archetypes.test.ts` (Dense, MoE, MLA, Encoder-Decoder, Encoder-Only, Hybrid SSM)
  - `milestone3-vlm-vision.test.ts` (Qwen2.5-VL, Gemma-3 VLM, SigLIP)
  - `all-268-subfamilies.test.ts` (all 268 sub-families end-to-end across 2D, 3D Atlas, Walkthrough & Narration)
  - `fidelity-and-visuals.test.ts` (multi-column DiT/UNet, Layer 0 vs MoE layer switches, 4-mode export, all 13 `visualKind`s)
  - `custom-showcases.test.ts` (No-Empty-Stubs gate, FLUX.1-dev `innerBlocks`, ChatTTS audio routing)
