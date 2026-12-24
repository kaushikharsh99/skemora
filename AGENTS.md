# Agent & Developer Quick Map (`AGENTS.md`)

Welcome to **Skemora** — an interactive architecture explorer that turns Hugging Face model configurations and bounded SafeTensors header metadata into flat 2D vector diagrams, a WebGL2 3D tensor atlas, and synchronized step-by-step forward-pass walkthroughs.

The production web app runs **100% client-side in the browser** (`frontend/`) using bounded HTTP `Range` requests against Hugging Face (no weight downloads, GPUs, or API keys required). An optional FastAPI backend (`backend/`) provides API, topology, and SVG/PNG export parity.

---

## 1. Repository Map

| Area | Key Paths | Responsibility |
| --- | --- | --- |
| Root Scripts & Gates | `package.json`, `scripts/pre_pr_check.sh`, `scripts/check_repo_hygiene.py`, `scripts/build_subfamily_index.ts`, `scripts/build_catalog_index.ts`, `scripts/scaffold_model.ts`, `scripts/test_detailed_subfamilies.py`, `scripts/e2e_webgl_smoke.py` | Workspace commands, hygiene & bundle checks, index generation, showcase scaffolding, 268-subfamily gate, Chromium WebGL2 E2E smoke test |
| App Shell & Brand | `frontend/index.html`, `frontend/public/favicon.svg`, `frontend/public/media/*`, `frontend/src/App.tsx`, `frontend/src/components/{HomePage,GalleryPage,ThemePage}.tsx`, `frontend/src/data/{curatedModels,galleryModels}.ts`, `frontend/src/theme.ts`, `frontend/src/styles/{theme,pages,shell}.css`, `frontend/src/style.css`, `frontend/src/shared/ui/Icons.tsx` | Adaptive light/dark studio homepage with bespoke tensor renders, searchable 57-model Gallery (`?view=gallery`), Design System reference (`?view=theme`), universal tokens, ungated presets (`EXAMPLES`), logo & favicon, HF search, routing |
| Evidence & HF Loading | `frontend/src/modular/evidence/{loader,topology,classifier,domainClassifier,types}.ts`, `frontend/src/shared/api/api.ts`, `frontend/src/graph/{discovery,tensors,mapping,types}.ts` | Parallel dual-source `loadModelEvidence()` (`config.json` + SafeTensors headers / multi-component repos / local checkpoints), Shape Algebra, layer clustering, regex tensor annotation |
| Modular Core (`src/modular/`) | `primitives/` (24 micro-engines), `archetypes/` (10 engines), `blocks/` (14 vertical `BlockPlugin` folders + lazy `atlas3d.ts`), `solvers/` (5 2D layout solvers), `graph/` (`BlockGraphIR`), `choreography/` (motion primitives & `DataProbe`), `grammar/` (`defineArchitecture()`), `subfamilies/` (268 lazy recipes), `custom/` (9 sparse showcases), `compiler.ts` | Single `compileModelScene(evidence)` pipeline powering 2D, 3D, Focus Mode, Inspector, 4-mode export, and Live Explanation with zero duplicate fetches |
| Legacy-Preserved Render & Spec Engine | `frontend/src/engine/spec.ts`, `families/*` (`traits.json`, 14 family modules), `domains/` (`catalog.json`, `composableRenderer.ts`, `subfamilyMetadata.ts`), `semantic/` (`tree.ts`, `layout.ts`, `render.ts`, `flowSimulation.ts`, `walkthroughSteps.ts`, `delta.ts`, `tensorScene.ts`), `render/` (`svg.ts`, `block.ts`, `tokens.ts`, `widths.ts`), `structural/*`, `inference/tinyRecall.ts` | Config normalization (`ArchSpec`), family overrides, native Raschka 2D layout & flat SVG builder, local checkpoint parser, flow simulation |
| Workspace & Modals | `frontend/src/visualization/diagram/{DiagramView,FamilyRepresentation,SubfamilyRepresentation,CustomModelRequestModal}.tsx` | Unified 2D/3D canvas, Tier 1/2 inspector cards, detail presets, Search, Compare, exports, unified `Report Error`, `Architecture Unavailable` recovery |
| 3D Tensor Atlas & WebGL2 | `frontend/src/visualization/diagram/atlas/` (`plugins.ts`, `builtins.ts`, `animators.ts`, `topologies.ts`, `sections.ts`, `buildAtlas.ts`, `composableAtlas.ts`, `structuralAtlas.ts`, `headIsolation.ts`, `layer.ts`, `layerConfig.ts`, `domainFamilies/`), `Scene3DCanvas.tsx`, `scene3dModels.ts`, `scene3dNarration.ts`, `studioLighting.ts` | Composable 3D Atlas registries + vertical `BlockPlugin3D` (`atlas3dRegistry.ts`), `GLSL3` tensor shaders, Orbit/Pan/Zoom, `paused` background-modal guard, head/GQA isolation, `stepTourClock` |
| Live Explanation Tour | `frontend/src/visualization/inference/{InferenceWalkthrough,TourStepVisual,ComponentStepVisuals,TensorVolume}.tsx`, `inference.css` | Synchronized 3D walkthrough + 2D Step Cards sharing one timeline, `Key Innovation` badge, `DataProbe` shape pill, full-size loading skeleton |
| Optional Parity Backend | `backend/app/main.py`, `backend/app/engine/` (`spec.py`, `fetch.py`, `gguf.py`, `domains.py`, `subfamilies.generated.json`, `render/`), `backend/app/graph/` (`tensors.py`, `mapping.py`, `topology.py`, `graph.py`, `export.py`) | FastAPI parity engine, SVG/PNG export, rate limiting, SVG sanitization |
| Offline Fixtures & Tests | `backend/tests/fixtures/*.json`, `frontend/src/visualization/diagram/atlas/__fixtures__/*.json`, `tests/fixtures/`, `frontend/src/**/*.test.ts(x)`, `backend/tests/test_*.py` | Shared configs for deterministic Vitest (26 files) & Pytest (6 files) parity suites |

---

## 2. Technical Guides (`docs/`)

Read the relevant guide(s) before changing a subsystem:

- [docs/DESIGN_SYSTEM.md](docs/DESIGN_SYSTEM.md) — Universal **Tensor Specimen** theme guideline (6 rounded-box Atlas roles, surfaces, radii, bevels, typography, motion, and `?view=theme` guide).
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — End-to-end data flow, `ModelEvidence` + SafeTensors bounded Range verification, `ArchSpec` normalization, layer schedules, and FastAPI parity.
- [docs/ARCHITECTURE_MIGRATION.md](docs/ARCHITECTURE_MIGRATION.md) — Full `frontend/src/modular/` directory layout (Steps 1–5: Solvers, `BlockGraphIR`, 14 vertical `BlockPlugin`s, `choreography`, `defineArchitecture()`), hard invariants, and automated gates.
- [docs/SUPPORTED_ARCHITECTURES.md](docs/SUPPORTED_ARCHITECTURES.md) — Support matrix across LLMs, Encoders, Encoder-Decoders, Pure Vision, VLMs, tensor-mapping coverage, known gaps, and extension checklist.
- [docs/VISION_AND_VLM.md](docs/VISION_AND_VLM.md) — Pure Vision stems, Conv2d/Conv3d patches, bidirectional vs. windowed attention, projectors, and fusion strategies.
- [docs/DIAGRAMS_2D.md](docs/DIAGRAMS_2D.md) — 5 Layout Solvers, progressive disclosure (`Overview`/`Modules`/`Deep`), Raschka flat non-gradient SVG tokens, corridor routing, and test contracts.
- [docs/DIAGRAMS_3D_AND_TOUR.md](docs/DIAGRAMS_3D_AND_TOUR.md) — 3D Atlas plugins & vertical `atlas3d.ts` blocks, WebGL2 `GLSL3` shaders, camera/pause contracts, head/GQA isolation, and `Watch Live Explanation`.
- [docs/ADDING_ARCHITECTURES.md](docs/ADDING_ARCHITECTURES.md) — Recipes for adding subfamilies, `defineArchitecture()` grammars / side branches, and vertical `BlockPlugin`s.
- [docs/ADDING_CURATED_MODELS.md](docs/ADDING_CURATED_MODELS.md) — Scaffolding sparse Level-3 flagship showcases (`new:model`), primitives, and subfamilies.
- [docs/DETAILED_SUBFAMILY_CHECKLIST.md](docs/DETAILED_SUBFAMILY_CHECKLIST.md) — `268/268` quality checklist across all 18 domain families.
- [docs/MODEL_SUPPORT_CHECKLIST.md](docs/MODEL_SUPPORT_CHECKLIST.md) — `2026-12-13` baseline 65-subfamily + Top-100 Hugging Face audit snapshot.
- [docs/ARCHITECTURE_TAXONOMY_AND_PRIORITY_ROADMAP.md](docs/ARCHITECTURE_TAXONOMY_AND_PRIORITY_ROADMAP.md) — Unified Transformers `5.27.1` / Diffusers `0.43.0` + 18-family (`268`-subfamily, `P0`–`P6`) taxonomy.
- [docs/MODEL_SUPPORT_UNION_ROADMAP.md](docs/MODEL_SUPPORT_UNION_ROADMAP.md) — Deduplicated `1,203`-repo Hugging Face union catalog across `467` unique architecture keys.

---

## 3. Non-Negotiable Invariants

1. **Zero Fabrication:** Never invent hidden dimensions, parameter counts, tensor shapes, or verification status when metadata is missing. Preserve exact provenance badges (`SafeTensors Verified`, `Partial Shards`, `Mismatch Warning`, `Config Estimate`) and mark unmapped weights explicitly as `unknown`.
2. **Frontend / Backend Parity:** Changes to model parsing, QK-norm/norm-mode rules, projector kinds, parameter/KV estimation, or SafeTensors mapping in `frontend/src/engine/spec.ts` and `frontend/src/graph/mapping.ts` must be mirrored in `backend/app/engine/spec.py` and `backend/app/graph/mapping.py` (with shared fixtures under `backend/tests/fixtures/`).
3. **Repository Hygiene (`scripts/check_repo_hygiene.py`):**
   - **Zero Unicode emojis** anywhere in `frontend/src/**` or `backend/app/**` (enforced by both hygiene script and `App.test.tsx`). Use SVG icons from `frontend/src/shared/ui/Icons.tsx`.
   - **Zero personal filesystem paths** in source, tests, configs, or Markdown docs.
   - **Per-chunk bundle budget:** Every JS chunk under `frontend/dist/assets/*.js` must stay `<= 750 kB`, and `vendor-three` must stay lazily loaded (zero preload in `dist/index.html`).
   - **No `three` / `visualization/` leaks** in non-`atlas3d.ts` files inside `frontend/src/modular/`.
4. **Ungated Curated Examples:** Every preset in `EXAMPLES` (`frontend/src/data/curatedModels.ts`) must remain publicly accessible (`gated: false`, HTTP 200 without an HF token).
5. **Protected `main` Branch:** Repository ruleset **`Protect main`** requires Pull Requests and blocks direct pushes, force-pushes, and branch deletion on `main`. Never push directly to `main`; run `npm run check` and monitor the 4 CI jobs (`Hygiene, Typecheck & Build`, `Frontend Unit & Integration Tests`, `Backend Compile, Lint & Pytest`, `Playwright WebGL2 E2E Smoke`) before merging.
6. **Trait Sync & Flat Non-Gradient Visuals:** Keep `frontend/src/engine/families/traits.json` 1:1 with `backend/app/engine/spec.py` & `topology.py` (`backend/tests/test_family_traits_sync.py`). Keep all 2D diagrams, SVGs, logos, and Step Card visuals strictly flat with zero gradients.

---

## 4. Where to Edit What (Decision Table)

| Task | Primary Files | Docs to Read & Sync |
| --- | --- | --- |
| Add/fix LLM, Vision, Seq2Seq, or VLM family parsing | `frontend/src/engine/families/*`, `spec.ts`, `traits.json`, `backend/app/engine/spec.py` | `docs/SUPPORTED_ARCHITECTURES.md`, `docs/ARCHITECTURE.md`, (`docs/VISION_AND_VLM.md` if multimodal) |
| Add/fix SafeTensors weight-name regexes | `frontend/src/engine/families/*` (`tensorRules`), `graph/mapping.ts`, `backend/app/graph/mapping.py`, `topology.py` | `docs/SUPPORTED_ARCHITECTURES.md`, `docs/ARCHITECTURE.md` |
| Change homepage presets or search UX | `frontend/src/data/curatedModels.ts`, `App.tsx`, `frontend/src/shared/api/api.ts`, `frontend/src/App.test.tsx` | `README.md`, `AGENTS.md` |
| Add/fix domain subfamilies | `frontend/src/modular/subfamilies/<domain>/subfamilies.ts`, `scripts/build_subfamily_index.ts`, `backend/app/engine/domains.py` | `docs/DETAILED_SUBFAMILY_CHECKLIST.md`, `docs/ADDING_ARCHITECTURES.md`, `docs/DIAGRAMS_2D.md` |
| Compose a new architecture / side branch | `frontend/src/modular/grammar/*`, `frontend/src/modular/custom/showcases/*` | `docs/ADDING_ARCHITECTURES.md`, `docs/ADDING_CURATED_MODELS.md` |
| Add/modify a neural mechanism vertically | `frontend/src/modular/blocks/<name>/{detect,build2d,choreography,atlas3d,index}.ts` | `docs/ADDING_ARCHITECTURES.md`, `docs/DIAGRAMS_2D.md`, `docs/DIAGRAMS_3D_AND_TOUR.md` |
| Edit the scroll-driven homepage film | `frontend/src/components/film/*`, `frontend/src/styles/film.css`, `scripts/export_film_data.py` (regenerates `frontend/public/film/`) | `docs/DIAGRAMS_3D_AND_TOUR.md` |
| Edit 2D layout, solvers, colors, or labels | `frontend/src/modular/solvers/*`, `engine/semantic/{tree,layout,render}.ts`, `domains/composableRenderer.ts`, `engine/render/tokens.ts` | `docs/DIAGRAMS_2D.md` |
| Add/edit 3D block layouts or animators | `frontend/src/visualization/diagram/atlas/*`, `frontend/src/modular/blocks/*/atlas3d.ts` | `docs/DIAGRAMS_3D_AND_TOUR.md`, `frontend/src/visualization/diagram/atlas/README.md` |
| Fix 3D WebGL2 shaders, camera, or Pause clock | `frontend/src/visualization/diagram/Scene3DCanvas.tsx`, `scene3dModels.ts`, `studioLighting.ts` | `docs/DIAGRAMS_3D_AND_TOUR.md` |
| Edit UI theme, logo, dark mode, or shared tokens | `frontend/index.html`, `frontend/public/favicon.svg`, `theme.ts`, `style.css`, `Icons.tsx`, `engine/render/tokens.ts`, `inference/inference.css` | `docs/DIAGRAMS_2D.md`, `docs/DIAGRAMS_3D_AND_TOUR.md`, `README.md` |
| Edit Live Explanation dialog, Step Cards, or Report UI | `frontend/src/visualization/inference/*`, `DiagramView.tsx`, `CustomModelRequestModal.tsx`, `flowSimulation.ts` | `docs/DIAGRAMS_3D_AND_TOUR.md`, `README.md` |

---

## 5. Key Parity Fixture Notes

- Use `qwen4_35b_a3b.json` and `qwen35_08b.json` in `backend/tests/fixtures/` for hybrid decoder parity. Check that layer 2 has recurrent state and layer 3 has attention. Treat FP8 scales separately from expert parameters. Qwen 4 uses one-based `ple_layer_ids`; the n-gram table appears only on zero-based text layer 1 for this fixture.
- The OLMo 3 and SmolLM3 presets share configs under `backend/tests/fixtures/` between Pytest and the Atlas Vitest suite. Check layers 2 and 3 when changing mask or rotary behavior.

---

## 6. Development & Verification Commands

Run from repository root unless noted:

```bash
# Local frontend dev server (http://localhost:5173)
npm run dev

# Fast pre-PR check (hygiene + tsc + vitest + vite build + bundle budget + offline pytest + compileall/ruff + 268 subfamilies)
npm run check

# Full pre-PR check including Chromium Headless WebGL2 E2E smoke test (required for UI, 2D/3D, shader, or camera changes)
npm run check:all

# Standalone targeted checks
npm test
npm run test:backend
npm run test:e2e
python3 scripts/test_detailed_subfamilies.py --all
python3 scripts/check_repo_hygiene.py --verify-dist
```

---

## 7. Post-Task Documentation Sync Protocol

Whenever a code change alters behavior, paths, or supported models, update affected Markdown files in the same PR (or track stale docs via an issue + follow-up PR):

1. Model / tensor / projector / fusion / parity changes -> `docs/SUPPORTED_ARCHITECTURES.md`, `docs/MODEL_SUPPORT_CHECKLIST.md`, `docs/ARCHITECTURE.md` (and `docs/VISION_AND_VLM.md` if Vision/VLM).
2. 2D hierarchy, solvers, SVG primitives, colors, or exports -> `docs/DIAGRAMS_2D.md`.
3. 3D plugins, vertical `atlas3d.ts`, shaders, camera/pause, or Walkthrough -> `docs/DIAGRAMS_3D_AND_TOUR.md` and `atlas/README.md`.
4. Presets, controls, scripts, env vars, branding, or CI workflows -> `README.md`, `CONTRIBUTING.md`, `AGENTS.md`.
