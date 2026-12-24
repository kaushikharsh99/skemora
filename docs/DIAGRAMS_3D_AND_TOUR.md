# 3D Tensor Atlas, WebGL2 Shaders & Live Explanation (`atlas/`, `blocks/*/atlas3d.ts` & `inference/`)

This document explains how the interactive 3D tensor workspace (`Scene3DCanvas`) and the synchronized walkthrough modal (`Watch Live Explanation`) work.

---

## 1. Modular 3D Tensor Atlas (`atlas/` & `modular/blocks/*/atlas3d.ts`)

On Qwen 4 select Text 1, then N-gram table: weight block axes show row width, rows per shard, and shard count; gather concatenates 16 vectors into 2,048 features; the gated update adds the projected value and dilated causal convolution to the four streams before DeltaNet. On text layer 2, Gated DeltaNet displays one key-by-value state matrix per value head; on layer 3, Indexed GQA displays the query gate, grouped keys/values, and causal mask.

The 3D builder combines **vertical `BlockPlugin3D` registrations** (`frontend/src/modular/blocks/atlas3dRegistry.ts` imported lazily so `vendor-three` stays out of initial page preloads) with **7 composable plugin registries** (`plugins.ts`, `animators.ts`), with built-ins registered lowest-priority first (`builtins.ts`) so newest-registered matching plugins win:

| Registry / File | Register Function | Purpose |
| --- | --- | --- |
| `BlockPlugin3D` (`modular/blocks/*/atlas3d.ts`) | `registerBlock3D` | Self-contained 3D meshes & `ownedFlowIds` per neural mechanism (e.g. `mla`, `moe`, `vae`, `attention`, `ssm`, `dit`, `unet`, `audio`) |
| `ArchPlugin` (`plugins.ts`, `builtins.ts`) | `registerArchPlugin` | Refines per-layer `LayerCfg` (`vlm-prefix-mask`, `sliding-window`, `mla`, `parallel-block`, `windowed-vision-attention`) |
| `MixerPlugin` (`plugins.ts`, `builtins.ts`) | `registerMixer` | Builds token-mixing tensors (`Q/K/V/O`, QK-norm, scores, context, or abstract token-mixer block) |
| `FfnPlugin` (`plugins.ts`, `builtins.ts`) | `registerFfn` | Builds dense gated/2-layer MLP or sparse MoE (`router`, `active` + `idle` expert grids, optional `shared` experts) |
| `TopologyPlugin` (`topologies.ts`) | `registerTopology` | Wires residual adds and normalization order (`sequentialTopology` for `pre`/`post`/`sandwich`; `parallelTopology` for `parallel`) |
| `VisionPlugin` (`sections.ts`) | `registerVision` | Builds vision patchify/CLS/register/pos-embed stems and output heads |
| `ProjectorPlugin` (`sections.ts`) | `registerProjector` | Builds multimodal connectors (`gemma3_avg_pool_proj`, `qwen_spatial_merger`, `pixel_unshuffle_mlp`, etc.) |
| `FlowAnimatorPlugin` (`animators.ts`) | `registerFlowAnimator` | Drives per-frame `setFill`, `setBands`, `setFocusCell`, 3D particle `addThread`, and formula readouts |

### Atlas Build & Verification Contract
- `buildAtlas.ts` builds one vertical residual stream per tower (`vision -> projector -> text`), opening `selectedLayer` (`layer.ts`) in detail (`layerConfig.ts`) and condensing preceding/following layers into `layer_stack_before` / `layer_stack_after`. For all `268` composable non-transformer subfamilies, `composableAtlas.ts` integrates `atlas/domainFamilies/` to emit domain-authentic 3D motifs (triplanes, RVQ stacks, pairformers, FFT slabs, split trees, action chunking horizons, rollout loops).
- `atlas.test.ts`, `modular/__tests__/blockgraph-and-atlas.test.ts`, `modular/__tests__/all-268-subfamilies.test.ts`, `domainPipeline.test.ts`, and `scripts/test_detailed_subfamilies.py --all` enforce **100% `atlas.flows` binding** across every stage emitted by `buildFlowTimeline`.

---

## 2. WebGL2 Rendering & Camera Controls (`Scene3DCanvas.tsx`, `scene3dModels.ts`)

### Custom `THREE.GLSL3` Tensor Shader & Live Theme Sync
- Each tensor block uses `createTensorMaterial` (`scene3dModels.ts`) rendering:
  - Zoom-adaptive grid lines every `1`, `16`, and `256` cells (orange major markers, softened when zoomed out).
  - Signed pseudo-random activation/weight dot glyphs inside cells.
  - Attention mask hatching (`MASK.causal`, `MASK.sliding`, `MASK.prefix`, `MASK.windowed`, `MASK.bidir`).
  - Dynamic animation uniforms: `uFill`, `uBandA` / `uBandB`, `uFocusCell`, and theme-synced `uBg` (`#0f172a` in dark mode, `STUDIO_BG` in light mode).
- `Scene3DCanvas` subscribes to `themechange` and `[atlas, theme]` to update WebGL `clearColor`, background textures, `uBg` uniforms, 3D text planes, and section pills without snapping the camera.
- **Background pause guard (`paused` prop):** `DiagramView.tsx` passes `paused={showInference}` to the background `Scene3DCanvas` while the fullscreen tour modal is open, keeping its WebGL2 context and camera angle alive while skipping redundant render frames so software-WebGL2 devices stay responsive.

### Explore Shortcuts, Spacing & Lighting
- Numbered camera shortcuts fit each section's combined `AtlasSection.blockIds` bounds; **Fit model** restores the complete scene.
- **Compact**, **Standard**, and **Spread** adjust physical thickness and Z-separation without changing logical cell counts or tensor shapes. Shared 3D links preserve the selected spacing in the `spacing` query parameter (missing/unknown values fall back to Standard; 2D links and cleared models omit it). Switching to a different model clears any inherited spacing, and browser back/forward re-applies the spacing from the target URL even when the model stays the same.
- `studioLighting.ts` caches rounded geometry and bakes a 1024px directional depth map on layout/theme/context changes for soft shadows and reflections.

### Camera Navigation, Orbit & Screen-Space Panning
- Powered by Three.js `OrbitControls` (`screenSpacePanning = true`, `zoomToCursor = true`, `enableDamping = true`, `dampingFactor = 0.08`):
  - `Left-drag` -> **Orbit / rotate**
  - `Right-drag` or `Shift + left-drag` -> **Pan** in screen space
  - `Scroll / pinch` -> **Zoom** to cursor
  - `R` key or Fit button -> **Reset** camera
  - `Hover cell` -> **Dependency trace** highlighting upstream bands & particle threads

### Per-Head Q/K/V Isolation & GQA Group Filter (`3D Deep`, `headIsolation.ts`)
- Draws up to `headsShown = 4` Z-fanned head slices (`h0..h3`, or `3` in Preset 2) per attention scope alongside Z-axis GQA conduits connecting each shared query head's `K`/`V` slice back to its group owner `(K_g, V_g)`.
- `.scene3d-head-filter` provides:
  - **Head selector (`All heads` / `Head 0..H-1`)**: spotlights `Q_h`, `Q.K^T`, `Softmax`, `Attn @ V`, and shared `(W_K, W_V, K_g, V_g)`, automatically shifting `headWindowStart` aligned to GQA groups when needed.
  - **KV Group selector (`All KV groups` / `Group 0..G-1`, GQA/MQA)**: spotlights every query head sharing `(K_g, V_g)` and its Z-axis conduits.
  - **All reset & Click-to-Focus**: clicking any Z-fanned head mesh isolates and frames that head + its shared KV group; clicking **All** or empty background restores all heads.

### 3D Tour Play / Pause Clock Contract (`stepTourClock`)
- Pure helper `stepTourClock(clock, stageKey, isPlaying, nowMs, playDurSec)` (`Scene3DCanvas.tsx`):
  - When paused, `s` holds `clock.pausedFrac` frozen (`0` advance) while still allowing orbit, pan, and inspection.
  - Resuming `Pause -> Play` restores `clock.stageT0Ms` using `* 1000` milliseconds so playback continues seamlessly from the paused frame.
  - Stepping while paused initializes `pausedFrac` to `0.35` for a clean frozen snapshot.

---

## 3. Watch Live Explanation (`visualization/inference/` & `choreography/`)

- **Entry Point & Windowed Loading Skeleton (`DiagramView.tsx`, `style.css`):**
  - Floating **`.stage-live-cta`** button (`top: 16px; right: 16px`) launches the tour modal in both 2D and 3D views.
  - While the lazy `InferenceWalkthrough` chunk mounts, `.inference-skeleton-window` matches `.inference-dialog.is-tour` (`min(1560px, calc(100vw - 24px))` x `calc(100dvh - 24px)`) with zero layout shift.
  - `InferenceWalkthrough` calls `modal.showModal()` inside `useLayoutEffect` (with a `requestAnimationFrame` fallback) so the dialog opens synchronously on commit.
- **Shared Timeline, Step Visuals & DataProbe:**
  - One shared step index (`idx`), `playing` state, and playback speed (`0.5x`, `1x`, `2x`) drive both the **3D Walkthrough** tab and the **Step Cards** tab (`TourStepVisual.tsx`, `ComponentStepVisuals.tsx`, `TensorVolume.tsx`).
  - Steps flagged `isSignatureInnovation: true` display a **Key Innovation** badge; active `DataProbe` transitions show a compact `inShape -> outShape` tensor-journey pill in the step card.
  - The tour header provides a unified **`Report Error`** button opening `CustomModelRequestModal.tsx` pre-filled with the active model details.
- **Keyboard shortcuts:** `Space` (Play/Pause, guarded against focused buttons), `Left` / `Right` arrows (step back/forward, auto-pausing), `Esc` (close).

---

## Homepage Film (`frontend/src/components/film/`)

The homepage opens with a scroll-driven film of Qwen3-0.6B, followed by the launch area.

- `filmScript.ts`: beats, camera keys and every animated value, as pure functions of film time. Never read a clock or a random source here: scrolling up must be the exact reverse of scrolling down.
- `filmScroll.ts`: maps scroll position (in screens) to film time, with a still stretch after each beat for reading.
- `FilmStage.ts`, `filmShaders.ts`: the Three.js scene, loaded lazily. The subject is re-centred on the origin each frame so the 4,000x zoom stays steady. `marks` gives the page 2D positions for part names.
- `FilmStory.tsx`, `styles/film.css`: sticky layout, words, chapters, arrow keys, `#ch=01` to `#ch=04` links and reduced-motion stills.
- `filmPalette.ts`: the 3D colours for the light and dark themes. `FilmStage.setLight()` repaints on `themechange` and keeps the same WebGL context and film position. Each palette's `bg` must match `--film-bg` in `film.css`.
- `frontend/public/film/`: numbers from one real run, written by `scripts/export_film_data.py` (needs PyTorch and Transformers; not part of the app or CI). Do not edit by hand. `film.test.ts` checks the on-screen claims against these files.
