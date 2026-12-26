# Core Architecture (`ModelEvidence`, Verification & Backend Parity)

This document describes the core pipeline that converts a Hugging Face repository ID, `config.json`, or local `.safetensors` checkpoint into dual-source `ModelEvidence`, a unified `BlockGraphIR`, verified `ArchSpec`, and consistent frontend/backend outputs.

For the modular layer-by-layer directory tree (`frontend/src/modular/`), see [ARCHITECTURE_MIGRATION.md](ARCHITECTURE_MIGRATION.md).

---

## 1. End-to-End Data Flow

```text
User Input (HF URL, org/repo, or local .safetensors files)
  |
  +--> modular/evidence/loader.ts: loadModelEvidence() (cached, single fetch pass)
  |      |-- config.json (+ sub-component configs) in parallel
  |      |-- model.safetensors.index.json -> bounded HTTP Range (8-byte len + JSON header)
  |      |-- multi-component repos (model_index.json / modules.json) merged with prefixes
  |      +-- single-file fallback -> model.safetensors bounded Range (aborts HTTP 200 streams)
  |
  +--> modular/evidence/topology.ts: Shape Algebra & layer fingerprint clustering
  |      +-- detects fused projections, uniform/staged/periodic cycles, heterogeneous blocks
  |
  +--> engine/spec.ts + engine/families/* (+ traits.json): ArchSpec normalization
  |      +-- verifySpecAgainstTensors() reconciles tied head, QK-Norm, dtype, patch shape, MoE
  |
  +--> modular/compiler.ts: compileModelScene(evidence) -> CompiledModelScene
  |      |-- 14 vertical BlockPlugins (modular/blocks/*) + 24 primitives (modular/primitives/*)
  |      |-- 10 Archetypes (modular/archetypes/*) + defineArchitecture() (modular/grammar/*)
  |      |-- 268 lazy Subfamilies (modular/subfamilies/*) + 9 sparse Showcases (modular/custom/*)
  |      |-- BlockGraphIR (modular/graph/*) -> 5 2D Layout Solvers (modular/solvers/*)
  |      +-- DataProbe + Motion Primitives (modular/choreography/*) -> 3D Atlas & Walkthrough
  |
  +--> backend/app/ (optional FastAPI parity server)
         |-- app/engine/spec.py, domains.py, render/
         +-- app/graph/{tensors,mapping,topology,graph,export}.py
```

For indexed SafeTensors checkpoints, verification requires a valid shape for every weight in its declared shard. If a header omits an indexed weight, the inventory note names the first unresolved weight and shard. Known shapes still contribute to the partial parameter count, even when every shard has been inspected.

Local SafeTensors files selected together must have distinct tensor names. If two files contain the same tensor name, the app reports that name and both filenames instead of building an ambiguous inventory (`frontend/src/engine/structural/localCheckpoint.ts`).

Each local import keeps its own model ID for the session. If a filename would reuse an existing ID, the registry adds a numeric suffix so the diagram, inventory and SVG export use the selected file's metadata.

---

## 2. API Layer & Bounded Range Inspection

- **`frontend/src/shared/api/api.ts`:**
  - `searchModels(query, signal)` queries `https://huggingface.co/api/models?search=...&limit=8&full=false`.
  - `classifyHttpError` maps HTTP `401` (auth/gated), `403` (forbidden), and `404` (`config.json` missing) into typed `HuggingFaceApiError` instances.
  - StrictMode-safe Promise caching evicts aborted or failed fetches and uses `raceWithAbort` so unmounting components do not poison shared cache slots.
- **`frontend/src/modular/evidence/loader.ts` & `frontend/src/graph/tensors.ts`:**
  - Fetches `config.json` and SafeTensors metadata **once** in parallel (zero duplicate shard fetches).
  - A pinned repository revision applies to its configuration, file listing, weight map and initial or lazy shard probes. To change revisions, load new evidence so headers cannot be mixed across checkpoints.
  - Reads `model.safetensors.index.json` when present (avoiding unnecessary 404 probes on `model.safetensors`).
  - Fetches the 8-byte little-endian `uint64` header length via `Range: bytes=0-7`, then fetches only the JSON header bytes. If a server ignores `Range` and responds with HTTP `200` and a `Content-Length` over the limit, the body is cancelled unread. Any other response is read only up to the end of the JSON header and then cancelled, so multi-GB weights are never downloaded.
  - Tracks inspection coverage (`shardsTotal`, `shardsInspected`, `shardsNotInspected`) so partial inspections surface honestly as `Partial Shards`.

---

## 3. Config Normalization (`engine/spec.ts` / `backend/app/engine/spec.py`)

### Modality Detection Order (`parseConfig`)
1. **Dual-Encoder Check:** `CLIPModel`, `SiglipModel`, `Siglip2Model` (without `ForConditionalGeneration` / `Chat`) classify as Pure Vision (`modality = 'vision'`) showing the Vision Encoder.
2. **Pure Vision Check:** Matches `VISION_MODEL_TYPES`, `VISION_ARCHITECTURES`, or top-level `image_size` + `patch_size` without text vocab/sub-config. A two-element `patch_size` gives the height and width in that order. The parsed vision spec keeps the height in `patch_size` and records a different width in `patch_width`. Grid counts use integer division on each axis.
3. **Encoder-Decoder & Vision-Seq2Seq Check:** Configs with `is_encoder_decoder === true` (top-level or `text_config`) or `model_type === 'florence2'` classify as `modality = 'encoder_decoder'` (dual encoder + decoder cross-attention stacks, plus optional `vision` + `projector` towers such as DaViT + BART).
   - For parameter estimates, each stack derives its attention head width from its own hidden size and head count. An explicit `head_dim` or `d_kv` sets the width for both stacks.
4. **VLM Check:** Configs with `vision_config` **plus** `text_config` / `llm_config` (or top-level `vocab_size` + `hidden_size`) classify as `modality = 'vlm'`. Wraps `parseVisionConfig`, `parseTextSpec`, `parseProjectorConfig`, and `parseFusionConfig`, summing text + vision + projector + cross-attention parameters (scheduled Mllama cross-attention blocks are counted once during fusion).
5. **Encoder-Only & Text LLM:** Matches bidirectional encoders (`ENCODER_ONLY_MODEL_TYPES`, `Chronos2Model`, `T5EncoderModel`) to `'encoder_only'`, otherwise unwraps `text_config` / `llm_config` into `'llm'`.
6. **Structural Auto-Discovery & 268-Subfamily Domain Pipeline:** Diffusers (`model_index.json`), Audio (`whisper`, `wav2vec2`, codecs), State-Space (`mamba`, `mamba2`, `rwkv`), `timm` CNNs, Graph/Tabular/Robotics/Science models, and local `.safetensors` files route through `modular/evidence/domainClassifier.ts`, `graph/discovery.ts`, and `engine/structural/structuralGraph.ts` across the 18 domain families / 268 subfamilies without fabricating weights.

### Modular Family Plugins & Unified `BlockGraphIR`
- **Family Registry (`frontend/src/engine/families/*`):** Declarative family plugins (`qwen.ts`, `gemma.ts`, `olmoSmol.ts`, `classicAndParallel.ts`, `encoders.ts`, `t5AndSeq2Seq.ts`, `visionVlm.ts`, `deepseek.ts`, `llama4AndMllama.ts`, `mistralAndMixtral.ts`, `glmAndKimi.ts`, `ssmAndHybrid.ts`) register text/vision/projector overrides and SafeTensors regex rules via `registerArchFamily`. Shared trait lists live in `traits.json` and are verified 1:1 against Python in `backend/tests/test_family_traits_sync.py`.
- **Unified `BlockGraphIR` (`frontend/src/modular/graph/`):** Replaces the retired `ArchitectureIR` with one canonical graph representation shared by the 5 2D Layout Solvers, the 3D WebGL2 Tensor Atlas, and the `DataProbe` / `choreography/` walkthrough compiler.

### Key Parameter & Architecture Derivations
- **Attention Kind (`AttentionKind`):** `MLA` when `kv_lora_rank` is present (DeepSeek-V2/V3); `MQA` when `num_kv_heads === 1`; `GQA` when `1 < num_kv_heads < num_heads`; `MHA` otherwise.
- **MoE (`MoE` interface & `isLayerMoe`):** Supports `num_experts`, `n_routed_experts`, `num_local_experts`, `moe_num_experts`. Respects `first_k_dense_replace`, `decoder_sparse_step`, and `mlp_only_layers` (`dense_layers`) so `active_params` counts only `experts_per_tok` routed + `shared_experts` per MoE layer while `total_params` counts all routed experts.
- **Normalization Mode (`norm_mode`):** `'parallel'` (Falcon, GPT-NeoX/Pythia, GPT-J, CodeGen, Phi-1/2, Cohere), `'post'` (`olmo2`), `'sandwich'` (`gemma2`, `gemma3`, `gemma3_text`), and `'pre'` (default modern decoders).
- **KV Cache per Token:** Derived from `num_layers`, `num_kv_heads`, `head_dim` (or `kv_lora_rank + qk_rope_head_dim` for MLA), and `kv_cache_dtype` (`BF16`/`F16`/`F32`/`FP8`), factoring in hybrid linear-attention layers where applicable.

### Layer Schedules
- **Qwen 4 (`qwen4_moe`):** One-based `ple_layer_ids` maps to zero-based text layer 1 in the checkpoint (`35B-A3B` n-gram table: 8 bigram + 8 trigram heads, 160,003,584 rows x 128 = 20,480,458,752 params across 128 shards; FP8 scales counted separately). Core estimates exclude auxiliary n-gram embeddings, MTP tower, hyper-connection mixers, and sparse indexer.
- **Qwen 4 & Qwen 3.5 Hybrid:** Follow `text_config.layer_types` explicitly. Gated DeltaNet projections, convolution, decay, and norm are counted separately from gated attention; KV bytes per token cover attention layers only.
- **SmolLM3:** `rope_layers[i]` records whether layer `i` rotates Q and K (`no_rope_layers` uses `1` for rotation, `0` for NoPE; falls back to `no_rope_layer_interval` when absent), independent of the attention mask.
- **OLMo 3:** Full-width Q/K RMSNorm before splitting heads, post-attention and post-FFN norms before residual addition. The 7B Instruct fixture alternates 24 local 4,096-token sliding layers and 8 global layers; KV bytes report pre-eviction cost.

---

## 4. SafeTensors Verification & Tensor Mapping (`graph/`)

- **`frontend/src/graph/mapping.ts` / `backend/app/graph/mapping.py` (`annotate` / `map_tensor_full`):**
  - Classifies quantization scale tensors (`weight_scale_inv`) into `'quant_scale'` (excluded from parameter summation so FP8 scale matrices never double-count weights).
  - Matches Vision tower, Projector, Cross-Attention, Standard/Fused Attention, MLA, MLP/SwiGLU, and Sparse/Mixtral/Stacked-3D MoE experts.
  - Unrecognized tensors retain their exact shard and shape in category `'unknown'`.
- **`verifySpecAgainstTensors` (`spec.ts` / `spec.py`):**
  - Reconciles tied `lm_head`, shard `dtype`, `q_norm` presence and per-head vs. full-hidden shape, `o_proj` bias, Vision `conv2d`/`conv3d` patch kernel shape and input channels, CLS token presence, and fused QKV.
  - Sets `spec.verification.status` (`'verified' | 'partial' | 'mismatch' | 'unverified'`).

---

## 5. Optional FastAPI Parity Backend (`backend/app/`)

Optional local API (`PYTHONPATH=backend uvicorn app.main:app --port 8000` or `./start.sh`) with TTL caching (`CACHE_TTL`) and per-IP rate limiting (`RATE_LIMIT_PER_MIN`):

- `GET /api/v1/health`
- `GET /api/v1/models/search`
- `GET /api/v1/models/architecture` — `ArchSpec` JSON matching frontend `spec.ts`
- `GET /api/v1/models/diagram` & `GET /api/v1/models/download` — SVG & CairoSVG PNG exports
- `GET /api/v1/models/graph`, `/tensors`, `/graph/download` — canonical graph & verified tensor inventory

Every shared fixture in `backend/tests/fixtures/*.json` is expected to maintain matching `modality`, layer counts, `active_params`, projector kinds, and tensor counts between Vitest and Pytest.

---

## 6. Tracked Future Roadmap

1. **Interactive Architecture Sandbox:** Edit loaded architectures hypothetically (layers, hidden size, attention kind, MoE, norm mode, RoPE) with live shape and parameter recalculation badged as estimates.
2. **Hardware & Inference Memory Explorer:** Analytical decomposition of weight memory, KV-cache growth over context length/batch size, activation memory, quantization precision, and GPU/TP fit.
3. **Deeper Cross-Modality Compare & Tensor Treemaps:** Expanded side-by-side diffs and local GGUF/SafeTensors header inspection views.
