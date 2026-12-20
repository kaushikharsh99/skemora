# Supported Architectures & Extension Matrix

This file is the canonical inventory of what **Skemora** supports across TypeScript config parsing, SafeTensors weight mapping, 2D semantic diagrams, 3D Tensor Atlas, and FastAPI backend parity—along with known gaps and a checklist for adding or requesting new architectures. For the prioritized **Top 100 Hugging Face models support checklist**, see [MODEL_SUPPORT_CHECKLIST.md](MODEL_SUPPORT_CHECKLIST.md).

> **Maintenance Rule:** Whenever a PR adds a `model_type`, projector, attention variant, topology rule, or SafeTensors mapping regex, update this matrix in the same PR.

---

## 1. Quick Support Legend

- **Full Parity:** Config parsing (`spec.ts` + `spec.py`), SafeTensors weight mapping (`mapping.ts` + `mapping.py`), 2D SVG, 3D Atlas, Live Explanation tour, and automated fixture tests all match.
- **Frontend Spec + Partial Tensor Map:** `parseConfig` computes accurate specs/layers/2D/3D diagrams from `config.json`, while newer checkpoint-specific tensor keys (`hyper_connection_mixer`, `linear_attn.*`, etc.) currently bucket some tensors as `unknown` during SafeTensors inspection.
- **Summary-Only / Heuristic Hybrid:** Hybrid non-attention mixers (linear attention / SSM / Mamba / conv) are detected via metadata (`hybrid_note` / `layer_types`) and rendered through the token-mixer abstraction unless a dedicated mixer block exists.

---

## 2. Large Language Models (Text-Only Decoders)

| Family / `model_type` | Key Architectural Traits Handled | TS Spec & 2D/3D | SafeTensors Map | Backend Parity (`spec.py` / `mapping.py`) | Reference Fixture(s) |
| --- | --- | --- | --- | --- | --- |
| **Llama 2 / 3 / 3.1 / 3.2 / SmolLM2** (`llama`) | Pre-RMSNorm, GQA/MHA, RoPE (`10000` default), SwiGLU | Full | Full (`model.layers.*`) | Full (`qkv`, `gate/up/down`) | `llama3_8b.json` |
| **Qwen 2 / 2.5** (`qwen2`) | Pre-RMSNorm, GQA, QKV bias on (`attention_bias` default `true`, `o_proj_bias: false`), RoPE | Full | Full | Full | `qwen` fixtures |
| **Qwen 3** (`qwen3`) | Pre-RMSNorm, GQA, per-head QK-Norm (`q_norm`/`k_norm`), SwiGLU, RoPE | Full | Full | Full | `qwen3_06b.json`, `Qwen_Qwen3-0.6B.json` |
| **Qwen 3 MoE** (`qwen3_moe`) | Sparse MoE (routed + optional `decoder_sparse_step` / `mlp_only_layers`), QK-Norm, stacked 3D or indexed experts | Full | Full | Full | `qwen3_moe.json` |
| **Qwen 3 Next** (`qwen3_next`) | Hybrid annotations | Partial | Standard attention and MLP | Gated DeltaNet visualization is scoped to Qwen 3.5 and 4 | Config |
| **Mixtral** (`mixtral`) | Sliding-window attention, sparse MoE (`num_local_experts`, `block_sparse_moe.gate`, `experts.*.w1/w2/w3`) | Full | Full | Full | `mistralai_Mixtral-8x7B-v0.1.json` |
| **Mistral Dense** (`mistral`) | GQA + uniform sliding-window attention (`sliding_window`) | Full | Full | Full | — |
| **DeepSeek-V2 / V3 / Lite** (`deepseek_v2`, `deepseek_v3`) | Multi-Head Latent Attention (MLA: `kv_lora_rank`, `q_lora_rank`, decoupled `qk_nope_head_dim`, `qk_rope_head_dim`, `v_head_dim`), `first_k_dense_replace` dense prefix layers, routed + shared experts, `weight_scale_inv` FP8 scale filtering | Full | Full (FP8 scales grouped as `quant_scale`) | Full | `deepseek-ai_DeepSeek-V2-Lite.json`, `Semantic/Validation` DeepSeek-V3 |
| **GLM-4 / GLM-4 MoE** (`glm`, `glm4_moe`) | MoE routing + shared/routed experts (`glm4_moe` in `MOE_TYPES`) | Full | Standard HF + MoE | Full (`MOE_TYPES`) | — |
| **Gemma 2 / Gemma 3 Text** (`gemma2`, `gemma3_text`) | 4-Norm Sandwich (`pre` + `post_attn_norm` + `post_ffn_norm`), alternating or `sliding_window_pattern` local/global masks, QK-Norm (`gemma3*`) | Full | Full | Full | `unsloth_gemma-2-2b.json` |
| **OLMo 3** (`olmo3`) | Full-width Q/K RMSNorm, post-attention and post-FFN norms, per-layer local/global masks | TS + Python | Standard HF projections and post norms | Layer-aware | [7B Instruct](https://huggingface.co/allenai/Olmo-3-7B-Instruct/blob/main/config.json), `olmo3_7b.json` |
| **SmolLM3** (`smollm3`) | GQA, mixed RoPE and NoPE layers, tied embeddings on 3B | TS + Python | Standard HF projections | Layer-aware | [3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/blob/main/config.json), `smollm3_3b.json` |
| **OLMo 2** (`olmo2`) | Post-Norm ordering (`norm_mode: 'post'`), full-width QK-Norm (`qk_norm_per_head: false`) | Full | Standard HF `q/k/v/o` + norms | Full | `semantic.test.ts` |
| **Phi-3 / Phi-4** (`phi3`, `phi4`) | Fused `qkv_proj` (`attention_qkv_fused`) + fused `gate_up_proj` (`mlp_gate_up_fused`), RMSNorm, GQA/MHA | Full | Full (`qkv_proj`, `gate_up_proj`, `down_proj`) | Full | `mapping.test.ts`, `validation.test.ts` |
| **Falcon** (`falcon`) | Multi-Query Attention (`MQA`), Parallel Residual (`parallel_attn`, `Shared LayerNorm`), ALiBi or RoPE | Full | `query_key_value` / parallel layout | `parallel_block` in TS & Py | `tiiuae_falcon-7b.json` |
| **GPT-NeoX / Pythia / GPT-J / CodeGen / Phi-1/2 / Cohere** (`gpt_neox`, `gptj`, `codegen`, `phi`, `cohere`) | Parallel Attention + MLP residual stream (`norm_mode: 'parallel'`), LayerNorm / parallel norms | Full | GPT-NeoX / standard mappings | Full | `EleutherAI_pythia-160m.json` |
| **GPT-2 / OPT / BLOOM** (`gpt2`, `opt`, `bloom`) | Classic non-gated 2-layer MLP (`fc1`/`fc2`), Conv1D weights (`gpt2`), fused `query_key_value` (`bloom`), learned pos (`wpe`) or ALiBi (`bloom`), LayerNorm | Full (`n_embed` alias & ALiBi supported) | Full (`c_attn`/`c_proj`, `h.*`/`word_embeddings`) | Full | `validation.test.ts`, `engine.test.ts` |
| **MiniCPM5 MoE / DBRX / Arctic** (`minicpm5_moe`, `dbrx`, `arctic`) | Sparse MoE configs (`n_routed_experts`, `n_shared_experts`) parsed dynamically via generic `nExperts` extractor | Spec + 2D/3D full | Maps standard + MoE keys (`e_score_correction_bias` unmapped) | `dbrx`/`arctic` in TS `MOE_TYPES` (`minicpm5_moe` via `spec.moe`) | Live verified |

---

## 3. Bidirectional Text Encoders (`encoder_only`)

Bidirectional encoders enforce **non-causal bidirectional** attention (`is_causal = false`), `kv_cache_per_token_bytes = 0`, accurate Post-LN vs. Pre-LN ordering, and head classification (`pooler`, `masked_lm`, `classifier`, or `none`).

| Family (`model_type`) | Key Architectural Traits Handled | SafeTensors Map | Backend Parity |
| --- | --- | --- | --- |
| **BERT / RoBERTa / XLM-RoBERTa / CamemBERT / ERNIE** (`bert`, `roberta`, `xlm-roberta`, `camembert`, `ernie`) | Post-LN (`norm_mode: 'post'`), `learned` pos + `token_type_embeddings`, bidirectional MHA, `[CLS]` pooler / MLM (`lm_head.*` or `cls.predictions.*`) / Classifier | Full (`encoder.layer.*`, `.beta`/`.gamma`) | Full (`spec.py`, `mapping.py`, `topology.py`) |
| **MPNet / ALBERT / ELECTRA / DeBERTa / DeBERTa-v2** (`mpnet`, `albert`, `electra`, `deberta`, `deberta-v2`) | Relative or learned position encodings, Post-LN bidirectional MHA, tied MLM / pooler / classifier | Full | Full |
| **DistilBERT** (`distilbert`) | 6-layer Post-LN bidirectional MHA (`hidden_dim` FFN key), no pooler (`encoder_head_type: 'masked_lm'` / `'classifier'`) | Full (`distilbert.transformer.layer.*`, `q_lin/k_lin/v_lin/out_lin`, `lin1/lin2`) | Full |
| **ModernBERT** (`modernbert`) | Pre-LN (`norm_mode: 'pre'`), GeGLU (`Wi`/`Wo`), fused `Wqkv`, local sliding-window + global RoPE (`global_attn_every_n_layers`) | Full (`layers.*`, `Wqkv/Wo/Wi`) | Full |
| **NomicBERT & GTE Multilingual** (`nomic_bert`, `gte`) | Post-LN bidirectional RoPE encoders; SwiGLU `fc11/fc12/fc2` (`nomic_bert`) or GeGLU `up_gate_proj` (`gte`) + fused `Wqkv` | Full | Full |
| **Chronos-2 Time-Series Encoder** (`t5` / `Chronos2Model`) | Pre-RMSNorm bidirectional encoder (`extraAttnSublayers`: time + group self-attention), `d_kv`, RoPE, `input_patch_embedding` / `output_patch_embedding` | Full (`encoder.block.*`, `*patch_embedding*`) | Full |

---

## 3b. Encoder-Decoder & Vision-Seq2Seq (`encoder_decoder`)

Encoder-Decoder models render dual **Bidirectional Encoder Stack -> Cross-Attention Bridge -> Causal Decoder Stack** columns across 2D SVG, 3D WebGL2 Atlas, and Live Flow Simulation (`BlockGraphIR`).

For BART, changing the number of encoder heads while keeping the dense projection width fixed preserves the parameter estimate. Configurations with an explicit head width use it for both stacks.

| Family (`model_type`) | Key Architectural Traits Handled | SafeTensors Map | Backend Parity |
| --- | --- | --- | --- |
| **T5 / mT5 / Flan-T5** (`t5`, `mt5`, `umt5`) | `d_kv` head dim, relative attention bucket bias, Pre-RMSNorm, `DenseReluDense` (`wi`/`wo` or gated `wi_0`/`wi_1`/`wo`), `EncDecAttention` cross-attention | Full (`encoder.block.*`, `decoder.block.*`, `shared.weight`) | Full (`spec.py`, `mapping.py`) |
| **Chronos-Bolt Forecasting** (`t5` / `ChronosBoltModelForForecasting`) | T5 Encoder-Decoder backbone + continuous time-series `input_patch_embedding` & quantile `output_patch_embedding` head | Full (`encoder.block.*`, `decoder.block.*`, `*patch_embedding*`) | Full |
| **Florence-2 Vision-Seq2Seq** (`florence2` / `davit` + BART) | 4-stage hierarchical **DaViT** vision encoder + `image_projection` (`1024 -> 768`) + Post-LN BART 6-layer encoder & 6-layer cross-attention decoder | Full (`vision_tower.*`, `image_projection*`, `language_model.model.*`) | Full (`spec.py`, `mapping.py`) |

---

## 4. Pure Vision Encoders

All Pure Vision encoders enforce **bidirectional (non-causal)** attention (`is_causal = false`) and omit LLM-only metrics (Vocab Size, Context Length, KV Cache). Dual-encoder repos (`CLIPModel`, `SiglipModel`, `Siglip2Model`) isolate and display the **Vision Encoder**.

| Family | `model_type` / `architectures` | Stem, Positional & Head Details | Reference Fixture |
| --- | --- | --- | --- |
| **ViT** | `vit` / `ViTModel`, `ViTForImageClassification` | Conv2d `patch_embed`, `[CLS]` token, `learned_abs` pos embed, bidirectional MHA, LayerNorm pre-norm, `vision_post_norm` + classifier/pooler head | `vit_base.json`, `google_vit-base-patch16-224.json` |
| **CLIP Vision** | `clip_vision_model`, `CLIPModel`, `CLIPVisionModel*` | Conv2d `patch_embed`, `[CLS]`, `learned_abs`, **vision pre-layernorm**, `quick_gelu` MLP, `vision_post_norm` | `clip_vit_l14.json` |
| **SigLIP / SigLIP2** | `siglip_vision_model`, `siglip2_vision_model`, `SiglipModel`, `Siglip2Model` | Conv2d or NaFlex linear `patch_embed`, **no `[CLS]` token**, `learned_abs` (or `rope_2d`), bidirectional MHA, **MAP (`MultiheadAttentionPoolingHead`)** readout; full TS & Python `to_diff_dict()` defaults & NaFlex SafeTensors shape verification | `siglip_so400m.json` |
| **DINOv2 (+ Registers)** | `dinov2`, `dinov2_with_registers` / `Dinov2*Model` | Conv2d `patch_embed`, `[CLS]` + **`register_tokens`** (default `4` for `dinov2_with_registers`), `learned_abs`, **LayerScale** scalars (`ls1`/`ls2`), `vision_post_norm` | `dinov2_reg.json` |
| **Pixtral Standalone Vision** | `pixtral` / `PixtralVisionModel` | Conv2d, no `[CLS]`, `rope_2d`, RMSNorm, SwiGLU MLP (`post_norm = false`) | Covered via Mistral3/Pixtral |
| **InternViT** | `intern_vit_6b`, `internvl_vision` / `InternVisionModel` | Conv2d, `[CLS]`, LayerScale scalars, optional QK-Norm & RMSNorm | Covered via InternVL |

---

## 5. Vision-Language Models (VLMs) & Projectors

VLMs combine a **Vision Encoder Tower** + **Multimodal Projector / Merger** + **LLM Text Decoder** with either **Token Concatenation** or **Cross-Attention** fusion.

| Family (`model_type`) | Vision Tower | Projector Kind | Fusion & Attention Masks | Backend Parity | Reference Fixture |
| --- | --- | --- | --- | --- | --- |
| **Qwen2-VL / Qwen2.5-VL** (`qwen2_vl`, `qwen2_5_vl`) | Conv3d (`temporal_patch_size=2`), 2D RoPE, RMSNorm, SwiGLU (`qwen2_5_vl`), `windowed_plus_full` (`fullatt_block_indexes`) | `qwen_spatial_merger` (`2x2` spatial concat + RMSNorm/LN + 2-layer GELU MLP) | `token_concat`, 3D `M-RoPE` (`mrope_section`), QKV bias default `true` on Qwen2 | Full | `qwen2_5_vl_7b.json`, `Qwen_Qwen2.5-VL-7B-Instruct.json` |
| **Qwen3-VL / Qwen3-VL-MoE** (`qwen3_vl`, `qwen3_vl_moe`) | Conv3d, 2D RoPE, no `post_norm`, fused QKV, `linear_fc1`/`linear_fc2` | `qwen_spatial_merger` (`visual.merger.norm` + `linear_fc1`/`linear_fc2`) | `token_concat`, `M-RoPE`, QK-Norm, dense or 128-expert stacked 3D MoE | Full | `qwen3_vl_moe.json` |
| **Qwen 3.5 0.8B** (`qwen3_5`) | Conv3d | `qwen_spatial_merger` | 18 Gated DeltaNet and 6 gated GQA layers | Dense MLP, M-RoPE | `qwen35_08b.json` |
| **Qwen 4 35B-A3B and FP8** (`qwen4_moe`) | Conv3d | `qwen_spatial_merger` | 30 Gated DeltaNet and 10 indexed attention layers | MoE with shared expert, grouped hyper-connections, bigram and trigram table on Text 1 | `qwen4_35b_a3b.json` |
| **Gemma 3** (`gemma3`) | SigLIP-style Conv2d, no `[CLS]` | `gemma3_avg_pool_proj` (`AvgPool2d` -> `mm_soft_emb_norm` -> Linear projection to `mm_tokens_per_image=256`) | `token_concat` with **`prefix_bidirectional` image mask**, text `sandwich` 4-norm + hybrid `sliding_window_pattern=6` + QK-Norm | Full | `gemma3_4b.json`, `unsloth_gemma-3-4b-it.json` |
| **Llama-3.2-Vision / Mllama** (`mllama`) | `mllama_vision_model`: Conv2d, `[CLS]`, `gated_tile_learned` positional embed, `num_global_layers` global + local blocks | `linear` multi-layer intermediate feature projection | **`cross_attention`** (`cross_attention_layers`, `cross_gate` scalars counted once during fusion, horizontal Cross-Attn Bus) | Full | `llama3_2_11b_vision.json` |
| **Mistral3 / Pixtral** (`mistral3`, `pixtral`) | `pixtral` Conv2d, 2D RoPE, SwiGLU, RMSNorm | `pixtral_patch_merger` (`norm` + `merging_layer` + `linear_1` + `linear_2`, `2x2`) | `token_concat`, Mistral GQA + optional sliding window | Full (0/585 unmapped on `Mistral-Small-3.1-24B`) | `pixtral_12b.json` |
| **LLaVA-1.5 / LLaVA-NeXT / OneVision** (`llava`, `llava_next`) | CLIP / SigLIP | `mlp2x_gelu` (`multi_modal_projector.linear_1`/`linear_2`) or `linear` | `token_concat`, Llama/Qwen text backbone (supports HF `diff_dict` defaults) | Full | `llava_1_5_7b.json`, `llava-hf_llava-1.5-7b-hf.json` |
| **PaliGemma** (`paligemma`) | SigLIP | `linear` | `token_concat` (`image_token_bidirectional: true` -> prefix bidirectional mask) | Full | `mapping.test.ts` |
| **InternVL 2 / 2.5** (`internvl_chat`, `internvl`) | InternViT | `pixel_unshuffle_mlp` (`downsample_ratio`, `mlp1.0/1/3`) | `token_concat`, `llm_config` / `text_config` unwrapping | Spec + Projector full; InternLM `wqkv` keys partial | `internvl2_5_8b.json` |

---

## 6. Modular Multi-Layer Engine (`frontend/src/modular/`)

Rather than duplicating 2D/3D renderers per Hugging Face repository, Skemora compiles checkpoints across all **18 domain families** and **268 subfamilies** (see [MODEL_SUPPORT_UNION_ROADMAP.md](MODEL_SUPPORT_UNION_ROADMAP.md) and [ARCHITECTURE_MIGRATION.md](ARCHITECTURE_MIGRATION.md)):

1. **Level 0 — 24 Primitives & 14 Vertical `BlockPlugin`s (`modular/primitives/`, `modular/blocks/`):** Reusable neural mechanisms owning detection, Preset 1/2/3 nodes, choreography, and lazy `atlas3d.ts` bindings.
2. **Level 1 — 10 Archetypes & 5 Layout Solvers (`modular/archetypes/`, `modular/solvers/`):** Macro topology skeletons (`decoder_llm`, `hybrid_ssm`, `encoder_only`, `encoder_decoder`, `vlm_dual_tower`, `vision_backbone`, `diffusion_dit`, `diffusion_unet`, `audio_cascade`, `composable_domain`) rendered by `spine`, `cycle`, `dual_column`, `multi_branch`, and `hourglass` solvers.
3. **Level 2 — 268 Lazy Subfamilies (`modular/subfamilies/<domain>/subfamilies.ts`):** Declarative recipes tested end-to-end by `all-268-subfamilies.test.ts` and `scripts/test_detailed_subfamilies.py --all`.
4. **Level 3 — 9 Sparse Flagship Showcases (`modular/custom/showcases/`):** High-signal editorial polish and non-weight mechanics (`deepseek-v3`, `qwen2-5-1-5b`, `qwen2-5-vl-7b`, `qwen3-30b-a3b`, `gemma-3-4b-it`, `smollm2-1-7b`, `flux-1-dev`, `sdxl-base-1-0`, `chattts`).

Remaining explicit scope boundaries:

1. **Unified Error Reporting:** Every model exposes a single **`Report Error`** button in the workspace toolbar and tour header opening a pre-filled issue modal (`CustomModelRequestModal.tsx`). Unavailable or gated checkpoints show `Architecture Unavailable` with **`Retry`** and **`Request Architecture`** (`Request for a Subfamily` template).
2. **Router Auxiliary Biases & Custom Offsets:** Tensors like `mlp.gate.e_score_correction_bias` (MiniCPM5) or `self_attn.softmax_offset` map to `unknown` (`<0.2%` of weights; they do not distort main parameter verification).
3. **Specialized Sparse Sublayers on DeepSeek/Qwen4:** Qwen 4 maps indexer, hyper-connection, n-gram, and multi-token prediction weights by name; sparse attention token selection is visualized by configured budget rather than live inference weights.
4. **Proprietary Binary Formats & Gated Repos:** Closed formats (`CoreML`, `CTranslate2`, `ultralytics`) without HF configs/SafeTensors, custom `auto_map` repos, or gated repos without access surface explicit unavailability states rather than guessing shapes.
5. **Trait Parity:** `frontend/src/engine/families/traits.json` is enforced 1:1 against `backend/app/engine/spec.py` and `topology.py` by `backend/tests/test_family_traits_sync.py`.

---

## 7. How to Add or Request a New Architecture

### Requesting an Architecture (GitHub Issue)
Use the **Request for a Subfamily** template and include:
1. Public ungated Hugging Face repo ID (`org/model-name`), `model_type`, and `architectures` (or `_class_name`).
2. Modality/domain and distinctive primitives (attention mask, QK-norm, norm mode, RoPE/M-RoPE, MoE routing, projector, hybrid cycle).
3. Sample `model.safetensors.index.json` key patterns if names differ from standard `model.layers.{i}.*` / `visual.*`.

### Implementing an Architecture
See step-by-step recipes in [ADDING_ARCHITECTURES.md](ADDING_ARCHITECTURES.md) and [ADDING_CURATED_MODELS.md](ADDING_CURATED_MODELS.md):
1. **Family alias / parser rules:** Add a declarative plugin under `frontend/src/engine/families/` (`registerArchFamily`, including `tensorRules`), update `traits.json`, and mirror in `backend/app/engine/spec.py` and `backend/app/graph/mapping.py`.
2. **Subfamily or composition:** Add a recipe under `frontend/src/modular/subfamilies/<domain>/subfamilies.ts` or compose via `defineArchitecture()` under `frontend/src/modular/grammar/`.
3. **New mechanism:** Add a self-contained vertical folder under `frontend/src/modular/blocks/<name>/` (`detect`, `build2d`, `choreography`, `atlas3d`, `index`).
4. **Fixtures & verification:** Add a stripped config fixture under `backend/tests/fixtures/` (and/or `atlas/__fixtures__/`), add Vitest + Pytest parity tests, run `npm run check:all`, and update this matrix.
