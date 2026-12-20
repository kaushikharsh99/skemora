# Skemora — Unified Architecture Taxonomy & Priority Support Roadmap

> **Purpose:** Deduplicated union of:
> 1. The **Transformers `5.27.1` & Diffusers `0.43.0` empirical audit** (`849` Transformers `model_type`s and `343` Diffusers pipelines / `~160` model classes),
> 2. The **Expanded Domain & General-ML Architecture Taxonomy** (`17` neural domain families + optional `classical_ml`), and
> 3. The baseline **65-subfamily checklist** already audited in [MODEL_SUPPORT_CHECKLIST.md](MODEL_SUPPORT_CHECKLIST.md).
>
> Organized into **Priority Tiers (`P0` infrastructure + `P1` through `P6` from most widespread real-world usage down to specialized/research architectures)** with cross-cutting metadata axes kept cleanly separate from architectural subfamilies. For the verified `1,203`-repo / `463`-architecture-key Hugging Face union catalog backed by the modular **18-family -> 268-subfamily (`frontend/src/modular/subfamilies/*/subfamilies.ts`) -> vertical `BlockPlugin`s & sparse showcases (`frontend/src/modular/custom/showcases/`)** engine, see [MODEL_SUPPORT_UNION_ROADMAP.md](MODEL_SUPPORT_UNION_ROADMAP.md).

---

## Support Legend

| Marker | Meaning |
| :---: | --- |
| `[x]` | **Supported Baseline** — Explicitly parsed in `spec.ts` + `spec.py`, rendered in 2D/3D Atlas + Live Explanation, and verified against SafeTensors headers (header-only `Range`/`File.slice`; zero weights loaded). |
| `[~]` | **Partial / Alias / Header-Only Fallback** — Partially modeled via generic config extraction, parent subconfig heuristic, or inspectable via `inspection_mode.structural_checkpoint_tree` (`model_index.json` / SafeTensors headers), but missing dedicated subfamily topology or full explainer steps. |
| `[ ]` | **Planned** — Catalogued from Transformers `5.27.1`, Diffusers `0.43.0`, or research literature; not yet semantically implemented. |
| `[OPT]` | **Optional Scope** — Classical non-neural ML algorithms; implement only if Skemora expands beyond neural checkpoints. |

---

## 0. Architectural Taxonomy Principles & MD Improvements Applied

1. **Three Architectural Levels Only:**
   - **Level 1 — Family (`17` neural domains + `1` optional `classical_ml`):** Primary data/problem domain (`text`, `vision`, `video`, `audio`, `multimodal`, `spatial_3d`, `time_series`, `graph`, `tabular`, `recommendation`, `science_physics`, `bio_omics`, `robotics_control`, `world_models`, `geospatial`, `medical`, `biosignal`, plus optional `classical_ml`).
   - **Level 2 — Subfamily:** Reusable computational topology / dataflow template driving `ArchitectureIR`, 2D layout, 3D Atlas, and `Watch Live Explanation`.
   - **Level 3 — Showcases & Declarative Grammar:** Sparse flagship overrides under `frontend/src/modular/custom/showcases/` and declarative recipes under `frontend/src/modular/grammar/`.
2. **Cross-Cutting Axes Are Metadata, Not Families:**
   - **Generative Paradigms:** `generative.autoregressive`, `generative.gan`, `generative.vae`, `generative.vq_latent`, `generative.diffusion_score`, `generative.discrete_diffusion`, `generative.flow_matching` *(distinct from normalizing flows)*, `generative.normalizing_flow`, `generative.energy_based`, `generative.consistency`, `generative.adversarial_distillation`, `generative.latent_world_model`.
   - **Inspection Modes (`structural` moved out of families):** `semantic_full`, `semantic_partial`, `inspection_mode.structural_checkpoint_tree` (bounded header-only SafeTensors hierarchy traversal), `metadata_only`, `blocked_auth`, `unsupported_format`.
   - **Training Objectives (`14`):** `causal_next_token`, `masked_token_prediction`, `span_corruption`, `contrastive_alignment`, `masked_reconstruction`, `joint_embedding_prediction`, `self_distillation`, `reconstruction`, `metric_learning`, `preference_optimization`, `reinforcement_learning`, `imitation_learning`, `physics_residual`, `next_event_prediction`.
   - **Reusable Component & Task-Head Graph:** Projectors, resamplers, KV/state caches, MoE routers, LoRA/ControlNet adapters, codecs, renderers, and task heads (`classification`, `detection`, `segmentation`, `depth`, `asr_ctc`, `asr_transducer`, `vocoder`, `forecast_distribution`, `action_sequence`, etc.) attach as composable nodes inside `ArchitectureIR` rather than exploding into redundant families.
3. **Domain Splits Applied:**
   - Dedicated **`time_series`** family (re-homing `Chronos-2` / `Chronos-Bolt` with deprecated compatibility aliases from `text.*`).
   - Dedicated **`video`** and **`spatial_3d`** families separated from generic image/diffusion labels.
   - Dedicated **`graph`**, **`tabular`**, **`recommendation`**, **`science_physics`**, **`bio_omics`**, **`robotics_control`**, **`world_models`**, **`geospatial`**, **`medical`**, and **`biosignal`** domains.
   - **Diffusion as Paradigm + Diffusers Pipeline Registry:** Image/video/audio/3D/protein diffusion architectures live in their domain families with `generative.diffusion_score` / `generative.flow_matching` tags, instead of one overloaded `diffusion` modality.
4. **Granular Support States & Acceptance Gate:** Every subfamily tracks `metadata_detected`, `config_parsed`, `tensor_mapping_verified`, `architecture_ir_built`, `diagram_rendered`, `3d_atlas_rendered`, `live_explanation_rendered`, and `roundtrip_or_fixture_tested` before upgrading from `[~]` / `[ ]` to `[x]`.

---

## Priority 0 (`P0`) — Core Engine, Parser & IR Infrastructure Upgrades

Must land alongside or ahead of expanding new subfamilies so one change unlocks hundreds of Hugging Face checkpoints simultaneously:

- [x] **P0.1 Three-Level Registry (`(family, subfamily, arch_plugin)`) + Cross-Cutting Tags:** Store domain family, computational subfamily, generation paradigm, objective, task head, and inspection mode separately in TypeScript (`frontend/src/engine/spec.ts`, `frontend/src/engine/domains/`) and Python (`backend/app/engine/spec.py`, `backend/app/engine/domains.py`).
- [x] **P0.2 Unified Graph IR (`BlockGraphIR`):** Consolidated into `BlockGraphIR` (`frontend/src/modular/graph/`), `frontend/src/engine/domains/composableRenderer.ts`, and `frontend/src/visualization/diagram/atlas/composableAtlas.ts` to support typed multi-component DAG topologies across 2D, 3D Atlas, and Watch Live Explanation.
- [x] **P0.3 Per-Layer Heterogeneous Schedules in IR:** Extracts `layer_types`, `mlp_layer_types`, `num_attention_heads_per_layer`, `num_key_value_heads_per_layer`, `mtp_layer_types`, and `per_layer_config` into `PerLayerSchedule` (`TS` & `Python`).
- [x] **P0.4 Composite Wrapper Recursion:** Recursively unwraps nested configs for `encoder-decoder`, `vision-encoder-decoder`, `speech-encoder-decoder`, `vision-text-dual-encoder`, `rag`, and `bert-generation`.
- [x] **P0.5 Collapse Sub-Config Types Automatically:** Collapses `*_text_model`, `*_vision_model`, `*_encoder`, `*_decoder` suffixes through `collapseSubConfigModelType` / `collapse_subconfig_model_type` so sub-configs resolve cleanly via their parent family.
- [x] **P0.6 Non-Transformers `library_name` Manifest Routers:** Detects `sentence-transformers` (`modules.json`), `open_clip`, `peft` (`adapter_config.json`), `timm`, `diffusers` (`model_index.json` `_class_name`), `nemo`, `speechbrain`, `espnet`, `pyannote`, `ultralytics`, and classical ML frameworks.
- [x] **P0.7 `architectures[0]` Task-Head Classifier & Quantization / `auto_map` Classifier:** Infers `head.*` topology (`ForSequenceClassification`, rerankers, `ForTokenClassification`, `ForQuestionAnswering`, `ForCTC`, `ForObjectDetection`, `ForInstanceSegmentation`, `ForSemanticSegmentation`, `ForDepthEstimation`, `ForProteinFolding`) and classifies `quantization_config` (GPTQ, AWQ, FP8, MXFP4, bitsandbytes, compressed-tensors) plus explicit `auto_map` (`requiresTrustRemoteCode`).

---

## Priority 1 (`P1`) — Flagship High-Frequency Foundation Models (`22` Subfamilies)

Most downloaded open-weight LLMs, encoders, standard Vision backbones, and everyday VLMs on Hugging Face (`Transformers` core + top download tier).

| Status | Subfamily ID | Family | Computational Topology & Key Primitives | HF `model_type` / Representative Models | Notes / Infrastructure Dependency |
| :---: | --- | --- | --- | --- | --- |
| `[x]` | `text.causal_dense_llm` | `text` | Causal MHA/GQA/MQA, RoPE/NoPE/ALiBi/learned, Pre/Post/Sandwich norm, dense/SwiGLU MLP | **Core:** `llama`, `qwen2`, `qwen3`, `gemma2`, `gemma3_text`, `olmo2/3`, `smollm3`, `mistral`, `phi3/4`, `bloom`, `gpt2`, `opt` · **Pending alias batch (36):** `gpt_neo`, `gpt_neox_japanese`, `gpt_bigcode`, `openai-gpt`, `ctrl`, `xglm`, `mpt`, `persimmon`, `stablelm`, `starcoder2`, `biogpt`, `gpt-sw3`, `cpmant`, `glm4`, `arcee`, `cohere2`, `helium`, `internlm3`, `exaone`, `exaone4`, `ernie4_5`, `hunyuan_v1_dense`, `seed_oss`, `apertus`, `ministral`, `ministral3`, `jais2`, `iquestcoder`, `vaultgemma`, `gemma3n_text`, `cwm`, `nanochat`, `granite_swa`, `solar_open`, `youtu` | Existing `[x]`; alias batch needs only config keys + regex rules |
| `[x]` | `text.causal_parallel_block` | `text` | Parallel attention + MLP residual block (`Attn(Norm(x)) + MLP(Norm(x))`) | `falcon`, `gpt_neox`, `gptj`, `codegen`, `phi`, `cohere` | Full TS & Python parity |
| `[x]` | `text.causal_moe` | `text` | Sparse top-k routed MoE (`experts.*` 3D or indexed) + shared experts + dense prefix | **Core:** `qwen3_moe`, `mixtral`, `glm4_moe`, `gpt_oss`, `minicpm5_moe`, `dbrx`, `arctic` · **Pending alias batch (27):** `qwen2_moe`, `olmoe`, `flex_olmo`, `granitemoe`, `granitemoeshared`, `phimoe`, `ernie4_5_moe`, `hunyuan_v1_moe`, `hy_v3`, `hy_v4`, `dots1`, `exaone_moe`, `minimax_m2`, `longcat_flash`, `mimo_v2_flash`, `param2moe`, `glm4_moe_lite`, `step3p5`, `afmoe`, `laguna`, `ergo`, `flint`, `kolibri1`, `mellum`, `zaya`, `cohere2_moe`, `doge` | Some aliases (`laguna`, `mellum`, `ergo`) benefit from P0.3 per-layer schedule |
| `[x]` | `text.causal_mla` | `text` | Multi-Head Latent Attention (`kv_lora_rank`, `q_lora_rank`, decoupled `qk_rope_head_dim`) + MoE | **Core:** `deepseek_v2`, `deepseek_v3` · **Pending alias batch (4):** `minicpm3`, `sarvam_mla`, `axk1`, `youtu` | Full parity incl. FP8 `weight_scale_inv` |
| `[x]` | `text.encoder_only_postln` | `text` | Bidirectional Post-LN MHA, learned/relative pos, pooler/MLM/classifier heads | `bert`, `roberta`, `xlm-roberta`, `deberta`, `deberta-v2`, `mpnet`, `distilbert`, `albert`, `electra`, `ernie`, `camembert` | Batch B full parity |
| `[x]` | `text.encoder_only_rope` | `text` | Bidirectional Pre/Post-LN RoPE encoders, local+global alternating window, gated `Wqkv` MLP | **Core:** `modernbert`, `nomic_bert`, `gte` · **Pending alias batch (12):** `eurobert`, `ultrabert`, `modernbert-decoder`, `jina_embeddings_v3`, `embedding_gemma2`, `roberta-prelayernorm`, `megatron-bert`, `rembert`, `flaubert`, `roc_bert`, `splinter`, `data2vec-text` | Batch B core complete; aliases reuse `encoders.ts` |
| `[x]` | `text.encoder_decoder` | `text` | Dual-stack Bidirectional Encoder -> Cross-Attention Bridge -> Causal Decoder | **Core:** `t5`, `mt5`, `umt5`, `bart`, `mbart` · **Pending alias batch (15):** `pegasus`, `pegasus_x`, `bigbird_pegasus`, `led`, `longt5`, `prophetnet`, `plbart`, `mvp`, `blenderbot`, `blenderbot-small`, `marian`, `m2m_100`, `fsmt`, `bert-generation`, `seamless_m4t_v2` | Batch C core complete; `led`/`longt5` add local+global encoder attention |
| `[x]` | `text.sparse_indexer_llm` | `text` | Sparse top-k token indexer attention + Hyper-Connections (`hc_mult`) | `deepseek_v32`, `deepseek_v4` (`qwen4_moe` `indexBudget`) | Full parity |
| `[x]` | `text.hybrid_linear_attention` | `text` | Interleaved Gated DeltaNet / GLA / RetNet linear attention + periodic full causal GQA | `qwen3_5`, `qwen4_moe`, `qwen3_next`, `kimi_linear`, `olmo_hybrid`, `lara_mini` | Batch 1 complete |
| `[x]` | `vision.isotropic_vit` | `vision` | Uniform patch Transformer + `[CLS]`/registers + LayerScale + learned/2D-RoPE pos + classifier/pooler | **Core:** `vit`, `clip_vision_model`, `dinov2`, `pixtral`, `intern_vit_6b` · **Aliases:** `deit`, `vit_msn`, `data2vec-vision` | Full parity |
| `[x]` | `vision.siglip_naflex_pooler` | `vision` | `[CLS]`-free Conv2d or linear NaFlex patch embed + Multihead Attention Pooling (`MAP`) | `siglip`, `siglip2`, `siglip_vision_model`, `siglip2_vision_model` | Full parity |
| `[x]` | `vision.hierarchical_transformer` | `vision` | Multi-stage spatial pyramid with shifted windows / focal / dual-attention downsampling | **Core:** `swinv2`, `davit` · **Aliases (7):** `swin`, `pvt`, `pvt_v2`, `dinat`, `focalnet`, `hiera`, `coatnet` | Batch 1 complete |
| `[x]` | `vision.windowed_plus_global_vit` | `vision` | Dense ViT interleaving local window attention with periodic global attention | `mllama_vision_model`, `qwen_vl` vision, `vitdet`, `sam_vit_backbone` | Batch 1 complete |
| `[x]` | `vision.modern_cnn` | `vision` | Patch-stem large-kernel depthwise ConvNet + inverted bottleneck + GRN/LayerNorm | `convnext`, `convnextv2`, `internimage`, `swiftformer`, `poolformer` | Batch 1 composable 2D/3D/Explainer |
| `[x]` | `vision.residual_cnn` | `vision` | Multi-stage Conv2d+BN residual stages with bottleneck & identity/projection shortcuts | `resnet`, `resnext`, `bit`, `regnet`, `hgnet_v2`, `rt_detr_resnet`, `timm_backbone` | Batch 1 composable 2D/3D/Explainer |
| `[x]` | `vision.mobile_inverted_cnn` | `vision` | Depthwise separable convolutions + inverted linear bottleneck + SE blocks | `mobilenet_v1`, `mobilenet_v2`, `mobilenet_v3`, `mobilenet_v4`, `efficientnet`, `efficientnetv2`, `levit`, `cvt`, `mobilevit`, `mobilevitv2` | Batch 1 composable 2D/3D/Explainer |
| `[x]` | `multimodal.token_fusion_mlp` | `multimodal` | Vision encoder -> Linear / 2x-MLP / AvgPool projector -> `<image>` concat -> Causal LLM | **Core:** `llava`, `llava_next`, `paligemma`, `gemma3` · **Shared VLM aliases:** `smolvlm`, `idefics2`, `idefics3`, `aya_vision`, `cohere2_vision`, `granite4_vision`, `granite_docling`, `shieldgemma2`, `vipllava`, `llava_next_video`, `llava_onevision1_5` | Batch 1 aliases complete |
| `[x]` | `multimodal.spatial_merger_vlm` | `multimodal` | Dynamic-resolution Conv3d/Conv2d vision tower -> `2x2` Spatial Merger / Pixel-Unshuffle -> M-RoPE/MoE/DeltaNet LLM | **Core:** `qwen2_vl`, `qwen2_5_vl`, `qwen3_vl*`, `qwen3_5*`, `qwen4_moe`, `mistral3`, `internvl*` · **Aliases (26):** `aria`, `deepseek_vl`, `fast_vlm`, `glm4v`, `glm4v_moe`, `glm46v`, `glm_ocr`, `hunyuan_vl`, `hy_v4_vl`, `hyperclovax_vision_v2`, `kimi_k25`, `lfm2_vl`, `lfm3_vl`, `minicpmv4_6`, `minicpmv4_7`, `minimax_m3_vl`, `molmo2`, `molmo3`, `ovis2`, `ovis2_5`, `paddleocr_vl`, `perception_lm`, `qianfan_ocr`, `step3p5_vision`, `step3p7`, `video_llama_3`, `ernie4_5_vl_moe`, `exaone4_5`, `glm5_next` | Batch 1 aliases complete |
| `[x]` | `multimodal.cross_attention_vlm` | `multimodal` | Vision side tower -> feature projection -> gated decoder cross-attention layers | `mllama` (`Llama-3.2-Vision`), `flamingo`, `idefics` | Full parity |
| `[x]` | `multimodal.dual_contrastive` | `multimodal` | Symmetric dual encoders (`Image` / `Audio` tower + `Text` tower) projecting to shared cosine space | `clip`, `siglip`, `siglip2`, `clap`, `align`, `open_clip`, `metaclip`, `imagebind` | Batch 1 dual-tower complete |
| `[x]` | `multimodal.early_fusion_moe_vlm` | `multimodal` | Tokenized visual & text streams fused early inside one shared chunked-attention + MoE backbone | `llama4` (`Llama4ForConditionalGeneration`) | Batch 1 complete |
| `[x]` | `time_series.encoder_forecaster` | `time_series` | Time-series patch/value encoder (`Chronos2Model`, `Moirai`) moved cleanly to `time_series` | `chronos-2`, `moirai` | Batch 1 complete |

---

## Priority 2 (`P2`) — Major Multimodal, Audio/ASR/TTS & Image/Video Diffusion Pipelines (`26` Subfamilies)

High-volume Hugging Face modalities lacking dedicated diagrams today: Whisper/Wav2Vec2/TTS audio pipelines, FLUX/SDXL/Wan/LTX Diffusers pipelines, Document VLMs, and Omni models.

| Status | Subfamily ID | Family | Computational Topology & Key Primitives | HF `model_type` / Diffusers Classes | Notes / Scope |
| :---: | --- | --- | --- | --- | --- |
| `[x]` | `multimodal.vision_encoder_decoder` | `multimodal` | Vision Encoder -> Optional Projection -> Bidirectional Encoder or Cross-Attn Decoder | `florence2`, `donut`, `trocr`, `nougat`, `pix2struct`, `got_ocr2`, `VisionEncoderDecoderModel` | Batch 1 complete |
| `[x]` | `multimodal.audio_language_model` | `multimodal` | Audio encoder/codec stem -> Projector/Adapter -> Causal LLM | `qwen2_audio`, `voxtral`, `granite_speech`, `audioflamingo3`, `musicflamingo`, `phi4_multimodal`, `kyutai_speech_to_text`, `glmasr`, `qwen3_asr` | Batch 1 complete |
| `[x]` | `multimodal.thinker_talker_omni` | `multimodal` | Dual Thinker LLM + Talker stream + speech decoder (`token2wav`, BigVGAN, DiT) | `qwen2_5_omni`, `qwen3_omni_moe`, `nemotron_h_omni`, `cosmos3_omni`, `muse_spark` | Batch 1 complete |
| `[x]` | `multimodal.unified_any_to_any` | `multimodal` | Native discrete/hybrid Text + Vision + Audio tokenization in one multimodal backbone | `gemma4`, `chameleon`, `janus`, `emu3` | Batch 1 complete |
| `[x]` | `multimodal.multi_vision_backbone` | `multimodal` | Dual/hybrid vision encoders (e.g., CLIP-L + SAM-ViT-B or ConvNeXt + ViT) feeding one LLM | `unlimited_ocr` (`unlimited_ocr_sam_vision_model`), `deepseek_vl_hybrid`, `deepseek_ocr2`, `deepseek_vl_v2`, `eagle`, `cambrian` | Batch 1 complete (`Unlimited-OCR` unblocked) |
| `[x]` | `multimodal.layout_aware_document` | `multimodal` | Text tokens + visual patch embeddings + 2D bounding-box coordinate embeddings *(alias `multimodal.document_layout`)* | `layoutlm`, `layoutlmv2`, `layoutlmv3`, `layoutxlm`, `lilt`, `markuplm`, `bros`, `udop`, `docformer` | Batch 1 complete |
| `[x]` | `multimodal.qformer_bridge` | `multimodal` | Learnable query embeddings cross-attending into frozen vision encoder before LLM | `blip-2`, `instructblip`, `instructblipvideo` | Batch 1 complete |
| `[x]` | `multimodal.perceiver_resampler` | `multimodal` | Variable-length modality sequence compressed via cross-attention into fixed latent array | `perceiver`, `idefics2` (resampler), `flamingo` | Batch 1 complete |
| `[x]` | `audio.asr_seq2seq` | `audio` | Log-Mel spectrogram -> 2×Conv1d subsampling -> Audio Encoder -> Cross-Attn Text Decoder | `whisper`, `whisper-large-v3-turbo`, `moonshine`, `seamless_m4t`, `speech_to_text` | Batch 1 complete |
| `[x]` | `audio.waveform_ssl_encoder` | `audio` | Multi-layer Conv1d waveform feature extractor -> Relative Conv/Transformer Encoder (+ CTC head) | `wav2vec2`, `wavlm`, `hubert`, `sew`, `sew-d`, `unispeech`, `unispeech-sat`, `data2vec-audio`, `wav2vec2-bert`, `wav2vec2-conformer`, `clvp` | Batch 1 complete |
| `[x]` | `audio.conformer_transducer` | `audio` | FastConformer (Conv Subsampling + Macaron FFN + MHSA + Depthwise Conv) -> CTC / RNN-T / TDT Joint | `parakeet_ctc`, `parakeet_rnnt`, `parakeet_tdt`, `lasr_ctc`, `nemotron_asr_streaming`, `omniasr`, `cohere_asr`, `moonshine_streaming`, `fun_asr_nano` | Batch 1 complete |
| `[x]` | `audio.fastconformer_aed` | `audio` | FastConformer encoder coupled with autoregressive Transformer text decoder | `canary` (`CanaryForConditionalGeneration`) | Batch 1 complete |
| `[x]` | `audio.mel_patch_encoder` | `audio` | Log-Mel -> 2D ViT/HTSAT spectrogram patch Transformer for audio classification/embedding | `audio-spectrogram-transformer` (`ast`), `beats`, `htsat` (`clap` audio tower) | Batch 1 complete |
| `[x]` | `audio.neural_codec_rvq_fsq` | `audio` | Streaming Conv1d/SEANet encoder -> RVQ or FSQ (`quantization_levels`) discrete quantizer -> ConvTranspose decoder | `mimi`, `encodec`, `dac`, `snac`, `xcodec`, `xcodec2`, `neucodec`, `liquid_codec`, `wavtokenizer` | Batch 1 complete |
| `[x]` | `audio.ar_codec_tts_music` | `audio` | Autoregressive single/multi-stream Transformer predicting discrete codec tokens (TTS / music; target split includes `audio.neural_codec_language_model`) | `qwen3_tts`, `omnivoice`, `musicgen`, `musicgen_melody`, `audiogen`, `audiolm`, `valle`, `bark`, `parler_tts`, `fish_speech`, `chatterbox` | Batch 1 complete |
| `[x]` | `audio.conversational_speech_ar` | `audio` | Backbone sequence Transformer + depth decoder modeling hierarchical multi-codebook speech tokens | `csm`, `dia`, `higgs_audio_v2`, `moshi_depth`, `gradium_phonon_tts` | Batch 1 complete |
| `[x]` | `audio.flow_diffusion_tts` | `audio` | Flow Matching DiT / ConvNeXt or Mel-diffusion predicting acoustic latents -> vocoder | `f5_tts`, `e2_tts`, `matcha_tts`, `cosyvoice`, `xtts`, `vibevoice`, `pocket_tts` | Batch 1 complete |
| `[x]` | `audio.neural_vocoder` | `audio` | Multi-period/multi-scale ConvTranspose + dilated ResBlocks or iSTFT Fourier synthesis -> waveform | `hifigan`, `bigvgan`, `vocos`, `istftnet`, `styletts2` (`Kokoro-82M`), `speecht5_hifigan` | Batch 1 complete |
| `[x]` | `vision.diffusion_latent_unet` | `vision` | `generative.diffusion_score`: Text encoders -> Timestep+Cross-Attn 2D U-Net -> KL-VAE | `UNet2DConditionModel` (SD 1.4/1.5, SD 2.1, SDXL, Kandinsky 2/3) | Batch 2 complete |
| `[x]` | `vision.diffusion_mmdit_flow_matching` | `vision` | `generative.flow_matching`: Dual/Triple Text Encoders -> Joint/Single-Stream MMDiT -> VAE | `FluxTransformer2DModel`, `Flux2*`, `SD3Transformer2DModel`, `AuraFlowTransformer2DModel`, `Chroma`, `HiDream`, `QwenImage`, `ZImage`, `OmniGen`, `Bria`, `GlmImage`, `LongCatImage`, `Ovis`, `Krea2`, `Ideogram4`, `ErnieImage`, `NucleusMoE`, `PRX`, `HunyuanImage` | Batch 2 complete |
| `[x]` | `vision.diffusion_class_dit` | `vision` | `generative.diffusion_score` / `flow`: AdaLN-Zero / Cross-Attn 2D DiT backbone -> VAE | `DiTTransformer2DModel`, `PixArtTransformer2DModel`, `HunyuanDiT2DModel`, `LuminaNextDiT2DModel`, `Lumina2`, `CogView3Plus`, `CogView4`, `Kandinsky5` | Batch 2 complete |
| `[x]` | `vision.diffusion_linear_attention_dit` | `vision` | Linear/O(N) attention DiT + deep compression autoencoder (`DC-AE`) | `SanaTransformer2DModel`, `SanaVideo*`, `AutoencoderDC` | Batch 2 complete |
| `[x]` | `video.diffusion_dit_flow_generation` | `video` | `generative.flow_matching`: Text(+Img) -> Causal 3D Video VAE -> 3D-RoPE Spatio-Temporal DiT (+ Audio) | `WanTransformer3DModel` (VACE/SkyReelsV2), `LTXVideoTransformer3DModel` (`LTX-2.5`), `CogVideoXTransformer3DModel`, `HunyuanVideo*`, `MochiTransformer3DModel`, `CosmosTransformer3D`, `Allegro`, `Latte`, `EasyAnimate`, `ConsisID`, `Helios`, `Motif`, `PAN2`, `ChronoEdit`, `AnyFlow` | Batch 2 complete |
| `[x]` | `video.diffusion_unet_temporal` | `video` | 3D/Spatio-Temporal U-Net with inserted motion modules (`MotionAdapter`) -> VAE | `UNet3DConditionModel`, `UNetSpatioTemporalConditionModel` (SVD), `UNetMotionModel` + `MotionAdapter`, `I2VGenXLUNet` | Batch 2 complete |
| `[x]` | `vision.diffusion_spatial_control_adapters` | `vision` | Zero-Conv parallel encoders, cross-attn image adapters, or IC-LoRAs injected into UNet/DiT | `ControlNetModel`, `ControlNetUnionModel`, `ControlNetXSAdapter`, `SparseControlNetModel`, `T2IAdapter`, `MultiAdapter`, `FluxControlNetModel`, `SD3ControlNetModel`, `ReduxImageEncoder` | Batch 2 complete |
| `[x]` | `vision.diffusion_vae_tokenizer` | `vision` | Spatial/Causal/Audio Autoencoders compressing pixels/waveforms/video into continuous/VQ latents | ~30 `AutoencoderKL*` classes (SD, Wan, LTX, Cosmos, Qwen-Image, Flux2, Mochi), `AutoencoderTiny`, `ConsistencyDecoderVAE`, `AutoencoderOobleck`, `VQModel` | Batch 2 complete |

---

## Priority 3 (`P3`) — Production Computer Vision, Video Understanding & Hybrid Sequence Models (`29` Subfamilies)

Broad computer vision tasks (`SAM`, `DETR`, `Mask2Former`, `DepthAnything`, `OCR`), video understanding (`TimeSformer`, `VideoMAE`, `V-JEPA`), and newly standardized Transformers `5.27.1` SSM / hybrid LLMs.

| Status | Subfamily ID | Family | Computational Topology & Key Primitives | HF `model_type` / Representative Models | Notes |
| :---: | --- | --- | --- | --- | --- |
| `[x]` | `vision.promptable_segmentation` | `vision` | High-res Image Encoder + Point/Box/Mask Prompt Encoder + Two-Way Mask Decoder (+ Video Memory) | `sam`, `sam_hq`, `sam2`, `sam2_video`, `edgetam`, `sam3`, `sam3_tracker`, `sam3_lite_text`, `sam3_video` | Batch 2 complete |
| `[x]` | `vision.object_detection_set` | `vision` | Backbone -> Multi-scale Transformer Encoder-Decoder with Object Queries -> BBox/Class heads | `detr`, `deformable_detr`, `conditional_detr`, `dab-detr`, `rt_detr`, `rt_detr_v2`, `d_fine`, `deimv2`, `lw_detr`, `rf_detr`, `table-transformer`, `yolos` | Batch 2 complete |
| `[x]` | `vision.open_vocab_detection` | `vision` | Dual Image+Text Encoders + Region-Text Alignment & Grounding Decoder *(alias `vision.open_vocabulary_detection`)* | `owlvit`, `owlv2`, `grounding-dino`, `mm-grounding-dino`, `omdet-turbo`, `groupvit`, `glip` | Batch 2 complete |
| `[x]` | `vision.dense_segmentation` | `vision` | Hierarchical backbone -> FPN / Multi-Scale Pixel Decoder -> Masked-Attn / MLP segmentation head | `mask2former`, `maskformer`, `oneformer`, `segformer`, `clipseg` | Batch 2 complete |
| `[x]` | `vision.encoder_only_mask_transformer` | `vision` | Plain ViT backbone doing panoptic/semantic segmentation via injected learnable query tokens | `eomt`, `eomt_dinov3` | Batch 2 complete |
| `[x]` | `vision.depth_estimation_and_dpt` | `vision` | ViT/DINOv2 backbone -> Multi-layer DPT reassemble & fusion convolutions -> Depth/Ray head | `dpt`, `depth_anything`, `depth_pro`, `chmv2` (`canopy height`) | Batch 2 complete |
| `[x]` | `vision.masked_image_reconstruction` | `vision` | Asymmetric Masked Patch Encoder + Lightweight Pixel/Token Decoder (`objective.masked_reconstruction`) | `vit_mae`, `beit` (`ijepa` moved cleanly to JEPA/World Models; `dinov3_vit`) | Batch 2 complete |
| `[x]` | `vision.multi_teacher_foundation` | `vision` | ViT/ConvNeXt distilled from multiple vision teachers with multi-head summary tokens | `radio`, `aimv2`, `mlcd`, `pixio`, `tipsv2`, `dinov3_convnext` | Batch 2 complete |
| `[x]` | `vision.ocr_pipeline_models` | `vision` | Lightweight Conv/HGNet/ViT document detection, line recognition, formula, table & unwarp stages | `pp_ocrv5_*`, `pp_ocrv6_*`, `pp_doclayout_v2-v4`, `pp_formulanet`, `pp_chart2table`, `slanet`, `slanext`, `uvdoc`, `pp_lcnet*` | Batch 2 complete |
| `[x]` | `vision.pose_keypoint` | `vision` | Vision/ViT/HRNet backbone (+ optional per-layer KV heads in Sapiens2) -> Heatmap / keypoint head | `vitpose`, `sapiens2`, `hrnet`, `rtmpose`, `openpose` | Batch 2 complete |
| `[x]` | `vision.keypoint_matching` | `vision` | Local keypoint detector/descriptor + intra/cross-image attentional GNN feature matcher *(alias `vision.image_matching`)* | `superpoint`, `superglue`, `lightglue`, `efficientloftr`, `loftr` | Batch 2 complete |
| `[x]` | `vision.image_restoration` | `vision` | Skip-connected U-Net / Transposed-Attn transformer for denoising, deblurring & alpha matting | `restormer`, `nafnet`, `swinir`, `vitmatte` | Batch 2 complete |
| `[x]` | `vision.super_resolution` | `vision` | Deep residual/window attention + Sub-pixel/PixelShuffle upsampling reconstruction head | `swin2sr`, `edsr`, `esrgan` | Batch 2 complete |
| `[x]` | `vision.image_tokenizer_vq` | `vision` | Discrete vector-quantized encoder/codebook/decoder (`VQGAN` / Pixel-AR) | `imagegpt`, `chameleon_vqgan`, `emu3_vqgan`, `janus_vqgan`, `glm_image_vqmodel`, `flava_image_codebook` | Batch 2 complete |
| `[x]` | `vision.in_context_segmentation` | `vision` | Visual prompt image+mask pair concatenated with target query in masked Transformer | `seggpt` | Batch 2 complete |
| `[x]` | `video.factorized_spatiotemporal_transformer` | `video` | Divided space attention and time attention blocks over spatio-temporal patches | `timesformer`, `vivit` (factorized) | Batch 2 complete |
| `[x]` | `video.joint_spatiotemporal_transformer` | `video` | Tubelet patch embed + joint 3D spatio-temporal attention blocks | `vivit`, `videoprism`, `videomt`, `xclip`, `tvp` | Batch 2 complete |
| `[x]` | `video.masked_video_pretraining` | `video` | High-ratio spatio-temporal tube masking encoder + lightweight reconstruction decoder | `videomae`, `videomae_v2`, `maskfeat` | Batch 2 complete |
| `[x]` | `video.cnn_3d` | `video` | 3D spatio-temporal convolutions & slow/fast temporal pathways | `C3D`, `I3D`, `R(2+1)D`, `SlowFast` | Batch 2 complete |
| `[x]` | `video.hierarchical_window_transformer` | `video` | Multi-stage 3D shifted-window attention or multiscale MViT pooling | `Video Swin`, `MViT`, `MViTv2` | Batch 2 complete |
| `[x]` | `video.streaming_memory` | `video` | Framewise encoder + rolling temporal memory bank + memory attention | `SAM 2 Video`, streaming video segmentation/tracking | Batch 3 complete |
| `[x]` | `text.pure_ssm_mamba` | `text` | Selective State Space scans (`A_log`, `D`, `dt_proj`, `conv1d`, `O(N)` linear scan, no attention) | `mamba`, `mamba2`, `falcon_mamba`, `striped_hyena` | Batch 3 complete |
| `[x]` | `text.hybrid_ssm_transformer` | `text` | Scheduled mix / parallel fusion of Transformer Attention + Mamba SSM + MoE layers | `jamba`, `zamba`, `zamba2`, `bamba`, `falcon_h1`, `nemotron_h`, `granitemoehybrid`, `bailing_hybrid` | Batch 3 complete |
| `[x]` | `text.linear_rnn_xlstm` | `text` | Constant-memory linear RNN / RG-LRU / matrix-memory recurrent sequence mixers | `rwkv`, `rwkv7`, `xlstm`, `recurrent_gemma` | Batch 3 complete |
| `[x]` | `text.causal_conv_hybrid` | `text` | Short gated 1D convolution token-mixers interleaved with causal GQA/MoE layers | `lfm2`, `lfm2_moe`, `lfm3` | Batch 3 complete |
| `[x]` | `text.efficient_attention_encoder` | `text` | Sparse, global+sliding window, random, LSH, Nystrom, or funnel sequence compression encoders | `longformer`, `big_bird`, `nystromformer`, `yoso`, `mra`, `reformer`, `funnel` | Batch 3 complete |
| `[x]` | `text.encoder_conv_mixers` | `text` | Grouped/span conv blocks, bottlenecks, char hashing, entity-aware self-attn, integer ops, or lang adapters | `convbert`, `squeezebert`, `mobilebert`, `canine`, `luke`, `ibert`, `xmod` | Batch 3 complete |
| `[x]` | `text.encoder_decoder_moe` | `text` | Sparse Mixture-of-Experts routed inside Encoder-Decoder seq2seq blocks | `switch_transformers`, `nllb-moe` | Batch 3 complete |
| `[x]` | `text.encoder_decoder_llm_adapted` | `text` | Pretrained causal decoder-only LLM adapted into bidirectional encoder + causal cross-attention decoder | `t5gemma`, `t5gemma2` | Batch 3 complete |

---

## Priority 4 (`P4`) — Audio/Diffusion Refinements + Time Series, Graph, Tabular & Recommendation (`50` Subfamilies)

High-impact structured-data families (`time_series`, `graph`, `tabular`, `recommendation`), plus specialized Diffusers/Audio components.

| Status | Subfamily ID | Family | Computational Topology & Key Primitives | Representative Models / HF `model_type` | Notes |
| :---: | --- | --- | --- | --- | --- |
| `[x]` | `time_series.seq2seq_forecaster` | `time_series` | Encoder-decoder or patched decoder-only forecasting over quantized bins or continuous patches | `ChronosBoltModelForForecasting` (`[x]` via `text`), `timesfm`, `timesfm2_5`, `lag_llama`, `ttm`, `timer` | Batch 3 complete |
| `[x]` | `time_series.patch_transformer_forecaster` | `time_series` | Overlapping/non-overlapping channel-independent patch tokens + Transformer encoder | `patchtst` | Batch 3 complete |
| `[x]` | `time_series.vanilla_probabilistic` | `time_series` | Lagged probabilistic Encoder-Decoder Transformer predicting Student-t/Normal parameters *(covers `time_series.probabilistic_forecaster`)* | `time_series_transformer`, probabilistic Transformers | Batch 3 complete |
| `[x]` | `time_series.informer_probsparse` | `time_series` | ProbSparse KL-divergence Top-u attention + self-attention distilling | `informer` | Batch 3 complete |
| `[x]` | `time_series.autoformer_decomp` | `time_series` | Moving-average trend/seasonal series decomposition + FFT autocorrelation blocks | `autoformer` | Batch 3 complete |
| `[x]` | `time_series.mlp_mixer_forecaster` | `time_series` | Backcast/forecast residual bases or linear time+channel MLP mixers | `patchtsmixer`, `nbeats`, `nhits`, `dlinear`, `tide` | Batch 3 complete |
| `[x]` | `time_series.inverted_transformer` | `time_series` | Variates/channels embedded as tokens with attention across channels | `iTransformer` | Batch 3 complete |
| `[x]` | `time_series.temporal_cnn` | `time_series` | Dilated causal 1D convolutions across multi-scale receptive fields | `TCN`, `WaveNet` forecasters | Batch 3 complete |
| `[x]` | `time_series.recurrent_forecaster` | `time_series` | Autoregressive LSTM/GRU state predicting probabilistic trajectories | `DeepAR`, LSTM forecasters | Batch 3 complete |
| `[x]` | `time_series.state_space_forecaster` | `time_series` | Structured/selective SSM sequence blocks over long horizons | `S4`, `DSS`, `Time-Mamba` | Batch 3 complete |
| `[x]` | `time_series.imputation_reconstruction` | `time_series` | Bidirectional masked reconstruction or conditional diffusion for missing observations | `SAITS`, `CSDI` | Batch 3 complete |
| `[x]` | `time_series.anomaly_detection` | `time_series` | Association-discrepancy / reconstruction residual scoring across windows | `Anomaly Transformer`, `TranAD`, `USAD` | Batch 3 complete |
| `[x]` | `time_series.event_point_process` | `time_series` | Irregular continuous-time intensity / hazard modeling over marked events | `Neural Hawkes Process`, `Transformer Hawkes` | Batch 3 complete |
| `[x]` | `time_series.spatiotemporal_graph` | `time_series` | Spatial graph convolutions + temporal CNN/GRU/attention blocks | `DCRNN`, `STGCN`, `Graph WaveNet`, `GMAN` | Batch 3 complete |
| `[x]` | `graph.message_passing_gnn` | `graph` | Generic edge-message -> neighborhood aggregation -> node update blocks | `MPNN` | Batch 4 complete |
| `[x]` | `graph.graph_convolution` | `graph` | Spectral/normalized adjacency neighborhood propagation | `GCN`, `ChebNet` | Batch 4 complete |
| `[x]` | `graph.graph_attention` | `graph` | Edge-masked multi-head self-attention over neighbor sets | `GAT`, `GATv2` | Batch 4 complete |
| `[x]` | `graph.inductive_neighborhood` | `graph` | Fixed-size neighbor sampling + mean/LSTM/pooling aggregator | `GraphSAGE` | Batch 4 complete |
| `[x]` | `graph.graph_isomorphism` | `graph` | Sum-aggregation + injective MLP layers (`(1 + eps)h + sum`) | `GIN`, `GINE` | Batch 4 complete |
| `[x]` | `graph.graph_transformer` | `graph` | Dense/sparse self-attention with shortest-path, centrality, and Laplacian encodings | `graphormer`, `GraphGPS`, `TokenGT` | Batch 4 complete |
| `[x]` | `graph.heterogeneous_gnn` | `graph` | Relation/node-type projection matrices, meta-path attention, and relational weights | `HAN`, `HGT`, `R-GCN` | Batch 4 complete |
| `[x]` | `graph.temporal_dynamic_gnn` | `graph` | Continuous-time interaction memory + graph attention over dynamic events | `TGN`, `TGAT`, `DyRep` | Batch 4 complete |
| `[x]` | `graph.geometric_equivariant_gnn` | `graph` | SE(3)/E(3)-equivariant coordinate/vector/spherical-harmonic message passing | `EGNN`, `SE(3)-Transformer`, `TFN` | Batch 4 complete |
| `[x]` | `graph.knowledge_graph_embedding` | `graph` | Head/relation/tail scoring transformations in vector/complex space | `TransE`, `RotatE`, `ComplEx` | Batch 4 complete |
| `[x]` | `graph.graph_autoencoder` | `graph` | GNN encoder -> latent edge inner-product adjacency decoder | `GAE`, `VGAE` | Batch 4 complete |
| `[x]` | `graph.graph_generation` | `graph` | Autoregressive/VAE/diffusion node+edge generation | `GraphRNN`, `GraphVAE`, graph diffusion | Batch 4 complete |
| `[x]` | `graph.hierarchical_graph_pooling` | `graph` | Learned soft cluster assignment / top-k coarsening across graph scales | `DiffPool`, `TopKPool`, `MinCutPool` | Batch 4 complete |
| `[x]` | `graph.hypergraph_network` | `graph` | Incidence matrix hyperedge->node->hyperedge message passing | `HyperGCN`, `HGNN` | Batch 4 complete |
| `[x]` | `tabular.feature_token_transformer` | `tabular` | Numerical/categorical column tokenizers + self-attention over features | `FT-Transformer`, `TabTransformer`, `SAINT` | Batch 4 complete |
| `[x]` | `tabular.row_column_pfn` | `tabular` | Alternating row-wise & column-wise in-context attention trained on synthetic priors | `TabPFN`, `TabPFN-v2`, `TabICL` | Batch 4 complete |
| `[x]` | `tabular.residual_mlp` | `tabular` | Feature embeddings/Periodic encodings + ResNet-like dense blocks | `Tabular ResNet`, `MLP-PLR` | Batch 4 complete |
| `[x]` | `tabular.sparse_attentive_decision` | `tabular` | Sequential sparsemax feature masks + gated split/decision steps | `TabNet` | Batch 4 complete |
| `[x]` | `tabular.deep_factorization` | `tabular` | Second/higher-order factorization machines + parallel deep MLP | `DeepFM`, `xDeepFM`, `AutoInt` | Batch 4 complete |
| `[x]` | `tabular.differentiable_tree` | `tabular` | Soft/entmax oblivious routing trees stacked across layers | `NODE` | Batch 4 complete |
| `[x]` | `tabular.self_supervised_pretraining` | `tabular` | Masked feature corruption & reconstruction / contrastive tabular pretraining | `VIME`, `SCARF` | Batch 4 complete |
| `[x]` | `tabular.generative_synthesis` | `tabular` | Mixed discrete-continuous conditional tabular generation (GAN/VAE/Diffusion) | `CTGAN`, `TVAE`, `TabDDPM` | Batch 4 complete |
| `[x]` | `recommendation.two_tower_retrieval` | `recommendation` | Independent User/Query tower + Item tower -> dot-product ANN retrieval | `YouTube DNN`, dual-encoder recommenders | Batch 4 complete |
| `[x]` | `recommendation.deep_cross_network` | `recommendation` | Explicit bounded-degree polynomial feature-cross layers + parallel/stacked MLP | `DCN`, `DCN-V2` | Batch 4 complete |
| `[x]` | `recommendation.sequential_transformer` | `recommendation` | Interaction-sequence causal/masked Transformer for next-item prediction | `SASRec`, `BERT4Rec`, `S3-Rec` | Batch 4 complete |
| `[x]` | `recommendation.cross_encoder_ranker` | `recommendation` | Joint user-context + item feature encoding -> relevance logit | Cross-encoder rerankers (`ForSequenceClassification`) | Batch 4 complete |
| `[x]` | `recommendation.multi_task_ranking` | `recommendation` | Multi-gate Mixture-of-Experts (`MMoE` / `PLE`) + per-target task towers | `MMoE`, `PLE` | Batch 4 complete |
| `[x]` | `recommendation.neural_interaction` | `recommendation` | Generalized matrix factorization + MLP feature interaction fusion | `NCF`, `NeuMF` | Batch 4 complete |
| `[x]` | `recommendation.session_rnn` | `recommendation` | Session click/item stream encoded via GRU with ranking loss | `GRU4Rec` | Batch 4 complete |
| `[x]` | `recommendation.graph_recommender` | `recommendation` | Light bipartite user-item graph propagation without heavy nonlinearity | `LightGCN`, `PinSage`, `NGCF` | Batch 4 complete |
| `[x]` | `recommendation.generative_recommendation` | `recommendation` | Hierarchical semantic ID tokenization (RQ-VAE) + autoregressive item generation | `TIGER` | Batch 4 complete |
| `[x]` | `audio.diffusion_latent_and_dit` | `audio` | `generative.diffusion_score` / `flow`: Text/Lyric cond -> Latent U-Net or 1D Audio DiT -> Oobleck VAE / Vocoder | `StableAudioDiTModel`, `StableAudio3DiT`, `AceStepTransformer1DModel`, `MiniMaxMusic3Transformer1DModel`, `LongCatAudioDiTTransformer`, `AudioLDMPipeline` | Batch 3 complete |
| `[x]` | `vision.diffusion_prior_cascade_unclip` | `vision` | Text-to-image embedding `PriorTransformer` feeding unCLIP / T5-conditioned decoder UNet | `PriorTransformer`, `Kandinsky3UNet`, `T5FilmDecoder` | Batch 3 complete |
| `[x]` | `vision.diffusion_masked_token_generator` | `vision` | Masked discrete token iterative decoding / unified text-image diffusion over VQ tokens | `UVit2DModel` (`aMUSEd`), `UniDiffuserModel` | Batch 3 complete |
| `[x]` | `vision.diffusion_consistency_distilled` | `vision` | Few-step distilled trajectory students (`LCM`, `Turbo`, `Lightning`, `MeanFlow`) over UNet/DiT | `LCM`, `SDXL-Turbo`, `DMD2`, `MeanFlow` | Batch 3 complete |
| `[x]` | `vision.diffusion_latent_upsampler_refiner` | `vision` | Cascaded latent/pixel super-resolution diffusion & refinement stages | `LTXLatentUpsamplerModel`, `LTX2LatentUpsamplerModel`, `Kandinsky6SRTransformer3DModel`, SDXL Refiner | Batch 3 complete |

---

## Priority 5 (`P5`) — Spatial 3D, Science/Physics, Bio/Omics, Robotics & World Models (`46` Subfamilies)

Rapidly growing frontier domains: 3D geometry/Gaussians, Weather Mesh (`GraphCast`, `WeatherNext2`), Proteins & AlphaFold/ESMFold, Neural Operators, VLA Robotics (`Pi0.5`, `OpenVLA`), and JEPA/Genie World Models.

| Status | Subfamily ID | Family | Computational Topology & Key Primitives | Representative Models / HF `model_type` | Notes |
| :---: | --- | --- | --- | --- | --- |
| `[x]` | `spatial_3d.multiview_reconstruction` | `spatial_3d` | Shared patch encoder + Alternating Frame & Cross-View Global Attention -> Pointmaps/Cameras/Tracks | `DUSt3R`, `MASt3R`, `VGGT-1B` | Batch 5 complete |
| `[x]` | `spatial_3d.gaussian_splatting` | `spatial_3d` | Explicit anisotropic 3D Gaussians (xyz, covariance, opacity, SH) + tile-based splat rasterizer | `3DGS`, `Dynamic 3DGS` | Batch 5 complete |
| `[x]` | `spatial_3d.neural_radiance_field` | `spatial_3d` | Pos/Hash-grid encoding + density/view-dependent color MLPs + volumetric ray marching | `NeRF`, `mip-NeRF`, `Instant-NGP` | Batch 5 complete |
| `[x]` | `spatial_3d.3d_shape_generation` | `spatial_3d` | Sparse-view/image cond -> Structured Latent DiT (`SLAT`) -> Gaussian/Mesh/NeRF decoders | `TRELLIS`, `TripoSR`, `InstantMesh`, `LGM`, `Point-E`, `Shap-E` | Batch 5 complete |
| `[x]` | `spatial_3d.point_transformer` | `spatial_3d` | Vector/grouped local attention + geometric positional encodings over point clouds | `Point Transformer V1–V3`, `Point-BERT` | Batch 5 complete |
| `[x]` | `spatial_3d.point_mlp` | `spatial_3d` | Pointwise shared MLPs + symmetric max pooling / hierarchical set abstraction | `PointNet`, `PointNet++` | Batch 5 complete |
| `[x]` | `spatial_3d.sparse_voxel_cnn` | `spatial_3d` | Submanifold & strided sparse 3D convolutions over occupied coordinate hash maps | `MinkowskiNet`, `SparseConvNet`, `SECOND` | Batch 5 complete |
| `[x]` | `spatial_3d.voxel_transformer` | `spatial_3d` | Dense or sparse 3D voxel grids processed with windowed/hierarchical attention | `VoxFormer`, `VoxelNeXt` | Batch 5 complete |
| `[x]` | `spatial_3d.mesh_graph_network` | `spatial_3d` | Edge convolutions & geometric collapse pooling over polygon vertices and faces | `MeshCNN`, mesh graph networks | Batch 5 complete |
| `[x]` | `spatial_3d.point_voxel_hybrid` | `spatial_3d` | Dual fine-grained point MLP branch + coarse voxel 3D Conv branch fused cleanly | `PVCNN`, `SPVCNN` | Batch 5 complete |
| `[x]` | `spatial_3d.implicit_neural_field` | `spatial_3d` | Coordinate MLP / SIREN mapping continuous `(x, y, z)` queries to occupancy/attributes | `Occupancy Networks`, `SIREN` | Batch 5 complete |
| `[x]` | `spatial_3d.signed_distance_field` | `spatial_3d` | Continuous decoder predicting zero-isosurface distance + surface gradient normals | `DeepSDF`, `NeuS` | Batch 5 complete |
| `[x]` | `spatial_3d.triplane_hybrid_field` | `spatial_3d` | Generator outputs 3 orthogonal 2D feature planes decoded via coordinate MLP | `EG3D`, `TripoSR` backbone | Batch 5 complete |
| `[x]` | `spatial_3d.dynamic_4d_scene` | `spatial_3d` | Deformation field / hex-plane / temporal Gaussians modeling 3D motion over time | `D-NeRF`, `4D-GS` | Batch 5 complete |
| `[x]` | `spatial_3d.neural_rendering` | `spatial_3d` | Differentiable volume/mesh/splat shader module reconstructing photoreal views | Differentiable / inverse renderers | Batch 5 complete |
| `[x]` | `bio_omics.protein_language_model` | `bio_omics` | Bidirectional masked or autoregressive Transformer over amino-acid (+ structure/function) tokens | `esm` / `esm2` (`[x]` RoBERTa-like), `esmc`, `esm3`, `progen2`, `prott5` | Batch 5 complete |
| `[x]` | `bio_omics.protein_structure_prediction` | `bio_omics` | Single/MSA representation + Pairformer/Evoformer (Triangle Attn) -> Structure Diffusion/IPA head | `esmfold`, `esmfold2` (HF core!), `AlphaFold2/3`, `Boltz-1`, `RoseTTAFold` | Batch 5 complete |
| `[x]` | `bio_omics.protein_diffusion_and_design` | `bio_omics` | SE(3) frame/coordinate diffusion or autoregressive sequence+backbone co-design *(alias `bio_omics.protein_design_generation`)* | `RFD4ProteinaTransformer` (`Diffusers`), `RFdiffusion`, `ProteinGenerator` | Batch 5 complete |
| `[x]` | `bio_omics.protein_inverse_folding` | `bio_omics` | 3D backbone graph message-passing encoder -> conditional autoregressive amino-acid decoder | `ProteinMPNN`, `ESM-IF` | Batch 5 complete |
| `[x]` | `bio_omics.dna_genomic_language_model` | `bio_omics` | Long-context token/k-mer/byte DNA foundation model (Transformer, Hyena, Bi-Mamba) | `DNABERT-2`, `Nucleotide Transformer`, `HyenaDNA`, `Caduceus`, `Evo 2` | Batch 5 complete |
| `[x]` | `bio_omics.single_cell_foundation_model` | `bio_omics` | Rank-value or binned gene-expression Transformer over non-sequential cellular gene sets | `scGPT`, `Geneformer`, `scFoundation`, `Nicheformer` | Batch 5 complete |
| `[x]` | `bio_omics.molecular_equivariant_model` | `bio_omics` | E(3)/SE(3)-equivariant interatomic potentials over 3D atomic neighborhoods & irreps | `MACE`, `EquiformerV2`, `NequIP`, `Allegro`, `SchNet`, `MatterGen` | Batch 5 complete |
| `[x]` | `bio_omics.molecular_generation` | `bio_omics` | Discrete graph / SMILES / 3D conformer VAE, flow or diffusion respecting valence | `JT-VAE`, `EDM`, `GeoDiff`, `GraphAF` | Batch 5 complete |
| `[x]` | `bio_omics.rna_sequence_structure_model` | `bio_omics` | Base-pairing matrix + RNA sequence bidirectional Transformer | `RNA-FM`, `RNA-BERT` | Batch 5 complete |
| `[x]` | `bio_omics.spatial_omics_model` | `bio_omics` | Gene expression + tissue spatial coordinates processed via neighborhood graph attention | Spatial transcriptomics models | Batch 5 complete |
| `[x]` | `bio_omics.multi_omics_fusion` | `bio_omics` | Paired encoders bridging genomics, proteomics, transcriptomics, and clinical views | Multi-omics Transformers | Batch 5 complete |
| `[x]` | `bio_omics.gene_regulatory_graph` | `bio_omics` | Directed regulatory TF->gene interaction graphs with message passing | GRN GNNs | Batch 5 complete |
| `[x]` | `multimodal.protein_text` | `multimodal` | Protein sequence/structure encoder aligned with causal LLM for biology reasoning | `evolla` (`EvollaForProteinText2Text`) | Batch 5 complete |
| `[x]` | `science_physics.weather_climate_model` | `science_physics` | Multi-resolution icosahedral grid-to-mesh-to-grid GNN (`weathernext2` / `GraphCast`) or 3D Earth Swin/Spherical FNO | `weathernext2` (HF core!), `GraphCast`, `Pangu-Weather`, `FourCastNet`, `NeuralGCM`, `Aurora` | Batch 6 complete |
| `[x]` | `science_physics.fourier_neural_operator` | `science_physics` | Spectral FFT -> Linear frequency-mode kernel weights -> Inverse FFT + pointwise skip | `FNO`, `SFNO`, `F-FNO` | Batch 6 complete |
| `[x]` | `science_physics.deep_operator_network` | `science_physics` | Branch network (function samples) dot/bilinear merged with Trunk network (query coordinates) | `DeepONet`, `POD-DeepONet` | Batch 6 complete |
| `[x]` | `science_physics.graph_neural_operator` | `science_physics` | Continuous integral kernel parameterized by graph edges on arbitrary irregular meshes | `GNO`, `Geo-FNO`, `MeshGraphNets` | Batch 6 complete |
| `[x]` | `science_physics.physics_informed_network` | `science_physics` | Coordinate/Fourier-feature MLP supervised via autodiff PDE residuals + boundary conditions | `PINN`, `XPINN`, `FBPINN` | Batch 6 complete |
| `[x]` | `science_physics.physics_informed_operator` | `science_physics` | Neural operator (`FNO`/`DeepONet`) trained with coupled PDE residual & data losses | `PINO` | Batch 6 complete |
| `[x]` | `science_physics.neural_differential_equation` | `science_physics` | Continuous-depth vector field integrated via ODE/CDE/SDE numerical solvers | `Neural ODE`, `Neural CDE`, `Latent SDE` | Batch 6 complete |
| `[x]` | `science_physics.learned_dynamics_surrogate` | `science_physics` | Amortized autoregressive/one-shot rollout predicting physical field trajectories | Particle/fluid/FEA surrogates | Batch 6 complete |
| `[x]` | `science_physics.differentiable_simulator` | `science_physics` | Analytic rigid/soft/fluid physics solver coupled end-to-end with neural correctors | DiffTaichi / Warp / Brax hybrid graphs | Batch 6 complete |
| `[x]` | `robotics_control.vla_robotics` | `robotics_control` | Vision-Language backbone emitting discretized robot action bins in language vocabulary | `openvla`, `rt-2`, `octo` (backbone), `smolvla` | Batch 6 complete |
| `[x]` | `robotics_control.vla_flow_expert` | `robotics_control` | VLM backbone coupled with conditional DiT / Flow Matching continuous action expert (`chunk_size`) | `pi0`, `pi05` (HF core!), `Diffusion Policy` VLA | Batch 6 complete |
| `[x]` | `robotics_control.action_chunking_transformer` | `robotics_control` | Multi-camera Transformer Encoder-Decoder + CVAE latent predicting `k`-step action chunks | `ACT` (Mobile ALOHA / LeRobot) | Batch 6 complete |
| `[x]` | `robotics_control.diffusion_action_policy` | `robotics_control` | Visual/proprioceptive conditioning -> 1D Temporal CNN or Transformer denoising action chunks | `Diffusion Policy` (`LeRobot`) | Batch 6 complete |
| `[x]` | `robotics_control.offline_rl_policy` | `robotics_control` | Return-to-go / State / Action causal trajectory Transformer or Actor-Critic Q-value heads | `Decision Transformer`, `CQL`, `IQL` | Batch 6 complete |
| `[x]` | `world_models.joint_embedding_predictive` | `world_models` | Context Encoder + Predictor predicting masked target encoder embeddings in abstract latent space *(also tagged `video.video_jepa`)* | `I-JEPA`, `V-JEPA`, `V-JEPA 2`, `VLA-JEPA` | Batch 6 complete |
| `[x]` | `world_models.latent_dynamics` | `world_models` | RSSM / Transformer Encoder -> Latent Action-Conditioned Transition + Reward/Continue Heads | `DreamerV3`, `PlaNet`, `TD-MPC2` | Batch 6 complete |
| `[x]` | `world_models.pixel_autoregressive` | `world_models` | Spatio-temporal video tokenizer + discrete latent action model + causal world generator | `Genie 1–4`, `IRIS` | Batch 6 complete |
| `[x]` | `world_models.video_diffusion_dynamics` | `world_models` | Observation frames + continuous/discrete actions -> frame-level diffusion next-frame simulator | `DIAMOND`, GameNGen | Batch 6 complete |
| `[x]` | `text.discrete_diffusion_lm` | `text` | Masked / discrete diffusion LMs with iterative bidirectional unmasking (`canvas_length`) | `diffusion_gemma` (HF core!), `llada`, `dream`, `mdlm`, `sedd` | Batch 6 complete |
| `[x]` | `text.causal_ternary_bitnet` | `text` | `{-1, 0, +1}` 1.58-bit ternary packed linear projections + SubLN scaling | `bitnet` (HF core!) | Batch 6 complete |
| `[x]` | `text.causal_differential_attention` | `text` | Differential softmax cancellation (`(softmax(Q1 K1) - lambda softmax(Q2 K2)) V`) | `diffllama` (HF core!) | Batch 6 complete |
| `[x]` | `text.causal_mixture_of_attention` | `text` | Sparse MoE routing applied inside BOTH attention projections (`MoA`) and FFN | `jetmoe` (HF core!) | Batch 6 complete |
| `[x]` | `text.looped_recurrent_depth` | `text` | Shared middle block stack executed for `n_recurrent_loops` iterations (`input -> loop^k -> out`) | `dory`, `inkling2_loop` (HF core!) | Batch 6 complete |
| `[x]` | `text.hierarchical_reasoning` | `text` | Nested slow high-level (`H_cycles`) and fast low-level (`L_cycles`) recurrent modules | `hrm_text` (HF core!) | Batch 6 complete |
| `[x]` | `text.encoder_moe_classifier` | `text` | Bidirectional sliding-window encoder with sparse MoE FFN for token classification | `openai_privacy_filter` (HF core!) | Batch 6 complete |
| `[x]` | `text.mlp_and_fourier_token_mixer` | `text` | Attention-free sequence mixing via 2D FFT spectral transform or gated spatial projections *(covers `text.mlp_token_mixer` & `text.fourier_token_mixer`)* | `fnet` (HF core!), `gmlp` | Batch 6 complete |
| `[x]` | `text.permutation_lm` | `text` | Two-stream content/query self-attention + segment recurrence with permutation factorization | `xlnet` (HF core!) | Batch 6 complete |
| `[x]` | `text.retrieval_augmented_architecture` | `text` | Dual question/context bi-encoders + non-parametric MIPS retrieval index + seq2seq generator | `dpr`, `rag` (HF core!), `RETRO`, `REALM` | Batch 6 complete |
| `[x]` | `text.table_encoder` | `text` | BERT encoder extended with 2D row/column/rank table positional embeddings | `tapas` (HF core!) | Batch 7 complete |
| `[x]` | `text.byte_latent_tokenizer_free` | `text` | Tokenizer-free raw byte streams grouped by entropy into dynamic latent patches | `BLT`, `ByT5`, `MEGABYTE` | Batch 7 complete |
| `[x]` | `text.prefix_lm` | `text` | Non-causal prefix mask + causal generation within a single decoder stack | `UL2`, `ChatGLM-6B` | Batch 7 complete |
| `[x]` | `text.ttt_test_time_training` | `text` | Hidden state updated as fast inner learner weights via forward-pass gradient steps | `TTT-Linear`, `TTT-MLP` | Batch 7 complete |
| `[x]` | `text.vanilla_recurrent` | `text` | Elman RNN state cell (`h_t = tanh(W_ih x_t + W_hh h_{t-1})`) | Classic Elman RNN | Batch 7 complete |
| `[x]` | `text.lstm_recurrent` | `text` | Input/forget/output/cell-state gated recurrent sequence stack | `LSTM` | Batch 7 complete |
| `[x]` | `text.gru_recurrent` | `text` | Reset/update gated recurrent stack | `GRU` | Batch 7 complete |
| `[x]` | `text.bidirectional_recurrent` | `text` | Forward + backward LSTM/GRU concatenation | `BiLSTM`, `BiGRU` | Batch 7 complete |
| `[x]` | `text.convolutional_sequence` | `text` | Causal/dilated 1D Conv sequence stacks without attention | `ByteNet`, `WaveNet` text/seq | Batch 7 complete |
| `[x]` | `text.memory_augmented` | `text` | Differentiable external read/write memory bank attached to controller | `NTM`, `DNC`, `Memory Networks` | Batch 7 complete |
| `[x]` | `text.hybrid_conv_attention` | `text` | Long/implicit conv filters mixed with attention layers | `Hyena`-Transformer hybrids | Batch 7 complete |
| `[x]` | `text.continuous_time_sequence` | `text` | Event-driven continuous-time ODE/CDE hidden dynamics | `Neural ODE`/`CDE` sequences | Batch 7 complete |
| `[x]` | `vision.perceiver_latent` | `vision` | Asymmetric cross-attention from pixels/inputs into fixed latent Transformer array | `perceiver` (HF core!) | Batch 7 complete |
| `[x]` | `vision.mlp_mixer` | `vision` | Patch embed + alternating token-MLP and channel-MLP blocks without attention | `MLP-Mixer`, `ResMLP` | Batch 7 complete |
| `[x]` | `vision.neural_image_compression` | `vision` | Analysis transform -> Hyperprior entropy probability model -> Quantizer -> Synthesis transform | `Ballé`, `Cheng2020`, `ELIC` | Batch 7 complete |
| `[x]` | `vision.event_camera` | `vision` | Asynchronous polarity event-stream voxelization + sparse/event Transformer or CNN | `Event Transformers` | Batch 7 complete |
| `[x]` | `vision.optical_flow_tracking` | `vision` | 4D all-pairs correlation pyramid + iterative ConvGRU/Transformer trajectory refinement | `RAFT`, `CoTracker`, `TAPIR` | Batch 7 complete |
| `[x]` | `multimodal.image_prefix_captioner` | `multimodal` | ViT tokens prefixed directly to single causal text decoder (`image + text` prefix LM) | `git` (HF core!) | Batch 7 complete |
| `[x]` | `multimodal.fusion_encoder_vl` | `multimodal` | Pre-LLM co-attentional / merged multimodal Transformers over image patches/boxes + text | `vilt`, `visual_bert`, `lxmert`, `flava`, `bridgetower`, `kosmos-2` (HF core!) | Batch 7 complete |
| `[x]` | `multimodal.encoder_free_vlm` | `multimodal` | Linear patch projection feeding raw image pixels straight into Transformer without ViT tower | `fuyu` (HF core!) | Batch 7 complete |
| `[x]` | `multimodal.late_interaction_retrieval` | `multimodal` | Dual/VLM encoder emitting multi-vector per-patch embeddings scored via MaxSim (`ColBERT`-style) | `colpali`, `colqwen2`, `colmodernvbert`, `modernvbert` (HF core!) | Batch 7 complete |
| `[x]` | `multimodal.early_fusion` | `multimodal` | Early layer modality token/feature merging with explicit modality embeddings | Early-fusion multimodal Transformers | Batch 7 complete |
| `[x]` | `multimodal.late_fusion` | `multimodal` | Independent encoders combined cleanly at logits/penultimate representation | Late-fusion audio-visual models | Batch 7 complete |
| `[x]` | `multimodal.audio_video_joint` | `multimodal` | Synchronized audio + video encoders with temporal audiovisual cross-attention | `pe_audio`, `pe_audio_video`, `pe_video` (HF core!), AV-HuBERT | Batch 7 complete |
| `[x]` | `multimodal.spatial_3d_language` | `multimodal` | 3D point/voxel scene tokens projected into LLM for spatial reasoning | `PointLLM`, `3D-LLM` | Batch 7 complete |
| `[x]` | `multimodal.sensor_fusion` | `multimodal` | Camera + LiDAR + Radar + IMU heterogeneous sensor fusion | Autonomous/wearable multi-sensor nets | Batch 7 complete |
| `[x]` | `audio.speech_unified_prepost` | `audio` | Shared encoder-decoder backbone paired with interchangeable speech/text pre-nets & post-nets | `speecht5`, `speecht5_hifigan` (HF core!) | Batch 7 complete |
| `[x]` | `audio.nonar_tts_duration` | `audio` | Variance adaptor (duration/pitch/energy predictors) + non-AR FastSpeech Conformer -> Vocoder | `fastspeech2_conformer`, `fastspeech2_conformer_hifigan` (HF core!) | Batch 7 complete |
| `[x]` | `audio.audio_to_symbolic` | `audio` | Audio spectrogram encoder -> Transformer decoder emitting symbolic MIDI note events | `pop2piano` (HF core!) | Batch 7 complete |
| `[x]` | `audio.diarization_llm` | `audio` | Audio encoder + LLM trained for joint transcription and speaker timestamps | `moss_transcribe_diarize`, `nemotron3_diarization` (HF core!) | Batch 7 complete |
| `[x]` | `audio.speaker_diarization_vad` | `audio` | SincNet/TDNN acoustic encoder -> Frame VAD segmentation or metric-learning speaker embeddings *(covers `audio.speaker_verification`)* | `pyannote`, `ecapa_tdnn`, `wespeaker`, `xvector` | Batch 7 complete |
| `[x]` | `audio.audio_event_detection` | `audio` | Framewise/clipwise acoustic tagging & sound event temporal localization | `PANNs`, `BEATs` event detectors | Batch 8 complete |
| `[x]` | `audio.speech_to_speech` | `audio` | Unified end-to-end speech-in -> speech-out network (beyond cascaded ASR->LLM->TTS) | Speech-to-speech translation models | Batch 8 complete |
| `[x]` | `audio.full_duplex_speech` | `audio` | Concurrent dual-channel listen+speak streaming state & turn-taking control | `Moshi` full-duplex voice dialogue | Batch 8 complete |
| `[x]` | `audio.voice_conversion` | `audio` | Content/prosody/speaker disentanglement -> vocoder reconstruction | Zero-shot voice conversion nets | Batch 8 complete |
| `[x]` | `audio.speech_emotion_prosody` | `audio` | Emotion, style, and expressive prosody conditioning encoders | `SER`, GST style encoders | Batch 8 complete |
| `[x]` | `audio.enhancement_separation` | `audio` | Complex STFT band-split / dual-path separation & noise-suppression masks | `Demucs`, `BS-RoFormer`, `Quail Voice Focus` | Batch 8 complete |
| `[x]` | `audio.audio_captioning_encoder_decoder` | `audio` | Acoustic encoder -> autoregressive text caption decoder | Audio captioning models | Batch 8 complete |
| `[x]` | `audio.symbolic_music_transformer` | `audio` | Causal Transformer over discrete bar/beat/pitch/velocity MIDI streams | `Music Transformer`, `MuseNet` | Batch 8 complete |
| `[x]` | `audio.audio_editing_inpainting` | `audio` | Span-masked conditional audio generation for acoustic editing/infilling | Audio inpainting models | Batch 8 complete |
| `[x]` | `video.temporal_convolution` | `video` | 2D spatial backbone augmented with temporal shifts (`TSM`) or 1D temporal conv heads | `TSM`, `TAM` | Batch 8 complete |
| `[x]` | `video.object_tracking_memory` | `video` | End-to-end object query propagation & association across video frames | `MOTR`, `TrackFormer` | Batch 8 complete |
| `[x]` | `video.temporal_action_localization` | `video` | Multi-scale temporal pyramid predicting action start/end boundaries | `ActionFormer` | Batch 8 complete |
| `[x]` | `video.video_tokenizer_codec` | `video` | Causal 3D VQ/FSQ encoder-decoder quantizing clips into discrete tokens | `MAGVIT`, `MAGVIT-v2` tokenizers | Batch 8 complete |
| `[x]` | `video.autoregressive_generation` | `video` | Next-frame / next-video-token causal Transformer prediction | `VideoGPT`, `LVM` | Batch 8 complete |
| `[x]` | `geospatial.multispectral_encoder` | `geospatial` | Spectral-band-aware patch embeddings + ViT/MAE for 10–13+ EO bands | `SatMAE`, `Prithvi`, `Clay` | Batch 8 complete |
| `[x]` | `geospatial.sar_encoder` | `geospatial` | Synthetic Aperture Radar amplitude/phase feature CNNs & Transformers | `SAR Foundation` encoders | Batch 8 complete |
| `[x]` | `geospatial.satellite_temporal_model` | `geospatial` | Multi-date orbital time-series spatial-temporal EO attention | Multi-temporal EO Transformers | Batch 8 complete |
| `[x]` | `geospatial.change_detection` | `geospatial` | Siamese bi-temporal encoders + difference cross-attention map decoder | `ChangeFormer`, `BIT` | Batch 8 complete |
| `[x]` | `geospatial.geospatial_foundation_model` | `geospatial` | Unified geo-coordinate, band-wavelength & temporal EO backbone | `Prithvi-EO`, `Clay` | Batch 8 complete |
| `[x]` | `geospatial.spatio_temporal_graph` | `geospatial` | Monitoring stations/regions modeled as dynamic spatiotemporal graphs | Earth/climate station GNNs | Batch 8 complete |
| `[x]` | `medical.2d_radiology_encoder` | `medical` | High-res medical CNN/ViT for X-ray/fundus/dermatology classification & embeddings | `CheXNet`, `RadImageNet` | Batch 8 complete |
| `[x]` | `medical.3d_volume_encoder` | `medical` | 3D volumetric voxel CNN/ViT processing anisotropic CT/MRI scans | `3D ResNet`, `UNETR` encoder | Batch 8 complete |
| `[x]` | `medical.medical_segmentation` | `medical` | 2D/3D skip-connected encoder-decoder volumetric organ/lesion segmentation | `U-Net`, `nnU-Net`, `V-Net`, `SwinUNETR` | Batch 8 complete |
| `[x]` | `medical.whole_slide_pathology` | `medical` | Tile feature extractor + Multiple-Instance Learning (`MIL`) / slide Transformer | `HIPT`, `UNI`/`Prov-GigaPath` | Batch 8 complete |
| `[x]` | `medical.radiology_vision_language` | `medical` | Medical image encoder + clinical text encoder/decoder (report gen / retrieval) | `MedCLIP`, `BioViL`, `CheXagent` | Batch 8 complete |
| `[x]` | `medical.clinical_sequence_model` | `medical` | Irregular longitudinal EHR code/visit/delta-t sequence Transformer | `BEHRT`, `Med-BERT` | Batch 8 complete |
| `[x]` | `medical.multimodal_patient_model` | `medical` | Multi-branch EHR + imaging + waveform + omics fusion with missing-modality masks | Clinical foundation models | Batch 8 complete |
| `[x]` | `medical.survival_risk_model` | `medical` | Deep neural hazard / survival likelihood with right-censoring aware loss | `DeepSurv`, `DeepHit` | Batch 9 complete |
| `[x]` | `biosignal.ecg_encoder` | `biosignal` | Multi-lead 1D CNN / ResNet / Transformer over 12-lead ECG signals | `ECG-FM`, 1D ECG ResNets | Batch 9 complete |
| `[x]` | `biosignal.eeg_encoder` | `biosignal` | Spatial electrode conv/graph attention + temporal Transformer over EEG channels | `EEGNet`, `EEG Conformer`, `BENDR` | Batch 9 complete |
| `[x]` | `biosignal.emg_encoder` | `biosignal` | Time-frequency CNN/TCN over surface electromyography channels | `EMGNet` | Batch 9 complete |
| `[x]` | `biosignal.multichannel_temporal_fusion` | `biosignal` | Channel-independent encoders + cross-channel physiological attention | Wearable health foundation models | Batch 9 complete |
| `[x]` | `biosignal.sleep_stage_sequence` | `biosignal` | Epoch CNN + sequence BiRNN/Transformer for polysomnography staging | `DeepSleepNet`, `U-Sleep` | Batch 9 complete |
| `[x]` | `biosignal.activity_recognition` | `biosignal` | IMU/accelerometer 1D CNN/Transformer for human activity recognition | Wearable HAR models | Batch 9 complete |
| `[x]` | `science_physics.quantum_classical_hybrid` | `science_physics` | Classical neural encoder parameterizing variational quantum circuits (`PQC`) | `VQC`, `QNN` | Batch 9 complete |
| `[x]` | `robotics_control.hierarchical_policy` | `robotics_control` | High-level VLM task planner + low-level closed-loop skill controller | `SayCan`, hierarchical VLAs | Batch 9 complete |
| `[x]` | `robotics_control.model_predictive_policy` | `robotics_control` | Trajectory optimizer (`CEM`/`MPPI`) rolling out learned dynamics/value nets | `PETS`, learned MPC | Batch 9 complete |
| `[x]` | `robotics_control.behavior_cloning_policy` | `robotics_control` | Observation/proprioception encoder mapped directly to action distribution | `BC`, visuomotor MLP/CNN policies | Batch 9 complete |
| `[x]` | `robotics_control.autoregressive_action_tokens` | `robotics_control` | Causal sequence Transformer predicting binned discrete motor commands | `RT-1` (`TokenLearner` + Transformer) | Batch 9 complete |
| `[x]` | `robotics_control.tactile_manipulation` | `robotics_control` | Vision + tactile gel/force array + proprioception fusion for contact-rich tasks *(cross-tagged `multimodal.tactile_language_action`)* | Tactile manipulation policies, Tactile VLA | Batch 9 complete |
| `[x]` | `robotics_control.robot_navigation` | `robotics_control` | Egocentric vision/goal pose + BEV/topological map + waypoint policy | `OmniVLA`, `ViNT`, `NoMaD` | Batch 9 complete |
| `[x]` | `robotics_control.visual_servoing` | `robotics_control` | Closed-loop image feature Jacobian / visual error policy controller | Deep visual servoing | Batch 9 complete |
| `[x]` | `robotics_control.multi_agent_policy` | `robotics_control` | Graph/attention inter-agent communication + centralized critic / decentralized actors | `QMIX`, `MAPPO` graph policies | Batch 9 complete |
| `[x]` | `world_models.environment_token_model` | `world_models` | Discrete observation VQ tokens + interleaved actions in autoregressive sequence model | `IRIS`, `TWM` | Batch 9 complete |
| `[x]` | `world_models.reward_value_dynamics` | `world_models` | Shared world latent feeding reward, termination, and value actor-critic heads | `MuZero` | Batch 9 complete |
| `[x]` | `world_models.simulator_surrogate` | `world_models` | Learned neural physics/game engine rollout replacing simulator frames | GameNGen-style surrogates | Batch 9 complete |
| `[x]` | `classical_ml.decision_tree` | `classical_ml` | Recursive axis-aligned feature threshold split nodes -> leaf values | `CART`, `C4.5` | Batch 9 complete (optional non-neural) |
| `[x]` | `classical_ml.random_forest_extra_trees` | `classical_ml` | Bagged/randomized ensemble of decision trees (`scikit-learn`) | `RandomForest`, `ExtraTrees` | Batch 9 complete (optional non-neural) |
| `[x]` | `classical_ml.gradient_boosted_trees` | `classical_ml` | Sequential additive residual decision tree ensembles | `XGBoost`, `LightGBM`, `CatBoost` | Batch 9 complete (optional non-neural) |
| `[x]` | `classical_ml.kernel_methods` | `classical_ml` | Support vectors + RBF/poly/linear kernel similarity weighting | `SVM`, `SVR`, `Kernel Ridge` | Batch 9 complete (optional non-neural) |
| `[x]` | `classical_ml.linear_glm` | `classical_ml` | Linear weights + link function (`identity`, `logit`, `Poisson`) | `Linear/Logistic Regression`, `GLM` | Batch 9 complete (optional non-neural) |
| `[x]` | `classical_ml.nearest_neighbor` | `classical_ml` | Stored vector/KD-tree/HNSW neighbor distance lookup | `k-NN`, nearest centroid | Batch 9 complete (optional non-neural) |
| `[x]` | `classical_ml.gaussian_process` | `classical_ml` | Kernel covariance matrix prior/posterior predictive distribution | `GP Regression/Classification` | Batch 9 complete (optional non-neural) |
| `[x]` | `classical_ml.probabilistic_graphical` | `classical_ml` | Directed/undirected graphical factors, transition matrices, and beliefs | `Bayesian Net`, `HMM`, `Kalman Filter`, `CRF` | Batch 9 complete (optional non-neural) |

---

## Cross-Cutting Registries, Composable IR & Acceptance Gate

### Cross-Cutting Axes (Attached as Metadata / Composable Nodes, Not Families)

1. **Generative Paradigms (`12`):** `generative.autoregressive`, `generative.gan`, `generative.vae`, `generative.vq_latent`, `generative.diffusion_score`, `generative.discrete_diffusion`, `generative.flow_matching` *(vector field + ODE transport — keep strictly separate from `normalizing_flow`)*, `generative.normalizing_flow` *(invertible Jacobian likelihood)*, `generative.energy_based`, `generative.consistency` *(LCM / few-step trajectory)*, `generative.adversarial_distillation` *(DMD / SDXL-Turbo)*, `generative.latent_world_model`.
2. **Training Objectives (`14`):** `objective.causal_next_token`, `objective.masked_token_prediction`, `objective.span_corruption`, `objective.contrastive_alignment`, `objective.masked_reconstruction`, `objective.joint_embedding_prediction`, `objective.self_distillation`, `objective.reconstruction`, `objective.metric_learning`, `objective.preference_optimization`, `objective.reinforcement_learning`, `objective.imitation_learning`, `objective.physics_residual`, `objective.next_event_prediction`.
3. **Reusable Components (`11` groups):** Attention (`mha`, `mqa`, `gqa`, `mla`, `sparse_attention`, `linear_attention`, `cross_attention`, `factorized_attention`), Feed-forward/Mixers (`swiglu_mlp`, `geglu_mlp`, `gated_mlp`, `parallel_mlp`, `token_mixer`, `conv_mixer`), Convolutions (`conv1d/2d/3d`, `depthwise_conv`, `dilated_conv`, `sparse_conv`), Recurrent/State (`rnn_cell`, `lstm_cell`, `gru_cell`, `selective_scan`, `delta_rule_state`), Routing (`top_k_router`, `shared_expert`, `multi_gate_moe`), Bridges (`linear_projector`, `mlp_projector`, `qformer`, `perceiver_resampler`, `pooling_merger`, `pixel_unshuffle`, `gated_cross_attention`), Memory (`kv_cache`, `external_memory`, `temporal_memory_bank`, `retrieval_memory`, `state_cache`), Generative (`noise_scheduler`, `denoiser`, `vector_field`, `ode_sampler`, `codebook_quantizer`, `entropy_model`, `discriminator`), Geometry (`point_sampler`, `radius_graph`, `knn_graph`, `voxelizer`, `mesh_adjacency`, `sdf_decoder`, `volume_renderer`, `gaussian_splat_renderer`), Scientific (`spectral_transform`, `integral_kernel`, `pde_residual`, `coordinate_mlp`, `solver_step`, `mesh_operator`), and Output Heads.
4. **Task Heads (`24`):** `head.sequence_classification`, `head.token_classification`, `head.embedding_pooling`, `head.cross_encoder_score`, `head.object_detection`, `head.instance_segmentation`, `head.semantic_segmentation`, `head.keypoint_pose`, `head.depth_normal`, `head.ocr_document`, `head.asr_ctc`, `head.asr_transducer`, `head.tts_acoustic`, `head.vocoder`, `head.forecast_point`, `head.forecast_distribution`, `head.anomaly_score`, `head.node_classification`, `head.link_prediction`, `head.graph_property`, `head.molecular_coordinates`, `head.action_sequence`, `head.reward_value`, `head.survival_hazard`.

### Granular Support States & Acceptance Criteria (Before Upgrading `[~]`/`[ ]` -> `[x]`)

- **Support Lifecycle States:** `metadata_detected` -> `config_parsed` -> `tensor_mapping_verified` -> `architecture_ir_built` -> `diagram_rendered` -> `3d_atlas_rendered` -> `live_explanation_rendered` -> `roundtrip_or_fixture_tested` (with explicit separate flags for `structural_only`, `partial`, `blocked_auth`, `unsupported_format`, `ambiguous`).
- **Acceptance Gate:** Every promoted subfamily must have at least one canonical fixture/public checkpoint, config recognition independent of repo name, verified tensor mapping (% of key parameters covered), faithful hybrid schedule / multi-component edges, non-invented 2D/3D geometry, faithful `Watch Live Explanation` steps, TS <-> Python parity tests (including fused/unfused or sharded edge cases), and clean fallback on missing keys.
- **Explicit Scope Boundaries (Not Families):** Tasks alone (`classification`, `detection`, `forecasting`), optimizers/RL trainers (`AdamW`, `DPO`, `PPO`), serving engines (`vLLM`, `llama.cpp`, `TensorRT-LLM`), adapters (`LoRA`, `DoRA`, `ControlNet` -> modeled as components), file formats (`SafeTensors`, `GGUF`, `ONNX`, `CoreML`, `MLX`), application brands, and parameter-size variants (`0.5B`, `70B`, `AWQ`).

---

## Appendix — Summary Inventory & Execution Order

### 1. Totals Across the Unified Taxonomy
- **Domain Families (`Level 1`):** **17** neural architecture families + **1** optional `classical_ml` non-neural family (**18 total**; with `diffusion` modeled cleanly via cross-cutting `generative.*` paradigms + Diffusers pipeline blueprints, and `structural` modeled as `inspection_mode.structural_checkpoint_tree` rather than a model family).
- **Distinct Architectural Subfamilies (`Level 2`):** **268 subfamilies total** (`260` neural across `17` families + `8` optional non-neural across `classical_ml`), verified cleanly with zero duplicate Subfamily IDs:
  - **By Priority Tier:** `P1` = **22** · `P2` = **26** · `P3` = **29** · `P4` = **50** · `P5` = **46** · `P6` = **95** (sum = **268**).
  - **By Current Status:** `[x]` Supported = **268 / 268 (100% COMPLETE)** *(260 neural across 17 domains + 8 `classical_ml` optional non-neural across Batches 1–9)* · `[~]` Partial / Alias / Header-Only = **0** · `[ ]` Planned Neural = **0** · `[OPT]` Optional Legacy Unimplemented = **0**.
  - **By Domain Family:** `text` (**39**), `vision` (**37**), `audio` (**25**), `multimodal` (**23**), `spatial_3d` (**15**), `time_series` (**15**), `graph` (**14**), `robotics_control` (**13**), `video` (**13**), `bio_omics` (**12**), `science_physics` (**10**), `recommendation` (**9**), `classical_ml` (**8**), `medical` (**8**), `tabular` (**8**), `world_models` (**7**), `biosignal` (**6**), `geospatial` (**6**).
- **Execution Order (Highest ROI First):**
  1. **P1 Existing Alias Batches (`causal_dense_llm`, `causal_moe`, `causal_mla`, `encoder_only_rope`, `encoder_decoder`, VLM `token_fusion_mlp`/`spatial_merger_vlm`, Vision CNN/ViT aliases):** Unlocks ~150+ Hugging Face `model_type`s with config aliases + regex rules only.
  2. **P0 Infrastructure (`#2`–`#7`):** Composite wrapper recursion (`encoder-decoder`, `vision-encoder-decoder`, `speech-encoder-decoder`, `vision-text-dual-encoder`, `rag`), collapsing ~284 sub-config types, per-layer schedules, `library_name` routing, and `architectures[0]` head classification.
  3. **P2 Audio (`whisper`, `wav2vec2`/`wavlm`, `parakeet`/`conformer`, `mimi`/codecs, `tts`/`vocoder`) + Dual-Tower CLIP (`multimodal.dual_contrastive`) + Dual-Vision IR (`Unlimited-OCR`, `DeepSeek-VL2`).**
  4. **P2 Diffusers Pipeline Classes (`UNet`, `FLUX/SD3 MMDiT`, `PixArt/DiT`, `Wan`/`LTX`/`CogVideoX` 3D Video DiT, `Sana`, `AutoencoderKL*`, `ControlNet`).**
  5. **P3 Vision (`SAM 1–3`, `DETR/RT-DETR`, `Mask2Former`, `DepthAnything/DPT`, `TimeSformer/VideoMAE`) & Core Hybrid SSM/RNN (`falcon_h1`, `nemotron_h`, `granitemoehybrid`, `mamba2`, `recurrent_gemma`, `lfm2`).**
  6. **P4 Structured Families (`time_series`, `graph`, `tabular`, `recommendation`).**
  7. **P5 Frontier Domains (`spatial_3d`, `bio_omics`, `science_physics` incl. `weathernext2`, `robotics_control` incl. `pi05`, `world_models`).**
  8. **P6 Domain Verticals (`geospatial`, `medical`, `biosignal`), Novel/Experimental LLMs (`diffusion_gemma`, `bitnet`, `diffllama`, `jetmoe`, `dory`, `hrm_text`), and Optional `classical_ml`.**
