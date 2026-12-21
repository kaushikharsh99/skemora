# Model & Architecture Support Checklist (Global Subfamilies & Top 100 Roadmap)

> **Post-268 Subfamily & Modular Engine Status (`2026-12-14` Update):** The modular **18-family / 268-subfamily** engine (`frontend/src/modular/blocks/`, `frontend/src/modular/subfamilies/*/subfamilies.ts`, and sparse flagship showcases under `frontend/src/modular/custom/showcases/`) is live across `268/268` subfamilies ([DETAILED_SUBFAMILY_CHECKLIST.md](DETAILED_SUBFAMILY_CHECKLIST.md) via `scripts/test_detailed_subfamilies.py --all`) and `1,203` verified Hugging Face repos across `463` unique architecture keys ([MODEL_SUPPORT_UNION_ROADMAP.md](MODEL_SUPPORT_UNION_ROADMAP.md)), including Diffusers U-Net/MMDiT pipelines, Audio (`whisper`, `wav2vec2`, `wavlm`, `clap`, `conformer`, neural codecs), State-Space (`mamba`, `mamba2`, `rwkv`), Time-Series, Vision detectors/segmenters, Robotics, Graph, and Science models with unified 2D diagrams, 3D Atlas, and Watch Live Explanation.
>
> **Note on Tables Below:** Section 1 & Section 2 preserve the **`2026-12-13` pre-268 baseline audit snapshot** (taken prior to Batches 1–9 of the composable subfamily rollout) alongside the live support status tracked in [DETAILED_SUBFAMILY_CHECKLIST.md](DETAILED_SUBFAMILY_CHECKLIST.md) and [ARCHITECTURE_TAXONOMY_AND_PRIORITY_ROADMAP.md](ARCHITECTURE_TAXONOMY_AND_PRIORITY_ROADMAP.md).

This document tracks:
1. **Baseline AI Architecture Subfamilies Matrix (`65` core subfamilies across `8` legacy top-level buckets)** audited against the current engine, plus target migration into the **18-family (`268`-subfamily) prioritized taxonomy**.
2. **Empirically audited Top 100 most downloaded & top Hugging Face models** tested directly against `frontend/src/engine/spec.ts` and `backend/app/engine/spec.py` (snapshot **2026-12-13**).

> **Expanded Unified Roadmap:** For the full deduplicated taxonomy uniting the **Transformers `5.27.1` & Diffusers `0.43.0` audit** (`849` `model_type`s / `343` pipelines) and the **18-family global ML taxonomy (`268` subfamilies across `P0`–`P6`)**, see [ARCHITECTURE_TAXONOMY_AND_PRIORITY_ROADMAP.md](ARCHITECTURE_TAXONOMY_AND_PRIORITY_ROADMAP.md).

> **Legend:**
> - `[x]` **Supported**: Explicitly modeled across `spec.ts` + `spec.py`, 2D semantic diagrams, 3D Atlas, Live Explanation tour, and header-only SafeTensors verification (`Range` / `File.slice`; zero weights loaded).
> - `[~]` **Partial / Structural / Heuristic Fallback**: Inspectable cleanly (either via heuristic Transformer config extraction or bounded header-only `inspection_mode.structural_checkpoint_tree` discovery without loading weights), **but** missing dedicated subfamily topology, diagrams, or specialized Live Explanation visuals.
> - `[ ]` **Not Yet Supported / Blocked**: No dedicated subfamily parser/renderer yet, explicit rejection for non-Transformer codecs, proprietary binary formats (`CoreML`, `CTranslate2`, `ultralytics`), custom `auto_map` code, or gated Hugging Face repos.

See [SUPPORTED_ARCHITECTURES.md](SUPPORTED_ARCHITECTURES.md) for the low-level parity matrix and tensor-mapping details, and [ARCHITECTURE_TAXONOMY_AND_PRIORITY_ROADMAP.md](ARCHITECTURE_TAXONOMY_AND_PRIORITY_ROADMAP.md) for the `P0`–`P6` prioritized implementation queue.

---

## 1. Baseline Architecture Subfamilies Matrix (`65` Audited Subfamilies -> Target `18` Families / `268` Subfamilies)

This baseline matrix reflects the **65 core subfamilies** originally audited across `8` top-level buckets (`text`, `vision`, `multimodal`, `audio`, `diffusion`, `science`, `control`, plus `structural` fallback). Under the target **`P0` modular taxonomy** ([ARCHITECTURE_TAXONOMY_AND_PRIORITY_ROADMAP.md](ARCHITECTURE_TAXONOMY_AND_PRIORITY_ROADMAP.md)), the engine separates:
- **Level 1 (`Family`, 17 neural + 1 optional `classical_ml`):** `text`, `vision`, `video`, `audio`, `multimodal`, `spatial_3d`, `time_series`, `graph`, `tabular`, `recommendation`, `science_physics`, `bio_omics`, `robotics_control`, `world_models`, `geospatial`, `medical`, `biosignal` (plus optional `classical_ml`).
- **Level 2 (`Subfamily`, 268 deduplicated topologies):** Shared computational topology driving **automatic config/header recognition + composable `ArchitectureIR`, 2D diagram, 3D Atlas, and Watch Live Explanation**.
- **Level 3 (`Architecture Plugin`):** Lightweight config-key aliases and SafeTensors regex overrides under `frontend/src/engine/families/`.
- **Cross-Cutting Axes (Metadata, NOT Families):** Generative paradigms (`generative.*`, keeping `flow_matching` distinct from `normalizing_flow`), training objectives (`objective.*`), reusable components/task heads (`head.*`), and inspection modes (`structural` reclassified from a family to `inspection_mode.structural_checkpoint_tree`; `diffusion` moved into domain families + Diffusers pipelines).
- **Planned `P0` Parser Upgrades & Acceptance Gate:** Composable DAG `ArchitectureIR`, per-layer heterogeneous schedules (`layer_types`, `num_key_value_heads_per_layer`, `per_layer_config`), recursive composite wrappers (`encoder-decoder`, `vision-encoder-decoder`, `speech-encoder-decoder`, `rag`), sub-config collapse (`~284` `*_text_model`/`*_vision_model` types), non-Transformers `library_name` manifest routing (`sentence-transformers` `modules.json`, `open_clip`, `peft`, `diffusers`, `timm`, `nemo`, `pyannote`), `architectures[0]` task-head classification, `quantization_config`/`auto_map` diagnostics, and granular support states (`metadata_detected` -> `roundtrip_or_fixture_tested`).

> **Compatibility Migration Note:** Existing rows below stay stable during migration; items moving into dedicated families (`text.timeseries_*` -> `time_series.*`, `diffusion.*` -> `vision/video/audio/spatial_3d.*`, `science.*` -> `bio_omics.*`/`graph.*`/`tabular.*`/`science_physics.*`, `control.*` -> `robotics_control.*`/`world_models.*`, and `structural.safetensors_hierarchy` -> `inspection_mode.structural_checkpoint_tree`) will keep compatibility aliases cleanly.

### Pipeline Coverage Summary (Audited Baseline Snapshot)
- **Total Catalogued Subfamilies:** `65`
- **`[x]` Fully Automated Subfamilies:** `13` (`text`: 7, `vision`: 2, `multimodal`: 3, `structural`: 1)
- **`[~]` Partial / Header-Only Structural Fallback:** `19` (`text`: 4, `vision`: 5, `multimodal`: 4, `diffusion`: 5, `science`: 1)
- **`[ ]` Not Yet Supported (Planned):** `33` (`text`: 7, `vision`: 5, `multimodal`: 2, `audio`: 10, `diffusion`: 3, `science` & `control`: 6)

### 1.1 `text` — Text, Sequence & Time-Series Transformers

| Status | Subfamily ID | Computational Topology & Key Primitives | Auto-Recognition Signals (`config.json` / Headers) | Canonical Example Models | Pipeline Gap (if `[~]` / `[ ]`) |
| :---: | --- | --- | --- | --- | --- |
| `[x]` | `text.causal_dense_llm` | Decoder-only causal self-attention (MHA/GQA/MQA, sliding window, RoPE/NoPE/ALiBi/learned), Pre/Post/Sandwich norm, dense/gated MLP | `ForCausalLM`, dense hidden+layers without vision/audio/MoE/SSM | Llama 2–3.3, Qwen 2/2.5/3, Gemma 2/3 Text, OLMo 2/3, SmolLM2/3, Mistral, Phi-3/4, BLOOM, GPT-2, OPT | Full parity |
| `[x]` | `text.causal_parallel_block` | Parallel residual block (`Attn(Norm(x)) + MLP(Norm(x))`), shared or dual parallel LayerNorm | `parallel_attn`, `use_parallel_residual`, `gpt_neox`/`falcon`/`gptj`/`codegen`/`phi`/`cohere` | Falcon-7B, Pythia / GPT-NeoX, GPT-J, CodeGen, Phi-1/2, Cohere | Full parity |
| `[x]` | `text.causal_moe` | Sparse top-k routed Mixture-of-Experts (`experts.*` stacked 3D or indexed) + optional shared expert & dense prefix | `num_experts` / `n_routed_experts` / `num_local_experts` (`> 1`) | Qwen 3 MoE, Mixtral 8x7B, GLM-4 MoE, GPT-OSS-20B, MiniCPM5 MoE, DBRX, Arctic | Full parity (`router_aux_bias` unmapped on MiniCPM5) |
| `[x]` | `text.causal_mla` | Multi-Head Latent Attention (`kv_lora_rank`, `q_lora_rank`, decoupled `qk_rope_head_dim`) + routed/shared MoE | `kv_lora_rank`, `qk_nope_head_dim`, `deepseek_v2`/`deepseek_v3` | DeepSeek-V2 / V2-Lite / V3 / R1 | Full parity (incl. FP8 `weight_scale_inv`) |
| `[~]` | `text.sparse_indexer_llm` | Sparse top-k token indexer attention + multi-stream Hyper-Connections (`hc_mult`) | `index_head_dim`, `index_topk`, `deepseek_v32`/`deepseek_v4` | DeepSeek-V3.2, DeepSeek-V4 | Qwen 4 `indexBudget` scaffold exists; `deepseek_v32` / `hc_mult` dedicated tensor mapping pending |
| `[~]` | `text.hybrid_linear_attention` | Interleaved Gated DeltaNet / Gated Linear Attention / RetNet layers + periodic full causal GQA | `linear_conv_kernel_dim`, `linear_num_value_heads`, `layer_types` (`linear_attention`), `qwen3_next`, `kimi_linear` | Qwen 3.5 / Qwen 4, Qwen 3 Next, Kimi-Linear, GLA, RetNet | Qwen 3.5 & Qwen 4 Gated DeltaNet `[x]`; generic RetNet/GLA/`qwen3_next`/`kimi_linear` wiring partial |
| `[ ]` | `text.pure_ssm_mamba` | Attention-free Selective State Space blocks (`conv1d` + `dt_proj`/`A_log`/`D` SSM scan, linear-time `O(N)`) | `mamba` / `mamba2`, `d_state`/`state_size`, `expand` without attention heads | Mamba 130M–2.8B, Mamba-2, StripedHyena | Needs SSM recurrent-state IR primitive & 2D/3D diagram (`structural` only via SafeTensors) |
| `[ ]` | `text.hybrid_ssm_transformer` | Interleaved Transformer self-attention + Mamba/SSM layers + MoE | `jamba`, `zamba`, `bamba`, `layers_block_type` mixing `attention` + `mamba` | Jamba 1.5, Zamba2, Bamba, Samba | Needs mixed Attention+SSM hybrid stack template |
| `[ ]` | `text.linear_rnn_xlstm` | Constant-memory `O(1)` vector/matrix recurrent mixers (RWKV WKV delta rule, xLSTM `mLSTM`/`sLSTM`, RG-LRU) | `rwkv`/`rwkv7`, `xlstm`, `recurrentgemma` (`griffin`) | RWKV-6 / RWKV-7 Goose, xLSTM-7B, RecurrentGemma | Needs recurrent matrix-state block template |
| `[ ]` | `text.ttt_test_time_training` | Hidden-state weights adapted during forward pass via inner gradient updates | `ttt_linear`, `ttt_mlp`, `mini_batch_size` | TTT-Linear, TTT-MLP | Experimental; not yet modeled |
| `[x]` | `text.encoder_only_postln` | Bidirectional non-causal MHA, Post-LN, learned/relative position + `[CLS]` pooler / MLM / classifier head | `bert`, `roberta`, `xlm-roberta`, `deberta`, `mpnet`, `distilbert`, `albert`, `electra`, `ernie` | all-MiniLM-L6-v2, BGE, BGE-M3, RoBERTa, XLM-R, DeBERTa-v3, DistilBERT, MPNet | Full parity (Batch B) |
| `[x]` | `text.encoder_only_rope` | Bidirectional Pre-LN / Post-LN encoders with RoPE, local+global alternating attention, gated MLP (`Wqkv`) | `modernbert`, `nomic_bert`, `gte` | ModernBERT, Granite-Embedding-R2, Nomic-Embed-v1.5, GTE-Multilingual | Full parity (Batch B) |
| `[x]` | `text.encoder_decoder` | Dual-tower Bidirectional Encoder Stack -> Cross-Attention Bridge -> Causal Decoder Stack | `is_encoder_decoder: true` without vision/audio frontend (`t5`, `mt5`, `umt5`, `bart`, `mbart`) | T5, mT5, Flan-T5, BART, mBART | Full parity (Batch C) |
| `[ ]` | `text.prefix_lm` | Non-causal bidirectional prompt prefix + causal continuation in a single decoder stack | `glm` (ChatGLM) / `ul2` prefix attention flags | UL2, ChatGLM-6B | Needs text-prefix mask rendering (`gemma3` has image-prefix mask only) |
| `[ ]` | `text.discrete_diffusion_lm` | Masked/discrete text diffusion with iterative parallel unmasking instead of causal next-token AR | `llada`, `dream`, `mdlm`, diffusion mask token metadata | LLaDA-8B / LLaDA2-MoE, Dream-7B, MDLM, SEDD | Needs iterative denoising unmask loop + non-causal walkthrough |
| `[ ]` | `text.byte_latent_tokenizer_free` | Tokenizer-free raw byte streams grouped dynamically into entropy-based latent patches | `blt`, dynamic byte-patcher / local encoder + latent transformer | Byte Latent Transformer (BLT), ByT5, MEGABYTE | Dynamic entropy patching not yet modeled |
| `[~]` | `text.timeseries_encoder` | Continuous time-series patching/binning + bidirectional/grouped-variate encoder | `Chronos2Model`, `MoiraiForecast`, `time_encoding_scale` | Chronos-2 (`[x]`), Salesforce Moirai | `Chronos2Model` `[x]`; `Moirai` multi-patch variate mixer `[ ]` |
| `[~]` | `text.timeseries_seq2seq_decoder` | Time-series patch encoder-decoder or patched decoder-only probabilistic quantile/point forecaster | `ChronosBoltModelForForecasting`, `timesfm`, `lag_llama`, `ttm` | Chronos-Bolt (`[x]`), Google TimesFM, Lag-Llama, Granite TTM | `ChronosBolt` `[x]`; `TimesFM`/`Lag-Llama`/`TTM` `[ ]` |

### 1.2 `vision` — Vision Encoders, Detectors, Segmenters & 3D Geometry

| Status | Subfamily ID | Computational Topology & Key Primitives | Auto-Recognition Signals | Canonical Example Models | Pipeline Gap (if `[~]` / `[ ]`) |
| :---: | --- | --- | --- | --- | --- |
| `[x]` | `vision.isotropic_vit` | Equal-width patch embed + `[CLS]`/registers + learned/2D-RoPE pos + bidirectional MHA + LayerScale + pooler/classifier | `vit`, `clip_vision_model`, `dinov2`, `pixtral`, `intern_vit_6b` | ViT-Base, CLIP-ViT, DINOv2 (+Registers), InternViT, Pixtral Vision | Full parity |
| `[x]` | `vision.siglip_naflex_pooler` | `[CLS]`-free Conv2d or linear NaFlex patch embed + Multihead Attention Pooling (`MAP`) readout | `siglip`, `siglip2`, `siglip_vision_model`, `siglip2_vision_model` | SigLIP-SO400M, SigLIP2-Base-NaFlex | Full parity |
| `[~]` | `vision.hierarchical_transformer` | 4-stage spatial downsampling pyramid with increasing channels & local shifted-window / grouped attention | Array-valued `dim_embed` / `depths` / `num_heads` / `embed_dim` (`swin`, `swinv2`, `davit`, `pvt`, `segformer`) | Swin, SwinV2, DaViT (`Florence-2`), SegFormer, PVT | `DaViT` (Florence-2) & `swinv2` parse; dedicated 4-stage spatial pyramid UI pending |
| `[~]` | `vision.windowed_plus_global_vit` | Dense Vision Transformer interleaving local window attention blocks with global attention blocks | `num_global_layers` (`mllama`), `fullatt_block_indexes` (`qwen_vl`), `window_size` + `global_attn_indexes` | Llama-3.2-Vision (`mllama_vision_model`), Qwen2.5-VL Vision, ViTDet, SAM ViT | Supported for Mllama & Qwen-VL; standalone SAM ViT / ViTDet `[ ]` |
| `[~]` | `vision.modern_cnn` | Patch-stem depthwise-separable large-kernel (7x7) ConvNet stages + Inverted Bottleneck + LayerNorm/GRN | `convnext`, `convnextv2`, `internimage` | ConvNeXt, ConvNeXt-V2, InternImage | Header-only `structural` fallback (`[ ]` semantic ConvNet diagram) |
| `[~]` | `vision.classical_cnn_timm` | Multi-stage Conv2d+BatchNorm residual/MBConv/CSP backbones (`timm`, TorchVision, Ultralytics) | `resnet`, `efficientnet`, `mobilenet_v3`, `densenet`, `timm_wrapper`, `yolo*` | ResNet-50, EfficientNetV2, MobileNetV4, YOLOv8/11 | `structural` fallback when ungated SafeTensors exist; `timm`/YOLO gaps |
| `[~]` | `vision.masked_image_pretraining` | Masked Image Modeling & Latent Joint-Embedding Predictive ViTs (Context Encoder + Predictor + Target) | `vit_mae`, `beit`, `ijepa`, `dinov3_vit`, decoder/predictor subconfig | DINOv3, MAE, BEiT, I-JEPA | Base ViT blocks render; MAE decoder / JEPA predictor asymmetry & `dinov3_vit` `[ ]` |
| `[ ]` | `vision.object_detection_set` | Multi-scale backbone -> Transformer Encoder-Decoder with object queries -> BBox + Class heads (DETR-style) | `num_queries`, `detr`, `deformable_detr`, `rt_detr`, `yolos`, `grounding_dino` | DETR, RT-DETR, Deformable-DETR, Grounding-DINO, Table-Transformer, YOLOS | Needs backbone -> query cross-attention detector template |
| `[ ]` | `vision.dense_segmentation` | Hierarchical backbone -> FPN / Multi-Scale Pixel Decoder -> Masked-Attention / MLP mask classification | `mask2former`, `maskformer`, `oneformer`, `segformer` (`decode_head`), `clipseg` | Mask2Former, OneFormer, SegFormer, CLIPSeg | Needs multi-scale pixel decoder + mask head diagram |
| `[ ]` | `vision.promptable_segmentation` | High-res Image Encoder + Prompt Encoder (points/boxes/masks) + Lightweight Two-Way Mask Decoder | `sam`, `sam_hq`, `sam2`, `sam3_video`, `prompt_encoder`, `mask_decoder` | SAM, SAM 2, SAM 3 | Needs Prompt+Mask Two-Way Decoder template |
| `[ ]` | `vision.depth_3d_geometry` | ViT/DINOv2 backbone -> DPT multi-scale reassemble head or alternating multi-view frame+global attention for 3D pointmaps | `dpt`, `depth_anything`, `depth_pro`, `dust3r`, `vggt` | Depth Anything 2/3, DepthPro, DUSt3R, VGGT-1B | Needs DPT head & Multi-view Alternating-Attention 3D pointmap template |
| `[ ]` | `vision.optical_flow_tracking` | Feature CNN/Transformer -> 4D All-Pairs Correlation Volume -> Recurrent GRU / Transformer Track Refiner | `raft`, `cotracker`, `tapir`, `unimatch` | RAFT, CoTracker, TAPIR | Iterative correlation lookup not modeled |

### 1.3 `multimodal` — CLIP Contrastive, VLMs, Video-LM, Any-to-Any & VLA

| Status | Subfamily ID | Computational Topology & Key Primitives | Auto-Recognition Signals | Canonical Example Models | Pipeline Gap (if `[~]` / `[ ]`) |
| :---: | --- | --- | --- | --- | --- |
| `[~]` | `multimodal.dual_contrastive` | Symmetric dual towers (`Image/Audio Encoder -> Linear Proj` & `Text Encoder -> Linear Proj`) aligned by InfoNCE / sigmoid contrastive loss | `CLIPModel`, `SiglipModel`, `Siglip2Model`, `ClapModel`, `AlignModel`, `vision_config` + text encoder without decoder LM | CLIP, SigLIP (dual), OpenCLIP, MetaCLIP, CLAP | Currently CLIP/SigLIP show Vision tower cleanly but omit Text tower; side-by-side dual-tower diagram pending |
| `[x]` | `multimodal.token_fusion_mlp` | Vision Encoder -> Linear / 2x-MLP / AvgPool Projector -> `<image>` Token Concat -> Causal LLM | `llava`, `llava_next`, `paligemma`, `gemma3`, `smolvlm` (`vision_config` + `text_config` + token concat) | LLaVA-1.5 / NeXT, PaliGemma, Gemma 3 VLM, SmolVLM2 | Full parity (incl. prefix-bidirectional mask) |
| `[x]` | `multimodal.spatial_merger_vlm` | Dynamic-resolution Conv3d/Conv2d Vision Tower -> `2x2` Spatial Merger / Pixel-Unshuffle -> M-RoPE / Dense / MoE / DeltaNet LLM | `qwen2_vl`, `qwen2_5_vl`, `qwen3_vl*`, `qwen3_5*`, `qwen4_moe`, `mistral3`, `internvl*` | Qwen2.5/3/3.5/3.6/4-VL, Mistral-Small-3.1, InternVL2.5 | Full parity (`glm5_next` & `qwen4_exp` partial heuristic) |
| `[x]` | `multimodal.cross_attention_vlm` | Local+Global Vision Side Tower -> Feature Projection -> Selected Decoder Gated Cross-Attention Layers | `mllama`, `flamingo`, `idefics`, `cross_attention_layers` | Llama-3.2-11B/90B-Vision, Flamingo, IDEFICS-1 | Full parity |
| `[~]` | `multimodal.vision_encoder_decoder` | Vision Backbone -> Optional Projection -> Bidirectional Encoder or Cross-Attention Text Decoder (OCR / Document / Captioning) | `florence2`, `VisionEncoderDecoderModel`, `donut`, `trocr`, `nougat`, `pix2struct` | Florence-2 (`[x]`), Donut, TrOCR, Nougat, Pix2Struct, GOT-OCR2 | `Florence-2` `[x]` (DaViT + BART); `Donut` / `TrOCR` / `Pix2Struct` `[ ]` |
| `[ ]` | `multimodal.multi_vision_backbone` | Dual or ensemble vision encoders (e.g., CLIP-L + SAM-ViT-B or ConvNeXt + ViT) concatenated through multi-projector fusion into LLM | `deepseek_vl_v2`, `unlimited_ocr`, `eagle`, dual vision subconfigs (`vision_config` array/high+low) | DeepSeek-VL2, Unlimited-OCR, Cambrian-1 | Blocked on dual vision encoder IR support |
| `[~]` | `multimodal.video_streaming_vlm` | Spatio-temporal frame sampling / Conv3d tubes / memory token compression feeding long-context video LLM | `qwen2_5_vl`/`qwen3_vl` (video) or `video_llava`, `llava_onevision`, `internvideo2` | Qwen2.5-VL Video, LLaVA-Video, VideoLLaMA-3 | Qwen Conv3d `[x]`; frame memory-bank compression VLMs `[ ]` |
| `[~]` | `multimodal.unified_any_to_any` | Native discrete/continuous multimodal tokenizers (Text + Vision + Audio inputs & outputs) inside one MoE/MoT or transformer backbone | `gemma4`, `qwen2_5_omni`, `qwen_omni`, `chameleon`, `janus`, `emu3` (`audio_config` + `vision_config` + `text_config`) | Gemma 4 (E4B / 26B / 31B), Qwen2.5-Omni, Chameleon, Janus-Pro, Emu3 | `gemma4` heuristic VLM only; Audio tower & native image/audio generation heads `[ ]` |
| `[ ]` | `multimodal.vla_robotics` | VLM Perception Backbone + Discretized Action Tokenizer OR Diffusion/Flow Action Expert Head predicting continuous robot trajectories | `openvla`, `pi0`, `octo`, `prismatic`, `action_head` / `action_expert` | OpenVLA, Pi0 (`pi-zero`), Octo, SmolVLA | Needs action-chunk / flow-head VLM extension |

### 1.4 `audio` — Speech-to-Text (ASR), Audio Encoders, TTS, Codecs & Music

| Status | Subfamily ID | Computational Topology & Key Primitives | Auto-Recognition Signals | Canonical Example Models | Pipeline Gap (if `[~]` / `[ ]`) |
| :---: | --- | --- | --- | --- | --- |
| `[ ]` | `audio.waveform_ssl_encoder` | Multi-layer Conv1d raw-waveform feature extractor -> Feature Projection -> Convolutional Relative Pos + Bidirectional Encoder (+ optional CTC head) | `wav2vec2`, `wav2vec2_conformer`, `hubert`, `wavlm`, `data2vec_audio` (`conv_dim`, `feat_extract_norm`) | Wav2Vec2-XLSR, WavLM-Large, HuBERT | Currently heuristic-misclassified as text LLM; queued Batch E |
| `[ ]` | `audio.mel_patch_encoder` | Log-Mel spectrogram -> 2D Patch Embed (ViT/Swin/HTSAT Conv/Window stages) -> Bidirectional Audio Classifier/Embedder | `ast`, `audio_spectrogram_transformer`, `beats`, `htsat` (`clap` audio branch) | AST, BEATs, CLAP-HTSAT Audio Tower | Queued Batch E |
| `[ ]` | `audio.asr_seq2seq` | Log-Mel Spectrogram -> 2× Conv1d Subsampling (`k=3`) -> Audio Encoder -> Cross-Attention Text Decoder | `whisper`, `speech_to_text`, `seamless_m4t`, `moonshine` (`num_mel_bins`) | Whisper (tiny–large-v3-turbo), Moonshine, SeamlessM4T | Currently heuristic-misclassified as text LLM; queued Batch E |
| `[ ]` | `audio.conformer_transducer` | Log-Mel -> FastConformer (Conv Subsampling + Macaron FFN + MHSA + Depthwise Conv) -> CTC / RNN-T / TDT Prediction Network + Joint | `parakeet`, `conformer`, `fastconformer`, `tdt`, `nemo` CTC/Transducer | NVIDIA Parakeet-TDT, Zipformer | Needs Conformer block + RNN-T Joint template |
| `[ ]` | `audio.speaker_diarization_vad` | SincNet / Conv1d acoustic frontend -> LSTM / ECAPA-TDNN / ResNet pooling -> Frame segmentation or speaker embeddings | `pyannote`, `ecapa_tdnn`, `wespeaker`, `xvector` | Pyannote Segmentation-3.0 / Diarization, WeSpeaker | No HF Transformer `config.json` / gated |
| `[ ]` | `audio.neural_codec_rvq` | Streaming Conv1d/SEANet Encoder -> Residual Vector Quantizer (RVQ / FSQ codebooks) -> ConvTranspose Decoder | `encodec`, `dac`, `mimi`, `snac`, `moshi` codec (`num_quantizers`, `codebook_size`) | Kyutai Mimi, Meta EnCodec, Descript DAC, SNAC | Needs 1D Conv-RVQ codec template |
| `[ ]` | `audio.ar_codec_tts_music` | Text/Audio Prompt -> Autoregressive Transformer / Dual-AR / Talker+Predictor over multi-codebook RVQ tokens -> Codec Decode | `qwen3_tts`, `musicgen`, `bark`, `parler_tts`, `moshi`, `fish_speech`, `chatterbox` | Qwen3-TTS, MusicGen, Parler-TTS, Fish-Speech, Bark, Moshi, Chatterbox | Explicitly rejected (`qwen3_tts`, `omnivoice`) until Batch E |
| `[ ]` | `audio.flow_diffusion_tts` | Non-AR Flow Matching DiT / ConvNeXt text-audio alignment OR Diffusion-in-Mel predicting acoustic features -> Vocoder | `f5_tts`, `e2_tts`, `matcha_tts`, `cosyvoice`, `xtts` | F5-TTS, E2-TTS, CosyVoice 2, Matcha-TTS, Coqui XTTS-v2 | Queued Batch E |
| `[ ]` | `audio.neural_vocoder` | Multi-period / multi-scale upsampling ConvTranspose + dilated ResBlocks or iSTFT/Fourier synthesis converting Mel/latents to waveform | `istftnet`, `hifigan`, `bigvgan`, `vocos`, `styletts2` (`plbert` + `istftnet`) | Kokoro-82M (StyleTTS2), Vocos-Mel-24kHz, BigVGAN | `Kokoro-82M` explicitly rejected rather than misparsed; queued Batch E |
| `[ ]` | `audio.enhancement_separation` | Short-Time Fourier (STFT) Complex Encoder -> Band-Split / Dual-Path RNN-Transformer -> Complex Mask Decoder + iSTFT | `demucs`, `bs_roformer`, audio-to-audio enhancement | Demucs, BS-RoFormer, Quail Voice Focus | Needs time-frequency separation diagram |

### 1.5 `diffusion` — Image, Video & 3D Generative Pipelines (via `model_index.json` / Sub-Containers)

| Status | Subfamily ID | Computational Topology & Key Primitives | Auto-Recognition Signals | Canonical Example Models | Pipeline Gap (if `[~]` / `[ ]`) |
| :---: | --- | --- | --- | --- | --- |
| `[~]` | `diffusion.latent_unet` | Frozen Text Encoder(s) -> Timestep + Cross-Attn Spatial U-Net (Down/Mid/Up ResNet+Attn stages) -> KL-VAE Decoder | `model_index.json` (`unet` + `vae` + `text_encoder*`) | SD 1.4/1.5, SD 2.1, SDXL, Kandinsky | Inspectable via header-only `structural` tree; dedicated U-Net + VAE denoising explainer pending (Batch G) |
| `[~]` | `diffusion.class_dit` | Patchified Latent Grid + AdaLN-Zero Diffusion Transformer (DiT / PixArt cross-attn) -> VAE | `model_index.json` or config with `DiTTransformer2DModel`, `PixArtTransformer2DModel` | DiT-XL/2, SiT, PixArt-Alpha / Sigma | Header-only `structural` tree; DiT flow template pending (Batch G) |
| `[~]` | `diffusion.mmdit_flow_matching` | Dual/Triple Text Encoders (CLIP+T5) -> Joint Multi-Modal DiT (`MMDiT` dual-stream + single-stream blocks, Rectified Flow) -> VAE | `model_index.json` (`FluxPipeline`, `StableDiffusion3Pipeline`, `AuraFlowPipeline`) | SD 3 / 3.5, FLUX.1 (dev/schnell), FLUX.2, AuraFlow | Header-only `structural` tree; MMDiT flow diagram pending (Batch G) |
| `[ ]` | `diffusion.consistency_distilled` | Few-step distilled noise-to-data schedulers / adversarial trajectory teachers (`LCM`, `Turbo`, `Lightning`, `MeanFlow`) | Distillation LoRA / scheduler metadata over UNet or DiT | LCM, SDXL-Turbo/Lightning, DMD2 | Needs distillation scheduler flow semantics |
| `[~]` | `diffusion.video_dit_flow` | Text Encoder (+ Image/Audio Cond) -> Causal 3D Video VAE -> Spatio-Temporal 3D-RoPE DiT (+ Audio Sync Vocoder) -> Video Decode | `model_index.json` (`WanPipeline`, `LTXPipeline`, `CogVideoXPipeline`, `MochiPipeline`, `HunyuanVideoPipeline`) | Wan 2.1/2.2, LTX-Video / LTX-2.5, CogVideoX, HunyuanVideo, Mochi | Header-only `structural` fallback when ungated (`LTX-2.5` gated) |
| `[ ]` | `diffusion.spatial_control_adapters` | Parallel Zero-Conv Encoder Copies / Cross-Attn Image Prompts / In-Context LoRAs injected into base UNet/DiT | `controlnet`, `ip_adapter`, `t2i_adapter`, `ic_lora` configs | ControlNet, IP-Adapter, T2I-Adapter, LTX IC-LoRAs | Conditioning injection overlay not yet modeled |
| `[~]` | `diffusion.audio_latent_diffusion` | Text Conditioning -> Spectrogram/Audio Latent UNet or DiT -> Audio VAE + Vocoder | `AudioLDMPipeline`, `StableAudioPipeline` | AudioLDM 2, Stable Audio Open | Header-only `structural` fallback only |
| `[ ]` | `diffusion.3d_nerf_gaussian_mesh` | Image/Text -> Sparse-View / 3D Structured Latent DiT (SLAT) -> Gaussian Splat / Triplane NeRF / Mesh Decoder | `trellis`, `triposr`, `lrm`, `instantmesh`, `point_e`, `shap_e` | TRELLIS, TripoSR, InstantMesh, LGM | 3D representation decoders (Gaussian/NeRF/Mesh) not modeled |

### 1.6 `science` & `control` — Biology, Physics, Graph, Tabular, RL & World Models

| Status | Subfamily ID | Computational Topology & Key Primitives | Auto-Recognition Signals | Canonical Example Models | Pipeline Gap (if `[~]` / `[ ]`) |
| :---: | --- | --- | --- | --- | --- |
| `[~]` | `science.protein_language_model` | Discrete amino-acid + multimodal structure/function tracks over bidirectional masked Transformer | `esm`, `esm2`, `esm3`, `progen` | ESM-2 (`[x]` RoBERTa-like), ESMC, ESM-3, ProGen2 | ESM-2 parses like `encoder_only`; ESM-3 multi-track structure/function tokens `[ ]` |
| `[ ]` | `science.biomolecular_folding` | Single+Pair Representation Evoformer / Pairformer (Triangle Attn + Outer Product Mean) -> Diffusion / IPA 3D Structure Head | `alphafold`, `esmfold`, `boltz`, pairformer weights | AlphaFold2, AlphaFold3, ESMFold, Boltz-1 | Needs Pairformer 2D edge-tensor + structure head template |
| `[ ]` | `science.molecular_equivariant_gnn` | Tensor-product spherical harmonics / SE(3)-equivariant GNN message passing over 3D atomic coordinates | `mace`, `equiformer`, `schnet`, `mattergen`, irreps/radius graph metadata | MACE, EquiformerV2, SchNet, MatterGen | Non-grid 3D spherical-harmonic graph ops not modeled |
| `[ ]` | `science.graph_transformer` | Node/Edge Transformer Attention with Centrality, Shortest-Path Distance & Laplacian Eigen-Encodings | `graphormer`, `gps`, `spatial_pos_encoder` | Microsoft Graphormer, GraphGPS | Needs graph attention bias diagram |
| `[ ]` | `science.tabular_icl_pfn` | Alternating feature-wise & row-wise Transformer Attention performing zero-shot in-context learning on synthetic priors | `tabpfn`, `ft_transformer`, `tabnet` | TabPFN / TabPFN-v2, TabPFN-TS, FT-Transformer | Needs two-axis (row × column) attention diagram |
| `[ ]` | `control.rl_decision_policy` | Return/Goal-conditioned trajectory sequence modeling OR CVAE Action Chunking / Diffusion Action Policy heads | `decision_transformer`, `act`, `diffusion_policy`, `lerobot` policy metadata | Decision Transformer, ACT, Diffusion Policy | Needs state-action-reward trajectory template |
| `[ ]` | `control.world_model_jepa` | Latent-space dynamics predictor (V-JEPA) or interactive tokenized real-time frame/action world simulator (Genie / DIAMOND) | `vjepa`, `vjepa2`, `genie`, world-model tokenizer + dynamics transformer | Meta V-JEPA 2, DeepMind Genie 3/4, DIAMOND, IRIS | Needs world-dynamics predictor + action loop template |

### 1.7 `structural` — Universal Header-Only Inspection Mode *(Target: `inspection_mode.structural_checkpoint_tree`)*

> **Taxonomy Note:** In the expanded unified taxonomy (`P0`), `structural` is reclassified from a domain family into an explicit **Inspection Mode** (`inspection_mode.structural_checkpoint_tree`) orthogonal to domain families so header-only fallback is never conflated with semantic architecture verification.

| Status | Subfamily / Mode ID | Computational Topology & Key Primitives | Auto-Recognition Signals | Canonical Example Models | Pipeline Gap |
| :---: | --- | --- | --- | --- | --- |
| `[x]` | `structural.safetensors_hierarchy` *(-> `inspection_mode.structural_checkpoint_tree`)* | Bounded HTTP `Range` / local `File.slice` JSON header inspection (zero weights loaded), prefix module grouping & repeated-layer hash collapsing across 2D, 3D Atlas, and Tour | Any multi-container Diffusers / `timm` / custom Hugging Face repo or local `.safetensors` lacking recognized Transformer `config.json` | SDXL, Flux (ungated), `timm` ResNet/ConvNeXt, arbitrary checkpoints | Complete structural hierarchy (`structuralAtlas`, `structuralSemantic`, `walkthroughSteps`); lacks domain math formulas when config unrecognized |

---

## 2. Currently Supported Semantic Architectures (`spec.ts` & `spec.py`)

### Text Decoders (`modality: 'llm'`)
- [x] **Llama 2 / 3 / 3.1 / 3.2 / SmolLM2** (`llama` — Pre-RMSNorm, GQA/MHA, RoPE, SwiGLU)
- [x] **Qwen 2 / 2.5** (`qwen2` — QKV bias, GQA, Pre-RMSNorm, SwiGLU)
- [x] **Qwen 3 & Qwen 3 MoE** (`qwen3`, `qwen3_moe` — per-head QK-Norm, sparse routed MoE + dense prefix)
- [x] **Qwen 3 Next** (`qwen3_next` — hybrid metadata annotations; standard attention/MLP visual)
- [x] **DeepSeek-V2 / V3 / R1 / Lite** (`deepseek_v2`, `deepseek_v3` — MLA latent attention, routed + shared experts, FP8 `weight_scale_inv`)
- [x] **Mistral Dense & Mixtral** (`mistral`, `mixtral` — sliding-window attention, sparse local experts)
- [x] **Gemma 2 & Gemma 3 Text** (`gemma2`, `gemma3_text` — 4-Norm Sandwich, alternating/periodic sliding-window, QK-Norm)
- [x] **OLMo 2 & OLMo 3** (`olmo2`, `olmo3` — Post-Norm + full-width QK-Norm; OLMo 3 layer-aware sliding masks)
- [x] **SmolLM3** (`smollm3` — GQA, mixed RoPE/NoPE layers, tied embeddings on 3B)
- [x] **GLM-4 & GLM-4 MoE** (`glm`, `glm4_moe` — sparse MoE + routed/shared experts)
- [x] **GPT-OSS** (`gpt_oss` — GQA + sparse MoE)
- [x] **Phi-3 / Phi-4** (`phi3`, `phi4` — fused `qkv_proj` + fused `gate_up_proj`)
- [x] **Parallel Block Family** (`falcon`, `gpt_neox`, `gptj`, `codegen`, `phi`, `cohere` — parallel attn+MLP residual)
- [x] **Classic Non-Gated Decoders** (`gpt2`, `opt` — Conv1D/2-layer MLP, learned pos embed)
- [x] **BLOOM (`bloom`)** — Full TS & Python parity (`n_embed` alias, ALiBi, fused `query_key_value`, `dense`, `dense_h_to_4h`/`dense_4h_to_h`, `h.*` & `word_embeddings` mapping; visually verified on `bigscience/bloom-560m`).

### Bidirectional Text Encoders (`modality: 'encoder_only'`)
- [x] **BERT / RoBERTa / XLM-RoBERTa / CamemBERT / Contriever** (`bert`, `roberta`, `xlm-roberta`, `camembert`, `ernie` — bidirectional non-causal attention, zero KV cache, Post-LN, `.beta`/`.gamma` & `encoder.layer.*` mapping, `[CLS]` Pooler / Masked LM / Classifier heads)
- [x] **MPNet / DistilBERT / ALBERT / ELECTRA / DeBERTa-v2** (`mpnet`, `distilbert`, `albert`, `electra`, `deberta`, `deberta-v2` — relative/learned position encodings, `hidden_dim` intermediate key & `q_lin/lin1` mapping on DistilBERT, bidirectional non-causal attention)
- [x] **ModernBERT** (`modernbert` — Pre-LN, GeGLU `Wi` + fused `Wqkv`, local sliding-window + periodic global RoPE)
- [x] **NomicBERT & GTE Multilingual** (`nomic_bert`, `gte` — RoPE bidirectional encoders, SwiGLU `fc11/fc12/fc2` & GeGLU `up_gate_proj` + fused `Wqkv`)
- [x] **Chronos-2 Time-Series Encoder** (`t5` / `Chronos2Model` — bidirectional time+group attention, `input_patch_embedding` / `output_patch_embedding`, `d_kv`, RoPE)

### Encoder-Decoder & Vision-Seq2Seq (`modality: 'encoder_decoder'`)

- [x] Check BART projection counts with different encoder and decoder head counts, both with inferred widths and with explicit `head_dim` or `d_kv`.
- [x] **T5 / mT5 / Chronos-Bolt** (`t5`, `mt5`, `umt5` / `T5ForConditionalGeneration`, `ChronosBoltModelForForecasting` — bidirectional encoder stack + cross-attention causal decoder stack, `d_kv`, relative bias / patch I/O)
- [x] **Florence-2** (`florence2` / `Florence2ForConditionalGeneration` — 4-stage DaViT vision encoder + `image_projection` + Post-LN BART encoder/decoder)

### Universal Structural Fallback (`modality: 'structural'`)
- [x] **Multi-Container Diffusers, `timm` CNNs & Local `.safetensors`** (`model_index.json`, `timm`, multi-container repos, browser local checkpoint files — structural hierarchy with repeat collapsing across 2D, 3D, and Tour)

### Pure Vision Encoders (`modality: 'vision'`)
- [x] **ViT** (`vit` / `ViTModel`, `ViTForImageClassification`)
- [x] **CLIP Vision** (`clip`, `clip_vision_model` / `CLIPModel`, `CLIPVisionModel*`)
- [x] **DINOv2 (+ Registers)** (`dinov2`, `dinov2_with_registers` — `[CLS]` + registers + LayerScale)
- [x] **Pixtral Standalone Vision & InternViT** (`pixtral`, `intern_vit_6b`, `internvl_vision`)
- [x] **SigLIP / SigLIP2** (`siglip`, `siglip2`, `siglip_vision_model`, `siglip2_vision_model` — full TS & Python `spec.py` parity for `to_diff_dict()` defaults, NaFlex linear `patch_embedding` `[D_v, C*P*P]`, and `position_embedding` token-count sync; visually verified on `google/siglip2-base-patch16-naflex`)

### Vision-Language Models (`modality: 'vlm'`)
- [x] **Qwen2-VL / Qwen2.5-VL** (`qwen2_vl`, `qwen2_5_vl` — Conv3d, 2x2 `qwen_spatial_merger`, 3D M-RoPE)
- [x] **Qwen3-VL / Qwen3-VL-MoE** (`qwen3_vl`, `qwen3_vl_moe` — `qwen_spatial_merger`, stacked 3D MoE)
- [x] **Qwen3.5 / Qwen3.6 MoE / Qwen4 MoE** (`qwen3_5`, `qwen3_5_moe`, `qwen4_moe` — Gated DeltaNet + full attention + n-gram/MTP support)
- [x] **Gemma 3 VLM** (`gemma3` — `gemma3_avg_pool_proj` + `prefix_bidirectional` image mask)
- [x] **Llama-3.2-Vision / Mllama** (`mllama` — gated cross-attention side tower)
- [x] **Mistral3 / Pixtral VLM** (`mistral3`, `pixtral` — `pixtral_patch_merger`)
- [x] **LLaVA-1.5 / NeXT / OneVision & PaliGemma** (`llava`, `llava_next`, `paligemma`)
- [x] **InternVL 2 / 2.5** (`internvl_chat`, `internvl` — `pixel_unshuffle_mlp`)

---

## 3. Roadmap Queue: Adding Support One by One

Out of the **100 most downloaded & top Hugging Face models** audited below:
- **`[x]` Fully Supported:** 56 semantic models (plus Diffusers/`timm`/non-Transformers `.safetensors` pipelines inspectable via `structural` auto-discovery)
- **`[~]` Partial / Misclassified / Heuristic Fallback:** 12 models
- **`[ ]` Unsupported / Diffusers / Gated:** 32 models

Recommended execution order to unlock the highest real-world Hugging Face coverage first:

1. **Batch A — Parser Bugs & TS/Python Parity Fixes** *(Completed)*
   - [x] Fix `bloom` (`n_embed` alias, ALiBi, fused `query_key_value`, `h.*` & `word_embeddings` SafeTensors map in `spec.ts`/`spec.py`/`mapping.ts`/`mapping.py`).
   - [x] Fix `siglip` / `siglip2` (`siglip_vision_model`) in `backend/app/engine/spec.py` (`SiglipModel` / `SiglipVisionConfig` `to_diff_dict()` defaults) + linear `patch_embedding` verification (`siglip2-base-patch16-naflex`).
   - [x] Fix `swinv2` list-valued `num_heads` / `patch_size` handling in `spec.ts` & `spec.py`, and prevent non-LLM TTS/custom configs (`Kokoro-82M`, `OmniVoice`, `Qwen3-TTS`) from silently matching fallback `n_layer`.
2. **Batch B — Bidirectional Text Encoders (`encoder_only` Modality — 24 of Top 100 Models)** *(Completed)*
   - [x] Introduce `modality: 'encoder_only'` (`is_causal: false`, `kv_cache_per_token_bytes: 0`, post-LN vs pre-LN, masked-LM / pooling / classifier heads) for `bert`, `xlm-roberta`, `roberta`, `mpnet`, `modernbert`, `nomic_bert`, `gte`, `deberta`, `deberta-v2`, `distilbert`, `camembert`, `albert`, `electra`, `ernie` across TS & Python, 2D semantic diagrams, 3D Atlas, and Live Explanation tour.
3. **Batch C — Encoder-Decoder & Vision-Seq2Seq (`encoder_decoder` Modality)** *(Completed)*
   - [x] Add two-stack Encoder + Decoder cross-attention topology for `t5` (`google-t5/t5-small`, `autogluon/chronos-2`, `chronos-bolt-small`) and `florence2` (`DaViT` vision tower + `BART` seq2seq) on top of unified `ArchitectureIR` and modular `t5AndSeq2Seq` family plugin.
4. **Batch D — Frontier 2025/2026 LLMs & VLMs (Dedicated Specs & SafeTensors Maps)**
   - [ ] `deepseek_v32` (`index_head_dim` / `index_topk` Sparse Indexer Attention).
   - [ ] `deepseek_v4` & `deepseek_v41` (Hyper-Connections `hc_mult`, indexer attention, DeepSeek V4.1 vision tower).
   - [ ] `gemma4` (`Gemma4ForConditionalGeneration` any-to-any / VLM vision+audio towers, Per-Layer Embeddings, MoE).
   - [ ] `glm_moe_dsa` & `glm5_next` (`GlmMoeDsaForCausalLM`, `Glm5NextForConditionalGeneration`).
   - [ ] `qwen4_exp` (`Qwen/Qwen3.8-Flash-Next`), `kimi_k3` (`kimi_linear` + `sd2_tpool` vision), `deepseek_vl_v2` / `unlimited_ocr` (dual CLIP-L + SAM-ViT-B vision encoder).
5. **Batch E — Audio, Speech & TTS (`audio` Modality)**
   - [ ] `whisper` (log-Mel conv stem + audio encoder + cross-attention text decoder).
   - [ ] `wav2vec2` & `wavlm` (Conv1d waveform feature extractor + Transformer encoder).
   - [ ] `clap` (HTSAT audio tower + text encoder) & `qwen3_tts` / `xtts` / `omnivoice`.
6. **Batch F — Hierarchical Vision, Segmentation, Object Detection & `timm`**
   - [ ] `swinv2`, `dinov3_vit`, `segformer`, `detr` / `table-transformer` / `rt_detr`, `mask2former` / `oneformer` / `clipseg`, `yolos`.
   - [ ] `timm` / `timm_wrapper` CNN & Vision backbones (`resnet`, `efficientnetv2`, `convnext`).
7. **Batch G — Diffusion / Flow-Matching Image & Video Pipelines (`model_index.json`)**
   - [ ] Support inspecting `model_index.json` multi-component pipelines (`unet` / `transformer` DiT + `vae` + `text_encoder`s) for `SDXL`, `FLUX.1`, `SD 1.4`, `LTX-2.5`, `MiniMax-H3`, `Z-Image-Turbo`.
8. **Batch H — Gated Repositories & Non-HF Containers**
   - [ ] Clear container messaging / optional user HF token flow for gated models (`Llama-3.1`, `Llama-3`, `FLUX.1`, `SAM 3`, `Pyannote`, `SD3`) and non-`config.json` repos (`CoreML`, `CTranslate2`, `Ultralytics`, `GGUF`, `Pyannote`).

---

## 4. Top 100 Most Downloaded & Top Hugging Face Models Checklist

Ranked by live Hugging Face Hub downloads (Top 90 distinct canonical repositories) plus Top 10 highest-liked flagship models not already in the download top 90. Quantized/GGUF/ONNX/ComfyUI single-file mirrors are excluded here when the canonical model is tracked. Snapshot captured **2026-12-13**.

| # | Status | Model ID | Downloads | Likes | Pipeline Tag | `model_type` / Architecture | Verified Status & Next Action |
| --- | --- | --- | ---: | ---: | --- | --- | --- |
| 1 | `[x]` | [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | 148.36M | 5,914 | `sentence-similarity` | `bert` / `BertModel` | Supported — `encoder_only` (`bert`, bidirectional, pooler) |
| 2 | `[x]` | [autogluon/chronos-2](https://huggingface.co/autogluon/chronos-2) | 114.65M | 49 | `time-series-forecasting` | `t5` / `Chronos2Model` | Supported — `encoder_only` bidirectional time+group attention + patch I/O |
| 3 | `[ ]` | [argmaxinc/whisperkit-coreml](https://huggingface.co/argmaxinc/whisperkit-coreml) | 104.86M | 225 | `automatic-speech-recognition` | `-` / `-` | Unsupported — CoreML model bundle without HF Transformer `config.json` |
| 4 | `[x]` | [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) | 49.86M | 331 | `text-ranking` | `bert` / `BertForSequenceClassification` | Supported — `encoder_only` (`bert`, bidirectional, classifier) |
| 5 | `[x]` | [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) | 39.26M | 586 | `feature-extraction` | `bert` / `BertModel` | Supported — `encoder_only` (`bert`, bidirectional, pooler) |
| 6 | `[x]` | [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) | 36.26M | 3,683 | `sentence-similarity` | `xlm-roberta` / `XLMRobertaModel` | Supported — `encoder_only` (`xlm-roberta`, bidirectional, pooler) |
| 7 | `[x]` | [openai-community/gpt2](https://huggingface.co/openai-community/gpt2) | 31.35M | 3,807 | `text-generation` | `gpt2` / `GPT2LMHeadModel` | Supported — `llm` (`gpt2`) |
| 8 | `[x]` | [google-bert/bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) | 29.38M | 2,845 | `fill-mask` | `bert` / `BertForMaskedLM` | Supported — `encoder_only` (`bert`, bidirectional, masked LM) |
| 9 | `[x]` | [sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) | 23.19M | 1,405 | `sentence-similarity` | `bert` / `BertModel` | Supported — `encoder_only` (`bert`, bidirectional, pooler) |
| 10 | `[x]` | [BAAI/bge-large-en-v1.5](https://huggingface.co/BAAI/bge-large-en-v1.5) | 17.51M | 701 | `feature-extraction` | `bert` / `BertModel` | Supported — `encoder_only` (`bert`, bidirectional, pooler) |
| 11 | `[x]` | [sentence-transformers/all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) | 17.20M | 1,328 | `sentence-similarity` | `mpnet` / `MPNetForMaskedLM` | Supported — `encoder_only` (`mpnet`, bidirectional, masked LM) |
| 12 | `[x]` | [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | 16.96M | 1,087 | `text-generation` | `qwen3` / `Qwen3ForCausalLM` | Supported — `llm` (`qwen3`) |
| 13 | `[~]` | [jonatasgrosman/wav2vec2-large-xlsr-53-japanese](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-japanese) | 16.18M | 67 | `automatic-speech-recognition` | `wav2vec2` / `Wav2Vec2ForCTC` | Partial — `wav2vec2` audio/speech model parsed generically as causal text `llm` |
| 14 | `[x]` | [openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32) | 15.73M | 1,058 | `zero-shot-image-classification` | `clip` / `CLIPModel` | Supported — `vision` (`clip`) |
| 15 | `[x]` | [google-t5/t5-small](https://huggingface.co/google-t5/t5-small) | 15.57M | 634 | `translation` | `t5` / `T5ForConditionalGeneration` | Supported — `encoder_decoder` (bidirectional encoder + cross-attn decoder) |
| 16 | `[x]` | [microsoft/Florence-2-base](https://huggingface.co/microsoft/Florence-2-base) | 15.37M | 427 | `image-text-to-text` | `florence2` / `Florence2ForConditionalGeneration` | Supported — `encoder_decoder` (DaViT vision tower + `image_projection` + BART seq2seq) |
| 17 | `[~]` | [deepseek-ai/DeepSeek-V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2) | 15.01M | 1,539 | `text-generation` | `deepseek_v32` / `DeepseekV32ForCausalLM` | Partial (Heuristic) — `llm` (`deepseek_v32` uses generic fallback; add dedicated sublayer/mapping) |
| 18 | `[ ]` | [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | 14.03M | 7,503 | `text-to-speech` | `-` / `-` | Unsupported — StyleTTS2 (`istftnet`/`plbert`) explicitly rejected rather than false-positive parsed as `llm` |
| 19 | `[x]` | [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | 13.09M | 1,249 | `text-classification` | `xlm-roberta` / `XLMRobertaForSequenceClassification` | Supported — `encoder_only` (`xlm-roberta`, bidirectional, classifier) |
| 20 | `[x]` | [Qwen/Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B) | 12.84M | 573 | `text-generation` | `qwen3` / `Qwen3ForCausalLM` | Supported — `llm` (`qwen3`) |
| 21 | `[ ]` | [ai-coustics/quail-voice-focus](https://huggingface.co/ai-coustics/quail-voice-focus) | 12.65M | 33 | `audio-to-audio` | `-` / `-` | Unsupported — Custom audio-enhancement config without HF Transformer layer keys |
| 22 | `[x]` | [Alibaba-NLP/gte-multilingual-base](https://huggingface.co/Alibaba-NLP/gte-multilingual-base) | 12.63M | 388 | `sentence-similarity` | `gte` / `GteModel` | Supported — `encoder_only` (`gte`, RoPE, GeGLU, bidirectional) |
| 23 | `[x]` | [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | 11.97M | 1,868 | `text-generation` | `qwen3` / `Qwen3ForCausalLM` | Supported — `llm` (`qwen3`) |
| 24 | `[x]` | [amazon/chronos-2](https://huggingface.co/amazon/chronos-2) | 11.86M | 513 | `time-series-forecasting` | `t5` / `Chronos2Model` | Supported — `encoder_only` bidirectional time+group attention + patch I/O |
| 25 | `[ ]` | [audio-cpp/audio.cpp-gguf](https://huggingface.co/audio-cpp/audio.cpp-gguf) | 11.01M | 364 | `text-to-speech` | `-` / `-` | Unsupported — No HF `config.json` (`audio.cpp`) |
| 26 | `[x]` | [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) | 10.70M | 441 | `sentence-similarity` | `bert` / `BertModel` | Supported — `encoder_only` (`bert`, bidirectional, pooler) |
| 27 | `[ ]` | [Systran/faster-whisper-small](https://huggingface.co/Systran/faster-whisper-small) | 9.27M | 92 | `automatic-speech-recognition` | `-` / `-` | Unsupported — CTranslate2 Whisper weights without HF Transformer `config.json` |
| 28 | `[x]` | [ibm-granite/granite-embedding-small-english-r2](https://huggingface.co/ibm-granite/granite-embedding-small-english-r2) | 8.85M | 99 | `feature-extraction` | `modernbert` / `ModernBertModel` | Supported — `encoder_only` (`modernbert`, Pre-LN, GeGLU, local/global RoPE) |
| 29 | `[x]` | [nomic-ai/nomic-embed-text-v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) | 8.84M | 921 | `sentence-similarity` | `nomic_bert` / `NomicBertModel` | Supported — `encoder_only` (`nomic_bert`, SwiGLU, RoPE, bidirectional) |
| 30 | `[x]` | [sentence-transformers/paraphrase-multilingual-mpnet-base-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-mpnet-base-v2) | 8.82M | 493 | `sentence-similarity` | `xlm-roberta` / `XLMRobertaModel` | Supported — `encoder_only` (`xlm-roberta`, bidirectional, pooler) |
| 31 | `[x]` | [BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) | 8.57M | 466 | `feature-extraction` | `bert` / `BertModel` | Supported — `encoder_only` (`bert`, bidirectional, pooler) |
| 32 | `[x]` | [facebook/contriever](https://huggingface.co/facebook/contriever) | 8.25M | 88 | `-` | `bert` / `Contriever` | Supported — `encoder_only` (`bert`, bidirectional, pooler) |
| 33 | `[x]` | [intfloat/multilingual-e5-large](https://huggingface.co/intfloat/multilingual-e5-large) | 8.07M | 1,269 | `feature-extraction` | `xlm-roberta` / `XLMRobertaModel` | Supported — `encoder_only` (`xlm-roberta`, bidirectional, pooler) |
| 34 | `[x]` | [FacebookAI/xlm-roberta-base](https://huggingface.co/FacebookAI/xlm-roberta-base) | 7.66M | 899 | `fill-mask` | `xlm-roberta` / `XLMRobertaForMaskedLM` | Supported — `encoder_only` (`xlm-roberta`, bidirectional, masked LM) |
| 35 | `[ ]` | [Bingsu/adetailer](https://huggingface.co/Bingsu/adetailer) | 7.38M | 758 | `-` | `-` / `-` | Unsupported — No HF `config.json` (`ultralytics`) |
| 36 | `[x]` | [Snowflake/snowflake-arctic-embed-l-v2.0](https://huggingface.co/Snowflake/snowflake-arctic-embed-l-v2.0) | 7.27M | 261 | `sentence-similarity` | `xlm-roberta` / `XLMRobertaModel` | Supported — `encoder_only` (`xlm-roberta`, bidirectional, pooler) |
| 37 | `[x]` | [google/vit-base-patch16-224](https://huggingface.co/google/vit-base-patch16-224) | 7.25M | 1,040 | `image-classification` | `vit` / `ViTForImageClassification` | Supported — `vision` (`vit`) |
| 38 | `[x]` | [FacebookAI/roberta-base](https://huggingface.co/FacebookAI/roberta-base) | 7.24M | 619 | `fill-mask` | `roberta` / `RobertaForMaskedLM` | Supported — `encoder_only` (`roberta`, bidirectional, masked LM) |
| 39 | `[~]` | [laion/clap-htsat-fused](https://huggingface.co/laion/clap-htsat-fused) | 6.63M | 114 | `audio-classification` | `clap` / `ClapModel` | Partial — `clap` audio/speech model parsed generically as causal text `llm` |
| 40 | `[x]` | [laion/CLIP-ViT-B-32-laion2B-s34B-b79K](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K) | 6.10M | 145 | `zero-shot-image-classification` | `clip` / `CLIPModel` | Supported — `vision` (`clip`) |
| 41 | `[x]` | [openai/clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14) | 5.79M | 2,059 | `zero-shot-image-classification` | `clip` / `CLIPModel` | Supported — `vision` (`clip`) |
| 42 | `[x]` | [microsoft/mdeberta-v3-base](https://huggingface.co/microsoft/mdeberta-v3-base) | 5.68M | 251 | `fill-mask` | `deberta-v2` / `-` | Supported — `encoder_only` (`deberta-v2`, bidirectional, relative pos) |
| 43 | `[ ]` | [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) | 5.63M | 5,977 | `automatic-speech-recognition` | `-` / `-` | Gated (gated repo; unauthenticated HF fetch blocked) |
| 44 | `[ ]` | [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) | 5.54M | 7,202 | `image-text-to-video` | `-` / `-` | Unsupported — Diffusers pipeline (`model_index.json`) |
| 45 | `[x]` | [facebook/opt-125m](https://huggingface.co/facebook/opt-125m) | 5.53M | 261 | `text-generation` | `opt` / `OPTForCausalLM` | Supported — `llm` (`opt`) |
| 46 | `[x]` | [openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) | 5.51M | 5,319 | `text-generation` | `gpt_oss` / `GptOssForCausalLM` | Supported — `llm` (`gpt_oss`); verified 2D Deep MoE, 3D Tour, & Step Cards layout |
| 47 | `[x]` | [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | 5.30M | 1,568 | `text-generation` | `qwen3` / `Qwen3ForCausalLM` | Supported — `llm` (`qwen3`) |
| 48 | `[~]` | [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) | 5.19M | 4,477 | `image-text-to-text` | `gemma4` / `Gemma4ForConditionalGeneration` | Partial (Heuristic) — `vlm` (`gemma4` uses generic fallback; add dedicated sublayer/mapping) |
| 49 | `[~]` | [openai/whisper-small](https://huggingface.co/openai/whisper-small) | 5.08M | 647 | `automatic-speech-recognition` | `whisper` / `WhisperForConditionalGeneration` | Partial — `whisper` audio/speech model parsed generically as causal text `llm` |
| 50 | `[~]` | [openai/whisper-base](https://huggingface.co/openai/whisper-base) | 5.02M | 309 | `automatic-speech-recognition` | `whisper` / `WhisperForConditionalGeneration` | Partial — `whisper` audio/speech model parsed generically as causal text `llm` |
| 51 | `[x]` | [intfloat/multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base) | 5.01M | 403 | `sentence-similarity` | `xlm-roberta` / `XLMRobertaModel` | Supported — `encoder_only` (`xlm-roberta`, bidirectional, pooler) |
| 52 | `[x]` | [Qwen/Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | 5.00M | 1,611 | `text-generation` | `qwen2` / `Qwen2ForCausalLM` | Supported — `llm` (`qwen2`) |
| 53 | `[~]` | [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) | 4.88M | 3,309 | `image-text-to-text` | `glm5_next` / `Glm5NextForConditionalGeneration` | Partial (Heuristic) — `vlm` (`glm5_next` uses generic fallback; add dedicated sublayer/mapping) |
| 54 | `[x]` | [autogluon/chronos-bolt-small](https://huggingface.co/autogluon/chronos-bolt-small) | 4.85M | 32 | `time-series-forecasting` | `t5` / `ChronosBoltModelForForecasting` | Supported — `encoder_decoder` (T5 seq2seq + time-series patch input & quantile forecast head) |
| 55 | `[x]` | [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | 4.85M | 1,325 | `feature-extraction` | `qwen3` / `Qwen3ForCausalLM` | Supported — `llm` (`qwen3`) |
| 56 | `[ ]` | [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) | 4.84M | 5,711 | `automatic-speech-recognition` | `-` / `-` | Gated (gated repo; unauthenticated HF fetch blocked) |
| 57 | `[x]` | [dphn/dolphin-2.9.1-yi-1.5-34b](https://huggingface.co/dphn/dolphin-2.9.1-yi-1.5-34b) | 4.83M | 73 | `text-generation` | `llama` / `LlamaForCausalLM` | Supported — `llm` (`llama`) |
| 58 | `[x]` | [facebook/dinov2-base](https://huggingface.co/facebook/dinov2-base) | 4.70M | 215 | `image-feature-extraction` | `dinov2` / `Dinov2Model` | Supported — `vision` (`dinov2`) |
| 59 | `[ ]` | [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) | 4.70M | 8,455 | `text-to-image` | `-` / `-` | Unsupported — Diffusers pipeline (`model_index.json`) |
| 60 | `[ ]` | [pyannote/wespeaker-voxceleb-resnet34-LM](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM) | 4.66M | 216 | `-` | `-` / `-` | Unsupported — No HF `config.json` (`pyannote-audio`) |
| 61 | `[x]` | [Qwen/Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B) | 4.47M | 767 | `text-generation` | `qwen3` / `Qwen3ForCausalLM` | Supported — `llm` (`qwen3`) |
| 62 | `[~]` | [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | 4.41M | 3,531 | `automatic-speech-recognition` | `whisper` / `WhisperForConditionalGeneration` | Partial — `whisper` audio/speech model parsed generically as causal text `llm` |
| 63 | `[x]` | [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | 4.40M | 2,478 | `image-text-to-text` | `qwen3_5` / `Qwen3_5ForConditionalGeneration` | Supported — `vlm` (`qwen3_5`) |
| 64 | `[ ]` | [Qwen/Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) | 4.40M | 635 | `-` | `qwen3_tts` / `Qwen3TTSForConditionalGeneration` | Unsupported — Multi-stream TTS talker/speech codec (`qwen3_tts`) |
| 65 | `[ ]` | [coqui/XTTS-v2](https://huggingface.co/coqui/XTTS-v2) | 4.30M | 3,918 | `text-to-speech` | `-` / `-` | Unsupported — Coqui TTS custom config without HF Transformer layer keys |
| 66 | `[ ]` | [timm/tf_efficientnetv2_s.in21k_ft_in1k](https://huggingface.co/timm/tf_efficientnetv2_s.in21k_ft_in1k) | 4.25M | 9 | `image-classification` | `-` / `-` | Unsupported — `timm`/custom weights without HF Transformer layer keys |
| 67 | `[x]` | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | 4.11M | 21,434 | `image-text-to-text` | `qwen3_5` / `Qwen3_5ForConditionalGeneration` | Supported — `vlm` (`qwen3_5`) |
| 68 | `[ ]` | [baidu/Unlimited-OCR](https://huggingface.co/baidu/Unlimited-OCR) | 4.08M | 4,963 | `image-text-to-text` | `unlimited_ocr` / `UnlimitedOCRForCausalLM` | Unsupported — Dual CLIP-L + SAM-ViT-B vision tower (`deepseek_vl_v2`-style) parse failed |
| 69 | `[ ]` | [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) | 3.99M | 3,092 | `voice-activity-detection` | `-` / `-` | Gated (gated repo; unauthenticated HF fetch blocked) |
| 70 | `[ ]` | [ResembleAI/chatterbox](https://huggingface.co/ResembleAI/chatterbox) | 3.97M | 1,964 | `text-to-speech` | `-` / `-` | Unsupported — No HF `config.json` (`chatterbox`) |
| 71 | `[ ]` | [k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) | 3.93M | 1,803 | `text-to-speech` | `omnivoice` / `OmniVoice` | Unsupported — `omnivoice` audio-codec explicitly rejected across TS & Py (queued in Batch E) |
| 72 | `[~]` | [microsoft/wavlm-large](https://huggingface.co/microsoft/wavlm-large) | 3.83M | 124 | `feature-extraction` | `wavlm` / `WavLMModel` | Partial — `wavlm` audio/speech model parsed generically as causal text `llm` |
| 73 | `[x]` | [FacebookAI/xlm-roberta-large](https://huggingface.co/FacebookAI/xlm-roberta-large) | 3.71M | 540 | `fill-mask` | `xlm-roberta` / `XLMRobertaForMaskedLM` | Supported — `encoder_only` (`xlm-roberta`, bidirectional, masked LM) |
| 74 | `[~]` | [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) | 3.62M | 2,084 | `any-to-any` | `gemma4` / `Gemma4ForConditionalGeneration` | Partial (Heuristic) — `vlm` (`gemma4` uses generic fallback; add dedicated sublayer/mapping) |
| 75 | `[x]` | [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | 3.59M | 914 | `text-generation` | `qwen2` / `Qwen2ForCausalLM` | Supported — `llm` (`qwen2`) |
| 76 | `[x]` | [distilbert/distilbert-base-uncased](https://huggingface.co/distilbert/distilbert-base-uncased) | 3.58M | 957 | `fill-mask` | `distilbert` / `DistilBertForMaskedLM` | Supported — `encoder_only` (`distilbert`, bidirectional, masked LM) |
| 77 | `[x]` | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | 3.56M | 1,337 | `image-text-to-text` | `qwen3_5` / `Qwen3_5ForConditionalGeneration` | Supported — `vlm` (`qwen3_5`) |
| 78 | `[ ]` | [NeoQuasar/Kronos-Tokenizer-base](https://huggingface.co/NeoQuasar/Kronos-Tokenizer-base) | 3.53M | 100 | `time-series-forecasting` | `-` / `-` | Unsupported — Custom time-series tokenizer config without HF Transformer layer keys |
| 79 | `[ ]` | [charactr/vocos-mel-24khz](https://huggingface.co/charactr/vocos-mel-24khz) | 3.51M | 52 | `-` | `-` / `-` | Unsupported — No HF `config.json` (`non-HF`) |
| 80 | `[ ]` | [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | 3.47M | 8,365 | `text-generation` | `llama` / `LlamaForCausalLM` | Gated / Needs Auth (`llama` supported once accessible) |
| 81 | `[ ]` | [timm/efficientnetv2_rw_s.ra2_in1k](https://huggingface.co/timm/efficientnetv2_rw_s.ra2_in1k) | 3.42M | 5 | `image-classification` | `-` / `-` | Unsupported — `timm`/custom weights without HF Transformer layer keys |
| 82 | `[ ]` | [Efficient-Large-Model/Open-H3-Regenerate-2K](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K) | 3.41M | 254 | `video-to-video` | `-` / `-` | Unsupported — Custom video-to-video config without HF Transformer layer keys |
| 83 | `[ ]` | [mlx-community/parakeet-tdt-0.6b-v3](https://huggingface.co/mlx-community/parakeet-tdt-0.6b-v3) | 3.38M | 69 | `automatic-speech-recognition` | `-` / `-` | Unsupported — MLX/NeMo FastConformer Parakeet ASR config |
| 84 | `[~]` | [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) | 3.38M | 1,908 | `image-text-to-text` | `gemma4` / `Gemma4ForConditionalGeneration` | Partial (Heuristic) — `vlm` (`gemma4` uses generic fallback; add dedicated sublayer/mapping) |
| 85 | `[x]` | [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | 3.34M | 787 | `text-generation` | `qwen2` / `Qwen2ForCausalLM` | Supported — `llm` (`qwen2`) |
| 86 | `[x]` | [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | 3.25M | 520 | `image-text-to-text` | `qwen3_5` / `Qwen3_5ForConditionalGeneration` | Supported — `vlm` (`qwen3_5`) |
| 87 | `[x]` | [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | 3.25M | 1,240 | `image-text-to-text` | `qwen3_vl` / `Qwen3VLForConditionalGeneration` | Supported — `vlm` (`qwen3_vl`) |
| 88 | `[ ]` | [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) | 3.19M | 15,384 | `image-to-video` | `-` / `-` | Gated (gated repo; unauthenticated HF fetch blocked) |
| 89 | `[x]` | [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | 3.17M | 3,243 | `image-text-to-text` | `qwen3_5_moe` / `Qwen3_5MoeForConditionalGeneration` | Supported — `vlm` (`qwen3_5_moe`); verified 2D/3D/Tour MoE parallel shared branch & gating |
| 90 | `[x]` | [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | 3.15M | 769 | `text-generation` | `qwen3` / `Qwen3ForCausalLM` | Supported — `llm` (`qwen3`) |
| 91 | `[x]` | [deepseek-ai/DeepSeek-R1](https://huggingface.co/deepseek-ai/DeepSeek-R1) | 2.08M | 13,724 | `text-generation` | `deepseek_v3` / `DeepseekV3ForCausalLM` | Supported — `llm` (`deepseek_v3`) |
| 92 | `[ ]` | [facebook/sam3](https://huggingface.co/facebook/sam3) | 1.21M | 8,514 | `mask-generation` | `sam3_video` / `Sam3VideoModel` | Gated (gated `sam3_video`; unauthenticated HF fetch blocked) |
| 93 | `[ ]` | [meta-llama/Meta-Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) | 558.7k | 7,222 | `text-generation` | `llama` / `LlamaForCausalLM` | Gated / Needs Auth (`llama` supported once accessible) |
| 94 | `[~]` | [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | 499.4k | 7,376 | `image-text-to-text` | `qwen4_exp` / `Qwen4ExpForConditionalGeneration` | Partial (Heuristic) — `vlm` (`qwen4_exp` uses generic fallback; add dedicated sublayer/mapping) |
| 95 | `[ ]` | [moonshotai/Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3) | 429.1k | 11,935 | `image-text-to-text` | `kimi_k3` / `KimiK3ForConditionalGeneration` | Unsupported — `kimi_linear` MoE + `sd2_tpool` vision encoder |
| 96 | `[ ]` | [CompVis/stable-diffusion-v1-4](https://huggingface.co/CompVis/stable-diffusion-v1-4) | 332.1k | 7,067 | `text-to-image` | `-` / `-` | Unsupported — Diffusers pipeline (`model_index.json`) |
| 97 | `[ ]` | [black-forest-labs/FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell) | 289.6k | 7,080 | `text-to-image` | `-` / `-` | Gated (gated repo; unauthenticated HF fetch blocked) |
| 98 | `[ ]` | [black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) | 283.1k | 16,233 | `text-to-image` | `-` / `-` | Gated (gated repo; unauthenticated HF fetch blocked) |
| 99 | `[x]` | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 269.4k | 9,014 | `image-text-to-text` | `qwen4_moe` / `Qwen4MoeForConditionalGeneration` | Supported — `vlm` (`qwen4_moe`) |
| 100 | `[ ]` | [meta-llama/Meta-Llama-3-8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B) | 111.2k | 6,751 | `text-generation` | `llama` / `LlamaForCausalLM` | Gated / Needs Auth (`llama` supported once accessible) |
