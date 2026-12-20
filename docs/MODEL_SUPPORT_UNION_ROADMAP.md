# Master Union Hugging Face Model Support Roadmap

This document is the deduplicated **Hugging Face-only master union** of popular AI models across the community benchmark catalogs, Sebastian Raschka's LLM Architecture Gallery (142 models), and curated multi-domain references. Proprietary API-only models (no public Hugging Face repository) and non-existent/removed repos (`404`) are strictly excluded. Every entry below has been verified end-to-end across Python (`parse_config`, `classify_domain_architecture`) and TypeScript (`parseConfig`, `ArchitectureIR`, 2D Overview/Modules/Deep SVG, 3D Atlas, Flow Timeline, and Watch Live Explanation Walkthrough).

## Executive Summary

| Metric | Count |
| --- | ---: |
| Verified Hugging Face `org/repo` Models | 1203 |
| Unique Architecture Keys (`model_type` / `_class_name` / canonical subfamily) | 467 |
| Level-1 Domain Families Covered by Union | 15 / 18 |
| Level-2 Subfamilies Covered by Union | 104 / 268 |
| End-to-End 2D + 3D + Live Explanation Verified (`TS` & `Python`) | 1203 / 1203 |

### Priority Tiers Across Union Repos

| Priority | Tier Meaning | Repo Count |
| --- | --- | ---: |
| P0 | Flagship & >= 1M monthly downloads / core foundation backbones | 493 |
| P1 | High-adoption multimodal, coder, reasoning & flagship diffusion models (>= 150k dl) | 425 |
| P2 | Established specialist & domain architectures (>= 25k dl) | 186 |
| P3 | Emerging & niche architectures (>= 5k dl) | 56 |
| P4 | Research checkpoints (>= 500 dl) | 27 |
| P5 | Frontier/low-download specialist Hugging Face releases | 16 |

## 3-Tier Hierarchical Architecture Compression

Rather than duplicating visual renderers and explanations per Hugging Face repository, Skemora organizes every verified checkpoint into three inherited layers:

1. **Tier 1 — Domain Family (`DomainFamilyRepresentation`):** Defines the macro spatial geometry, I/O tensor contracts, domain color coding, and specialized 3D Atlas visual grammar across all 18 domain families.
2. **Tier 2 — Subfamily Commonality (`SubfamilyRepresentation`):** Extracts shared attention mechanisms (MHA/GQA/MLA/Linear DeltaNet/SSM), feed-forward routing (Dense SwiGLU/MoE), positional schedules (RoPE/3D-RoPE/iRoPE), denoising schedules, and reusable SVG/3D step visuals across every repo sharing that subfamily.
3. **Tier 3 — Modular Runtime & Flagship Showcases (`frontend/src/modular/`):** At runtime, Hugging Face checkpoints resolve dynamically through `14` vertical `BlockPlugin`s (`frontend/src/modular/blocks/`), `268` subfamily definitions (`frontend/src/modular/subfamilies/*/subfamilies.ts`), and sparse editorial showcases (`frontend/src/modular/custom/showcases/`) driving 2D, 3D Atlas, and Watch Live Explanation. The 1,203-repo table below serves as the verified reference union catalog rather than a bundled local metadata table.

## Domain Family Summary

| # | Domain Family | Subfamilies with Union Models | Verified HF Repos | Unique Arch Keys |
| ---: | --- | ---: | ---: | ---: |
| 1 | Text & Sequence Language Models (`text`) | 20 | 520 | 150 |
| 2 | Multimodal & Any-to-Any Models (`multimodal`) | 17 | 185 | 104 |
| 3 | Computer Vision & Image Generation (`vision`) | 24 | 197 | 94 |
| 4 | Audio, Speech & Music (`audio`) | 17 | 125 | 51 |
| 5 | Video & Spatiotemporal Models (`video`) | 6 | 61 | 27 |
| 6 | 3D Geometry, Reconstruction & Generation (`spatial_3d`) | 2 | 33 | 11 |
| 7 | Biology, Protein & Omics (`bio_omics`) | 3 | 26 | 10 |
| 8 | Time-Series Forecasting & Anomaly Detection (`time_series`) | 3 | 19 | 5 |
| 9 | Robotics, VLA & Control Policies (`robotics_control`) | 2 | 11 | 5 |
| 10 | Medical Imaging & Clinical AI (`medical`) | 3 | 9 | 4 |
| 11 | Scientific ML & Physics Surrogates (`science_physics`) | 2 | 5 | 2 |
| 12 | Geospatial & Earth Observation (`geospatial`) | 1 | 5 | 2 |
| 13 | World Models & Interactive Simulators (`world_models`) | 2 | 3 | 3 |
| 14 | Tabular Deep Learning & Foundation Models (`tabular`) | 1 | 3 | 2 |
| 15 | Physiological Signals & BCI (ECG / EEG / EMG) (`biosignal`) | 1 | 1 | 1 |
| 16 | Graph & Geometric Relational Networks (`graph`) | 0 | 0 | 0 |
| 17 | Recommendation & Ranking Systems (`recommendation`) | 0 | 0 | 0 |
| 18 | Classical ML & Probabilistic Graphical Models (`classical_ml`) | 0 | 0 | 0 |

## Priority Rollout Buckets (P0 to P5)

### Priority P0 (493 HF Repos)

| Domain Family | Subfamily | Architecture Keys | Top Verified HF Repo IDs |
| --- | --- | --- | --- |
| `text` | `text.causal_dense_llm` | `gemma3_text, gpt2, llama, mistral, opt (+2 more)` | `openai-community/gpt2`, `Qwen/Qwen3-4B-Instruct-2507`, `Qwen/Qwen3-14B`, `Qwen/Qwen3-0.6B`, `facebook/opt-125m`, `Qwen/Qwen3-8B` (+166 more) |
| `text` | `text.encoder_only_postln` | `bert, deberta-v2, distilbert, mpnet, roberta (+1 more)` | `sentence-transformers/all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L6-v2`, `BAAI/bge-small-en-v1.5`, `BAAI/bge-m3`, `google-bert/bert-base-uncased`, `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (+61 more) |
| `multimodal` | `multimodal.spatial_merger_vlm` | `deepseek_v41, glm5_next, hy_v4_flash, inkling2, inkling2_loop (+11 more)` | `zai-org/GLM-5.3-Flash`, `Qwen/Qwen3.8-27B`, `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.6-35B-A3B`, `Qwen/Qwen3-VL-8B-Instruct`, `Qwen/Qwen2.5-VL-7B-Instruct` (+25 more) |
| `audio` | `audio.ar_codec_tts_music` | `audio.ar_codec_tts_music, audio.flow_diffusion_tts, audio.neural_vocoder, audio.speaker_diarization_vad, qwen3_tts` | `hexgrad/Kokoro-82M`, `Qwen/Qwen3-TTS-12Hz-1.7B-Base`, `coqui/XTTS-v2`, `ResembleAI/chatterbox`, `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`, `openbmb/VoxCPM2` (+16 more) |
| `text` | `text.encoder_decoder` | `bart, t5` | `google-t5/t5-small`, `facebook/bart-large-mnli`, `google-t5/t5-base`, `facebook/bart-large-cnn`, `google/flan-t5-base`, `google/flan-t5-large` (+14 more) |
| `spatial_3d` | `spatial_3d.3d_shape_generation` | `spatial_3d.3d_shape_generation` | `microsoft/TRELLIS.2-4B`, `microsoft/TRELLIS-image-large`, `stabilityai/stable-fast-3d`, `TencentARC/InstantMesh`, `stabilityai/TripoSR`, `tencent/Hunyuan3D-2` (+12 more) |
| `video` | `video.diffusion_dit_flow_generation` | `LTXPipeline, video.diffusion_dit_flow_generation` | `MiniMaxAI/MiniMax-H3`, `Lightricks/LTX-2.5`, `Lightricks/LTX-Video`, `Lightricks/LTX-2.3`, `Lightricks/LTX-2.5-Diffusers`, `tencent/HunyuanVideo` (+12 more) |
| `vision` | `vision.diffusion_latent_unet` | `StableDiffusionPipeline, StableDiffusionXLPipeline` | `stabilityai/stable-diffusion-xl-base-1.0`, `stable-diffusion-v1-5/stable-diffusion-v1-5`, `SG161222/RealVisXL_V5.0`, `Lykon/dreamshaper-7`, `cagliostrolab/animagine-xl-4.0`, `RunDiffusion/Juggernaut-XL-v9` (+8 more) |
| `audio` | `audio.asr_seq2seq` | `audio.asr_seq2seq, whisper` | `Systran/faster-whisper-small`, `openai/whisper-small`, `openai/whisper-base`, `openai/whisper-large-v3-turbo`, `openai/whisper-large-v3`, `Systran/faster-whisper-large-v3` (+7 more) |
| `text` | `text.causal_mla` | `deepseek_v3, glm_moe_dsa` | `deepseek-ai/DeepSeek-R1`, `zai-org/GLM-5.2`, `deepseek-ai/DeepSeek-V3`, `zai-org/GLM-5.3`, `deepseek-ai/DeepSeek-V3.1`, `deepseek-ai/DeepSeek-R1-0528` (+6 more) |
| `audio` | `audio.waveform_ssl_encoder` | `wav2vec2, wavlm` | `microsoft/wavlm-large`, `facebook/wav2vec2-base-960h`, `microsoft/wavlm-base-plus`, `facebook/wav2vec2-large-960h-lv60-self`, `facebook/mms-1b-all`, `jonatasgrosman/wav2vec2-large-xlsr-53-english` (+4 more) |
| `multimodal` | `multimodal.dual_contrastive` | `clap, clip` | `openai/clip-vit-base-patch32`, `laion/clap-htsat-fused`, `laion/CLIP-ViT-B-32-laion2B-s34B-b79K`, `openai/clip-vit-large-patch14`, `openai/clip-vit-base-patch16`, `laion/clap-htsat-unfused` (+3 more) |
| `text` | `text.causal_moe` | `gpt_oss, qwen3_moe` | `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `Qwen/Qwen3-Coder-30B-A3B-Instruct`, `Qwen/Qwen3-30B-A3B`, `Qwen/Qwen3-30B-A3B-Instruct-2507`, `unsloth/gpt-oss-20b-GGUF` (+3 more) |
| `vision` | `vision.isotropic_vit` | `dinov2, vit` | `google/vit-base-patch16-224`, `facebook/dinov2-base`, `facebook/dinov2-small`, `Falconsai/nsfw_image_detection`, `facebook/dinov2-large`, `facebook/dino-vitb16` (+3 more) |
| `time_series` | `time_series.encoder_forecaster` | `t5` | `autogluon/chronos-2`, `amazon/chronos-2`, `amazon/chronos-bolt-small`, `amazon/chronos-t5-base`, `amazon/chronos-bolt-base`, `amazon/chronos-t5-small` (+1 more) |
| `vision` | `vision.diffusion_mmdit_flow_matching` | `vision.diffusion_mmdit_flow_matching` | `Comfy-Org/Qwen-Image-2.1`, `Comfy-Org/Krea-2`, `Comfy-Org/Flux-2-Klein-4B`, `Comfy-Org/Flux-2-Dev`, `ideogram-ai/Ideogram-4.6-dev`, `tencent/HunyuanImage-2.1` (+1 more) |
| `audio` | `audio.speaker_diarization_vad` | `audio.speaker_diarization_vad` | `pyannote/speaker-diarization-3.1`, `pyannote/speaker-diarization-community-1`, `pyannote/wespeaker-voxceleb-resnet34-LM`, `pyannote/segmentation-3.0`, `speechbrain/spkrec-ecapa-voxceleb`, `speechbrain/asr-crdnn-rnnlm-librispeech` |
| `text` | `text.encoder_only_rope` | `gte, modernbert, nomic_bert` | `Alibaba-NLP/gte-multilingual-base`, `nomic-ai/nomic-embed-text-v1.5`, `Alibaba-NLP/gte-large-en-v1.5`, `answerdotai/ModernBERT-base`, `nomic-ai/nomic-embed-text-v1`, `answerdotai/ModernBERT-large` |
| `audio` | `audio.diffusion_latent_and_dit` | `audio.ar_codec_tts_music, audio.flow_diffusion_tts, musicgen` | `facebook/musicgen-medium`, `facebook/musicgen-small`, `2Noise/ChatTTS`, `facebook/musicgen-large`, `facebook/magnet-medium-10secs` |
| `multimodal` | `multimodal.unified_any_to_any` | `gemma4, gemma4_unified` | `google/gemma-4-31B-it`, `google/gemma-4-E4B-it`, `google/gemma-4-26B-A4B-it`, `google/gemma-4-E2B-it`, `google/gemma-4-12B-it` |
| `vision` | `vision.depth_estimation_and_dpt` | `depth_anything` | `depth-anything/Depth-Anything-V2-Small-hf`, `LiheYoung/depth-anything-large-hf`, `depth-anything/Depth-Anything-V2-Large-hf`, `depth-anything/Depth-Anything-V2-Base-hf`, `LiheYoung/depth-anything-small-hf` |
| `vision` | `vision.siglip_naflex_pooler` | `siglip` | `google/siglip2-base-patch16-224`, `google/siglip-so400m-patch14-384`, `google/siglip-base-patch16-224`, `google/siglip2-so400m-patch14-384` |
| `multimodal` | `multimodal.audio_language_model` | `qwen3_asr` | `Qwen/Qwen3-ASR-1.7B`, `Qwen/Qwen3-ForcedAligner-0.6B`, `Qwen/Qwen3-ASR-0.6B` |
| `multimodal` | `multimodal.multi_vision_backbone` | `deepseek_vl_v2, unlimited_ocr` | `baidu/Unlimited-OCR`, `deepseek-ai/DeepSeek-OCR`, `deepseek-ai/deepseek-vl2` |
| `multimodal` | `multimodal.token_fusion_mlp` | `smolvlm` | `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`, `HuggingFaceTB/SmolVLM2-2.2B-Instruct`, `HuggingFaceTB/SmolVLM2-256M-Video-Instruct` |
| `vision` | `vision.open_vocab_detection` | `grounding-dino, owlv2` | `IDEA-Research/grounding-dino-base`, `google/owlv2-base-patch16-ensemble`, `IDEA-Research/grounding-dino-tiny` |
| `multimodal` | `multimodal.vision_encoder_decoder` | `florence2` | `microsoft/Florence-2-base`, `microsoft/Florence-2-large` |
| `text` | `text.sparse_indexer_llm` | `deepseek_v32` | `deepseek-ai/DeepSeek-V3.2`, `deepseek-ai/DeepSeek-V3.2-Exp` |
| `time_series` | `time_series.seq2seq_forecaster` | `timesfm` | `google/timesfm-2.5-200m-pytorch`, `google/timesfm-2.0-500m-pytorch` |
| `vision` | `vision.object_detection_set` | `table-transformer` | `microsoft/table-transformer-structure-recognition`, `microsoft/table-transformer-detection` |
| `audio` | `audio.flow_diffusion_tts` | `audio.flow_diffusion_tts` | `yl4579/StyleTTS2-LibriTTS` |
| `audio` | `audio.mel_patch_encoder` | `audio-spectrogram-transformer` | `MIT/ast-finetuned-audioset-10-10-0.4593` |
| `audio` | `audio.neural_vocoder` | `audio.neural_vocoder` | `nvidia/bigvgan_v2_24khz_100band_256x` |
| `video` | `video.streaming_memory` | `sam3_video` | `facebook/sam3` |

### Priority P1 (425 HF Repos)

| Domain Family | Subfamily | Architecture Keys | Top Verified HF Repo IDs |
| --- | --- | --- | --- |
| `text` | `text.causal_dense_llm` | `baichuan, biogpt, bloom, cohere2, domynedge (+29 more)` | `google/gemma-2-9b-it`, `bigscience/bloom-560m`, `LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct`, `microsoft/Phi-4-mini-instruct`, `microsoft/Phi-3-mini-4k-instruct`, `google/gemma-2-2b-it` (+68 more) |
| `multimodal` | `multimodal.spatial_merger_vlm` | `JinaEmbeddingsV4Model, aria, chatglm, dots_ocr, glm4v (+32 more)` | `Qwen/Qwen2-VL-2B-Instruct`, `ibm-granite/granite-docling-258M`, `MiniMaxAI/MiniMax-M3`, `Qwen/Qwen4-35B-A3B`, `Qwen/Qwen2-VL-7B-Instruct`, `microsoft/Phi-3.5-vision-instruct` (+51 more) |
| `text` | `text.causal_moe` | `LongcatFlashNgramForCausalLM, afmoe, alice_ai, arctic, beam (+29 more)` | `mistralai/Mixtral-8x7B-Instruct-v0.1`, `zai-org/GLM-4.5-Air`, `zai-org/GLM-4.5`, `stepfun-ai/Step-3.5-Flash`, `tencent/Hy3-preview`, `MiniMaxAI/MiniMax-M2.5` (+41 more) |
| `text` | `text.causal_parallel_block` | `codegen, cohere, falcon, gpt_neox, gptj (+1 more)` | `EleutherAI/pythia-70m`, `EleutherAI/gpt-neox-20b`, `microsoft/phi-2`, `EleutherAI/pythia-410m`, `tiiuae/falcon-7b`, `EleutherAI/gpt-j-6b` (+19 more) |
| `text` | `text.encoder_decoder` | `indictrans, led, m2m_100, marian, mbart (+3 more)` | `facebook/nllb-200-distilled-600M`, `ai4bharat/indictrans2-en-indic-dist-200M`, `Helsinki-NLP/opus-mt-fr-en`, `facebook/mbart-large-50-many-to-many-mmt`, `Helsinki-NLP/opus-mt-en-de`, `Helsinki-NLP/opus-mt-en-fr` (+11 more) |
| `multimodal` | `multimodal.token_fusion_mlp` | `CogVLMForCausalLM, cohere2_vision, gemma3, llava, llava_next (+2 more)` | `google/gemma-3-4b-it`, `llava-hf/llava-1.5-7b-hf`, `google/medgemma-4b-it`, `google/gemma-3-12b-it`, `google/gemma-3-27b-it`, `unsloth/gemma-3-4b-it-GGUF` (+10 more) |
| `video` | `video.diffusion_dit_flow_generation` | `HunyuanVideoTransformer3DModelPacked, LTX2Pipeline, StableVideoDiffusionPipeline, WanPipeline, i2v (+1 more)` | `Lightricks/LTX-2`, `lllyasviel/FramePackI2V_HY`, `stabilityai/stable-video-diffusion-img2vid-xt`, `Wan-AI/Wan2.2-TI2V-5B-Diffusers`, `Wan-AI/Wan2.2-T2V-A14B-Diffusers`, `Wan-AI/Wan2.1-I2V-14B-480P` (+6 more) |
| `vision` | `vision.diffusion_mmdit_flow_matching` | `Flux2KleinPipeline, Flux2Pipeline, FluxPipeline, QwenImage21Pipeline, QwenImageEditPlusPipeline (+3 more)` | `Tongyi-MAI/Z-Image-Turbo`, `black-forest-labs/FLUX.2-klein-4B`, `Qwen/Qwen-Image`, `Qwen/Qwen-Image-Edit-2509`, `Qwen/Qwen-Image-2.1`, `black-forest-labs/FLUX.2-dev` (+6 more) |
| `vision` | `vision.isotropic_vit` | `NomicVisionModel, deit, vision.isotropic_vit` | `timm/mobilenetv3_large_100.ra_in1k`, `timm/inception_v4.tf_in1k`, `nomic-ai/nomic-embed-vision-v1.5`, `timm/densenet121.ra_in1k`, `timm/eva02_large_patch14_448.mim_m38m_ft_in22k_in1k`, `timm/vgg16.tv_in1k` (+5 more) |
| `text` | `text.causal_mla` | `deepseek_v2, kimi_k2, motif, sarvam_mla` | `moonshotai/Kimi-K2-Instruct`, `deepseek-ai/DeepSeek-V2-Lite`, `deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct`, `moonshotai/Kimi-K2-Thinking`, `moonshotai/Kimi-K2-Base`, `deepseek-ai/DeepSeek-V2` (+4 more) |
| `vision` | `vision.dense_segmentation` | `BiRefNet, mask2former, segformer, segformerforsemanticsegmentation` | `ZhengPeng7/BiRefNet`, `nvidia/segformer-b2-finetuned-ade-512-512`, `facebook/mask2former-swin-large-ade-semantic`, `briaai/RMBG-2.0`, `nvidia/segformer-b0-finetuned-ade-512-512`, `briaai/RMBG-1.4` (+3 more) |
| `bio_omics` | `bio_omics.protein_language_model` | `esm` | `facebook/esm2_t33_650M_UR50D`, `facebook/esm2_t6_8M_UR50D`, `facebook/esm2_t12_35M_UR50D`, `biohub/esmfold_v1`, `facebook/esmfold_v1`, `facebook/esm2_t36_3B_UR50D` (+2 more) |
| `multimodal` | `multimodal.vision_encoder_decoder` | `vision-encoder-decoder` | `microsoft/trocr-base-printed`, `microsoft/trocr-large-printed`, `microsoft/trocr-base-handwritten`, `vikp/surya_rec2`, `vikp/texify`, `naver-clova-ix/donut-base` (+1 more) |
| `text` | `text.encoder_only_postln` | `albert, camembert, deberta, electra, ernie (+2 more)` | `almanach/camembert-base`, `albert/albert-base-v2`, `nvidia/NV-Embed-v2`, `google/electra-base-discriminator`, `dunzhang/stella_en_400M_v5`, `microsoft/deberta-base` (+1 more) |
| `audio` | `audio.ar_codec_tts_music` | `llm_codec_tts, speecht5` | `microsoft/speecht5_tts`, `canopylabs/orpheus-3b-0.1-ft`, `maya-research/maya1`, `neuphonic/neutts-air`, `OuteAI/OuteTTS-0.3-500M`, `HKUSTAudio/Llasa-3B` |
| `spatial_3d` | `spatial_3d.multiview_reconstruction` | `spatial_3d.multiview_reconstruction` | `facebook/VGGT-1B`, `facebook/map-anything-apache`, `naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric`, `facebook/map-anything`, `naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt`, `Ruicheng/moge-2-vitl` |
| `text` | `text.hybrid_ssm_transformer` | `nemotron_h` | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16`, `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4`, `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`, `nvidia/NVIDIA-Nemotron-Nano-9B-v2`, `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4`, `nvidia/Nemotron-H-8B-Base-8K` |
| `vision` | `vision.object_detection_set` | `detr, rt_detr, yolos` | `PekingU/rtdetr_r101vd_coco_o365`, `hustvl/yolos-small`, `facebook/detr-resnet-50`, `PekingU/rtdetr_r50vd`, `facebook/detr-resnet-101`, `hustvl/yolos-base` |
| `vision` | `vision.residual_cnn` | `regnet, resnet` | `microsoft/resnet-50`, `microsoft/resnet-18`, `facebook/regnet-y-040`, `microsoft/resnet-152`, `microsoft/resnet-34`, `microsoft/resnet-101` |
| `vision` | `vision.depth_estimation_and_dpt` | `vision.depth_estimation_and_dpt` | `lpiccinelli/unidepth-v2-vitl14`, `depth-anything/DA3NESTED-GIANT-LARGE-1.1`, `depth-anything/DA3-LARGE`, `depth-anything/DA3-LARGE-1.1`, `apple/DepthPro` |
| `vision` | `vision.modern_cnn` | `convnext, convnextv2, internimage` | `facebook/convnext-base-224-22k`, `facebook/convnextv2-base-22k-224`, `facebook/convnext-base-224`, `facebook/convnext-large-224`, `OpenGVLab/internimage_xl_22kto1k_384` |
| `medical` | `medical.whole_slide_pathology` | `medical.whole_slide_pathology` | `MahmoodLab/CONCH`, `MahmoodLab/UNI`, `paige-ai/Virchow2`, `dptech/Uni-Mol-Models` |
| `text` | `text.hybrid_linear_attention` | `kimi_linear, minimax_m1, minimax_text_01, qwen3_next` | `Qwen/Qwen3-Next-80B-A3B-Instruct`, `moonshotai/Kimi-Linear-48B-A3B-Base`, `MiniMaxAI/MiniMax-Text-01`, `MiniMaxAI/MiniMax-M1-80k` |
| `text` | `text.prefix_lm` | `chatglm` | `zai-org/chatglm3-6b`, `THUDM/glm-4-9b-chat`, `zai-org/glm-4-9b-chat`, `zai-org/chatglm-6b` |
| `vision` | `vision.diffusion_consistency_distilled` | `vision.diffusion_consistency_distilled` | `ByteDance/SDXL-Lightning`, `latent-consistency/lcm-lora-sdv1-5`, `ByteDance/Hyper-SD`, `latent-consistency/lcm-lora-sdxl` |
| `vision` | `vision.hierarchical_transformer` | `swin, swinv2` | `microsoft/swin-base-patch4-window7-224`, `microsoft/swinv2-base-patch4-window12-192-22k`, `microsoft/swin-large-patch4-window7-224`, `microsoft/swin-large-patch4-window12-384` |
| `vision` | `vision.mobile_inverted_cnn` | `efficientnet, mobilenet_v1, mobilenet_v2` | `google/mobilenet_v2_1.0_224`, `google/efficientnet-b7`, `google/efficientnet-b0`, `google/mobilenet_v1_1.0_224` |
| `vision` | `vision.promptable_segmentation` | `sam` | `facebook/sam-vit-base`, `facebook/sam-vit-huge`, `wanglab/medsam-vit-base`, `flaviagiammarino/medsam-vit-base` |
| `multimodal` | `multimodal.dual_contrastive` | `align, multimodal.dual_contrastive` | `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`, `kakaobrain/align-base`, `sentence-transformers/clip-ViT-B-32` |
| `multimodal` | `multimodal.early_fusion_moe_vlm` | `llama4` | `meta-llama/Llama-Guard-4-12B`, `meta-llama/Llama-4-Scout-17B-16E-Instruct`, `meta-llama/Llama-4-Maverick-17B-128E-Instruct` |
| `multimodal` | `multimodal.qformer_bridge` | `blip` | `Salesforce/blip-image-captioning-base`, `Salesforce/blip-vqa-base`, `Salesforce/blip-image-captioning-large` |
| `video` | `video.streaming_memory` | `sam2_video` | `facebook/sam2.1-hiera-large`, `facebook/sam2.1-hiera-base-plus`, `facebook/sam2-hiera-large` |
| `vision` | `vision.masked_image_reconstruction` | `dinov3_vit` | `facebook/dinov3-vitl16-pretrain-lvd1689m`, `facebook/dinov3-vitb16-pretrain-lvd1689m`, `facebook/dinov3-vith16plus-pretrain-lvd1689m` |
| `audio` | `audio.waveform_ssl_encoder` | `hubert` | `facebook/hubert-large-ll60k`, `facebook/hubert-large-ls960-ft` |
| `multimodal` | `multimodal.audio_language_model` | `voxtral` | `mistralai/Voxtral-Mini-3B-2507`, `mistralai/Voxtral-Small-24B-2507` |
| `multimodal` | `multimodal.cross_attention_vlm` | `mllama` | `meta-llama/Llama-3.2-11B-Vision-Instruct`, `meta-llama/Llama-3.2-90B-Vision-Instruct` |
| `multimodal` | `multimodal.thinker_talker_omni` | `personaplex, qwen3_omni_moe` | `nvidia/personaplex-7b-v1`, `Qwen/Qwen3-Omni-30B-A3B-Instruct` |
| `text` | `text.encoder_only_rope` | `XLMRobertaForSequenceClassification, XLMRobertaModel` | `jinaai/jina-embeddings-v3`, `jinaai/jina-reranker-v2-base-multilingual` |
| `text` | `text.sparse_indexer_llm` | `deepseek_v4` | `deepseek-ai/DeepSeek-V4-Flash`, `deepseek-ai/DeepSeek-V4-Pro` |
| `text` | `text.vanilla_recurrent` | `text.vanilla_recurrent` | `facebook/fasttext-language-identification`, `nvidia/Llama-3.1-NemoGuard-8B-content-safety` |
| `vision` | `vision.diffusion_latent_unet` | `StableDiffusionInpaintPipeline` | `runwayml/stable-diffusion-inpainting`, `stable-diffusion-v1-5/stable-diffusion-inpainting` |
| `vision` | `vision.diffusion_vae_tokenizer` | `AutoencoderKL` | `madebyollin/sdxl-vae-fp16-fix`, `stabilityai/sd-vae-ft-mse` |
| `audio` | `audio.conformer_transducer` | `parakeet_tdt` | `nvidia/parakeet-tdt-0.6b-v3` |
| `audio` | `audio.conversational_speech_ar` | `audio.conversational_speech_ar` | `kyutai/moshiko-pytorch-bf16` |
| `audio` | `audio.fastconformer_aed` | `canary` | `nvidia/canary-1b-v2` |
| `audio` | `audio.neural_codec_rvq_fsq` | `mimi` | `kyutai/mimi` |
| `audio` | `audio.speech_to_speech` | `seamless_m4t_v2` | `facebook/seamless-m4t-v2-large` |
| `audio` | `audio.speech_unified_prepost` | `speecht5` | `microsoft/speecht5_asr` |
| `multimodal` | `multimodal.layout_aware_document` | `layoutlmv3` | `microsoft/layoutlmv3-base` |
| `text` | `text.causal_conv_hybrid` | `lfm3` | `LiquidAI/LFM3-1.7B` |
| `text` | `text.efficient_attention_encoder` | `longformer` | `allenai/longformer-base-4096` |
| `vision` | `vision.ocr_pipeline_models` | `pp_doclayout_v3` | `PaddlePaddle/PP-DocLayoutV3_safetensors` |
| `vision` | `vision.pose_keypoint` | `vitpose` | `usyd-community/vitpose-base-simple` |
| `world_models` | `world_models.joint_embedding_predictive` | `vjepa2` | `facebook/vjepa2-vitl-fpc64-256` |

### Priority P2 (186 HF Repos)

| Domain Family | Subfamily | Architecture Keys | Top Verified HF Repo IDs |
| --- | --- | --- | --- |
| `video` | `video.diffusion_dit_flow_generation` | `AllegroPipeline, CogVideoXImageToVideoPipeline, CogVideoXPipeline, HunyuanVideoPipeline, HunyuanVideoTransformer3DModel (+9 more)` | `Wan-AI/Wan2.1-VACE-14B`, `ByteDance/AnimateDiff-Lightning`, `guoyww/animatediff-motion-adapter-v1-5-2`, `KwaiVGI/LivePortrait`, `Wan-AI/Wan2.2-TI2V-5B`, `hunyuanvideo-community/HunyuanVideo` (+13 more) |
| `vision` | `vision.diffusion_latent_unet` | `DDPMPipeline, IFPipeline, KolorsPipeline, LDMTextToImagePipeline, MiniMaxH3ImageModularPipeline (+5 more)` | `MiniMaxAI/MiniMax-H3-Image`, `stabilityai/stable-diffusion-xl-refiner-1.0`, `InstantX/InstantID`, `diffusers/stable-diffusion-xl-1.0-inpainting-0.1`, `timbrooks/instruct-pix2pix`, `TencentARC/PhotoMaker` (+10 more) |
| `audio` | `audio.ar_codec_tts_music` | `bark, csm, dual_ar, gradium_phonon_tts, parler_tts (+3 more)` | `kyutai/tts-1.6b-en_fr`, `facebook/mms-tts-eng`, `microsoft/VibeVoice-1.5B`, `gradium/phonon-40m-multilingual`, `parler-tts/parler-tts-mini-v1`, `suno/bark-small` (+7 more) |
| `audio` | `audio.diffusion_latent_and_dit` | `acestep, audio.diffusion_latent_and_dit, musicgen_melody, tangoflux, yue2` | `ACE-Music/Ace-Step1.5`, `stabilityai/stable-audio-3-medium`, `google/magenta-realtime-2`, `stabilityai/stable-audio-open-1.0`, `stabilityai/stable-audio-open-small`, `m-a-p/YuE2-3B` (+7 more) |
| `vision` | `vision.diffusion_mmdit_flow_matching` | `AuraFlowPipeline, ChromaPipeline, FluxFillPipeline, FluxKontextPipeline, HiDreamImagePipeline (+3 more)` | `Qwen/Qwen-Image-Edit`, `stabilityai/stable-diffusion-3.5-medium`, `black-forest-labs/FLUX.1-Kontext-dev`, `black-forest-labs/FLUX.1-Fill-dev`, `stabilityai/stable-diffusion-3.5-large`, `stabilityai/stable-diffusion-3-medium-diffusers` (+6 more) |
| `audio` | `audio.conformer_transducer` | `audio.conformer_transducer, cohere_asr_v2, moonshine_streaming, nemotron_asr_streaming, parakeet_ctc` | `nvidia/parakeet-tdt-0.6b-v2`, `nvidia/nemotron-speech-streaming-en-0.6b`, `nvidia/parakeet-ctc-1.1b`, `UsefulSensors/moonshine-streaming-medium`, `CohereLabs/cohere-transcribe-2.0`, `nvidia/canary-qwen-2.5b` (+3 more) |
| `time_series` | `time_series.seq2seq_forecaster` | `time_series.seq2seq_forecaster, tinytimemixer` | `ibm-granite/granite-timeseries-ttm-r2`, `AutonLab/MOMENT-1-large`, `Salesforce/moirai-1.1-R-small`, `Datadog/Toto-Open-Base-1.0`, `Salesforce/moirai-1.0-R-base`, `Salesforce/moirai-1.1-R-large` (+3 more) |
| `multimodal` | `multimodal.audio_language_model` | `granite_speech, multimodal.audio_language_model, phi4mm, qwen2_audio, ultravox` | `Qwen/Qwen2-Audio-7B-Instruct`, `microsoft/Phi-4-multimodal-instruct`, `ibm-granite/granite-speech-5.0-2b`, `fixie-ai/ultravox-v0_5-llama-3_2-1b`, `ibm-granite/granite-speech-3.3-2b`, `ibm-granite/granite-speech-3.3-8b` (+2 more) |
| `robotics_control` | `robotics_control.vla_robotics` | `openvla, robotics_control.vla_robotics` | `lerobot/smolvla_base`, `openvla/openvla-7b`, `lerobot/pi05_libero_finetuned_v044`, `lerobot/act_aloha_sim_transfer_cube_human`, `SteelmanLabs/Dexter-1-0.8B`, `rail-berkeley/octo-base-1.5` (+2 more) |
| `multimodal` | `multimodal.unified_any_to_any` | `OmniGen2Pipeline, Showo, bagel, gemma3n, multi_modality` | `google/gemma-3n-E2B-it`, `google/gemma-3n-E4B-it`, `ByteDance-Seed/BAGEL-7B-MoT`, `deepseek-ai/Janus-Pro-7B`, `OmniGen2/OmniGen2`, `showlab/show-o` (+1 more) |
| `vision` | `vision.object_detection_set` | `vision.object_detection_set` | `Ultralytics/YOLOv8`, `Ultralytics/YOLO11`, `Ultralytics/YOLO26`, `jameslahm/yoloe`, `Ultralytics/YOLOv5`, `jameslahm/yolov10x` (+1 more) |
| `multimodal` | `multimodal.thinker_talker_omni` | `cosmos3_omni, minicpmo, muse_spark, nemotron_h_omni, qwen2_5_omni` | `openbmb/MiniCPM-o-4_5`, `Qwen/Qwen2.5-Omni-7B`, `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4`, `openbmb/MiniCPM-o-2_6`, `meta-models/Muse-Spark-Open-816B-A42B`, `nvidia/Cosmos3-Super-Text2Image` |
| `vision` | `vision.diffusion_spatial_control_adapters` | `ControlNetModel, T2IAdapter` | `diffusers/controlnet-canny-sdxl-1.0`, `lllyasviel/control_v11p_sd15_canny`, `lllyasviel/control_v11p_sd15_openpose`, `lllyasviel/sd-controlnet-canny`, `TencentARC/t2i-adapter-canny-sdxl-1.0`, `TencentARC/t2iadapter_canny_sd14v1` |
| `video` | `video.diffusion_unet_temporal` | `video.diffusion_unet_temporal` | `fudan-generative-ai/hallo`, `BadToBest/EchoMimic`, `fudan-generative-ai/hallo2`, `TMElyralab/MuseTalk`, `VideoCrafter/VideoCrafter2` |
| `vision` | `vision.diffusion_class_dit` | `HunyuanDiTPipeline, Lumina2Pipeline, PixArtAlphaPipeline, PixArtSigmaPipeline, vision.diffusion_class_dit` | `PixArt-alpha/PixArt-Sigma-XL-2-1024-MS`, `PixArt-alpha/PixArt-XL-2-1024-MS`, `Alpha-VLLM/Lumina-Image-2.0`, `Tencent-Hunyuan/HunyuanDiT-Diffusers`, `Alpha-VLLM/Lumina-Next-SFT` |
| `text` | `text.causal_conv_hybrid` | `lfm2, lfm2_moe` | `LiquidAI/LFM2.5-350M`, `LiquidAI/LFM2.5-8B-A1B`, `LiquidAI/LFM2-1.2B`, `LiquidAI/LFM2.5-1.2B-Thinking` |
| `vision` | `vision.depth_estimation_and_dpt` | `depth_pro, dpt, zoedepth` | `Intel/dpt-hybrid-midas`, `apple/DepthPro-hf`, `Intel/zoedepth-nyu-kitti`, `Intel/dpt-large` |
| `audio` | `audio.neural_codec_rvq_fsq` | `dac, encodec, neucodec` | `descript/dac_44khz`, `neuphonic/neucodec`, `facebook/encodec_24khz` |
| `bio_omics` | `bio_omics.dna_genomic_language_model` | `bio_omics.dna_genomic_language_model` | `zhihan1996/DNABERT-2-117M`, `arcinstitute/evo2_40b`, `arcinstitute/evo2_7b` |
| `bio_omics` | `bio_omics.protein_language_model` | `BertForMaskedLM, molformer` | `Rostlab/prot_bert`, `ibm-research/MoLFormer-XL-both-10pct`, `ibm/MoLFormer-XL-both-10pct` |
| `multimodal` | `multimodal.late_interaction_retrieval` | `multimodal.late_interaction_retrieval` | `vidore/colqwen2-v1.0`, `vidore/colpali-v1.2`, `vidore/colpali-v1.3` |
| `audio` | `audio.enhancement_separation` | `audio.enhancement_separation` | `inworld/voice-isolator`, `google/magenta-realtime-3` |
| `multimodal` | `multimodal.qformer_bridge` | `blip-2, instructblip` | `Salesforce/blip2-opt-2.7b`, `Salesforce/instructblip-vicuna-7b` |
| `tabular` | `tabular.row_column_pfn` | `tabular.row_column_pfn` | `Prior-Labs/TabPFN-v2-reg`, `Prior-Labs/TabPFN-v2-clf` |
| `text` | `text.pure_ssm_mamba` | `mamba` | `state-spaces/mamba-130m-hf`, `state-spaces/mamba-2.8b-hf` |
| `vision` | `vision.diffusion_linear_attention_dit` | `SanaPipeline, vision.diffusion_linear_attention_dit` | `Efficient-Large-Model/Sana_1600M_1024px`, `Efficient-Large-Model/Sana_1600M_1024px_diffusers` |
| `audio` | `audio.asr_seq2seq` | `moonshine` | `UsefulSensors/moonshine-base` |
| `audio` | `audio.conversational_speech_ar` | `stt` | `kyutai/stt-2.6b-en` |
| `multimodal` | `multimodal.layout_aware_document` | `layoutlmv2` | `microsoft/layoutxlm-base` |
| `multimodal` | `multimodal.multi_vision_backbone` | `cambrian_llama` | `nyu-visionx/cambrian-8b` |
| `multimodal` | `multimodal.perceiver_resampler` | `multimodal.perceiver_resampler` | `openflamingo/OpenFlamingo-9B-vitl-mpt7b` |
| `multimodal` | `multimodal.vision_encoder_decoder` | `pix2struct` | `google/pix2struct-base` |
| `text` | `text.discrete_diffusion_lm` | `llada` | `GSAI-ML/LLaDA-8B-Instruct` |
| `text` | `text.efficient_attention_encoder` | `big_bird` | `google/bigbird-roberta-base` |
| `text` | `text.permutation_lm` | `xlnet` | `xlnet/xlnet-base-cased` |
| `vision` | `vision.dense_segmentation` | `oneformer` | `shi-labs/oneformer_ade20k_swin_large` |
| `vision` | `vision.masked_image_reconstruction` | `vit_mae` | `facebook/vit-mae-base` |
| `vision` | `vision.open_vocab_detection` | `owlvit` | `google/owlvit-base-patch32` |
| `vision` | `vision.optical_flow_tracking` | `vision.optical_flow_tracking` | `facebook/cotracker3` |

### Priority P3 (56 HF Repos)

| Domain Family | Subfamily | Architecture Keys | Top Verified HF Repo IDs |
| --- | --- | --- | --- |
| `text` | `text.hybrid_ssm_transformer` | `bailing_hybrid, falcon_h1, granitemoehybrid, jamba, stripedhyena (+1 more)` | `Zyphra/Zamba2-7B-instruct`, `tiiuae/Falcon-H1-7B-Instruct`, `ai21labs/Jamba-v0.1`, `inclusionAI/Ling-2.6-1T`, `togethercomputer/evo-1-131k-base`, `fdtn-ai/antares-1b` (+4 more) |
| `text` | `text.linear_rnn_xlstm` | `recurrent_gemma, rwkv6, text.linear_rnn_xlstm, xlstm` | `BlinkDL/rwkv-7-world`, `google/recurrentgemma-2b-it`, `NX-AI/xLSTM-7b`, `RWKV/v6-Finch-7B-HF`, `google/recurrentgemma-9b-it` |
| `geospatial` | `geospatial.geospatial_foundation_model` | `geospatial.geospatial_foundation_model` | `ibm-esa-geospatial/TerraMind-1.0-base`, `ibm-nasa-geospatial/Prithvi-EO-2.0-300M`, `ibm-nasa-geospatial/Prithvi-EO-2.0-600M`, `ibm-nasa-geospatial/Prithvi-EO-1.0-100M` |
| `audio` | `audio.diffusion_latent_and_dit` | `AudioLDM2Pipeline, MossSoundEffectPipeline, minimax_music3` | `cvssp/audioldm2`, `OpenMOSS-Team/MOSS-SoundEffect-v2.0`, `MiniMaxAI/MiniMax-Music3` |
| `medical` | `medical.medical_segmentation` | `medical.medical_segmentation` | `microsoft/BiomedParse`, `MONAI/maisi_ct_generative`, `MONAI/vista3d` |
| `vision` | `vision.promptable_segmentation` | `vision.promptable_segmentation` | `An-619/FastSAM`, `dhkim2810/MobileSAM`, `yunyangx/EfficientSAM` |
| `vision` | `vision.super_resolution` | `swin2sr, vision.super_resolution` | `caidas/swin2SR-classical-sr-x2-64`, `ai-forever/Real-ESRGAN`, `Kijai/SUPIR_pruned` |
| `spatial_3d` | `spatial_3d.3d_shape_generation` | `TripoSGPipeline, Zero123PlusPipeline` | `VAST-AI/TripoSG`, `sudo-ai/zero123plus-v1.2` |
| `text` | `text.looped_recurrent_depth` | `dory, ouro` | `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16`, `ByteDance/Ouro-2.6B-Thinking` |
| `text` | `text.pure_ssm_mamba` | `mamba2, text.pure_ssm_mamba` | `mistralai/Mamba-Codestral-7B-v0.1`, `state-spaces/mamba2-2.7b` |
| `vision` | `vision.depth_estimation_and_dpt` | `MarigoldDepthPipeline` | `prs-eth/marigold-depth-v1-1`, `prs-eth/marigold-depth-v1-0` |
| `vision` | `vision.masked_image_reconstruction` | `beit` | `microsoft/beit-base-patch16-224-pt22k-ft22k`, `microsoft/beit-base-patch16-224` |
| `bio_omics` | `bio_omics.dna_genomic_language_model` | `enformer` | `EleutherAI/enformer-official-rough` |
| `bio_omics` | `bio_omics.protein_language_model` | `EsmForMaskedLM` | `InstaDeepAI/nucleotide-transformer-v2-500m-multi-species` |
| `multimodal` | `multimodal.encoder_free_vlm` | `fuyu` | `adept/fuyu-8b` |
| `multimodal` | `multimodal.fusion_encoder_vl` | `kosmos-2` | `microsoft/kosmos-2-patch14-224` |
| `tabular` | `tabular.row_column_pfn` | `tabfm` | `google/tabfm-1.0.0-pytorch` |
| `text` | `text.causal_ternary_bitnet` | `bitnet` | `microsoft/bitnet-b1.58-2B-4T` |
| `text` | `text.efficient_attention_encoder` | `reformer` | `google/reformer-crime-and-punishment` |
| `video` | `video.factorized_spatiotemporal_transformer` | `timesformer` | `facebook/timesformer-base-finetuned-k400` |
| `video` | `video.joint_spatiotemporal_transformer` | `video.joint_spatiotemporal_transformer` | `OpenGVLab/InternVideo2-Stage2_1B-224p-f4` |
| `video` | `video.masked_video_pretraining` | `videomae` | `MCG-NJU/videomae-base` |
| `vision` | `vision.dense_segmentation` | `vision.dense_segmentation` | `xdecoder/SEEM` |
| `vision` | `vision.diffusion_prior_cascade_unclip` | `StableCascadeDecoderPipeline` | `stabilityai/stable-cascade` |
| `vision` | `vision.object_detection_set` | `deformable_detr` | `SenseTime/deformable-detr` |
| `vision` | `vision.pose_keypoint` | `vision.pose_keypoint` | `yzd-v/DWPose` |
| `world_models` | `world_models.joint_embedding_predictive` | `ijepa` | `facebook/ijepa_vith14_1k` |

### Priority P4 (27 HF Repos)

| Domain Family | Subfamily | Architecture Keys | Top Verified HF Repo IDs |
| --- | --- | --- | --- |
| `audio` | `audio.diffusion_latent_and_dit` | `ACEStepTransformer2DModel, AudioLDMPipeline, diffrhythm` | `cvssp/audioldm-s-full-v2`, `cvssp/audioldm-m-full`, `ASLP-lab/DiffRhythm-base`, `ASLP-lab/DiffRhythm-full`, `ACE-Step/ACE-Step-v1-3.5B` |
| `bio_omics` | `bio_omics.protein_language_model` | `bio_omics.protein_language_model, progen` | `EvolutionaryScale/esmc-300m-2024-12`, `biohub/esm3-sm-open-v1`, `EvolutionaryScale/esm3-sm-open-v1`, `EvolutionaryScale/esmc-600m-2024-12`, `hugohrban/progen2-large` |
| `spatial_3d` | `spatial_3d.3d_shape_generation` | `MVDiffusionImagePipeline, ShapEPipeline, Zero123Pipeline, shape_opt` | `openai/shap-e`, `Yiwen-ntu/MeshAnythingV2`, `flamehaze1115/wonder3d-v1.0`, `ashawkey/zero123-xl-diffusers` |
| `vision` | `vision.diffusion_prior_cascade_unclip` | `Kandinsky3Pipeline, KandinskyV22Pipeline, WuerstchenDecoderPipeline` | `kandinsky-community/kandinsky-2-2-decoder`, `kandinsky-community/kandinsky-3`, `warp-ai/wuerstchen` |
| `bio_omics` | `bio_omics.dna_genomic_language_model` | `hyenadna` | `LongSafari/hyenadna-large-1m-seqlen-hf`, `LongSafari/hyenadna-medium-160k-seqlen-hf` |
| `robotics_control` | `robotics_control.vla_robotics` | `gr00t_n1, gr00t_n1_5` | `nvidia/GR00T-N1.5-3B`, `nvidia/GR00T-N1-2B` |
| `audio` | `audio.speech_emotion_prosody` | `audio.speech_emotion_prosody` | `microsoft/OmniParser-v2.0` |
| `medical` | `medical.radiology_vision_language` | `chexagent` | `StanfordAIMI/CheXagent-8b` |
| `multimodal` | `multimodal.image_prefix_captioner` | `git` | `xai-org/grok-2` |
| `robotics_control` | `robotics_control.offline_rl_policy` | `decision_transformer` | `edbeeching/decision-transformer-gym-hopper-medium` |
| `time_series` | `time_series.patch_transformer_forecaster` | `patchtst` | `ibm-granite/granite-timeseries-patchtst` |
| `vision` | `vision.diffusion_consistency_distilled` | `ConsistencyModelPipeline` | `openai/diffusers-ct_imagenet64` |

### Priority P5 (16 HF Repos)

| Domain Family | Subfamily | Architecture Keys | Top Verified HF Repo IDs |
| --- | --- | --- | --- |
| `bio_omics` | `bio_omics.protein_structure_prediction` | `bio_omics.protein_structure_prediction` | `boltz-community/boltz-1`, `boltz-community/boltz-2`, `chaidiscovery/chai-1` |
| `science_physics` | `science_physics.graph_neural_operator` | `science_physics.graph_neural_operator` | `facebook/UMA`, `facebook/OMol25`, `microsoft/mattergen` |
| `spatial_3d` | `spatial_3d.3d_shape_generation` | `DetailGen3DPipeline, StableUnCLIPImg2ImgPipeline, spatial_3d.gaussian_splatting` | `VAST-AI/DetailGen3D`, `pengHTYX/MacLab-Era3D-512-6view`, `ashawkey/LGM` |
| `science_physics` | `science_physics.weather_climate_model` | `science_physics.weather_climate_model` | `microsoft/aurora`, `tungnd/climax` |
| `audio` | `audio.voice_conversion` | `audio.voice_conversion` | `Plachta/Seed-VC` |
| `biosignal` | `biosignal.ecg_encoder` | `biosignal.ecg_encoder` | `wanglab/ecg-fm` |
| `geospatial` | `geospatial.geospatial_foundation_model` | `geovit+dofa` | `made-with-clay/Clay` |
| `medical` | `medical.radiology_vision_language` | `medical.radiology_vision_language` | `lion-ai/MedImageInsights` |
| `world_models` | `world_models.video_diffusion_dynamics` | `world_models.video_diffusion_dynamics` | `Etched/oasis-500m` |

## Full Verified Hugging Face Model Registry (1,203 Models)

| # | Priority | Hugging Face Repo ID | Domain Family | Subfamily | Architecture Key | Status |
| ---: | :---: | --- | --- | --- | --- | :---: |
| 1 | `P0` | `sentence-transformers/all-MiniLM-L6-v2` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 2 | `P0` | `autogluon/chronos-2` | `time_series` | `time_series.encoder_forecaster` | `t5` | `[x]` |
| 3 | `P0` | `cross-encoder/ms-marco-MiniLM-L6-v2` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 4 | `P0` | `BAAI/bge-small-en-v1.5` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 5 | `P0` | `BAAI/bge-m3` | `text` | `text.encoder_only_postln` | `xlm-roberta` | `[x]` |
| 6 | `P0` | `openai-community/gpt2` | `text` | `text.causal_dense_llm` | `gpt2` | `[x]` |
| 7 | `P0` | `google-bert/bert-base-uncased` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 8 | `P0` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 9 | `P0` | `BAAI/bge-large-en-v1.5` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 10 | `P0` | `sentence-transformers/all-mpnet-base-v2` | `text` | `text.encoder_only_postln` | `mpnet` | `[x]` |
| 11 | `P0` | `Qwen/Qwen3-4B-Instruct-2507` | `text` | `text.causal_dense_llm` | `qwen3` | `[x]` |
| 12 | `P0` | `openai/clip-vit-base-patch32` | `multimodal` | `multimodal.dual_contrastive` | `clip` | `[x]` |
| 13 | `P0` | `google-t5/t5-small` | `text` | `text.encoder_decoder` | `t5` | `[x]` |
| 14 | `P0` | `deepseek-ai/DeepSeek-V3.2` | `text` | `text.sparse_indexer_llm` | `deepseek_v32` | `[x]` |
| 15 | `P0` | `microsoft/Florence-2-base` | `multimodal` | `multimodal.vision_encoder_decoder` | `florence2` | `[x]` |
| 16 | `P0` | `hexgrad/Kokoro-82M` | `audio` | `audio.ar_codec_tts_music` | `audio.neural_vocoder` | `[x]` |
| 17 | `P0` | `Alibaba-NLP/gte-multilingual-base` | `text` | `text.encoder_only_rope` | `gte` | `[x]` |
| 18 | `P0` | `BAAI/bge-reranker-v2-m3` | `text` | `text.encoder_only_postln` | `xlm-roberta` | `[x]` |
| 19 | `P0` | `Qwen/Qwen3-14B` | `text` | `text.causal_dense_llm` | `qwen3` | `[x]` |
| 20 | `P0` | `amazon/chronos-2` | `time_series` | `time_series.encoder_forecaster` | `t5` | `[x]` |
| 21 | `P0` | `Qwen/Qwen3-0.6B` | `text` | `text.causal_dense_llm` | `qwen3` | `[x]` |
| 22 | `P0` | `Comfy-Org/Qwen-Image-2.1` | `vision` | `vision.diffusion_mmdit_flow_matching` | `vision.diffusion_mmdit_flow_matching` | `[x]` |
| 23 | `P0` | `Systran/faster-whisper-small` | `audio` | `audio.asr_seq2seq` | `audio.asr_seq2seq` | `[x]` |
| 24 | `P0` | `nomic-ai/nomic-embed-text-v1.5` | `text` | `text.encoder_only_rope` | `nomic_bert` | `[x]` |
| 25 | `P0` | `BAAI/bge-base-en-v1.5` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 26 | `P0` | `intfloat/multilingual-e5-large` | `text` | `text.encoder_only_postln` | `xlm-roberta` | `[x]` |
| 27 | `P0` | `FacebookAI/xlm-roberta-base` | `text` | `text.encoder_only_postln` | `xlm-roberta` | `[x]` |
| 28 | `P0` | `FacebookAI/roberta-base` | `text` | `text.encoder_only_postln` | `roberta` | `[x]` |
| 29 | `P0` | `Snowflake/snowflake-arctic-embed-l-v2.0` | `text` | `text.encoder_only_postln` | `xlm-roberta` | `[x]` |
| 30 | `P0` | `google/vit-base-patch16-224` | `vision` | `vision.isotropic_vit` | `vit` | `[x]` |
| 31 | `P0` | `laion/clap-htsat-fused` | `multimodal` | `multimodal.dual_contrastive` | `clap` | `[x]` |
| 32 | `P0` | `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` | `multimodal` | `multimodal.dual_contrastive` | `clip` | `[x]` |
| 33 | `P0` | `Comfy-Org/Krea-2` | `vision` | `vision.diffusion_mmdit_flow_matching` | `vision.diffusion_mmdit_flow_matching` | `[x]` |
| 34 | `P0` | `MiniMaxAI/MiniMax-H3` | `video` | `video.diffusion_dit_flow_generation` | `video.diffusion_dit_flow_generation` | `[x]` |
| 35 | `P0` | `pyannote/speaker-diarization-3.1` | `audio` | `audio.speaker_diarization_vad` | `audio.speaker_diarization_vad` | `[x]` |
| 36 | `P0` | `microsoft/mdeberta-v3-base` | `text` | `text.encoder_only_postln` | `deberta-v2` | `[x]` |
| 37 | `P0` | `facebook/opt-125m` | `text` | `text.causal_dense_llm` | `opt` | `[x]` |
| 38 | `P0` | `openai/gpt-oss-20b` | `text` | `text.causal_moe` | `gpt_oss` | `[x]` |
| 39 | `P0` | `openai/whisper-small` | `audio` | `audio.asr_seq2seq` | `whisper` | `[x]` |
| 40 | `P0` | `openai/clip-vit-large-patch14` | `multimodal` | `multimodal.dual_contrastive` | `clip` | `[x]` |
| 41 | `P0` | `Qwen/Qwen3-8B` | `text` | `text.causal_dense_llm` | `qwen3` | `[x]` |
| 42 | `P0` | `google/gemma-4-31B-it` | `multimodal` | `multimodal.unified_any_to_any` | `gemma4` | `[x]` |
| 43 | `P0` | `intfloat/multilingual-e5-base` | `text` | `text.encoder_only_postln` | `xlm-roberta` | `[x]` |
| 44 | `P0` | `openai/whisper-base` | `audio` | `audio.asr_seq2seq` | `whisper` | `[x]` |
| 45 | `P0` | `Qwen/Qwen2.5-7B-Instruct` | `text` | `text.causal_dense_llm` | `qwen2` | `[x]` |
| 46 | `P0` | `Qwen/Qwen3-Embedding-0.6B` | `text` | `text.causal_dense_llm` | `qwen3` | `[x]` |
| 47 | `P0` | `pyannote/speaker-diarization-community-1` | `audio` | `audio.speaker_diarization_vad` | `audio.speaker_diarization_vad` | `[x]` |
| 48 | `P0` | `stabilityai/stable-diffusion-xl-base-1.0` | `vision` | `vision.diffusion_latent_unet` | `StableDiffusionXLPipeline` | `[x]` |
| 49 | `P0` | `facebook/dinov2-base` | `vision` | `vision.isotropic_vit` | `dinov2` | `[x]` |
| 50 | `P0` | `pyannote/wespeaker-voxceleb-resnet34-LM` | `audio` | `audio.speaker_diarization_vad` | `audio.speaker_diarization_vad` | `[x]` |
| 51 | `P0` | `zai-org/GLM-5.3-Flash` | `multimodal` | `multimodal.spatial_merger_vlm` | `glm5_next` | `[x]` |
| 52 | `P0` | `openai/whisper-large-v3-turbo` | `audio` | `audio.asr_seq2seq` | `whisper` | `[x]` |
| 53 | `P0` | `Qwen/Qwen3-32B` | `text` | `text.causal_dense_llm` | `qwen3` | `[x]` |
| 54 | `P0` | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | `audio` | `audio.ar_codec_tts_music` | `qwen3_tts` | `[x]` |
| 55 | `P0` | `coqui/XTTS-v2` | `audio` | `audio.ar_codec_tts_music` | `audio.flow_diffusion_tts` | `[x]` |
| 56 | `P0` | `ResembleAI/chatterbox` | `audio` | `audio.ar_codec_tts_music` | `audio.ar_codec_tts_music` | `[x]` |
| 57 | `P0` | `pyannote/segmentation-3.0` | `audio` | `audio.speaker_diarization_vad` | `audio.speaker_diarization_vad` | `[x]` |
| 58 | `P0` | `Qwen/Qwen3.8-27B` | `multimodal` | `multimodal.spatial_merger_vlm` | `qwen3_5` | `[x]` |
| 59 | `P0` | `baidu/Unlimited-OCR` | `multimodal` | `multimodal.multi_vision_backbone` | `unlimited_ocr` | `[x]` |
| 60 | `P0` | `microsoft/wavlm-large` | `audio` | `audio.waveform_ssl_encoder` | `wavlm` | `[x]` |
| 61 | `P0` | `FacebookAI/xlm-roberta-large` | `text` | `text.encoder_only_postln` | `xlm-roberta` | `[x]` |
| 62 | `P0` | `distilbert/distilbert-base-uncased` | `text` | `text.encoder_only_postln` | `distilbert` | `[x]` |
| 63 | `P0` | `Qwen/Qwen2.5-1.5B-Instruct` | `text` | `text.causal_dense_llm` | `qwen2` | `[x]` |
| 64 | `P0` | `google/gemma-4-E4B-it` | `multimodal` | `multimodal.unified_any_to_any` | `gemma4` | `[x]` |
| 65 | `P0` | `Qwen/Qwen3.5-4B` | `multimodal` | `multimodal.spatial_merger_vlm` | `qwen3_5` | `[x]` |
| 66 | `P0` | `meta-llama/Llama-3.1-8B-Instruct` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 67 | `P0` | `Qwen/Qwen2.5-0.5B-Instruct` | `text` | `text.causal_dense_llm` | `qwen2` | `[x]` |
| 68 | `P0` | `Qwen/Qwen3-4B` | `text` | `text.causal_dense_llm` | `qwen3` | `[x]` |
| 69 | `P0` | `speechbrain/spkrec-ecapa-voxceleb` | `audio` | `audio.speaker_diarization_vad` | `audio.speaker_diarization_vad` | `[x]` |
| 70 | `P0` | `Lightricks/LTX-2.5` | `video` | `video.diffusion_dit_flow_generation` | `video.diffusion_dit_flow_generation` | `[x]` |
| 71 | `P0` | `Alibaba-NLP/gte-large-en-v1.5` | `text` | `text.encoder_only_rope` | `gte` | `[x]` |
| 72 | `P0` | `google/gemma-4-26B-A4B-it` | `multimodal` | `multimodal.unified_any_to_any` | `gemma4` | `[x]` |
| 73 | `P0` | `Qwen/Qwen3.6-35B-A3B` | `multimodal` | `multimodal.spatial_merger_vlm` | `qwen3_5_moe` | `[x]` |
| 74 | `P0` | `distilbert/distilbert-base-uncased-finetuned-sst-2-english` | `text` | `text.encoder_only_postln` | `distilbert` | `[x]` |
| 75 | `P0` | `ProsusAI/finbert` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 76 | `P0` | `openai/whisper-large-v3` | `audio` | `audio.asr_seq2seq` | `whisper` | `[x]` |
| 77 | `P0` | `Qwen/Qwen3-VL-8B-Instruct` | `multimodal` | `multimodal.spatial_merger_vlm` | `qwen3_vl` | `[x]` |
| 78 | `P0` | `google-bert/bert-base-cased` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 79 | `P0` | `Qwen/Qwen2.5-VL-7B-Instruct` | `multimodal` | `multimodal.spatial_merger_vlm` | `qwen2_5_vl` | `[x]` |
| 80 | `P0` | `facebook/bart-large-mnli` | `text` | `text.encoder_decoder` | `bart` | `[x]` |
| 81 | `P0` | `FacebookAI/roberta-large` | `text` | `text.encoder_only_postln` | `roberta` | `[x]` |
| 82 | `P0` | `sentence-transformers/all-MiniLM-L12-v2` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 83 | `P0` | `microsoft/TRELLIS.2-4B` | `spatial_3d` | `spatial_3d.3d_shape_generation` | `spatial_3d.3d_shape_generation` | `[x]` |
| 84 | `P0` | `answerdotai/ModernBERT-base` | `text` | `text.encoder_only_rope` | `modernbert` | `[x]` |
| 85 | `P0` | `google/gemma-4-E2B-it` | `multimodal` | `multimodal.unified_any_to_any` | `gemma4` | `[x]` |
| 86 | `P0` | `emilyalsentzer/Bio_ClinicalBERT` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 87 | `P0` | `Lightricks/LTX-Video` | `video` | `video.diffusion_dit_flow_generation` | `LTXPipeline` | `[x]` |
| 88 | `P0` | `facebook/dinov2-small` | `vision` | `vision.isotropic_vit` | `dinov2` | `[x]` |
| 89 | `P0` | `microsoft/TRELLIS-image-large` | `spatial_3d` | `spatial_3d.3d_shape_generation` | `spatial_3d.3d_shape_generation` | `[x]` |
| 90 | `P0` | `Qwen/Qwen3-Reranker-4B` | `text` | `text.causal_dense_llm` | `qwen3` | `[x]` |
| 91 | `P0` | `Qwen/Qwen2.5-3B-Instruct` | `text` | `text.causal_dense_llm` | `qwen2` | `[x]` |
| 92 | `P0` | `deepseek-ai/DeepSeek-R1` | `text` | `text.causal_mla` | `deepseek_v3` | `[x]` |
| 93 | `P0` | `cardiffnlp/twitter-roberta-base-sentiment-latest` | `text` | `text.encoder_only_postln` | `roberta` | `[x]` |
| 94 | `P0` | `Qwen/Qwen3-ASR-1.7B` | `multimodal` | `multimodal.audio_language_model` | `qwen3_asr` | `[x]` |
| 95 | `P0` | `deepseek-ai/DeepSeek-OCR` | `multimodal` | `multimodal.multi_vision_backbone` | `deepseek_vl_v2` | `[x]` |
| 96 | `P0` | `google/timesfm-2.5-200m-pytorch` | `time_series` | `time_series.seq2seq_forecaster` | `timesfm` | `[x]` |
| 97 | `P0` | `facebook/musicgen-medium` | `audio` | `audio.diffusion_latent_and_dit` | `musicgen` | `[x]` |
| 98 | `P0` | `vikhyatk/moondream2` | `multimodal` | `multimodal.spatial_merger_vlm` | `moondream1` | `[x]` |
| 99 | `P0` | `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 100 | `P0` | `Qwen/Qwen2.5-VL-3B-Instruct` | `multimodal` | `multimodal.spatial_merger_vlm` | `qwen2_5_vl` | `[x]` |
| 101 | `P0` | `Qwen/Qwen3-1.7B` | `text` | `text.causal_dense_llm` | `qwen3` | `[x]` |
| 102 | `P0` | `Systran/faster-whisper-large-v3` | `audio` | `audio.asr_seq2seq` | `audio.asr_seq2seq` | `[x]` |
| 103 | `P0` | `mixedbread-ai/mxbai-embed-large-v1` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 104 | `P0` | `Comfy-Org/Flux-2-Klein-4B` | `vision` | `vision.diffusion_mmdit_flow_matching` | `vision.diffusion_mmdit_flow_matching` | `[x]` |
| 105 | `P0` | `BAAI/bge-reranker-large` | `text` | `text.encoder_only_postln` | `xlm-roberta` | `[x]` |
| 106 | `P0` | `Qwen/Qwen3-Embedding-8B` | `text` | `text.causal_dense_llm` | `qwen3` | `[x]` |
| 107 | `P0` | `stabilityai/stable-fast-3d` | `spatial_3d` | `spatial_3d.3d_shape_generation` | `spatial_3d.3d_shape_generation` | `[x]` |
| 108 | `P0` | `openai/gpt-oss-120b` | `text` | `text.causal_moe` | `gpt_oss` | `[x]` |
| 109 | `P0` | `Qwen/Qwen3.5-0.8B` | `multimodal` | `multimodal.spatial_merger_vlm` | `qwen3_5` | `[x]` |
| 110 | `P0` | `google-t5/t5-base` | `text` | `text.encoder_decoder` | `t5` | `[x]` |
| 111 | `P0` | `Qwen/Qwen3-Coder-30B-A3B-Instruct` | `text` | `text.causal_moe` | `qwen3_moe` | `[x]` |
| 112 | `P0` | `microsoft/deberta-v3-base` | `text` | `text.encoder_only_postln` | `deberta-v2` | `[x]` |
| 113 | `P0` | `google-bert/bert-base-multilingual-cased` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 114 | `P0` | `MIT/ast-finetuned-audioset-10-10-0.4593` | `audio` | `audio.mel_patch_encoder` | `audio-spectrogram-transformer` | `[x]` |
| 115 | `P0` | `intfloat/e5-small-v2` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 116 | `P0` | `Comfy-Org/Flux-2-Dev` | `vision` | `vision.diffusion_mmdit_flow_matching` | `vision.diffusion_mmdit_flow_matching` | `[x]` |
| 117 | `P0` | `Qwen/Qwen3-Embedding-4B` | `text` | `text.causal_dense_llm` | `qwen3` | `[x]` |
| 118 | `P0` | `Qwen/Qwen3.6-27B` | `multimodal` | `multimodal.spatial_merger_vlm` | `qwen3_5` | `[x]` |
| 119 | `P0` | `openai/clip-vit-base-patch16` | `multimodal` | `multimodal.dual_contrastive` | `clip` | `[x]` |
| 120 | `P0` | `mistralai/Mistral-7B-Instruct-v0.3` | `text` | `text.causal_dense_llm` | `mistral` | `[x]` |
| 121 | `P0` | `meta-llama/Llama-3.2-1B-Instruct` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 122 | `P0` | `IDEA-Research/grounding-dino-base` | `vision` | `vision.open_vocab_detection` | `grounding-dino` | `[x]` |
| 123 | `P0` | `google/siglip2-base-patch16-224` | `vision` | `vision.siglip_naflex_pooler` | `siglip` | `[x]` |
| 124 | `P0` | `stable-diffusion-v1-5/stable-diffusion-v1-5` | `vision` | `vision.diffusion_latent_unet` | `StableDiffusionPipeline` | `[x]` |
| 125 | `P0` | `depth-anything/Depth-Anything-V2-Small-hf` | `vision` | `vision.depth_estimation_and_dpt` | `depth_anything` | `[x]` |
| 126 | `P0` | `google/gemma-4-12B-it` | `multimodal` | `multimodal.unified_any_to_any` | `gemma4_unified` | `[x]` |
| 127 | `P0` | `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` | `multimodal` | `multimodal.token_fusion_mlp` | `smolvlm` | `[x]` |
| 128 | `P0` | `Falconsai/nsfw_image_detection` | `vision` | `vision.isotropic_vit` | `vit` | `[x]` |
| 129 | `P0` | `facebook/wav2vec2-base-960h` | `audio` | `audio.waveform_ssl_encoder` | `wav2vec2` | `[x]` |
| 130 | `P0` | `openai-community/gpt2-large` | `text` | `text.causal_dense_llm` | `gpt2` | `[x]` |
| 131 | `P0` | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | `audio` | `audio.ar_codec_tts_music` | `qwen3_tts` | `[x]` |
| 132 | `P0` | `BAAI/bge-reranker-base` | `text` | `text.encoder_only_postln` | `xlm-roberta` | `[x]` |
| 133 | `P0` | `openbmb/VoxCPM2` | `audio` | `audio.ar_codec_tts_music` | `audio.ar_codec_tts_music` | `[x]` |
| 134 | `P0` | `zai-org/GLM-5.2` | `text` | `text.causal_mla` | `glm_moe_dsa` | `[x]` |
| 135 | `P0` | `SG161222/RealVisXL_V5.0` | `vision` | `vision.diffusion_latent_unet` | `StableDiffusionXLPipeline` | `[x]` |
| 136 | `P0` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `text` | `text.causal_dense_llm` | `qwen2` | `[x]` |
| 137 | `P0` | `google/embeddinggemma-300m` | `text` | `text.causal_dense_llm` | `gemma3_text` | `[x]` |
| 138 | `P0` | `nomic-ai/nomic-embed-text-v1` | `text` | `text.encoder_only_rope` | `nomic_bert` | `[x]` |
| 139 | `P0` | `google/owlv2-base-patch16-ensemble` | `vision` | `vision.open_vocab_detection` | `owlv2` | `[x]` |
| 140 | `P0` | `Lightricks/LTX-2.3` | `video` | `video.diffusion_dit_flow_generation` | `video.diffusion_dit_flow_generation` | `[x]` |
| 141 | `P0` | `facebook/sam3` | `video` | `video.streaming_memory` | `sam3_video` | `[x]` |
| 142 | `P0` | `openai/whisper-tiny` | `audio` | `audio.asr_seq2seq` | `whisper` | `[x]` |
| 143 | `P0` | `microsoft/table-transformer-structure-recognition` | `vision` | `vision.object_detection_set` | `table-transformer` | `[x]` |
| 144 | `P0` | `HuggingFaceTB/SmolLM2-135M-Instruct` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 145 | `P0` | `Qwen/Qwen3-Reranker-0.6B` | `text` | `text.causal_dense_llm` | `qwen3` | `[x]` |
| 146 | `P0` | `deepseek-ai/DeepSeek-V3` | `text` | `text.causal_mla` | `deepseek_v3` | `[x]` |
| 147 | `P0` | `amazon/chronos-bolt-small` | `time_series` | `time_series.encoder_forecaster` | `t5` | `[x]` |
| 148 | `P0` | `dslim/bert-base-NER` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 149 | `P0` | `cross-encoder/ms-marco-MiniLM-L-12-v2` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 150 | `P0` | `SWivid/F5-TTS` | `audio` | `audio.ar_codec_tts_music` | `audio.flow_diffusion_tts` | `[x]` |
| 151 | `P0` | `Qwen/Qwen2.5-7B-Instruct-AWQ` | `text` | `text.causal_dense_llm` | `qwen2` | `[x]` |
| 152 | `P0` | `Qwen/Qwen3-TTS-12Hz-0.6B-Base` | `audio` | `audio.ar_codec_tts_music` | `qwen3_tts` | `[x]` |
| 153 | `P0` | `Qwen/Qwen3-30B-A3B` | `text` | `text.causal_moe` | `qwen3_moe` | `[x]` |
| 154 | `P0` | `allenai/specter2_base` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 155 | `P0` | `google/siglip-so400m-patch14-384` | `vision` | `vision.siglip_naflex_pooler` | `siglip` | `[x]` |
| 156 | `P0` | `facebook/bart-large-cnn` | `text` | `text.encoder_decoder` | `bart` | `[x]` |
| 157 | `P0` | `intfloat/e5-base-v2` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 158 | `P0` | `laion/clap-htsat-unfused` | `multimodal` | `multimodal.dual_contrastive` | `clap` | `[x]` |
| 159 | `P0` | `colbert-ir/colbertv2.0` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 160 | `P0` | `sentence-transformers/LaBSE` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 161 | `P0` | `google/flan-t5-base` | `text` | `text.encoder_decoder` | `t5` | `[x]` |
| 162 | `P0` | `Lykon/dreamshaper-7` | `vision` | `vision.diffusion_latent_unet` | `StableDiffusionPipeline` | `[x]` |
| 163 | `P0` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 164 | `P0` | `mistralai/Mistral-7B-Instruct-v0.2` | `text` | `text.causal_dense_llm` | `mistral` | `[x]` |
| 165 | `P0` | `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 166 | `P0` | `google/siglip-base-patch16-224` | `vision` | `vision.siglip_naflex_pooler` | `siglip` | `[x]` |
| 167 | `P0` | `google-bert/bert-large-uncased` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 168 | `P0` | `cagliostrolab/animagine-xl-4.0` | `vision` | `vision.diffusion_latent_unet` | `StableDiffusionXLPipeline` | `[x]` |
| 169 | `P0` | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` | `text` | `text.encoder_only_postln` | `deberta-v2` | `[x]` |
| 170 | `P0` | `deepseek-ai/DeepSeek-R1-Distill-Qwen-32B` | `text` | `text.causal_dense_llm` | `qwen2` | `[x]` |
| 171 | `P0` | `intfloat/e5-large-v2` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 172 | `P0` | `Qwen/Qwen3-30B-A3B-Instruct-2507` | `text` | `text.causal_moe` | `qwen3_moe` | `[x]` |
| 173 | `P0` | `facebook/dinov2-large` | `vision` | `vision.isotropic_vit` | `dinov2` | `[x]` |
| 174 | `P0` | `facebook/dino-vitb16` | `vision` | `vision.isotropic_vit` | `vit` | `[x]` |
| 175 | `P0` | `IDEA-Research/grounding-dino-tiny` | `vision` | `vision.open_vocab_detection` | `grounding-dino` | `[x]` |
| 176 | `P0` | `amazon/chronos-t5-base` | `time_series` | `time_series.encoder_forecaster` | `t5` | `[x]` |
| 177 | `P0` | `RunDiffusion/Juggernaut-XL-v9` | `vision` | `vision.diffusion_latent_unet` | `StableDiffusionXLPipeline` | `[x]` |
| 178 | `P0` | `microsoft/deberta-v3-large` | `text` | `text.encoder_only_postln` | `deberta-v2` | `[x]` |
| 179 | `P0` | `google/siglip2-so400m-patch14-384` | `vision` | `vision.siglip_naflex_pooler` | `siglip` | `[x]` |
| 180 | `P0` | `microsoft/wavlm-base-plus` | `audio` | `audio.waveform_ssl_encoder` | `wavlm` | `[x]` |
| 181 | `P0` | `zai-org/GLM-5.3` | `text` | `text.causal_mla` | `glm_moe_dsa` | `[x]` |
| 182 | `P0` | `meta-llama/Llama-3.2-3B-Instruct` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 183 | `P0` | `laion/larger_clap_general` | `multimodal` | `multimodal.dual_contrastive` | `clap` | `[x]` |
| 184 | `P0` | `meta-llama/Meta-Llama-3-8B-Instruct` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 185 | `P0` | `unsloth/gpt-oss-20b-GGUF` | `text` | `text.causal_moe` | `gpt_oss` | `[x]` |
| 186 | `P0` | `TencentARC/InstantMesh` | `spatial_3d` | `spatial_3d.3d_shape_generation` | `spatial_3d.3d_shape_generation` | `[x]` |
| 187 | `P0` | `laion/CLIP-ViT-H-14-laion2B-s32B-b79K` | `multimodal` | `multimodal.dual_contrastive` | `clip` | `[x]` |
| 188 | `P0` | `stabilityai/TripoSR` | `spatial_3d` | `spatial_3d.3d_shape_generation` | `spatial_3d.3d_shape_generation` | `[x]` |
| 189 | `P0` | `Qwen/Qwen2.5-32B-Instruct` | `text` | `text.causal_dense_llm` | `qwen2` | `[x]` |
| 190 | `P0` | `distil-whisper/distil-large-v3` | `audio` | `audio.asr_seq2seq` | `whisper` | `[x]` |
| 191 | `P0` | `stabilityai/sdxl-turbo` | `vision` | `vision.diffusion_latent_unet` | `StableDiffusionXLPipeline` | `[x]` |
| 192 | `P0` | `Qwen/Qwen3-0.6B-Base` | `text` | `text.causal_dense_llm` | `qwen3` | `[x]` |
| 193 | `P0` | `meta-llama/Llama-3.2-1B` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 194 | `P0` | `amazon/chronos-bolt-base` | `time_series` | `time_series.encoder_forecaster` | `t5` | `[x]` |
| 195 | `P0` | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | `multimodal` | `multimodal.spatial_merger_vlm` | `deepseek_v41` | `[x]` |
| 196 | `P0` | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | `text` | `text.causal_dense_llm` | `qwen2` | `[x]` |
| 197 | `P0` | `microsoft/table-transformer-detection` | `vision` | `vision.object_detection_set` | `table-transformer` | `[x]` |
| 198 | `P0` | `amazon/chronos-t5-small` | `time_series` | `time_series.encoder_forecaster` | `t5` | `[x]` |
| 199 | `P0` | `deepseek-ai/DeepSeek-V4.1-Flash` | `multimodal` | `multimodal.spatial_merger_vlm` | `deepseek_v41` | `[x]` |
| 200 | `P0` | `answerdotai/ModernBERT-large` | `text` | `text.encoder_only_rope` | `modernbert` | `[x]` |
| 201 | `P0` | `tencent/Hunyuan3D-2` | `spatial_3d` | `spatial_3d.3d_shape_generation` | `spatial_3d.3d_shape_generation` | `[x]` |
| 202 | `P0` | `thinkingmachines/Inkling-2-Mini` | `multimodal` | `multimodal.spatial_merger_vlm` | `inkling2_loop` | `[x]` |
| 203 | `P0` | `deepseek-ai/DeepSeek-V3.1` | `text` | `text.causal_mla` | `deepseek_v3` | `[x]` |
| 204 | `P0` | `yyfz233/Pi3` | `spatial_3d` | `spatial_3d.3d_shape_generation` | `spatial_3d.3d_shape_generation` | `[x]` |
| 205 | `P0` | `nlptown/bert-base-multilingual-uncased-sentiment` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 206 | `P0` | `facebook/wav2vec2-large-960h-lv60-self` | `audio` | `audio.waveform_ssl_encoder` | `wav2vec2` | `[x]` |
| 207 | `P0` | `Qwen/Qwen2.5-Coder-32B-Instruct` | `text` | `text.causal_dense_llm` | `qwen2` | `[x]` |
| 208 | `P0` | `Qwen/Qwen3.8-Flash-Next` | `multimodal` | `multimodal.spatial_merger_vlm` | `qwen4_exp` | `[x]` |
| 209 | `P0` | `Qwen/Qwen3-ForcedAligner-0.6B` | `multimodal` | `multimodal.audio_language_model` | `qwen3_asr` | `[x]` |
| 210 | `P0` | `meta-llama/Llama-3.1-8B` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 211 | `P0` | `Snowflake/snowflake-arctic-embed-m` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 212 | `P0` | `meta-llama/Llama-3.1-70B-Instruct` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 213 | `P0` | `meta-llama/Llama-3.3-70B-Instruct` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 214 | `P0` | `moonshotai/Kimi-K3` | `multimodal` | `multimodal.spatial_merger_vlm` | `kimi_k3` | `[x]` |
| 215 | `P0` | `ornith-ai/Ornith-1.5-35B-A3B` | `multimodal` | `multimodal.spatial_merger_vlm` | `qwen3_5_moe` | `[x]` |
| 216 | `P0` | `naver/splade-cocondenser-ensembledistil` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 217 | `P0` | `j-hartmann/emotion-english-distilroberta-base` | `text` | `text.encoder_only_postln` | `roberta` | `[x]` |
| 218 | `P0` | `google/flan-t5-large` | `text` | `text.encoder_decoder` | `t5` | `[x]` |
| 219 | `P0` | `stabilityai/sd-turbo` | `vision` | `vision.diffusion_latent_unet` | `StableDiffusionPipeline` | `[x]` |
| 220 | `P0` | `NousResearch/Hermes-3-Llama-3.1-8B` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 221 | `P0` | `deepset/roberta-base-squad2` | `text` | `text.encoder_only_postln` | `roberta` | `[x]` |
| 222 | `P0` | `mistralai/Mistral-Large-4-1T-A52B` | `multimodal` | `multimodal.spatial_merger_vlm` | `mistral_large4` | `[x]` |
| 223 | `P0` | `CompVis/stable-diffusion-v1-4` | `vision` | `vision.diffusion_latent_unet` | `StableDiffusionPipeline` | `[x]` |
| 224 | `P0` | `Qwen/Qwen2.5-14B-Instruct` | `text` | `text.causal_dense_llm` | `qwen2` | `[x]` |
| 225 | `P0` | `jinaai/jina-embeddings-v2-base-en` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 226 | `P0` | `facebook/mms-1b-all` | `audio` | `audio.waveform_ssl_encoder` | `wav2vec2` | `[x]` |
| 227 | `P0` | `meta-llama/Llama-3.2-3B` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 228 | `P0` | `google-t5/t5-large` | `text` | `text.encoder_decoder` | `t5` | `[x]` |
| 229 | `P0` | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | `text` | `text.causal_dense_llm` | `qwen2` | `[x]` |
| 230 | `P0` | `thenlper/gte-large` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 231 | `P0` | `facebook/dinov2-giant` | `vision` | `vision.isotropic_vit` | `dinov2` | `[x]` |
| 232 | `P0` | `allenai/scibert_scivocab_uncased` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 233 | `P0` | `Qwen/Qwen3-ASR-0.6B` | `multimodal` | `multimodal.audio_language_model` | `qwen3_asr` | `[x]` |
| 234 | `P0` | `unsloth/Qwen3-8B-GGUF` | `text` | `text.causal_dense_llm` | `qwen3` | `[x]` |
| 235 | `P0` | `thinkingmachines/Inkling-2-Small` | `multimodal` | `multimodal.spatial_merger_vlm` | `inkling2` | `[x]` |
| 236 | `P0` | `microsoft/Florence-2-large` | `multimodal` | `multimodal.vision_encoder_decoder` | `florence2` | `[x]` |
| 237 | `P0` | `HuggingFaceTB/SmolLM2-360M-Instruct` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 238 | `P0` | `openai/whisper-medium` | `audio` | `audio.asr_seq2seq` | `whisper` | `[x]` |
| 239 | `P0` | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 240 | `P0` | `HuggingFaceTB/SmolLM-135M` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 241 | `P0` | `unsloth/Qwen3-30B-A3B-GGUF` | `text` | `text.causal_moe` | `qwen3_moe` | `[x]` |
| 242 | `P0` | `mistralai/Mistral-7B-v0.1` | `text` | `text.causal_dense_llm` | `mistral` | `[x]` |
| 243 | `P0` | `SG161222/Realistic_Vision_V5.1_noVAE` | `vision` | `vision.diffusion_latent_unet` | `StableDiffusionPipeline` | `[x]` |
| 244 | `P0` | `google/gemma-3-1b-it` | `text` | `text.causal_dense_llm` | `gemma3_text` | `[x]` |
| 245 | `P0` | `HuggingFaceTB/SmolVLM2-2.2B-Instruct` | `multimodal` | `multimodal.token_fusion_mlp` | `smolvlm` | `[x]` |
| 246 | `P0` | `mistralai/Ministral-8B-Instruct-2410` | `text` | `text.causal_dense_llm` | `mistral` | `[x]` |
| 247 | `P0` | `Qwen/Qwen2-7B-Instruct` | `text` | `text.causal_dense_llm` | `qwen2` | `[x]` |
| 248 | `P0` | `Qwen/Qwen3-235B-A22B` | `text` | `text.causal_moe` | `qwen3_moe` | `[x]` |
| 249 | `P0` | `Snowflake/snowflake-arctic-embed-l` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 250 | `P0` | `Salesforce/Llama-xLAM-2-8b-fc-r` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 251 | `P0` | `tencent/Hunyuan3D-2.1` | `spatial_3d` | `spatial_3d.3d_shape_generation` | `spatial_3d.3d_shape_generation` | `[x]` |
| 252 | `P0` | `Qwen/Qwen3-4B-Thinking-2507` | `text` | `text.causal_dense_llm` | `qwen3` | `[x]` |
| 253 | `P0` | `thenlper/gte-base` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 254 | `P0` | `SamLowe/roberta-base-go_emotions` | `text` | `text.encoder_only_postln` | `roberta` | `[x]` |
| 255 | `P0` | `facebook/opt-350m` | `text` | `text.causal_dense_llm` | `opt` | `[x]` |
| 256 | `P0` | `Qwen/Qwen2.5-72B-Instruct` | `text` | `text.causal_dense_llm` | `qwen2` | `[x]` |
| 257 | `P0` | `moonshotai/Kimi-K3.1-Pro` | `multimodal` | `multimodal.spatial_merger_vlm` | `kimi_k31` | `[x]` |
| 258 | `P0` | `dslim/bert-large-NER` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 259 | `P0` | `meta-models/Muse-Glimmer-30B` | `multimodal` | `multimodal.spatial_merger_vlm` | `muse_glimmer` | `[x]` |
| 260 | `P0` | `openai-community/gpt2-medium` | `text` | `text.causal_dense_llm` | `gpt2` | `[x]` |
| 261 | `P0` | `allenai/wildguard` | `text` | `text.causal_dense_llm` | `mistral` | `[x]` |
| 262 | `P0` | `meta-llama/Llama-2-13b-chat-hf` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 263 | `P0` | `openai-community/roberta-base-openai-detector` | `text` | `text.encoder_only_postln` | `roberta` | `[x]` |
| 264 | `P0` | `microsoft/codebert-base` | `text` | `text.encoder_only_postln` | `roberta` | `[x]` |
| 265 | `P0` | `meta-llama/Llama-2-7b-hf` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 266 | `P0` | `Qwen/Qwen3-VL-32B-Instruct` | `multimodal` | `multimodal.spatial_merger_vlm` | `qwen3_vl` | `[x]` |
| 267 | `P0` | `google/madlad400-3b-mt` | `text` | `text.encoder_decoder` | `t5` | `[x]` |
| 268 | `P0` | `LiheYoung/depth-anything-large-hf` | `vision` | `vision.depth_estimation_and_dpt` | `depth_anything` | `[x]` |
| 269 | `P0` | `FunAudioLLM/Fun-CosyVoice3-0.5B` | `audio` | `audio.ar_codec_tts_music` | `audio.flow_diffusion_tts` | `[x]` |
| 270 | `P0` | `deepseek-ai/DeepSeek-R1-0528` | `text` | `text.causal_mla` | `deepseek_v3` | `[x]` |
| 271 | `P0` | `myshell-ai/MeloTTS-English` | `audio` | `audio.ar_codec_tts_music` | `audio.ar_codec_tts_music` | `[x]` |
| 272 | `P0` | `distilbert/distilbert-base-cased-distilled-squad` | `text` | `text.encoder_only_postln` | `distilbert` | `[x]` |
| 273 | `P0` | `sshleifer/distilbart-cnn-12-6` | `text` | `text.encoder_decoder` | `bart` | `[x]` |
| 274 | `P0` | `seyonec/ChemBERTa-zinc-base-v1` | `text` | `text.encoder_only_postln` | `roberta` | `[x]` |
| 275 | `P0` | `Qwen/Qwen3.5-397B-A17B` | `multimodal` | `multimodal.spatial_merger_vlm` | `qwen3_5_moe` | `[x]` |
| 276 | `P0` | `jonatasgrosman/wav2vec2-large-xlsr-53-english` | `audio` | `audio.waveform_ssl_encoder` | `wav2vec2` | `[x]` |
| 277 | `P0` | `zai-org/GLM-5` | `text` | `text.causal_mla` | `glm_moe_dsa` | `[x]` |
| 278 | `P0` | `deepseek-ai/DeepSeek-V3-0324` | `text` | `text.causal_mla` | `deepseek_v3` | `[x]` |
| 279 | `P0` | `unitary/toxic-bert` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 280 | `P0` | `meta-llama/Meta-Llama-3-8B` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 281 | `P0` | `facebook/musicgen-small` | `audio` | `audio.diffusion_latent_and_dit` | `musicgen` | `[x]` |
| 282 | `P0` | `depth-anything/Depth-Anything-V2-Large-hf` | `vision` | `vision.depth_estimation_and_dpt` | `depth_anything` | `[x]` |
| 283 | `P0` | `meta-llama/Llama-Prompt-Guard-2-86M` | `text` | `text.encoder_only_postln` | `deberta-v2` | `[x]` |
| 284 | `P0` | `Rostlab/prot_t5_xl_uniref50` | `text` | `text.encoder_decoder` | `t5` | `[x]` |
| 285 | `P0` | `papluca/xlm-roberta-base-language-detection` | `text` | `text.encoder_only_postln` | `xlm-roberta` | `[x]` |
| 286 | `P0` | `facebook/wav2vec2-large-xlsr-53` | `audio` | `audio.waveform_ssl_encoder` | `wav2vec2` | `[x]` |
| 287 | `P0` | `openai/whisper-large-v2` | `audio` | `audio.asr_seq2seq` | `whisper` | `[x]` |
| 288 | `P0` | `hkunlp/instructor-large` | `text` | `text.encoder_decoder` | `t5` | `[x]` |
| 289 | `P0` | `meta-llama/Llama-Guard-3-8B` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 290 | `P0` | `depth-anything/Depth-Anything-V2-Base-hf` | `vision` | `vision.depth_estimation_and_dpt` | `depth_anything` | `[x]` |
| 291 | `P0` | `meta-llama/Llama-2-7b-chat-hf` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 292 | `P0` | `mistralai/Mistral-Small-24B-Instruct-2501` | `text` | `text.causal_dense_llm` | `mistral` | `[x]` |
| 293 | `P0` | `Lykon/dreamshaper-8` | `vision` | `vision.diffusion_latent_unet` | `StableDiffusionPipeline` | `[x]` |
| 294 | `P0` | `tencent/Hunyuan3D-2mini` | `spatial_3d` | `spatial_3d.3d_shape_generation` | `spatial_3d.3d_shape_generation` | `[x]` |
| 295 | `P0` | `deepseek-ai/DeepSeek-V3.2-Exp` | `text` | `text.sparse_indexer_llm` | `deepseek_v32` | `[x]` |
| 296 | `P0` | `Salesforce/codet5-base` | `text` | `text.encoder_decoder` | `t5` | `[x]` |
| 297 | `P0` | `TheBloke/Mistral-7B-Instruct-v0.2-GGUF` | `text` | `text.causal_dense_llm` | `mistral` | `[x]` |
| 298 | `P0` | `google/byt5-small` | `text` | `text.encoder_decoder` | `t5` | `[x]` |
| 299 | `P0` | `zai-org/GLM-5.1` | `text` | `text.causal_mla` | `glm_moe_dsa` | `[x]` |
| 300 | `P0` | `unsloth/Llama-3.2-3B-Instruct-GGUF` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 301 | `P0` | `microsoft/rad-dino` | `vision` | `vision.isotropic_vit` | `dinov2` | `[x]` |
| 302 | `P0` | `facebook/wav2vec2-large-960h` | `audio` | `audio.waveform_ssl_encoder` | `wav2vec2` | `[x]` |
| 303 | `P0` | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 304 | `P0` | `mistralai/Mistral-Nemo-Instruct-2407` | `text` | `text.causal_dense_llm` | `mistral` | `[x]` |
| 305 | `P0` | `Qwen/Qwen3-Reranker-8B` | `text` | `text.causal_dense_llm` | `qwen3` | `[x]` |
| 306 | `P0` | `openai-community/gpt2-xl` | `text` | `text.causal_dense_llm` | `gpt2` | `[x]` |
| 307 | `P0` | `google/gemma-3-270m` | `text` | `text.causal_dense_llm` | `gemma3_text` | `[x]` |
| 308 | `P0` | `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B` | `text` | `text.causal_dense_llm` | `qwen2` | `[x]` |
| 309 | `P0` | `lmsys/vicuna-7b-v1.5` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 310 | `P0` | `Qwen/Qwen3-Coder-480B-A35B-Instruct` | `text` | `text.causal_moe` | `qwen3_moe` | `[x]` |
| 311 | `P0` | `HuggingFaceH4/zephyr-7b-beta` | `text` | `text.causal_dense_llm` | `mistral` | `[x]` |
| 312 | `P0` | `google/medgemma-27b-text-it` | `text` | `text.causal_dense_llm` | `gemma3_text` | `[x]` |
| 313 | `P0` | `Lightricks/LTX-2.5-Diffusers` | `video` | `video.diffusion_dit_flow_generation` | `video.diffusion_dit_flow_generation` | `[x]` |
| 314 | `P0` | `deepseek-ai/deepseek-coder-6.7b-instruct` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 315 | `P0` | `Zyphra/Zonos-v0.1-transformer` | `audio` | `audio.ar_codec_tts_music` | `audio.ar_codec_tts_music` | `[x]` |
| 316 | `P0` | `facebook/bart-large` | `text` | `text.encoder_decoder` | `bart` | `[x]` |
| 317 | `P0` | `HiDream-ai/HiDream-O1-Image` | `multimodal` | `multimodal.spatial_merger_vlm` | `qwen3_vl` | `[x]` |
| 318 | `P0` | `facebook/opt-1.3b` | `text` | `text.causal_dense_llm` | `opt` | `[x]` |
| 319 | `P0` | `TheBloke/Llama-2-7B-Chat-GGUF` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 320 | `P0` | `Qwen/Qwen2.5-VL-32B-Instruct` | `multimodal` | `multimodal.spatial_merger_vlm` | `qwen2_5_vl` | `[x]` |
| 321 | `P0` | `HuggingFaceTB/SmolVLM2-256M-Video-Instruct` | `multimodal` | `multimodal.token_fusion_mlp` | `smolvlm` | `[x]` |
| 322 | `P0` | `google/flan-t5-xl` | `text` | `text.encoder_decoder` | `t5` | `[x]` |
| 323 | `P0` | `HuggingFaceTB/SmolLM-135M-Instruct` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 324 | `P0` | `meta-llama/Meta-Llama-3-70B-Instruct` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 325 | `P0` | `facebook/dino-vits16` | `vision` | `vision.isotropic_vit` | `vit` | `[x]` |
| 326 | `P0` | `DeepChem/ChemBERTa-77M-MLM` | `text` | `text.encoder_only_postln` | `roberta` | `[x]` |
| 327 | `P0` | `Qwen/Qwen2.5-Math-7B-Instruct` | `text` | `text.causal_dense_llm` | `qwen2` | `[x]` |
| 328 | `P0` | `amazon/chronos-t5-large` | `time_series` | `time_series.encoder_forecaster` | `t5` | `[x]` |
| 329 | `P0` | `mlx-community/Qwen3-8B-4bit` | `text` | `text.causal_dense_llm` | `qwen3` | `[x]` |
| 330 | `P0` | `upstage/SOLAR-10.7B-Instruct-v1.0` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 331 | `P0` | `nvidia/bigvgan_v2_24khz_100band_256x` | `audio` | `audio.neural_vocoder` | `audio.neural_vocoder` | `[x]` |
| 332 | `P0` | `Qwen/QwQ-32B` | `text` | `text.causal_dense_llm` | `qwen2` | `[x]` |
| 333 | `P0` | `01-ai/Yi-34B-Chat` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 334 | `P0` | `deepseek-ai/deepseek-llm-7b-base` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 335 | `P0` | `facebook/audiogen-medium` | `audio` | `audio.ar_codec_tts_music` | `audio.ar_codec_tts_music` | `[x]` |
| 336 | `P0` | `tencent/Hy4-flash` | `multimodal` | `multimodal.spatial_merger_vlm` | `hy_v4_flash` | `[x]` |
| 337 | `P0` | `distil-whisper/distil-medium.en` | `audio` | `audio.asr_seq2seq` | `whisper` | `[x]` |
| 338 | `P0` | `FunAudioLLM/SenseVoiceSmall` | `audio` | `audio.asr_seq2seq` | `audio.asr_seq2seq` | `[x]` |
| 339 | `P0` | `apple/Sharp` | `spatial_3d` | `spatial_3d.3d_shape_generation` | `spatial_3d.3d_shape_generation` | `[x]` |
| 340 | `P0` | `mlx-community/Llama-3.2-3B-Instruct-4bit` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 341 | `P0` | `IndexTeam/IndexTTS-2` | `audio` | `audio.ar_codec_tts_music` | `audio.flow_diffusion_tts` | `[x]` |
| 342 | `P0` | `Qwen/Qwen3Guard-Gen-8B` | `text` | `text.causal_dense_llm` | `qwen3` | `[x]` |
| 343 | `P0` | `playgroundai/playground-v2.5-1024px-aesthetic` | `vision` | `vision.diffusion_latent_unet` | `StableDiffusionXLPipeline` | `[x]` |
| 344 | `P0` | `NousResearch/Arete-27B` | `multimodal` | `multimodal.spatial_merger_vlm` | `qwen3_5` | `[x]` |
| 345 | `P0` | `google/timesfm-2.0-500m-pytorch` | `time_series` | `time_series.seq2seq_forecaster` | `timesfm` | `[x]` |
| 346 | `P0` | `Stable-X/trellis-normal-v0-1` | `spatial_3d` | `spatial_3d.3d_shape_generation` | `spatial_3d.3d_shape_generation` | `[x]` |
| 347 | `P0` | `codellama/CodeLlama-34b-Instruct-hf` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 348 | `P0` | `tencent/HunyuanVideo` | `video` | `video.diffusion_dit_flow_generation` | `video.diffusion_dit_flow_generation` | `[x]` |
| 349 | `P0` | `01-ai/Yi-6B` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 350 | `P0` | `mixedbread-ai/mxbai-rerank-large-v1` | `text` | `text.encoder_only_postln` | `deberta-v2` | `[x]` |
| 351 | `P0` | `Qwen/Qwen2.5-VL-72B-Instruct` | `multimodal` | `multimodal.spatial_merger_vlm` | `qwen2_5_vl` | `[x]` |
| 352 | `P0` | `01-ai/Yi-1.5-34B-Chat` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 353 | `P0` | `01-ai/Yi-1.5-9B-Chat` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 354 | `P0` | `tiiuae/Falcon3-7B-Instruct` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 355 | `P0` | `01-ai/Yi-34B` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 356 | `P0` | `meta-llama/Llama-3.1-405B-Instruct` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 357 | `P0` | `deepseek-ai/DeepSeek-R1-Distill-Llama-70B` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 358 | `P0` | `Qwen/Qwen2.5-Coder-3B` | `text` | `text.causal_dense_llm` | `qwen2` | `[x]` |
| 359 | `P0` | `meta-llama/Llama-2-70b-hf` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 360 | `P0` | `nvidia/Cosmos-Reason1-7B` | `multimodal` | `multimodal.spatial_merger_vlm` | `qwen2_5_vl` | `[x]` |
| 361 | `P0` | `ByteDance-Seed/UI-TARS-1.5-7B` | `multimodal` | `multimodal.spatial_merger_vlm` | `qwen2_5_vl` | `[x]` |
| 362 | `P0` | `FunAudioLLM/CosyVoice2-0.5B` | `audio` | `audio.ar_codec_tts_music` | `audio.flow_diffusion_tts` | `[x]` |
| 363 | `P0` | `LiheYoung/depth-anything-small-hf` | `vision` | `vision.depth_estimation_and_dpt` | `depth_anything` | `[x]` |
| 364 | `P0` | `Nanbeige/Nanbeige4.3-33B` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 365 | `P0` | `Salesforce/codet5p-220m` | `text` | `text.encoder_decoder` | `t5` | `[x]` |
| 366 | `P0` | `dmis-lab/biobert-v1.1` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 367 | `P0` | `nvidia/Llama-3.1-Nemotron-70B-Instruct-HF` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 368 | `P0` | `ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition` | `audio` | `audio.waveform_ssl_encoder` | `wav2vec2` | `[x]` |
| 369 | `P0` | `01-ai/Yi-Coder-9B-Chat` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 370 | `P0` | `openchat/openchat-3.5-0106` | `text` | `text.causal_dense_llm` | `mistral` | `[x]` |
| 371 | `P0` | `meta-llama/Llama-2-13b-hf` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 372 | `P0` | `Qwen/Qwen1.5-7B-Chat` | `text` | `text.causal_dense_llm` | `qwen2` | `[x]` |
| 373 | `P0` | `facebook/mms-300m` | `audio` | `audio.waveform_ssl_encoder` | `wav2vec2` | `[x]` |
| 374 | `P0` | `Wan-AI/Wan2.2-I2V-A14B` | `video` | `video.diffusion_dit_flow_generation` | `video.diffusion_dit_flow_generation` | `[x]` |
| 375 | `P0` | `nferruz/ProtGPT2` | `text` | `text.causal_dense_llm` | `gpt2` | `[x]` |
| 376 | `P0` | `google-t5/t5-11b` | `text` | `text.encoder_decoder` | `t5` | `[x]` |
| 377 | `P0` | `dunzhang/stella_en_1.5B_v5` | `text` | `text.causal_dense_llm` | `qwen2` | `[x]` |
| 378 | `P0` | `tiiuae/Falcon3-10B-Instruct` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 379 | `P0` | `openeurollm/prelude-base` | `text` | `text.causal_dense_llm` | `qwen3` | `[x]` |
| 380 | `P0` | `Wan-AI/Wan2.2-T2V-A14B` | `video` | `video.diffusion_dit_flow_generation` | `video.diffusion_dit_flow_generation` | `[x]` |
| 381 | `P0` | `deepseek-ai/DeepSeek-R1-Zero` | `text` | `text.causal_mla` | `deepseek_v3` | `[x]` |
| 382 | `P0` | `google/flan-t5-xxl` | `text` | `text.encoder_decoder` | `t5` | `[x]` |
| 383 | `P0` | `hpcai-tech/Open-Sora-v2` | `video` | `video.diffusion_dit_flow_generation` | `video.diffusion_dit_flow_generation` | `[x]` |
| 384 | `P0` | `prompthero/openjourney` | `vision` | `vision.diffusion_latent_unet` | `StableDiffusionPipeline` | `[x]` |
| 385 | `P0` | `bigcode/santacoder` | `text` | `text.causal_dense_llm` | `gpt2` | `[x]` |
| 386 | `P0` | `2Noise/ChatTTS` | `audio` | `audio.diffusion_latent_and_dit` | `audio.flow_diffusion_tts` | `[x]` |
| 387 | `P0` | `ideogram-ai/Ideogram-4.6-dev` | `vision` | `vision.diffusion_mmdit_flow_matching` | `vision.diffusion_mmdit_flow_matching` | `[x]` |
| 388 | `P0` | `lmsys/vicuna-13b-v1.5` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 389 | `P0` | `ByteDance-Seed/Seed-Coder-8B-Instruct` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 390 | `P0` | `SpanBERT/spanbert-base-cased` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 391 | `P0` | `sarvamai/sarvam-1` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 392 | `P0` | `unsloth/Meta-Llama-3.1-8B-bnb-4bit` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 393 | `P0` | `Alibaba-NLP/gte-Qwen2-7B-instruct` | `text` | `text.causal_dense_llm` | `qwen2` | `[x]` |
| 394 | `P0` | `mistralai/Devstral-Small-2507` | `text` | `text.causal_dense_llm` | `mistral` | `[x]` |
| 395 | `P0` | `zeroentropy/zerank-2` | `text` | `text.causal_dense_llm` | `qwen3` | `[x]` |
| 396 | `P0` | `meituan-longcat/LongCat-2.5` | `multimodal` | `multimodal.spatial_merger_vlm` | `pro_v` | `[x]` |
| 397 | `P0` | `facebook/opt-66b` | `text` | `text.causal_dense_llm` | `opt` | `[x]` |
| 398 | `P0` | `funasr/paraformer-zh` | `audio` | `audio.asr_seq2seq` | `audio.asr_seq2seq` | `[x]` |
| 399 | `P0` | `TheBloke/Llama-2-7B-Chat-GPTQ` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 400 | `P0` | `sarvamai/sarvam-m` | `text` | `text.causal_dense_llm` | `mistral` | `[x]` |
| 401 | `P0` | `stabilityai/stable-point-aware-3d` | `spatial_3d` | `spatial_3d.3d_shape_generation` | `spatial_3d.3d_shape_generation` | `[x]` |
| 402 | `P0` | `nari-labs/Dia-1.6B` | `audio` | `audio.ar_codec_tts_music` | `audio.flow_diffusion_tts` | `[x]` |
| 403 | `P0` | `mistralai/Magistral-Small-2506` | `text` | `text.causal_dense_llm` | `mistral` | `[x]` |
| 404 | `P0` | `mistralai/Codestral-22B-v0.1` | `text` | `text.causal_dense_llm` | `mistral` | `[x]` |
| 405 | `P0` | `tencent/HY-World-2.0` | `spatial_3d` | `spatial_3d.3d_shape_generation` | `spatial_3d.3d_shape_generation` | `[x]` |
| 406 | `P0` | `mistralai/Mistral-Large-Instruct-2407` | `text` | `text.causal_dense_llm` | `mistral` | `[x]` |
| 407 | `P0` | `NousResearch/Hermes-2-Pro-Llama-3-8B` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 408 | `P0` | `teknium/OpenHermes-2.5-Mistral-7B` | `text` | `text.causal_dense_llm` | `mistral` | `[x]` |
| 409 | `P0` | `facebook/musicgen-large` | `audio` | `audio.diffusion_latent_and_dit` | `musicgen` | `[x]` |
| 410 | `P0` | `SparkAudio/Spark-TTS-0.5B` | `audio` | `audio.ar_codec_tts_music` | `audio.flow_diffusion_tts` | `[x]` |
| 411 | `P0` | `cognitivecomputations/dolphin-2.9-llama3-8b` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 412 | `P0` | `mistralai/Devstral-Small-2505` | `text` | `text.causal_dense_llm` | `mistral` | `[x]` |
| 413 | `P0` | `NousResearch/Hermes-3-Llama-3.1-70B` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 414 | `P0` | `deepseek-ai/deepseek-coder-33b-instruct` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 415 | `P0` | `m-a-p/YuE-s1-7B-anneal-en-cot` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 416 | `P0` | `deepseek-ai/DeepSeek-Prover-V1.5-RL` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 417 | `P0` | `meta-llama/Llama-2-70b-chat-hf` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 418 | `P0` | `m42-health/Llama3-Med42-8B` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 419 | `P0` | `facebook/metaclip-h14-fullcc2.5b` | `multimodal` | `multimodal.dual_contrastive` | `clip` | `[x]` |
| 420 | `P0` | `deepseek-ai/DeepSeek-Prover-V2-671B` | `text` | `text.causal_mla` | `deepseek_v3` | `[x]` |
| 421 | `P0` | `deepseek-ai/deepseek-math-7b-instruct` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 422 | `P0` | `stanford-crfm/BioMedLM` | `text` | `text.causal_dense_llm` | `gpt2` | `[x]` |
| 423 | `P0` | `deepseek-ai/deepseek-math-7b-rl` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 424 | `P0` | `berkeley-nest/Starling-LM-7B-alpha` | `text` | `text.causal_dense_llm` | `mistral` | `[x]` |
| 425 | `P0` | `deepseek-ai/deepseek-llm-67b-chat` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 426 | `P0` | `AI-MO/Kimina-Prover-Distill-8B` | `text` | `text.causal_dense_llm` | `qwen3` | `[x]` |
| 427 | `P0` | `deepseek-ai/deepseek-vl2` | `multimodal` | `multimodal.multi_vision_backbone` | `deepseek_vl_v2` | `[x]` |
| 428 | `P0` | `ctheodoris/Geneformer` | `text` | `text.encoder_only_postln` | `bert` | `[x]` |
| 429 | `P0` | `RekaAI/reka-flash-3` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 430 | `P0` | `allenai/Llama-3.1-Tulu-3-70B` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 431 | `P0` | `Goedel-LM/Goedel-Prover-V2-32B` | `text` | `text.causal_dense_llm` | `qwen3` | `[x]` |
| 432 | `P0` | `codellama/CodeLlama-70b-Instruct-hf` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 433 | `P0` | `meta-llama/CodeLlama-7b-Instruct-hf` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 434 | `P0` | `tencent/Hunyuan3D-1` | `spatial_3d` | `spatial_3d.3d_shape_generation` | `spatial_3d.3d_shape_generation` | `[x]` |
| 435 | `P0` | `Qwen/Qwen2.5-Math-72B-Instruct` | `text` | `text.causal_dense_llm` | `qwen2` | `[x]` |
| 436 | `P0` | `google/ul2` | `text` | `text.encoder_decoder` | `t5` | `[x]` |
| 437 | `P0` | `Unbabel/TowerInstruct-7B-v0.2` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 438 | `P0` | `ibm-granite/granite-8b-code-instruct` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 439 | `P0` | `scb10x/llama3.1-typhoon2-8b-instruct` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 440 | `P0` | `tencent/HunyuanVideo-I2V` | `video` | `video.diffusion_dit_flow_generation` | `video.diffusion_dit_flow_generation` | `[x]` |
| 441 | `P0` | `aisingapore/Llama-SEA-LION-v3-8B-IT` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 442 | `P0` | `microsoft/Orca-2-13b` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 443 | `P0` | `agentica-org/DeepCoder-14B-Preview` | `text` | `text.causal_dense_llm` | `qwen2` | `[x]` |
| 444 | `P0` | `ise-uiuc/Magicoder-S-DS-6.7B` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 445 | `P0` | `Nanbeige/Nanbeige4-3B-Base` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 446 | `P0` | `nvidia/OpenReasoning-Nemotron-32B` | `text` | `text.causal_dense_llm` | `qwen2` | `[x]` |
| 447 | `P0` | `open-thoughts/OpenThinker-7B` | `text` | `text.causal_dense_llm` | `qwen2` | `[x]` |
| 448 | `P0` | `nvidia/AceReason-Nemotron-14B` | `text` | `text.causal_dense_llm` | `qwen2` | `[x]` |
| 449 | `P0` | `infly/OpenCoder-8B-Instruct` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 450 | `P0` | `facebook/fastspeech2-en-ljspeech` | `audio` | `audio.ar_codec_tts_music` | `audio.flow_diffusion_tts` | `[x]` |
| 451 | `P0` | `Salesforce/codegen25-7b-multi` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 452 | `P0` | `aaditya/Llama3-OpenBioLLM-70B` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 453 | `P0` | `Kwai-Kolors/Kolors` | `vision` | `vision.diffusion_latent_unet` | `StableDiffusionXLPipeline` | `[x]` |
| 454 | `P0` | `Phind/Phind-CodeLlama-34B-v2` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 455 | `P0` | `agentica-org/DeepSWE-Preview` | `text` | `text.causal_dense_llm` | `qwen3` | `[x]` |
| 456 | `P0` | `allenai/olmOCR-7B-0725` | `multimodal` | `multimodal.spatial_merger_vlm` | `qwen2_5_vl` | `[x]` |
| 457 | `P0` | `speechbrain/tts-tacotron2-ljspeech` | `audio` | `audio.ar_codec_tts_music` | `audio.speaker_diarization_vad` | `[x]` |
| 458 | `P0` | `speechbrain/asr-crdnn-rnnlm-librispeech` | `audio` | `audio.speaker_diarization_vad` | `audio.speaker_diarization_vad` | `[x]` |
| 459 | `P0` | `epfl-llm/meditron-7b` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 460 | `P0` | `amphion/MaskGCT` | `audio` | `audio.ar_codec_tts_music` | `audio.flow_diffusion_tts` | `[x]` |
| 461 | `P0` | `WizardLMTeam/WizardMath-7B-V1.1` | `text` | `text.causal_dense_llm` | `mistral` | `[x]` |
| 462 | `P0` | `FreedomIntelligence/HuatuoGPT-o1-7B` | `text` | `text.causal_dense_llm` | `qwen2` | `[x]` |
| 463 | `P0` | `kaiyuy/leandojo-lean4-tacgen-byt5-small` | `text` | `text.encoder_decoder` | `t5` | `[x]` |
| 464 | `P0` | `Team-ACE/ToolACE-2-8B` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 465 | `P0` | `amd/Instella-MoE-16B-A3B-Base` | `text` | `text.causal_mla` | `deepseek_v3` | `[x]` |
| 466 | `P0` | `tencent/HunyuanImage-2.1` | `vision` | `vision.diffusion_mmdit_flow_matching` | `vision.diffusion_mmdit_flow_matching` | `[x]` |
| 467 | `P0` | `krutrim-ai-labs/Krutrim-2-instruct` | `text` | `text.causal_dense_llm` | `mistral` | `[x]` |
| 468 | `P0` | `meta-llama/CodeLlama-7b-hf` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 469 | `P0` | `Salesforce/xLAM-7b-r` | `text` | `text.causal_dense_llm` | `mistral` | `[x]` |
| 470 | `P0` | `nvidia/DreamDojo` | `video` | `video.diffusion_dit_flow_generation` | `video.diffusion_dit_flow_generation` | `[x]` |
| 471 | `P0` | `meta-llama/CodeLlama-34b-Instruct-hf` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 472 | `P0` | `open-r1/OpenR1-Distill-7B` | `text` | `text.causal_dense_llm` | `qwen2` | `[x]` |
| 473 | `P0` | `gorilla-llm/gorilla-openfunctions-v2` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 474 | `P0` | `Skywork/Skywork-OR1-32B` | `text` | `text.causal_dense_llm` | `qwen2` | `[x]` |
| 475 | `P0` | `meta-llama/CodeLlama-70b-Instruct-hf` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 476 | `P0` | `ai4bharat/Airavata` | `text` | `text.causal_dense_llm` | `llama` | `[x]` |
| 477 | `P0` | `facebook/magnet-medium-10secs` | `audio` | `audio.diffusion_latent_and_dit` | `audio.ar_codec_tts_music` | `[x]` |
| 478 | `P0` | `nvidia/Cosmos-1.0-Diffusion-7B-Text2World` | `video` | `video.diffusion_dit_flow_generation` | `video.diffusion_dit_flow_generation` | `[x]` |
| 479 | `P0` | `LanguageBind/Open-Sora-Plan-v1.3.0` | `video` | `video.diffusion_dit_flow_generation` | `video.diffusion_dit_flow_generation` | `[x]` |
| 480 | `P0` | `Efficient-Large-Model/Sana-Video_2.5` | `video` | `video.diffusion_dit_flow_generation` | `video.diffusion_dit_flow_generation` | `[x]` |
| 481 | `P0` | `inclusionAI/AI-Transparency` | `vision` | `vision.diffusion_mmdit_flow_matching` | `vision.diffusion_mmdit_flow_matching` | `[x]` |
| 482 | `P0` | `jbetker/tortoise-tts-v2` | `audio` | `audio.ar_codec_tts_music` | `audio.ar_codec_tts_music` | `[x]` |
| 483 | `P0` | `myshell-ai/OpenVoiceV2` | `audio` | `audio.ar_codec_tts_music` | `audio.flow_diffusion_tts` | `[x]` |
| 484 | `P0` | `rain1011/pyramid-flow-sd3` | `video` | `video.diffusion_dit_flow_generation` | `video.diffusion_dit_flow_generation` | `[x]` |
| 485 | `P0` | `rhasspy/piper-voices` | `audio` | `audio.ar_codec_tts_music` | `audio.ar_codec_tts_music` | `[x]` |
| 486 | `P0` | `sand-ai/MAGI-1` | `video` | `video.diffusion_dit_flow_generation` | `video.diffusion_dit_flow_generation` | `[x]` |
| 487 | `P0` | `stabilityai/stable-zero123` | `spatial_3d` | `spatial_3d.3d_shape_generation` | `spatial_3d.3d_shape_generation` | `[x]` |
| 488 | `P0` | `stabilityai/sv3d` | `video` | `video.diffusion_dit_flow_generation` | `video.diffusion_dit_flow_generation` | `[x]` |
| 489 | `P0` | `stepfun-ai/Step1X-3D` | `spatial_3d` | `spatial_3d.3d_shape_generation` | `spatial_3d.3d_shape_generation` | `[x]` |
| 490 | `P0` | `tencent/MimicMotion` | `video` | `video.diffusion_dit_flow_generation` | `video.diffusion_dit_flow_generation` | `[x]` |
| 491 | `P0` | `wyysf/CraftsMan` | `spatial_3d` | `spatial_3d.3d_shape_generation` | `spatial_3d.3d_shape_generation` | `[x]` |
| 492 | `P0` | `yl4579/StyleTTS2-LibriTTS` | `audio` | `audio.flow_diffusion_tts` | `audio.flow_diffusion_tts` | `[x]` |
| 493 | `P0` | `Zhengyi/CRM` | `spatial_3d` | `spatial_3d.3d_shape_generation` | `spatial_3d.3d_shape_generation` | `[x]` |
| 494 | `P1` | `PekingU/rtdetr_r101vd_coco_o365` | `vision` | `vision.object_detection_set` | `rt_detr` | `[x]` |
| 495 | `P1` | `jinaai/jina-embeddings-v3` | `text` | `text.encoder_only_rope` | `XLMRobertaModel` | `[x]` |
| 496 | `P1` | `almanach/camembert-base` | `text` | `text.encoder_only_postln` | `camembert` | `[x]` |
| 497 | `P1` | `Qwen/Qwen2-VL-2B-Instruct` | `multimodal` | `multimodal.spatial_merger_vlm` | `qwen2_vl` | `[x]` |
| 498 | `P1` | `google/gemma-3-4b-it` | `multimodal` | `multimodal.token_fusion_mlp` | `gemma3` | `[x]` |
| 499 | `P1` | `facebook/VGGT-1B` | `spatial_3d` | `spatial_3d.multiview_reconstruction` | `spatial_3d.multiview_reconstruction` | `[x]` |
| 500 | `P1` | `Salesforce/blip-image-captioning-base` | `multimodal` | `multimodal.qformer_bridge` | `blip` | `[x]` |
| 501 | `P1` | `Tongyi-MAI/Z-Image-Turbo` | `vision` | `vision.diffusion_mmdit_flow_matching` | `ZImagePipeline` | `[x]` |
| 502 | `P1` | `llava-hf/llava-1.5-7b-hf` | `multimodal` | `multimodal.token_fusion_mlp` | `llava` | `[x]` |
| 503 | `P1` | `hustvl/yolos-small` | `vision` | `vision.object_detection_set` | `yolos` | `[x]` |
| 504 | `P1` | `ZhengPeng7/BiRefNet` | `vision` | `vision.dense_segmentation` | `BiRefNet` | `[x]` |
| 505 | `P1` | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16` | `text` | `text.hybrid_ssm_transformer` | `nemotron_h` | `[x]` |
| 506 | `P1` | `jinaai/jina-reranker-v2-base-multilingual` | `text` | `text.encoder_only_rope` | `XLMRobertaForSequenceClassification` | `[x]` |
| 507 | `P1` | `allenai/longformer-base-4096` | `text` | `text.efficient_attention_encoder` | `longformer` | `[x]` |
| 508 | `P1` | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` | `text` | `text.hybrid_ssm_transformer` | `nemotron_h` | `[x]` |
| 509 | `P1` | `microsoft/layoutlmv3-base` | `multimodal` | `multimodal.layout_aware_document` | `layoutlmv3` | `[x]` |
| 510 | `P1` | `mistralai/Voxtral-Mini-3B-2507` | `multimodal` | `multimodal.audio_language_model` | `voxtral` | `[x]` |
| 511 | `P1` | `facebook/esm2_t33_650M_UR50D` | `bio_omics` | `bio_omics.protein_language_model` | `esm` | `[x]` |
| 512 | `P1` | `facebook/dinov3-vitl16-pretrain-lvd1689m` | `vision` | `vision.masked_image_reconstruction` | `dinov3_vit` | `[x]` |
| 513 | `P1` | `Lightricks/LTX-2` | `video` | `video.diffusion_dit_flow_generation` | `LTX2Pipeline` | `[x]` |
| 514 | `P1` | `deepseek-ai/DeepSeek-V4-Flash` | `text` | `text.sparse_indexer_llm` | `deepseek_v4` | `[x]` |
| 515 | `P1` | `facebook/sam-vit-base` | `vision` | `vision.promptable_segmentation` | `sam` | `[x]` |
| 516 | `P1` | `nvidia/parakeet-tdt-0.6b-v3` | `audio` | `audio.conformer_transducer` | `parakeet_tdt` | `[x]` |
| 517 | `P1` | `facebook/nllb-200-distilled-600M` | `text` | `text.encoder_decoder` | `m2m_100` | `[x]` |
| 518 | `P1` | `albert/albert-base-v2` | `text` | `text.encoder_only_postln` | `albert` | `[x]` |
| 519 | `P1` | `black-forest-labs/FLUX.2-klein-4B` | `vision` | `vision.diffusion_mmdit_flow_matching` | `Flux2KleinPipeline` | `[x]` |
| 520 | `P1` | `ibm-granite/granite-docling-258M` | `multimodal` | `multimodal.spatial_merger_vlm` | `idefics3` | `[x]` |
| 521 | `P1` | `google/gemma-2-9b-it` | `text` | `text.causal_dense_llm` | `gemma2` | `[x]` |
| 522 | `P1` | `microsoft/speecht5_tts` | `audio` | `audio.ar_codec_tts_music` | `speecht5` | `[x]` |
| 523 | `P1` | `bigscience/bloom-560m` | `text` | `text.causal_dense_llm` | `bloom` | `[x]` |
| 524 | `P1` | `facebook/seamless-m4t-v2-large` | `audio` | `audio.speech_to_speech` | `seamless_m4t_v2` | `[x]` |
| 525 | `P1` | `madebyollin/sdxl-vae-fp16-fix` | `vision` | `vision.diffusion_vae_tokenizer` | `AutoencoderKL` | `[x]` |
| 526 | `P1` | `lpiccinelli/unidepth-v2-vitl14` | `vision` | `vision.depth_estimation_and_dpt` | `vision.depth_estimation_and_dpt` | `[x]` |
| 527 | `P1` | `facebook/sam2.1-hiera-large` | `video` | `video.streaming_memory` | `sam2_video` | `[x]` |
| 528 | `P1` | `Salesforce/blip-vqa-base` | `multimodal` | `multimodal.qformer_bridge` | `blip` | `[x]` |
| 529 | `P1` | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` | `text` | `text.hybrid_ssm_transformer` | `nemotron_h` | `[x]` |
| 530 | `P1` | `MiniMaxAI/MiniMax-M3` | `multimodal` | `multimodal.spatial_merger_vlm` | `minimax_m3_vl` | `[x]` |
| 531 | `P1` | `Qwen/Qwen-Image` | `vision` | `vision.diffusion_mmdit_flow_matching` | `QwenImagePipeline` | `[x]` |
| 532 | `P1` | `stabilityai/sd-vae-ft-mse` | `vision` | `vision.diffusion_vae_tokenizer` | `AutoencoderKL` | `[x]` |
| 533 | `P1` | `nvidia/segformer-b2-finetuned-ade-512-512` | `vision` | `vision.dense_segmentation` | `segformer` | `[x]` |
| 534 | `P1` | `LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct` | `text` | `text.causal_dense_llm` | `exaone` | `[x]` |
| 535 | `P1` | `Salesforce/blip-image-captioning-large` | `multimodal` | `multimodal.qformer_bridge` | `blip` | `[x]` |
| 536 | `P1` | `facebook/mask2former-swin-large-ade-semantic` | `vision` | `vision.dense_segmentation` | `mask2former` | `[x]` |
| 537 | `P1` | `facebook/esm2_t6_8M_UR50D` | `bio_omics` | `bio_omics.protein_language_model` | `esm` | `[x]` |
| 538 | `P1` | `facebook/fasttext-language-identification` | `text` | `text.vanilla_recurrent` | `text.vanilla_recurrent` | `[x]` |
| 539 | `P1` | `google/medgemma-4b-it` | `multimodal` | `multimodal.token_fusion_mlp` | `gemma3` | `[x]` |
| 540 | `P1` | `ai4bharat/indictrans2-en-indic-dist-200M` | `text` | `text.encoder_decoder` | `indictrans` | `[x]` |
| 541 | `P1` | `lllyasviel/FramePackI2V_HY` | `video` | `video.diffusion_dit_flow_generation` | `HunyuanVideoTransformer3DModelPacked` | `[x]` |
| 542 | `P1` | `Qwen/Qwen-Image-Edit-2509` | `vision` | `vision.diffusion_mmdit_flow_matching` | `QwenImageEditPlusPipeline` | `[x]` |
| 543 | `P1` | `facebook/dinov3-vitb16-pretrain-lvd1689m` | `vision` | `vision.masked_image_reconstruction` | `dinov3_vit` | `[x]` |
| 544 | `P1` | `briaai/RMBG-2.0` | `vision` | `vision.dense_segmentation` | `BiRefNet` | `[x]` |
| 545 | `P1` | `nvidia/personaplex-7b-v1` | `multimodal` | `multimodal.thinker_talker_omni` | `personaplex` | `[x]` |
| 546 | `P1` | `Qwen/Qwen-Image-2.1` | `vision` | `vision.diffusion_mmdit_flow_matching` | `QwenImage21Pipeline` | `[x]` |
| 547 | `P1` | `Helsinki-NLP/opus-mt-fr-en` | `text` | `text.encoder_decoder` | `marian` | `[x]` |
| 548 | `P1` | `google/gemma-3-12b-it` | `multimodal` | `multimodal.token_fusion_mlp` | `gemma3` | `[x]` |
| 549 | `P1` | `PaddlePaddle/PP-DocLayoutV3_safetensors` | `vision` | `vision.ocr_pipeline_models` | `pp_doclayout_v3` | `[x]` |
| 550 | `P1` | `black-forest-labs/FLUX.2-dev` | `vision` | `vision.diffusion_mmdit_flow_matching` | `Flux2Pipeline` | `[x]` |
| 551 | `P1` | `ByteDance/SDXL-Lightning` | `vision` | `vision.diffusion_consistency_distilled` | `vision.diffusion_consistency_distilled` | `[x]` |
| 552 | `P1` | `EleutherAI/pythia-70m` | `text` | `text.causal_parallel_block` | `gpt_neox` | `[x]` |
| 553 | `P1` | `facebook/mbart-large-50-many-to-many-mmt` | `text` | `text.encoder_decoder` | `mbart` | `[x]` |
| 554 | `P1` | `Qwen/Qwen4-35B-A3B` | `multimodal` | `multimodal.spatial_merger_vlm` | `qwen4_moe` | `[x]` |
| 555 | `P1` | `kyutai/moshiko-pytorch-bf16` | `audio` | `audio.conversational_speech_ar` | `audio.conversational_speech_ar` | `[x]` |
| 556 | `P1` | `mistralai/Mixtral-8x7B-Instruct-v0.1` | `text` | `text.causal_moe` | `mixtral` | `[x]` |
| 557 | `P1` | `Helsinki-NLP/opus-mt-en-de` | `text` | `text.encoder_decoder` | `marian` | `[x]` |
| 558 | `P1` | `microsoft/Phi-4-mini-instruct` | `text` | `text.causal_dense_llm` | `phi3` | `[x]` |
| 559 | `P1` | `black-forest-labs/FLUX.1-schnell` | `vision` | `vision.diffusion_mmdit_flow_matching` | `FluxPipeline` | `[x]` |
| 560 | `P1` | `usyd-community/vitpose-base-simple` | `vision` | `vision.pose_keypoint` | `vitpose` | `[x]` |
| 561 | `P1` | `black-forest-labs/FLUX.1-dev` | `vision` | `vision.diffusion_mmdit_flow_matching` | `FluxPipeline` | `[x]` |
| 562 | `P1` | `Qwen/Qwen3-Omni-30B-A3B-Instruct` | `multimodal` | `multimodal.thinker_talker_omni` | `qwen3_omni_moe` | `[x]` |
| 563 | `P1` | `Qwen/Qwen2-VL-7B-Instruct` | `multimodal` | `multimodal.spatial_merger_vlm` | `qwen2_vl` | `[x]` |
| 564 | `P1` | `facebook/vjepa2-vitl-fpc64-256` | `world_models` | `world_models.joint_embedding_predictive` | `vjepa2` | `[x]` |
| 565 | `P1` | `microsoft/Phi-3-mini-4k-instruct` | `text` | `text.causal_dense_llm` | `phi3` | `[x]` |
| 566 | `P1` | `microsoft/Phi-3.5-vision-instruct` | `multimodal` | `multimodal.spatial_merger_vlm` | `phi3_v` | `[x]` |
| 567 | `P1` | `nvidia/NVIDIA-Nemotron-Nano-9B-v2` | `text` | `text.hybrid_ssm_transformer` | `nemotron_h` | `[x]` |
| 568 | `P1` | `OpenGVLab/InternVL3_5-8B` | `multimodal` | `multimodal.spatial_merger_vlm` | `internvl_chat` | `[x]` |
| 569 | `P1` | `google/gemma-2-2b-it` | `text` | `text.causal_dense_llm` | `gemma2` | `[x]` |
| 570 | `P1` | `moonshotai/Kimi-K2.5` | `multimodal` | `multimodal.spatial_merger_vlm` | `kimi_k25` | `[x]` |
| 571 | `P1` | `nvidia/segformer-b0-finetuned-ade-512-512` | `vision` | `vision.dense_segmentation` | `segformer` | `[x]` |
| 572 | `P1` | `zai-org/GLM-4.5-Air` | `text` | `text.causal_moe` | `glm4_moe` | `[x]` |
| 573 | `P1` | `stabilityai/stable-video-diffusion-img2vid-xt` | `video` | `video.diffusion_dit_flow_generation` | `StableVideoDiffusionPipeline` | `[x]` |
| 574 | `P1` | `microsoft/trocr-base-printed` | `multimodal` | `multimodal.vision_encoder_decoder` | `vision-encoder-decoder` | `[x]` |
| 575 | `P1` | `kyutai/mimi` | `audio` | `audio.neural_codec_rvq_fsq` | `mimi` | `[x]` |
| 576 | `P1` | `nvidia/canary-1b-v2` | `audio` | `audio.fastconformer_aed` | `canary` | `[x]` |
| 577 | `P1` | `facebook/esm2_t12_35M_UR50D` | `bio_omics` | `bio_omics.protein_language_model` | `esm` | `[x]` |
| 578 | `P1` | `microsoft/phi-4` | `text` | `text.causal_dense_llm` | `phi3` | `[x]` |
| 579 | `P1` | `Helsinki-NLP/opus-mt-en-fr` | `text` | `text.encoder_decoder` | `marian` | `[x]` |
| 580 | `P1` | `nvidia/NV-Embed-v2` | `text` | `text.encoder_only_postln` | `nvembed` | `[x]` |
| 581 | `P1` | `EleutherAI/gpt-neox-20b` | `text` | `text.causal_parallel_block` | `gpt_neox` | `[x]` |
| 582 | `P1` | `facebook/m2m100_418M` | `text` | `text.encoder_decoder` | `m2m_100` | `[x]` |
| 583 | `P1` | `Wan-AI/Wan2.2-TI2V-5B-Diffusers` | `video` | `video.diffusion_dit_flow_generation` | `WanPipeline` | `[x]` |
| 584 | `P1` | `facebook/sam-vit-huge` | `vision` | `vision.promptable_segmentation` | `sam` | `[x]` |
| 585 | `P1` | `facebook/nllb-200-distilled-1.3B` | `text` | `text.encoder_decoder` | `m2m_100` | `[x]` |
| 586 | `P1` | `google/gemma-3-27b-it` | `multimodal` | `multimodal.token_fusion_mlp` | `gemma3` | `[x]` |
| 587 | `P1` | `briaai/RMBG-1.4` | `vision` | `vision.dense_segmentation` | `segformerforsemanticsegmentation` | `[x]` |
| 588 | `P1` | `runwayml/stable-diffusion-inpainting` | `vision` | `vision.diffusion_latent_unet` | `StableDiffusionInpaintPipeline` | `[x]` |
| 589 | `P1` | `stable-diffusion-v1-5/stable-diffusion-inpainting` | `vision` | `vision.diffusion_latent_unet` | `StableDiffusionInpaintPipeline` | `[x]` |
| 590 | `P1` | `Wan-AI/Wan2.2-T2V-A14B-Diffusers` | `video` | `video.diffusion_dit_flow_generation` | `WanPipeline` | `[x]` |
| 591 | `P1` | `Wan-AI/Wan2.1-I2V-14B-480P` | `video` | `video.diffusion_dit_flow_generation` | `i2v` | `[x]` |
| 592 | `P1` | `depth-anything/DA3NESTED-GIANT-LARGE-1.1` | `vision` | `vision.depth_estimation_and_dpt` | `vision.depth_estimation_and_dpt` | `[x]` |
| 593 | `P1` | `zai-org/GLM-4.5` | `text` | `text.causal_moe` | `glm4_moe` | `[x]` |
| 594 | `P1` | `facebook/hubert-large-ll60k` | `audio` | `audio.waveform_ssl_encoder` | `hubert` | `[x]` |
| 595 | `P1` | `unsloth/gemma-3-4b-it-GGUF` | `multimodal` | `multimodal.token_fusion_mlp` | `gemma3` | `[x]` |
| 596 | `P1` | `biohub/esmfold_v1` | `bio_omics` | `bio_omics.protein_language_model` | `esm` | `[x]` |
| 597 | `P1` | `facebook/esmfold_v1` | `bio_omics` | `bio_omics.protein_language_model` | `esm` | `[x]` |
| 598 | `P1` | `facebook/nllb-200-3.3B` | `text` | `text.encoder_decoder` | `m2m_100` | `[x]` |
| 599 | `P1` | `bartowski/Llama-3.2-3B-Instruct-GGUF` | `text` | `text.causal_dense_llm` | `text.causal_dense_llm` | `[x]` |
| 600 | `P1` | `Wan-AI/Wan2.1-T2V-14B` | `video` | `video.diffusion_dit_flow_generation` | `t2v` | `[x]` |
| 601 | `P1` | `mistralai/Mistral-Small-3.1-24B-Instruct-2503` | `multimodal` | `multimodal.spatial_merger_vlm` | `mistral3` | `[x]` |
| 602 | `P1` | `Qwen/Qwen3-VL-235B-A22B-Instruct` | `multimodal` | `multimodal.spatial_merger_vlm` | `qwen3_vl_moe` | `[x]` |
| 603 | `P1` | `deepseek-ai/DeepSeek-V4-Pro` | `text` | `text.sparse_indexer_llm` | `deepseek_v4` | `[x]` |
| 604 | `P1` | `stepfun-ai/Step-3.5-Flash` | `text` | `text.causal_moe` | `step3p5` | `[x]` |
| 605 | `P1` | `facebook/detr-resnet-50` | `vision` | `vision.object_detection_set` | `detr` | `[x]` |
| 606 | `P1` | `moonshotai/Kimi-K2-Instruct` | `text` | `text.causal_mla` | `kimi_k2` | `[x]` |
| 607 | `P1` | `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4` | `text` | `text.hybrid_ssm_transformer` | `nemotron_h` | `[x]` |
| 608 | `P1` | `jinaai/jina-embeddings-v4` | `multimodal` | `multimodal.spatial_merger_vlm` | `JinaEmbeddingsV4Model` | `[x]` |
| 609 | `P1` | `microsoft/phi-2` | `text` | `text.causal_parallel_block` | `phi` | `[x]` |
| 610 | `P1` | `unsloth/DeepSeek-R1-Distill-Qwen-7B-GGUF` | `text` | `text.causal_dense_llm` | `text.causal_dense_llm` | `[x]` |
| 611 | `P1` | `HuggingFaceTB/SmolLM3-3B` | `text` | `text.causal_dense_llm` | `smollm3` | `[x]` |
| 612 | `P1` | `MahmoodLab/CONCH` | `medical` | `medical.whole_slide_pathology` | `medical.whole_slide_pathology` | `[x]` |
| 613 | `P1` | `tencent/Hy3-preview` | `text` | `text.causal_moe` | `hy_v3` | `[x]` |
| 614 | `P1` | `LiquidAI/LFM3-1.7B` | `text` | `text.causal_conv_hybrid` | `lfm3` | `[x]` |
| 615 | `P1` | `latent-consistency/lcm-lora-sdv1-5` | `vision` | `vision.diffusion_consistency_distilled` | `vision.diffusion_consistency_distilled` | `[x]` |
| 616 | `P1` | `microsoft/Phi-3-mini-128k-instruct` | `text` | `text.causal_dense_llm` | `phi3` | `[x]` |
| 617 | `P1` | `EleutherAI/pythia-410m` | `text` | `text.causal_parallel_block` | `gpt_neox` | `[x]` |
| 618 | `P1` | `llava-hf/llava-v1.6-mistral-7b-hf` | `multimodal` | `multimodal.token_fusion_mlp` | `llava_next` | `[x]` |
| 619 | `P1` | `MiniMaxAI/MiniMax-M3.1-Flash` | `multimodal` | `multimodal.spatial_merger_vlm` | `minimax_m3_vl` | `[x]` |
| 620 | `P1` | `tiiuae/falcon-7b` | `text` | `text.causal_parallel_block` | `falcon` | `[x]` |
| 621 | `P1` | `microsoft/Phi-3.5-mini-instruct` | `text` | `text.causal_dense_llm` | `phi3` | `[x]` |
| 622 | `P1` | `lllyasviel/FramePack_F1_I2V_HY_20250503` | `video` | `video.diffusion_dit_flow_generation` | `HunyuanVideoTransformer3DModelPacked` | `[x]` |
| 623 | `P1` | `thinkingmachines/Inkling` | `multimodal` | `multimodal.spatial_merger_vlm` | `inkling_mm_model` | `[x]` |
| 624 | `P1` | `google/paligemma-3b-pt-224` | `multimodal` | `multimodal.token_fusion_mlp` | `paligemma` | `[x]` |
| 625 | `P1` | `google/mobilenet_v2_1.0_224` | `vision` | `vision.mobile_inverted_cnn` | `mobilenet_v2` | `[x]` |
| 626 | `P1` | `MahmoodLab/UNI` | `medical` | `medical.whole_slide_pathology` | `medical.whole_slide_pathology` | `[x]` |
| 627 | `P1` | `microsoft/trocr-large-printed` | `multimodal` | `multimodal.vision_encoder_decoder` | `vision-encoder-decoder` | `[x]` |
| 628 | `P1` | `meta-llama/Llama-Guard-4-12B` | `multimodal` | `multimodal.early_fusion_moe_vlm` | `llama4` | `[x]` |
| 629 | `P1` | `PekingU/rtdetr_r50vd` | `vision` | `vision.object_detection_set` | `rt_detr` | `[x]` |
| 630 | `P1` | `moonshotai/Kimi-K2.6` | `multimodal` | `multimodal.spatial_merger_vlm` | `kimi_k25` | `[x]` |
| 631 | `P1` | `HuggingFaceTB/SmolLM3-3B-Base` | `text` | `text.causal_dense_llm` | `smollm3` | `[x]` |
| 632 | `P1` | `Qwen/Qwen3-Next-80B-A3B-Instruct` | `text` | `text.hybrid_linear_attention` | `qwen3_next` | `[x]` |
| 633 | `P1` | `bartowski/Qwen2.5-Coder-7B-Instruct-GGUF` | `text` | `text.causal_dense_llm` | `text.causal_dense_llm` | `[x]` |
| 634 | `P1` | `MiniMaxAI/MiniMax-M2.5` | `text` | `text.causal_moe` | `minimax_m2` | `[x]` |
| 635 | `P1` | `MiniMaxAI/MiniMax-M2.7` | `text` | `text.causal_moe` | `minimax_m2` | `[x]` |
| 636 | `P1` | `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` | `multimodal` | `multimodal.dual_contrastive` | `multimodal.dual_contrastive` | `[x]` |
| 637 | `P1` | `Helsinki-NLP/opus-mt-en-es` | `text` | `text.encoder_decoder` | `marian` | `[x]` |
| 638 | `P1` | `moonshotai/Kimi-K2.7-Code` | `multimodal` | `multimodal.spatial_merger_vlm` | `kimi_k25` | `[x]` |
| 639 | `P1` | `Helsinki-NLP/opus-mt-zh-en` | `text` | `text.encoder_decoder` | `marian` | `[x]` |
| 640 | `P1` | `google/gemma-2b` | `text` | `text.causal_dense_llm` | `gemma` | `[x]` |
| 641 | `P1` | `facebook/map-anything-apache` | `spatial_3d` | `spatial_3d.multiview_reconstruction` | `spatial_3d.multiview_reconstruction` | `[x]` |
| 642 | `P1` | `allenai/Olmo-3-1025-7B` | `text` | `text.causal_dense_llm` | `olmo3` | `[x]` |
| 643 | `P1` | `timm/mobilenetv3_large_100.ra_in1k` | `vision` | `vision.isotropic_vit` | `vision.isotropic_vit` | `[x]` |
| 644 | `P1` | `stepfun-ai/GOT-OCR2_0` | `multimodal` | `multimodal.spatial_merger_vlm` | `got` | `[x]` |
| 645 | `P1` | `deepseek-ai/DeepSeek-V2-Lite` | `text` | `text.causal_mla` | `deepseek_v2` | `[x]` |
| 646 | `P1` | `meta-llama/Llama-4-Scout-17B-16E-Instruct` | `multimodal` | `multimodal.early_fusion_moe_vlm` | `llama4` | `[x]` |
| 647 | `P1` | `Wan-AI/Wan2.1-T2V-1.3B` | `video` | `video.diffusion_dit_flow_generation` | `t2v` | `[x]` |
| 648 | `P1` | `timm/inception_v4.tf_in1k` | `vision` | `vision.isotropic_vit` | `vision.isotropic_vit` | `[x]` |
| 649 | `P1` | `MiniMaxAI/MiniMax-M2` | `text` | `text.causal_moe` | `minimax_m2` | `[x]` |
| 650 | `P1` | `tencent/Hunyuan-A13B-Instruct` | `text` | `text.causal_moe` | `hunyuan_v1_moe` | `[x]` |
| 651 | `P1` | `mistral-experimental/pixtral-12b` | `multimodal` | `multimodal.token_fusion_mlp` | `llava` | `[x]` |
| 652 | `P1` | `nomic-ai/nomic-embed-vision-v1.5` | `vision` | `vision.isotropic_vit` | `NomicVisionModel` | `[x]` |
| 653 | `P1` | `ByteDance/Hyper-SD` | `vision` | `vision.diffusion_consistency_distilled` | `vision.diffusion_consistency_distilled` | `[x]` |
| 654 | `P1` | `microsoft/resnet-50` | `vision` | `vision.residual_cnn` | `resnet` | `[x]` |
| 655 | `P1` | `microsoft/trocr-base-handwritten` | `multimodal` | `multimodal.vision_encoder_decoder` | `vision-encoder-decoder` | `[x]` |
| 656 | `P1` | `google/pegasus-xsum` | `text` | `text.encoder_decoder` | `pegasus` | `[x]` |
| 657 | `P1` | `depth-anything/DA3-LARGE` | `vision` | `vision.depth_estimation_and_dpt` | `vision.depth_estimation_and_dpt` | `[x]` |
| 658 | `P1` | `EleutherAI/gpt-j-6b` | `text` | `text.causal_parallel_block` | `gptj` | `[x]` |
| 659 | `P1` | `black-forest-labs/FLUX.2-klein-9B` | `vision` | `vision.diffusion_mmdit_flow_matching` | `Flux2KleinPipeline` | `[x]` |
| 660 | `P1` | `naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric` | `spatial_3d` | `spatial_3d.multiview_reconstruction` | `spatial_3d.multiview_reconstruction` | `[x]` |
| 661 | `P1` | `NousResearch/Nous-Hermes-2-Mixtral-8x7B-DPO` | `text` | `text.causal_moe` | `mixtral` | `[x]` |
| 662 | `P1` | `facebook/esm2_t36_3B_UR50D` | `bio_omics` | `bio_omics.protein_language_model` | `esm` | `[x]` |
| 663 | `P1` | `microsoft/phi-1_5` | `text` | `text.causal_parallel_block` | `phi` | `[x]` |
| 664 | `P1` | `google/electra-base-discriminator` | `text` | `text.encoder_only_postln` | `electra` | `[x]` |
| 665 | `P1` | `OVHaiLLM/Olala-v1.0-mini-7A1B` | `text` | `text.causal_moe` | `olala` | `[x]` |
| 666 | `P1` | `dunzhang/stella_en_400M_v5` | `text` | `text.encoder_only_postln` | `new` | `[x]` |
| 667 | `P1` | `facebook/hubert-large-ls960-ft` | `audio` | `audio.waveform_ssl_encoder` | `hubert` | `[x]` |
| 668 | `P1` | `depth-anything/DA3-LARGE-1.1` | `vision` | `vision.depth_estimation_and_dpt` | `vision.depth_estimation_and_dpt` | `[x]` |
| 669 | `P1` | `deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct` | `text` | `text.causal_mla` | `deepseek_v2` | `[x]` |
| 670 | `P1` | `rednote-hilab/dots.ocr` | `multimodal` | `multimodal.spatial_merger_vlm` | `dots_ocr` | `[x]` |
| 671 | `P1` | `nvidia/segformer-b5-finetuned-ade-640-640` | `vision` | `vision.dense_segmentation` | `segformer` | `[x]` |
| 672 | `P1` | `ByteDance-Seed/Seed-OSS-36B-Instruct` | `text` | `text.causal_dense_llm` | `seed_oss` | `[x]` |
| 673 | `P1` | `CohereForAI/c4ai-command-r-v01` | `text` | `text.causal_parallel_block` | `cohere` | `[x]` |
| 674 | `P1` | `CohereLabs/c4ai-command-r-v01` | `text` | `text.causal_parallel_block` | `cohere` | `[x]` |
| 675 | `P1` | `PaddlePaddle/PaddleOCR-VL-1.8` | `multimodal` | `multimodal.spatial_merger_vlm` | `paddleocr_vl` | `[x]` |
| 676 | `P1` | `nvidia/Nemotron-H-8B-Base-8K` | `text` | `text.hybrid_ssm_transformer` | `nemotron_h` | `[x]` |
| 677 | `P1` | `tiiuae/falcon-7b-instruct` | `text` | `text.causal_parallel_block` | `falcon` | `[x]` |
| 678 | `P1` | `microsoft/resnet-18` | `vision` | `vision.residual_cnn` | `resnet` | `[x]` |
| 679 | `P1` | `stabilityai/stable-video-diffusion-img2vid` | `video` | `video.diffusion_dit_flow_generation` | `StableVideoDiffusionPipeline` | `[x]` |
| 680 | `P1` | `moonshotai/Kimi-K2-Thinking` | `text` | `text.causal_mla` | `kimi_k2` | `[x]` |
| 681 | `P1` | `PaddlePaddle/PaddleOCR-VL` | `multimodal` | `multimodal.spatial_merger_vlm` | `paddleocr_vl` | `[x]` |
| 682 | `P1` | `timm/densenet121.ra_in1k` | `vision` | `vision.isotropic_vit` | `vision.isotropic_vit` | `[x]` |
| 683 | `P1` | `facebook/dinov3-vith16plus-pretrain-lvd1689m` | `vision` | `vision.masked_image_reconstruction` | `dinov3_vit` | `[x]` |
| 684 | `P1` | `Amazon-FMR/Ergo` | `text` | `text.causal_moe` | `ergo` | `[x]` |
| 685 | `P1` | `ai4bharat/indictrans2-en-indic-1B` | `text` | `text.encoder_decoder` | `indictrans` | `[x]` |
| 686 | `P1` | `openbmb/MiniCPM5-15B-A2.5B` | `text` | `text.causal_moe` | `minicpm5_moe` | `[x]` |
| 687 | `P1` | `EleutherAI/gpt-neo-125m` | `text` | `text.causal_dense_llm` | `gpt_neo` | `[x]` |
| 688 | `P1` | `timm/eva02_large_patch14_448.mim_m38m_ft_in22k_in1k` | `vision` | `vision.isotropic_vit` | `vision.isotropic_vit` | `[x]` |
| 689 | `P1` | `meta-llama/Llama-3.2-11B-Vision-Instruct` | `multimodal` | `multimodal.cross_attention_vlm` | `mllama` | `[x]` |
| 690 | `P1` | `baichuan-inc/Baichuan2-7B-Chat` | `text` | `text.causal_dense_llm` | `baichuan` | `[x]` |
| 691 | `P1` | `XiaomiMiMo/MiMo-V2.6-Flash-RL` | `multimodal` | `multimodal.spatial_merger_vlm` | `mimo_v2` | `[x]` |
| 692 | `P1` | `mistralai/Mistral-Small-4-119B-2603` | `multimodal` | `multimodal.spatial_merger_vlm` | `mistral3` | `[x]` |
| 693 | `P1` | `facebook/sam2.1-hiera-base-plus` | `video` | `video.streaming_memory` | `sam2_video` | `[x]` |
| 694 | `P1` | `llava-hf/llava-onevision-qwen2-7b-ov-hf` | `multimodal` | `multimodal.spatial_merger_vlm` | `llava_onevision` | `[x]` |
| 695 | `P1` | `internlm/internlm3-8b-instruct` | `text` | `text.causal_dense_llm` | `internlm3` | `[x]` |
| 696 | `P1` | `allenai/olmicro-2.7b-base` | `text` | `text.causal_dense_llm` | `olmicro` | `[x]` |
| 697 | `P1` | `LiquidAI/LFM2.5-VL-450M` | `multimodal` | `multimodal.spatial_merger_vlm` | `lfm2_vl` | `[x]` |
| 698 | `P1` | `upstage/Solar-Open2-250B` | `text` | `text.causal_moe` | `solar_open2` | `[x]` |
| 699 | `P1` | `allenai/OLMo-2-1124-7B-Instruct` | `text` | `text.causal_dense_llm` | `olmo2` | `[x]` |
| 700 | `P1` | `openai-community/openai-gpt` | `text` | `text.causal_dense_llm` | `openai-gpt` | `[x]` |
| 701 | `P1` | `google/gemma-7b` | `text` | `text.causal_dense_llm` | `gemma` | `[x]` |
| 702 | `P1` | `paige-ai/Virchow2` | `medical` | `medical.whole_slide_pathology` | `medical.whole_slide_pathology` | `[x]` |
| 703 | `P1` | `zai-org/GLM-4.7` | `text` | `text.causal_moe` | `glm4_moe` | `[x]` |
| 704 | `P1` | `microsoft/swin-base-patch4-window7-224` | `vision` | `vision.hierarchical_transformer` | `swin` | `[x]` |
| 705 | `P1` | `ibm-granite/granite-3.3-8b-instruct` | `text` | `text.causal_dense_llm` | `granite` | `[x]` |
| 706 | `P1` | `zai-org/chatglm3-6b` | `text` | `text.prefix_lm` | `chatglm` | `[x]` |
| 707 | `P1` | `ibm-granite/granite-3.1-8b-instruct` | `text` | `text.causal_dense_llm` | `granite` | `[x]` |
| 708 | `P1` | `vikp/surya_rec2` | `multimodal` | `multimodal.vision_encoder_decoder` | `vision-encoder-decoder` | `[x]` |
| 709 | `P1` | `apple/DepthPro` | `vision` | `vision.depth_estimation_and_dpt` | `vision.depth_estimation_and_dpt` | `[x]` |
| 710 | `P1` | `Wan-AI/Wan2.1-I2V-14B-720P` | `video` | `video.diffusion_dit_flow_generation` | `i2v` | `[x]` |
| 711 | `P1` | `microsoft/deberta-base` | `text` | `text.encoder_only_postln` | `deberta` | `[x]` |
| 712 | `P1` | `latent-consistency/lcm-lora-sdxl` | `vision` | `vision.diffusion_consistency_distilled` | `vision.diffusion_consistency_distilled` | `[x]` |
| 713 | `P1` | `XiaomiMiMo/MiMo-V2.6-Pro-RL` | `multimodal` | `multimodal.spatial_merger_vlm` | `mimo_v2` | `[x]` |
| 714 | `P1` | `THUDM/glm-4-9b-chat` | `text` | `text.prefix_lm` | `chatglm` | `[x]` |
| 715 | `P1` | `zai-org/glm-4-9b-chat` | `text` | `text.prefix_lm` | `chatglm` | `[x]` |
| 716 | `P1` | `THUDM/GLM-4.1V-9B-Thinking` | `multimodal` | `multimodal.spatial_merger_vlm` | `glm4v` | `[x]` |
| 717 | `P1` | `allenai/Olmo-3-1125-32B` | `text` | `text.causal_dense_llm` | `olmo3` | `[x]` |
| 718 | `P1` | `HuggingFaceM4/Idefics3-8B-Llama3` | `multimodal` | `multimodal.spatial_merger_vlm` | `idefics3` | `[x]` |
| 719 | `P1` | `Qwen/Qwen-Image-2512` | `vision` | `vision.diffusion_mmdit_flow_matching` | `QwenImagePipeline` | `[x]` |
| 720 | `P1` | `mistralai/Mixtral-8x22B-Instruct-v0.1` | `text` | `text.causal_moe` | `mixtral` | `[x]` |
| 721 | `P1` | `OpenGVLab/InternVL3-8B` | `multimodal` | `multimodal.spatial_merger_vlm` | `internvl_chat` | `[x]` |
| 722 | `P1` | `bigcode/starcoder2-3b` | `text` | `text.causal_dense_llm` | `starcoder2` | `[x]` |
| 723 | `P1` | `moonshotai/Kimi-VL-A3B-Instruct` | `multimodal` | `multimodal.spatial_merger_vlm` | `kimi_vl` | `[x]` |
| 724 | `P1` | `RecursiveSI/flint` | `text` | `text.causal_moe` | `flint` | `[x]` |
| 725 | `P1` | `Qwen/Qwen-7B` | `text` | `text.causal_dense_llm` | `qwen` | `[x]` |
| 726 | `P1` | `timm/vgg16.tv_in1k` | `vision` | `vision.isotropic_vit` | `vision.isotropic_vit` | `[x]` |
| 727 | `P1` | `XiaomiMiMo/MiMo-7B-RL` | `text` | `text.causal_dense_llm` | `mimo` | `[x]` |
| 728 | `P1` | `vikp/texify` | `multimodal` | `multimodal.vision_encoder_decoder` | `vision-encoder-decoder` | `[x]` |
| 729 | `P1` | `NaiveAI/Naive-N0.5-Flash` | `text` | `text.causal_moe` | `naive_n05_flash` | `[x]` |
| 730 | `P1` | `timm/resnext50_32x4d.a1h_in1k` | `vision` | `vision.isotropic_vit` | `vision.isotropic_vit` | `[x]` |
| 731 | `P1` | `facebook/map-anything` | `spatial_3d` | `spatial_3d.multiview_reconstruction` | `spatial_3d.multiview_reconstruction` | `[x]` |
| 732 | `P1` | `docling-project/SmolDocling-256M-preview` | `multimodal` | `multimodal.spatial_merger_vlm` | `idefics3` | `[x]` |
| 733 | `P1` | `ds4sd/SmolDocling-256M-preview` | `multimodal` | `multimodal.spatial_merger_vlm` | `idefics3` | `[x]` |
| 734 | `P1` | `baidu/ERNIE-4.5-21B-A3B-PT` | `text` | `text.causal_moe` | `ernie4_5_moe` | `[x]` |
| 735 | `P1` | `timm/inception_v3.tv_in1k` | `vision` | `vision.isotropic_vit` | `vision.isotropic_vit` | `[x]` |
| 736 | `P1` | `google/mt5-base` | `text` | `text.encoder_decoder` | `mt5` | `[x]` |
| 737 | `P1` | `apple/FastVLM-0.5B` | `multimodal` | `multimodal.spatial_merger_vlm` | `llava_qwen2` | `[x]` |
| 738 | `P1` | `microsoft/Phi-4-reasoning` | `text` | `text.causal_dense_llm` | `phi3` | `[x]` |
| 739 | `P1` | `google/gemma-7b-it` | `text` | `text.causal_dense_llm` | `gemma` | `[x]` |
| 740 | `P1` | `meta-llama/Llama-4-Maverick-17B-128E-Instruct` | `multimodal` | `multimodal.early_fusion_moe_vlm` | `llama4` | `[x]` |
| 741 | `P1` | `microsoft/Phi-3.5-MoE-instruct` | `text` | `text.causal_moe` | `phimoe` | `[x]` |
| 742 | `P1` | `facebook/sam2-hiera-large` | `video` | `video.streaming_memory` | `sam2_video` | `[x]` |
| 743 | `P1` | `rhymes-ai/Aria` | `multimodal` | `multimodal.spatial_merger_vlm` | `aria` | `[x]` |
| 744 | `P1` | `internlm/internlm2_5-7b-chat` | `text` | `text.causal_dense_llm` | `internlm2` | `[x]` |
| 745 | `P1` | `facebook/mask2former-swin-large-coco-panoptic` | `vision` | `vision.dense_segmentation` | `mask2former` | `[x]` |
| 746 | `P1` | `Qwen/Qwen-VL-Chat` | `multimodal` | `multimodal.spatial_merger_vlm` | `qwen` | `[x]` |
| 747 | `P1` | `stabilityai/stable-code-3b` | `text` | `text.causal_dense_llm` | `stablelm` | `[x]` |
| 748 | `P1` | `poolside/Laguna-S-2.1` | `text` | `text.causal_moe` | `laguna` | `[x]` |
| 749 | `P1` | `zai-org/GLM-4.5V` | `multimodal` | `multimodal.spatial_merger_vlm` | `glm4v_moe` | `[x]` |
| 750 | `P1` | `openbmb/MiniCPM-V-2_6` | `multimodal` | `multimodal.spatial_merger_vlm` | `minicpmv` | `[x]` |
| 751 | `P1` | `facebook/mask2former-swin-large-coco-instance` | `vision` | `vision.dense_segmentation` | `mask2former` | `[x]` |
| 752 | `P1` | `naver-clova-ix/donut-base` | `multimodal` | `multimodal.vision_encoder_decoder` | `vision-encoder-decoder` | `[x]` |
| 753 | `P1` | `google/gemma-2-27b-it` | `text` | `text.causal_dense_llm` | `gemma2` | `[x]` |
| 754 | `P1` | `black-forest-labs/FLUX.1-Krea-dev` | `vision` | `vision.diffusion_mmdit_flow_matching` | `FluxPipeline` | `[x]` |
| 755 | `P1` | `HuggingFaceTB/SmolVLM-Instruct` | `multimodal` | `multimodal.spatial_merger_vlm` | `idefics3` | `[x]` |
| 756 | `P1` | `poolside/Laguna-XS.2` | `text` | `text.causal_moe` | `laguna` | `[x]` |
| 757 | `P1` | `timm/tf_efficientnetv2_l.in21k_ft_in1k` | `vision` | `vision.isotropic_vit` | `vision.isotropic_vit` | `[x]` |
| 758 | `P1` | `wanglab/medsam-vit-base` | `vision` | `vision.promptable_segmentation` | `sam` | `[x]` |
| 759 | `P1` | `allenai/Molmo-7B-D-0924` | `multimodal` | `multimodal.spatial_merger_vlm` | `molmo` | `[x]` |
| 760 | `P1` | `zai-org/GLM-4.6` | `text` | `text.causal_moe` | `glm4_moe` | `[x]` |
| 761 | `P1` | `poolside/Laguna-XS-2.1` | `text` | `text.causal_moe` | `laguna` | `[x]` |
| 762 | `P1` | `facebook/convnext-base-224-22k` | `vision` | `vision.modern_cnn` | `convnext` | `[x]` |
| 763 | `P1` | `XiaomiMiMo/MiMo-V2.5-Pro` | `text` | `text.causal_moe` | `mimo_v2` | `[x]` |
| 764 | `P1` | `lmstudio-community/Qwen3-4B-GGUF` | `text` | `text.causal_dense_llm` | `text.causal_dense_llm` | `[x]` |
| 765 | `P1` | `canopylabs/orpheus-3b-0.1-ft` | `audio` | `audio.ar_codec_tts_music` | `llm_codec_tts` | `[x]` |
| 766 | `P1` | `tiiuae/falcon-40b` | `text` | `text.causal_parallel_block` | `falcon` | `[x]` |
| 767 | `P1` | `microsoft/Phi-3-medium-4k-instruct` | `text` | `text.causal_dense_llm` | `phi3` | `[x]` |
| 768 | `P1` | `reflection/Beam-1.0-501B-A23B` | `text` | `text.causal_moe` | `beam` | `[x]` |
| 769 | `P1` | `OpenGVLab/InternVL2_5-8B` | `multimodal` | `multimodal.spatial_merger_vlm` | `internvl_chat` | `[x]` |
| 770 | `P1` | `CohereForAI/aya-expanse-8b` | `text` | `text.causal_parallel_block` | `cohere` | `[x]` |
| 771 | `P1` | `bigcode/starcoder2-7b` | `text` | `text.causal_dense_llm` | `starcoder2` | `[x]` |
| 772 | `P1` | `microsoft/biogpt` | `text` | `text.causal_dense_llm` | `biogpt` | `[x]` |
| 773 | `P1` | `xlangai/OpenCUA-7B` | `multimodal` | `multimodal.spatial_merger_vlm` | `opencua` | `[x]` |
| 774 | `P1` | `facebook/esm1v_t33_650M_UR90S_1` | `bio_omics` | `bio_omics.protein_language_model` | `esm` | `[x]` |
| 775 | `P1` | `allenai/OLMo-2-1124-13B-Instruct` | `text` | `text.causal_dense_llm` | `olmo2` | `[x]` |
| 776 | `P1` | `google/gemma-2b-it` | `text` | `text.causal_dense_llm` | `gemma` | `[x]` |
| 777 | `P1` | `XiaomiMiMo/MiMo-V2.5` | `multimodal` | `multimodal.spatial_merger_vlm` | `mimo_v2` | `[x]` |
| 778 | `P1` | `kakaobrain/align-base` | `multimodal` | `multimodal.dual_contrastive` | `align` | `[x]` |
| 779 | `P1` | `tencent/Hy4` | `multimodal` | `multimodal.spatial_merger_vlm` | `hy_v4_vl` | `[x]` |
| 780 | `P1` | `facebook/detr-resnet-101` | `vision` | `vision.object_detection_set` | `detr` | `[x]` |
| 781 | `P1` | `zai-org/glm-4v-9b` | `multimodal` | `multimodal.spatial_merger_vlm` | `chatglm` | `[x]` |
| 782 | `P1` | `google/efficientnet-b7` | `vision` | `vision.mobile_inverted_cnn` | `efficientnet` | `[x]` |
| 783 | `P1` | `moonshotai/Kimi-K2-Base` | `text` | `text.causal_mla` | `kimi_k2` | `[x]` |
| 784 | `P1` | `ibm-granite/granite-3.0-8b-instruct` | `text` | `text.causal_dense_llm` | `granite` | `[x]` |
| 785 | `P1` | `stabilityai/stablelm-2-1_6b` | `text` | `text.causal_dense_llm` | `stablelm` | `[x]` |
| 786 | `P1` | `Nanbeige/Nanbeige4.2-3B` | `text` | `text.causal_moe` | `nanbeige` | `[x]` |
| 787 | `P1` | `alpindale/WizardLM-2-8x22B` | `text` | `text.causal_moe` | `mixtral` | `[x]` |
| 788 | `P1` | `timm/vgg19.tv_in1k` | `vision` | `vision.isotropic_vit` | `vision.isotropic_vit` | `[x]` |
| 789 | `P1` | `allenai/OLMoE-1B-7B-0924-Instruct` | `text` | `text.causal_moe` | `olmoe` | `[x]` |
| 790 | `P1` | `EleutherAI/gpt-neo-2.7B` | `text` | `text.causal_dense_llm` | `gpt_neo` | `[x]` |
| 791 | `P1` | `Nanbeige/Nanbeige4.3-3B` | `text` | `text.causal_moe` | `nanbeige` | `[x]` |
| 792 | `P1` | `Aleph-Alpha/Kolibri-1` | `text` | `text.causal_moe` | `kolibri1` | `[x]` |
| 793 | `P1` | `naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt` | `spatial_3d` | `spatial_3d.multiview_reconstruction` | `spatial_3d.multiview_reconstruction` | `[x]` |
| 794 | `P1` | `microsoft/phi-1` | `text` | `text.causal_parallel_block` | `phi` | `[x]` |
| 795 | `P1` | `mistralai/Pixtral-12B-2409` | `multimodal` | `multimodal.spatial_merger_vlm` | `multimodal.spatial_merger_vlm` | `[x]` |
| 796 | `P1` | `maya-research/maya1` | `audio` | `audio.ar_codec_tts_music` | `llm_codec_tts` | `[x]` |
| 797 | `P1` | `Shitao/OmniGen-v1` | `vision` | `vision.diffusion_mmdit_flow_matching` | `omnigen` | `[x]` |
| 798 | `P1` | `LanguageBind/Video-LLaVA-7B-hf` | `multimodal` | `multimodal.spatial_merger_vlm` | `video_llava` | `[x]` |
| 799 | `P1` | `EleutherAI/pythia-12b` | `text` | `text.causal_parallel_block` | `gpt_neox` | `[x]` |
| 800 | `P1` | `google/shieldgemma-2-4b-it` | `multimodal` | `multimodal.token_fusion_mlp` | `shieldgemma2` | `[x]` |
| 801 | `P1` | `CohereLabs/North-Mini-Code-1.0` | `text` | `text.causal_moe` | `cohere2_moe` | `[x]` |
| 802 | `P1` | `tencent/Hy4-preview` | `text` | `text.causal_moe` | `hy_v4` | `[x]` |
| 803 | `P1` | `XiaomiMiMo/MiMo-V2-Flash` | `text` | `text.causal_moe` | `mimo_v2_flash` | `[x]` |
| 804 | `P1` | `baichuan-inc/Baichuan2-13B-Chat` | `text` | `text.causal_dense_llm` | `baichuan` | `[x]` |
| 805 | `P1` | `microsoft/swinv2-base-patch4-window12-192-22k` | `vision` | `vision.hierarchical_transformer` | `swinv2` | `[x]` |
| 806 | `P1` | `microsoft/Phi-3-medium-128k-instruct` | `text` | `text.causal_dense_llm` | `phi3` | `[x]` |
| 807 | `P1` | `mistralai/Voxtral-Small-24B-2507` | `multimodal` | `multimodal.audio_language_model` | `voxtral` | `[x]` |
| 808 | `P1` | `THUDM/cogvlm2-llama3-chat-19B` | `multimodal` | `multimodal.token_fusion_mlp` | `CogVLMForCausalLM` | `[x]` |
| 809 | `P1` | `zai-org/cogvlm2-llama3-chat-19B` | `multimodal` | `multimodal.token_fusion_mlp` | `CogVLMForCausalLM` | `[x]` |
| 810 | `P1` | `facebook/convnextv2-base-22k-224` | `vision` | `vision.modern_cnn` | `convnextv2` | `[x]` |
| 811 | `P1` | `baidu/ERNIE-5.5-Flash-Base` | `text` | `text.causal_moe` | `ernie5_5_moe` | `[x]` |
| 812 | `P1` | `bigscience/bloom` | `text` | `text.causal_dense_llm` | `bloom` | `[x]` |
| 813 | `P1` | `InfiX-ai/InfiX-V1-base` | `text` | `text.causal_dense_llm` | `infix_v1` | `[x]` |
| 814 | `P1` | `zai-org/GLM-Z1-32B-0414` | `text` | `text.causal_dense_llm` | `glm4` | `[x]` |
| 815 | `P1` | `tiiuae/falcon-11B` | `text` | `text.causal_parallel_block` | `falcon` | `[x]` |
| 816 | `P1` | `ibm-granite/granite-guardian-3.3-8b` | `text` | `text.causal_dense_llm` | `granite` | `[x]` |
| 817 | `P1` | `moonshotai/Kimi-Linear-48B-A3B-Base` | `text` | `text.hybrid_linear_attention` | `kimi_linear` | `[x]` |
| 818 | `P1` | `CohereForAI/aya-expanse-32b` | `text` | `text.causal_parallel_block` | `cohere` | `[x]` |
| 819 | `P1` | `CohereLabs/aya-expanse-32b` | `text` | `text.causal_parallel_block` | `cohere` | `[x]` |
| 820 | `P1` | `CohereLabs/command-a-plus-05-2026-w4a4` | `multimodal` | `multimodal.token_fusion_mlp` | `cohere2_vision` | `[x]` |
| 821 | `P1` | `CohereLabs/tiny-aya-base` | `text` | `text.causal_dense_llm` | `cohere2` | `[x]` |
| 822 | `P1` | `Zyphra/ZAYA1-8B` | `text` | `text.causal_moe` | `zaya` | `[x]` |
| 823 | `P1` | `deepseek-ai/DeepSeek-V2` | `text` | `text.causal_mla` | `deepseek_v2` | `[x]` |
| 824 | `P1` | `bigcode/starcoder2-15b` | `text` | `text.causal_dense_llm` | `starcoder2` | `[x]` |
| 825 | `P1` | `sarvamai/sarvam-30b` | `text` | `text.causal_moe` | `sarvam_moe` | `[x]` |
| 826 | `P1` | `upstage/solar-pro-preview-instruct` | `text` | `text.causal_moe` | `solar` | `[x]` |
| 827 | `P1` | `CohereForAI/aya-23-8B` | `text` | `text.causal_parallel_block` | `cohere` | `[x]` |
| 828 | `P1` | `facebook/nougat-base` | `multimodal` | `multimodal.vision_encoder_decoder` | `vision-encoder-decoder` | `[x]` |
| 829 | `P1` | `google/paligemma2-3b-pt-224` | `multimodal` | `multimodal.token_fusion_mlp` | `paligemma` | `[x]` |
| 830 | `P1` | `google/efficientnet-b0` | `vision` | `vision.mobile_inverted_cnn` | `efficientnet` | `[x]` |
| 831 | `P1` | `facebook/deit-base-distilled-patch16-224` | `vision` | `vision.isotropic_vit` | `deit` | `[x]` |
| 832 | `P1` | `allenai/OLMo-7B-hf` | `text` | `text.causal_dense_llm` | `olmo` | `[x]` |
| 833 | `P1` | `sarvamai/sarvam-105b` | `text` | `text.causal_mla` | `sarvam_mla` | `[x]` |
| 834 | `P1` | `hustvl/yolos-base` | `vision` | `vision.object_detection_set` | `yolos` | `[x]` |
| 835 | `P1` | `HuggingFaceM4/idefics2-8b` | `multimodal` | `multimodal.spatial_merger_vlm` | `idefics2` | `[x]` |
| 836 | `P1` | `bigcode/starcoder` | `text` | `text.causal_dense_llm` | `gpt_bigcode` | `[x]` |
| 837 | `P1` | `nvidia/Llama-3_1-Nemotron-Ultra-253B-v1` | `text` | `text.causal_dense_llm` | `nemotron-nas` | `[x]` |
| 838 | `P1` | `JetBrains/Mellum2-12B-A2.5B-Thinking` | `text` | `text.causal_moe` | `mellum` | `[x]` |
| 839 | `P1` | `mistralai/Mistral-Large-3-675B-Instruct-2512` | `text` | `text.causal_dense_llm` | `text.causal_dense_llm` | `[x]` |
| 840 | `P1` | `ai-sage/GigaChat4-708B-A41B` | `text` | `text.causal_moe` | `gigachat4` | `[x]` |
| 841 | `P1` | `deepseek-ai/DeepSeek-Coder-V2-Instruct` | `text` | `text.causal_mla` | `deepseek_v2` | `[x]` |
| 842 | `P1` | `allenai/OLMo-7B` | `text` | `text.causal_dense_llm` | `hf_olmo` | `[x]` |
| 843 | `P1` | `microsoft/prophetnet-large-uncased` | `text` | `text.encoder_decoder` | `prophetnet` | `[x]` |
| 844 | `P1` | `google/mobilenet_v1_1.0_224` | `vision` | `vision.mobile_inverted_cnn` | `mobilenet_v1` | `[x]` |
| 845 | `P1` | `transfo-xl/transfo-xl-wt103` | `text` | `text.causal_dense_llm` | `transfo-xl` | `[x]` |
| 846 | `P1` | `open-athena/Marin-Mochi-535B-A23B` | `text` | `text.causal_moe` | `grug_moe` | `[x]` |
| 847 | `P1` | `baidu/ERNIE-4.5-300B-A47B-PT` | `text` | `text.causal_moe` | `ernie4_5_moe` | `[x]` |
| 848 | `P1` | `facebook/convnext-base-224` | `vision` | `vision.modern_cnn` | `convnext` | `[x]` |
| 849 | `P1` | `MiniMaxAI/MiniMax-Text-01` | `text` | `text.hybrid_linear_attention` | `minimax_text_01` | `[x]` |
| 850 | `P1` | `neuphonic/neutts-air` | `audio` | `audio.ar_codec_tts_music` | `llm_codec_tts` | `[x]` |
| 851 | `P1` | `mistralai/Mistral-Small-3.1-24B-Base-2503` | `multimodal` | `multimodal.spatial_merger_vlm` | `mistral3` | `[x]` |
| 852 | `P1` | `allenai/olmOCR-7B-0225-preview` | `multimodal` | `multimodal.spatial_merger_vlm` | `qwen2_vl` | `[x]` |
| 853 | `P1` | `tiiuae/falcon-40b-instruct` | `text` | `text.causal_parallel_block` | `falcon` | `[x]` |
| 854 | `P1` | `Snowflake/snowflake-arctic-instruct` | `text` | `text.causal_moe` | `arctic` | `[x]` |
| 855 | `P1` | `tencent/Tencent-Hunyuan-Large` | `text` | `text.causal_dense_llm` | `text.causal_dense_llm` | `[x]` |
| 856 | `P1` | `microsoft/speecht5_asr` | `audio` | `audio.speech_unified_prepost` | `speecht5` | `[x]` |
| 857 | `P1` | `deepseek-ai/DeepSeek-V2.5` | `text` | `text.causal_mla` | `deepseek_v2` | `[x]` |
| 858 | `P1` | `bigscience/bloomz-7b1` | `text` | `text.causal_dense_llm` | `bloom` | `[x]` |
| 859 | `P1` | `Qwen/Qwen-72B` | `text` | `text.causal_dense_llm` | `qwen` | `[x]` |
| 860 | `P1` | `facebook/esm2_t48_15B_UR50D` | `bio_omics` | `bio_omics.protein_language_model` | `esm` | `[x]` |
| 861 | `P1` | `domyn/Domyn-Edge-Base` | `text` | `text.causal_dense_llm` | `domynedge` | `[x]` |
| 862 | `P1` | `bigscience/mt0-base` | `text` | `text.encoder_decoder` | `mt5` | `[x]` |
| 863 | `P1` | `MiniMaxAI/MiniMax-M1-80k` | `text` | `text.hybrid_linear_attention` | `minimax_m1` | `[x]` |
| 864 | `P1` | `yandex/AliceAI-Foundation-80B-A3B-Base` | `text` | `text.causal_moe` | `alice_ai` | `[x]` |
| 865 | `P1` | `arcee-ai/Trinity-Large-Base` | `text` | `text.causal_moe` | `afmoe` | `[x]` |
| 866 | `P1` | `facebook/regnet-y-040` | `vision` | `vision.residual_cnn` | `regnet` | `[x]` |
| 867 | `P1` | `replit/replit-code-v1-3b` | `text` | `text.causal_dense_llm` | `mpt` | `[x]` |
| 868 | `P1` | `google/shieldgemma-2b` | `text` | `text.causal_dense_llm` | `gemma2` | `[x]` |
| 869 | `P1` | `CohereLabs/c4ai-command-a-03-2025` | `text` | `text.causal_dense_llm` | `cohere2` | `[x]` |
| 870 | `P1` | `meituan-longcat/LongCat-Flash-Lite` | `text` | `text.causal_moe` | `LongcatFlashNgramForCausalLM` | `[x]` |
| 871 | `P1` | `microsoft/swin-large-patch4-window7-224` | `vision` | `vision.hierarchical_transformer` | `swin` | `[x]` |
| 872 | `P1` | `microsoft/resnet-152` | `vision` | `vision.residual_cnn` | `resnet` | `[x]` |
| 873 | `P1` | `showlab/ShowUI-2B` | `multimodal` | `multimodal.spatial_merger_vlm` | `qwen2_vl` | `[x]` |
| 874 | `P1` | `allenai/Molmo-7B-O-0924` | `multimodal` | `multimodal.spatial_merger_vlm` | `molmo` | `[x]` |
| 875 | `P1` | `xai-org/grok-1` | `text` | `text.causal_dense_llm` | `text.causal_dense_llm` | `[x]` |
| 876 | `P1` | `microsoft/BioGPT-Large` | `text` | `text.causal_dense_llm` | `biogpt` | `[x]` |
| 877 | `P1` | `ibm-granite/granite-20b-code-instruct` | `text` | `text.causal_dense_llm` | `gpt_bigcode` | `[x]` |
| 878 | `P1` | `zai-org/chatglm-6b` | `text` | `text.prefix_lm` | `chatglm` | `[x]` |
| 879 | `P1` | `google/codegemma-7b-it` | `text` | `text.causal_dense_llm` | `gemma` | `[x]` |
| 880 | `P1` | `flaviagiammarino/medsam-vit-base` | `vision` | `vision.promptable_segmentation` | `sam` | `[x]` |
| 881 | `P1` | `WizardLMTeam/WizardCoder-15B-V1.0` | `text` | `text.causal_dense_llm` | `gpt_bigcode` | `[x]` |
| 882 | `P1` | `allenai/led-large-16384` | `text` | `text.encoder_decoder` | `led` | `[x]` |
| 883 | `P1` | `microsoft/resnet-34` | `vision` | `vision.residual_cnn` | `resnet` | `[x]` |
| 884 | `P1` | `OuteAI/OuteTTS-0.3-500M` | `audio` | `audio.ar_codec_tts_music` | `llm_codec_tts` | `[x]` |
| 885 | `P1` | `microsoft/resnet-101` | `vision` | `vision.residual_cnn` | `resnet` | `[x]` |
| 886 | `P1` | `google/paligemma2-10b-pt-448` | `multimodal` | `multimodal.token_fusion_mlp` | `paligemma` | `[x]` |
| 887 | `P1` | `togethercomputer/RedPajama-INCITE-7B-Chat` | `text` | `text.causal_parallel_block` | `gpt_neox` | `[x]` |
| 888 | `P1` | `PrimeIntellect/INTELLECT-3` | `text` | `text.causal_moe` | `glm4_moe` | `[x]` |
| 889 | `P1` | `nghuyong/ernie-2.0-base-en` | `text` | `text.encoder_only_postln` | `ernie` | `[x]` |
| 890 | `P1` | `CohereForAI/c4ai-command-r-plus` | `text` | `text.causal_parallel_block` | `cohere` | `[x]` |
| 891 | `P1` | `CohereLabs/c4ai-command-r-plus` | `text` | `text.causal_parallel_block` | `cohere` | `[x]` |
| 892 | `P1` | `microsoft/swin-large-patch4-window12-384` | `vision` | `vision.hierarchical_transformer` | `swin` | `[x]` |
| 893 | `P1` | `Salesforce/codegen-16B-multi` | `text` | `text.causal_parallel_block` | `codegen` | `[x]` |
| 894 | `P1` | `01-ai/Yi-VL-34B` | `multimodal` | `multimodal.token_fusion_mlp` | `llava` | `[x]` |
| 895 | `P1` | `facebook/convnext-large-224` | `vision` | `vision.modern_cnn` | `convnext` | `[x]` |
| 896 | `P1` | `nvidia/Nemotron-4-340B-Instruct` | `text` | `text.causal_dense_llm` | `nemotron_dense` | `[x]` |
| 897 | `P1` | `OS-Copilot/OS-Atlas-Base-7B` | `multimodal` | `multimodal.spatial_merger_vlm` | `qwen2_vl` | `[x]` |
| 898 | `P1` | `facebook/incoder-6B` | `text` | `text.causal_dense_llm` | `xglm` | `[x]` |
| 899 | `P1` | `HKUSTAudio/Llasa-3B` | `audio` | `audio.ar_codec_tts_music` | `llm_codec_tts` | `[x]` |
| 900 | `P1` | `Motif-Technologies/Motif-3-Beta` | `text` | `text.causal_mla` | `motif` | `[x]` |
| 901 | `P1` | `nvidia/Llama-3.1-NemoGuard-8B-content-safety` | `text` | `text.vanilla_recurrent` | `text.vanilla_recurrent` | `[x]` |
| 902 | `P1` | `meta-llama/Llama-3.2-90B-Vision-Instruct` | `multimodal` | `multimodal.cross_attention_vlm` | `mllama` | `[x]` |
| 903 | `P1` | `mtgv/MobileVLM_V2-1.7B` | `multimodal` | `multimodal.spatial_merger_vlm` | `mobilevlm` | `[x]` |
| 904 | `P1` | `mistralai/Pixtral-Large-Instruct-2411` | `multimodal` | `multimodal.spatial_merger_vlm` | `multimodal.spatial_merger_vlm` | `[x]` |
| 905 | `P1` | `Skywork/SkyReels-V2-DF-14B-540P` | `video` | `video.diffusion_dit_flow_generation` | `t2v` | `[x]` |
| 906 | `P1` | `SHSLab/Step-5-Preview-BF16` | `multimodal` | `multimodal.spatial_merger_vlm` | `step3p5v` | `[x]` |
| 907 | `P1` | `Efficient-Large-Model/VILA1.5-13b` | `multimodal` | `multimodal.spatial_merger_vlm` | `llava_llama` | `[x]` |
| 908 | `P1` | `mPLUG/mPLUG-Owl3-7B-240728` | `multimodal` | `multimodal.spatial_merger_vlm` | `mplugowl3` | `[x]` |
| 909 | `P1` | `CohereLabs/aya-23-35B` | `text` | `text.causal_parallel_block` | `cohere` | `[x]` |
| 910 | `P1` | `badtheorylabs/BTL-3` | `text` | `text.causal_dense_llm` | `text.causal_dense_llm` | `[x]` |
| 911 | `P1` | `tiiuae/falcon-180B` | `text` | `text.causal_parallel_block` | `falcon` | `[x]` |
| 912 | `P1` | `luodian/OTTER-Image-MPT7B` | `multimodal` | `multimodal.spatial_merger_vlm` | `otter` | `[x]` |
| 913 | `P1` | `echo840/Monkey` | `multimodal` | `multimodal.spatial_merger_vlm` | `monkey` | `[x]` |
| 914 | `P1` | `OpenGVLab/internimage_xl_22kto1k_384` | `vision` | `vision.modern_cnn` | `internimage` | `[x]` |
| 915 | `P1` | `Soofi-Project/Soofi-S-Base` | `text` | `text.causal_dense_llm` | `text.causal_dense_llm` | `[x]` |
| 916 | `P1` | `dptech/Uni-Mol-Models` | `medical` | `medical.whole_slide_pathology` | `medical.whole_slide_pathology` | `[x]` |
| 917 | `P1` | `Ruicheng/moge-2-vitl` | `spatial_3d` | `spatial_3d.multiview_reconstruction` | `spatial_3d.multiview_reconstruction` | `[x]` |
| 918 | `P1` | `sentence-transformers/clip-ViT-B-32` | `multimodal` | `multimodal.dual_contrastive` | `multimodal.dual_contrastive` | `[x]` |
| 919 | `P2` | `MiniMaxAI/MiniMax-H3-Image` | `vision` | `vision.diffusion_latent_unet` | `MiniMaxH3ImageModularPipeline` | `[x]` |
| 920 | `P2` | `Qwen/Qwen2-Audio-7B-Instruct` | `multimodal` | `multimodal.audio_language_model` | `qwen2_audio` | `[x]` |
| 921 | `P2` | `openbmb/MiniCPM-o-4_5` | `multimodal` | `multimodal.thinker_talker_omni` | `minicpmo` | `[x]` |
| 922 | `P2` | `Wan-AI/Wan2.1-VACE-14B` | `video` | `video.diffusion_dit_flow_generation` | `vace` | `[x]` |
| 923 | `P2` | `Qwen/Qwen2.5-Omni-7B` | `multimodal` | `multimodal.thinker_talker_omni` | `qwen2_5_omni` | `[x]` |
| 924 | `P2` | `Qwen/Qwen-Image-Edit` | `vision` | `vision.diffusion_mmdit_flow_matching` | `QwenImageEditPipeline` | `[x]` |
| 925 | `P2` | `google/owlvit-base-patch32` | `vision` | `vision.open_vocab_detection` | `owlvit` | `[x]` |
| 926 | `P2` | `Salesforce/blip2-opt-2.7b` | `multimodal` | `multimodal.qformer_bridge` | `blip-2` | `[x]` |
| 927 | `P2` | `stabilityai/stable-diffusion-xl-refiner-1.0` | `vision` | `vision.diffusion_latent_unet` | `StableDiffusionXLImg2ImgPipeline` | `[x]` |
| 928 | `P2` | `stabilityai/stable-diffusion-3.5-medium` | `vision` | `vision.diffusion_mmdit_flow_matching` | `StableDiffusion3Pipeline` | `[x]` |
| 929 | `P2` | `nvidia/parakeet-tdt-0.6b-v2` | `audio` | `audio.conformer_transducer` | `audio.conformer_transducer` | `[x]` |
| 930 | `P2` | `ACE-Music/Ace-Step1.5` | `audio` | `audio.diffusion_latent_and_dit` | `acestep` | `[x]` |
| 931 | `P2` | `zhihan1996/DNABERT-2-117M` | `bio_omics` | `bio_omics.dna_genomic_language_model` | `bio_omics.dna_genomic_language_model` | `[x]` |
| 932 | `P2` | `black-forest-labs/FLUX.1-Kontext-dev` | `vision` | `vision.diffusion_mmdit_flow_matching` | `FluxKontextPipeline` | `[x]` |
| 933 | `P2` | `xlnet/xlnet-base-cased` | `text` | `text.permutation_lm` | `xlnet` | `[x]` |
| 934 | `P2` | `stabilityai/stable-audio-3-medium` | `audio` | `audio.diffusion_latent_and_dit` | `audio.diffusion_latent_and_dit` | `[x]` |
| 935 | `P2` | `kyutai/tts-1.6b-en_fr` | `audio` | `audio.ar_codec_tts_music` | `tts` | `[x]` |
| 936 | `P2` | `descript/dac_44khz` | `audio` | `audio.neural_codec_rvq_fsq` | `dac` | `[x]` |
| 937 | `P2` | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` | `multimodal` | `multimodal.thinker_talker_omni` | `nemotron_h_omni` | `[x]` |
| 938 | `P2` | `Ultralytics/YOLOv8` | `vision` | `vision.object_detection_set` | `vision.object_detection_set` | `[x]` |
| 939 | `P2` | `ByteDance/AnimateDiff-Lightning` | `video` | `video.diffusion_dit_flow_generation` | `video.diffusion_unet_temporal` | `[x]` |
| 940 | `P2` | `google/bigbird-roberta-base` | `text` | `text.efficient_attention_encoder` | `big_bird` | `[x]` |
| 941 | `P2` | `Rostlab/prot_bert` | `bio_omics` | `bio_omics.protein_language_model` | `BertForMaskedLM` | `[x]` |
| 942 | `P2` | `InstantX/InstantID` | `vision` | `vision.diffusion_latent_unet` | `vision.diffusion_latent_unet` | `[x]` |
| 943 | `P2` | `ibm-granite/granite-timeseries-ttm-r2` | `time_series` | `time_series.seq2seq_forecaster` | `tinytimemixer` | `[x]` |
| 944 | `P2` | `arcinstitute/evo2_40b` | `bio_omics` | `bio_omics.dna_genomic_language_model` | `bio_omics.dna_genomic_language_model` | `[x]` |
| 945 | `P2` | `ibm-research/MoLFormer-XL-both-10pct` | `bio_omics` | `bio_omics.protein_language_model` | `molformer` | `[x]` |
| 946 | `P2` | `ibm/MoLFormer-XL-both-10pct` | `bio_omics` | `bio_omics.protein_language_model` | `molformer` | `[x]` |
| 947 | `P2` | `lerobot/smolvla_base` | `robotics_control` | `robotics_control.vla_robotics` | `robotics_control.vla_robotics` | `[x]` |
| 948 | `P2` | `microsoft/Phi-4-multimodal-instruct` | `multimodal` | `multimodal.audio_language_model` | `phi4mm` | `[x]` |
| 949 | `P2` | `inworld/voice-isolator` | `audio` | `audio.enhancement_separation` | `audio.enhancement_separation` | `[x]` |
| 950 | `P2` | `Intel/dpt-hybrid-midas` | `vision` | `vision.depth_estimation_and_dpt` | `dpt` | `[x]` |
| 951 | `P2` | `nvidia/nemotron-speech-streaming-en-0.6b` | `audio` | `audio.conformer_transducer` | `nemotron_asr_streaming` | `[x]` |
| 952 | `P2` | `GSAI-ML/LLaDA-8B-Instruct` | `text` | `text.discrete_diffusion_lm` | `llada` | `[x]` |
| 953 | `P2` | `openvla/openvla-7b` | `robotics_control` | `robotics_control.vla_robotics` | `openvla` | `[x]` |
| 954 | `P2` | `neuphonic/neucodec` | `audio` | `audio.neural_codec_rvq_fsq` | `neucodec` | `[x]` |
| 955 | `P2` | `facebook/mms-tts-eng` | `audio` | `audio.ar_codec_tts_music` | `vits` | `[x]` |
| 956 | `P2` | `diffusers/stable-diffusion-xl-1.0-inpainting-0.1` | `vision` | `vision.diffusion_latent_unet` | `StableDiffusionXLInpaintPipeline` | `[x]` |
| 957 | `P2` | `diffusers/controlnet-canny-sdxl-1.0` | `vision` | `vision.diffusion_spatial_control_adapters` | `ControlNetModel` | `[x]` |
| 958 | `P2` | `vidore/colqwen2-v1.0` | `multimodal` | `multimodal.late_interaction_retrieval` | `multimodal.late_interaction_retrieval` | `[x]` |
| 959 | `P2` | `AutonLab/MOMENT-1-large` | `time_series` | `time_series.seq2seq_forecaster` | `time_series.seq2seq_forecaster` | `[x]` |
| 960 | `P2` | `microsoft/VibeVoice-1.5B` | `audio` | `audio.ar_codec_tts_music` | `vibevoice` | `[x]` |
| 961 | `P2` | `LiquidAI/LFM2.5-350M` | `text` | `text.causal_conv_hybrid` | `lfm2` | `[x]` |
| 962 | `P2` | `black-forest-labs/FLUX.1-Fill-dev` | `vision` | `vision.diffusion_mmdit_flow_matching` | `FluxFillPipeline` | `[x]` |
| 963 | `P2` | `Salesforce/moirai-1.1-R-small` | `time_series` | `time_series.seq2seq_forecaster` | `time_series.seq2seq_forecaster` | `[x]` |
| 964 | `P2` | `Ultralytics/YOLO11` | `vision` | `vision.object_detection_set` | `vision.object_detection_set` | `[x]` |
| 965 | `P2` | `shi-labs/oneformer_ade20k_swin_large` | `vision` | `vision.dense_segmentation` | `oneformer` | `[x]` |
| 966 | `P2` | `lerobot/pi05_libero_finetuned_v044` | `robotics_control` | `robotics_control.vla_robotics` | `robotics_control.vla_robotics` | `[x]` |
| 967 | `P2` | `stabilityai/stable-diffusion-3.5-large` | `vision` | `vision.diffusion_mmdit_flow_matching` | `StableDiffusion3Pipeline` | `[x]` |
| 968 | `P2` | `state-spaces/mamba-130m-hf` | `text` | `text.pure_ssm_mamba` | `mamba` | `[x]` |
| 969 | `P2` | `google/magenta-realtime-2` | `audio` | `audio.diffusion_latent_and_dit` | `audio.diffusion_latent_and_dit` | `[x]` |
| 970 | `P2` | `nvidia/parakeet-ctc-1.1b` | `audio` | `audio.conformer_transducer` | `parakeet_ctc` | `[x]` |
| 971 | `P2` | `facebook/encodec_24khz` | `audio` | `audio.neural_codec_rvq_fsq` | `encodec` | `[x]` |
| 972 | `P2` | `openbmb/MiniCPM-o-2_6` | `multimodal` | `multimodal.thinker_talker_omni` | `minicpmo` | `[x]` |
| 973 | `P2` | `timbrooks/instruct-pix2pix` | `vision` | `vision.diffusion_latent_unet` | `StableDiffusionInstructPix2PixPipeline` | `[x]` |
| 974 | `P2` | `Datadog/Toto-Open-Base-1.0` | `time_series` | `time_series.seq2seq_forecaster` | `time_series.seq2seq_forecaster` | `[x]` |
| 975 | `P2` | `facebook/vit-mae-base` | `vision` | `vision.masked_image_reconstruction` | `vit_mae` | `[x]` |
| 976 | `P2` | `apple/DepthPro-hf` | `vision` | `vision.depth_estimation_and_dpt` | `depth_pro` | `[x]` |
| 977 | `P2` | `facebook/cotracker3` | `vision` | `vision.optical_flow_tracking` | `vision.optical_flow_tracking` | `[x]` |
| 978 | `P2` | `UsefulSensors/moonshine-streaming-medium` | `audio` | `audio.conformer_transducer` | `moonshine_streaming` | `[x]` |
| 979 | `P2` | `Prior-Labs/TabPFN-v2-reg` | `tabular` | `tabular.row_column_pfn` | `tabular.row_column_pfn` | `[x]` |
| 980 | `P2` | `Prior-Labs/TabPFN-v2-clf` | `tabular` | `tabular.row_column_pfn` | `tabular.row_column_pfn` | `[x]` |
| 981 | `P2` | `lllyasviel/control_v11p_sd15_canny` | `vision` | `vision.diffusion_spatial_control_adapters` | `ControlNetModel` | `[x]` |
| 982 | `P2` | `Intel/zoedepth-nyu-kitti` | `vision` | `vision.depth_estimation_and_dpt` | `zoedepth` | `[x]` |
| 983 | `P2` | `guoyww/animatediff-motion-adapter-v1-5-2` | `video` | `video.diffusion_dit_flow_generation` | `MotionAdapter` | `[x]` |
| 984 | `P2` | `KwaiVGI/LivePortrait` | `video` | `video.diffusion_dit_flow_generation` | `video.diffusion_unet_temporal` | `[x]` |
| 985 | `P2` | `Ultralytics/YOLO26` | `vision` | `vision.object_detection_set` | `vision.object_detection_set` | `[x]` |
| 986 | `P2` | `lllyasviel/control_v11p_sd15_openpose` | `vision` | `vision.diffusion_spatial_control_adapters` | `ControlNetModel` | `[x]` |
| 987 | `P2` | `CohereLabs/cohere-transcribe-2.0` | `audio` | `audio.conformer_transducer` | `cohere_asr_v2` | `[x]` |
| 988 | `P2` | `nvidia/canary-qwen-2.5b` | `audio` | `audio.conformer_transducer` | `audio.conformer_transducer` | `[x]` |
| 989 | `P2` | `gradium/phonon-40m-multilingual` | `audio` | `audio.ar_codec_tts_music` | `gradium_phonon_tts` | `[x]` |
| 990 | `P2` | `LiquidAI/LFM2.5-8B-A1B` | `text` | `text.causal_conv_hybrid` | `lfm2_moe` | `[x]` |
| 991 | `P2` | `lllyasviel/sd-controlnet-canny` | `vision` | `vision.diffusion_spatial_control_adapters` | `ControlNetModel` | `[x]` |
| 992 | `P2` | `ibm-granite/granite-speech-5.0-2b` | `multimodal` | `multimodal.audio_language_model` | `granite_speech` | `[x]` |
| 993 | `P2` | `google/gemma-3n-E2B-it` | `multimodal` | `multimodal.unified_any_to_any` | `gemma3n` | `[x]` |
| 994 | `P2` | `Intel/dpt-large` | `vision` | `vision.depth_estimation_and_dpt` | `dpt` | `[x]` |
| 995 | `P2` | `parler-tts/parler-tts-mini-v1` | `audio` | `audio.ar_codec_tts_music` | `parler_tts` | `[x]` |
| 996 | `P2` | `stabilityai/stable-audio-open-1.0` | `audio` | `audio.diffusion_latent_and_dit` | `audio.diffusion_latent_and_dit` | `[x]` |
| 997 | `P2` | `Wan-AI/Wan2.2-TI2V-5B` | `video` | `video.diffusion_dit_flow_generation` | `ti2v` | `[x]` |
| 998 | `P2` | `fixie-ai/ultravox-v0_5-llama-3_2-1b` | `multimodal` | `multimodal.audio_language_model` | `ultravox` | `[x]` |
| 999 | `P2` | `ibm-granite/granite-speech-3.3-2b` | `multimodal` | `multimodal.audio_language_model` | `granite_speech` | `[x]` |
| 1000 | `P2` | `stabilityai/stable-audio-open-small` | `audio` | `audio.diffusion_latent_and_dit` | `audio.diffusion_latent_and_dit` | `[x]` |
| 1001 | `P2` | `CohereLabs/cohere-transcribe-2.0-nano` | `audio` | `audio.conformer_transducer` | `cohere_asr_v2` | `[x]` |
| 1002 | `P2` | `jameslahm/yoloe` | `vision` | `vision.object_detection_set` | `vision.object_detection_set` | `[x]` |
| 1003 | `P2` | `m-a-p/YuE2-3B` | `audio` | `audio.diffusion_latent_and_dit` | `yue2` | `[x]` |
| 1004 | `P2` | `LiquidAI/LFM2-1.2B` | `text` | `text.causal_conv_hybrid` | `lfm2` | `[x]` |
| 1005 | `P2` | `suno/bark-small` | `audio` | `audio.ar_codec_tts_music` | `bark` | `[x]` |
| 1006 | `P2` | `stabilityai/stable-diffusion-3-medium-diffusers` | `vision` | `vision.diffusion_mmdit_flow_matching` | `StableDiffusion3Pipeline` | `[x]` |
| 1007 | `P2` | `gradium/phonon-40m-en` | `audio` | `audio.ar_codec_tts_music` | `gradium_phonon_tts` | `[x]` |
| 1008 | `P2` | `google/magenta-realtime-3` | `audio` | `audio.enhancement_separation` | `audio.enhancement_separation` | `[x]` |
| 1009 | `P2` | `hunyuanvideo-community/HunyuanVideo` | `video` | `video.diffusion_dit_flow_generation` | `HunyuanVideoPipeline` | `[x]` |
| 1010 | `P2` | `google/pix2struct-base` | `multimodal` | `multimodal.vision_encoder_decoder` | `pix2struct` | `[x]` |
| 1011 | `P2` | `google/gemma-3n-E4B-it` | `multimodal` | `multimodal.unified_any_to_any` | `gemma3n` | `[x]` |
| 1012 | `P2` | `THUDM/CogVideoX-2b` | `video` | `video.diffusion_dit_flow_generation` | `CogVideoXPipeline` | `[x]` |
| 1013 | `P2` | `zai-org/CogVideoX-2b` | `video` | `video.diffusion_dit_flow_generation` | `CogVideoXPipeline` | `[x]` |
| 1014 | `P2` | `suno/bark` | `audio` | `audio.ar_codec_tts_music` | `bark` | `[x]` |
| 1015 | `P2` | `TencentARC/PhotoMaker` | `vision` | `vision.diffusion_latent_unet` | `vision.diffusion_latent_unet` | `[x]` |
| 1016 | `P2` | `facebook/mms-tts-hin` | `audio` | `audio.ar_codec_tts_music` | `vits` | `[x]` |
| 1017 | `P2` | `ByteDance-Seed/BAGEL-7B-MoT` | `multimodal` | `multimodal.unified_any_to_any` | `bagel` | `[x]` |
| 1018 | `P2` | `vidore/colpali-v1.2` | `multimodal` | `multimodal.late_interaction_retrieval` | `multimodal.late_interaction_retrieval` | `[x]` |
| 1019 | `P2` | `meta-models/Muse-Spark-Open-816B-A42B` | `multimodal` | `multimodal.thinker_talker_omni` | `muse_spark` | `[x]` |
| 1020 | `P2` | `vidore/colpali-v1.3` | `multimodal` | `multimodal.late_interaction_retrieval` | `multimodal.late_interaction_retrieval` | `[x]` |
| 1021 | `P2` | `Salesforce/moirai-1.0-R-base` | `time_series` | `time_series.seq2seq_forecaster` | `time_series.seq2seq_forecaster` | `[x]` |
| 1022 | `P2` | `UsefulSensors/moonshine-base` | `audio` | `audio.asr_seq2seq` | `moonshine` | `[x]` |
| 1023 | `P2` | `THUDM/CogVideoX-5b` | `video` | `video.diffusion_dit_flow_generation` | `CogVideoXPipeline` | `[x]` |
| 1024 | `P2` | `zai-org/CogVideoX-5b` | `video` | `video.diffusion_dit_flow_generation` | `CogVideoXPipeline` | `[x]` |
| 1025 | `P2` | `lerobot/act_aloha_sim_transfer_cube_human` | `robotics_control` | `robotics_control.vla_robotics` | `robotics_control.vla_robotics` | `[x]` |
| 1026 | `P2` | `LiquidAI/LFM2.5-1.2B-Thinking` | `text` | `text.causal_conv_hybrid` | `lfm2` | `[x]` |
| 1027 | `P2` | `fishaudio/fish-speech-1.5` | `audio` | `audio.ar_codec_tts_music` | `dual_ar` | `[x]` |
| 1028 | `P2` | `facebook/musicgen-melody` | `audio` | `audio.diffusion_latent_and_dit` | `musicgen_melody` | `[x]` |
| 1029 | `P2` | `PixArt-alpha/PixArt-Sigma-XL-2-1024-MS` | `vision` | `vision.diffusion_class_dit` | `PixArtSigmaPipeline` | `[x]` |
| 1030 | `P2` | `fudan-generative-ai/hallo` | `video` | `video.diffusion_unet_temporal` | `video.diffusion_unet_temporal` | `[x]` |
| 1031 | `P2` | `stabilityai/stable-diffusion-x4-upscaler` | `vision` | `vision.diffusion_latent_unet` | `StableDiffusionUpscalePipeline` | `[x]` |
| 1032 | `P2` | `parler-tts/parler-tts-large-v1` | `audio` | `audio.ar_codec_tts_music` | `parler_tts` | `[x]` |
| 1033 | `P2` | `THUDM/CogVideoX-5b-I2V` | `video` | `video.diffusion_dit_flow_generation` | `CogVideoXImageToVideoPipeline` | `[x]` |
| 1034 | `P2` | `Salesforce/moirai-1.1-R-large` | `time_series` | `time_series.seq2seq_forecaster` | `time_series.seq2seq_forecaster` | `[x]` |
| 1035 | `P2` | `microsoft/layoutxlm-base` | `multimodal` | `multimodal.layout_aware_document` | `layoutlmv2` | `[x]` |
| 1036 | `P2` | `deepseek-ai/Janus-Pro-7B` | `multimodal` | `multimodal.unified_any_to_any` | `multi_modality` | `[x]` |
| 1037 | `P2` | `OmniGen2/OmniGen2` | `multimodal` | `multimodal.unified_any_to_any` | `OmniGen2Pipeline` | `[x]` |
| 1038 | `P2` | `ibm-granite/granite-speech-3.3-8b` | `multimodal` | `multimodal.audio_language_model` | `granite_speech` | `[x]` |
| 1039 | `P2` | `tencent/HunyuanImage-3.0` | `vision` | `vision.diffusion_mmdit_flow_matching` | `hunyuan_image_3_moe` | `[x]` |
| 1040 | `P2` | `sesame/csm-1b` | `audio` | `audio.ar_codec_tts_music` | `csm` | `[x]` |
| 1041 | `P2` | `damo-vilab/text-to-video-ms-1.7b` | `video` | `video.diffusion_dit_flow_generation` | `TextToVideoSDPipeline` | `[x]` |
| 1042 | `P2` | `google/ddpm-celebahq-256` | `vision` | `vision.diffusion_latent_unet` | `DDPMPipeline` | `[x]` |
| 1043 | `P2` | `Ultralytics/YOLOv5` | `vision` | `vision.object_detection_set` | `vision.object_detection_set` | `[x]` |
| 1044 | `P2` | `ACE-Music/ACE-Music-V1-Flash` | `audio` | `audio.diffusion_latent_and_dit` | `audio.diffusion_latent_and_dit` | `[x]` |
| 1045 | `P2` | `Salesforce/instructblip-vicuna-7b` | `multimodal` | `multimodal.qformer_bridge` | `instructblip` | `[x]` |
| 1046 | `P2` | `state-spaces/mamba-2.8b-hf` | `text` | `text.pure_ssm_mamba` | `mamba` | `[x]` |
| 1047 | `P2` | `declare-lab/TangoFlux` | `audio` | `audio.diffusion_latent_and_dit` | `tangoflux` | `[x]` |
| 1048 | `P2` | `PixArt-alpha/PixArt-XL-2-1024-MS` | `vision` | `vision.diffusion_class_dit` | `PixArtAlphaPipeline` | `[x]` |
| 1049 | `P2` | `fishaudio/openaudio-s1-mini` | `audio` | `audio.ar_codec_tts_music` | `dual_ar` | `[x]` |
| 1050 | `P2` | `TencentARC/t2i-adapter-canny-sdxl-1.0` | `vision` | `vision.diffusion_spatial_control_adapters` | `T2IAdapter` | `[x]` |
| 1051 | `P2` | `Skywork/SkyReels-V1-Hunyuan-T2V` | `video` | `video.diffusion_dit_flow_generation` | `HunyuanVideoTransformer3DModel` | `[x]` |
| 1052 | `P2` | `showlab/show-o` | `multimodal` | `multimodal.unified_any_to_any` | `Showo` | `[x]` |
| 1053 | `P2` | `stabilityai/stable-diffusion-3-medium` | `vision` | `vision.diffusion_latent_unet` | `vision.diffusion_latent_unet` | `[x]` |
| 1054 | `P2` | `Alpha-VLLM/Lumina-Image-2.0` | `vision` | `vision.diffusion_class_dit` | `Lumina2Pipeline` | `[x]` |
| 1055 | `P2` | `stabilityai/stable-diffusion-3.5-large-turbo` | `vision` | `vision.diffusion_mmdit_flow_matching` | `StableDiffusion3Pipeline` | `[x]` |
| 1056 | `P2` | `tencent/HunyuanVideo-1.5` | `video` | `video.diffusion_dit_flow_generation` | `HunyuanVideo_1_5_Pipeline` | `[x]` |
| 1057 | `P2` | `Salesforce/moirai-1.0-R-large` | `time_series` | `time_series.seq2seq_forecaster` | `time_series.seq2seq_forecaster` | `[x]` |
| 1058 | `P2` | `cerspense/zeroscope_v2_576w` | `video` | `video.diffusion_dit_flow_generation` | `TextToVideoSDPipeline` | `[x]` |
| 1059 | `P2` | `deepseek-ai/deepseek-vl-7b-chat` | `multimodal` | `multimodal.unified_any_to_any` | `multi_modality` | `[x]` |
| 1060 | `P2` | `fixie-ai/ultravox-v0_5-llama-3_1-8b` | `multimodal` | `multimodal.audio_language_model` | `ultravox` | `[x]` |
| 1061 | `P2` | `arcinstitute/evo2_7b` | `bio_omics` | `bio_omics.dna_genomic_language_model` | `bio_omics.dna_genomic_language_model` | `[x]` |
| 1062 | `P2` | `nvidia/Cosmos3-Super-Text2Image` | `multimodal` | `multimodal.thinker_talker_omni` | `cosmos3_omni` | `[x]` |
| 1063 | `P2` | `fal/AuraFlow-v0.3` | `vision` | `vision.diffusion_mmdit_flow_matching` | `AuraFlowPipeline` | `[x]` |
| 1064 | `P2` | `DeepFloyd/IF-I-XL-v1.0` | `vision` | `vision.diffusion_latent_unet` | `IFPipeline` | `[x]` |
| 1065 | `P2` | `nvidia/canary-1b` | `audio` | `audio.conformer_transducer` | `audio.conformer_transducer` | `[x]` |
| 1066 | `P2` | `HiDream-ai/HiDream-I1-Full` | `vision` | `vision.diffusion_mmdit_flow_matching` | `HiDreamImagePipeline` | `[x]` |
| 1067 | `P2` | `Kwai-Kolors/Kolors-diffusers` | `vision` | `vision.diffusion_latent_unet` | `KolorsPipeline` | `[x]` |
| 1068 | `P2` | `ali-vilab/i2vgen-xl` | `video` | `video.diffusion_dit_flow_generation` | `I2VGenXLPipeline` | `[x]` |
| 1069 | `P2` | `fal/AuraFlow` | `vision` | `vision.diffusion_mmdit_flow_matching` | `AuraFlowPipeline` | `[x]` |
| 1070 | `P2` | `SteelmanLabs/Dexter-1-0.8B` | `robotics_control` | `robotics_control.vla_robotics` | `robotics_control.vla_robotics` | `[x]` |
| 1071 | `P2` | `riffusion/riffusion-model-v1` | `audio` | `audio.diffusion_latent_and_dit` | `tangoflux` | `[x]` |
| 1072 | `P2` | `CompVis/ldm-text2im-large-256` | `vision` | `vision.diffusion_latent_unet` | `LDMTextToImagePipeline` | `[x]` |
| 1073 | `P2` | `Efficient-Large-Model/Sana_1600M_1024px` | `vision` | `vision.diffusion_linear_attention_dit` | `vision.diffusion_linear_attention_dit` | `[x]` |
| 1074 | `P2` | `rail-berkeley/octo-base-1.5` | `robotics_control` | `robotics_control.vla_robotics` | `robotics_control.vla_robotics` | `[x]` |
| 1075 | `P2` | `hpcai-tech/OpenSora-STDiT-v3` | `video` | `video.diffusion_dit_flow_generation` | `stdit3` | `[x]` |
| 1076 | `P2` | `lerobot/pi0` | `robotics_control` | `robotics_control.vla_robotics` | `robotics_control.vla_robotics` | `[x]` |
| 1077 | `P2` | `google/timesfm-1.0-200m` | `time_series` | `time_series.seq2seq_forecaster` | `time_series.seq2seq_forecaster` | `[x]` |
| 1078 | `P2` | `jameslahm/yolov10x` | `vision` | `vision.object_detection_set` | `vision.object_detection_set` | `[x]` |
| 1079 | `P2` | `rhymes-ai/Allegro` | `video` | `video.diffusion_dit_flow_generation` | `AllegroPipeline` | `[x]` |
| 1080 | `P2` | `Tencent-Hunyuan/HunyuanDiT-Diffusers` | `vision` | `vision.diffusion_class_dit` | `HunyuanDiTPipeline` | `[x]` |
| 1081 | `P2` | `TencentARC/t2iadapter_canny_sd14v1` | `vision` | `vision.diffusion_spatial_control_adapters` | `T2IAdapter` | `[x]` |
| 1082 | `P2` | `stepfun-ai/stepvideo-t2v` | `video` | `video.diffusion_dit_flow_generation` | `StepVideoPipeline` | `[x]` |
| 1083 | `P2` | `nyu-visionx/cambrian-8b` | `multimodal` | `multimodal.multi_vision_backbone` | `cambrian_llama` | `[x]` |
| 1084 | `P2` | `espnet/owsm_v3.1_ebf` | `audio` | `audio.conformer_transducer` | `audio.conformer_transducer` | `[x]` |
| 1085 | `P2` | `declare-lab/tango2` | `audio` | `audio.diffusion_latent_and_dit` | `audio.diffusion_latent_and_dit` | `[x]` |
| 1086 | `P2` | `wondervictor/YOLO-World` | `vision` | `vision.object_detection_set` | `vision.object_detection_set` | `[x]` |
| 1087 | `P2` | `BadToBest/EchoMimic` | `video` | `video.diffusion_unet_temporal` | `video.diffusion_unet_temporal` | `[x]` |
| 1088 | `P2` | `Alpha-VLLM/Lumina-Next-SFT` | `vision` | `vision.diffusion_class_dit` | `vision.diffusion_class_dit` | `[x]` |
| 1089 | `P2` | `Efficient-Large-Model/Sana_1600M_1024px_diffusers` | `vision` | `vision.diffusion_linear_attention_dit` | `SanaPipeline` | `[x]` |
| 1090 | `P2` | `facebook/jasco-chords-drums-400M` | `audio` | `audio.diffusion_latent_and_dit` | `audio.diffusion_latent_and_dit` | `[x]` |
| 1091 | `P2` | `fudan-generative-ai/hallo2` | `video` | `video.diffusion_unet_temporal` | `video.diffusion_unet_temporal` | `[x]` |
| 1092 | `P2` | `guozinan/PuLID` | `vision` | `vision.diffusion_latent_unet` | `vision.diffusion_latent_unet` | `[x]` |
| 1093 | `P2` | `h94/IP-Adapter` | `vision` | `vision.diffusion_latent_unet` | `vision.diffusion_latent_unet` | `[x]` |
| 1094 | `P2` | `hkchengrex/MMAudio` | `audio` | `audio.diffusion_latent_and_dit` | `audio.diffusion_latent_and_dit` | `[x]` |
| 1095 | `P2` | `kyutai/stt-2.6b-en` | `audio` | `audio.conversational_speech_ar` | `stt` | `[x]` |
| 1096 | `P2` | `lllyasviel/ControlNet` | `vision` | `vision.diffusion_latent_unet` | `vision.diffusion_latent_unet` | `[x]` |
| 1097 | `P2` | `lllyasviel/ic-light` | `vision` | `vision.diffusion_latent_unet` | `vision.diffusion_latent_unet` | `[x]` |
| 1098 | `P2` | `lodestones/Chroma` | `vision` | `vision.diffusion_mmdit_flow_matching` | `ChromaPipeline` | `[x]` |
| 1099 | `P2` | `openflamingo/OpenFlamingo-9B-vitl-mpt7b` | `multimodal` | `multimodal.perceiver_resampler` | `multimodal.perceiver_resampler` | `[x]` |
| 1100 | `P2` | `physical-intelligence/fast` | `robotics_control` | `robotics_control.vla_robotics` | `robotics_control.vla_robotics` | `[x]` |
| 1101 | `P2` | `time-series-foundation-models/Lag-Llama` | `time_series` | `time_series.seq2seq_forecaster` | `time_series.seq2seq_forecaster` | `[x]` |
| 1102 | `P2` | `TMElyralab/MuseTalk` | `video` | `video.diffusion_unet_temporal` | `video.diffusion_unet_temporal` | `[x]` |
| 1103 | `P2` | `VideoCrafter/VideoCrafter2` | `video` | `video.diffusion_unet_temporal` | `video.diffusion_unet_temporal` | `[x]` |
| 1104 | `P2` | `VITA-MLLM/Freeze-Omni` | `multimodal` | `multimodal.audio_language_model` | `multimodal.audio_language_model` | `[x]` |
| 1105 | `P3` | `MCG-NJU/videomae-base` | `video` | `video.masked_video_pretraining` | `videomae` | `[x]` |
| 1106 | `P3` | `google/tabfm-1.0.0-pytorch` | `tabular` | `tabular.row_column_pfn` | `tabfm` | `[x]` |
| 1107 | `P3` | `ibm-esa-geospatial/TerraMind-1.0-base` | `geospatial` | `geospatial.geospatial_foundation_model` | `geospatial.geospatial_foundation_model` | `[x]` |
| 1108 | `P3` | `EleutherAI/enformer-official-rough` | `bio_omics` | `bio_omics.dna_genomic_language_model` | `enformer` | `[x]` |
| 1109 | `P3` | `mistralai/Mamba-Codestral-7B-v0.1` | `text` | `text.pure_ssm_mamba` | `mamba2` | `[x]` |
| 1110 | `P3` | `facebook/ijepa_vith14_1k` | `world_models` | `world_models.joint_embedding_predictive` | `ijepa` | `[x]` |
| 1111 | `P3` | `VAST-AI/TripoSG` | `spatial_3d` | `spatial_3d.3d_shape_generation` | `TripoSGPipeline` | `[x]` |
| 1112 | `P3` | `stabilityai/stable-cascade` | `vision` | `vision.diffusion_prior_cascade_unclip` | `StableCascadeDecoderPipeline` | `[x]` |
| 1113 | `P3` | `ibm-nasa-geospatial/Prithvi-EO-2.0-300M` | `geospatial` | `geospatial.geospatial_foundation_model` | `geospatial.geospatial_foundation_model` | `[x]` |
| 1114 | `P3` | `SenseTime/deformable-detr` | `vision` | `vision.object_detection_set` | `deformable_detr` | `[x]` |
| 1115 | `P3` | `sudo-ai/zero123plus-v1.2` | `spatial_3d` | `spatial_3d.3d_shape_generation` | `Zero123PlusPipeline` | `[x]` |
| 1116 | `P3` | `caidas/swin2SR-classical-sr-x2-64` | `vision` | `vision.super_resolution` | `swin2sr` | `[x]` |
| 1117 | `P3` | `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` | `text` | `text.looped_recurrent_depth` | `dory` | `[x]` |
| 1118 | `P3` | `Zyphra/Zamba2-7B-instruct` | `text` | `text.hybrid_ssm_transformer` | `zamba2` | `[x]` |
| 1119 | `P3` | `cvssp/audioldm2` | `audio` | `audio.diffusion_latent_and_dit` | `AudioLDM2Pipeline` | `[x]` |
| 1120 | `P3` | `ByteDance/Ouro-2.6B-Thinking` | `text` | `text.looped_recurrent_depth` | `ouro` | `[x]` |
| 1121 | `P3` | `BlinkDL/rwkv-7-world` | `text` | `text.linear_rnn_xlstm` | `text.linear_rnn_xlstm` | `[x]` |
| 1122 | `P3` | `microsoft/beit-base-patch16-224-pt22k-ft22k` | `vision` | `vision.masked_image_reconstruction` | `beit` | `[x]` |
| 1123 | `P3` | `OpenMOSS-Team/MOSS-SoundEffect-v2.0` | `audio` | `audio.diffusion_latent_and_dit` | `MossSoundEffectPipeline` | `[x]` |
| 1124 | `P3` | `facebook/timesformer-base-finetuned-k400` | `video` | `video.factorized_spatiotemporal_transformer` | `timesformer` | `[x]` |
| 1125 | `P3` | `adept/fuyu-8b` | `multimodal` | `multimodal.encoder_free_vlm` | `fuyu` | `[x]` |
| 1126 | `P3` | `tiiuae/Falcon-H1-7B-Instruct` | `text` | `text.hybrid_ssm_transformer` | `falcon_h1` | `[x]` |
| 1127 | `P3` | `microsoft/bitnet-b1.58-2B-4T` | `text` | `text.causal_ternary_bitnet` | `bitnet` | `[x]` |
| 1128 | `P3` | `InstaDeepAI/nucleotide-transformer-v2-500m-multi-species` | `bio_omics` | `bio_omics.protein_language_model` | `EsmForMaskedLM` | `[x]` |
| 1129 | `P3` | `microsoft/beit-base-patch16-224` | `vision` | `vision.masked_image_reconstruction` | `beit` | `[x]` |
| 1130 | `P3` | `google/reformer-crime-and-punishment` | `text` | `text.efficient_attention_encoder` | `reformer` | `[x]` |
| 1131 | `P3` | `ibm-nasa-geospatial/Prithvi-EO-2.0-600M` | `geospatial` | `geospatial.geospatial_foundation_model` | `geospatial.geospatial_foundation_model` | `[x]` |
| 1132 | `P3` | `microsoft/kosmos-2-patch14-224` | `multimodal` | `multimodal.fusion_encoder_vl` | `kosmos-2` | `[x]` |
| 1133 | `P3` | `prs-eth/marigold-depth-v1-1` | `vision` | `vision.depth_estimation_and_dpt` | `MarigoldDepthPipeline` | `[x]` |
| 1134 | `P3` | `prs-eth/marigold-depth-v1-0` | `vision` | `vision.depth_estimation_and_dpt` | `MarigoldDepthPipeline` | `[x]` |
| 1135 | `P3` | `MiniMaxAI/MiniMax-Music3` | `audio` | `audio.diffusion_latent_and_dit` | `minimax_music3` | `[x]` |
| 1136 | `P3` | `microsoft/BiomedParse` | `medical` | `medical.medical_segmentation` | `medical.medical_segmentation` | `[x]` |
| 1137 | `P3` | `ai21labs/Jamba-v0.1` | `text` | `text.hybrid_ssm_transformer` | `jamba` | `[x]` |
| 1138 | `P3` | `google/recurrentgemma-2b-it` | `text` | `text.linear_rnn_xlstm` | `recurrent_gemma` | `[x]` |
| 1139 | `P3` | `inclusionAI/Ling-2.6-1T` | `text` | `text.hybrid_ssm_transformer` | `bailing_hybrid` | `[x]` |
| 1140 | `P3` | `togethercomputer/evo-1-131k-base` | `text` | `text.hybrid_ssm_transformer` | `stripedhyena` | `[x]` |
| 1141 | `P3` | `NX-AI/xLSTM-7b` | `text` | `text.linear_rnn_xlstm` | `xlstm` | `[x]` |
| 1142 | `P3` | `state-spaces/mamba2-2.7b` | `text` | `text.pure_ssm_mamba` | `text.pure_ssm_mamba` | `[x]` |
| 1143 | `P3` | `ibm-nasa-geospatial/Prithvi-EO-1.0-100M` | `geospatial` | `geospatial.geospatial_foundation_model` | `geospatial.geospatial_foundation_model` | `[x]` |
| 1144 | `P3` | `fdtn-ai/antares-1b` | `text` | `text.hybrid_ssm_transformer` | `granitemoehybrid` | `[x]` |
| 1145 | `P3` | `RWKV/v6-Finch-7B-HF` | `text` | `text.linear_rnn_xlstm` | `rwkv6` | `[x]` |
| 1146 | `P3` | `inclusionAI/Ling-2.5-1T` | `text` | `text.hybrid_ssm_transformer` | `bailing_hybrid` | `[x]` |
| 1147 | `P3` | `togethercomputer/StripedHyena-Nous-7B` | `text` | `text.hybrid_ssm_transformer` | `stripedhyena` | `[x]` |
| 1148 | `P3` | `ai21labs/AI21-Jamba-1.5-Mini` | `text` | `text.hybrid_ssm_transformer` | `jamba` | `[x]` |
| 1149 | `P3` | `google/recurrentgemma-9b-it` | `text` | `text.linear_rnn_xlstm` | `recurrent_gemma` | `[x]` |
| 1150 | `P3` | `ai21labs/AI21-Jamba-1.5-Large` | `text` | `text.hybrid_ssm_transformer` | `jamba` | `[x]` |
| 1151 | `P3` | `ai-forever/Real-ESRGAN` | `vision` | `vision.super_resolution` | `vision.super_resolution` | `[x]` |
| 1152 | `P3` | `An-619/FastSAM` | `vision` | `vision.promptable_segmentation` | `vision.promptable_segmentation` | `[x]` |
| 1153 | `P3` | `dhkim2810/MobileSAM` | `vision` | `vision.promptable_segmentation` | `vision.promptable_segmentation` | `[x]` |
| 1154 | `P3` | `Kijai/SUPIR_pruned` | `vision` | `vision.super_resolution` | `vision.super_resolution` | `[x]` |
| 1155 | `P3` | `MONAI/maisi_ct_generative` | `medical` | `medical.medical_segmentation` | `medical.medical_segmentation` | `[x]` |
| 1156 | `P3` | `MONAI/vista3d` | `medical` | `medical.medical_segmentation` | `medical.medical_segmentation` | `[x]` |
| 1157 | `P3` | `OpenGVLab/InternVideo2-Stage2_1B-224p-f4` | `video` | `video.joint_spatiotemporal_transformer` | `video.joint_spatiotemporal_transformer` | `[x]` |
| 1158 | `P3` | `xdecoder/SEEM` | `vision` | `vision.dense_segmentation` | `vision.dense_segmentation` | `[x]` |
| 1159 | `P3` | `yunyangx/EfficientSAM` | `vision` | `vision.promptable_segmentation` | `vision.promptable_segmentation` | `[x]` |
| 1160 | `P3` | `yzd-v/DWPose` | `vision` | `vision.pose_keypoint` | `vision.pose_keypoint` | `[x]` |
| 1161 | `P4` | `openai/shap-e` | `spatial_3d` | `spatial_3d.3d_shape_generation` | `ShapEPipeline` | `[x]` |
| 1162 | `P4` | `microsoft/OmniParser-v2.0` | `audio` | `audio.speech_emotion_prosody` | `audio.speech_emotion_prosody` | `[x]` |
| 1163 | `P4` | `EvolutionaryScale/esmc-300m-2024-12` | `bio_omics` | `bio_omics.protein_language_model` | `bio_omics.protein_language_model` | `[x]` |
| 1164 | `P4` | `xai-org/grok-2` | `multimodal` | `multimodal.image_prefix_captioner` | `git` | `[x]` |
| 1165 | `P4` | `ibm-granite/granite-timeseries-patchtst` | `time_series` | `time_series.patch_transformer_forecaster` | `patchtst` | `[x]` |
| 1166 | `P4` | `biohub/esm3-sm-open-v1` | `bio_omics` | `bio_omics.protein_language_model` | `bio_omics.protein_language_model` | `[x]` |
| 1167 | `P4` | `EvolutionaryScale/esm3-sm-open-v1` | `bio_omics` | `bio_omics.protein_language_model` | `bio_omics.protein_language_model` | `[x]` |
| 1168 | `P4` | `cvssp/audioldm-s-full-v2` | `audio` | `audio.diffusion_latent_and_dit` | `AudioLDMPipeline` | `[x]` |
| 1169 | `P4` | `nvidia/GR00T-N1.5-3B` | `robotics_control` | `robotics_control.vla_robotics` | `gr00t_n1_5` | `[x]` |
| 1170 | `P4` | `Yiwen-ntu/MeshAnythingV2` | `spatial_3d` | `spatial_3d.3d_shape_generation` | `shape_opt` | `[x]` |
| 1171 | `P4` | `LongSafari/hyenadna-large-1m-seqlen-hf` | `bio_omics` | `bio_omics.dna_genomic_language_model` | `hyenadna` | `[x]` |
| 1172 | `P4` | `StanfordAIMI/CheXagent-8b` | `medical` | `medical.radiology_vision_language` | `chexagent` | `[x]` |
| 1173 | `P4` | `flamehaze1115/wonder3d-v1.0` | `spatial_3d` | `spatial_3d.3d_shape_generation` | `MVDiffusionImagePipeline` | `[x]` |
| 1174 | `P4` | `ashawkey/zero123-xl-diffusers` | `spatial_3d` | `spatial_3d.3d_shape_generation` | `Zero123Pipeline` | `[x]` |
| 1175 | `P4` | `kandinsky-community/kandinsky-2-2-decoder` | `vision` | `vision.diffusion_prior_cascade_unclip` | `KandinskyV22Pipeline` | `[x]` |
| 1176 | `P4` | `EvolutionaryScale/esmc-600m-2024-12` | `bio_omics` | `bio_omics.protein_language_model` | `bio_omics.protein_language_model` | `[x]` |
| 1177 | `P4` | `hugohrban/progen2-large` | `bio_omics` | `bio_omics.protein_language_model` | `progen` | `[x]` |
| 1178 | `P4` | `edbeeching/decision-transformer-gym-hopper-medium` | `robotics_control` | `robotics_control.offline_rl_policy` | `decision_transformer` | `[x]` |
| 1179 | `P4` | `LongSafari/hyenadna-medium-160k-seqlen-hf` | `bio_omics` | `bio_omics.dna_genomic_language_model` | `hyenadna` | `[x]` |
| 1180 | `P4` | `nvidia/GR00T-N1-2B` | `robotics_control` | `robotics_control.vla_robotics` | `gr00t_n1` | `[x]` |
| 1181 | `P4` | `cvssp/audioldm-m-full` | `audio` | `audio.diffusion_latent_and_dit` | `AudioLDMPipeline` | `[x]` |
| 1182 | `P4` | `kandinsky-community/kandinsky-3` | `vision` | `vision.diffusion_prior_cascade_unclip` | `Kandinsky3Pipeline` | `[x]` |
| 1183 | `P4` | `ASLP-lab/DiffRhythm-base` | `audio` | `audio.diffusion_latent_and_dit` | `diffrhythm` | `[x]` |
| 1184 | `P4` | `ASLP-lab/DiffRhythm-full` | `audio` | `audio.diffusion_latent_and_dit` | `diffrhythm` | `[x]` |
| 1185 | `P4` | `warp-ai/wuerstchen` | `vision` | `vision.diffusion_prior_cascade_unclip` | `WuerstchenDecoderPipeline` | `[x]` |
| 1186 | `P4` | `openai/diffusers-ct_imagenet64` | `vision` | `vision.diffusion_consistency_distilled` | `ConsistencyModelPipeline` | `[x]` |
| 1187 | `P4` | `ACE-Step/ACE-Step-v1-3.5B` | `audio` | `audio.diffusion_latent_and_dit` | `ACEStepTransformer2DModel` | `[x]` |
| 1188 | `P5` | `made-with-clay/Clay` | `geospatial` | `geospatial.geospatial_foundation_model` | `geovit+dofa` | `[x]` |
| 1189 | `P5` | `Etched/oasis-500m` | `world_models` | `world_models.video_diffusion_dynamics` | `world_models.video_diffusion_dynamics` | `[x]` |
| 1190 | `P5` | `VAST-AI/DetailGen3D` | `spatial_3d` | `spatial_3d.3d_shape_generation` | `DetailGen3DPipeline` | `[x]` |
| 1191 | `P5` | `facebook/UMA` | `science_physics` | `science_physics.graph_neural_operator` | `science_physics.graph_neural_operator` | `[x]` |
| 1192 | `P5` | `pengHTYX/MacLab-Era3D-512-6view` | `spatial_3d` | `spatial_3d.3d_shape_generation` | `StableUnCLIPImg2ImgPipeline` | `[x]` |
| 1193 | `P5` | `ashawkey/LGM` | `spatial_3d` | `spatial_3d.3d_shape_generation` | `spatial_3d.gaussian_splatting` | `[x]` |
| 1194 | `P5` | `boltz-community/boltz-1` | `bio_omics` | `bio_omics.protein_structure_prediction` | `bio_omics.protein_structure_prediction` | `[x]` |
| 1195 | `P5` | `boltz-community/boltz-2` | `bio_omics` | `bio_omics.protein_structure_prediction` | `bio_omics.protein_structure_prediction` | `[x]` |
| 1196 | `P5` | `chaidiscovery/chai-1` | `bio_omics` | `bio_omics.protein_structure_prediction` | `bio_omics.protein_structure_prediction` | `[x]` |
| 1197 | `P5` | `facebook/OMol25` | `science_physics` | `science_physics.graph_neural_operator` | `science_physics.graph_neural_operator` | `[x]` |
| 1198 | `P5` | `lion-ai/MedImageInsights` | `medical` | `medical.radiology_vision_language` | `medical.radiology_vision_language` | `[x]` |
| 1199 | `P5` | `microsoft/aurora` | `science_physics` | `science_physics.weather_climate_model` | `science_physics.weather_climate_model` | `[x]` |
| 1200 | `P5` | `microsoft/mattergen` | `science_physics` | `science_physics.graph_neural_operator` | `science_physics.graph_neural_operator` | `[x]` |
| 1201 | `P5` | `Plachta/Seed-VC` | `audio` | `audio.voice_conversion` | `audio.voice_conversion` | `[x]` |
| 1202 | `P5` | `tungnd/climax` | `science_physics` | `science_physics.weather_climate_model` | `science_physics.weather_climate_model` | `[x]` |
| 1203 | `P5` | `wanglab/ecg-fm` | `biosignal` | `biosignal.ecg_encoder` | `biosignal.ecg_encoder` | `[x]` |
