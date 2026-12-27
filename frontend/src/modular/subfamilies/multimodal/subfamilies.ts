import type { SubfamilyCatalogEntry } from '../../../engine/domains/types'

export const SUBFAMILIES = [
  {
    "id": "multimodal.token_fusion_mlp",
    "domainFamily": "multimodal",
    "title": "Token-Concat MLP VLM (LLaVA / PaliGemma / Gemma 3)",
    "priority": "P1",
    "status": "verified_native",
    "usesNativeTransformerRenderer": true,
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.causal_next_token"
    ],
    "modelTypes": [
      "llava",
      "llava_next",
      "paligemma",
      "gemma3",
      "smolvlm",
      "aya_vision",
      "cohere2_vision",
      "granite4_vision",
      "granite_docling",
      "shieldgemma2",
      "vipllava",
      "llava_next_video",
      "llava_onevision1_5"
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "multimodal.spatial_merger_vlm",
    "domainFamily": "multimodal",
    "title": "Spatial-Merger / Pixel-Unshuffle VLM",
    "priority": "P1",
    "status": "verified_native",
    "usesNativeTransformerRenderer": true,
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.causal_next_token"
    ],
    "modelTypes": [
      "qwen2_vl",
      "qwen2_5_vl",
      "qwen3_vl",
      "qwen3_vl_moe",
      "qwen4_moe",
      "mistral3",
      "internvl_chat",
      "internvl",
      "aria",
      "deepseek_vl",
      "fast_vlm",
      "glm4v",
      "glm4v_moe",
      "glm46v",
      "glm_ocr",
      "hunyuan_vl",
      "hy_v4_vl",
      "hyperclovax_vision_v2",
      "kimi_k25",
      "lfm2_vl",
      "lfm3_vl",
      "minicpmv4_6",
      "minicpmv4_7",
      "minimax_m3_vl",
      "molmo2",
      "molmo3",
      "ovis2",
      "ovis2_5",
      "paddleocr_vl",
      "perception_lm",
      "qianfan_ocr",
      "step3p5_vision",
      "step3p7",
      "video_llama_3",
      "ernie4_5_vl_moe",
      "exaone4_5",
      "glm5_next",
      "molmo",
      "idefics3",
      "idefics2",
      "llava_qwen2",
      "llava_llama",
      "llava_onevision",
      "phi3_v",
      "minicpmv",
      "kimi_vl",
      "monkey",
      "mplugowl3",
      "mobilevlm",
      "moondream1",
      "dots_ocr",
      "got",
      "step3p5v",
      "opencua",
      "otter",
      "video_llava",
      "pixtral",
      "inkling_mm_model",
      "qwen_vl"
    ],
    "repoKeywords": [
      "pixtral-12b",
      "pixtral-large",
      "jina-embeddings-v4",
      "fastvlm",
      "qwen-vl"
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "multimodal.cross_attention_vlm",
    "domainFamily": "multimodal",
    "title": "Gated Cross-Attention VLM (Mllama / Flamingo)",
    "priority": "P1",
    "status": "verified_native",
    "usesNativeTransformerRenderer": true,
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.causal_next_token"
    ],
    "modelTypes": [
      "mllama",
      "flamingo",
      "idefics"
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "multimodal.dual_contrastive",
    "domainFamily": "multimodal",
    "title": "Symmetric Dual-Tower Contrastive Encoder (CLIP / SigLIP / CLAP)",
    "priority": "P1",
    "status": "declarative_preview",
    "compatibilityAliases": [
      "multimodal.cross_modal_retrieval",
      "audio.audio_text_dual_encoder"
    ],
    "trainingObjectives": [
      "objective.contrastive_alignment"
    ],
    "taskHeads": [
      "head.embedding_pooling"
    ],
    "modelTypes": [
      "clap",
      "align",
      "open_clip",
      "metaclip",
      "imagebind",
      "clip_dual",
      "siglip_dual",
      "clip"
    ],
    "architectures": [
      "ClapModel",
      "AlignModel",
      "ImageBindModel"
    ],
    "stages": [
      {
        "id": "dual_vis_stem",
        "label": "Vision Patch Conv & Spatial Pos Embed (ViT)",
        "badge": "VISION STEM",
        "opKind": "embed",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, N_patches, D_v]",
        "formula": "Z_v0 = ConvPatch(I) + PosEmbed_2D",
        "summary": "Splits RGB images into non-overlapping Conv2d patches and injects 2D spatial embeddings before visual encoding.",
        "subModules": [
          "Patch Conv2d",
          "CLS + 2D Pos",
          "Pre-Norm"
        ],
        "tensorPatterns": [
          "vision_model\\.embeddings",
          "visual\\.conv1"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "dual_vis_enc",
        "label": "Vision Transformer Dual-Tower Stack",
        "badge": "VISION VIT",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_patches, D_v]",
        "formula": "v_emb = Pool(ViT_L(Z_v0))",
        "summary": "L bidirectional ViT self-attention + MLP layers refine global visual semantics into a pooled visual feature.",
        "subModules": [
          "Bidirectional MHSA",
          "ViT MLP",
          "Post-LN / MAP Pool"
        ],
        "tensorPatterns": [
          "vision_model\\.encoder",
          "visual\\.transformer"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 24,
        "edgesFrom": [
          "dual_vis_stem"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "dual_txt_enc",
        "label": "Paired Text Transformer Encoder Tower",
        "badge": "TEXT TOWER",
        "opKind": "attention",
        "componentKind": "clip_text_encoder",
        "shapeExpr": "[B, L_txt, D_t]",
        "formula": "t_emb = Proj(TextEnc(tokens))",
        "summary": "Causal or bidirectional text transformer encodes captions or class prompts and extracts EOS / CLS semantic embeddings.",
        "subModules": [
          "Text Token + Pos",
          "Text Self-Attn",
          "Pooled Text Projection"
        ],
        "tensorPatterns": [
          "text_model",
          "transformer"
        ],
        "previewKind": "causal",
        "column": "right",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 12,
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "dual_sim",
        "label": "L2 Normalization & InfoNCE / Sigmoid Similarity Head",
        "badge": "INFONCE HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, B]",
        "formula": "logits = exp(t) * (v_hat @ t_hat^T) + bias",
        "summary": "L2-normalizes both modality vectors into a shared hypersphere and evaluates cosine contrastive logits with temperature tau.",
        "subModules": [
          "L2 Modality Proj",
          "Cosine Matrix",
          "InfoNCE / Sigmoid Loss"
        ],
        "tensorPatterns": [
          "visual_projection",
          "text_projection",
          "logit_scale"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "dual_vis_enc",
          "dual_txt_enc"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "libraryNames": [
      "open_clip"
    ],
    "repoKeywords": [
      "metaclip",
      "biomedclip",
      "clip-vit",
      "siglip",
      "jina-clip"
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "multimodal.early_fusion_moe_vlm",
    "domainFamily": "multimodal",
    "title": "Early-Fusion Chunked-Attention MoE VLM (Llama 4)",
    "priority": "P1",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.causal_next_token"
    ],
    "modelTypes": [
      "llama4"
    ],
    "architectures": [
      "Llama4ForConditionalGeneration"
    ],
    "configKeys": [
      "interleave_moe_layer_step",
      "attention_chunk_size"
    ],
    "stages": [
      {
        "id": "l4_vis_stem",
        "label": "MetaCLIP Native ViT & Pixel-Shuffle Vision Projector",
        "badge": "VISION + SHUFFLE",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, N_img/4, D]",
        "formula": "V_tok = MLP(PixelShuffle_2x2(MetaCLIP(Image)))",
        "summary": "Encodes image tiles with MetaCLIP ViT and compresses 2x2 patch neighborhoods into unified model dimension D.",
        "subModules": [
          "MetaCLIP Patch",
          "2x2 Pixel Shuffle",
          "Vision Linear Align"
        ],
        "tensorPatterns": [
          "vision_model",
          "multi_modal_projector"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "l4_tok_embed",
        "label": "Unified Text + Early-Fusion Image Token Stream",
        "badge": "EARLY FUSION",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, S_vis+txt, D]",
        "formula": "H_0 = Interleave([TextTok, V_tok])",
        "summary": "Interleaves compressed visual tokens alongside text BPE tokens prior to layer-0 decoder entry.",
        "subModules": [
          "Vocab Embed",
          "Modality Interleave",
          "Chunk Boundaries"
        ],
        "tensorPatterns": [
          "embed_tokens",
          "language_model"
        ],
        "previewKind": "causal",
        "column": "right",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "l4_attn",
        "label": "Chunked Local + NoPE Global Attention Blocks (iRoPE)",
        "badge": "IROPE ATTN",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, S, D]",
        "formula": "H_attn = iRoPE_ChunkedGQA(QKNorm(H))",
        "summary": "Alternates 8K-chunked RoPE local attention layers with un-rotated NoPE global layers for extreme multi-million context.",
        "subModules": [
          "Chunked RoPE Attn",
          "Global NoPE Attn",
          "QK-Norm + GQA"
        ],
        "tensorPatterns": [
          "self_attn",
          "qk_norm"
        ],
        "previewKind": "causal",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 48,
        "edgesFrom": [
          "l4_vis_stem",
          "l4_tok_embed"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "l4_moe",
        "label": "Sparse Routed + Always-On Shared Expert MoE FFN",
        "badge": "SPARSE + SHARED MOE",
        "opKind": "moe",
        "componentKind": "moe_router",
        "shapeExpr": "[B, S, D]",
        "formula": "y = x + SharedExpert(x) + TopK(Router(x)) * Experts(x)",
        "summary": "Routes each visual and text token dynamically across sparse SwiGLU experts plus a dedicated always-active shared expert.",
        "subModules": [
          "Top-K Router",
          "Routed Experts",
          "Shared Dense Expert"
        ],
        "tensorPatterns": [
          "feed_forward\\.router",
          "feed_forward\\.experts",
          "shared_expert"
        ],
        "previewKind": "causal",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 48,
        "edgesFrom": [
          "l4_attn"
        ],
        "dimExpr": "N_experts experts (top-K_active), D_enc"
      },
      {
        "id": "l4_head",
        "label": "Causal Multimodal LM Output Head",
        "badge": "LM HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, S, V]",
        "formula": "logits = RMSNorm(H) * W_lm^T",
        "summary": "Predicts next multimodal text tokens conditioned natively on fused image and text representations.",
        "subModules": [
          "Final RMSNorm",
          "Vocab Logits",
          "Token Sample"
        ],
        "tensorPatterns": [
          "lm_head",
          "norm"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "l4_moe"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "multimodal.vision_encoder_decoder",
    "domainFamily": "multimodal",
    "title": "Vision-to-Seq2Seq Encoder-Decoder (Florence-2 / Donut / TrOCR)",
    "priority": "P2",
    "status": "verified_native",
    "usesNativeTransformerRenderer": true,
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "modelTypes": [
      "florence2",
      "vision-encoder-decoder",
      "donut",
      "trocr",
      "nougat",
      "pix2struct",
      "got_ocr2"
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "multimodal.audio_language_model",
    "domainFamily": "multimodal",
    "title": "Audio-Language Model (Qwen-Audio / Voxtral / Phi-4-MM)",
    "priority": "P2",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.causal_next_token"
    ],
    "modelTypes": [
      "qwen2_audio",
      "voxtral",
      "granite_speech",
      "audioflamingo3",
      "musicflamingo",
      "phi4_multimodal",
      "kyutai_speech_to_text",
      "glmasr",
      "qwen3_asr",
      "ultravox",
      "phi4mm"
    ],
    "architectures": [
      "Qwen2AudioForConditionalGeneration",
      "VoxtralForConditionalGeneration",
      "GraniteSpeechForConditionalGeneration"
    ],
    "stages": [
      {
        "id": "alm_front",
        "label": "Audio Waveform STFT & Log-Mel Spectrogram Stem",
        "badge": "MEL STEM",
        "opKind": "spectral",
        "componentKind": "audio_frontend",
        "shapeExpr": "[B, 80, T_mel]",
        "formula": "M = Conv1d_x2(LogMel(STFT(audio)))",
        "summary": "Transforms raw speech/sound waveforms into 80/128-bin Log-Mel spectrograms and 2x-strided Conv1d embeddings.",
        "subModules": [
          "Hann STFT",
          "Log-Mel Filterbank",
          "2x Strided Conv1d"
        ],
        "tensorPatterns": [
          "audio_tower\\.conv1",
          "audio_tower\\.conv2"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "alm_aenc",
        "label": "Whisper / Conformer Bidirectional Audio Encoder",
        "badge": "AUDIO ENCODER",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, T_enc, D_a]",
        "formula": "Z_aud = AudioEnc_L(M + Pos)",
        "summary": "Full-attention acoustic encoder builds rich prosodic, phonetic, and environmental audio representations.",
        "subModules": [
          "Acoustic Self-Attn",
          "Audio FFN",
          "Temporal Pooling"
        ],
        "tensorPatterns": [
          "audio_tower\\.layers",
          "multi_modal_projector"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 32,
        "edgesFrom": [
          "alm_front"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "alm_txt",
        "label": "Causal Text Instruction Tokenizer & Fusion Proj",
        "badge": "AUDIO-TEXT PROJ",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, L_tot, D_llm]",
        "formula": "H_0 = Replace(Embed(text), <audio>, LinearPool(Z_aud))",
        "summary": "Splices temporally pooled audio tokens directly into <audio> placeholder slots alongside text instruction tokens.",
        "subModules": [
          "Text Embed",
          "Audio-to-LLM MLP",
          "Token Splice"
        ],
        "tensorPatterns": [
          "embed_tokens",
          "multi_modal_projector"
        ],
        "previewKind": "causal",
        "column": "right",
        "edgesFrom": [
          "alm_aenc"
        ],
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "alm_llm",
        "label": "Causal LLM Joint Audio-Text Decoder Stack",
        "badge": "LLM DECODER",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, L_tot, D_llm]",
        "formula": "H = CausalGQA_SwiGLU_L(H_0)",
        "summary": "L causal LLM layers jointly reason over acoustic cues, transcription semantics, and instructions with KV caching.",
        "subModules": [
          "RMSNorm + RoPE GQA",
          "SwiGLU MLP",
          "Residual Decoder"
        ],
        "tensorPatterns": [
          "language_model\\.layers",
          "self_attn"
        ],
        "previewKind": "causal",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 32,
        "edgesFrom": [
          "alm_txt"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "alm_head",
        "label": "Text Response Vocab Logits Head",
        "badge": "TEXT HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, L_tot, V]",
        "formula": "P(y_t | y_<t, audio) = Softmax(RMSNorm(H) * W_lm)",
        "summary": "Emits ASR transcripts, audio captions, emotion analysis, or spoken dialogue responses token by token.",
        "subModules": [
          "Norm",
          "Vocab Proj",
          "Autoregressive Decode"
        ],
        "tensorPatterns": [
          "lm_head"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "alm_llm"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "repoKeywords": [
      "freeze-omni",
      "ultravox",
      "canary-qwen",
      "sensevoice"
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "multimodal.thinker_talker_omni",
    "domainFamily": "multimodal",
    "title": "Thinker-Talker Omni Multimodal System (Qwen-Omni)",
    "priority": "P2",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive",
      "generative.flow_matching"
    ],
    "modelTypes": [
      "qwen2_5_omni",
      "qwen3_omni_moe",
      "nemotron_h_omni",
      "cosmos3_omni",
      "muse_spark",
      "minicpmo",
      "personaplex"
    ],
    "architectures": [
      "Qwen2_5OmniModel",
      "Qwen3OmniMoeModel"
    ],
    "stages": [
      {
        "id": "omni_vis",
        "label": "NaViT / Dynamic Vision + Video Frame Encoder",
        "badge": "VISION STREAM",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, N_vis, D]",
        "formula": "Z_vis = Merger(ViT(images_or_video))",
        "summary": "Extracts spatial-temporal patches from images and video frames synced to 3D TMRoPE timestamps.",
        "subModules": [
          "Video Tubelet Patch",
          "Vision Self-Attn",
          "Spatial 2x2 Merger"
        ],
        "tensorPatterns": [
          "thinker\\.visual"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "omni_aud",
        "label": "Streaming Audio Front-End & Acoustic Stem",
        "badge": "AUDIO STREAM",
        "opKind": "spectral",
        "componentKind": "audio_frontend",
        "shapeExpr": "[B, T_aud, D]",
        "formula": "Z_aud = AudioEnc(Mel(waveform))",
        "summary": "Processes streaming microphone audio and ambient sounds into frame-aligned acoustic tokens.",
        "subModules": [
          "Mel Spectrogram",
          "Audio Conv Stem",
          "Temporal Align"
        ],
        "tensorPatterns": [
          "thinker\\.audio_tower"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "omni_thinker",
        "label": "Omni Thinker Core LLM (Time-Aligned M-RoPE)",
        "badge": "THINKER LLM",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, S_omni, D]",
        "formula": "H_think = ThinkerLLM(Concat(Z_vis, Z_aud, E_txt))",
        "summary": "Unified Thinker Transformer fuses audio, video, and text with time-aligned TMRoPE and streams hidden states to both text and speech branches.",
        "subModules": [
          "TMRoPE Multimodal Attn",
          "Dense / MoE MLP",
          "Shared Hidden Tap"
        ],
        "tensorPatterns": [
          "thinker\\.model\\.layers"
        ],
        "previewKind": "causal",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 28,
        "edgesFrom": [
          "omni_vis",
          "omni_aud"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "omni_talker",
        "label": "Dual-AR Talker Codec Predictor (RVQ Audio Units)",
        "badge": "TALKER CODEC",
        "opKind": "latent",
        "componentKind": "rvq_codebook",
        "shapeExpr": "[B, Q_codebooks, T_talk]",
        "formula": "c_t = TalkerRVQ(CrossAttn(H_think))",
        "summary": "Generates discrete speech codec tokens across coarse semantic and fine acoustic codebooks concurrently with text output.",
        "subModules": [
          "Coarse Semantic Token",
          "Depth Residual Codes",
          "Speaker Prosody"
        ],
        "tensorPatterns": [
          "talker\\.model",
          "talker\\.codec_head"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "omni_thinker"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "omni_wav",
        "label": "Streaming DiT Flow / BigVGAN Token2Wav Synthesizer",
        "badge": "TOKEN2WAV",
        "opKind": "renderer",
        "componentKind": "vocoder_synth",
        "shapeExpr": "[B, 1, T_samples]",
        "formula": "wav_out = StreamingVocoder(c_t)",
        "summary": "Converts generated speech codec codes into low-latency continuous spoken waveform in real time.",
        "subModules": [
          "Chunk Flow Decode",
          "MRF Harmonic Upsample",
          "24kHz Waveform Out"
        ],
        "tensorPatterns": [
          "token2wav",
          "vocoder"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "omni_talker"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "multimodal.unified_any_to_any",
    "domainFamily": "multimodal",
    "title": "Unified Discrete Any-to-Any Transformer (Chameleon / Janus / Gemma 4)",
    "priority": "P2",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive",
      "generative.vq_latent"
    ],
    "trainingObjectives": [
      "objective.causal_next_token"
    ],
    "modelTypes": [
      "gemma4",
      "chameleon",
      "janus",
      "emu3",
      "multi_modality",
      "bagel",
      "gemma4_unified",
      "gemma3n"
    ],
    "architectures": [
      "ChameleonForConditionalGeneration",
      "Gemma4ForConditionalGeneration"
    ],
    "stages": [
      {
        "id": "any_vq_enc",
        "label": "Discrete VQ-GAN / Pixel Codebook Image Tokenizer",
        "badge": "VQ IMAGE ENC",
        "opKind": "latent",
        "componentKind": "vae_encoder",
        "shapeExpr": "[B, H/16, W/16, D]",
        "formula": "z_q = Quantize(VQ_Enc(Image)) -> [img_token_ids]",
        "summary": "Encodes input images into a grid of discrete visual codebook indices inside the unified vocabulary.",
        "subModules": [
          "Conv2d Downsample",
          "Codebook Assignment",
          "Latent Grid"
        ],
        "tensorPatterns": [
          "vqmodel\\.encoder",
          "vqmodel\\.quantize"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "width D_enc"
      },
      {
        "id": "any_tok",
        "label": "Shared Text + Discrete Vision Multimodal Embedding",
        "badge": "SHARED VOCAB",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, S_any, D]",
        "formula": "E = UnifiedEmbed(Concat(text_ids, vis_vq_ids))",
        "summary": "Embeds text subwords and discrete visual codebook IDs into a single shared residual stream.",
        "subModules": [
          "Shared Modal Lookup",
          "<boi>/<eoi> Delimiters",
          "2D/1D RoPE Index"
        ],
        "tensorPatterns": [
          "embed_tokens"
        ],
        "previewKind": "causal",
        "column": "right",
        "edgesFrom": [
          "any_vq_enc"
        ],
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "any_tr",
        "label": "Unified Any-to-Any Autoregressive / Hybrid Transformer",
        "badge": "ANY-TO-ANY TR",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, S_any, D]",
        "formula": "H = QKNorm_SwiGLU_Transformer(E)",
        "summary": "Processes mixed text-image sequences with QK-Norm stability (or hybrid AR + continuous diffusion flow heads in Janus/Transfusion).",
        "subModules": [
          "QK-Norm Self-Attn",
          "SwiGLU FFN",
          "Dual Modal Routing"
        ],
        "tensorPatterns": [
          "model\\.layers",
          "q_norm",
          "k_norm"
        ],
        "previewKind": "causal",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 32,
        "edgesFrom": [
          "any_tok"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "any_vq_dec",
        "label": "Discrete VQ Decoder & Unified Multimodal Output Heads",
        "badge": "TEXT + VQ DEC",
        "opKind": "renderer",
        "componentKind": "vae_decoder",
        "shapeExpr": "[B, 3, H, W] | [B, S, V]",
        "formula": "Image = VQ_Dec(Gen_VQ_Tokens); Text = LM_Head(H)",
        "summary": "Routes generated text indices out as language tokens and generated image VQ codes through the VQGAN decoder into RGB images.",
        "subModules": [
          "VQ Code Lookup",
          "Spatial Upsample Conv",
          "Text & Pixel Output"
        ],
        "tensorPatterns": [
          "vqmodel\\.decoder",
          "lm_head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "any_tr"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "diffusersClasses": [
      "Showo",
      "OmniGen2Pipeline"
    ],
    "libraryNames": [
      "bagel-mot"
    ],
    "repoKeywords": [
      "janus-pro",
      "bagel-7b",
      "omnigen2",
      "show-o",
      "gemma-4"
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "multimodal.multi_vision_backbone",
    "domainFamily": "multimodal",
    "title": "Dual/Multi-Vision Tower VLM (Unlimited-OCR / DeepSeek-VL2)",
    "priority": "P2",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "modelTypes": [
      "unlimited_ocr",
      "deepseek_vl_hybrid",
      "deepseek_ocr2",
      "deepseek_vl_v2",
      "eagle",
      "cambrian",
      "cambrian_llama"
    ],
    "configKeys": [
      "unlimited_ocr_sam_vision_model",
      "high_vision_config"
    ],
    "stages": [
      {
        "id": "mv_sem",
        "label": "Semantic ViT Tower (SigLIP / CLIP High-Level Semantics)",
        "badge": "SEMANTIC VIT",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_sem, D_s]",
        "formula": "F_sem = SigLIP_ViT(Resize_384(I))",
        "summary": "Extracts global object semantics, OCR concepts, and world-knowledge alignment from coarse visual patches.",
        "subModules": [
          "Semantic Patchify",
          "ViT Self-Attn Stack",
          "Global Feature Grid"
        ],
        "tensorPatterns": [
          "vision_tower",
          "siglip"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 27,
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "mv_det",
        "label": "High-Res Local Vision Tower (SAM-ViT / ConvNeXt)",
        "badge": "HIGH-RES DETAIL",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, N_det, D_d]",
        "formula": "F_det = HighResBackbone(Image_1024)",
        "summary": "Captures dense fine-grained edge detail, small text, and dense charts at 1024px+ without blurring details.",
        "subModules": [
          "1024px Fine Stem",
          "Window/Conv Stages",
          "Detail Pyramid"
        ],
        "tensorPatterns": [
          "sam_vision",
          "convnext",
          "highres_tower"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "mv_fuse",
        "label": "Cross-Tower Feature Concatenation & Causal LLM Decoder",
        "badge": "TOWER FUSION LLM",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, S_vis+txt, D_llm]",
        "formula": "H = LLM(Concat(Proj([F_sem ; F_det]), E_txt))",
        "summary": "Projects and concatenates channel-aligned dual vision features into one compact visual token sequence for causal LLM reasoning.",
        "subModules": [
          "Feature Interpolation",
          "Channel Concat MLP",
          "Causal LLM Blocks"
        ],
        "tensorPatterns": [
          "multi_modal_projector",
          "language_model\\.layers"
        ],
        "previewKind": "causal",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 32,
        "edgesFrom": [
          "mv_sem",
          "mv_det"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "mv_head",
        "label": "Multimodal OCR & Fine-Detail LM Head",
        "badge": "OUTPUT HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, S, V]",
        "formula": "logits = RMSNorm(H) * W_lm",
        "summary": "Generates fine-grained OCR transcriptions, chart parses, and grounded spatial descriptions.",
        "subModules": [
          "RMSNorm",
          "Vocab Logits",
          "Token Decode"
        ],
        "tensorPatterns": [
          "lm_head"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "mv_fuse"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "multimodal.layout_aware_document",
    "domainFamily": "multimodal",
    "title": "2D Document Layout Transformer (LayoutLMv3 / UDOP / LiLT)",
    "priority": "P2",
    "status": "declarative_preview",
    "compatibilityAliases": [
      "multimodal.document_layout"
    ],
    "trainingObjectives": [
      "objective.masked_token_prediction",
      "objective.masked_reconstruction"
    ],
    "taskHeads": [
      "head.ocr_document",
      "head.token_classification"
    ],
    "modelTypes": [
      "layoutlm",
      "layoutlmv2",
      "layoutlmv3",
      "layoutxlm",
      "lilt",
      "markuplm",
      "bros",
      "udop",
      "docformer"
    ],
    "architectures": [
      "LayoutLMv3ForTokenClassification",
      "LayoutLMv3ForSequenceClassification",
      "UdopForConditionalGeneration"
    ],
    "stages": [
      {
        "id": "doc_tok",
        "label": "Text Token + Normalized 2D BBox (x0,y0,x1,y1) Embeddings",
        "badge": "2D BBOX EMBED",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, L_doc, D]",
        "formula": "E = TokEmb(text) + Emb_x(x0,x1) + Emb_y(y0,y1) + Emb_w_h",
        "summary": "Combines OCR subword tokens with four discretized 2D OCR bounding-box coordinate and box-dimension embeddings.",
        "subModules": [
          "OCR Text Embed",
          "2D Spatial BBox Embed",
          "Box Size Embedding"
        ],
        "tensorPatterns": [
          "embeddings\\.x_position_embeddings",
          "embeddings\\.word_embeddings"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "doc_vis",
        "label": "Document Page Visual Patch Pyramid",
        "badge": "DOC VISUAL",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, N_patch, D]",
        "formula": "V = Linear(ImagePatches_16x16) + 2D_GridPos",
        "summary": "Tokenizes scanned page textures, tables, signatures, and fonts into visual tokens concatenated with OCR text tokens.",
        "subModules": [
          "Page 16x16 Patch",
          "Layout Norm",
          "Visual Pos Encode"
        ],
        "tensorPatterns": [
          "visual_embed",
          "patch_embed"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "doc_enc",
        "label": "Spatial Relative-Bias Multimodal Document Transformer",
        "badge": "SPATIAL 2D ATTN",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, L+N, D]",
        "formula": "Attn = Softmax((Q*K^T)/sqrt(d) + B_1D + B_2Dx + B_2Dy) * V",
        "summary": "Computes joint layout-text self-attention biased by pairwise 1D sequence distance and 2D (dx, dy) reading distances.",
        "subModules": [
          "1D + 2D Relative Bias",
          "Joint Text-Image MHSA",
          "Document FFN"
        ],
        "tensorPatterns": [
          "encoder\\.layer",
          "rel_2d_pos"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 24,
        "edgesFrom": [
          "doc_tok",
          "doc_vis"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "doc_head",
        "label": "Document BIO Key-Value / VQA Span Head",
        "badge": "DOC TASK HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, L_doc, K_labels]",
        "formula": "p_bio = Softmax(Classifier(H_txt))",
        "summary": "Outputs entity extraction BIO tags, table structure spans, or document visual QA answers.",
        "subModules": [
          "Hidden Gather",
          "Entity / QA Proj",
          "Confidence Decode"
        ],
        "tensorPatterns": [
          "classifier",
          "qa_outputs"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "doc_enc"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "multimodal.qformer_bridge",
    "domainFamily": "multimodal",
    "title": "Q-Former Query Bridge VLM (BLIP-2 / InstructBLIP)",
    "priority": "P2",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "modelTypes": [
      "blip-2",
      "blip_2",
      "instructblip",
      "instructblipvideo",
      "blip"
    ],
    "architectures": [
      "Blip2ForConditionalGeneration",
      "InstructBlipForConditionalGeneration"
    ],
    "configKeys": [
      "num_query_tokens",
      "qformer_config"
    ],
    "stages": [
      {
        "id": "qf_vis_stem",
        "label": "Frozen ViT Patch Stem & Position Embedding",
        "badge": "VIT PATCH STEM",
        "opKind": "embed",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, N_p, D_v]",
        "formula": "V_0 = PatchConv(Image) + PosEmbed",
        "summary": "Splits input image into visual patches for the frozen pretrained vision encoder.",
        "subModules": [
          "Patch Conv2d",
          "CLS Prepend",
          "2D Pos Embed"
        ],
        "tensorPatterns": [
          "vision_model\\.embeddings"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "qf_vis_enc",
        "label": "Frozen Vision Transformer Encoder (EVA-CLIP / ViT-g)",
        "badge": "FROZEN VIT",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_p, D_v]",
        "formula": "Z_vis = FrozenViT_L(V_0)",
        "summary": "Produces dense visual patch representations frozen during vision-language alignment.",
        "subModules": [
          "Frozen ViT MHSA",
          "EVA MLP",
          "Post-Norm"
        ],
        "tensorPatterns": [
          "vision_model\\.encoder"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 39,
        "edgesFrom": [
          "qf_vis_stem"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "qf_bridge",
        "label": "Q-Former 32-Query Cross-Attention Bottleneck",
        "badge": "Q-FORMER BRIDGE",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, 32, D_q]",
        "formula": "Q_out = CrossAttn(SelfAttn(Q_learned), Z_vis)",
        "summary": "Compact set of K=32 learned query vectors cross-attends to dense image patches, distilling instructions-relevant visual cues.",
        "subModules": [
          "32 Learned Queries",
          "ViT Cross-Attn Bridge",
          "Query Bottleneck FFN"
        ],
        "tensorPatterns": [
          "qformer\\.encoder",
          "crossattention"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "qf_vis_enc"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "qf_llm",
        "label": "Projected Query Prefix + Causal LLM / T5 Head",
        "badge": "LLM GENERATION",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, 32+L_txt, V]",
        "formula": "logits = LM_Head(LLM(Concat(Linear(Q_out), PromptTok)))",
        "summary": "Projects the 32 distilled visual query vectors into the frozen LLM or Flan-T5 embedding space for grounded generation.",
        "subModules": [
          "Query-to-LLM Linear",
          "Soft Visual Prompt",
          "Caption / VQA Logits"
        ],
        "tensorPatterns": [
          "language_projection",
          "language_model"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "qf_bridge"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "multimodal.perceiver_resampler",
    "domainFamily": "multimodal",
    "title": "Perceiver / Flamingo Latent Resampler VLM",
    "priority": "P2",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "modelTypes": [
      "idefics2_resampler",
      "perceiver_vlm"
    ],
    "configKeys": [
      "resampler_n_latents",
      "resampler_depth"
    ],
    "stages": [
      {
        "id": "pr_enc_stem",
        "label": "Variable-Resolution Vision / Video Frame Patch Stem",
        "badge": "MULTI-FRAME STEM",
        "opKind": "embed",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, T_frames, N_p, D_v]",
        "formula": "V_0 = FramePatches(Images_or_Video)",
        "summary": "Extracts patch grids from arbitrary numbers of multi-image or multi-frame video inputs.",
        "subModules": [
          "Dynamic Tile Patches",
          "Frame Index Embed",
          "Norm"
        ],
        "tensorPatterns": [
          "vision_model\\.embeddings"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "pr_enc",
        "label": "Vision Transformer Stack over Arbitrary Frame Counts",
        "badge": "VISION ENCODER",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, T*N_p, D_v]",
        "formula": "Z_vis = SigLIP_or_CLIP(V_0)",
        "summary": "Produces high-dimensional visual sequences of variable length across multiple images/crops.",
        "subModules": [
          "ViT Self-Attn",
          "FeedForward",
          "Multi-Image Features"
        ],
        "tensorPatterns": [
          "vision_model\\.encoder"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 24,
        "edgesFrom": [
          "pr_enc_stem"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "pr_latents",
        "label": "Perceiver Fixed-Latent Cross-Attention Resampler",
        "badge": "PERCEIVER RESAMPLE",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, N_lat, D_llm]",
        "formula": "L_out = PerceiverAttn(Q=Latents, K=Concat(Z_vis, Latents))",
        "summary": "Compresses thousands of variable-length visual tokens into a fixed M=64..144 latent budget using Perceiver cross-attention.",
        "subModules": [
          "Fixed Latent Queries",
          "Z_vis + Latent Key-Value",
          "Resampler FFN"
        ],
        "tensorPatterns": [
          "connector\\.perceiver_resampler",
          "latents"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "repeatCountKey": "resampler_n_latents",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "pr_enc"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "pr_out",
        "label": "Downstream Language Backbone & Output Head",
        "badge": "RESAMPLED LM",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, S, V]",
        "formula": "logits = LLM(Concat(L_out, TextTokens))",
        "summary": "Feeds constant-count resampled visual tokens cleanly into the LLM decoder without overflowing context limits.",
        "subModules": [
          "Modal Alignment",
          "Autoregressive Fuse",
          "Output Vocab"
        ],
        "tensorPatterns": [
          "language_model",
          "lm_head"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "pr_latents"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "repoKeywords": [
      "openflamingo",
      "flamingo"
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "multimodal.protein_text",
    "domainFamily": "multimodal",
    "title": "Protein-Language Bidirectional Multimodal LLM (Evolla / ProtLLM)",
    "priority": "P5",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.causal_next_token"
    ],
    "modelTypes": [
      "evolla"
    ],
    "architectures": [
      "EvollaForProteinText2Text",
      "EvollaModel"
    ],
    "configKeys": [
      "protein_encoder_config",
      "protein_vocab_size"
    ],
    "tensorPatterns": [
      "protein_encoder",
      "protein_projector",
      "sequence_aligner"
    ],
    "pipelineTags": [
      "text-generation"
    ],
    "repoKeywords": [
      "evolla",
      "protein-llm"
    ],
    "stages": [
      {
        "id": "ptxt_prot_emb",
        "label": "Residue Token + Optional 3D Fold Token Embedding",
        "badge": "PROTEIN EMBED",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, L_aa, D_p]",
        "formula": "P_0 = AminoAcidEmbed(seq) + StructTokenEmb(fold)",
        "summary": "Encodes amino-acid residue identities alongside optional discrete 3D structural tokens.",
        "subModules": [
          "20-AA Vocabulary",
          "3D Fold Token",
          "Protein RoPE"
        ],
        "tensorPatterns": [
          "protein_encoder\\.embed_tokens"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "ptxt_prot_enc",
        "label": "ESM-2 / SaProt Bidirectional Protein Transformer",
        "badge": "ESM ENCODER",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, L_aa, D_p]",
        "formula": "Z_prot = ESM_L(P_0)",
        "summary": "Captures evolutionary sequence motifs, active sites, and long-range structural contacts across residues.",
        "subModules": [
          "Protein RoPE Attn",
          "Contact Map Attention",
          "Residue FFN"
        ],
        "tensorPatterns": [
          "protein_encoder\\.layers"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 33,
        "edgesFrom": [
          "ptxt_prot_emb"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "ptxt_bridge",
        "label": "Resampler Compressor & Cross-Modal Protein-Text Bridge",
        "badge": "PROTEIN-TEXT BRIDGE",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, K_res, D_llm]",
        "formula": "C_prot = CrossGateBridge(Q=Latents, K_V=Z_prot)",
        "summary": "Compresses long variable protein chains via cross-attention into compact biological prompt tokens aligned with LLM width.",
        "subModules": [
          "Bio Latent Queries",
          "ESM Cross-Attn",
          "Cross-Gated Proj"
        ],
        "tensorPatterns": [
          "protein_projector",
          "cross_attention"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "ptxt_prot_enc"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "ptxt_head",
        "label": "Bio-LLM Functional Instruction & Synthesis Head",
        "badge": "BIO-LLM HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, S, V]",
        "formula": "logits = BioLLM(Concat(C_prot, Question))",
        "summary": "Decodes protein function descriptions, Gene Ontology labels, stability edits, and scientific Q&A.",
        "subModules": [
          "Bio-Prompt Fuse",
          "Causal Bio-Reasoning",
          "Science Text Out"
        ],
        "tensorPatterns": [
          "language_model",
          "lm_head"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "ptxt_bridge"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "multimodal.image_prefix_captioner",
    "domainFamily": "multimodal",
    "title": "Visual-Prefix Causal Text Decoder (GIT)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.causal_next_token"
    ],
    "modelTypes": [
      "git"
    ],
    "architectures": [
      "GitForCausalLM",
      "GitVisionModel",
      "GitModel"
    ],
    "tensorPatterns": [
      "image_encoder",
      "visual_projection",
      "git\\.encoder"
    ],
    "pipelineTags": [
      "image-to-text"
    ],
    "repoKeywords": [
      "git-base",
      "git-large",
      "generative-image2text"
    ],
    "stages": [
      {
        "id": "git_vis_stem",
        "label": "CLIP / Florence Visual Patch Embedder & Projection",
        "badge": "IMAGE PREFIX",
        "opKind": "embed",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, N_v, D]",
        "formula": "V_tok = Proj(ImagePatches) + SpatialTempEmb",
        "summary": "Extracts grid visual tokens plus optional video frame temporal embeddings into unified dimension D.",
        "subModules": [
          "Visual Grid Extract",
          "Spatial+Temp Emb",
          "Linear Width Proj"
        ],
        "tensorPatterns": [
          "image_encoder",
          "visual_projection"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "git_tok",
        "label": "Prefix Multimodal Packing ([Img Tokens | Prompt Text])",
        "badge": "PREFIX PACK",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, N_v+L_txt, D]",
        "formula": "X_0 = Concat(V_tok, TextEmbed(tokens))",
        "summary": "Concatenates image tokens as a prefix ahead of text tokens with asymmetric prefix-LM mask rules.",
        "subModules": [
          "Image Prefix Slots",
          "Text Token Embed",
          "Prefix Mask Matrix"
        ],
        "tensorPatterns": [
          "decoder\\.embeddings"
        ],
        "previewKind": "causal",
        "column": "right",
        "edgesFrom": [
          "git_vis_stem"
        ],
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "git_dec",
        "label": "Single-Stream Prefix-LM Transformer (Bidirectional Img + Causal Txt)",
        "badge": "PREFIX-LM TR",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_v+L_txt, D]",
        "formula": "H = PrefixTransformer_L(X_0; mask=BiDirImg_CausalTxt)",
        "summary": "Applies bidirectional attention among image prefix patches while causally decoding caption tokens conditioned on all image patches.",
        "subModules": [
          "Bidir Image Prefix",
          "Causal Text Mask",
          "Single-Stack MLP"
        ],
        "tensorPatterns": [
          "decoder\\.encoder\\.layer"
        ],
        "previewKind": "causal",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "git_tok"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "git_head",
        "label": "Autoregressive Image Captioning & VQA Logits Head",
        "badge": "CAPTION HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, L_txt, V]",
        "formula": "P(w_t) = Softmax(LM_Head(H_txt))",
        "summary": "Samples next word in captioning, OCR, or visual question answering generation.",
        "subModules": [
          "Final Norm",
          "Output Vocabulary",
          "Beam / Greedy Decode"
        ],
        "tensorPatterns": [
          "output",
          "lm_head"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "git_dec"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "multimodal.fusion_encoder_vl",
    "domainFamily": "multimodal",
    "title": "Pre-LLM Co-Attention / Merged Vision-Language Encoder (FLAVA / ViLT / Kosmos-2 / BridgeTower)",
    "priority": "P6",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.contrastive_alignment",
      "objective.masked_token_prediction"
    ],
    "taskHeads": [
      "head.sequence_classification",
      "head.object_detection"
    ],
    "modelTypes": [
      "vilt",
      "visual_bert",
      "lxmert",
      "flava",
      "bridgetower",
      "kosmos-2"
    ],
    "architectures": [
      "ViltModel",
      "VisualBertModel",
      "LxmertModel",
      "FlavaModel",
      "BridgeTowerModel",
      "Kosmos2ForConditionalGeneration"
    ],
    "tensorPatterns": [
      "multimodal_model",
      "cross_modal",
      "itm_head"
    ],
    "pipelineTags": [
      "visual-question-answering",
      "image-text-to-text"
    ],
    "repoKeywords": [
      "flava",
      "vilt",
      "bridgetower",
      "kosmos-2",
      "lxmert"
    ],
    "stages": [
      {
        "id": "fvl_vis",
        "label": "Unimodal Vision ViT / Patch Feature Encoder",
        "badge": "VISION ENCODER",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, N_v, D]",
        "formula": "H_v = VisualEncoder(ImagePatches)",
        "summary": "Encodes raw RGB patches or ConvNeXt/ViT maps with visual modality type embeddings.",
        "subModules": [
          "Patch / CNN Stem",
          "Spatial Pos Embed",
          "Vision Modal Type=1"
        ],
        "tensorPatterns": [
          "vision_model",
          "visual_embeddings"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "fvl_txt",
        "label": "Unimodal Text Tokenizer & Early Text Encoder Stack",
        "badge": "TEXT ENCODER",
        "opKind": "attention",
        "componentKind": "clip_text_encoder",
        "shapeExpr": "[B, L_t, D]",
        "formula": "H_t = TextEncoder(TextTokens)",
        "summary": "Encodes text subwords through initial unimodal Transformer layers before cross-modal interaction.",
        "subModules": [
          "Subword Embed",
          "Unimodal Text Attn",
          "Text Modal Type=0"
        ],
        "tensorPatterns": [
          "text_model",
          "text_embeddings"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "fvl_fuse",
        "label": "Co-Attention / Merged Multimodal Fusion Encoder Stack",
        "badge": "CO-ATTN FUSION",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, N_v+L_t, D]",
        "formula": "Z_vl = CoAttentionBridge(H_v, H_t)",
        "summary": "Bidirectional cross-attention (ViLBERT/BridgeTower) or merged self-attention (FLAVA/ViLT) binds fine-grained visual regions to words.",
        "subModules": [
          "V->T & T->V Cross-Attn",
          "Layer-wise Bridge",
          "Multimodal FFN"
        ],
        "tensorPatterns": [
          "multimodal_model",
          "cross_modal",
          "fusion_layers"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "fvl_vis",
          "fvl_txt"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "fvl_head",
        "label": "Multitask ITM / MLM / Grounded BBox Classification Head",
        "badge": "ITM / MLM HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_classes]",
        "formula": "y = TaskHeads(Z_vl[CLS], Z_vl[spans])",
        "summary": "Predicts Image-Text Matching (ITM), Masked Language/Image modeling, or grounded visual span boxes.",
        "subModules": [
          "CLS Pooler",
          "ITM / Contrastive Logit",
          "Grounded Span Out"
        ],
        "tensorPatterns": [
          "itm_head",
          "mlm_head",
          "classifier"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "fvl_fuse"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "multimodal.encoder_free_vlm",
    "domainFamily": "multimodal",
    "title": "ViT-Free Linear-Patch Decoder VLM (Fuyu-8B)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.causal_next_token"
    ],
    "modelTypes": [
      "fuyu"
    ],
    "architectures": [
      "FuyuForCausalLM"
    ],
    "tensorPatterns": [
      "vision_embed_tokens",
      "image_newline"
    ],
    "pipelineTags": [
      "image-text-to-text"
    ],
    "repoKeywords": [
      "fuyu",
      "encoder-free-vlm"
    ],
    "stages": [
      {
        "id": "fuyu_lin",
        "label": "Raw 30x30 RGB Raster Patch Linear Projection (Zero ViT)",
        "badge": "RAW PIXEL PROJ",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, N_raw, D]",
        "formula": "P_img = Linear(Flatten_30x30x3(RawImage))",
        "summary": "Directly projects raw pixel patches through ONE learned linear layer without any Vision Transformer, ResNet, or ViT stem.",
        "subModules": [
          "30x30 Raster Crop",
          "Single Linear Projection",
          "<image-newline> Markers"
        ],
        "tensorPatterns": [
          "vision_embed_tokens",
          "patch_linear"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "fuyu_tok",
        "label": "Text Token Embed + Raw Pixel Sequence Packing",
        "badge": "PIXEL+TEXT PACK",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, S_anyres, D]",
        "formula": "X_0 = Interleave([P_img, row_breaks, TextEmbed(tokens)])",
        "summary": "Packs variable-resolution raster lines directly alongside text tokens with special row-break tokens.",
        "subModules": [
          "Any-Res Raster Order",
          "Text Subword Embed",
          "RoPE Sequence Index"
        ],
        "tensorPatterns": [
          "embed_tokens"
        ],
        "previewKind": "causal",
        "column": "right",
        "edgesFrom": [
          "fuyu_lin"
        ],
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "fuyu_dec",
        "label": "Unified Decoder Stack Processing Both Pixels & Words (Persimmon)",
        "badge": "UNIFIED DECODER",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, S_anyres, D]",
        "formula": "H = UnifiedCausalDecoder_L(QKNorm_Attn, ReLU2_MLP)(X_0)",
        "summary": "Uses every transformer decoder layer for BOTH low-level pixel perception and high-level language generation.",
        "subModules": [
          "QK-Norm Causal Attn",
          "Squared-ReLU FFN",
          "Joint Pixel-Word Layers"
        ],
        "tensorPatterns": [
          "model\\.layers",
          "self_attn"
        ],
        "previewKind": "causal",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 36,
        "edgesFrom": [
          "fuyu_tok"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "fuyu_head",
        "label": "Causal Text Vocabulary Prediction Head",
        "badge": "TEXT LM HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, S_anyres, V]",
        "formula": "logits = Norm(H) * W_lm^T",
        "summary": "Generates UI coordinates, chart parses, and natural answers straight from unified pixel+text hidden states.",
        "subModules": [
          "Final LayerNorm",
          "Vocab Linear",
          "Response Decoding"
        ],
        "tensorPatterns": [
          "lm_head"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "fuyu_dec"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "multimodal.late_interaction_retrieval",
    "domainFamily": "multimodal",
    "title": "Visual Document Multi-Vector MaxSim Retriever (ColPali / ColQwen2 / ColModernVBERT)",
    "priority": "P6",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.contrastive_alignment"
    ],
    "taskHeads": [
      "head.embedding_pooling"
    ],
    "modelTypes": [
      "colpali",
      "colqwen2",
      "colmodernvbert",
      "modernvbert"
    ],
    "architectures": [
      "ColPaliForRetrieval",
      "ColQwen2ForRetrieval",
      "ColModernVBertForRetrieval"
    ],
    "configKeys": [
      "embedding_dim_retrieval"
    ],
    "tensorPatterns": [
      "custom_text_proj",
      "vlm",
      "maxsim"
    ],
    "pipelineTags": [
      "document-question-answering",
      "feature-extraction"
    ],
    "repoKeywords": [
      "colpali",
      "colqwen2",
      "colbert",
      "late-interaction"
    ],
    "stages": [
      {
        "id": "col_doc_stem",
        "label": "Document Page VLM Encoder Backbone (PaliGemma / Qwen2-VL)",
        "badge": "PAGE VLM BACKBONE",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, N_doc_p, D]",
        "formula": "Z_doc_p = PatchVisionEncoder(DocumentPageImage)",
        "summary": "Encodes full PDF/document pages directly as raw high-res images preserving tables, equations, and figures without OCR.",
        "subModules": [
          "High-Res Page Patches",
          "Spatial Token Grid",
          "VLM Adapter"
        ],
        "tensorPatterns": [
          "vision_tower",
          "multi_modal_projector"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "col_doc_vec",
        "label": "Dense Document Multi-Vector Projection (D=128 per Patch)",
        "badge": "MULTI-VEC DOC",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_doc, 128]",
        "formula": "E_doc = L2Norm(Proj_128(VLM(Z_doc_p)))",
        "summary": "Maps every document patch token through a compact 128-d linear head rather than pooling to 1 coarse vector.",
        "subModules": [
          "Bidirectional Doc Context",
          "128-d Linear Projection",
          "Unit L2 Vectors"
        ],
        "tensorPatterns": [
          "language_model",
          "custom_text_proj"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 18,
        "edgesFrom": [
          "col_doc_stem"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "col_q_vec",
        "label": "Query Multi-Vector Per-Token Transformer Encoder",
        "badge": "MULTI-VEC QUERY",
        "opKind": "embed",
        "componentKind": "clip_text_encoder",
        "shapeExpr": "[B, L_q, 128]",
        "formula": "E_q = L2Norm(Proj_128(VLM(QueryTokens)))",
        "summary": "Produces an independent normalized 128-d embedding for every token in the user search query.",
        "subModules": [
          "Query Tokenization",
          "Contextual Encoding",
          "128-d Norm Vectors"
        ],
        "tensorPatterns": [
          "embed_tokens",
          "custom_text_proj"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "col_maxsim",
        "label": "ColBERT-Style Cross-Token Late Interaction MaxSim Scorer",
        "badge": "MAXSIM SCORER",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B_q, B_doc]",
        "formula": "S(q, d) = sum_{i in q} max_{j in d} (e_{q,i} . e_{d,j})",
        "summary": "For every query token i, finds its maximum cosine dot product across all document page patches j and sums exact evidence scores.",
        "subModules": [
          "All-Pairs Token Sim",
          "Max over Page Patches",
          "Sum over Query Tokens"
        ],
        "tensorPatterns": [
          "maxsim",
          "custom_text_proj"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "col_doc_vec",
          "col_q_vec"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "libraryNames": [
      "colpali"
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "multimodal.early_fusion",
    "domainFamily": "multimodal",
    "title": "Unified Token-Stream Early-Fusion Transformer",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "modelTypes": [
      "early_fusion_vlm"
    ],
    "architectures": [
      "EarlyFusionMultimodalModel"
    ],
    "tensorPatterns": [
      "modality_type_embeddings",
      "joint_stream"
    ],
    "pipelineTags": [
      "image-text-to-text"
    ],
    "repoKeywords": [
      "early-fusion"
    ],
    "stages": [
      {
        "id": "ef_vis",
        "label": "Visual Token / Patch Tokenizer + Modal Type Emb",
        "badge": "VISUAL STREAM",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, N_v, D]",
        "formula": "E_v = VisualStem(Image_or_Sensor) + ModalEmb_V",
        "summary": "Tokenizes visual inputs directly into shared hidden width D with modality identification tags.",
        "subModules": [
          "Patch / Conv Tokenizer",
          "2D Pos Encode",
          "Modality Type=V"
        ],
        "tensorPatterns": [
          "visual_embed",
          "patch_embed"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "ef_txt",
        "label": "Text / Discrete Signal Tokenizer + Modal Type Emb",
        "badge": "TEXT / SIGNAL STREAM",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, N_t, D]",
        "formula": "E_t = TokenEmb(tokens) + ModalEmb_T",
        "summary": "Tokenizes text, code, or discrete audio symbols into the exact same dimension D for joint fusion from layer 0.",
        "subModules": [
          "Token Embed Lookup",
          "1D Sequence Pos",
          "Modality Type=T"
        ],
        "tensorPatterns": [
          "embed_tokens",
          "modality_embeddings"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "ef_tr",
        "label": "Layer-0..L Unified Full-Stack Cross-Modal Self-Attention",
        "badge": "EARLY FUSION TR",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_v+N_t, D]",
        "formula": "H = Transformer_L(Concat(E_v, E_t))",
        "summary": "Runs joint attention from the very first layer onward so low-level vision and text signals interact throughout depth L.",
        "subModules": [
          "Joint Cross-Modal QKV",
          "Unified LayerNorm",
          "Shared / Modal FFN"
        ],
        "tensorPatterns": [
          "encoder\\.layers",
          "decoder\\.layers"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 24,
        "edgesFrom": [
          "ef_vis",
          "ef_txt"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "ef_head",
        "label": "Modality-Routed Task Prediction Head",
        "badge": "ROUTED HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, S, V_or_K]",
        "formula": "out = RouteHead(H)",
        "summary": "Slices hidden outputs back per target modality for classification, generation, or dense prediction.",
        "subModules": [
          "Slice by Modality",
          "Task Proj",
          "Unified Output"
        ],
        "tensorPatterns": [
          "head",
          "lm_head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "ef_tr"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "multimodal.late_fusion",
    "domainFamily": "multimodal",
    "title": "Independent Unimodal Encoders + Late Decision/Logit Fusion",
    "priority": "P6",
    "status": "declarative_preview",
    "taskHeads": [
      "head.sequence_classification"
    ],
    "modelTypes": [
      "late_fusion_mm"
    ],
    "architectures": [
      "LateFusionMultimodalModel"
    ],
    "tensorPatterns": [
      "branch_a",
      "branch_b",
      "fusion_gate"
    ],
    "pipelineTags": [
      "image-classification"
    ],
    "repoKeywords": [
      "late-fusion"
    ],
    "stages": [
      {
        "id": "lf_a_stem",
        "label": "Unimodal Backbone A Feature Stem (Vision / Video)",
        "badge": "MODALITY A STEM",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, N_a, D_a]",
        "formula": "A_0 = Stem_A(Input_A)",
        "summary": "Applies modality-native convolutions/patchifying to stream A before deep unimodal processing.",
        "subModules": [
          "Modal A Stem",
          "Pos Encoding",
          "Normalization"
        ],
        "tensorPatterns": [
          "branch_a\\.stem",
          "vision_model\\.embeddings"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "lf_a_enc",
        "label": "Independent Unimodal Encoder A Stack",
        "badge": "BACKBONE A",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, D_a]",
        "formula": "z_a = Pool(Encoder_A(A_0))",
        "summary": "Processes Modality A completely independently to produce a compact summary vector or modality logits.",
        "subModules": [
          "Unimodal Attn A",
          "MLP A",
          "Global Pool A"
        ],
        "tensorPatterns": [
          "branch_a\\.encoder",
          "vision_model"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "lf_a_stem"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "lf_b_enc",
        "label": "Independent Unimodal Encoder B Stack (Text / Audio)",
        "badge": "BACKBONE B",
        "opKind": "attention",
        "componentKind": "clip_text_encoder",
        "shapeExpr": "[B, D_b]",
        "formula": "z_b = Pool(Encoder_B(Input_B))",
        "summary": "Processes Modality B independently into its own semantic representation with zero early cross-talk.",
        "subModules": [
          "Token / Audio Embed",
          "Unimodal Attn B",
          "Global Pool B"
        ],
        "tensorPatterns": [
          "branch_b\\.encoder",
          "text_model"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "defaultRepeatCount": 12,
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "lf_gate",
        "label": "Gated Tensor / Logit Ensemble Late-Fusion Decision Head",
        "badge": "LATE FUSION GATE",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_classes]",
        "formula": "y = Head(w_a * z_a + w_b * z_b + GatedBilinear(z_a, z_b))",
        "summary": "Fuses final high-level embeddings or per-modality logits cleanly at decision time via learned gating weights.",
        "subModules": [
          "Reliability Gates (w_a, w_b)",
          "Concat / Bilinear Merge",
          "Final Calibrated Pred"
        ],
        "tensorPatterns": [
          "fusion_head",
          "classifier"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "lf_a_enc",
          "lf_b_enc"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "multimodal.audio_video_joint",
    "domainFamily": "multimodal",
    "title": "Synchronized Audiovisual Encoder (PE-Audio-Video / AV-HuBERT)",
    "priority": "P6",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.contrastive_alignment",
      "objective.masked_token_prediction"
    ],
    "taskHeads": [
      "head.embedding_pooling"
    ],
    "modelTypes": [
      "pe_audio",
      "pe_audio_video",
      "pe_video",
      "av_hubert"
    ],
    "architectures": [
      "PEAudioModel",
      "PEAudioVideoModel",
      "PEVideoModel",
      "AVHubertModel"
    ],
    "tensorPatterns": [
      "audio_tower",
      "video_tower",
      "av_fusion",
      "masked_cluster"
    ],
    "pipelineTags": [
      "video-classification"
    ],
    "repoKeywords": [
      "av-hubert",
      "pe-audio-video",
      "audiovisual"
    ],
    "stages": [
      {
        "id": "av_vid",
        "label": "Frame-Rate Lip / Scene Video Spatiotemporal Stream",
        "badge": "VIDEO STREAM",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, T_fps, N_p, D]",
        "formula": "Z_vid = ResNet3D_ViT(VideoFrames)",
        "summary": "Extracts lip-movement and visual scene features at video frame rate (25-30 fps) for frame-accurate audiovisual alignment.",
        "subModules": [
          "3D Lip/Scene Conv",
          "Spatial Video ViT",
          "25Hz Feature Pool"
        ],
        "tensorPatterns": [
          "video_encoder",
          "visual_frontend"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "av_aud",
        "label": "Synchronized Mel / Acoustic Audio Stream (Resampled to Frame Rate)",
        "badge": "AUDIO STREAM",
        "opKind": "spectral",
        "componentKind": "audio_frontend",
        "shapeExpr": "[B, T_fps, D]",
        "formula": "Z_aud = AlignFPS(AudioEnc(LogMel(audio)))",
        "summary": "Processes speech acoustics and resamples features cleanly to align temporally step-for-step with video frames.",
        "subModules": [
          "Log-Mel Spectrogram",
          "Audio Conv Stem",
          "FPS Temporal Sync"
        ],
        "tensorPatterns": [
          "audio_encoder",
          "audio_frontend"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "av_joint",
        "label": "Temporally Synchronized Audiovisual Cross-Attention Trunk",
        "badge": "AV CROSS-ATTN",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, T_fps, D]",
        "formula": "H_av = CrossAttn(SelfAttn(Concat_or_Sum(Z_vid, Z_aud)))",
        "summary": "Synchronized audiovisual attention leverages both acoustic formants and visual lip kinematics under heavy background noise.",
        "subModules": [
          "Temporal Mask Dropout",
          "Audiovisual Co-Attn",
          "Multimodal FFN"
        ],
        "tensorPatterns": [
          "av_transformer",
          "cross_attn",
          "encoder\\.layers"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "av_vid",
          "av_aud"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "av_head",
        "label": "Joint Audiovisual Speech / Event / Contrastive Head",
        "badge": "AV OUTPUT",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, T_or_1, K]",
        "formula": "logits = AV_Head(H_av)",
        "summary": "Emits robust AV-ASR transcriptions, active-speaker lip sync detections, or contrastive audio-video retrieval vectors.",
        "subModules": [
          "Pooling / Seq Proj",
          "CTC or InfoNCE Head",
          "Synced Prediction"
        ],
        "tensorPatterns": [
          "proj",
          "ctc_head",
          "classifier"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "av_joint"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "multimodal.spatial_3d_language",
    "domainFamily": "multimodal",
    "title": "3D Point Cloud / Scene Language Model (PointLLM / 3D-LLM / Chat-3D)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.causal_next_token"
    ],
    "modelTypes": [
      "pointllm",
      "3d_llm",
      "chat3d"
    ],
    "architectures": [
      "PointLLMForCausalLM",
      "ThreeDLLMModel"
    ],
    "tensorPatterns": [
      "point_backbone",
      "point_proj",
      "point_patch"
    ],
    "pipelineTags": [
      "text-generation"
    ],
    "repoKeywords": [
      "pointllm",
      "3d-llm",
      "chat-3d"
    ],
    "stages": [
      {
        "id": "s3l_geo",
        "label": "3D Point Cloud Farthest-Point Sampling & Point-BERT Tokenizer",
        "badge": "3D POINT CLOUD",
        "opKind": "spatial",
        "componentKind": "spatial_3d",
        "shapeExpr": "[B, N_3d, D_p]",
        "formula": "P_tok = PointNetMini(GroupKNN(XYZ, RGB)) + Pos3D(Centroid)",
        "summary": "Samples 3D surface patches around keypoints via FPS+kNN and encodes metric XYZ geometry and colors into point tokens.",
        "subModules": [
          "FPS Keypoint Sample",
          "Local kNN PointNet",
          "Metric 3D Pos Embed"
        ],
        "tensorPatterns": [
          "point_backbone",
          "point_proj"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "width D_enc"
      },
      {
        "id": "s3l_tok",
        "label": "3D Object/Scene Tokens Projected + Text Instruction Embed",
        "badge": "3D-TEXT ALIGN",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, N_3d+L_txt, D_llm]",
        "formula": "H_0 = Splice(Embed(text), <point>, MLP(P_tok))",
        "summary": "Projects 3D geometric tokens into the LLM embedding space alongside spatial instructions.",
        "subModules": [
          "Text Tokenizer",
          "3D-to-LLM MLP",
          "Spatial Token Splice"
        ],
        "tensorPatterns": [
          "embed_tokens",
          "point_projector"
        ],
        "previewKind": "causal",
        "column": "right",
        "edgesFrom": [
          "s3l_geo"
        ],
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "s3l_llm",
        "label": "Causal LLM Decoder Reasoning Over 3D Points & Language",
        "badge": "SPATIAL LLM",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, S, D_llm]",
        "formula": "H = CausalLLM_L(H_0)",
        "summary": "Applies L causal transformer layers over unified <point> + word tokens to reason about 3D distance, occlusion, and containment.",
        "subModules": [
          "Spatial-Language Attn",
          "SwiGLU MLP",
          "Causal Decoder Stack"
        ],
        "tensorPatterns": [
          "model\\.layers",
          "self_attn"
        ],
        "previewKind": "causal",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 32,
        "edgesFrom": [
          "s3l_tok"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "s3l_head",
        "label": "3D Spatial Captioning, Referring Grounding & 3D BBox Head",
        "badge": "3D BBOX / TEXT",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, S, V]",
        "formula": "out = LM_Head_and_BBox(H)",
        "summary": "Outputs free-form 3D scene descriptions, affordance explanations, or numeric 3D oriented bounding boxes.",
        "subModules": [
          "Final Norm",
          "Language / Coords",
          "3D Box Parsing"
        ],
        "tensorPatterns": [
          "lm_head",
          "bbox_head"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "s3l_llm"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "multimodal.sensor_fusion",
    "domainFamily": "multimodal",
    "title": "Autonomous Camera + LiDAR + Radar BEV Sensor Fusion (BEVFusion / TransFuser)",
    "priority": "P6",
    "status": "declarative_preview",
    "taskHeads": [
      "head.object_detection",
      "head.semantic_segmentation"
    ],
    "modelTypes": [
      "bevfusion",
      "transfuser",
      "unifusion"
    ],
    "architectures": [
      "BEVFusionModel",
      "TransFuserModel"
    ],
    "tensorPatterns": [
      "vtransform",
      "lidar_backbone",
      "fuser",
      "bev_head"
    ],
    "pipelineTags": [
      "object-detection"
    ],
    "repoKeywords": [
      "bevfusion",
      "transfuser",
      "bev-fusion"
    ],
    "stages": [
      {
        "id": "sf_cam",
        "label": "Multi-Camera Surround 2D Backbone & View-Transform Lifting (2D -> BEV)",
        "badge": "CAM -> BEV LIFT",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, C_bev, H_bev, W_bev]",
        "formula": "F_bev_cam = LSS_or_BEVFormer_Lift(Backbone2D(Imgs_6cam))",
        "summary": "Extracts surround-view features across N=6 cameras and lifts rays via depth distribution or 3D BEV queries onto the ego-car Bird-Eye-View grid.",
        "subModules": [
          "6-Cam ResNet/Swin",
          "Ray Depth Lift",
          "Camera BEV Splat"
        ],
        "tensorPatterns": [
          "img_backbone",
          "view_transformer"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "sf_lid",
        "label": "LiDAR Sparse 3D Voxel / Pillar Scatter into Metric BEV Grid",
        "badge": "LIDAR BEV VOXEL",
        "opKind": "spatial",
        "componentKind": "spatial_3d",
        "shapeExpr": "[B, C_lid, H_bev, W_bev]",
        "formula": "F_bev_lid = HeightFlatten(SparseConv3D(Voxelize(LiDAR_XYZ)))",
        "summary": "Voxelizes raw 3D LiDAR point sweeps via sparse 3D convs and compresses Z-height into a metric ego-aligned BEV feature grid.",
        "subModules": [
          "Sparse 3D Hash Conv",
          "BEV Height Scatter",
          "Point Density Norm"
        ],
        "tensorPatterns": [
          "pts_voxel_encoder",
          "pts_middle_encoder"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "width D_enc"
      },
      {
        "id": "sf_fuse",
        "label": "Unified Bird-Eye-View Cross-Sensor Fuser & Spatial Transformer",
        "badge": "BEV SENSOR FUSER",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, C_fuse, H_bev, W_bev]",
        "formula": "F_bev = BEV_Fuser_ConvAttn(Concat(F_bev_cam, F_bev_lid))",
        "summary": "Spatially fuses dense camera semantics with exact LiDAR metric geometry in shared Bird-Eye-View coordinates.",
        "subModules": [
          "Sensor Alignment",
          "Deformable BEV Attn",
          "Fused BEV Pyramid"
        ],
        "tensorPatterns": [
          "fusion_layer",
          "pts_backbone"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "sf_cam",
          "sf_lid"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "sf_head",
        "label": "Multi-Task 3D Detection Boxes, Vectorized Map & Trajectory Head",
        "badge": "3D PERCEPTION HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_queries, 10+C]",
        "formula": "Det3D, Map, Plan = BEV_TaskHeads(F_bev)",
        "summary": "Predicts 3D bounding boxes, velocities, lane topology, and planned ego-vehicle waypoints in real time.",
        "subModules": [
          "3D Object Queries",
          "Map & Occupancy",
          "Motion Trajectory Out"
        ],
        "tensorPatterns": [
          "pts_bbox_head",
          "map_head",
          "planning_head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "sf_fuse"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  }
] as SubfamilyCatalogEntry[]
