import type { SubfamilyCatalogEntry } from '../../../engine/domains/types'

export const SUBFAMILIES = [
  {
    "id": "audio.asr_seq2seq",
    "domainFamily": "audio",
    "title": "Audio Encoder-Decoder ASR (Whisper / Moonshine / Seamless)",
    "priority": "P2",
    "status": "verified_template",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.causal_next_token"
    ],
    "taskHeads": [
      "head.asr_ctc",
      "head.sequence_classification"
    ],
    "modelTypes": [
      "whisper",
      "whisper-large-v3-turbo",
      "moonshine",
      "seamless_m4t",
      "speech_to_text"
    ],
    "architectures": [
      "WhisperForConditionalGeneration",
      "WhisperModel",
      "MoonshineForConditionalGeneration",
      "Speech2TextForConditionalGeneration"
    ],
    "configKeys": [
      "num_mel_bins"
    ],
    "pipelineTags": [
      "automatic-speech-recognition"
    ],
    "repoKeywords": [
      "whisper",
      "moonshine",
      "sensevoice",
      "paraformer"
    ],
    "stages": [
      {
        "id": "aud_front",
        "label": "Audio 80/128-Bin Log-Mel & 2x Strided Conv1d Stem",
        "badge": "MEL + CONV STEM",
        "opKind": "spectral",
        "componentKind": "audio_frontend",
        "shapeExpr": "[B, T/2, D]",
        "formula": "H_0 = Gelu(Conv1d_s2(Gelu(Conv1d_s1(LogMel(audio))))) + SinPos",
        "summary": "Extracts Log-Mel spectrograms at 100Hz and compresses via two Conv1d layers (stride 2) to 50Hz acoustic frames.",
        "subModules": [
          "80/128-Bin Log-Mel",
          "2x Strided Conv1d",
          "Sinusoidal Audio Pos"
        ],
        "tensorPatterns": [
          "encoder\\.conv1",
          "encoder\\.conv2",
          "embed_positions"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "aud_enc",
        "label": "Bidirectional Acoustic Transformer Encoder (Whisper)",
        "badge": "AUDIO ENCODER",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, T/2, D]",
        "formula": "Z_enc = AcousticTransformer_L(H_0)",
        "summary": "Bidirectional full-context self-attention encoder maps 30-second audio windows into phonetic & prosodic memory.",
        "subModules": [
          "Acoustic Self-Attn",
          "Audio Encoder MLP",
          "Encoder LayerNorm"
        ],
        "tensorPatterns": [
          "encoder\\.layers"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "repeatCountKey": "encoder_layers",
        "defaultRepeatCount": 32,
        "edgesFrom": [
          "aud_front"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)",
        "subSteps": [
          {
            "id": "aud_enc_stft",
            "label": "Log-Mel & Conv1d Subsample",
            "badge": "CONV",
            "formula": "H_0 = GELU(Conv1d_s2(Mel))",
            "shapeExpr": "[B, T/2, D_enc]",
            "summary": "Compresses 100 Hz mel frames to 50 Hz acoustic tokens."
          },
          {
            "id": "aud_enc_attn",
            "label": "Bidirectional Acoustic Self-Attn",
            "badge": "ATTN",
            "formula": "Z = MHA(LN(H)) + H",
            "shapeExpr": "[B, T/2, D_enc]",
            "summary": "Models full 30s phonetic context across all acoustic frames."
          }
        ]
      },
      {
        "id": "aud_dec",
        "label": "Causal Cross-Attention Transcript Decoder (Timestamps & Lang)",
        "badge": "XATTN DECODER",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, L_txt, D]",
        "formula": "H_dec = CrossAttn(CausalSelfAttn(Y), K_V=Z_enc)",
        "summary": "Decodes language tags, timestamp tokens, and text transcripts via causal self-attention and cross-attention over acoustic memory Z_enc.",
        "subModules": [
          "Prompt & Causal Self-Attn",
          "Encoder-Decoder Cross-Attn",
          "Decoder FFN"
        ],
        "tensorPatterns": [
          "decoder\\.layers",
          "encoder_attn"
        ],
        "previewKind": "causal",
        "column": "right",
        "repeatCountKey": "decoder_layers",
        "defaultRepeatCount": 32,
        "edgesFrom": [
          "aud_enc"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "aud_head",
        "label": "Multilingual ASR Token & Timestamp Vocab Head",
        "badge": "TRANSCRIPT HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, L_txt, V]",
        "formula": "logits = Norm(H_dec) * W_vocab^T",
        "summary": "Projects decoder states into multilingual BPE subwords and 20ms timestamp bins for end-to-end transcription/translation.",
        "subModules": [
          "Decoder Final Norm",
          "Tied Token Logits",
          "Timestamp Beam Decode"
        ],
        "tensorPatterns": [
          "proj_out"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "aud_dec"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "libraryNames": [
      "funasr"
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "audio.waveform_ssl_encoder",
    "domainFamily": "audio",
    "title": "Waveform SSL Acoustic Encoder (Wav2Vec2 / WavLM / HuBERT)",
    "priority": "P2",
    "status": "verified_template",
    "trainingObjectives": [
      "objective.masked_token_prediction",
      "objective.contrastive_alignment"
    ],
    "taskHeads": [
      "head.asr_ctc",
      "head.sequence_classification",
      "head.embedding_pooling"
    ],
    "modelTypes": [
      "wav2vec2",
      "wavlm",
      "hubert",
      "sew",
      "sew-d",
      "unispeech",
      "unispeech-sat",
      "data2vec-audio",
      "wav2vec2-bert",
      "wav2vec2-conformer",
      "clvp"
    ],
    "architectures": [
      "Wav2Vec2ForCTC",
      "Wav2Vec2Model",
      "WavLMModel",
      "HubertModel"
    ],
    "configKeys": [
      "feat_extract_norm",
      "conv_dim",
      "conv_stride"
    ],
    "repoKeywords": [
      "wav2vec",
      "wavlm",
      "hubert"
    ],
    "stages": [
      {
        "id": "w2v_fe",
        "label": "7-Stage Raw 16kHz Waveform 1D CNN Feature Extractor",
        "badge": "WAVEFORM CNN",
        "opKind": "spectral",
        "componentKind": "audio_frontend",
        "shapeExpr": "[B, T/320, 512]",
        "formula": "Z_fe = Conv1d_7Stage(waveform_16kHz); MaskSpan(Z_fe)",
        "summary": "Compresses 16kHz raw pressure waves 320x down to 50Hz latent frames (20ms stride) with relative grouped conv position embeddings.",
        "subModules": [
          "Raw Waveform Frame",
          "7-Stage Strided Conv1d",
          "Grouped Conv Pos"
        ],
        "tensorPatterns": [
          "feature_extractor",
          "feature_projection",
          "pos_conv_embed"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "w2v_tr",
        "label": "Bidirectional Gated Relative-Pos SSL Transformer (WavLM / HuBERT)",
        "badge": "SSL TRANSFORMER",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, T/320, D]",
        "formula": "C = BidirectionalRelPosTransformer_L(Proj(Z_fe))",
        "summary": "Contextualizes masked and unmasked acoustic frames across full utterances using bidirectional self-attention + relative bias.",
        "subModules": [
          "Gated RelPos Bias",
          "Bidirectional MHSA",
          "SSL Transformer MLP"
        ],
        "tensorPatterns": [
          "encoder\\.layers"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 24,
        "edgesFrom": [
          "w2v_fe"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "w2v_quant",
        "label": "Product / Gumbel Latent Contrastive Quantization View (SSL)",
        "badge": "SSL CODEBOOKS",
        "opKind": "latent",
        "componentKind": "rvq_codebook",
        "shapeExpr": "[B, T/320, D]",
        "formula": "q = GumbelQuantize(Z_fe) or KMeansUnit(C)",
        "summary": "Quantizes local acoustic frames into discrete phonetic targets for masked contrastive (Wav2Vec2) or discrete unit prediction (HuBERT).",
        "subModules": [
          "Gumbel / K-Means Targets",
          "Codebook Commitment",
          "Contrastive Cosine Pool"
        ],
        "tensorPatterns": [
          "quantizer"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "edgesFrom": [
          "w2v_fe"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "w2v_head",
        "label": "CTC Phoneme/Character Head or Frozen Feature Readout",
        "badge": "CTC / UNIT HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, T/320, V_ctc]",
        "formula": "logits = Linear(C) -> CTC_Collapse(logits)",
        "summary": "Classifies framewise characters/phonemes via CTC blank-collapse decoding or exports contextual speech representations.",
        "subModules": [
          "Framewise Dropout Proj",
          "CTC Vocabulary Logits",
          "Blank Deduplication"
        ],
        "tensorPatterns": [
          "lm_head",
          "projector"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "w2v_tr",
          "w2v_quant"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "audio_codec(Q * K * D + conv)"
  },
  {
    "id": "audio.conformer_transducer",
    "domainFamily": "audio",
    "title": "FastConformer / Conformer ASR (CTC / RNN-T / TDT)",
    "priority": "P2",
    "status": "declarative_preview",
    "taskHeads": [
      "head.asr_transducer",
      "head.asr_ctc"
    ],
    "modelTypes": [
      "parakeet_ctc",
      "parakeet_rnnt",
      "parakeet_tdt",
      "lasr_ctc",
      "nemotron_asr_streaming",
      "omniasr",
      "cohere_asr",
      "moonshine_streaming",
      "fun_asr_nano",
      "cohere_asr_v2"
    ],
    "libraryNames": [
      "nemo",
      "espnet"
    ],
    "repoKeywords": [
      "parakeet",
      "conformer",
      "fastconformer",
      "canary-1b",
      "cohere-transcribe"
    ],
    "stages": [
      {
        "id": "conf_sub",
        "label": "8x Depthwise Strided Conv2d Acoustic Subsampling",
        "badge": "8X SUBSAMPLE",
        "opKind": "spectral",
        "componentKind": "audio_frontend",
        "shapeExpr": "[B, T/8, D]",
        "formula": "H_0 = DwStridedConv2d_8x(LogMel) + ShawRelPos",
        "summary": "Reduces 10ms spectrogram frames by 8x (to 80ms acoustic tokens) with causal/chunked depthwise separable convolutions.",
        "subModules": [
          "Log-Mel Framing",
          "8x Depthwise Conv2d",
          "Chunk RelPos Index"
        ],
        "tensorPatterns": [
          "pre_encode",
          "subsampling"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "conf_conv",
        "label": "Macaron Conformer Depthwise Convolution & Local Mixing Module",
        "badge": "CONFORMER CONV",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, T/8, D]",
        "formula": "H_c = PointwiseConv -> GLU -> DepthwiseConv(k=9/31) -> Swish -> PWConv",
        "summary": "Applies local translation-invariant depthwise separable 1D convolutions (kernel 9 or 31) with GLU gating inside every Macaron block.",
        "subModules": [
          "Pointwise Expand + GLU",
          "1D Depthwise Conv",
          "Batch/LayerNorm + Swish"
        ],
        "tensorPatterns": [
          "conv_module",
          "depthwise_conv"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 17,
        "edgesFrom": [
          "conf_sub"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "conf_blk",
        "label": "Macaron Half-FFN + Relative Self-Attention Backbone",
        "badge": "CONFORMER MHSA",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, T/8, D]",
        "formula": "y = x + 0.5*FFN1 -> MHSA_RelPos -> ConvMod -> 0.5*FFN2 -> LN",
        "summary": "Sandwiches relative-position Multi-Head Self-Attention and ConvModule between twin half-step FFN layers.",
        "subModules": [
          "Half-Step FFN 1 & 2",
          "Relative-Pos MHSA",
          "Macaron LayerNorm"
        ],
        "tensorPatterns": [
          "self_attn",
          "feed_forward1",
          "feed_forward2"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 17,
        "edgesFrom": [
          "conf_conv"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "conf_joint",
        "label": "CTC / RNN-T / Token-and-Duration Transducer (TDT) Joint Head",
        "badge": "RNN-T / TDT HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, T/8, U, V+D_dur]",
        "formula": "J = ReLU(EncProj(h_t) + PredNet(y_{<u})) -> TokenLogits + DurLogits",
        "summary": "Fuses encoder acoustic frames with label prediction network to emit tokens plus optional TDT multi-frame duration skips.",
        "subModules": [
          "Encoder + Predictor Merge",
          "Token Logits",
          "TDT Duration Skip"
        ],
        "tensorPatterns": [
          "joint",
          "decoder",
          "ctc_head"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "conf_blk"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "audio.fastconformer_aed",
    "domainFamily": "audio",
    "title": "FastConformer Attention Encoder-Decoder (Canary)",
    "priority": "P2",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "modelTypes": [
      "canary"
    ],
    "architectures": [
      "CanaryForConditionalGeneration"
    ],
    "stages": [
      {
        "id": "ca_sub",
        "label": "8x Depthwise FastConformer Subsampling + Task/Lang Prompts",
        "badge": "8X SUBSAMPLE",
        "opKind": "spectral",
        "componentKind": "audio_frontend",
        "shapeExpr": "[B, T/8, D]",
        "formula": "H_0 = DwConv2d_8x(LogMel) + RelPos",
        "summary": "Compresses 10ms Mel frames 8x into compact acoustic vectors while preserving phoneme boundaries.",
        "subModules": [
          "Log-Mel Stem",
          "8x Depthwise Subsample",
          "Relative Positional Emb"
        ],
        "tensorPatterns": [
          "encoder\\.pre_encode"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "ca_enc",
        "label": "FastConformer Bidirectional Encoder Stack (Canary)",
        "badge": "FASTCONFORMER",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, T/8, D]",
        "formula": "Z_enc = FastConformer_L(H_0)",
        "summary": "Runs Macaron attention + depthwise conv Conformer blocks over the compressed audio sequence.",
        "subModules": [
          "RelPos Conformer MHSA",
          "Kernel-9 Depthwise Conv",
          "Macaron Twin FFN"
        ],
        "tensorPatterns": [
          "encoder\\.layers"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "repeatCountKey": "encoder_layers",
        "defaultRepeatCount": 24,
        "edgesFrom": [
          "ca_sub"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "ca_dec",
        "label": "Multitask Cross-Attention Transformer Decoder (ASR / AST)",
        "badge": "TASK XATTN DEC",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, L_txt, D]",
        "formula": "H_dec = CrossAttn(CausalAttn([<src>, <task>, <tgt>, Y]), Z_enc)",
        "summary": "Conditions autoregressive generation on explicit control tokens (<en>, <transcribe>/<translate>, <pnc>) while cross-attending Z_enc.",
        "subModules": [
          "Task Control Tokens",
          "Encoder-Decoder Cross-Attn",
          "Causal Transcript FFN"
        ],
        "tensorPatterns": [
          "transf_decoder",
          "cross_attention"
        ],
        "previewKind": "causal",
        "column": "right",
        "repeatCountKey": "decoder_layers",
        "defaultRepeatCount": 24,
        "edgesFrom": [
          "ca_enc"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "ca_head",
        "label": "Multi-Language SentencePiece Transcript & Translation Head",
        "badge": "AED VOCAB HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, L_txt, V]",
        "formula": "logits = Linear(H_dec)",
        "summary": "Outputs punctuated ASR transcripts or translated text across supported European/global languages.",
        "subModules": [
          "Final Norm",
          "SentencePiece Logits",
          "Greedy / Beam Out"
        ],
        "tensorPatterns": [
          "log_softmax",
          "proj"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "ca_dec"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "audio.mel_patch_encoder",
    "domainFamily": "audio",
    "title": "Spectrogram 2D Patch Encoder (AST / BEATs / HTSAT)",
    "priority": "P2",
    "status": "declarative_preview",
    "taskHeads": [
      "head.sequence_classification",
      "head.embedding_pooling"
    ],
    "modelTypes": [
      "audio-spectrogram-transformer",
      "ast",
      "beats",
      "htsat"
    ],
    "architectures": [
      "ASTForAudioClassification",
      "ASTModel"
    ],
    "stages": [
      {
        "id": "ast_patch",
        "label": "2D Time-Frequency 16x16 Spectrogram Patch Tokenizer",
        "badge": "SPEC PATCHES",
        "opKind": "spectral",
        "componentKind": "audio_frontend",
        "shapeExpr": "[B, N_tf, D]",
        "formula": "Z_0 = [CLS; Distill] + PatchConv2d(LogMel_128xT) + Pos2D",
        "summary": "Treats the 128-bin Mel spectrogram as a 2D time-frequency image and slices overlapping/non-overlapping 16x16 patches.",
        "subModules": [
          "128-Bin Log-Mel",
          "16x16 Time-Freq Patch",
          "2D Time-Freq Pos"
        ],
        "tensorPatterns": [
          "embeddings\\.patch_embeddings"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "ast_enc",
        "label": "Bidirectional Audio Spectrogram ViT Encoder (AST / BEATs)",
        "badge": "SPEC VIT STACK",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_tf, D]",
        "formula": "H = ViT_L(Z_0)",
        "summary": "Attends globally across all time windows and frequency bands simultaneously to correlate harmonic overtones and temporal rhythms.",
        "subModules": [
          "Global Time-Freq MHSA",
          "Pre-Norm ViT MLP",
          "Semantic CLS Refinement"
        ],
        "tensorPatterns": [
          "encoder\\.layer"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "ast_patch"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "ast_quant",
        "label": "Discrete Acoustic Tokenizer Supervision (BEATs Iteratives)",
        "badge": "BEATs CODEBOOK",
        "opKind": "latent",
        "componentKind": "rvq_codebook",
        "shapeExpr": "[B, N_tf, D]",
        "formula": "target_id = AcousticTokenizer(Patch)",
        "summary": "Self-supervised acoustic tokenizers cluster patch representations into discrete semantic sound classes during pretraining.",
        "subModules": [
          "Acoustic Tokenizer Lookup",
          "Patch Masked Cluster",
          "Semantic Alignment"
        ],
        "tensorPatterns": [
          "predictor",
          "quantizer"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "edgesFrom": [
          "ast_patch"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "ast_head",
        "label": "Multi-Label AudioSet Event Classification / Embedding Head",
        "badge": "EVENT / CLAP HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, 527]",
        "formula": "p_events = Sigmoid(MLP(LayerNorm(H[0])))",
        "summary": "Predicts multi-label acoustic events (speech, music, siren, dog) or L2 embeddings for retrieval.",
        "subModules": [
          "CLS / Attention Pool",
          "527-Class Classifier",
          "Multi-Label Sigmoid"
        ],
        "tensorPatterns": [
          "classifier"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "ast_enc",
          "ast_quant"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "audio.neural_codec_rvq_fsq",
    "domainFamily": "audio",
    "title": "Neural Audio Codec (Mimi / EnCodec / DAC / LiquidCodec)",
    "priority": "P2",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.vq_latent"
    ],
    "modelTypes": [
      "mimi",
      "encodec",
      "dac",
      "snac",
      "xcodec",
      "xcodec2",
      "neucodec",
      "liquid_codec",
      "wavtokenizer"
    ],
    "architectures": [
      "EncodecModel",
      "DacModel",
      "MimiModel"
    ],
    "configKeys": [
      "num_quantizers+sampling_rate",
      "num_quantizers+sample_rate",
      "codebook_size+sampling_rate",
      "codebook_size+sample_rate",
      "quantization_levels"
    ],
    "stages": [
      {
        "id": "cod_enc",
        "label": "Streaming Causal SEANet Conv1d + Snake/ELU Downsampler",
        "badge": "SEANET ENCODER",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, D_z, T_frame]",
        "formula": "z = CausalSEANet_Enc(waveform_24kHz) [stride 2x4x5x6x8]",
        "summary": "Compresses 24kHz mono/stereo waveforms ~320x-1920x via nested dilated residual units and strided Conv1d bottlenecks.",
        "subModules": [
          "Causal Conv1d Stem",
          "Dilated ResUnits",
          "Strided Downsample"
        ],
        "tensorPatterns": [
          "encoder\\.layers"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 4,
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "cod_trans",
        "label": "Optional Semantic Transformer Bottleneck (Mimi Split-RVQ)",
        "badge": "LATENT TR",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, D_z, T_frame]",
        "formula": "z_tr = CausalTransformer(z)",
        "summary": "Contextualizes encoder frames with causal attention so Level-1 tokens capture linguistic meaning before quantization.",
        "subModules": [
          "Causal Frame Attn",
          "Width Norm",
          "Semantic Conditioning"
        ],
        "tensorPatterns": [
          "encoder_transformer"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 8,
        "edgesFrom": [
          "cod_enc"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "cod_quant",
        "label": "Multi-Book RVQ / Split-RVQ / FSQ Vector Quantizer",
        "badge": "RVQ / FSQ",
        "opKind": "latent",
        "componentKind": "rvq_codebook",
        "shapeExpr": "[B, Q_books, T_frame]",
        "formula": "z_q = SemVQ(z_tr)_1 + sum_{q=2..Q} AcousticRVQ(r_{q-1})_q",
        "summary": "Discretizes continuous latents into stacked parallel integer streams (e.g. 8-32 codebooks at 12.5-75Hz) or scalar FSQ bins.",
        "subModules": [
          "Semantic Level-1 Book",
          "Acoustic Residual Books",
          "Quantized Reconstruct"
        ],
        "tensorPatterns": [
          "quantizer\\.semantic_residual",
          "quantizer\\.acoustic_residual"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "cod_trans"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "cod_dec",
        "label": "Mirrored SEANet ConvTranspose1d / Vocos Waveform Decoder",
        "badge": "WAVE DECODER",
        "opKind": "renderer",
        "componentKind": "vocoder_synth",
        "shapeExpr": "[B, 1, T_samples]",
        "formula": "wav_hat = SEANet_Dec(z_q)",
        "summary": "Reconstructs crisp continuous audio waveforms from summed quantized embeddings using upsampling ConvTranspose1d blocks.",
        "subModules": [
          "Upsample ConvTranspose1d",
          "Periodic / Snake ResBlocks",
          "Reconstructed Waveform"
        ],
        "tensorPatterns": [
          "decoder\\.layers"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "cod_quant"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "audio_codec(Q * K * D + conv)"
  },
  {
    "id": "audio.ar_codec_tts_music",
    "domainFamily": "audio",
    "title": "Autoregressive Codec TTS & Music LM (Qwen3-TTS / MusicGen / OmniVoice)",
    "priority": "P2",
    "status": "declarative_preview",
    "compatibilityAliases": [
      "audio.neural_codec_language_model"
    ],
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "modelTypes": [
      "qwen3_tts",
      "omnivoice",
      "musicgen",
      "musicgen_melody",
      "audiogen",
      "audiolm",
      "valle",
      "bark",
      "parler_tts",
      "fish_speech",
      "chatterbox",
      "dual_ar",
      "yue2"
    ],
    "architectures": [
      "MusicgenForConditionalGeneration",
      "OmniVoice",
      "Qwen3TTSForConditionalGeneration",
      "BarkModel"
    ],
    "configKeys": [
      "audio_vocab_size",
      "audio_codebook_weights"
    ],
    "repoKeywords": [
      "musicgen",
      "omnivoice",
      "qwen3-tts",
      "parler",
      "chatterbox",
      "fish-speech",
      "openaudio",
      "audiogen",
      "yue2",
      "tortoise-tts",
      "voxcpm",
      "zonos",
      "orpheus",
      "llasa",
      "neutts",
      "outetts",
      "maya1",
      "melotts",
      "piper-voices"
    ],
    "stages": [
      {
        "id": "ctts_cond",
        "label": "Text Prompt & Reference Speaker Embedding + Delay Codecs",
        "badge": "TEXT + SPEAKER",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, L_p+T, D]",
        "formula": "E_0 = TextEmb(prompt) + Sum_q Embed_q(DelayPattern(c_{t-q}))",
        "summary": "Encodes text script, style/emotion prompt, and diagonally shifted codec token history across Q codebooks.",
        "subModules": [
          "Text / Style Embed",
          "Codebook Sum + Delay",
          "Audio Pos Embed"
        ],
        "tensorPatterns": [
          "text_embedding",
          "embeddings",
          "conditioner"
        ],
        "previewKind": "causal",
        "column": "left",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "ctts_xattn",
        "label": "Optional Text / Audio Conditioning Cross-Attention Bridge",
        "badge": "PROMPT XATTN",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, T, D]",
        "formula": "H_cond = CrossAttn(Q=H_ar, K_V=Enc(PromptText))",
        "summary": "Aligns acoustic generation frames dynamically with text syllables or music descriptions (T5/Qwen condition).",
        "subModules": [
          "Audio Frame Queries",
          "Text Prompt Cross-Attn",
          "Alignment Gating"
        ],
        "tensorPatterns": [
          "cross_attn",
          "encoder_attn"
        ],
        "previewKind": "causal",
        "column": "right",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "ctts_cond"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "ctts_ar",
        "label": "Autoregressive Delay-Pattern / MTP Codec Transformer LM",
        "badge": "AR CODEC LM",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, T, D]",
        "formula": "logits_{t, q} = Linear_q(CausalLM_L(H_t))",
        "summary": "Predicts next multi-codebook acoustic frame tuples step by step along temporal sequence T.",
        "subModules": [
          "Causal AR Self-Attn",
          "SwiGLU / GELU FFN",
          "KV-Cached Generation"
        ],
        "tensorPatterns": [
          "decoder\\.layers",
          "model\\.layers"
        ],
        "previewKind": "causal",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 24,
        "edgesFrom": [
          "ctts_cond",
          "ctts_xattn"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "ctts_voc",
        "label": "Multi-Codebook Acoustic Codec -> Waveform Synthesizer",
        "badge": "CODEC VOCODER",
        "opKind": "renderer",
        "componentKind": "vocoder_synth",
        "shapeExpr": "[B, C, T_samples]",
        "formula": "wav = CodecDecode(c_{1:T, 1:Q})",
        "summary": "Sums generated codebook tables and synthesizes high-fidelity speech or 32kHz/44.1kHz stereo music.",
        "subModules": [
          "Codebook Lookup Sum",
          "Dilated MRF Upsample",
          "Continuous Audio Out"
        ],
        "tensorPatterns": [
          "audio_encoder",
          "codec_decoder",
          "linears"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "ctts_ar"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "libraryNames": [
      "audiocraft",
      "chatterbox",
      "voxcpm",
      "zonos"
    ],
    "paramFormula": "audio_codec(Q * K * D + conv)"
  },
  {
    "id": "audio.conversational_speech_ar",
    "domainFamily": "audio",
    "title": "Backbone + Depth Dual-AR Speech Model (CSM / Dia / Moshi)",
    "priority": "P2",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "modelTypes": [
      "csm",
      "dia",
      "higgs_audio_v2",
      "moshi_depth",
      "gradium_phonon_tts",
      "stt",
      "tts"
    ],
    "architectures": [
      "CsmForConditionalGeneration"
    ],
    "stages": [
      {
        "id": "csar_in",
        "label": "Interleaved Multimodal Dialogue Turn & Frame-Code Embedding",
        "badge": "TURN + CODE EMB",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, T_turn, D_big]",
        "formula": "E_t = TextEmb(word_t) + sum_{q=0..Q} AudioEmb_q(c_{t-1, q})",
        "summary": "Merges speaker-attributed text tokens and summed Q-book audio tokens from previous conversational frames into Backbone width D_big.",
        "subModules": [
          "Speaker Text Embed",
          "Summed Q-Code Embed",
          "Turn State Index"
        ],
        "tensorPatterns": [
          "backbone\\.embed_tokens",
          "audio_embeddings"
        ],
        "previewKind": "causal",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "csar_back",
        "label": "Large Temporal Backbone Transformer (Semantic c_0 + Context)",
        "badge": "TEMPORAL BACKBONE",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, T_turn, D_big]",
        "formula": "h_t = Backbone_L(E_{<=t}); c_{t,0} ~ Softmax(Head_0(h_t))",
        "summary": "Maintains full conversation history and outputs hidden context vector h_t plus primary semantic codebook c_0.",
        "subModules": [
          "Long-Context RoPE GQA",
          "Backbone FFN",
          "Level-0 Semantic Head"
        ],
        "tensorPatterns": [
          "backbone\\.layers",
          "codebook0_head"
        ],
        "previewKind": "causal",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 16,
        "edgesFrom": [
          "csar_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "csar_depth",
        "label": "Fast Inner Depth Transformer Predicting Fine Residual Books c_1..c_Q",
        "badge": "DEPTH AR DECODER",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, Q, D_small]",
        "formula": "for q in 1..Q: c_{t,q} ~ DepthLM(h_t, c_{t,0..q-1})",
        "summary": "Performs rapid inner auto-regression across codebook axis q = 1..Q inside ONE temporal frame to recover crisp voice timbre.",
        "subModules": [
          "Backbone Hidden Prefix",
          "Short Q-Step Attention",
          "Per-Level Output Heads"
        ],
        "tensorPatterns": [
          "decoder\\.layers",
          "audio_head"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "csar_back"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "csar_wav",
        "label": "Zero-Latency Mimi / Codec Streaming Waveform Decoder",
        "badge": "STREAM MIMI DEC",
        "opKind": "renderer",
        "componentKind": "vocoder_synth",
        "shapeExpr": "[B, 1, T_samples]",
        "formula": "wav_chunk_t = StreamingMimiDec(c_{t, 0..Q})",
        "summary": "Streams synthesized 80ms PCM speech chunks immediately per conversational frame for sub-200ms dialogue.",
        "subModules": [
          "Streaming Quant Lookup",
          "Causal SEANet Dec",
          "Low-Latency Speech Out"
        ],
        "tensorPatterns": [
          "codec_decoder",
          "mimi"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "csar_depth"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "libraryNames": [
      "moshi"
    ],
    "repoKeywords": [
      "kyutai/stt",
      "kyutai/tts",
      "moshiko"
    ],
    "paramFormula": "unet_conv(sum(3x3 * C^2))"
  },
  {
    "id": "audio.flow_diffusion_tts",
    "domainFamily": "audio",
    "title": "Flow-Matching / Diffusion TTS (F5-TTS / CosyVoice / VibeVoice)",
    "priority": "P2",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.flow_matching",
      "generative.diffusion_score"
    ],
    "modelTypes": [
      "f5_tts",
      "e2_tts",
      "matcha_tts",
      "cosyvoice",
      "xtts",
      "vibevoice",
      "pocket_tts",
      "vits"
    ],
    "repoKeywords": [
      "f5-tts",
      "cosyvoice",
      "matcha",
      "xtts",
      "vibevoice",
      "maskgct",
      "fastspeech2",
      "styletts2",
      "chattts",
      "mms-tts",
      "tacotron2"
    ],
    "stages": [
      {
        "id": "ftts_cond",
        "label": "Text / Phoneme Aligner & Reference Voice Conditioning",
        "badge": "TEXT + REF PROMPT",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, T_mel, D]",
        "formula": "C = PadAlign(TextEnc(chars)) + MaskPrompt(Mel_ref)",
        "summary": "Extends or aligns character/phoneme tokens to target duration alongside unmasked reference-speaker spectrogram prefixes.",
        "subModules": [
          "ConvNeXt Text Refine",
          "Masked Ref Audio Slice",
          "Flow Condition Pack"
        ],
        "tensorPatterns": [
          "text_embed",
          "input_embed"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "ftts_time",
        "label": "Continuous Flow Time Schedule (t in [0, 1])",
        "badge": "FLOW TIME SCHEDULE",
        "opKind": "embed",
        "componentKind": "timestep_schedule",
        "shapeExpr": "[B, D_t]",
        "formula": "t_emb = MLP(Sinusoid(t)); z_t = (1-t)*eps + t*x_1",
        "summary": "Samples continuous ODE integration timesteps bridging Gaussian noise x_0 to clean Mel frames x_1.",
        "subModules": [
          "Sinusoidal t Emb",
          "Flow Linear Time MLP",
          "Linear OT Interpolant"
        ],
        "tensorPatterns": [
          "time_embed"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "ftts_flow",
        "label": "Conditional Flow-Matching DiT Backbone (OT-CFM Velocity Field)",
        "badge": "FLOW-MATCHING DIT",
        "opKind": "attention",
        "componentKind": "dit_block",
        "shapeExpr": "[B, T_mel, D]",
        "formula": "v_theta = DiT_RoPE_AdaLN(z_t, C, t_emb); x_{t+dt} = x_t + dt*v_theta",
        "summary": "Predicts deterministic optimal-transport velocity trajectories across full sequences via AdaLN-Zero DiT blocks and RK4/Euler ODE steps.",
        "subModules": [
          "AdaLN-Zero Time Mod",
          "Zero-Shot Voice Cross/Self Attn",
          "Euler ODE Integration"
        ],
        "tensorPatterns": [
          "transformer_blocks",
          "dit"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "depth",
        "defaultRepeatCount": 22,
        "edgesFrom": [
          "ftts_cond",
          "ftts_time"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "ftts_voc",
        "label": "Vocos / BigVGAN Neural Vocoder Waveform Synthesis",
        "badge": "VOCOS / BIGVGAN",
        "opKind": "renderer",
        "componentKind": "vocoder_synth",
        "shapeExpr": "[B, 1, T_samples]",
        "formula": "wav = Vocoder(Mel_predicted)",
        "summary": "Converts predicted flow-matched Mel frames cleanly into natural zero-shot cloned speech waveforms.",
        "subModules": [
          "ConvNeXt / Up-Conv Stem",
          "Phase / Snake Harmonic Filter",
          "24kHz Cloned Speech"
        ],
        "tensorPatterns": [
          "vocoder"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "ftts_flow"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "libraryNames": [
      "f5-tts"
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "audio.neural_vocoder",
    "domainFamily": "audio",
    "title": "Neural Vocoder & Harmonic-Plus-iSTFT Synthesis (Kokoro / HiFi-GAN / BigVGAN)",
    "priority": "P2",
    "status": "declarative_preview",
    "taskHeads": [
      "head.vocoder"
    ],
    "modelTypes": [
      "hifigan",
      "bigvgan",
      "vocos",
      "istftnet",
      "styletts2",
      "speecht5_hifigan"
    ],
    "configKeys": [
      "istftnet",
      "plbert",
      "upsample_rates"
    ],
    "repoKeywords": [
      "kokoro",
      "hifigan",
      "bigvgan",
      "vocos"
    ],
    "stages": [
      {
        "id": "voc_plbert",
        "label": "Acoustic / Style / PLBERT Duration Conditioning Pre-Net",
        "badge": "STYLE + MEL COND",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, T_frame, D]",
        "formula": "H_0 = StyleAdaIN(DurationAlignedPhonemes_or_Mel, s_style)",
        "summary": "Prepares aligned Mel frames or StyleTTS/Kokoro linguistic-prosodic features modulated by speaker style vectors.",
        "subModules": [
          "PLBERT / Mel Input",
          "F0 Pitch + Energy Curve",
          "Speaker AdaIN Style"
        ],
        "tensorPatterns": [
          "bert",
          "predictor",
          "conv_pre"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "voc_conv",
        "label": "BiGRU / ConvNeXt Prosody & Pre-Vocoder Feature Refiner",
        "badge": "PROSODY STEM",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, T_frame, C_gen]",
        "formula": "H_1 = SnakeConvRes(BiLSTM_or_ConvNeXt(H_0))",
        "summary": "Shapes micro-prosodic timing, vibrato pitch harmonics, and channel expansion prior to time-domain upsampling.",
        "subModules": [
          "Temporal Pitch/Dur",
          "Spectral Feature Conv",
          "Channel Expand"
        ],
        "tensorPatterns": [
          "F0",
          "N",
          "decoder\\.encode"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "voc_plbert"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "voc_up",
        "label": "Multi-Period & Multi-Scale Residual Generator (HiFi-GAN / BigVGAN)",
        "badge": "MRF UPSAMPLER",
        "opKind": "renderer",
        "componentKind": "vocoder_synth",
        "shapeExpr": "[B, C_out, T_samples]",
        "formula": "H_wave, Spec_mag_phase = MRF_Snake(ConvTranspose1d(H_1))",
        "summary": "Expands 80Hz acoustic frames by 256x-300x using Multi-Receptive Field residual blocks and periodic Snake activations.",
        "subModules": [
          "ConvTranspose1d Cascade",
          "Periodic Snake Harmonics",
          "iSTFT / Direct Wave"
        ],
        "tensorPatterns": [
          "generator",
          "ups",
          "resblocks",
          "istft"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "voc_conv"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "voc_out",
        "label": "Final Phase Reconstruction / iSTFT / Wave Limiter Head",
        "badge": "AUDIO OUT",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, 1, T_samples]",
        "formula": "wav = Tanh_or_iSTFT(Spec_mag * exp(i * Spec_phase))",
        "summary": "Combines predicted Fourier magnitude & phase (or direct Conv1d output) into distortion-free speech waveform.",
        "subModules": [
          "Phase Normalization",
          "iSTFT / ConvPost",
          "24kHz PCM Audio"
        ],
        "tensorPatterns": [
          "conv_post",
          "stft"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "voc_up"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "audio_codec(Q * K * D + conv)"
  },
  {
    "id": "audio.diffusion_latent_and_dit",
    "domainFamily": "audio",
    "title": "Latent Audio & Music Diffusion DiT (Stable Audio / ACE-Step / AudioLDM)",
    "priority": "P4",
    "status": "verified_template",
    "generativeParadigms": [
      "generative.diffusion_score",
      "generative.flow_matching"
    ],
    "trainingObjectives": [
      "objective.reconstruction"
    ],
    "modelTypes": [
      "stable_audio",
      "ace_step",
      "audioldm",
      "audioldm2",
      "diffrhythm",
      "acestep",
      "minimax_music3"
    ],
    "diffusersClasses": [
      "StableAudioDiTModel",
      "StableAudio3DiT",
      "AceStepTransformer1DModel",
      "MiniMaxMusic3Transformer1DModel",
      "LongCatAudioDiTTransformer",
      "AudioLDMPipeline",
      "AudioLDM2UNet2DConditionModel",
      "ACEStepTransformer2DModel",
      "AudioLDM2Pipeline",
      "MossSoundEffectPipeline"
    ],
    "configKeys": [
      "audio_length_in_s"
    ],
    "tensorPatterns": [
      "transformer_blocks\\.",
      "oobleck",
      "preprocess_conv",
      "postprocess_conv"
    ],
    "pipelineTags": [
      "text-to-audio",
      "text-to-music"
    ],
    "repoKeywords": [
      "stable-audio",
      "ace-step",
      "audioldm",
      "music",
      "diffrhythm",
      "ace-music",
      "jasco",
      "mmaudio",
      "magnet-medium",
      "tangoflux",
      "riffusion"
    ],
    "stages": [
      {
        "id": "adit_cond",
        "label": "Text Prompt (T5/CLAP) + Lyric + Timing Conditioners",
        "badge": "TEXT + TIMING COND",
        "opKind": "embed",
        "componentKind": "clip_text_encoder",
        "shapeExpr": "[B, L_cond, D]",
        "formula": "C = Concat(Proj(T5(prompt)), SecondsStartEnd, LyricTokens)",
        "summary": "Encodes rich musical descriptions, instrumentation cues, lyrics, and exact track start/duration metadata.",
        "subModules": [
          "T5 / CLAP Text Enc",
          "Lyric Phone Align",
          "Track Timing Tokens"
        ],
        "tensorPatterns": [
          "conditioner",
          "text_encoder"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "adit_time",
        "label": "Continuous Audio Flow / Diffusion Noise Schedule",
        "badge": "AUDIO NOISE SCHED",
        "opKind": "embed",
        "componentKind": "timestep_schedule",
        "shapeExpr": "[B, D_t]",
        "formula": "t_emb = TimestepMLP(sigma_t); z_t = alpha_t * z_0 + sigma_t * eps",
        "summary": "Parameterizes diffusion noise level or rectified-flow velocity coordinate t for multi-minute audio synthesis.",
        "subModules": [
          "Sinusoidal Step",
          "Flow / EDM Sigma Emb",
          "Noise Conditioning"
        ],
        "tensorPatterns": [
          "timestep_features",
          "time_embed"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "adit_lat",
        "label": "Oobleck / DCAE 1D Stereo Audio Latent Autoencoder",
        "badge": "OOBLECK 1D VAE",
        "opKind": "latent",
        "componentKind": "vae_encoder",
        "shapeExpr": "[B, 64, T/2048]",
        "formula": "z_0 = OobleckVAE_Enc(Stereo44kHz_Audio)",
        "summary": "Compresses 44.1kHz stereo waveforms ~2048x down into compact 21.5Hz continuous 64-channel audio latents.",
        "subModules": [
          "Stereo 1D Strided Stem",
          "Snake ResNet Enc",
          "64-Ch Latent Bot"
        ],
        "tensorPatterns": [
          "pretransform",
          "vae\\.encoder"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "adit_cond",
          "adit_time"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "adit_dit",
        "label": "1D Audio DiT / Linear-Attention Backbone (Stable Audio / ACE-Step)",
        "badge": "1D AUDIO DIT",
        "opKind": "attention",
        "componentKind": "dit_block",
        "shapeExpr": "[B, T_lat, D]",
        "formula": "v_theta = AudioDiT_RoPE_XAttn(z_t, C, t_emb)",
        "summary": "Synthesizes coherent long-range musical structure, chord progressions, and synchronized lyrics via 1D RoPE + text cross-attention.",
        "subModules": [
          "1D Rotary Self-Attn",
          "Text/Lyric Cross-Attn",
          "Iterative Audio Flow"
        ],
        "tensorPatterns": [
          "transformer\\.layers",
          "dit"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "depth",
        "defaultRepeatCount": 24,
        "edgesFrom": [
          "adit_lat"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "adit_out",
        "label": "Oobleck 1D Stereo VAE Decoder Waveform Reconstruction",
        "badge": "STEREO VAE DEC",
        "opKind": "renderer",
        "componentKind": "vae_decoder",
        "shapeExpr": "[B, 2, T_44k]",
        "formula": "stereo_wav = OobleckVAE_Dec(z_denoised)",
        "summary": "Expands denoised 64-channel audio latents back by 2048x into crisp 44.1kHz stereo music or SFX.",
        "subModules": [
          "Post-Latent Proj",
          "Snake ConvTranspose1d",
          "44.1kHz Stereo Out"
        ],
        "tensorPatterns": [
          "vae\\.decoder"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "adit_dit"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "libraryNames": [
      "diffrhythm",
      "stable-audio-tools",
      "stable-audio-3"
    ],
    "paramFormula": "dit_block(L * (attn + ffn + adaln))"
  },
  {
    "id": "audio.speech_unified_prepost",
    "domainFamily": "audio",
    "title": "Unified Pre/Post-Net Speech-Text Seq2Seq (SpeechT5)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "taskHeads": [
      "head.tts_acoustic"
    ],
    "modelTypes": [
      "speecht5"
    ],
    "architectures": [
      "SpeechT5ForTextToSpeech",
      "SpeechT5ForSpeechToText",
      "SpeechT5ForSpeechToSpeech"
    ],
    "configKeys": [
      "speaker_embedding_dim"
    ],
    "tensorPatterns": [
      "speech_encoder_prenet",
      "text_encoder_prenet",
      "speech_decoder_postnet"
    ],
    "pipelineTags": [
      "text-to-speech",
      "automatic-speech-recognition"
    ],
    "repoKeywords": [
      "speecht5"
    ],
    "stages": [
      {
        "id": "st5_pre",
        "label": "Modality-Specific Speech/Text Pre-Nets + X-Vector Speaker Proj",
        "badge": "SPEECH/TEXT PRE-NET",
        "opKind": "spectral",
        "componentKind": "audio_frontend",
        "shapeExpr": "[B, T, D]",
        "formula": "H_in = SpeechPreNet(Mel) or TextPreNet(toks) + SpeakerXVect(xvec)",
        "summary": "Selects interchangeable acoustic or text input pre-nets and injects 512-d speaker x-vector embeddings for voice-preserving tasks.",
        "subModules": [
          "Log-Mel / Text Pre-Net",
          "2x Strided Acoustic Conv",
          "X-Vector Injection"
        ],
        "tensorPatterns": [
          "speech_encoder_prenet",
          "text_encoder_prenet"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "st5_enc",
        "label": "Shared Cross-Modal Relative-Pos Transformer Encoder",
        "badge": "SHARED ENCODER",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, T, D]",
        "formula": "Z = SharedEncoder_L(H_in)",
        "summary": "Transforms normalized pre-net vectors in a modality-agnostic shared hidden semantic space.",
        "subModules": [
          "Shared RelPos Bias",
          "Encoder Self-Attn",
          "Shared FFN"
        ],
        "tensorPatterns": [
          "encoder\\.wrapped_encoder\\.layers"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "st5_pre"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "st5_dec",
        "label": "Shared Cross-Attention Transformer Decoder",
        "badge": "SHARED DECODER",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, T_out, D]",
        "formula": "H_dec = SharedDecoder(TargetPreNet, Z)",
        "summary": "Attends across shared encoder memory to output either target text or autoregressive Mel frames + stop token.",
        "subModules": [
          "Target Pre-Net",
          "Cross-Modal Cross-Attn",
          "Shared Decoder FFN"
        ],
        "tensorPatterns": [
          "decoder\\.wrapped_decoder\\.layers"
        ],
        "previewKind": "causal",
        "column": "right",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "st5_enc"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "st5_post",
        "label": "Mel-Spectrogram Conv PostNet + Vocoder or Text Output Head",
        "badge": "POST-NET / VOCODER",
        "opKind": "renderer",
        "componentKind": "vocoder_synth",
        "shapeExpr": "[B, 1, T_samples]",
        "formula": "Mel_fine = Mel_coarse + PostNet(Mel_coarse); wav = HiFiGAN(Mel_fine)",
        "summary": "Refines predicted Mel spectrograms via residual 5-layer Conv1d PostNet before HiFi-GAN synthesis (or outputs BPE logits for ASR).",
        "subModules": [
          "Coarse Mel + Stop",
          "5-Layer Conv1d PostNet",
          "HiFi-GAN Synthesis"
        ],
        "tensorPatterns": [
          "speech_decoder_postnet",
          "text_decoder_postnet"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "st5_dec"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "audio.nonar_tts_duration",
    "domainFamily": "audio",
    "title": "Non-AR Duration-Adaptor FastSpeech Conformer TTS",
    "priority": "P6",
    "status": "declarative_preview",
    "taskHeads": [
      "head.tts_acoustic",
      "head.vocoder"
    ],
    "modelTypes": [
      "fastspeech2_conformer",
      "fastspeech2_conformer_hifigan"
    ],
    "architectures": [
      "FastSpeech2ConformerModel",
      "FastSpeech2ConformerWithHifiGan"
    ],
    "tensorPatterns": [
      "duration_predictor",
      "pitch_predictor",
      "energy_predictor",
      "length_regulator"
    ],
    "pipelineTags": [
      "text-to-speech"
    ],
    "repoKeywords": [
      "fastspeech2",
      "fastspeech2-conformer"
    ],
    "stages": [
      {
        "id": "fs2_enc",
        "label": "Phoneme Conformer Encoder Stack (Non-Autoregressive)",
        "badge": "PHONEME ENCODER",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, L_phon, D]",
        "formula": "H_ph = Conformer_Enc(PhonemeEmbed)",
        "summary": "Encodes discrete phoneme sequences with relative position Conformer layers into parallel linguistic embeddings.",
        "subModules": [
          "Phoneme Vocab Embed",
          "Conformer Self-Attn",
          "Local Conv Mix"
        ],
        "tensorPatterns": [
          "encoder"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 4,
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "fs2_var",
        "label": "Parallel Duration, Pitch (F0) & Energy Variance Adaptor + Length Regulator",
        "badge": "VARIANCE ADAPTOR",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, T_mel, D]",
        "formula": "H_exp = LengthRegulate(H_ph + Embed(Pitch_hat) + Embed(Energy_hat), round(dur_hat))",
        "summary": "Predicts phoneme durations, F0 pitch, and energy in parallel, replicating each phoneme frame exactly dur_i times.",
        "subModules": [
          "Duration Conv Predictor",
          "F0 & Energy Add",
          "Gaussian / Hard Expand"
        ],
        "tensorPatterns": [
          "duration_predictor",
          "pitch_predictor",
          "energy_predictor"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "edgesFrom": [
          "fs2_enc"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "fs2_dec",
        "label": "Parallel Non-AR Conformer Mel Frame Decoder Stack",
        "badge": "PARALLEL MEL DEC",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, T_mel, 80]",
        "formula": "Mel = Linear(Conformer_Dec(H_exp))",
        "summary": "Synthesizes all T_mel spectrogram frames simultaneously in O(1) parallel forward steps without exposure bias.",
        "subModules": [
          "Parallel Self-Attn",
          "Conformer Local Conv",
          "Mel Frame Proj"
        ],
        "tensorPatterns": [
          "decoder"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "fs2_var"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "fs2_voc",
        "label": "Acoustic Conv PostNet & HiFi-GAN Vocoder Output",
        "badge": "POSTNET + HIFIGAN",
        "opKind": "renderer",
        "componentKind": "vocoder_synth",
        "shapeExpr": "[B, 1, T_samples]",
        "formula": "wav = HiFiGAN(Mel + PostNet(Mel))",
        "summary": "Polishes high-frequency spectral detail via residual Conv1d PostNet and renders natural speech with HiFi-GAN.",
        "subModules": [
          "Residual Mel PostNet",
          "MRF Transpose Upsample",
          "Speech Waveform Out"
        ],
        "tensorPatterns": [
          "postnet",
          "vocoder"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "fs2_dec"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "audio.audio_to_symbolic",
    "domainFamily": "audio",
    "title": "Audio-to-MIDI Piano Arrangement Transformer (Pop2Piano / MT3)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "modelTypes": [
      "pop2piano"
    ],
    "architectures": [
      "Pop2PianoForConditionalGeneration"
    ],
    "tensorPatterns": [
      "mel_conditioner",
      "composer_embed",
      "midi_head"
    ],
    "pipelineTags": [
      "audio-to-audio"
    ],
    "repoKeywords": [
      "pop2piano",
      "mt3",
      "audio-to-midi"
    ],
    "stages": [
      {
        "id": "midi_in",
        "label": "Beat-Synchronized Log-Mel Spectrogram + Arranger Style Stem",
        "badge": "BEAT SPECTROGRAM",
        "opKind": "spectral",
        "componentKind": "audio_frontend",
        "shapeExpr": "[B, T_beat, D]",
        "formula": "S = BeatSyncMel(audio) + ArrangerEmbed(style_id)",
        "summary": "Warps audio frames onto detected musical beat grids so every input slice represents rhythmic bars and harmonic partials.",
        "subModules": [
          "Beat Tracking Grid",
          "Log-Mel Filterbank",
          "Arranger Condition"
        ],
        "tensorPatterns": [
          "feature_extractor",
          "mel_proj"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "midi_enc",
        "label": "Bidirectional Harmonic Acoustic Encoder (T5 / Transformer)",
        "badge": "HARMONIC ENCODER",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, T_beat, D]",
        "formula": "Z_music = HarmonicEncoder_L(S)",
        "summary": "Captures polyphonic chord voicings, bass lines, and rhythmic patterns across beat frames.",
        "subModules": [
          "RelPos Audio Attn",
          "Harmonic FFN",
          "Context Normalization"
        ],
        "tensorPatterns": [
          "encoder\\.block"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "midi_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "midi_dec",
        "label": "Cross-Attention Acoustic-to-MIDI Event Decoder",
        "badge": "MIDI XATTN DEC",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, L_midi, D]",
        "formula": "H_midi = CrossAttn(CausalSelfAttn(MIDI_prev), Z_music)",
        "summary": "Generates discrete musical score events step by step while cross-attending the encoded polyphonic audio timeline.",
        "subModules": [
          "MIDI Score Causal Attn",
          "Beat-Audio Cross-Attn",
          "Event Decoder FFN"
        ],
        "tensorPatterns": [
          "decoder\\.block"
        ],
        "previewKind": "causal",
        "column": "right",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "midi_enc"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "midi_head",
        "label": "Symbolic MIDI Token (Pitch, Velocity, Time-Shift, Note-Off) Head",
        "badge": "MIDI SCORE HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, L_midi, V_midi]",
        "formula": "token ~ Softmax(LM_Head(H_midi))",
        "summary": "Emits discrete MIDI event tuples enabling editable piano rolls, sheet music, and instrument separation.",
        "subModules": [
          "Event Type Logits",
          "Pitch & Velocity Bins",
          "MIDI Stream Export"
        ],
        "tensorPatterns": [
          "lm_head"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "midi_dec"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "audio.diarization_llm",
    "domainFamily": "audio",
    "title": "Speaker-Attributed Timestamp Diarization LLM (MOSS-Transcribe / Nemotron-Diarize)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "taskHeads": [
      "head.asr_ctc"
    ],
    "modelTypes": [
      "moss_transcribe_diarize",
      "nemotron3_diarization"
    ],
    "architectures": [
      "MossTranscribeDiarizeForConditionalGeneration",
      "NemotronDiarizationForCausalLM"
    ],
    "tensorPatterns": [
      "audio_encoder",
      "diarize_proj",
      "speaker_tag_head"
    ],
    "pipelineTags": [
      "automatic-speech-recognition"
    ],
    "repoKeywords": [
      "diarize",
      "moss-transcribe",
      "nemotron-diarization"
    ],
    "stages": [
      {
        "id": "dlim_front",
        "label": "Multi-Speaker Log-Mel & Conv Acoustic Stem",
        "badge": "ACOUSTIC STEM",
        "opKind": "spectral",
        "componentKind": "audio_frontend",
        "shapeExpr": "[B, T/2, D]",
        "formula": "S = Conv1d_2x(LogMel(audio_multi_speaker))",
        "summary": "Preserves overlapping speaker formants and prosodic cues in dense multi-speaker acoustic frames.",
        "subModules": [
          "High-Res Log-Mel",
          "Strided Acoustic Conv",
          "Temporal Pos Emb"
        ],
        "tensorPatterns": [
          "audio_encoder\\.conv1",
          "audio_encoder\\.conv2"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "dlim_enc",
        "label": "Multi-Speaker Conformer / Whisper Encoder Stack",
        "badge": "SPEAKER AUDIO ENC",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, T_enc, D_llm]",
        "formula": "Z_spk = Projector(AcousticEncoder(S))",
        "summary": "Produces speaker-discriminative acoustic memory preserving identity switches and turn overlaps.",
        "subModules": [
          "Acoustic Self-Attn",
          "Downsample Adapter",
          "Speaker Feature Proj"
        ],
        "tensorPatterns": [
          "audio_encoder\\.layers",
          "projector"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 24,
        "edgesFrom": [
          "dlim_front"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "dlim_llm",
        "label": "Joint Speaker-ID + Timestamp + ASR Causal LLM Decoder",
        "badge": "DIARIZATION LLM",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, T_enc+L_txt, D_llm]",
        "formula": "H = CausalLLM_L(Concat(Z_spk, SpeakerPrompt))",
        "summary": "Reasons jointly over acoustic identity cues and conversational semantics to attribute every utterance.",
        "subModules": [
          "Audio-Text Self-Attn",
          "Causal Speaker Tracking",
          "SwiGLU Reasoning FFN"
        ],
        "tensorPatterns": [
          "language_model\\.layers"
        ],
        "previewKind": "causal",
        "column": "right",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 28,
        "edgesFrom": [
          "dlim_enc"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "dlim_head",
        "label": "Interleaved Word + <spk_k> + <time> Diarized Transcript Head",
        "badge": "DIARIZED HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, L_txt, V]",
        "formula": "out = LM_Head(H) -> \"[00:01.20] <spk_1> Hello...\"",
        "summary": "Emits interleaved speaker tags, start/end timestamps, and exact transcribed words in a single generative pass.",
        "subModules": [
          "Speaker ID Tags",
          "Timestamp Tokens",
          "Attributed Words"
        ],
        "tensorPatterns": [
          "lm_head"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "dlim_llm"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "audio.speaker_diarization_vad",
    "domainFamily": "audio",
    "title": "SincNet / ECAPA-TDNN Speaker Verification & VAD (PyAnnote / SpeechBrain / WeSpeaker)",
    "priority": "P6",
    "status": "declarative_preview",
    "compatibilityAliases": [
      "audio.speaker_verification"
    ],
    "trainingObjectives": [
      "objective.metric_learning"
    ],
    "taskHeads": [
      "head.embedding_pooling"
    ],
    "modelTypes": [
      "pyannote",
      "ecapa_tdnn",
      "wespeaker",
      "xvector"
    ],
    "architectures": [
      "PyAnnoteSegmentationModel",
      "ECAPATDNNModel",
      "WeSpeakerResNet"
    ],
    "libraryNames": [
      "pyannote",
      "speechbrain",
      "wespeaker",
      "pyannote-audio"
    ],
    "tensorPatterns": [
      "sincnet",
      "tdnn",
      "asp",
      "fc_emb"
    ],
    "pipelineTags": [
      "voice-activity-detection",
      "audio-classification"
    ],
    "repoKeywords": [
      "pyannote",
      "ecapa-tdnn",
      "wespeaker",
      "xvector",
      "spkrec-ecapa",
      "speaker-diarization"
    ],
    "stages": [
      {
        "id": "spk_sinc",
        "label": "Parametric SincNet Filterbank / FBank Waveform Front-End",
        "badge": "SINCNET / FBANK",
        "opKind": "spectral",
        "componentKind": "audio_frontend",
        "shapeExpr": "[B, C_filt, T_frame]",
        "formula": "F = LearnableSincConv1d(waveform) -> TemporalBlocks",
        "summary": "Applies interpretable band-pass sinc filters directly on waveforms to isolate vocal pitch and formant bands.",
        "subModules": [
          "Band-Pass Sinc Filters",
          "Frame Compression",
          "LayerNorm Stem"
        ],
        "tensorPatterns": [
          "sincnet",
          "conv1d"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 3,
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "spk_tdnn",
        "label": "Multi-Scale SE-Res2Block TDNN / Dilated Temporal Pyramid",
        "badge": "ECAPA-TDNN STACK",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, C_tdnn, T_frame]",
        "formula": "H_cat = Concat(Res2Block_d2, Res2Block_d3, Res2Block_d4)",
        "summary": "Processes dilated temporal contexts (multi-scale SE-Res2Blocks) and aggregates multi-layer acoustic maps via MFA.",
        "subModules": [
          "SE-Res2Dilated Conv",
          "Squeeze-Excite Channel",
          "Multi-Layer Agg (MFA)"
        ],
        "tensorPatterns": [
          "blocks",
          "layer1",
          "layer2",
          "layer3",
          "mfa"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "spk_sinc"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "spk_asp",
        "label": "Channel- & Context-Dependent Attentive Statistics Pooling",
        "badge": "ATTN STATS POOL",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, 2*C_tdnn]",
        "formula": "mu = sum(alpha_t * h_t), sigma = sqrt(sum(alpha_t * (h_t - mu)^2))",
        "summary": "Weights informative voiced speech frames via attention and pools weighted mean + standard deviation across variable durations.",
        "subModules": [
          "Frame Attention Weights",
          "Weighted Mean Vector",
          "Weighted Std Dev Vector"
        ],
        "tensorPatterns": [
          "asp",
          "attention"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "spk_tdnn"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "spk_head",
        "label": "192-d L2 Speaker Embedding or Framewise Powerset VAD Head",
        "badge": "SPK EMB / VAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, 192] | [B, T, K_powerset]",
        "formula": "e_spk = L2Norm(Linear([mu ; sigma]))",
        "summary": "Projects fixed-length speaker verification embeddings (for cosine clustering) or multi-speaker powerset overlap probabilities.",
        "subModules": [
          "BN + Linear 192-d",
          "Unit Cosine Norm",
          "Speaker / VAD Output"
        ],
        "tensorPatterns": [
          "fc",
          "classifier"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "spk_asp"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "audio.audio_event_detection",
    "domainFamily": "audio",
    "title": "Pretrained Audio Neural Tagging & SED (PANNs / CNN14 / CED)",
    "priority": "P6",
    "status": "declarative_preview",
    "taskHeads": [
      "head.sequence_classification",
      "head.anomaly_score"
    ],
    "modelTypes": [
      "panns",
      "cnn14_audio",
      "ced_audio"
    ],
    "architectures": [
      "PANNsCnn14Model",
      "CEDForAudioClassification"
    ],
    "tensorPatterns": [
      "logmel_extractor",
      "conv_block",
      "framewise_output"
    ],
    "pipelineTags": [
      "audio-classification"
    ],
    "repoKeywords": [
      "panns",
      "cnn14",
      "audioset",
      "sound-event"
    ],
    "stages": [
      {
        "id": "aed_spec",
        "label": "STFT + 64-Bin Log-Mel & Optional Wavegram Stem",
        "badge": "WAVEGRAM + MEL",
        "opKind": "spectral",
        "componentKind": "audio_frontend",
        "shapeExpr": "[B, 1, T_frame, 64]",
        "formula": "S = BatchNorm(Concat(LogMel(audio), WavegramConv(wav)))",
        "summary": "Combines hand-crafted 64-bin Log-Mel spectrograms with learned 1D CNN wavegrams preserving phase clues.",
        "subModules": [
          "64-Bin Log-Mel",
          "1D Wavegram Conv",
          "2D Frequency BN"
        ],
        "tensorPatterns": [
          "spectrogram_extractor",
          "logmel_extractor"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "aed_cnn",
        "label": "2D Time-Frequency VGG / ResNet Conv2d Pyramid (PANNs / CNN14)",
        "badge": "2D TIME-FREQ CNN",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, 2048, T/16, 2]",
        "formula": "F = ConvBlock2d_AvgPool(S)",
        "summary": "Applies 2D convolutions across joint time and frequency axes to capture harmonic timbral textures and transient onsets.",
        "subModules": [
          "3x3 Time-Freq Conv2d",
          "AvgPool Downsample",
          "2048-Ch Feature Map"
        ],
        "tensorPatterns": [
          "conv_block1",
          "conv_block2",
          "conv_block5",
          "conv_block6"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "aed_spec"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "aed_pool",
        "label": "Temporal Self-Attention / Max+Mean Clip Aggregator",
        "badge": "TIME-FREQ POOL",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, 2048]",
        "formula": "z_clip = AttnPool(MeanFreq(F)) + MaxTime(F)",
        "summary": "Pools across frequency bins and combines mean + max temporal statistics (or self-attention) across recording length.",
        "subModules": [
          "Frequency Average",
          "Global Max + Mean",
          "FC 2048 Refinement"
        ],
        "tensorPatterns": [
          "fc1"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "aed_cnn"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "aed_head",
        "label": "Clip-Level Multi-Label Sigmoid & Framewise SED Localization Head",
        "badge": "EVENT TAGS + SED",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, 527]",
        "formula": "p_clip = Sigmoid(FC_audioset(z_clip))",
        "summary": "Predicts polyphonic overlapping sound class probabilities and timestamped sound event detection curves.",
        "subModules": [
          "FC Event Logits",
          "Independent Sigmoid",
          "Framewise SED Map"
        ],
        "tensorPatterns": [
          "fc_audioset"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "aed_pool"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "audio.speech_to_speech",
    "domainFamily": "audio",
    "title": "Direct End-to-End Speech-to-Speech Translation (SeamlessExpressive / S2ST)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "modelTypes": [
      "seamlessexpressive",
      "speech_to_speech",
      "seamless_m4t_v2"
    ],
    "architectures": [
      "SeamlessM4Tv2ForSpeechToSpeech",
      "SpeechToSpeechModel"
    ],
    "tensorPatterns": [
      "speech_encoder",
      "t2u_model",
      "vocoder",
      "prosody_encoder"
    ],
    "pipelineTags": [
      "audio-to-audio"
    ],
    "repoKeywords": [
      "seamless",
      "s2st",
      "speech-to-speech"
    ],
    "stages": [
      {
        "id": "s2s_front",
        "label": "16kHz Conformer / w2v-BERT 2.0 Acoustic Stem & Subsampling",
        "badge": "S2S AUDIO STEM",
        "opKind": "spectral",
        "componentKind": "audio_frontend",
        "shapeExpr": "[B, T/4, D]",
        "formula": "H_0 = ConvSubsample(FBank_or_Wav(source_speech))",
        "summary": "Extracts source-language acoustic filterbank features preserving speaker prosody, pauses, and vocal expressivity.",
        "subModules": [
          "80-Bin FBank",
          "Conv2d 4x Subsample",
          "Expressive Prosody Cue"
        ],
        "tensorPatterns": [
          "speech_encoder\\.feature_projection"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "s2s_enc",
        "label": "Pretrained w2v-BERT 2.0 Bidirectional Speech Encoder",
        "badge": "ACOUSTIC ENCODER",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, T/4, D]",
        "formula": "Z_src = ConformerEnc_L(H_0)",
        "summary": "Builds language-independent acoustic and expressive semantic representations of source speech.",
        "subModules": [
          "Conformer Self-Attn",
          "Depthwise Temporal Conv",
          "Expressive Enc Norm"
        ],
        "tensorPatterns": [
          "speech_encoder\\.encoder\\.layers"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 24,
        "edgesFrom": [
          "s2s_front"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "s2s_t2u",
        "label": "Two-Pass T2TT -> Text-to-Unit (UnitY2) Cross-Attention Decoder",
        "badge": "UNITY2 T2U XATTN",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, T_unit, D]",
        "formula": "U_tgt = T2U_NonAR_or_AR(H_text_tgt, Z_src)",
        "summary": "Translates semantic meaning into target-language text first, then aligns target discrete speech units with source prosody.",
        "subModules": [
          "Target Text Cross-Attn",
          "Semantic Unit Alignment",
          "Expressive Style Transfer"
        ],
        "tensorPatterns": [
          "text_decoder",
          "t2u_model"
        ],
        "previewKind": "causal",
        "column": "right",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "s2s_enc"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "s2s_voc",
        "label": "Cross-Lingual Voice-Preserving HiFi-GAN Discrete Unit Vocoder",
        "badge": "UNIT HIFIGAN",
        "opKind": "renderer",
        "componentKind": "vocoder_synth",
        "shapeExpr": "[B, 1, T_samples]",
        "formula": "wav_tgt = UnitHiFiGAN(U_tgt, speaker_prosody)",
        "summary": "Synthesizes translated discrete units directly into fluent target-language speech retaining source timbre and emotion.",
        "subModules": [
          "Unit Lookup + Duration",
          "Voice-Conditioned MRF",
          "Target Speech Out"
        ],
        "tensorPatterns": [
          "vocoder"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "s2s_t2u"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "audio.full_duplex_speech",
    "domainFamily": "audio",
    "title": "Concurrent Full-Duplex Dialogue Stream (Moshi Dual-Stream)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "modelTypes": [
      "moshi_duplex"
    ],
    "architectures": [
      "MoshiForConditionalGeneration"
    ],
    "tensorPatterns": [
      "temporal_transformer",
      "depformer",
      "inner_monologue"
    ],
    "pipelineTags": [
      "audio-to-audio"
    ],
    "repoKeywords": [
      "moshi",
      "kyutai",
      "full-duplex"
    ],
    "stages": [
      {
        "id": "msh_in",
        "label": "Synchronized Dual-Stream User + Agent Audio Codec Tokens (12.5Hz)",
        "badge": "DUAL-STREAM IN",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, T, D_back]",
        "formula": "E_t = Sum_q(UserCode_q(t)) + Sum_q(AgentCode_q(t-1)) + InnerText(t-1)",
        "summary": "Streams simultaneous user listening tokens and agent speaking/monologue tokens in lockstep every 80ms frame.",
        "subModules": [
          "User In Stream (Listen)",
          "Agent Out Stream (Speak)",
          "Inner Monologue Text"
        ],
        "tensorPatterns": [
          "transformer\\.embed",
          "depformer"
        ],
        "previewKind": "causal",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "msh_temp",
        "label": "7B Temporal Causal Transformer (Listen + Think + Speak)",
        "badge": "TEMPORAL 7B CORE",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, T, D_back]",
        "formula": "h_t = Temporal7B(E_{<=t}) -> text_t + agent_c_0(t)",
        "summary": "Predicts internal thought-text token ahead of acoustic frames to enable simultaneous listening, backchanneling, and barge-in interruption.",
        "subModules": [
          "Full-Duplex Causal RoPE",
          "Parallel Inner Text Head",
          "SwiGLU Temporal Stack"
        ],
        "tensorPatterns": [
          "transformer\\.layers"
        ],
        "previewKind": "causal",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 32,
        "edgesFrom": [
          "msh_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "msh_depth",
        "label": "Per-Frame Depth Transformer Generating Multi-Book Mimi Codes",
        "badge": "DEPTH CODEBOOKS",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, Q, D_dep]",
        "formula": "c_{t, 1..Q} = DepthTransformer(h_t, agent_c_{t, 0..Q-1})",
        "summary": "Auto-regresses across Q residual audio codebooks at step t inside the 80ms tick budget.",
        "subModules": [
          "Temporal Hidden Cond",
          "Inner Depth Attn",
          "Codebook Logit Heads"
        ],
        "tensorPatterns": [
          "depformer\\.layers",
          "depformer\\.linears"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "msh_temp"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "msh_dec",
        "label": "Streaming Causal Mimi Waveform Synthesizer (Zero Turn Delay)",
        "badge": "MIMI STREAM OUT",
        "opKind": "renderer",
        "componentKind": "vocoder_synth",
        "shapeExpr": "[B, 1, T_samples]",
        "formula": "pcm_chunk = CausalMimiDec(agent_c_{t, 0..Q})",
        "summary": "Decodes agent Mimi tokens continuously frame-by-frame with causal receptive fields so speech begins instantaneously.",
        "subModules": [
          "RVQ Agent Lookup",
          "Causal SEANet Dec",
          "Full-Duplex Audio Stream"
        ],
        "tensorPatterns": [
          "mimi\\.decoder"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "msh_depth"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "audio.voice_conversion",
    "domainFamily": "audio",
    "title": "Disentangled Content + Timbre Zero-Shot Voice Conversion (RVC / Seed-VC / So-VITS)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.flow_matching",
      "generative.gan"
    ],
    "modelTypes": [
      "so_vits_svc",
      "rvc_vc",
      "seed_vc"
    ],
    "architectures": [
      "RVCModel",
      "SeedVCModel",
      "SoVITSSVCModel"
    ],
    "tensorPatterns": [
      "content_enc",
      "spk_emb",
      "f0_predictor",
      "flow_decoder"
    ],
    "pipelineTags": [
      "audio-to-audio"
    ],
    "repoKeywords": [
      "rvc",
      "seed-vc",
      "so-vits",
      "voice-conversion"
    ],
    "stages": [
      {
        "id": "vc_cont",
        "label": "Speaker-Agnostic Linguistic Content + Normalized F0 Pitch Encoder",
        "badge": "CONTENT + F0",
        "opKind": "spectral",
        "componentKind": "audio_frontend",
        "shapeExpr": "[B, T, D_c]",
        "formula": "C_ling, F0 = HuBERT_Soft(src_wav), NormF0(pitch_src)",
        "summary": "Strips away source speaker identity using bottleneck HuBERT/Whisper features while keeping linguistic words and expressive F0 contour.",
        "subModules": [
          "HuBERT Content Extract",
          "F0 Pitch Normalization",
          "Bottleneck Projection"
        ],
        "tensorPatterns": [
          "content_encoder",
          "f0_predictor"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "vc_timb",
        "label": "Target Speaker Timbre Conditioning Vector (ECAPA / CAM++)",
        "badge": "TARGET TIMBRE",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, D_spk]",
        "formula": "s_tgt = L2Norm(SpeakerEncoder(ref_audio))",
        "summary": "Extracts a compact vocal tract timbre embedding from a short clip of the target voice without leaking target words.",
        "subModules": [
          "Reference Mel Stem",
          "Speaker TDNN Pool",
          "Timbre Embedding Vec"
        ],
        "tensorPatterns": [
          "speaker_encoder",
          "spk_emb"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "vc_flow",
        "label": "Conditional Flow / Normalizing Flow Acoustic Alignment (CFM / VITS)",
        "badge": "ACOUSTIC FLOW",
        "opKind": "attention",
        "componentKind": "dit_block",
        "shapeExpr": "[B, T, D]",
        "formula": "Z_conv = FlowCondition(C_ling, F0, s_tgt)",
        "summary": "Synthesizes converted acoustic representations combining source timing/words with target speaker timbre via normalizing flows or CFM DiT.",
        "subModules": [
          "AdaIN Timbre Mod",
          "Pitch-Aligned Attention",
          "Flow / ODE Trajectory"
        ],
        "tensorPatterns": [
          "flow",
          "cfm",
          "transformer"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "vc_cont",
          "vc_timb"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "vc_syn",
        "label": "F0-Conditioned NSF-HiFiGAN Waveform Resynthesis",
        "badge": "NSF-HIFIGAN",
        "opKind": "renderer",
        "componentKind": "vocoder_synth",
        "shapeExpr": "[B, 1, T_samples]",
        "formula": "wav_out = NSF_HiFiGAN(Z_conv, F0_shifted)",
        "summary": "Renders pitch-accurate harmonic excitations with neural source-filter HiFi-GAN blocks in the target voice.",
        "subModules": [
          "Harmonic Source Filter",
          "Snake / MRF Upsample",
          "Converted Voice Audio"
        ],
        "tensorPatterns": [
          "dec",
          "vocoder"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "vc_flow"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "unet_conv(sum(3x3 * C^2))"
  },
  {
    "id": "audio.speech_emotion_prosody",
    "domainFamily": "audio",
    "title": "Speech Emotion & Global Style Token Prosody Encoder (SER / GST)",
    "priority": "P6",
    "status": "declarative_preview",
    "taskHeads": [
      "head.sequence_classification",
      "head.embedding_pooling"
    ],
    "modelTypes": [
      "ser_wavlm",
      "gst_prosody"
    ],
    "architectures": [
      "SpeechEmotionClassifier",
      "GSTProsodyEncoder"
    ],
    "tensorPatterns": [
      "gst",
      "style_tokens",
      "emotion_head",
      "reference_encoder"
    ],
    "pipelineTags": [
      "audio-classification"
    ],
    "repoKeywords": [
      "emotion",
      "prosody",
      "gst",
      "ser"
    ],
    "stages": [
      {
        "id": "sep_spec",
        "label": "Log-Mel Spectrogram & Low-Level Acoustic Frame Stem",
        "badge": "PROSODY MEL STEM",
        "opKind": "spectral",
        "componentKind": "audio_frontend",
        "shapeExpr": "[B, 1, T, 80]",
        "formula": "S = LogMel_Norm(utterance_wav)",
        "summary": "Captures spectral energy slopes, pitch contours, jitter, and micro-pauses carrying emotional affect.",
        "subModules": [
          "80-Bin Mel Frame",
          "Energy & Formant View",
          "Temporal Padding"
        ],
        "tensorPatterns": [
          "feature_extractor"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "sep_ref",
        "label": "6-Conv2d Spectral Reference Encoder + Terminal GRU",
        "badge": "REF PROSODY ENC",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, 128]",
        "formula": "e_ref = GRU_Last(Conv2d_6x(S))",
        "summary": "Downsamples time-frequency maps via 6 strided Conv2d blocks + GRU to yield a compact fixed-width prosodic reference vector.",
        "subModules": [
          "6x Strided Conv2d",
          "Channel BatchNorm",
          "Terminal State GRU"
        ],
        "tensorPatterns": [
          "reference_encoder\\.convs",
          "reference_encoder\\.gru"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "sep_spec"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "sep_gst",
        "label": "Global Style Token (GST) Multi-Head Bank Decomposition",
        "badge": "GST STYLE BANK",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, D_gst]",
        "formula": "e_style = MultiHeadAttn(Q=e_ref, K_V=StyleTokenBank_10)",
        "summary": "Projects the reference prosody vector as Query across K=10 learned orthogonal Global Style Tokens (emotion, cadence, warmth).",
        "subModules": [
          "10 Learned Style Tokens",
          "Multi-Head Bank Query",
          "Interpretable Weights"
        ],
        "tensorPatterns": [
          "stl",
          "gst",
          "attention"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "sep_ref"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "sep_cls",
        "label": "Valence / Arousal / Dominance & Categorical Emotion Head",
        "badge": "AFFECT HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_emotion]",
        "formula": "emotion, VAD = EmotionMLP(Concat(e_ref, e_style))",
        "summary": "Outputs continuous Valence-Arousal-Dominance coordinates and categorical emotion probabilities (happy, angry, sad, calm).",
        "subModules": [
          "Emotion LayerNorm",
          "Categorical Classifier",
          "VAD Regression Out"
        ],
        "tensorPatterns": [
          "classifier",
          "regressor"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "sep_gst"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "audio.enhancement_separation",
    "domainFamily": "audio",
    "title": "Hybrid Time-Freq Audio Source Separation & Denoising (HTDemucs / BS-RoFormer)",
    "priority": "P6",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.reconstruction"
    ],
    "modelTypes": [
      "demucs",
      "htdemucs",
      "bs_roformer",
      "quail_voice_focus"
    ],
    "architectures": [
      "HTDemucsModel",
      "BSRoformerSeparatorModel"
    ],
    "tensorPatterns": [
      "crosstransformer",
      "band_split",
      "tencoder",
      "mask_estimator"
    ],
    "pipelineTags": [
      "audio-to-audio"
    ],
    "repoKeywords": [
      "demucs",
      "htdemucs",
      "bs-roformer",
      "source-separation",
      "voice-isolator"
    ],
    "stages": [
      {
        "id": "sep_t",
        "label": "Time-Domain Waveform U-Net Conv Branch (Phase Preserved)",
        "badge": "WAVEFORM U-NET",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, C, T_t]",
        "formula": "H_t = TimeEncoder_UNet(raw_mix)",
        "summary": "Encodes raw time-domain pressure samples directly without discarding fine phase transients.",
        "subModules": [
          "Time Strided Conv1d",
          "GLU Bottleneck",
          "Phase Preservation"
        ],
        "tensorPatterns": [
          "tencoder"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "sep_f",
        "label": "Complex STFT Band-Split / Spectrogram U-Net Branch",
        "badge": "COMPLEX STFT U-NET",
        "opKind": "spectral",
        "componentKind": "audio_frontend",
        "shapeExpr": "[B, C, F_band, T_f]",
        "formula": "H_f = SpecEncoder(ComplexSTFT(raw_mix))",
        "summary": "Decomposes audio across sub-band frequency bins (e.g., bass, vocals, cymbals) to isolate overlapping harmonic spectra.",
        "subModules": [
          "Complex STFT Re+Im",
          "Sub-Band Split Conv",
          "Frequency Compress"
        ],
        "tensorPatterns": [
          "encoder",
          "band_split"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "sep_xtr",
        "label": "Dual-Path Time <-> Frequency Cross-Transformer & RoPE Stack",
        "badge": "CROSS-DOMAIN TR",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, C, T_f, D]",
        "formula": "H_tf = CrossDomainRoPE_L(TimeBranch=H_t, FreqBranch=H_f)",
        "summary": "Alternates time-domain self-attention, frequency-band attention, and cross-domain coupling (HTDemucs / BS-RoFormer).",
        "subModules": [
          "Dual-Path Time Attn",
          "Freq Band RoPE Attn",
          "Time<->Freq Cross-Attn"
        ],
        "tensorPatterns": [
          "crosstransformer",
          "layers"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 5,
        "edgesFrom": [
          "sep_t",
          "sep_f"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "sep_mask",
        "label": "K-Stem Complex Wiener Mask + Dual Decoder Reconstruction",
        "badge": "K-STEM DECODER",
        "opKind": "renderer",
        "componentKind": "vocoder_synth",
        "shapeExpr": "[B, K_stems, 2, T_samples]",
        "formula": "stem_k = iSTFT(Mask_k * Mix_STFT) + TimeDec_k(H_tf)",
        "summary": "Splits K isolated stems (drums, bass, vocals, other — or clean speech vs noise) cleanly into phase-coherent waveforms.",
        "subModules": [
          "Per-Stem Complex Mask",
          "Time + Freq Decoders",
          "K Isolated Audio Tracks"
        ],
        "tensorPatterns": [
          "decoder",
          "tdecoder",
          "mask_est"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "sep_xtr"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "libraryNames": [
      "inworld-voice-isolation"
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "audio.audio_captioning_encoder_decoder",
    "domainFamily": "audio",
    "title": "Acoustic-to-Text Automated Audio Captioner (EnCLAP / Pengi)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "modelTypes": [
      "pengi",
      "audio_captioner"
    ],
    "architectures": [
      "PengiForConditionalGeneration",
      "AudioCaptionerModel"
    ],
    "tensorPatterns": [
      "audio_encoder",
      "caption_decoder",
      "mapping_network"
    ],
    "pipelineTags": [
      "audio-to-audio"
    ],
    "repoKeywords": [
      "pengi",
      "audio-captioning",
      "clotho",
      "audiocaps"
    ],
    "stages": [
      {
        "id": "acap_front",
        "label": "Audio Spectrogram / Codec Acoustic Stem",
        "badge": "AUDIO STEM",
        "opKind": "spectral",
        "componentKind": "audio_frontend",
        "shapeExpr": "[B, T_spec, F]",
        "formula": "S = LogMel_or_Codec(audio_clip)",
        "summary": "Converts arbitrary field recordings, animal calls, or foley sounds into structured acoustic features.",
        "subModules": [
          "Mel Spectrogram",
          "Patch / Conv Framing",
          "Norm & Pos Emb"
        ],
        "tensorPatterns": [
          "audio_encoder\\.patch_embed"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "acap_enc",
        "label": "HTSAT / Swin-Audio Hierarchical Acoustic Encoder",
        "badge": "HTSAT ENCODER",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, T_clip, D_a]",
        "formula": "Z_a = AcousticSwin_L(S)",
        "summary": "Aggregates local sound events and global acoustic scenes across time and frequency windows.",
        "subModules": [
          "Windowed Audio Attn",
          "Patch Merge Stages",
          "Semantic Clip Features"
        ],
        "tensorPatterns": [
          "audio_encoder\\.layers"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "acap_front"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "acap_dec",
        "label": "Cross-Attention Autoregressive Audio Caption Text Decoder",
        "badge": "CAPTION XATTN DEC",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, L_cap, D]",
        "formula": "H_txt = CrossAttn(CausalSelfAttn(Y), Z_a)",
        "summary": "Generates natural-language descriptions of sounds, environment acoustics, and temporal event order by cross-attending Z_a.",
        "subModules": [
          "Caption Causal Attn",
          "Audio-Text Cross-Attn",
          "Caption FFN"
        ],
        "tensorPatterns": [
          "text_decoder\\.layers",
          "cross_attention"
        ],
        "previewKind": "causal",
        "column": "right",
        "repeatCountKey": "decoder_layers",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "acap_enc"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "acap_head",
        "label": "Natural-Language Audio Description Vocab Head",
        "badge": "CAPTION VOCAB HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, L_cap, V]",
        "formula": "logits = LM_Head(H_txt)",
        "summary": "Decodes fluent descriptive captions detailing foreground sound events and background ambiance.",
        "subModules": [
          "Final LayerNorm",
          "Vocab Linear",
          "Beam Search Caption"
        ],
        "tensorPatterns": [
          "lm_head"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "acap_dec"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "audio.symbolic_music_transformer",
    "domainFamily": "audio",
    "title": "Relative-Pitch MIDI Symbolic Music Transformer (Music Transformer / MuseNet)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.causal_next_token"
    ],
    "modelTypes": [
      "music_transformer",
      "musenet"
    ],
    "architectures": [
      "MusicTransformerLM"
    ],
    "tensorPatterns": [
      "rel_pos_skew",
      "midi_emb",
      "bar_pos"
    ],
    "pipelineTags": [],
    "repoKeywords": [
      "music-transformer",
      "musenet",
      "midi-lm",
      "midi",
      "pop2piano",
      "mt3"
    ],
    "stages": [
      {
        "id": "smt_in",
        "label": "Sparse REMI / Performance-Event MIDI Tokenization",
        "badge": "REMI MIDI EMBED",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, L_events, D]",
        "formula": "E_0 = EventEmbed([Bar, Beat, NoteOn, Velocity, TimeShift])",
        "summary": "Represents polyphonic scores as sequential symbolic MIDI performance tokens carrying tempo, meter, dynamics, and chords.",
        "subModules": [
          "Event Type Lookup",
          "Bar/Beat Metric Index",
          "Event Scale + Drop"
        ],
        "tensorPatterns": [
          "embedding",
          "tok_emb"
        ],
        "previewKind": "causal",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "smt_rel",
        "label": "O(L^2 D) Skewed Relative-Time Self-Attention Backbone",
        "badge": "SKEWED REL-ATTN",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, L_events, D]",
        "formula": "Attn = Softmax((Q*K^T + Skew(Q*E_rel^T)) / sqrt(d) + M_causal) * V",
        "summary": "Computes memory-efficient skewed relative distance attention so harmonic intervals and repeated chorus motifs generalize cleanly across bars.",
        "subModules": [
          "Causal Event QKV",
          "Skewed Relative Shift E_r",
          "Motif Repetition FFN"
        ],
        "tensorPatterns": [
          "layers",
          "r_attn"
        ],
        "previewKind": "causal",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "smt_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "smt_mem",
        "label": "Optional Bar/Section Long-Range Recurrent / Cross Context",
        "badge": "BAR MEMORY FFN",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, L_events, D]",
        "formula": "H_bar = CrossOrSegAttn(H_rel, MotifMemory)",
        "summary": "Conditions ongoing phrases on previous structural themes (verse/chorus A-B-A) over multi-minute compositions.",
        "subModules": [
          "Phrase Query Attn",
          "Motif Summary Align",
          "Harmonic FFN"
        ],
        "tensorPatterns": [
          "memory_attn"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "smt_rel"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "smt_head",
        "label": "Autoregressive Next Symbolic MIDI Score Token Head",
        "badge": "MIDI EVENT HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, L_events, V_midi]",
        "formula": "P(event_t) = Softmax(Linear(H_bar))",
        "summary": "Outputs calibrated probability distributions over notes, durations, velocities, and timing shifts.",
        "subModules": [
          "Final Norm",
          "MIDI Event Logits",
          "Nucleus Note Sample"
        ],
        "tensorPatterns": [
          "head",
          "lm_head"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "smt_mem"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "audio.audio_editing_inpainting",
    "domainFamily": "audio",
    "title": "Span-Masked Non-AR Speech Editing & Infilling (Voicebox / Audiobox)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.flow_matching"
    ],
    "trainingObjectives": [
      "objective.masked_reconstruction"
    ],
    "modelTypes": [
      "audio_inpainting",
      "voicebox_inpaint"
    ],
    "architectures": [
      "VoiceboxInpaintModel",
      "AudioEditingFlowModel"
    ],
    "tensorPatterns": [
      "inpaint_mask",
      "phoneme_emb",
      "flow_unet"
    ],
    "pipelineTags": [
      "audio-to-audio"
    ],
    "repoKeywords": [
      "voicebox",
      "audiobox",
      "audio-inpainting"
    ],
    "stages": [
      {
        "id": "ainp_in",
        "label": "Unmasked Acoustic Context + Flow-Noised Target Span + Aligned Text",
        "badge": "MASK + TEXT PACK",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, T_mel, D]",
        "formula": "X_in = Concat(Mel_ctx*(1-m), z_t*m, PhoneAlign(Text), t_emb)",
        "summary": "Concatenates surrounding clean voice context outside mask m with interpolated noisy frames inside the edited span plus phoneme alignment.",
        "subModules": [
          "Context Mel Preservation",
          "Masked Target Span",
          "Phoneme Time Align"
        ],
        "tensorPatterns": [
          "input_proj",
          "phoneme_emb"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "ainp_time",
        "label": "Continuous Flow-Matching Schedule (Euler / Midpoint ODE)",
        "badge": "FLOW TIMESTEP",
        "opKind": "embed",
        "componentKind": "timestep_schedule",
        "shapeExpr": "[B, D_t]",
        "formula": "t_emb = TimestepMLP(t); z_t = (1-t)*eps + t*Mel_target",
        "summary": "Guides bidirectional flow matching smoothly from noise to seamless boundary-matched acoustic features.",
        "subModules": [
          "Continuous t Embed",
          "Flow Time MLP",
          "Boundary Interpolant"
        ],
        "tensorPatterns": [
          "time_embed"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "ainp_flow",
        "label": "Bidirectional Non-Causal Flow-Matching Transformer Stack (Voicebox)",
        "badge": "BIDIR FLOW TRANS",
        "opKind": "attention",
        "componentKind": "dit_block",
        "shapeExpr": "[B, T_mel, D]",
        "formula": "v_theta = BidirRoPE_DiT(X_in, t_emb); Mel_hat = ODE(v_theta)",
        "summary": "Sees BOTH past and future clean context around the masked interval, matching speaker voice, room reverb, and seamless pitch transitions.",
        "subModules": [
          "Bidir Past+Future Attn",
          "AdaLN Flow Conditioning",
          "Boundary-Smooth ODE"
        ],
        "tensorPatterns": [
          "transformer\\.blocks"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "depth",
        "defaultRepeatCount": 24,
        "edgesFrom": [
          "ainp_in",
          "ainp_time"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "ainp_voc",
        "label": "Seamless Inpainted Mel Blend + Vocos / HiFi-GAN Waveform Out",
        "badge": "VOCODER SYNTH",
        "opKind": "renderer",
        "componentKind": "vocoder_synth",
        "shapeExpr": "[B, 1, T_samples]",
        "formula": "wav_edited = Vocoder(Mel_ctx*(1-m) + Mel_hat*m)",
        "summary": "Splices inpainted acoustic frames seamlessly with original context and renders continuous natural speech.",
        "subModules": [
          "Masked Span Splice",
          "Phase / Snake Upsample",
          "Seamless Edited Audio"
        ],
        "tensorPatterns": [
          "vocoder"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "ainp_flow"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "dit_block(L * (attn + ffn + adaln))"
  }
] as SubfamilyCatalogEntry[]
