import type { SubfamilyCatalogEntry } from '../../../engine/domains/types'

export const SUBFAMILIES = [
  {
    "id": "text.causal_dense_llm",
    "domainFamily": "text",
    "title": "Causal Dense LLM Decoder",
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
      "llama",
      "qwen2",
      "qwen2_5",
      "qwen3",
      "gemma2",
      "gemma3_text",
      "olmo2",
      "olmo3",
      "smollm3",
      "mistral",
      "phi3",
      "phi4",
      "bloom",
      "gpt2",
      "opt",
      "gpt_neo",
      "gpt_neox_japanese",
      "gpt_bigcode",
      "openai-gpt",
      "ctrl",
      "xglm",
      "mpt",
      "persimmon",
      "stablelm",
      "starcoder2",
      "biogpt",
      "gpt-sw3",
      "cpmant",
      "glm",
      "glm4",
      "modernbert-decoder",
      "arcee",
      "cohere2",
      "helium",
      "internlm3",
      "exaone",
      "exaone4",
      "ernie4_5",
      "hunyuan_v1_dense",
      "seed_oss",
      "apertus",
      "ministral",
      "ministral3",
      "jais2",
      "iquestcoder",
      "vaultgemma",
      "gemma3n_text",
      "cwm",
      "nanochat",
      "granite_swa",
      "solar_open",
      "gemma",
      "granite",
      "baichuan",
      "olmo",
      "hf_olmo",
      "olmicro",
      "internlm2",
      "transfo-xl",
      "mimo",
      "domynedge",
      "infix_v1",
      "tinyllama",
      "qwen",
      "nemotron",
      "nemotron-nas"
    ],
    "repoKeywords": [
      "deepseek-r1-distill-qwen",
      "llama-3.2-3b",
      "qwen2.5-coder",
      "qwen3-4b-gguf",
      "tencent-hunyuan-large",
      "nemotron-4-",
      "mistral-large",
      "mistral-small",
      "nemotron-4-340b",
      "nemotron-nano",
      "mistral-large-3",
      "grok-1",
      "soofi-s-base"
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "text.causal_parallel_block",
    "domainFamily": "text",
    "title": "Causal Parallel-Block LLM",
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
      "falcon",
      "gpt_neox",
      "gptj",
      "codegen",
      "phi",
      "cohere",
      "pythia"
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "text.causal_moe",
    "domainFamily": "text",
    "title": "Sparse Mixture-of-Experts LLM",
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
      "qwen3_moe",
      "mixtral",
      "glm4_moe",
      "gpt_oss",
      "minicpm5_moe",
      "dbrx",
      "arctic",
      "qwen2_moe",
      "olmoe",
      "flex_olmo",
      "granitemoe",
      "granitemoeshared",
      "phimoe",
      "ernie4_5_moe",
      "hunyuan_v1_moe",
      "hy_v3",
      "hy_v4",
      "dots1",
      "exaone_moe",
      "minimax_m2",
      "longcat_flash",
      "mimo_v2_flash",
      "param2moe",
      "glm4_moe_lite",
      "step3p5",
      "afmoe",
      "laguna",
      "ergo",
      "flint",
      "kolibri1",
      "mellum",
      "zaya",
      "cohere2_moe",
      "doge",
      "ernie5_5_moe",
      "grug_moe",
      "sarvam_moe",
      "mimo_v2",
      "mistral_large4",
      "gigachat4",
      "nanbeige",
      "solar_open2",
      "solar",
      "olala",
      "beam",
      "alice_ai",
      "muse_glimmer",
      "pro_v",
      "hy_v4_flash"
    ],
    "configKeys": [
      "num_local_experts",
      "num_experts",
      "n_routed_experts"
    ],
    "libraryNames": [
      "longcat-flash-lite"
    ],
    "repoKeywords": [
      "longcat-flash",
      "mixtral",
      "grok-2"
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "text.causal_mla",
    "domainFamily": "text",
    "title": "Multi-Head Latent Attention (MLA) MoE LLM",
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
      "deepseek_v2",
      "deepseek_v3",
      "minicpm3",
      "sarvam_mla",
      "axk1",
      "youtu",
      "deepseek_v41",
      "kimi_k2",
      "kimi_k3",
      "kimi_k31",
      "glm_moe_dsa",
      "motif"
    ],
    "configKeys": [
      "kv_lora_rank",
      "qk_nope_head_dim"
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "text.encoder_only_postln",
    "domainFamily": "text",
    "title": "Bidirectional Encoder (Post-LN / Classic)",
    "priority": "P1",
    "status": "verified_native",
    "usesNativeTransformerRenderer": true,
    "trainingObjectives": [
      "objective.masked_token_prediction"
    ],
    "modelTypes": [
      "bert",
      "roberta",
      "xlm-roberta",
      "xlm_roberta",
      "deberta",
      "deberta-v2",
      "deberta_v2",
      "mpnet",
      "distilbert",
      "albert",
      "electra",
      "ernie",
      "camembert",
      "new",
      "nvembed"
    ],
    "repoKeywords": [
      "nv-embed",
      "stella_en"
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "text.encoder_only_rope",
    "domainFamily": "text",
    "title": "Bidirectional RoPE Encoder",
    "priority": "P1",
    "status": "verified_native",
    "usesNativeTransformerRenderer": true,
    "trainingObjectives": [
      "objective.masked_token_prediction"
    ],
    "modelTypes": [
      "modernbert",
      "nomic_bert",
      "gte",
      "eurobert",
      "ultrabert",
      "jina_embeddings_v3",
      "embedding_gemma2",
      "roberta-prelayernorm",
      "megatron-bert",
      "rembert",
      "flaubert",
      "roc_bert",
      "splinter",
      "data2vec-text"
    ],
    "repoKeywords": [
      "jina-embeddings-v3",
      "jina-reranker"
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "text.encoder_decoder",
    "domainFamily": "text",
    "title": "Sequence-to-Sequence Encoder-Decoder",
    "priority": "P1",
    "status": "verified_native",
    "usesNativeTransformerRenderer": true,
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.span_corruption"
    ],
    "modelTypes": [
      "t5",
      "mt5",
      "umt5",
      "bart",
      "mbart",
      "pegasus",
      "pegasus_x",
      "bigbird_pegasus",
      "led",
      "longt5",
      "prophetnet",
      "plbart",
      "mvp",
      "blenderbot",
      "blenderbot-small",
      "marian",
      "m2m_100",
      "fsmt",
      "bert-generation",
      "indictrans"
    ],
    "repoKeywords": [
      "indictrans2"
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "text.sparse_indexer_llm",
    "domainFamily": "text",
    "title": "Sparse Indexer & Hyper-Connection LLM",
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
      "deepseek_v32",
      "deepseek_v4"
    ],
    "configKeys": [
      "index_topk",
      "index_head_dim"
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "text.hybrid_linear_attention",
    "domainFamily": "text",
    "title": "Hybrid Linear Attention + Causal GQA",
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
      "qwen3_5",
      "qwen3_5_text",
      "qwen3_5_moe",
      "qwen4_moe",
      "qwen4_moe_text",
      "qwen3_next",
      "kimi_linear",
      "olmo_hybrid",
      "lara_mini",
      "minimax_m1",
      "minimax_text_01",
      "inkling2",
      "qwen4_exp"
    ],
    "configKeys": [
      "linear_conv_kernel_dim",
      "linear_num_value_heads"
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "text.pure_ssm_mamba",
    "domainFamily": "text",
    "title": "Selective State-Space Sequence Model (Mamba / Mamba-2 / Hyena)",
    "priority": "P3",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.causal_next_token"
    ],
    "modelTypes": [
      "mamba",
      "mamba2",
      "falcon_mamba",
      "striped_hyena"
    ],
    "architectures": [
      "MambaForCausalLM",
      "Mamba2ForCausalLM",
      "FalconMambaForCausalLM",
      "StripedHyenaForCausalLM"
    ],
    "configKeys": [
      "state_size",
      "conv_kernel"
    ],
    "tensorPatterns": [
      "mixer\\.A_log",
      "mixer\\.dt_proj",
      "mixer\\.in_proj",
      "mixer\\.conv1d"
    ],
    "pipelineTags": [
      "text-generation"
    ],
    "repoKeywords": [
      "mamba",
      "falcon-mamba",
      "stripedhyena"
    ],
    "stages": [
      {
        "id": "ssm_embed",
        "label": "Token Embedding & Pre-RMSNorm",
        "badge": "SSM EMBED",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, L, D_enc]",
        "formula": "X_0 = RMSNorm(Embed_tokens[ids])",
        "summary": "Maps token IDs to continuous embeddings without explicit additive positional vectors; sequence order arises from causal convolution and recurrent scan decay.",
        "subModules": [
          "Vocab Embedding Table",
          "Pre-Scan RMSNorm"
        ],
        "tensorPatterns": [
          "embeddings",
          "embed_tokens"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "ssm_scan",
        "label": "Selective State-Space Scan Block (Mamba / Mamba-2)",
        "badge": "SELECTIVE SSM",
        "opKind": "ssm",
        "componentKind": "ssm_scan",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 24,
        "shapeExpr": "[B, L, D_enc]",
        "formula": "h_t = exp(Delta_t * A) * h_{t-1} + Delta_t * B_t * x_t; y_t = C_t * h_t",
        "summary": "Splits input into data & gate branches, applies short Conv1D, computes input-dependent discretization (Delta, B, C), and scans O(N) recurrent state without KV cache.",
        "subModules": [
          "Linear In-Proj Split (x, z)",
          "Causal Depthwise Conv1D (k=4)",
          "Discretizer & Recurrent Scan h_t",
          "SiLU Gate Output Projection"
        ],
        "tensorPatterns": [
          "in_proj",
          "conv1d",
          "A_log",
          "dt_proj",
          "out_proj"
        ],
        "previewKind": "sliding_window",
        "edgesFrom": [
          "ssm_embed"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "ssm_head",
        "label": "Final RMSNorm & LM Logits Head",
        "badge": "LM HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, L, V]",
        "formula": "logits = W_lm * RMSNorm(h_L)",
        "summary": "Applies final RMSNorm and projects linear-scan representations to next-token vocabulary logits.",
        "subModules": [
          "Final RMSNorm",
          "Unembedding Head"
        ],
        "tensorPatterns": [
          "norm_f",
          "lm_head"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "ssm_scan"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "ssm_rnn(L * (state + ffn))"
  },
  {
    "id": "text.hybrid_ssm_transformer",
    "domainFamily": "text",
    "title": "Scheduled Hybrid SSM + Attention + MoE (Jamba / Nemotron-H / Falcon-H1)",
    "priority": "P3",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.causal_next_token"
    ],
    "modelTypes": [
      "jamba",
      "zamba",
      "zamba2",
      "bamba",
      "falcon_h1",
      "nemotron_h",
      "granitemoehybrid",
      "bailing_hybrid",
      "stripedhyena"
    ],
    "architectures": [
      "JambaForCausalLM",
      "Zamba2ForCausalLM",
      "BambaForCausalLM",
      "FalconH1ForCausalLM",
      "NemotronHForCausalLM",
      "GraniteMoeHybridForCausalLM"
    ],
    "configKeys": [
      "hybrid_override_pattern",
      "attn_layer_offset"
    ],
    "tensorPatterns": [
      "mamba",
      "self_attn",
      "feed_forward\\.router"
    ],
    "pipelineTags": [
      "text-generation"
    ],
    "repoKeywords": [
      "jamba",
      "zamba",
      "bamba",
      "nemotron-h",
      "falcon-h1"
    ],
    "stages": [
      {
        "id": "hyb_embed",
        "label": "Token Embedding & Hybrid Layer Schedule",
        "badge": "HYBRID EMBED",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, L, D_enc]",
        "formula": "H_0 = E[x_ids]; layer_types[l] in {mamba, attention}",
        "summary": "Maps input sequence IDs into the residual stream configured with per-layer hybrid schedules.",
        "subModules": [
          "Vocab Embedding Table",
          "Hybrid Schedule Router"
        ],
        "tensorPatterns": [
          "embed_tokens"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "hyb_mamba",
        "label": "Mamba-2 SSM Backbone Layers",
        "badge": "SSM STREAM",
        "column": "left",
        "opKind": "ssm",
        "componentKind": "ssm_scan",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 20,
        "shapeExpr": "[B, L, D_enc]",
        "formula": "h_ssm = OutProj(Scan(Conv1d(x), A_bar, B_bar, C) * SiLU(z))",
        "summary": "Handles majority of depth via O(N) Mamba selective scans to compress arbitrarily long context at O(1) KV memory.",
        "subModules": [
          "In-Proj Split",
          "Causal Conv1D",
          "Selective SSM Scan",
          "Gate Residual"
        ],
        "tensorPatterns": [
          "mamba",
          "ssm",
          "A_log"
        ],
        "previewKind": "sliding_window",
        "edgesFrom": [
          "hyb_embed"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "hyb_attn",
        "label": "Periodic GQA Attention Layers",
        "badge": "GQA RECALL",
        "column": "right",
        "opKind": "attention",
        "componentKind": "attention_block",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 4,
        "shapeExpr": "[B, L, D_enc]",
        "formula": "h_attn = O_proj(GQA(RoPE(Q), RoPE(K), V))",
        "summary": "Injects periodic full Grouped-Query Attention layers (e.g., 1:7 ratio or parallel Falcon-H1) for exact associative copy recall.",
        "subModules": [
          "Pre-Norm",
          "GQA QKV + RoPE",
          "Causal Softmax Attn",
          "Hybrid FFN / MoE"
        ],
        "tensorPatterns": [
          "self_attn",
          "q_proj",
          "k_proj"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "hyb_embed"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "hyb_head",
        "label": "Merged Residual Stream & LM Head",
        "badge": "LM HEAD",
        "column": "center",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, L, V]",
        "formula": "logits = W_lm * RMSNorm(h_merged)",
        "summary": "Merges SSM and periodic attention streams and projects final normalized states into vocabulary predictions.",
        "subModules": [
          "Final RMSNorm",
          "LM Linear Head",
          "Next-Token Distribution"
        ],
        "tensorPatterns": [
          "norm",
          "lm_head"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "hyb_mamba",
          "hyb_attn"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "ssm_rnn(L * (state + ffn))"
  },
  {
    "id": "text.linear_rnn_xlstm",
    "domainFamily": "text",
    "title": "Linear RNN & Matrix Memory LM (RWKV-7 / xLSTM / RecurrentGemma)",
    "priority": "P3",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.causal_next_token"
    ],
    "modelTypes": [
      "rwkv",
      "rwkv7",
      "xlstm",
      "recurrent_gemma",
      "rwkv6"
    ],
    "architectures": [
      "RwkvForCausalLM",
      "Rwkv7ForCausalLM",
      "RecurrentGemmaForCausalLM",
      "xLSTMForCausalLM"
    ],
    "tensorPatterns": [
      "time_decay",
      "time_mix",
      "rg_lru",
      "mlstm"
    ],
    "pipelineTags": [
      "text-generation"
    ],
    "repoKeywords": [
      "rwkv",
      "xlstm",
      "recurrentgemma"
    ],
    "stages": [
      {
        "id": "rnn_in",
        "label": "Token Embedding + Token-Shift Mix",
        "badge": "TOKEN SHIFT",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, L, D_enc]",
        "formula": "x_mix = mu * x_t + (1 - mu) * x_{t-1}",
        "summary": "Embeds tokens and blends adjacent timestep vectors (RWKV token shift or causal Conv1D stem) prior to linear recurrence.",
        "subModules": [
          "Vocab Token Embed",
          "Token-Shift Interpolation"
        ],
        "tensorPatterns": [
          "embeddings",
          "time_mix"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "rnn_cell",
        "label": "WKV / RG-LRU / mLSTM Matrix State Cell",
        "badge": "MATRIX RNN",
        "opKind": "rnn",
        "componentKind": "linear_rnn",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 24,
        "shapeExpr": "[B, L, D_enc]",
        "formula": "S_t = Decay_t * S_{t-1} + v_t * k_t^T; y_t = GroupNorm(q_t^T * S_t)",
        "summary": "Updates fixed-size exponential-decay vector/matrix key-value memory via RWKV-7 Generalized Delta Rule, mLSTM, or RG-LRU.",
        "subModules": [
          "Decay & Receptance Proj",
          "Matrix State S_t Update",
          "GroupNorm Output Gate"
        ],
        "tensorPatterns": [
          "time_decay",
          "rg_lru",
          "mlstm"
        ],
        "previewKind": "sliding_window",
        "edgesFrom": [
          "rnn_in"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "rnn_ffn",
        "label": "Channel-Mix / GeGLU Feed-Forward Stack",
        "badge": "CHANNEL MIX",
        "opKind": "mlp",
        "componentKind": "attention_block",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 24,
        "shapeExpr": "[B, L, D_enc]",
        "formula": "y = h + W_out * (SquaredReLU / GeGLU)(W_in * Norm(h))",
        "summary": "Per-token non-linear channel mixing expanding hidden width before residual addition.",
        "subModules": [
          "Pre-FFN Norm",
          "Channel-Mix FFN",
          "Residual Merge"
        ],
        "tensorPatterns": [
          "channel_mix",
          "mlp"
        ],
        "previewKind": "ffn",
        "edgesFrom": [
          "rnn_cell"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "rnn_head",
        "label": "Final Norm & Vocabulary Logits",
        "badge": "LM HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, L, V]",
        "formula": "logits = W_lm * LayerNorm(h_L)",
        "summary": "Produces next-token logits with constant memory footprint regardless of sequence length.",
        "subModules": [
          "Final Norm",
          "Vocabulary Linear Head"
        ],
        "tensorPatterns": [
          "head",
          "lm_head"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "rnn_ffn"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "ssm_rnn(L * (state + ffn))"
  },
  {
    "id": "text.causal_conv_hybrid",
    "domainFamily": "text",
    "title": "Short-Convolution + GQA Hybrid LM (LFM2 / LFM2-MoE / LFM3)",
    "priority": "P3",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.causal_next_token"
    ],
    "modelTypes": [
      "lfm2",
      "lfm2_moe",
      "lfm3"
    ],
    "architectures": [
      "Lfm2ForCausalLM",
      "Lfm2MoeForCausalLM",
      "Lfm3ForCausalLM"
    ],
    "tensorPatterns": [
      "conv\\.in_proj",
      "short_conv",
      "self_attn"
    ],
    "pipelineTags": [
      "text-generation"
    ],
    "repoKeywords": [
      "lfm2",
      "lfm3",
      "liquid"
    ],
    "stages": [
      {
        "id": "lfm_emb",
        "label": "Token Embedding & Block Dispatcher",
        "badge": "LFM EMBED",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, L, D_enc]",
        "formula": "Z_0 = E[x_ids]",
        "summary": "Embeds discrete tokens for Liquid Foundation edge-optimized hybrid short-conv + attention architecture.",
        "subModules": [
          "Token Embedding",
          "Layer Dispatcher"
        ],
        "tensorPatterns": [
          "embed_tokens"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "lfm_conv",
        "label": "Multiplicative Gated Short-Conv1D Stack",
        "badge": "SHORT-CONV",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 12,
        "shapeExpr": "[B, L, D_enc]",
        "formula": "y = OutProj(B * DepthwiseConv1D_k(C * x))",
        "summary": "Mixes short causal neighborhoods with dual multiplicative gating (B, C gates) for ultra-low edge decoding latency.",
        "subModules": [
          "In-Proj Gate Split",
          "Causal Depthwise Conv1D",
          "Out-Proj Residual"
        ],
        "tensorPatterns": [
          "conv\\.in_proj",
          "short_conv"
        ],
        "previewKind": "sliding_window",
        "edgesFrom": [
          "lfm_emb"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "lfm_attn",
        "label": "Periodic RoPE GQA & SwiGLU Layers",
        "badge": "GQA + MLP",
        "opKind": "attention",
        "componentKind": "attention_block",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 4,
        "shapeExpr": "[B, L, D_enc]",
        "formula": "h = h + O_proj(GQA_RoPE(Norm(h))); h = h + SwiGLU(Norm(h))",
        "summary": "Interleaves sparse Grouped-Query Attention layers to capture long-range cross-token dependencies.",
        "subModules": [
          "GQA QKV + RoPE",
          "Causal Softmax",
          "SwiGLU / MoE FFN"
        ],
        "tensorPatterns": [
          "self_attn",
          "feed_forward"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "lfm_conv"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "lfm_head",
        "label": "Final RMSNorm & LM Head",
        "badge": "LM HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, L, V]",
        "formula": "logits = W_lm * RMSNorm(h_L)",
        "summary": "Predicts next-token vocabulary distribution.",
        "subModules": [
          "Final RMSNorm",
          "LM Projection"
        ],
        "tensorPatterns": [
          "lm_head"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "lfm_attn"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "unet_conv(sum(3x3 * C^2))"
  },
  {
    "id": "text.efficient_attention_encoder",
    "domainFamily": "text",
    "title": "Sub-Quadratic Long-Context Encoder (Longformer / BigBird / Nystrom)",
    "priority": "P3",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.masked_token_prediction"
    ],
    "modelTypes": [
      "longformer",
      "big_bird",
      "nystromformer",
      "yoso",
      "mra",
      "reformer",
      "funnel"
    ],
    "architectures": [
      "LongformerModel",
      "LongformerForMaskedLM",
      "BigBirdForMaskedLM",
      "BigBirdModel",
      "NystromformerModel",
      "ReformerModelWithLMHead",
      "FunnelModel"
    ],
    "configKeys": [
      "attention_window"
    ],
    "tensorPatterns": [
      "query_global",
      "key_global",
      "value_global",
      "landmarks"
    ],
    "pipelineTags": [
      "feature-extraction",
      "fill-mask"
    ],
    "repoKeywords": [
      "longformer",
      "bigbird",
      "nystromformer",
      "funnel"
    ],
    "stages": [
      {
        "id": "eff_emb",
        "label": "Long-Context Token + Global Mask Stem",
        "badge": "LONG EMBED",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, S_long, D_enc]",
        "formula": "X_0 = E[tokens] + P_pos[0..S]",
        "summary": "Encodes long multi-page sequences up to 4k-16k positions while marking global [CLS]/question summary tokens.",
        "subModules": [
          "Vocabulary Embedding",
          "Extended Position Embedding"
        ],
        "tensorPatterns": [
          "embeddings"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "eff_attn",
        "label": "Local Window + Global + Random Sparse Attn",
        "badge": "SPARSE O(N)",
        "opKind": "attention",
        "componentKind": "attention_block",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 12,
        "shapeExpr": "[B, S_long, D_enc]",
        "formula": "Attn_sparse = LocalWindow(w) U GlobalNodes(g) U RandomLinks(r)",
        "summary": "Replaces quadratic O(N^2) attention with O(N) banded sliding windows anchored by global hub tokens or Nystrom landmark pooling.",
        "subModules": [
          "Sliding Banded Window",
          "Global Relay Tokens",
          "FFN Residual Stack"
        ],
        "tensorPatterns": [
          "attention\\.self",
          "query_global",
          "key_global"
        ],
        "previewKind": "sliding_window",
        "edgesFrom": [
          "eff_emb"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "eff_head",
        "label": "Encoder Pooler & Task Head",
        "badge": "POOLER + HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_cls]",
        "formula": "y = Head(Pool_global(H_L))",
        "summary": "Pools global summary tokens for long-document classification, QA, or retrieval.",
        "subModules": [
          "Global Pooler Norm",
          "Classification / Span Head"
        ],
        "tensorPatterns": [
          "pooler",
          "classifier"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "eff_attn"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "text.encoder_conv_mixers",
    "domainFamily": "text",
    "title": "Specialized Conv/Bottleneck/Char BERT Encoders (ConvBERT / MobileBERT / CANINE)",
    "priority": "P3",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.masked_token_prediction"
    ],
    "modelTypes": [
      "convbert",
      "squeezebert",
      "mobilebert",
      "canine",
      "luke",
      "ibert",
      "xmod"
    ],
    "architectures": [
      "ConvBertModel",
      "SqueezeBertModel",
      "MobileBertModel",
      "CanineModel",
      "LukeModel",
      "IBertModel",
      "XmodModel"
    ],
    "tensorPatterns": [
      "conv_kernel",
      "bottleneck",
      "char_embeddings",
      "entity_embeddings"
    ],
    "pipelineTags": [
      "feature-extraction",
      "token-classification"
    ],
    "repoKeywords": [
      "convbert",
      "mobilebert",
      "canine",
      "luke",
      "xmod"
    ],
    "stages": [
      {
        "id": "cmix_in",
        "label": "Character Hash / Subword Bottleneck Embed",
        "badge": "BOTTLENECK EMBED",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, S, D_enc]",
        "formula": "Z_0 = Linear(HashOrCharEmbed(input))",
        "summary": "Embeds subwords into compact bottleneck width (MobileBERT) or maps raw Unicode characters cleanly via local Conv1D downsampling (CANINE).",
        "subModules": [
          "Char / Wordpiece Lookup",
          "Bottleneck Projection"
        ],
        "tensorPatterns": [
          "embeddings"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "cmix_conv",
        "label": "Span-Based Dynamic Depthwise Conv Mixers",
        "badge": "SPAN CONV",
        "column": "left",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 12,
        "shapeExpr": "[B, S, D_enc/2]",
        "formula": "y_conv = DepthwiseConv_k(K_s * x) (*) x",
        "summary": "Replaces redundant attention heads with dynamic depthwise span convolutions modeling n-gram syntax locally at low compute.",
        "subModules": [
          "Span Kernel Generator",
          "Lightweight Depthwise Conv1D"
        ],
        "tensorPatterns": [
          "conv_attn",
          "char_conv"
        ],
        "previewKind": "sliding_window",
        "edgesFrom": [
          "cmix_in"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "cmix_attn",
        "label": "Bottleneck Bidirectional Self-Attention & FFN",
        "badge": "BOTTLENECK ATTN",
        "column": "right",
        "opKind": "attention",
        "componentKind": "attention_block",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 12,
        "shapeExpr": "[B, S, D_enc]",
        "formula": "h = h + Upsample(Concat(Attn_local, ConvSpan))",
        "summary": "Merges local convolutional features alongside global bidirectional attention heads inside bottleneck residual streams.",
        "subModules": [
          "Mixed Attention+Conv Projections",
          "FFN Residual Stack"
        ],
        "tensorPatterns": [
          "encoder\\.layer",
          "attention"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "cmix_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "cmix_head",
        "label": "Task Classifier / MLM Head",
        "badge": "TASK HEAD",
        "column": "center",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_task]",
        "formula": "y = Classifier(Norm(h_final))",
        "summary": "Pools sequence or character states for edge classification, NER, or masked prediction.",
        "subModules": [
          "Norm & Pooler",
          "Output Projection"
        ],
        "tensorPatterns": [
          "classifier",
          "cls"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "cmix_conv",
          "cmix_attn"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "unet_conv(sum(3x3 * C^2))"
  },
  {
    "id": "text.encoder_decoder_moe",
    "domainFamily": "text",
    "title": "Sparse MoE Encoder-Decoder (Switch Transformers / NLLB-MoE)",
    "priority": "P3",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.span_corruption"
    ],
    "modelTypes": [
      "switch_transformers",
      "nllb-moe"
    ],
    "architectures": [
      "SwitchTransformersForConditionalGeneration",
      "NllbMoeForConditionalGeneration"
    ],
    "configKeys": [
      "encoder_sparse_step",
      "decoder_sparse_step"
    ],
    "tensorPatterns": [
      "router\\.classifier",
      "experts\\.expert_",
      "EncDecAttention"
    ],
    "pipelineTags": [
      "translation",
      "text2text-generation"
    ],
    "repoKeywords": [
      "switch-base",
      "switch-large",
      "nllb-moe"
    ],
    "stages": [
      {
        "id": "edmoe_in",
        "label": "Source Sequence Embedding & Relative Bias",
        "badge": "ENC EMBED",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, S_src, D_enc]",
        "formula": "X_0 = SharedEmbed[src_ids]",
        "summary": "Embeds multilingual or source tokens for sparse Mixture-of-Experts Seq2Seq translation and generation.",
        "subModules": [
          "Shared Vocab Table",
          "Relative Pos Bias"
        ],
        "tensorPatterns": [
          "shared",
          "encoder\\.embed_tokens"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "edmoe_enc",
        "label": "Bidirectional Sparse MoE Encoder",
        "badge": "ENC MOE",
        "opKind": "moe",
        "componentKind": "moe_router",
        "repeatCountKey": "encoder_layers",
        "defaultRepeatCount": 12,
        "shapeExpr": "[B, S_src, D_enc]",
        "formula": "H_enc = SwitchMoE_Encoder(BidirAttn(X_src))",
        "summary": "Encodes source text with bidirectional self-attention and Top-1 / Top-2 sparse expert routing (Switch / NLLB-MoE).",
        "subModules": [
          "Router Gate Scoring",
          "Sparse Encoder Experts",
          "Residual Merge"
        ],
        "tensorPatterns": [
          "encoder\\.block.*mlp\\.router",
          "encoder\\.block.*experts"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "edmoe_in"
        ],
        "dimExpr": "N_experts experts (top-K_active), D_enc"
      },
      {
        "id": "edmoe_dec",
        "label": "Causal Decoder + Cross-Attention over H_enc",
        "badge": "DEC X-ATTN + MOE",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "repeatCountKey": "decoder_layers",
        "defaultRepeatCount": 12,
        "shapeExpr": "[B, S_tgt, D_enc]",
        "formula": "H_dec = MoE_FFN(CrossAttn(CausalAttn(Y_tgt), H_enc))",
        "summary": "Autoregressively decodes target sequence by cross-attending over encoder memory H_enc and routing sparse decoder experts.",
        "subModules": [
          "Decoder Q / Encoder KV Proj",
          "Cross-Attention Alignment",
          "MoE Output Residual"
        ],
        "tensorPatterns": [
          "decoder\\.block.*EncDecAttention",
          "decoder\\.block.*experts"
        ],
        "previewKind": "cross_attention",
        "edgesFrom": [
          "edmoe_enc"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "edmoe_head",
        "label": "Final Decoder Norm & Vocab Logits",
        "badge": "LM HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, S_tgt, V]",
        "formula": "logits = W_lm * RMSNorm(H_dec)",
        "summary": "Projects decoder states to target vocabulary distributions.",
        "subModules": [
          "Final Decoder RMSNorm",
          "LM Head Projection"
        ],
        "tensorPatterns": [
          "lm_head"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "edmoe_dec"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "text.encoder_decoder_llm_adapted",
    "domainFamily": "text",
    "title": "LLM-Adapted Encoder-Decoder (T5Gemma / T5Gemma-2)",
    "priority": "P3",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.span_corruption"
    ],
    "modelTypes": [
      "t5gemma",
      "t5gemma2"
    ],
    "architectures": [
      "T5GemmaForConditionalGeneration",
      "T5Gemma2ForConditionalGeneration"
    ],
    "tensorPatterns": [
      "encoder\\.layers",
      "decoder\\.layers",
      "encoder_attn",
      "geglu"
    ],
    "pipelineTags": [
      "text2text-generation",
      "summarization"
    ],
    "repoKeywords": [
      "t5gemma"
    ],
    "stages": [
      {
        "id": "t5g_in",
        "label": "Gemma Tokenizer & Shared Vocabulary Embed",
        "badge": "GEMMA EMBED",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, S_src, D_enc]",
        "formula": "X_0 = sqrt(D_enc) * SharedEmbed[ids]",
        "summary": "Embeds source and prefix tokens using Gemma scaled embeddings converted for Seq2Seq pretraining.",
        "subModules": [
          "Shared Embedding Table",
          "Sqrt(D) Scaling + RoPE"
        ],
        "tensorPatterns": [
          "embed_tokens"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "t5g_enc",
        "label": "LLM-Adapted Bidirectional Encoder Stack",
        "badge": "BIDIR GEMMA ENC",
        "opKind": "attention",
        "componentKind": "attention_block",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 18,
        "shapeExpr": "[B, S_src, D_enc]",
        "formula": "H_enc = GeGLU_FFN(RoPE_BidirGQA(X_src))",
        "summary": "Converts Gemma decoder blocks into a bidirectional context encoder via unmasked GQA + GeGLU blocks.",
        "subModules": [
          "Encoder RMSNorm",
          "Bidirectional GQA",
          "GeGLU Encoder Stack"
        ],
        "tensorPatterns": [
          "encoder\\.layers"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "t5g_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "t5g_dec",
        "label": "Cross-Attention Causal Gemma Decoder",
        "badge": "X-ATTN DECODER",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 18,
        "shapeExpr": "[B, S_tgt, D_enc]",
        "formula": "H_dec = GeGLU(CrossAttn(CausalGQA(Y_tgt), H_enc))",
        "summary": "Queries bidirectional encoder memory H_enc at every decoder block via cross-attention and logit soft-capping.",
        "subModules": [
          "Decoder Causal + Cross Q/KV",
          "Cross-Attn Alignment",
          "GeGLU Decoder Merge"
        ],
        "tensorPatterns": [
          "decoder\\.layers",
          "cross_attn"
        ],
        "previewKind": "cross_attention",
        "edgesFrom": [
          "t5g_enc"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "t5g_head",
        "label": "Soft-Capped Tied LM Projection",
        "badge": "SOFTCAP HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, S_tgt, V]",
        "formula": "logits = cap * tanh((W_lm * RMSNorm(H_dec)) / cap)",
        "summary": "Applies final RMSNorm, tied vocabulary unembedding, and tanh soft-capping.",
        "subModules": [
          "Final RMSNorm",
          "Soft-Capped Tied Logits"
        ],
        "tensorPatterns": [
          "lm_head"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "t5g_dec"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "text.discrete_diffusion_lm",
    "domainFamily": "text",
    "title": "Masked Discrete Diffusion Language Model (Diffusion-Gemma / LLaDA / Dream / MDLM)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.discrete_diffusion"
    ],
    "trainingObjectives": [
      "objective.masked_token_prediction"
    ],
    "modelTypes": [
      "diffusion_gemma",
      "llada",
      "dream",
      "mdlm",
      "sedd"
    ],
    "architectures": [
      "DiffusionGemmaForCausalLM",
      "LLaDAModelLM",
      "DreamModel",
      "MDLMForMaskedLM"
    ],
    "configKeys": [
      "canvas_length"
    ],
    "tensorPatterns": [
      "mask_token",
      "timestep_emb",
      "model\\.layers"
    ],
    "pipelineTags": [
      "text-generation"
    ],
    "repoKeywords": [
      "llada",
      "dream-7b",
      "mdlm",
      "diffusion-gemma"
    ],
    "stages": [
      {
        "id": "dlm_mask",
        "label": "Noisy [MASK] Token Canvas & Timestep Cond",
        "badge": "MASK CANVAS",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, L_canvas, D_enc]",
        "formula": "x_t ~ MaskSchedule(x_0, p_mask = t), X_0 = E[x_t] + TimeEmbed(t)",
        "summary": "Constructs fixed-length token canvas partially corrupted with [MASK] tokens at noise ratio t in [0, 1].",
        "subModules": [
          "Masked Canvas Tokenize",
          "Embedding Matrix Lookup",
          "Noise Ratio Conditioning"
        ],
        "tensorPatterns": [
          "embed_tokens",
          "time_embed"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "dlm_time",
        "label": "Noise Ratio Schedule t in [0, 1] Conditioning",
        "badge": "NOISE SCHEDULE",
        "opKind": "embed",
        "componentKind": "timestep_schedule",
        "shapeExpr": "[B, D_t]",
        "formula": "t_emb = MLP(Sinusoid(mask_ratio_t))",
        "summary": "Encodes discrete mask-schedule noise level t informing the bidirectional backbone how aggressively to reconstruct missing slots.",
        "subModules": [
          "Noise Level Sinusoid",
          "Time Projection MLP"
        ],
        "tensorPatterns": [
          "time_embed"
        ],
        "previewKind": "embed",
        "edgesFrom": [
          "dlm_mask"
        ],
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "dlm_bidir",
        "label": "Unmasked Bidirectional Diffusion Transformer",
        "badge": "BIDIR TRANSF",
        "opKind": "attention",
        "componentKind": "attention_block",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 24,
        "shapeExpr": "[B, L_canvas, D_enc]",
        "formula": "H_L = BidirTransformer_RoPE(X_t)  (All positions attend symmetrically)",
        "summary": "Processes all visible context tokens and [MASK] slots simultaneously using full bidirectional self-attention (no causal mask).",
        "subModules": [
          "Pre-Norm",
          "Bidirectional RoPE QKV",
          "Global Canvas Self-Attn",
          "SwiGLU Residual Stack"
        ],
        "tensorPatterns": [
          "layers\\.",
          "self_attn",
          "mlp"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "dlm_time"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "dlm_unmask",
        "label": "Confidence-Ranked Iterative Unmasking Schedule",
        "badge": "DENOISE UNMASK",
        "opKind": "sampler",
        "componentKind": "dit_block",
        "repeatCountKey": "diffusion_steps",
        "defaultRepeatCount": 16,
        "shapeExpr": "[B, L_canvas, V]",
        "formula": "Remask_lowest_conf(Sample(Softmax(W_lm * H_L))) for step t = T .. 1",
        "summary": "Iteratively predicts missing vocabulary tokens in parallel, keeps highest-confidence tokens unmasked, and remasks uncertain slots across T steps.",
        "subModules": [
          "AdaLN / Confidence Score",
          "Parallel Top-Confidence Unmask",
          "Discrete Denoising Sweep"
        ],
        "tensorPatterns": [
          "lm_head"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "dlm_bidir"
        ],
        "subSteps": [
          {
            "id": "conf_score",
            "label": "Parallel Logits & Token Confidence Scoring",
            "badge": "PARALLEL LOGITS",
            "formula": "p_i = Softmax(W_lm * H_L[i]), conf_i = max_v p_i[v]",
            "shapeExpr": "[B, L_canvas, V]",
            "summary": "Scores every [MASK] position simultaneously across the whole vocabulary and measures max-probability confidence.",
            "body": [
              "Unlike autoregressive LLMs that emit 1 token per pass, discrete diffusion predicts all masked slots in parallel.",
              "Tokens whose top candidate probability is confident solidify first, resolving global structure before filling tricky connectors."
            ],
            "visualKind": "denoising_loop",
            "previewKind": "bidirectional"
          },
          {
            "id": "unmask_sweep",
            "label": "Iterative Confidence Unmasking Sweep (t = T -> 0)",
            "badge": "UNMASK LOOP",
            "formula": "x_{t-1} = KeepTopK(sampled, k(t)) U ReMask(uncertain)",
            "shapeExpr": "[B, L_canvas]",
            "summary": "Reveals top-k confident predicted words each pass and feeds the partially unmasked canvas back until zero [MASK] tokens remain.",
            "body": [
              "Over T denoising rounds, the noisy [MASK] canvas progressively crystallizes into fluent coherent prose.",
              "Easy structural tokens lock in early steps while nuanced word choices refine late in the schedule."
            ],
            "analogy": "Like solving a crossword puzzle: fill in the 100%-certain answers first, then use them as clues for harder clues.",
            "visualKind": "denoising_loop",
            "layerRange": [
              0,
              15
            ],
            "layerWords": [
              "Denoise Step",
              "Denoise Step"
            ]
          }
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "text.causal_ternary_bitnet",
    "domainFamily": "text",
    "title": "1.58-Bit Ternary Weight {-1, 0, +1} LLM (BitNet b1.58)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.causal_next_token"
    ],
    "modelTypes": [
      "bitnet"
    ],
    "architectures": [
      "BitNetForCausalLM",
      "BitNetModel"
    ],
    "configKeys": [
      "weight_bits"
    ],
    "tensorPatterns": [
      "bitlinear",
      "subln",
      "weight_scale",
      "ffn_sub_norm"
    ],
    "pipelineTags": [
      "text-generation"
    ],
    "repoKeywords": [
      "bitnet",
      "b1.58",
      "ternary"
    ],
    "stages": [
      {
        "id": "bit_in",
        "label": "Token Embedding & SubLN Activation Scale",
        "badge": "EMBED + INT8",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, L, D_enc]",
        "formula": "x_q = RoundClip(x * 127 / max(|x|), -128, 127)",
        "summary": "Embeds tokens into BF16 residual vectors and quantizes per-token activations dynamically to symmetric INT8 via AbsMax scaling.",
        "subModules": [
          "Vocab Embedding Table",
          "Dynamic AbsMax INT8 Quant"
        ],
        "tensorPatterns": [
          "embed_tokens"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "bit_lin",
        "label": "1.58-Bit Ternary BitLinear {-1, 0, +1} Stack",
        "badge": "TERNARY {-1,0,+1}",
        "opKind": "attention",
        "componentKind": "attention_block",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 24,
        "shapeExpr": "[B, L, D_enc]",
        "formula": "W_t = RoundClip(W / mean(|W|), -1, 1); y = SubLN(x_q @ W_t) * beta",
        "summary": "Replaces FP16 matrix multiplications with addition/subtraction-only ternary BitLinear weights {-1, 0, +1} plus SubLN normalization and ReLU^2 MLP.",
        "subModules": [
          "AbsMean Ternary Weights {-1,0,+1}",
          "SubLN + Causal Self-Attn",
          "Addition-Only ReLU^2 MLP"
        ],
        "tensorPatterns": [
          "attn_sub_norm",
          "ffn_sub_norm",
          "q_proj",
          "gate_proj"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "bit_in"
        ],
        "subSteps": [
          {
            "id": "ternary_quant",
            "label": "AbsMean Ternary Weight Quantization {-1, 0, +1}",
            "badge": "BITLINEAR 1.58B",
            "formula": "W_tilde = RoundClip(W / gamma, -1, 1), gamma = mean(|W|)",
            "shapeExpr": "[D_out, D_in] in {-1, 0, +1}",
            "summary": "Packs every learned weight matrix to just 1.58 bits per parameter (-1, 0, +1) with a scalar absmean dequant scale.",
            "body": [
              "Every matrix weight takes only three values {-1, 0, +1}. Zero means skip the connection, +1 adds activation, -1 subtracts it.",
              "Hardware executes BitLinear layers using pure integer additions rather than expensive floating-point multipliers."
            ],
            "analogy": "Like replacing heavy precision weights with simple +1 / 0 / -1 switches.",
            "visualKind": "qkv"
          },
          {
            "id": "bit_attn",
            "label": "Causal Self-Attention with SubLN",
            "badge": "SUBLN + ATTN",
            "formula": "Attn = Softmax((Q_bit * K_bit^T)/sqrt(d) + M_causal) * V_bit",
            "shapeExpr": "[B, H, L, d_h]",
            "summary": "Computes causal self-attention over BitLinear Q/K/V projections stabilized by pre-output SubLN normalization.",
            "visualKind": "softmax",
            "previewKind": "causal"
          },
          {
            "id": "bit_relu2_stack",
            "label": "Addition-Only ReLU^2 MLP & Layer Sweep",
            "badge": "RELU^2 + STACK",
            "formula": "y = x + BitLinear_down(SubLN(ReLU(BitLinear_up(x))^2))",
            "shapeExpr": "[B, L, D_enc]",
            "summary": "Runs high-sparsity squared-ReLU feed-forward layers across stacked BitNet decoder blocks.",
            "visualKind": "layer_stack",
            "layerRange": [
              0,
              23
            ],
            "layerWords": [
              "BitLinear",
              "ReLU^2 MLP"
            ]
          }
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "bit_mlp",
        "label": "BitLinear ReLU^2 Feed-Forward Stack",
        "badge": "BITLINEAR MLP",
        "opKind": "mlp",
        "componentKind": "attention_block",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 24,
        "shapeExpr": "[B, L, D_enc]",
        "formula": "y = x + BitLinear_down(SubLN(ReLU(BitLinear_up(x))^2))",
        "summary": "Applies ternary weight addition-only ReLU^2 MLP transformations with SubLN before residual merge.",
        "subModules": [
          "Pre-MLP Norm",
          "Channel Expansion",
          "Residual Add"
        ],
        "tensorPatterns": [
          "mlp",
          "feed_forward"
        ],
        "previewKind": "ffn",
        "edgesFrom": [
          "bit_lin"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "bit_head",
        "label": "Final RMSNorm & LM Output Head",
        "badge": "LM HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, L, V]",
        "formula": "logits = W_lm * RMSNorm(h_L)",
        "summary": "Projects BitNet hidden representations into next-token probability logits.",
        "subModules": [
          "Final SubLN/RMSNorm",
          "Vocabulary Unembedding"
        ],
        "tensorPatterns": [
          "norm",
          "lm_head"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "bit_mlp"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "text.causal_differential_attention",
    "domainFamily": "text",
    "title": "Differential Noise-Canceling Transformer (DiffLlama / DiffTransformer)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.causal_next_token"
    ],
    "modelTypes": [
      "diffllama"
    ],
    "architectures": [
      "DiffLlamaForCausalLM",
      "DiffLlamaModel"
    ],
    "configKeys": [
      "lambda_init"
    ],
    "tensorPatterns": [
      "lambda_q1",
      "lambda_k1",
      "lambda_q2",
      "subln"
    ],
    "pipelineTags": [
      "text-generation"
    ],
    "repoKeywords": [
      "diffllama",
      "differential-transformer"
    ],
    "stages": [
      {
        "id": "dlma_in",
        "label": "Token Embedding & Pre-RMSNorm",
        "badge": "EMBED + NORM",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, L, D_enc]",
        "formula": "X_0 = RMSNorm(E[ids])",
        "summary": "Embeds tokens and prepares paired query-key subspaces for noise-canceling differential attention.",
        "subModules": [
          "Token Embedding",
          "Pre-Attn RMSNorm"
        ],
        "tensorPatterns": [
          "embed_tokens"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "dlma_diff",
        "label": "Differential Noise-Canceling Attention Stack",
        "badge": "DIFF ATTN",
        "opKind": "attention",
        "componentKind": "attention_block",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 32,
        "shapeExpr": "[B, L, D_enc]",
        "formula": "DiffAttn = (Softmax(Q_1*K_1^T) - lambda * Softmax(Q_2*K_2^T)) * V",
        "summary": "Splits each head into paired maps (Q1,K1) and (Q2,K2), subtracting common-mode irrelevant attention noise with learnable scalar lambda.",
        "subModules": [
          "Paired (Q1, Q2) & (K1, K2) Proj",
          "Noise-Canceling Softmax Diff",
          "Per-Head GroupNorm & SwiGLU"
        ],
        "tensorPatterns": [
          "lambda_q1",
          "lambda_k1",
          "self_attn"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "dlma_in"
        ],
        "subSteps": [
          {
            "id": "paired_qk",
            "label": "Split Paired Query/Key Subspaces (Q1, Q2, K1, K2)",
            "badge": "PAIRED QK",
            "formula": "[Q_1; Q_2] = X*W_q, [K_1; K_2] = X*W_k",
            "shapeExpr": "[B, 2*H, L, d/2]",
            "summary": "Projects each token into twin Query and Key maps so Differential Attention can measure signal vs background attention.",
            "visualKind": "qkv"
          },
          {
            "id": "diff_sub",
            "label": "Differential Subtraction: Softmax1 - lambda * Softmax2",
            "badge": "NOISE CANCEL",
            "formula": "A_diff = (Softmax(Q_1*K_1^T/sqrt(d)) - lambda * Softmax(Q_2*K_2^T/sqrt(d)))",
            "shapeExpr": "[B, H, L, L]",
            "summary": "Subtracts the second noise-baseline attention map from the primary map, suppressing attention-sink distractions sharply.",
            "body": [
              "Standard Transformers often waste attention mass on irrelevant filler tokens. Differential Attention acts like noise-canceling headphones.",
              "Subtracting two independent softmax distributions zeroes out uniform background noise while sharpening key facts."
            ],
            "analogy": "Like noise-canceling headphones sampling ambient hum and subtracting it cleanly from the signal.",
            "visualKind": "softmax",
            "previewKind": "causal"
          },
          {
            "id": "diff_gn_stack",
            "label": "Head GroupNorm(1 - lambda_init) & SwiGLU Stack",
            "badge": "GROUPNORM + MLP",
            "formula": "y = x + (1 - lambda_init) * GroupNorm(A_diff * V) * W_o",
            "shapeExpr": "[B, L, D_enc]",
            "summary": "Applies per-head RMSNorm/GroupNorm scaled by (1 - lambda_init) before SwiGLU across all DiffLlama layers.",
            "visualKind": "layer_stack",
            "layerRange": [
              0,
              31
            ],
            "layerWords": [
              "DiffAttn",
              "SwiGLU"
            ]
          }
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "dlma_mlp",
        "label": "SwiGLU Feed-Forward Residual Stack",
        "badge": "SWIGLU FFN",
        "opKind": "mlp",
        "componentKind": "attention_block",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 24,
        "shapeExpr": "[B, L, D_enc]",
        "formula": "y = x + (SiLU(x*W_gate) (*) (x*W_up)) * W_down",
        "summary": "Transforms noise-filtered attention representations through SwiGLU feed-forward residual layers.",
        "subModules": [
          "Pre-MLP Norm",
          "Channel Expansion",
          "Residual Add"
        ],
        "tensorPatterns": [
          "mlp",
          "feed_forward"
        ],
        "previewKind": "ffn",
        "edgesFrom": [
          "dlma_diff"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "dlma_head",
        "label": "Final RMSNorm & LM Logits",
        "badge": "LM HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, L, V]",
        "formula": "logits = W_lm * RMSNorm(h_L)",
        "summary": "Generates vocabulary logits cleanly from noise-filtered residual features.",
        "subModules": [
          "Final RMSNorm",
          "LM Unembedding Head"
        ],
        "tensorPatterns": [
          "lm_head"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "dlma_mlp"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "text.causal_mixture_of_attention",
    "domainFamily": "text",
    "title": "Dual Mixture-of-Attention + Mixture-of-Experts (JetMoE)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.causal_next_token"
    ],
    "modelTypes": [
      "jetmoe"
    ],
    "architectures": [
      "JetMoeForCausalLM",
      "JetMoeModel"
    ],
    "tensorPatterns": [
      "MoA",
      "experts\\.weight",
      "kv_proj",
      "router"
    ],
    "pipelineTags": [
      "text-generation"
    ],
    "repoKeywords": [
      "jetmoe",
      "mixture-of-attention"
    ],
    "stages": [
      {
        "id": "jet_in",
        "label": "Token Embedding & Pre-RMSNorm",
        "badge": "JET EMBED",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, L, D_enc]",
        "formula": "X_0 = RMSNorm(E[ids])",
        "summary": "Embeds tokens for JetMoE dual sparse Mixture-of-Attention + Mixture-of-Experts layers.",
        "subModules": [
          "Token Embedding Table",
          "Pre-MoA RMSNorm"
        ],
        "tensorPatterns": [
          "embed_tokens"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "jet_moa",
        "label": "Sparse Mixture-of-Attention Heads (MoA)",
        "badge": "SPARSE MOA",
        "opKind": "moe",
        "componentKind": "moe_router",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 24,
        "shapeExpr": "[B, L, D_enc]",
        "formula": "MoA(x) = Sum_{e in TopK(gate_attn)} p_e * Attn(Q_e(x), K_shared, V_shared) * W_{o,e}",
        "summary": "Routes each token dynamically to Top-K query/output projection experts over shared KV projections.",
        "subModules": [
          "MoA Attention Router",
          "Sparse Q/O Attn Experts",
          "Residual Add"
        ],
        "tensorPatterns": [
          "self_attn\\.router",
          "moa"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "jet_in"
        ],
        "dimExpr": "N_experts experts (top-K_active), D_enc"
      },
      {
        "id": "jet_moe",
        "label": "Sparse Mixture-of-Experts FFN (MoE)",
        "badge": "SPARSE MOE FFN",
        "opKind": "moe",
        "componentKind": "moe_router",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 24,
        "shapeExpr": "[B, L, D_enc]",
        "formula": "MoE(x) = Sum_{e in TopK(gate_mlp)} w_e * SwiGLU_e(x)",
        "summary": "Routes post-attention token representations sparsely through Top-K SwiGLU FFN experts.",
        "subModules": [
          "MoE FFN Router",
          "Routed SwiGLU Experts",
          "Expert Combine"
        ],
        "tensorPatterns": [
          "mlp\\.router",
          "experts"
        ],
        "previewKind": "ffn",
        "edgesFrom": [
          "jet_moa"
        ],
        "dimExpr": "N_experts experts (top-K_active), D_enc"
      },
      {
        "id": "jet_head",
        "label": "Final RMSNorm & LM Logits",
        "badge": "LM HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, L, V]",
        "formula": "logits = W_lm * RMSNorm(h_L)",
        "summary": "Produces next-token logits using sparse Dual-MoE features.",
        "subModules": [
          "Final RMSNorm",
          "LM Unembedding"
        ],
        "tensorPatterns": [
          "lm_head"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "jet_moe"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "text.looped_recurrent_depth",
    "domainFamily": "text",
    "title": "Test-Time Recurrent Looped-Depth Transformer (Dory / Inkling-Loop / Huginn)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.causal_next_token"
    ],
    "modelTypes": [
      "dory",
      "inkling2_loop",
      "huginn",
      "ouro"
    ],
    "architectures": [
      "DoryForCausalLM",
      "Inkling2LoopForCausalLM",
      "RavenForCausalLM"
    ],
    "configKeys": [
      "n_recurrent_loops",
      "n_recurrent_layers"
    ],
    "tensorPatterns": [
      "input_layers",
      "recurrent_block",
      "output_layers",
      "adapter"
    ],
    "pipelineTags": [
      "text-generation"
    ],
    "repoKeywords": [
      "dory",
      "looped-transformer",
      "huginn",
      "recurrent-depth"
    ],
    "stages": [
      {
        "id": "loop_embed",
        "label": "Token Embedding & Prelude Input Block",
        "badge": "PRELUDE IN",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, L, D_enc]",
        "formula": "s_0 = PreludeLayers(E[x_ids])",
        "summary": "Encodes tokens through non-looped prelude Transformer layers to produce fixed input anchor s_0.",
        "subModules": [
          "Token Embedding",
          "Prelude Layers Stem"
        ],
        "tensorPatterns": [
          "embed_tokens",
          "input_layers"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "loop_pre",
        "label": "Prelude Context Transformer Layers",
        "badge": "PRELUDE ATTN",
        "opKind": "attention",
        "componentKind": "attention_block",
        "repeatCountKey": "n_input_layers",
        "defaultRepeatCount": 2,
        "shapeExpr": "[B, L, D_enc]",
        "formula": "e_anchor = PreludeAttnFFN(X_0)",
        "summary": "Initializes contextual hidden anchor state injected back into every recurrent depth iteration.",
        "subModules": [
          "Prelude Pre-Norm",
          "Prelude QKV RoPE",
          "Prelude FFN"
        ],
        "tensorPatterns": [
          "prelude",
          "input_layers"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "loop_embed"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "loop_core",
        "label": "Test-Time Weight-Tied Looped Recurrent Core",
        "badge": "LOOP CORE xR",
        "opKind": "rnn",
        "componentKind": "linear_rnn",
        "repeatCountKey": "n_recurrent_loops",
        "defaultRepeatCount": 16,
        "shapeExpr": "[B, L, D_enc]",
        "formula": "s_{r+1} = CoreBlocks(Adapter(Concat(s_r, e_anchor))) for r = 1 .. R",
        "summary": "Reuses a compact weight-tied core block across R variable compute loops at inference time, fusing residual state s_r with anchor e_anchor each cycle.",
        "subModules": [
          "Input-Anchor Adapter Merge",
          "Weight-Tied Core Attention+MLP",
          "Variable-Compute R Loop Sweep"
        ],
        "tensorPatterns": [
          "core_block",
          "adapter",
          "recurrent_layers"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "loop_pre"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "loop_coda",
        "label": "Coda Unembedding Layers & LM Head",
        "badge": "CODA + HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, L, V]",
        "formula": "logits = W_lm * CodaNorm(CodaLayers(s_R))",
        "summary": "Refines converged latent thought state s_R via coda layers before emitting final vocabulary predictions.",
        "subModules": [
          "Coda Layers",
          "Final Norm + Unembedding"
        ],
        "tensorPatterns": [
          "coda",
          "lm_head"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "loop_core"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "text.hierarchical_reasoning",
    "domainFamily": "text",
    "title": "Nested Slow/Fast Cycle Hierarchical Reasoning Net (HRM-Text)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "modelTypes": [
      "hrm_text"
    ],
    "architectures": [
      "HrmTextForCausalLM",
      "HRMTextModel"
    ],
    "configKeys": [
      "H_cycles",
      "L_cycles"
    ],
    "tensorPatterns": [
      "H_level",
      "L_level",
      "h_init",
      "l_init"
    ],
    "pipelineTags": [
      "text-generation"
    ],
    "repoKeywords": [
      "hrm",
      "hierarchical-reasoning"
    ],
    "stages": [
      {
        "id": "hrm_in",
        "label": "Token Embedding & Puzzle Coordinate Stem",
        "badge": "HRM EMBED",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, S, D_enc]",
        "formula": "z_0 = E[x_ids]",
        "summary": "Embeds discrete reasoning tokens/symbols into latent problem state z_0.",
        "subModules": [
          "Symbol Embedding",
          "Coordinate Pos Signal"
        ],
        "tensorPatterns": [
          "embed_tokens"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "hrm_fast",
        "label": "Fast Inner Recurrent Loop (L_cycles)",
        "badge": "FAST INNER",
        "column": "left",
        "opKind": "rnn",
        "componentKind": "linear_rnn",
        "repeatCountKey": "L_cycles",
        "defaultRepeatCount": 8,
        "shapeExpr": "[B, S, D_enc]",
        "formula": "z_L^{(t+1)} = L_Net(z_L^{(t)}, z_H^{(k)}, x_in)",
        "summary": "Executes rapid local constraint updates inside inner fast L-cycles conditioned on stable slow goals z_H.",
        "subModules": [
          "Fast State Input Gate",
          "Constraint Solver Loop L",
          "Local Convergence Gate"
        ],
        "tensorPatterns": [
          "L_level",
          "inner"
        ],
        "previewKind": "ffn",
        "edgesFrom": [
          "hrm_in"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "hrm_slow",
        "label": "Slow Outer Planning Loop (H_cycles)",
        "badge": "SLOW PLANNER",
        "column": "right",
        "opKind": "attention",
        "componentKind": "attention_block",
        "repeatCountKey": "H_cycles",
        "defaultRepeatCount": 4,
        "shapeExpr": "[B, S, D_enc]",
        "formula": "z_H^{(k+1)} = H_Net(z_H^{(k)}, z_L^{(T_L)})",
        "summary": "Updates abstract high-level planning state z_H once per fast cycle burst.",
        "subModules": [
          "Global Plan Norm",
          "High-Level Plan Attention",
          "Slow Outer Sweep"
        ],
        "tensorPatterns": [
          "H_level",
          "outer"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "hrm_fast"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "hrm_out",
        "label": "Halting Q-Head & Solution Decode",
        "badge": "HALT + HEAD",
        "column": "center",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, S, V]",
        "formula": "logits = LM_Head(z_H); q_halt = Sigmoid(W_q * z_H)",
        "summary": "Evaluates adaptive computation halting confidence and outputs final symbolic solution.",
        "subModules": [
          "Final Halt Readout",
          "Solution Vocab Head"
        ],
        "tensorPatterns": [
          "lm_head",
          "q_head"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "hrm_slow"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "text.encoder_moe_classifier",
    "domainFamily": "text",
    "title": "Sliding-Window MoE Token Classifier (OpenAI Privacy Filter)",
    "priority": "P6",
    "status": "declarative_preview",
    "taskHeads": [
      "head.token_classification"
    ],
    "modelTypes": [
      "openai_privacy_filter"
    ],
    "architectures": [
      "OpenaiPrivacyFilterForTokenClassification",
      "OpenaiPrivacyFilterModel"
    ],
    "tensorPatterns": [
      "sliding_window",
      "moe",
      "classifier"
    ],
    "pipelineTags": [
      "token-classification"
    ],
    "repoKeywords": [
      "privacy-filter",
      "pii-classifier"
    ],
    "stages": [
      {
        "id": "emc_in",
        "label": "Token Embedding & Sliding-Window Mask",
        "badge": "TOKEN EMBED",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, S, D_enc]",
        "formula": "X_0 = E[tokens] + P_pos",
        "summary": "Embeds raw text spans for fine-grained PII / token classification.",
        "subModules": [
          "Subword Embedding",
          "Sliding Window Pos Setup"
        ],
        "tensorPatterns": [
          "embed_tokens"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "emc_attn",
        "label": "Bidirectional Sliding-Window Self-Attention",
        "badge": "WINDOW ATTN",
        "opKind": "attention",
        "componentKind": "attention_block",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 12,
        "shapeExpr": "[B, S, D_enc]",
        "formula": "A = Softmax(Q * K^T / sqrt(d) + M_sliding_window)",
        "summary": "Processes arbitrary-length streams via bounded bidirectional sliding-window attention.",
        "subModules": [
          "Window QKV Projections",
          "Banded Window Softmax"
        ],
        "tensorPatterns": [
          "self_attn"
        ],
        "previewKind": "sliding_window",
        "edgesFrom": [
          "emc_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "emc_moe",
        "label": "Sparse Token-Routed MoE Classification Stack",
        "badge": "MOE EXPERTS",
        "opKind": "moe",
        "componentKind": "moe_router",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 12,
        "shapeExpr": "[B, S, D_enc]",
        "formula": "y_i = Sum_{e in TopK} p_{i,e} * Expert_e(h_i)",
        "summary": "Routes individual tokens to sparse PII/category domain experts before label prediction.",
        "subModules": [
          "Router Gate Logits",
          "Top-K Token Experts",
          "Weighted Combine"
        ],
        "tensorPatterns": [
          "router",
          "experts"
        ],
        "previewKind": "ffn",
        "edgesFrom": [
          "emc_attn"
        ],
        "dimExpr": "N_experts experts (top-K_active), D_enc"
      },
      {
        "id": "emc_head",
        "label": "Per-Token Sequence Classification Head",
        "badge": "TOKEN LABELS",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, S, N_classes]",
        "formula": "probs_i = Softmax(W_cls * H_L[i])",
        "summary": "Outputs calibrated per-token privacy/entity category probabilities.",
        "subModules": [
          "Token Readout Norm",
          "Linear Tag Head",
          "Class Softmax"
        ],
        "tensorPatterns": [
          "classifier"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "emc_moe"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "text.mlp_and_fourier_token_mixer",
    "domainFamily": "text",
    "title": "Attention-Free FFT & Spatial Gating Mixer (FNet / gMLP)",
    "priority": "P6",
    "status": "declarative_preview",
    "compatibilityAliases": [
      "text.mlp_token_mixer",
      "text.fourier_token_mixer"
    ],
    "trainingObjectives": [
      "objective.masked_token_prediction"
    ],
    "modelTypes": [
      "fnet",
      "gmlp"
    ],
    "architectures": [
      "FNetForMaskedLM",
      "FNetModel",
      "GMLPModel"
    ],
    "tensorPatterns": [
      "fourier",
      "fft",
      "spatial_gating"
    ],
    "pipelineTags": [
      "fill-mask"
    ],
    "repoKeywords": [
      "fnet",
      "gmlp"
    ],
    "stages": [
      {
        "id": "fmix_in",
        "label": "Token Embedding + Learned Positional Stream",
        "badge": "TOKEN EMBED",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, S, D_enc]",
        "formula": "X_0 = LayerNorm(E[ids] + P_pos)",
        "summary": "Embeds tokens into width D for attention-free token mixing via Fast Fourier Transform or spatial gating.",
        "subModules": [
          "Word Embedding",
          "Positional Bias + Norm"
        ],
        "tensorPatterns": [
          "embeddings"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "fmix_blk",
        "label": "Attention-Free 2D FFT Spectral / gMLP Spatial Gate",
        "badge": "FFT / GMLP MIX",
        "opKind": "spectral",
        "componentKind": "conv_pyramid",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 12,
        "shapeExpr": "[B, S, D_enc]",
        "formula": "y = Real(FFT_seq(FFT_hidden(x))) + ChannelFFN(x)",
        "summary": "Replaces quadratic self-attention completely with parameter-free 2D Discrete Fourier Transform token mixing (FNet) or cross-token linear gating (gMLP).",
        "subModules": [
          "2D Sequence+Hidden FFT",
          "Real-Part Extraction",
          "Cross-Channel Residual Block"
        ],
        "tensorPatterns": [
          "fourier",
          "sgu",
          "intermediate",
          "output"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "fmix_in"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "fmix_ffn",
        "label": "Channel Expansion MLP & Layer Stack",
        "badge": "CHANNEL FFN",
        "opKind": "mlp",
        "componentKind": "attention_block",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 12,
        "shapeExpr": "[B, S, D_enc]",
        "formula": "h = h + W_2 * GELU(W_1 * LayerNorm(h))",
        "summary": "Applies independent non-linear feed-forward feature transforms per sequence position across all encoder layers.",
        "subModules": [
          "LayerNorm",
          "GELU Channel Expansion",
          "Residual Merge"
        ],
        "tensorPatterns": [
          "intermediate",
          "output"
        ],
        "previewKind": "ffn",
        "edgesFrom": [
          "fmix_blk"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "fmix_head",
        "label": "Encoder Pooler & Task Head",
        "badge": "POOL + HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_task]",
        "formula": "y = Classifier(Tanh(W_p * h[0]))",
        "summary": "Pools sequence summary vectors into final classification or masked-LM predictions.",
        "subModules": [
          "Sequence Pooler",
          "Task Linear Projection"
        ],
        "tensorPatterns": [
          "pooler",
          "classifier"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "fmix_ffn"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "text.permutation_lm",
    "domainFamily": "text",
    "title": "Two-Stream Segment-Recurrent Permutation LM (XLNet)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "modelTypes": [
      "xlnet"
    ],
    "architectures": [
      "XLNetLMHeadModel",
      "XLNetModel"
    ],
    "tensorPatterns": [
      "mask_emb",
      "rel_attn",
      "seg_embed",
      "r_w_bias"
    ],
    "pipelineTags": [
      "text-generation"
    ],
    "repoKeywords": [
      "xlnet"
    ],
    "stages": [
      {
        "id": "xln_in",
        "label": "Token Embedding + Cached Segment Memory",
        "badge": "SEG CACHE MEM",
        "opKind": "memory",
        "componentKind": "token_embed",
        "shapeExpr": "[B, L_seg + L_mem, D_enc]",
        "formula": "H_tilde = Concat(StopGrad(Mem_{t-1}), E[x_t])",
        "summary": "Embeds current segment tokens and concatenates stopped-gradient hidden states cached from prior segments (Transformer-XL recurrence).",
        "subModules": [
          "Vocab Embed",
          "Segment Recurrence Mem Bank"
        ],
        "tensorPatterns": [
          "word_embedding",
          "mems"
        ],
        "previewKind": "embed",
        "dimExpr": "width D_enc"
      },
      {
        "id": "xln_rel",
        "label": "Two-Stream Content/Query Rel-Pos Self-Attention",
        "badge": "2-STREAM ATTN",
        "opKind": "attention",
        "componentKind": "attention_block",
        "repeatCountKey": "n_layer",
        "defaultRepeatCount": 12,
        "shapeExpr": "[B, L, D_enc]",
        "formula": "Content h_t (sees x_t), Query g_t (only pos + Mem) via Relative Sinusoidal Bias",
        "summary": "Maintains two parallel streams across layers enabling autoregressive factorization over arbitrary token permutations without seeing target tokens prematurely.",
        "subModules": [
          "Content Stream h_t",
          "Target-Blind Query Stream g_t",
          "Relative Sinusoid Shift Bias"
        ],
        "tensorPatterns": [
          "rel_attn",
          "r_w_bias",
          "r_r_bias"
        ],
        "previewKind": "prefix_bidirectional",
        "edgesFrom": [
          "xln_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "xln_head",
        "label": "Query Stream LM Logits Head",
        "badge": "LM HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, L, V]",
        "formula": "logits = W_lm * QueryStream_g_L",
        "summary": "Predicts permuted target tokens strictly from final Query stream vectors g_L.",
        "subModules": [
          "Final Norm",
          "Vocab Logit Head"
        ],
        "tensorPatterns": [
          "lm_loss"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "xln_rel"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "text.retrieval_augmented_architecture",
    "domainFamily": "text",
    "title": "Dual-Encoder MIPS Retrieval + Cross-Attn Generator (RAG / DPR / RETRO)",
    "priority": "P6",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.contrastive_alignment",
      "objective.causal_next_token"
    ],
    "taskHeads": [
      "head.embedding_pooling"
    ],
    "modelTypes": [
      "dpr",
      "rag",
      "retro",
      "realm"
    ],
    "architectures": [
      "RagSequenceForGeneration",
      "RagTokenForGeneration",
      "DPRQuestionEncoder",
      "DPRContextEncoder"
    ],
    "tensorPatterns": [
      "question_encoder",
      "ctx_encoder",
      "generator",
      "chunked_cross_attn"
    ],
    "pipelineTags": [
      "question-answering",
      "feature-extraction"
    ],
    "repoKeywords": [
      "dpr",
      "rag",
      "retro"
    ],
    "stages": [
      {
        "id": "rag_q",
        "label": "Dense Passage Question Encoder (DPR)",
        "badge": "DPR QUERY ENC",
        "opKind": "embed",
        "componentKind": "clip_text_encoder",
        "shapeExpr": "[B, D_enc]",
        "formula": "q = DensePool(BERT_Query(x_question))",
        "summary": "Encodes input query into dense semantic vector space to match indexed document chunks.",
        "subModules": [
          "Query Tokenizer",
          "Query BERT Self-Attention",
          "Dense [CLS] Projection"
        ],
        "tensorPatterns": [
          "question_encoder"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "rag_ret",
        "label": "Non-Parametric MIPS Corpus Retrieval Index",
        "badge": "MIPS INDEX",
        "opKind": "memory",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_docs, S_doc]",
        "formula": "docs_K = TopK_{d in FAISS}(q^T * e_d)",
        "summary": "Retrieves top-K semantically matching passages from external vector index and concatenates them to the query.",
        "subModules": [
          "Dot-Product MIPS Search",
          "Top-K Passage Assembly"
        ],
        "tensorPatterns": [
          "retriever"
        ],
        "previewKind": "cross_attention",
        "edgesFrom": [
          "rag_q"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "rag_gen",
        "label": "Retrieved-Evidence Cross-Attn Generator",
        "badge": "X-ATTN GEN",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 12,
        "shapeExpr": "[B, K_docs, L_out, D_enc]",
        "formula": "H_k = Seq2Seq_Dec(y, Enc(Concat(x_query, doc_k)))",
        "summary": "Fuses retrieved document passages into Seq2Seq encoder-decoder cross-attention streams.",
        "subModules": [
          "Query + Passage Encoder",
          "Decoder Cross-Attention Fusion",
          "Residual Refine"
        ],
        "tensorPatterns": [
          "generator"
        ],
        "previewKind": "cross_attention",
        "edgesFrom": [
          "rag_ret"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "rag_marg",
        "label": "Document-Marginalized Generation Head",
        "badge": "RAG MARGINAL",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, L_out, V]",
        "formula": "p(y_i | x) = Sum_{k=1..K} p(doc_k | x) * p_gen(y_i | x, doc_k)",
        "summary": "Marginalizes token probability distributions across K retrieved passages weighted by retrieval similarity.",
        "subModules": [
          "Per-Document Weighting",
          "Marginalized Vocab Logits"
        ],
        "tensorPatterns": [
          "lm_head"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "rag_gen"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "text.table_encoder",
    "domainFamily": "text",
    "title": "2D Table Row/Column-Rank BERT Encoder (TaPas)",
    "priority": "P6",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.masked_token_prediction"
    ],
    "taskHeads": [
      "head.token_classification",
      "head.sequence_classification"
    ],
    "modelTypes": [
      "tapas"
    ],
    "architectures": [
      "TapasModel",
      "TapasForQuestionAnswering",
      "TapasForMaskedLM"
    ],
    "configKeys": [
      "num_aggregation_labels",
      "max_num_rows",
      "max_num_columns"
    ],
    "tensorPatterns": [
      "row_embeddings",
      "column_embeddings",
      "rank_embeddings",
      "aggregation_classifier"
    ],
    "pipelineTags": [
      "table-question-answering"
    ],
    "repoKeywords": [
      "tapas",
      "table-qa"
    ],
    "stages": [
      {
        "id": "tap_in",
        "label": "7-Type Table Cell Coordinate Embeddings (TaPas)",
        "badge": "TABLE COORDS",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, S, D_enc]",
        "formula": "E_tapas = Tok + Pos + Seg + RowID + ColID + Rank + PrevAns",
        "summary": "Augments flattened markdown/SQL table tokens with discrete Row, Column, Segment, and Numeric Rank IDs preserving 2D structure.",
        "subModules": [
          "Cell Tokenization",
          "Word + Pos Embed Lookup",
          "Row / Col / Numeric Rank Coords"
        ],
        "tensorPatterns": [
          "row_embeddings",
          "column_embeddings",
          "rank_embeddings"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "tap_bert",
        "label": "Table-Aware Bidirectional Transformer Stack",
        "badge": "TABLE ATTN",
        "opKind": "attention",
        "componentKind": "attention_block",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 12,
        "shapeExpr": "[B, S, D_enc]",
        "formula": "H_L = BidirTransformer(E_tapas)",
        "summary": "Attends across question tokens, column headers, and row entries simultaneously via global bidirectional attention.",
        "subModules": [
          "Header-Row-Cell Cross-Refs",
          "Bidirectional QKV Attn",
          "Bert FFN Stack"
        ],
        "tensorPatterns": [
          "encoder\\.layer"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "tap_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "tap_head",
        "label": "Joint Cell Selection & Aggregation Op Head",
        "badge": "CELL + OP HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, S] + [B, 4]",
        "formula": "p_cell = Sigmoid(w_c * H_L); op = Argmax(W_agg * h_[CLS])",
        "summary": "Outputs per-token table cell probabilities plus aggregation operator logits (COUNT, SUM, AVG, NONE).",
        "subModules": [
          "Final Norm & [CLS] Pool",
          "Cell + Aggregation Op Proj",
          "Result Probabilities"
        ],
        "tensorPatterns": [
          "output_weights",
          "aggregation_classifier"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "tap_bert"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "text.byte_latent_tokenizer_free",
    "domainFamily": "text",
    "title": "Tokenizer-Free Dynamic Byte-Patch Transformer (BLT / ByT5 / MEGABYTE)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.causal_next_token"
    ],
    "modelTypes": [
      "blt",
      "byt5",
      "megabyte"
    ],
    "architectures": [
      "BLTForCausalLM",
      "MegabyteModel"
    ],
    "tensorPatterns": [
      "local_encoder",
      "patch_transformer",
      "local_decoder",
      "byte_embed"
    ],
    "pipelineTags": [
      "text-generation"
    ],
    "repoKeywords": [
      "byte-latent",
      "blt",
      "megabyte",
      "byt5"
    ],
    "stages": [
      {
        "id": "blt_patch",
        "label": "Raw UTF-8 Bytes & Entropy Dynamic Patcher",
        "badge": "BYTE ENTROPY",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, L_bytes, D_local]",
        "formula": "Split bytes into variable patches when H(byte_{t+1} | byte_{<=t}) > tau",
        "summary": "Eliminates static BPE tokenizers completely by hashing raw byte n-grams and grouping low-entropy bytes dynamically into variable patches.",
        "subModules": [
          "Byte Hash N-Gram Stem",
          "Entropy Boundary Detector",
          "Dynamic Patch Downsample"
        ],
        "tensorPatterns": [
          "entropy",
          "byte_embed"
        ],
        "previewKind": "sliding_window",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "blt_lenc",
        "label": "Local Causal Byte Encoder + Cross-Attn Pool",
        "badge": "LOCAL BYTE ENC",
        "opKind": "attention",
        "componentKind": "attention_block",
        "repeatCountKey": "local_encoder_layers",
        "defaultRepeatCount": 2,
        "shapeExpr": "[B, N_patches, D_global]",
        "formula": "P_i = CrossAttnPool(LocalTransformer(bytes_i))",
        "summary": "Compresses bytes inside each dynamic patch into fixed latent patch tokens for global reasoning.",
        "subModules": [
          "Local Byte Attention",
          "Cross-Attn Patch Pooling"
        ],
        "tensorPatterns": [
          "local_encoder"
        ],
        "previewKind": "windowed_vision",
        "edgesFrom": [
          "blt_patch"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "blt_glob",
        "label": "Global Latent Patch Transformer Stack",
        "badge": "GLOBAL PATCH LM",
        "opKind": "attention",
        "componentKind": "attention_block",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 24,
        "shapeExpr": "[B, N_patches, D_global]",
        "formula": "P_out = CausalTransformer_Global(P_in)",
        "summary": "Allocates majority of FLOPs to high-information dynamic patch representations across long contexts.",
        "subModules": [
          "Global Patch Norm",
          "Causal RoPE GQA",
          "Patch SwiGLU Stack"
        ],
        "tensorPatterns": [
          "global_transformer"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "blt_lenc"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "blt_ldec",
        "label": "Local Byte Decoder & 256-Way UTF-8 Head",
        "badge": "BYTE DECODER",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "repeatCountKey": "local_decoder_layers",
        "defaultRepeatCount": 8,
        "shapeExpr": "[B, L_bytes, 256]",
        "formula": "logits_byte = W_256 * LocalDecoder(bytes, CrossAttnKV=P_out)",
        "summary": "Decodes contextual global patches back down to exact next-byte 256-way UTF-8 probabilities.",
        "subModules": [
          "Global Patch Cross-Attn",
          "Causal Byte Decoder Stack",
          "256-Way Byte Logits"
        ],
        "tensorPatterns": [
          "local_decoder"
        ],
        "previewKind": "cross_attention",
        "edgesFrom": [
          "blt_glob"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "text.prefix_lm",
    "domainFamily": "text",
    "title": "Non-Causal Bidirectional Prefix + Causal Generation LM (UL2 / ChatGLM-6B)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.span_corruption",
      "objective.causal_next_token"
    ],
    "modelTypes": [
      "ul2",
      "chatglm",
      "chatglm_6b"
    ],
    "architectures": [
      "ChatGLMForConditionalGeneration",
      "UL2Model"
    ],
    "tensorPatterns": [
      "prefix_mask",
      "rotary_pos_emb",
      "glm_block"
    ],
    "pipelineTags": [
      "text-generation"
    ],
    "repoKeywords": [
      "chatglm",
      "ul2",
      "prefix-lm"
    ],
    "stages": [
      {
        "id": "plm_in",
        "label": "Token Embedding & Prefix Boundary Tags",
        "badge": "PREFIX EMBED",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, L_pref + L_gen, D_enc]",
        "formula": "X_0 = E[x_ids], prefix_len = K",
        "summary": "Embeds prompt prefix and continuation generation sequence inside one unified decoder stream.",
        "subModules": [
          "Vocab Table Lookup",
          "2D / RoPE Position Setup"
        ],
        "tensorPatterns": [
          "word_embeddings",
          "embed_tokens"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "plm_dec",
        "label": "Prefix-Bidirectional + Suffix-Causal Attention Stack",
        "badge": "PREFIX-LM ATTN",
        "opKind": "attention",
        "componentKind": "attention_block",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 28,
        "shapeExpr": "[B, L, D_enc]",
        "formula": "M[i, j] = 0 if (j <= i or j < K) else -inf; H_L = Stack(Attn(M) + MLP)",
        "summary": "Lets prefix tokens (< K) attend bidirectionally across each other while keeping suffix tokens strictly autoregressive.",
        "subModules": [
          "Pre-Norm",
          "QKV + Prefix-Causal Hybrid Mask",
          "SwiGLU / GELU FFN Stack"
        ],
        "tensorPatterns": [
          "encoder\\.layers",
          "transformer"
        ],
        "previewKind": "prefix_bidirectional",
        "edgesFrom": [
          "plm_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "plm_head",
        "label": "Final Norm & Autoregressive Vocabulary Head",
        "badge": "LM HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, L, V]",
        "formula": "logits = W_lm * FinalNorm(H_L)",
        "summary": "Decodes next continuation tokens conditioned on full bidirectional prefix.",
        "subModules": [
          "Final RMSNorm",
          "Tied LM Projection",
          "Token Probabilities"
        ],
        "tensorPatterns": [
          "lm_head"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "plm_dec"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "text.ttt_test_time_training",
    "domainFamily": "text",
    "title": "Test-Time Training Inner-Learner Sequence Layer (TTT-Linear / TTT-MLP)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.causal_next_token"
    ],
    "modelTypes": [
      "ttt",
      "ttt_linear",
      "ttt_mlp"
    ],
    "architectures": [
      "TTTForCausalLM",
      "TTTModel"
    ],
    "configKeys": [
      "mini_batch_size",
      "ttt_layer_type"
    ],
    "tensorPatterns": [
      "ttt_norm",
      "W1",
      "b1",
      "learnable_ttt_lr"
    ],
    "pipelineTags": [
      "text-generation"
    ],
    "repoKeywords": [
      "ttt",
      "test-time-training"
    ],
    "stages": [
      {
        "id": "ttt_in",
        "label": "Token Embedding & Causal Conv1D Stem",
        "badge": "TTT EMBED",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, L, D_enc]",
        "formula": "X_0 = E[ids] + Conv1d_short(X_0)",
        "summary": "Embeds tokens and enriches local token contexts prior to test-time fast-weight learning.",
        "subModules": [
          "Token Embedding",
          "Short Conv1D Conditioning"
        ],
        "tensorPatterns": [
          "embed_tokens"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "ttt_step",
        "label": "Test-Time Training Inner-Loop Fast Weight Learner",
        "badge": "INNER GRAD STEP",
        "opKind": "rnn",
        "componentKind": "linear_rnn",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 24,
        "shapeExpr": "[B, L, D_enc]",
        "formula": "W_t = W_{t-1} - eta * grad_W ||f_{W}(K_t) - V_t||^2; out_t = f_{W_t}(Q_t)",
        "summary": "Treats recurrent hidden state literally as the trainable weights W_t of an inner Linear/MLP model updated per mini-batch by gradient descent during inference.",
        "subModules": [
          "Self-Supervised Reconstruction (K, V)",
          "Fast-Weight Gradient Update W_t",
          "Inner Model Evaluation f_{W_t}(Q)"
        ],
        "tensorPatterns": [
          "ttt_norm",
          "W1",
          "W2"
        ],
        "previewKind": "sliding_window",
        "edgesFrom": [
          "ttt_in"
        ],
        "subSteps": [
          {
            "id": "ttt_proj",
            "label": "Self-Supervised Task Projections (theta_K, theta_V, theta_Q)",
            "badge": "TTT TASK PROJ",
            "formula": "K_t = X_t*W_K, V_t = X_t*W_V, Q_t = X_t*W_Q",
            "shapeExpr": "[B, H, L, d_h]",
            "summary": "Produces distorted key views K_t and clean target views V_t framing each forward token chunk as an online learning task.",
            "visualKind": "qkv"
          },
          {
            "id": "ttt_grad",
            "label": "Test-Time Fast-Weight Gradient Step W_t = W_{t-1} - eta*grad",
            "badge": "TEST-TIME SGD",
            "formula": "l(W; x_t) = ||f_W(K_t) - V_t||^2, W_t = W_{t-1} - eta_t * grad_W l",
            "shapeExpr": "State Weights [H, d_h, d_h]",
            "summary": "Performs an actual gradient descent step on inner-model weights W_t during the forward pass itself to compress context into parametric memory.",
            "body": [
              "Instead of accumulating tokens in an expanding KV matrix or a fixed decay slot, TTT literally trains a tiny neural net on the prompt at test time.",
              "As tokens arrive, W_t adapts via gradient descent so f_{W_t}(Q_t) recalls earlier prompt patterns at O(1) memory cost."
            ],
            "analogy": "Like practicing flashcards mid-exam so the pattern settles directly into intuition rather than holding sticky notes.",
            "visualKind": "ssm_scan"
          },
          {
            "id": "ttt_eval",
            "label": "LayerNorm Readout f_{W_t}(Q_t) & Residual Stack",
            "badge": "TTT READOUT",
            "formula": "O_t = W_o * LayerNorm(f_{W_t}(Q_t)) + X_t",
            "shapeExpr": "[B, L, D_enc]",
            "summary": "Queries adapted inner weights W_t across all stacked TTT layers.",
            "visualKind": "layer_stack",
            "layerRange": [
              0,
              23
            ],
            "layerWords": [
              "TTT Step",
              "SwiGLU"
            ]
          }
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "ttt_mlp",
        "label": "SwiGLU Channel Feed-Forward Stack",
        "badge": "SWIGLU FFN",
        "opKind": "mlp",
        "componentKind": "attention_block",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 24,
        "shapeExpr": "[B, L, D_enc]",
        "formula": "y = x + SwiGLU(RMSNorm(x))",
        "summary": "Processes fast-weight TTT sequence readouts through gated SwiGLU feed-forward blocks.",
        "subModules": [
          "Pre-MLP Norm",
          "Channel Expansion",
          "Residual Add"
        ],
        "tensorPatterns": [
          "mlp",
          "feed_forward"
        ],
        "previewKind": "ffn",
        "edgesFrom": [
          "ttt_step"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "ttt_head",
        "label": "Final Norm & Vocabulary Logits Head",
        "badge": "LM HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, L, V]",
        "formula": "logits = W_lm * RMSNorm(h_L)",
        "summary": "Projects test-time-trained residual representations into output probabilities.",
        "subModules": [
          "Final RMSNorm",
          "LM Output Projection"
        ],
        "tensorPatterns": [
          "lm_head"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "ttt_mlp"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "text.vanilla_recurrent",
    "domainFamily": "text",
    "title": "Classical Elman Recurrent Neural Network (RNN)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "modelTypes": [
      "elman_rnn",
      "rnn_seq"
    ],
    "architectures": [
      "ElmanRNNModel",
      "RNNForSequenceClassification"
    ],
    "tensorPatterns": [
      "rnn\\.weight_ih",
      "rnn\\.weight_hh"
    ],
    "pipelineTags": [
      "text-classification"
    ],
    "repoKeywords": [
      "elman-rnn",
      "vanilla-rnn"
    ],
    "stages": [
      {
        "id": "vrnn_in",
        "label": "Sequence Embedding / Vector Input Stem",
        "badge": "SEQ INPUT",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, T, D_in]",
        "formula": "x_t = Embed(token_t) in R^{B x D_in}",
        "summary": "Embeds discrete sequence indices or scalar frames into dense vectors x_1 .. x_T.",
        "subModules": [
          "Tokenization",
          "Embedding Lookup"
        ],
        "tensorPatterns": [
          "embedding"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "vrnn_cell",
        "label": "Elman Recurrent Tanh State Stepper",
        "badge": "ELMAN RNN",
        "opKind": "rnn",
        "componentKind": "linear_rnn",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 2,
        "shapeExpr": "[B, T, D_h]",
        "formula": "h_t = tanh(W_ih * x_t + W_hh * h_{t-1} + b)",
        "summary": "Applies shared recurrent transition matrix W_hh repeatedly across sequence timesteps t = 1..T.",
        "subModules": [
          "Input-Hidden W_ih + Hidden-Hidden W_hh",
          "Tanh State Recurrence h_t",
          "Layer Stack Sweep"
        ],
        "tensorPatterns": [
          "weight_ih",
          "weight_hh"
        ],
        "previewKind": "sliding_window",
        "edgesFrom": [
          "vrnn_in"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "vrnn_pool",
        "label": "Temporal Sequence Pooling & Projection",
        "badge": "SEQ POOL",
        "opKind": "pool",
        "componentKind": "task_head",
        "shapeExpr": "[B, D_enc]",
        "formula": "z = Pool_last_or_mean(Dropout(H_1..T))",
        "summary": "Aggregates recurrent hidden states across all sequence steps (last-step state or temporal mean/max pooling).",
        "subModules": [
          "Temporal Norm",
          "Sequence Aggregation"
        ],
        "tensorPatterns": [
          "pooler",
          "norm"
        ],
        "previewKind": "ffn",
        "edgesFrom": [
          "vrnn_cell"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "vrnn_head",
        "label": "Sequence Readout Projection & Output Distribution",
        "badge": "SEQ HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_out]",
        "formula": "y = Softmax(W_out * h_T)",
        "summary": "Reads out final or per-step hidden states through linear task projection.",
        "subModules": [
          "Hidden Norm",
          "Linear Output Head",
          "Task Probabilities"
        ],
        "tensorPatterns": [
          "fc",
          "classifier"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "vrnn_pool"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "text.lstm_recurrent",
    "domainFamily": "text",
    "title": "Long Short-Term Memory Gated Network (LSTM)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "modelTypes": [
      "lstm_seq",
      "slstm"
    ],
    "architectures": [
      "LSTMForSequenceClassification",
      "LSTMModel"
    ],
    "tensorPatterns": [
      "lstm\\.weight_ih",
      "lstm\\.weight_hh"
    ],
    "pipelineTags": [
      "text-classification"
    ],
    "repoKeywords": [
      "lstm",
      "long-short-term-memory"
    ],
    "stages": [
      {
        "id": "lstm_in",
        "label": "Sequence Embedding & Zero-State Init",
        "badge": "SEQ EMBED",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, T, D_in]",
        "formula": "x_t = E[ids_t]; (h_0, c_0) = (0, 0)",
        "summary": "Embeds token sequence and initializes dual hidden h_0 and cell-memory highway c_0 states.",
        "subModules": [
          "Sequence Embedder",
          "(h_0, c_0) State Init"
        ],
        "tensorPatterns": [
          "embedding"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "lstm_cell",
        "label": "LSTM 4-Gate Cell & Memory Highway (i, f, g, o)",
        "badge": "LSTM GATES",
        "opKind": "rnn",
        "componentKind": "linear_rnn",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 4,
        "shapeExpr": "[B, T, D_h] + Cell [B, D_h]",
        "formula": "c_t = f_t * c_{t-1} + i_t * g_t; h_t = o_t * tanh(c_t)",
        "summary": "Computes input, forget, candidate, and output sigmoid/tanh gates over concatenated [x_t, h_{t-1}], preserving long gradients via additive cell state c_t.",
        "subModules": [
          "4-Gate W_ih/W_hh Projections",
          "Additive Memory Highway c_t",
          "Output Gate h_t Filter"
        ],
        "tensorPatterns": [
          "weight_ih",
          "weight_hh"
        ],
        "previewKind": "sliding_window",
        "edgesFrom": [
          "lstm_in"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "lstm_pool",
        "label": "Bi-Gate Hidden State Projection & Pooler",
        "badge": "LSTM POOLER",
        "opKind": "pool",
        "componentKind": "task_head",
        "shapeExpr": "[B, D_enc]",
        "formula": "z = LayerNorm(Linear(Concat(h_T, MeanPool(H))))",
        "summary": "Normalizes stacked LSTM outputs and pools sequence-level summary representations.",
        "subModules": [
          "Temporal Norm",
          "Sequence Aggregation"
        ],
        "tensorPatterns": [
          "pooler",
          "norm"
        ],
        "previewKind": "ffn",
        "edgesFrom": [
          "lstm_cell"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "lstm_head",
        "label": "Final Hidden Readout & Output Projection",
        "badge": "OUTPUT HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_out]",
        "formula": "logits = W_out * LayerNorm(h_final)",
        "summary": "Projects LSTM hidden representations to sequence tags or next-step predictions.",
        "subModules": [
          "Dropout + Norm",
          "Linear Classifier / LM Head"
        ],
        "tensorPatterns": [
          "fc",
          "lm_head"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "lstm_pool"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "ssm_rnn(L * (state + ffn))"
  },
  {
    "id": "text.gru_recurrent",
    "domainFamily": "text",
    "title": "Gated Recurrent Unit Stack (GRU)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "modelTypes": [
      "gru_seq"
    ],
    "architectures": [
      "GRUForSequenceClassification",
      "GRUModel"
    ],
    "tensorPatterns": [
      "gru\\.weight_ih",
      "gru\\.weight_hh"
    ],
    "pipelineTags": [
      "text-classification"
    ],
    "repoKeywords": [
      "gru",
      "gated-recurrent"
    ],
    "stages": [
      {
        "id": "gru_in",
        "label": "Sequence Embedding Stem",
        "badge": "SEQ EMBED",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, T, D_in]",
        "formula": "x_t = E[ids_t]",
        "summary": "Embeds input sequence into dense step vectors.",
        "subModules": [
          "Vocab Lookup",
          "Sequence Pos Bias"
        ],
        "tensorPatterns": [
          "embedding"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "gru_cell",
        "label": "GRU Reset & Update Gated Cell (r, z, n)",
        "badge": "GRU CELL",
        "opKind": "rnn",
        "componentKind": "linear_rnn",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 3,
        "shapeExpr": "[B, T, D_h]",
        "formula": "n_t = tanh(W_in x_t + r_t * W_hn h_{t-1}); h_t = (1 - z_t)*n_t + z_t*h_{t-1}",
        "summary": "Interpolates previous hidden state and reset-gated candidate using compact reset (r_t) and update (z_t) gates without separate cell vector c_t.",
        "subModules": [
          "Reset & Update Gate Proj",
          "Interpolated State h_t",
          "Stacked GRU Sweep"
        ],
        "tensorPatterns": [
          "weight_ih",
          "weight_hh"
        ],
        "previewKind": "sliding_window",
        "edgesFrom": [
          "gru_in"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "gru_pool",
        "label": "Temporal Attention / Sequence Pooler",
        "badge": "GRU POOLER",
        "opKind": "pool",
        "componentKind": "task_head",
        "shapeExpr": "[B, D_enc]",
        "formula": "z = LayerNorm(AttnPool(H_1..T))",
        "summary": "Weights recurrent hidden steps to extract sequence representations prior to task prediction.",
        "subModules": [
          "Temporal Norm",
          "Sequence Aggregation"
        ],
        "tensorPatterns": [
          "pooler",
          "norm"
        ],
        "previewKind": "ffn",
        "edgesFrom": [
          "gru_cell"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "gru_head",
        "label": "GRU Readout & Prediction Head",
        "badge": "OUTPUT HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_out]",
        "formula": "y = W_out * h_T",
        "summary": "Outputs final sequence classification or next-step generation logits.",
        "subModules": [
          "Readout Norm",
          "Linear Head"
        ],
        "tensorPatterns": [
          "fc",
          "head"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "gru_pool"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "ssm_rnn(L * (state + ffn))"
  },
  {
    "id": "text.bidirectional_recurrent",
    "domainFamily": "text",
    "title": "Bidirectional Sequence Encoder (BiLSTM / BiGRU + CRF)",
    "priority": "P6",
    "status": "declarative_preview",
    "taskHeads": [
      "head.token_classification",
      "head.sequence_classification"
    ],
    "modelTypes": [
      "bilstm",
      "bigru"
    ],
    "architectures": [
      "BiLSTMForTokenClassification",
      "BiGRUModel"
    ],
    "tensorPatterns": [
      "_reverse",
      "weight_ih_l0_reverse",
      "crf"
    ],
    "pipelineTags": [
      "token-classification"
    ],
    "repoKeywords": [
      "bilstm",
      "bigru",
      "bilstm-crf"
    ],
    "stages": [
      {
        "id": "birnn_in",
        "label": "Word + Subword Sequence Embedding",
        "badge": "SEQ EMBED",
        "column": "center",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, T, D_in]",
        "formula": "X = Embed(ids)",
        "summary": "Embeds full token sequence prior to splitting forward and reverse recurrent passes.",
        "subModules": [
          "Subword / Char Embed",
          "Dropout Stem"
        ],
        "tensorPatterns": [
          "embedding"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "birnn_fwd",
        "label": "Forward Left-to-Right RNN Stack (t = 1..T)",
        "badge": "FWD PASS",
        "column": "left",
        "opKind": "rnn",
        "componentKind": "linear_rnn",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 2,
        "shapeExpr": "[B, T, D_h]",
        "formula": "h_fwd[t] = Cell_fwd(x_t, h_fwd[t-1])",
        "summary": "Sweeps left-to-right capturing preceding prefix context at every position t.",
        "subModules": [
          "Forward Gate Proj",
          "Left-to-Right Scan"
        ],
        "tensorPatterns": [
          "lstm",
          "gru"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "birnn_in"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "birnn_bwd",
        "label": "Backward Right-to-Left RNN Stack (t = T..1)",
        "badge": "BWD PASS",
        "column": "right",
        "opKind": "rnn",
        "componentKind": "linear_rnn",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 2,
        "shapeExpr": "[B, T, D_h]",
        "formula": "h_bwd[t] = Cell_bwd(x_t, h_bwd[t+1])",
        "summary": "Sweeps right-to-left capturing upcoming suffix context at every position t.",
        "subModules": [
          "Backward Gate Proj",
          "Right-to-Left Scan"
        ],
        "tensorPatterns": [
          "_reverse"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "birnn_in"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "birnn_cat",
        "label": "Bi-Stream Concat & CRF / Classifier Head",
        "badge": "CAT + CRF",
        "column": "center",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, T, N_tags]",
        "formula": "H[t] = [h_fwd[t]; h_bwd[t]]; y* = Viterbi_CRF(W_emit * H)",
        "summary": "Concatenates bidirectional context vectors [2*D_h] and decodes globally valid tag sequences via CRF transitions.",
        "subModules": [
          "Bi-Concat [2*D_h]",
          "Emission + CRF Transition",
          "Viterbi Tag Decode"
        ],
        "tensorPatterns": [
          "crf",
          "transitions",
          "classifier"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "birnn_fwd",
          "birnn_bwd"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "text.convolutional_sequence",
    "domainFamily": "text",
    "title": "Dilated Causal Sequence ConvNet (ByteNet / WaveNet Seq / Gated ConvS2S)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "modelTypes": [
      "bytenet",
      "wavenet_text",
      "convseq"
    ],
    "architectures": [
      "ByteNetForCausalLM",
      "ConvSeq2SeqModel"
    ],
    "tensorPatterns": [
      "dilated_conv",
      "glu",
      "masked_conv"
    ],
    "pipelineTags": [
      "text-generation"
    ],
    "repoKeywords": [
      "bytenet",
      "convseq",
      "wavenet-text"
    ],
    "stages": [
      {
        "id": "cseq_in",
        "label": "Token + Learned Position Embedding",
        "badge": "CONV EMBED",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, T, D_enc]",
        "formula": "X_0 = E_tok + E_pos",
        "summary": "Embeds tokens alongside explicit absolute positions (critical since convolutions lack global recurrence).",
        "subModules": [
          "Token Table Lookup",
          "Learned Position Signal"
        ],
        "tensorPatterns": [
          "embed"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "cseq_dil",
        "label": "Dilated Causal GLU 1D Conv Stack",
        "badge": "DILATED CONV",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 8,
        "shapeExpr": "[B, T, D_enc]",
        "formula": "[A, B] = CausalConv1d_d(x); y = x + A (*) Sigmoid(B), d = 2^l",
        "summary": "Stacks causal 1D convolutions with exponentially increasing dilation factors d = 1, 2, 4, 8 paired with Gated Linear Units (GLU).",
        "subModules": [
          "Exponentially Dilated Conv1D",
          "GLU Gated Channel Block",
          "Residual Conv Scale"
        ],
        "tensorPatterns": [
          "convolutions",
          "conv1d"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "cseq_in"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "cseq_glu",
        "label": "GLU Residual Gate & Channel Projection",
        "badge": "GLU CHANNEL MIX",
        "opKind": "pool",
        "componentKind": "task_head",
        "shapeExpr": "[B, D_enc]",
        "formula": "y = h + W_out * (A (*) Sigmoid(B))",
        "summary": "Combines dilated causal filter outputs through Gated Linear Units and residual highway scaling across layers.",
        "subModules": [
          "Temporal Norm",
          "Sequence Aggregation"
        ],
        "tensorPatterns": [
          "pooler",
          "norm"
        ],
        "previewKind": "ffn",
        "edgesFrom": [
          "cseq_dil"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "cseq_head",
        "label": "Vocabulary Logits & Autoregressive Decode",
        "badge": "LM HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, T, V]",
        "formula": "logits = W_lm * h_L",
        "summary": "Projects parallel causal convolutional states directly into vocabulary logits.",
        "subModules": [
          "Post-Conv Projection",
          "Vocab Logits & Softmax"
        ],
        "tensorPatterns": [
          "lm_head"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "cseq_glu"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "unet_conv(sum(3x3 * C^2))"
  },
  {
    "id": "text.memory_augmented",
    "domainFamily": "text",
    "title": "Differentiable External Memory Controller (NTM / DNC / Memory Net)",
    "priority": "P6",
    "status": "declarative_preview",
    "modelTypes": [
      "ntm",
      "dnc",
      "memory_network"
    ],
    "architectures": [
      "NeuralTuringMachineModel",
      "DNCModel"
    ],
    "tensorPatterns": [
      "memory_matrix",
      "read_heads",
      "write_heads",
      "temporal_link"
    ],
    "pipelineTags": [
      "text-generation"
    ],
    "repoKeywords": [
      "dnc",
      "neural-turing-machine",
      "memory-network"
    ],
    "stages": [
      {
        "id": "mem_in",
        "label": "Query / Observation Embedding Stem",
        "badge": "CTRL INPUT",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, S, D_enc]",
        "formula": "x_t = Embed(input_t)",
        "summary": "Embeds current token or instruction entering the Neural Turing Machine / DNC memory controller.",
        "subModules": [
          "Input Embedding",
          "Position / Slot Coordinate"
        ],
        "tensorPatterns": [
          "embed"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "mem_ctrl",
        "label": "Controller Recurrent Network",
        "badge": "CONTROLLER",
        "opKind": "rnn",
        "componentKind": "linear_rnn",
        "shapeExpr": "[B, D_ctrl]",
        "formula": "h_t, key_t, erase_t, add_t = Controller(x_t, r_{t-1})",
        "summary": "Emits differentiable read keys, write/erase vectors, and allocation gates conditioned on prior reads r_{t-1}.",
        "subModules": [
          "Controller Gate Proj",
          "Read/Write Key Interface"
        ],
        "tensorPatterns": [
          "controller"
        ],
        "previewKind": "ffn",
        "edgesFrom": [
          "mem_in"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "mem_bank",
        "label": "Differentiable External Matrix Memory (M_t)",
        "badge": "EXT MEMORY M",
        "opKind": "memory",
        "componentKind": "cross_attention",
        "repeatCountKey": "num_hops",
        "defaultRepeatCount": 3,
        "shapeExpr": "M_t in R^{N_slots x M_dim}",
        "formula": "w_r = Softmax(cos(key_t, M_t)); M_t = M_{t-1}*(1 - w_w*e_t) + w_w*a_t; r_t = w_r^T * M_t",
        "summary": "Performs differentiable cosine content addressing + linkage updates against external memory bank M_t via soft read/write heads.",
        "subModules": [
          "Content Cosine Similarity Addressing",
          "Differentiable Erase + Write",
          "Multi-Hop Memory Readout r_t"
        ],
        "tensorPatterns": [
          "memory_bank",
          "read_head",
          "write_head"
        ],
        "previewKind": "cross_attention",
        "edgesFrom": [
          "mem_ctrl"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "mem_out",
        "label": "Controller + Readout Fusion Head",
        "badge": "MEMORY HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_out]",
        "formula": "y_t = W_y * [h_t; r_t]",
        "summary": "Combines controller hidden state and retrieved memory vectors into final predictions.",
        "subModules": [
          "Concat [h_t, r_t]",
          "Output Linear Head"
        ],
        "tensorPatterns": [
          "output"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "mem_bank"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "text.hybrid_conv_attention",
    "domainFamily": "text",
    "title": "Implicit Long-Conv + Attention Hybrid (Hyena-Transformer / H3 / Monarch Mixer)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.causal_next_token"
    ],
    "modelTypes": [
      "hyena_hybrid",
      "h3",
      "monarch_mixer"
    ],
    "architectures": [
      "HyenaHybridForCausalLM",
      "H3ForCausalLM"
    ],
    "tensorPatterns": [
      "hyena_filter",
      "implicit_filter",
      "monarch"
    ],
    "pipelineTags": [
      "text-generation"
    ],
    "repoKeywords": [
      "hyena",
      "h3-ssm",
      "monarch-mixer"
    ],
    "stages": [
      {
        "id": "hca_in",
        "label": "Token Embedding & Pre-Norm Stem",
        "badge": "HYENA EMBED",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, L, D_enc]",
        "formula": "X_0 = RMSNorm(Embed(ids))",
        "summary": "Embeds sequence tokens for sub-quadratic implicit long-convolution + attention mixing.",
        "subModules": [
          "Vocab Table",
          "Pre-Mix Norm"
        ],
        "tensorPatterns": [
          "embed_tokens"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "hca_fft",
        "label": "Implicit Long-Conv FFT Operator (Hyena / H3)",
        "badge": "FFT LONG CONV",
        "column": "left",
        "opKind": "spectral",
        "componentKind": "ssm_scan",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 20,
        "shapeExpr": "[B, L, D_enc]",
        "formula": "y = v * IFFT(FFT(h_filter) * FFT(k * q))",
        "summary": "Replaces quadratic softmax with implicitly parameterized long convolutions computed in O(N log N) via FFT multiplication + elementwise data gating.",
        "subModules": [
          "Q/K/V Projections",
          "Short Depthwise Conv",
          "O(N log N) FFT Long-Conv",
          "Multiplicative Gate Out"
        ],
        "tensorPatterns": [
          "hyena",
          "filter",
          "short_conv"
        ],
        "previewKind": "sliding_window",
        "edgesFrom": [
          "hca_in"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "hca_attn",
        "label": "Interleaved Exact Softmax Attention Layers",
        "badge": "SPARSE ATTN",
        "column": "right",
        "opKind": "attention",
        "componentKind": "attention_block",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 4,
        "shapeExpr": "[B, L, D_enc]",
        "formula": "y_attn = Softmax(Q*K^T / sqrt(d) + M_causal) * V",
        "summary": "Injects periodic softmax attention blocks to maximize in-context retrieval accuracy alongside Hyena blocks.",
        "subModules": [
          "Pre-Norm",
          "RoPE QKV Proj",
          "Causal Softmax",
          "MLP Residual"
        ],
        "tensorPatterns": [
          "self_attn"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "hca_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "hca_head",
        "label": "Final Norm & Vocabulary Logits",
        "badge": "LM HEAD",
        "column": "center",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, L, V]",
        "formula": "logits = W_lm * RMSNorm(h_L)",
        "summary": "Projects hybrid spectral+attention features to token probabilities.",
        "subModules": [
          "Final Norm",
          "LM Projection"
        ],
        "tensorPatterns": [
          "lm_head"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "hca_fft",
          "hca_attn"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "unet_conv(sum(3x3 * C^2))"
  },
  {
    "id": "text.continuous_time_sequence",
    "domainFamily": "text",
    "title": "Continuous-Time ODE/Liquid Time-Constant Sequence Net (ODE-RNN / LTC)",
    "priority": "P6",
    "status": "declarative_preview",
    "modelTypes": [
      "ode_rnn",
      "ltc_seq",
      "ncp_seq"
    ],
    "architectures": [
      "ODERNNModel",
      "LTCSequenceModel"
    ],
    "tensorPatterns": [
      "ode_func",
      "ltc_cell",
      "tau_sys"
    ],
    "pipelineTags": [
      "time-series-forecasting"
    ],
    "repoKeywords": [
      "liquid-time-constant",
      "ode-rnn",
      "ncp"
    ],
    "stages": [
      {
        "id": "ct_in",
        "label": "Event Embedding + Continuous Delta-t Signal",
        "badge": "IRREGULAR TIME",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, T, D_enc]",
        "formula": "e_t = Embed(x_t); Delta_t = t_i - t_{i-1}",
        "summary": "Encodes irregularly sampled events alongside exact continuous inter-arrival time intervals Delta_t.",
        "subModules": [
          "Event Feature Embed",
          "Continuous Delta-t Signal"
        ],
        "tensorPatterns": [
          "embed"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "ct_ode",
        "label": "Neural ODE / Liquid Time-Constant Integrator (LTC)",
        "badge": "ODE / LIQUID",
        "opKind": "rnn",
        "componentKind": "linear_rnn",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 3,
        "shapeExpr": "[B, T, D_h]",
        "formula": "dh/dt = -(1/tau + f(x, h)) * h + f(x, h) * A; h(t_i) = ODESolve(h(t_{i-1}), Delta_t)",
        "summary": "Integrates latent hidden trajectories continuously between uneven observations using Neural ODE solvers or Liquid Neural Network closed-form time constants.",
        "subModules": [
          "Input-Dependent Time-Constant Gate",
          "ODE Trajectory Solver dh/dt",
          "Residual State Update"
        ],
        "tensorPatterns": [
          "ode_func",
          "ltc",
          "cfc"
        ],
        "previewKind": "sliding_window",
        "edgesFrom": [
          "ct_in"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "ct_interp",
        "label": "Continuous Trajectory Interpolation & Pool",
        "badge": "TRAJ POOL",
        "opKind": "pool",
        "componentKind": "task_head",
        "shapeExpr": "[B, D_enc]",
        "formula": "z = Readout(h(t_query), ODESolve_trajectory)",
        "summary": "Interpolates continuous latent ODE trajectories to queried observation timestamps before task head decoding.",
        "subModules": [
          "Temporal Norm",
          "Sequence Aggregation"
        ],
        "tensorPatterns": [
          "pooler",
          "norm"
        ],
        "previewKind": "ffn",
        "edgesFrom": [
          "ct_ode"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "ct_head",
        "label": "Continuous-Time Trajectory Readout Head",
        "badge": "TRAJ HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_out]",
        "formula": "y(t) = W_out * h(t)",
        "summary": "Decodes state predictions at arbitrary queried timestamps t.",
        "subModules": [
          "State Norm",
          "Task Projection",
          "Prediction Output"
        ],
        "tensorPatterns": [
          "head"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "ct_interp"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  }
] as SubfamilyCatalogEntry[]
