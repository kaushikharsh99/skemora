import type { SubfamilyCatalogEntry } from '../../../engine/domains/types'

export const SUBFAMILIES = [
  {
    "id": "time_series.encoder_forecaster",
    "domainFamily": "time_series",
    "title": "Time-Series Patch Encoder Forecaster (Chronos-2 / Moirai)",
    "priority": "P1",
    "status": "verified_native",
    "usesNativeTransformerRenderer": true,
    "compatibilityAliases": [
      "text.timeseries_encoder"
    ],
    "taskHeads": [
      "head.forecast_distribution"
    ],
    "modelTypes": [
      "moirai"
    ],
    "architectures": [
      "Chronos2Model",
      "MoiraiForecast"
    ],
    "configKeys": [
      "chronos_config"
    ],
    "stages": [
      {
        "id": "ts_input",
        "label": "Historical Time Series Context",
        "badge": "SERIES INPUT",
        "opKind": "io",
        "shapeExpr": "[B, C_var, L_ctx]",
        "formula": "x_{1:L} -> normalize + patchify(P_in)",
        "summary": "Univariate or multivariate context history normalized per series and sliced into non-overlapping temporal patches.",
        "subModules": [
          "Instance RevIN Normalization",
          "Patch Tokenizer",
          "Missing Value Mask"
        ],
        "tensorPatterns": [
          "input_patch_embedding"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "ts_encoder",
        "label": "Time + Variate Attention Stack",
        "badge": "TS ENCODER",
        "opKind": "attention",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 12,
        "shapeExpr": "[B, N_patches, D]",
        "formula": "H' = GroupAttn(TimeAttn(H)) + SwiGLU(H)",
        "summary": "Bidirectional attention alternating across temporal patch positions and variate group channels with RoPE.",
        "subModules": [
          "Temporal RoPE Self-Attention",
          "Group / Variate Cross-Attention",
          "RMSNorm + Feed-Forward"
        ],
        "tensorPatterns": [
          "encoder\\.block",
          "SelfAttention",
          "GroupSelfAttention"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "ts_input"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)",
        "subSteps": [
          {
            "id": "ts_tok",
            "label": "Quantized Value / Patch Tokens",
            "badge": "PATCH",
            "formula": "x_tok = BinOrPatch(y_{1:T})",
            "shapeExpr": "[B, T_patch, D_enc]",
            "summary": "Normalizes continuous series into discrete bins or patches."
          },
          {
            "id": "ts_ctx",
            "label": "Temporal Self-Attention Stack",
            "badge": "ATTN",
            "formula": "H = Transformer_L(x_tok)",
            "shapeExpr": "[B, T_patch, D_enc]",
            "summary": "Captures seasonality, trends, and cross-lag dependencies."
          }
        ]
      },
      {
        "id": "ts_head",
        "label": "Quantile Patch Output Head",
        "badge": "QUANTILE HEAD",
        "opKind": "head",
        "shapeExpr": "[B, H_pred, Q]",
        "formula": "y_hat_{L+1:L+H}^{(q)} = W_out(H_last)",
        "summary": "Projects encoded patch states directly into multi-horizon quantile forecast trajectories.",
        "subModules": [
          "Output Patch Projection",
          "Quantile Distribution Head"
        ],
        "tensorPatterns": [
          "output_patch_embedding"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "ts_encoder"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "time_series.seq2seq_forecaster",
    "domainFamily": "time_series",
    "title": "Foundation Patched Seq2Seq / Decoder Forecaster (TimesFM / Lag-Llama / TTM)",
    "priority": "P4",
    "status": "declarative_preview",
    "compatibilityAliases": [
      "text.timeseries_seq2seq_decoder"
    ],
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.causal_next_token"
    ],
    "taskHeads": [
      "head.forecast_distribution",
      "head.forecast_point"
    ],
    "modelTypes": [
      "timesfm",
      "timesfm2_5",
      "lag_llama",
      "ttm",
      "timer",
      "chronos_bolt"
    ],
    "architectures": [
      "TimesFMModel",
      "TimesFM25Model",
      "LagLlamaModel",
      "TinyTimeMixerForPrediction",
      "TimerModel"
    ],
    "tensorPatterns": [
      "input_ff_layer",
      "horizon_ff_layer",
      "stacked_transformer"
    ],
    "pipelineTags": [
      "time-series-forecasting"
    ],
    "repoKeywords": [
      "timesfm",
      "lag-llama",
      "timer",
      "chronos-bolt",
      "moment-1",
      "toto-open",
      "moirai",
      "chronos"
    ],
    "stages": [
      {
        "id": "ts2s_patch",
        "label": "Instance RevIN Normalization & Causal Patch Embedding",
        "badge": "REVIN + PATCH",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, N_p, D]",
        "formula": "P_t = PatchProj(RevIN(x_{1:T})) + TimeFreqCovariates",
        "summary": "Stabilizes non-stationary time series scale via Reversible Instance Normalization and groups continuous lags into contiguous patches.",
        "subModules": [
          "RevIN Scale Norm",
          "Patch Linear Proj",
          "Mask & Freq Embed"
        ],
        "tensorPatterns": [
          "tokenizer",
          "input_patch_embedding",
          "revin"
        ],
        "previewKind": "causal",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "ts2s_dec",
        "label": "Autoregressive Patched Decoder Stack (TimesFM / Lag-Llama)",
        "badge": "CAUSAL TS DECODER",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_p, D]",
        "formula": "H = CausalRoPE_GQA_L(P_t)",
        "summary": "Applies causal self-attention over historical patches so every output patch predicts multi-step horizon chunks cleanly.",
        "subModules": [
          "Causal Patch Self-Attn",
          "RoPE / ALiBi Bias",
          "SwiGLU Temporal MLP"
        ],
        "tensorPatterns": [
          "stacked_transformer",
          "model\\.layers"
        ],
        "previewKind": "causal",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 20,
        "edgesFrom": [
          "ts2s_patch"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "ts2s_mix",
        "label": "Optional Cross-Horizon / Exogenous Feature Refinement",
        "badge": "HORIZON MIXER",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, H_chunk, D]",
        "formula": "H_ref = CrossAttn(Q=FutureQueries, K_V=H)",
        "summary": "Bridges static metadata or known future calendar features into predicted future patch slots.",
        "subModules": [
          "Future Horizon Queries",
          "Exogenous Cross-Attn",
          "Residual Gating"
        ],
        "tensorPatterns": [
          "cross_attn"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "ts2s_dec"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "ts2s_head",
        "label": "Multi-Horizon & Quantile Reverse-RevIN Output Head",
        "badge": "QUANTILE HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, H_horizon, Q]",
        "formula": "y_hat_q = InvRevIN(QuantileProj(H_ref))",
        "summary": "Outputs calibrated predictive quantiles (P10..P90) across horizon blocks and restores original physical units via inverse RevIN.",
        "subModules": [
          "Quantile Output Proj",
          "Inverse RevIN Denorm",
          "Multi-Step Rollout"
        ],
        "tensorPatterns": [
          "horizon_ff_layer",
          "output_projection"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "ts2s_mix"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "time_series.patch_transformer_forecaster",
    "domainFamily": "time_series",
    "title": "Channel-Independent Patch Transformer (PatchTST)",
    "priority": "P4",
    "status": "declarative_preview",
    "taskHeads": [
      "head.forecast_point",
      "head.forecast_distribution"
    ],
    "modelTypes": [
      "patchtst"
    ],
    "architectures": [
      "PatchTSTForPrediction",
      "PatchTSTForClassification",
      "PatchTSTModel"
    ],
    "configKeys": [
      "patch_length",
      "patch_stride"
    ],
    "tensorPatterns": [
      "patch_embedding",
      "encoder\\.layers",
      "head\\.projection"
    ],
    "pipelineTags": [
      "time-series-forecasting"
    ],
    "repoKeywords": [
      "patchtst"
    ],
    "stages": [
      {
        "id": "ptst_in",
        "label": "Channel-Independent RevIN & Overlapping Patch Tokenizer",
        "badge": "CHANNEL-IND PATCH",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B*M, N_p, D]",
        "formula": "Z_0^{(c)} = PatchProj(RevIN(x^{(c)})) + LearnPos_p",
        "summary": "Splits M multivariate channels cleanly into M independent univariate patch sequences sharing transformer weights.",
        "subModules": [
          "Univariate RevIN",
          "Overlapping Strided Patch",
          "Learned Patch Pos"
        ],
        "tensorPatterns": [
          "patch_embedding",
          "revin"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "ptst_conv",
        "label": "Local Intra-Patch Temporal Feature Stem",
        "badge": "PATCH CONV MIX",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B*M, N_p, D]",
        "formula": "Z_1 = Z_0 + Conv1d_Residual(Z_0)",
        "summary": "Extracts short-range intra-patch trends and seasonal slopes before global patch attention.",
        "subModules": [
          "Local Derivative Conv",
          "Batch/Layer Norm",
          "Residual Shortcut"
        ],
        "tensorPatterns": [
          "embed_conv"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "edgesFrom": [
          "ptst_in"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "ptst_enc",
        "label": "Shared Bidirectional PatchTST Transformer Encoder",
        "badge": "PATCHTST ENCODER",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B*M, N_p, D]",
        "formula": "H^{(c)} = SharedEncoder_L(Z_1^{(c)})",
        "summary": "Attends across non-local seasonal cycles and multi-week trends across patches while preventing inter-channel noise leakage.",
        "subModules": [
          "Bidirectional Patch MHSA",
          "BatchNorm / LayerNorm",
          "Shared Channel FFN"
        ],
        "tensorPatterns": [
          "encoder\\.layers"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "ptst_conv"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "ptst_head",
        "label": "Flattened Horizon Linear / Student-t Prediction Head",
        "badge": "FLATTENED HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, M, H_pred]",
        "formula": "y_hat^{(c)} = InvRevIN(FlattenLinear(H^{(c)}))",
        "summary": "Flattens all contextualized patch tokens directly into horizon predictions per channel with original units restored.",
        "subModules": [
          "Flatten [N_p*D]",
          "Linear Horizon Map",
          "Inverse RevIN Scale"
        ],
        "tensorPatterns": [
          "head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "ptst_enc"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "time_series.vanilla_probabilistic",
    "domainFamily": "time_series",
    "title": "Lagged Probabilistic Time-Series Transformer (HF TimeSeriesTransformer)",
    "priority": "P4",
    "status": "declarative_preview",
    "compatibilityAliases": [
      "time_series.probabilistic_forecaster"
    ],
    "taskHeads": [
      "head.forecast_distribution"
    ],
    "modelTypes": [
      "time_series_transformer"
    ],
    "architectures": [
      "TimeSeriesTransformerForPrediction",
      "TimeSeriesTransformerModel"
    ],
    "configKeys": [
      "lags_sequence",
      "distribution_output"
    ],
    "tensorPatterns": [
      "value_embedding",
      "parameter_projection",
      "distribution_output"
    ],
    "pipelineTags": [
      "time-series-forecasting"
    ],
    "repoKeywords": [
      "time-series-transformer",
      "probabilistic-transformer"
    ],
    "stages": [
      {
        "id": "vtst_in",
        "label": "Lagged Feature Window + Calendar / Static Covariate Embedder",
        "badge": "LAGS + COVARIATES",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, T_ctx, D]",
        "formula": "E_t = Linear([Lags(x_t), HourOfDay, AgeEmb, StaticID])",
        "summary": "Combines autoregressive domain lags (e.g. t-1, t-7, t-24, t-168) with normalized cyclical calendar indicators.",
        "subModules": [
          "Lag Value Window",
          "Categorical Time Emb",
          "Static Entity Emb"
        ],
        "tensorPatterns": [
          "value_embedding",
          "embedder"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "vtst_enc",
        "label": "Encoder Temporal Self-Attention Stack",
        "badge": "CONTEXT ENCODER",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, T_ctx, D]",
        "formula": "Z_ctx = Encoder_L(E_{1:T_ctx})",
        "summary": "Processes historical context lags and covariates into memory states encoding seasonal baseline patterns.",
        "subModules": [
          "Historical Self-Attn",
          "RelPos / AbsPos",
          "Encoder FFN"
        ],
        "tensorPatterns": [
          "encoder\\.layers"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "repeatCountKey": "encoder_layers",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "vtst_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "vtst_dec",
        "label": "Autoregressive Future Horizon Cross-Attention Decoder",
        "badge": "FUTURE XATTN DEC",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, T_pred, D]",
        "formula": "H_fut = CrossAttn(CausalAttn(E_fut), Z_ctx)",
        "summary": "Rolls forward future known calendar dates step by step while cross-attending historical encoder context.",
        "subModules": [
          "Causal Horizon Attn",
          "Encoder-Decoder Cross-Attn",
          "Stepwise Rollout"
        ],
        "tensorPatterns": [
          "decoder\\.layers",
          "encoder_attn"
        ],
        "previewKind": "causal",
        "column": "right",
        "repeatCountKey": "decoder_layers",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "vtst_enc"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "vtst_dist",
        "label": "Parametric Student-t / Normal / Negative-Binomial Head",
        "badge": "DISTRIBUTION HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, T_pred, 3]",
        "formula": "mu, sigma, nu = DistProj(H_fut) -> SampleTrajectory()",
        "summary": "Predicts continuous distribution parameters (location, scale, tail degrees of freedom) for Monte Carlo fan charts.",
        "subModules": [
          "Affine Scale Parameter",
          "Softplus Sigma & DF",
          "Monte Carlo Sample"
        ],
        "tensorPatterns": [
          "parameter_projection"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "vtst_dec"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "time_series.informer_probsparse",
    "domainFamily": "time_series",
    "title": "ProbSparse Top-u Distilling Transformer (Informer)",
    "priority": "P4",
    "status": "declarative_preview",
    "taskHeads": [
      "head.forecast_point",
      "head.forecast_distribution"
    ],
    "modelTypes": [
      "informer"
    ],
    "architectures": [
      "InformerForPrediction",
      "InformerModel"
    ],
    "configKeys": [
      "sampling_factor"
    ],
    "tensorPatterns": [
      "distil_layer",
      "prob_sparse",
      "conv_layers"
    ],
    "pipelineTags": [
      "time-series-forecasting"
    ],
    "repoKeywords": [
      "informer"
    ],
    "stages": [
      {
        "id": "inf_in",
        "label": "1D Scalar Conv Value + Fixed SinPos + Timestamp Embedding",
        "badge": "SCALAR + TIME STEM",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, T, D]",
        "formula": "X_0 = Conv1d_k3(x_t) + SinPos(t) + Month/Day/HourEmb",
        "summary": "Projects multivariate observations via kernel-3 Conv1d alongside hierarchical timestamp embeddings.",
        "subModules": [
          "1D Temporal Conv",
          "Fixed Sine Position",
          "Hierarchical Time Emb"
        ],
        "tensorPatterns": [
          "enc_embedding"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "inf_prob",
        "label": "O(L log L) ProbSparse Top-u Query Attention Stack",
        "badge": "PROBSPARSE ATTN",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, T/2^k, D]",
        "formula": "Q_active = Top_u(KL_Approx(Q, K_sample)) -> Attn(Q_active, K, V)",
        "summary": "Scores sparsity via query-key divergence and evaluates exact attention only on the top u = c * ln(L) dominant queries.",
        "subModules": [
          "KL Query Sparsity",
          "Top-u Sparse QKV",
          "Inactive Mean Fill"
        ],
        "tensorPatterns": [
          "encoder\\.attns",
          "prob_attention"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "e_layers",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "inf_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "inf_distil",
        "label": "Cross-Scale Temporal Conv1d + MaxPool Distilling & Decoder",
        "badge": "DISTILL CROSS-ATTN",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, T_pred, D]",
        "formula": "H_{j+1} = MaxPool_s2(ELU(Conv1d(H_j))) -> DecoderCrossAttn",
        "summary": "Halves sequence length between encoder layers to spotlight dominant periodic spikes cleanly into the generative decoder.",
        "subModules": [
          "2x Conv1d+MaxPool Distill",
          "Start Token + Zero Pad",
          "One-Shot Decoder XAttn"
        ],
        "tensorPatterns": [
          "conv_layers",
          "decoder"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "inf_prob"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "inf_out",
        "label": "Generative Single-Pass Long-Horizon Projection Head",
        "badge": "GEN HORIZON HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, T_pred, M]",
        "formula": "Y_hat = Linear(H_dec[:, -T_pred:])",
        "summary": "Emits the entire long-horizon forecast in one non-autoregressive pass to eliminate error accumulation.",
        "subModules": [
          "Target Slice Gather",
          "Linear Horizon Proj",
          "Multi-Variate Output"
        ],
        "tensorPatterns": [
          "projection"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "inf_distil"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "time_series.autoformer_decomp",
    "domainFamily": "time_series",
    "title": "Series Decomposition & FFT Auto-Correlation (Autoformer)",
    "priority": "P4",
    "status": "declarative_preview",
    "taskHeads": [
      "head.forecast_point",
      "head.forecast_distribution"
    ],
    "modelTypes": [
      "autoformer"
    ],
    "architectures": [
      "AutoformerForPrediction",
      "AutoformerModel"
    ],
    "configKeys": [
      "moving_average"
    ],
    "tensorPatterns": [
      "decomp",
      "autocorrelation"
    ],
    "pipelineTags": [
      "time-series-forecasting"
    ],
    "repoKeywords": [
      "autoformer"
    ],
    "stages": [
      {
        "id": "af_decomp",
        "label": "Progressive Moving-Average Trend / Seasonal Decomposition Stem",
        "badge": "SERIES DECOMP",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, T, D]",
        "formula": "X_trend = AvgPool_k(Pad(X)); X_season = X - X_trend",
        "summary": "Continuously peels low-frequency moving-average trend out of high-frequency seasonal oscillations inside every layer.",
        "subModules": [
          "Reflective AvgPool1d",
          "Trend Extraction",
          "Seasonal Residual"
        ],
        "tensorPatterns": [
          "decomp",
          "moving_avg"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "af_fft",
        "label": "O(L log L) FFT Wiener Auto-Correlation Period Discovery",
        "badge": "FFT AUTO-CORR",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, T, D]",
        "formula": "R_{QK}(tau) = IFFT(FFT(Q) * conj(FFT(K))) -> TopK_TimeDelayAgg(V, tau)",
        "summary": "Replaces token dot-products with period-based sub-series auto-correlation computed in frequency space via Fast Fourier Transforms.",
        "subModules": [
          "Real-to-Complex FFT",
          "Conjugate Power Spectrum",
          "Top-k Delay Roll Agg"
        ],
        "tensorPatterns": [
          "auto_correlation"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "e_layers",
        "defaultRepeatCount": 3,
        "edgesFrom": [
          "af_decomp"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "af_dec",
        "label": "Dual Seasonal Cross-Corr + Progressive Trend Refinement",
        "badge": "SEASON + TREND DEC",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, T_pred, D]",
        "formula": "S_out, T_out = CrossAutoCorr(S_dec, S_enc), T_init + Sum_l W_l(T_l)",
        "summary": "Jointly forecasts seasonal waveforms via encoder-decoder auto-correlation while accumulating residual trend components.",
        "subModules": [
          "Seasonal Cross-Corr",
          "Layerwise Trend Accum",
          "Decomp Layer Norm"
        ],
        "tensorPatterns": [
          "decoder\\.layers"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "af_fft"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "af_sum",
        "label": "Seasonal + Accumulated Trend Summation Head",
        "badge": "TREND + SEASON OUT",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, T_pred, M]",
        "formula": "Y_hat = Linear(S_out) + T_out",
        "summary": "Sums reconstructed periodic seasonality and smooth trend slope into accurate long-horizon forecasts.",
        "subModules": [
          "Seasonal Channel Proj",
          "Trend Polynomial Add",
          "Physical Forecast Out"
        ],
        "tensorPatterns": [
          "projection"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "af_dec"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "time_series.mlp_mixer_forecaster",
    "domainFamily": "time_series",
    "title": "All-MLP & Linear Decomposition Forecaster (PatchTSMixer / N-BEATS / DLinear)",
    "priority": "P4",
    "status": "declarative_preview",
    "taskHeads": [
      "head.forecast_point"
    ],
    "modelTypes": [
      "patchtsmixer",
      "nbeats",
      "nhits",
      "dlinear",
      "tide"
    ],
    "architectures": [
      "PatchTSMixerForPrediction",
      "PatchTSMixerModel",
      "NBeatsModel",
      "DLinearModel"
    ],
    "configKeys": [
      "expansion_factor",
      "gated_attn"
    ],
    "tensorPatterns": [
      "patch_mixer",
      "feature_mixer",
      "backcast",
      "forecast"
    ],
    "pipelineTags": [
      "time-series-forecasting"
    ],
    "repoKeywords": [
      "patchtsmixer",
      "nbeats",
      "nhits",
      "dlinear",
      "tide"
    ],
    "stages": [
      {
        "id": "tsm_in",
        "label": "Normalized Patch / Trend-Residual Basis Stem (DLinear / N-BEATS)",
        "badge": "NORM + BASIS STEM",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, M, N_p, D]",
        "formula": "X_0 = PatchEmbed(RevIN(X)) [or (Trend, Seasonal) Split]",
        "summary": "Normalizes scale with RevIN and organizes sequences into compact patches or interpretable trend/seasonal basis projections.",
        "subModules": [
          "RevIN Scale Norm",
          "Patch / Decomp Split",
          "Channel Linear Lift"
        ],
        "tensorPatterns": [
          "encoder\\.patch_embedding",
          "revin"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "tsm_time",
        "label": "Inter-Patch Temporal Mixing Conv / Gated-MLP Stage",
        "badge": "TIME PATCH MIXER",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, M, N_p, D]",
        "formula": "H_t = X + W_time_2 * GELU(W_time_1 * LN(X)^T)^T",
        "summary": "Mixes information across temporal patches / time steps per channel using zero quadratic self-attention.",
        "subModules": [
          "Cross-Patch MLP Mix",
          "Local Residual Shortcut",
          "Pre-LN Stability"
        ],
        "tensorPatterns": [
          "patch_mixer",
          "temporal_mixer"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "tsm_in"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "tsm_chan",
        "label": "Inter-Channel Cross-Variate Feature Mixing Blocks",
        "badge": "CHANNEL MIXER",
        "opKind": "mlp",
        "componentKind": "attention_block",
        "shapeExpr": "[B, M, N_p, D]",
        "formula": "H_c = H_t + FeatureMixer(GatedAttention(H_t))",
        "summary": "Exchanges signals across correlated channels (e.g. temperature vs load) with lightweight MLP/gated linear projections.",
        "subModules": [
          "Channel Mixer MLP",
          "Gated Feature Filter",
          "Residual Norm"
        ],
        "tensorPatterns": [
          "feature_mixer",
          "channel_mixer"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "tsm_time"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "tsm_head",
        "label": "Multi-Horizon Linear Forecast & Inverse-RevIN Head",
        "badge": "LINEAR HORIZON",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, M, H_pred]",
        "formula": "y_hat = InvRevIN(HorizonLinear(H_c))",
        "summary": "Projects compact mixed temporal representations directly into future steps with microsecond latency.",
        "subModules": [
          "Horizon Linear Map",
          "Basis Reconstruction",
          "InvRevIN Denorm"
        ],
        "tensorPatterns": [
          "head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "tsm_chan"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "time_series.inverted_transformer",
    "domainFamily": "time_series",
    "title": "Variate-Token Inverted Transformer (iTransformer)",
    "priority": "P4",
    "status": "declarative_preview",
    "taskHeads": [
      "head.forecast_point"
    ],
    "modelTypes": [
      "itransformer"
    ],
    "architectures": [
      "ITransformerForPrediction",
      "ITransformerModel"
    ],
    "tensorPatterns": [
      "enc_embedding",
      "variate_tokens",
      "projector"
    ],
    "pipelineTags": [
      "time-series-forecasting"
    ],
    "repoKeywords": [
      "itransformer"
    ],
    "stages": [
      {
        "id": "it_inv",
        "label": "Inverted Whole-Series Variate Token Embedding (iTransformer)",
        "badge": "VARIATE TOKENS",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, M_variates, D]",
        "formula": "V_m = Linear_T->D(X[:, m]) for m in 1..M",
        "summary": "Inverts the Transformer axes: each ENTIRE time series of one sensor/channel M becomes ONE token vector instead of mixing channels per step.",
        "subModules": [
          "Transpose [B, M, T]",
          "Whole-Series MLP Embed",
          "Multivariate RevIN"
        ],
        "tensorPatterns": [
          "enc_embedding"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "it_attn",
        "label": "Inter-Variate Correlation Self-Attention Matrix [M x M]",
        "badge": "VARIATE CORR ATTN",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, M_variates, D]",
        "formula": "Attn = Softmax((Q_var * K_var^T) / sqrt(d)) * V_var",
        "summary": "Computes multivariate cross-sensor dependencies cleanly via O(M^2) variate attention unaffected by sequence length T.",
        "subModules": [
          "Cross-Sensor QKV",
          "Multivariate Corr Matrix",
          "Residual Norm"
        ],
        "tensorPatterns": [
          "encoder\\.attn_layers"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "e_layers",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "it_inv"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "it_ffn",
        "label": "Shared Temporal Series Representation FFN Stack",
        "badge": "SERIES FFN REFINE",
        "opKind": "mlp",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, M_variates, D]",
        "formula": "H_m = V_m + FFN_Temporal(LayerNorm(V_m))",
        "summary": "Refines per-variate temporal series encodings independently using feed-forward MLPs as universal temporal extractors.",
        "subModules": [
          "Point-Wise Series FFN",
          "Activation Non-Lin",
          "Temporal Pattern Extract"
        ],
        "tensorPatterns": [
          "conv1",
          "conv2"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "it_attn"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "it_proj",
        "label": "Direct Variate-to-Horizon Linear Projector & Transpose",
        "badge": "HORIZON PROJECTOR",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, T_pred, M_variates]",
        "formula": "Y_hat = Transpose(InvRevIN(Linear_D->H(H_m)))",
        "summary": "Projects each variate token vector directly onto all H future time steps and restores original units.",
        "subModules": [
          "Variate -> Horizon Map",
          "Transpose [B, H, M]",
          "InvRevIN Output"
        ],
        "tensorPatterns": [
          "projector"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "it_ffn"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "time_series.temporal_cnn",
    "domainFamily": "time_series",
    "title": "Dilated Causal Temporal ConvNet (TCN / WaveNet Forecaster / TimesNet)",
    "priority": "P4",
    "status": "declarative_preview",
    "taskHeads": [
      "head.forecast_point"
    ],
    "modelTypes": [
      "tcn_forecaster",
      "wavenet_forecaster",
      "timesnet"
    ],
    "architectures": [
      "TCNForForecasting",
      "TimesNetModel"
    ],
    "tensorPatterns": [
      "tcn\\.network",
      "dilated_conv",
      "timesblock"
    ],
    "pipelineTags": [
      "time-series-forecasting"
    ],
    "repoKeywords": [
      "tcn",
      "timesnet",
      "wavenet"
    ],
    "stages": [
      {
        "id": "tcn_in",
        "label": "Causal Chomp Padding & Scale/Embedding Stem",
        "badge": "CAUSAL PAD STEM",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, D, T]",
        "formula": "X_0 = ZeroPadLeft(x_t, k-1) -> ChannelLift_1x1(x)",
        "summary": "Pads sequences strictly on the left history side so future timestamps never leak into causal filters (or transforms 1D->2D Periods in TimesNet).",
        "subModules": [
          "Causal Left Zero-Pad",
          "1x1 Channel Lift",
          "Multiscale Periods"
        ],
        "tensorPatterns": [
          "conv_in",
          "enc_embedding"
        ],
        "previewKind": "causal",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "tcn_blk",
        "label": "Exponentially Dilated Causal Conv1d Pyramid (d=1,2,4,8...)",
        "badge": "DILATED TCN",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, D, T]",
        "formula": "y_l = ReLU(WeightNorm(DilatedConv1d(d=2^l)(x))) + Res_1x1(x)",
        "summary": "Stacks exponentially increasing dilation factors d=2^l so receptive field grows exponentially without deep layer explosion.",
        "subModules": [
          "Dilated Causal Conv1d",
          "WeightNorm + Gating",
          "1x1 Skip Residual"
        ],
        "tensorPatterns": [
          "network",
          "temporal_blocks"
        ],
        "previewKind": "causal",
        "repeatCountKey": "num_levels",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "tcn_in"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "tcn_skip",
        "label": "Multi-Resolution Skip Aggregation & Gated Temporal Refinement",
        "badge": "SKIP AGGREGATOR",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, D, T]",
        "formula": "H_agg = Norm(Sum_{l=1..L} Skip_l(y_l))",
        "summary": "Collects intermediate frequency scales (short spikes to slow drift) and applies global residual calibration.",
        "subModules": [
          "Multi-Scale Skip Sum",
          "Temporal Context Mix",
          "LayerNorm"
        ],
        "tensorPatterns": [
          "skip_convs"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "tcn_blk"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "tcn_head",
        "label": "Horizon Sequence Projection Head",
        "badge": "FORECAST HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, T_pred, M]",
        "formula": "Y_hat = Linear_Out(H_agg[:, :, -1])",
        "summary": "Projects accumulated receptive-field features onto target future values or anomaly reconstructions.",
        "subModules": [
          "Causal Last-Step Pool",
          "Horizon Linear Head",
          "Target Forecast"
        ],
        "tensorPatterns": [
          "linear",
          "projection"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "tcn_skip"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "time_series.recurrent_forecaster",
    "domainFamily": "time_series",
    "title": "Autoregressive Probabilistic RNN (DeepAR / LSTM Forecaster)",
    "priority": "P4",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "taskHeads": [
      "head.forecast_distribution"
    ],
    "modelTypes": [
      "deepar",
      "lstm_forecaster"
    ],
    "architectures": [
      "DeepARModel",
      "LSTMForForecasting"
    ],
    "tensorPatterns": [
      "rnn\\.weight_ih",
      "rnn\\.weight_hh",
      "distr_args"
    ],
    "pipelineTags": [
      "time-series-forecasting"
    ],
    "repoKeywords": [
      "deepar",
      "lstm-forecast"
    ],
    "stages": [
      {
        "id": "dar_in",
        "label": "Lagged Target Value + Known Dynamic/Static Covariate Embedder",
        "badge": "LAG + COVARIATE EMB",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, T, D_in]",
        "formula": "x_t = Concat(ScaleNorm(y_{t-1}), Covariate_t, EntityID_emb)",
        "summary": "Normalizes prior observations via local sequence scaling and pairs them with known calendar covariates and item embeddings.",
        "subModules": [
          "Scale Factor Norm",
          "Entity ID Embedding",
          "Dynamic Time Features"
        ],
        "tensorPatterns": [
          "embedding",
          "scaler"
        ],
        "previewKind": "causal",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "dar_rnn",
        "label": "Autoregressive Multi-Layer LSTM / GRU State Unroll",
        "badge": "DEEPAR LSTM / GRU",
        "opKind": "rnn",
        "componentKind": "linear_rnn",
        "shapeExpr": "[B, T, D_h]",
        "formula": "h_t, c_t = LSTMCell_L(x_t, h_{t-1}, c_{t-1})",
        "summary": "Maintains hidden memory state across hundreds of conditioning steps and recursively unrolls future prediction states.",
        "subModules": [
          "Forget/Input/Output Gates",
          "Multi-Layer State Carry",
          "AR Unroll Conditioning"
        ],
        "tensorPatterns": [
          "rnn",
          "lstm"
        ],
        "previewKind": "causal",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 3,
        "edgesFrom": [
          "dar_in"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "dar_proj",
        "label": "Optional Context Residual & Recurrent Normalization Bridge",
        "badge": "STATE NORM",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, T, D_h]",
        "formula": "z_t = LayerNorm(h_t + ResidualSkip(x_t))",
        "summary": "Stabilizes hidden magnitudes before emitting distribution parameters across long unroll horizons.",
        "subModules": [
          "Hidden LayerNorm",
          "Input Skip Bridge",
          "Pre-Head Act"
        ],
        "tensorPatterns": [
          "norm"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "dar_rnn"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "dar_head",
        "label": "Affine Gaussian / Negative-Binomial Trajectory Sampler Head",
        "badge": "PROBABILISTIC SAMPLE",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_samples, T_pred]",
        "formula": "y_hat_t ~ Dist(mu_theta(z_t), sigma_theta(z_t)) * scale",
        "summary": "Samples N=100 autoregressive future Monte Carlo paths cleanly conditioned on each sample trajectory own draw.",
        "subModules": [
          "Loc / Softplus Scale Proj",
          "Rescale to Data Units",
          "Monte Carlo Quantiles"
        ],
        "tensorPatterns": [
          "param_proj"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "dar_proj"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "time_series.state_space_forecaster",
    "domainFamily": "time_series",
    "title": "Structured & Selective SSM Forecaster (S4 / SpaceTime / Time-Mamba)",
    "priority": "P4",
    "status": "declarative_preview",
    "taskHeads": [
      "head.forecast_point"
    ],
    "modelTypes": [
      "s4_forecaster",
      "dss_forecaster",
      "time_mamba"
    ],
    "architectures": [
      "TimeMambaModel",
      "S4ForecasterModel"
    ],
    "tensorPatterns": [
      "ssm\\.A",
      "hippo",
      "dt_proj"
    ],
    "pipelineTags": [
      "time-series-forecasting"
    ],
    "repoKeywords": [
      "s4-forecast",
      "time-mamba",
      "spacetime"
    ],
    "stages": [
      {
        "id": "tss_in",
        "label": "Multi-Resolution Lag Normalization & Continuous Input Projection",
        "badge": "SERIES + LAG LIFT",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, T, D]",
        "formula": "u_0 = LinearProj(RevIN(x_t)) + TemporalEmb",
        "summary": "Projects normalized multivariate historical trajectories into state-space width D.",
        "subModules": [
          "RevIN Scale",
          "Linear Channel Lift",
          "Temporal Basis Pos"
        ],
        "tensorPatterns": [
          "embedding",
          "revin"
        ],
        "previewKind": "causal",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "tss_ssm",
        "label": "HiPPO / Selective SSM Continuous ODE Convolution Scan",
        "badge": "SELECTIVE SSM SCAN",
        "opKind": "ssm",
        "componentKind": "ssm_scan",
        "shapeExpr": "[B, T, D]",
        "formula": "h_t = A_bar_t * h_{t-1} + B_bar_t * u_t; y_t = C_t * h_t",
        "summary": "Discretizes continuous state matrices with HiPPO polynomial or input-selective Delta_t steps to preserve long-range seasonal memory in O(L) linear time.",
        "subModules": [
          "HiPPO / Input-Dep Delta",
          "Parallel Associative Scan",
          "Bidirectional / Flip Scan"
        ],
        "tensorPatterns": [
          "ssm",
          "mamba"
        ],
        "previewKind": "causal",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "tss_in"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "tss_conv",
        "label": "Local Frequency / Channel Gating Conv Mix",
        "badge": "SSM CHANNEL MIX",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, T, D]",
        "formula": "z_t = SiLU(DepthwiseConv1d(y_t))",
        "summary": "Injects short-term local smoothness and cross-channel feature mixing between state-space scans.",
        "subModules": [
          "1D Short Conv Mix",
          "Channel Residual",
          "Post-SSM Norm"
        ],
        "tensorPatterns": [
          "conv1d"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "tss_ssm"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "tss_head",
        "label": "Closed-Loop Linear Horizon / Distribution Decoder Head",
        "badge": "HORIZON DECODER",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, T_pred, M]",
        "formula": "Y_hat = InvRevIN(Linear(z_T))",
        "summary": "Projects compressed O(1) hidden state summary (or latent sequence) into calibrated multi-step future trajectories.",
        "subModules": [
          "Hidden State Readout",
          "Horizon Linear Map",
          "InvRevIN Rescale"
        ],
        "tensorPatterns": [
          "head",
          "lm_head"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "tss_conv"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "time_series.imputation_reconstruction",
    "domainFamily": "time_series",
    "title": "Masked Self-Attention & Diffusion Imputer (SAITS / CSDI)",
    "priority": "P4",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.diffusion_score"
    ],
    "trainingObjectives": [
      "objective.masked_reconstruction"
    ],
    "modelTypes": [
      "saits",
      "csdi"
    ],
    "architectures": [
      "SAITSModel",
      "CSDIForImputation"
    ],
    "tensorPatterns": [
      "dmsa",
      "mask_indicator",
      "residual_layers"
    ],
    "pipelineTags": [
      "time-series-forecasting"
    ],
    "repoKeywords": [
      "saits",
      "csdi",
      "imputation"
    ],
    "stages": [
      {
        "id": "imp_in",
        "label": "Observed Series + Binary Missingness Mask m_t + Noise Concat",
        "badge": "MASK + SERIES PACK",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, T, M, D]",
        "formula": "X_in = Embed(x_obs * m + x_noise * (1 - m), m)",
        "summary": "Explicitly marks observed vs sensor-dropout entries using indicator masks alongside zero/noise-filled target positions.",
        "subModules": [
          "Observation Mask m_t",
          "Cond + Target Split",
          "2D Time-Feature Lift"
        ],
        "tensorPatterns": [
          "input_projection",
          "mask_embed"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "imp_time",
        "label": "Diffusion Step Schedule or Iterative Imputation Block (CSDI/SAITS)",
        "badge": "IMPUTE SCHEDULE",
        "opKind": "embed",
        "componentKind": "timestep_schedule",
        "shapeExpr": "[B, D_t]",
        "formula": "t_emb = DiffusionStepEmb(k) [or MultiBlockStage]",
        "summary": "Conditions conditional score diffusion (CSDI) or multi-stage DMSA blocks on progressive denoising iteration k.",
        "subModules": [
          "Diffusion Step Embed",
          "Conditioning Mask Guide",
          "Noise Schedule Scale"
        ],
        "tensorPatterns": [
          "diffusion_embedding"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "imp_dmsa",
        "label": "2D Diagonal-Masked Attention Across Both Time & Feature Axes",
        "badge": "2D TIME+FEAT ATTN",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, T, M, D]",
        "formula": "H = FeatAttn(TemporalDMSA(X_in, t_emb; mask_diag=-inf))",
        "summary": "Zeroes out self-diagonal entries (DMSA) or alternates temporal + cross-sensor attention so imputations strictly use neighbor evidence.",
        "subModules": [
          "Diagonal-Masked Temp Attn",
          "Cross-Sensor Feature Attn",
          "Gated Residual Cond"
        ],
        "tensorPatterns": [
          "residual_layers",
          "dmsa"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "imp_in",
          "imp_time"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "imp_out",
        "label": "Missing Entry Imputation & Observed Data Consistency Head",
        "badge": "IMPUTED SERIES OUT",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, T, M]",
        "formula": "X_final = x_obs * m + X_reconstructed * (1 - m)",
        "summary": "Blends reconstructed missing segments cleanly back into exact unmodified real sensor observations.",
        "subModules": [
          "Skip Conv Reconstruction",
          "Mask Consistency Blend",
          "Uncertainty Variance"
        ],
        "tensorPatterns": [
          "output_projection"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "imp_dmsa"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "time_series.anomaly_detection",
    "domainFamily": "time_series",
    "title": "Association-Discrepancy & Reconstruction Anomaly Net (AnomalyTransformer / TranAD)",
    "priority": "P4",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.reconstruction"
    ],
    "taskHeads": [
      "head.anomaly_score"
    ],
    "modelTypes": [
      "anomaly_transformer",
      "tranad",
      "usad"
    ],
    "architectures": [
      "AnomalyTransformerModel",
      "TranADModel"
    ],
    "tensorPatterns": [
      "prior_association",
      "series_association",
      "sigma"
    ],
    "pipelineTags": [
      "time-series-forecasting"
    ],
    "repoKeywords": [
      "anomaly-transformer",
      "tranad",
      "usad"
    ],
    "stages": [
      {
        "id": "anom_in",
        "label": "Sliding Multivariate Sensor Window Tokenization",
        "badge": "WINDOW TOKENIZER",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, T_win, D]",
        "formula": "Z_0 = Conv1d_or_Linear(WindowNorm(x_{1:T})) + SinPos",
        "summary": "Encodes overlapping normalized sensor windows into dense sequence embeddings preserving instantaneous cross-channel spikes.",
        "subModules": [
          "Window Normalization",
          "Channel Proj Stem",
          "Sinusoidal Window Pos"
        ],
        "tensorPatterns": [
          "embedding"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "anom_series",
        "label": "Series Self-Association Data-Driven Attention Branch",
        "badge": "SERIES ASSOC ATTN",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, T_win, D]",
        "formula": "S_l = Softmax((Q_l * K_l^T) / sqrt(d))",
        "summary": "Learns actual observed pairwise associations across timestamps; normal sequences exhibit wide contextual ties whereas anomalies localize to self-peaks.",
        "subModules": [
          "Observed Series QKV",
          "Context Dependency Matrix",
          "Normal Context Gather"
        ],
        "tensorPatterns": [
          "encoder\\.attn_layers"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 3,
        "edgesFrom": [
          "anom_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "anom_prior",
        "label": "Parametric Learnable-Sigma Prior Gaussian Branch & KL Discrepancy",
        "badge": "PRIOR ASSOC KERNEL",
        "opKind": "conv",
        "componentKind": "scientific_field",
        "shapeExpr": "[B, T_win, T_win]",
        "formula": "P_{i,j} = Gaussian(|j - i|; sigma_l); Disc = SymKL(P_l || S_l)",
        "summary": "Computes a local Gaussian proximity prior with learned scale sigma per point and evaluates symmetric KL discrepancy vs Series Association.",
        "subModules": [
          "Learned Scale sigma(x)",
          "Adjacent Gaussian Kernel",
          "Prior-Series KL Diff"
        ],
        "tensorPatterns": [
          "sigma_projection",
          "prior_association"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "defaultRepeatCount": 3,
        "edgesFrom": [
          "anom_in"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "anom_head",
        "label": "Reconstruction Error x Minimax Association Discrepancy Score Head",
        "badge": "ANOMALY SCORE HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, T_win]",
        "formula": "AnomalyScore_t = Softmax(-Disc_t) * ||x_t - x_hat_t||_2^2",
        "summary": "Combines point-wise reconstruction L2 residual with inverted association discrepancy so subtle structural faults trigger crisp alarms.",
        "subModules": [
          "Linear Reconstruction",
          "Discrepancy Amplification",
          "Per-Timestep Fault Score"
        ],
        "tensorPatterns": [
          "projection"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "anom_series",
          "anom_prior"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "time_series.event_point_process",
    "domainFamily": "time_series",
    "title": "Irregular-Time Neural Hawkes Point Process (THP / Neural Hawkes)",
    "priority": "P4",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.next_event_prediction"
    ],
    "taskHeads": [
      "head.forecast_distribution",
      "head.survival_hazard"
    ],
    "modelTypes": [
      "neural_hawkes",
      "transformer_hawkes"
    ],
    "architectures": [
      "TransformerHawkesModel",
      "NeuralHawkesModel"
    ],
    "tensorPatterns": [
      "intensity",
      "event_emb",
      "decay"
    ],
    "pipelineTags": [
      "tabular-classification"
    ],
    "repoKeywords": [
      "hawkes",
      "point-process"
    ],
    "stages": [
      {
        "id": "tpp_in",
        "label": "Discrete Event Mark Type k + Continuous Inter-Arrival Time Emb",
        "badge": "EVENT + TIME EMB",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, N_events, D]",
        "formula": "E_i = TypeEmbed(k_i) + Sinusoid(t_i)",
        "summary": "Pairs asynchronous categorical event labels (trades, clicks, earthquakes) with continuous floating-point occurrence timestamps.",
        "subModules": [
          "Event Type Lookup",
          "Continuous-Time Sine Enc",
          "Inter-Arrival Delta_t"
        ],
        "tensorPatterns": [
          "event_emb",
          "temporal_enc"
        ],
        "previewKind": "causal",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "tpp_attn",
        "label": "Causal Marked-Event History Attention / Continuous LSTM (THP / NHP)",
        "badge": "EVENT HISTORY ATTN",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_events, D]",
        "formula": "h_i = CausalTransformer(E_{<=i}) [or ExpDecayLSTM(t - t_i)]",
        "summary": "Models causal history influence across irregularly spaced timestamps without quantizing time into wasteful empty bins.",
        "subModules": [
          "Causal Irregular Mask",
          "Time-Gap Decay Gate",
          "Event Self-Attention"
        ],
        "tensorPatterns": [
          "encoder\\.layer_stack"
        ],
        "previewKind": "causal",
        "repeatCountKey": "n_layers",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "tpp_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "tpp_decay",
        "label": "Inter-Event Continuous Intensity Evolution Trajectory",
        "badge": "INTENSITY FLOW",
        "opKind": "ssm",
        "componentKind": "ssm_scan",
        "shapeExpr": "[B, N_events, K_types]",
        "formula": "h(t) = h_{bar} + (h_i - h_{bar}) * exp(-delta_i * (t - t_i))",
        "summary": "Evolves conditional event excitation/inhibition smoothly over open intervals (t_i, t_{i+1}) between observed events.",
        "subModules": [
          "Excitation Jump at t_i",
          "Exponential Hazard Decay",
          "Continuous Base Drift"
        ],
        "tensorPatterns": [
          "decay",
          "intensity_net"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "tpp_attn"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "tpp_int",
        "label": "Multi-Type Conditional Intensity lambda_k(t) & Next-Time Head",
        "badge": "HAZARD RATE HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_types+1]",
        "formula": "lambda_k(t) = Softplus(alpha_k * (t - t_i) + w_k^T * h_i + b_k)",
        "summary": "Outputs exact hazard rates lambda_k(t) per event category and expected next occurrence timestamp & mark probabilities.",
        "subModules": [
          "Softplus Intensity Rate",
          "Next Event Mark Logits",
          "Expected Wait Time"
        ],
        "tensorPatterns": [
          "type_linear",
          "intensity_layer"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "tpp_decay"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "time_series.spatiotemporal_graph",
    "domainFamily": "time_series",
    "title": "Spatio-Temporal Graph Forecaster (STGCN / GraphWaveNet / DCRNN)",
    "priority": "P4",
    "status": "declarative_preview",
    "taskHeads": [
      "head.forecast_point"
    ],
    "modelTypes": [
      "dcrnn",
      "stgcn",
      "graph_wavenet",
      "gman"
    ],
    "architectures": [
      "STGCNModel",
      "GraphWaveNetModel",
      "DCRNNModel"
    ],
    "tensorPatterns": [
      "gconv",
      "adaptive_adj",
      "tconv",
      "dconv"
    ],
    "pipelineTags": [
      "time-series-forecasting"
    ],
    "repoKeywords": [
      "stgcn",
      "graph-wavenet",
      "dcrnn",
      "gman"
    ],
    "stages": [
      {
        "id": "stgnn_in",
        "label": "Multi-Node Sensor Window & Adaptive Topology Embedding Stem",
        "badge": "SENSOR GRAPH STEM",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, N_nodes, T, D]",
        "formula": "H_0, A_adp = Lift(X_{nodes, t}), Softmax(ReLU(E_1 @ E_2^T))",
        "summary": "Encodes traffic, weather, or power-grid sensor series across N spatial nodes plus an optional end-to-end learned adaptive adjacency.",
        "subModules": [
          "Node Series Lift",
          "Spatial Adj A_adp",
          "Dynamic Lag Stem"
        ],
        "tensorPatterns": [
          "start_conv",
          "nodevec1",
          "nodevec2"
        ],
        "previewKind": "causal",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "stgnn_temp",
        "label": "Gated Temporal Conv1d / Causal Attention Along Node Time Axes",
        "badge": "TEMPORAL CONV",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, N_nodes, T, D]",
        "formula": "H_t = tanh(FilterConv(H)) * sigmoid(GateConv(H))",
        "summary": "Extracts short- and medium-horizon rhythms independently along each spatial sensor timeline via dilated gated temporal convolutions.",
        "subModules": [
          "Dilated Tanh Filter",
          "Sigmoid Temporal Gate",
          "Node Timeline Skip"
        ],
        "tensorPatterns": [
          "filter_convs",
          "gate_convs"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "stgnn_in"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "stgnn_graph",
        "label": "K-Hop Diffusion / Bidirectional Graph Convolution Layer",
        "badge": "DIFFUSION GRAPH MP",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[B, N_nodes, T, D]",
        "formula": "H_st = Sum_{k=0..K} (P_f^k H_t W_{f,k} + P_b^k H_t W_{b,k} + A_adp^k H_t W_{a,k})",
        "summary": "Propagates shockwaves, congestion, or power surges forward and backward along graph edges across all N nodes simultaneously.",
        "subModules": [
          "Forward/Backward Transition",
          "K-Hop Diffusion Mix",
          "ST-Residual Norm"
        ],
        "tensorPatterns": [
          "gconv"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "stgnn_temp"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "stgnn_head",
        "label": "Node-Wise Multi-Horizon Forecast Readout Head",
        "badge": "NODE FORECAST HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_nodes, T_pred]",
        "formula": "Y_hat = EndConv_2(ReLU(EndConv_1(SumSkips(H_st))))",
        "summary": "Aggregates spatiotemporal skip channels into horizon predictions individually calibrated for every node on the graph.",
        "subModules": [
          "Multi-Scale Skip Sum",
          "1x1 ReLU Conv Stack",
          "Per-Node Horizon Out"
        ],
        "tensorPatterns": [
          "end_conv_1",
          "end_conv_2"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "stgnn_graph"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  }
] as SubfamilyCatalogEntry[]
