import type { SubfamilyCatalogEntry } from '../../../engine/domains/types'

export const SUBFAMILIES = [
  {
    "id": "tabular.feature_token_transformer",
    "domainFamily": "tabular",
    "title": "Feature-Token Column Transformer (FT-Transformer / TabTransformer / SAINT)",
    "priority": "P4",
    "status": "declarative_preview",
    "taskHeads": [
      "head.sequence_classification",
      "head.anomaly_score"
    ],
    "modelTypes": [
      "ft_transformer",
      "tabtransformer",
      "saint"
    ],
    "architectures": [
      "FTTransformerModel",
      "TabTransformerModel",
      "SAINTModel"
    ],
    "tensorPatterns": [
      "feature_tokenizer",
      "num_tokenizer",
      "cat_tokenizer",
      "cls_token"
    ],
    "pipelineTags": [
      "tabular-classification",
      "tabular-regression"
    ],
    "repoKeywords": [
      "ft-transformer",
      "tabtransformer",
      "saint"
    ],
    "stages": [
      {
        "id": "ft_tok",
        "label": "FeatureTokenizer (W_j * x_j + b_j Numerical + Cat Table) + [CLS]",
        "badge": "COLUMN TOKENIZER",
        "opKind": "tabular",
        "componentKind": "tabular_attn",
        "shapeExpr": "[B, N_cols+1, D]",
        "formula": "T_0 = [CLS ; Linear_num(x_num) ; Emb_cat(x_cat)] [Every column -> D vector]",
        "summary": "Turns heterogeneous scalar numbers and categorical columns into uniform D-dimensional tokens prepended by [CLS].",
        "subModules": [
          "Periodic / Linear Num Proj",
          "Categorical Lookup",
          "[CLS] Summary Slot"
        ],
        "tensorPatterns": [
          "feature_tokenizer"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "width D_enc"
      },
      {
        "id": "ft_attn",
        "label": "Pre-Norm Feature-Interaction Transformer Stack (FT-Transformer / SAINT)",
        "badge": "FEATURE INTERACT",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_cols+1, D]",
        "formula": "H = Transformer_L(T_0) [Self-Attn across feature columns + GEGLU FFN]",
        "summary": "Discovers higher-order nonlinear cross-column interactions dynamically via multi-head self-attention.",
        "subModules": [
          "Cross-Column MHSA",
          "GEGLU Tabular FFN",
          "Optional Row Mix (SAINT)"
        ],
        "tensorPatterns": [
          "transformer\\.blocks"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "n_blocks",
        "defaultRepeatCount": 3,
        "edgesFrom": [
          "ft_tok"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "ft_head",
        "label": "Calibrated Tabular [CLS] ReLU + LayerNorm Prediction Head",
        "badge": "CLS TABULAR HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, C_or_1]",
        "formula": "y_hat = Linear(ReLU(LayerNorm(H[:, 0])))",
        "summary": "Extracts the aggregated [CLS] row representation for classification, regression, or calibrated risk scoring.",
        "subModules": [
          "[CLS] LayerNorm Pool",
          "ReLU Calibration Proj",
          "Target Prediction"
        ],
        "tensorPatterns": [
          "head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "ft_attn"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "tabular_net(cols * d + L * block)"
  },
  {
    "id": "tabular.row_column_pfn",
    "domainFamily": "tabular",
    "title": "In-Context Prior-Fitted Tabular Network (TabPFN / TabPFN-v2 / TabICL)",
    "priority": "P4",
    "status": "declarative_preview",
    "compatibilityAliases": [
      "science.tabular_icl_pfn"
    ],
    "taskHeads": [
      "head.sequence_classification"
    ],
    "modelTypes": [
      "tabpfn",
      "tabpfn_v2",
      "tabicl",
      "tabfm"
    ],
    "architectures": [
      "TabPFNModel",
      "TabICLModel"
    ],
    "configKeys": [
      "num_features",
      "max_num_classes",
      "n_cat_features",
      "n_num_features"
    ],
    "tensorPatterns": [
      "y_encoder",
      "transformer_encoder",
      "decoder_dict"
    ],
    "pipelineTags": [
      "tabular-classification",
      "tabular-regression"
    ],
    "repoKeywords": [
      "tabpfn",
      "tabicl",
      "tabfm"
    ],
    "stages": [
      {
        "id": "tab_tok",
        "label": "In-Context Train Support Set (X_tr, y_tr) + Query Table Row Stem",
        "badge": "IN-CONTEXT TABLE",
        "opKind": "tabular",
        "componentKind": "tabular_attn",
        "shapeExpr": "[B_tables, N_rows, N_cols, D]",
        "formula": "E = QuantileScale_Normalize([X_train + LabelEmb(y_train) ; X_test])",
        "summary": "Packs entire tabular datasets—both labeled support rows and unlabeled test queries—into a single 2D prompt tensor.",
        "subModules": [
          "Column Permutation Norm",
          "Support Label Embed",
          "Query Mask Row"
        ],
        "tensorPatterns": [
          "encoder",
          "y_encoder"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "width D_enc"
      },
      {
        "id": "tab_col",
        "label": "Row-Wise Within-Row Feature Attention Layer (Column Mixing)",
        "badge": "WITHIN-ROW ATTN",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_rows, N_cols, D]",
        "formula": "H_c = FeatureAttn(H; axis=columns)",
        "summary": "Computes cross-feature interactions independently inside each table row so arbitrary column orders stay permutation-invariant.",
        "subModules": [
          "Column Pairwise QKV",
          "Feature Normalization",
          "Row Residual"
        ],
        "tensorPatterns": [
          "col_attn"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "tab_tok"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "tab_row",
        "label": "Asymmetric Support -> Query Cross-Row In-Context Attention (TabPFN)",
        "badge": "SUPPORT -> QUERY ATTN",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, N_test, D]",
        "formula": "H_r = Attention(Q=QueryRows, K_V=LabeledSupportRows)",
        "summary": "Matches test query rows against support examples via causal support-to-query masks—solving classification/regression in 1 forward pass with ZERO gradient updates.",
        "subModules": [
          "Support Key-Value Bank",
          "Query Cross-Row Lookup",
          "Bayesian PFN Posterior"
        ],
        "tensorPatterns": [
          "row_attn",
          "transformer_encoder"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "tab_col"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "tab_head",
        "label": "Zero-Shot Posterior Predictive Distribution (PPD) Classifier Head",
        "badge": "BAYESIAN PPD HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B_test, C_classes]",
        "formula": "P(y_test | x_test, D_train) = Softmax(BarDistribution_or_ClsHead(H_r))",
        "summary": "Outputs approximated Bayesian posterior predictive class logits or piecewise-constant BarDistribution densities immediately.",
        "subModules": [
          "Posterior Density Bins",
          "Softmax Calibration",
          "Zero-Shot PFN Readout"
        ],
        "tensorPatterns": [
          "decoder"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "tab_row"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "libraryNames": [
      "tabpfn"
    ],
    "paramFormula": "tabular_net(cols * d + L * block)"
  },
  {
    "id": "tabular.residual_mlp",
    "domainFamily": "tabular",
    "title": "Periodic-Embedding Tabular ResNet (TabResNet / MLP-PLR)",
    "priority": "P4",
    "status": "declarative_preview",
    "taskHeads": [
      "head.sequence_classification"
    ],
    "modelTypes": [
      "tabular_resnet",
      "mlp_plr"
    ],
    "architectures": [
      "TabularResNetModel",
      "MLPPLRModel"
    ],
    "tensorPatterns": [
      "periodic_embeddings",
      "plr",
      "blocks\\.0\\.linear"
    ],
    "pipelineTags": [
      "tabular-classification",
      "tabular-regression"
    ],
    "repoKeywords": [
      "mlp-plr",
      "tab-resnet"
    ],
    "stages": [
      {
        "id": "tr_plr",
        "label": "Periodic Random-Fourier / Piecewise-Linear Scalar Encoding (PLR)",
        "badge": "PLR / RFF STEM",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, N_num, D_plr]",
        "formula": "PLR(x) = Linear_ReLU([sin(2*pi*c*x), cos(2*pi*c*x)])",
        "summary": "Transforms brittle 1D numerical scalars into smooth multi-frequency periodic waves (PLR), eliminating spectral bias cleanly for tabular MLPs.",
        "subModules": [
          "Multi-Freq Sin/Cos Basis",
          "Piecewise Linear Quantiles",
          "Concat Categorical Emb"
        ],
        "tensorPatterns": [
          "num_embeddings",
          "plr"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "tr_tab",
        "label": "Feature-Aligned Normalization & Pre-Head Width Projection",
        "badge": "TABULAR NORM PROJ",
        "opKind": "tabular",
        "componentKind": "tabular_attn",
        "shapeExpr": "[B, D]",
        "formula": "H_0 = Linear(Flatten(PLR(x_num), Emb(x_cat)))",
        "summary": "Flattens enriched numerical + categorical feature vectors into width D with pre-activation stabilization.",
        "subModules": [
          "Flatten Rich Features",
          "Input Linear Mix",
          "Batch/LayerNorm"
        ],
        "tensorPatterns": [
          "input_layer"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "tr_plr"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "tr_res",
        "label": "Tabular Residual Block Cascade (BN -> Linear -> ReLU -> Drop -> Linear + Skip)",
        "badge": "TABRESNET STACK",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, D]",
        "formula": "H_{l+1} = H_l + Dropout(Linear(ReLU(BatchNorm(Linear(H_l)))))",
        "summary": "Deepens classical MLPs robustly with residual skip connections, BatchNorm/LayerNorm calibration, and dropout.",
        "subModules": [
          "Pre-Norm Linear Block",
          "Dropout Regularization",
          "Identity Residual Highway"
        ],
        "tensorPatterns": [
          "blocks"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "n_blocks",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "tr_tab"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "tr_head",
        "label": "Normalized Final Linear Risk / Regression Output Head",
        "badge": "TABULAR LINEAR OUT",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_out]",
        "formula": "y_hat = Linear(ReLU(Norm(H_L)))",
        "summary": "Produces fast calibrated binary/multi-class predictions outperforming naive MLPs across Kaggle-style benchmarks.",
        "subModules": [
          "Final Norm & Act",
          "Linear Head",
          "Calibrated Probability"
        ],
        "tensorPatterns": [
          "head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "tr_res"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "tabular_net(cols * d + L * block)"
  },
  {
    "id": "tabular.sparse_attentive_decision",
    "domainFamily": "tabular",
    "title": "Sequential Sparsemax Feature Selector (TabNet)",
    "priority": "P4",
    "status": "declarative_preview",
    "taskHeads": [
      "head.sequence_classification",
      "head.anomaly_score"
    ],
    "modelTypes": [
      "tabnet"
    ],
    "architectures": [
      "TabNetModel",
      "TabNetForClassifier"
    ],
    "tensorPatterns": [
      "attentive_transformer",
      "feature_transformer",
      "sparsemax"
    ],
    "pipelineTags": [
      "tabular-classification",
      "tabular-regression"
    ],
    "repoKeywords": [
      "tabnet"
    ],
    "stages": [
      {
        "id": "tn_in",
        "label": "Batch Ghost Normalization & Initial Split Transformer Stem",
        "badge": "GHOST NORM + STEM",
        "opKind": "tabular",
        "componentKind": "tabular_attn",
        "shapeExpr": "[B, D_feat]",
        "formula": "F_0 = GhostBatchNorm(InputFeatures)",
        "summary": "Applies virtual-batch Ghost BatchNorm across numerical & embedded columns to stabilize multi-step sparse feature selection.",
        "subModules": [
          "Numeric Feature Input",
          "Ghost BatchNorm",
          "Initial Split Chunk"
        ],
        "tensorPatterns": [
          "initial_splitter"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "width D_enc"
      },
      {
        "id": "tn_mask",
        "label": "Attentive Transformer + Prior Scales -> Sparsemax Feature Mask M[i]",
        "badge": "SPARSEMAX SELECTOR",
        "opKind": "moe",
        "componentKind": "moe_router",
        "shapeExpr": "[B, D_feat]",
        "formula": "M[i] = Sparsemax(P[i-1] * FC_BN(a[i-1])); P[i] = P[i-1] * (gamma - M[i])",
        "summary": "Generates sparse instance-specific feature masks (exact zeros!) forcing each step to inspect distinct informative columns tracked by prior gamma.",
        "subModules": [
          "Prior Complementary Scale",
          "Sparsemax Zero Sparsity",
          "Per-Row Mask Visualize"
        ],
        "tensorPatterns": [
          "feat_transformers",
          "att_transformers"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "n_steps",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "tn_in"
        ],
        "dimExpr": "N_experts experts (top-K_active), D_enc"
      },
      {
        "id": "tn_step",
        "label": "Shared + Step-Specific GLU Feature Transformer Decision Step",
        "badge": "DECISION STEP GLU",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_d + N_a]",
        "formula": "d_out[i], a[i] = Split(GLU_Blocks(M[i] * x))",
        "summary": "Processes only masked active columns through shared + step-specific Gated Linear Units, outputting decision vector d_out[i] and next-step cue a[i].",
        "subModules": [
          "Shared TabNet GLU",
          "Step-Specific Decision MLP",
          "ReLU Contribution Pool"
        ],
        "tensorPatterns": [
          "steps"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "tn_mask"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "tn_head",
        "label": "Stepwise Aggregated Decision Logits & Feature Attribution Head",
        "badge": "ATTRIBUTION + HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_out]",
        "formula": "y_hat = Linear(Sum_{i=1..N} ReLU(d_out[i])); MaskAgg = Sum_i eta_i M[i]",
        "summary": "Outputs accurate predictions alongside exact row-level feature importance heatmaps verifying which columns drove each decision.",
        "subModules": [
          "Decision Step Sum",
          "Global + Row Attributions",
          "Sparse Tabular Pred"
        ],
        "tensorPatterns": [
          "final_mapping"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "tn_step"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "tabular_net(cols * d + L * block)"
  },
  {
    "id": "tabular.deep_factorization",
    "domainFamily": "tabular",
    "title": "Higher-Order Factorization Machine + Deep MLP (DeepFM / xDeepFM / AutoInt)",
    "priority": "P4",
    "status": "declarative_preview",
    "taskHeads": [
      "head.cross_encoder_score"
    ],
    "modelTypes": [
      "deepfm",
      "xdeepfm",
      "autoint"
    ],
    "architectures": [
      "DeepFMModel",
      "XDeepFMModel",
      "AutoIntModel"
    ],
    "tensorPatterns": [
      "fm_1st",
      "cin_layer",
      "dnn"
    ],
    "pipelineTags": [
      "tabular-classification"
    ],
    "repoKeywords": [
      "deepfm",
      "xdeepfm",
      "autoint"
    ],
    "stages": [
      {
        "id": "dfm_emb",
        "label": "Multi-Field Sparse Categorical + Binned Feature Embedding Table",
        "badge": "FIELD EMBED TABLE",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, M_fields, D_emb]",
        "formula": "E = Lookup_Field(x_sparse) [Each feature field gets same k-dim vector]",
        "summary": "Maps sparse high-cardinality one-hot IDs (user_id, zip, merchant) and numeric buckets into identical k-dimensional vectors.",
        "subModules": [
          "Sparse ID Hashing",
          "Dense Field Projection",
          "Shared Linear Logit W_1*x"
        ],
        "tensorPatterns": [
          "embedding",
          "first_order"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "dfm_fm",
        "label": "Explicit Order-2 Factorization Machine / CIN Inner-Product Branch",
        "badge": "O(NK) FM / CIN CROSS",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, D_cross]",
        "formula": "y_FM = 0.5 * sum_{f=1..k} [(sum_i e_{i,f})^2 - sum_i e_{i,f}^2] [O(Mk) exact pairs!]",
        "summary": "Evaluates ALL pairwise cross-feature dot products in linear time via algebraic square-of-sums identity (or CIN / Multi-Head AutoInt).",
        "subModules": [
          "Exact O(Mk) Pairwise Dot",
          "CIN / AutoInt Interaction",
          "Order-1 Linear Add"
        ],
        "tensorPatterns": [
          "fm",
          "cin",
          "autoint"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "dfm_emb"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "dfm_dnn",
        "label": "Implicit Higher-Order Deep MLP Branch (Shared Embeddings)",
        "badge": "DEEP MLP BRANCH",
        "opKind": "tabular",
        "componentKind": "tabular_attn",
        "shapeExpr": "[B, D_dnn]",
        "formula": "h_DNN = MLP_BN_ReLU(Flatten(E)) [Reuses exact same embeddings E]",
        "summary": "Captures complex higher-order 3-way, 4-way non-linear patterns using shared feature embeddings with zero feature-engineering labor.",
        "subModules": [
          "Shared Embed Flatten",
          "BN + ReLU + Dropout",
          "Higher-Order Deep Mix"
        ],
        "tensorPatterns": [
          "dnn"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "defaultRepeatCount": 3,
        "edgesFrom": [
          "dfm_emb"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "dfm_out",
        "label": "Combined Order-1 + Pairwise-FM + Deep Logit Head",
        "badge": "WIDE + FM + DEEP",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, 1]",
        "formula": "P(click) = sigmoid(w^T x + y_FM + w_dnn^T h_DNN)",
        "summary": "Sums memorization (linear + explicit pairwise crosses) cleanly with deep generalization for high-throughput CTR & tabular scoring.",
        "subModules": [
          "Wide + Cross Sum",
          "Deep Logit Calibration",
          "Calibrated CTR Sigmoid"
        ],
        "tensorPatterns": [
          "linear_head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "dfm_fm",
          "dfm_dnn"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "tabular_net(cols * d + L * block)"
  },
  {
    "id": "tabular.differentiable_tree",
    "domainFamily": "tabular",
    "title": "Neural Oblivious Decision Ensembles (NODE)",
    "priority": "P4",
    "status": "declarative_preview",
    "taskHeads": [
      "head.sequence_classification"
    ],
    "modelTypes": [
      "node_tabular"
    ],
    "architectures": [
      "NODEModel"
    ],
    "tensorPatterns": [
      "feature_selection_logits",
      "entmax",
      "response"
    ],
    "pipelineTags": [
      "tabular-classification",
      "tabular-regression"
    ],
    "repoKeywords": [
      "node-tabular",
      "oblivious-tree"
    ],
    "stages": [
      {
        "id": "node_in",
        "label": "Dense Numerical + Normalized Tabular Feature Vector Stem",
        "badge": "TABULAR INPUT NORM",
        "opKind": "tabular",
        "componentKind": "tabular_attn",
        "shapeExpr": "[B, D_feat]",
        "formula": "x_norm = QuantileTransform(x_raw) [Prepped for soft split margin]",
        "summary": "Prepares continuous columns with robust quantile scaling so smooth split thresholds span sharp boundaries reliably.",
        "subModules": [
          "Quantile Input Norm",
          "Learned Feat Scale",
          "Feature Selection Prep"
        ],
        "tensorPatterns": [
          "input_norm"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "width D_enc"
      },
      {
        "id": "node_trees",
        "label": "Differentiable Entmax Oblivious Decision Tree Layer Stack (NODE)",
        "badge": "OBLIVIOUS TREE ENSEMBLE",
        "opKind": "tree",
        "componentKind": "tabular_tree",
        "shapeExpr": "[B, N_trees, 2^D_depth]",
        "formula": "c_d(x) = Entmax15([ (f_{j,d}(x) - b_{j,d}) / tau_{j,d}, 0 ]) -> OuterTensorProd_{d=1..D}",
        "summary": "Replaces hard step comparisons with smooth Entmax15 soft choice weights across shared level splits (oblivious trees), backpropagating gradients end-to-end.",
        "subModules": [
          "Entmax15 Soft Splits",
          "Learned Choice Feature f_j",
          "Oblivious Kronecker Tree"
        ],
        "tensorPatterns": [
          "layer",
          "feature_selection_logits",
          "feature_thresholds",
          "log_temperatures"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "node_in"
        ],
        "dimExpr": "n_estimators trees, depth<=6"
      },
      {
        "id": "node_dense",
        "label": "DenseNet Multi-Layer Tree Concatenation Highway",
        "badge": "DENSENET TREE CAT",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, L_layers * D_tree]",
        "formula": "H_{l+1} = Concat(H_l, TreeResponses_l(H_l))",
        "summary": "Passes raw features alongside earlier tree layer leaf vectors straight into subsequent differentiable oblivious forest blocks.",
        "subModules": [
          "Hierarchical Tree Stack",
          "Dense Skip Concat",
          "Multi-Tree Reweighting"
        ],
        "tensorPatterns": [
          "dense_block"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "node_trees"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "node_out",
        "label": "Leaf Response Tensor Readout & Multi-Tree Averaging Head",
        "badge": "LEAF ENSEMBLE OUT",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_out]",
        "formula": "y_hat = Mean_{trees, layers}(Sum_{leaf} Weight(leaf | x) * Response_{leaf})",
        "summary": "Averages expected response weights across all differentiable oblivious trees for tabular accuracy matching GBDTs with neural differentiability.",
        "subModules": [
          "Expected Leaf Sum",
          "Layer Mean Ensemble",
          "End-to-End Neural GBDT"
        ],
        "tensorPatterns": [
          "response_weights"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "node_dense"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "tabular_tree(n_estimators * 128)"
  },
  {
    "id": "tabular.self_supervised_pretraining",
    "domainFamily": "tabular",
    "title": "Self-Supervised Masked / Contrastive Tabular Pretrainer (VIME / SCARF)",
    "priority": "P4",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.masked_reconstruction",
      "objective.contrastive_alignment"
    ],
    "modelTypes": [
      "vime",
      "scarf"
    ],
    "architectures": [
      "VIMEModel",
      "SCARFModel"
    ],
    "tensorPatterns": [
      "mask_estimator",
      "feature_estimator",
      "corruptor"
    ],
    "pipelineTags": [
      "tabular-classification"
    ],
    "repoKeywords": [
      "vime",
      "scarf",
      "tabular-ssl"
    ],
    "stages": [
      {
        "id": "tssl_corrupt",
        "label": "Marginal Value Swap Corruption + Binary Mask Generator (VIME/SCARF)",
        "badge": "SWAP / MASK CORRUPT",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, D_feat], [B, D_feat]",
        "formula": "x_tilde, m = MarginalColumnSwap(x, p_mask) [Replaces cell from empirical col dist]",
        "summary": "Generates realistic corrupted tabular rows by resampling masked columns from each feature empirical marginal distribution rather than invalid zeros.",
        "subModules": [
          "Random Column Mask m",
          "Empirical Marginal Draw",
          "Anchor vs Corrupt View"
        ],
        "tensorPatterns": [
          "mask_gen"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "tssl_enc",
        "label": "Shared Pretrained Tabular Encoder Backbone (MLP / FT-Trans)",
        "badge": "TABULAR SSL ENC",
        "opKind": "tabular",
        "componentKind": "tabular_attn",
        "shapeExpr": "[B, D_enc]",
        "formula": "h_clean, h_corr = Encoder(x), Encoder(x_tilde)",
        "summary": "Maps both clean rows and corrupted rows into a shared representation space encoding cross-column domain invariants.",
        "subModules": [
          "Shared Feature Stem",
          "Column Interaction Mix",
          "Projection Projector"
        ],
        "tensorPatterns": [
          "encoder"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "tssl_corrupt"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "tssl_proj",
        "label": "L2 Projection Head for Contrastive SimCLR / SCARF View Alignment",
        "badge": "CONTRASTIVE PROJ",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, D_proj]",
        "formula": "z_1, z_2 = L2Norm(ProjMLP(h_clean)), L2Norm(ProjMLP(h_corr))",
        "summary": "Aligns representations of identical rows before and after feature corruption via InfoNCE contrastive similarity.",
        "subModules": [
          "Non-Linear Proj Head",
          "InfoNCE Positive Pair",
          "Invariant Manifold"
        ],
        "tensorPatterns": [
          "pretraining_head"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "tssl_enc"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "tssl_dual",
        "label": "Dual Mask-Vector + Feature-Impute + Fine-Tune Task Head",
        "badge": "MASK + RECON HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, 2*D_feat]",
        "formula": "m_hat = MaskHead(h_corr); x_hat = FeatureHead(h_corr) [or FineTuneCls(h_clean)]",
        "summary": "Pretrains on massive unlabeled tables by predicting which columns were swapped and their true values before fine-tuning with tiny label budgets.",
        "subModules": [
          "Corrupted Column Detector",
          "Marginal Value Impute",
          "Few-Label Downstream"
        ],
        "tensorPatterns": [
          "mask_estimator",
          "feature_estimator"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "tssl_proj"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "tabular_net(cols * d + L * block)"
  },
  {
    "id": "tabular.generative_synthesis",
    "domainFamily": "tabular",
    "title": "Mixed-Type Tabular Data Generator (CTGAN / TVAE / TabDDPM)",
    "priority": "P4",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.gan",
      "generative.vae",
      "generative.diffusion_score"
    ],
    "modelTypes": [
      "ctgan",
      "tvae",
      "tabddpm"
    ],
    "architectures": [
      "CTGANModel",
      "TVAEModel",
      "TabDDPMModel"
    ],
    "tensorPatterns": [
      "vgm_transform",
      "generator",
      "discriminator",
      "cat_diffusion"
    ],
    "pipelineTags": [
      "tabular-regression"
    ],
    "repoKeywords": [
      "ctgan",
      "tvae",
      "tabddpm",
      "synthetic-data"
    ],
    "stages": [
      {
        "id": "tsyn_vgm",
        "label": "Mode-Specific Variational Gaussian Mixture + Conditional Mask Vector",
        "badge": "VGM COLUMN NORM",
        "opKind": "tabular",
        "componentKind": "tabular_attn",
        "shapeExpr": "[B, D_enc_cols]",
        "formula": "alpha_i, beta_i = ModeSpecificVGM(x_num) + OneHot(x_cat) + CondVec",
        "summary": "Represents skewed multimodal continuous columns cleanly using Gaussian Mixture mode assignments beta_i + within-mode normalized offsets alpha_i.",
        "subModules": [
          "VGM Multi-Mode Scalar",
          "Gumbel Discrete Categories",
          "Training-by-Sampling Cond"
        ],
        "tensorPatterns": [
          "transformer",
          "cond_generator"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "width D_enc"
      },
      {
        "id": "tsyn_time",
        "label": "Conditional Diffusion Schedule (TabDDPM) or Generator Z Latent",
        "badge": "SYNTH TIME / NOISE",
        "opKind": "embed",
        "componentKind": "timestep_schedule",
        "shapeExpr": "[B, D_z]",
        "formula": "z_or_t = Concat(NoiseZ, CondVec) [or Multinomial+Gaussian Diffusion t]",
        "summary": "Pairs noise prior vectors or joint Gaussian-numerical + Multinomial-categorical diffusion steps with conditional column constraints.",
        "subModules": [
          "Gaussian Noise (Num)",
          "Multinomial Prob (Cat)",
          "Target Column Cond"
        ],
        "tensorPatterns": [
          "time_embed"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "tsyn_gen",
        "label": "Hybrid Conditional TabDDPM Denoiser / CTGAN Residual Generator",
        "badge": "TABULAR SYNTH NET",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, D_h]",
        "formula": "H = ResMLP_Cond([x_t_num, log_p_cat], t_emb, cond_vec)",
        "summary": "Synthesizes joint tabular correlations satisfying rare categorical combinations and exact multimodal numerical distributions.",
        "subModules": [
          "ResMLP / SiLU Synth",
          "Conditional Concat",
          "Critic / PacGAN Stability"
        ],
        "tensorPatterns": [
          "mlp",
          "generator",
          "denoise_fn"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "tsyn_vgm",
          "tsyn_time"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "tsyn_inv",
        "label": "Inverse VGM Transform -> Privacy-Preserving Synthetic CSV Output",
        "badge": "SYNTHETIC TABLE OUT",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B_synth, N_cols]",
        "formula": "x_synth_num = mu_k + 4*sigma_k * alpha_hat; x_synth_cat = GumbelArgmax(p_cat)",
        "summary": "Inverts Gaussian mixture modes and categorical probabilities cleanly back into realistic synthetic CSV rows.",
        "subModules": [
          "Mode-Selected Denorm",
          "Categorical Sample",
          "Privacy-Safe Table Gen"
        ],
        "tensorPatterns": [
          "output_layer"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "tsyn_gen"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "tabular_net(cols * d + L * block)"
  }
] as SubfamilyCatalogEntry[]
