import type { SubfamilyCatalogEntry } from '../../../engine/domains/types'

export const SUBFAMILIES = [
  {
    "id": "recommendation.two_tower_retrieval",
    "domainFamily": "recommendation",
    "title": "Symmetric Dual-Tower ANN Retrieval (YouTube DNN / Two-Tower)",
    "priority": "P4",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.contrastive_alignment"
    ],
    "taskHeads": [
      "head.link_prediction"
    ],
    "modelTypes": [
      "two_tower_rec",
      "youtube_dnn"
    ],
    "architectures": [
      "TwoTowerRetrievalModel",
      "YouTubeDNNModel"
    ],
    "configKeys": [
      "user_embedding_dim",
      "item_embedding_dim"
    ],
    "tensorPatterns": [
      "user_tower",
      "item_tower",
      "user_emb",
      "item_emb"
    ],
    "repoKeywords": [
      "two-tower",
      "youtube-dnn",
      "retrieval"
    ],
    "stages": [
      {
        "id": "rec_user",
        "label": "User Tower: Demographics + Sequential History + Context Features MLP",
        "badge": "USER TOWER (QUERY)",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, D_emb]",
        "formula": "u_emb = L2Norm(UserMLP([UserID, HistoryAvg, Device, TimeOfDay]))",
        "summary": "Encodes rich user profile, long-term interaction poolings, and session context completely independently from any candidate item.",
        "subModules": [
          "User Profile Hash Emb",
          "History Sum/Mean Pool",
          "User L2 Hypersphere"
        ],
        "tensorPatterns": [
          "user_tower",
          "query_model"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "rec_item",
        "label": "Item Tower: Item ID + Category + Text/Visual Content Encoder MLP",
        "badge": "ITEM TOWER (CORPUS)",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[N_items, D_emb]",
        "formula": "v_emb = L2Norm(ItemMLP([ItemID, Brand, Price, TextVisualEmbed]))",
        "summary": "Computes offline indexable item vectors across millions/billions of catalog items without seeing the querying user.",
        "subModules": [
          "Catalog ID + Attributes",
          "Text/Image Content Proj",
          "Offline ANN Precompute"
        ],
        "tensorPatterns": [
          "item_tower",
          "candidate_model"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "rec_ann",
        "label": "Streaming In-Batch Negative / LogQ Temperature Similarity Matrix",
        "badge": "IN-BATCH CONTRAST",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B_u, B_i]",
        "formula": "S = (u_emb @ v_emb^T) / tau - log(P_item_freq) [Sampling Bias Corrected]",
        "summary": "Scores user-item alignment with LogQ popularity bias correction so niche long-tail items stay properly calibrated.",
        "subModules": [
          "All-Pairs Cosine Dot",
          "LogQ Frequency Debias",
          "Softmax InfoNCE Loss"
        ],
        "tensorPatterns": [
          "temperature"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "rec_user",
          "rec_item"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "rec_score",
        "label": "Sub-Millisecond HNSW / FAISS / ScaNN Top-K Candidate Retrieval Head",
        "badge": "ANN TOP-K RETRIEVE",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_top=500]",
        "formula": "TopK_Items = FAISS_or_ScaNN_Index.search(u_emb, k=500)",
        "summary": "Retrieves top K relevant candidates from billion-scale corpora in < 5ms via dot-product Approximate Nearest Neighbor indexes.",
        "subModules": [
          "Quantized PQ / HNSW Lookup",
          "Top-500 Candidate Set",
          "Stage-1 Funnel Hand-off"
        ],
        "tensorPatterns": [
          "retrieval_head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "rec_ann"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "recsys_tower(embed + L * 3 * d^2)"
  },
  {
    "id": "recommendation.deep_cross_network",
    "domainFamily": "recommendation",
    "title": "Explicit Bounded-Degree Feature Cross Ranker (DCN / DCN-V2)",
    "priority": "P4",
    "status": "declarative_preview",
    "taskHeads": [
      "head.cross_encoder_score"
    ],
    "modelTypes": [
      "dcn",
      "dcn_v2"
    ],
    "architectures": [
      "DCNModel",
      "DCNv2Model"
    ],
    "configKeys": [
      "num_cross_layers"
    ],
    "tensorPatterns": [
      "cross_net",
      "cross_layers",
      "deep_layers"
    ],
    "repoKeywords": [
      "dcn",
      "dcn-v2",
      "deep-cross"
    ],
    "stages": [
      {
        "id": "dcn_emb",
        "label": "Multi-Field Sparse ID + Dense Numerical Stacked Embedding Input",
        "badge": "STACKED INPUT E_0",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, D_in]",
        "formula": "x_0 = Concat([Emb_1(f_1), ..., Emb_m(f_m), x_dense])",
        "summary": "Concatenates all dense numerical features and sparse categorical embeddings cleanly into input vector x_0.",
        "subModules": [
          "Categorical Tables",
          "Normalized Dense Numerics",
          "Stacked Feature Vec x_0"
        ],
        "tensorPatterns": [
          "embeddings"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "dcn_cross",
        "label": "Cross Branch: Explicit Bounded-Degree Polynomial CrossNet-V2",
        "badge": "EXPLICIT CROSSNET-V2",
        "opKind": "tabular",
        "componentKind": "tabular_attn",
        "shapeExpr": "[B, D_in]",
        "formula": "x_{l+1} = x_0 * (W_l * x_l + b_l) + x_l [Low-Rank / Mixture Experts]",
        "summary": "Explicitly computes degree-(l+1) polynomial cross-feature interactions via elementwise x_0 multiplication with compact low-rank matrices.",
        "subModules": [
          "Low-Rank Cross W_l = U V^T",
          "Order-(l+1) Bounded Poly",
          "Anchor x_0 Interaction"
        ],
        "tensorPatterns": [
          "cross_net",
          "cross_layers"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "dcn_emb"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "dcn_deep",
        "label": "Deep Branch: Parallel Complementary Multi-Layer Dense MLP Stack",
        "badge": "PARALLEL DEEP MLP",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, D_deep]",
        "formula": "h_{l+1} = ReLU(W_{d,l} * h_l + b_{d,l}) [Parallel to CrossNet]",
        "summary": "Captures smooth arbitrary implicit feature transformations in parallel without diluting explicit cross degrees.",
        "subModules": [
          "Deep Dense Linear Layers",
          "BatchNorm / LayerNorm",
          "Smooth Generalization"
        ],
        "tensorPatterns": [
          "deep_net",
          "mlp"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "dcn_emb"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "dcn_head",
        "label": "Parallel Concat + Calibrated CTR / CVR Logit Output Head",
        "badge": "CTR / CVR LOGIT HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, 1]",
        "formula": "P(click) = sigmoid(w_out^T * Concat(x_Cross, h_Deep))",
        "summary": "Concatenates explicit degree-k crosses with deep features to score CTR/conversion ranking candidates cleanly.",
        "subModules": [
          "Cross || Deep Concat",
          "Calibrated Logit Linear",
          "Ads & Feed Ranker"
        ],
        "tensorPatterns": [
          "classifier"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "dcn_cross",
          "dcn_deep"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "recsys_tower(embed + L * 3 * d^2)"
  },
  {
    "id": "recommendation.sequential_transformer",
    "domainFamily": "recommendation",
    "title": "Sequential Interaction Transformer (SASRec / BERT4Rec / S3-Rec)",
    "priority": "P4",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.next_event_prediction"
    ],
    "taskHeads": [
      "head.link_prediction"
    ],
    "modelTypes": [
      "sasrec",
      "bert4rec",
      "s3_rec"
    ],
    "architectures": [
      "SASRecModel",
      "BERT4RecModel"
    ],
    "tensorPatterns": [
      "item_emb",
      "pos_emb",
      "attention_layers"
    ],
    "repoKeywords": [
      "sasrec",
      "bert4rec",
      "sequential-rec"
    ],
    "stages": [
      {
        "id": "sas_in",
        "label": "Chronological User Interaction History Item ID + Time/Pos Emb",
        "badge": "INTERACTION SEQUENCE",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, T_hist, D]",
        "formula": "E_t = ItemEmb(item_t) + PosEmb(t) [+ RelTimeGapEmb(dt)]",
        "summary": "Embeds the user recent chronological click/watch/purchase history with causal or bidirectional Cloze-masked positions.",
        "subModules": [
          "Item ID Table Lookup",
          "Learned Sequence Pos",
          "Time-Delta Interval Bias"
        ],
        "tensorPatterns": [
          "item_emb",
          "pos_emb"
        ],
        "previewKind": "causal",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "sas_attn",
        "label": "Causal / Masked Sequential Behavior Self-Attention Stack (SASRec / BERT4Rec)",
        "badge": "SASREC / BERT4REC",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, T_hist, D]",
        "formula": "H = PointWiseFFN(CausalMHSA(E)) [Strict Upper-Triangular Causal Mask]",
        "summary": "Models evolving user session intent and periodic repeat-purchase motifs along interaction sequences via self-attention.",
        "subModules": [
          "Causal History MHSA",
          "Point-Wise Gelu/ReLU FFN",
          "Contrastive Aux (S3-Rec)"
        ],
        "tensorPatterns": [
          "attention_layers",
          "blocks"
        ],
        "previewKind": "causal",
        "repeatCountKey": "num_blocks",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "sas_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "sas_norm",
        "label": "Final User Session Intent Normalization & Recent Item Tap",
        "badge": "INTENT POOL NORM",
        "opKind": "tabular",
        "componentKind": "tabular_attn",
        "shapeExpr": "[B, D]",
        "formula": "u_intent = LayerNorm(H[:, -1, :])",
        "summary": "Extracts the latest causal hidden state summarizing the user instantaneous next-step preference vector.",
        "subModules": [
          "Last-Step Causal Slice",
          "Final LayerNorm",
          "L2 Optional Norm"
        ],
        "tensorPatterns": [
          "last_layernorm"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "sas_attn"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "sas_head",
        "label": "Shared Item-Table Inner Product & Next-Item Softmax Head",
        "badge": "NEXT-ITEM LOGITS",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_items]",
        "formula": "P(next_item = i) = Softmax(u_intent * E_{item, i}^T)",
        "summary": "Shares weights cleanly with the item embedding table to score next-item probabilities across the full catalog.",
        "subModules": [
          "Tied Item Matrix Mult",
          "Sampled / Full Softmax",
          "Next-Click Rank List"
        ],
        "tensorPatterns": [
          "output_proj"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "sas_norm"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "recsys_tower(embed + L * 3 * d^2)"
  },
  {
    "id": "recommendation.cross_encoder_ranker",
    "domainFamily": "recommendation",
    "title": "Target-Attentive Cross-Encoder Ranker (DIN / DIEN / Fine Ranker)",
    "priority": "P4",
    "status": "declarative_preview",
    "taskHeads": [
      "head.cross_encoder_score"
    ],
    "modelTypes": [
      "din",
      "dien",
      "cross_encoder_ranker"
    ],
    "architectures": [
      "DINModel",
      "DIENModel",
      "CrossEncoderRanker"
    ],
    "tensorPatterns": [
      "attention_unit",
      "dice",
      "candidate_attn"
    ],
    "repoKeywords": [
      "din",
      "dien",
      "ranker"
    ],
    "stages": [
      {
        "id": "din_hist",
        "label": "User Historical Behavior Embedding Sequence + Interest Evolution (DIEN)",
        "badge": "USER BEHAVIOR HIST",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, T_hist, D]",
        "formula": "H_user = SequenceGRU_Optional(Embed(History_1..T))",
        "summary": "Embeds past clicked/purchased items, preserving temporal browsing context ahead of target conditioning.",
        "subModules": [
          "Past Click Item Embs",
          "Category/Brand Context",
          "Optional DIEN AUGRU"
        ],
        "tensorPatterns": [
          "history_emb",
          "gru"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "din_cand",
        "label": "Target Candidate Item Attributes & Context Feature Embedding",
        "badge": "TARGET CANDIDATE",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, 1, D]",
        "formula": "e_cand = Embed(TargetCandidate_j, Context)",
        "summary": "Represents the specific candidate item currently being scored inside the final-stage ranking funnel.",
        "subModules": [
          "Target Item Attributes",
          "Contextual Match Slots",
          "Cross Feature Init"
        ],
        "tensorPatterns": [
          "target_emb"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "din_act",
        "label": "Local Activation Target-Attention (Adaptive Sum Pooling Per Candidate)",
        "badge": "TARGET ATTENTION (DIN)",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, D]",
        "formula": "v_U(A) = Sum_{j=1..T} a(e_j, e_cand) * e_j = LocalActivation(e_j || e_cand || e_j*e_cand)",
        "summary": "Adaptively amplifies ONLY relevant past clicks matching the current target candidate (e.g. matching \"shoes\" while ignoring \"groceries\" in the same history).",
        "subModules": [
          "Pairwise Hadamard/Diff",
          "Unnormalized Attention Gate",
          "Candidate-Specific User Vec"
        ],
        "tensorPatterns": [
          "attention",
          "local_activation"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "din_hist",
          "din_cand"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "din_head",
        "label": "Dice-Activated Ranking MLP & Calibrated pCTR / pCVR Head",
        "badge": "DICE MLP + PCTR HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, 1]",
        "formula": "pCTR = sigmoid(MLP_Dice([v_U(A), e_cand, StaticUser]))",
        "summary": "Processes candidate-specific interest vectors through Dice-normalized ranking MLPs to emit calibrated final feed sort probabilities.",
        "subModules": [
          "Adaptive Dice Activation",
          "Cross-Encoder Deep MLP",
          "Final pCTR / pCVR Rank"
        ],
        "tensorPatterns": [
          "fcn",
          "classifier"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "din_act"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "recsys_tower(embed + L * 3 * d^2)"
  },
  {
    "id": "recommendation.multi_task_ranking",
    "domainFamily": "recommendation",
    "title": "Multi-Gate Mixture-of-Experts Multi-Task Ranker (MMoE / PLE)",
    "priority": "P4",
    "status": "declarative_preview",
    "taskHeads": [
      "head.cross_encoder_score"
    ],
    "modelTypes": [
      "mmoe",
      "ple"
    ],
    "architectures": [
      "MMoEModel",
      "PLEModel"
    ],
    "configKeys": [
      "num_tasks"
    ],
    "tensorPatterns": [
      "experts",
      "gates",
      "towers",
      "cgc"
    ],
    "repoKeywords": [
      "mmoe",
      "ple",
      "multi-task"
    ],
    "stages": [
      {
        "id": "mmoe_in",
        "label": "Shared Multi-Field User, Candidate & Context Embedding Concats",
        "badge": "SHARED RANK INPUT",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, D_in]",
        "formula": "x = Concat([UserEmb, CandidateEmb, CrossContext])",
        "summary": "Prepares unified candidate-user representations shared across competing business objectives (CTR, Watch-Time, Like, Purchase).",
        "subModules": [
          "Shared Field Embeds",
          "Normalized Numerics",
          "Objective Context"
        ],
        "tensorPatterns": [
          "embedding"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "mmoe_cgc",
        "label": "Shared + Task-Specific Experts with Progressive Layer Gating (MMoE/PLE)",
        "badge": "MMOE / PLE EXPERTS",
        "opKind": "moe",
        "componentKind": "moe_router",
        "shapeExpr": "[B, T_tasks, D_exp]",
        "formula": "h_k = Sum_{i} Gate_k(x)_i * Expert_{shared+k, i}(x) [Seesaw-Free PLE]",
        "summary": "Computes separate gating distributions per task across shared and task-specific expert MLPs to stop negative transfer between conflicting objectives.",
        "subModules": [
          "Shared Expert Bank",
          "Task-Specific Experts",
          "Per-Task Softmax Gate"
        ],
        "tensorPatterns": [
          "experts",
          "gates",
          "cgc_layers"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_levels",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "mmoe_in"
        ],
        "dimExpr": "N_experts experts (top-K_active), D_enc"
      },
      {
        "id": "mmoe_norm",
        "label": "Task-Specific Feature Routing & Calibration Neck",
        "badge": "TASK ROUTE CALIBRATE",
        "opKind": "tabular",
        "componentKind": "tabular_attn",
        "shapeExpr": "[B, T_tasks, D_tower]",
        "formula": "z_k = TaskNorm(h_k)",
        "summary": "Stabilizes expert mixture magnitudes separately for binary engagement logits vs continuous watch-duration objectives.",
        "subModules": [
          "Per-Task Feature Norm",
          "Seesaw Gradient Isol.",
          "Multi-Head Routing"
        ],
        "tensorPatterns": [
          "task_norms"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "mmoe_cgc"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "mmoe_towers",
        "label": "Parallel Objective Prediction Towers (CTR, CVR, Watch-Time, Hide)",
        "badge": "MULTI-TASK TOWERS",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, T_tasks]",
        "formula": "y_CTR = Tower_1(z_1), y_Watch = Tower_2(z_2), y_Buy = Tower_3(z_3)",
        "summary": "Outputs simultaneous calibrated multi-objective predictions blended into the final ranking score formula.",
        "subModules": [
          "Independent Task Towers",
          "ESMM Conditional CVR",
          "Composite Rank Utility"
        ],
        "tensorPatterns": [
          "towers"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "mmoe_norm"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "recsys_tower(embed + L * 3 * d^2)"
  },
  {
    "id": "recommendation.neural_interaction",
    "domainFamily": "recommendation",
    "title": "Neural Matrix Factorization & MLP Fusion (NCF / NeuMF)",
    "priority": "P4",
    "status": "declarative_preview",
    "taskHeads": [
      "head.cross_encoder_score"
    ],
    "modelTypes": [
      "ncf",
      "neumf"
    ],
    "architectures": [
      "NeuMFModel",
      "NCFModel"
    ],
    "tensorPatterns": [
      "embed_user_mf",
      "embed_user_mlp",
      "predict_layer"
    ],
    "repoKeywords": [
      "neumf",
      "ncf",
      "neural-cf"
    ],
    "stages": [
      {
        "id": "ncf_gmf",
        "label": "Generalized Matrix Factorization (GMF) Elementwise Path",
        "badge": "GMF BILINEAR PATH",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, D_gmf]",
        "formula": "phi_GMF = p_u^{GMF} (*) q_i^{GMF} [Exact Generalization of Classical MF]",
        "summary": "Multiplies dedicated GMF user & item embeddings coordinate-wise preserving bilinear low-rank collaborative filtering linearity.",
        "subModules": [
          "GMF User Embedding",
          "GMF Item Embedding",
          "Hadamard Linear Path"
        ],
        "tensorPatterns": [
          "gmf_user_emb",
          "gmf_item_emb"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "ncf_mlp",
        "label": "Dedicated Non-Linear MLP Collaborative Path (Concat + Funnel)",
        "badge": "MLP NON-LINEAR PATH",
        "opKind": "tabular",
        "componentKind": "tabular_attn",
        "shapeExpr": "[B, D_mlp]",
        "formula": "phi_MLP = ReLU_MLP(Concat(p_u^{MLP}, q_i^{MLP})) [e.g. 64->32->16->8]",
        "summary": "Concatenates separate MLP user & item embeddings through shrinking ReLU tower layers to learn non-linear interaction surfaces.",
        "subModules": [
          "MLP User+Item Embeds",
          "Tower Shrinking Hidden",
          "Non-Linear Interaction"
        ],
        "tensorPatterns": [
          "mlp_user_emb",
          "mlp_item_emb",
          "fc_layers"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "defaultRepeatCount": 3,
        "dimExpr": "width D_enc"
      },
      {
        "id": "ncf_neu",
        "label": "Pre-Fusion NeuMF Linear + Non-Linear Path Balance Gate",
        "badge": "NEUMF PATH MERGE",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, D_gmf+D_mlp]",
        "formula": "z_NeuMF = Concat(alpha * phi_GMF, (1-alpha) * phi_MLP)",
        "summary": "Balances pretrained GMF bilinear factors alongside deep MLP representations cleanly in a single merged embedding.",
        "subModules": [
          "Pretrain Alpha Scaling",
          "Linear || Non-Linear Cat",
          "BatchNorm Stabilize"
        ],
        "tensorPatterns": [
          "neumf_concat"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "ncf_gmf",
          "ncf_mlp"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "ncf_head",
        "label": "NeuMF Logistic Interaction Probability Head",
        "badge": "NEUMF INTERACT OUT",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, 1]",
        "formula": "y_hat = sigmoid(h^T * z_NeuMF)",
        "summary": "Outputs calibrated user-item implicit interaction probabilities for personalized top-N recommendation.",
        "subModules": [
          "Fusion Linear Weight h",
          "BCE / BPR Ranking Logit",
          "Top-N Ranked Items"
        ],
        "tensorPatterns": [
          "affine_output"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "ncf_neu"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "recsys_tower(embed + L * 3 * d^2)"
  },
  {
    "id": "recommendation.session_rnn",
    "domainFamily": "recommendation",
    "title": "Session-Based Click Stream GRU Ranker (GRU4Rec)",
    "priority": "P4",
    "status": "declarative_preview",
    "taskHeads": [
      "head.link_prediction"
    ],
    "modelTypes": [
      "gru4rec"
    ],
    "architectures": [
      "GRU4RecModel"
    ],
    "tensorPatterns": [
      "gru",
      "item_embedding",
      "linear_transform"
    ],
    "repoKeywords": [
      "gru4rec",
      "session-rec"
    ],
    "stages": [
      {
        "id": "gru_in",
        "label": "Anonymous Session Click ID Embedding + Parallel Mini-Batch",
        "badge": "SESSION CLICK EMBED",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B_sessions, 1, D]",
        "formula": "e_t = ItemEmbed(click_id_t) [Session-Parallel Mini-Batch Packed]",
        "summary": "Embeds live anonymous clickstream events without requiring long-term logged-in user profiles.",
        "subModules": [
          "Click Item Embedding",
          "Dropout / Input Gate",
          "Parallel Session Mask"
        ],
        "tensorPatterns": [
          "lookuptable",
          "emb"
        ],
        "previewKind": "causal",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "gru_rnn",
        "label": "Streaming Gated Recurrent Unit (GRU4Rec) Session Memory Stack",
        "badge": "GRU4REC MEMORY",
        "opKind": "rnn",
        "componentKind": "linear_rnn",
        "shapeExpr": "[B_sessions, D_h]",
        "formula": "h_t = GRUCell_L(e_t, h_{t-1}) [Hidden resets cleanly on session end]",
        "summary": "Updates instantaneous browsing intent state continuously after every click via lightweight update and reset gates.",
        "subModules": [
          "Reset & Update Gates",
          "Multi-Layer GRU Carry",
          "Instant Session Reset"
        ],
        "tensorPatterns": [
          "gru"
        ],
        "previewKind": "causal",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "gru_in"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "gru_proj",
        "label": "Non-Linear Session Hidden Projection & Scale Calibration",
        "badge": "SESSION STATE NORM",
        "opKind": "tabular",
        "componentKind": "tabular_attn",
        "shapeExpr": "[B_sessions, D]",
        "formula": "z_sess = Tanh_or_Linear(h_t)",
        "summary": "Maps GRU hidden dimensionality smoothly into catalog embedding space for ranking dot products.",
        "subModules": [
          "GRU -> Item Space Proj",
          "Tanh / Norm",
          "Live Session Vector"
        ],
        "tensorPatterns": [
          "h2o"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "gru_rnn"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "gru_head",
        "label": "TOP1 / BPR-Max Pairwise Next-Click Scoring Head",
        "badge": "BPR-MAX / TOP1 HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B_sessions, N_items]",
        "formula": "score_i = z_sess * V_item[i]^T [Trained with BPR-Max / Cross-Entropy]",
        "summary": "Produces ultra-low-latency next-click ranking scores trained with negative-sampled BPR-Max or TOP1 pairwise losses.",
        "subModules": [
          "Candidate Output Matrix",
          "BPR-Max Loss Calibration",
          "Live Next-Click List"
        ],
        "tensorPatterns": [
          "wy"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "gru_proj"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "recsys_tower(embed + L * 3 * d^2)"
  },
  {
    "id": "recommendation.graph_recommender",
    "domainFamily": "recommendation",
    "title": "Light Bipartite Collaborative Filtering GNN (LightGCN / PinSage / NGCF)",
    "priority": "P4",
    "status": "declarative_preview",
    "taskHeads": [
      "head.link_prediction"
    ],
    "modelTypes": [
      "lightgcn",
      "pinsage",
      "ngcf"
    ],
    "architectures": [
      "LightGCNModel",
      "PinSageModel",
      "NGCFModel"
    ],
    "tensorPatterns": [
      "user_embedding",
      "item_embedding",
      "bipartite_adj"
    ],
    "repoKeywords": [
      "lightgcn",
      "pinsage",
      "ngcf"
    ],
    "stages": [
      {
        "id": "lgcn_in",
        "label": "Bipartite User-Item Graph Adjacency D^{-1/2} A D^{-1/2} + ID Tables",
        "badge": "BIPARTITE ADJ + ID",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[|U|+|I|, D]",
        "formula": "E^{(0)} = [E_users ; E_items]; A_tilde = D^{-1/2} A_{UI} D^{-1/2}",
        "summary": "Constructs the normalized sparse bipartite interaction adjacency linking users directly to items with zero non-linear MLP clutter.",
        "subModules": [
          "User & Item ID Tables",
          "Sparse Bipartite Graph",
          "Symmetric Laplacian Norm"
        ],
        "tensorPatterns": [
          "user_embedding",
          "item_embedding"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "lgcn_prop",
        "label": "Linear Zero-Transform Neighborhood Propagation (LightGCN)",
        "badge": "LIGHTGCN LINEAR MP",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[|U|+|I|, D]",
        "formula": "E^{(k+1)} = A_tilde * E^{(k)} [NO feature transform W, NO ReLU!]",
        "summary": "Simplifies Graph Convolutional collaborative filtering cleanly by stripping redundant weight matrices and non-linearities—propagating pure collaborative embeddings across k=1..4 hops.",
        "subModules": [
          "Pure Sparse SpMM A_tilde*E",
          "Multi-Hop History Echo",
          "Zero Overfit Linear Conv"
        ],
        "tensorPatterns": [
          "propagation"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "n_layers",
        "defaultRepeatCount": 3,
        "edgesFrom": [
          "lgcn_in"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "lgcn_agg",
        "label": "Multi-Scale Hop Layer Summation (1/(K+1) Combines Co-Clicks & Hubs)",
        "badge": "HOP LAYER COMBINE",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[|U|+|I|, D]",
        "formula": "E_final = Sum_{k=0..K} alpha_k * E^{(k)} [alpha_k = 1 / (K+1)]",
        "summary": "Weighted-averages 0-hop identity with 1-hop direct items, 2-hop co-users, and 3-hop collaborative neighbors to prevent oversmoothing.",
        "subModules": [
          "Alpha_k Hop Sum",
          "Identity + High-Order",
          "Over-Smoothing Guard"
        ],
        "tensorPatterns": [
          "layer_combination"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "lgcn_prop"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "lgcn_head",
        "label": "Collaborative BPR Dot-Product User-Item Preference Head",
        "badge": "BPR DOT SCORE HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_items]",
        "formula": "y_hat_{u, i} = e_u^T * e_i [Bayesian Personalized Ranking]",
        "summary": "Computes clean inner products between propagated collaborative embeddings to rank unseen personalized item matches.",
        "subModules": [
          "User . Item Inner Prod",
          "BPR Pairwise Margin",
          "Top-N Recommend Out"
        ],
        "tensorPatterns": [
          "bpr_head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "lgcn_agg"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "recsys_tower(embed + L * 3 * d^2)"
  },
  {
    "id": "recommendation.generative_recommendation",
    "domainFamily": "recommendation",
    "title": "RQ-VAE Semantic ID + Generative Recommender (TIGER)",
    "priority": "P4",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive",
      "generative.vq_latent"
    ],
    "trainingObjectives": [
      "objective.causal_next_token"
    ],
    "taskHeads": [
      "head.link_prediction"
    ],
    "modelTypes": [
      "tiger"
    ],
    "architectures": [
      "TIGERModel",
      "TIGERForConditionalGeneration"
    ],
    "tensorPatterns": [
      "rqvae",
      "codebook",
      "semantic_id"
    ],
    "repoKeywords": [
      "tiger",
      "generative-recommendation",
      "rq-vae"
    ],
    "stages": [
      {
        "id": "tig_rq",
        "label": "Frozen Item Semantic Encoder -> Hierarchical RQ-VAE Semantic ID Tuple",
        "badge": "RQ-VAE SEMANTIC IDS",
        "opKind": "latent",
        "componentKind": "rvq_codebook",
        "shapeExpr": "[N_items, 4_codebooks]",
        "formula": "ID(item) = (c_1, c_2, c_3, c_4) = RQ_VAE(TextContentEmbed(item))",
        "summary": "Maps every catalog item to an interpretable coarse-to-fine 4-token Semantic ID tuple instead of opaque atomic random item hashes (TIGER).",
        "subModules": [
          "Semantic Content Vector",
          "4-Level Residual Codebooks",
          "Prefix Hierarchy IDs"
        ],
        "tensorPatterns": [
          "rqvae",
          "quantizer"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "width D_enc"
      },
      {
        "id": "tig_enc",
        "label": "User History Semantic ID Sequence Encoder (T5 / Transformer Enc)",
        "badge": "HISTORY ID ENCODER",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, 4*T_hist, D]",
        "formula": "Z_hist = Seq2SeqEncoder(Flatten([UserToken, ID(i_1), ..., ID(i_T)]))",
        "summary": "Encodes the flattened sequence of 4-tuple Semantic IDs across the user chronological interaction history.",
        "subModules": [
          "Flattened 4-Tuple Stream",
          "Semantic Prefix Patterns",
          "Bidirectional / Enc Stack"
        ],
        "tensorPatterns": [
          "encoder"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "tig_rq"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "tig_seq",
        "label": "Autoregressive Coarse-to-Fine Cross-Attention Semantic ID Decoder",
        "badge": "GENERATIVE ID DEC",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, 4, D]",
        "formula": "H_gen = Seq2SeqDecoder(Q=TargetID_{1..k}, K_V=Z_hist)",
        "summary": "Autoregressively generates the next recommended item hierarchical Semantic ID token by token: Category c_1 -> Subtype c_2 -> Fine Item (c_3, c_4).",
        "subModules": [
          "Coarse-to-Fine AR Step",
          "Cross-Attn to History",
          "Zero Atomic Softmax"
        ],
        "tensorPatterns": [
          "decoder"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "tig_enc"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "tig_beam",
        "label": "Trie-Constrained Beam Search Valid Catalog Semantic ID Head",
        "badge": "TRIE BEAM RETRIEVAL",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_beam, 4]",
        "formula": "Items_TopK = TrieConstrainedBeamSearch(Softmax(LM_Head(H_gen)))",
        "summary": "Restricts beam decoding via a prefix trie of valid catalog Semantic IDs so every generated tuple guarantees real cold-start-friendly catalog items.",
        "subModules": [
          "Vocabulary Logits [256]",
          "Valid Prefix Trie Mask",
          "Top-K Diverse Beam"
        ],
        "tensorPatterns": [
          "lm_head"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "tig_seq"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "recsys_tower(embed + L * 3 * d^2)"
  }
] as SubfamilyCatalogEntry[]
