import type { SubfamilyCatalogEntry } from '../../../engine/domains/types'

export const SUBFAMILIES = [
  {
    "id": "graph.message_passing_gnn",
    "domainFamily": "graph",
    "title": "Generic Message Passing Neural Network (MPNN)",
    "priority": "P4",
    "status": "declarative_preview",
    "taskHeads": [
      "head.graph_property",
      "head.node_classification"
    ],
    "modelTypes": [
      "mpnn"
    ],
    "architectures": [
      "MPNNModel",
      "MPNNForGraphClassification"
    ],
    "repoKeywords": [
      "mpnn",
      "message-passing"
    ],
    "stages": [
      {
        "id": "mpnn_in",
        "label": "Node & Directed Edge Attribute Initializer + Pos Enc",
        "badge": "NODE + EDGE INIT",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[|V|, D], [|E|, D_e]",
        "formula": "h_v^{(0)} = NodeMLP(x_v), e_{uv} = EdgeMLP(a_{uv})",
        "summary": "Lifts atom/object node attributes and bond/relation edge features into hidden width D.",
        "subModules": [
          "Node Feature MLP",
          "Edge Attribute MLP",
          "Topological Bias"
        ],
        "tensorPatterns": [
          "node_encoder",
          "edge_encoder"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "mpnn_pass",
        "label": "Iterative Pairwise Message & Edge-Conditioned Aggregation",
        "badge": "EDGE MPNN HOPS",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[|V|, D]",
        "formula": "m_v = Sum_{u in N(v)} EdgeNN(e_{uv}) * h_u; h_v = GRU(h_v, m_v)",
        "summary": "Computes continuous edge-conditioned messages across neighborhoods, aggregates symmetrically, and updates nodes via gated recurrence.",
        "subModules": [
          "Edge-Cond Message",
          "Permutation-Inv Scatter",
          "GRU Node State Update"
        ],
        "tensorPatterns": [
          "conv",
          "gru",
          "nn"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "mpnn_in"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "mpnn_upd",
        "label": "Multi-Hop Residual Mixing & Over-Smoothing Gate",
        "badge": "HOP RESIDUAL",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[|V|, D]",
        "formula": "h_v = LayerNorm(h_v + ResidualGate(m_v))",
        "summary": "Stabilizes message magnitudes across 3..6 propagation hops so distinct atomic environments do not collapse.",
        "subModules": [
          "Skip Gate Residual",
          "Neighborhood Norm",
          "Multi-Hop Feature Carry"
        ],
        "tensorPatterns": [
          "norm",
          "residual"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 3,
        "edgesFrom": [
          "mpnn_pass"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "mpnn_read",
        "label": "Set2Set Attentive Graph Pool + Molecular / Graph Task Head",
        "badge": "SET2SET + HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B_graphs, K_out]",
        "formula": "g = Set2Set_T(h_v); y = MLP_Readout(g)",
        "summary": "Runs iterative LSTM-attention Set2Set pooling over unordered node sets to produce graph-level quantum chemistry or property predictions.",
        "subModules": [
          "Set2Set Attention Readout",
          "MLP Property Head",
          "Graph-Level Prediction"
        ],
        "tensorPatterns": [
          "set2set",
          "lin1",
          "lin2"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "mpnn_upd"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "gnn_mp(L * 2 * d^2)"
  },
  {
    "id": "graph.graph_convolution",
    "domainFamily": "graph",
    "title": "Spectral & Normalized Graph Convolution (GCN / ChebNet)",
    "priority": "P4",
    "status": "declarative_preview",
    "taskHeads": [
      "head.node_classification",
      "head.link_prediction"
    ],
    "modelTypes": [
      "gcn",
      "chebnet"
    ],
    "architectures": [
      "GCNModel",
      "GCNForNodeClassification",
      "ChebNetModel"
    ],
    "repoKeywords": [
      "gcn",
      "chebnet"
    ],
    "stages": [
      {
        "id": "gcn_adj",
        "label": "Symmetric Normalized Graph Laplacian & Chebyshev/1-Hop Prep",
        "badge": "LAPLACIAN PREP",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[|V|, D], Sparse[|V|,|V|]",
        "formula": "A_hat = D_tilde^{-1/2} * (A + I) * D_tilde^{-1/2}",
        "summary": "Adds self-loops and symmetrically normalizes adjacency weights by sqrt(deg_i * deg_j) to prevent feature blow-up on high-degree hubs.",
        "subModules": [
          "Add Self-Loops (A+I)",
          "Degree Inverse Sqrt D^{-1/2}",
          "Input Feature Drop/Proj"
        ],
        "tensorPatterns": [
          "lin",
          "weight"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "gcn_conv",
        "label": "K-Hop / 1st-Order Spectral Graph Convolution Stack",
        "badge": "GCN / CHEBNET",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[|V|, D]",
        "formula": "H^{(l+1)} = sigma(A_hat * H^{(l)} * W^{(l)}) [or sum_k T_k(L_tilde) H W_k]",
        "summary": "Smooths local signals across K-hop spectral neighborhoods like a low-pass graph Fourier filter without per-edge attention overhead.",
        "subModules": [
          "Sparse A_hat @ H SpMM",
          "Linear Filter W^{(l)}",
          "ReLU + Graph Residual"
        ],
        "tensorPatterns": [
          "convs",
          "gc1",
          "gc2"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "gcn_adj"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "gcn_skip",
        "label": "Spectral Residual Stabilization & Feature Normalization",
        "badge": "SPECTRAL NORM",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[|V|, D]",
        "formula": "H_out = LayerNorm(H^{(L)} + alpha * H^{(0)})",
        "summary": "Blends initial node identity H^(0) (APPNP / GCNII style) with smoothed spectral hops to prevent homophily oversmoothing.",
        "subModules": [
          "GCNII Initial Residual",
          "Identity Mapping Mix",
          "LayerNorm Scale"
        ],
        "tensorPatterns": [
          "norms",
          "skip"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "gcn_conv"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "gcn_head",
        "label": "Semi-Supervised Node Logits or Link Bilinear Score Head",
        "badge": "NODE / LINK HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[|V|, C_classes]",
        "formula": "P_v = Softmax(W_cls * h_v^{(L)}) or S_{uv} = sigmoid(h_u^T h_v)",
        "summary": "Classifies individual nodes in citation/social/fraud networks or scores missing links across node pairs.",
        "subModules": [
          "Final LayerNorm",
          "Node/Pair Linear",
          "Calibrated Class Probs"
        ],
        "tensorPatterns": [
          "classifier",
          "lin_out"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "gcn_skip"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "unet_conv(sum(3x3 * C^2))"
  },
  {
    "id": "graph.graph_attention",
    "domainFamily": "graph",
    "title": "Edge-Masked Graph Attention Network (GAT / GATv2)",
    "priority": "P4",
    "status": "declarative_preview",
    "taskHeads": [
      "head.node_classification",
      "head.graph_property"
    ],
    "modelTypes": [
      "gat",
      "gatv2"
    ],
    "architectures": [
      "GATModel",
      "GATv2Model"
    ],
    "repoKeywords": [
      "gat",
      "gatv2"
    ],
    "stages": [
      {
        "id": "gat_in",
        "label": "Linear Multi-Head Node + Edge Feature Projection",
        "badge": "NODE/EDGE PROJ",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[|V|, H, d_h]",
        "formula": "z_i = W * h_i, e_proj = W_e * edge_{ij}",
        "summary": "Projects node and optional edge descriptors into K parallel attention head subspaces ahead of neighborhood scoring.",
        "subModules": [
          "Head Projection W*h",
          "Edge Feature Linear",
          "Feature Dropout"
        ],
        "tensorPatterns": [
          "lin_src",
          "lin_dst",
          "lin_edge"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "gat_attn",
        "label": "Edge-Masked Dynamic Graph Attention (GAT / GATv2)",
        "badge": "GATV2 SPARSE ATTN",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[|V|, H, d_h]",
        "formula": "e_{ij} = a^T LeakyReLU(W [h_i || h_j]); alpha_{ij} = SparseSoftmax_j(e_{ij})",
        "summary": "Computes adaptive importance weights ONLY across true incident neighbors N(i), letting nodes down-weight noisy connections.",
        "subModules": [
          "GATv2 Pairwise Energy",
          "Per-Node Neighbor Softmax",
          "Multi-Head Agg Concat"
        ],
        "tensorPatterns": [
          "att_src",
          "att_dst",
          "att"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "gat_in"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "gat_norm",
        "label": "Graph Residual Skip & Attention Entropy Stabilization",
        "badge": "SKIP + LAYERNORM",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[|V|, D]",
        "formula": "H^{(l+1)} = LayerNorm(H^{(l)} + MLP_or_Concat(AggHeads))",
        "summary": "Combines multi-head attention mixtures with explicit residual highways to enable deeper GAT stacking without collapse.",
        "subModules": [
          "Head Average / Concat",
          "LayerNorm",
          "Node FFN"
        ],
        "tensorPatterns": [
          "norms",
          "skip"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "gat_attn"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "gat_head",
        "label": "Multi-Head Node Classification or Graph Readout Head",
        "badge": "GAT OUTPUT HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[|V|, C]",
        "formula": "logits = Linear(MeanPoolHeads(H^{(L)}))",
        "summary": "Predicts inductive node properties (PPI protein labels, molecular toxicity) or pooled graph targets.",
        "subModules": [
          "Final Head Average",
          "Classification / Pool",
          "Target Prediction"
        ],
        "tensorPatterns": [
          "lin_out",
          "head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "gat_norm"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "gnn_mp(L * 2 * d^2)"
  },
  {
    "id": "graph.inductive_neighborhood",
    "domainFamily": "graph",
    "title": "Inductive Neighborhood Sampler & Aggregator (GraphSAGE)",
    "priority": "P4",
    "status": "declarative_preview",
    "taskHeads": [
      "head.node_classification",
      "head.embedding_pooling"
    ],
    "modelTypes": [
      "graphsage"
    ],
    "architectures": [
      "GraphSAGEModel",
      "GraphSAGEForNodeClassification"
    ],
    "repoKeywords": [
      "graphsage"
    ],
    "stages": [
      {
        "id": "sage_samp",
        "label": "Uniform Fixed-Fanout K-Hop Neighbor Sampler (Minibatch Subgraph)",
        "badge": "K-HOP SAMPLER",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B_nodes, S_1*S_2, D]",
        "formula": "N_k(v) = UniformSample(|S_k| from Adj(v))",
        "summary": "Samples fixed-size neighborhood fanouts (e.g. S1=25, S2=10) around target batch nodes so GPU memory stays bounded on billion-edge graphs.",
        "subModules": [
          "Fanout Adjacency Sample",
          "Bipartite Layer Blocks",
          "Initial Feature Gather"
        ],
        "tensorPatterns": [
          "sample",
          "lin_l"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "sage_agg",
        "label": "Self-Root Concatenation + Mean / MaxPool / LSTM Neighbor Aggregator",
        "badge": "SAGE AGGREGATOR",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[B_nodes, D]",
        "formula": "h_v = L2Norm(sigma(W * Concat(h_v, AGG({h_u : u in N_k(v)}))))",
        "summary": "Separately concatenates center node features with aggregated sampled neighbor vectors and L2-normalizes between hops.",
        "subModules": [
          "Mean / MaxPool / LSTM Agg",
          "Root || Neighbor Concat",
          "L2 Embedding Norm"
        ],
        "tensorPatterns": [
          "lin_l",
          "lin_r",
          "pool"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 3,
        "edgesFrom": [
          "sage_samp"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "sage_proj",
        "label": "L2 Hypersphere Projection & Center-Neighbor Normalization",
        "badge": "HYPERSPHERE NORM",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B_nodes, D]",
        "formula": "z_v = h_v / max(||h_v||_2, eps)",
        "summary": "Projects aggregated multi-hop node embeddings onto the unit hypersphere for fast cosine ANN nearest-neighbor indexing.",
        "subModules": [
          "Unit Norm Stabilization",
          "Skip Anchor Mix",
          "ANN Index Ready"
        ],
        "tensorPatterns": [
          "norm"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "sage_agg"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "sage_head",
        "label": "Inductive Node Embedding & Similarity / Classification Head",
        "badge": "INDUCTIVE HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B_nodes, D_out]",
        "formula": "p_v = Softmax(W_cls * h_v) | cos(z_u, z_v)",
        "summary": "Generalizes instantaneously to brand-new unseen nodes or graphs (PinSage, financial graphs) without re-computing eigenvectors.",
        "subModules": [
          "Unseen Node Generalization",
          "Cosine Retrieval / Classifier",
          "Inductive Embeddings"
        ],
        "tensorPatterns": [
          "classifier",
          "head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "sage_proj"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "gnn_mp(L * 2 * d^2)"
  },
  {
    "id": "graph.graph_isomorphism",
    "domainFamily": "graph",
    "title": "WL-Expressive Sum-MLP GNN (GIN / GINE)",
    "priority": "P4",
    "status": "declarative_preview",
    "taskHeads": [
      "head.graph_property",
      "head.node_classification"
    ],
    "modelTypes": [
      "gin",
      "gine"
    ],
    "architectures": [
      "GINModel",
      "GINEModel"
    ],
    "repoKeywords": [
      "gin",
      "gine",
      "wl-gnn"
    ],
    "stages": [
      {
        "id": "gin_in",
        "label": "Discrete Node / Atom Feature + Virtual Node Initializer",
        "badge": "NODE + BOND EMB",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[|V|, D]",
        "formula": "h_v^{(0)} = AtomEmb(x_v), e_{uv} = BondEmb(b_{uv})",
        "summary": "Encodes discrete structural node categories and optional edge attributes strictly preserving neighborhood multiplicity.",
        "subModules": [
          "Atom / Type Embed",
          "Edge Bond Add (GINE)",
          "Multi-Set Input Prep"
        ],
        "tensorPatterns": [
          "atom_encoder",
          "bond_encoder"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "gin_mlp",
        "label": "Injective 1-WL Sum Aggregation + Two-Layer MLP (GIN / GINE)",
        "badge": "1-WL SUM + MLP",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[|V|, D]",
        "formula": "h_v^{(l)} = MLP^{(l)}((1 + eps^{(l)}) * h_v^{(l-1)} + sum_{u in N(v)} ReLU(h_u + e_{uv}))",
        "summary": "Uses non-normalized SUM aggregation plus a 2-layer MLP to prove maximal injective discriminative power equal to the 1-Weisfeiler-Lehman test.",
        "subModules": [
          "Injective Sum Multi-Set",
          "Learnable (1+eps) Weight",
          "2-Layer BN+ReLU MLP"
        ],
        "tensorPatterns": [
          "eps",
          "mlp"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 5,
        "edgesFrom": [
          "gin_in"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "gin_virt",
        "label": "Global Virtual-Node Broadcast & BatchNorm Stabilization",
        "badge": "VIRTUAL NODE MIX",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B_graphs, D]",
        "formula": "v_global = GraphMean(h_v) -> h_v += MLP_v(v_global)",
        "summary": "Injects a synthetic virtual node connected to every atom/node to pass global scaffold diameter signals in 1 hop.",
        "subModules": [
          "Global Graph Broadcast",
          "BatchNorm Calibration",
          "Per-Hop Feature Tap"
        ],
        "tensorPatterns": [
          "virtualnode_encoder",
          "batch_norms"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "gin_mlp"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "gin_jk",
        "label": "Jumping-Knowledge (JK) Multi-Hop Scale Concatenation & Sum Readout",
        "badge": "JUMPING KNOWLEDGE",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B_graphs, (L+1)*D]",
        "formula": "g = Concat_{l=0..L}(SumPool_v(h_v^{(l)})) -> Classifier(g)",
        "summary": "Concatenates graph-wide sum-pools across EVERY hop depth l = 0..L so motifs at all diameters contribute to final molecular predictions.",
        "subModules": [
          "All-Layer Sum Readout",
          "JK Layer Concat [0..L]",
          "Graph Classifier MLP"
        ],
        "tensorPatterns": [
          "jk",
          "lin1",
          "lin2"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "gin_virt"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "gnn_mp(L * 2 * d^2)"
  },
  {
    "id": "graph.graph_transformer",
    "domainFamily": "graph",
    "title": "Structural Graph Transformer (Graphormer / GraphGPS / TokenGT)",
    "priority": "P4",
    "status": "declarative_preview",
    "compatibilityAliases": [
      "science.graph_transformer"
    ],
    "taskHeads": [
      "head.node_classification",
      "head.link_prediction",
      "head.graph_property"
    ],
    "modelTypes": [
      "graphormer",
      "graphgps",
      "tokengt"
    ],
    "architectures": [
      "GraphormerForGraphClassification",
      "GraphormerModel",
      "GraphGPSModel"
    ],
    "configKeys": [
      "num_spatial",
      "num_in_degree",
      "num_out_degree",
      "edge_type"
    ],
    "tensorPatterns": [
      "graph_node_feature",
      "spatial_pos",
      "edge_encoding"
    ],
    "pipelineTags": [
      "graph-ml"
    ],
    "repoKeywords": [
      "graphormer",
      "graphgps",
      "tokengt"
    ],
    "stages": [
      {
        "id": "gnn_in",
        "label": "Laplacian PE / Random-Walk Structural Pos Encoding (RWSE) Stem",
        "badge": "LAPLACIAN / RWSE PE",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[|V|, D]",
        "formula": "H_0 = NodeEmb(x) + Linear([LapPE_k(L), RWSE_m(P)])",
        "summary": "Breaks isomorphism symmetry by injecting top-k graph Laplacian eigenvectors or m-step random-walk landing probabilities into nodes.",
        "subModules": [
          "Laplacian Eigenvectors",
          "Random-Walk Probabilities",
          "Centrality & Edge Bias"
        ],
        "tensorPatterns": [
          "lap_pe",
          "rwse",
          "node_encoder"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "gnn_mp",
        "label": "Hybrid Sparse Local MPNN Branch (Local Structural Inductive Bias)",
        "badge": "LOCAL MPNN BRANCH",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[|V|, D]",
        "formula": "H_loc = GINE_or_GatedGCN(H, EdgeFeatures)",
        "summary": "Runs parallel local neighborhood message passing per layer inside GraphGPS to preserve sharp chemical bond/local edge connectivity.",
        "subModules": [
          "1-Hop Local MPNN",
          "Edge Gated Update",
          "Local Neighborhood Skip"
        ],
        "tensorPatterns": [
          "local_model",
          "mpnn"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 5,
        "edgesFrom": [
          "gnn_in"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "gnn_attn",
        "label": "Global All-Pair Structural-Biased Transformer Attention (Graphormer)",
        "badge": "GLOBAL GRAPH ATTN",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[|V|, D]",
        "formula": "Attn = Softmax((Q*K^T)/sqrt(d) + Bias_SPD(d_ij) + Bias_EdgePath) * V",
        "summary": "Lets every pair of nodes communicate directly in O(1) hops biased by Shortest-Path Distance (SPD) and edge path encodings.",
        "subModules": [
          "Shortest-Path Bias",
          "All-Pair Graph QKV",
          "Global GraphGPS Merge"
        ],
        "tensorPatterns": [
          "self_attn",
          "spatial_pos_encoder"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 5,
        "edgesFrom": [
          "gnn_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "gnn_out",
        "label": "Fused Local+Global Graph Norm & Task Readout Head",
        "badge": "GRAPH TRANS HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B_graphs, K_out]",
        "formula": "y = TaskMLP(Pool(H_loc + H_glob))",
        "summary": "Combines local MPNN precision with global shortest-path awareness for SOTA molecular and algorithmic graph reasoning.",
        "subModules": [
          "Local+Global Residual Sum",
          "Global Mean/Graph Token",
          "Graph Task Readout"
        ],
        "tensorPatterns": [
          "head",
          "lm_head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "gnn_mp",
          "gnn_attn"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "gnn_mp(L * 2 * d^2)"
  },
  {
    "id": "graph.heterogeneous_gnn",
    "domainFamily": "graph",
    "title": "Heterogeneous Meta-Path & Relational GNN (HGT / HAN / R-GCN)",
    "priority": "P4",
    "status": "declarative_preview",
    "taskHeads": [
      "head.node_classification",
      "head.link_prediction"
    ],
    "modelTypes": [
      "han",
      "hgt",
      "rgcn"
    ],
    "architectures": [
      "HGTModel",
      "HANModel",
      "RGCNModel"
    ],
    "tensorPatterns": [
      "k_lin",
      "q_lin",
      "relation_pri",
      "meta_path"
    ],
    "repoKeywords": [
      "hgt",
      "han",
      "rgcn",
      "heterogeneous"
    ],
    "stages": [
      {
        "id": "het_in",
        "label": "Type-Specific Schema Linear Projections (Per Node & Edge Type)",
        "badge": "TYPED NODE/EDGE INIT",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "{tau: [|V_tau|, D]}",
        "formula": "h_v^{(tau)} = Linear_{tau}(x_v^{(tau)})",
        "summary": "Projects disjoint heterogeneous entity schemas (Authors, Papers, Venues, Transactions) into a unified shared D-dimensional vector space.",
        "subModules": [
          "Per-Type Projection",
          "Meta-Path Definition",
          "Temporal/Schema Emb"
        ],
        "tensorPatterns": [
          "lin_dict",
          "node_lin"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "het_mp",
        "label": "Relation-Typed Message Passing & Meta-Path Attention (HGT / R-GCN)",
        "badge": "RELATIONAL / HGT MP",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[|V|, D]",
        "formula": "H = Sum_{r in R} Attn_r(Q_{tau(v)}, K_{tau(u)} * W_{r}^ATT) * (W_r^{MSG} h_u)",
        "summary": "Applies separate relation-specific weights W_r per edge type r or scores type-aware attention matrices across semantic meta-paths.",
        "subModules": [
          "Relation Matrix W_r",
          "Meta-Path Attention",
          "Type-Dependent Residual"
        ],
        "tensorPatterns": [
          "k_lin",
          "q_lin",
          "a_lin",
          "relation_pri"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "het_in"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "het_norm",
        "label": "Entity-Type Residual & Cross-Schema Meta-Path Mixing",
        "badge": "TYPE NORM MIX",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[|V|, D]",
        "formula": "h_v^{(tau)} = LayerNorm(h_v^{(tau)} + A_proj^{tau}(sigma(m_v)))",
        "summary": "Applies type-specific linear skip connections and LayerNorm across heterogeneous author/paper/venue embeddings.",
        "subModules": [
          "Typed Linear Skip",
          "Schema LayerNorm",
          "Meta-Path Context Mix"
        ],
        "tensorPatterns": [
          "norms",
          "skip"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "het_mp"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "het_head",
        "label": "Target Entity-Type Classifier or Link-Type Scoring Head",
        "badge": "TYPED TARGET HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[|V_target|, C]",
        "formula": "logits_v = TypedHead_{target}(h_v^{(L)})",
        "summary": "Classifies target-type entities (e.g. venue/fraud label) or scores typed heterogeneous edge links.",
        "subModules": [
          "Select Target Type Slice",
          "Typed Linear Proj",
          "Calibrated Entity Logits"
        ],
        "tensorPatterns": [
          "out_lin",
          "classifier"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "het_norm"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "gnn_mp(L * 2 * d^2)"
  },
  {
    "id": "graph.temporal_dynamic_gnn",
    "domainFamily": "graph",
    "title": "Continuous-Time Dynamic Graph Memory (TGN / TGAT / DyRep)",
    "priority": "P4",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.next_event_prediction"
    ],
    "taskHeads": [
      "head.link_prediction",
      "head.node_classification"
    ],
    "modelTypes": [
      "tgn",
      "tgat",
      "dyrep"
    ],
    "architectures": [
      "TGNModel",
      "TGATModel",
      "DyRepModel"
    ],
    "tensorPatterns": [
      "memory\\.memory",
      "time_enc",
      "msg_s"
    ],
    "repoKeywords": [
      "tgn",
      "tgat",
      "dynamic-graph"
    ],
    "stages": [
      {
        "id": "tdg_time",
        "label": "Continuous-Time Harmonic Time-Delta & Interaction Edge Stem",
        "badge": "TIME-DELTA STEM",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B_events, D]",
        "formula": "Phi(dt) = sqrt(1/d) * [cos(w_1*dt), sin(w_1*dt), ...]",
        "summary": "Encodes irregular continuous inter-event timestamps using translation-invariant Bochner Fourier time features.",
        "subModules": [
          "Continuous dt Harmonics",
          "Raw Interaction Msg",
          "Source/Dst Node Pair"
        ],
        "tensorPatterns": [
          "time_encoder"
        ],
        "previewKind": "causal",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "tdg_mem",
        "label": "Per-Node Streaming Memory Vector Bank (TGN / DyRep GRU)",
        "badge": "NODE MEMORY BANK",
        "opKind": "rnn",
        "componentKind": "linear_rnn",
        "shapeExpr": "[|V|, D_mem]",
        "formula": "s_i(t^+) = GRU(s_i(t^-), AggregateLastMessages(i))",
        "summary": "Maintains a compressed evolving memory vector s_i per node that updates instantaneously whenever an interaction event arrives.",
        "subModules": [
          "Last-Message Aggregator",
          "GRU State Update",
          "Memory Refresh Buffer"
        ],
        "tensorPatterns": [
          "memory",
          "msg_agg"
        ],
        "previewKind": "causal",
        "column": "left",
        "edgesFrom": [
          "tdg_time"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "tdg_attn",
        "label": "Temporal-Neighbor Graph Attention Over Recent Interactions",
        "badge": "TEMPORAL GRAPH ATTN",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[B_events, D]",
        "formula": "z_i(t) = TemporalGAT(s_i(t) + x_i, {s_j(t), e_{ij}, Phi(t - t_{ij})})",
        "summary": "Mitigates stale node memories by attending over K most recent temporal neighbors weighted by Fourier recency features.",
        "subModules": [
          "Causal Neighbor Snapshot",
          "Time-Delta Attention",
          "Staleness Correction"
        ],
        "tensorPatterns": [
          "embedding_module",
          "attn"
        ],
        "previewKind": "causal",
        "column": "right",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "tdg_mem"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "tdg_head",
        "label": "Future Interaction Link Probability & Dynamic Node State Head",
        "badge": "FUTURE LINK HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B_events, 1]",
        "formula": "P(edge_uv @ t) = sigmoid(MergeMLP(z_u(t), z_v(t)))",
        "summary": "Predicts real-time next interactions, dynamic fraud links, or shifting user preferences over evolving streams.",
        "subModules": [
          "Source + Dest Pair Merge",
          "Edge Exists Score",
          "Dynamic Event Pred"
        ],
        "tensorPatterns": [
          "link_predictor",
          "classifier"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "tdg_attn"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "gnn_mp(L * 2 * d^2)"
  },
  {
    "id": "graph.geometric_equivariant_gnn",
    "domainFamily": "graph",
    "title": "SE(3)/E(3)-Equivariant Geometric GNN (EGNN / TFN / MACE)",
    "priority": "P4",
    "status": "declarative_preview",
    "taskHeads": [
      "head.molecular_coordinates",
      "head.graph_property"
    ],
    "modelTypes": [
      "egnn",
      "se3_transformer",
      "tfn"
    ],
    "architectures": [
      "EGNNModel",
      "SE3TransformerModel",
      "TFNModel"
    ],
    "tensorPatterns": [
      "coord_mlp",
      "edge_mlp",
      "spherical_harmonics"
    ],
    "repoKeywords": [
      "egnn",
      "se3-transformer",
      "equivariant",
      "e3nn"
    ],
    "stages": [
      {
        "id": "eg_in",
        "label": "Invariant Scalar Embedding & Relative 3D Coordinate Frame",
        "badge": "INV + XYZ COORDS",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[|V|, D], [|V|, 3]",
        "formula": "h_i^{(0)}, r_{ij} = AtomEmb(Z_i), x_i - x_j; d_{ij} = ||r_{ij}||_2",
        "summary": "Separates SE(3)-invariant scalar node types and pairwise distances d_{ij} from equivariant 3D displacement vectors (x_i - x_j).",
        "subModules": [
          "Atom Type Lookup",
          "Pairwise Distance d_{ij}",
          "Radial Basis Expansion"
        ],
        "tensorPatterns": [
          "embedding",
          "rbf"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "eg_mp",
        "label": "E(3)/SE(3)-Equivariant Radial + Vector / Irrep Tensor Message Passing",
        "badge": "EQUIVARIANT MP",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[|V|, D], [|V|, 3]",
        "formula": "m_{ij} = phi_e(h_i, h_j, ||r_{ij}||^2, a_{ij}); x_i' = x_i + sum_j r_{ij} * phi_x(m_{ij})",
        "summary": "Guarantees strict Euclidean symmetry: rotating the input molecule/system rotates predicted 3D vector forces/coords identically while leaving energy invariant.",
        "subModules": [
          "Radial Filter Net",
          "Vector / Irrep Coupling",
          "Coord Force Equiv Update"
        ],
        "tensorPatterns": [
          "egcl",
          "interaction",
          "mace"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "eg_in"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "eg_sci",
        "label": "Invariant Conservation & Higher-Body Spherical Harmonic Mix",
        "badge": "SYMMETRY CONSERVE",
        "opKind": "field",
        "componentKind": "scientific_field",
        "shapeExpr": "[|V|, D]",
        "formula": "E_tot = Sum_i phi_E(h_i^{(L)}); F_i = -nabla_{x_i} E_tot",
        "summary": "Computes many-body invariant energy surfaces and derives conservative physical atomic forces via exact spatial gradients.",
        "subModules": [
          "Scalar Potential Readout",
          "Energy Autodiff Force",
          "SE(3) Exactness"
        ],
        "tensorPatterns": [
          "readout",
          "equivariant_norm"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "eg_mp"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "eg_head",
        "label": "Invariant Energy & Equivariant 3D Force / Coordinate Head",
        "badge": "ENERGY + FORCE",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, 1] + [|V|, 3]",
        "formula": "E_hat, x_or_F_hat = InvScalarHead(h), EquivVecHead(x)",
        "summary": "Outputs physical DFT-accurate molecular energies (scalars) and atomic 3D force vectors or refined coordinates.",
        "subModules": [
          "Total Energy Scalar",
          "3D Force Vector Out",
          "MD / Equilibration Ready"
        ],
        "tensorPatterns": [
          "energy_head",
          "force_head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "eg_sci"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "gnn_mp(L * 2 * d^2)"
  },
  {
    "id": "graph.knowledge_graph_embedding",
    "domainFamily": "graph",
    "title": "Relational Knowledge Graph Scoring (TransE / RotatE / ComplEx)",
    "priority": "P4",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.metric_learning"
    ],
    "taskHeads": [
      "head.link_prediction"
    ],
    "modelTypes": [
      "transe",
      "rotate",
      "complex"
    ],
    "architectures": [
      "TransEModel",
      "RotatEModel",
      "ComplExModel"
    ],
    "tensorPatterns": [
      "entity_embedding",
      "relation_embedding"
    ],
    "repoKeywords": [
      "transe",
      "rotate",
      "knowledge-graph"
    ],
    "stages": [
      {
        "id": "kg_ent",
        "label": "Entity (Head & Tail) Real / Complex Embedding Table Lookup",
        "badge": "ENTITY EMBED TABLE",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B_triples, D_e]",
        "formula": "e_h, e_t = EntityTable[head_id], EntityTable[tail_id]",
        "summary": "Fetches dense entity vectors in R^D (TransE/DistMult) or complex C^D hyperspace (RotatE/ComplEx).",
        "subModules": [
          "Head Entity Table",
          "Tail Entity Table",
          "Unit / Mod Normalization"
        ],
        "tensorPatterns": [
          "entity_embedding"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "kg_rel",
        "label": "Relation Algebraic Operator (Translation / Rotation / Hyperplane)",
        "badge": "RELATION OPERATOR",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B_triples, D_r]",
        "formula": "r_op = RelTable[rel_id] -> h o r (Translate / ComplexPhase)",
        "summary": "Applies each knowledge relation as an algebraic group operation translating or rotating entity h toward candidate tail t.",
        "subModules": [
          "Relation Emb Lookup",
          "Hadamard Phase Rotation",
          "Inverse Relation Dual"
        ],
        "tensorPatterns": [
          "relation_embedding"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "kg_comb",
        "label": "Algebraic Relational Composition & Multi-Hop Triple Interaction",
        "badge": "ALGEBRAIC COMPOSE",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[B_triples, D_e]",
        "formula": "z_pred = TransE(h + r) | RotatE(h * exp(i*theta_r)) | ComplEx(Re<h,r,t*>)",
        "summary": "Composes head + relation pairs cleanly to satisfy 1-to-N, N-to-1, symmetric, and inverse relational algebra patterns.",
        "subModules": [
          "Complex Phase Multiply",
          "Symmetric/Skew Rules",
          "Subgraph Match Context"
        ],
        "tensorPatterns": [
          "interaction"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "kg_ent",
          "kg_rel"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "kg_score",
        "label": "Margin / Self-Adversarial Negative-Sampling Plausibility Scorer",
        "badge": "TRIPLE SCORE HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B_triples, 1]",
        "formula": "score(h, r, t) = gamma - ||z_pred - e_t||_p",
        "summary": "Ranks plausible missing knowledge facts via margin distance against corrupted negative entity samples.",
        "subModules": [
          "L1 / L2 / Dot Distance",
          "Self-Adversarial Negs",
          "Fact Ranking Head"
        ],
        "tensorPatterns": [
          "score"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "kg_comb"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "gnn_mp(L * 2 * d^2)"
  },
  {
    "id": "graph.graph_autoencoder",
    "domainFamily": "graph",
    "title": "Variational & Link-Reconstruction Graph AE (GAE / VGAE)",
    "priority": "P4",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.vae"
    ],
    "trainingObjectives": [
      "objective.reconstruction"
    ],
    "taskHeads": [
      "head.link_prediction"
    ],
    "modelTypes": [
      "gae",
      "vgae"
    ],
    "architectures": [
      "GAEModel",
      "VGAEModel"
    ],
    "tensorPatterns": [
      "conv_mu",
      "conv_logstd"
    ],
    "repoKeywords": [
      "vgae",
      "graph-autoencoder"
    ],
    "stages": [
      {
        "id": "gae_in",
        "label": "Node Feature & Adjacency Input Normalization",
        "badge": "GRAPH INPUT",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[|V|, D_in]",
        "formula": "X_0, A_hat = DropFeat(X), NormAdj(A)",
        "summary": "Prepares node descriptors and symmetric normalized adjacency matrices for unsupervised latent encoding.",
        "subModules": [
          "Node Input Embed",
          "Normalized Adjacency",
          "Edge Mask Split"
        ],
        "tensorPatterns": [
          "conv1"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "gae_enc",
        "label": "Dual-Head GCN Encoder -> Latent Distribution (mu, logvar)",
        "badge": "VGAE ENCODER",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[|V|, D_lat]",
        "formula": "H_shared = ReLU(GCN(X_0, A)); mu = GCN_mu(H), logvar = GCN_lv(H)",
        "summary": "Shares initial graph conv layers before branching into mean and log-variance heads per node.",
        "subModules": [
          "Shared Graph Conv",
          "Latent Mean Head",
          "Latent LogVar Head"
        ],
        "tensorPatterns": [
          "conv_mu",
          "conv_logstd"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "gae_in"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "gae_lat",
        "label": "Node Latent Gaussian Sampling Manifold (KL Regularized)",
        "badge": "GAUSSIAN MANIFOLD",
        "opKind": "latent",
        "componentKind": "vae_encoder",
        "shapeExpr": "[|V|, D_lat]",
        "formula": "Z = mu + exp(0.5 * logvar) * eps; KL(q(Z|X,A) || N(0,I))",
        "summary": "Samples smooth Gaussian node embeddings Z preserving community clusters via KL divergence regularization.",
        "subModules": [
          "Reparameterized Sample",
          "Unit Gaussian KL",
          "Latent Topology"
        ],
        "tensorPatterns": [
          "reparametrize"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "gae_enc"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "gae_dec",
        "label": "Inner-Product Adjacency Matrix Decoder (Link Reconstruction)",
        "badge": "INNER-PROD DECODER",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[|V|, |V|]",
        "formula": "A_hat = sigmoid(Z * Z^T)",
        "summary": "Reconstructs full pairwise edge likelihoods directly from dot products of latent node coordinates.",
        "subModules": [
          "Pairwise Dot Z @ Z^T",
          "Edge Sigmoid Logit",
          "ROC-AUC Link Recon"
        ],
        "tensorPatterns": [
          "decoder"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "gae_lat"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "gnn_mp(L * 2 * d^2)"
  },
  {
    "id": "graph.graph_generation",
    "domainFamily": "graph",
    "title": "Discrete Graph Diffusion & AR Generation (DiGress / GraphRNN)",
    "priority": "P4",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.discrete_diffusion",
      "generative.autoregressive"
    ],
    "modelTypes": [
      "graphrnn",
      "graphvae",
      "digress"
    ],
    "architectures": [
      "DiGressModel",
      "GraphRNNModel",
      "GraphVAEModel"
    ],
    "tensorPatterns": [
      "transition_matrix",
      "graph_transformer",
      "edge_out"
    ],
    "repoKeywords": [
      "digress",
      "graphrnn",
      "graph-diffusion"
    ],
    "stages": [
      {
        "id": "ggen_in",
        "label": "Noisy Discrete Node+Edge State Tensor (G_t = (X_t, E_t))",
        "badge": "NOISY GRAPH STATE",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, N, D_x], [B, N, N, D_e]",
        "formula": "G_t = CategoricalTransition(Q_t, G_0) + StructuralCycles(G_t)",
        "summary": "Embeds corrupted categorical atom/node and bond/edge matrices alongside explicit structural cycle/degree features.",
        "subModules": [
          "Node Categorical Emb",
          "Edge Matrix Embed",
          "Cycle / Eigen Features"
        ],
        "tensorPatterns": [
          "mlp_in_X",
          "mlp_in_E",
          "mlp_in_y"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "ggen_time",
        "label": "Discrete Diffusion Transition Time Schedule",
        "badge": "DIFFUSION STEP",
        "opKind": "embed",
        "componentKind": "timestep_schedule",
        "shapeExpr": "[B, D_t]",
        "formula": "t_emb = Sinusoid(t) -> FiLM_scale_shift(t_emb)",
        "summary": "Encodes discrete denoising step t guiding graph transitions from uniform marginal noise toward valid structures.",
        "subModules": [
          "Step Sinusoid",
          "FiLM Conditioning Scale",
          "Marginal Transition Rate"
        ],
        "tensorPatterns": [
          "time_embed"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "ggen_gt",
        "label": "FiLM-Modulated Edge-Update Graph Transformer (DiGress)",
        "badge": "EDGE-UPDATE GT",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[B, N, D]",
        "formula": "E' = FiLM(Softmax_k(Q_i * K_j * E_{ij}), y_t); X' = FiLM(E', y_t)",
        "summary": "Jointly updates BOTH node embeddings X and all N^2 edge representations E via FiLM-conditioned self-attention while preserving permutation equivariance.",
        "subModules": [
          "Node-Edge Bilinear Attn",
          "FiLM y-Global Mod",
          "Symmetric Edge Refine"
        ],
        "tensorPatterns": [
          "tf_layers"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "n_layers",
        "defaultRepeatCount": 8,
        "edgesFrom": [
          "ggen_in",
          "ggen_time"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "ggen_out",
        "label": "Clean Discrete Node & Symmetric Edge Categorical Head",
        "badge": "GRAPH DENOISE OUT",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N, K_x], [B, N, N, K_e]",
        "formula": "p_X, p_E = Softmax(OutX(X')), Softmax(Symmetrize(OutE(E')))",
        "summary": "Predicts clean node classes and symmetric undirected edge distributions at every diffusion reverse step.",
        "subModules": [
          "Symmetrize Edges",
          "Categorical Logits",
          "Valid Graph Sample"
        ],
        "tensorPatterns": [
          "mlp_out_X",
          "mlp_out_E"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "ggen_gt"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "gnn_mp(L * 2 * d^2)"
  },
  {
    "id": "graph.hierarchical_graph_pooling",
    "domainFamily": "graph",
    "title": "Differentiable Hierarchical Graph Coarsening (DiffPool / TopKPool)",
    "priority": "P4",
    "status": "declarative_preview",
    "taskHeads": [
      "head.graph_property"
    ],
    "modelTypes": [
      "diffpool",
      "topkpool",
      "mincutpool"
    ],
    "architectures": [
      "DiffPoolModel",
      "TopKPoolModel",
      "MinCutPoolModel"
    ],
    "tensorPatterns": [
      "gnn_pool",
      "gnn_embed",
      "score_layer"
    ],
    "repoKeywords": [
      "diffpool",
      "topkpool",
      "mincutpool"
    ],
    "stages": [
      {
        "id": "pool_enc",
        "label": "Fine-Scale Local Node Embedding GNN Block",
        "badge": "FINE-SCALE GNN",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[B, N_k, D]",
        "formula": "Z^{(k)} = GNN_embed(A^{(k)}, X^{(k)})",
        "summary": "Encodes local topology at graph coarsening level k before clustering into super-nodes.",
        "subModules": [
          "Node Message Pass",
          "Scale Feature Norm",
          "Substructure Summary"
        ],
        "tensorPatterns": [
          "gnn_embed"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "pool_coarsen",
        "label": "Learned Soft Cluster Assignment S^{(k)} -> Coarsen Graph (DiffPool)",
        "badge": "DIFFPOOL COARSEN",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_{k+1}, D]",
        "formula": "S^{(k)} = Softmax(GNN_pool(A^{(k)}, X^{(k)})); X' = S^T Z; A' = S^T A S",
        "summary": "Predicts cluster assignment matrix S^{(k)} mapping N_k fine nodes into N_{k+1} coarser communities and transforms both nodes and adjacency cleanly.",
        "subModules": [
          "Assignment GNN S^{(k)}",
          "Super-Node Feature Pool",
          "Coarsened Adj S^T A S"
        ],
        "tensorPatterns": [
          "gnn_pool"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 3,
        "edgesFrom": [
          "pool_enc"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "pool_next",
        "label": "Coarse-Scale Super-Node GNN Hierarchy Stack",
        "badge": "COARSE GNN",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[B, N_final, D]",
        "formula": "Z_coarse = GNN_coarse(A', X')",
        "summary": "Applies message passing across coarsened community super-nodes to capture multi-scale motifs (rings -> functional groups -> whole graph).",
        "subModules": [
          "Super-Node MP",
          "Entropy / Link Aux Loss",
          "Hierarchy Skip Collect"
        ],
        "tensorPatterns": [
          "gnn_coarse"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "pool_coarsen"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "pool_head",
        "label": "Top-Scale Hierarchical Coarsened Graph Readout Head",
        "badge": "HIERARCHICAL HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_classes]",
        "formula": "y = MLP(Concat_or_Readout(Z_coarse))",
        "summary": "Classifies complex hierarchical graphs (proteins, materials, ASTs) from coarse multi-scale representations.",
        "subModules": [
          "Final Cluster Readout",
          "Hierarchical MLP",
          "Graph Classification"
        ],
        "tensorPatterns": [
          "lin1",
          "lin2"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "pool_next"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "gnn_mp(L * 2 * d^2)"
  },
  {
    "id": "graph.hypergraph_network",
    "domainFamily": "graph",
    "title": "High-Order Hypergraph Incidence Network (HGNN / HyperGCN)",
    "priority": "P4",
    "status": "declarative_preview",
    "taskHeads": [
      "head.node_classification"
    ],
    "modelTypes": [
      "hypergcn",
      "hgnn"
    ],
    "architectures": [
      "HGNNModel",
      "HyperGCNModel"
    ],
    "tensorPatterns": [
      "hgc",
      "incidence",
      "edge_weight"
    ],
    "repoKeywords": [
      "hgnn",
      "hypergcn",
      "hypergraph"
    ],
    "stages": [
      {
        "id": "hg_inc",
        "label": "Bipartite Node <-> Hyperedge Incidence Matrix H [|V|, |E_h|]",
        "badge": "HYPEREDGE INCIDENCE",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[|V|, D], [|V|, |E_h|]",
        "formula": "Theta = D_v^{-1/2} * H * W_e * D_e^{-1} * H^T * D_v^{-1/2}",
        "summary": "Constructs normalized node-to-hyperedge incidence matrices allowing one hyperedge to connect K >= 3 nodes simultaneously.",
        "subModules": [
          "Hyperedge Incidence H",
          "Node & Edge Degree Norm",
          "Hyperedge Weight W_e"
        ],
        "tensorPatterns": [
          "H",
          "W"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "hg_v2e",
        "label": "Phase 1: Node -> Hyperedge Spectral / Clique Aggregation",
        "badge": "NODE -> HYPEREDGE",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[|E_h|, D]",
        "formula": "E_feat = D_e^{-1} * H^T * (X * W_1)",
        "summary": "Gathers all member node states belonging to each multi-way hyperedge (co-authors, metabolic reactions, higher-order teams) into hyperedge vectors.",
        "subModules": [
          "Member Node Gather",
          "Hyperedge Norm D_e^{-1}",
          "Set Nonlinearity"
        ],
        "tensorPatterns": [
          "hgconv1"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "hg_inc"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "hg_e2v",
        "label": "Phase 2: Hyperedge -> Node Higher-Order Spectral Propagation",
        "badge": "HYPEREDGE -> NODE",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[|V|, D]",
        "formula": "X^{(l+1)} = sigma(D_v^{-1/2} * H * W_e * E_feat * W_2)",
        "summary": "Broadcasts hyperedge group context back down to constituent member nodes preserving high-order set interactions.",
        "subModules": [
          "Hyperedge Broadcast",
          "Symmetric D_v^{-1/2}",
          "Node Residual"
        ],
        "tensorPatterns": [
          "hgconv2"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "hg_v2e"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "hg_head",
        "label": "Multi-Way Node / Hyperedge Membership Prediction Head",
        "badge": "HYPERGRAPH HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[|V|, C]",
        "formula": "logits = Linear(X^{(L)})",
        "summary": "Predicts node classes or unseen multi-way hyperedge completions across complex set-structured data.",
        "subModules": [
          "Final LayerNorm",
          "Group Task Logits",
          "Multi-Way Prediction"
        ],
        "tensorPatterns": [
          "classifier"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "hg_e2v"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "gnn_mp(L * 2 * d^2)"
  }
] as SubfamilyCatalogEntry[]
