import type { SubfamilyCatalogEntry } from '../../../engine/domains/types'

export const SUBFAMILIES = [
  {
    "id": "classical_ml.decision_tree",
    "domainFamily": "classical_ml",
    "title": "Recursive Axis-Aligned Split Tree (CART / C4.5 Decision Tree)",
    "priority": "P6",
    "status": "optional",
    "taskHeads": [
      "head.sequence_classification",
      "head.forecast_point"
    ],
    "modelTypes": [
      "decision_tree",
      "cart_tree"
    ],
    "architectures": [
      "DecisionTreeClassifier",
      "DecisionTreeRegressor"
    ],
    "tensorPatterns": [],
    "repoKeywords": [
      "decision-tree",
      "cart",
      "c4.5"
    ],
    "stages": [
      {
        "id": "dt_in",
        "label": "Tabular Feature Preparation & Gini / Entropy Impurity Prep",
        "badge": "FEATURE INPUT VECTOR",
        "opKind": "tabular",
        "componentKind": "tabular_attn",
        "shapeExpr": "[B, D_feat]",
        "formula": "X = CastNumericCategories(RawColumns)",
        "summary": "Prepares continuous and ordinal column values for greedy axis-aligned recursive binary partitioning without feature scaling needed.",
        "subModules": [
          "Column Value Pass",
          "Missing Value Route",
          "Impurity Criterion Setup"
        ],
        "tensorPatterns": [
          "feature_importances_"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "width D_enc"
      },
      {
        "id": "dt_split",
        "label": "Greedy Axis-Aligned Recursive Split Threshold Routing (CART / C4.5)",
        "badge": "THRESHOLD ROUTING",
        "opKind": "tree",
        "componentKind": "tabular_tree",
        "shapeExpr": "[B, Depth_nodes]",
        "formula": "Left if x[j*] <= tau* else Right [j*, tau* = argmin_Gini_or_Entropy]",
        "summary": "Traverses a single explicit hierarchy of exact interpretable if-then threshold inequalities from root node down to a terminal leaf.",
        "subModules": [
          "Optimal Feature j* Cut",
          "Gini / MSE Split Gain",
          "Root-to-Leaf Path"
        ],
        "tensorPatterns": [
          "tree_\\.feature",
          "tree_\\.threshold"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "dt_in"
        ],
        "dimExpr": "n_estimators trees, depth<=6"
      },
      {
        "id": "dt_prune",
        "label": "Minimum-Cost-Complexity Leaf Pruning & Feature Importance Norm",
        "badge": "CCP LEAF PRUNING",
        "opKind": "tabular",
        "componentKind": "tabular_attn",
        "shapeExpr": "[B, N_leaves]",
        "formula": "R_alpha(T) = R(T) + alpha * |T_leaves| [Prevent Deep Overfit]",
        "summary": "Prunes weak statistical subtrees via cost-complexity alpha thresholds and computes normalized Gini importance scores across columns.",
        "subModules": [
          "Subtree Pruning Alpha",
          "Node Impurity Gain Sum",
          "Rule Simplification"
        ],
        "tensorPatterns": [
          "ccp_alpha"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "dt_split"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "dt_leaf",
        "label": "Terminal Leaf Empirical Distribution & Rule Path Extraction Head",
        "badge": "LEAF RULE PREDICT",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, C_classes]",
        "formula": "P(y | x) = LeafCounts[leaf(x)] / N_leaf [100% Human-Readable Rule]",
        "summary": "Looks up empirical class counts or mean values in the reached terminal leaf alongside exact verifiable if-else rule explanations.",
        "subModules": [
          "Leaf Bucket Lookup",
          "Empirical Class Counts",
          "If-Else Rule Trace"
        ],
        "tensorPatterns": [
          "tree_\\.value"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "dt_prune"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "tree_ensemble(n_estimators * nodes)"
  },
  {
    "id": "classical_ml.random_forest_extra_trees",
    "domainFamily": "classical_ml",
    "title": "Bootstrap Aggregated Randomized Tree Forest (RandomForest / ExtraTrees)",
    "priority": "P6",
    "status": "optional",
    "taskHeads": [
      "head.sequence_classification"
    ],
    "modelTypes": [
      "random_forest",
      "extra_trees"
    ],
    "architectures": [
      "RandomForestClassifier",
      "ExtraTreesRegressor"
    ],
    "tensorPatterns": [],
    "repoKeywords": [
      "random-forest",
      "extra-trees",
      "bagging"
    ],
    "stages": [
      {
        "id": "rf_in",
        "label": "Bootstrap Sample (Bagging) & Random sqrt(D) Feature Subset Stem",
        "badge": "BAGGING + SUBSPACE",
        "opKind": "tabular",
        "componentKind": "tabular_attn",
        "shapeExpr": "[B, M_trees, D_sub]",
        "formula": "S_k ~ Bootstrap(Train) [Or full dataset + random split thresholds ExtraTrees]",
        "summary": "Decorrelates decision trees by feeding each estimator bootstrap samples and randomly masking candidate columns at every split.",
        "subModules": [
          "Bootstrap Row Mask",
          "Random Feature Subspace",
          "Variance Reduction Init"
        ],
        "tensorPatterns": [
          "estimators_"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "width D_enc"
      },
      {
        "id": "rf_ens",
        "label": "Independent Parallel Decision Tree Forest (B = 100..1000 Trees)",
        "badge": "PARALLEL FOREST",
        "opKind": "tree",
        "componentKind": "tabular_tree",
        "shapeExpr": "[B, B_trees, C]",
        "formula": "h_k(x) = DecisionTree_k(x; subfeatures_k) for k in 1..B_trees [Parallel]",
        "summary": "Evaluates hundreds of deep independent trees concurrently with zero overfitting collapse via independent bagging variance cancellation.",
        "subModules": [
          "Parallel Root-to-Leaf",
          "ExtraTrees Random Cut",
          "Out-of-Bag Calibration"
        ],
        "tensorPatterns": [
          "estimators_",
          "feature_importances_"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "n_estimators",
        "defaultRepeatCount": 100,
        "edgesFrom": [
          "rf_in"
        ],
        "dimExpr": "n_estimators trees, depth<=6"
      },
      {
        "id": "rf_oob",
        "label": "Out-of-Bag Variance Aggregation & Permutation Feature Calibration",
        "badge": "OOB VARIANCE POOL",
        "opKind": "tabular",
        "componentKind": "tabular_attn",
        "shapeExpr": "[B, B_trees, D_feat]",
        "formula": "Var_ens = Cov(Tree_i, Tree_j) * rho -> Decorrelated Forest Pool",
        "summary": "Monitors Out-of-Bag generalization error across left-out ~36.8% bootstrap samples and aggregates variance-calibrated forest weights.",
        "subModules": [
          "36.8% OOB Validation",
          "Inter-Tree Decorrelate",
          "Mean Impurity Gather"
        ],
        "tensorPatterns": [
          "oob_score_"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "rf_ens"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "rf_vote",
        "label": "Uniform Forest Leaf Average / Majority Vote Ensemble Head",
        "badge": "FOREST MAJORITY VOTE",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, C_or_1]",
        "formula": "P(y | x) = (1 / B_trees) * Sum_{k=1..B} TreeProb_k(x)",
        "summary": "Averages empirical leaf probability distributions cleanly across all trees for robust variance-reduced tabular classification & regression.",
        "subModules": [
          "Parallel Leaf Mean",
          "OOB Feature Importance",
          "Stable Forest Output"
        ],
        "tensorPatterns": [
          "classes_"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "rf_oob"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "tree_ensemble(n_estimators * nodes)"
  },
  {
    "id": "classical_ml.gradient_boosted_trees",
    "domainFamily": "classical_ml",
    "title": "Gradient Boosted Decision Trees (XGBoost / LightGBM / CatBoost)",
    "priority": "P6",
    "status": "optional",
    "taskHeads": [
      "head.sequence_classification",
      "head.forecast_point"
    ],
    "modelTypes": [
      "xgboost",
      "lightgbm",
      "catboost"
    ],
    "architectures": [
      "XGBClassifier",
      "LGBMClassifier",
      "CatBoostClassifier"
    ],
    "libraryNames": [
      "sklearn",
      "scikit-learn",
      "xgboost",
      "lightgbm",
      "catboost"
    ],
    "configKeys": [
      "n_estimators",
      "max_depth",
      "learning_rate",
      "booster"
    ],
    "tensorPatterns": [],
    "repoKeywords": [
      "xgboost",
      "lightgbm",
      "catboost"
    ],
    "stages": [
      {
        "id": "cml_in",
        "label": "Pre-Binned Histogram Quantization & Missing-Direction Router Stem",
        "badge": "HISTOGRAM BINNING",
        "opKind": "tabular",
        "componentKind": "tabular_attn",
        "shapeExpr": "[B, D_feat]",
        "formula": "x_bin = Quantize256Bins(x) [O(256) Fast Histogram Split Search]",
        "summary": "Quantizes continuous floats into 256 fast integer bins (LightGBM/XGBoost/CatBoost) with learned default branch routing for missing NaNs.",
        "subModules": [
          "256-Bin Quantile Buckets",
          "Default NaN Direction",
          "CatBoost Ordered Stats"
        ],
        "tensorPatterns": [
          "feature_names"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "width D_enc"
      },
      {
        "id": "cml_ens",
        "label": "Sequential Additive Tree Sequence Fitting 2nd-Order Newton Residuals",
        "badge": "SEQUENTIAL GBDT TREES",
        "opKind": "tree",
        "componentKind": "tabular_tree",
        "shapeExpr": "[B, K_rounds, Leaves]",
        "formula": "Gain = G_L^2/(H_L+lambda) + G_R^2/(H_R+lambda) - (G_L+G_R)^2/(H_L+H_R+lambda) - gamma",
        "summary": "Each new tree sequentially fits negative Loss gradients normalized by exact 2nd-order Taylor Hessians across previous rounds.",
        "subModules": [
          "1st-Order Grad g_i & h_i",
          "L2 Leaf Shrinkage lambda",
          "Leaf-Wise / Symmetric Split"
        ],
        "tensorPatterns": [
          "trees",
          "booster"
        ],
        "previewKind": "causal",
        "repeatCountKey": "n_estimators",
        "defaultRepeatCount": 200,
        "edgesFrom": [
          "cml_in"
        ],
        "dimExpr": "n_estimators trees, depth<=6"
      },
      {
        "id": "cml_shrink",
        "label": "Shrinkage Learning-Rate Step & Early-Stopping Monotonicity Check",
        "badge": "SHRINKAGE + TREESHAP",
        "opKind": "tabular",
        "componentKind": "tabular_attn",
        "shapeExpr": "[B, K_rounds]",
        "formula": "delta_k = eta * f_k(x) [Shrinkage eta in (0.01..0.1) guards overfitting]",
        "summary": "Scales each boosting tree residual smoothly with shrinkage eta and aligns exact polynomial-time TreeSHAP feature attribution paths.",
        "subModules": [
          "Shrinkage Regularize eta",
          "TreeSHAP Path Values",
          "Early-Stop Best Iter"
        ],
        "tensorPatterns": [
          "learning_rate"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "cml_ens"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "cml_out",
        "label": "Learning-Rate Scaled Additive Margin & Link Transform Head",
        "badge": "ADDITIVE MARGIN OUT",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, C_or_1]",
        "formula": "F_K(x) = F_0 + Sum_{k=1..K} eta * f_k(x) -> Sigmoid/Softmax(F_K)",
        "summary": "Accumulates scaled leaf values across K boosting stages and maps final log-odds cleanly to calibrated probabilities or expectations.",
        "subModules": [
          "eta Residual Sum",
          "Exact TreeSHAP Values",
          "Calibrated GBDT Score"
        ],
        "tensorPatterns": [
          "base_score"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "cml_shrink"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "tree_ensemble(n_estimators * nodes)"
  },
  {
    "id": "classical_ml.kernel_methods",
    "domainFamily": "classical_ml",
    "title": "Maximum-Margin Reproducing Kernel Machine (SVM / SVR / Kernel Ridge)",
    "priority": "P6",
    "status": "optional",
    "taskHeads": [
      "head.sequence_classification"
    ],
    "modelTypes": [
      "svm",
      "svr",
      "kernel_ridge"
    ],
    "architectures": [
      "SVC",
      "SVR",
      "KernelRidge"
    ],
    "configKeys": [
      "kernel"
    ],
    "tensorPatterns": [],
    "repoKeywords": [
      "svm",
      "svc",
      "kernel-ridge"
    ],
    "stages": [
      {
        "id": "svm_scale",
        "label": "Affine Feature Standardization & Boundary Scaling Stem",
        "badge": "Z-SCORE FEATURE NORM",
        "opKind": "tabular",
        "componentKind": "tabular_attn",
        "shapeExpr": "[B, D_feat]",
        "formula": "z = (x - mu_train) / sigma_train [Essential for isotropic kernel bandwidth]",
        "summary": "Equalizes column scales so isotropic radial kernel widths gamma weigh Euclidean feature distances uniformly.",
        "subModules": [
          "Mean-Std Scaling",
          "Outlier Norm Guard",
          "Sparse Input Ready"
        ],
        "tensorPatterns": [
          "scaler"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "width D_enc"
      },
      {
        "id": "svm_sv",
        "label": "Learned Margin-Defining Support Vector Dictionary Bank",
        "badge": "SUPPORT VECTOR BANK",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[N_sv, D_feat]",
        "formula": "SV = { (x_i, alpha_i * y_i) : Support Vectors Lying On/Inside Margin }",
        "summary": "Retains only informative boundary-defining training points (Support Vectors) alongside dual Lagrange multipliers alpha_i.",
        "subModules": [
          "Boundary Support Subset",
          "Dual Weights alpha_i y_i",
          "KKT Active Condition"
        ],
        "tensorPatterns": [
          "support_vectors_",
          "dual_coef_"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "svm_scale"
        ],
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "svm_kern",
        "label": "Reproducing Hilbert Kernel Similarity Evaluation (RBF / Poly / Nystrom)",
        "badge": "RBF KERNEL MATRIX",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_sv]",
        "formula": "K(x, x_i) = exp(-gamma * ||x - x_i||_2^2) [Infinite-Dim RKHS Dot Product]",
        "summary": "Measures smooth radial proximity in implicit infinite-dimensional Hilbert space via Gaussian RBF or polynomial kernels without ever materializing infinity-D coordinates.",
        "subModules": [
          "Pairwise L2 Distance",
          "Gaussian exp(-gamma*d^2)",
          "Dual Similarity Mix"
        ],
        "tensorPatterns": [
          "kernel",
          "gamma"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "svm_sv"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "svm_head",
        "label": "Maximum-Margin Decision Hyperplane & Platt Calibration Head",
        "badge": "MAX-MARGIN SVM HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, C_classes]",
        "formula": "f(x) = Sum_{i in SV} alpha_i * y_i * K(x, x_i) + b -> Margin Classifier",
        "summary": "Evaluates signed distance from the maximum-margin boundary hyperplane with optional Platt sigmoid probability calibration.",
        "subModules": [
          "Signed Margin Sum + b",
          "Platt Logistic Calibrate",
          "OvO / OvR Class Vote"
        ],
        "tensorPatterns": [
          "intercept_"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "svm_kern"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "tree_ensemble(n_estimators * nodes)"
  },
  {
    "id": "classical_ml.linear_glm",
    "domainFamily": "classical_ml",
    "title": "Regularized Generalized Linear Model (GLM / Logistic / ElasticNet)",
    "priority": "P6",
    "status": "optional",
    "taskHeads": [
      "head.sequence_classification",
      "head.forecast_point"
    ],
    "modelTypes": [
      "linear_glm",
      "logistic_regression",
      "statsmodels_glm"
    ],
    "architectures": [
      "LogisticRegression",
      "RidgeClassifier",
      "PoissonRegressor"
    ],
    "tensorPatterns": [],
    "repoKeywords": [
      "logistic-regression",
      "linear-glm",
      "statsmodels-glm",
      "elasticnet",
      "ridge"
    ],
    "stages": [
      {
        "id": "glm_in",
        "label": "Design Matrix (Standardized Numerics, One-Hot & Spline Basis Features)",
        "badge": "BASIS + DESIGN MATRIX",
        "opKind": "tabular",
        "componentKind": "tabular_attn",
        "shapeExpr": "[B, P_params]",
        "formula": "Phi(x) = [1, z_1, ..., Splines(x_j), InteractionCrosses]",
        "summary": "Expands clean normalized inputs, categorical dummy contrasts, and smooth spline/polynomial basis columns.",
        "subModules": [
          "Z-Score Scale",
          "Categorical One-Hot Ref",
          "Basis / Spline Expansion"
        ],
        "tensorPatterns": [
          "scaler"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "width D_enc"
      },
      {
        "id": "glm_reg",
        "label": "Convex ElasticNet L1 (Sparsity) + L2 (Shrinkage) Prior Constraint",
        "badge": "L1 / L2 PRIOR NORM",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[P_params, C]",
        "formula": "Penalty(W) = lambda_1 ||W||_1 + 0.5 * lambda_2 ||W||_2^2",
        "summary": "Enforces parsimonious zero-weight feature selection (Lasso L1) alongside collinearity stability (Ridge L2) during IRLS/L-BFGS fitting.",
        "subModules": [
          "Lasso L1 Sparsity",
          "Ridge L2 Conditioning",
          "ElasticNet Tradeoff"
        ],
        "tensorPatterns": [
          "penalty"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "glm_in"
        ],
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "glm_eta",
        "label": "Regularized Convex Linear Predictor eta = w^T x + b",
        "badge": "LINEAR PREDICTOR ETA",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, C_or_1]",
        "formula": "eta = W * Phi(x) + b [Solved globally by IRLS / L-BFGS Newton]",
        "summary": "Evaluates exact linear systematic combinations weighted by globally convex optimal parameter vectors.",
        "subModules": [
          "Linear Dot Predictor",
          "Exact SE & p-Values",
          "Global Convex Optimum"
        ],
        "tensorPatterns": [
          "coef_",
          "intercept_"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "glm_reg"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "glm_link",
        "label": "Exponential-Family Canonical Inverse Link Function Head",
        "badge": "INVERSE LINK -> MU",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, C_or_1]",
        "formula": "E[y | x] = g^{-1}(eta) [Identity, Logistic, Softmax, or exp() Poisson]",
        "summary": "Maps linear systematic predictors smoothly through the canonical exponential-family link onto Gaussian means, probabilities, or Poisson counts.",
        "subModules": [
          "Logistic / Softmax / Exp",
          "Dispersion & Deviance",
          "Confidence Intervals"
        ],
        "tensorPatterns": [
          "link_fn"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "glm_eta"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "tree_ensemble(n_estimators * nodes)"
  },
  {
    "id": "classical_ml.nearest_neighbor",
    "domainFamily": "classical_ml",
    "title": "Non-Parametric k-NN / HNSW Vector Lookup Index",
    "priority": "P6",
    "status": "optional",
    "taskHeads": [
      "head.embedding_pooling"
    ],
    "modelTypes": [
      "knn_index",
      "nearest_centroid"
    ],
    "architectures": [
      "KNeighborsClassifier",
      "HNSWIndexModel"
    ],
    "tensorPatterns": [],
    "repoKeywords": [
      "knn",
      "hnsw",
      "faiss",
      "nearest-neighbor"
    ],
    "stages": [
      {
        "id": "knn_scale",
        "label": "Metric Feature Standardization & Mahalanobis Axis Weighting",
        "badge": "METRIC WEIGHT SCALE",
        "opKind": "tabular",
        "componentKind": "tabular_attn",
        "shapeExpr": "[B, D_feat]",
        "formula": "x_scaled = MetricWeight * (x - mu) / sigma [Equidistant Axis Geometry]",
        "summary": "Equalizes column scales before distance calculation so large-unit features do not dominate neighborhood proximity.",
        "subModules": [
          "Axis Scale Equalizer",
          "Mahalanobis / Cosine Norm",
          "Zero-Param Prep"
        ],
        "tensorPatterns": [
          "scaler"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "width D_enc"
      },
      {
        "id": "knn_idx",
        "label": "Spatial Partition Index Builder (KD-Tree / Ball-Tree / HNSW)",
        "badge": "METRIC SPACE INDEX",
        "opKind": "spatial",
        "componentKind": "spatial_3d",
        "shapeExpr": "[N_corpus, D_feat]",
        "formula": "Index = BuildPartitionIndex(Scale(X_train)) [KD-Tree / BallTree / HNSW]",
        "summary": "Stores all labeled reference examples cleanly inside hierarchical space-partitioning trees or proximity graphs for zero-training inference.",
        "subModules": [
          "KD-Tree / Ball-Tree Build",
          "HNSW Quantized Graph",
          "Axis Hyperplane Cuts"
        ],
        "tensorPatterns": [
          "tree_",
          "effective_metric_"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "knn_scale"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "knn_top",
        "label": "Fast Non-Parametric K-Nearest Distance Search Matrix",
        "badge": "K-NEAREST SEARCH",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[B, K_neighbors]",
        "formula": "N_K(x) = argmin_K_{i in Index} Minkowski_p_or_Cosine(x, x_i)",
        "summary": "Traverses spatial bounding boxes or small-world graph hops to locate exact K closest reference neighbors to query point x.",
        "subModules": [
          "Bounding-Sphere Pruning",
          "Minkowski / Cosine Dist",
          "Top-K Neighbor Gather"
        ],
        "tensorPatterns": [
          "n_neighbors"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "knn_idx"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "knn_agg",
        "label": "Inverse-Distance Weighted Majority Vote / Local Kernel Mean Head",
        "badge": "K-NN VOTE / MEAN HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, C_or_1]",
        "formula": "P(y = c | x) = Sum_{i in N_K(x)} w_i(1/d_i) * I(y_i == c) / Sum_i w_i",
        "summary": "Aggregates neighbor labels or continuous target values weighted by uniform votes or inverse-distance kernels.",
        "subModules": [
          "1 / dist Weight Kernel",
          "Empirical Local Vote",
          "Neighbor Explain Trace"
        ],
        "tensorPatterns": [
          "weights"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "knn_top"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "tree_ensemble(n_estimators * nodes)"
  },
  {
    "id": "classical_ml.gaussian_process",
    "domainFamily": "classical_ml",
    "title": "Exact / Sparse Variational Gaussian Process Posterior (GP)",
    "priority": "P6",
    "status": "optional",
    "taskHeads": [
      "head.forecast_distribution"
    ],
    "modelTypes": [
      "gaussian_process",
      "gp_regressor"
    ],
    "architectures": [
      "GaussianProcessRegressor",
      "SVGPModel"
    ],
    "tensorPatterns": [],
    "repoKeywords": [
      "gaussian-process",
      "svgp",
      "gpytorch"
    ],
    "stages": [
      {
        "id": "gp_in",
        "label": "Training Anchor Points X_train & Kernel Lengthscale Inputs",
        "badge": "ANCHOR X + LENGTHSCALE",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[N_train, D_feat]",
        "formula": "X_train_scaled = (X - mu) / l_lengthscale [ARD Per-Dimension Relevance]",
        "summary": "Scales input coordinates independently per feature using learned Automatic Relevance Determination (ARD) lengthscales.",
        "subModules": [
          "ARD Per-Axis Lengthscale",
          "Training Anchor Set",
          "Noise Variance sigma_n^2"
        ],
        "tensorPatterns": [
          "X_train_",
          "kernel_"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "gp_chol",
        "label": "Cholesky Factorization L L^T = K(X, X) + sigma_n^2 I + Kernel Cross-Cov",
        "badge": "CHOLESKY KERNEL COV",
        "opKind": "field",
        "componentKind": "scientific_field",
        "shapeExpr": "[N_train, N_train]",
        "formula": "L = Cholesky(K_RBF_or_Matern(X, X) + sigma_n^2 I); alpha = L^T \\ (L \\ y)",
        "summary": "Factorizes the positive-definite Gram matrix via numerically stable O(N^3) Cholesky triangles to compute exact Bayesian kernel weights alpha.",
        "subModules": [
          "RBF / Matern Kernel",
          "Cholesky L*L^T Factor",
          "Log Marginal Likelihood"
        ],
        "tensorPatterns": [
          "L_",
          "alpha_"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "gp_in"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "gp_var",
        "label": "Cross-Kernel Schur Complement Epistemic Uncertainty Solver",
        "badge": "SCHUR EPISTEMIC VAR",
        "opKind": "tabular",
        "componentKind": "tabular_attn",
        "shapeExpr": "[B, N_train]",
        "formula": "v = SolveTriangular(L, k_*); sigma^2 = k(x*,x*) - ||v||_2^2",
        "summary": "Computes how far test coordinates lie from observed training anchors via Schur complement reduction in covariance space.",
        "subModules": [
          "Cross-Cov k(X_train, x*)",
          "Triangular Backsolve v",
          "Epistemic Uncertainty"
        ],
        "tensorPatterns": [
          "k_star"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "gp_chol"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "gp_out",
        "label": "Exact Bayesian Posterior Predictive Mean & Epistemic Variance Head",
        "badge": "BAYES MEAN + STDDEV",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, 2]",
        "formula": "mu(x*) = k_*^T alpha; sigma^2(x*) = k(x*,x*) - ||L \\ k_*||_2^2",
        "summary": "Outputs exact Gaussian posterior mean alongside calibrated epistemic uncertainty—widening cleanly outside observed data regions for Bayesian Optimization.",
        "subModules": [
          "Mean k_*^T alpha",
          "Uncertainty Shrink Check",
          "UCB / EI Acquisition"
        ],
        "tensorPatterns": [
          "y_train_mean_"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "gp_var"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "tree_ensemble(n_estimators * nodes)"
  },
  {
    "id": "classical_ml.probabilistic_graphical",
    "domainFamily": "classical_ml",
    "title": "Exact Factor Graph / HMM / Kalman Filter / CRF Inference",
    "priority": "P6",
    "status": "optional",
    "taskHeads": [
      "head.token_classification",
      "head.forecast_distribution"
    ],
    "modelTypes": [
      "bayesian_net",
      "hmm",
      "kalman_filter",
      "crf_graphical"
    ],
    "architectures": [
      "GaussianHMMModel",
      "KalmanFilterTracker",
      "LinearChainCRF",
      "BayesianNetworkModel"
    ],
    "tensorPatterns": [],
    "repoKeywords": [
      "hmm",
      "kalman-filter",
      "crf",
      "bayesian-network"
    ],
    "stages": [
      {
        "id": "pgm_fact",
        "label": "Directed BN / Undirected Factor-Graph Conditional Potential Tables",
        "badge": "FACTOR POTENTIALS",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[N_factors, Card_vars]",
        "formula": "P(X_1..N) = (1 / Z) * prod_a Psi_a(X_clique_a) [Normalized Factor Graph]",
        "summary": "Encodes causal conditional probability tables (Bayesian Networks) or pairwise clique energies (MRF / CRF) cleanly over discrete/Gaussian variables.",
        "subModules": [
          "Local Clique Potentials",
          "Directed / Factor Graph",
          "Log-Potential Energy"
        ],
        "tensorPatterns": [
          "cpds",
          "potentials"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "pgm_mp",
        "label": "Sum-Product / Loopy Belief Propagation Factor <-> Variable Passing",
        "badge": "BELIEF PROPAGATION",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[N_edges, Card]",
        "formula": "m_{a -> i}(x_i) = sum_{X_a \\ x_i} Psi_a(X_a) * prod_{j != i} m_{j -> a}(x_j)",
        "summary": "Passes marginal belief messages bidirectionally between variable nodes and factor cliques until exact (tree) or loopy convergence.",
        "subModules": [
          "Factor-to-Var Sum-Prod",
          "Var-to-Factor Product",
          "Damped Belief Converge"
        ],
        "tensorPatterns": [
          "messages"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_iterations",
        "defaultRepeatCount": 5,
        "edgesFrom": [
          "pgm_fact"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "pgm_evid",
        "label": "Observed Evidence Clamping & Partition Normalization Check",
        "badge": "EVIDENCE CLAMP Z",
        "opKind": "tabular",
        "componentKind": "tabular_attn",
        "shapeExpr": "[N_vars, Card]",
        "formula": "Psi_evid = ClampObserved(X_obs) -> Normalize Partition Z",
        "summary": "Conditions joint factor beliefs cleanly on observed symptoms/measurements while maintaining partition sum conservation.",
        "subModules": [
          "Evidence Node Clamping",
          "D-Separation Routing",
          "Log-Partition Z Check"
        ],
        "tensorPatterns": [
          "evidence"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "pgm_mp"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "pgm_map",
        "label": "Exact Posterior Marginal Beliefs, MAP State & Viterbi Decode Head",
        "badge": "MARGINAL / MAP HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[N_vars, Card]",
        "formula": "b_i(x_i) propto prod_{a in N(i)} m_{a -> i}(x_i); x* = Viterbi_MAP()",
        "summary": "Reads normalized posterior marginal probability tables given clamped evidence observations or computes highest-likelihood structured MAP assignments.",
        "subModules": [
          "Evidence Clamped Cond.",
          "Posterior Beliefs b_i",
          "Viterbi / MAP Decoding"
        ],
        "tensorPatterns": [
          "marginals"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "pgm_evid"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "tree_ensemble(n_estimators * nodes)"
  }
] as SubfamilyCatalogEntry[]
