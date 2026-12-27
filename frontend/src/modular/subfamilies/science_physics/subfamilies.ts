import type { SubfamilyCatalogEntry } from '../../../engine/domains/types'

export const SUBFAMILIES = [
  {
    "id": "science_physics.weather_climate_model",
    "domainFamily": "science_physics",
    "title": "Icosahedral Mesh Weather & Climate Model (GraphCast / WeatherNext2 / Pangu / Aurora)",
    "priority": "P5",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.reconstruction",
      "objective.physics_residual"
    ],
    "taskHeads": [
      "head.forecast_distribution",
      "head.forecast_point"
    ],
    "modelTypes": [
      "weathernext2",
      "graphcast",
      "pangu_weather",
      "fourcastnet",
      "aurora",
      "neural_gcm"
    ],
    "architectures": [
      "WeatherNext2Model",
      "GraphCastModel",
      "AuroraModel",
      "PanguWeatherModel"
    ],
    "configKeys": [
      "mesh_splits",
      "noise_channels",
      "latent_levels"
    ],
    "tensorPatterns": [
      "grid2mesh",
      "mesh_gnn",
      "mesh2grid",
      "earth_attn"
    ],
    "repoKeywords": [
      "weathernext",
      "graphcast",
      "aurora",
      "pangu-weather",
      "fourcastnet",
      "climax",
      "pangu"
    ],
    "stages": [
      {
        "id": "sci_grid2mesh",
        "label": "Lat-Lon Pressure-Level Weather Grid -> Icosahedral Mesh Encoder",
        "badge": "GRID -> MESH GNN",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[N_mesh, D]",
        "formula": "V_mesh = Grid2MeshGNN(WeatherVariables[Lat, Lon, Lev])",
        "summary": "Encodes global multi-variable ERA5 weather grids (wind, geopotential, pressure, temp) onto a multi-resolution icosahedral globe mesh.",
        "subModules": [
          "Lat-Lon Spatial Lift",
          "Directed Grid->Mesh Edges",
          "Spherical Geometry Feat"
        ],
        "tensorPatterns": [
          "grid2mesh_gnn"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "sci_proc",
        "label": "Multi-Mesh Hierarchical Earth Processor / 3D Earth Swin Stack",
        "badge": "MULTI-MESH PROC",
        "opKind": "field",
        "componentKind": "scientific_field",
        "shapeExpr": "[N_mesh, D]",
        "formula": "V_mesh' = MultiMeshMP_16x(V_mesh) [r=0..6 nested subdivisions]",
        "summary": "Propagates synoptic storm systems and Rossby waves across nested coarse-to-fine global mesh resolutions simultaneously.",
        "subModules": [
          "Multi-Scale Mesh Edges",
          "16-Layer Spherical MP",
          "Conservation Residual"
        ],
        "tensorPatterns": [
          "processor_gnn",
          "earth_swin"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 16,
        "edgesFrom": [
          "sci_grid2mesh"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "sci_dyn",
        "label": "Spherical Harmonic & Energy-Consistent Time Integration Step",
        "badge": "PHYSICS STEP",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[N_grid, D_var]",
        "formula": "Delta_State = EquivOrSphericalProj(V_mesh')",
        "summary": "Stabilizes baroclinic dynamics and atmospheric energy balance prior to mapping back onto target weather grids.",
        "subModules": [
          "Local Earth Neighborhood",
          "Global Teleconnection Attn",
          "Physics Norm"
        ],
        "tensorPatterns": [
          "mesh2grid_prep"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "sci_proc"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "sci_mesh2grid",
        "label": "Mesh-to-Grid Autoregressive State Rollout Head",
        "badge": "6H FORECAST HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_lat, N_lon, C_vars]",
        "formula": "State_{t+6h} = State_t + Mesh2GridGNN(V_mesh')",
        "summary": "Maps updated mesh representations back onto regular lat-lon atmospheric grids to output next-6h forecast trajectories.",
        "subModules": [
          "Mesh->Grid Projection",
          "Residual Delta Step",
          "10-Day AR Rollout"
        ],
        "tensorPatterns": [
          "mesh2grid_gnn",
          "output_head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "sci_dyn"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "science_physics.fourier_neural_operator",
    "domainFamily": "science_physics",
    "title": "Fourier Neural Operator (FNO / SFNO / Factorized FNO)",
    "priority": "P5",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.physics_residual",
      "objective.reconstruction"
    ],
    "taskHeads": [
      "head.forecast_point"
    ],
    "modelTypes": [
      "fno",
      "sfno",
      "f_fno"
    ],
    "architectures": [
      "FNOModel",
      "SFNOModel"
    ],
    "configKeys": [
      "modes",
      "n_modes_height"
    ],
    "tensorPatterns": [
      "spectral_conv",
      "rfft",
      "spconv",
      "mlp_skip"
    ],
    "repoKeywords": [
      "fno",
      "sfno",
      "fourier-neural-operator"
    ],
    "stages": [
      {
        "id": "fno_lift",
        "label": "Pointwise Spatial Coordinate + Physical Field Channel Lifting P",
        "badge": "CHANNEL LIFT P(x)",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, D_v, X_1..X_d]",
        "formula": "v_0(x) = Linear_Lift([a(x), grid_coords(x)])",
        "summary": "Concatenates physical grid coordinates with initial PDE boundary fields and lifts pointwise to high-dimensional functional width D_v.",
        "subModules": [
          "Grid Coordinate Mesh",
          "Pointwise Linear P",
          "Channel Expansion"
        ],
        "tensorPatterns": [
          "p",
          "lift",
          "fc0"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "fno_spec",
        "label": "Spectral Fourier Kernel Integral Convolution + Local Linear Bypass",
        "badge": "FFT SPECTRAL CONV",
        "opKind": "field",
        "componentKind": "scientific_field",
        "shapeExpr": "[B, D_v, X_1..X_d]",
        "formula": "v_{l+1}(x) = sigma(W_l v_l(x) + IFFT(R_l * TruncFFT_k(v_l)))",
        "summary": "Transforms fields into k-mode frequency space via d-dimensional FFT, learns complex tensor contractions R_l over low-frequency modes, and adds pointwise linear bypass W_l.",
        "subModules": [
          "d-D Fast Fourier (rFFT)",
          "Low-Mode Tensor Mult R_k",
          "Pointwise Linear Skip W"
        ],
        "tensorPatterns": [
          "spectral_layers",
          "convs",
          "w"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "fno_lift"
        ],
        "dimExpr": "width D_enc",
        "subSteps": [
          {
            "id": "fno_fft",
            "label": "2D/3D Spectral FFT Transform",
            "badge": "FFT",
            "formula": "U_hat = RFFT(u)",
            "shapeExpr": "[B, C, K_x, K_y]",
            "summary": "Maps spatial PDE fields into frequency domain."
          },
          {
            "id": "fno_mul",
            "label": "Low-Mode Linear Multiply & iFFT",
            "badge": "IFFT",
            "formula": "v = IRFFT(R * U_hat[:M])",
            "shapeExpr": "[B, C, H, W]",
            "summary": "Applies resolution-invariant spectral convolution kernels."
          }
        ]
      },
      {
        "id": "fno_res",
        "label": "Resolution-Invariant Nonlinear Spectral Refinement & Normalization",
        "badge": "INVARIANT REFINE",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, D_v, X_1..X_d]",
        "formula": "v_L = LayerNorm(GELU(v_{L-1}) + SpectralResidual)",
        "summary": "Combines fine-scale spatial residuals with global smooth Fourier operators so one trained checkpoint evaluates cleanly on arbitrary finer meshes.",
        "subModules": [
          "Zero-Shot Mesh Scaling",
          "Local Bias Bypass",
          "Activation Smoothness"
        ],
        "tensorPatterns": [
          "mlps",
          "norms"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "fno_spec"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "fno_proj",
        "label": "Resolution-Invariant Operator Output Projection Q(v_L)",
        "badge": "OPERATOR PROJ Q",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, C_out, X_1..X_d]",
        "formula": "u_hat(x) = Linear_2(GELU(Linear_1(v_L(x))))",
        "summary": "Projects spectral function representations pointwise down to physical solution quantities (velocity, pressure, vorticity, wavefields).",
        "subModules": [
          "Two-Layer Pointwise Q",
          "Physical Units Readout",
          "PDE Solution Field"
        ],
        "tensorPatterns": [
          "q",
          "fc1",
          "fc2"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "fno_res"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "fno_spectral(L * modes * W^2)"
  },
  {
    "id": "science_physics.deep_operator_network",
    "domainFamily": "science_physics",
    "title": "Dual Branch-Trunk Operator Learner (DeepONet / POD-DeepONet)",
    "priority": "P5",
    "status": "declarative_preview",
    "taskHeads": [
      "head.forecast_point"
    ],
    "modelTypes": [
      "deeponet",
      "pod_deeponet"
    ],
    "architectures": [
      "DeepONetModel",
      "PODDeepONetModel"
    ],
    "tensorPatterns": [
      "branch_net",
      "trunk_net",
      "bias_last"
    ],
    "repoKeywords": [
      "deeponet",
      "operator-network"
    ],
    "stages": [
      {
        "id": "don_branch",
        "label": "Branch Net: Discretized Input Function Sensors [u(x_1)..u(x_m)]",
        "badge": "BRANCH NET",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, p_basis]",
        "formula": "b_k = BranchMLP_or_CNN([u(x_1), ..., u(x_m)])",
        "summary": "Encodes discrete boundary or forcing measurements sampled at m fixed sensor locations into p basis coefficient weights b_k.",
        "subModules": [
          "Sensor Sample Vector",
          "Branch MLP / ConvNet",
          "p Basis Coefficients b_k"
        ],
        "tensorPatterns": [
          "branch_net",
          "branch"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 4,
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "don_trunk",
        "label": "Trunk Net: Continuous Output Query Coordinate Basis [y = (x, t)]",
        "badge": "TRUNK NET",
        "opKind": "field",
        "componentKind": "scientific_field",
        "shapeExpr": "[N_query, p_basis]",
        "formula": "t_k(y) = TrunkMLP_Smooth([x, y, z, t])",
        "summary": "Evaluates an analytic set of p continuous basis functions t_k(y) at any queried spacetime point without fixed output grids.",
        "subModules": [
          "Continuous Query (x, t)",
          "Fourier Coordinate Emb",
          "p Basis Functions t_k(y)"
        ],
        "tensorPatterns": [
          "trunk_net",
          "trunk"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "defaultRepeatCount": 4,
        "dimExpr": "width D_enc"
      },
      {
        "id": "don_merge",
        "label": "OptionalPOD-Basis Coupling & Modal Normalization",
        "badge": "BASIS COUPLING",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_query, p]",
        "formula": "b_tilde, t_tilde = OperatorNorm(b_k, t_k(y))",
        "summary": "Aligns branch coefficients and spatial trunk eigenfunctions (supporting POD-DeepONet precomputed empirical modes).",
        "subModules": [
          "Modal Normalization",
          "POD Eigenmode Combine",
          "Coordinate Alignment"
        ],
        "tensorPatterns": [
          "bias",
          "pod_basis"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "don_branch",
          "don_trunk"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "don_dot",
        "label": "Universal Inner-Product Operator Basis Contraction Head",
        "badge": "INNER PRODUCT OP",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_query, C_out]",
        "formula": "G(u)(y) = sum_{k=1}^{p} b_k(u) * t_k(y) + b_0",
        "summary": "Contracts branch coefficients against continuous trunk basis functions via inner product to solve arbitrary parametric PDEs.",
        "subModules": [
          "Bilinear Dot Contraction",
          "Continuous Mesh Query",
          "PDE Operator Field"
        ],
        "tensorPatterns": [
          "output_bias",
          "head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "don_merge"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "fno_spectral(L * modes * W^2)"
  },
  {
    "id": "science_physics.graph_neural_operator",
    "domainFamily": "science_physics",
    "title": "Irregular Mesh Graph Integral Operator (MeshGraphNets / GNO / Geo-FNO)",
    "priority": "P5",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.physics_residual",
      "objective.reconstruction"
    ],
    "modelTypes": [
      "gno",
      "geo_fno",
      "meshgraphnets"
    ],
    "architectures": [
      "MeshGraphNetsModel",
      "GNOModel",
      "GeoFNOModel"
    ],
    "tensorPatterns": [
      "mesh_edges",
      "world_edges",
      "kernel_mlp",
      "node_processor"
    ],
    "repoKeywords": [
      "meshgraphnets",
      "gno",
      "geo-fno",
      "cfd-gnn",
      "omol25",
      "facebook/uma",
      "mattergen",
      "mace",
      "equiformer"
    ],
    "stages": [
      {
        "id": "gno_enc",
        "label": "Irregular Mesh Graph + World Proximity Edge Builder (MeshGraphNets)",
        "badge": "MESH + PROXIMITY",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[|V|, D], [|E_M|+|E_W|, D]",
        "formula": "V_0 = NodeMLP(state_t), E_M = EdgeMLP(dx_mesh), E_W = EdgeMLP(dx_world < r)",
        "summary": "Constructs dual edge sets: fixed Lagrangian mesh edges (stress/strain) AND dynamic radius-based proximity collision edges.",
        "subModules": [
          "Mesh Topology Edges",
          "Radius Contact Edges",
          "Relative Coords +Norm"
        ],
        "tensorPatterns": [
          "node_encoder",
          "edge_encoder"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "gno_proc",
        "label": "K-Step Multi-Edge Integral Kernel Processor (Edge + Node MPNN)",
        "badge": "INTEGRAL MPNN",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[|V|, D]",
        "formula": "e' = e + MLP(e, h_u, h_v); h_v' = h_v + MLP(h_v, sum_u e')",
        "summary": "Iteratively evaluates non-linear kernel integrations across irregular geometries and deforming triangular/tetrahedral meshes.",
        "subModules": [
          "Edge Residual Update",
          "Node Scatter Agg",
          "K-Step Kernel Integration"
        ],
        "tensorPatterns": [
          "processor"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_message_passing_steps",
        "defaultRepeatCount": 15,
        "edgesFrom": [
          "gno_enc"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "gno_sci",
        "label": "Momentum, Boundary & Stress Field Consistency Block",
        "badge": "PHYSICS BOUNDARY",
        "opKind": "field",
        "componentKind": "scientific_field",
        "shapeExpr": "[|V|, D]",
        "formula": "h_v = BoundaryCond(h_v, node_type=wall_or_inflow)",
        "summary": "Enforces rigid boundary nodes, inflow Dirichlet constraints, and physical scale invariance.",
        "subModules": [
          "Boundary Type Mask",
          "Galilean Invariance Check",
          "Latent Stress State"
        ],
        "tensorPatterns": [
          "boundary"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "gno_proc"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "gno_dec",
        "label": "Next-Step Velocity / Acceleration / Stress Delta Integrator Head",
        "badge": "EULER INTEGRATOR",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[|V|, D_state]",
        "formula": "x_{t+1} = x_t + dt * v_t + 0.5*dt^2 * DecoderMLP(h_v^{(K)})",
        "summary": "Predicts second-order accelerations and rolls out realistic cloth, airfoil aerodynamics, or structural solid mechanics.",
        "subModules": [
          "Decoder Acceleration MLP",
          "Symplectic Time Step",
          "Irregular Mesh Rollout"
        ],
        "tensorPatterns": [
          "decoder"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "gno_sci"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "fno_spectral(L * modes * W^2)"
  },
  {
    "id": "science_physics.physics_informed_network",
    "domainFamily": "science_physics",
    "title": "Autodiff PDE Residual Coordinate Network (PINN / XPINN / FBPINN)",
    "priority": "P5",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.physics_residual"
    ],
    "modelTypes": [
      "pinn",
      "xpinn",
      "fbpinn"
    ],
    "architectures": [
      "PINNModel",
      "FBPINNModel"
    ],
    "tensorPatterns": [
      "fourier_embed",
      "pde_net",
      "residual_loss"
    ],
    "repoKeywords": [
      "pinn",
      "xpinn",
      "fbpinn",
      "modulus"
    ],
    "stages": [
      {
        "id": "pinn_in",
        "label": "Continuous Spacetime Collocation Points (x, t) + Fourier Features",
        "badge": "FOURIER COORDS",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[N_colloc, D_rff]",
        "formula": "gamma(x) = [cos(2*pi*B*x), sin(2*pi*B*x)] (with grad_x enabled)",
        "summary": "Samples continuous PDE interior, initial, and boundary collocation coordinates with Random Fourier encodings to avoid spectral bias.",
        "subModules": [
          "Interior & BC Points",
          "Random Fourier Basis",
          "Autodiff Input Graph"
        ],
        "tensorPatterns": [
          "fourier",
          "input_layer"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "pinn_mlp",
        "label": "Smooth C^infty Modified ResNet / SIREN Coordinate Field Net",
        "badge": "SMOOTH FIELD MLP",
        "opKind": "field",
        "componentKind": "scientific_field",
        "shapeExpr": "[N_colloc, W]",
        "formula": "h_0 = sigma(W*gamma); h_{l+1} = (1 - Z_l)*U + Z_l*V (tanh/SiLU)",
        "summary": "Passes coordinates cleanly through smooth C^infty activations (tanh, SiLU, sin) so high-order partial derivatives remain well-behaved.",
        "subModules": [
          "C^infty Tanh / Sine Act",
          "PirateNet / Modified ResNet",
          "U/V Skip Gates"
        ],
        "tensorPatterns": [
          "layers",
          "net",
          "u_net",
          "v_net"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "pinn_in"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "pinn_bc",
        "label": "Exact Hard/Soft Boundary & Initial Condition Enforcement",
        "badge": "BOUNDARY ANSATZ",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[N_colloc, C_u]",
        "formula": "u_theta(x, t) = u_bc(x) + D_wall(x) * MLP(h_L)",
        "summary": "Optionally enforces Dirichlet geometry bounds exactly via smooth distance ansatz functions D_wall(x).",
        "subModules": [
          "Distance Weight D(x)",
          "Initial Cond t=0 Blend",
          "Smooth Solution Field"
        ],
        "tensorPatterns": [
          "boundary_layer"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "pinn_mlp"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "pinn_pde",
        "label": "Exact Autodiff Strong-Form PDE Differential Operator Residuals",
        "badge": "AUTODIFF PDE LOSS",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[N_colloc, R_pde]",
        "formula": "r_pde = du/dt + u*(du/dx) - nu*(d^2 u/dx^2) == 0 via backward_grad",
        "summary": "Computes exact analytical spatial/temporal Jacobian & Hessian derivatives via reverse-mode autodiff to enforce Navier-Stokes, Wave, or Heat equations.",
        "subModules": [
          "Exact Autodiff du/dx, d2u/dt2",
          "Strong-Form PDE Residual",
          "Physical Solution u_hat"
        ],
        "tensorPatterns": [
          "output_layer",
          "head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "pinn_bc"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "science_physics.physics_informed_operator",
    "domainFamily": "science_physics",
    "title": "Hybrid Data + Exact PDE Residual Neural Operator (PINO)",
    "priority": "P5",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.physics_residual",
      "objective.reconstruction"
    ],
    "modelTypes": [
      "pino"
    ],
    "architectures": [
      "PINOModel"
    ],
    "tensorPatterns": [
      "fno_blocks",
      "exact_fourier_grad"
    ],
    "repoKeywords": [
      "pino",
      "physics-informed-operator"
    ],
    "stages": [
      {
        "id": "pino_in",
        "label": "Initial Condition Function Field + Grid Coordinates",
        "badge": "INIT COND + COORDS",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, D_v, X, Y, T]",
        "formula": "v_0 = Lift([u_0(x), coords(x, t)])",
        "summary": "Pairs arbitrary initial PDE states with full spatiotemporal discretization grids for zero-shot multi-instance solving.",
        "subModules": [
          "Initial Field Sample",
          "Spacetime Coords",
          "Channel Lift"
        ],
        "tensorPatterns": [
          "fc0"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "pino_fno",
        "label": "Spatiotemporal Fourier Neural Operator Backbone (FNO / SFNO)",
        "badge": "3D SPECTRAL FNO",
        "opKind": "field",
        "componentKind": "scientific_field",
        "shapeExpr": "[B, D_v, X, Y, T]",
        "formula": "v_{l+1} = sigma(W v_l + IFFT3(R_l * FFT3(v_l)))",
        "summary": "Evolves candidate solution fields simultaneously across all spatial and temporal Fourier modes in one parallel forward sweep.",
        "subModules": [
          "3D Space-Time FFT",
          "Complex Tensor Weights",
          "Linear Grid Bypass"
        ],
        "tensorPatterns": [
          "convs",
          "ws"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "pino_in"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "pino_proj",
        "label": "Operator Solution Projection Head",
        "badge": "SOLUTION FIELD Q",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, C_out, X, Y, T]",
        "formula": "u_hat(x, t) = Proj_Q(v_L)",
        "summary": "Projects smooth operator feature grids back to physical quantities (pressure, velocity, vorticity).",
        "subModules": [
          "Pointwise Linear Q",
          "Smooth Spatial Grid",
          "Boundary Padding Check"
        ],
        "tensorPatterns": [
          "fc1",
          "fc2"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "pino_fno"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "pino_grad",
        "label": "Exact Pseudo-Spectral / Fourier Derivative Physics Residual Head",
        "badge": "FOURIER PDE LOSS",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, R_pde, X, Y, T]",
        "formula": "du_dx = IFFT(i * k_x * FFT(u_hat)); R = PDE(u_hat, du_dt, du_dx)",
        "summary": "Computes exact machine-precision spatial derivatives in Fourier space without finite-difference truncation error, combining data loss with PDE constraints.",
        "subModules": [
          "Spectral i*k Derivatives",
          "Data + Physics Dual Loss",
          "Fine-Mesh Test Refine"
        ],
        "tensorPatterns": [
          "physics_loss"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "pino_proj"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "fno_spectral(L * modes * W^2)"
  },
  {
    "id": "science_physics.neural_differential_equation",
    "domainFamily": "science_physics",
    "title": "Continuous-Time Neural ODE / CDE / SDE Integrator",
    "priority": "P5",
    "status": "declarative_preview",
    "modelTypes": [
      "neural_ode",
      "neural_cde",
      "latent_sde"
    ],
    "architectures": [
      "NeuralODEModel",
      "NeuralCDEModel",
      "LatentSDEModel"
    ],
    "tensorPatterns": [
      "odefunc",
      "vector_field",
      "diffusion_net",
      "adjoint"
    ],
    "repoKeywords": [
      "neural-ode",
      "neural-cde",
      "latent-sde",
      "torchdiffeq"
    ],
    "stages": [
      {
        "id": "node_in",
        "label": "Initial Latent State z(t_0) + Continuous Control Path Spline",
        "badge": "STATE + PATH SPLINE",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, D_z]",
        "formula": "z_0 = Enc(x_0); X_t = CubicHermiteSpline(obs_irregular)",
        "summary": "Constructs differentiable continuous path splines over irregularly sampled measurements to anchor the continuous dynamical state.",
        "subModules": [
          "State Encoder",
          "Hermite Control Spline",
          "Continuous Time Index"
        ],
        "tensorPatterns": [
          "encoder",
          "spline"
        ],
        "previewKind": "causal",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "node_vf",
        "label": "Autonomous / Controlled Vector Field f_theta(z, t) & Diffusion SDE",
        "badge": "VECTOR FIELD f(z,t)",
        "opKind": "field",
        "componentKind": "scientific_field",
        "shapeExpr": "[B, D_z]",
        "formula": "dz = f_theta(z, t) dt + g_theta(z, t) dW_t [or f_cde(z) dX_t]",
        "summary": "Parameterizes instantaneous continuous state velocity dz/dt (or stochastic Brownian drift/diffusion for Neural SDEs).",
        "subModules": [
          "Drift Net f_theta(z,t)",
          "Optional Diffusion g_theta",
          "Lipschitz Bounded Net"
        ],
        "tensorPatterns": [
          "func",
          "vector_field"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 3,
        "edgesFrom": [
          "node_in"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "node_solve",
        "label": "Adaptive Runge-Kutta (Dopri5) ODE Solver Loop",
        "badge": "ADAPTIVE DOPRI5",
        "opKind": "attention",
        "componentKind": "dit_block",
        "shapeExpr": "[B, T_eval, D_z]",
        "formula": "z(t_1) = z(t_0) + integral_{t_0}^{t_1} f_theta(z(s), s) ds",
        "summary": "Takes adaptive Runge-Kutta step sizes matching local stiffness and computes exact gradients in O(1) memory via the reverse Adjoint method.",
        "subModules": [
          "4th/5th-Order Tableau",
          "Error-Controlled dt Step",
          "Reverse Adjoint Sensitivities"
        ],
        "tensorPatterns": [
          "odesolver",
          "adjoint"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 5,
        "edgesFrom": [
          "node_vf"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "node_out",
        "label": "Continuous Trajectory Observation Decoder Head",
        "badge": "TRAJECTORY OUT",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, T_eval, D_obs]",
        "formula": "y_hat(t_i) = Decoder(z(t_i))",
        "summary": "Queries latent continuous trajectory z(t) at arbitrary timestamps t_i to predict measurements or clinical dynamics.",
        "subModules": [
          "Arbitrary-t Query",
          "Decoder Proj",
          "Irregular Trajectory Out"
        ],
        "tensorPatterns": [
          "decoder"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "node_solve"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "science_physics.learned_dynamics_surrogate",
    "domainFamily": "science_physics",
    "title": "Amortized Autoregressive Physics Rollout Surrogate (UNet / GNN / ViT Surrogate)",
    "priority": "P5",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.reconstruction",
      "objective.physics_residual"
    ],
    "modelTypes": [
      "physics_surrogate",
      "cfd_surrogate"
    ],
    "architectures": [
      "PhysicsSurrogateModel",
      "MPPDESolver"
    ],
    "tensorPatterns": [
      "time_bundle",
      "pushforward",
      "rollout_net"
    ],
    "repoKeywords": [
      "mppde",
      "physics-surrogate",
      "arena",
      "well"
    ],
    "stages": [
      {
        "id": "sur_in",
        "label": "Multi-Field Physical History Stack + Rollout Noise Stabilization",
        "badge": "HISTORY + NOISE",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, T_hist*C, H, W]",
        "formula": "X_in = Concat(u_{t-k:t} + N(0, sigma_train), GeometryMask, Constants)",
        "summary": "Conditions on past field snapshots with training-time pushforward noise injection to keep multi-hundred-step rollouts stable.",
        "subModules": [
          "History Frame Stack",
          "Geometry / Obstacle Mask",
          "Pushforward Stabilization"
        ],
        "tensorPatterns": [
          "input_conv",
          "stem"
        ],
        "previewKind": "causal",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "sur_core",
        "label": "Multi-Scale U-Net / FNO / ViT PDE Surrogate Backbone",
        "badge": "SURROGATE CORE",
        "opKind": "conv",
        "componentKind": "unet_down",
        "shapeExpr": "[B, D, H/8, W/8]",
        "formula": "H = SurrogateBackbone(X_in, dt_cond, Re_param)",
        "summary": "Predicts multi-scale PDE state transitions across turbulent wakes, plasma tokamaks, or heat diffusion in milliseconds.",
        "subModules": [
          "Conditioned Conv / ViT",
          "Multi-Scale Skip Bridges",
          "Time-Step Conditioning"
        ],
        "tensorPatterns": [
          "down_blocks",
          "blocks"
        ],
        "previewKind": "causal",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 8,
        "edgesFrom": [
          "sur_in"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "sur_up",
        "label": "Physics-Conserving Spatial Decoder & Divergence Check",
        "badge": "DECODER U-NET",
        "opKind": "conv",
        "componentKind": "unet_up",
        "shapeExpr": "[B, C, H, W]",
        "formula": "Delta_u = UpDecoder(H) -> FluxLimiter(Delta_u)",
        "summary": "Restores full grid resolution via multi-scale upsampling skips and enforces conservative boundary flux or divergence conditions.",
        "subModules": [
          "Up-Block Skip Merge",
          "Flux / Boundary Check",
          "Residual State Delta"
        ],
        "tensorPatterns": [
          "up_blocks"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "sur_core"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "sur_out",
        "label": "Autoregressive Next-Step Physical Trajectory Head",
        "badge": "ROLLOUT STEP",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, C, H, W]",
        "formula": "u_{t+dt} = u_t + Delta_u",
        "summary": "Steps simulated PDE state forward by delta_t cleanly, enabling 1000x faster interactive digital twins.",
        "subModules": [
          "State Delta Residual",
          "Clamped Boundary",
          "Interactive Next-Step Frame"
        ],
        "tensorPatterns": [
          "out_conv"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "sur_up"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "science_physics.differentiable_simulator",
    "domainFamily": "science_physics",
    "title": "Hybrid Analytic Physics Engine + Neural Corrector (DiffTaichi / Warp / Brax)",
    "priority": "P5",
    "status": "declarative_preview",
    "modelTypes": [
      "diff_simulator",
      "difftaichi",
      "solver_in_loop"
    ],
    "architectures": [
      "DifferentiablePhysicsModel"
    ],
    "tensorPatterns": [
      "physics_solver",
      "neural_corrector",
      "residual_force"
    ],
    "repoKeywords": [
      "difftaichi",
      "solver-in-the-loop",
      "differentiable-physics"
    ],
    "stages": [
      {
        "id": "dsim_st",
        "label": "Physical State (Coords, Velocity, Contacts, Fluid Grid) + Controls",
        "badge": "SIM STATE + CTRL",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, N_dof]",
        "formula": "s_t = [q_pos, q_vel, field_vars], a_t = Controls",
        "summary": "Represents exact physical rigid/soft-body degrees of freedom and external motor/actuator inputs inside a differentiable computation tape.",
        "subModules": [
          "Generalized Coords q",
          "Velocities + Contacts",
          "Control Inputs a_t"
        ],
        "tensorPatterns": [
          "state_in"
        ],
        "previewKind": "causal",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "dsim_ana",
        "label": "Analytic Symplectic / XPBD / Navier-Stokes Physics Solver Kernel",
        "badge": "ANALYTIC SOLVER",
        "opKind": "field",
        "componentKind": "scientific_field",
        "shapeExpr": "[B, N_dof]",
        "formula": "s_{t+dt}^{phys} = SymplecticEuler_or_XPBD(s_t, a_t, theta_phys)",
        "summary": "Executes exact differentiable classical mechanics (contacts, collisions, gravity, rigid inertia) with analytical adjoint derivatives.",
        "subModules": [
          "Symplectic Time Integrator",
          "Diff LCP Contact Solve",
          "Conservation Prior"
        ],
        "tensorPatterns": [
          "analytic_step"
        ],
        "previewKind": "causal",
        "column": "left",
        "defaultRepeatCount": 3,
        "edgesFrom": [
          "dsim_st"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "dsim_nn",
        "label": "Neural Subgrid Friction / Unmodeled Residual Force Corrector",
        "badge": "RESIDUAL FORCE NN",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[B, N_dof]",
        "formula": "f_res = ResidualGNN_or_MLP(s_t, a_t)",
        "summary": "Predicts complex aerodynamics, non-linear friction, or unmodeled fluid turbulence forces that rigid analytical equations miss.",
        "subModules": [
          "Subgrid Friction MLP",
          "Deformable Residual",
          "Data-Driven Correction"
        ],
        "tensorPatterns": [
          "residual_net"
        ],
        "previewKind": "causal",
        "column": "right",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "dsim_st"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "dsim_out",
        "label": "Hybrid Coupled Rollout & Analytical System-ID Gradient Head",
        "badge": "HYBRID ROLLOUT",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, H_steps, N_dof]",
        "formula": "s_{t+1} = s_{t+dt}^{phys} + dt * M^{-1} * f_res -> Backprop(theta, pi)",
        "summary": "Flows exact end-to-end physics gradients backward through time to tune unknown mass/friction parameters or train fast optimal control policies.",
        "subModules": [
          "Hybrid Physics + NN Combine",
          "Trajectory Loss Tape",
          "Analytical Policy Grads"
        ],
        "tensorPatterns": [
          "out_proj"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "dsim_ana",
          "dsim_nn"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "science_physics.quantum_classical_hybrid",
    "domainFamily": "science_physics",
    "title": "Parameterized Variational Quantum Circuit Hybrid (VQC / QNN)",
    "priority": "P6",
    "status": "declarative_preview",
    "modelTypes": [
      "vqc_quantum",
      "qnn_hybrid"
    ],
    "architectures": [
      "VariationalQuantumClassifier",
      "HybridQNNModel"
    ],
    "configKeys": [
      "num_qubits",
      "ansatz_layers"
    ],
    "tensorPatterns": [
      "theta_ansatz",
      "q_layer",
      "classical_pre"
    ],
    "repoKeywords": [
      "qnn",
      "vqc",
      "pennylane",
      "qiskit"
    ],
    "stages": [
      {
        "id": "qnn_pre",
        "label": "Classical Neural Feature Compressor -> Quantum Rotation Angles",
        "badge": "CLASSICAL -> ANGLES",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, Q_qubits]",
        "formula": "phi = pi * tanh(MLP(x_in)) in [-pi, pi]^{Q}",
        "summary": "Reduces classical images, molecules, or time series down to Q compact Pauli rotation angles prepared for qubit state encoding.",
        "subModules": [
          "Classical Feature Net",
          "Scaled Angle Map [-pi, pi]",
          "Angle / Amplitude Encode"
        ],
        "tensorPatterns": [
          "classical_pre",
          "fc_in"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "qnn_pqc",
        "label": "Parameterized Entangling Variational Quantum Ansatz U(theta)",
        "badge": "VARIATIONAL ANSATZ",
        "opKind": "field",
        "componentKind": "scientific_field",
        "shapeExpr": "[2^Q] Complex Hilb",
        "formula": "|psi(theta)> = prod_l [CNOT_ring * R_Y(theta_{l,2}) * R_Z(theta_{l,1})] U_enc(phi)|0>^Q",
        "summary": "Evolves quantum superposition states across Q qubits via alternating learnable single-qubit SU(2) rotations and entangling CNOT/CZ ladder gates.",
        "subModules": [
          "Data Re-Uploading R_X/R_Z",
          "Entangling CNOT/CZ Ladder",
          "Unitary U(theta) Layers"
        ],
        "tensorPatterns": [
          "qnode",
          "ansatz",
          "qlayer"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "n_layers",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "qnn_pre"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "qnn_meas",
        "label": "Observable Pauli Expectation Readout & Parameter-Shift Grads",
        "badge": "PAULI EXPECTATION",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, Q_qubits]",
        "formula": "z_k = <psi(theta) | Z_k | psi(theta)>; dL/dtheta via f(theta +/- pi/2)",
        "summary": "Measures expectation values across local Pauli-Z/X/Y observables and computes exact quantum gradients on simulators or real QPUs via Parameter-Shift.",
        "subModules": [
          "Pauli-<Z_k> Measurement",
          "Shot Noise Estimation",
          "Parameter-Shift Rule"
        ],
        "tensorPatterns": [
          "observables"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "qnn_pqc"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "qnn_obs",
        "label": "Classical Post-Processing Classifier / Ground-State Energy Head",
        "badge": "CLASSICAL POST HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_out]",
        "formula": "y_hat = ClassicalPostMLP(z_1..z_Q) [or E = sum_j c_j <H_j>]",
        "summary": "Combines quantum measurement statistics linearly or through a tiny classical head for VQE ground-state chemistry or QML classification.",
        "subModules": [
          "Hamiltonian Energy Sum",
          "Classical Post Linear",
          "Hybrid Output Pred"
        ],
        "tensorPatterns": [
          "classical_post",
          "classifier"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "qnn_meas"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  }
] as SubfamilyCatalogEntry[]
