import type { SubfamilyCatalogEntry } from '../../../engine/domains/types'

export const SUBFAMILIES = [
  {
    "id": "robotics_control.vla_robotics",
    "domainFamily": "robotics_control",
    "title": "Tokenized Vision-Language-Action Backbone (OpenVLA / RT-2 / Octo / SmolVLA)",
    "priority": "P5",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.imitation_learning",
      "objective.causal_next_token"
    ],
    "taskHeads": [
      "head.action_sequence"
    ],
    "compatibilityAliases": [
      "control.rl_decision_policy"
    ],
    "modelTypes": [
      "openvla",
      "rt2",
      "octo",
      "smolvla",
      "gr00t_n1",
      "gr00t_n1_5"
    ],
    "architectures": [
      "OpenVLAForActionPrediction",
      "OctoModel",
      "SmolVLAPolicy"
    ],
    "libraryNames": [
      "lerobot"
    ],
    "tensorPatterns": [
      "vision_backbone",
      "projector",
      "language_model",
      "action_bins"
    ],
    "pipelineTags": [
      "robotics"
    ],
    "repoKeywords": [
      "openvla",
      "rt-2",
      "octo",
      "smolvla",
      "gr00t",
      "octo-base",
      "act_aloha",
      "physical-intelligence/fast",
      "dexter-1"
    ],
    "stages": [
      {
        "id": "rob_vis",
        "label": "Multi-Camera Wrist + Third-Person ViT Stem & Projector",
        "badge": "MULTI-CAM VIT",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, N_vis, D]",
        "formula": "Z_vis = Projector(ViT_Concat([WristCam, FrontCam]))",
        "summary": "Encodes egocentric wrist and workspace camera observations cleanly via SigLIP/CLIP towers into VLM width D.",
        "subModules": [
          "Wrist + Third-Person Patch",
          "Spatial Projector MLP",
          "2D Spatial Awareness"
        ],
        "tensorPatterns": [
          "vision_backbone",
          "projector"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "rob_obs",
        "label": "Natural-Language Instruction + Proprioceptive Joint State Stem",
        "badge": "LANG + PROPRIO",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, L_inst, D]",
        "formula": "E_cmd = TextEmbed(instruction) + LinearProj(q_joints)",
        "summary": "Tokenizes open-vocabulary task commands (\"pick up the yellow bowl\") alongside robot end-effector proprioception.",
        "subModules": [
          "Text Command Tokens",
          "6/7-DoF Joint State",
          "Action Placeholder Slots"
        ],
        "tensorPatterns": [
          "embed_tokens",
          "proprio_proj"
        ],
        "previewKind": "causal",
        "column": "right",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "rob_backbone",
        "label": "Pretrained Vision-Language Causal Backbone Stack (OpenVLA)",
        "badge": "VLA LLM BACKBONE",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, S, D]",
        "formula": "H = CausalVLM_L(Concat(Z_vis, E_cmd))",
        "summary": "Reuses broad semantic world reasoning and visual affordance priors from large pretrained VLM decoders.",
        "subModules": [
          "Joint Vision-Language Attn",
          "SwiGLU Manipulation MLP",
          "Pretrained Affordance Carry"
        ],
        "tensorPatterns": [
          "language_model\\.layers"
        ],
        "previewKind": "causal",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 32,
        "edgesFrom": [
          "rob_vis",
          "rob_obs"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "rob_action",
        "label": "Discretized 256-Bin 7-DoF Robot Action Detokenizer Head",
        "badge": "7-DOF ACTION TOK",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_bins*7]",
        "formula": "a_t = Unbin256(ArgmaxLast256Vocab(LM_Head(H))) -> [dx, dy, dz, dr, dp, dyaw, grip]",
        "summary": "Predicts discretized least-used vocab token IDs representing quantized 7-DoF end-effector deltas and unbins them to continuous motor commands.",
        "subModules": [
          "Action Vocab Logits (256-Bin)",
          "Unbin Continuous Range",
          "7-DoF Delta + Gripper"
        ],
        "tensorPatterns": [
          "lm_head",
          "action_head"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "rob_backbone"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "robotics_control.vla_flow_expert",
    "domainFamily": "robotics_control",
    "title": "VLM + Continuous Flow-Matching Action Expert (Pi0 / Pi0.5)",
    "priority": "P5",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.flow_matching"
    ],
    "trainingObjectives": [
      "objective.imitation_learning"
    ],
    "taskHeads": [
      "head.action_sequence"
    ],
    "modelTypes": [
      "pi0",
      "pi05"
    ],
    "architectures": [
      "Pi0Policy",
      "Pi05Policy"
    ],
    "configKeys": [
      "chunk_size",
      "max_action_dim",
      "action_expert"
    ],
    "tensorPatterns": [
      "paligemma_with_expert",
      "gemma_expert",
      "action_in_proj",
      "action_out_proj"
    ],
    "pipelineTags": [
      "robotics"
    ],
    "repoKeywords": [
      "pi0",
      "pi05",
      "physical-intelligence"
    ],
    "stages": [
      {
        "id": "pi_vlm",
        "label": "PaliGemma / VLM Multi-Camera Semantic Encoder (Frozen/Tuned KV Cache)",
        "badge": "VLM KV CONDITION",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, S_vlm, D_vlm]",
        "formula": "K_vlm, V_vlm = VLM_Layers(Concat(SigLIP(Cameras), PromptText))",
        "summary": "Computes high-level semantic grounding and object affordances once per observation and caches K/V states for fast action flow loops.",
        "subModules": [
          "SigLIP Camera Towers",
          "Prompt Language Ground",
          "KV-Cache Handoff"
        ],
        "tensorPatterns": [
          "paligemma_with_expert\\.paligemma"
        ],
        "previewKind": "causal",
        "column": "left",
        "defaultRepeatCount": 18,
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "pi_state",
        "label": "Robot Proprioception + Flow-Noised Action Horizon Interpolant",
        "badge": "PROPRIO + FLOW IN",
        "opKind": "embed",
        "componentKind": "timestep_schedule",
        "shapeExpr": "[B, H_chunk, D_exp]",
        "formula": "A_t = (1 - t)*eps + t*A_0 + Sinusoid(t); q_tok = Proj(q_proprio)",
        "summary": "Combines current joint angles with rectified-flow noisy action chunk tokens ahead of high-frequency 50Hz motor integration.",
        "subModules": [
          "Joint Angle / Grip State",
          "50Hz Noisy Action Horizon",
          "Continuous Flow t Embed"
        ],
        "tensorPatterns": [
          "state_proj",
          "action_in_proj",
          "time_mlp"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "pi_exp",
        "label": "50Hz Gemma Action-Expert Transformer (Cross-Attending VLM KV Cache)",
        "badge": "ACTION FLOW EXPERT",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, H_chunk, D_exp]",
        "formula": "v_theta = ActionExpert_JointAttn(Q=A_t, K_V=[K_vlm, q_tok, A_t])",
        "summary": "Dedicated lightweight mixture-of-transformers expert shares attention directly with cached VLM K/V pairs while evolving at 50Hz real-time control.",
        "subModules": [
          "VLM-to-Expert Shared Attn",
          "AdaRMS / Timestep Cond",
          "SwiGLU Motor Expert"
        ],
        "tensorPatterns": [
          "gemma_expert",
          "action_expert"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 18,
        "edgesFrom": [
          "pi_vlm",
          "pi_state"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "pi_out",
        "label": "Continuous K-Step Action Chunk Integration Policy Head (pi0 / pi0.5)",
        "badge": "FLOW ACTION CHUNK",
        "opKind": "action",
        "componentKind": "action_policy",
        "shapeExpr": "[B, H_chunk=50, D_act]",
        "formula": "A_hat = IntegrateODE_{t: 0->1}(A_t + dt * v_theta) -> LinearOut(A_1)",
        "summary": "Integrates 10 Euler flow steps in ~10ms to emit dexterous 50-step bi-manual trajectories (folding laundry, bussing tables).",
        "subModules": [
          "10-Step Euler Motor ODE",
          "Smooth Chunk Projection",
          "50Hz Joint Velocity Out"
        ],
        "tensorPatterns": [
          "action_out_proj"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "pi_exp"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "robotics_control.action_chunking_transformer",
    "domainFamily": "robotics_control",
    "title": "Action Chunking CVAE Transformer (ACT / Mobile ALOHA)",
    "priority": "P5",
    "status": "verified_template",
    "generativeParadigms": [
      "generative.vae"
    ],
    "trainingObjectives": [
      "objective.imitation_learning"
    ],
    "taskHeads": [
      "head.action_sequence"
    ],
    "modelTypes": [
      "act",
      "aloha_act"
    ],
    "architectures": [
      "ACTPolicy",
      "ACTModel"
    ],
    "tensorPatterns": [
      "vae_encoder",
      "encoder\\.layers",
      "decoder\\.layers",
      "action_head"
    ],
    "pipelineTags": [
      "robotics"
    ],
    "repoKeywords": [
      "act",
      "aloha",
      "lerobot"
    ],
    "stages": [
      {
        "id": "act_cvae",
        "label": "CVAE Trajectory Style Encoder -> Latent z_style (Training Multimodal)",
        "badge": "CVAE STYLE LATENT",
        "opKind": "latent",
        "componentKind": "vae_encoder",
        "shapeExpr": "[B, D_z=32]",
        "formula": "q(z | q_0, a_{1:K}) = CVAE_BERT([CLS_z, q_0, a_{1:K}]) -> z ~ N(mu, sigma)",
        "summary": "Captures multi-modal human demonstration styles into a compact 32-d latent vector z so inference avoids blurry averaged trajectories.",
        "subModules": [
          "Joint + Demo Sequence",
          "CLS Style Encoder",
          "KL Style Bottleneck z"
        ],
        "tensorPatterns": [
          "encoder",
          "latent_out_proj"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "width D_enc"
      },
      {
        "id": "act_obs",
        "label": "ResNet Multi-Camera Feature Maps + 2D SinPos + Proprio Token",
        "badge": "RESNET CAMERAS",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, N_cam*H*W+2, D]",
        "formula": "Z_obs = Flatten2D(ResNet18(Cameras) + SinPos2D) + [q_joint ; z_style]",
        "summary": "Flattens spatial RGB backbone maps alongside joint states and style latent z into encoder sequence memory.",
        "subModules": [
          "Multi-Cam ResNet18",
          "2D Spatial Sinusoid",
          "Joint + z_style Prefix"
        ],
        "tensorPatterns": [
          "backbones",
          "input_proj"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "act_ed",
        "label": "ACT Non-Causal Encoder + K-Query Action Chunk Cross-Attn Decoder",
        "badge": "ACT CHUNK DECODER",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, K_chunk, D]",
        "formula": "H_act = DETR_Decoder(Q=LearnedPosQueries_{1:K}, K_V=Encoder(Z_obs))",
        "summary": "Uses K=100 learned fixed positional queries in parallel (DETR-style) to decode an entire coherent K-step action sequence in one shot.",
        "subModules": [
          "K-Step Fixed Queries",
          "Parallel Observation XAttn",
          "Coherent Chunk Context"
        ],
        "tensorPatterns": [
          "transformer\\.encoder",
          "transformer\\.decoder"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "dec_layers",
        "defaultRepeatCount": 7,
        "edgesFrom": [
          "act_cvae",
          "act_obs"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)",
        "subSteps": [
          {
            "id": "act_enc",
            "label": "State + Camera Token Fusion",
            "badge": "X-ATTN",
            "formula": "Z = Attn([q_pos, vis_tok, z_cvae])",
            "shapeExpr": "[B, N_obs, D_enc]",
            "summary": "Fuses proprioception, visual patches, and CVAE style latent."
          },
          {
            "id": "act_dec",
            "label": "Action Chunk Query Decode",
            "badge": "CHUNK",
            "formula": "A_{1:H} = Dec(Queries_H, Z)",
            "shapeExpr": "[B, H_chunk, D_act]",
            "summary": "Predicts smooth multi-step joint trajectories in parallel."
          }
        ]
      },
      {
        "id": "act_head",
        "label": "Temporal Ensembling Exponentially Smoothed Action Chunk Head",
        "badge": "TEMPORAL ENSEMBLE",
        "opKind": "action",
        "componentKind": "action_policy",
        "shapeExpr": "[B, K_chunk, D_act]",
        "formula": "a_t = Sum_i exp(-m*i) * a_{t-i}[t] / Sum_i exp(-m*i) [Zero Jitter]",
        "summary": "Projects parallel action waypoints and applies exponential temporal ensembling across overlapping chunks for ultra-smooth ALOHA control.",
        "subModules": [
          "K-Step Linear Head",
          "Overlapping Chunk Average",
          "Smooth ALOHA Servo Target"
        ],
        "tensorPatterns": [
          "action_head"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "act_ed"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "robotics_control.diffusion_action_policy",
    "domainFamily": "robotics_control",
    "title": "Conditional 1D U-Net / DiT Diffusion Policy (Diffusion Policy)",
    "priority": "P5",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.diffusion_score"
    ],
    "trainingObjectives": [
      "objective.imitation_learning"
    ],
    "taskHeads": [
      "head.action_sequence"
    ],
    "modelTypes": [
      "diffusion_policy"
    ],
    "architectures": [
      "DiffusionPolicy",
      "DiffusionUnetHybridPolicy"
    ],
    "configKeys": [
      "n_action_steps"
    ],
    "tensorPatterns": [
      "rgb_encoder",
      "unet\\.down_modules",
      "film",
      "final_conv"
    ],
    "pipelineTags": [
      "robotics"
    ],
    "repoKeywords": [
      "diffusion-policy",
      "chi-diffusion"
    ],
    "stages": [
      {
        "id": "dp_obs",
        "label": "Visual Observation Encoder (ResNet-GroupNorm / ViT) + Proprio Stack",
        "badge": "OBS CONDITIONING",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, T_o, D_obs]",
        "formula": "c_obs = Flatten([ResNet_SpatialSoftmax(I_{t-T_o:t}), q_{t-T_o:t}])",
        "summary": "Extracts Spatial-Softmax keypoint descriptors from short recent camera + proprioception history windows with zero BatchNorm drift.",
        "subModules": [
          "GroupNorm Visual ResNet",
          "Spatial Softmax Keypoints",
          "T_o History Stack"
        ],
        "tensorPatterns": [
          "obs_encoder"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "dp_time",
        "label": "DDPM / DDIM Action Trajectory Diffusion Schedule",
        "badge": "ACTION NOISE SCHED",
        "opKind": "embed",
        "componentKind": "timestep_schedule",
        "shapeExpr": "[B, D_t]",
        "formula": "t_emb = SinusoidMLP(k_step); A_k = sqrt(a_bar)*A_0 + sqrt(1-a_bar)*eps",
        "summary": "Parameterizes noise levels for multi-modal action trajectory denoising from Gaussian noise down to clean action chunks.",
        "subModules": [
          "Sinusoidal k Step",
          "FiLM Cond MLP",
          "DDIM 10-Step Fast Grid"
        ],
        "tensorPatterns": [
          "diffusion_step_encoder"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "dp_unet",
        "label": "FiLM-Conditioned 1D Temporal Action U-Net / Transformer Denoiser",
        "badge": "1D ACTION U-NET",
        "opKind": "conv",
        "componentKind": "unet_down",
        "shapeExpr": "[B, T_p, D_act]",
        "formula": "eps_hat = ConditionalUnet1D(A_k, FiLM_Cond = Concat(t_emb, c_obs))",
        "summary": "Processes 1D action horizon chunks across multi-scale temporal Conv1d U-Net stages modulated via FiLM scale-and-shift observation vectors.",
        "subModules": [
          "Temporal Conv1d U-Net",
          "FiLM Obs Conditioning",
          "Skip Scale Trajectory"
        ],
        "tensorPatterns": [
          "noise_pred_net",
          "down_modules",
          "up_modules"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "dp_obs",
          "dp_time"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "dp_out",
        "label": "Multi-Modal Iterative DDIM Action Chunk Rollout Policy Head",
        "badge": "DDIM CHUNK POLICY",
        "opKind": "action",
        "componentKind": "action_policy",
        "shapeExpr": "[B, T_a, D_act]",
        "formula": "A_{k-1} = DDIM_Step(A_k, eps_hat) -> Execute A_0[0:T_a]",
        "summary": "Captures arbitrarily skewed multi-modal distributions (e.g. going left OR right around an obstacle cleanly without averaging into it).",
        "subModules": [
          "Reverse Denoising Loop",
          "Multi-Modal Mode Choice",
          "Receding Horizon Exec"
        ],
        "tensorPatterns": [
          "final_conv"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "dp_unet"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "robotics_control.offline_rl_policy",
    "domainFamily": "robotics_control",
    "title": "Return-Conditioned Trajectory Transformer & Offline RL (Decision Transformer / IQL)",
    "priority": "P5",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.reinforcement_learning"
    ],
    "taskHeads": [
      "head.action_sequence",
      "head.reward_value"
    ],
    "modelTypes": [
      "decision_transformer",
      "cql",
      "iql"
    ],
    "architectures": [
      "DecisionTransformerModel",
      "DecisionTransformerGPT2Model"
    ],
    "libraryNames": [
      "stable-baselines3"
    ],
    "tensorPatterns": [
      "embed_return",
      "embed_state",
      "embed_action",
      "predict_action"
    ],
    "pipelineTags": [
      "reinforcement-learning"
    ],
    "repoKeywords": [
      "decision-transformer",
      "offline-rl",
      "iql"
    ],
    "stages": [
      {
        "id": "dt_tok",
        "label": "Return-to-Go (RTG), Observation State & Action Triplet Interleave",
        "badge": "(R_t, S_t, A_t) TRIPLET",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, 3*K, D]",
        "formula": "T_ctx = Interleave([Embed(R_t), Embed(s_t), Embed(a_t)]_{t=1..K}) + TimestepEmb(t)",
        "summary": "Converts offline reinforcement learning into sequence modeling by interleaving desired future cumulative reward R_t alongside states and past actions.",
        "subModules": [
          "Return-to-Go R_t Token",
          "State & Action Embeddings",
          "Global Timestep Index"
        ],
        "tensorPatterns": [
          "embed_return",
          "embed_state",
          "embed_action",
          "embed_timestep"
        ],
        "previewKind": "causal",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "dt_gpt",
        "label": "Causal GPT-Style Return-Conditioned Trajectory Transformer (DT)",
        "badge": "CAUSAL GPT TRAJ",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, 3*K, D]",
        "formula": "H = CausalTransformer_L(T_ctx)",
        "summary": "Conditions causal self-attention over past (Return, State, Action) triplets so the model recalls which optimal actions historically achieved the queried target Return-to-Go.",
        "subModules": [
          "Causal Triplet Attention",
          "Target-Return Credit",
          "Residual Traj MLP"
        ],
        "tensorPatterns": [
          "transformer\\.h"
        ],
        "previewKind": "causal",
        "repeatCountKey": "n_layer",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "dt_tok"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "dt_prompt",
        "label": "Optional Prompt-Trajectory Cross-Attention / In-Context Task Spec",
        "badge": "PROMPT TRAJ REFINE",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, 3*K, D]",
        "formula": "H_ref = LayerNorm(H + OptionalPromptDemoAttn(H))",
        "summary": "Aligns current trajectory step tokens with desired return/skill demonstrations in multi-task offline RL.",
        "subModules": [
          "Skill Demo Reference",
          "Context Alignment",
          "Normalized Hidden Tap"
        ],
        "tensorPatterns": [
          "ln_f"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "dt_gpt"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "dt_head",
        "label": "Autoregressive Action Prediction Head (Conditioned on Target RTG)",
        "badge": "RTG ACTION HEAD",
        "opKind": "action",
        "componentKind": "action_policy",
        "shapeExpr": "[B, K, D_act]",
        "formula": "a_hat_t = ActionLinear(H_at_state_t)",
        "summary": "Reads hidden states exclusively at state positions s_t to emit continuous or discrete actions calibrated to achieve target cumulative reward.",
        "subModules": [
          "Slice State Slots h_{s_t}",
          "Tanh / Discrete Action Proj",
          "Offline RL Control"
        ],
        "tensorPatterns": [
          "predict_action"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "dt_prompt"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "robotics_control.hierarchical_policy",
    "domainFamily": "robotics_control",
    "title": "Dual-Rate Hierarchical Planner + Low-Level Controller (SayCan / System1-2 VLA)",
    "priority": "P6",
    "status": "declarative_preview",
    "taskHeads": [
      "head.action_sequence"
    ],
    "modelTypes": [
      "saycan",
      "hierarchical_vla"
    ],
    "architectures": [
      "HierarchicalVLAPolicy",
      "SayCanPlannerController"
    ],
    "tensorPatterns": [
      "high_level_vlm",
      "low_level_policy",
      "affordance_value"
    ],
    "pipelineTags": [
      "robotics"
    ],
    "repoKeywords": [
      "saycan",
      "hierarchical-vla",
      "helix",
      "groot"
    ],
    "stages": [
      {
        "id": "hier_obs",
        "label": "Long-Horizon Visual + Instruction Scene Perception Stem",
        "badge": "SCENE + TASK EMBED",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, N_tok, D]",
        "formula": "Z_scene = DualCameraViT(Observations) + LangEmbed(Goal)",
        "summary": "Encodes workspace layout, semantic subgoal constraints, and obstacle affordances into unified policy embeddings.",
        "subModules": [
          "Camera Patch Stream",
          "Semantic Task Prompt",
          "Scene Affordance Map"
        ],
        "tensorPatterns": [
          "vision_encoder",
          "lang_encoder"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "hier_s2",
        "label": "Slow System-2 Semantic VLM Planner (1-5Hz Subgoal Generator)",
        "badge": "SYSTEM-2 VLM (SLOW)",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, L_plan, D_vlm]",
        "formula": "g_sub, z_lat = SlowPlannerVLM(Z_scene, GoalText) [@ ~2Hz]",
        "summary": "Reasons slowly over long-horizon multi-stage tasks (e.g. \"open drawer -> pick spoon\") and emits discrete subgoals or latent skill tokens.",
        "subModules": [
          "Chain-of-Affordance Attn",
          "Subgoal / Latent Skill Emits",
          "1-5Hz Slow Deliberation"
        ],
        "tensorPatterns": [
          "system2_vlm",
          "high_level_policy"
        ],
        "previewKind": "causal",
        "column": "left",
        "defaultRepeatCount": 16,
        "edgesFrom": [
          "hier_obs"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "hier_s1",
        "label": "Fast System-1 Visuomotor Cross-Attention Control Policy (50-200Hz)",
        "badge": "SYSTEM-1 CTRL (FAST)",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, H_act, D_ctrl]",
        "formula": "H_ctrl = CrossAttn(SelfAttn(FastCam_Wrist, Proprio), Subgoal_g_sub)",
        "summary": "Maintains 50-200Hz high-frequency closed-loop reactive balance and compliant grasp reflexes guided by System-2 subgoal latents.",
        "subModules": [
          "High-Rate Wrist + Force",
          "Subgoal Cross-Attn Guide",
          "Reactive Servo Control"
        ],
        "tensorPatterns": [
          "system1_policy",
          "low_level_policy"
        ],
        "previewKind": "causal",
        "column": "right",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "hier_s2"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "hier_out",
        "label": "Dual-Frequency High-Rate Actuator Chunk Output Head",
        "badge": "ACTUATOR CHUNK OUT",
        "opKind": "action",
        "componentKind": "action_policy",
        "shapeExpr": "[B, H_fast, D_act]",
        "formula": "a_{t:t+H} = ActionChunkHead(H_ctrl) [@ 50-200Hz]",
        "summary": "Outputs smooth real-time joint torques, target velocities, or humanoid locomotion balance targets decoupled cleanly from slow VLM latency.",
        "subModules": [
          "Skill Termination Pred",
          "Fast Horizon Chunk",
          "Compliant Servo Execution"
        ],
        "tensorPatterns": [
          "action_head"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "hier_s1"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "robotics_control.model_predictive_policy",
    "domainFamily": "robotics_control",
    "title": "Learned Dynamics Rollout & CEM/MPPI MPC Planner (PETS / Learned MPC)",
    "priority": "P6",
    "status": "declarative_preview",
    "taskHeads": [
      "head.action_sequence",
      "head.reward_value"
    ],
    "modelTypes": [
      "pets_mpc",
      "learned_mpc"
    ],
    "architectures": [
      "PETSMPCModel",
      "LearnedMPCPolicy"
    ],
    "tensorPatterns": [
      "dynamics_ensemble",
      "cost_fn",
      "mppi_sampler"
    ],
    "pipelineTags": [
      "reinforcement-learning"
    ],
    "repoKeywords": [
      "pets",
      "mppi",
      "learned-mpc"
    ],
    "stages": [
      {
        "id": "mpc_in",
        "label": "Current Proprioceptive State + Sensor Latent Encoding Stem",
        "badge": "STATE ENCODER",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, D_z]",
        "formula": "z_0 = StateObsEncoder(o_t)",
        "summary": "Compresses raw observations and joint proprioception into compact Markovian latent state z_0 for fast rollout simulation.",
        "subModules": [
          "Camera + Proprio Lift",
          "Simplex Normalization",
          "Initial Latent State"
        ],
        "tensorPatterns": [
          "encoder"
        ],
        "previewKind": "causal",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "mpc_ens",
        "label": "Learned Stochastic Latent Dynamics & Value-Reward Ensemble (TD-MPC2)",
        "badge": "LATENT DYNAMICS SIM",
        "opKind": "world",
        "componentKind": "world_dynamics",
        "shapeExpr": "[N_cand, H_mpc, D_z]",
        "formula": "z_{t+1} = DynamicsMLP(z_t, a_t); r_t = RewardMLP(z_t, a_t); V_H = min_Q(z_H)",
        "summary": "Imagines N parallel candidate action sequences forward H steps inside learned latent dynamics space and evaluates ensemble Q-values cleanly.",
        "subModules": [
          "Latent Transition Net",
          "Immediate Reward Predictor",
          "Ensemble Terminal Q-Value"
        ],
        "tensorPatterns": [
          "dynamics",
          "reward",
          "Qs"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 3,
        "edgesFrom": [
          "mpc_in"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "mpc_opt",
        "label": "Cross-Entropy Method (CEM / MPPI) Trajectory Optimization Loop",
        "badge": "MPPI / CEM OPTIMIZER",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[N_iter, N_cand, H_mpc]",
        "formula": "mu_{k+1}, sigma_{k+1} = SoftmaxWeightedElite(Return(A_samples)) [M iterations]",
        "summary": "Iteratively samples Gaussian candidate trajectory distributions, filters top-performing elite trajectories, and refines mean & variance without backprop.",
        "subModules": [
          "Importance-Weighted Elite",
          "Trajectory Mean Update",
          "Variance Shrink Converge"
        ],
        "tensorPatterns": [
          "pi",
          "mppi"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "mpc_ens"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "mpc_exec",
        "label": "First-Step Receding-Horizon Action Execution & Re-Plan Head",
        "badge": "RECEDING MPC OUT",
        "opKind": "action",
        "componentKind": "action_policy",
        "shapeExpr": "[B, D_act]",
        "formula": "a_execute = a_optimal[0] (Re-plan at t+1 with real sensor feedback)",
        "summary": "Executes the first optimal action cleanly on hardware and re-optimizes the full horizon every control tick to reject external disturbances.",
        "subModules": [
          "Optimal First Command",
          "Online Disturbance Reject",
          "T+1 Feedback Re-Plan"
        ],
        "tensorPatterns": [
          "policy_prior"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "mpc_opt"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "robotics_control.behavior_cloning_policy",
    "domainFamily": "robotics_control",
    "title": "Visuomotor Supervised Imitation Policy (Behavior Cloning / GMM-BC)",
    "priority": "P6",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.imitation_learning"
    ],
    "taskHeads": [
      "head.action_sequence"
    ],
    "modelTypes": [
      "bc_policy",
      "visuomotor_bc"
    ],
    "architectures": [
      "BehaviorCloningPolicy",
      "GMMBCPolicy"
    ],
    "tensorPatterns": [
      "obs_encoder",
      "policy_mlp",
      "gmm_head"
    ],
    "pipelineTags": [
      "robotics"
    ],
    "repoKeywords": [
      "behavior-cloning",
      "robomimic",
      "bc-rnn"
    ],
    "stages": [
      {
        "id": "bc_in",
        "label": "Pretrained Vision Backbone + Proprioceptive Feature Normalization",
        "badge": "VIS + PROPRIO NORM",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, D_obs]",
        "formula": "f_t = NormalizeStats([Backbone(Image_t), q_proprio_t])",
        "summary": "Extracts visual features from observations and applies dataset running mean/std whitening for stable supervision.",
        "subModules": [
          "R3M / ResNet Vision Stem",
          "Dataset Running Norm",
          "Joint State Concat"
        ],
        "tensorPatterns": [
          "backbone",
          "normalizer"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "bc_net",
        "label": "Residual Observation MLP / Recurrent Policy Backbone",
        "badge": "POLICY RESNET / RNN",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, D_h]",
        "formula": "h_t = PolicyNet_L(f_t) [MLP / LayerNorm ResNet / LSTM]",
        "summary": "Maps multi-view sensory embeddings smoothly toward reactive action latent representations via deep residual blocks.",
        "subModules": [
          "LayerNorm + SiLU Blocks",
          "Optional Short History",
          "Fast Policy Forward"
        ],
        "tensorPatterns": [
          "mlp",
          "rnn"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "bc_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "bc_mode",
        "label": "Multi-Modal Gaussian Mixture (GMM) Logit & Variance Param Layer",
        "badge": "GMM MIXTURE PARAMS",
        "opKind": "moe",
        "componentKind": "moe_router",
        "shapeExpr": "[B, M_modes, D_act]",
        "formula": "pi_m, mu_m, sigma_m = MixtureHeads(h_t) [M=5 behavioral modes]",
        "summary": "Models ambiguous demonstration choices cleanly via M distinct Gaussian action modes rather than collapsing onto an invalid average.",
        "subModules": [
          "M-Mode Gate Weights pi_m",
          "Per-Mode Action Mean mu_m",
          "Bounded Scale sigma_m"
        ],
        "tensorPatterns": [
          "gmm_head"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "bc_net"
        ],
        "dimExpr": "N_experts experts (top-K_active), D_enc"
      },
      {
        "id": "bc_gmm",
        "label": "Low-Temp Mode-Selected / Mean Continuous Motor Action Head",
        "badge": "GMM ACTION OUT",
        "opKind": "action",
        "componentKind": "action_policy",
        "shapeExpr": "[B, D_act]",
        "formula": "a_t ~ Sum_{m=1..M} pi_m * N(mu_m, sigma_m * tau_low)",
        "summary": "Samples low-temperature deterministic continuous motor commands directly from the active behavioral mixture mode.",
        "subModules": [
          "Low-Temp Sample",
          "Action Clipping [-1, 1]",
          "Direct Servo Command"
        ],
        "tensorPatterns": [
          "action_proj"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "bc_mode"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "robotics_control.autoregressive_action_tokens",
    "domainFamily": "robotics_control",
    "title": "TokenLearner EfficientNet + Causal Robotics Transformer (RT-1)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.imitation_learning"
    ],
    "taskHeads": [
      "head.action_sequence"
    ],
    "modelTypes": [
      "rt1_robotics"
    ],
    "architectures": [
      "RT1RoboticsTransformer"
    ],
    "tensorPatterns": [
      "token_learner",
      "film_efficientnet",
      "action_tokenizer"
    ],
    "pipelineTags": [
      "robotics"
    ],
    "repoKeywords": [
      "rt-1",
      "tokenlearner",
      "robotics-transformer"
    ],
    "stages": [
      {
        "id": "rt1_tl",
        "label": "EfficientNet Vision + USE Language Conditioning with FiLM Layers",
        "badge": "FILM VISION + LANG",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, T_o, K_vis, D]",
        "formula": "F_img = FiLM_EffNet(Images_{1..T}, z_lang = USE(instruction))",
        "summary": "Conditions EfficientNet visual blocks mid-layer using FiLM scale/shift vectors from the task prompt so vision highlights goal objects immediately.",
        "subModules": [
          "EfficientNet Spatial Stem",
          "Instruction FiLM Modulation",
          "Frame Temporal Stack"
        ],
        "tensorPatterns": [
          "image_tokenizer",
          "film"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "rt1_pool",
        "label": "TokenLearner Spatial Attention Token Compression (81 -> 8 Tokens)",
        "badge": "TOKEN-LEARNER POOL",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, T_o, 8, D]",
        "formula": "V_comp = TokenLearner_8(F_img) [Spatial Weight Maps Sum]",
        "summary": "Compresses hundreds of spatial patches per video frame cleanly down to 8 dense bottleneck tokens for real-time 3Hz robot control.",
        "subModules": [
          "8 Spatial Soft-Masks",
          "Bottleneck Weighted Pool",
          "Real-Time Latency Cut"
        ],
        "tensorPatterns": [
          "token_learner"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "rt1_tl"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "rt1_tr",
        "label": "Causal Transformer Over History of Compressed Visual-Action Tokens",
        "badge": "RT-1 CAUSAL TRANS",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, T_o*8, D]",
        "formula": "H = CausalTransformer_L(V_comp)",
        "summary": "Attends over T_o=6 recent compressed visual history frames cleanly for fast reactive control.",
        "subModules": [
          "Compressed History Attn",
          "Temporal FFN",
          "Last-Frame Readout"
        ],
        "tensorPatterns": [
          "transformer"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 8,
        "edgesFrom": [
          "rt1_pool"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "rt1_act",
        "label": "Discretized 256-Bin Uniform 11-DoF Motor Token Classification Head",
        "badge": "256-BIN ACTION TOK",
        "opKind": "action",
        "componentKind": "action_policy",
        "shapeExpr": "[B, 11, 256]",
        "formula": "P(a_d in 0..255) = Softmax(Head_d(H_last)) [Arm(7)+Base(3)+Mode(1)]",
        "summary": "Classifies every robot degree of freedom independently into 256 discrete quantiles cleanly unified with discrete VLM/transformer training.",
        "subModules": [
          "Per-DoF 256-Class Head",
          "Quantile Unbinning",
          "Arm + Mobile Base Cmd"
        ],
        "tensorPatterns": [
          "action_head"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "rt1_tr"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "robotics_control.tactile_manipulation",
    "domainFamily": "robotics_control",
    "title": "Visuotactile GelSight + Force/Proprioception Policy (Tactile VLA)",
    "priority": "P6",
    "status": "declarative_preview",
    "compatibilityAliases": [
      "multimodal.tactile_language_action"
    ],
    "taskHeads": [
      "head.action_sequence"
    ],
    "modelTypes": [
      "tactile_vla",
      "gelsight_policy"
    ],
    "architectures": [
      "TactileVLAPolicy",
      "GelSightManipulationNet"
    ],
    "configKeys": [
      "num_tactile_sensors"
    ],
    "tensorPatterns": [
      "tactile_encoder",
      "force_torque",
      "visuotactile_fusion"
    ],
    "pipelineTags": [
      "robotics"
    ],
    "repoKeywords": [
      "gelsight",
      "tactile-vla",
      "contact-rich"
    ],
    "stages": [
      {
        "id": "tac_vis",
        "label": "Global Scene + Wrist RGB Camera Perception Stream",
        "badge": "SCENE RGB STREAM",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, N_v, D]",
        "formula": "Z_vis = VisionBackbone(Cameras)",
        "summary": "Captures coarse pre-contact reach geometry and global object layout even before fingers touch the surface.",
        "subModules": [
          "Scene Spatial Patch",
          "Pre-Contact Approach",
          "Visual Feature Proj"
        ],
        "tensorPatterns": [
          "vision_encoder"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "tac_gel",
        "label": "GelSight Elastomer High-Res Imprint & 3D Shear/Normal Force Stream",
        "badge": "GELSIGHT TACTILE",
        "opKind": "spatial",
        "componentKind": "spatial_3d",
        "shapeExpr": "[B, N_t, D]",
        "formula": "Z_tac = TactileEncoder(GelSight_RGB - Gel_Background) + ShearVectors_Fxyz",
        "summary": "Extracts micron-scale contact geometry, slip inception, and normal/shear surface forces inside occluded in-hand grasps.",
        "subModules": [
          "Background Gel Diff",
          "Micron Surface Normals",
          "Slip & Shear Tensors"
        ],
        "tensorPatterns": [
          "tactile_encoder",
          "gelsight_net"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "width D_enc"
      },
      {
        "id": "tac_fuse",
        "label": "Visuotactile Cross-Modal Contact-Aware Fusion Transformer",
        "badge": "VISUOTACTILE XATTN",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, S_vt, D]",
        "formula": "H_vt = CrossModalAttn(Z_vis, Z_tac, Proprio)",
        "summary": "Dynamically shifts policy reliance smoothly from vision during reaching to high-bandwidth tactile contact feedback during blind insertion/twisting.",
        "subModules": [
          "Sight-to-Touch Handoff",
          "Contact State Attn",
          "Grip Force Stabilization"
        ],
        "tensorPatterns": [
          "fusion_transformer",
          "cross_attn"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "tac_vis",
          "tac_gel"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "tac_out",
        "label": "Compliant Force-Modulated Finger Trajectory & Slip-Recovery Head",
        "badge": "COMPLIANT ACTION",
        "opKind": "action",
        "componentKind": "action_policy",
        "shapeExpr": "[B, H_act, D_act]",
        "formula": "a_t, F_grip = TactilePolicyHead(H_vt)",
        "summary": "Outputs gentle grip-force corrections and micro-pose adjustments preventing delicate objects from slipping or crushing.",
        "subModules": [
          "Slip Recovery Delta",
          "Compliant Grip Target",
          "Dexterous In-Hand Control"
        ],
        "tensorPatterns": [
          "action_head"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "tac_fuse"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "robotics_control.robot_navigation",
    "domainFamily": "robotics_control",
    "title": "Goal-Conditioned Topological & Diffusion Waypoint Nav (ViNT / NoMaD / OmniVLA)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.diffusion_score"
    ],
    "taskHeads": [
      "head.action_sequence"
    ],
    "modelTypes": [
      "omnivla",
      "vint_nav",
      "nomad_nav"
    ],
    "architectures": [
      "ViNTNavigationModel",
      "NoMaDDiffusionPolicy",
      "OmniVLAPolicy"
    ],
    "tensorPatterns": [
      "obs_encoder",
      "goal_encoder",
      "dist_pred_net",
      "traj_diff"
    ],
    "pipelineTags": [
      "robotics"
    ],
    "repoKeywords": [
      "vint",
      "nomad",
      "omnivla",
      "visual-navigation"
    ],
    "stages": [
      {
        "id": "nav_in",
        "label": "Topological Memory Graph + Current Egocentric RGB-D Stream",
        "badge": "TOPO MEM + RGB-D",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, N_nodes, D]",
        "formula": "E_obs = SharedVisionEnc(I_now), E_goal = SharedVisionEnc(I_goal_or_BEV)",
        "summary": "Encodes live robot camera frames alongside visual/GPS topological waypoints across arbitrary indoor/outdoor environments (NoMaD / ViNT).",
        "subModules": [
          "Current Observation Enc",
          "Topological Goal Image",
          "Egocentric Odometry"
        ],
        "tensorPatterns": [
          "obs_encoder",
          "goal_encoder"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "nav_tr",
        "label": "Goal-Conditioned Cross-Attention Topological Navigator (ViNT / NoMaD)",
        "badge": "TOPO NAVIGATOR ATTN",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, N_ctx, D]",
        "formula": "H_nav = GoalMaskedTransformer(Concat(E_obs_hist, E_goal_masked))",
        "summary": "Cross-attends past visual frames with optional goal targets cleanly supporting BOTH targeted goal navigation and undirected exploration.",
        "subModules": [
          "Goal Masking Toggle",
          "Relative Bearing Attn",
          "Subgoal Landmark Match"
        ],
        "tensorPatterns": [
          "sa_encoder",
          "goal_attn"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "nav_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "nav_diff",
        "label": "Diffusion Multi-Path Collision-Free Waypoint Sampler (NoMaD)",
        "badge": "DIFFUSION PATH GEN",
        "opKind": "attention",
        "componentKind": "dit_block",
        "shapeExpr": "[B, N_traj, 2]",
        "formula": "W_0 = DiffusionUNet(Noise, H_nav, t) -> Local BEV Obstacle-Free Curves",
        "summary": "Generates diverse multi-modal collision-free candidate paths (go left vs go right around dynamic obstacles) via conditional trajectory diffusion.",
        "subModules": [
          "1D Path Denoising",
          "Obstacle Clearance Bias",
          "Diverse Branch Sample"
        ],
        "tensorPatterns": [
          "noise_pred_net"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "nav_tr"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "nav_out",
        "label": "Temporal Distance Estimate d_goal & Metric 2D SE(2) Waypoints Head",
        "badge": "WAYPOINTS + ETA",
        "opKind": "action",
        "componentKind": "action_policy",
        "shapeExpr": "[B, H_wp, 3]",
        "formula": "Waypoints_(dx, dy, dtheta), ETA = ActionHead(W_0), DistHead(H_nav)",
        "summary": "Outputs drivable metric robot base waypoints and estimated topological travel hops to reach unseen building/outdoor goals.",
        "subModules": [
          "Temporal Hop Distance",
          "SE(2) Local Waypoints",
          "Mobile Base Control"
        ],
        "tensorPatterns": [
          "dist_pred_net",
          "action_pred_net"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "nav_diff"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "robotics_control.visual_servoing",
    "domainFamily": "robotics_control",
    "title": "Differentiable Image-Feature Jacobian Controller (IBVS-Net / Deep Visual Servo)",
    "priority": "P6",
    "status": "declarative_preview",
    "taskHeads": [
      "head.action_sequence"
    ],
    "modelTypes": [
      "visual_servo",
      "ibvs_net"
    ],
    "architectures": [
      "DeepVisualServoModel"
    ],
    "tensorPatterns": [
      "siamese_feat",
      "interaction_matrix",
      "twist_head"
    ],
    "pipelineTags": [
      "robotics"
    ],
    "repoKeywords": [
      "visual-servoing",
      "ibvs",
      "pbvs"
    ],
    "stages": [
      {
        "id": "vs_si",
        "label": "Siamese Feature Extraction on Live I_current & Desired I_target Views",
        "badge": "SIAMESE CURR/TARGET",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, C, H/8, W/8]",
        "formula": "F_cur, F_tgt = SiameseResNet(I_cur), SiameseResNet(I_tgt)",
        "summary": "Runs identical visual encoders over live camera view and desired goal image to extract aligned photometric/keypoint maps.",
        "subModules": [
          "Current Camera Map",
          "Desired Goal View Map",
          "Shared Weight Backbone"
        ],
        "tensorPatterns": [
          "siamese_enc"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "vs_corr",
        "label": "Dense Cross-Image Feature Correlation & Optical Flow Cost Volume",
        "badge": "4D CORRELATION VOL",
        "opKind": "spatial",
        "componentKind": "spatial_3d",
        "shapeExpr": "[B, H, W, H, W]",
        "formula": "C_{i,j,k,l} = Cosine(F_cur[i,j], F_tgt[k,l]) -> FlowField_2D",
        "summary": "Matches every spatial point in the live view to its exact corresponding pixel inside the target goal snapshot.",
        "subModules": [
          "All-Pairs Feature Corr",
          "RAFT / Flow Refinement",
          "Confidence Keypoints"
        ],
        "tensorPatterns": [
          "corr_block",
          "flow_head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "vs_si"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "vs_err",
        "label": "Differentiable Feature-Metric Alignment & Interaction Jacobian L_e",
        "badge": "JACOBIAN ALIGN",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, 6]",
        "formula": "e_align = Flatten(F_cur - Warp(F_tgt, Flow)) -> J_inv * e_align",
        "summary": "Computes geometric visual error vectors and maps pixel displacements smoothly via learned or analytic image Jacobian.",
        "subModules": [
          "Pixel Correspondence Err",
          "Feature-Metric Residual",
          "Camera-Space Jacobian"
        ],
        "tensorPatterns": [
          "pose_head"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "vs_corr"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "vs_vel",
        "label": "Closed-Loop 6-DoF Camera Twist [v_x,v_y,v_z,w_x,w_y,w_z] Control Head",
        "badge": "6-DOF TWIST VEL",
        "opKind": "action",
        "componentKind": "action_policy",
        "shapeExpr": "[B, 6]",
        "formula": "twist_cam = -lambda * J_theta(e_align)",
        "summary": "Commands instantaneous smooth 6-DoF camera velocity twists driving image error asymptotically to zero in closed loop.",
        "subModules": [
          "Linear Twist (vx,vy,vz)",
          "Angular Twist (wx,wy,wz)",
          "Sub-MM Alignment Lock"
        ],
        "tensorPatterns": [
          "vel_head"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "vs_err"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "robotics_control.multi_agent_policy",
    "domainFamily": "robotics_control",
    "title": "CTDE Graph-Attention / Monotonic Mixing Multi-Agent RL (QMIX / MAPPO)",
    "priority": "P6",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.reinforcement_learning"
    ],
    "taskHeads": [
      "head.action_sequence",
      "head.reward_value"
    ],
    "modelTypes": [
      "qmix",
      "mappo"
    ],
    "architectures": [
      "QMIXMultiAgentModel",
      "MAPPOPolicyModel"
    ],
    "tensorPatterns": [
      "agent_rnn",
      "qmix_hypernet",
      "central_critic"
    ],
    "pipelineTags": [
      "reinforcement-learning"
    ],
    "repoKeywords": [
      "qmix",
      "mappo",
      "marl",
      "ctde"
    ],
    "stages": [
      {
        "id": "marl_loc",
        "label": "Per-Agent Decentralized Observation + Local GRU History Encoder",
        "badge": "PER-AGENT ENC",
        "opKind": "rnn",
        "componentKind": "linear_rnn",
        "shapeExpr": "[B, N_agents, D]",
        "formula": "tau_i = GRU_Shared(o_i^t, a_i^{t-1}, agent_id_i) [Decentralized Execution]",
        "summary": "Compresses partial local observations per robot/drone via shared parameter-tied GRU tracks for zero-communication execution.",
        "subModules": [
          "Partial Local Obs o_i",
          "Shared Recurrent Trace",
          "Zero-Comm Inference Ready"
        ],
        "tensorPatterns": [
          "agent_net"
        ],
        "previewKind": "causal",
        "column": "left",
        "defaultRepeatCount": 2,
        "dimExpr": "width D_enc"
      },
      {
        "id": "marl_comm",
        "label": "Inter-Agent Graph Communication / Centralized Critic Attention (MAPPO)",
        "badge": "AGENT GRAPH ATTN",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[B, N_agents, D]",
        "formula": "H_team = GraphAttn_Agents(tau_1..N; GlobalState_Train)",
        "summary": "Exchanges latent intent across teammates (for CommNet/TarMAC) or feeds centralized training critic value networks (CTDE).",
        "subModules": [
          "Multi-Agent Edge Attn",
          "CTDE Centralized State",
          "Intent Coordination"
        ],
        "tensorPatterns": [
          "critic",
          "comm_attn"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "marl_loc"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "marl_mix",
        "label": "Monotonic Joint Q-Value Mixing Hypernetwork (QMIX / VDN)",
        "badge": "QMIX HYPERNET MIXER",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, 1]",
        "formula": "Q_tot = HyperMLP_{W>=0}(Q_1, ..., Q_N; GlobalState_s)",
        "summary": "Enforces Individual-Global-Max (IGM) monotonicity via non-negative hypernetwork weights so greedy per-agent actions match global team optimum.",
        "subModules": [
          "Global State HyperNet",
          "abs(W) Monotonic Weights",
          "Team Credit Assignment"
        ],
        "tensorPatterns": [
          "mixer",
          "hyper_w1",
          "hyper_w2"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "marl_comm"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "marl_out",
        "label": "Decentralized Coordinated Swarm Action Selection Head",
        "badge": "SWARM ACTION HEAD",
        "opKind": "action",
        "componentKind": "action_policy",
        "shapeExpr": "[B, N_agents, D_act]",
        "formula": "a_i = argmax_a Q_i(tau_i, a) [or Stochastic Decentralized Actor_i]",
        "summary": "Outputs synchronized multi-agent swarm maneuvers, warehouse fleet routing, or cooperative multi-robot manipulation actions.",
        "subModules": [
          "Per-Agent Action Dist",
          "Global Advantage Baseline",
          "Swarm Coordination"
        ],
        "tensorPatterns": [
          "actor_head"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "marl_mix"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  }
] as SubfamilyCatalogEntry[]
