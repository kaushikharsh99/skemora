import type { SubfamilyCatalogEntry } from '../../../engine/domains/types'

export const SUBFAMILIES = [
  {
    "id": "world_models.joint_embedding_predictive",
    "domainFamily": "world_models",
    "title": "Joint-Embedding Predictive World Model (I-JEPA / V-JEPA / V-JEPA 2)",
    "priority": "P5",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.latent_world_model"
    ],
    "trainingObjectives": [
      "objective.joint_embedding_prediction"
    ],
    "modelTypes": [
      "ijepa",
      "vjepa",
      "vjepa2",
      "vla_jepa"
    ],
    "architectures": [
      "IJepaModel",
      "VJEPA2Model",
      "VJEPAModel"
    ],
    "configKeys": [
      "predictor_embed_dim",
      "predictor_depth"
    ],
    "tensorPatterns": [
      "predictor\\.",
      "encoder\\.",
      "mask_tokens"
    ],
    "pipelineTags": [
      "video-classification",
      "image-feature-extraction"
    ],
    "repoKeywords": [
      "ijepa",
      "vjepa",
      "vjepa2",
      "jepa"
    ],
    "stages": [
      {
        "id": "wm_ctx",
        "label": "Unmasked Visible Patch Context ViT Encoder (I-JEPA / V-JEPA)",
        "badge": "CONTEXT VIT ENC",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_vis, D]",
        "formula": "S_x = ContextViT_theta(VisiblePatches(x)) [No pixel decoder!]",
        "summary": "Encodes ONLY visible context regions cleanly without generating high-frequency stochastic pixel clutter.",
        "subModules": [
          "Random Block Mask",
          "Context ViT Encoder",
          "Abstract Semantic Space"
        ],
        "tensorPatterns": [
          "encoder"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 12,
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "wm_tgt_ema",
        "label": "Stop-Gradient Momentum EMA Target Encoder Branch (Zero Collapse)",
        "badge": "EMA TARGET ENCODER",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_tgt, D]",
        "formula": "S_y = SG(TargetViT_{theta_EMA}(FullInput))[MaskedTargetIndices]",
        "summary": "Runs an Exponential Moving Average copy of the encoder on the unmasked target patch to provide clean semantic supervision representations.",
        "subModules": [
          "EMA Momentum Weights",
          "Stop-Gradient SG()",
          "Full-Image Latent View"
        ],
        "tensorPatterns": [
          "target_encoder"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "defaultRepeatCount": 12,
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "wm_pred",
        "label": "Conditioned Mask-Query Predictor Transformer in Abstract Latent Space",
        "badge": "LATENT PREDICTOR",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, N_mask, D_pred]",
        "formula": "S_hat_y = Predictor_phi(Concat(Proj(S_x), PosMaskTokens_y [+ Action_a_t]))",
        "summary": "Predicts target latent patch embeddings at masked spatio-temporal coordinates directly inside representation space.",
        "subModules": [
          "Target Pos Mask Tokens",
          "Narrow Predictor Attn",
          "Action-Cond Transition"
        ],
        "tensorPatterns": [
          "predictor"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "predictor_depth",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "wm_ctx",
          "wm_tgt_ema"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "wm_head",
        "label": "L1/Smooth-L1 Latent Representation Regression & Rollout Loss Head",
        "badge": "LATENT JEPA MATCH",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_mask, D]",
        "formula": "L_JEPA = ||S_hat_y - LayerNorm(S_y)||_1 [Predictable semantics only!]",
        "summary": "Matches predicted latent vectors directly against EMA target latents—learning intuitive physics & motion without pixel reconstruction waste.",
        "subModules": [
          "Latent Space Alignment",
          "Zero-Pixel Overhead",
          "Downstream Plan/Probe"
        ],
        "tensorPatterns": [
          "predictor_proj"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "wm_pred"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "world_models.latent_dynamics",
    "domainFamily": "world_models",
    "title": "Recurrent State-Space Imagination Model (DreamerV3 / PlaNet / TD-MPC2)",
    "priority": "P5",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.latent_world_model",
      "generative.vae"
    ],
    "trainingObjectives": [
      "objective.reinforcement_learning"
    ],
    "taskHeads": [
      "head.reward_value",
      "head.action_sequence"
    ],
    "modelTypes": [
      "dreamerv3",
      "planet",
      "tdmpc2"
    ],
    "architectures": [
      "DreamerV3Model",
      "TDMPC2Model"
    ],
    "configKeys": [
      "rssm_deter_size",
      "stoch_size"
    ],
    "tensorPatterns": [
      "rssm",
      "deter",
      "stoch",
      "reward_head",
      "continue_head"
    ],
    "pipelineTags": [
      "reinforcement-learning"
    ],
    "repoKeywords": [
      "dreamer",
      "dreamerv3",
      "tdmpc2",
      "planet"
    ],
    "stages": [
      {
        "id": "ld_enc",
        "label": "Sensory CNN / ViT Observation Encoder + Posterior q(z_t | h_t, x_t)",
        "badge": "OBS ENC + POSTERIOR",
        "opKind": "latent",
        "componentKind": "vae_encoder",
        "shapeExpr": "[B, T, D_stoch]",
        "formula": "e_t = SymLogCNNEnc(x_t); z_t ~ q_phi(z_t | h_t, e_t) [32x32 Categorical]",
        "summary": "Encodes raw RGB/proprio observations and updates posterior discrete/Gaussian stochastic world state distributions.",
        "subModules": [
          "SyMLog Image/State CNN",
          "32x32 Categorical Z",
          "Unimix Smooth Probs"
        ],
        "tensorPatterns": [
          "encoder",
          "rssm\\.obs_mlp"
        ],
        "previewKind": "causal",
        "dimExpr": "width D_enc"
      },
      {
        "id": "ld_rssm",
        "label": "Recurrent State-Space Model (RSSM): Deterministic GRU + Stochastic Prior",
        "badge": "RSSM DYNAMICS",
        "opKind": "world",
        "componentKind": "world_dynamics",
        "shapeExpr": "[B, H_imag, D_det+D_stoch]",
        "formula": "h_t = GRU(h_{t-1}, z_{t-1}, a_{t-1}); z_hat_t ~ p_theta(z_hat_t | h_t)",
        "summary": "Combines deterministic recurrent memory h_t with stochastic categorical transition z_t to predict multi-modal futures inside compact latent space (DreamerV3).",
        "subModules": [
          "Deterministic GRU State",
          "Stochastic Prior Transition",
          "KL Dynamic Balancing"
        ],
        "tensorPatterns": [
          "rssm\\.gru",
          "rssm\\.img_out"
        ],
        "previewKind": "causal",
        "repeatCountKey": "horizon",
        "defaultRepeatCount": 15,
        "edgesFrom": [
          "ld_enc"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "ld_rew",
        "label": "Dreamed SyMLog Reward & Episode Continuation Predictor",
        "badge": "REWARD + CONTINUE",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, H_imag, 2]",
        "formula": "r_hat_t, c_hat_t = RewardTwoHot(h_t, z_t), BernoulliCont(h_t, z_t)",
        "summary": "Evaluates imagined world rollouts cleanly via predicted rewards and episode continuation discounts inside latent space.",
        "subModules": [
          "SyMLog TwoHot Reward",
          "Continue Prob Predictor",
          "Imagined Trajectory Eval"
        ],
        "tensorPatterns": [
          "reward_head",
          "cont_head"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "ld_rssm"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "ld_ac",
        "label": "Dreamed Imagination Actor-Critic Policy Optimization Head",
        "badge": "DREAM ACTOR-CRITIC",
        "opKind": "action",
        "componentKind": "action_policy",
        "shapeExpr": "[B, D_act]",
        "formula": "a_t ~ Actor(h_t, z_t); V(h_t, z_t) -> LambdaReturn Updates in Dream",
        "summary": "Trains optimal control policies purely inside 15-step dreamed latent trajectories without touching expensive real-world samples.",
        "subModules": [
          "Stochastic Dream Actor",
          "TwoHot Critic V(s)",
          "Scale-Invariant Grads"
        ],
        "tensorPatterns": [
          "actor",
          "critic"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "ld_rew"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "world_models.pixel_autoregressive",
    "domainFamily": "world_models",
    "title": "Discrete Latent Action Interactive World Model (Genie 1–4)",
    "priority": "P5",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.latent_world_model",
      "generative.discrete_diffusion",
      "generative.vq_latent"
    ],
    "modelTypes": [
      "genie",
      "genie2",
      "genie3",
      "genie4"
    ],
    "architectures": [
      "GenieWorldModel"
    ],
    "tensorPatterns": [
      "video_tokenizer",
      "latent_action",
      "maskgit_dynamics"
    ],
    "repoKeywords": [
      "genie",
      "interactive-world-model"
    ],
    "stages": [
      {
        "id": "genie_vq",
        "label": "Causal Spatiotemporal VQ-VAE Video Frame Tokenizer",
        "badge": "CAUSAL VIDEO VQ",
        "opKind": "latent",
        "componentKind": "vae_encoder",
        "shapeExpr": "[B, T, H/16, W/16]",
        "formula": "z_{1:T} = Quantize(SpatioTemporalEnc(VideoFrames))",
        "summary": "Compresses video sequences into discrete spatial grids of visual codebook tokens ready for interactive simulation.",
        "subModules": [
          "Spatial-Temporal Conv",
          "VQ Codebook Quantize",
          "Discrete Token Grid"
        ],
        "tensorPatterns": [
          "tokenizer\\.encoder",
          "tokenizer\\.quantize"
        ],
        "previewKind": "causal",
        "column": "left",
        "dimExpr": "width D_enc"
      },
      {
        "id": "genie_lam",
        "label": "Unsupervised Latent Action Model (LAM) Inferring Action From x_t -> x_{t+1}",
        "badge": "UNSUPERVISED LAM",
        "opKind": "world",
        "componentKind": "world_dynamics",
        "shapeExpr": "[B, T, K_act=8]",
        "formula": "a_tilde_t = VQ_LatentAction([x_{<=t}, x_{t+1}]) [No Ground-Truth Actions!]",
        "summary": "Discovers compact controllable discrete latent action alphabets (e.g. jump, move left/right) unsupervised purely from raw internet videos (Genie).",
        "subModules": [
          "Inverse Dynamics ST-Trans",
          "8-Code VQ Action Space",
          "Pixel-Change Motion Cue"
        ],
        "tensorPatterns": [
          "latent_action_model"
        ],
        "previewKind": "causal",
        "column": "right",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "genie_vq"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "genie_dyn",
        "label": "MaskGIT / Causal Spatiotemporal Dynamics Next-Frame World Transformer",
        "badge": "WORLD DYNAMICS TR",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, T, N_tok, D]",
        "formula": "z_hat_{t+1} = MaskGIT_Dynamics(z_{1:t} + ActionToken(a_t))",
        "summary": "Generates next discrete video token grids step-by-step conditioned interactively on user keyboard/controller or latent actions.",
        "subModules": [
          "Spatial-Temporal Attn",
          "Iterative MaskGIT Steps",
          "Action Additive Cond"
        ],
        "tensorPatterns": [
          "dynamics"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 16,
        "edgesFrom": [
          "genie_lam"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "genie_dec",
        "label": "Discrete Token Grid -> Playable Video Frame Decoder Head",
        "badge": "PLAYABLE FRAME DEC",
        "opKind": "renderer",
        "componentKind": "vae_decoder",
        "shapeExpr": "[B, 3, H, W]",
        "formula": "Frame_{t+1} = ST_VQ_Decoder(z_hat_{t+1})",
        "summary": "Renders real-time interactive playable frames from generated discrete visual tokens.",
        "subModules": [
          "Codebook Lookup Grid",
          "Temporal Causal Up-Conv",
          "Interactive World Frame"
        ],
        "tensorPatterns": [
          "tokenizer\\.decoder"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "genie_dyn"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "world_models.video_diffusion_dynamics",
    "domainFamily": "world_models",
    "title": "Action-Conditioned Frame Diffusion Simulator (DIAMOND / GameNGen)",
    "priority": "P5",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.diffusion_score",
      "generative.latent_world_model"
    ],
    "modelTypes": [
      "diamond",
      "gamengen"
    ],
    "architectures": [
      "DIAMONDWorldModel",
      "GameNGenUNetModel"
    ],
    "tensorPatterns": [
      "denoiser\\.unet",
      "action_emb",
      "edm_precond"
    ],
    "repoKeywords": [
      "diamond",
      "gamengen",
      "diffusion-world-model",
      "oasis-500m"
    ],
    "stages": [
      {
        "id": "dmnd_in",
        "label": "History Observation Frames + Control Action / Timestep Pack (DIAMOND)",
        "badge": "HISTORY + ACTION",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, T_buf*C+3, H, W]",
        "formula": "X_in = Concat(ObsBuffer_{t-L:t}, NoisyFrame_k) [Pixel Frame Stack]",
        "summary": "Stacks clean recent video frames channel-wise alongside noisy candidate next frame x_t^{(k)} for razor-sharp game detail preservation.",
        "subModules": [
          "L-Frame Context Stack",
          "Noisy Target Channel",
          "Pixel-Space Exactness"
        ],
        "tensorPatterns": [
          "unet\\.conv_in"
        ],
        "previewKind": "causal",
        "column": "left",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "dmnd_time",
        "label": "EDM Preconditioned Diffusion Sigma & Action AdaGN Modulation",
        "badge": "EDM + ACTION COND",
        "opKind": "embed",
        "componentKind": "timestep_schedule",
        "shapeExpr": "[B, D_t]",
        "formula": "c_mod = EDM_TimeEmb(sigma) + DiscreteActionEmb(a_t)",
        "summary": "Preconditions noise scaling via EDM (c_skip, c_out, c_in) and injects discrete controller/gamepad action embeddings via AdaGN.",
        "subModules": [
          "EDM Preconditioner",
          "Controller Action Emb",
          "AdaGN Scale & Shift"
        ],
        "tensorPatterns": [
          "sigma_embed",
          "action_embed"
        ],
        "previewKind": "causal",
        "column": "right",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "dmnd_unet",
        "label": "Action-Conditioned Diffusion UNet (Fast 3-Step Sampling World Engine)",
        "badge": "WORLD DIFFUSION UNET",
        "opKind": "conv",
        "componentKind": "unet_down",
        "shapeExpr": "[B, C_out, H, W]",
        "formula": "x_hat_0 = EDM_DenoiseUNet(X_in, c_mod) -> 3-Step Sampler [@ 10Hz+]",
        "summary": "Operates directly in visual pixel space cleanly preserving tiny bullets, text HUDs, and crisp sprites where VAEs blur out.",
        "subModules": [
          "AdaGN Residual Blocks",
          "Mid Spatial Attention",
          "3-Step Fast Inference"
        ],
        "tensorPatterns": [
          "unet\\.down_blocks",
          "unet\\.up_blocks"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "dmnd_in",
          "dmnd_time"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "dmnd_out",
        "label": "Synthesized Next Interactive Environment Frame & RL Horizon Head",
        "badge": "NEXT ENV FRAME",
        "opKind": "world",
        "componentKind": "world_dynamics",
        "shapeExpr": "[B, 3, H, W]",
        "formula": "Obs_{t+1} = c_skip * Noisy + c_out * UNetOut -> Feed Back to History Buffer",
        "summary": "Generates photorealistic or pixel-faithful interactive CS:GO / Atari environment continuations inside live human or agent loops.",
        "subModules": [
          "EDM Denoised Frame",
          "Autoregressive Push Buffer",
          "Interactive Simulation"
        ],
        "tensorPatterns": [
          "unet\\.conv_out"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "dmnd_unet"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "libraryNames": [
      "open-oasis"
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "world_models.environment_token_model",
    "domainFamily": "world_models",
    "title": "Interleaved Observation-Action World Token Model (IRIS / TWM)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive",
      "generative.vq_latent"
    ],
    "trainingObjectives": [
      "objective.causal_next_token"
    ],
    "taskHeads": [
      "head.reward_value"
    ],
    "modelTypes": [
      "iris_world",
      "twm_world"
    ],
    "architectures": [
      "IRISWorldModel",
      "TransformerWorldModel"
    ],
    "tensorPatterns": [
      "tokenizer\\.vq",
      "world_model",
      "reward_head"
    ],
    "pipelineTags": [
      "reinforcement-learning"
    ],
    "repoKeywords": [
      "iris-world-model",
      "twm",
      "discrete-world-model"
    ],
    "stages": [
      {
        "id": "etm_vq",
        "label": "Frame-Wise VQ-VAE Tokenizer Converting Pixels -> K=16 Latent Tokens",
        "badge": "FRAME VQ-VAE (16 TOK)",
        "opKind": "latent",
        "componentKind": "vae_encoder",
        "shapeExpr": "[B, T, 16]",
        "formula": "z_t^{(1..16)} = VQVAE_Encode(ObsFrame_t)",
        "summary": "Represents each environment screen frame compactly as 16 discrete visual tokens (IRIS / Delta-IRIS) to fit long histories in GPT context.",
        "subModules": [
          "Patch Spatial Down",
          "16 Discrete Screen Codes",
          "Compact Token Grammar"
        ],
        "tensorPatterns": [
          "tokenizer\\.encoder",
          "tokenizer\\.quantizer"
        ],
        "previewKind": "causal",
        "dimExpr": "width D_enc"
      },
      {
        "id": "etm_pack",
        "label": "Chronological [Frame Tokens | Action Token] World Language Packing",
        "badge": "FRAME+ACT STREAM",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, T*(16+1), D]",
        "formula": "Stream = [z_1^{1..16}, a_1, z_2^{1..16}, a_2, ...]",
        "summary": "Serializes alternating screen observations and agent motor actions directly as a standard language modeling token stream.",
        "subModules": [
          "Discrete Code Embedding",
          "Action Token Splice",
          "17-Token Frame Block"
        ],
        "tensorPatterns": [
          "world_model\\.embedder"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "etm_vq"
        ],
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "etm_tr",
        "label": "Causal GPT Autoregressive World Simulator Backbone (IRIS)",
        "badge": "CAUSAL GPT WORLD",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, T*17, D]",
        "formula": "P(z_{t+1}^k, r_t, done_t) = CausalGPT(Stream_{<=t, a_t})",
        "summary": "Predicts next observation tokens, reward token, and termination token purely by next-token GPT autoregression.",
        "subModules": [
          "Causal Frame Attention",
          "Next-Token Screen Pred",
          "RL Reward / End Predict"
        ],
        "tensorPatterns": [
          "world_model\\.blocks"
        ],
        "previewKind": "causal",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 10,
        "edgesFrom": [
          "etm_pack"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "etm_ac",
        "label": "Imagined Discrete Environment Loop -> Policy Training Head",
        "badge": "IMAGINED ENV LOOP",
        "opKind": "action",
        "componentKind": "action_policy",
        "shapeExpr": "[B, D_act]",
        "formula": "Obs_hat_{t+1} = VQ_Dec(z_hat_{t+1}); Policy_PPO(DreamRollouts)",
        "summary": "Decodes predicted token grids cleanly for PPO actor-critic policy learning inside simulated GPT episodes.",
        "subModules": [
          "Token -> Frame Eval",
          "In-Dream PPO Updates",
          "Sample-Efficient Control"
        ],
        "tensorPatterns": [
          "actor_critic"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "etm_tr"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "world_models.reward_value_dynamics",
    "domainFamily": "world_models",
    "title": "Value-Equivalent Latent Dynamics & MCTS Planner (MuZero / EfficientZero)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.latent_world_model"
    ],
    "trainingObjectives": [
      "objective.reinforcement_learning"
    ],
    "taskHeads": [
      "head.reward_value",
      "head.action_sequence"
    ],
    "modelTypes": [
      "muzero",
      "efficientzero"
    ],
    "architectures": [
      "MuZeroWorldModel",
      "EfficientZeroModel"
    ],
    "tensorPatterns": [
      "representation",
      "dynamics",
      "prediction",
      "mcts"
    ],
    "pipelineTags": [
      "reinforcement-learning"
    ],
    "repoKeywords": [
      "muzero",
      "efficientzero",
      "value-equivalent"
    ],
    "stages": [
      {
        "id": "muz_rep",
        "label": "Representation Net h_theta: Raw Observation -> Root Latent State s^0",
        "badge": "REP NET S^0 = H(O)",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, C_s, H_s, W_s]",
        "formula": "s^0 = RepresentationResNet(ObsHistory_t) [Scaled to [0, 1]]",
        "summary": "Encodes board state / pixels purely into an internal latent representation space trained solely to predict value, policy, and reward—NOT pixels (MuZero).",
        "subModules": [
          "ResNet Observation Stem",
          "Value-Aligned Latent",
          "Zero Pixel Recon"
        ],
        "tensorPatterns": [
          "representation_network"
        ],
        "previewKind": "causal",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "muz_dyn",
        "label": "Unrolled Latent Dynamics g_theta & Prediction f_theta (s^k, r^k, p^k, v^k)",
        "badge": "LATENT DYNAMICS G+F",
        "opKind": "world",
        "componentKind": "world_dynamics",
        "shapeExpr": "[N_nodes, C_s, H_s, W_s]",
        "formula": "s^k, r^k = Dynamics(s^{k-1}, a^k); p^k, v^k = Prediction(s^k)",
        "summary": "Unrolls latent states under hypothetical actions purely forward in search space without needing game simulator rules.",
        "subModules": [
          "Action-Conditioned Dyn",
          "Reward Scalar Predictor",
          "Policy Logits + Value V(s)"
        ],
        "tensorPatterns": [
          "dynamics_network",
          "prediction_network"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 5,
        "edgesFrom": [
          "muz_rep"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "muz_mcts",
        "label": "Latent Monte Carlo Tree Search (PUCT Value Lookahead)",
        "badge": "LATENT MCTS (PUCT)",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[N_sim, N_actions]",
        "formula": "a* = argmax_a [ Q(s, a) + P(s, a) * sqrt(N) / (1 + n(s, a)) ]",
        "summary": "Executes hundreds of parallel PUCT lookahead rollouts inside learned latent dynamics to refine move quality before acting.",
        "subModules": [
          "UCB / PUCT Exploration",
          "Learned Tree Backup",
          "Visit-Count Policy"
        ],
        "tensorPatterns": [
          "mcts"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 5,
        "edgesFrom": [
          "muz_dyn"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "muz_out",
        "label": "Search-Refined Policy Distribution pi_MCTS & Root Value Head",
        "badge": "MCTS POLICY HEAD",
        "opKind": "action",
        "componentKind": "action_policy",
        "shapeExpr": "[B, N_actions]",
        "formula": "a_t ~ VisitCount_Policy(MCTS_Root)^{1/temp}",
        "summary": "Selects superhuman strategic actions backed by explicit lookahead verification without human domain rules.",
        "subModules": [
          "Root Visit Normalization",
          "Strategic Action Sample",
          "Self-Play Target"
        ],
        "tensorPatterns": [
          "policy_head",
          "value_head"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "muz_mcts"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "world_models.simulator_surrogate",
    "domainFamily": "world_models",
    "title": "Real-Time Neural Game/Physics Frame Emulator (GameNGen / Neural Engine)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.diffusion_score"
    ],
    "modelTypes": [
      "gamengen_sim",
      "neural_physics_sim"
    ],
    "architectures": [
      "GameNGenSimulatorModel",
      "NeuralEngineEmulator"
    ],
    "tensorPatterns": [
      "noise_aug",
      "history_frames",
      "emulator_unet"
    ],
    "pipelineTags": [
      "video-classification"
    ],
    "repoKeywords": [
      "gamengen",
      "neural-game-engine"
    ],
    "stages": [
      {
        "id": "sim_buf",
        "label": "Interactive Frame History Buffer & Input State Conditioner",
        "badge": "FRAME BUFFER + CTRL",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, T_buf*C, H, W]",
        "formula": "B_in = Normalize(Concat(Frame_{t-k:t}, Mouse_or_Key_State_t))",
        "summary": "Maintains a rolling buffer of recent rendered/real environment frames paired with instantaneous user control signals (Oasis / GameNGen).",
        "subModules": [
          "Rolling Canvas Buffer",
          "Action / Camera Injection",
          "Noise Augmentation"
        ],
        "tensorPatterns": [
          "input_buffer"
        ],
        "previewKind": "causal",
        "column": "left",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "sim_enc",
        "label": "Compressed Spatial VAE Latent Encoder",
        "badge": "SPATIAL VAE ENC",
        "opKind": "latent",
        "componentKind": "vae_encoder",
        "shapeExpr": "[B, C_lat, H/8, W/8]",
        "formula": "Z_hist = VAE_Enc(B_in) [8x Spatial Compression for 20+ FPS]",
        "summary": "Compresses pixel buffers cleanly into compact spatial latents so real-time interactive diffusion runs smoothly at 20+ FPS.",
        "subModules": [
          "Fast Spatial Downsample",
          "Compact Channel Latent",
          "History Stack"
        ],
        "tensorPatterns": [
          "vae\\.encoder"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "edgesFrom": [
          "sim_buf"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "sim_unet",
        "label": "Interactive Real-Time Latent Diffusion / DiT Dynamics Engine",
        "badge": "REAL-TIME WORLD DIT",
        "opKind": "attention",
        "componentKind": "dit_block",
        "shapeExpr": "[B, C_lat, H/8, W/8]",
        "formula": "Z_{t+1} = CausalDiT_or_UNet(Z_hist, NoisyNext, Control_a_t, t)",
        "summary": "Synthesizes consistent 3D camera panning, lighting, and object persistence interactively in response to live mouse/keyboard events.",
        "subModules": [
          "Causal History Cross-Attn",
          "Action Control Modulate",
          "Fast 4-Step Diffusion"
        ],
        "tensorPatterns": [
          "dit",
          "unet"
        ],
        "previewKind": "causal",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 16,
        "edgesFrom": [
          "sim_enc"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "sim_vae",
        "label": "Fast Low-Latency VAE Pixel Frame Synthesis Output Head",
        "badge": "20FPS FRAME OUT",
        "opKind": "renderer",
        "componentKind": "vae_decoder",
        "shapeExpr": "[B, 3, H, W]",
        "formula": "Frame_out = TinyVAE_Dec(Z_{t+1}) -> Display @ Real-Time Refresh",
        "summary": "Reconstructs crisp interactive frames immediately onto screen buffers ready for the next control input tick.",
        "subModules": [
          "TAESD / Causal Decoder",
          "Frame Rate Target Out",
          "Interactive Loop Ready"
        ],
        "tensorPatterns": [
          "vae\\.decoder"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "sim_unet"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  }
] as SubfamilyCatalogEntry[]
