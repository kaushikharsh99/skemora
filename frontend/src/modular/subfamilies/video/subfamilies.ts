import type { SubfamilyCatalogEntry } from '../../../engine/domains/types'

export const SUBFAMILIES = [
  {
    "id": "video.diffusion_dit_flow_generation",
    "domainFamily": "video",
    "title": "3D-RoPE Spatiotemporal Video Flow DiT (Wan / LTX / CogVideoX / HunyuanVideo)",
    "priority": "P2",
    "status": "verified_template",
    "generativeParadigms": [
      "generative.flow_matching"
    ],
    "trainingObjectives": [
      "objective.reconstruction"
    ],
    "modelTypes": [
      "wan",
      "wan_vace",
      "ltx_video",
      "ltx2",
      "cogvideox",
      "hunyuan_video",
      "mochi",
      "cosmos_video",
      "t2v",
      "i2v",
      "vace",
      "ti2v",
      "stdit3"
    ],
    "diffusersClasses": [
      "WanTransformer3DModel",
      "LTXVideoTransformer3DModel",
      "LTX2Transformer3DModel",
      "CogVideoXTransformer3DModel",
      "HunyuanVideoTransformer3DModel",
      "HunyuanVideo15Transformer3DModel",
      "MochiTransformer3DModel",
      "CosmosTransformer3DModel",
      "AllegroTransformer3DModel",
      "LatteTransformer3DModel",
      "EasyAnimateTransformer3DModel",
      "ConsisIDTransformer3DModel",
      "HeliosTransformer3DModel",
      "MotifTransformer3DModel",
      "PAN2Transformer3DModel",
      "ChronoEditTransformer3DModel",
      "AnyFlowTransformer3DModel",
      "WanPipeline",
      "CogVideoXPipeline",
      "CogVideoXImageToVideoPipeline",
      "HunyuanVideoPipeline",
      "HunyuanVideo_1_5_Pipeline",
      "HunyuanVideoTransformer3DModelPacked",
      "LTXPipeline",
      "LTX2Pipeline",
      "AllegroPipeline",
      "StepVideoPipeline",
      "MiniMaxH3ModularPipeline"
    ],
    "configKeys": [
      "rope_axes_dim",
      "temporal_compression_ratio"
    ],
    "tensorPatterns": [
      "patch_embedding",
      "blocks\\.",
      "rope_3d",
      "time_embedder"
    ],
    "pipelineTags": [
      "text-to-video",
      "image-to-video"
    ],
    "repoKeywords": [
      "wan2",
      "ltx-video",
      "cogvideox",
      "hunyuanvideo",
      "mochi",
      "open-sora",
      "opensora",
      "ltx-2",
      "framepack",
      "wan2.1",
      "wan2.2",
      "skyreels",
      "sana-video",
      "pyramid-flow",
      "minimax-h3",
      "magi-1",
      "mimicmotion",
      "dreamdojo"
    ],
    "stages": [
      {
        "id": "vdit_cond",
        "label": "Long-Context Text Prompt Encoder (UMT5 / T5 / LLaMA)",
        "badge": "PROMPT ENC",
        "opKind": "embed",
        "componentKind": "clip_text_encoder",
        "shapeExpr": "[B, L_txt, D]",
        "formula": "c_txt = PromptProj(T5_or_LLM(prompt))",
        "summary": "Encodes rich temporal motion, camera panning, and scene instructions into conditioning vectors.",
        "subModules": [
          "Prompt Tokenize",
          "Text Self-Attn",
          "Context Linear Align"
        ],
        "tensorPatterns": [
          "text_encoder",
          "condition_embedder"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 12,
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "vdit_time",
        "label": "Flow Timestep Sinusoidal Schedule & Frame-Rate Cond",
        "badge": "FLOW SCHEDULE",
        "opKind": "embed",
        "componentKind": "timestep_schedule",
        "shapeExpr": "[B, D_t]",
        "formula": "t_emb = MLP(Sinusoid(t)) + FPS_Embed",
        "summary": "Generates flow-matching velocity step t conditioning shared across every 3D DiT block.",
        "subModules": [
          "Timestep Sinusoid",
          "Flow Schedule MLP"
        ],
        "tensorPatterns": [
          "time_embedder"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "vdit_vae_in",
        "label": "3D Causal Spatio-Temporal VAE Video Compressor",
        "badge": "3D CAUSAL VAE",
        "opKind": "conv",
        "componentKind": "vae_encoder",
        "shapeExpr": "[B, C_lat, T/4, H/8, W/8]",
        "formula": "z_t = Causal3DVAE_Enc(Video) * (1 - t) + eps * t",
        "summary": "Compresses pixels spatially by 8x and temporally by 4x via causal 3D convolutions with temporal feature caching.",
        "subModules": [
          "Causal 3D Conv Pyramid",
          "Mid Bottleneck Attn",
          "Latent Video Code"
        ],
        "tensorPatterns": [
          "vae\\.encoder"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "vdit_cond",
          "vdit_time"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "vdit_blocks",
        "label": "3D Axial RoPE Spatio-Temporal DiT + Flow Stack",
        "badge": "3D-ROPE DIT",
        "opKind": "attention",
        "componentKind": "dit_block",
        "shapeExpr": "[B, N_vtok, D]",
        "formula": "H = AdaLN_3DRoPE_SelfAttn(CrossAttn(H, c_txt)); z_{t-dt} = z_t - dt * v_theta",
        "summary": "Attends jointly across (T, H, W) latent coordinates with decoupled 3D RoPE, text cross-attention, and optional audio track synchronization.",
        "subModules": [
          "Latent Tubelet Patchify + 3D RoPE",
          "AdaLN-Zero Modulation",
          "3D Joint & Text Cross-Attn",
          "Rectified-Flow Denoise Loop"
        ],
        "tensorPatterns": [
          "blocks",
          "transformer_blocks"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 30,
        "edgesFrom": [
          "vdit_vae_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)",
        "subSteps": [
          {
            "id": "vdit_rope3d",
            "label": "3D-RoPE Axis Rotation",
            "badge": "3D-ROPE",
            "formula": "Q, K = RoPE_3D(t, h, w)",
            "shapeExpr": "[B, T*H*W, D_enc]",
            "summary": "Jointly encodes temporal frame index and 2D spatial patch coordinates."
          },
          {
            "id": "vdit_flow",
            "label": "Rectified Flow Velocity Update",
            "badge": "FLOW",
            "formula": "z_{t-dt} = z_t - dt * v_theta(z_t, t)",
            "shapeExpr": "[B, C_latent, T, H, W]",
            "summary": "Advances video latent along straight ODE denoising trajectory."
          }
        ]
      },
      {
        "id": "vdit_out",
        "label": "3D Causal VAE Video Decoder (+ Audio Vocoder)",
        "badge": "3D VAE DECODE",
        "opKind": "renderer",
        "componentKind": "vae_decoder",
        "shapeExpr": "[B, 3, T_vid, H, W]",
        "formula": "Video_hat = Causal3DVAE_Dec(z_0)",
        "summary": "Expands denoised 3D latents 4x temporally and 8x spatially back into smooth coherent video frames.",
        "subModules": [
          "Post-Quant 3D Conv",
          "4x Time / 8x Space Up-Blocks",
          "RGB Video Synthesis"
        ],
        "tensorPatterns": [
          "vae\\.decoder",
          "proj_out"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "vdit_blocks"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "libraryNames": [
      "wan2.2",
      "cosmos"
    ],
    "paramFormula": "dit_block(L * (attn + ffn + adaln))"
  },
  {
    "id": "video.diffusion_unet_temporal",
    "domainFamily": "video",
    "title": "Spatio-Temporal Motion U-Net (SVD / AnimateDiff / I2VGenXL)",
    "priority": "P2",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.diffusion_score"
    ],
    "trainingObjectives": [
      "objective.reconstruction"
    ],
    "modelTypes": [
      "svd",
      "animatediff",
      "i2vgen_xl",
      "unet3d_video"
    ],
    "diffusersClasses": [
      "UNet3DConditionModel",
      "UNetSpatioTemporalConditionModel",
      "UNetMotionModel",
      "MotionAdapter",
      "I2VGenXLUNet",
      "StableVideoDiffusionPipeline",
      "I2VGenXLPipeline",
      "TextToVideoSDPipeline"
    ],
    "configKeys": [
      "num_frames",
      "addition_time_embed_dim"
    ],
    "tensorPatterns": [
      "temporal_transformer_blocks",
      "motion_modules",
      "temp_conv"
    ],
    "pipelineTags": [
      "image-to-video",
      "text-to-video"
    ],
    "repoKeywords": [
      "svd",
      "animatediff",
      "i2vgen",
      "echomimic",
      "hallo",
      "musetalk",
      "liveportrait",
      "videocrafter"
    ],
    "stages": [
      {
        "id": "vunet_cond",
        "label": "CLIP Image / Text Conditioning & Motion Bucket",
        "badge": "CLIP + MOTION",
        "opKind": "embed",
        "componentKind": "clip_text_encoder",
        "shapeExpr": "[B, N_ctx, D_c]",
        "formula": "c = CLIP(img_or_txt); m_emb = Embed(fps, motion_id)",
        "summary": "Conditions temporal synthesis on reference frame, prompt, frame rate, and motion bucket strength.",
        "subModules": [
          "Prompt/Img Tokenize",
          "CLIP Features",
          "Motion Bucket Inject"
        ],
        "tensorPatterns": [
          "image_encoder",
          "add_embedding"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 12,
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "vunet_time",
        "label": "Diffusion Timestep Schedule MLP",
        "badge": "TIMESTEP",
        "opKind": "embed",
        "componentKind": "timestep_schedule",
        "shapeExpr": "[B, D_t]",
        "formula": "t_emb = MLP(Sinusoid(t))",
        "summary": "Encodes diffusion timestep scalar t modulating both spatial and temporal ResBlocks.",
        "subModules": [
          "Timestep Sinusoid",
          "Time Projection MLP"
        ],
        "tensorPatterns": [
          "time_embedding"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "vunet_down",
        "label": "Factorized Spatial 2D + 1D Motion U-Net Down",
        "badge": "2D+1D DOWN",
        "opKind": "conv",
        "componentKind": "unet_down",
        "shapeExpr": "[B*T, C_s, H_s, W_s]",
        "formula": "h = Mix_alpha(SpatialBlock(h), Temporal1DBlock(Reshape_T(h)))",
        "summary": "Alternates frozen 2D SD spatial convolutions with inserted 1D temporal attention modules along frame axis T.",
        "subModules": [
          "ConvIn Stem",
          "2D+1D Motion ResBlocks",
          "Spatial+Temporal CrossAttn",
          "Skip Pyramid Down"
        ],
        "tensorPatterns": [
          "down_blocks",
          "temporal_transformer"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "vunet_cond",
          "vunet_time"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "vunet_up",
        "label": "Skip-Connected 3D U-Net Up + Denoising Loop",
        "badge": "UP + DENOISE",
        "opKind": "sampler",
        "componentKind": "unet_up",
        "shapeExpr": "[B*T, 4, H/8, W/8]",
        "formula": "z_{t-1} = DenoiseStep(UpBlock3D(Concat(h_up, skip)))",
        "summary": "Upsamples denoised spatiotemporal latents across skip rails over multi-step scheduler iterations.",
        "subModules": [
          "Skip Concat",
          "2D+1D Up-Blocks",
          "CFG Noise Prediction",
          "Denoising Loop"
        ],
        "tensorPatterns": [
          "up_blocks",
          "conv_out"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 16,
        "edgesFrom": [
          "vunet_down"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "vunet_vae",
        "label": "Video / Image KL-VAE Decoder",
        "badge": "KL-VAE DECODE",
        "opKind": "renderer",
        "componentKind": "vae_decoder",
        "shapeExpr": "[B, T, 3, H, W]",
        "formula": "Video_hat = VAE_Dec(z_0)",
        "summary": "Reconstructs sharp RGB video frames from denoised temporal latent sequence.",
        "subModules": [
          "Post-Quant Conv",
          "Frame Upsample Pyramid",
          "RGB Frame Synthesis"
        ],
        "tensorPatterns": [
          "vae"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "vunet_up"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "libraryNames": [
      "hallo",
      "liveportrait"
    ],
    "paramFormula": "unet_conv(sum(3x3 * C^2))"
  },
  {
    "id": "video.factorized_spatiotemporal_transformer",
    "domainFamily": "video",
    "title": "Divided Space-Time Video Transformer (TimeSformer)",
    "priority": "P3",
    "status": "declarative_preview",
    "taskHeads": [
      "head.sequence_classification",
      "head.embedding_pooling"
    ],
    "modelTypes": [
      "timesformer",
      "vivit_factorized"
    ],
    "architectures": [
      "TimesformerForVideoClassification",
      "TimesformerModel"
    ],
    "tensorPatterns": [
      "temporal_attention",
      "temporal_dense",
      "time_embeddings"
    ],
    "pipelineTags": [
      "video-classification"
    ],
    "repoKeywords": [
      "timesformer"
    ],
    "stages": [
      {
        "id": "fact_in",
        "label": "Frame Patchify + Spatial & Temporal Pos Embed",
        "badge": "2D+T EMBED",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, T, N_p, D_enc]",
        "formula": "X_0 = PatchEmbed_2D(V) + E_space + E_time",
        "summary": "Splits each video frame into 2D patches tagged with separate spatial and temporal positional signals.",
        "subModules": [
          "Frame Patch Conv2d",
          "Space+Time Coordinate Signals"
        ],
        "tensorPatterns": [
          "embeddings"
        ],
        "previewKind": "bidirectional",
        "visualKind": "patchify",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "fact_time",
        "label": "Divided Temporal Self-Attention (Same Coordinate Across T)",
        "badge": "TEMPORAL ATTN",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B*N_p, T, D_enc]",
        "formula": "Z_t = Softmax(Q_t * K_t^T) * V_t + X",
        "summary": "First attends strictly along frame axis T at each fixed spatial patch location (O(T^2 * N) savings).",
        "subModules": [
          "Pre-Norm",
          "Same-Coord Temporal QKV",
          "Temporal Softmax",
          "Residual Update"
        ],
        "tensorPatterns": [
          "temporal_attention"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "fact_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "fact_space",
        "label": "Divided Spatial Self-Attention + FFN Stack",
        "badge": "SPATIAL ATTN",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B*T, N_p, D_enc]",
        "formula": "Z_s = MLP(Softmax(Q_s * K_s^T) * V_s + Z_t)",
        "summary": "Then attends strictly within each frame spatial grid before MLP mixing.",
        "subModules": [
          "Pre-Norm",
          "Within-Frame QKV",
          "Spatial Bidirectional Attn",
          "GELU FFN"
        ],
        "tensorPatterns": [
          "attention",
          "intermediate"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "fact_time"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "fact_head",
        "label": "[CLS] Video Summary & Action Classification Head",
        "badge": "ACTION HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_classes]",
        "formula": "logits = Classifier(LN(H_[CLS]))",
        "summary": "Aggregates final space-time summary tokens into video action predictions.",
        "subModules": [
          "Final Norm",
          "Action Linear Classifier",
          "Class Distribution"
        ],
        "tensorPatterns": [
          "classifier"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "fact_space"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "video.joint_spatiotemporal_transformer",
    "domainFamily": "video",
    "title": "Joint Spatiotemporal Tubelet Transformer (ViViT / VideoPrism / XCLIP)",
    "priority": "P3",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.contrastive_alignment",
      "objective.masked_reconstruction"
    ],
    "taskHeads": [
      "head.sequence_classification",
      "head.embedding_pooling"
    ],
    "modelTypes": [
      "vivit",
      "videoprism",
      "videomt",
      "xclip",
      "tvp"
    ],
    "architectures": [
      "VivitForVideoClassification",
      "XCLIPModel",
      "TvpForVideoGrounding"
    ],
    "configKeys": [
      "tubelet_size"
    ],
    "tensorPatterns": [
      "tubelet",
      "mit\\.",
      "prompts_generator"
    ],
    "pipelineTags": [
      "video-classification",
      "zero-shot-video-classification"
    ],
    "repoKeywords": [
      "vivit",
      "videoprism",
      "xclip",
      "internvideo2"
    ],
    "stages": [
      {
        "id": "vid_input",
        "label": "3D Spatio-Temporal Tubelet Conv3D Stem",
        "badge": "TUBELET 3D",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, N_t*N_h*N_w, D_enc]",
        "formula": "X_0 = Conv3d(Video, kernel=(p_t, p_h, p_w)) + Pos3D",
        "summary": "Extracts non-overlapping 3D volumetric tubelets directly across consecutive video frames.",
        "subModules": [
          "Tubelet Conv3D Projection",
          "3D Positional Encoding"
        ],
        "tensorPatterns": [
          "patch_embeddings"
        ],
        "previewKind": "bidirectional",
        "visualKind": "patchify",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "vid_joint",
        "label": "Joint 3D Spatio-Temporal Multi-Head Attention Stack",
        "badge": "JOINT 3D ATTN",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_3d, D_enc]",
        "formula": "H = JointTransformer3D(X_0)",
        "summary": "Lets every 3D tubelet token attend freely across both spatial neighbors and every timestamp simultaneously.",
        "subModules": [
          "Pre-Norm",
          "Joint 3D QKV",
          "All-Pairs 3D Softmax",
          "SwiGLU / GELU Stack"
        ],
        "tensorPatterns": [
          "encoder\\.layer"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "vid_input"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "vid_pool",
        "label": "Attentive / Mean Spatio-Temporal Token Pooler",
        "badge": "ATTN POOL",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, D_enc]",
        "formula": "z_vid = CrossAttn(q_probe, K = H, V = H)",
        "summary": "Pools 3D tubelet representations via learnable probe queries into compact video-level vectors.",
        "subModules": [
          "Probe Query",
          "3D Token Cross-Attn",
          "Pooled Video Feature"
        ],
        "tensorPatterns": [
          "pooler",
          "probe"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "vid_joint"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "vid_head",
        "label": "Action / Contrastive Video-Text Align Head",
        "badge": "VIDEO HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, D_out]",
        "formula": "logits = Head(z_vid)",
        "summary": "Outputs video action categories or contrastive video-language alignment vectors.",
        "subModules": [
          "Post-Norm",
          "Projection Head"
        ],
        "tensorPatterns": [
          "classifier",
          "visual_projection"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "vid_pool"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "video.masked_video_pretraining",
    "domainFamily": "video",
    "title": "Masked Tube Video Pretraining (VideoMAE / VideoMAE-v2 / MaskFeat)",
    "priority": "P3",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.masked_reconstruction"
    ],
    "modelTypes": [
      "videomae",
      "videomae_v2",
      "maskfeat"
    ],
    "architectures": [
      "VideoMAEForVideoClassification",
      "VideoMAEForPreTraining"
    ],
    "tensorPatterns": [
      "videomae\\.encoder",
      "decoder\\.decoder_layers",
      "decoder_pred"
    ],
    "pipelineTags": [
      "video-classification"
    ],
    "repoKeywords": [
      "videomae",
      "maskfeat"
    ],
    "stages": [
      {
        "id": "vmae_in",
        "label": "3D Tube Masking Stem (Keep ~10% Unmasked)",
        "badge": "90% TUBE MASK",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, 0.1*N_3d, D_enc]",
        "formula": "X_vis = Keep10Pct(TubeletEmbed(V) + Sincos3D)",
        "summary": "Drops 90% of spatiotemporal tubes consistently across frames preventing trivial adjacent-frame leakage.",
        "subModules": [
          "Tubelet Conv3D",
          "90% Tube Masking"
        ],
        "tensorPatterns": [
          "embeddings",
          "mask_token"
        ],
        "previewKind": "bidirectional",
        "visualKind": "patchify",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "vmae_enc",
        "label": "Asymmetric Deep 3D ViT Visible Encoder",
        "badge": "VISIBLE 3D ENC",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, 0.1*N_3d, D_enc]",
        "formula": "H_vis = Joint3DViT(X_vis)",
        "summary": "Processes remaining 10% visible tubelets deeply across ViT layers.",
        "subModules": [
          "Visible Norm",
          "3D Bidirectional Attn",
          "Encoder MLP Stack"
        ],
        "tensorPatterns": [
          "encoder"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "vmae_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "vmae_dec",
        "label": "Shallow Masked Tube Reconstruction Decoder",
        "badge": "MASK DECODER",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_3d, D_dec]",
        "formula": "H_all = Shallow3DDec(Concat(H_vis, MaskTokens))",
        "summary": "Inserts shared [MASK] tube tokens and reconstructs missing motion trajectories cleanly.",
        "subModules": [
          "[MASK] Insertion",
          "Decoder 3D Attn",
          "Lightweight Decoder Stack"
        ],
        "tensorPatterns": [
          "decoder"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "decoder_num_hidden_layers",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "vmae_enc"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "vmae_head",
        "label": "RGB Cube / Motion Pixel Regression Head",
        "badge": "TUBE RECON",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_mask, p_t*p*p*3]",
        "formula": "Pixels_hat = Linear(H_all[masked])",
        "summary": "Predicts normalized pixel values inside all masked 3D video cubes.",
        "subModules": [
          "Decoder Norm",
          "Linear Pixel Target Head"
        ],
        "tensorPatterns": [
          "decoder\\.head"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "vmae_dec"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "video.cnn_3d",
    "domainFamily": "video",
    "title": "3D & SlowFast ConvNet Video Backbone (I3D / R(2+1)D / SlowFast)",
    "priority": "P3",
    "status": "declarative_preview",
    "taskHeads": [
      "head.sequence_classification"
    ],
    "modelTypes": [
      "c3d",
      "i3d",
      "r2plus1d",
      "slowfast"
    ],
    "architectures": [
      "SlowFastModel",
      "I3DModel",
      "R2Plus1DModel",
      "C3DModel"
    ],
    "tensorPatterns": [
      "slow_path",
      "fast_path",
      "conv3d",
      "r2plus1d"
    ],
    "pipelineTags": [
      "video-classification"
    ],
    "repoKeywords": [
      "slowfast",
      "i3d",
      "r2plus1d",
      "c3d"
    ],
    "stages": [
      {
        "id": "c3d_slow",
        "label": "Slow Semantic Pathway (3D Convs @ Low FPS)",
        "badge": "SLOW PATH",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, C_s, T/8, H_s, W_s]",
        "formula": "F_slow = ResBlock3D_Sparse(V_slow)",
        "summary": "Processes low-framerate pathway with wide channels specializing on rich object semantics and scene identity.",
        "subModules": [
          "Slow Stem 3D",
          "Sparse Frame 3D ResBlocks"
        ],
        "tensorPatterns": [
          "fast_path",
          "pathway0"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 4,
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "c3d_fast",
        "label": "Fast Motion Pathway (Slim 3D Convs @ High FPS)",
        "badge": "FAST PATH",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, C_s/8, T, H_s, W_s]",
        "formula": "F_fast = ResBlock3D_Dense(V_fast)",
        "summary": "Processes high-framerate pathway with 1/8 narrow channel width capturing rapid micro-motion without heavy FLOPs.",
        "subModules": [
          "Fast Dense Frame Stem",
          "High-FPS Narrow 3D ResBlocks"
        ],
        "tensorPatterns": [
          "pathway1"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "defaultRepeatCount": 4,
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "c3d_fuse",
        "label": "Time-Strided Lateral Fusion Bridge",
        "badge": "LATERAL FUSE",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, C_total, T/8, H/32, W/32]",
        "formula": "F_merged = Concat(F_slow, StridedConv3D(F_fast))",
        "summary": "Transfers high-speed motion activations from Fast into Slow pathway across pyramid stages.",
        "subModules": [
          "Lateral Strided Conv",
          "Dual-Path Merge"
        ],
        "tensorPatterns": [
          "lateral"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 3,
        "edgesFrom": [
          "c3d_slow",
          "c3d_fast"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "c3d_head",
        "label": "Global 3D Spatio-Temporal Pool & Action Classifier",
        "badge": "3D ACTION HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_actions]",
        "formula": "logits = Classifier(Dropout(AvgPool3D(F_merged)))",
        "summary": "Pools merged slow-fast spatiotemporal activations into video action labels.",
        "subModules": [
          "Global 3D Pool",
          "Dropout + Classifier"
        ],
        "tensorPatterns": [
          "blocks\\.6",
          "proj"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "c3d_fuse"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "video.hierarchical_window_transformer",
    "domainFamily": "video",
    "title": "3D Window & Multiscale Pooling Transformer (Video Swin / MViTv2)",
    "priority": "P3",
    "status": "declarative_preview",
    "taskHeads": [
      "head.sequence_classification",
      "head.embedding_pooling"
    ],
    "modelTypes": [
      "video_swin",
      "mvit",
      "mvitv2"
    ],
    "architectures": [
      "VideoSwinModel",
      "MViTV2Model",
      "MViTForVideoClassification"
    ],
    "tensorPatterns": [
      "w_msa_3d",
      "pool_q",
      "pool_k",
      "patch_merging"
    ],
    "pipelineTags": [
      "video-classification"
    ],
    "repoKeywords": [
      "video-swin",
      "mvit",
      "mvitv2"
    ],
    "stages": [
      {
        "id": "vswin_stem",
        "label": "3D Patch Partition & MViT Multi-Scale Stem",
        "badge": "3D PATCH STEM",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, T/2, H/4, W/4, C]",
        "formula": "X_0 = Conv3d_2x4x4(V)",
        "summary": "Initializes hierarchical space-time patch volume with channel depth C.",
        "subModules": [
          "3D Patch Conv Stem",
          "LayerNorm"
        ],
        "tensorPatterns": [
          "patch_embed"
        ],
        "previewKind": "bidirectional",
        "visualKind": "patchify",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "vswin_stages",
        "label": "Multi-Stage 3D Shifted-Window Attention (4 Scales)",
        "badge": "3D SWIN STAGES",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, T_s*H_s*W_s, C_s]",
        "formula": "H = WMSA_3D_Shift(X) + PatchMerge3D",
        "summary": "Computes local 3D cuboid window attention, shifts cuboids halfway across space-time, and merges patches hierarchically.",
        "subModules": [
          "3D Local Cuboid Attn",
          "Shifted 3D Window Attn",
          "4-Stage Pyramid Merge"
        ],
        "tensorPatterns": [
          "layers"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "depths",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "vswin_stem"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "vswin_norm",
        "label": "Global Spatio-Temporal Feature Norm & AvgPool",
        "badge": "3D POOL",
        "opKind": "pool",
        "componentKind": "task_head",
        "shapeExpr": "[B, C_4]",
        "formula": "z = Mean_{t,h,w}(LayerNorm(H_final))",
        "summary": "Pools final coarse semantic stage across space and time.",
        "subModules": [
          "Post-Norm",
          "3D Spatial-Temporal Pool"
        ],
        "tensorPatterns": [
          "norm"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "vswin_stages"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "vswin_head",
        "label": "Action Recognition Linear Classifier",
        "badge": "ACTION HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_classes]",
        "formula": "logits = Classifier(z)",
        "summary": "Projects pooled hierarchical features to video action probabilities.",
        "subModules": [
          "Linear Action Head",
          "Class Scores"
        ],
        "tensorPatterns": [
          "head",
          "cls_head"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "vswin_norm"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "video.streaming_memory",
    "domainFamily": "video",
    "title": "Streaming Video Memory Attention (SAM 2 Video / Cutie / XMem)",
    "priority": "P3",
    "status": "declarative_preview",
    "taskHeads": [
      "head.instance_segmentation"
    ],
    "modelTypes": [
      "sam2_video",
      "sam3_video",
      "cutie",
      "xmem",
      "deva"
    ],
    "architectures": [
      "Sam2VideoModel",
      "Sam3VideoModel",
      "CutieModel"
    ],
    "configKeys": [
      "num_maskmem",
      "memory_attention_config"
    ],
    "tensorPatterns": [
      "memory_attention",
      "memory_encoder",
      "obj_ptr_proj"
    ],
    "pipelineTags": [
      "video-classification",
      "mask-generation"
    ],
    "repoKeywords": [
      "sam2",
      "sam3",
      "cutie",
      "xmem"
    ],
    "stages": [
      {
        "id": "strm_enc",
        "label": "Streaming Frame Visual Encoder",
        "badge": "FRAME ENC",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, H_p*W_p, D]",
        "formula": "F_t = FrameEncoder(I_t)",
        "summary": "Encodes live incoming video frame t online without needing future frames.",
        "subModules": [
          "Frame Patch Embed",
          "Window/Global Encoder Attn",
          "FPN Spatial Feature"
        ],
        "tensorPatterns": [
          "image_encoder"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 12,
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "strm_memattn",
        "label": "Memory Cross-Attention Against Rolling Frame Bank",
        "badge": "MEMORY X-ATTN",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, H_p*W_p, D]",
        "formula": "F_cond = CrossAttn(Q = F_t + Pos, KV = MemoryBank_{t-K..t-1})",
        "summary": "Retrieves tracked object identities, appearance cues, and occlusion masks from past frames stored in the rolling FIFO ring buffer.",
        "subModules": [
          "Rolling Memory Buffer Lookup",
          "Cross-Frame Memory Attn",
          "Identity Residual Merge"
        ],
        "tensorPatterns": [
          "memory_attention"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "strm_enc"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "strm_dec",
        "label": "Prompted Two-Way Mask Prediction Decoder",
        "badge": "MASK DECODER",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, H/4, W/4]",
        "formula": "Mask_t = MaskDecoder(F_cond, ObjectPointer_t)",
        "summary": "Decodes crisp per-frame segmentation mask and object pointer embedding for frame t.",
        "subModules": [
          "Object Pointer Cross-Attn",
          "Transposed Conv Mask Up"
        ],
        "tensorPatterns": [
          "sam_mask_decoder"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "strm_memattn"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "strm_bank",
        "label": "Memory Encoder & Rolling FIFO Ring Update",
        "badge": "FIFO UPDATE",
        "opKind": "memory",
        "componentKind": "task_head",
        "shapeExpr": "Bank [K_past, H_p, W_p, D_mem]",
        "formula": "Mem_new = MemoryEnc(F_t, Mask_t); PushFIFO(Mem_new)",
        "summary": "Encodes current mask + appearance into compact memory slot written into ring buffer for frame t+1.",
        "subModules": [
          "Mask+Frame Fusion",
          "Ring Buffer Evict/Push"
        ],
        "tensorPatterns": [
          "memory_encoder"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "strm_dec"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "video.temporal_convolution",
    "domainFamily": "video",
    "title": "Temporal Shift & Dynamic Multi-Scale Temporal CNN (TSM / TAM)",
    "priority": "P6",
    "status": "declarative_preview",
    "taskHeads": [
      "head.sequence_classification"
    ],
    "modelTypes": [
      "tsm",
      "tam_video"
    ],
    "architectures": [
      "TSMVideoClassifier",
      "TAMVideoModel"
    ],
    "tensorPatterns": [
      "temporal_shift",
      "tam_branch",
      "conv2d"
    ],
    "pipelineTags": [
      "video-classification"
    ],
    "repoKeywords": [
      "tsm",
      "temporal-shift",
      "tam"
    ],
    "stages": [
      {
        "id": "tsm_shift",
        "label": "Zero-FLOP Bidirectional Temporal Channel Shift (TSM)",
        "badge": "TEMPORAL SHIFT",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B*T, C, H, W]",
        "formula": "Shift(X[:, :C/8, t-1]); Shift(X[:, C/8:C/4, t+1])",
        "summary": "Shifts a slice of channel tensors one frame backward and forward in time along buffer memory at zero FLOP cost.",
        "subModules": [
          "Channel Buffer Temporal Shift",
          "Bidirectional Frame Mix"
        ],
        "tensorPatterns": [
          "shift"
        ],
        "previewKind": "bidirectional",
        "visualKind": "conv_scan",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "tsm_2d",
        "label": "Standard 2D Spatial ResNet Convolutions Over Shifted Channels",
        "badge": "2D RESNET",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B*T, C_out, H/32, W/32]",
        "formula": "F_t = ResNet2D_Blocks(ShiftedFeatures_t)",
        "summary": "Runs fast 2D spatial convolutions that now implicitly mix temporal features cleanly through shifted channels.",
        "subModules": [
          "Conv2D Bottleneck Stack",
          "Temporal Residual Merge"
        ],
        "tensorPatterns": [
          "base_model",
          "layer"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 8,
        "edgesFrom": [
          "tsm_shift"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "tsm_pool",
        "label": "Temporal Frame Consensus Average Pool",
        "badge": "TEMPORAL CONSENSUS",
        "opKind": "pool",
        "componentKind": "task_head",
        "shapeExpr": "[B, C_out]",
        "formula": "z_vid = Mean_{t}(F_t)",
        "summary": "Averages per-frame embeddings across temporal segments.",
        "subModules": [
          "Per-Frame Feature Norm",
          "Temporal Segment Consensus"
        ],
        "tensorPatterns": [
          "consensus"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "tsm_2d"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "tsm_head",
        "label": "Linear Video Action Classifier",
        "badge": "CLASSIFIER",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_classes]",
        "formula": "logits = W_cls * Dropout(z_vid)",
        "summary": "Outputs final video action probabilities cleanly.",
        "subModules": [
          "Dropout + Linear Head",
          "Action Distribution"
        ],
        "tensorPatterns": [
          "fc"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "tsm_pool"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "unet_conv(sum(3x3 * C^2))"
  },
  {
    "id": "video.object_tracking_memory",
    "domainFamily": "video",
    "title": "End-to-End Query Propagation Multi-Object Tracker (MOTR / TrackFormer)",
    "priority": "P6",
    "status": "declarative_preview",
    "taskHeads": [
      "head.object_detection"
    ],
    "modelTypes": [
      "motr",
      "trackformer"
    ],
    "architectures": [
      "MOTRTrackerModel",
      "TrackFormerModel"
    ],
    "tensorPatterns": [
      "track_query",
      "qim",
      "detr\\.decoder"
    ],
    "pipelineTags": [
      "object-detection"
    ],
    "repoKeywords": [
      "motr",
      "trackformer",
      "multi-object-tracking"
    ],
    "stages": [
      {
        "id": "motr_det",
        "label": "Frame Visual Backbone & Deformable DETR Encoder",
        "badge": "DETECTOR ENC",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_spatial, D]",
        "formula": "F_t = DeformEnc(Backbone(I_t))",
        "summary": "Extracts multi-scale frame spatial encodings for joint tracking + detection.",
        "subModules": [
          "ResNet/Swin Frame Stem",
          "Deformable Frame Encoder"
        ],
        "tensorPatterns": [
          "backbone",
          "encoder"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 6,
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "motr_qim",
        "label": "Track Query Interaction Module (Birth / Update / Death)",
        "badge": "TRACK QIM",
        "opKind": "memory",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, N_track + N_det, D]",
        "formula": "Q_track(t) = UpdateQIM(SelfAttn(Q_track(t-1)), FilterLowConf)",
        "summary": "Maintains persistent track-query identities across frames, spawning newly entered objects and retiring exited tracks.",
        "subModules": [
          "Track Confidence Filter",
          "Temporal Track Self-Attn",
          "Detect + Track Query Concat"
        ],
        "tensorPatterns": [
          "track_embed",
          "qim"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "motr_det"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "motr_dec",
        "label": "Joint Track+Detect Transformer Cross-Attn Decoder",
        "badge": "TRACK DECODER",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, N_track + N_det, D]",
        "formula": "Q_out = CrossAttn(Q_merged, F_t)",
        "summary": "Decodes updated bounding boxes and ID-consistent track embeddings directly without heuristic IoU association.",
        "subModules": [
          "Joint Query Self-Attn",
          "Frame Deform Cross-Attn"
        ],
        "tensorPatterns": [
          "decoder"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "motr_qim"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "motr_head",
        "label": "Tracked Box, Score & Persistent ID Head",
        "badge": "TRACK BOXES",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_track, 4 + C]",
        "formula": "boxes, cls = BoxMLP(Q_out), ClsLinear(Q_out)",
        "summary": "Outputs continuous ID-linked object boxes per frame.",
        "subModules": [
          "Box Coordinate Regression",
          "Track Confidence Scores"
        ],
        "tensorPatterns": [
          "bbox_embed",
          "class_embed"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "motr_dec"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "video.temporal_action_localization",
    "domainFamily": "video",
    "title": "Anchor-Free Multi-Scale Temporal Action Pyramid (ActionFormer / TriDet)",
    "priority": "P6",
    "status": "declarative_preview",
    "taskHeads": [
      "head.object_detection"
    ],
    "modelTypes": [
      "actionformer",
      "tridet"
    ],
    "architectures": [
      "ActionFormerModel",
      "TriDetModel"
    ],
    "tensorPatterns": [
      "pyramid_feat",
      "local_window_attn",
      "reg_head"
    ],
    "pipelineTags": [
      "video-classification"
    ],
    "repoKeywords": [
      "actionformer",
      "tridet",
      "temporal-action-localization"
    ],
    "stages": [
      {
        "id": "actf_in",
        "label": "Pre-Extracted Video Feature Temporal Stem Conv1D",
        "badge": "TEMPORAL STEM",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, C, T_feat]",
        "formula": "F_0 = ReLU(Conv1d(V_features))",
        "summary": "Embeds dense per-second video clip features cleanly along temporal timeline.",
        "subModules": [
          "Temporal Conv1D Projection",
          "Local Continuity Stem"
        ],
        "tensorPatterns": [
          "embd"
        ],
        "previewKind": "bidirectional",
        "visualKind": "conv_scan",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "actf_pyr",
        "label": "Multi-Scale Temporal Pyramid Local Self-Attention",
        "badge": "TEMPORAL PYR",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "List[[B, D, T/2^s]]",
        "formula": "F_s = LocalWindowAttn(Downsample2x_1D(F_{s-1}))",
        "summary": "Downsamples timeline across multiple temporal scales capturing short micro-actions up to multi-minute events.",
        "subModules": [
          "Local Temporal Window Attn",
          "2x Strided Temporal Pyramid"
        ],
        "tensorPatterns": [
          "backbone"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "actf_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "actf_fpn",
        "label": "1D Temporal FPN Cross-Scale Feature Fusion",
        "badge": "TEMPORAL FPN",
        "opKind": "conv",
        "componentKind": "unet_up",
        "shapeExpr": "List[[B, D, T/2^s]]",
        "formula": "P_s = Conv1d(F_s + Upsample2x(P_{s+1}))",
        "summary": "Combines fine boundary timing with deep semantic action context via 1D FPN.",
        "subModules": [
          "Top-Down 1D FPN Merge",
          "Boundary Refine Convs"
        ],
        "tensorPatterns": [
          "neck"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "actf_pyr"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "actf_head",
        "label": "Boundary Offset Regression (d_start, d_end) + Action Head",
        "badge": "ACTION SPAN",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_anchors, 2 + C]",
        "formula": "span_t = (t - d_s, t + d_e); cls_t = Sigmoid(ClsHead(P_s))",
        "summary": "Decodes exact action start/end timestamps and category labels cleanly.",
        "subModules": [
          "Start/End Offset Regress",
          "Action Span Classification"
        ],
        "tensorPatterns": [
          "cls_head",
          "reg_head"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "actf_fpn"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "video.video_tokenizer_codec",
    "domainFamily": "video",
    "title": "Causal 3D LFQ/VQ Video Tokenizer (MAGVIT-v2 / Cosmos-Tokenizer)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.vq_latent"
    ],
    "trainingObjectives": [
      "objective.reconstruction"
    ],
    "modelTypes": [
      "magvit",
      "magvit_v2",
      "cosmos_tokenizer_dv"
    ],
    "architectures": [
      "MAGVITv2Tokenizer",
      "CosmosDiscreteVideoTokenizer"
    ],
    "tensorPatterns": [
      "causal_conv3d",
      "lfq",
      "quantizer"
    ],
    "pipelineTags": [
      "video-classification"
    ],
    "repoKeywords": [
      "magvit",
      "cosmos-tokenizer",
      "lfq"
    ],
    "stages": [
      {
        "id": "vtok_stem",
        "label": "Video Frame Buffer & Causal 3D Stem",
        "badge": "3D STEM",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, 128, T, H, W]",
        "formula": "h_0 = CausalConv3d_3x3x3(Video)",
        "summary": "Applies causal 3D convolutional feature lifting without lookahead across video timestamps.",
        "subModules": [
          "Frame Norm",
          "Causal Conv3D Stem",
          "Temporal Context Feature"
        ],
        "tensorPatterns": [
          "encoder\\.conv_in"
        ],
        "previewKind": "embed",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "vtok_enc",
        "label": "3D Causal Factorized Spatio-Temporal Conv Encoder",
        "badge": "3D CODEC ENC",
        "opKind": "conv",
        "componentKind": "vae_encoder",
        "shapeExpr": "[B, D_lat, T/4, H/8, W/8]",
        "formula": "z_e = CausalConv3D_Down(Video)",
        "summary": "Compresses raw video pixels spatially and causally across frames using 3D residual convolutions.",
        "subModules": [
          "3D Causal Conv Stem",
          "Spatiotemporal Down Pyramid",
          "Bottleneck Attention"
        ],
        "tensorPatterns": [
          "encoder"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "vtok_stem"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "vtok_lfq",
        "label": "Lookup-Free Quantization (LFQ Binary Sign Projection)",
        "badge": "LFQ QUANTIZER",
        "opKind": "latent",
        "componentKind": "rvq_codebook",
        "shapeExpr": "[B, T/4, H/8, W/8] (discrete)",
        "formula": "z_q = sign(z_e) -> Base-2 Code Index in [0..2^K)",
        "summary": "Quantizes continuous channels bit-by-bit via simple scalar sign without massive parametric codebook tables (MAGVIT-v2).",
        "subModules": [
          "Channel Sign Binarization",
          "Bitwise Codebook Packing",
          "Binary Embedding Read"
        ],
        "tensorPatterns": [
          "quantizer"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "vtok_enc"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "vtok_dec",
        "label": "Symmetric 3D Causal Conv Video Decoder",
        "badge": "3D CODEC DEC",
        "opKind": "renderer",
        "componentKind": "vae_decoder",
        "shapeExpr": "[B, 3, T, H, W]",
        "formula": "Video_hat = CausalConv3D_Up(z_q)",
        "summary": "Upsamples quantized discrete tokens cleanly back into temporally consistent video pixels.",
        "subModules": [
          "Post-Quant 3D Conv",
          "3D Upsample ResBlocks",
          "RGB Video Synthesis"
        ],
        "tensorPatterns": [
          "decoder"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "vtok_lfq"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "video.autoregressive_generation",
    "domainFamily": "video",
    "title": "Next-Frame / Spatiotemporal Token AR Generator (VideoGPT / LVM)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive",
      "generative.vq_latent"
    ],
    "trainingObjectives": [
      "objective.causal_next_token"
    ],
    "modelTypes": [
      "videogpt",
      "lvm_video"
    ],
    "architectures": [
      "VideoGPTModel",
      "LVMForCausalModeling"
    ],
    "tensorPatterns": [
      "vqvae",
      "axial_attn",
      "gpt_blocks"
    ],
    "pipelineTags": [
      "text-to-video"
    ],
    "repoKeywords": [
      "videogpt",
      "large-vision-model",
      "lvm"
    ],
    "stages": [
      {
        "id": "vgpt_tok",
        "label": "3D VQ-VAE Discrete Video Tube Tokenizer",
        "badge": "3D VQ TOKENS",
        "opKind": "latent",
        "componentKind": "vae_encoder",
        "shapeExpr": "[B, T_q*H_q*W_q] (discrete)",
        "formula": "toks = FlatOrder(VQEnc3D(Video))",
        "summary": "Tokenizes video clip into raster-ordered discrete 3D VQ vocabulary indices.",
        "subModules": [
          "3D Video Conv Encode",
          "VQ Nearest Centroid",
          "Raster Token Flatten"
        ],
        "tensorPatterns": [
          "vqvae\\.encoder"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "dimExpr": "width D_enc"
      },
      {
        "id": "vgpt_emb",
        "label": "3D Spatio-Temporal Token + Coord Embedding",
        "badge": "3D POS EMBED",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, S_3d, D_enc]",
        "formula": "X_0 = Embed(toks) + Pos_T + Pos_H + Pos_W",
        "summary": "Embeds discrete video tokens with separate T, H, W axis positional codes.",
        "subModules": [
          "Token Lookup",
          "T/H/W 3D Coordinate Signal"
        ],
        "tensorPatterns": [
          "tok_emb"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "vgpt_tok"
        ],
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "vgpt_ar",
        "label": "Autoregressive 3D Causal Transformer Decoder",
        "badge": "CAUSAL 3D DEC",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, S_3d, D_enc]",
        "formula": "H = CausalTransformer_Sparsity3D(X_0)",
        "summary": "Predicts future spatial-temporal visual tokens one after another strictly conditioned on earlier tubes.",
        "subModules": [
          "Causal 3D Pre-Norm",
          "Sparse/Causal QKV",
          "SwiGLU / GELU Decoder Stack"
        ],
        "tensorPatterns": [
          "blocks",
          "transformer"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 24,
        "edgesFrom": [
          "vgpt_emb"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "vgpt_dec",
        "label": "Next-Tubelet Logits & 3D VQ-VAE Render",
        "badge": "LOGITS + VQDEC",
        "opKind": "renderer",
        "componentKind": "vae_decoder",
        "shapeExpr": "[B, 3, T, H, W]",
        "formula": "Video = VQDec3D(Sample(Softmax(W_lm * H)))",
        "summary": "Samples discrete next-token IDs and decodes complete sequence through the 3D VQ decoder.",
        "subModules": [
          "Logits Sample -> Token Sequence",
          "3D VQ Upsample Pyramid",
          "Final Rendered Video"
        ],
        "tensorPatterns": [
          "lm_head",
          "vqvae\\.decoder"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "vgpt_ar"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  }
] as SubfamilyCatalogEntry[]
