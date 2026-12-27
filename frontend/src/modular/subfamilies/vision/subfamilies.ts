import type { SubfamilyCatalogEntry } from '../../../engine/domains/types'

export const SUBFAMILIES = [
  {
    "id": "vision.isotropic_vit",
    "domainFamily": "vision",
    "title": "Isotropic Patch Vision Transformer (ViT)",
    "priority": "P1",
    "status": "verified_native",
    "usesNativeTransformerRenderer": true,
    "trainingObjectives": [
      "objective.contrastive_alignment",
      "objective.self_distillation"
    ],
    "modelTypes": [
      "vit",
      "clip_vision_model",
      "dinov2",
      "dinov2_with_registers",
      "pixtral",
      "intern_vit_6b",
      "internvl_vision",
      "deit",
      "vit_msn",
      "data2vec-vision"
    ],
    "repoKeywords": [
      "eva02",
      "dinov2",
      "dinov3"
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.siglip_naflex_pooler",
    "domainFamily": "vision",
    "title": "SigLIP NaFlex & Attention-Pool Vision Encoder",
    "priority": "P1",
    "status": "verified_native",
    "usesNativeTransformerRenderer": true,
    "trainingObjectives": [
      "objective.contrastive_alignment"
    ],
    "taskHeads": [
      "head.embedding_pooling"
    ],
    "modelTypes": [
      "siglip",
      "siglip2",
      "siglip_vision_model",
      "siglip2_vision_model"
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.hierarchical_transformer",
    "domainFamily": "vision",
    "title": "Hierarchical Spatial Pyramid Vision Transformer",
    "priority": "P1",
    "status": "verified_native",
    "usesNativeTransformerRenderer": true,
    "taskHeads": [
      "head.sequence_classification",
      "head.embedding_pooling"
    ],
    "modelTypes": [
      "swinv2",
      "swin",
      "davit",
      "pvt",
      "pvt_v2",
      "dinat",
      "focalnet",
      "hiera",
      "coatnet"
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.windowed_plus_global_vit",
    "domainFamily": "vision",
    "title": "Windowed + Periodic Global Vision Transformer",
    "priority": "P1",
    "status": "verified_native",
    "usesNativeTransformerRenderer": true,
    "taskHeads": [
      "head.embedding_pooling"
    ],
    "modelTypes": [
      "mllama_vision_model",
      "qwen_vl",
      "vitdet",
      "sam_vit_backbone"
    ],
    "stages": [
      {
        "id": "wvit_patch",
        "label": "High-Res Patch Stem + 2D Pos/RoPE",
        "badge": "PATCH STEM",
        "opKind": "conv",
        "shapeExpr": "[B, H/p * W/p, D_enc]",
        "formula": "Z_0 = Conv2d(I, kernel=P, stride=P) + Pos_2D",
        "summary": "Splits high-resolution images into non-overlapping visual patch tokens without coarse downsampling.",
        "subModules": [
          "Conv2d Patch Embed",
          "2D Abs / Rotary Pos Embed"
        ],
        "tensorPatterns": [
          "patch_embed",
          "pos_embed"
        ],
        "previewKind": "embed",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "wvit_blocks",
        "label": "Windowed Self-Attn + Global Checkpoint Blocks",
        "badge": "WINDOW+GLOBAL",
        "opKind": "attention",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 12,
        "shapeExpr": "[B, N_win, W^2, D_enc]",
        "formula": "H_{l+1} = GlobalEveryK(WindowedMHSA(H_l, W)) + MLP",
        "summary": "Alternates quadratic cost-bounded local window self-attention with periodic full-image global attention blocks.",
        "subModules": [
          "Non-Overlapping Window MHSA",
          "Periodic Global Full-Attn",
          "Rel-Pos Bias + MLP"
        ],
        "tensorPatterns": [
          "blocks\\.",
          "window",
          "attn"
        ],
        "previewKind": "windowed_vision",
        "edgesFrom": [
          "wvit_patch"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "wvit_neck",
        "label": "Multi-Scale / Output Neck",
        "badge": "FPN NECK",
        "opKind": "head",
        "shapeExpr": "[B, D_out, H/16, W/16]",
        "formula": "F = Conv1x1(LN(Conv3x3(Reshape2D(H_L))))",
        "summary": "Projects spatial patch sequences into dense 2D feature maps for detection/segmentation or VLM alignment.",
        "subModules": [
          "2D Feature Reshape",
          "Channel Conv1x1/3x3 Neck"
        ],
        "tensorPatterns": [
          "neck",
          "fpn"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "wvit_blocks"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.modern_cnn",
    "domainFamily": "vision",
    "title": "Modern Depthwise ConvNet (ConvNeXt / InternImage)",
    "priority": "P1",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.contrastive_alignment"
    ],
    "taskHeads": [
      "head.sequence_classification",
      "head.embedding_pooling"
    ],
    "modelTypes": [
      "convnext",
      "convnextv2",
      "internimage",
      "swiftformer",
      "poolformer"
    ],
    "architectures": [
      "ConvNextModel",
      "ConvNextForImageClassification",
      "ConvNextV2Model",
      "ConvNextV2ForImageClassification"
    ],
    "configKeys": [
      "hidden_sizes",
      "depths"
    ],
    "repoKeywords": [
      "convnext",
      "poolformer",
      "swiftformer"
    ],
    "stages": [
      {
        "id": "mcnn_stem",
        "label": "Patchify 4x4 Conv Stem + Channels-First LayerNorm",
        "badge": "PATCH STEM",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, C_1, H/4, W/4]",
        "formula": "h_0 = LayerNorm(Conv2d_4x4_s4(I))",
        "summary": "Replaces classic 7x7 stems with non-overlapping 4x4 strided convolutions matching ViT patchification.",
        "subModules": [
          "Patchify Conv2d 4x4",
          "Channels-First LayerNorm"
        ],
        "tensorPatterns": [
          "downsample_layers\\.0"
        ],
        "previewKind": "bidirectional",
        "visualKind": "conv_scan",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "mcnn_dw",
        "label": "7x7 Depthwise Spatial Conv + Inverted Bottleneck",
        "badge": "CONVNEXT BLK",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, C_s, H/2^s, W/2^s]",
        "formula": "y = x + gamma * Linear_pw2(GELU(Linear_pw1(LN(DWConv7x7(x)))))",
        "summary": "Applies large 7x7 depthwise spatial receptive field followed by 4x channel-expansion pointwise bottleneck and LayerScale.",
        "subModules": [
          "7x7 Depthwise Spatial Filter",
          "4x Inverted Linear Expansion",
          "LayerScale Residual"
        ],
        "tensorPatterns": [
          "dwconv",
          "pwconv"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 18,
        "edgesFrom": [
          "mcnn_stem"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "mcnn_ds",
        "label": "Multi-Stage 2x Strided Pyramid Compression",
        "badge": "4-STAGE PYRAMID",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, C_4, H/32, W/32]",
        "formula": "h_s = Conv2d_2x2_s2(LayerNorm(h_{s-1}))",
        "summary": "Separately normalizes and downsamples spatial maps across stages H/4 -> H/8 -> H/16 -> H/32.",
        "subModules": [
          "LN + 2x2 Spatial Downsample",
          "Stage Pyramid Hierarchy"
        ],
        "tensorPatterns": [
          "stages\\.",
          "downsample"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "mcnn_dw"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "mcnn_head",
        "label": "Global Average Pool & Classification Head",
        "badge": "POOL + HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_classes]",
        "formula": "logits = Classifier(LN(Mean_{h,w}(h_4)))",
        "summary": "Averages final 7x7 spatial features and projects to ImageNet/custom class scores.",
        "subModules": [
          "Spatial Global Pool",
          "Classifier Linear Head",
          "Class Probabilities"
        ],
        "tensorPatterns": [
          "classifier"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "mcnn_ds"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.residual_cnn",
    "domainFamily": "vision",
    "title": "Multi-Stage Residual ConvNet (ResNet / RegNet / BiT)",
    "priority": "P1",
    "status": "declarative_preview",
    "taskHeads": [
      "head.sequence_classification",
      "head.embedding_pooling"
    ],
    "modelTypes": [
      "resnet",
      "resnext",
      "bit",
      "regnet",
      "hgnet_v2",
      "rt_detr_resnet",
      "timm_backbone"
    ],
    "architectures": [
      "ResNetForImageClassification",
      "ResNetModel",
      "BitModel",
      "RegNetForImageClassification"
    ],
    "repoKeywords": [
      "resnet",
      "resnext",
      "regnet",
      "densenet",
      "inception_v",
      "vgg16",
      "vgg19"
    ],
    "stages": [
      {
        "id": "rcnn_stem",
        "label": "7x7 Strided Conv1 + BatchNorm + MaxPool Stem",
        "badge": "CONV1 STEM",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, 64, H/4, W/4]",
        "formula": "h_0 = MaxPool_3x3(ReLU(BN(Conv7x7_s2(I))))",
        "summary": "Compresses raw RGB pixels 4x cleanly using initial 7x7 convolution and spatial pooling.",
        "subModules": [
          "Conv7x7 Stride-2 Stem",
          "BatchNorm + ReLU + MaxPool"
        ],
        "tensorPatterns": [
          "embedder",
          "conv1"
        ],
        "previewKind": "bidirectional",
        "visualKind": "conv_scan",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "rcnn_b1",
        "label": "Bottleneck ResNet Stages 1-2 (Fine Spatial)",
        "badge": "STAGE 1-2",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, 512, H/8, W/8]",
        "formula": "y = ReLU(Conv3(Conv2_3x3(Conv1(x))) + Skip(x))",
        "summary": "Processes high-res edges & textures using 1x1 -> 3x3 -> 1x1 bottleneck blocks with identity skip shortcuts.",
        "subModules": [
          "1x1 Channel Compress",
          "3x3 Spatial Conv + BN",
          "Identity Skip Residual"
        ],
        "tensorPatterns": [
          "stages\\.0",
          "stages\\.1"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "rcnn_stem"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "rcnn_b2",
        "label": "Deep ResNet Stages 3-4 (Semantic Features)",
        "badge": "STAGE 3-4",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, 2048, H/32, W/32]",
        "formula": "y = ReLU(BottleneckConv(h_s) + ProjSkip(h_{s-1}))",
        "summary": "Expands channels to 1024-2048 while modeling semantic object parts across deeper residual stages.",
        "subModules": [
          "3x3 Semantic Filter",
          "1x1 Channel Expand",
          "Downsample Projection Skip"
        ],
        "tensorPatterns": [
          "stages\\.2",
          "stages\\.3"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 8,
        "edgesFrom": [
          "rcnn_b1"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "rcnn_head",
        "label": "Global AvgPool & Linear Classification Head",
        "badge": "AVGPOOL + FC",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_classes]",
        "formula": "logits = W_fc * Flatten(AvgPool2d(h_4))",
        "summary": "Flattens pooled spatial feature vector into class logits.",
        "subModules": [
          "Global Spatial Pool",
          "Linear Output Head",
          "Softmax Scores"
        ],
        "tensorPatterns": [
          "classifier"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "rcnn_b2"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.mobile_inverted_cnn",
    "domainFamily": "vision",
    "title": "Depthwise Separable / Mobile Hybrid CNN (MobileNet / EfficientNet)",
    "priority": "P1",
    "status": "declarative_preview",
    "taskHeads": [
      "head.sequence_classification",
      "head.embedding_pooling"
    ],
    "modelTypes": [
      "mobilenet_v1",
      "mobilenet_v2",
      "mobilenet_v3",
      "mobilenet_v4",
      "efficientnet",
      "efficientnetv2",
      "levit",
      "cvt",
      "mobilevit",
      "mobilevitv2"
    ],
    "architectures": [
      "MobileNetV2ForImageClassification",
      "EfficientNetForImageClassification",
      "MobileViTForImageClassification",
      "LevitForImageClassification"
    ],
    "repoKeywords": [
      "mobilenet",
      "mobilenetv3",
      "efficientnet",
      "efficientnetv2",
      "mobilevit",
      "levit"
    ],
    "stages": [
      {
        "id": "mb_stem",
        "label": "Edge 3x3 Depthwise Stem & Channel Expand",
        "badge": "MOBILE STEM",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, 32, H/2, W/2]",
        "formula": "h_0 = Hardswish(BN(Conv3x3_s2(I)))",
        "summary": "Lightweight initial convolution designed for mobile & microcontroller power budgets.",
        "subModules": [
          "Strided 3x3 Conv Stem",
          "BN + HardSwish"
        ],
        "tensorPatterns": [
          "conv_stem"
        ],
        "previewKind": "bidirectional",
        "visualKind": "conv_scan",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "mb_ir",
        "label": "MBConv Inverted Residual + Squeeze-Excitation",
        "badge": "MBCONV + SE",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, C_s, H/2^s, W/2^s]",
        "formula": "y = x + Proj_1x1(SE(DWConv_3x3(Expand_1x1(x))))",
        "summary": "Expands narrow residual stream 4x-6x into depthwise 3x3 spatial filter, applies Squeeze-and-Excitation channel attention, and compresses back.",
        "subModules": [
          "1x1 Channel Expansion",
          "3x3 Depthwise Conv",
          "Squeeze-Excite + Linear Compress"
        ],
        "tensorPatterns": [
          "layer\\.",
          "conv_pw",
          "conv_dw",
          "squeeze_excite"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 16,
        "edgesFrom": [
          "mb_stem"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "mb_fuse",
        "label": "1x1 High-Channel Feature Mixing & Pool",
        "badge": "CONV 1x1 POOL",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, 1280]",
        "formula": "z = Mean_{h,w}(Hardswish(Conv1x1(h_final)))",
        "summary": "Lifts compact final bottleneck channels to 1280 before global pooling.",
        "subModules": [
          "1x1 Final Expansion",
          "Spatial AvgPool"
        ],
        "tensorPatterns": [
          "conv_1x1"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "mb_ir"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "mb_head",
        "label": "Dropout & Edge Classifier Head",
        "badge": "EDGE HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_classes]",
        "formula": "logits = Classifier(Dropout(z))",
        "summary": "Low-FLOP linear projection into final mobile predictions.",
        "subModules": [
          "Feature Norm",
          "Linear Classifier",
          "Class Scores"
        ],
        "tensorPatterns": [
          "classifier"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "mb_fuse"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.diffusion_latent_unet",
    "domainFamily": "vision",
    "title": "Latent U-Net Diffusion (SD 1.5 / SDXL / Kandinsky)",
    "priority": "P2",
    "status": "verified_template",
    "generativeParadigms": [
      "generative.diffusion_score"
    ],
    "trainingObjectives": [
      "objective.reconstruction"
    ],
    "modelTypes": [
      "stable_diffusion",
      "sdxl",
      "kandinsky",
      "latent_diffusion_unet"
    ],
    "diffusersClasses": [
      "UNet2DConditionModel",
      "UNet2DModel",
      "KandinskyUNet2DConditionModel",
      "StableDiffusionPipeline",
      "StableDiffusionXLPipeline",
      "StableDiffusionInpaintPipeline",
      "StableDiffusionXLInpaintPipeline",
      "StableDiffusionXLImg2ImgPipeline",
      "StableDiffusionUpscalePipeline",
      "StableDiffusionInstructPix2PixPipeline",
      "LDMTextToImagePipeline",
      "DDPMPipeline",
      "IFPipeline",
      "KolorsPipeline",
      "MiniMaxH3ModularPipeline",
      "MiniMaxH3ImagePipeline"
    ],
    "configKeys": [
      "block_out_channels",
      "down_block_types"
    ],
    "tensorPatterns": [
      "down_blocks\\.",
      "mid_block\\.",
      "up_blocks\\.",
      "time_embedding",
      "conv_in"
    ],
    "pipelineTags": [
      "text-to-image",
      "image-to-image"
    ],
    "repoKeywords": [
      "stable-diffusion",
      "sdxl",
      "kandinsky",
      "dreamshaper",
      "animagine",
      "ip-adapter",
      "pulid",
      "ic-light",
      "controlnet"
    ],
    "stages": [
      {
        "id": "dunet_cond",
        "label": "CLIP-L & OpenCLIP-G Prompt Encoders",
        "badge": "CLIP ENCODERS",
        "column": "left",
        "opKind": "embed",
        "componentKind": "clip_text_encoder",
        "repeatCountKey": "text_encoder_layers",
        "defaultRepeatCount": 12,
        "shapeExpr": "[B, 77, 2048]",
        "formula": "c_txt = Concat(CLIP_L(ids), OpenCLIP_G(ids))",
        "summary": "Encodes prompt text with dual frozen CLIP transformers (CLIP-L 768d + OpenCLIP-G 1280d = 2048d) plus pooled text embeddings.",
        "subModules": [
          "BPE Prompt Tokenizer",
          "CLIP Text Self-Attention",
          "Pooled Context Concatenation"
        ],
        "tensorPatterns": [
          "text_encoder",
          "text_encoder_2",
          "conditioner"
        ],
        "previewKind": "causal",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "dunet_time",
        "label": "Timestep Sinusoid & SDXL Micro-Conditioning",
        "badge": "TIME SCHEDULE",
        "column": "right",
        "opKind": "embed",
        "componentKind": "timestep_schedule",
        "shapeExpr": "[B, 1280]",
        "formula": "t_emb = MLP_SiLU(Sinusoid(t)) + AddEmbed(orig_size, crop, target_size)",
        "summary": "Maps scalar noise step t and aesthetic/resolution micro-conditions into AdaGN modulation embeddings.",
        "subModules": [
          "Sinusoidal Frequency Basis",
          "Timestep + Micro-Cond MLP"
        ],
        "tensorPatterns": [
          "time_embedding",
          "add_embedding",
          "time_proj"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "dunet_down",
        "label": "Multi-Scale U-Net Encoder (ResNet + CrossAttn)",
        "badge": "DOWN BLOCKS",
        "column": "center",
        "opKind": "conv",
        "componentKind": "unet_down",
        "repeatCountKey": "layers_per_block",
        "defaultRepeatCount": 4,
        "shapeExpr": "[B, C_s, H/2^s, W/2^s]",
        "formula": "h_down^s = SpatialTransformer(ResBlock(h_down^{s-1}, t_emb), c_txt)",
        "summary": "Compresses noisy 4-ch latent z_t through GroupNorm AdaGN ResBlocks and spatial cross-attention stages while storing encoder skip activations.",
        "subModules": [
          "ConvIn 3x3 Latent Stem",
          "AdaGN ResNet Blocks",
          "2D Spatial Cross-Attention",
          "Downsample & Skip Stack"
        ],
        "tensorPatterns": [
          "down_blocks\\.",
          "conv_in"
        ],
        "previewKind": "cross_attention",
        "edgesFrom": [
          "dunet_cond",
          "dunet_time"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "dunet_mid",
        "label": "U-Net Bottleneck Mid-Block",
        "badge": "MID BOTTLENECK",
        "column": "center",
        "opKind": "cross_attention",
        "componentKind": "unet_bottleneck",
        "shapeExpr": "[B, 1280, H/32, W/32]",
        "formula": "h_mid = ResBlock(CrossAttnTransformer(ResBlock(h_down^L, t_emb), c_txt))",
        "summary": "Processes lowest-resolution global semantic layout at the U-Net U-turn before skip-connected decoding.",
        "subModules": [
          "Mid ResNet Blocks",
          "Bottleneck Spatial Cross-Attention"
        ],
        "tensorPatterns": [
          "mid_block\\."
        ],
        "previewKind": "cross_attention",
        "edgesFrom": [
          "dunet_down"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)",
        "subSteps": [
          {
            "id": "dunet_mid_res",
            "label": "Bottleneck ResNet Blocks",
            "badge": "CONV",
            "formula": "h = Conv3x3(GN(SiLU(h))) + t_emb",
            "shapeExpr": "[B, C_max, H/32, W/32]",
            "summary": "Injects timestep conditioning at lowest spatial resolution."
          },
          {
            "id": "dunet_mid_xattn",
            "label": "Cross-Attention Text Fusion",
            "badge": "X-ATTN",
            "formula": "h = CrossAttn(h, c_txt)",
            "shapeExpr": "[B, H*W/1024, C_max]",
            "summary": "Aligns global image layout with CLIP text embeddings."
          }
        ]
      },
      {
        "id": "dunet_up",
        "label": "Skip-Connected U-Net Upsample Decoder & Denoise Loop",
        "badge": "UP + CFG LOOP",
        "column": "center",
        "opKind": "sampler",
        "componentKind": "unet_up",
        "repeatCountKey": "num_inference_steps",
        "defaultRepeatCount": 20,
        "shapeExpr": "[B, 4, H/8, W/8]",
        "formula": "eps_hat = eps_u + w*(eps_c - eps_u), z_{t-1} = Step(z_t, eps_hat, t)",
        "summary": "Concatenates encoder skip features into symmetric Up-Blocks, applies CFG guidance, and iterates across denoising steps t = T -> 0.",
        "subModules": [
          "Concat Skip Connections",
          "Up-Block ResNet + CrossAttn",
          "ConvOut CFG Noise Prediction",
          "Iterative Denoising Loop"
        ],
        "tensorPatterns": [
          "up_blocks\\.",
          "conv_out"
        ],
        "previewKind": "cross_attention",
        "edgesFrom": [
          "dunet_mid",
          "dunet_down"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "sd_vae_dec",
        "label": "KL-VAE Continuous Latent Decoder",
        "badge": "KL-VAE DECODE",
        "column": "center",
        "opKind": "renderer",
        "componentKind": "vae_decoder",
        "defaultRepeatCount": 4,
        "shapeExpr": "[B, 3, H, W]",
        "formula": "x_0 = ConvOut(UpBlocks(MidBlock(PostQuantConv(z_0 / scale))))",
        "summary": "Unscales denoised 4-channel latent z_0 and upsamples 8x through symmetric ResNet decoder blocks back to full RGB pixels.",
        "subModules": [
          "Post-Quant Conv & Mid-Attn",
          "8x Upsample ResNet Pyramid",
          "GroupNorm + ConvOut RGB"
        ],
        "tensorPatterns": [
          "vae\\.",
          "post_quant_conv",
          "decoder\\."
        ],
        "previewKind": "head",
        "edgesFrom": [
          "dunet_up"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "unet_conv(sum(3x3 * C^2))"
  },
  {
    "id": "vision.diffusion_mmdit_flow_matching",
    "domainFamily": "vision",
    "title": "MMDiT Rectified Flow Transformer (FLUX / SD3 / QwenImage)",
    "priority": "P2",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.flow_matching"
    ],
    "trainingObjectives": [
      "objective.reconstruction"
    ],
    "modelTypes": [
      "flux",
      "flux2",
      "sd3",
      "auraflow",
      "qwen_image",
      "z_image",
      "hidream_image",
      "hunyuan_image_3_moe"
    ],
    "diffusersClasses": [
      "FluxTransformer2DModel",
      "Flux2Transformer2DModel",
      "Flux3Transformer2DModel",
      "SD3Transformer2DModel",
      "AuraFlowTransformer2DModel",
      "ChromaTransformer2DModel",
      "HiDreamImageTransformer2DModel",
      "QwenImageTransformer2DModel",
      "ZImageTransformer2DModel",
      "OmniGenTransformer2DModel",
      "BriaTransformer2DModel",
      "GlmImageTransformer2DModel",
      "LongCatImageTransformer2DModel",
      "OvisTransformer2DModel",
      "Krea2Transformer2DModel",
      "Ideogram4Transformer2DModel",
      "ErnieImageTransformer2DModel",
      "NucleusMoETransformer2DModel",
      "PRXTransformer2DModel",
      "HunyuanImageTransformer2DModel",
      "FluxPipeline",
      "Flux2Pipeline",
      "Flux2KleinPipeline",
      "FluxFillPipeline",
      "FluxKontextPipeline",
      "StableDiffusion3Pipeline",
      "AuraFlowPipeline",
      "ChromaPipeline",
      "HiDreamImagePipeline",
      "QwenImagePipeline",
      "QwenImage21Pipeline",
      "QwenImageEditPipeline",
      "QwenImageEditPlusPipeline",
      "ZImagePipeline"
    ],
    "configKeys": [
      "joint_attention_dim",
      "num_single_layers"
    ],
    "tensorPatterns": [
      "transformer_blocks\\.",
      "single_transformer_blocks\\.",
      "context_embedder",
      "time_text_embed"
    ],
    "pipelineTags": [
      "text-to-image"
    ],
    "repoKeywords": [
      "flux",
      "sd3",
      "auraflow",
      "qwen-image",
      "hidream",
      "flux-2",
      "flux.1",
      "flux.2",
      "krea-2",
      "hunyuanimage",
      "ideogram",
      "ai-transparency"
    ],
    "stages": [
      {
        "id": "mmdit_text",
        "label": "Multi-Text Encoders (T5-XXL + CLIP-L / Qwen)",
        "badge": "TEXT ENCODERS",
        "column": "left",
        "opKind": "embed",
        "componentKind": "clip_text_encoder",
        "shapeExpr": "[B, L_txt, D_joint]",
        "formula": "c_txt = Proj(Concat(T5_XXL, CLIP_L))",
        "summary": "Encodes long descriptive prompts with T5-XXL and semantic style tokens with CLIP, aligning them to joint MMDiT width.",
        "subModules": [
          "Text Tokenization",
          "T5 / CLIP Self-Attention",
          "Context Projection Embedder"
        ],
        "tensorPatterns": [
          "context_embedder",
          "text_encoder"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "mmdit_time",
        "label": "Rectified-Flow Timestep & Guidance MLP",
        "badge": "FLOW TIMESTEP",
        "column": "right",
        "opKind": "embed",
        "componentKind": "timestep_schedule",
        "shapeExpr": "[B, D_t]",
        "formula": "mod = AdaLN_MLP(Sinusoid(t) + Guidance(w) + PooledCLIP)",
        "summary": "Generates rectified-flow timestep and guidance-distillation conditioning signals driving every MMDiT AdaLN-Zero gate.",
        "subModules": [
          "Flow Timestep Sinusoid",
          "Guidance & Pooled Conditioning MLP"
        ],
        "tensorPatterns": [
          "time_text_embed",
          "timestep_embedder"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "mmdit_latent",
        "label": "16-Ch Latent 2x2 Patchify & 2D Axis RoPE",
        "badge": "PATCHIFY + ROPE",
        "column": "center",
        "opKind": "conv",
        "visualKind": "patchify",
        "shapeExpr": "[B, (H*W)/256, D]",
        "formula": "z_tok = Linear(Patchify_2x2(z_t)) + RoPE_2D(row, col)",
        "summary": "Patches noisy 16-channel flow latents into sequence tokens tagged with 2D spatial Rotary Position Embeddings.",
        "subModules": [
          "2x2 Latent X-Embedder",
          "2D Axial RoPE Coordinates"
        ],
        "tensorPatterns": [
          "x_embedder",
          "img_in",
          "pos_embed"
        ],
        "previewKind": "embed",
        "edgesFrom": [
          "mmdit_text",
          "mmdit_time"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "mmdit_joint",
        "label": "Dual-Stream & Single-Stream MMDiT Velocity Stack",
        "badge": "JOINT MMDIT",
        "column": "center",
        "opKind": "attention",
        "componentKind": "dit_block",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 19,
        "shapeExpr": "[B, N_img + L_txt, D]",
        "formula": "Attn([Q_img; Q_txt], [K_img; K_txt], [V_img; V_txt]), v_theta = ProjOut(AdaLN(h_img))",
        "summary": "Runs dual-stream modality-specific QKV/FFN projections with shared joint attention, single-stream DiT blocks, and rectified-flow ODE denoising.",
        "subModules": [
          "Dual-Stream Modality QK-Norm",
          "Joint Image+Text Attention",
          "Single-Stream Unified DiT Stack",
          "Rectified-Flow ODE Denoise"
        ],
        "tensorPatterns": [
          "transformer_blocks\\.",
          "single_transformer_blocks\\.",
          "attn\\.to_add_out"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "mmdit_latent"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)",
        "subSteps": [
          {
            "id": "mmdit_adaln",
            "label": "AdaLN-Zero Modulation",
            "badge": "ADALN",
            "formula": "gamma, beta, alpha = MLP(t_emb)",
            "shapeExpr": "[B, {6 * D_enc}]",
            "summary": "Modulates image and text streams per flow-matching step."
          },
          {
            "id": "mmdit_dual_attn",
            "label": "Joint Dual-Stream Attention",
            "badge": "MM-ATTN",
            "formula": "Attn([Q_img; Q_txt], [K_img; K_txt])",
            "shapeExpr": "[B, N_img + L_txt, D_enc]",
            "summary": "Couples latent image patches with prompt embeddings bidirectionally."
          }
        ]
      },
      {
        "id": "mmdit_vae",
        "label": "16-Ch Flow KL-VAE Latent Decoder",
        "badge": "16-CH KL-VAE",
        "column": "center",
        "opKind": "renderer",
        "componentKind": "vae_decoder",
        "defaultRepeatCount": 4,
        "shapeExpr": "[B, 3, H, W]",
        "formula": "x_0 = VAE_Dec(Unscale(z_0))",
        "summary": "Unscales clean 16-channel rectified-flow latents and upsamples 8x through high-fidelity KL-VAE ResNet blocks into sharp RGB pixels.",
        "subModules": [
          "Post-Quant Conv",
          "8x VAE Upsample Pyramid",
          "ConvOut RGB Synthesis"
        ],
        "tensorPatterns": [
          "proj_out",
          "norm_out",
          "vae\\.",
          "decoder\\."
        ],
        "previewKind": "head",
        "edgesFrom": [
          "mmdit_joint"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "libraryNames": [
      "hunyuanimage-2.1"
    ],
    "paramFormula": "dit_block(L * (attn + ffn + adaln))"
  },
  {
    "id": "vision.diffusion_class_dit",
    "domainFamily": "vision",
    "title": "Class/Text AdaLN-Zero DiT (DiT / PixArt / HunyuanDiT / Lumina)",
    "priority": "P2",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.diffusion_score",
      "generative.flow_matching"
    ],
    "trainingObjectives": [
      "objective.reconstruction"
    ],
    "modelTypes": [
      "dit",
      "pixart_alpha",
      "pixart_sigma",
      "hunyuan_dit",
      "lumina2",
      "cogview4"
    ],
    "diffusersClasses": [
      "DiTTransformer2DModel",
      "PixArtTransformer2DModel",
      "HunyuanDiT2DModel",
      "LuminaNextDiT2DModel",
      "Lumina2Transformer2DModel",
      "CogView3PlusTransformer2DModel",
      "CogView4Transformer2DModel",
      "Kandinsky5Transformer2DModel",
      "PixArtAlphaPipeline",
      "PixArtSigmaPipeline",
      "HunyuanDiTPipeline",
      "Lumina2Pipeline"
    ],
    "configKeys": [
      "num_embeds_ada_norm"
    ],
    "tensorPatterns": [
      "adaln_single",
      "transformer_blocks\\.",
      "proj_out"
    ],
    "pipelineTags": [
      "text-to-image",
      "unconditional-image-generation"
    ],
    "repoKeywords": [
      "pixart",
      "hunyuan-dit",
      "lumina",
      "cogview",
      "lumina-next"
    ],
    "stages": [
      {
        "id": "cdit_time",
        "label": "Timestep Sinusoid & Shared AdaLN-Zero MLP",
        "badge": "ADALN-ZERO",
        "column": "left",
        "opKind": "embed",
        "componentKind": "timestep_schedule",
        "shapeExpr": "[B, 6 * D]",
        "formula": "(gamma, beta, alpha) = MLP(SiLU(t_emb + cond_emb))",
        "summary": "Synthesizes shared zero-initialized scale, shift, and residual gate parameters across DiT layers from timestep and class/text conditioning.",
        "subModules": [
          "Sinusoidal Timestep Encoding",
          "AdaLN-Single Conditioning MLP"
        ],
        "tensorPatterns": [
          "adaln_single",
          "t_embedder"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "cdit_caption",
        "label": "Class / T5 Text Caption Projection",
        "badge": "CAPTION COND",
        "column": "right",
        "opKind": "embed",
        "componentKind": "clip_text_encoder",
        "shapeExpr": "[B, N_txt, D]",
        "formula": "c_txt = Linear(T5_Embed(prompt))",
        "summary": "Encodes and projects text tokens or class label embeddings into DiT width D for cross-attention conditioning.",
        "subModules": [
          "Prompt Tokenization",
          "Caption Encoder Self-Attention",
          "Caption Linear Projector"
        ],
        "tensorPatterns": [
          "caption_projection",
          "y_embedder"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "cdit_blocks",
        "label": "AdaLN-Zero Self-Attn + Cross-Attn DiT Stack",
        "badge": "DIT BLOCKS",
        "column": "center",
        "opKind": "attention",
        "componentKind": "dit_block",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 28,
        "shapeExpr": "[B, N_patch, D]",
        "formula": "x = x + alpha_1 * MHSA(gamma_1 * LN(x) + beta_1); x = x + CrossAttn(x, c_txt)",
        "summary": "Stacks isotropic DiT blocks modulated by AdaLN scale/shift/gate vectors with text cross-attention across denoising steps.",
        "subModules": [
          "Latent Patchify + PosEmbed",
          "AdaLN-Zero Modulation",
          "Self & Cross-Attention",
          "DiT Denoising Sweep"
        ],
        "tensorPatterns": [
          "transformer_blocks\\.",
          "attn1",
          "attn2",
          "ff\\."
        ],
        "previewKind": "cross_attention",
        "edgesFrom": [
          "cdit_time",
          "cdit_caption"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "cdit_vae",
        "label": "Linear Unpatchify & KL-VAE Pixel Decoder",
        "badge": "UNPATCH + VAE",
        "column": "center",
        "opKind": "renderer",
        "componentKind": "vae_decoder",
        "defaultRepeatCount": 4,
        "shapeExpr": "[B, 3, H, W]",
        "formula": "eps_or_v = Reshape(Linear(AdaLN(h_L))), x_0 = Dec_VAE(z_0)",
        "summary": "Unpatchifies denoised latents and decodes clean images back into full pixel RGB space via KL-VAE.",
        "subModules": [
          "Final Scale-Shift & Unpatchify",
          "VAE Up-Block Pyramid",
          "ConvOut RGB Image"
        ],
        "tensorPatterns": [
          "proj_out",
          "scale_shift_table",
          "vae\\."
        ],
        "previewKind": "head",
        "edgesFrom": [
          "cdit_blocks"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "dit_block(L * (attn + ffn + adaln))"
  },
  {
    "id": "vision.diffusion_linear_attention_dit",
    "domainFamily": "vision",
    "title": "Linear-Attention DiT & Deep Compression AE (Sana)",
    "priority": "P2",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.flow_matching"
    ],
    "trainingObjectives": [
      "objective.reconstruction"
    ],
    "modelTypes": [
      "sana",
      "sana_sprint",
      "dc_ae"
    ],
    "diffusersClasses": [
      "SanaTransformer2DModel",
      "SanaVideoTransformer3DModel",
      "AutoencoderDC",
      "SanaPipeline"
    ],
    "configKeys": [
      "caption_channels"
    ],
    "tensorPatterns": [
      "attn2",
      "mix_ffn",
      "caption_projection",
      "conv_inverted"
    ],
    "pipelineTags": [
      "text-to-image"
    ],
    "repoKeywords": [
      "sana",
      "dc-ae",
      "sana_1600m",
      "sana-video"
    ],
    "stages": [
      {
        "id": "sana_text_time",
        "label": "Gemma Prompt Encoder & Flow Timestep MLP",
        "badge": "GEMMA + TIME",
        "column": "left",
        "opKind": "embed",
        "componentKind": "clip_text_encoder",
        "shapeExpr": "[B, L_txt, D]",
        "formula": "c = CaptionProj(GemmaEnc(prompt)), t_emb = MLP(Sinusoid(t))",
        "summary": "Encodes rich prompt descriptions through a frozen decoder-only Gemma text model paired with flow-matching timestep MLPs.",
        "subModules": [
          "Prompt Tokenization",
          "Gemma Text Features",
          "Caption Linear Align"
        ],
        "tensorPatterns": [
          "caption_projection",
          "time_embed"
        ],
        "previewKind": "causal",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "sana_dcae_enc",
        "label": "DC-AE 32x High-Compression Latent Stem",
        "badge": "DC-AE ENC",
        "column": "right",
        "opKind": "latent",
        "componentKind": "vae_encoder",
        "shapeExpr": "[B, 32, H/32, W/32]",
        "formula": "z_t = DC_AE_Enc(I) * alpha_t + sigma_t * eps",
        "summary": "Compresses 4K images 32x spatially into ultra-compact 32-channel DC-AE latents via PixelUnshuffle residual shortcuts.",
        "subModules": [
          "ConvIn & 32x Downsample",
          "DC-AE Mid-Attn",
          "32-Ch Latent Grid"
        ],
        "tensorPatterns": [
          "patch_embed"
        ],
        "previewKind": "embed",
        "dimExpr": "width D_enc"
      },
      {
        "id": "sana_lin",
        "label": "ReLU Linear Attention + Mix-FFN DiT Stack",
        "badge": "O(N) LINEAR DIT",
        "column": "center",
        "opKind": "ssm",
        "componentKind": "linear_rnn",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 20,
        "shapeExpr": "[B, N_tok, D]",
        "formula": "Out = Phi(Q) * (Phi(K)^T * V) / (Phi(Q) * sum(Phi(K))) + MixFFN(x)",
        "summary": "Replaces quadratic softmax self-attention with associative O(N) ReLU kernel linear attention and 3x3 depthwise Mix-FFN (NoPE).",
        "subModules": [
          "O(N) ReLU Kernel Linear Attn",
          "Associative KV State Accum",
          "3x3 DW-Conv Mix-FFN (NoPE)"
        ],
        "tensorPatterns": [
          "transformer_blocks\\.",
          "attn1",
          "mix_ffn",
          "conv_depth"
        ],
        "previewKind": "sliding_window",
        "edgesFrom": [
          "sana_text_time",
          "sana_dcae_enc"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "sana_dec",
        "label": "Flow Velocity Head & PixelShuffle DC-AE Decode",
        "badge": "DC-AE DECODE",
        "column": "center",
        "opKind": "renderer",
        "componentKind": "vae_decoder",
        "defaultRepeatCount": 5,
        "shapeExpr": "[B, 3, H, W]",
        "formula": "I_hat = PixelShuffleUp_DC_AE(z_0)",
        "summary": "Unpatchifies denoised f32 latents and expands 32x back to 4K pixels via residual PixelShuffle DC-AE decoder blocks.",
        "subModules": [
          "Velocity Out Projection",
          "32x PixelShuffle Decoder Pyramid",
          "RGB Pixel Synthesis"
        ],
        "tensorPatterns": [
          "proj_out",
          "decoder\\."
        ],
        "previewKind": "head",
        "edgesFrom": [
          "sana_lin"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "dit_block(L * (attn + ffn + adaln))"
  },
  {
    "id": "vision.diffusion_spatial_control_adapters",
    "domainFamily": "vision",
    "title": "Zero-Conv Spatial Control & Adapter Branch (ControlNet / T2I)",
    "priority": "P2",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.diffusion_score",
      "generative.flow_matching"
    ],
    "modelTypes": [
      "controlnet",
      "controlnet_union",
      "t2i_adapter",
      "flux_controlnet"
    ],
    "diffusersClasses": [
      "ControlNetModel",
      "ControlNetUnionModel",
      "ControlNetXSAdapter",
      "SparseControlNetModel",
      "T2IAdapter",
      "MultiAdapter",
      "FluxControlNetModel",
      "SD3ControlNetModel",
      "ReduxImageEncoder"
    ],
    "configKeys": [
      "controlnet_conditioning_channel_order",
      "conditioning_channels"
    ],
    "tensorPatterns": [
      "controlnet_down_blocks",
      "controlnet_mid_block",
      "controlnet_cond_embedding"
    ],
    "pipelineTags": [
      "image-to-image"
    ],
    "repoKeywords": [
      "controlnet",
      "t2i-adapter"
    ],
    "stages": [
      {
        "id": "ctrl_hint",
        "label": "Spatial Hint Conv Embed (Canny / Depth / Pose)",
        "badge": "HINT CONV",
        "column": "left",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, C_model, H_lat, W_lat]",
        "formula": "h_cond = ZeroConv(ConvDown_8x(HintImage))",
        "summary": "Downsamples pixel-space control signals (Canny edges, depth maps, OpenPose skeletons) into latent spatial resolution.",
        "subModules": [
          "Multi-Conv Strided Hint Stem",
          "ResBlock Spatial Compress",
          "Zero-Init Align Conv"
        ],
        "tensorPatterns": [
          "controlnet_cond_embedding",
          "adapter"
        ],
        "previewKind": "embed",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "ctrl_time",
        "label": "Diffusion Timestep & Prompt Conditioning",
        "badge": "TIME + TEXT",
        "column": "right",
        "opKind": "embed",
        "componentKind": "timestep_schedule",
        "shapeExpr": "[B, 1280]",
        "formula": "t_emb = MLP(Sinusoid(t))",
        "summary": "Conditioning stream synchronized with base diffusion timestep t and prompt embeddings.",
        "subModules": [
          "Timestep Sinusoids",
          "Conditioning Alignment"
        ],
        "tensorPatterns": [
          "time_embedding"
        ],
        "previewKind": "embed",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "ctrl_branch",
        "label": "Trainable Control Encoder Copy + Zero-Convs",
        "badge": "ZERO-CONV COPY",
        "column": "center",
        "opKind": "conv",
        "componentKind": "unet_down",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 12,
        "shapeExpr": "List[[B, C_s, H_s, W_s]]",
        "formula": "r_s = Conv_{1x1, W=0, b=0}(ControlBlock_s(z_t + h_cond, c_txt))",
        "summary": "Clones base encoder weights and passes each resolution output through zero-initialized 1x1 convolutions so structure adds cleanly without noise.",
        "subModules": [
          "Control ConvIn + Hint Sum",
          "Trainable Encoder Blocks",
          "Per-Scale Zero-Init 1x1 Convs"
        ],
        "tensorPatterns": [
          "controlnet_down_blocks",
          "controlnet_blocks",
          "controlnet_mid_block"
        ],
        "previewKind": "cross_attention",
        "edgesFrom": [
          "ctrl_hint",
          "ctrl_time"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "ctrl_inject",
        "label": "Locked Base Decoder Skip Injection & VAE Decode",
        "badge": "BASE INJECT + VAE",
        "column": "center",
        "opKind": "renderer",
        "componentKind": "unet_up",
        "defaultRepeatCount": 12,
        "shapeExpr": "[B, C_lat, H_lat, W_lat]",
        "formula": "h_dec_s = BaseDec_s(h_up_s + lambda_ctrl * r_s)",
        "summary": "Injects weighted zero-conv control residuals into the frozen base U-Net/DiT decoder across denoising steps.",
        "subModules": [
          "Control Scale Skip Sum",
          "Locked Base Decoder",
          "Denoising Guidance Loop"
        ],
        "tensorPatterns": [
          "mid_block",
          "up_blocks"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "ctrl_branch"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.diffusion_vae_tokenizer",
    "domainFamily": "vision",
    "title": "Continuous KL-VAE / Tiny-VAE Spatial Autoencoder",
    "priority": "P2",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.vae"
    ],
    "trainingObjectives": [
      "objective.reconstruction"
    ],
    "modelTypes": [
      "autoencoder_kl",
      "autoencoder_kl_wan",
      "autoencoder_tiny",
      "consistency_decoder_vae"
    ],
    "diffusersClasses": [
      "AutoencoderKL",
      "AutoencoderKLWan",
      "AutoencoderKLLTXVideo",
      "AutoencoderKLCogVideoX",
      "AutoencoderKLCosmos",
      "AutoencoderKLQwenImage",
      "AutoencoderKLFlux2",
      "AutoencoderKLMochi",
      "AutoencoderTiny",
      "ConsistencyDecoderVAE",
      "AutoencoderOobleck",
      "VQModel"
    ],
    "configKeys": [
      "latent_channels",
      "scaling_factor"
    ],
    "tensorPatterns": [
      "encoder\\.down_blocks",
      "quant_conv",
      "post_quant_conv",
      "decoder\\.up_blocks"
    ],
    "pipelineTags": [
      "image-to-image"
    ],
    "repoKeywords": [
      "vae",
      "sd-vae",
      "taesd"
    ],
    "stages": [
      {
        "id": "vae_in",
        "label": "Image Spatial Input & ConvIn Stem",
        "badge": "CONV IN",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, 128, H, W]",
        "formula": "h_0 = Conv2d_3x3(I_rgb)",
        "summary": "Maps normalized 3-channel RGB pixels ([-1, 1]) into initial 128-channel spatial features via 3x3 convolutions.",
        "subModules": [
          "RGB Input Normalization",
          "ConvIn 3x3 Feature Lift",
          "Initial ResNet Block"
        ],
        "tensorPatterns": [
          "encoder\\.conv_in"
        ],
        "previewKind": "embed",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "vae_enc",
        "label": "Multi-Resolution ResNet Conv Encoder (8x Down)",
        "badge": "VAE ENCODER",
        "opKind": "conv",
        "componentKind": "vae_encoder",
        "repeatCountKey": "layers_per_block",
        "defaultRepeatCount": 4,
        "shapeExpr": "[B, 2*C_lat, H/8, W/8]",
        "formula": "h_enc = MidAttn(DownsampleResBlocks(h_0))",
        "summary": "Compresses spatial resolution 8x across GroupNorm ResNet stages, bottleneck spatial self-attention, and Gaussian moments.",
        "subModules": [
          "8x Downsample Pyramid",
          "Bottleneck Spatial Attn",
          "Gaussian (mu, sigma) Proj"
        ],
        "tensorPatterns": [
          "encoder\\.down_blocks",
          "encoder\\.mid_block",
          "quant_conv"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "vae_in"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "vae_lat",
        "label": "Latent Bottleneck Quantization & Scale Norm",
        "badge": "KL BOTTLENECK",
        "opKind": "latent",
        "visualKind": "vae_reparam",
        "subSteps": [
          {
            "id": "quant_conv",
            "label": "Quantization Projection (quant_conv)",
            "badge": "QUANT CONV",
            "formula": "[mu, logvar] = Conv2d_1x1(h_enc)",
            "shapeExpr": "[B, 2*C_lat, H/8, W/8]",
            "summary": "Projects bottleneck activations cleanly into channel pairs representing Gaussian mean mu and log-variance logvar.",
            "visualKind": "vae_reparam",
            "tensorPatterns": [
              "quant_conv"
            ]
          },
          {
            "id": "kl_sample",
            "label": "Reparameterized Sample z_0 & Scale Norm",
            "badge": "KL SAMPLE",
            "formula": "z = scaling_factor * (mu + exp(0.5*logvar) * eps)",
            "shapeExpr": "[B, C_lat, H/8, W/8]",
            "summary": "Samples smooth differentiable continuous latents z_0 from N(mu, sigma^2) and normalizes variance via VAE scaling_factor.",
            "visualKind": "vae_reparam",
            "tensorPatterns": [
              "quant_conv",
              "post_quant_conv"
            ]
          }
        ],
        "shapeExpr": "[B, C_lat, H/8, W/8]",
        "formula": "z = scaling * (mu + sigma * eps), eps ~ N(0, I)",
        "summary": "Projects encoder features to mean/log-variance moments, samples continuous latents, and scales by dataset variance factor.",
        "subModules": [
          "Quant Conv2d (2*C_lat)",
          "Reparameterize (mu, sigma)"
        ],
        "tensorPatterns": [
          "quant_conv",
          "post_quant_conv"
        ],
        "previewKind": "ffn",
        "edgesFrom": [
          "vae_enc"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "vae_dec",
        "label": "Symmetric Up-Block ResNet Pixel Decoder",
        "badge": "VAE DECODER",
        "opKind": "renderer",
        "componentKind": "vae_decoder",
        "defaultRepeatCount": 4,
        "shapeExpr": "[B, 3, H, W]",
        "formula": "I_hat = ConvOut(SiLU(Norm(UpBlocks(MidBlock(PostQuant(z))))))",
        "summary": "Reconstructs sharp RGB pixels from continuous diffusion latents via nearest-neighbor 2x upsampling and symmetric ResNet blocks.",
        "subModules": [
          "Post-Quant Conv & Mid-Attn",
          "Up-Sampling ResBlocks",
          "ConvOut RGB Projection"
        ],
        "tensorPatterns": [
          "decoder\\.up_blocks",
          "decoder\\.mid_block",
          "decoder\\.conv_out"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "vae_lat"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.promptable_segmentation",
    "domainFamily": "vision",
    "title": "Promptable Two-Way Mask Transformer (SAM 1–3)",
    "priority": "P3",
    "status": "verified_template",
    "taskHeads": [
      "head.instance_segmentation"
    ],
    "modelTypes": [
      "sam",
      "sam_hq",
      "sam2",
      "edgetam",
      "sam3",
      "sam3_tracker",
      "sam3_lite_text"
    ],
    "architectures": [
      "SamModel",
      "SamHQModel",
      "Sam2Model",
      "Sam3Model"
    ],
    "configKeys": [
      "mask_decoder_config",
      "prompt_encoder_config"
    ],
    "tensorPatterns": [
      "vision_encoder",
      "prompt_encoder",
      "mask_decoder\\.transformer"
    ],
    "pipelineTags": [
      "mask-generation"
    ],
    "repoKeywords": [
      "sam",
      "segment-anything",
      "fastsam",
      "mobilesam",
      "sam-2",
      "sam2",
      "sam3"
    ],
    "stages": [
      {
        "id": "sam_img",
        "label": "High-Res ViT / Hiera Image Encoder (Window+Global)",
        "badge": "IMAGE ENC",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, 64, 64, 256]",
        "formula": "F_img = NeckConv(WindowGlobalViT(PatchEmbed(I_1024)))",
        "summary": "Encodes high-resolution 1024px frames using windowed local self-attention with periodic global cross-patch blocks into [64, 64] spatial neck embeddings.",
        "subModules": [
          "High-Res Patch Embed",
          "Windowed + Global ViT",
          "FPN Spatial Neck"
        ],
        "tensorPatterns": [
          "vision_encoder"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 12,
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "sam_prompt",
        "label": "Point / Box Coords & Mask Dense Prompt Encoder",
        "badge": "PROMPT ENC",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, N_pts, 256]",
        "formula": "P_sp = FourierPos(x, y) + LabelTypeEmb; M_dense = DownConv(mask_in)",
        "summary": "Projects interactive points, bounding boxes, and coarse mask hints into shared 256-dim prompt tokens.",
        "subModules": [
          "Fourier Coordinate Basis",
          "Point/Box Label Embed",
          "Dense Mask Conv"
        ],
        "tensorPatterns": [
          "prompt_encoder"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "sam_twoway",
        "label": "Two-Way Bidirectional Prompt<->Image Cross-Attn",
        "badge": "2-WAY DECODER",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, N_tokens, 256]",
        "formula": "Prompt <-> F_img via bidirectional cross-attention + 2x2 ConvTranspose mask upsample",
        "summary": "Alternates Prompt-to-Image and Image-to-Prompt cross-attention so output mask queries pinpoint object boundaries precisely.",
        "subModules": [
          "Token->Image Cross-Attn",
          "Image->Token Cross-Attn",
          "Transposed Conv Mask Up"
        ],
        "tensorPatterns": [
          "mask_decoder"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "sam_img",
          "sam_prompt"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "sam_head",
        "label": "Multi-Mask Hypernetwork MLP & IoU Score Head",
        "badge": "MASK + IOU",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, 3, H/4, W/4]",
        "formula": "Mask_k = MLP_k(q_out) . F_upscaled; IoU_k = Head(q_iou)",
        "summary": "Synthesizes nested candidate masks (whole/part/subpart) alongside calibrated IoU quality scores.",
        "subModules": [
          "Mask Token Hypernetwork MLP",
          "Dot-Product Spatial Masks",
          "IoU Confidence Scores"
        ],
        "tensorPatterns": [
          "iou_prediction_head",
          "output_hypernetworks"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "sam_twoway"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.object_detection_set",
    "domainFamily": "vision",
    "title": "Set-Prediction Object Detector (DETR / RT-DETR / D-FINE)",
    "priority": "P3",
    "status": "declarative_preview",
    "taskHeads": [
      "head.object_detection"
    ],
    "modelTypes": [
      "detr",
      "deformable_detr",
      "conditional_detr",
      "dab-detr",
      "rt_detr",
      "rt_detr_v2",
      "d_fine",
      "deimv2",
      "lw_detr",
      "rf_detr",
      "table-transformer",
      "yolos"
    ],
    "architectures": [
      "DetrForObjectDetection",
      "DeformableDetrForObjectDetection",
      "RTDetrForObjectDetection",
      "RTDetrV2ForObjectDetection",
      "YolosForObjectDetection",
      "TableTransformerForObjectDetection"
    ],
    "configKeys": [
      "num_queries"
    ],
    "tensorPatterns": [
      "class_labels_classifier",
      "bbox_predictor",
      "query_position_embeddings"
    ],
    "pipelineTags": [
      "object-detection"
    ],
    "repoKeywords": [
      "detr",
      "rt-detr",
      "yolos",
      "d-fine",
      "yolo",
      "yoloe",
      "yolo-world",
      "yolov5",
      "yolov8",
      "yolov10",
      "yolo11",
      "yolo26"
    ],
    "stages": [
      {
        "id": "detr_bb",
        "label": "Multi-Scale Vision Backbone + FPN Neck",
        "badge": "BACKBONE FPN",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "List[[B, 256, H_s, W_s]]",
        "formula": "F_ms = FPN(Backbone(I))",
        "summary": "Extracts multi-scale C3/C4/C5 spatial pyramid feature maps projected into shared d_model=256 channels.",
        "subModules": [
          "Spatial Stem",
          "Multi-Scale ResNet/HGNet Stages",
          "Hybrid FPN Neck"
        ],
        "tensorPatterns": [
          "backbone"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "detr_enc",
        "label": "Multi-Scale Deformable / AIFI Encoder",
        "badge": "ENC ATTN",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, Sum(H_s*W_s), 256]",
        "formula": "H_enc = DeformableSelfAttn(F_ms + SinePos2D)",
        "summary": "Attends across sparse learned deformable sampling offsets across multi-scale maps to gather context.",
        "subModules": [
          "Deformable Sampling Offsets",
          "Multi-Scale Attention",
          "Encoder FFN"
        ],
        "tensorPatterns": [
          "encoder\\.layers"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "encoder_layers",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "detr_bb"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "detr_dec",
        "label": "Learnable Object Queries Cross-Attention Decoder",
        "badge": "OBJECT QUERIES",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, N_queries, 256]",
        "formula": "Q_obj = CrossAttn(SelfAttn(Q_obj), H_enc)",
        "summary": "N=100-300 learnable object query slots cross-attend to encoded image scales to localize distinct instances.",
        "subModules": [
          "Query Self-Attention",
          "Deformable / Global Cross-Attn",
          "Query Refine"
        ],
        "tensorPatterns": [
          "decoder\\.layers"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "decoder_layers",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "detr_enc"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "detr_head",
        "label": "Bipartite Class & BBox Regression FFN Heads",
        "badge": "BOX + CLASS",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_q, 4] + [B, N_q, C]",
        "formula": "bbox = Sigmoid(MLP_box(Q_obj)); cls = Linear(Q_obj)",
        "summary": "Predicts direct normalized (cx, cy, w, h) bounding boxes and class scores in one parallel pass without NMS.",
        "subModules": [
          "Decoder Norm",
          "Box 3-Layer MLP + Class Head",
          "Set Match Predictions"
        ],
        "tensorPatterns": [
          "bbox_embed",
          "class_embed"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "detr_dec"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "libraryNames": [
      "ultralytics",
      "yolov10"
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.open_vocab_detection",
    "domainFamily": "vision",
    "title": "Open-Vocabulary Grounding Detector (GroundingDINO / OWLv2)",
    "priority": "P3",
    "status": "declarative_preview",
    "compatibilityAliases": [
      "vision.open_vocabulary_detection"
    ],
    "trainingObjectives": [
      "objective.contrastive_alignment"
    ],
    "taskHeads": [
      "head.object_detection"
    ],
    "modelTypes": [
      "owlvit",
      "owlv2",
      "grounding-dino",
      "mm-grounding-dino",
      "omdet-turbo",
      "groupvit",
      "glip"
    ],
    "architectures": [
      "Owlv2ForObjectDetection",
      "OwlViTForObjectDetection",
      "GroundingDinoForObjectDetection"
    ],
    "tensorPatterns": [
      "text_enhancer",
      "feature_enhancer",
      "class_head",
      "box_head"
    ],
    "pipelineTags": [
      "zero-shot-object-detection"
    ],
    "repoKeywords": [
      "owlvit",
      "owlv2",
      "grounding-dino",
      "omdet"
    ],
    "stages": [
      {
        "id": "ovd_vis",
        "label": "Multi-Scale Vision Encoder & Spatial Features",
        "badge": "VISION ENC",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, Sum(H_s*W_s), D]",
        "formula": "F_img = Backbone_ViT_Swin(I)",
        "summary": "Extracts dense visual region embeddings across scales.",
        "subModules": [
          "Image Patch Embed",
          "Bidirectional Vision Attn",
          "Spatial Neck"
        ],
        "tensorPatterns": [
          "vision_model",
          "backbone"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 12,
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "ovd_txt",
        "label": "Text Prompt Class Phrase Encoder (CLIP/BERT)",
        "badge": "TEXT ENC",
        "opKind": "embed",
        "componentKind": "clip_text_encoder",
        "shapeExpr": "[B, L_phrases, D_txt]",
        "formula": "F_txt = TextEncoder(category_prompt_tokens)",
        "summary": "Encodes open-vocabulary object category phrases into semantic queries.",
        "subModules": [
          "Phrase Tokenize",
          "Text Self-Attention",
          "Phrase Embeddings"
        ],
        "tensorPatterns": [
          "text_model"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "defaultRepeatCount": 12,
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "ovd_fuse",
        "label": "Bi-Directional Vision-Text Grounding Fusion",
        "badge": "VL FUSE",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, N_q, D]",
        "formula": "Q_grounded = CrossAttn(VisQueries, F_txt)",
        "summary": "Early bi-directional image-text cross-attention aligns detected object queries with open-vocabulary text tokens.",
        "subModules": [
          "Vision<->Text Bi-CrossAttn",
          "Language-Guided Query Select"
        ],
        "tensorPatterns": [
          "fusion_layer",
          "decoder"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "ovd_vis",
          "ovd_txt"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "ovd_head",
        "label": "Contrastive Text-Region Logits & Box Head",
        "badge": "CONTRAST BOX",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_q, 4 + L_txt]",
        "formula": "score = Q_obj . F_txt^T; box = MLP(Q_obj)",
        "summary": "Scores candidate boxes via dot product similarity against open-vocabulary text phrases.",
        "subModules": [
          "Contrastive Dot Product",
          "Box Regression MLP"
        ],
        "tensorPatterns": [
          "class_embed",
          "bbox_embed"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "ovd_fuse"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.dense_segmentation",
    "domainFamily": "vision",
    "title": "Universal Pixel-Decoder Masked Attention (Mask2Former / SegFormer)",
    "priority": "P3",
    "status": "declarative_preview",
    "taskHeads": [
      "head.semantic_segmentation",
      "head.instance_segmentation"
    ],
    "modelTypes": [
      "mask2former",
      "maskformer",
      "oneformer",
      "segformer",
      "clipseg",
      "segformerforsemanticsegmentation"
    ],
    "architectures": [
      "Mask2FormerForUniversalSegmentation",
      "MaskFormerForInstanceSegmentation",
      "SegformerForSemanticSegmentation",
      "OneFormerForUniversalSegmentation"
    ],
    "tensorPatterns": [
      "pixel_level_module",
      "transformer_module",
      "decode_head\\.linear_c"
    ],
    "pipelineTags": [
      "image-segmentation"
    ],
    "repoKeywords": [
      "mask2former",
      "maskformer",
      "segformer",
      "oneformer",
      "birefnet",
      "rmbg",
      "xdecoder",
      "seem"
    ],
    "stages": [
      {
        "id": "m2f_bb",
        "label": "Hierarchical Vision Backbone (Swin / ConvNeXt)",
        "badge": "HIER BACKBONE",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "List[[B, C_s, H/2^s, W/2^s]]",
        "formula": "F_1..4 = HierarchicalBackbone(I)",
        "summary": "Produces 4-stage multi-scale spatial feature pyramid from fine 1/4 res to semantic 1/32 res.",
        "subModules": [
          "Patch Stem",
          "Stage Pyramid 1-4",
          "Multi-Scale Feature Export"
        ],
        "tensorPatterns": [
          "backbone"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "m2f_px",
        "label": "Multi-Scale Pixel FPN / Deformable Decoder",
        "badge": "PIXEL DECODER",
        "opKind": "conv",
        "componentKind": "unet_up",
        "shapeExpr": "[B, 256, H/4, W/4]",
        "formula": "F_pixel = MultiScaleFPN_Upsample(F_1..4)",
        "summary": "Upsamples and fuses pyramid scales via deformable attention into crisp 1/4-resolution per-pixel embeddings F_pixel.",
        "subModules": [
          "Deformable FPN Fuse",
          "Upsample Pixel Map",
          "Per-Pixel Projection"
        ],
        "tensorPatterns": [
          "pixel_decoder"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "m2f_bb"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "m2f_dec",
        "label": "Masked-Attention Transformer Query Decoder",
        "badge": "MASKED X-ATTN",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, N_queries, 256]",
        "formula": "Q_l = CrossAttn(Q_{l-1}, F_ms, attn_mask = M_{l-1} < 0.5)",
        "summary": "Restricts cross-attention strictly inside predicted foreground mask regions from layer l-1 for sharp panoptic/instance boundaries.",
        "subModules": [
          "Previous Mask Threshold Masking",
          "Masked Cross-Attention",
          "Query FFN Refine"
        ],
        "tensorPatterns": [
          "transformer_decoder"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 9,
        "edgesFrom": [
          "m2f_px"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "m2f_head",
        "label": "Universal Class + Binary Mask Dot-Product Head",
        "badge": "PANOPTIC HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_q, H/4, W/4]",
        "formula": "Mask_k = MaskMLP(Q_L) . F_pixel; Class_k = Linear(Q_L)",
        "summary": "Multiplies refined segment query embeddings against high-res F_pixel producing unified semantic/instance/panoptic masks.",
        "subModules": [
          "Mask Query Dot-Product",
          "Segment Class Scores"
        ],
        "tensorPatterns": [
          "mask_embed",
          "class_predictor"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "m2f_dec"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "libraryNames": [
      "birefnet"
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.encoder_only_mask_transformer",
    "domainFamily": "vision",
    "title": "Encoder-Only Mask Transformer (EoMT / DINOv3-EoMT)",
    "priority": "P3",
    "status": "declarative_preview",
    "taskHeads": [
      "head.semantic_segmentation",
      "head.instance_segmentation"
    ],
    "modelTypes": [
      "eomt",
      "eomt_dinov3"
    ],
    "architectures": [
      "EomtForUniversalSegmentation",
      "EomtDinov3ForUniversalSegmentation"
    ],
    "tensorPatterns": [
      "query",
      "mask_head",
      "class_head"
    ],
    "pipelineTags": [
      "image-segmentation"
    ],
    "repoKeywords": [
      "eomt"
    ],
    "stages": [
      {
        "id": "eomt_in",
        "label": "Isotropic Patch Embed + Learnable Query Prepends",
        "badge": "PATCH + QUERIES",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, N_p + N_q, D_enc]",
        "formula": "X_0 = Concat([PatchEmbed(I) + Pos], QueryTokens)",
        "summary": "Treats segmentation queries directly as extra sequence tokens fed into a plain single-stream ViT without a separate decoder.",
        "subModules": [
          "Patch Conv2d Flatten",
          "Positional Bias",
          "Concat Learnable Segment Queries"
        ],
        "tensorPatterns": [
          "embeddings",
          "query_tokens"
        ],
        "previewKind": "bidirectional",
        "visualKind": "patchify",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "eomt_vit",
        "label": "Plain ViT Self-Attention Encoder Layers",
        "badge": "PLAIN VIT",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_p + N_q, D_enc]",
        "formula": "X_l = ViTBlock_l(X_{l-1}) for l = 1..L_early",
        "summary": "Jointly updates image patches and query tokens in a single plain ViT tower.",
        "subModules": [
          "Pre-LN Norm",
          "Bidirectional QKV Attn",
          "GELU MLP Stack"
        ],
        "tensorPatterns": [
          "encoder\\.layers"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 16,
        "edgesFrom": [
          "eomt_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "eomt_anneal",
        "label": "Mask-Annealed Attention Layers (Final L_m Blocks)",
        "badge": "MASKED BLOCKS",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, N_q, D_enc]",
        "formula": "AttnMask_{l}: Query_q attends only within masked patches M_q",
        "summary": "Applies intermediate mask annealing in the final ViT layers directly inside self-attention without auxiliary pixel decoders.",
        "subModules": [
          "Intermediate Mask Predict",
          "Mask-Annealed Attn",
          "Query Output Refine"
        ],
        "tensorPatterns": [
          "mask_anneal"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "eomt_vit"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "eomt_head",
        "label": "Direct Patch-Query Mask + Class Dot-Product",
        "badge": "DIRECT MASK",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_q, H/p, W/p]",
        "formula": "Mask = MLP_mask(Q) . H_patches^T",
        "summary": "Computes panoptic segmentation masks directly from final ViT patch tokens.",
        "subModules": [
          "Post-Norm",
          "Dot-Product Mask Head"
        ],
        "tensorPatterns": [
          "mask_head",
          "class_head"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "eomt_anneal"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.depth_estimation_and_dpt",
    "domainFamily": "vision",
    "title": "Dense Prediction Transformer (DPT / DepthAnything / DepthPro)",
    "priority": "P3",
    "status": "verified_template",
    "taskHeads": [
      "head.depth_normal"
    ],
    "modelTypes": [
      "dpt",
      "depth_anything",
      "depth_pro",
      "chmv2",
      "zoedepth"
    ],
    "architectures": [
      "DPTForDepthEstimation",
      "DepthAnythingForDepthEstimation",
      "DepthProForDepthEstimation"
    ],
    "configKeys": [
      "reassemble_factors"
    ],
    "tensorPatterns": [
      "neck\\.reassemble",
      "neck\\.fusion",
      "head\\.conv1"
    ],
    "pipelineTags": [
      "depth-estimation"
    ],
    "repoKeywords": [
      "depth-anything",
      "depth-pro",
      "dpt",
      "zoedepth",
      "depthpro",
      "da3-",
      "unidepth",
      "marigold-depth",
      "moge-2"
    ],
    "stages": [
      {
        "id": "dpt_in",
        "label": "Image Patchify + 2D Pos Stem",
        "badge": "PATCH EMBED",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, N_p + 1, D_enc]",
        "formula": "X_0 = Concat([CLS], PatchEmbed(I) + Pos2D)",
        "summary": "Splits monocular RGB frame into ViT patches with positional grid.",
        "subModules": [
          "Patch Conv2d",
          "2D Interpolation Pos Embed"
        ],
        "tensorPatterns": [
          "embeddings"
        ],
        "previewKind": "bidirectional",
        "visualKind": "patchify",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "dpt_vit",
        "label": "Multi-Hook DINOv2 / ViT Backbone",
        "badge": "DINOV2 VIT",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "4x [B, N_p + 1, D_enc]",
        "formula": "H_hooks = Extract(ViT_L(X_0), layers=[3, 6, 9, 12])",
        "summary": "Extracts intermediate spatial token tensors at 4 depths capturing fine edges early and metric geometry late.",
        "subModules": [
          "Bidirectional ViT Attn",
          "Multi-Depth Hook Extraction"
        ],
        "tensorPatterns": [
          "backbone",
          "encoder"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 24,
        "edgesFrom": [
          "dpt_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "dpt_neck",
        "label": "DPT Reassemble + Residual Feature Fusion (RefineNet)",
        "badge": "DPT NECK",
        "opKind": "conv",
        "componentKind": "unet_up",
        "shapeExpr": "[B, 256, H/2, W/2]",
        "formula": "F_fuse = ResidualConvUp(Reassemble_scale_s(H_hook_s))",
        "summary": "Unflattens 1D tokens back to 2D spatial grids at 4 resolutions and fuses progressively bottom-up via RefineNet residual convolutions.",
        "subModules": [
          "Unflatten + Scale Reassemble",
          "RefineNet Residual Conv Fusion",
          "2x Bilinear Pyramid Up"
        ],
        "tensorPatterns": [
          "neck",
          "fusion_stage"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "dpt_vit"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "dpt_head",
        "label": "Monocular Depth / Surface Normal Conv Head",
        "badge": "DEPTH HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, 1, H, W]",
        "formula": "Depth = Softplus(Conv3x3(Interp2x(Conv3x3(F_fuse))))",
        "summary": "Upsamples fused features to full input resolution predicting smooth relative/metric depth per pixel.",
        "subModules": [
          "Conv3x3 Depth Refine",
          "Full-Res Upsample Output"
        ],
        "tensorPatterns": [
          "head"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "dpt_neck"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "diffusersClasses": [
      "MarigoldDepthPipeline"
    ],
    "libraryNames": [
      "depth-anything-3",
      "unidepth"
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.masked_image_reconstruction",
    "domainFamily": "vision",
    "title": "Masked Image Modeling Encoder-Decoder (MAE / BEiT / DINOv3)",
    "priority": "P3",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.masked_reconstruction"
    ],
    "modelTypes": [
      "vit_mae",
      "beit",
      "dinov3_vit"
    ],
    "architectures": [
      "ViTMAEForPreTraining",
      "BeitForMaskedImageModeling",
      "DINOv3ViTModel"
    ],
    "configKeys": [
      "mask_ratio",
      "decoder_num_hidden_layers"
    ],
    "tensorPatterns": [
      "decoder_layers",
      "decoder_pred",
      "mask_token"
    ],
    "pipelineTags": [
      "image-feature-extraction"
    ],
    "repoKeywords": [
      "vit-mae",
      "beit",
      "dinov3"
    ],
    "stages": [
      {
        "id": "mae_mask",
        "label": "Patchify + Random High-Ratio Masking (75%)",
        "badge": "MASK 75%",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, 0.25*N_p, D_enc]",
        "formula": "X_vis = KeepUnmasked(PatchEmbed(I) + Pos, keep=25%)",
        "summary": "Drops 75% of image patches completely so only visible 25% enter the heavy ViT encoder.",
        "subModules": [
          "2D Patch Projection",
          "Random Spatial Mask Filter"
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
        "id": "mae_enc",
        "label": "Asymmetric Visible-Patch ViT Encoder",
        "badge": "VISIBLE VIT",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, 0.25*N_p, D_enc]",
        "formula": "H_vis = ViTEncoder(X_vis)",
        "summary": "Processes visible 25% tokens deeply using full bidirectional self-attention.",
        "subModules": [
          "Pre-Norm",
          "Bidirectional QKV Attn",
          "Visible-Patch FFN Stack"
        ],
        "tensorPatterns": [
          "encoder"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "mae_mask"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "mae_dec",
        "label": "Shared [MASK] Insert + Lightweight Pixel Decoder",
        "badge": "PIXEL DECODER",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_p, D_dec]",
        "formula": "H_all = LightweightDecoder(Unshuffle([H_vis; MaskTokens] + DecPos))",
        "summary": "Re-inserts learned mask tokens at original 2D coordinates and decodes missing pixel structures across shallow decoder layers.",
        "subModules": [
          "Mask Token Unshuffle",
          "Decoder Self-Attention",
          "Lightweight FFN"
        ],
        "tensorPatterns": [
          "decoder"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "decoder_num_hidden_layers",
        "defaultRepeatCount": 8,
        "edgesFrom": [
          "mae_enc"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "mae_head",
        "label": "Normalized Patch Pixel Reconstruction Head",
        "badge": "PIXEL RECON",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_p, P*P*3]",
        "formula": "Pixels_hat = Linear(Norm(H_all))",
        "summary": "Reconstructs raw RGB pixel patches (MAE) or discrete dVAE codebook IDs (BEiT).",
        "subModules": [
          "Decoder Norm",
          "Linear Pixel Patch Head"
        ],
        "tensorPatterns": [
          "decoder_pred",
          "lm_head"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "mae_dec"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.multi_teacher_foundation",
    "domainFamily": "vision",
    "title": "Multi-Teacher Distilled Foundation Vision (RADIO / AIMv2 / TipsV2)",
    "priority": "P3",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.self_distillation",
      "objective.contrastive_alignment"
    ],
    "taskHeads": [
      "head.embedding_pooling"
    ],
    "modelTypes": [
      "radio",
      "aimv2",
      "mlcd",
      "pixio",
      "tipsv2",
      "dinov3_convnext"
    ],
    "architectures": [
      "RADIOModel",
      "Aimv2VisionModel"
    ],
    "tensorPatterns": [
      "summary_idxs",
      "teacher_adaptor",
      "distill_head"
    ],
    "pipelineTags": [
      "image-feature-extraction"
    ],
    "repoKeywords": [
      "radio",
      "aimv2",
      "pixio",
      "tipsv2"
    ],
    "stages": [
      {
        "id": "rad_in",
        "label": "Any-Res Patch Embed + Multi-Summary Tokens",
        "badge": "PATCH + SUM",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, N_p + K_sum, D_enc]",
        "formula": "X_0 = Concat([CLS_siglip, CLS_dino, CLS_clip], PatchEmbed(I))",
        "summary": "Prepending separate teacher-specific summary tokens aligns diverse vision foundations inside one ViT.",
        "subModules": [
          "Any-Res Patchify",
          "Multi-Teacher Summary Tokens"
        ],
        "tensorPatterns": [
          "patch_generator",
          "summary"
        ],
        "previewKind": "bidirectional",
        "visualKind": "patchify",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "rad_vit",
        "label": "Unified High-Capacity Foundation ViT / ConvNeXt",
        "badge": "RADIO VIT",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_p + K_sum, D_enc]",
        "formula": "H_L = ViTStack(X_0)",
        "summary": "Extracts unified spatial and semantic visual features jointly matching CLIP, DINOv2, and SAM teachers.",
        "subModules": [
          "Pre-Norm",
          "Bidirectional Full/RoPE Attn",
          "MLP Stack"
        ],
        "tensorPatterns": [
          "model\\.blocks"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 24,
        "edgesFrom": [
          "rad_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "rad_adapt",
        "label": "Multi-Teacher Feature Projection Adaptors",
        "badge": "TEACHER ADAPTS",
        "opKind": "projector",
        "componentKind": "cross_attention",
        "shapeExpr": "List[[B, N_p, D_teacher]]",
        "formula": "F_clip = MLP_clip(H); F_sam = MLP_sam(H)",
        "summary": "Projects summary and dense spatial tokens into target teacher embedding spaces simultaneously.",
        "subModules": [
          "Teacher-Specific Adapters",
          "Dense + Summary Feature Align"
        ],
        "tensorPatterns": [
          "adaptors"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "rad_vit"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "rad_head",
        "label": "Normalized Foundation Feature Output",
        "badge": "UNIFIED OUT",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_p, D_enc]",
        "formula": "Z_out = LayerNorm(H_L)",
        "summary": "Exports unified general-purpose vision representations.",
        "subModules": [
          "Post-Norm",
          "Spatial / Summary Readout"
        ],
        "tensorPatterns": [
          "head"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "rad_adapt"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.ocr_pipeline_models",
    "domainFamily": "vision",
    "title": "Modular Document OCR & Layout Suite (PP-OCRv5 / DocLayout)",
    "priority": "P3",
    "status": "declarative_preview",
    "taskHeads": [
      "head.ocr_document",
      "head.object_detection"
    ],
    "modelTypes": [
      "pp_ocrv5_mobile",
      "pp_ocrv5_server",
      "pp_ocrv6_mobile",
      "pp_ocrv6_server",
      "pp_doclayout_v2",
      "pp_doclayout_v3",
      "pp_doclayout_v4",
      "pp_formulanet",
      "pp_chart2table",
      "slanet",
      "slanext",
      "uvdoc",
      "pp_lcnet"
    ],
    "architectures": [
      "PPDocLayoutV2ForObjectDetection",
      "PPOcrV5ForTextRecognition"
    ],
    "tensorPatterns": [
      "hgnet",
      "lcnet",
      "svtr",
      "ctc_head"
    ],
    "pipelineTags": [
      "image-to-text",
      "object-detection"
    ],
    "repoKeywords": [
      "pp-ocr",
      "pp_ocr",
      "doclayout",
      "slanet"
    ],
    "stages": [
      {
        "id": "pocr_bb",
        "label": "Lightweight HGNetV2 / PP-LCNet Document Backbone",
        "badge": "DOC BACKBONE",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, C, H/8, W/8]",
        "formula": "F_doc = LightweightConvStages(DewarpOrRawImg)",
        "summary": "Fast CPU/GPU document CNN extracting multi-scale line, formula, table, and layout glyph cues.",
        "subModules": [
          "Stem Conv",
          "HGNet / LCNet Residual Stages",
          "Spatial Pyramid"
        ],
        "tensorPatterns": [
          "backbone"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "pocr_neck",
        "label": "CTCL / Transformer Feature Sequence & Layout FPN",
        "badge": "SEQ + FPN NECK",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, W_seq, D_enc]",
        "formula": "H_seq = TransformerEncoder(FlattenH(FPN(F_doc)))",
        "summary": "Captures long horizontal text lines, bounding box relations, and mathematical symbol grouping.",
        "subModules": [
          "Document FPN Neck",
          "Sequence / Box Attention",
          "SVTR Mix"
        ],
        "tensorPatterns": [
          "neck",
          "encoder"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "pocr_bb"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "pocr_head",
        "label": "CTC Character Decode / Table Structure / Layout Head",
        "badge": "OCR + TABLE",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, T_chars, V_char]",
        "formula": "chars = Argmax_CTC(H_seq); tree = SLANet(H_seq)",
        "summary": "Decodes recognized character strings, HTML table markup tokens, or 2D layout boxes cleanly.",
        "subModules": [
          "Line/Box Readout",
          "CTC / AutoReg Decode Head"
        ],
        "tensorPatterns": [
          "head"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "pocr_neck"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.pose_keypoint",
    "domainFamily": "vision",
    "title": "Human Pose & Keypoint Transformer (ViTPose / Sapiens2 / HRNet)",
    "priority": "P3",
    "status": "declarative_preview",
    "taskHeads": [
      "head.keypoint_pose"
    ],
    "modelTypes": [
      "vitpose",
      "sapiens2",
      "hrnet",
      "rtmpose",
      "openpose"
    ],
    "architectures": [
      "VitPoseForPoseEstimation",
      "Sapiens2ForPoseEstimation"
    ],
    "configKeys": [
      "num_keypoints"
    ],
    "tensorPatterns": [
      "deconv_layers",
      "final_layer",
      "keypoint_head"
    ],
    "pipelineTags": [
      "keypoint-detection"
    ],
    "repoKeywords": [
      "vitpose",
      "sapiens",
      "rtmpose",
      "dwpose"
    ],
    "stages": [
      {
        "id": "pose_in",
        "label": "High-Res Human/Body Crop Patchify",
        "badge": "CROP EMBED",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, N_p, D_enc]",
        "formula": "X_0 = PatchEmbed(I_person_crop) + Pos2D",
        "summary": "Embeds detected person bounding crops at fine spatial granularity.",
        "subModules": [
          "Patch Conv2d",
          "2D Spatial Pos"
        ],
        "tensorPatterns": [
          "embeddings"
        ],
        "previewKind": "bidirectional",
        "visualKind": "patchify",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "pose_bb",
        "label": "ViTPose / Sapiens Per-Layer KV Vision Backbone",
        "badge": "POSE VIT",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_p, D_enc]",
        "formula": "F_pose = ViT_or_Sapiens(X_0)",
        "summary": "Preserves fine anatomical joint symmetry and occlusion context across 16-40 transformer blocks.",
        "subModules": [
          "Pre-Norm",
          "Full / Per-Layer KV Attn",
          "MLP Stack"
        ],
        "tensorPatterns": [
          "backbone"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 24,
        "edgesFrom": [
          "pose_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "pose_up",
        "label": "2x/4x Transposed-Conv Heatmap Deconv Decoder",
        "badge": "DECONV HEATMAP",
        "opKind": "conv",
        "componentKind": "vae_decoder",
        "shapeExpr": "[B, 256, H/4, W/4]",
        "formula": "H_up = ConvTranspose2d_up(BN_ReLU(Reshape2D(F_pose)))",
        "summary": "Upsamples ViT patch grid smoothly via transposed 4x4 convolutions to recover sub-pixel spatial resolution.",
        "subModules": [
          "Grid Unflatten",
          "Transposed Conv 4x4 Up",
          "Channel Refine"
        ],
        "tensorPatterns": [
          "deconv_layers"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "pose_bb"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "pose_head",
        "label": "K-Joint Gaussian 2D Keypoint Heatmap Head",
        "badge": "KEYPOINT MAP",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_joints, H/4, W/4]",
        "formula": "Heatmaps = Conv1x1(H_up); (x_k, y_k) = SoftArgmax(Heatmaps[k])",
        "summary": "Predicts one 2D spatial Gaussian probability map per anatomical skeletal keypoint.",
        "subModules": [
          "Spatial Conv1x1 K_joints",
          "2D Argmax Joint Extraction"
        ],
        "tensorPatterns": [
          "head",
          "keypoint_head"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "pose_up"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.keypoint_matching",
    "domainFamily": "vision",
    "title": "Local Feature Detector & Attentional Matcher (SuperPoint / LightGlue)",
    "priority": "P3",
    "status": "declarative_preview",
    "compatibilityAliases": [
      "vision.image_matching"
    ],
    "modelTypes": [
      "superpoint",
      "superglue",
      "lightglue",
      "efficientloftr",
      "loftr"
    ],
    "architectures": [
      "SuperPointForKeypointDetection",
      "SuperGlueForKeypointMatching",
      "LightGlueForKeypointMatching",
      "EfficientLoFTRModel"
    ],
    "tensorPatterns": [
      "keypoint_encoder",
      "self_attn",
      "cross_attn",
      "match_assignment"
    ],
    "pipelineTags": [
      "image-feature-extraction"
    ],
    "repoKeywords": [
      "superpoint",
      "superglue",
      "lightglue",
      "loftr"
    ],
    "stages": [
      {
        "id": "match_a",
        "label": "Image A Keypoint Detector & Descriptor CNN",
        "badge": "IMG A KPS",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, M, D_desc]",
        "formula": "kpts_A, desc_A = SuperPointOrConv(I_A)",
        "summary": "Detects repeatable sub-pixel corners in view A alongside normalized local descriptors.",
        "subModules": [
          "Shared VGG/ResNet Stem",
          "Detector + Descriptor Map"
        ],
        "tensorPatterns": [
          "detector"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 4,
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "match_b",
        "label": "Image B Keypoint Detector & Descriptor CNN",
        "badge": "IMG B KPS",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, N, D_desc]",
        "formula": "kpts_B, desc_B = SuperPointOrConv(I_B)",
        "summary": "Detects repeatable corners and descriptors in target view B.",
        "subModules": [
          "Shared Stem",
          "Target Keypoint Extract"
        ],
        "tensorPatterns": [
          "detector"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "defaultRepeatCount": 4,
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "match_gnn",
        "label": "Intra-Self & Inter-Cross Attentional Graph Matcher",
        "badge": "MATCH GNN",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[B, M+N, D_desc]",
        "formula": "f_A, f_B = CrossGraphAttn(SelfGraphAttn(desc_A, desc_B))",
        "summary": "Propagates geometric messages inside each image (intra-graph) and across views (cross-graph) with rotary 2D coordinate offsets (LightGlue).",
        "subModules": [
          "Intra-View Spatial Graph",
          "Cross-View Epiline Messaging",
          "Node Feature Update"
        ],
        "tensorPatterns": [
          "transformers",
          "gnn"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 9,
        "edgesFrom": [
          "match_a",
          "match_b"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "match_assign",
        "label": "Dual-Softmax / Sinkhorn Partial Assignment Matrix",
        "badge": "ASSIGNMENT",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, M+1, N+1]",
        "formula": "P = DualSoftmax_or_Sinkhorn(f_A . f_B^T)",
        "summary": "Computes optimal partial correspondence log-likelihoods with explicit dustbin occlusion bins.",
        "subModules": [
          "Log-Assignment Affinity",
          "Optimal Match Output"
        ],
        "tensorPatterns": [
          "log_assignment"
        ],
        "previewKind": "cross_attention",
        "edgesFrom": [
          "match_gnn"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.image_restoration",
    "domainFamily": "vision",
    "title": "Transposed-Attn Restoration & Matting U-Net (Restormer / NAFNet)",
    "priority": "P3",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.reconstruction"
    ],
    "modelTypes": [
      "restormer",
      "nafnet",
      "swinir",
      "vitmatte"
    ],
    "architectures": [
      "VitMatteForImageMatting",
      "RestormerModel",
      "NAFNetModel",
      "SwinIRForImageRestoration"
    ],
    "tensorPatterns": [
      "mdta",
      "gdfn",
      "simple_gate",
      "fusion_module"
    ],
    "pipelineTags": [
      "image-to-image"
    ],
    "repoKeywords": [
      "restormer",
      "nafnet",
      "swinir",
      "vitmatte"
    ],
    "stages": [
      {
        "id": "rest_in",
        "label": "Degraded Image 3x3 Conv Overlap Embed",
        "badge": "OVERLAP EMBED",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, C_0, H, W]",
        "formula": "F_0 = Conv2d_3x3(I_noisy)",
        "summary": "Lifts blurry or noisy RGB input directly at full pixel resolution without aggressive initial striding.",
        "subModules": [
          "Overlap Conv3x3 Stem",
          "Full-Res Features"
        ],
        "tensorPatterns": [
          "patch_embed"
        ],
        "previewKind": "bidirectional",
        "visualKind": "conv_scan",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "rest_down",
        "label": "Transposed-Channel MDTA U-Net Encoder",
        "badge": "UNET ENC MDTA",
        "opKind": "conv",
        "componentKind": "unet_down",
        "shapeExpr": "[B, 4*C_0, H/4, W/4]",
        "formula": "Attn_ch = Softmax((Q^T * K) / alpha) * V; Downsample_PixelUnshuffle",
        "summary": "Computes cross-covariance attention along channels (O(C^2) linear in pixels) for high-resolution 4K denoising and deblurring.",
        "subModules": [
          "MDTA Channel Attention",
          "Gated Dconv FFN",
          "PixelUnshuffle Down"
        ],
        "tensorPatterns": [
          "encoders"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "rest_in"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "rest_up",
        "label": "PixelShuffle U-Net Skip Decoder & Residual Add",
        "badge": "SKIP DECODER",
        "opKind": "conv",
        "componentKind": "unet_up",
        "shapeExpr": "[B, C_0, H, W]",
        "formula": "I_clean = I_noisy + Conv3x3(PixelShuffleUp(Concat(F_up, F_skip)))",
        "summary": "Predicts clean residual correction added directly back onto degraded input image.",
        "subModules": [
          "Skip Bridge Concat",
          "PixelShuffle Upsample",
          "Clean Residual Output"
        ],
        "tensorPatterns": [
          "decoders",
          "up"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "rest_down"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "rest_head",
        "label": "Clean High-Res Image / Alpha Reconstruction",
        "badge": "CLEAN OUTPUT",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, 3, H, W]",
        "formula": "I_out = Clamp(I_in + delta_res)",
        "summary": "Outputs denoised, deblurred, or alpha-matted full-resolution image.",
        "subModules": [
          "Output Conv",
          "Cleaned Image Out"
        ],
        "tensorPatterns": [
          "output"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "rest_up"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.super_resolution",
    "domainFamily": "vision",
    "title": "Window-Attention PixelShuffle Super-Resolution (Swin2SR / EDSR)",
    "priority": "P3",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.reconstruction"
    ],
    "modelTypes": [
      "swin2sr",
      "edsr",
      "esrgan"
    ],
    "architectures": [
      "Swin2SRForImageSuperResolution"
    ],
    "configKeys": [
      "upscale"
    ],
    "tensorPatterns": [
      "first_convolution",
      "swin2sr\\.encoder",
      "upsample"
    ],
    "pipelineTags": [
      "image-to-image"
    ],
    "repoKeywords": [
      "swin2sr",
      "edsr",
      "esrgan",
      "real-esrgan",
      "supir"
    ],
    "stages": [
      {
        "id": "sr_in",
        "label": "Shallow High-Res Feature Extraction Stem",
        "badge": "SHALLOW STEM",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, C, H_lr, W_lr]",
        "formula": "F_0 = Conv2d_3x3(I_lr)",
        "summary": "Extracts low-frequency color & edge features from the low-resolution input image.",
        "subModules": [
          "Conv2d 3x3 Stem",
          "Long Global Skip"
        ],
        "tensorPatterns": [
          "conv_first"
        ],
        "previewKind": "bidirectional",
        "visualKind": "conv_scan",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "sr_rstb",
        "label": "Residual Shifted-Window Attention Groups (RSTB)",
        "badge": "SWIN RSTB",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, H_lr*W_lr, C]",
        "formula": "F_deep = F_0 + Conv3x3(Sum_i SwinWindowBlock_i(F_0))",
        "summary": "Chains multiple Shifted-Window Swin Transformer blocks with residual 3x3 convolutions preserving fine sub-pixel texture correlations.",
        "subModules": [
          "Windowed Self-Attn",
          "Shifted-Window Exchange",
          "Residual Conv Anchor"
        ],
        "tensorPatterns": [
          "layers",
          "residual_group"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "depths",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "sr_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "sr_up",
        "label": "PixelShuffle 2x/4x Sub-Pixel Convolution Upsampler",
        "badge": "PIXELSHUFFLE",
        "opKind": "conv",
        "componentKind": "vae_decoder",
        "shapeExpr": "[B, C_up, 4*H_lr, 4*W_lr]",
        "formula": "F_hr = PixelShuffle_r(Conv3x3(F_0 + F_deep))",
        "summary": "Rearranges dense channel-folded features cleanly into 2x or 4x spatial pixel grids free of checkerboard artifacts.",
        "subModules": [
          "Deep+Shallow Feature Sum",
          "PixelShuffle Sub-Pixel Expand"
        ],
        "tensorPatterns": [
          "upsample"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "sr_rstb"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "sr_head",
        "label": "ConvLast RGB High-Resolution Synthesis",
        "badge": "HR RGB OUT",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, 3, 4*H_lr, 4*W_lr]",
        "formula": "I_hr = Conv3x3(F_hr) + BilinearUp(I_lr)",
        "summary": "Final 3x3 RGB convolution producing super-resolved output image.",
        "subModules": [
          "Final Conv",
          "4K Super-Res Output"
        ],
        "tensorPatterns": [
          "conv_last"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "sr_up"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.image_tokenizer_vq",
    "domainFamily": "vision",
    "title": "Discrete Visual Codebook Tokenizer (VQGAN / Chameleon / Emu3)",
    "priority": "P3",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.vq_latent"
    ],
    "trainingObjectives": [
      "objective.reconstruction"
    ],
    "modelTypes": [
      "imagegpt",
      "chameleon_vqgan",
      "emu3_vqgan",
      "janus_vqgan",
      "glm_image_vqmodel",
      "flava_image_codebook"
    ],
    "architectures": [
      "ChameleonVQVAE",
      "Emu3VQVAE",
      "ImageGPTForCausalImageModeling"
    ],
    "configKeys": [
      "num_quantizers",
      "quant_conv"
    ],
    "tensorPatterns": [
      "quantize\\.embedding",
      "codebook",
      "vq_vae"
    ],
    "pipelineTags": [
      "image-to-image"
    ],
    "repoKeywords": [
      "vqgan",
      "vqvae",
      "imagegpt",
      "emu3-vq"
    ],
    "stages": [
      {
        "id": "vq_stem",
        "label": "RGB Image Normalization & ConvIn Stem",
        "badge": "CONV IN",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, 128, H, W]",
        "formula": "h_0 = Conv2d_3x3(Norm(I_rgb))",
        "summary": "Normalizes RGB image tensors and lifts channels into spatial convolutional features.",
        "subModules": [
          "Pixel Norm",
          "ConvIn 3x3 Feature Stem",
          "Pre-Down ResBlock"
        ],
        "tensorPatterns": [
          "encoder\\.conv_in"
        ],
        "previewKind": "embed",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "vq_in",
        "label": "Spatial Conv Encoder Pyramid",
        "badge": "VQ ENC",
        "opKind": "conv",
        "componentKind": "vae_encoder",
        "shapeExpr": "[B, D_cb, H/16, W/16]",
        "formula": "z_e = EncoderResBlocks(I)",
        "summary": "Downsamples image spatially across convolutional residual and self-attention blocks.",
        "subModules": [
          "Downsample ResBlocks",
          "Bottleneck Attn",
          "Pre-Quant Conv"
        ],
        "tensorPatterns": [
          "encoder"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "vq_stem"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "vq_cb",
        "label": "Vector Quantized Nearest-Centroid Codebook Lookup",
        "badge": "VQ CODEBOOK",
        "opKind": "latent",
        "componentKind": "rvq_codebook",
        "shapeExpr": "[B, H/16, W/16] (discrete IDs)",
        "formula": "k = argmin_j ||z_e - E_j||_2; z_q = StopGrad(E_k)",
        "summary": "Replaces every continuous spatial vector with its nearest discrete codebook entry ID for discrete autoregressive or masked synthesis.",
        "subModules": [
          "L2 Nearest Centroid Lookup",
          "Discrete Index Sequence",
          "Straight-Through Latent Pass"
        ],
        "tensorPatterns": [
          "quantize",
          "codebook"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "vq_in"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "vq_dec",
        "label": "Symmetric VQ-GAN / PatchGAN Decoder",
        "badge": "VQ DECODER",
        "opKind": "renderer",
        "componentKind": "vae_decoder",
        "shapeExpr": "[B, 3, H, W]",
        "formula": "I_hat = VQDecoder(z_q)",
        "summary": "Reconstructs perceptual RGB images cleanly from discrete token grid IDs.",
        "subModules": [
          "Post-Quant Conv",
          "Upsample Decoder Pyramid",
          "ConvOut RGB"
        ],
        "tensorPatterns": [
          "decoder"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "vq_cb"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.in_context_segmentation",
    "domainFamily": "vision",
    "title": "In-Context Visual Prompt Segmentation (SegGPT)",
    "priority": "P3",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.masked_reconstruction"
    ],
    "taskHeads": [
      "head.instance_segmentation"
    ],
    "modelTypes": [
      "seggpt"
    ],
    "architectures": [
      "SegGptForImageSegmentation",
      "SegGptModel"
    ],
    "tensorPatterns": [
      "seggpt\\.encoder",
      "decoder",
      "segment_token"
    ],
    "pipelineTags": [
      "image-segmentation"
    ],
    "repoKeywords": [
      "seggpt"
    ],
    "stages": [
      {
        "id": "sg_in",
        "label": "Visual Prompt (Image + Mask Pair) + Target Embed",
        "badge": "PROMPT PAIR",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, 2*N_p, D_enc]",
        "formula": "X_pair = PatchEmbed(PromptImg) + MaskEmbed(PromptMask) + TargetPatch(I_tgt)",
        "summary": "Embeds example visual prompt pairs alongside masked target query regions inside a unified visual grid.",
        "subModules": [
          "Prompt Image+Mask Fuse",
          "Target Image Patchify",
          "Task Indicator Tokens"
        ],
        "tensorPatterns": [
          "embeddings"
        ],
        "previewKind": "bidirectional",
        "visualKind": "patchify",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "sg_vit",
        "label": "Joint Masked In-Context ViT Encoder",
        "badge": "IN-CONTEXT VIT",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, 2*N_p, D_enc]",
        "formula": "H = BidirViT(Concat(PromptPair, TargetQuery))",
        "summary": "Target image patches attend directly to annotated prompt-image & prompt-mask patches to infer the task.",
        "subModules": [
          "Joint Image-Mask Self-Attn",
          "Bidirectional ViT Stack"
        ],
        "tensorPatterns": [
          "blocks"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 24,
        "edgesFrom": [
          "sg_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "sg_dec",
        "label": "Spatial Context Aggregation & Prediction Decoder",
        "badge": "MASK DECODE",
        "opKind": "conv",
        "componentKind": "vae_decoder",
        "shapeExpr": "[B, C_dec, H, W]",
        "formula": "F_out = UpsampleConvHead(Reshape2D(H_tgt))",
        "summary": "Reshapes target patch tokens back to dense 2D mask space.",
        "subModules": [
          "Patch-to-2D Unflatten",
          "Conv Mask Refine"
        ],
        "tensorPatterns": [
          "decoder"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 3,
        "edgesFrom": [
          "sg_vit"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "sg_head",
        "label": "In-Context Task Coloring / RGB Mask Head",
        "badge": "SEGMENT OUT",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, 3, H, W]",
        "formula": "M_hat = ConvOut(F_out)",
        "summary": "Outputs colorized segmentation / keypoint / depth map matching the demonstration prompt.",
        "subModules": [
          "Final Conv",
          "Rendered Task Mask"
        ],
        "tensorPatterns": [
          "pred"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "sg_dec"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.diffusion_prior_cascade_unclip",
    "domainFamily": "vision",
    "title": "Prior Cascade & unCLIP Diffusion (Kandinsky 2/3 / Wuerstchen)",
    "priority": "P4",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.diffusion_score"
    ],
    "trainingObjectives": [
      "objective.reconstruction"
    ],
    "modelTypes": [
      "kandinsky_prior",
      "kandinsky3",
      "unclip",
      "wuerstchen_prior"
    ],
    "diffusersClasses": [
      "PriorTransformer",
      "Kandinsky3UNet",
      "T5FilmDecoder",
      "KandinskyV22Pipeline",
      "Kandinsky3Pipeline",
      "StableCascadeDecoderPipeline",
      "WuerstchenDecoderPipeline"
    ],
    "configKeys": [
      "clip_embedding_dim",
      "num_time_steps_embeddings"
    ],
    "tensorPatterns": [
      "clip_std",
      "prd_embedding",
      "prior"
    ],
    "pipelineTags": [
      "text-to-image"
    ],
    "repoKeywords": [
      "kandinsky-prior",
      "kandinsky-3",
      "unclip",
      "wuerstchen"
    ],
    "stages": [
      {
        "id": "unclip_txt",
        "label": "CLIP Text Prompt Encoder & Token Projection",
        "badge": "CLIP TEXT",
        "opKind": "embed",
        "componentKind": "clip_text_encoder",
        "shapeExpr": "[B, N_ctx + 1, D_prior]",
        "formula": "c_txt = CLIP_Text(prompt)",
        "summary": "Encodes input text tokens into the shared CLIP text-image latent manifold.",
        "subModules": [
          "CLIP Tokenize",
          "Causal Text Attn",
          "Pooled Embedding"
        ],
        "tensorPatterns": [
          "text_encoder"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 12,
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "unclip_time",
        "label": "Diffusion Timestep Schedule Conditioning",
        "badge": "TIMESTEP",
        "opKind": "embed",
        "componentKind": "timestep_schedule",
        "shapeExpr": "[B, D_prior]",
        "formula": "t_emb = MLP(Sinusoid(t))",
        "summary": "Supplies diffusion denoising step conditioning for both prior and cascade stages.",
        "subModules": [
          "Timestep Sinusoid",
          "Time Projection MLP"
        ],
        "tensorPatterns": [
          "time_embed"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "unclip_dec",
        "label": "Diffusion Prior Transformer (Text -> CLIP Image Embed)",
        "badge": "PRIOR DIFF",
        "opKind": "cross_attention",
        "componentKind": "dit_block",
        "shapeExpr": "[B, D_clip_img]",
        "formula": "z_img_0 = Denoise_Prior(z_img_t, c_txt, t_emb)",
        "summary": "Iteratively generates target CLIP image embeddings conditioned solely on text prompt embeddings.",
        "subModules": [
          "Noisy CLIP Token Prep",
          "AdaLN Prior Attn",
          "Diffusion Prior Loop"
        ],
        "tensorPatterns": [
          "prior"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "unclip_txt",
          "unclip_time"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "unclip_vae",
        "label": "Image-Conditioned Decoder U-Net & Upsampler",
        "badge": "IMAGE DECODER",
        "opKind": "renderer",
        "componentKind": "unet_up",
        "shapeExpr": "[B, 3, H, W]",
        "formula": "I_hat = DecUNet(z_t, z_img_0, c_txt)",
        "summary": "Decodes generated CLIP image embedding back to crisp pixels via cascaded low-to-high-res diffusion U-Nets.",
        "subModules": [
          "Skip Condition Inject",
          "Up-Block Cross-Attn",
          "Denoising + SuperRes Out"
        ],
        "tensorPatterns": [
          "decoder",
          "upsampler"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "unclip_dec"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.diffusion_masked_token_generator",
    "domainFamily": "vision",
    "title": "Masked Discrete VQ Token Image Generator (aMUSEd / MaskGIT / UniDiffuser)",
    "priority": "P4",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.discrete_diffusion",
      "generative.vq_latent"
    ],
    "trainingObjectives": [
      "objective.masked_token_prediction"
    ],
    "modelTypes": [
      "amused",
      "maskgit",
      "unidiffuser"
    ],
    "diffusersClasses": [
      "UVit2DModel",
      "UniDiffuserModel"
    ],
    "configKeys": [
      "micro_cond_encode_dim"
    ],
    "tensorPatterns": [
      "uvit",
      "embed_tokens",
      "mlm_layer"
    ],
    "pipelineTags": [
      "text-to-image"
    ],
    "repoKeywords": [
      "amused",
      "maskgit",
      "unidiffuser"
    ],
    "stages": [
      {
        "id": "maskgen_in",
        "label": "CLIP Text Conditioning & Masked VQ Grid",
        "badge": "MASKED VQ GRID",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, N_vq, D_enc]",
        "formula": "X_0 = VQEmbed(y_masked) + CLIP_Proj(c_txt)",
        "summary": "Combines masked discrete VQ image tokens (MaskGIT / aMUSEd) with text prompt embeddings.",
        "subModules": [
          "VQ Grid Embed",
          "[MASK] Tokens Init",
          "Cosine Step Pos Bias"
        ],
        "tensorPatterns": [
          "transformer\\.wte",
          "embed"
        ],
        "previewKind": "bidirectional",
        "visualKind": "patchify",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "maskgen_time",
        "label": "Cosine Unmasking Schedule Ratio Conditioning",
        "badge": "COSINE SCHED",
        "opKind": "embed",
        "componentKind": "timestep_schedule",
        "shapeExpr": "[B, D_enc]",
        "formula": "mask_ratio = cos(pi/2 * t/T)",
        "summary": "Governs how many confident discrete tokens solidify per generation step.",
        "subModules": [
          "Cosine Fraction Schedule",
          "Conditioning Bias"
        ],
        "tensorPatterns": [
          "cond"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "maskgen_in"
        ],
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "maskgen_uvit",
        "label": "Bidirectional U-ViT with Long Skip Connections",
        "badge": "BIDIR U-VIT",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_vq, D_enc]",
        "formula": "H = U_ViT_LongSkips(X_t, cond=c_txt)",
        "summary": "Attends bidirectionally across the whole discrete token grid with U-Net-like long skip connections across transformer depth.",
        "subModules": [
          "Pre-Norm",
          "Bidirectional QKV",
          "Long-Skip ViT Stack"
        ],
        "tensorPatterns": [
          "encoder",
          "transformer_blocks"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 22,
        "edgesFrom": [
          "maskgen_time"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "maskgen_head",
        "label": "Confidence Unmasking + VQGAN Decoder Synthesis",
        "badge": "UNMASK + VQGAN",
        "opKind": "renderer",
        "componentKind": "vae_decoder",
        "shapeExpr": "[B, 3, H, W]",
        "formula": "y_0 = KeepTopConf_T(Softmax(W_cb * H)); I = VQDec(y_0)",
        "summary": "Predicts missing VQ token IDs in ~8-12 cosine-scheduled iterations then decodes RGB pixels via VQGAN.",
        "subModules": [
          "Codebook Logits Sample",
          "Cosine Unmask Sweep",
          "VQGAN Pixel Decode"
        ],
        "tensorPatterns": [
          "lm_head",
          "vqvae"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "maskgen_uvit"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.diffusion_consistency_distilled",
    "domainFamily": "vision",
    "title": "Few-Step Consistency & Trajectory Distilled Diffusion (LCM / Turbo / MeanFlow)",
    "priority": "P4",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.consistency",
      "generative.adversarial_distillation"
    ],
    "trainingObjectives": [
      "objective.reconstruction"
    ],
    "modelTypes": [
      "lcm",
      "sdxl_turbo",
      "dmd2",
      "meanflow"
    ],
    "diffusersClasses": [
      "ConsistencyModelPipeline",
      "LCMScheduler",
      "UNet2DConditionGuidedModel"
    ],
    "configKeys": [
      "time_cond_proj_dim"
    ],
    "tensorPatterns": [
      "time_cond_proj",
      "consistency",
      "dmd"
    ],
    "pipelineTags": [
      "text-to-image"
    ],
    "repoKeywords": [
      "lcm",
      "sdxl-turbo",
      "dmd2",
      "consistency",
      "meanflow",
      "hyper-sd",
      "sdxl-lightning"
    ],
    "stages": [
      {
        "id": "cons_txt",
        "label": "Distilled Text Prompt & Guidance Scale Cond",
        "badge": "PROMPT + W",
        "opKind": "embed",
        "componentKind": "clip_text_encoder",
        "shapeExpr": "[B, N_ctx, D]",
        "formula": "c_txt = CLIP(prompt); w_emb = Sinusoid(w_cfg)",
        "summary": "Embeds text prompt alongside target CFG guidance scale w directly inside the student network.",
        "subModules": [
          "CLIP Text Encode",
          "CFG Scale Embedding"
        ],
        "tensorPatterns": [
          "text_encoder"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 12,
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "cons_time",
        "label": "Consistency Schedule (t, s -> 0 Origin Jump)",
        "badge": "STEP SCHEDULE",
        "opKind": "embed",
        "componentKind": "timestep_schedule",
        "shapeExpr": "[B, D_t]",
        "formula": "c_skip(t), c_out(t) = BoundaryConditions(t, sigma_data)",
        "summary": "Computes boundary-condition skip & output scaling coefficients enforcing self-consistency f(x_t, t) = x_0 across all t.",
        "subModules": [
          "Boundary Skip c_skip",
          "Consistency Step MLP"
        ],
        "tensorPatterns": [
          "time_embedding"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "cons_stu",
        "label": "1-to-4 Step Distilled UNet/DiT Student Backbone",
        "badge": "CONSISTENCY NET",
        "opKind": "conv",
        "componentKind": "unet_down",
        "shapeExpr": "[B, C_lat, H/8, W/8]",
        "formula": "f_theta(z_t, t, w) = c_skip(t)*z_t + c_out(t)*F_theta(z_t, t, c, w)",
        "summary": "Maps noisy latents straight to clean latent origin x_0 in just 1 to 4 forward passes via distilled trajectory jump.",
        "subModules": [
          "Latent Input Stem",
          "Timestep+CFG ResBlocks",
          "Spatial Cross-Attn"
        ],
        "tensorPatterns": [
          "unet",
          "transformer"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "cons_txt",
          "cons_time"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "cons_out",
        "label": "KL-VAE One-Shot Pixel Decoder",
        "badge": "VAE DECODE",
        "opKind": "renderer",
        "componentKind": "vae_decoder",
        "shapeExpr": "[B, 3, H, W]",
        "formula": "I_hat = VAE_Dec(f_theta(z_t, t))",
        "summary": "Immediately decodes few-step consistency latents back to crisp RGB pixels.",
        "subModules": [
          "Post-Quant Conv",
          "VAE Up Pyramid",
          "RGB Pixel Synthesis"
        ],
        "tensorPatterns": [
          "vae"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "cons_stu"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.diffusion_latent_upsampler_refiner",
    "domainFamily": "vision",
    "title": "Cascaded Latent Upsampler & Img2Img Refiner (SDXL Refiner / LTX-Upsampler)",
    "priority": "P4",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.diffusion_score",
      "generative.flow_matching"
    ],
    "trainingObjectives": [
      "objective.reconstruction"
    ],
    "modelTypes": [
      "sdxl_refiner",
      "ltx_latent_upsampler",
      "kandinsky6_sr"
    ],
    "diffusersClasses": [
      "LTXLatentUpsamplerModel",
      "LTX2LatentUpsamplerModel",
      "Kandinsky6SRTransformer3DModel"
    ],
    "configKeys": [
      "upsample_factor",
      "addition_embed_type_num_heads"
    ],
    "tensorPatterns": [
      "upsampler",
      "spatial_upsample",
      "refiner"
    ],
    "pipelineTags": [
      "image-to-image",
      "video-to-video"
    ],
    "repoKeywords": [
      "refiner",
      "upsampler",
      "upscaler"
    ],
    "stages": [
      {
        "id": "ref_in",
        "label": "Base Clean Latent + Aesthetic Micro-Conditioning",
        "badge": "LATENT REF IN",
        "opKind": "conv",
        "componentKind": "unet_down",
        "shapeExpr": "[B, C_lat, H_lat, W_lat]",
        "formula": "z_up = BilinearOrConvUp(z_base)",
        "summary": "Accepts base latent or low-res generated latent alongside high-res target size/aesthetic scores.",
        "subModules": [
          "Latent Scale Up",
          "Noise Re-Injection",
          "Micro-Cond MLP"
        ],
        "tensorPatterns": [
          "conv_in",
          "add_embedding"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "ref_time",
        "label": "Low-Sigma Refinement Schedule (t_start = 0.2 -> 0)",
        "badge": "REFINE SCHED",
        "opKind": "embed",
        "componentKind": "timestep_schedule",
        "shapeExpr": "[B, D_t]",
        "formula": "t_refine in [0, 0.25*T]",
        "summary": "Restricts denoising solely to fine-frequency polish timesteps so base layout remains intact.",
        "subModules": [
          "Polish Step Sinusoid",
          "Time Projection"
        ],
        "tensorPatterns": [
          "time_embedding"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "ref_in"
        ],
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "ref_net",
        "label": "Detail-Polishing Residual & 3D Latent Upsampler",
        "badge": "REFINE BACKBONE",
        "opKind": "conv",
        "componentKind": "unet_up",
        "shapeExpr": "[B, C_lat, H_hi, W_hi]",
        "formula": "z_clean = RefineStep_K(z_up, c_txt, t_refine)",
        "summary": "Refines fine facial details, crisp hair/fabric textures, and sharp spatial boundaries.",
        "subModules": [
          "Skip ResBlocks",
          "High-Res Spatial Attn",
          "SDEdit Detail Polish"
        ],
        "tensorPatterns": [
          "down_blocks",
          "up_blocks"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "ref_time"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "ref_out",
        "label": "High-Res KL-VAE Pixel Synthesis",
        "badge": "VAE DECODE",
        "opKind": "renderer",
        "componentKind": "vae_decoder",
        "shapeExpr": "[B, 3, H_hi, W_hi]",
        "formula": "I_hi = VAE_Dec(z_clean)",
        "summary": "Decodes sharpened refined latents to ultra-clean pixel output.",
        "subModules": [
          "Post-Quant Unscale",
          "Symmetric Up-Blocks",
          "ConvOut RGB"
        ],
        "tensorPatterns": [
          "vae"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "ref_net"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.perceiver_latent",
    "domainFamily": "vision",
    "title": "Latent Cross-Attention Perceiver (Perceiver / Perceiver IO)",
    "priority": "P6",
    "status": "declarative_preview",
    "taskHeads": [
      "head.sequence_classification",
      "head.optical_flow"
    ],
    "modelTypes": [
      "perceiver"
    ],
    "architectures": [
      "PerceiverForImageClassificationLearned",
      "PerceiverForImageClassificationFourier",
      "PerceiverForOpticalFlow",
      "PerceiverModel"
    ],
    "configKeys": [
      "num_latents",
      "d_latents"
    ],
    "tensorPatterns": [
      "perceiver\\.encoder\\.cross_attention",
      "latent_embeddings",
      "self_attends"
    ],
    "pipelineTags": [
      "image-classification"
    ],
    "repoKeywords": [
      "perceiver",
      "perceiver-io"
    ],
    "stages": [
      {
        "id": "perc_in",
        "label": "Modality-Agnostic Byte/Pixel + Fourier Coord Stem",
        "badge": "ANY-MOD INPUT",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, M_flat, D_in]",
        "formula": "X_in = Concat(RawInput, FourierPosEnc(coords))",
        "summary": "Flattens pixels, audio frames, point clouds, or text bytes with Fourier positional encodings into a huge M-element byte array.",
        "subModules": [
          "Modality Flatten",
          "Multiband Fourier Coords"
        ],
        "tensorPatterns": [
          "input_preprocessor"
        ],
        "previewKind": "bidirectional",
        "visualKind": "patchify",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "perc_lat",
        "label": "Fixed Learned Latent Array Read-In Cross-Attention",
        "badge": "LATENT BOTTLENECK",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, N_lat, D_lat]",
        "formula": "Z_0 = CrossAttn(Q = L_learned[N_lat], K = X_in, V = X_in)",
        "summary": "Compresses huge arbitrary-size inputs (e.g., 50k+ pixels) cleanly into a tiny fixed N_lat (256-512) latent array.",
        "subModules": [
          "Learned Latent Query Init",
          "Input->Latent Cross-Attn",
          "Bottle-Neck Residual"
        ],
        "tensorPatterns": [
          "latents",
          "cross_attention"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "perc_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "perc_proc",
        "label": "Deep Weight-Shared Latent Self-Attention Process",
        "badge": "LATENT PROCESS",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_lat, D_lat]",
        "formula": "Z_L = SelfAttnTransformer_shared^L(Z_0)",
        "summary": "Runs deep Transformer stacks exclusively inside compact N_lat space at linear cost with respect to original input length.",
        "subModules": [
          "Latent Norm",
          "Weight-Shared Latent MHSA",
          "Latent GELU FFN"
        ],
        "tensorPatterns": [
          "encoder\\.layers"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_self_attends_per_block",
        "defaultRepeatCount": 24,
        "edgesFrom": [
          "perc_lat"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "perc_out",
        "label": "Output-Query Cross-Attention Decode",
        "badge": "OUTPUT QUERY",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_out, D_out]",
        "formula": "Y = CrossAttn(Q_output_task, K = Z_L, V = Z_L)",
        "summary": "Reads task outputs (classes, optical flow vectors, bounding masks, masked values) back via task-specific query vectors.",
        "subModules": [
          "Task Output Queries",
          "Latent-to-Task CrossAttn",
          "Task Prediction Out"
        ],
        "tensorPatterns": [
          "decoder"
        ],
        "previewKind": "cross_attention",
        "edgesFrom": [
          "perc_proc"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.mlp_mixer",
    "domainFamily": "vision",
    "title": "All-MLP Token+Channel Mixer Vision (MLP-Mixer / ResMLP / gMLP-Vision)",
    "priority": "P6",
    "status": "declarative_preview",
    "taskHeads": [
      "head.sequence_classification"
    ],
    "modelTypes": [
      "mlp_mixer",
      "resmlp"
    ],
    "architectures": [
      "MLPMixerForImageClassification",
      "ResMLPModel"
    ],
    "tensorPatterns": [
      "token_mixing",
      "channel_mixing",
      "affine_layers"
    ],
    "pipelineTags": [
      "image-classification"
    ],
    "repoKeywords": [
      "mlp-mixer",
      "resmlp"
    ],
    "stages": [
      {
        "id": "mmix_in",
        "label": "Isotropic Per-Patch Linear Projection",
        "badge": "PATCH EMBED",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, S_patches, C]",
        "formula": "X_0 = Conv2d_{P x P, s=P}(I)",
        "summary": "Projects non-overlapping P x P RGB patches into channel dimension C without positional embeddings.",
        "subModules": [
          "Patch Conv2d Flatten",
          "Pre-Mix LayerNorm"
        ],
        "tensorPatterns": [
          "stem"
        ],
        "previewKind": "bidirectional",
        "visualKind": "patchify",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "mmix_tok",
        "label": "Cross-Patch Spatial Token-Mixing MLP (X^T)",
        "badge": "TOKEN MIX MLP",
        "opKind": "mlp",
        "componentKind": "attention_block",
        "shapeExpr": "[B, S_patches, C]",
        "formula": "U = X + (W_2 * GELU(W_1 * LayerNorm(X)^T))^T",
        "summary": "Transposes [S, C] -> [C, S] and mixes information across all spatial patch locations using a 2-layer MLP instead of attention.",
        "subModules": [
          "Matrix Transpose [C, S]",
          "Token-Mix GELU MLP",
          "Transpose Back & Skip Add"
        ],
        "tensorPatterns": [
          "token_mixing"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "mmix_in"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "mmix_ch",
        "label": "Per-Patch Feature Channel-Mixing MLP",
        "badge": "CHANNEL MIX",
        "opKind": "mlp",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, S_patches, C]",
        "formula": "Y = U + W_4 * GELU(W_3 * LayerNorm(U))",
        "summary": "Mixes channels independently at each patch coordinate across deep isotropic mixer layers.",
        "subModules": [
          "Pre-Channel LayerNorm",
          "Channel Expansion MLP",
          "Residual Add"
        ],
        "tensorPatterns": [
          "channel_mixing"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "mmix_tok"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "mmix_head",
        "label": "Global Mean Patch Pooling & Classifier",
        "badge": "MEAN POOL + FC",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_classes]",
        "formula": "logits = Classifier(Mean_S(LayerNorm(Y)))",
        "summary": "Mean-pools all patch vectors into an image classification score.",
        "subModules": [
          "Post-Norm",
          "Global Patch Mean",
          "Linear Head"
        ],
        "tensorPatterns": [
          "head"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "mmix_ch"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.neural_image_compression",
    "domainFamily": "vision",
    "title": "Learned Hyperprior Rate-Distortion Compression (Balle / Cheng2020 / ELIC)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.vae"
    ],
    "trainingObjectives": [
      "objective.reconstruction"
    ],
    "modelTypes": [
      "balle_hyperprior",
      "cheng2020",
      "elic"
    ],
    "architectures": [
      "CompressionAutoencoderModel",
      "ELICCompressionModel"
    ],
    "tensorPatterns": [
      "g_a",
      "g_s",
      "h_a",
      "h_s",
      "entropy_bottleneck",
      "gaussian_conditional"
    ],
    "pipelineTags": [
      "image-to-image"
    ],
    "repoKeywords": [
      "compressai",
      "hyperprior",
      "elic",
      "neural-compression"
    ],
    "stages": [
      {
        "id": "nic_ga",
        "label": "Analysis Conv/GDN Transform (g_a)",
        "badge": "ANALYSIS g_a",
        "opKind": "conv",
        "componentKind": "vae_encoder",
        "shapeExpr": "[B, M_lat, H/16, W/16]",
        "formula": "y = GDN_ResBlocks_16xDown(I)",
        "summary": "Transforms high-bit RGB images into compact spatial latent codes y via Generalized Divisive Normalization (GDN) convolutions.",
        "subModules": [
          "Strided Analysis Convs",
          "GDN Local Contrast Norm",
          "Latent Representation y"
        ],
        "tensorPatterns": [
          "g_a"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "nic_hyp",
        "label": "Hyperprior Entropy Coder (h_a / h_s)",
        "badge": "HYPERPRIOR",
        "opKind": "latent",
        "componentKind": "vae_reparam",
        "shapeExpr": "[B, M_lat, H/16, W/16] + bits",
        "formula": "z = Quant(h_a(y)); (mu, sigma) = ContextModel(h_s(z), y_causal)",
        "summary": "Estimates spatial Gaussian scales (mu, sigma) per latent coordinate using hyper-latents z to drive arithmetic entropy coding.",
        "subModules": [
          "Hyper-Analysis Downsample",
          "Quantized Hyper-Moments",
          "Autoregressive Bitrate Coder"
        ],
        "tensorPatterns": [
          "h_a",
          "h_s",
          "entropy_bottleneck"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "nic_ga"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "nic_gs",
        "label": "Symmetric Synthesis Transform Decoder (g_s)",
        "badge": "SYNTHESIS g_s",
        "opKind": "renderer",
        "componentKind": "vae_decoder",
        "shapeExpr": "[B, 3, H, W]",
        "formula": "I_hat = IGDN_UpsampleConvs(Quant(y))",
        "summary": "Reconstructs compressed bitstreams back into sharp RGB frames via Inverse-GDN transposed convolutions.",
        "subModules": [
          "Entropy Decode Unscale",
          "IGDN Upsample Pyramid",
          "Reconstructed Image"
        ],
        "tensorPatterns": [
          "g_s"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "nic_hyp"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.event_camera",
    "domainFamily": "vision",
    "title": "Neuromorphic Asynchronous Event Camera Net (RVT / Event Transformer)",
    "priority": "P6",
    "status": "declarative_preview",
    "taskHeads": [
      "head.object_detection"
    ],
    "modelTypes": [
      "event_transformer",
      "rvt_event"
    ],
    "architectures": [
      "RVTEventDetector",
      "EventTransformerModel"
    ],
    "tensorPatterns": [
      "event_voxel",
      "conv_lstm",
      "maxvit"
    ],
    "pipelineTags": [
      "object-detection"
    ],
    "repoKeywords": [
      "event-camera",
      "rvt",
      "neuromorphic"
    ],
    "stages": [
      {
        "id": "evc_in",
        "label": "Asynchronous Event Histogram / Time-Surface Stem",
        "badge": "EVENT VOXELS",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, T_bins, C_pol, H, W]",
        "formula": "E_t = EventVoxelBin(x, y, t, polarity in {+1, -1})",
        "summary": "Bins microsecond asynchronous ON/OFF brightness change events into dense spatial-temporal polarity frames.",
        "subModules": [
          "ON/OFF Polarity Accumulation",
          "Temporal Bin Embedding"
        ],
        "tensorPatterns": [
          "voxel_embed"
        ],
        "previewKind": "bidirectional",
        "visualKind": "conv_scan",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "evc_sp",
        "label": "Multi-Scale Event Spatial Attention & Conv",
        "badge": "SPATIAL ATTN",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, H_s*W_s, D_s]",
        "formula": "F_sp = MaxViT_BlockAttn(ConvStage(E_t))",
        "summary": "Extracts crisp edges and moving object boundaries from sparse microsecond event silhouettes.",
        "subModules": [
          "Event Stem Conv",
          "Block & Grid Multi-Axis Attn",
          "Pyramid Features"
        ],
        "tensorPatterns": [
          "spatial_stages"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "evc_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "evc_rvt",
        "label": "Recurrent Conv-LSTM Temporal Persistence Stack",
        "badge": "CONV-LSTM",
        "opKind": "rnn",
        "componentKind": "linear_rnn",
        "shapeExpr": "[B, H_s*W_s, D_s]",
        "formula": "h_t = ConvLSTM(F_sp, h_{t-1})",
        "summary": "Propagates object states across zero-event static pauses where stationary objects emit no new spikes.",
        "subModules": [
          "Spatial Gate Proj",
          "ConvLSTM Persistence State h_t",
          "Temporal Stack"
        ],
        "tensorPatterns": [
          "lstm"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "evc_sp"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "evc_head",
        "label": "High-Speed Frame-Free Event Detection Head",
        "badge": "DETECTION HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_boxes, 4 + C]",
        "formula": "preds = YoloX_Head(FPN(h_t))",
        "summary": "Predicts zero-motion-blur object bounding boxes and classes at sub-millisecond cadence.",
        "subModules": [
          "FPN Readout",
          "Anchor-Free Box+Class Head"
        ],
        "tensorPatterns": [
          "head"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "evc_rvt"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "vision.optical_flow_tracking",
    "domainFamily": "vision",
    "title": "4D All-Pairs Correlation + Iterative Tracker (RAFT / CoTracker / TAPIR)",
    "priority": "P6",
    "status": "declarative_preview",
    "modelTypes": [
      "cotracker",
      "tapir"
    ],
    "architectures": [
      "RAFTModel",
      "CoTrackerModel",
      "TAPIRModel"
    ],
    "tensorPatterns": [
      "fnet",
      "cnet",
      "update_block",
      "corr_pyramid"
    ],
    "pipelineTags": [
      "video-classification"
    ],
    "repoKeywords": [
      "nvidia/raft",
      "raft-",
      "cotracker",
      "tapir",
      "optical-flow",
      "point-tracking"
    ],
    "stages": [
      {
        "id": "flw_fnet",
        "label": "Shared Siamese Feature Encoder (Frame t & t+1)",
        "badge": "SIAMESE FNET",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "2x [B, 256, H/8, W/8]",
        "formula": "F_1, F_2 = SharedResNet_8x(I_t, I_{t+1})",
        "summary": "Encodes adjacent video frames into dense 1/8-scale feature maps for dense visual correspondence.",
        "subModules": [
          "Shared Frame ResNet",
          "Context Feature Encoder"
        ],
        "tensorPatterns": [
          "fnet",
          "cnet"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 6,
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "flw_corr",
        "label": "4D All-Pairs Multi-Scale Correlation Volume",
        "badge": "4D CORR VOL",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[B, H/8, W/8, K_pyr]",
        "formula": "C_{ijkl} = F_1[i,j] . F_2[k,l] / sqrt(D); Pool_MultiScale(C)",
        "summary": "Constructs all-pairs spatial dot-product similarity pyramid indexed cleanly by current flow estimate.",
        "subModules": [
          "All-Pairs Feature Matching",
          "Multi-Scale Pyramid Lookup"
        ],
        "tensorPatterns": [
          "corr"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "flw_fnet"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "flw_iter",
        "label": "Recurrent ConvGRU Iterative Flow Refiner",
        "badge": "CONVGRU REFINE",
        "opKind": "rnn",
        "componentKind": "linear_rnn",
        "shapeExpr": "[B, 2, H/8, W/8]",
        "formula": "f_{m+1} = f_m + DeltaConv(ConvGRU(h_m, [Corr(f_m), ctx, f_m]))",
        "summary": "Iteratively updates dense (dx, dy) displacement field across 12-32 recurrent ConvGRU unrolls.",
        "subModules": [
          "Corr+Flow Injection",
          "ConvGRU Displacement Update",
          "Iterative Refinement Unroll"
        ],
        "tensorPatterns": [
          "update_block"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "flw_corr"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "flw_up",
        "label": "Learned Convex 8x Mask Flow Upsampler",
        "badge": "CONVEX UP 8X",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, 2, H, W]",
        "formula": "Flow_full = ConvexWeightedSum_{3x3}(f_M)",
        "summary": "Upsamples 1/8-resolution flow cleanly to full pixel space using learned convex neighborhood masks.",
        "subModules": [
          "3x3 Convex Up Mask",
          "Dense Full-Res Flow Field"
        ],
        "tensorPatterns": [
          "upsample"
        ],
        "previewKind": "head",
        "edgesFrom": [
          "flw_iter"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  }
] as SubfamilyCatalogEntry[]
