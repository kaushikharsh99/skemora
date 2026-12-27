import type { SubfamilyCatalogEntry } from '../../../engine/domains/types'

export const SUBFAMILIES = [
  {
    "id": "medical.2d_radiology_encoder",
    "domainFamily": "medical",
    "title": "High-Res 2D Medical Imaging Classifier (CheXNet / RadImageNet)",
    "priority": "P6",
    "status": "declarative_preview",
    "taskHeads": [
      "head.sequence_classification",
      "head.embedding_pooling"
    ],
    "modelTypes": [
      "chexnet",
      "radimagenet"
    ],
    "architectures": [
      "CheXNetDenseNet",
      "RadImageNetModel"
    ],
    "tensorPatterns": [
      "densenet",
      "rad_backbone",
      "finding_head"
    ],
    "pipelineTags": [
      "image-classification"
    ],
    "repoKeywords": [
      "chexnet",
      "radimagenet",
      "chest-xray",
      "fundus"
    ],
    "stages": [
      {
        "id": "m2d_in",
        "label": "16-Bit High-Dynamic-Range Windowing & High-Res Chest/Mammo Stem",
        "badge": "DICOM WINDOW STEM",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, D, H/4, W/4]",
        "formula": "F_0 = ConvStem(MultiWindowNormalize(DICOM_Xray))",
        "summary": "Preserves subtle micro-calcification and pneumothorax edges cleanly across full 12-16 bit DICOM dynamic range.",
        "subModules": [
          "DICOM Windowing Clips",
          "Fine-Resolution Stem",
          "2D Spatial Preserve"
        ],
        "tensorPatterns": [
          "stem",
          "conv1"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "m2d_bb",
        "label": "Multi-Scale ConvNeXt / Swin / DenseNet Radiology Backbone Stack",
        "badge": "RADIOLOGY BACKBONE",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, C_out, H/32, W/32]",
        "formula": "F_L = Stage4_Backbone(F_0) [DenseNet-121 / ConvNeXt / EVA-X]",
        "summary": "Builds localized lesion features and anatomical lung/bone context preserving sharp spatial lesion coordinates.",
        "subModules": [
          "4-Stage Feature Pyramid",
          "Dense / Inverted Residual",
          "Fine Lesion Sensitivity"
        ],
        "tensorPatterns": [
          "features",
          "stages"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "m2d_in"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "m2d_attn",
        "label": "Grad-CAM Compatible Spatial Attention & Anatomical Focus Pool",
        "badge": "LESION FOCUS ATTN",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, C_out]",
        "formula": "z_img = Sum_{h,w} SpatialAttn(F_L) * F_L[h,w] [Localizable Heatmaps]",
        "summary": "Highlights focal pathological abnormalities cleanly via interpretable spatial attention maps without losing small nodule signals.",
        "subModules": [
          "Spatial Lesion Attention",
          "Interpretable Saliency Map",
          "Weighted Global Pool"
        ],
        "tensorPatterns": [
          "attn_pool"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "m2d_bb"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "m2d_head",
        "label": "Multi-Label CheXpert Pathology + Bounding-Box Heatmap Head",
        "badge": "PATHOLOGY DIAG HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, 14_pathologies]",
        "formula": "p_disease = Sigmoid(Linear(z_img)) [Independent comorbidity probabilities]",
        "summary": "Scores independent clinical probabilities across pathologies (effusion, nodule, cardiomegaly) plus radiologist localization heatmaps.",
        "subModules": [
          "Multi-Label Sigmoid",
          "Calibration Temperature",
          "Clinician Saliency Export"
        ],
        "tensorPatterns": [
          "classifier"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "m2d_attn"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "medical.3d_volume_encoder",
    "domainFamily": "medical",
    "title": "Anisotropic 3D Volumetric CT/MRI Encoder (3D ResNet / Med3D)",
    "priority": "P6",
    "status": "declarative_preview",
    "taskHeads": [
      "head.embedding_pooling",
      "head.sequence_classification"
    ],
    "modelTypes": [
      "resnet3d_med",
      "unetr_enc"
    ],
    "architectures": [
      "ResNet3DMedicalModel",
      "Med3DEncoder"
    ],
    "tensorPatterns": [
      "conv3d",
      "layer1\\.0\\.conv1",
      "vit3d"
    ],
    "pipelineTags": [
      "feature-extraction"
    ],
    "repoKeywords": [
      "med3d",
      "3d-resnet",
      "ct-mri"
    ],
    "stages": [
      {
        "id": "m3d_in",
        "label": "Isotropic Voxel Spacing Resample + 3D Hounsfield (HU) Patch Stem",
        "badge": "3D HU VOXEL STEM",
        "opKind": "spatial",
        "componentKind": "spatial_3d",
        "shapeExpr": "[B, C, D/2, H/2, W/2]",
        "formula": "V_0 = Conv3d_k3(ClipHU_Normalize(CT_or_MRI_Volume))",
        "summary": "Resamples anisotropic clinical CT/MRI volumes to uniform physical millimeter spacing and normalizes Hounsfield Units across bone/lung/soft tissue.",
        "subModules": [
          "Physical Spacing Resample",
          "Multi-Window HU Norm",
          "3D Strided Conv Stem"
        ],
        "tensorPatterns": [
          "conv_in",
          "patch_embed"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "width D_enc"
      },
      {
        "id": "m3d_res",
        "label": "True 3D Volumetric Residual / Inflated Axial-Coronal-Sagittal Stack",
        "badge": "3D RESNET / VIT",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, D_feat, D/16, H/16, W/16]",
        "formula": "V_L = ResBlock3D_or_3DViT(V_0) [3x3x3 Spatial-Slice Continuity]",
        "summary": "Extracts contiguous 3D organ morphology, vascular branching, and tumor volume context across adjacent axial slices simultaneously.",
        "subModules": [
          "3x3x3 Volumetric Convs",
          "Instance/GroupNorm 3D",
          "Slice-to-Slice Continuity"
        ],
        "tensorPatterns": [
          "layer1",
          "layer2",
          "layer3",
          "blocks"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "m3d_in"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "m3d_pool",
        "label": "Cross-Slice Volumetric Attention Aggregation",
        "badge": "VOLUMETRIC POOL",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, D_feat]",
        "formula": "z_vol = AttnPool_3D(V_L)",
        "summary": "Aggregates 3D voxel grids across full body scans cleanly so focal findings inside large organs stand out strongly.",
        "subModules": [
          "3D Slice Self-Attn",
          "Volume Feature Pool",
          "Anatomical Context Norm"
        ],
        "tensorPatterns": [
          "attn_pool"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "m3d_res"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "m3d_head",
        "label": "3D Volumetric Disease Grading, Survival & Biomarker Head",
        "badge": "3D CLINICAL HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_out]",
        "formula": "y_hat = Classifier_3D(z_vol)",
        "summary": "Outputs volumetric staging, nodule malignancy risk, and automated radiology triage prioritization.",
        "subModules": [
          "Clinical Linear Proj",
          "Risk Probability Out",
          "DICOM Worklist Triage"
        ],
        "tensorPatterns": [
          "fc",
          "head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "m3d_pool"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "medical.medical_segmentation",
    "domainFamily": "medical",
    "title": "Volumetric Skip U-Net & 3D SwinUNETR Segmentation (nnU-Net / SwinUNETR / UNETR)",
    "priority": "P6",
    "status": "declarative_preview",
    "taskHeads": [
      "head.semantic_segmentation"
    ],
    "modelTypes": [
      "unetr",
      "swinunetr",
      "nnunet",
      "vnet"
    ],
    "architectures": [
      "SwinUNETRModel",
      "UNETRModel",
      "NnUNetModel"
    ],
    "configKeys": [
      "voxel_spacing",
      "spatial_dims"
    ],
    "tensorPatterns": [
      "swinViT",
      "encoder1",
      "decoder5",
      "out\\.conv"
    ],
    "pipelineTags": [
      "image-segmentation"
    ],
    "repoKeywords": [
      "swinunetr",
      "unetr",
      "nnunet",
      "monai",
      "biomedparse"
    ],
    "stages": [
      {
        "id": "med_in",
        "label": "Anisotropic Self-Configuring Medical Spacing Stem (nnU-Net)",
        "badge": "NNUNET SPACING STEM",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, C, D, H, W]",
        "formula": "F_0 = InstanceNorm_LeakyReLU(Conv3D_Stem(Scan))",
        "summary": "Applies self-configured patch topology and InstanceNorm stabilizing per-patient MRI intensity shifts.",
        "subModules": [
          "Spacing-Aware Kernel",
          "Per-Scan InstanceNorm",
          "Multi-Modal MRI Pack"
        ],
        "tensorPatterns": [
          "conv_blocks_context\\.0"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "med_enc",
        "label": "Multi-Scale 3D U-Net / SwinUNETR Hierarchical Encoder Pyramid",
        "badge": "3D U-NET / SWIN ENC",
        "opKind": "conv",
        "componentKind": "unet_down",
        "shapeExpr": "[B, D_bot, d, h, w]",
        "formula": "S_1..S_5, B = 3D_Encoder_Downsample(F_0) [Preserves full skip taps]",
        "summary": "Extracts high-resolution anatomical boundaries and global organ relationships across 5 progressive downsampling resolutions.",
        "subModules": [
          "3D Downsample Convs",
          "Optional 3D Swin Bottleneck",
          "5-Scale Skip Capture"
        ],
        "tensorPatterns": [
          "conv_blocks_context",
          "swinViT"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_stages",
        "defaultRepeatCount": 5,
        "edgesFrom": [
          "med_in"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc",
        "subSteps": [
          {
            "id": "med_conv3d",
            "label": "Volumetric Conv / ViT Blocks",
            "badge": "CONV3D",
            "formula": "h = Conv3d(GN(h))",
            "shapeExpr": "[B, C_base..C_max, D, H, W]",
            "summary": "Extracts multi-scale 3D anatomical context from CT/MRI volumes."
          },
          {
            "id": "med_skip",
            "label": "Multi-Scale Skip Bridge",
            "badge": "SKIP",
            "formula": "f_skip = Save(h_level)",
            "shapeExpr": "[B, C_l, D/s, H/s, W/s]",
            "summary": "Preserves fine organ boundaries for decoder fusion."
          }
        ]
      },
      {
        "id": "med_dec",
        "label": "Deeply Supervised Multi-Resolution 3D Skip Localization Decoder",
        "badge": "DEEP SUP U-NET DEC",
        "opKind": "conv",
        "componentKind": "unet_up",
        "shapeExpr": "[B, C_dec, D, H, W]",
        "formula": "U_k = Conv3D([ConvTranspose(U_{k+1}), S_k]) [+ DeepSupAuxHeads]",
        "summary": "Combines coarse anatomical localization with pixel-crisp fine skip edges and attaches auxiliary deep-supervision heads at multiple scales.",
        "subModules": [
          "Multi-Scale Skip Merge",
          "3D Transpose Upsample",
          "Auxiliary Scale Loss"
        ],
        "tensorPatterns": [
          "conv_blocks_localization",
          "decoder"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 5,
        "edgesFrom": [
          "med_enc"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "med_head",
        "label": "Multi-Organ Voxelwise Dice + Cross-Entropy Mask Head",
        "badge": "3D ORGAN MASK HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_organs, D, H, W]",
        "formula": "SegMask = Argmax_c(Softmax(Conv1x1x1(U_final)))",
        "summary": "Delivers sub-millimeter 3D tumor, vessel, and multi-organ contours ready for radiotherapy planning and surgery.",
        "subModules": [
          "1x1x1 Segmentation Logits",
          "Dice + CE Voxel Prob",
          "3D Slicer Surface Export"
        ],
        "tensorPatterns": [
          "seg_outputs"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "med_dec"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "medical.whole_slide_pathology",
    "domainFamily": "medical",
    "title": "Gigapixel Whole-Slide MIL Transformer (Prov-GigaPath / HIPT / UNI)",
    "priority": "P6",
    "status": "declarative_preview",
    "taskHeads": [
      "head.sequence_classification",
      "head.survival_hazard"
    ],
    "modelTypes": [
      "hipt",
      "uni_pathology",
      "prov_gigapath"
    ],
    "architectures": [
      "ProvGigaPathModel",
      "HIPTModel",
      "UNIModel"
    ],
    "tensorPatterns": [
      "tile_encoder",
      "slide_encoder",
      "mil_attention"
    ],
    "pipelineTags": [
      "image-classification"
    ],
    "repoKeywords": [
      "gigapath",
      "hipt",
      "pathology",
      "wsi",
      "uni",
      "mahmoodlab/conch",
      "mahmoodlab/uni",
      "virchow2"
    ],
    "stages": [
      {
        "id": "wsi_tile",
        "label": "Gigapixel Tile Grid Slicing (256x256 @ 20x) + Frozen Patch ViT",
        "badge": "GIGAPIXEL TILE VIT",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[N_tiles, D_tile]",
        "formula": "t_i = FrozenPathViT(TissueTile_i) [N = 5,000..40,000 tissue tiles/slide]",
        "summary": "Encodes tens of thousands of foreground tissue patches from gigapixel 100k x 100k whole-slide biopsies using pretrained foundation tiles (UNI / Virchow).",
        "subModules": [
          "Otsu Tissue Foreground",
          "256px Tile Foundation ViT",
          "Fixed Tile Embeddings"
        ],
        "tensorPatterns": [
          "tile_encoder"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "wsi_slide",
        "label": "Slide-Level LongNet / Spatial Slide Transformer (Prov-GigaPath / CHIEF)",
        "badge": "SLIDE-LEVEL TRANS",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[N_tiles, D_slide]",
        "formula": "H_slide = SlideLongNet_or_GatedMIL(t_{1..N} + 2D_SlideCoordPos)",
        "summary": "Integrates cellular morphology globally across the entire tissue biopsy architecture via dilated LongNet or spatial attention.",
        "subModules": [
          "Dilated Slide Self-Attn",
          "2D Tissue Micro-Env Pos",
          "Margin & Invasive Context"
        ],
        "tensorPatterns": [
          "slide_encoder"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "depth",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "wsi_tile"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "wsi_mil",
        "label": "Gated Multiple Instance Learning (ABMIL) Evidence Attention Pool",
        "badge": "GATED MIL POOL",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B_slide, D_slide]",
        "formula": "a_i = Softmax(w^T * (tanh(V t_i) * sigmoid(U t_i))); z_slide = sum_i a_i t_i",
        "summary": "Identifies the diagnostic needle-in-a-haystack tumor regions out of thousands of benign background tiles using gated MIL attention.",
        "subModules": [
          "Tanh * Sigmoid Gated MIL",
          "Diagnostic Tile Weights",
          "Slide-Level Summary Vec"
        ],
        "tensorPatterns": [
          "attention_V",
          "attention_U",
          "mil"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "wsi_slide"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "wsi_head",
        "label": "Whole-Slide Cancer Grading, Mutation Status & Biomarker Head",
        "badge": "SLIDE PATHOLOGY OUT",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B_slide, C_grade]",
        "formula": "y_slide = Linear(z_slide) + HotspotHeatmap(a_1..N)",
        "summary": "Predicts cancer subtypes, genetic mutation biomarkers (EGFR, BRAF, MSI), and survival alongside interpretable pathologist slide heatmaps.",
        "subModules": [
          "Biomarker / Subtype Head",
          "Tumor Grade Calibration",
          "Tile Hotspot Heatmap"
        ],
        "tensorPatterns": [
          "classifier"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "wsi_mil"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "medical.radiology_vision_language",
    "domainFamily": "medical",
    "title": "Biomedical Contrastive & Radiology Report VLM (MedCLIP / BioViL / CheXagent)",
    "priority": "P6",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.contrastive_alignment",
      "objective.causal_next_token"
    ],
    "taskHeads": [
      "head.embedding_pooling"
    ],
    "modelTypes": [
      "medclip",
      "biovil",
      "chexagent"
    ],
    "architectures": [
      "MedCLIPModel",
      "BioViLModel",
      "CheXagentForConditionalGeneration"
    ],
    "tensorPatterns": [
      "med_vision",
      "clinical_bert",
      "semantic_matching"
    ],
    "pipelineTags": [
      "image-to-text"
    ],
    "repoKeywords": [
      "medclip",
      "biovil",
      "chexagent",
      "radiology-vlm",
      "medimageinsights",
      "biomedparse",
      "biomedclip"
    ],
    "stages": [
      {
        "id": "rvl_img",
        "label": "Medical Vision Tower (BiomedCLIP / CheXagent ViT) + Proj",
        "badge": "MEDICAL VISION VIT",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, N_p, D]",
        "formula": "V_med = MedicalProjector(MedicalViT(Xray_or_CT))",
        "summary": "Extracts fine diagnostic radiology cues from radiographs, CT slices, or microscopy into VLM space.",
        "subModules": [
          "Medical Patch Embed",
          "Diagnostic Vision ViT",
          "Clinical Modal Proj"
        ],
        "tensorPatterns": [
          "vision_tower",
          "visual_projection"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "rvl_txt",
        "label": "Clinical Indication, Prior Study & Terminology Prompt Stem",
        "badge": "CLINICAL PROMPT",
        "opKind": "embed",
        "componentKind": "clip_text_encoder",
        "shapeExpr": "[B, L_txt, D]",
        "formula": "T_med = ClinicalTextEmbed(Indication + PriorHistory + Questions)",
        "summary": "Tokenizes structured radiology terminology, patient age/reason for exam, and clinical questions.",
        "subModules": [
          "BioMed / Clinical Vocab",
          "Patient Context Prompt",
          "Modal Alignment"
        ],
        "tensorPatterns": [
          "text_model",
          "embed_tokens"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "rvl_fuse",
        "label": "Cross-Modal Grounded Radiology Transformer / Causal Decoder",
        "badge": "CLINICAL VLM FUSE",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, S, D]",
        "formula": "H_rad = ClinicalVLM(V_med, T_med) [Or Contrastive Similarity Score]",
        "summary": "Aligns localized radiographic anomalies directly with clinical FINDINGS and IMPRESSION wording.",
        "subModules": [
          "Anatomical Region Align",
          "Impression Reasoning",
          "Hallucination Restraint"
        ],
        "tensorPatterns": [
          "language_model",
          "cross_attn"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 16,
        "edgesFrom": [
          "rvl_img",
          "rvl_txt"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "rvl_align",
        "label": "Grounded Findings / Structured Report & Contrastive Retrieval Head",
        "badge": "REPORT / GROUND HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, L_rep, V]",
        "formula": "Report = LM_Head(H_rad); BBoxes = GroundingHead(H_rad)",
        "summary": "Generates structured radiology impressions, answers clinician queries, or highlights findings bounding boxes.",
        "subModules": [
          "Report Token Decode",
          "Anatomical BBox Ground",
          "Zero-Shot Pathology Score"
        ],
        "tensorPatterns": [
          "lm_head"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "rvl_fuse"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "medical.clinical_sequence_model",
    "domainFamily": "medical",
    "title": "Irregular Longitudinal EHR Transformer (BEHRT / Med-BERT)",
    "priority": "P6",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.masked_token_prediction"
    ],
    "taskHeads": [
      "head.sequence_classification"
    ],
    "modelTypes": [
      "behrt",
      "medbert"
    ],
    "architectures": [
      "BEHRTModel",
      "MedBERTForSequenceClassification"
    ],
    "configKeys": [
      "age_vocab_size",
      "seg_vocab_size"
    ],
    "tensorPatterns": [
      "age_embeddings",
      "visit_segment_embeddings",
      "ehr_encoder"
    ],
    "pipelineTags": [
      "tabular-classification"
    ],
    "repoKeywords": [
      "behrt",
      "med-bert",
      "ehr-transformer"
    ],
    "stages": [
      {
        "id": "ehr_in",
        "label": "Irregular Longitudinal EHR Codes (ICD/CPT/Med/Lab) + Age/Delta Time",
        "badge": "EHR CODE + AGE EMB",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, L_visits, D]",
        "formula": "E_k = ConceptEmb(code_k) + VisitSeg(v_k) + AgeEmb(age_k) + Value(lab_k)",
        "summary": "Embeds heterogeneous electronic health record events spanning years of asynchronous hospital stays, prescriptions, and lab tests.",
        "subModules": [
          "SNOMED/ICD Concept Lookup",
          "Continuous Patient Age",
          "Numeric Lab Bucket"
        ],
        "tensorPatterns": [
          "embeddings"
        ],
        "previewKind": "causal",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "ehr_tr",
        "label": "Clinical Longitudinal Sequence Transformer (BEHRT / Foresight / ETHOS)",
        "badge": "CLINICAL TRANS STACK",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, L_visits, D]",
        "formula": "H = Causal_or_MLM_Transformer_L(E_{1..L})",
        "summary": "Learns longitudinal disease progression trajectories, drug interactions, and comorbidities over full patient timelines.",
        "subModules": [
          "Timeline Self-Attention",
          "Irregular Visit Span",
          "Comorbidity Coupling"
        ],
        "tensorPatterns": [
          "encoder\\.layer",
          "model\\.layers"
        ],
        "previewKind": "causal",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "ehr_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "ehr_time",
        "label": "Next-Visit Horizon Interval Conditioning & Risk Pool",
        "badge": "PATIENT STATE POOL",
        "opKind": "tabular",
        "componentKind": "tabular_attn",
        "shapeExpr": "[B, D]",
        "formula": "z_pat = WeightedTimelinePool(H, TargetHorizon_delta_t)",
        "summary": "Summarizes current patient health state tailored for short-term ICU deterioration or multi-year risk windows.",
        "subModules": [
          "Horizon Time Delta Cond",
          "Latest Visit Pool",
          "Demographic Adjust"
        ],
        "tensorPatterns": [
          "pooler"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "ehr_tr"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "ehr_head",
        "label": "30-Day Readmission, Disease Onset & Next-Event Simulation Head",
        "badge": "CLINICAL RISK HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_phenotypes]",
        "formula": "risk_events = CalibratedHead(z_pat)",
        "summary": "Forecasts upcoming diagnoses, unplanned ICU readmission probabilities, or simulates synthetic patient trajectories.",
        "subModules": [
          "Multi-Disease Sigmoid",
          "Risk Stratification",
          "Synthetic EHR Trajectory"
        ],
        "tensorPatterns": [
          "cls",
          "lm_head"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "ehr_time"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "medical.multimodal_patient_model",
    "domainFamily": "medical",
    "title": "Unified Heterogeneous Patient Trajectory Fusion (EHR + Imaging + Labs + Waveform)",
    "priority": "P6",
    "status": "declarative_preview",
    "taskHeads": [
      "head.sequence_classification",
      "head.survival_hazard"
    ],
    "modelTypes": [
      "clinical_foundation",
      "patient_multimodal"
    ],
    "architectures": [
      "ClinicalMultimodalFoundationModel"
    ],
    "tensorPatterns": [
      "ehr_branch",
      "img_branch",
      "modality_mask",
      "patient_fuser"
    ],
    "pipelineTags": [
      "tabular-classification"
    ],
    "repoKeywords": [
      "clinical-foundation",
      "multimodal-patient",
      "medfuse"
    ],
    "stages": [
      {
        "id": "mpat_ehr",
        "label": "Structured Clinical Labs, Vitals & Longitudinal EHR Encoder Branch",
        "badge": "CLINICAL EHR TOWER",
        "opKind": "tabular",
        "componentKind": "tabular_attn",
        "shapeExpr": "[B, D_ehr]",
        "formula": "Z_ehr = TabularClinicalNet([Vitals, LabPanel, MedHistory])",
        "summary": "Encodes bedside monitor vitals, lab panels, demographics, and medical history with missing-lab mask robustness.",
        "subModules": [
          "Vital Signs & Lab Stem",
          "Missingness Mask Gate",
          "Tabular Clinical Mix"
        ],
        "tensorPatterns": [
          "ehr_encoder"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "width D_enc"
      },
      {
        "id": "mpat_img",
        "label": "Diagnostic Medical Imaging / Pathology / ECG Tower Branch",
        "badge": "MEDICAL IMAGING TOWER",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, N_img, D_img]",
        "formula": "Z_img = MedicalVisionOrSignalEnc(Scan_or_WSI_or_ECG)",
        "summary": "Extracts dense spatial anatomical or physiological waveform biomarkers from imaging modalities.",
        "subModules": [
          "Radiology / WSI / ECG Enc",
          "Modality Projection",
          "Spatial Biomarker Map"
        ],
        "tensorPatterns": [
          "imaging_encoder"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "mpat_fuse",
        "label": "Gated Cross-Modal Patient Attention with Missing-Modality Dropout",
        "badge": "PATIENT FUSION XATTN",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, D_joint]",
        "formula": "Z_patient = CrossModalGate([Z_ehr, Z_img], ModalityAvailabilityMask)",
        "summary": "Integrates complementary clinical labs + imaging signals gracefully even when some diagnostic scans are absent at triage time.",
        "subModules": [
          "Missing Modal Availability",
          "Cross-Modal Patient XAttn",
          "Integrated Bio Vector"
        ],
        "tensorPatterns": [
          "fusion_transformer",
          "cross_attn"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 3,
        "edgesFrom": [
          "mpat_ehr",
          "mpat_img"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "mpat_head",
        "label": "Integrated Clinical Decision Support, Diagnosis & Therapy Head",
        "badge": "PATIENT DECISION OUT",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_outcomes]",
        "formula": "Decision = ClinicalHead(Z_patient)",
        "summary": "Outputs unified multimodal cancer prognosis, sepsis triage alerts, and personalized therapy response predictions.",
        "subModules": [
          "Prognostic Risk Score",
          "Therapy Response Est.",
          "Multimodal Explanation"
        ],
        "tensorPatterns": [
          "classifier"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "mpat_fuse"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "medical.survival_risk_model",
    "domainFamily": "medical",
    "title": "Censoring-Aware Neural Survival & Hazard Predictor (DeepSurv / DeepHit)",
    "priority": "P6",
    "status": "declarative_preview",
    "taskHeads": [
      "head.survival_hazard"
    ],
    "modelTypes": [
      "deepsurv",
      "deephit"
    ],
    "architectures": [
      "DeepSurvModel",
      "DeepHitSurvivalModel"
    ],
    "tensorPatterns": [
      "hazard_head",
      "cause_specific",
      "survival_cif"
    ],
    "pipelineTags": [
      "tabular-classification"
    ],
    "repoKeywords": [
      "deepsurv",
      "deephit",
      "survival-analysis",
      "cox"
    ],
    "stages": [
      {
        "id": "surv_in",
        "label": "Right-Censored Patient Features & Observation Indicator Stem",
        "badge": "PATIENT + CENSOR IN",
        "opKind": "tabular",
        "componentKind": "tabular_attn",
        "shapeExpr": "[B, D_in]",
        "formula": "x_pat = NormalizeClinicalCovariates(Features_i) [with Censoring delta_i in {0,1}]",
        "summary": "Processes baseline patient multi-modal covariates alongside right-censoring indicators tracking patients still alive or lost to follow-up.",
        "subModules": [
          "Clinical Biomarker Norm",
          "Censoring Indicator Track",
          "Covariate Basis"
        ],
        "tensorPatterns": [
          "input_norm"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "width D_enc"
      },
      {
        "id": "surv_mlp",
        "label": "DeepSurv / DeepHit Proportional or Non-Proportional Risk Trunk",
        "badge": "SURVIVAL RISK NET",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, D_h]",
        "formula": "h = ResidualClinicalMLP_or_Attn(x_pat)",
        "summary": "Learns complex non-linear biomarker interactions predicting patient mortality, recurrence, or equipment failure hazard curves.",
        "subModules": [
          "Clinical Residual MLP",
          "Covariate Interaction Attn",
          "Weight Decay Dropout"
        ],
        "tensorPatterns": [
          "network",
          "shared_net"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "surv_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "surv_haz",
        "label": "Discrete / Continuous Time-Bin Hazard Rate Calibration Layer",
        "badge": "DISCRETE HAZARD LAYER",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, K_risks, T_bins]",
        "formula": "lambda_k(t) = Sigmoid_or_Softmax(CauseSpecificNet_k(h))",
        "summary": "Models time-varying hazard probabilities across M competing clinical events across discrete horizon intervals t_1..T without assuming proportional hazards.",
        "subModules": [
          "Cause-Specific Branch k",
          "Time-Bin Hazard Vector",
          "Competing Risk Isolate"
        ],
        "tensorPatterns": [
          "cause_specific_nets"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "surv_mlp"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "surv_cif",
        "label": "Cumulative Incidence Function F_k(t) & Dynamic Survival Curve Head",
        "badge": "SURVIVAL CURVE S(T)",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_risks, T_bins]",
        "formula": "S(t) = prod_{s<=t}(1 - sum_k lambda_k(s)); CIF_k(t) = sum_{s<=t} F_k(s)",
        "summary": "Integrates predicted instantaneous hazard rates monotonically into calibrated Survival S(t) curves and Cumulative Incidence Curves.",
        "subModules": [
          "Monotonic Survival S(t)",
          "Cumulative Incidence CIF",
          "C-Index / Brier Calib"
        ],
        "tensorPatterns": [
          "head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "surv_haz"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  }
] as SubfamilyCatalogEntry[]
