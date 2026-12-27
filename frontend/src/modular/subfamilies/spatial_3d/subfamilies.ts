import type { SubfamilyCatalogEntry } from '../../../engine/domains/types'

export const SUBFAMILIES = [
  {
    "id": "spatial_3d.multiview_reconstruction",
    "domainFamily": "spatial_3d",
    "title": "Feed-Forward Multi-View 3D Reconstruction (DUSt3R / MASt3R / VGGT)",
    "priority": "P5",
    "status": "declarative_preview",
    "taskHeads": [
      "head.depth_normal"
    ],
    "modelTypes": [
      "dust3r",
      "mast3r",
      "vggt",
      "vggt_1b"
    ],
    "architectures": [
      "DUSt3RModel",
      "MASt3RModel",
      "VGGTModel"
    ],
    "configKeys": [
      "pos_embed_3d",
      "pointmap_head"
    ],
    "tensorPatterns": [
      "dec_blocks2",
      "frame_blocks",
      "global_blocks",
      "point_head"
    ],
    "pipelineTags": [
      "depth-estimation"
    ],
    "repoKeywords": [
      "dust3r",
      "mast3r",
      "vggt",
      "map-anything",
      "moge-2"
    ],
    "stages": [
      {
        "id": "mv3d_enc",
        "label": "Multi-View Shared ViT Geometric Patch Encoder (CroCo / DINO)",
        "badge": "MULTI-VIEW VIT",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, N_views, N_p, D]",
        "formula": "F_i = SharedViT(Image_i) + CamRayPos_i",
        "summary": "Extracts rich dense visual descriptors from unposed RGB camera frames independently using shared ViT weights.",
        "subModules": [
          "Shared ViT Stem",
          "Ray / View Pos Embed",
          "Per-View Features"
        ],
        "tensorPatterns": [
          "patch_embed",
          "enc_blocks"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 24,
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "mv3d_xview",
        "label": "Cross-View Alternating Frame & Global Epipolar Attention (DUSt3R / VGGT)",
        "badge": "CROSS-VIEW ATTN",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, N_views*N_p, D]",
        "formula": "H_i, H_j = CrossAttn(H_i, H_j); GlobalFrameAttn(Concat_v H_v)",
        "summary": "Matches corresponding pixels across multiple camera viewpoints via alternating intra-frame and global cross-view self-attention without camera poses.",
        "subModules": [
          "Epipolar Cross-View Attn",
          "Global Frame Coupling",
          "3D Metric Alignment"
        ],
        "tensorPatterns": [
          "dec_blocks",
          "cross_attn",
          "aggregator"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "dec_depth",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "mv3d_enc"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "mv3d_geo",
        "label": "Canonical World Pointmap & Camera Pose Metric Estimator",
        "badge": "POINTMAP 3D",
        "opKind": "spatial",
        "componentKind": "spatial_3d",
        "shapeExpr": "[B, N_views, H, W, 3]",
        "formula": "X_world_i, Conf_i, Pose_i = DPT_3D(H_i)",
        "summary": "Aligns all views into a shared metric coordinate system (canonical View-1 frame) predicting dense 3D coordinates per pixel.",
        "subModules": [
          "DPT Multi-Scale Lift",
          "Canonical Metric Coords",
          "SE(3) Camera Pose"
        ],
        "tensorPatterns": [
          "downstream_head1",
          "camera_head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "mv3d_xview"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "mv3d_head",
        "label": "Dense Pointmaps (XYZ + Confidence) & 3D Mesh/Pose Output",
        "badge": "3D RECON OUT",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_views, H, W, 4]",
        "formula": "PointCloud = UnprojectConf(X_world_i, Conf_i > tau)",
        "summary": "Outputs calibrated camera intrinsics, 6-DoF extrinsics, and dense colored 3D geometry in a single feed-forward pass.",
        "subModules": [
          "Confidence Thresholding",
          "World Point Cloud",
          "Pose & Intrinsics"
        ],
        "tensorPatterns": [
          "point_head",
          "dpt_head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "mv3d_geo"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "libraryNames": [
      "dust3r",
      "mast3r"
    ],
    "paramFormula": "spatial_3d(field + triplane)"
  },
  {
    "id": "spatial_3d.gaussian_splatting",
    "domainFamily": "spatial_3d",
    "title": "Explicit Anisotropic 3D Gaussian Splatting (3DGS)",
    "priority": "P5",
    "status": "declarative_preview",
    "taskHeads": [
      "head.depth_normal"
    ],
    "modelTypes": [
      "gaussian_splatting",
      "3dgs",
      "gsplat"
    ],
    "architectures": [
      "GaussianSplattingModel"
    ],
    "configKeys": [
      "sh_degree",
      "gaussian_dim"
    ],
    "tensorPatterns": [
      "_xyz",
      "_features_dc",
      "_features_rest",
      "_scaling",
      "_rotation",
      "_opacity"
    ],
    "repoKeywords": [
      "gaussian-splatting",
      "3dgs",
      "gsplat",
      "ashawkey/lgm"
    ],
    "stages": [
      {
        "id": "gs_cloud",
        "label": "Anisotropic 3D Gaussian Primitive Cloud (XYZ, Cov, Opacity, SH)",
        "badge": "3D GAUSSIAN CLOUD",
        "opKind": "spatial",
        "componentKind": "spatial_3d",
        "shapeExpr": "[N_splats, 59]",
        "formula": "G_i = (mu_i, R_i, s_i, alpha_i, SH_{0..3}); Sigma_i = R_i S_i S_i^T R_i^T",
        "summary": "Stores explicit learnable 3D ellipsoids parameterized by centroids, quaternion rotation, scale, sigmoid opacity, and Spherical Harmonics view color.",
        "subModules": [
          "3D Centroid mu + Alpha",
          "Quaternion + 3-Axis Scale",
          "48-Coeff Spherical Harmonics"
        ],
        "tensorPatterns": [
          "xyz",
          "rotation",
          "scaling",
          "opacity",
          "features_dc",
          "features_rest"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "width D_enc"
      },
      {
        "id": "gs_proj",
        "label": "EWA Jacobian 3D -> 2D Screen Covariance Projection & Tile Cull",
        "badge": "EWA 2D PROJECTION",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[N_vis, 2+3]",
        "formula": "Sigma' = J * W * Sigma_i * W^T * J^T [screen-space ellipse]",
        "summary": "Applies affine EWA splatting projection into camera view frustum and culls invisible splats per 16x16 screen tile.",
        "subModules": [
          "Camera View Frustum Cull",
          "Jacobian Cov Splatting",
          "16x16 Tile Bucket"
        ],
        "tensorPatterns": [
          "proj_2d",
          "tiles"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "gs_cloud"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "gs_sort",
        "label": "Per-Tile Radix Depth Sort & Parallel Visibility Dispatch",
        "badge": "RADIX DEPTH SORT",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[N_tiles, K_sorted]",
        "formula": "SortedIDs = GPURadixSort((tile_id << 32) | depth_f32)",
        "summary": "Sorts Gaussian-tile intersections strictly front-to-back in GPU shared memory for exact order-dependent alpha compositing.",
        "subModules": [
          "Tile+Depth 64-Bit Key",
          "Warp Front-to-Back Order",
          "Early Alpha Terminate"
        ],
        "tensorPatterns": [
          "sort_keys"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "gs_proj"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "gs_rast",
        "label": "Tile-Based Differentiable Alpha-Blending Pixel Rasterizer",
        "badge": "ALPHA RASTERIZER",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[H, W, 3]",
        "formula": "C(p) = sum_{i=1..N} c_i(view) * alpha_i * prod_{j=1..i-1}(1 - alpha_j)",
        "summary": "Evaluates directional SH color and composites ordered transparent splats at 100+ FPS with exact analytical splat gradients.",
        "subModules": [
          "Evaluated View SH Color",
          "Volumetric Transmittance T_i",
          "Real-Time RGB Render"
        ],
        "tensorPatterns": [
          "rasterize"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "gs_sort"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "spatial_3d(field + triplane)"
  },
  {
    "id": "spatial_3d.neural_radiance_field",
    "domainFamily": "spatial_3d",
    "title": "Volumetric Ray-Marching NeRF (NeRF / mip-NeRF / Instant-NGP)",
    "priority": "P5",
    "status": "declarative_preview",
    "modelTypes": [
      "nerf",
      "mip_nerf",
      "instant_ngp",
      "nerfacto"
    ],
    "architectures": [
      "InstantNGPModel",
      "NeRFModel"
    ],
    "tensorPatterns": [
      "hash_grid",
      "sigma_net",
      "color_net"
    ],
    "repoKeywords": [
      "nerf",
      "instant-ngp",
      "nerfstudio"
    ],
    "stages": [
      {
        "id": "nerf_ray",
        "label": "Camera Ray Generation & Multi-Resolution Hash-Grid Sample (Instant-NGP)",
        "badge": "RAY + HASH GRID",
        "opKind": "spatial",
        "componentKind": "spatial_3d",
        "shapeExpr": "[N_rays, N_pts, D_hash]",
        "formula": "x(t) = o + t*d -> h_hash(x) = TrilinearHashLookup_{L=16}(x)",
        "summary": "Marches 3D camera rays o + t*d and samples multi-resolution learnable spatial hash tables alongside SH directional encodings.",
        "subModules": [
          "Ray Origin + Direction",
          "16-Level Hash Encoding",
          "Occupancy Grid Skip"
        ],
        "tensorPatterns": [
          "hash_encoding",
          "xyz_encoder"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "width D_enc"
      },
      {
        "id": "nerf_mlp",
        "label": "Compact Coupled Density sigma(x) & View Color c(x, d) Field MLP",
        "badge": "RADIANCE FIELD MLP",
        "opKind": "field",
        "componentKind": "scientific_field",
        "shapeExpr": "[N_rays, N_pts, 4]",
        "formula": "sigma_t, feat = DensityMLP(h_hash(x)); c_t = ColorMLP(feat, SH(d))",
        "summary": "Decouples view-invariant volume density sigma from view-dependent specular radiance color conditioned on ray direction d.",
        "subModules": [
          "1-Layer Density + Latent",
          "Spherical Harmonics Ray Dir",
          "Specular Color MLP"
        ],
        "tensorPatterns": [
          "sigma_net",
          "color_net"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "nerf_ray"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "nerf_imp",
        "label": "Coarse-to-Fine Proposal / Importance Hierarchical Ray Sampling",
        "badge": "PROPOSAL RESAMPLE",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[N_rays, N_fine, 4]",
        "formula": "t_fine ~ PDF_Weights(w_coarse); QueryFineField(o + t_fine * d)",
        "summary": "Concentrates fine sample points tightly around surface boundaries where volume density spikes cleanly.",
        "subModules": [
          "Transmittance Weight PDF",
          "Surface Shell Concentr.",
          "Anti-Aliased Mip Cone"
        ],
        "tensorPatterns": [
          "proposal_networks"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "nerf_mlp"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "nerf_vol",
        "label": "Differentiable Volume Rendering Quadrature Integrator Head",
        "badge": "VOLUME INTEGRAL",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[N_rays, 3+1]",
        "formula": "C(r) = sum_i T_i * (1 - exp(-sigma_i * delta_i)) * c_i; Depth = sum_i w_i t_i",
        "summary": "Integrates emitted radiance and accumulated transmittance along every ray to synthesize photorealistic novel views and depth maps.",
        "subModules": [
          "Beer-Lambert Alpha",
          "Accumulated Transmittance",
          "Novel View RGB + Depth"
        ],
        "tensorPatterns": [
          "renderer_rgb",
          "renderer_depth"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "nerf_imp"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "spatial_3d(field + triplane)"
  },
  {
    "id": "spatial_3d.3d_shape_generation",
    "domainFamily": "spatial_3d",
    "title": "Structured 3D Asset Diffusion & Reconstruction (TRELLIS / TripoSR / Shap-E)",
    "priority": "P5",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.flow_matching",
      "generative.diffusion_score"
    ],
    "modelTypes": [
      "trellis",
      "triposr",
      "instantmesh",
      "lgm",
      "point_e",
      "shap_e",
      "shape_opt"
    ],
    "architectures": [
      "TRELLISModel",
      "TripoSRModel"
    ],
    "diffusersClasses": [
      "ShapEPipeline",
      "ShapEImg2ImgPipeline",
      "PointEPipeline",
      "Zero123Pipeline",
      "Zero123PlusPipeline",
      "MVDiffusionImagePipeline",
      "StableUnCLIPImg2ImgPipeline",
      "DetailGen3DPipeline",
      "TripoSGPipeline"
    ],
    "tensorPatterns": [
      "slat",
      "sparse_structure",
      "gaussian_decoder",
      "mesh_decoder"
    ],
    "pipelineTags": [
      "image-to-3d",
      "text-to-3d"
    ],
    "repoKeywords": [
      "trellis",
      "triposr",
      "instantmesh",
      "shap-e",
      "wonder3d",
      "era3d",
      "step1x-3d",
      "zero123",
      "hunyuan3d",
      "triposg",
      "craftsman",
      "detailgen3d",
      "meshanything",
      "apple/sharp",
      "yyfz233/pi3",
      "hy-world"
    ],
    "stages": [
      {
        "id": "g3d_cond",
        "label": "Single-Image DINOv2 / Text Conditioning Encoder",
        "badge": "DINOV2 / TEXT COND",
        "opKind": "attention",
        "componentKind": "clip_text_encoder",
        "shapeExpr": "[B, N_cond, D]",
        "formula": "C_img = DINOv2(RefImage) [with Mask/Foreground Crop]",
        "summary": "Extracts rich 3D-consistent geometric and appearance semantics from one reference image or text description.",
        "subModules": [
          "Visual Patch Tokens",
          "Foreground Alignment",
          "Conditioning Linear"
        ],
        "tensorPatterns": [
          "image_cond_model",
          "cond_encoder"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "g3d_time",
        "label": "Rectified-Flow / Diffusion Denoising Step Schedule",
        "badge": "3D FLOW SCHEDULE",
        "opKind": "embed",
        "componentKind": "timestep_schedule",
        "shapeExpr": "[B, D_t]",
        "formula": "t_emb = SinusoidMLP(t); S_t = (1-t)*eps + t*S_0",
        "summary": "Schedules continuous rectified-flow velocity updates across coarse sparse structure and fine local 3D surface details.",
        "subModules": [
          "Time Sinusoid MLP",
          "Noise Velocity t",
          "AdaLN Flow Cond"
        ],
        "tensorPatterns": [
          "t_embedder"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "g3d_slat",
        "label": "Two-Stage Sparse Structure -> SLat Flow-DiT Generator (TRELLIS)",
        "badge": "SPARSE SLAT DIT",
        "opKind": "attention",
        "componentKind": "dit_block",
        "shapeExpr": "[N_active_voxels, D]",
        "formula": "O_t -> SparseOccupancy(64^3) -> SLat_Features = FlowDiT_XAttn(SparseAttn, C_img)",
        "summary": "First generates active occupied sparse 3D voxels (Stage 1), then runs Structured Latent (SLat) sparse-window DiT with image cross-attention (Stage 2).",
        "subModules": [
          "Stage-1 Sparse Occupancy",
          "Stage-2 SLat Flow DiT",
          "Image Cross-Attn"
        ],
        "tensorPatterns": [
          "sparse_structure_flow_model",
          "slat_flow_model"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_blocks",
        "defaultRepeatCount": 24,
        "edgesFrom": [
          "g3d_cond",
          "g3d_time"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)",
        "subSteps": [
          {
            "id": "g3d_sparse",
            "label": "Structured Latent Self-Attn",
            "badge": "3D-ATTN",
            "formula": "Z_3d = Attn(SparseLatents, c_img)",
            "shapeExpr": "[B, N_vox, D_enc]",
            "summary": "Synthesizes coherent geometry and appearance across occupied 3D voxels."
          },
          {
            "id": "g3d_lift",
            "label": "Triplane / Mesh Projection",
            "badge": "DECODE",
            "formula": "G = Decode3D(Z_3d)",
            "shapeExpr": "[B, 3, H, W, D_enc]",
            "summary": "Projects latent geometry into explicit meshes or Gaussian splats."
          }
        ]
      },
      {
        "id": "g3d_dec",
        "label": "Multi-Format Sparse 3D Decoder (Mesh / 3D Gaussians / Radiance)",
        "badge": "MESH / 3DGS / NERF",
        "opKind": "spatial",
        "componentKind": "spatial_3d",
        "shapeExpr": "[N_active, OutFormat]",
        "formula": "3DAsset = DecodeSLat(SLat) -> {TexturedGLB, 3DGS_Ply, RadianceGrid}",
        "summary": "Decodes the unified Structured Latent cleanly into watertight textured meshes (FlexiCubes), 3D Gaussian Splats, or neural fields.",
        "subModules": [
          "Sparse Lattice Decoder",
          "FlexiCubes Mesh Extract",
          "PBR Texture & 3DGS"
        ],
        "tensorPatterns": [
          "slat_decoder_gs",
          "slat_decoder_mesh",
          "slat_decoder_rf"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "g3d_slat"
        ],
        "dimExpr": "width D_enc"
      }
    ],
    "libraryNames": [
      "trellis",
      "trellis2",
      "hunyuan3d-2"
    ],
    "paramFormula": "spatial_3d(field + triplane)"
  },
  {
    "id": "spatial_3d.point_transformer",
    "domainFamily": "spatial_3d",
    "title": "Serialized Point Cloud Attention (Point Transformer V1–V3 / Point-BERT)",
    "priority": "P5",
    "status": "declarative_preview",
    "taskHeads": [
      "head.semantic_segmentation",
      "head.object_detection"
    ],
    "modelTypes": [
      "point_transformer",
      "point_transformer_v2",
      "point_transformer_v3",
      "point_bert"
    ],
    "architectures": [
      "PointTransformerV3Model",
      "PointBERTModel"
    ],
    "configKeys": [
      "num_point_features"
    ],
    "tensorPatterns": [
      "point_encoder",
      "serialized_attn",
      "xCPE"
    ],
    "repoKeywords": [
      "point-transformer",
      "ptv3",
      "point-bert"
    ],
    "stages": [
      {
        "id": "pt3_ser",
        "label": "Space-Filling Curve Serialization (Z-Order / Hilbert) & Grid Pool",
        "badge": "HILBERT SERIALIZE",
        "opKind": "spatial",
        "componentKind": "spatial_3d",
        "shapeExpr": "[N_pts, D]",
        "formula": "order_idx = HilbertCurve3D(Quantize(XYZ / grid_size))",
        "summary": "Maps unstructured 3D point clouds deterministically onto contiguous 1D memory sequences preserving 3D locality without slow kNN graphs (PTv3).",
        "subModules": [
          "Sparse Grid Voxel Pool",
          "Hilbert / Z-Order Shuffle",
          "xCPE Conv Pos Embed"
        ],
        "tensorPatterns": [
          "embedding",
          "serialization"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "width D_enc"
      },
      {
        "id": "pt3_attn",
        "label": "Serialized Window / Multi-Scale Point Self-Attention Stack",
        "badge": "POINT SELF-ATTN",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[N_patches, K_win, D]",
        "formula": "H = PatchAttn_Flash(Reordered(X), ShiftWindow_or_Dilate)",
        "summary": "Runs FlashAttention cleanly over fixed-size K=1024 serialized spatial windows with alternating Hilbert/Z-order shifts across stages.",
        "subModules": [
          "Multi-Pattern Shift Windows",
          "Scaled Dot-Product Attn",
          "Vector / Grouped Weights"
        ],
        "tensorPatterns": [
          "enc",
          "blocks"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "depths",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "pt3_ser"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "pt3_up",
        "label": "U-Net Grid Pooling & Trilinear Feature Skip Decoder",
        "badge": "3D U-NET SKIP DEC",
        "opKind": "conv",
        "componentKind": "unet_up",
        "shapeExpr": "[N_orig, D_out]",
        "formula": "H_up = MapIndicesBack(H_coarse) + SkipProj(H_fine)",
        "summary": "Maps multi-scale coarse semantic point features directly back to full original dense sensor point resolution via pooled grid index links.",
        "subModules": [
          "Inverse Grid Unpooling",
          "Encoder Scale Skip Merge",
          "Per-Point Feature Norm"
        ],
        "tensorPatterns": [
          "dec"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "pt3_attn"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "pt3_head",
        "label": "Dense 3D Point Semantic Segmentation & Panoptic Instance Head",
        "badge": "3D POINT SEG HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[N_orig, C_classes]",
        "formula": "logits_p = Linear(H_up[p])",
        "summary": "Classifies every raw 3D LiDAR/RGB-D scan point cleanly into semantic categories and instance centers.",
        "subModules": [
          "Per-Point Linear Logits",
          "Instance Center Offset",
          "3D Panoptic Map"
        ],
        "tensorPatterns": [
          "seg_head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "pt3_up"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "spatial_3d(field + triplane)"
  },
  {
    "id": "spatial_3d.point_mlp",
    "domainFamily": "spatial_3d",
    "title": "Permutation-Invariant Point Set MLP (PointNet / PointNet++)",
    "priority": "P5",
    "status": "declarative_preview",
    "taskHeads": [
      "head.semantic_segmentation",
      "head.sequence_classification"
    ],
    "modelTypes": [
      "pointnet",
      "pointnet2"
    ],
    "architectures": [
      "PointNetModel",
      "PointNet2Model"
    ],
    "tensorPatterns": [
      "t_net",
      "set_abstraction",
      "feature_propagation"
    ],
    "repoKeywords": [
      "pointnet",
      "pointnet++"
    ],
    "stages": [
      {
        "id": "pnet_tn",
        "label": "Spatial T-Net Canonical Alignment + Hierarchical FPS + Ball-Query",
        "badge": "FPS + T-NET ALIGN",
        "opKind": "spatial",
        "componentKind": "spatial_3d",
        "shapeExpr": "[B, N_cent, K_nbr, 3+D]",
        "formula": "X_align = X * TNet_3x3(X); Groups = BallQuery(FPS(X_align), radius)",
        "summary": "Guarantees SE(3)-canonical pose alignment via T-Net or builds hierarchical multi-scale neighborhood spheres via Farthest Point Sampling (PointNet++).",
        "subModules": [
          "3x3 / 64x64 T-Net Align",
          "Farthest Point Sample",
          "Multi-Scale Ball Query"
        ],
        "tensorPatterns": [
          "stn",
          "sa1",
          "sa2"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "width D_enc"
      },
      {
        "id": "pnet_mlp",
        "label": "Shared Pointwise Feature MLP (Convs over Unordered Points)",
        "badge": "SHARED POINT MLP",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, N_cent, K_nbr, D]",
        "formula": "F_{i,j} = Conv1d_Shared([x_j - x_i ; feat_j])",
        "summary": "Applies identical weight-shared MLPs across every unordered point independently with relative local centroid offsets.",
        "subModules": [
          "Local Rel-Coord Offset",
          "Shared 1x1x1 Point Conv",
          "BatchNorm + ReLU"
        ],
        "tensorPatterns": [
          "mlp_convs",
          "conv1",
          "conv2"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 3,
        "edgesFrom": [
          "pnet_tn"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "pnet_agg",
        "label": "Symmetric Permutation-Invariant Max/Mean Global Aggregation",
        "badge": "SYMMETRIC MAX POOL",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[B, N_cent, D_max]",
        "formula": "g = MaxPool_{i=1..N}(F_i) [exact order-invariance across N!]",
        "summary": "Pools unordered point sets via symmetric coordinate-wise MaxPooling so any permutation of points yields identical features.",
        "subModules": [
          "Order-Invariant MaxPool",
          "Set Feature Interpolation",
          "Global Shape Vector"
        ],
        "tensorPatterns": [
          "sa3",
          "fp"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "pnet_mlp"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "pnet_head",
        "label": "3D Shape Classification or Propagated Part-Segmentation Head",
        "badge": "POINT CLASS / SEG",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_or_1, C]",
        "formula": "y = MLP_Classifier(Concat(PointFeat, GlobalMax) or GlobalMax)",
        "summary": "Predicts 3D CAD object classes or per-point segmentation labels with inverse-distance feature propagation.",
        "subModules": [
          "Inv-Dist Feature Interp",
          "Dropout + Linear Head",
          "CAD / Part Labels"
        ],
        "tensorPatterns": [
          "fc1",
          "fc2",
          "fc3"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "pnet_agg"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "spatial_3d(field + triplane)"
  },
  {
    "id": "spatial_3d.sparse_voxel_cnn",
    "domainFamily": "spatial_3d",
    "title": "Submanifold Sparse 3D Hash ConvNet (MinkowskiNet / SECOND)",
    "priority": "P5",
    "status": "declarative_preview",
    "configKeys": [
      "voxel_size"
    ],
    "taskHeads": [
      "head.semantic_segmentation",
      "head.object_detection"
    ],
    "modelTypes": [
      "minkowski",
      "sparse_convnet",
      "second_3d"
    ],
    "architectures": [
      "MinkowskiNetModel",
      "SECOND3DDetector"
    ],
    "tensorPatterns": [
      "spconv",
      "minkowski",
      "subm"
    ],
    "repoKeywords": [
      "minkowskinet",
      "spconv",
      "second"
    ],
    "stages": [
      {
        "id": "spv_hash",
        "label": "3D Sparse Hash-Table Voxelizer & Coordinate Kernel Map Builder",
        "badge": "HASH VOXELIZER",
        "opKind": "spatial",
        "componentKind": "spatial_3d",
        "shapeExpr": "[N_active_voxels, C_in]",
        "formula": "V_coords, V_feats, HashMap = VoxelizeMean(XYZ_pts, voxel_size)",
        "summary": "Bins sparse 3D points (e.g. LiDAR sweeps where 98% of 3D space is empty) into active occupied voxel coordinates indexed by fast GPU hash tables.",
        "subModules": [
          "Active Voxel Quantize",
          "Dynamic Pillar Mean",
          "GPU Hash Kernel Map"
        ],
        "tensorPatterns": [
          "vfe",
          "voxel_layer"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "width D_enc"
      },
      {
        "id": "spv_conv",
        "label": "Submanifold Sparse 3D Convolution (SpConv) Encoder Pyramid",
        "badge": "SUBMANIFOLD SPCONV",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[N_active, C_out]",
        "formula": "y(p) = Sum_{k in K_3x3x3 : p+k in ActiveHash} W_k * x(p+k)",
        "summary": "Evaluates 3x3x3 convolutions strictly on occupied voxels via submanifold rules so empty void never dilates and explodes memory.",
        "subModules": [
          "Submanifold SpConv3D",
          "Strided Sparse Downsample",
          "3D Residual Blocks"
        ],
        "tensorPatterns": [
          "conv_input",
          "encoder_blocks",
          "conv_out"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_stages",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "spv_hash"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "spv_bev",
        "label": "Height-to-Channel BEV Scatter & Dense Spatial Refinement",
        "badge": "BEV HEIGHT FLATTEN",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, C*Z_height, H_bev, W_bev]",
        "formula": "B = DenseScatter(H_sparse[:, Z, Y, X]) -> Refiner_2D(B)",
        "summary": "Flattens Z-axis sparse voxel channels onto a dense 2D Bird-Eye-View canvas for 2D backbone neck processing.",
        "subModules": [
          "Z-Height Channel Stack",
          "Sparse-to-Dense Scatter",
          "BEV Neck Feature Mix"
        ],
        "tensorPatterns": [
          "middle_encoder",
          "backbone"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 3,
        "edgesFrom": [
          "spv_conv"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "spv_head",
        "label": "Sparse 3D Voxel Segmentation or CenterPoint Oriented 3D BBox Head",
        "badge": "CENTERPOINT 3D BBOX",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_boxes, 7+C]",
        "formula": "Heatmap, Size, Rot, Vel = CenterHeads(B)",
        "summary": "Detects metric 3D vehicle/pedestrian boxes (x,y,z,w,l,h,yaw,vx,vy) or labels every active 3D voxel cleanly.",
        "subModules": [
          "Center Heatmap Peaks",
          "3D Size & Yaw Regress",
          "Rotated NMS Post"
        ],
        "tensorPatterns": [
          "bbox_head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "spv_bev"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "spatial_3d(field + triplane)"
  },
  {
    "id": "spatial_3d.voxel_transformer",
    "domainFamily": "spatial_3d",
    "title": "Sparse Voxel Window & Pillar Transformer (VoxelNeXt / VoxFormer / DSVT)",
    "priority": "P5",
    "status": "declarative_preview",
    "taskHeads": [
      "head.object_detection",
      "head.semantic_segmentation"
    ],
    "modelTypes": [
      "voxformer",
      "voxelnext",
      "dsvt"
    ],
    "architectures": [
      "VoxFormerModel",
      "VoxelNeXtDetector"
    ],
    "tensorPatterns": [
      "voxel_attn",
      "pillar",
      "cross_attn_3d"
    ],
    "repoKeywords": [
      "voxformer",
      "voxelnext",
      "dsvt"
    ],
    "stages": [
      {
        "id": "vxt_in",
        "label": "Dynamic Sparse Pillar / Voxel Feature Tokenizer + 3D Coords",
        "badge": "PILLAR / VOXEL TOK",
        "opKind": "spatial",
        "componentKind": "spatial_3d",
        "shapeExpr": "[N_voxels, D]",
        "formula": "T_v = PointNet_VFE(Points_in_Voxel) + MLP(CenterXYZ)",
        "summary": "Encodes irregular point distributions inside each active voxel/pillar into uniform D-dimensional sparse tokens.",
        "subModules": [
          "Dynamic Point Pooling",
          "3D Voxel Coord Lift",
          "Active Set Mask"
        ],
        "tensorPatterns": [
          "vfe",
          "voxel_embed"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "width D_enc"
      },
      {
        "id": "vxt_win",
        "label": "Rotated 3D Window / Axis-Decomposed Sparse Attention (DSVT)",
        "badge": "SPARSE 3D WIN ATTN",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[N_win, K_pts, D]",
        "formula": "H = Shifted3DWindowAttn(Partition(T_v; window=(X,Y,Z)))",
        "summary": "Partitions active 3D voxels into local cubic windows (plus rotated X/Y pillar strips in DSVT) for hardware-friendly sparse attention.",
        "subModules": [
          "Shifted 3D Cubic Windows",
          "Rotated Axis Partition",
          "Dynamic Set Pooling"
        ],
        "tensorPatterns": [
          "dsvt_blocks",
          "win_attn"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "vxt_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "vxt_cross",
        "label": "Temporal / Multi-Frame Sweep Cross-Voxel Alignment",
        "badge": "BEV CROSS ALIGN",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, N_vox, D]",
        "formula": "H_fuse = DeformableBEV_CrossAttn(Queries_3D, H)",
        "summary": "Bridges multi-frame swept LiDAR clouds or lifts sparse 3D queries onto BEV/occupancy grids.",
        "subModules": [
          "Query Voxel Sampling",
          "Deformable Cross-Attn",
          "Temporal Sweep Merge"
        ],
        "tensorPatterns": [
          "cross_attn"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "vxt_win"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "vxt_head",
        "label": "Sparse Metric 3D Detection & Semantic Occupancy Head",
        "badge": "3D OCC / DET HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_det, 7+C]",
        "formula": "BBoxes_3D, Occ = VoxelTaskHeads(H_fuse)",
        "summary": "Outputs long-range 3D object boxes and dense semantic 3D occupancy voxel grids.",
        "subModules": [
          "BEV Heatmap / Queries",
          "Dense 3D Occupancy",
          "Metric 3D Boxes"
        ],
        "tensorPatterns": [
          "head",
          "bbox_head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "vxt_cross"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "spatial_3d(field + triplane)"
  },
  {
    "id": "spatial_3d.mesh_graph_network",
    "domainFamily": "spatial_3d",
    "title": "Edge-Convolution Surface Mesh Network (MeshCNN / MeshGraphNets)",
    "priority": "P5",
    "status": "declarative_preview",
    "taskHeads": [
      "head.semantic_segmentation",
      "head.graph_property"
    ],
    "modelTypes": [
      "meshcnn",
      "meshgraphnet_3d"
    ],
    "architectures": [
      "MeshCNNModel",
      "MeshGraphNetModel"
    ],
    "tensorPatterns": [
      "mesh_conv",
      "edge_collapse",
      "processor"
    ],
    "repoKeywords": [
      "meshcnn",
      "meshgraphnet"
    ],
    "stages": [
      {
        "id": "mgn_in",
        "label": "1-Ring Surface Triangle / Face Dihedral Edge Feature Builder",
        "badge": "TRIANGLE DIHEDRAL",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[|E_mesh|, D]",
        "formula": "e_uv = [dihedral_angle, edge_len, opposite_angles, dual_area]",
        "summary": "Constructs similarity-invariant local differential geometry descriptors on every triangle mesh edge or vertex neighborhood.",
        "subModules": [
          "Dihedral Edge Angle",
          "Dual Face Lengths",
          "Vertex Pos Lift"
        ],
        "tensorPatterns": [
          "edge_encoder",
          "node_encoder"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "mgn_conv",
        "label": "Anisotropic EdgeConv & Geodesic Manifold Message Passing",
        "badge": "EDGE-CONV / MESH MP",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[|E_mesh|, D]",
        "formula": "h_e' = SymmetricEdgeConv(h_e, [h_{e1}, h_{e2}, h_{e3}, h_{e4}])",
        "summary": "Convolves strictly along manifold 1-ring geodesic triangles so watertight surfaces keep intrinsic geometry invariance.",
        "subModules": [
          "1-Ring Edge Stencil",
          "Symmetric Face Conv",
          "Geodesic Residual"
        ],
        "tensorPatterns": [
          "mesh_conv",
          "convs"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 5,
        "edgesFrom": [
          "mgn_in"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "mgn_pool",
        "label": "Differentiable Quadric / Curvature Edge-Collapse Mesh Pooling",
        "badge": "EDGE-COLLAPSE POOL",
        "opKind": "spatial",
        "componentKind": "spatial_3d",
        "shapeExpr": "[|E_coarse|, D]",
        "formula": "E_coarse = CollapseMinImportanceEdges(h_e, target_faces)",
        "summary": "Progressively decimates non-salient flat triangle edges while preserving high-curvature features (handles, ears, wingtips).",
        "subModules": [
          "Edge Saliency Score",
          "Geodesic Edge Collapse",
          "Coarse Hierarchy"
        ],
        "tensorPatterns": [
          "pools"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 3,
        "edgesFrom": [
          "mgn_conv"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "mgn_head",
        "label": "Intrinsic Surface Mesh Segmentation & Correspondence Head",
        "badge": "SURFACE SEG HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[|F_faces|, C]",
        "formula": "labels = FaceOrVertexReadout(Unpool(H_coarse))",
        "summary": "Maps hierarchical geodesic features back to original high-res triangle faces for CAD/medical part segmentation.",
        "subModules": [
          "Unpool Trace Map",
          "Per-Triangle Logits",
          "Manifold Segmentation"
        ],
        "tensorPatterns": [
          "fc"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "mgn_pool"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "spatial_3d(field + triplane)"
  },
  {
    "id": "spatial_3d.point_voxel_hybrid",
    "domainFamily": "spatial_3d",
    "title": "Dual Point-MLP + Coarse Sparse Voxel Branch (PVCNN / SPVCNN)",
    "priority": "P5",
    "status": "declarative_preview",
    "taskHeads": [
      "head.semantic_segmentation",
      "head.object_detection"
    ],
    "modelTypes": [
      "pvcnn",
      "spvcnn"
    ],
    "architectures": [
      "PVCNNModel",
      "SPVCNNModel"
    ],
    "tensorPatterns": [
      "point_transforms",
      "voxel_layers",
      "devoxelize"
    ],
    "repoKeywords": [
      "pvcnn",
      "spvcnn"
    ],
    "stages": [
      {
        "id": "pv_in",
        "label": "Raw Point Features + Dynamic 3D Grid Indexing (PVCNN / SPVCNN)",
        "badge": "POINT + GRID INDEX",
        "opKind": "spatial",
        "componentKind": "spatial_3d",
        "shapeExpr": "[N_pts, D], [V_vox, D]",
        "formula": "p_coords = Normalize(XYZ / voxel_size)",
        "summary": "Maintains fine exact continuous point coordinates alongside quantized integer voxel hashes in parallel.",
        "subModules": [
          "Fine Continuous XYZ",
          "Voxel Integer Grid Index",
          "Input MLP Lift"
        ],
        "tensorPatterns": [
          "stem"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "width D_enc"
      },
      {
        "id": "pv_pt",
        "label": "Fine Branch: High-Resolution Shared Pointwise MLP (Zero Quant Loss)",
        "badge": "FINE POINT BRANCH",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[N_pts, D]",
        "formula": "F_fine = PointwiseMLP(X_points)",
        "summary": "Processes raw sub-voxel point precision independently without losing crisp edge/corner silhouettes to grid quantization.",
        "subModules": [
          "Sub-Voxel Edge Clarity",
          "Per-Point MLP",
          "Residual Shortcut"
        ],
        "tensorPatterns": [
          "point_transforms"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "pv_in"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "pv_vox",
        "label": "Coarse Branch: Sparse 3D Hash Convolution Neighborhood Context",
        "badge": "VOXEL 3D CONV",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[V_active, D]",
        "formula": "F_vox = DevoxelizeTrilinear(SpConv3D(VoxelizeScatter(X_points)))",
        "summary": "Scatters fine features to coarse 3D voxels for fast hardware-regular neighborhood context, then interpolates smoothly back to points.",
        "subModules": [
          "Scatter-Mean Voxelize",
          "Sparse 3D Conv Pyramid",
          "Trilinear Devoxelize"
        ],
        "tensorPatterns": [
          "voxel_blocks"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "pv_in"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "pv_fuse",
        "label": "Point + Trilinear-Voxel Branch Fuse & 3D Scene Head",
        "badge": "HYBRID 3D HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[N_pts, C_classes]",
        "formula": "Y_hat = TaskHead(F_fine + F_vox)",
        "summary": "Combines sub-millimeter point sharpness with contiguous volumetric context for autonomous LiDAR segmentation and 3D detection.",
        "subModules": [
          "Point + Voxel Add",
          "LayerNorm Refinement",
          "Dense 3D Predictions"
        ],
        "tensorPatterns": [
          "classifier"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "pv_pt",
          "pv_vox"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "spatial_3d(field + triplane)"
  },
  {
    "id": "spatial_3d.implicit_neural_field",
    "domainFamily": "spatial_3d",
    "title": "Implicit Coordinate Occupancy / SIREN Field (ONet / SIREN)",
    "priority": "P5",
    "status": "declarative_preview",
    "modelTypes": [
      "occupancy_net",
      "siren"
    ],
    "architectures": [
      "OccupancyNetworkModel",
      "SIRENModel"
    ],
    "tensorPatterns": [
      "siren",
      "cbn",
      "sine_layer",
      "occ_head"
    ],
    "repoKeywords": [
      "siren",
      "occupancy-networks"
    ],
    "stages": [
      {
        "id": "inf3d_in",
        "label": "Continuous Coordinate + Sinusoidal / Random Fourier PosLift",
        "badge": "FOURIER / SIREN IN",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[N_pts, D_freq]",
        "formula": "gamma(x) = [sin(omega_0 * W_0 x + b_0)] (SIREN) or FourierBasis(x)",
        "summary": "Projects 3D continuous coordinates through periodic sine activations or Gaussian Fourier maps to represent fine high-frequency geometry cleanly.",
        "subModules": [
          "Continuous XYZ Query",
          "First-Layer Omega_0*W",
          "Spectral Bandwidth Lift"
        ],
        "tensorPatterns": [
          "net\\.0",
          "fourier"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "inf3d_mlp",
        "label": "Periodic Sin(w*Wx+b) SIREN / FiLM Modulated Coordinate Field",
        "badge": "IMPLICIT FIELD NET",
        "opKind": "field",
        "componentKind": "scientific_field",
        "shapeExpr": "[N_pts, W]",
        "formula": "h_{l+1} = sin(W_l * h_l + b_l) [bounded spectral derivatives]",
        "summary": "Applies SirenNet layers whose exact spatial derivatives form another coherent SIREN net, enabling clean Laplacians & surface normals.",
        "subModules": [
          "Periodic Sine Layers",
          "Conditioning FiLM Mod",
          "Smooth Eikonal Curvature"
        ],
        "tensorPatterns": [
          "net",
          "layers"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 5,
        "edgesFrom": [
          "inf3d_in"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "inf3d_occ",
        "label": "Latent Shape Code Cross-Query / Conditioning Modulation",
        "badge": "SHAPE CODE COND",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[N_pts, W]",
        "formula": "z_cond(x) = Modulate(h_L, z_shape_latent)",
        "summary": "Injects category or per-instance shape codes cleanly so one shared neural field represents thousands of shapes.",
        "subModules": [
          "Instance Latent Vector",
          "Scale-Shift Modulate",
          "Surface Boundary Sharpness"
        ],
        "tensorPatterns": [
          "latent_mod"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "inf3d_mlp"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "inf3d_out",
        "label": "Continuous Occupancy p_occ(x) or Density/Image Value Head",
        "badge": "CONTINUOUS FIELD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[N_pts, 1]",
        "formula": "o(x) = sigmoid(Linear(z_cond)) -> MarchingCubes(o > 0.5)",
        "summary": "Queries arbitrary 3D grid resolutions at test time and extracts watertight surface meshes via Marching Cubes.",
        "subModules": [
          "Continuous Occupancy Prob",
          "Gradient Surface Normal",
          "Marching Cubes Ready"
        ],
        "tensorPatterns": [
          "out_layer"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "inf3d_occ"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "spatial_3d(field + triplane)"
  },
  {
    "id": "spatial_3d.signed_distance_field",
    "domainFamily": "spatial_3d",
    "title": "Continuous Neural Signed Distance Field (DeepSDF / NeuS)",
    "priority": "P5",
    "status": "declarative_preview",
    "modelTypes": [
      "deepsdf",
      "neus"
    ],
    "architectures": [
      "DeepSDFModel",
      "NeuSModel"
    ],
    "tensorPatterns": [
      "sdf_network",
      "deviation_network",
      "latent_codes"
    ],
    "repoKeywords": [
      "deepsdf",
      "neus",
      "sdf"
    ],
    "stages": [
      {
        "id": "sdf_in",
        "label": "3D Metric Coordinate Query x + Progressive Positional Frequency Band",
        "badge": "XYZ QUERY BAND",
        "opKind": "spatial",
        "componentKind": "spatial_3d",
        "shapeExpr": "[N_pts, D_pe]",
        "formula": "x_in = [x, PE_0..k(x)] + z_geo_latent",
        "summary": "Pairs continuous XYZ query points with progressive coarse-to-fine frequency bands for stable zero-level-set convergence.",
        "subModules": [
          "Metric XYZ Coords",
          "Coarse->Fine Freq Band",
          "Geometric Shape Code"
        ],
        "tensorPatterns": [
          "embedder"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "width D_enc"
      },
      {
        "id": "sdf_mlp",
        "label": "Geometric-Init Softplus Coordinate MLP with Eikonal Norm Constraint",
        "badge": "SDF FIELD MLP",
        "opKind": "field",
        "componentKind": "scientific_field",
        "shapeExpr": "[N_pts, W]",
        "formula": "f(x) = Softplus_beta=100(MLP_Skip(x_in)) [Sphere Geometric Init]",
        "summary": "Predicts signed shortest distance to the closest watertight surface; skip connections retain crisp geometry under softplus activations.",
        "subModules": [
          "Geometric Sphere Init",
          "Layer-4 Concat Skip",
          "Eikonal ||grad f||=1"
        ],
        "tensorPatterns": [
          "sdf_network",
          "lin"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 8,
        "edgesFrom": [
          "sdf_in"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "sdf_vol",
        "label": "Exact Surface Normal n = nabla_x f(x) & S-Density NeuS Weighting",
        "badge": "NEUS NORMALS + SDENS",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[N_pts, 3+1]",
        "formula": "n = nabla_x f(x); alpha_i = max((Phi_s(f(x_i)) - Phi_s(f(x_{i+1})))/Phi_s, 0)",
        "summary": "Computes analytical surface normals via spatial autodiff and maps SDFs cleanly to unbiased opaque NeuS volume weights for multi-view fitting.",
        "subModules": [
          "Analytical Gradient Normal",
          "Unbiased NeuS Logistic S-Dens",
          "Ray Opacity Weighting"
        ],
        "tensorPatterns": [
          "deviation_network",
          "color_network"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "sdf_mlp"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "sdf_out",
        "label": "Zero-Level Set f(x)=0 Watertight Mesh & PBR Appearance Head",
        "badge": "WATERTIGHT SDF=0",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[N_pts, 1+3]",
        "formula": "Mesh = MarchingCubes(f(x) == 0); Color = ViewMLP(x, n, d, feat)",
        "summary": "Extracts exact watertight closed CAD/character meshes at zero-level crossings alongside view-conditioned surface shaders.",
        "subModules": [
          "Marching Cubes f=0",
          "View Appearance Color",
          "Watertight CAD Surface"
        ],
        "tensorPatterns": [
          "render_out"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "sdf_vol"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "spatial_3d(field + triplane)"
  },
  {
    "id": "spatial_3d.triplane_hybrid_field",
    "domainFamily": "spatial_3d",
    "title": "Orthogonal Triplane 3D Representation (EG3D / TripoSR-Triplane)",
    "priority": "P5",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.gan"
    ],
    "modelTypes": [
      "eg3d",
      "triplane_3d"
    ],
    "architectures": [
      "EG3DGeneratorModel",
      "TriplaneModel"
    ],
    "tensorPatterns": [
      "triplane",
      "synthesis",
      "decoder"
    ],
    "repoKeywords": [
      "eg3d",
      "triplane"
    ],
    "stages": [
      {
        "id": "tri_cond",
        "label": "Image / Generator Conditioning Backbone (DINOv2 / StyleGAN)",
        "badge": "IMAGE / STYLE COND",
        "opKind": "attention",
        "componentKind": "clip_text_encoder",
        "shapeExpr": "[B, N_tok, D]",
        "formula": "C = BackboneEnc(InputImage_or_NoiseZ)",
        "summary": "Encodes single-view input photos (TripoSR) or noise styles (EG3D) into rich spatial conditioning tokens.",
        "subModules": [
          "Input View Features",
          "Camera Pose Conditioning",
          "Feature Projection"
        ],
        "tensorPatterns": [
          "image_tokenizer",
          "backbone"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "tri_gen",
        "label": "Orthogonal 3-Plane Spatial Feature Transformer / Generator",
        "badge": "3-PLANE GEN (XY/XZ/YZ)",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, 3, C_tri, H, W]",
        "formula": "T_{xy}, T_{xz}, T_{yz} = TriplaneTransformer_CrossAttn(TriQueries, C)",
        "summary": "Synthesizes 3 perpendicular 2D high-res feature planes representing a dense H*W*D 3D volume cleanly in O(H^2) memory instead of cubic O(H^3).",
        "subModules": [
          "Learnable 3-Plane Tokens",
          "Self + Image Cross-Attn",
          "Plane Deconv Upsample"
        ],
        "tensorPatterns": [
          "tokenizer",
          "backbone",
          "post_processor"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 16,
        "edgesFrom": [
          "tri_cond"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "tri_samp",
        "label": "Orthogonal Bilinear 3-Plane Lookup & Aggregate Projection",
        "badge": "TRIPLANE QUERY",
        "opKind": "spatial",
        "componentKind": "spatial_3d",
        "shapeExpr": "[N_rays, N_pts, C_tri]",
        "formula": "f(x, y, z) = Bilinear(T_xy, (x,y)) + Bilinear(T_xz, (x,z)) + Bilinear(T_yz, (y,z))",
        "summary": "Queries arbitrary 3D point coordinates cleanly in microsecond GPU memory lookups by summing bilinear samples from all three orthogonal planes.",
        "subModules": [
          "(x,y), (x,z), (y,z) Bilinear",
          "Tri-Plane Feature Sum",
          "Ray Sampling Grid"
        ],
        "tensorPatterns": [
          "renderer",
          "decoder"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "tri_gen"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "tri_dec",
        "label": "Tiny Radiance/SDF MLP & Differentiable Mesh/RGB Renderer Head",
        "badge": "TRIPLANE RENDERER",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, H_img, W_img, 3]",
        "formula": "sigma, RGB = TinyMLP(f(x,y,z)) -> VolumeRender_or_IsoSurface",
        "summary": "Outputs high-resolution multi-view renders and clean textured 3D meshes in under 0.5 seconds.",
        "subModules": [
          "Tiny 2-Layer Decoder MLP",
          "Volume Alpha Integration",
          "3D Textured Mesh Out"
        ],
        "tensorPatterns": [
          "decoder\\.layers",
          "renderer"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "tri_samp"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "spatial_3d(field + triplane)"
  },
  {
    "id": "spatial_3d.dynamic_4d_scene",
    "domainFamily": "spatial_3d",
    "title": "4D Dynamic Scene HexPlane & Deformed Gaussians (D-NeRF / 4D-GS)",
    "priority": "P5",
    "status": "declarative_preview",
    "modelTypes": [
      "dnerf",
      "4d_gs",
      "hexplane"
    ],
    "architectures": [
      "Dynamic4DGSModel",
      "DNeRFModel",
      "HexPlaneModel"
    ],
    "tensorPatterns": [
      "deformation_net",
      "hexplane",
      "grids"
    ],
    "repoKeywords": [
      "4d-gs",
      "d-nerf",
      "hexplane"
    ],
    "stages": [
      {
        "id": "d4_can",
        "label": "Canonical 3D Gaussian / Spatial Representation (At t=0)",
        "badge": "CANONICAL 3D FIELD",
        "opKind": "spatial",
        "componentKind": "spatial_3d",
        "shapeExpr": "[N_splats, D_can]",
        "formula": "G_0 = (mu_0, r_0, s_0, alpha, SH) [Static Canonical Geometry]",
        "summary": "Anchors persistent scene geometry and materials in a single static canonical frame shared cleanly across the entire video timeline.",
        "subModules": [
          "Canonical Centroids mu_0",
          "Base Scales & Rotations",
          "Canonical SH Colors"
        ],
        "tensorPatterns": [
          "canonical",
          "xyz",
          "features"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "width D_enc"
      },
      {
        "id": "d4_hex",
        "label": "4D HexPlane Space-Time Factorizer ((XY,YZ,XZ) + (XT,YT,ZT))",
        "badge": "4D HEXPLANE / GRID",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[6, C_hex, R, R]",
        "formula": "H_4d(x, y, z, t) = Prod/Sum_{6 Planes} BilinearSample(Plane_p, coords)",
        "summary": "Decomposes 4D (x,y,z,t) space-time cleanly across 6 orthogonal 2D grids (3 space + 3 space-time motion planes) with tiny memory footprint.",
        "subModules": [
          "3 Spatial Planes",
          "3 Space-Time Velocity Planes",
          "Multi-Scale 4D Grid"
        ],
        "tensorPatterns": [
          "hexplane",
          "kplanes"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "d4_def",
        "label": "Time-Conditioned SE(3) Deformation Field Warping Canonical Splats",
        "badge": "SE(3) MOTION WARP",
        "opKind": "world",
        "componentKind": "world_dynamics",
        "shapeExpr": "[N_splats, 10]",
        "formula": "d_xyz, d_rot, d_scale = DeformMLP(H_4d(mu_0, t)) -> G_t = Warp(G_0, d_xyz, d_rot)",
        "summary": "Computes smooth non-rigid translations and quaternion rotations per Gaussian at any arbitrary timestamp t cleanly warping the canonical cloud.",
        "subModules": [
          "Spatiotemporal Query t",
          "Delta Position & Quat",
          "Motion Trajectory Smooth"
        ],
        "tensorPatterns": [
          "deformation_net"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "d4_can",
          "d4_hex"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "d4_rast",
        "label": "Dynamic Time-t Differentiable Splat Rasterizer / Renderer Head",
        "badge": "4D NOVEL-VIEW OUT",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, T, H, W, 3]",
        "formula": "Image(cam, t) = Rasterize3DGS(Warp(G_0, t), Camera_ext)",
        "summary": "Enables real-time 60+ FPS camera fly-throughs around moving articulated humans, fluids, or dynamic objects at arbitrary frame timestamps.",
        "subModules": [
          "Deformed Splat EWA Proj",
          "Time-Synced Alpha Blend",
          "Free-Viewpoint Video"
        ],
        "tensorPatterns": [
          "rasterize"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "d4_def"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "spatial_3d(field + triplane)"
  },
  {
    "id": "spatial_3d.neural_rendering",
    "domainFamily": "spatial_3d",
    "title": "Differentiable Inverse & Neural Shader Pipeline (Nvdiffrast / Neural Shading)",
    "priority": "P5",
    "status": "declarative_preview",
    "modelTypes": [
      "diff_renderer",
      "nvdiffrast"
    ],
    "architectures": [
      "DifferentiableRendererModel",
      "NeuralShaderModel"
    ],
    "tensorPatterns": [
      "albedo",
      "roughness",
      "env_light",
      "brdf"
    ],
    "repoKeywords": [
      "nvdiffrast",
      "inverse-rendering",
      "neural-shading"
    ],
    "stages": [
      {
        "id": "nr_gbuf",
        "label": "Geometry G-Buffer Rasterizer (Albedo, Metric Normals, Roughness, Depth)",
        "badge": "DEFERRED G-BUFFER",
        "opKind": "spatial",
        "componentKind": "spatial_3d",
        "shapeExpr": "[B, C_gbuf, H, W]",
        "formula": "G_buf = Nvdiffrast_Interpolate(Vertices, UV_Albedo, WorldNormals, Depth)",
        "summary": "Differentiably rasterizes 3D meshes and material maps into screen-aligned multi-channel G-buffers preserving antialiasing gradients across silhouettes.",
        "subModules": [
          "Nvdiffrast Triangle Rast",
          "UV Texture / Normal",
          "Analytic Anti-Aliasing"
        ],
        "tensorPatterns": [
          "rast",
          "gbuffer"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "width D_enc"
      },
      {
        "id": "nr_env",
        "label": "Differentiable Environment Map / Split-Sum PBR Light Transport",
        "badge": "SPLIT-SUM LIGHTING",
        "opKind": "field",
        "componentKind": "scientific_field",
        "shapeExpr": "[B, C_lit, H, W]",
        "formula": "L_out = BRDF(Albedo, Rough, Metal) * EnvCubemap(ReflectDir, Rough)",
        "summary": "Integrates physically based bidirectional reflectance (GGX microfacet BRDF) with differentiable HDR environment cubemaps.",
        "subModules": [
          "GGX Specular Microfacet",
          "HDR Cubemap Prefilter",
          "Self-Shadow / Bounce"
        ],
        "tensorPatterns": [
          "env_light",
          "pbr"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "nr_gbuf"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "nr_shade",
        "label": "Neural Deferred Illumination & Residual Screen-Space Shader Network",
        "badge": "NEURAL SHADER UNET",
        "opKind": "conv",
        "componentKind": "unet_up",
        "shapeExpr": "[B, 32, H, W]",
        "formula": "H_shade = NeuralDeferredCNN(Concat(G_buf, L_out, ViewDir))",
        "summary": "Adds complex global illumination, subsurface skin scattering, and translucent reflections on top of analytic PBR shading.",
        "subModules": [
          "Deferred G-Buf + PBR",
          "Global Illum Residual",
          "Screen-Space Detail"
        ],
        "tensorPatterns": [
          "neural_shader"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 3,
        "edgesFrom": [
          "nr_env"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "nr_tone",
        "label": "HDR ACES Filmic Tone-Mapping & Inverse Material Optimization Head",
        "badge": "HDR TONE-MAP OUT",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, 3, H, W]",
        "formula": "sRGB = LinearToSRGB(ACES_ToneMap(HDR_Linear))",
        "summary": "Maps physical HDR linear radiance into calibrated display colors while backpropagating cleanly to optimize mesh, lights, and PBR textures.",
        "subModules": [
          "HDR Radiance Exposure",
          "Filmic ACES / Gamma",
          "Inverse Light/Tex Grads"
        ],
        "tensorPatterns": [
          "tonemap"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "nr_shade"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "spatial_3d(field + triplane)"
  }
] as SubfamilyCatalogEntry[]
