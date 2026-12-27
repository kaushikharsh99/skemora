import type { SubfamilyCatalogEntry } from '../../../engine/domains/types'

export const SUBFAMILIES = [
  {
    "id": "geospatial.multispectral_encoder",
    "domainFamily": "geospatial",
    "title": "Multispectral Earth Observation MAE/ViT (SatMAE / Prithvi / Clay)",
    "priority": "P6",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.masked_reconstruction"
    ],
    "taskHeads": [
      "head.semantic_segmentation"
    ],
    "modelTypes": [
      "satmae",
      "prithvi"
    ],
    "architectures": [
      "SatMAEForPreTraining",
      "PrithviMAEModel"
    ],
    "configKeys": [
      "num_bands",
      "wavelengths",
      "gsd",
      "crs"
    ],
    "tensorPatterns": [
      "patch_embed",
      "wavelength",
      "spectral_group"
    ],
    "pipelineTags": [
      "image-segmentation",
      "feature-extraction"
    ],
    "repoKeywords": [
      "satmae",
      "sentinel-2",
      "landsat",
      "multispectral"
    ],
    "stages": [
      {
        "id": "geo_bands",
        "label": "13-Band Sentinel-2 / Landsat Spectral Channel + Wavelength Emb",
        "badge": "MULTI-BAND STEM",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, N_p, D]",
        "formula": "Z_0 = SpectralConv3D_or_GroupPatch(Image_13Bands) + BandWaveEmb(nm)",
        "summary": "Ingests non-RGB multispectral Earth observation channels (NIR, SWIR, RedEdge, Coastal) weighted by exact physical sensor wavelengths.",
        "subModules": [
          "13-Band Spectral Stem",
          "Physical Wavelength Emb",
          "Cloud-Mask Handle"
        ],
        "tensorPatterns": [
          "patch_embed"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "geo_enc",
        "label": "Spectral + Spatial Bidirectional ViT Foundation Stack (SatMAE / Prithvi)",
        "badge": "GEO SPECTRAL VIT",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_p, D]",
        "formula": "H = Transformer_L(Z_0 + 2D_LatLonPos + SeasonSinusoid)",
        "summary": "Learns vegetation NDVI signatures, water turbidity, urban heat islands, and geological structures globally.",
        "subModules": [
          "Cross-Band Spectral Attn",
          "Spatial Earth ViT",
          "SwiGLU Geo FFN"
        ],
        "tensorPatterns": [
          "blocks",
          "encoder"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "depth",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "geo_bands"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "geo_skip",
        "label": "Multi-Scale UPerNet / Feature-Pyramid Geospatial Neck",
        "badge": "UPERNET GEO NECK",
        "opKind": "conv",
        "componentKind": "unet_up",
        "shapeExpr": "[B, C_pyr, H/4, W/4]",
        "formula": "F_geo = PPM_FPN([H_layer3, H_layer6, H_layer9, H_layer12])",
        "summary": "Fuses intermediate ViT feature hierarchies via Pyramid Pooling (PPM) and FPN skips for crisp meter-resolution parcel borders.",
        "subModules": [
          "ViT Scale Reshaping",
          "Pyramid Pooling Module",
          "Multi-Scale Geo FPN"
        ],
        "tensorPatterns": [
          "neck",
          "fpn"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 3,
        "edgesFrom": [
          "geo_enc"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "geo_head",
        "label": "Land-Cover Segmentation, Crop Yield & Disaster Mapping Head",
        "badge": "EARTH MAP HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_classes, H, W]",
        "formula": "Map = UpsampleConv(Classifier(F_geo))",
        "summary": "Outputs pixel-accurate flood masks, wildfire burn scars, crop type classification, and canopy height estimates.",
        "subModules": [
          "Geo Segmentation Head",
          "Canopy / Biomass Regress",
          "GeoTIFF Raster Export"
        ],
        "tensorPatterns": [
          "decode_head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "geo_skip"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "geospatial.sar_encoder",
    "domainFamily": "geospatial",
    "title": "Complex-Valued / Despeckling SAR Radar Encoder (SAR Foundation)",
    "priority": "P6",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.self_distillation",
      "objective.masked_reconstruction"
    ],
    "taskHeads": [
      "head.semantic_segmentation",
      "head.object_detection"
    ],
    "modelTypes": [
      "sar_foundation",
      "sar_atr"
    ],
    "architectures": [
      "SARFoundationModel",
      "SARDINOEncoder"
    ],
    "tensorPatterns": [
      "vv_vh_stem",
      "speckle_filter",
      "complex_conv"
    ],
    "pipelineTags": [
      "image-classification"
    ],
    "repoKeywords": [
      "sentinel-1",
      "sar",
      "synthetic-aperture-radar"
    ],
    "stages": [
      {
        "id": "sar_in",
        "label": "Complex / Dual-Pol (VV, VH) SAR Backscatter & Speckle-Robust Stem",
        "badge": "VV/VH SAR STEM",
        "opKind": "spectral",
        "componentKind": "audio_frontend",
        "shapeExpr": "[B, 2_or_4, H, W]",
        "formula": "S = LogAmplitudeNorm([VV, VH, VV/VH]) + ComplexConvStem(S)",
        "summary": "Processes active cloud-penetrating radar backscatter (dB scale, amplitude & phase coherence) invariant to weather and day/night lighting.",
        "subModules": [
          "VV/VH Polarimetry Log",
          "Speckle-Robust Conv",
          "Complex Coherence Feat"
        ],
        "tensorPatterns": [
          "stem",
          "patch_embed"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "sar_conv",
        "label": "Local Anisotropic Texture & Radar Geometry Stem",
        "badge": "RADAR TEXTURE PYR",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, D, H/8, W/8]",
        "formula": "F_sar = DilatedResBlock(S) [Preserves layover/shadow geometry]",
        "summary": "Extracts ship wakes, urban building double-bounce corners, and surface water smoothness despite multiplicative SAR speckle noise.",
        "subModules": [
          "Multi-Scale Radar Conv",
          "Speckle Suppression",
          "Geometry Edge Keep"
        ],
        "tensorPatterns": [
          "backbone",
          "stages"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "sar_in"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "sar_tr",
        "label": "Despeckling Spatial Attention & Interferometric Context Transformer",
        "badge": "SAR ATTN STACK",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_p, D]",
        "formula": "H_sar = Transformer_L(Flatten(F_sar) + LookAngleBias)",
        "summary": "Correlates radar incidence angle geometry globally across radar swaths to detect subtle ground deformation and maritime vessels.",
        "subModules": [
          "Long-Range Radar Attn",
          "Incidence Angle Context",
          "Feature FFN"
        ],
        "tensorPatterns": [
          "transformer",
          "blocks"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 8,
        "edgesFrom": [
          "sar_conv"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "sar_head",
        "label": "All-Weather Flood Extent, Oil-Spill, Ship Detection & InSAR Head",
        "badge": "ALL-WEATHER SAR HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_out, H, W]",
        "formula": "Mask_or_Boxes = TaskHead(H_sar)",
        "summary": "Operates reliably day and night through dense monsoon/hurricane cloud cover for rapid disaster response.",
        "subModules": [
          "Flood Water Segmentation",
          "Rotated Maritime Boxes",
          "Ground Subsidence Out"
        ],
        "tensorPatterns": [
          "head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "sar_tr"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "geospatial.satellite_temporal_model",
    "domainFamily": "geospatial",
    "title": "Orbital Multi-Date Spatiotemporal Transformer (Earthformer / U-TAE / TSViT)",
    "priority": "P6",
    "status": "declarative_preview",
    "taskHeads": [
      "head.semantic_segmentation",
      "head.forecast_point"
    ],
    "modelTypes": [
      "earthformer",
      "utae",
      "tsvit_eo"
    ],
    "architectures": [
      "EarthformerModel",
      "UTAEModel",
      "TSViTModel"
    ],
    "tensorPatterns": [
      "ltae",
      "cuboid_attn",
      "doy_embed"
    ],
    "pipelineTags": [
      "video-classification"
    ],
    "repoKeywords": [
      "earthformer",
      "utae",
      "tsvit",
      "satellite-time-series"
    ],
    "stages": [
      {
        "id": "steo_in",
        "label": "Irregular Cloud-Filtered Satellite Time Series (B, T_dates, C, H, W)",
        "badge": "IRREGULAR SITS INPUT",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, T_dates, C, H, W]",
        "formula": "E_{t} = SpatialPixelEnc(Img_t) + DOY_Sinusoid(DayOfYear_t)",
        "summary": "Ingests multi-date Sentinel image stacks paired with exact continuous Day-of-Year (DOY) timestamps to handle irregular cloud gaps.",
        "subModules": [
          "Day-of-Year Sinusoid",
          "Shared Spatial Encoder",
          "Variable T Dates Handle"
        ],
        "tensorPatterns": [
          "in_conv",
          "temporal_encoder\\.doy"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "steo_spat",
        "label": "Shared Per-Date Spatial Pyramid Extractor (U-TAE Encoder)",
        "badge": "SHARED SPATIAL ENC",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B*T, D_sp, H_k, W_k]",
        "formula": "F_t^{(l)} = SharedConv2dPyramid(Img_t) [Independent per timestamp]",
        "summary": "Extracts multi-scale field boundaries identically at every available revisit timestamp before temporal fusion.",
        "subModules": [
          "Spatial Boundary Pyramid",
          "Multi-Scale Feature Save",
          "ScaleNorm"
        ],
        "tensorPatterns": [
          "down_blocks"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "steo_in"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "steo_ltae",
        "label": "Lightweight Temporal Attention Encoder (L-TAE) Across Dates",
        "badge": "L-TAE TEMPORAL ATTN",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, H*W, G_heads, D]",
        "formula": "A_g = Softmax((Q_master_g * K_t) / sqrt(d)) -> WeightedPool_t(F_t)",
        "summary": "Uses fixed learned master queries across G attention heads to collapse irregular crop growth timelines into rich phenological maps.",
        "subModules": [
          "Learned Master Queries",
          "Irregular Revisit Attn",
          "Multi-Scale Temp Masks"
        ],
        "tensorPatterns": [
          "temporal_encoder",
          "ltae"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "steo_spat"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "steo_dec",
        "label": "Temporal-Spatial U-Net Skip Decoder & Crop Phenology Head",
        "badge": "PHENOLOGY DEC + HEAD",
        "opKind": "conv",
        "componentKind": "unet_up",
        "shapeExpr": "[B, K_crops, H, W]",
        "formula": "CropMap = UNetDecoder(TemporalWeightedSkips(F_t^{(l)}, A_g))",
        "summary": "Weights every spatial skip map with L-TAE temporal attention masks to map seasonal crop cycles and forest phenology.",
        "subModules": [
          "Temporal-Weighted Skips",
          "Up-Block Synthesis",
          "Crop / Parcel Class Map"
        ],
        "tensorPatterns": [
          "up_blocks",
          "out_conv"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "steo_ltae"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "geospatial.change_detection",
    "domainFamily": "geospatial",
    "title": "Siamese Bi-Temporal Change Transformer (ChangeFormer / BIT)",
    "priority": "P6",
    "status": "declarative_preview",
    "taskHeads": [
      "head.semantic_segmentation"
    ],
    "modelTypes": [
      "changeformer",
      "bit_cd"
    ],
    "architectures": [
      "ChangeFormerModel",
      "BITChangeDetector"
    ],
    "tensorPatterns": [
      "diff_module",
      "backbone_t1",
      "change_head"
    ],
    "pipelineTags": [
      "image-segmentation"
    ],
    "repoKeywords": [
      "changeformer",
      "change-detection"
    ],
    "stages": [
      {
        "id": "cd_t1",
        "label": "Siamese Time-T1 Pre-Event Earth Image Encoder Branch",
        "badge": "PRE-EVENT (T1) ENC",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, C_pyr, H_k, W_k]",
        "formula": "F_{t1}^{(l)} = SharedSiameseBackbone(Image_T1) [Multi-Scale Pyramid]",
        "summary": "Extracts multi-scale spatial texture features from the historical pre-event satellite capture.",
        "subModules": [
          "Multi-Scale Res/Swin T1",
          "4-Stage Pyramid Features",
          "Shared Siamese Weights"
        ],
        "tensorPatterns": [
          "backbone",
          "encoder_t1"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 4,
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "cd_t2",
        "label": "Siamese Time-T2 Post-Event Earth Image Encoder Branch",
        "badge": "POST-EVENT (T2) ENC",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, C_pyr, H_k, W_k]",
        "formula": "F_{t2}^{(l)} = SharedSiameseBackbone(Image_T2) [Identical Weights]",
        "summary": "Applies the exact same backbone onto the later revisit capture so identical invariant ground areas produce matching vectors.",
        "subModules": [
          "Identical Backbone T2",
          "Multi-Scale Map Capture",
          "Invariant Align"
        ],
        "tensorPatterns": [
          "backbone",
          "encoder_t2"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "defaultRepeatCount": 4,
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "cd_diff",
        "label": "Bitemporal Feature Difference, Cosine & Cross-Temporal Exchange",
        "badge": "BITEMPORAL DIFF + XATTN",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, C_diff, H/4, W/4]",
        "formula": "D^{(l)} = DiffAttn([|F_{t1} - F_{t2}|, F_{t1} * F_{t2}, CrossExchange(F1, F2)])",
        "summary": "Computes absolute differences and bidirectional bitemporal cross-attention to suppress false seasonal/lighting shifts while isolating real construction or damage.",
        "subModules": [
          "|F1 - F2| & F1*F2 Match",
          "Shadow / Season Suppress",
          "Bitemporal Exchange"
        ],
        "tensorPatterns": [
          "diff_module",
          "exchange"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "cd_t1",
          "cd_t2"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "cd_head",
        "label": "Multi-Scale Difference Decoder & Binary/Semantic Change Mask Head",
        "badge": "CHANGE MASK HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_change, H, W]",
        "formula": "ChangeMask = UpsampleMLP(FusePyramid(D^{(1..4)}))",
        "summary": "Outputs crisp building-level deforestation, urban growth, and disaster structural damage change maps.",
        "subModules": [
          "Pyramid Diff Decode",
          "High-Res Boundary Upsample",
          "Change Classification Map"
        ],
        "tensorPatterns": [
          "decode_head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "cd_diff"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "geospatial.geospatial_foundation_model",
    "domainFamily": "geospatial",
    "title": "Unified Earth Coordinate + Wavelength + Time Foundation (Prithvi-EO-2 / Clay)",
    "priority": "P6",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.masked_reconstruction",
      "objective.self_distillation"
    ],
    "taskHeads": [
      "head.semantic_segmentation",
      "head.embedding_pooling"
    ],
    "modelTypes": [
      "prithvi_eo",
      "clay_v1_5",
      "geovit+dofa"
    ],
    "architectures": [
      "PrithviEO2Model",
      "ClayMAEModel"
    ],
    "tensorPatterns": [
      "temporal_coords",
      "location_coords",
      "dynamic_embed"
    ],
    "pipelineTags": [
      "feature-extraction"
    ],
    "repoKeywords": [
      "prithvi-eo",
      "clay-foundation",
      "geospatial-foundation",
      "terramind",
      "prithvi",
      "made-with-clay"
    ],
    "stages": [
      {
        "id": "gfm_dyn",
        "label": "Dynamic-GSD Multi-Sensor Input Stem (Scale-MAE / Clay / DOFA)",
        "badge": "DYNAMIC-GSD + WAVE",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, N_p, D]",
        "formula": "Z_0 = DynamicHyperConv(Img, wavelengths_nm) + GSD_PosEnc(meters_per_px)",
        "summary": "Uses dynamic weight-generating hypernetworks conditioned on band physical wavelengths (nm) and Ground Sample Distance (0.3m..30m) so one model reads ANY satellite sensor.",
        "subModules": [
          "HyperNet Wavelength Weights",
          "Metric GSD Scale Emb",
          "Any-Sensor Channel Count"
        ],
        "tensorPatterns": [
          "patch_embed",
          "wavelength_enc"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "gfm_vit",
        "label": "Scale-Consistent Earth Observation MAE / JEPA ViT Stack",
        "badge": "EARTH FOUNDATION VIT",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_p, D]",
        "formula": "H = Transformer_L(Z_0 + LatLonSphericalPos + TemporalTimeEmb)",
        "summary": "Attends across spectral, spatial, geographic latitude/longitude, and seasonal axes learned across global petabyte Earth archives.",
        "subModules": [
          "Multi-Modal Earth MHSA",
          "Geo+Time Spherical Bias",
          "MAE Pretrained FFN"
        ],
        "tensorPatterns": [
          "blocks"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "depth",
        "defaultRepeatCount": 24,
        "edgesFrom": [
          "gfm_dyn"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "gfm_dec",
        "label": "Optional Multi-Resolution Reconstruction / UPerNet Dense Adapter",
        "badge": "GEO TASK ADAPTER",
        "opKind": "conv",
        "componentKind": "unet_up",
        "shapeExpr": "[B, D, H/4, W/4]",
        "formula": "F_task = GeoTaskAdapter(MultiLayerFeatures(H))",
        "summary": "Adapts frozen or fine-tuned Earth foundation embeddings cleanly to arbitrary segmentation, object detection, or regression tasks.",
        "subModules": [
          "Intermediate ViT Collect",
          "Spectral / Spatial Up",
          "Few-Shot Geo Adapt"
        ],
        "tensorPatterns": [
          "decoder",
          "neck"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 3,
        "edgesFrom": [
          "gfm_vit"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "gfm_head",
        "label": "Global Vector Embeddings, Segmentation & Earth Analytics Head",
        "badge": "GLOBAL ANALYTICS OUT",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, Out_dim]",
        "formula": "y = EarthTaskHead(F_task)",
        "summary": "Drives planetary biomass estimation, solar farm mapping, methane plume tracking, and global land-use embeddings.",
        "subModules": [
          "Task-Specific Projection",
          "Geo-Referenced Preds",
          "Planetary Scale Ready"
        ],
        "tensorPatterns": [
          "head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "gfm_dec"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "libraryNames": [
      "terratorch"
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "geospatial.spatio_temporal_graph",
    "domainFamily": "geospatial",
    "title": "Geo-Station Network Spatio-Temporal GNN (PM2.5 Air / Weather Stations)",
    "priority": "P6",
    "status": "declarative_preview",
    "taskHeads": [
      "head.forecast_point"
    ],
    "modelTypes": [
      "station_gnn",
      "air_quality_gnn"
    ],
    "architectures": [
      "GeoStationGNNModel",
      "AirQualityGraphModel"
    ],
    "tensorPatterns": [
      "geo_edges",
      "wind_advection",
      "temporal_gru"
    ],
    "pipelineTags": [
      "time-series-forecasting"
    ],
    "repoKeywords": [
      "station-gnn",
      "air-quality",
      "pm25-gnn"
    ],
    "stages": [
      {
        "id": "gst_in",
        "label": "Station / Catchment Geographic Graph Builder (Lat/Lon + Elevation Edges)",
        "badge": "GEO STATION GRAPH",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, N_stations, T, D]",
        "formula": "V_0, E_{ij} = StationFeatures, GeoEdgeAttr(dist_km, bearing, slope)",
        "summary": "Connects weather stations, stream gauges, or seismic sensors across physical terrain topology with distance and elevation-drop edges.",
        "subModules": [
          "Station Time Series Lift",
          "Terrain Slope/Dist Edges",
          "Spatial Harmonic Coords"
        ],
        "tensorPatterns": [
          "node_enc",
          "edge_enc"
        ],
        "previewKind": "causal",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "gst_temp",
        "label": "Dilated Causal Temporal Sequence Encoder Per Geo Node",
        "badge": "STATION TEMPORAL",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, N_stations, T, D]",
        "formula": "H_t = TemporalConvOrGRU(V_0) [Captures diurnal & runoff lags]",
        "summary": "Models rainfall-runoff travel lags, tidal periods, or seismic P/S-wave arrival patterns along each gauge timeline.",
        "subModules": [
          "Diurnal Temporal Filter",
          "Per-Station GRU / Conv",
          "Lag Sequence Carry"
        ],
        "tensorPatterns": [
          "temporal_net"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 3,
        "edgesFrom": [
          "gst_in"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "gst_mp",
        "label": "Anisotropic Directional Spatial Message Passing (Wind / River Flow)",
        "badge": "DIRECTED GEO MPNN",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[B, N_stations, T, D]",
        "formula": "H_{st} = Sum_{u -> v} EdgeAttrMP(h_u, e_{u->v}) [Upstream -> Downstream]",
        "summary": "Propagates hydrological watershed runoff strictly downstream or pollution plumes along prevailing wind vector fields.",
        "subModules": [
          "Directional River/Wind MP",
          "Terrain Elevation Gate",
          "Spatiotemporal Skip"
        ],
        "tensorPatterns": [
          "gnn_layers"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "gst_temp"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "gst_head",
        "label": "Distributed Geo-Sensor Flood, Air Quality & Seismic Warning Head",
        "badge": "GEO FORECAST HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_stations, H_pred]",
        "formula": "Y_hat_station = StationHorizonMLP(H_{st})",
        "summary": "Outputs station-level and interpolated grid risk forecasts for early flood warning, wildfire smoke dispersion, and earthquake shakemaps.",
        "subModules": [
          "Horizon Linear Readout",
          "Uncertainty Quantiles",
          "Regional Warning Alert"
        ],
        "tensorPatterns": [
          "out_proj"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "gst_mp"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  }
] as SubfamilyCatalogEntry[]
