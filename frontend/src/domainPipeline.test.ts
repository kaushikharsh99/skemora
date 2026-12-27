import { beforeAll, describe, it, expect } from 'vitest'
import { preloadAllSubfamilies } from './modular/subfamilies/registry'
import {
  DOMAIN_FAMILIES,
  classifyDomainArchitecture,
  collapseSubConfigModelType,
  extractPerLayerSchedule,
  getCatalogSubfamilies,
  inferQuantization,
  inferTaskHeads,
  unwrapCompositeConfig,
} from './engine/domains'
import { parseConfig } from './engine/spec'
import { compileBlockGraphFromSpec } from './modular/graph'
import { buildSemanticTree } from './engine/semantic/tree'
import { computeDiagramLayout } from './engine/semantic/layout'
import { renderSemanticDiagram } from './engine/semantic/render'
import { buildModelAtlas } from './visualization/diagram/atlas/buildAtlas'
import { buildFlowTimeline } from './engine/semantic/flowSimulation'
import { getWalkthroughSteps } from './engine/semantic/walkthroughSteps'
import { narrateStage } from './visualization/diagram/scene3dNarration'
import { buildStructuralArchSpec } from './engine/structural/structuralGraph'
import { buildStructuralSemanticTree, computeStructuralDiagramLayout } from './engine/structural/structuralSemantic'
import type { DomainFamilyId } from './engine/domains/types'
import type { WorkspaceState } from './engine/semantic/types'

const ALL_18_FAMILIES: DomainFamilyId[] = [
  'text',
  'vision',
  'video',
  'audio',
  'multimodal',
  'spatial_3d',
  'time_series',
  'graph',
  'tabular',
  'recommendation',
  'science_physics',
  'bio_omics',
  'robotics_control',
  'world_models',
  'geospatial',
  'medical',
  'biosignal',
  'classical_ml',
]

const REPRESENTATIVE_FIXTURES: Record<DomainFamilyId, { cfg: Record<string, any>; modelId: string }> = {
  text: {
    modelId: 'Qwen/Qwen3-0.6B',
    cfg: { model_type: 'qwen3', architectures: ['Qwen3ForCausalLM'], hidden_size: 1024, num_hidden_layers: 28, num_attention_heads: 16, num_key_value_heads: 8, intermediate_size: 3072, vocab_size: 151936 },
  },
  vision: {
    modelId: 'google/vit-base-patch16-224',
    cfg: { model_type: 'vit', architectures: ['ViTForImageClassification'], hidden_size: 768, num_hidden_layers: 12, num_attention_heads: 12, intermediate_size: 3072, image_size: 224, patch_size: 16 },
  },
  video: {
    modelId: 'MCG-NJU/videomae-base',
    cfg: { model_type: 'videomae', architectures: ['VideoMAEForVideoClassification'], hidden_size: 768, num_hidden_layers: 12, num_attention_heads: 12, num_frames: 16, tubelet_size: 2 },
  },
  audio: {
    modelId: 'openai/whisper-small',
    cfg: { model_type: 'whisper', architectures: ['WhisperForConditionalGeneration'], d_model: 768, encoder_layers: 12, decoder_layers: 12, num_mel_bins: 80, vocab_size: 51865 },
  },
  multimodal: {
    modelId: 'Qwen/Qwen2.5-VL-7B-Instruct',
    cfg: {
      model_type: 'qwen2_5_vl',
      architectures: ['Qwen2_5_VLForConditionalGeneration'],
      vision_config: { hidden_size: 1280, depth: 32, num_heads: 16, patch_size: 14, spatial_merge_size: 2 },
      text_config: { model_type: 'qwen2_5_vl_text', hidden_size: 3584, num_hidden_layers: 28, num_attention_heads: 28, num_key_value_heads: 4, intermediate_size: 18944, vocab_size: 152064 },
    },
  },
  spatial_3d: {
    modelId: 'naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt',
    cfg: { model_type: 'dust3r', architectures: ['AsymmetricCroCo3DStereo'], hidden_size: 1024, num_hidden_layers: 12 },
  },
  time_series: {
    modelId: 'autogluon/chronos-2',
    cfg: { model_type: 't5', architectures: ['Chronos2Model'], chronos_config: { context_length: 8192, input_patch_size: 16 }, d_model: 768, d_ff: 3072, d_kv: 64, num_heads: 12, num_layers: 12, vocab_size: 2 },
  },
  graph: {
    modelId: 'clefourrier/graphormer-base-pcqm4mv1',
    cfg: { model_type: 'graphormer', architectures: ['GraphormerForGraphClassification'], embedding_dim: 768, num_hidden_layers: 12, num_attention_heads: 32 },
  },
  tabular: {
    modelId: 'Prior-Labs/TabPFN-v2-clf',
    cfg: { model_type: 'tabpfn', hidden_size: 512, num_layers: 12, num_features: 100, max_num_classes: 10 },
  },
  recommendation: {
    modelId: 'demo/sasrec-movie-ranker',
    cfg: { model_type: 'sasrec', hidden_size: 256, num_hidden_layers: 4, user_embedding_dim: 256, item_embedding_dim: 256 },
  },
  science_physics: {
    modelId: 'google/weathernext2-mesh',
    cfg: { model_type: 'weathernext2', hidden_size: 512, num_layers: 16, mesh_splits: 6, noise_channels: 16 },
  },
  bio_omics: {
    modelId: 'facebook/esmfold_v1',
    cfg: { model_type: 'esmfold2', architectures: ['ESMFold2'], hidden_size: 1024, pairwise_hidden_size: 128, num_hidden_layers: 48 },
  },
  robotics_control: {
    modelId: 'physical-intelligence/pi05-base',
    cfg: { model_type: 'pi05', hidden_size: 1024, num_hidden_layers: 18, chunk_size: 50, max_action_dim: 32 },
  },
  world_models: {
    modelId: 'facebook/vjepa2-vitl-fpc64-256',
    cfg: { model_type: 'vjepa2', hidden_size: 1024, num_hidden_layers: 24, predictor_embed_dim: 384, predictor_depth: 12 },
  },
  geospatial: {
    modelId: 'ibm-nasa-geospatial/Prithvi-EO-2.0',
    cfg: { model_type: 'prithvi', hidden_size: 768, num_hidden_layers: 12, num_bands: 6, wavelengths: [0.49, 0.56, 0.66, 0.86, 1.61, 2.2] },
  },
  medical: {
    modelId: 'MONAI/swinunetr-btcv',
    cfg: { model_type: 'swinunetr', hidden_size: 768, num_hidden_layers: 12, spatial_dims: 3, in_channels: 1, out_channels: 14 },
  },
  biosignal: {
    modelId: 'wanglab/ecg-fm-base',
    cfg: { model_type: 'ecg_fm', hidden_size: 768, num_hidden_layers: 12, num_leads: 12, sampling_rate_hz: 500 },
  },
  classical_ml: {
    modelId: 'demo/xgboost-fraud-classifier',
    cfg: { model_type: 'xgboost', library_name: 'xgboost', n_estimators: 250, max_depth: 6, learning_rate: 0.05 },
  },
}

describe('18 Level-One Domain Family Automatic Pipeline (P0)', () => {
  beforeAll(async () => {
    await preloadAllSubfamilies()
  })

  it('registers all 18 canonical domain families (17 neural + 1 optional classical_ml)', () => {
    expect(DOMAIN_FAMILIES.length).toBe(18)
    const ids = DOMAIN_FAMILIES.map(f => f.id)
    for (const fam of ALL_18_FAMILIES) {
      expect(ids).toContain(fam)
    }
    const optionalCount = DOMAIN_FAMILIES.filter(f => f.isOptional).length
    expect(optionalCount).toBe(1)
    expect(getCatalogSubfamilies().length).toBeGreaterThanOrEqual(30)
  })

  it('routes every one of the 18 domain families end-to-end through 2D, 3D Atlas, and Watch Live Explanation', () => {
    const state: WorkspaceState = {
      preset: 2,
      expandedIds: new Set(),
      collapsedIds: new Set(),
      selectedLayer: 0,
      selectedVisionLayer: 0,
      selectedNodeId: null,
      focusedNodeId: null,
    }

    for (const fam of ALL_18_FAMILIES) {
      const { cfg, modelId } = REPRESENTATIVE_FIXTURES[fam]
      const spec = parseConfig(cfg, modelId)
      expect(spec.domainClassification?.domainFamily).toBe(fam)

      const ir = compileBlockGraphFromSpec(spec, { selectedLayer: 0, selectedVisionLayer: 0 })
      expect(ir.domainClassification?.domainFamily).toBe(fam)

      const tree = buildSemanticTree(spec, [], 0, 0)
      expect(tree.children?.length).toBeGreaterThan(0)

      const layout = computeDiagramLayout(tree, spec, state)
      expect(layout.rootNodes.length).toBeGreaterThan(0)

      const svg = renderSemanticDiagram(layout, spec, state)
      expect(svg).toContain('<svg')

      const atlas = buildModelAtlas(spec, {
        preset: 2,
        depth: 'compact',
        selectedLayer: 0,
        selectedVisionLayer: 0,
        grid: null,
        tokens: [{ text: '<s>', tokenId: 1 }],
      })
      expect(atlas.blocks.length).toBeGreaterThan(0)
      expect(atlas.sections.length).toBeGreaterThan(0)

      const flow = buildFlowTimeline(spec, tree, layout, {
        prompt: 'Sample input',
        preset: 2,
        selectedLayer: 0,
        selectedVisionLayer: 0,
      })
      expect(flow.length).toBeGreaterThan(0)

      const tour = getWalkthroughSteps(spec, tree, layout, 2, 0, 0)
      expect(tour.length).toBeGreaterThan(0)
      expect(tour[0].formula.length).toBeGreaterThan(0)
    }
  })

  it('handles P0 upgrades: composite wrappers, sub-config collapse, per-layer schedules, manifests, task heads, quantization & auto_map', () => {
    // 1. Sub-config collapse
    expect(collapseSubConfigModelType('llama_text_model')).toBe('llama')
    expect(collapseSubConfigModelType('siglip2_vision_model')).toBe('siglip2')

    // 2. Composite wrapper unwrapping
    const unwrapped = unwrapCompositeConfig({
      model_type: 'vision-encoder-decoder',
      architectures: ['VisionEncoderDecoderModel'],
      encoder: { model_type: 'vit', hidden_size: 768 },
      decoder: { model_type: 'roberta', hidden_size: 768, num_hidden_layers: 12, vocab_size: 50000 },
    })
    expect(unwrapped.isCompositeWrapper).toBe(true)
    expect(unwrapped.collapsedSubConfigs).toEqual(['vit', 'roberta'])
    expect(unwrapped.effectiveConfig.hidden_size).toBe(768)

    // 3. Per-layer heterogeneous schedule
    const sched = extractPerLayerSchedule({
      layer_types: ['linear_attention', 'full_attention'],
      num_attention_heads_per_layer: [16, 32],
      num_key_value_heads_per_layer: [4, 8],
      mlp_layer_types: ['dense', 'moe'],
      mtp_layer_types: ['mtp'],
    })
    expect(sched.hasHeterogeneousSchedule).toBe(true)
    expect(sched.kvHeadsPerLayer).toEqual([4, 8])

    // 4. Quantization & auto_map & task heads
    const quant = inferQuantization({ quantization_config: { quant_method: 'awq', bits: 4, group_size: 128 } })
    expect(quant).toEqual({ method: 'awq', bits: 4, groupSize: 128 })
    expect(inferTaskHeads({ architectures: ['Qwen3ForSequenceClassification'] }, 'BAAI/bge-reranker-v2')).toContain(
      'head.cross_encoder_score'
    )
    expect(inferTaskHeads({ architectures: ['DetrForObjectDetection'] }, 'facebook/detr-resnet-50')).toContain(
      'head.object_detection'
    )

    const customCodeRes = classifyDomainArchitecture({
      rawConfig: { model_type: 'qwen3', auto_map: { AutoModelForCausalLM: 'modeling_custom.CustomLM' }, hidden_size: 1024, num_hidden_layers: 12 },
      modelId: 'custom/repo',
    })
    expect(customCodeRes.classification.requiresTrustRemoteCode).toBe(true)

    // 5. Library manifest classification (Diffusers / Sentence-Transformers / PEFT)
    const diffRes = classifyDomainArchitecture({
      modelIndex: { _class_name: 'WanImageToVideoPipeline' },
      modelId: 'Wan-AI/Wan2.1-I2V',
    })
    expect(diffRes.classification.domainFamily).toBe('video')
    expect(diffRes.classification.inspectionMode).toBe('structural_checkpoint_tree')

    const stRes = classifyDomainArchitecture({
      modulesJson: [{ type: 'sentence_transformers.models.Transformer' }, { type: 'sentence_transformers.models.Pooling' }],
      modelId: 'sentence-transformers/all-MiniLM-L6-v2',
    })
    expect(stRes.classification.domainFamily).toBe('text')
    expect(stRes.classification.confidence).toBe('manifest')

    const peftRes = classifyDomainArchitecture({
      adapterConfig: { peft_type: 'LORA', base_model_name_or_path: 'meta-llama/Llama-3.1-8B' },
      modelId: 'demo/my-lora-adapter',
    })
    expect(peftRes.classification.domainFamily).toBe('text')
    expect(peftRes.classification.confidence).toBe('manifest')
  })

  it('Batch 1: renders all 28 P1+P2 Multimodal & Audio subfamilies across 2D, 3D Atlas, and Watch Live Explanation', () => {
    const state: WorkspaceState = {
      preset: 2,
      expandedIds: new Set(),
      collapsedIds: new Set(),
      selectedLayer: 0,
      selectedVisionLayer: 0,
      selectedNodeId: null,
      focusedNodeId: null,
    }

    const batch1Cases: Array<[string, Record<string, any>]> = [
      // Remaining P1 (10)
      ['text.sparse_indexer_llm', { model_type: 'deepseek_v32', hidden_size: 4096, num_hidden_layers: 32, num_attention_heads: 32, index_topk: 2048, vocab_size: 129280 }],
      ['text.hybrid_linear_attention', { model_type: 'olmo_hybrid', hidden_size: 2048, num_hidden_layers: 24, num_attention_heads: 16, layer_types: ['linear_attention', 'full_attention'], vocab_size: 100278 }],
      ['vision.hierarchical_transformer', { model_type: 'swin', hidden_size: 768, num_hidden_layers: 12, image_size: 224, patch_size: 4, depths: [2, 2, 6, 2], num_heads: [3, 6, 12, 24] }],
      ['vision.windowed_plus_global_vit', { model_type: 'vitdet', hidden_size: 768, num_hidden_layers: 12, num_attention_heads: 12, image_size: 1024, patch_size: 16 }],
      ['vision.modern_cnn', { model_type: 'convnextv2', hidden_sizes: [96, 192, 384, 768], depths: [3, 3, 27, 3] }],
      ['vision.residual_cnn', { model_type: 'resnet', architectures: ['ResNetForImageClassification'], hidden_sizes: [256, 512, 1024, 2048] }],
      ['vision.mobile_inverted_cnn', { model_type: 'mobilenet_v4', architectures: ['MobileNetV4ForImageClassification'], hidden_size: 960, num_hidden_layers: 16 }],
      ['multimodal.dual_contrastive', { model_type: 'clap', architectures: ['ClapModel'], hidden_size: 512, num_hidden_layers: 12 }],
      ['multimodal.early_fusion_moe_vlm', { model_type: 'llama4', architectures: ['Llama4ForConditionalGeneration'], hidden_size: 5120, num_hidden_layers: 48 }],
      ['time_series.encoder_forecaster', { model_type: 'moirai', hidden_size: 768, num_layers: 12, vocab_size: 10 }],
      // P2 Multimodal (8)
      ['multimodal.vision_encoder_decoder', { model_type: 'donut', is_encoder_decoder: true, hidden_size: 768, num_hidden_layers: 4, vocab_size: 57525 }],
      ['multimodal.audio_language_model', { model_type: 'qwen2_audio', architectures: ['Qwen2AudioForConditionalGeneration'], hidden_size: 4096, num_hidden_layers: 32 }],
      ['multimodal.thinker_talker_omni', { model_type: 'qwen2_5_omni', architectures: ['Qwen2_5OmniModel'], hidden_size: 3584, num_hidden_layers: 28 }],
      ['multimodal.unified_any_to_any', { model_type: 'chameleon', architectures: ['ChameleonForConditionalGeneration'], hidden_size: 4096, num_hidden_layers: 32, vocab_size: 65536 }],
      ['multimodal.multi_vision_backbone', { model_type: 'deepseek_vl_hybrid', hidden_size: 4096, num_hidden_layers: 28 }],
      ['multimodal.layout_aware_document', { model_type: 'layoutlmv3', architectures: ['LayoutLMv3ForTokenClassification'], hidden_size: 768, num_hidden_layers: 12 }],
      ['multimodal.qformer_bridge', { model_type: 'blip-2', architectures: ['Blip2ForConditionalGeneration'], num_query_tokens: 32, hidden_size: 768 }],
      ['multimodal.perceiver_resampler', { model_type: 'idefics2_resampler', resampler_n_latents: 64, resampler_depth: 6, hidden_size: 1024 }],
      // P2 Audio (10)
      ['audio.asr_seq2seq', { model_type: 'whisper', architectures: ['WhisperForConditionalGeneration'], d_model: 768, encoder_layers: 12, decoder_layers: 12, num_mel_bins: 80 }],
      ['audio.waveform_ssl_encoder', { model_type: 'wavlm', architectures: ['WavLMModel'], hidden_size: 768, num_hidden_layers: 12 }],
      ['audio.conformer_transducer', { model_type: 'parakeet_tdt', hidden_size: 1024, num_hidden_layers: 24 }],
      ['audio.fastconformer_aed', { model_type: 'canary', architectures: ['CanaryForConditionalGeneration'], hidden_size: 1024, encoder_layers: 24, decoder_layers: 8 }],
      ['audio.mel_patch_encoder', { model_type: 'beats', architectures: ['ASTForAudioClassification'], hidden_size: 768, num_hidden_layers: 12 }],
      ['audio.neural_codec_rvq_fsq', { model_type: 'mimi', architectures: ['MimiModel'], hidden_size: 512, num_quantizers: 8 }],
      ['audio.ar_codec_tts_music', { model_type: 'musicgen', architectures: ['MusicgenForConditionalGeneration'], hidden_size: 1024, num_hidden_layers: 24 }],
      ['audio.conversational_speech_ar', { model_type: 'csm', architectures: ['CsmForConditionalGeneration'], hidden_size: 1024, num_hidden_layers: 16 }],
      ['audio.flow_diffusion_tts', { model_type: 'f5_tts', hidden_size: 1024, num_layers: 22 }],
      ['audio.neural_vocoder', { model_type: 'bigvgan', upsample_rates: [8, 8, 2, 2], n_layer: 6, hidden_size: 512 }],
    ]

    for (const [expectedSubfamily, cfg] of batch1Cases) {
      const spec = parseConfig(cfg, `test/${expectedSubfamily}`)
      expect(spec.domainClassification?.subfamilyId).toBe(expectedSubfamily)
      const tree = buildSemanticTree(spec, [], 0, 0)
      const layout = computeDiagramLayout(tree, spec, state)
      const svg = renderSemanticDiagram(layout, spec, state)
      expect(svg).toContain('<svg')

      const atlas = buildModelAtlas(spec, {
        preset: 2,
        depth: 'compact',
        selectedLayer: 0,
        selectedVisionLayer: 0,
        grid: null,
        tokens: [{ text: '<s>', tokenId: 1 }],
      })
      expect(atlas.blocks.length).toBeGreaterThan(0)
      expect(atlas.sections.length).toBeGreaterThan(0)
      expect(atlas.flows.size).toBeGreaterThan(0)

      const flow = buildFlowTimeline(spec, tree, layout, {
        prompt: 'Sample test',
        preset: 2,
        selectedLayer: 0,
        selectedVisionLayer: 0,
      })
      expect(flow.length).toBeGreaterThan(0)

      const tour = getWalkthroughSteps(spec, tree, layout, 2, 0, 0)
      expect(tour.length).toBeGreaterThan(0)
      expect(tour[0].formula.length).toBeGreaterThan(0)
    }

    // Verify P1 alias resolution (Qwen2-MoE, EuroBERT, Marian, DeiT, SmolVLM, Aria)
    expect(parseConfig({ model_type: 'qwen2_moe', hidden_size: 2048, num_hidden_layers: 24, num_attention_heads: 16, num_experts: 60 }, 'qwen2moe').domainClassification?.subfamilyId).toBe('text.causal_moe')
    expect(parseConfig({ model_type: 'eurobert', hidden_size: 768, num_hidden_layers: 12, num_attention_heads: 12 }, 'eurobert').domainClassification?.subfamilyId).toBe('text.encoder_only_rope')
    expect(parseConfig({ model_type: 'marian', is_encoder_decoder: true, d_model: 512, encoder_layers: 6, decoder_layers: 6, encoder_attention_heads: 8, decoder_attention_heads: 8, vocab_size: 32000 }, 'marian').domainClassification?.subfamilyId).toBe('text.encoder_decoder')
  })

  it('Batch 2: renders all 28 P2 Diffusion + P3 Vision + P3 Video subfamilies across 2D, 3D Atlas, and Watch Live Explanation', () => {
    const state: WorkspaceState = {
      preset: 2,
      expandedIds: new Set(),
      collapsedIds: new Set(),
      selectedLayer: 0,
      selectedVisionLayer: 0,
      selectedNodeId: null,
      focusedNodeId: null,
    }

    const batch2Cases: Array<[string, Record<string, any>]> = [
      // P2 Diffusion (8)
      ['vision.diffusion_latent_unet', { _class_name: 'UNet2DConditionModel', cross_attention_dim: 2048, layers_per_block: 2 }],
      ['vision.diffusion_mmdit_flow_matching', { _class_name: 'FluxTransformer2DModel', joint_attention_dim: 4096, num_layers: 19, num_single_layers: 38 }],
      ['vision.diffusion_class_dit', { _class_name: 'PixArtTransformer2DModel', num_embeds_ada_norm: 1000, num_layers: 28 }],
      ['vision.diffusion_linear_attention_dit', { _class_name: 'SanaTransformer2DModel', patch_size: 1, caption_channels: 2304, num_layers: 20 }],
      ['video.diffusion_dit_flow_generation', { _class_name: 'WanTransformer3DModel', rope_axes_dim: [16, 56, 56], num_layers: 30 }],
      ['video.diffusion_unet_temporal', { _class_name: 'UNetSpatioTemporalConditionModel', num_frames: 25, layers_per_block: 2 }],
      ['vision.diffusion_spatial_control_adapters', { _class_name: 'ControlNetModel', controlnet_conditioning_channel_order: 'rgb', layers_per_block: 2 }],
      ['vision.diffusion_vae_tokenizer', { _class_name: 'AutoencoderKL', latent_channels: 4, scaling_factor: 0.18215, layers_per_block: 2 }],
      // P3 Vision (15)
      ['vision.promptable_segmentation', { model_type: 'sam2', architectures: ['Sam2Model'], vision_config: { hidden_size: 768, num_hidden_layers: 12 }, mask_decoder_config: {} }],
      ['vision.object_detection_set', { model_type: 'rt_detr_v2', architectures: ['RTDetrV2ForObjectDetection'], d_model: 256, num_queries: 300, encoder_layers: 1, decoder_layers: 6 }],
      ['vision.open_vocab_detection', { model_type: 'grounding-dino', architectures: ['GroundingDinoForObjectDetection'], d_model: 256, encoder_layers: 6 }],
      ['vision.dense_segmentation', { model_type: 'mask2former', architectures: ['Mask2FormerForUniversalSegmentation'], hidden_size: 256, decoder_layers: 9 }],
      ['vision.encoder_only_mask_transformer', { model_type: 'eomt', architectures: ['EomtForUniversalSegmentation'], hidden_size: 768, num_hidden_layers: 24 }],
      ['vision.depth_estimation_and_dpt', { model_type: 'depth_anything', architectures: ['DepthAnythingForDepthEstimation'], hidden_size: 768, reassemble_factors: [4, 2, 1, 0.5] }],
      ['vision.masked_image_reconstruction', { model_type: 'vit_mae', architectures: ['ViTMAEForPreTraining'], hidden_size: 768, num_hidden_layers: 12, decoder_num_hidden_layers: 8 }],
      ['vision.multi_teacher_foundation', { model_type: 'radio', architectures: ['RADIOModel'], hidden_size: 1024, num_hidden_layers: 24 }],
      ['vision.ocr_pipeline_models', { model_type: 'pp_doclayout_v3', architectures: ['PPDocLayoutV2ForObjectDetection'], hidden_size: 256, num_hidden_layers: 6 }],
      ['vision.pose_keypoint', { model_type: 'sapiens2', architectures: ['Sapiens2ForPoseEstimation'], hidden_size: 1024, num_hidden_layers: 24, num_key_value_heads_per_layer: [8, 16] }],
      ['vision.keypoint_matching', { model_type: 'lightglue', architectures: ['LightGlueForKeypointMatching'], hidden_size: 256, num_hidden_layers: 9 }],
      ['vision.image_restoration', { model_type: 'restormer', hidden_size: 48, num_hidden_layers: 8 }],
      ['vision.super_resolution', { model_type: 'swin2sr', architectures: ['Swin2SRForImageSuperResolution'], hidden_size: 180, upscale: 4 }],
      ['vision.image_tokenizer_vq', { model_type: 'emu3_vqgan', architectures: ['Emu3VQVAE'], hidden_size: 256, num_hidden_layers: 4 }],
      ['vision.in_context_segmentation', { model_type: 'seggpt', architectures: ['SegGptForImageSegmentation'], hidden_size: 1024, num_hidden_layers: 24 }],
      // P3 Video (5)
      ['video.factorized_spatiotemporal_transformer', { model_type: 'timesformer', architectures: ['TimesformerForVideoClassification'], hidden_size: 768, num_hidden_layers: 12 }],
      ['video.joint_spatiotemporal_transformer', { model_type: 'vivit', architectures: ['VivitForVideoClassification'], hidden_size: 768, num_layers: 12, tubelet_size: [2, 16, 16] }],
      ['video.masked_video_pretraining', { model_type: 'videomae', architectures: ['VideoMAEForPreTraining'], hidden_size: 768, num_hidden_layers: 12, decoder_num_hidden_layers: 4 }],
      ['video.cnn_3d', { model_type: 'slowfast', architectures: ['SlowFastModel'], hidden_size: 2048, num_hidden_layers: 4 }],
      ['video.hierarchical_window_transformer', { model_type: 'video_swin', architectures: ['VideoSwinModel'], hidden_size: 768, num_hidden_layers: 12 }],
    ]

    for (const [expectedSubfamily, cfg] of batch2Cases) {
      const spec = parseConfig(cfg, `test/${expectedSubfamily}`)
      expect(spec.domainClassification?.subfamilyId).toBe(expectedSubfamily)
      const tree = buildSemanticTree(spec, [], 0, 0)
      const layout = computeDiagramLayout(tree, spec, state)
      const svg = renderSemanticDiagram(layout, spec, state)
      expect(svg).toContain('<svg')

      const atlas = buildModelAtlas(spec, {
        preset: 2,
        depth: 'compact',
        selectedLayer: 0,
        selectedVisionLayer: 0,
        grid: null,
        tokens: [{ text: '<s>', tokenId: 1 }],
      })
      expect(atlas.blocks.length).toBeGreaterThan(0)
      expect(atlas.sections.length).toBeGreaterThan(0)
      expect(atlas.flows.size).toBeGreaterThan(0)

      const flow = buildFlowTimeline(spec, tree, layout, {
        prompt: 'Sample test',
        preset: 2,
        selectedLayer: 0,
        selectedVisionLayer: 0,
      })
      expect(flow.length).toBeGreaterThan(0)

      const tour = getWalkthroughSteps(spec, tree, layout, 2, 0, 0)
      expect(tour.length).toBeGreaterThan(0)
      expect(tour[0].formula.length).toBeGreaterThan(0)
    }
  })

  it('Batch 3: renders all 28 P3 Sequence/Streaming + P4 Audio/Diffusion + Time Series subfamilies across 2D, 3D Atlas, and Watch Live Explanation', () => {
    const state: WorkspaceState = {
      preset: 2,
      expandedIds: new Set(),
      collapsedIds: new Set(),
      selectedLayer: 0,
      selectedVisionLayer: 0,
      selectedNodeId: null,
      focusedNodeId: null,
    }

    const batch3Cases: Array<[string, Record<string, any>]> = [
      // Remaining P3 (9)
      ['video.streaming_memory', { model_type: 'sam2_video', architectures: ['Sam2VideoModel'], hidden_size: 256, num_layers: 4 }],
      ['text.pure_ssm_mamba', { model_type: 'mamba2', architectures: ['Mamba2ForCausalLM'], hidden_size: 2048, num_hidden_layers: 48 }],
      ['text.hybrid_ssm_transformer', { model_type: 'nemotron_h', architectures: ['NemotronHForCausalLM'], hidden_size: 4096, num_hidden_layers: 32, hybrid_override_pattern: 'M*M-' }],
      ['text.linear_rnn_xlstm', { model_type: 'recurrent_gemma', architectures: ['RecurrentGemmaForCausalLM'], hidden_size: 2560, num_hidden_layers: 26 }],
      ['text.causal_conv_hybrid', { model_type: 'lfm2', architectures: ['Lfm2ForCausalLM'], hidden_size: 2048, num_hidden_layers: 16 }],
      ['text.efficient_attention_encoder', { model_type: 'longformer', architectures: ['LongformerModel'], hidden_size: 768, num_hidden_layers: 12, attention_window: 512 }],
      ['text.encoder_conv_mixers', { model_type: 'convbert', architectures: ['ConvBertModel'], hidden_size: 768, num_hidden_layers: 12 }],
      ['text.encoder_decoder_moe', { model_type: 'switch_transformers', architectures: ['SwitchTransformersForConditionalGeneration'], d_model: 768, num_layers: 12, num_decoder_layers: 12 }],
      ['text.encoder_decoder_llm_adapted', { model_type: 't5gemma2', architectures: ['T5Gemma2ForConditionalGeneration'], hidden_size: 2048, num_hidden_layers: 18 }],
      // P4 Audio & Diffusion Refinements (5)
      ['audio.diffusion_latent_and_dit', { _class_name: 'StableAudioDiTModel', num_layers: 24, sample_size: 1024 }],
      ['vision.diffusion_prior_cascade_unclip', { _class_name: 'PriorTransformer', num_layers: 20, embedding_dim: 768 }],
      ['vision.diffusion_masked_token_generator', { _class_name: 'UVit2DModel', num_layers: 22, hidden_size: 768 }],
      ['vision.diffusion_consistency_distilled', { model_type: 'sdxl_turbo', time_cond_proj_dim: 256, num_layers: 12 }],
      ['vision.diffusion_latent_upsampler_refiner', { _class_name: 'LTXLatentUpsamplerModel', upsample_factor: 2, num_layers: 8 }],
      // P4 Time Series (14)
      ['time_series.seq2seq_forecaster', { model_type: 'timesfm2_5', architectures: ['TimesFM25Model'], hidden_size: 1280, num_layers: 20 }],
      ['time_series.patch_transformer_forecaster', { model_type: 'patchtst', architectures: ['PatchTSTForPrediction'], d_model: 128, num_hidden_layers: 3, patch_length: 16 }],
      ['time_series.vanilla_probabilistic', { model_type: 'time_series_transformer', architectures: ['TimeSeriesTransformerForPrediction'], d_model: 64, encoder_layers: 4 }],
      ['time_series.informer_probsparse', { model_type: 'informer', architectures: ['InformerForPrediction'], d_model: 512, encoder_layers: 4, sampling_factor: 5 }],
      ['time_series.autoformer_decomp', { model_type: 'autoformer', architectures: ['AutoformerForPrediction'], d_model: 512, encoder_layers: 4, moving_average: 25 }],
      ['time_series.mlp_mixer_forecaster', { model_type: 'patchtsmixer', architectures: ['PatchTSMixerForPrediction'], d_model: 64, num_layers: 8 }],
      ['time_series.inverted_transformer', { model_type: 'itransformer', architectures: ['ITransformerForPrediction'], d_model: 512, num_hidden_layers: 4 }],
      ['time_series.temporal_cnn', { model_type: 'timesnet', architectures: ['TimesNetModel'], d_model: 64, num_layers: 6 }],
      ['time_series.recurrent_forecaster', { model_type: 'deepar', architectures: ['DeepARModel'], hidden_size: 128, num_layers: 3 }],
      ['time_series.state_space_forecaster', { model_type: 'time_mamba', architectures: ['TimeMambaModel'], d_model: 256, num_layers: 6 }],
      ['time_series.imputation_reconstruction', { model_type: 'saits', architectures: ['SAITSModel'], d_model: 256, num_layers: 4 }],
      ['time_series.anomaly_detection', { model_type: 'anomaly_transformer', architectures: ['AnomalyTransformerModel'], d_model: 512, num_layers: 3 }],
      ['time_series.event_point_process', { model_type: 'transformer_hawkes', architectures: ['TransformerHawkesModel'], d_model: 128, num_layers: 4 }],
      ['time_series.spatiotemporal_graph', { model_type: 'stgcn', architectures: ['STGCNModel'], hidden_size: 64, num_layers: 4 }],
    ]

    for (const [expectedSubfamily, cfg] of batch3Cases) {
      const spec = parseConfig(cfg, `test/${expectedSubfamily}`)
      expect(spec.domainClassification?.subfamilyId).toBe(expectedSubfamily)
      const tree = buildSemanticTree(spec, [], 0, 0)
      const layout = computeDiagramLayout(tree, spec, state)
      const svg = renderSemanticDiagram(layout, spec, state)
      expect(svg).toContain('<svg')

      const atlas = buildModelAtlas(spec, {
        preset: 2,
        depth: 'compact',
        selectedLayer: 0,
        selectedVisionLayer: 0,
        grid: null,
        tokens: [{ text: '<s>', tokenId: 1 }],
      })
      expect(atlas.blocks.length).toBeGreaterThan(0)
      expect(atlas.sections.length).toBeGreaterThan(0)
      expect(atlas.flows.size).toBeGreaterThan(0)

      const flow = buildFlowTimeline(spec, tree, layout, {
        prompt: 'Sample test',
        preset: 2,
        selectedLayer: 0,
        selectedVisionLayer: 0,
      })
      expect(flow.length).toBeGreaterThan(0)

      const tour = getWalkthroughSteps(spec, tree, layout, 2, 0, 0)
      expect(tour.length).toBeGreaterThan(0)
      expect(tour[0].formula.length).toBeGreaterThan(0)
    }
  })

  it('Batch 4: renders all 31 P4 Graph, Tabular & Recommendation subfamilies across 2D, 3D Atlas, and Watch Live Explanation', () => {
    const state: WorkspaceState = {
      preset: 2,
      expandedIds: new Set(),
      collapsedIds: new Set(),
      selectedLayer: 0,
      selectedVisionLayer: 0,
      selectedNodeId: null,
      focusedNodeId: null,
    }

    const batch4Cases: Array<[string, Record<string, any>]> = [
      // P4 Graph (14)
      ['graph.message_passing_gnn', { model_type: 'mpnn', hidden_size: 128, num_layers: 6 }],
      ['graph.graph_convolution', { model_type: 'gcn', hidden_size: 128, num_layers: 4 }],
      ['graph.graph_attention', { model_type: 'gatv2', hidden_size: 256, num_layers: 4 }],
      ['graph.inductive_neighborhood', { model_type: 'graphsage', hidden_size: 256, num_layers: 3 }],
      ['graph.graph_isomorphism', { model_type: 'gin', hidden_size: 256, num_layers: 5 }],
      ['graph.graph_transformer', { model_type: 'graphgps', hidden_size: 512, num_layers: 10 }],
      ['graph.heterogeneous_gnn', { model_type: 'hgt', hidden_size: 256, num_layers: 4 }],
      ['graph.temporal_dynamic_gnn', { model_type: 'tgn', hidden_size: 172, num_layers: 2 }],
      ['graph.geometric_equivariant_gnn', { model_type: 'egnn', hidden_size: 256, num_layers: 6 }],
      ['graph.knowledge_graph_embedding', { model_type: 'rotate', hidden_size: 500 }],
      ['graph.graph_autoencoder', { model_type: 'vgae', hidden_size: 64, num_layers: 2 }],
      ['graph.graph_generation', { model_type: 'digress', hidden_size: 256, num_layers: 8 }],
      ['graph.hierarchical_graph_pooling', { model_type: 'diffpool', hidden_size: 128, num_layers: 3 }],
      ['graph.hypergraph_network', { model_type: 'hgnn', hidden_size: 128, num_layers: 3 }],
      // P4 Tabular (8)
      ['tabular.feature_token_transformer', { model_type: 'ft_transformer', hidden_size: 192, num_layers: 4 }],
      ['tabular.row_column_pfn', { model_type: 'tabpfn_v2', hidden_size: 512, num_layers: 12, num_features: 100 }],
      ['tabular.residual_mlp', { model_type: 'mlp_plr', hidden_size: 256, num_layers: 4 }],
      ['tabular.sparse_attentive_decision', { model_type: 'tabnet', hidden_size: 128, num_layers: 5 }],
      ['tabular.deep_factorization', { model_type: 'xdeepfm', hidden_size: 256, num_layers: 3 }],
      ['tabular.differentiable_tree', { model_type: 'node_tabular', hidden_size: 512, num_layers: 4 }],
      ['tabular.self_supervised_pretraining', { model_type: 'scarf', hidden_size: 256, num_layers: 4 }],
      ['tabular.generative_synthesis', { model_type: 'tabddpm', hidden_size: 512, num_layers: 4 }],
      // P4 Recommendation (9)
      ['recommendation.two_tower_retrieval', { model_type: 'two_tower_rec', user_embedding_dim: 128, item_embedding_dim: 128 }],
      ['recommendation.deep_cross_network', { model_type: 'dcn_v2', hidden_size: 256, num_cross_layers: 4 }],
      ['recommendation.sequential_transformer', { model_type: 'sasrec', hidden_size: 128, num_hidden_layers: 2 }],
      ['recommendation.cross_encoder_ranker', { model_type: 'din', hidden_size: 128 }],
      ['recommendation.multi_task_ranking', { model_type: 'ple', hidden_size: 256, num_tasks: 3 }],
      ['recommendation.neural_interaction', { model_type: 'neumf', hidden_size: 64, num_layers: 3 }],
      ['recommendation.session_rnn', { model_type: 'gru4rec', hidden_size: 128, num_layers: 2 }],
      ['recommendation.graph_recommender', { model_type: 'lightgcn', hidden_size: 64, num_layers: 4 }],
      ['recommendation.generative_recommendation', { model_type: 'tiger', hidden_size: 256, num_layers: 6 }],
    ]

    for (const [expectedSubfamily, cfg] of batch4Cases) {
      const spec = parseConfig(cfg, `test/${expectedSubfamily}`)
      expect(spec.domainClassification?.subfamilyId).toBe(expectedSubfamily)
      const tree = buildSemanticTree(spec, [], 0, 0)
      const layout = computeDiagramLayout(tree, spec, state)
      const svg = renderSemanticDiagram(layout, spec, state)
      expect(svg).toContain('<svg')

      const atlas = buildModelAtlas(spec, {
        preset: 2,
        depth: 'compact',
        selectedLayer: 0,
        selectedVisionLayer: 0,
        grid: null,
        tokens: [{ text: '<s>', tokenId: 1 }],
      })
      expect(atlas.blocks.length).toBeGreaterThan(0)
      expect(atlas.sections.length).toBeGreaterThan(0)
      expect(atlas.flows.size).toBeGreaterThan(0)

      const flow = buildFlowTimeline(spec, tree, layout, {
        prompt: 'Sample test',
        preset: 2,
        selectedLayer: 0,
        selectedVisionLayer: 0,
      })
      expect(flow.length).toBeGreaterThan(0)

      const tour = getWalkthroughSteps(spec, tree, layout, 2, 0, 0)
      expect(tour.length).toBeGreaterThan(0)
      expect(tour[0].formula.length).toBeGreaterThan(0)
    }
  })

  it('Batch 5: renders all 28 P5 Spatial 3D, Bio/Omics & Protein-Text subfamilies across 2D, 3D Atlas, and Watch Live Explanation', () => {
    const state: WorkspaceState = {
      preset: 2,
      expandedIds: new Set(),
      collapsedIds: new Set(),
      selectedLayer: 0,
      selectedVisionLayer: 0,
      selectedNodeId: null,
      focusedNodeId: null,
    }

    const batch5Cases: Array<[string, Record<string, any>]> = [
      // P5 Spatial 3D (15)
      ['spatial_3d.multiview_reconstruction', { model_type: 'vggt', architectures: ['VGGTModel'], enc_depth: 24, num_layers: 12 }],
      ['spatial_3d.gaussian_splatting', { model_type: 'gaussian_splatting', sh_degree: 3, gaussian_dim: 3 }],
      ['spatial_3d.neural_radiance_field', { model_type: 'instant_ngp', hidden_size: 64, num_layers: 4 }],
      ['spatial_3d.3d_shape_generation', { model_type: 'trellis', hidden_size: 1024, num_layers: 24 }],
      ['spatial_3d.point_transformer', { model_type: 'point_transformer_v3', num_point_features: 6, num_layers: 10 }],
      ['spatial_3d.point_mlp', { model_type: 'pointnet2', hidden_size: 512, num_layers: 3 }],
      ['spatial_3d.sparse_voxel_cnn', { model_type: 'minkowski', voxel_size: 0.05, num_layers: 4 }],
      ['spatial_3d.voxel_transformer', { model_type: 'voxelnext', hidden_size: 256, num_layers: 4 }],
      ['spatial_3d.mesh_graph_network', { model_type: 'meshcnn', hidden_size: 256, num_layers: 4 }],
      ['spatial_3d.point_voxel_hybrid', { model_type: 'spvcnn', hidden_size: 256, num_layers: 4 }],
      ['spatial_3d.implicit_neural_field', { model_type: 'siren', hidden_size: 256, num_layers: 5 }],
      ['spatial_3d.signed_distance_field', { model_type: 'neus', hidden_size: 256, num_layers: 8 }],
      ['spatial_3d.triplane_hybrid_field', { model_type: 'eg3d', hidden_size: 512, num_layers: 8 }],
      ['spatial_3d.dynamic_4d_scene', { model_type: '4d_gs', hidden_size: 128, num_layers: 4 }],
      ['spatial_3d.neural_rendering', { model_type: 'nvdiffrast', hidden_size: 128 }],
      // P5 Bio / Omics (12)
      ['bio_omics.protein_language_model', { model_type: 'esm3', architectures: ['ESM3Model'], hidden_size: 1536, num_hidden_layers: 48 }],
      ['bio_omics.protein_structure_prediction', { model_type: 'esmfold2', architectures: ['ESMFold2'], hidden_size: 1024, pairwise_hidden_size: 128, num_layers: 48 }],
      ['bio_omics.protein_diffusion_and_design', { _class_name: 'RFD4ProteinaTransformer', hidden_size: 768, num_layers: 16 }],
      ['bio_omics.protein_inverse_folding', { model_type: 'proteinmpnn', hidden_size: 128, num_layers: 3 }],
      ['bio_omics.dna_genomic_language_model', { model_type: 'evo2', architectures: ['Evo2ForCausalLM'], hidden_size: 4096, num_hidden_layers: 32 }],
      ['bio_omics.single_cell_foundation_model', { model_type: 'scgpt', hidden_size: 512, num_hidden_layers: 12 }],
      ['bio_omics.molecular_equivariant_model', { model_type: 'mace', hidden_size: 256, num_layers: 4 }],
      ['bio_omics.molecular_generation', { model_type: 'edm_mol', hidden_size: 256, num_layers: 6 }],
      ['bio_omics.rna_sequence_structure_model', { model_type: 'rna_fm', hidden_size: 640, num_hidden_layers: 12 }],
      ['bio_omics.spatial_omics_model', { model_type: 'stagate', hidden_size: 512, num_layers: 4 }],
      ['bio_omics.multi_omics_fusion', { model_type: 'multi_omics_transformer', hidden_size: 512, num_layers: 4 }],
      ['bio_omics.gene_regulatory_graph', { model_type: 'deepsem', hidden_size: 128, num_layers: 3 }],
      // P5 Multimodal (1)
      ['multimodal.protein_text', { model_type: 'evolla', architectures: ['EvollaForProteinText2Text'], hidden_size: 4096, num_hidden_layers: 32 }],
    ]

    for (const [expectedSubfamily, cfg] of batch5Cases) {
      const spec = parseConfig(cfg, `test/${expectedSubfamily}`)
      expect(spec.domainClassification?.subfamilyId).toBe(expectedSubfamily)
      const tree = buildSemanticTree(spec, [], 0, 0)
      const layout = computeDiagramLayout(tree, spec, state)
      const svg = renderSemanticDiagram(layout, spec, state)
      expect(svg).toContain('<svg')

      const atlas = buildModelAtlas(spec, {
        preset: 2,
        depth: 'compact',
        selectedLayer: 0,
        selectedVisionLayer: 0,
        grid: null,
        tokens: [{ text: '<s>', tokenId: 1 }],
      })
      expect(atlas.blocks.length).toBeGreaterThan(0)
      expect(atlas.sections.length).toBeGreaterThan(0)
      expect(atlas.flows.size).toBeGreaterThan(0)

      const flow = buildFlowTimeline(spec, tree, layout, {
        prompt: 'Sample test',
        preset: 2,
        selectedLayer: 0,
        selectedVisionLayer: 0,
      })
      expect(flow.length).toBeGreaterThan(0)

      const tour = getWalkthroughSteps(spec, tree, layout, 2, 0, 0)
      expect(tour.length).toBeGreaterThan(0)
      expect(tour[0].formula.length).toBeGreaterThan(0)
    }
  })

  it('Batch 6: renders all 28 Science/Physics, Robotics, World Models & first 10 P6 Text subfamilies across 2D, 3D Atlas, and Watch Live Explanation', () => {
    const state: WorkspaceState = {
      preset: 2,
      expandedIds: new Set(),
      collapsedIds: new Set(),
      selectedLayer: 0,
      selectedVisionLayer: 0,
      selectedNodeId: null,
      focusedNodeId: null,
    }

    const batch6Cases: Array<[string, Record<string, any>]> = [
      // P5 Science & Physics (9)
      ['science_physics.weather_climate_model', { model_type: 'weathernext2', mesh_splits: 6, hidden_size: 512, num_layers: 16 }],
      ['science_physics.fourier_neural_operator', { model_type: 'fno', modes: 16, hidden_size: 64, num_layers: 4 }],
      ['science_physics.deep_operator_network', { model_type: 'deeponet', hidden_size: 128, num_layers: 4 }],
      ['science_physics.graph_neural_operator', { model_type: 'meshgraphnets', hidden_size: 128, num_layers: 15 }],
      ['science_physics.physics_informed_network', { model_type: 'pinn', hidden_size: 256, num_layers: 6 }],
      ['science_physics.physics_informed_operator', { model_type: 'pino', hidden_size: 64, num_layers: 4 }],
      ['science_physics.neural_differential_equation', { model_type: 'neural_ode', hidden_size: 128, num_layers: 4 }],
      ['science_physics.learned_dynamics_surrogate', { model_type: 'physics_surrogate', hidden_size: 256, num_layers: 8 }],
      ['science_physics.differentiable_simulator', { model_type: 'difftaichi', hidden_size: 128, num_layers: 4 }],
      // P5 Robotics & Control (5)
      ['robotics_control.vla_robotics', { model_type: 'openvla', architectures: ['OpenVLAForActionPrediction'], hidden_size: 4096, num_hidden_layers: 32 }],
      ['robotics_control.vla_flow_expert', { model_type: 'pi05', architectures: ['Pi05Policy'], hidden_size: 2048, num_hidden_layers: 18, chunk_size: 50 }],
      ['robotics_control.action_chunking_transformer', { model_type: 'act', architectures: ['ACTPolicy'], hidden_size: 512, num_layers: 7 }],
      ['robotics_control.diffusion_action_policy', { model_type: 'diffusion_policy', architectures: ['DiffusionPolicy'], hidden_size: 512, n_action_steps: 8 }],
      ['robotics_control.offline_rl_policy', { model_type: 'decision_transformer', architectures: ['DecisionTransformerModel'], hidden_size: 256, num_hidden_layers: 6 }],
      // P5 World Models (4)
      ['world_models.joint_embedding_predictive', { model_type: 'vjepa2', architectures: ['VJEPA2Model'], hidden_size: 1024, predictor_embed_dim: 384, predictor_depth: 12 }],
      ['world_models.latent_dynamics', { model_type: 'dreamerv3', hidden_size: 512, rssm_deter_size: 4096 }],
      ['world_models.pixel_autoregressive', { model_type: 'genie3', hidden_size: 2048, num_layers: 24 }],
      ['world_models.video_diffusion_dynamics', { model_type: 'diamond', hidden_size: 256, num_layers: 4 }],
      // P6 Text Part 1 (10)
      ['text.discrete_diffusion_lm', { model_type: 'diffusion_gemma', architectures: ['DiffusionGemmaForCausalLM'], hidden_size: 2048, num_hidden_layers: 24, canvas_length: 512 }],
      ['text.causal_ternary_bitnet', { model_type: 'bitnet', architectures: ['BitNetForCausalLM'], hidden_size: 2560, num_hidden_layers: 30 }],
      ['text.causal_differential_attention', { model_type: 'diffllama', architectures: ['DiffLlamaForCausalLM'], hidden_size: 2048, num_hidden_layers: 24 }],
      ['text.causal_mixture_of_attention', { model_type: 'jetmoe', architectures: ['JetMoeForCausalLM'], hidden_size: 2048, num_hidden_layers: 24 }],
      ['text.looped_recurrent_depth', { model_type: 'dory', architectures: ['DoryForCausalLM'], hidden_size: 1024, n_recurrent_loops: 8 }],
      ['text.hierarchical_reasoning', { model_type: 'hrm_text', architectures: ['HrmTextForCausalLM'], hidden_size: 512, H_cycles: 4, L_cycles: 4 }],
      ['text.encoder_moe_classifier', { model_type: 'openai_privacy_filter', hidden_size: 1024, num_hidden_layers: 12 }],
      ['text.mlp_and_fourier_token_mixer', { model_type: 'fnet', architectures: ['FNetForMaskedLM'], hidden_size: 768, num_hidden_layers: 12 }],
      ['text.permutation_lm', { model_type: 'xlnet', architectures: ['XLNetLMHeadModel'], d_model: 768, n_layer: 12 }],
      ['text.retrieval_augmented_architecture', { model_type: 'rag', architectures: ['RagSequenceForGeneration'], hidden_size: 768, num_hidden_layers: 12 }],
    ]

    for (const [expectedSubfamily, cfg] of batch6Cases) {
      const spec = parseConfig(cfg, `test/${expectedSubfamily}`)
      expect(spec.domainClassification?.subfamilyId).toBe(expectedSubfamily)
      const tree = buildSemanticTree(spec, [], 0, 0)
      const layout = computeDiagramLayout(tree, spec, state)
      const svg = renderSemanticDiagram(layout, spec, state)
      expect(svg).toContain('<svg')

      const atlas = buildModelAtlas(spec, {
        preset: 2,
        depth: 'compact',
        selectedLayer: 0,
        selectedVisionLayer: 0,
        grid: null,
        tokens: [{ text: '<s>', tokenId: 1 }],
      })
      expect(atlas.blocks.length).toBeGreaterThan(0)
      expect(atlas.sections.length).toBeGreaterThan(0)
      expect(atlas.flows.size).toBeGreaterThan(0)

      const flow = buildFlowTimeline(spec, tree, layout, {
        prompt: 'Sample test',
        preset: 2,
        selectedLayer: 0,
        selectedVisionLayer: 0,
      })
      expect(flow.length).toBeGreaterThan(0)

      const tour = getWalkthroughSteps(spec, tree, layout, 2, 0, 0)
      expect(tour.length).toBeGreaterThan(0)
      expect(tour[0].formula.length).toBeGreaterThan(0)
    }
  })

  it('Batch 7: renders all 31 P6 Text, Vision, Multimodal & Audio subfamilies across 2D, 3D Atlas, and Watch Live Explanation', () => {
    const state: WorkspaceState = {
      preset: 2,
      expandedIds: new Set(),
      collapsedIds: new Set(),
      selectedLayer: 0,
      selectedVisionLayer: 0,
      selectedNodeId: null,
      focusedNodeId: null,
    }

    const batch7Cases: Array<[string, Record<string, any>]> = [
      // P6 Text Part 2 (12)
      ['text.table_encoder', { model_type: 'tapas', architectures: ['TapasForQuestionAnswering'], hidden_size: 768, num_hidden_layers: 12 }],
      ['text.byte_latent_tokenizer_free', { model_type: 'blt', architectures: ['BLTForCausalLM'], hidden_size: 2048, num_hidden_layers: 24 }],
      ['text.prefix_lm', { model_type: 'chatglm', architectures: ['ChatGLMForConditionalGeneration'], hidden_size: 4096, num_layers: 28 }],
      ['text.ttt_test_time_training', { model_type: 'ttt_mlp', architectures: ['TTTForCausalLM'], hidden_size: 1024, num_hidden_layers: 24 }],
      ['text.vanilla_recurrent', { model_type: 'elman_rnn', hidden_size: 256, num_layers: 2 }],
      ['text.lstm_recurrent', { model_type: 'lstm_seq', hidden_size: 512, num_layers: 3 }],
      ['text.gru_recurrent', { model_type: 'gru_seq', hidden_size: 512, num_layers: 3 }],
      ['text.bidirectional_recurrent', { model_type: 'bilstm', hidden_size: 512, num_layers: 2 }],
      ['text.convolutional_sequence', { model_type: 'bytenet', hidden_size: 800, num_layers: 15 }],
      ['text.memory_augmented', { model_type: 'dnc', hidden_size: 256, num_layers: 2 }],
      ['text.hybrid_conv_attention', { model_type: 'hyena_hybrid', hidden_size: 1024, num_hidden_layers: 24 }],
      ['text.continuous_time_sequence', { model_type: 'ltc_seq', hidden_size: 128, num_layers: 3 }],
      // P6 Vision (5)
      ['vision.perceiver_latent', { model_type: 'perceiver', architectures: ['PerceiverForImageClassificationLearned'], num_latents: 512, d_latents: 1024 }],
      ['vision.mlp_mixer', { model_type: 'mlp_mixer', hidden_size: 768, num_blocks: 12 }],
      ['vision.neural_image_compression', { model_type: 'elic', hidden_size: 320, num_layers: 4 }],
      ['vision.event_camera', { model_type: 'rvt_event', hidden_size: 256, num_layers: 4 }],
      ['vision.optical_flow_tracking', { model_type: 'cotracker', hidden_size: 384, num_iters: 12 }],
      // P6 Multimodal (9)
      ['multimodal.image_prefix_captioner', { model_type: 'git', architectures: ['GitForCausalLM'], hidden_size: 768, num_hidden_layers: 6 }],
      ['multimodal.fusion_encoder_vl', { model_type: 'flava', architectures: ['FlavaModel'], hidden_size: 768, num_hidden_layers: 6 }],
      ['multimodal.encoder_free_vlm', { model_type: 'fuyu', architectures: ['FuyuForCausalLM'], hidden_size: 4096, num_hidden_layers: 36 }],
      ['multimodal.late_interaction_retrieval', { model_type: 'colpali', architectures: ['ColPaliForRetrieval'], hidden_size: 2048, num_hidden_layers: 18 }],
      ['multimodal.early_fusion', { model_type: 'early_fusion_vlm', hidden_size: 2048, num_hidden_layers: 24 }],
      ['multimodal.late_fusion', { model_type: 'late_fusion_mm', hidden_size: 1024, num_hidden_layers: 12 }],
      ['multimodal.audio_video_joint', { model_type: 'pe_audio_video', architectures: ['PEAudioVideoModel'], hidden_size: 1024, num_hidden_layers: 12 }],
      ['multimodal.spatial_3d_language', { model_type: 'pointllm', architectures: ['PointLLMForCausalLM'], hidden_size: 4096, num_hidden_layers: 32 }],
      ['multimodal.sensor_fusion', { model_type: 'bevfusion', architectures: ['BEVFusionModel'], hidden_size: 512, num_layers: 4 }],
      // P6 Audio Part 1 (5)
      ['audio.speech_unified_prepost', { model_type: 'speecht5', architectures: ['SpeechT5ForTextToSpeech'], d_model: 768, encoder_layers: 6 }],
      ['audio.nonar_tts_duration', { model_type: 'fastspeech2_conformer', architectures: ['FastSpeech2ConformerModel'], hidden_size: 384 }],
      ['audio.audio_to_symbolic', { model_type: 'pop2piano', architectures: ['Pop2PianoForConditionalGeneration'], d_model: 512, num_layers: 6 }],
      ['audio.diarization_llm', { model_type: 'moss_transcribe_diarize', hidden_size: 2048, num_hidden_layers: 24 }],
      ['audio.speaker_diarization_vad', { model_type: 'ecapa_tdnn', library_name: 'speechbrain', hidden_size: 1024, num_layers: 4 }],
    ]

    for (const [expectedSubfamily, cfg] of batch7Cases) {
      const spec = parseConfig(cfg, `test/${expectedSubfamily}`)
      expect(spec.domainClassification?.subfamilyId).toBe(expectedSubfamily)
      const tree = buildSemanticTree(spec, [], 0, 0)
      const layout = computeDiagramLayout(tree, spec, state)
      const svg = renderSemanticDiagram(layout, spec, state)
      expect(svg).toContain('<svg')

      const atlas = buildModelAtlas(spec, {
        preset: 2,
        depth: 'compact',
        selectedLayer: 0,
        selectedVisionLayer: 0,
        grid: null,
        tokens: [{ text: '<s>', tokenId: 1 }],
      })
      expect(atlas.blocks.length).toBeGreaterThan(0)
      expect(atlas.sections.length).toBeGreaterThan(0)
      expect(atlas.flows.size).toBeGreaterThan(0)

      const flow = buildFlowTimeline(spec, tree, layout, {
        prompt: 'Sample test',
        preset: 2,
        selectedLayer: 0,
        selectedVisionLayer: 0,
      })
      expect(flow.length).toBeGreaterThan(0)

      const tour = getWalkthroughSteps(spec, tree, layout, 2, 0, 0)
      expect(tour.length).toBeGreaterThan(0)
      expect(tour[0].formula.length).toBeGreaterThan(0)
    }
  })

  it('Batch 8: renders all 27 P6 Audio, Video, Geospatial & Medical subfamilies across 2D, 3D Atlas, and Watch Live Explanation', () => {
    const state: WorkspaceState = {
      preset: 2,
      expandedIds: new Set(),
      collapsedIds: new Set(),
      selectedLayer: 0,
      selectedVisionLayer: 0,
      selectedNodeId: null,
      focusedNodeId: null,
    }

    const batch8Cases: Array<[string, Record<string, any>]> = [
      // P6 Audio Part 2 (9)
      ['audio.audio_event_detection', { model_type: 'panns', hidden_size: 2048, num_layers: 6 }],
      ['audio.speech_to_speech', { model_type: 'seamlessexpressive', hidden_size: 1024, encoder_layers: 24 }],
      ['audio.full_duplex_speech', { model_type: 'moshi_duplex', hidden_size: 4096, num_hidden_layers: 32 }],
      ['audio.voice_conversion', { model_type: 'seed_vc', hidden_size: 512, num_layers: 6 }],
      ['audio.speech_emotion_prosody', { model_type: 'ser_wavlm', hidden_size: 768 }],
      ['audio.enhancement_separation', { model_type: 'htdemucs', hidden_size: 384, num_layers: 6 }],
      ['audio.audio_captioning_encoder_decoder', { model_type: 'pengi', hidden_size: 768, num_hidden_layers: 12 }],
      ['audio.symbolic_music_transformer', { model_type: 'music_transformer', hidden_size: 512, num_layers: 12 }],
      ['audio.audio_editing_inpainting', { model_type: 'voicebox_inpaint', hidden_size: 1024, num_layers: 24 }],
      // P6 Video (5)
      ['video.temporal_convolution', { model_type: 'tsm', hidden_size: 2048, num_layers: 4 }],
      ['video.object_tracking_memory', { model_type: 'motr', d_model: 256, encoder_layers: 6 }],
      ['video.temporal_action_localization', { model_type: 'actionformer', hidden_size: 512, num_layers: 5 }],
      ['video.video_tokenizer_codec', { model_type: 'magvit_v2', hidden_size: 512, num_layers: 4 }],
      ['video.autoregressive_generation', { model_type: 'videogpt', hidden_size: 1024, num_hidden_layers: 24 }],
      // P6 Geospatial (6)
      ['geospatial.multispectral_encoder', { model_type: 'prithvi', hidden_size: 768, num_bands: 6 }],
      ['geospatial.sar_encoder', { model_type: 'sar_foundation', hidden_size: 768, num_layers: 12 }],
      ['geospatial.satellite_temporal_model', { model_type: 'earthformer', hidden_size: 256, num_layers: 6 }],
      ['geospatial.change_detection', { model_type: 'changeformer', hidden_size: 256, num_layers: 4 }],
      ['geospatial.geospatial_foundation_model', { model_type: 'clay_v1_5', hidden_size: 1024, num_layers: 24 }],
      ['geospatial.spatio_temporal_graph', { model_type: 'station_gnn', hidden_size: 128, num_layers: 4 }],
      // P6 Medical Part 1 (7)
      ['medical.2d_radiology_encoder', { model_type: 'chexnet', hidden_size: 1024, num_layers: 4 }],
      ['medical.3d_volume_encoder', { model_type: 'resnet3d_med', hidden_size: 512, num_layers: 4 }],
      ['medical.medical_segmentation', { model_type: 'swinunetr', hidden_size: 768, spatial_dims: 3 }],
      ['medical.whole_slide_pathology', { model_type: 'prov_gigapath', hidden_size: 768, num_layers: 12 }],
      ['medical.radiology_vision_language', { model_type: 'chexagent', hidden_size: 1024, num_hidden_layers: 12 }],
      ['medical.clinical_sequence_model', { model_type: 'behrt', hidden_size: 288, age_vocab_size: 120 }],
      ['medical.multimodal_patient_model', { model_type: 'clinical_foundation', hidden_size: 768, num_layers: 6 }],
    ]

    for (const [expectedSubfamily, cfg] of batch8Cases) {
      const spec = parseConfig(cfg, `test/${expectedSubfamily}`)
      expect(spec.domainClassification?.subfamilyId).toBe(expectedSubfamily)
      const tree = buildSemanticTree(spec, [], 0, 0)
      const layout = computeDiagramLayout(tree, spec, state)
      const svg = renderSemanticDiagram(layout, spec, state)
      expect(svg).toContain('<svg')

      const atlas = buildModelAtlas(spec, {
        preset: 2,
        depth: 'compact',
        selectedLayer: 0,
        selectedVisionLayer: 0,
        grid: null,
        tokens: [{ text: '<s>', tokenId: 1 }],
      })
      expect(atlas.blocks.length).toBeGreaterThan(0)
      expect(atlas.sections.length).toBeGreaterThan(0)
      expect(atlas.flows.size).toBeGreaterThan(0)

      const flow = buildFlowTimeline(spec, tree, layout, {
        prompt: 'Sample test',
        preset: 2,
        selectedLayer: 0,
        selectedVisionLayer: 0,
      })
      expect(flow.length).toBeGreaterThan(0)

      const tour = getWalkthroughSteps(spec, tree, layout, 2, 0, 0)
      expect(tour.length).toBeGreaterThan(0)
      expect(tour[0].formula.length).toBeGreaterThan(0)
    }
  })

  it('Batch 9 + Full 268/268 Exhaustive Audit: renders final 27 subfamilies & validates every single one of 268 subfamilies', () => {
    const state: WorkspaceState = {
      preset: 2,
      expandedIds: new Set(),
      collapsedIds: new Set(),
      selectedLayer: 0,
      selectedVisionLayer: 0,
      selectedNodeId: null,
      focusedNodeId: null,
    }

    const batch9Cases: Array<[string, Record<string, any>]> = [
      // Final Medical (1)
      ['medical.survival_risk_model', { model_type: 'deepsurv', hidden_size: 256, num_layers: 4 }],
      // All P6 Biosignal (6)
      ['biosignal.ecg_encoder', { model_type: 'ecg_fm', hidden_size: 768, num_leads: 12, sampling_rate_hz: 500 }],
      ['biosignal.eeg_encoder', { model_type: 'eeg_conformer', hidden_size: 256, eeg_channels: 64 }],
      ['biosignal.emg_encoder', { model_type: 'emgnet', hidden_size: 128, num_layers: 4 }],
      ['biosignal.multichannel_temporal_fusion', { model_type: 'wearable_fusion', hidden_size: 512, num_layers: 8 }],
      ['biosignal.sleep_stage_sequence', { model_type: 'deepsleepnet', hidden_size: 512, num_layers: 2 }],
      ['biosignal.activity_recognition', { model_type: 'wearable_har', hidden_size: 128, num_layers: 4 }],
      // Final Science/Physics (1)
      ['science_physics.quantum_classical_hybrid', { model_type: 'vqc_quantum', num_qubits: 8, ansatz_layers: 6 }],
      // Remaining Robotics & Control (8)
      ['robotics_control.hierarchical_policy', { model_type: 'saycan', hidden_size: 2048, num_hidden_layers: 16 }],
      ['robotics_control.model_predictive_policy', { model_type: 'pets_mpc', hidden_size: 256, num_layers: 4 }],
      ['robotics_control.behavior_cloning_policy', { model_type: 'visuomotor_bc', hidden_size: 512, num_layers: 4 }],
      ['robotics_control.autoregressive_action_tokens', { model_type: 'rt1_robotics', hidden_size: 512, num_layers: 8 }],
      ['robotics_control.tactile_manipulation', { model_type: 'tactile_vla', hidden_size: 512, num_tactile_sensors: 2 }],
      ['robotics_control.robot_navigation', { model_type: 'nomad_nav', hidden_size: 256, num_layers: 4 }],
      ['robotics_control.visual_servoing', { model_type: 'ibvs_net', hidden_size: 256 }],
      ['robotics_control.multi_agent_policy', { model_type: 'qmix', hidden_size: 256 }],
      // Remaining World Models (3)
      ['world_models.environment_token_model', { model_type: 'iris_world', hidden_size: 512, num_layers: 10 }],
      ['world_models.reward_value_dynamics', { model_type: 'muzero', hidden_size: 256, num_layers: 5 }],
      ['world_models.simulator_surrogate', { model_type: 'gamengen_sim', hidden_size: 320, layers_per_block: 4 }],
      // All 8 Optional Classical ML (8)
      ['classical_ml.decision_tree', { model_type: 'decision_tree', max_depth: 6 }],
      ['classical_ml.random_forest_extra_trees', { model_type: 'random_forest', n_estimators: 100 }],
      ['classical_ml.gradient_boosted_trees', { model_type: 'xgboost', n_estimators: 250, learning_rate: 0.05 }],
      ['classical_ml.kernel_methods', { model_type: 'svm', kernel: 'rbf' }],
      ['classical_ml.linear_glm', { model_type: 'logistic_regression' }],
      ['classical_ml.nearest_neighbor', { model_type: 'knn_index' }],
      ['classical_ml.gaussian_process', { model_type: 'gaussian_process' }],
      ['classical_ml.probabilistic_graphical', { model_type: 'hmm' }],
    ]

    for (const [expectedSubfamily, cfg] of batch9Cases) {
      const spec = parseConfig(cfg, `test/${expectedSubfamily}`)
      expect(spec.domainClassification?.subfamilyId).toBe(expectedSubfamily)
      const tree = buildSemanticTree(spec, [], 0, 0)
      const layout = computeDiagramLayout(tree, spec, state)
      const svg = renderSemanticDiagram(layout, spec, state)
      expect(svg).toContain('<svg')

      const atlas = buildModelAtlas(spec, {
        preset: 2,
        depth: 'compact',
        selectedLayer: 0,
        selectedVisionLayer: 0,
        grid: null,
        tokens: [{ text: '<s>', tokenId: 1 }],
      })
      expect(atlas.blocks.length).toBeGreaterThan(0)
      expect(atlas.sections.length).toBeGreaterThan(0)
      expect(atlas.flows.size).toBeGreaterThan(0)

      const flow = buildFlowTimeline(spec, tree, layout, {
        prompt: 'Sample test',
        preset: 2,
        selectedLayer: 0,
        selectedVisionLayer: 0,
      })
      expect(flow.length).toBeGreaterThan(0)

      const tour = getWalkthroughSteps(spec, tree, layout, 2, 0, 0)
      expect(tour.length).toBeGreaterThan(0)
      expect(tour[0].formula.length).toBeGreaterThan(0)
    }

    // Exhaustive 268/268 catalog integrity & unique IDs check
    const allSubfamilies = getCatalogSubfamilies()
    expect(allSubfamilies.length).toBe(268)
    const idSet = new Set(allSubfamilies.map(s => s.id))
    expect(idSet.size).toBe(268)
    for (const entry of allSubfamilies) {
      expect(['verified_native', 'verified_template', 'declarative_preview', 'optional']).toContain(entry.status)
      if (!entry.usesNativeTransformerRenderer) {
        expect(entry.stages?.length ?? 0).toBeGreaterThanOrEqual(2)
        const stageIds = new Set(entry.stages?.map(st => st.id) ?? [])
        expect(stageIds.size).toBe(entry.stages?.length)
      }
    }
  })

  it('Detailed Engine & Reusable VAE/Diffusion Components: SDXL structural + P2 diffusion expand into 11-18 animated steps', () => {
    const mk = (name: string, shape: number[]) => {
      const numel = shape.reduce((a, b) => a * b, 1)
      return {
        name,
        shape,
        dtype: 'F16',
        numel,
        bytes: numel * 2,
        shard: 'model.safetensors',
        layer: null,
        module: 'unknown',
        category: 'unknown',
        expert: null,
        is_verified_shape: true,
      }
    }
    const sdxlTensors = [
      mk('text_encoder.text_model.encoder.layers.0.self_attn.q_proj.weight', [768, 768]),
      mk('unet.conv_in.weight', [320, 4, 3, 3]),
      mk('unet.down_blocks.0.resnets.0.conv1.weight', [320, 320, 3, 3]),
      mk('unet.mid_block.attentions.0.transformer_blocks.0.attn2.to_q.weight', [1280, 1280]),
      mk('unet.up_blocks.0.resnets.0.conv1.weight', [1280, 2560, 3, 3]),
      mk('vae.post_quant_conv.weight', [4, 4, 1, 1]),
      mk('vae.decoder.up_blocks.0.resnets.0.conv1.weight', [512, 512, 3, 3]),
    ]
    const sdxlSpec = buildStructuralArchSpec('stabilityai/stable-diffusion-xl-base-1.0', sdxlTensors, {
      modelIndex: { _class_name: 'StableDiffusionXLPipeline', unet: ['diffusers', 'UNet2DConditionModel'], vae: ['diffusers', 'AutoencoderKL'] },
    })
    expect(sdxlSpec.domainClassification?.subfamilyId).toBe('vision.diffusion_latent_unet')
    const tree = buildStructuralSemanticTree(sdxlSpec)
    const layout = computeStructuralDiagramLayout(tree, sdxlSpec, {
      preset: 3,
      expandedIds: new Set(),
      collapsedIds: new Set(),
      selectedLayer: 0,
      selectedNodeId: null,
      focusedNodeId: null,
    })
    const atlas = buildModelAtlas(sdxlSpec, {
      preset: 3,
      selectedLayer: 0,
      selectedVisionLayer: 0,
      tokens: [{ text: 'sunset', tokenId: 1 }],
      grid: null,
    })
    const timeline = buildFlowTimeline(sdxlSpec, tree, layout, {
      prompt: 'sunset over mountains',
      preset: 3,
      selectedLayer: 0,
      selectedVisionLayer: 0,
    })
    expect(timeline.length).toBeGreaterThanOrEqual(15)
    for (const stage of timeline) {
      expect(atlas.flows.has(stage.id)).toBe(true)
      const narr = narrateStage(stage, { spec: sdxlSpec, tokens: ['sunset'], grid: null, layer: 0, visionLayer: 0 })
      expect(narr.body.length).toBeGreaterThanOrEqual(2)
      expect(narr.legend.length).toBeGreaterThanOrEqual(1)
    }
    const walk = getWalkthroughSteps(sdxlSpec, tree, layout, 3, 0, 0)
    expect(walk.length).toBeGreaterThanOrEqual(15)
  })

  it('prefers composable subfamilyGraph over raw structural containers and enforces Raschka 2D non-overlap + contrast invariants', () => {
    const mk = (name: string, shape: number[]) => {
      const numel = shape.reduce((a, b) => a * b, 1)
      return {
        name,
        shape,
        dtype: 'BF16',
        numel,
        bytes: numel * 2,
        shard: 'transformer/diffusion_pytorch_model.safetensors',
        layer: null,
        module: 'unknown',
        category: 'unknown',
        expert: null,
        is_verified_shape: true,
      }
    }
    const zImageSpec = buildStructuralArchSpec(
      'Tongyi-MAI/Z-Image-Turbo',
      [
        mk('text_encoder.model.layers.0.self_attn.q_proj.weight', [2560, 2560]),
        mk('transformer.layers.0.attention.to_q.weight', [3840, 3840]),
        mk('vae.decoder.up_blocks.0.resnets.0.conv1.weight', [512, 512, 3, 3]),
      ],
      { modelIndex: { _class_name: 'ZImagePipeline' } }
    )
    expect(zImageSpec.structural).toBeTruthy()
    expect(zImageSpec.subfamilyGraph).toBeTruthy()

    // Top-level buildSemanticTree MUST choose subfamilyGraph first, never raw 3-folder containers
    const tree = buildSemanticTree(zImageSpec, [], 0, 0)
    expect(tree.id).toBe('model_root')
    expect(tree.children?.some(c => c.id === 'vae' && c.kind === 'structural_component' && c.label === 'vae')).toBe(false)

    const sdxlSpec = buildStructuralArchSpec(
      'stabilityai/stable-diffusion-xl-base-1.0',
      [
        mk('unet.down_blocks.0.resnets.0.conv1.weight', [320, 320, 3, 3]),
        mk('vae.decoder.up_blocks.0.resnets.0.conv1.weight', [512, 512, 3, 3]),
      ],
      { modelIndex: { _class_name: 'StableDiffusionXLPipeline', unet: ['diffusers', 'UNet2DConditionModel'], vae: ['diffusers', 'AutoencoderKL'] } }
    )
    const wanSpec = buildStructuralArchSpec(
      'Wan-AI/Wan2.2-TI2V-5B',
      [
        mk('blocks.0.self_attn.q.weight', [3072, 3072]),
        mk('blocks.0.ffn.net.0.proj.weight', [3072, 14336]),
      ],
      { rawConfig: { model_type: 'ti2v', architectures: ['WanModel'], dim: 3072, num_layers: 30, num_heads: 24 } }
    )
    const testSpecs = [
      zImageSpec,
      sdxlSpec,
      wanSpec,
      parseConfig({ model_type: 'mamba', architectures: ['MambaForCausalLM'], hidden_size: 768, num_hidden_layers: 24, state_size: 16, vocab_size: 50280 }, 'state-spaces/mamba-130m-hf'),
      parseConfig({ model_type: 'whisper', architectures: ['WhisperForConditionalGeneration'], d_model: 1280, encoder_layers: 32, decoder_layers: 32, num_mel_bins: 128, vocab_size: 51866 }, 'openai/whisper-large-v3'),
      parseConfig({ model_type: 'graphormer', architectures: ['GraphormerForGraphClassification'], embedding_dim: 768, num_hidden_layers: 12, num_attention_heads: 32 }, 'clefourrier/graphormer-base-pcqm4mv1'),
      parseConfig({ model_type: 'pi05', hidden_size: 1024, num_hidden_layers: 18, chunk_size: 50, max_action_dim: 32 }, 'physical-intelligence/pi05-base'),
    ]

    for (const preset of [1, 2] as const) {
      const state: WorkspaceState = {
        preset,
        expandedIds: new Set(),
        collapsedIds: new Set(),
        selectedLayer: 0,
        selectedVisionLayer: 0,
        selectedNodeId: null,
        focusedNodeId: null,
      }

      for (const spec of testSpecs) {
        const ir = compileBlockGraphFromSpec(spec, { selectedLayer: 0, selectedVisionLayer: 0 })
        const semTree = buildSemanticTree(spec, [], 0, 0)
        const layout = computeDiagramLayout(semTree, spec, state)
        expect(Boolean(spec.subfamilyGraph)).toBe(true)
        expect(ir.domainClassification?.subfamilyId).toBeTruthy()
        expect(layout.outerContainer).toBeTruthy()
        expect(layout.externalIO).toBeTruthy()

        // 0. outerContainer strictly encloses all structural/repeated containers (including curly braces) with positive spacing between stacked containers
        const oc = layout.outerContainer!
        const allInnerContainers = [
          ...(layout.structuralContainers ?? []),
          ...(layout.repeatedBlockContainer ? [{ ...layout.repeatedBlockContainer, repeatCount: layout.repeatedBlockContainer.numLayers }] : []),
        ].sort((a, b) => a.y - b.y)
        for (let i = 0; i < allInnerContainers.length; i++) {
          const inner = allInnerContainers[i]
          expect(inner.y).toBeGreaterThanOrEqual(oc.y + 18)
          expect(inner.y + inner.h).toBeLessThanOrEqual(oc.y + oc.h - 18)
          expect(inner.x - (inner.repeatCount && inner.repeatCount > 1 ? 56 : 0)).toBeGreaterThanOrEqual(oc.x + 12)
          expect(inner.x + inner.w).toBeLessThanOrEqual(oc.x + oc.w - 12)
          if (i > 0) {
            const prev = allInnerContainers[i - 1]
            expect(inner.y).toBeGreaterThanOrEqual(prev.y + prev.h + 12)
          }
        }

        // 1. Left-aligned margin callouts sit strictly outside the outer block / side pills
        const leftWall = Math.min(
          oc.x,
          ...(layout.sidePills ?? []).map(s => s.x)
        )
        const rightWall = oc.x + oc.w
        for (const c of layout.callouts) {
          if (c.align === 'start') {
            expect(c.x).toBeGreaterThanOrEqual(rightWall)
          } else {
            expect(c.x).toBeLessThanOrEqual(leftWall)
          }
        }

        // 2. Residual add circles sit cleanly between rows, never intersecting a root box
        for (const add of layout.residualAddNodes ?? []) {
          for (const rn of layout.rootNodes) {
            const vertOverlap = add.cy > rn.topY + 2 && add.cy < rn.bottomY - 2
            const horizOverlap = add.cx > rn.leftX && add.cx < rn.rightX
            expect(vertOverlap && horizOverlap).toBe(false)
          }
        }

        // 3. Magnified insets never collide with outerContainer or with each other
        const insets = layout.magnifiedInsets ?? []
        for (let i = 0; i < insets.length; i++) {
          expect(insets[i].x).toBeGreaterThanOrEqual(oc.x + oc.w - 2)
          if (i > 0) {
            expect(insets[i].y).toBeGreaterThanOrEqual(insets[i - 1].y + insets[i - 1].height)
          }
        }

        // 4. SVG keeps unified no-gradient theme and never emits duplicated skip:skip or white text on fusionbox
        const svg = renderSemanticDiagram(layout, spec, state)
        expect(svg).not.toContain('<linearGradient')
        expect(svg).not.toContain('<radialGradient')
        expect(svg).not.toContain('skip:skip')
        expect(svg).not.toMatch(/class="[^"]*\b(?:fusionbox|projectorbox|moepill|pill)\b[^"]*"[^>]*\/>\s*<text[^>]*class="[^"]*\bwhite\b/)
        if (spec.model_type === 'whisper' && preset === 2) {
          const enc = layout.rootNodes.find(n => n.id === 'aud_enc')
          const ins = layout.magnifiedInsets?.find(i => i.sourceNodeId === 'aud_enc')
          expect(enc && ins).toBeTruthy()
          if (enc && ins) {
            expect(svg).toContain(`<circle cx="${enc.cx}" cy="${enc.topY}"`)
          }
        }
      }
    }
  })
})
