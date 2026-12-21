import type { ProjectorSpec } from '../spec'
import type { ArchFamilyPlugin, VisionFamilyOverrides } from './types'

export const visionVlmFamily: ArchFamilyPlugin = {
  id: 'vision_and_vlm',
  modelTypes: [
    'vit',
    'clip',
    'clip_vision_model',
    'siglip',
    'siglip2',
    'siglip_vision_model',
    'siglip2_vision_model',
    'dinov2',
    'dinov2_with_registers',
    'pixtral',
    'mistral3',
    'mllama',
    'mllama_vision_model',
    'llava',
    'llava_next',
    'paligemma',
    'intern_vit_6b',
    'internvl_vision',
    'internvl',
    'internvl_chat',
    'llama',
    'mistral',
    'smolvlm',
    'smolvlm_vision',
    'idefics2',
    'idefics3',
    'idefics3_vision',
    'aria',
    'kimi_k25',
    'kimi_k3',
    'kimi_k31',
    'perception_encoder',
    'step3p5v',
    'inkling_mm_model',
  ],
  applyTextOverrides({ mt, outerMt, cfg }) {
    // HF PretrainedConfig.to_diff_dict() strips LlamaConfig / MistralConfig defaults (LLaVA-1.5, LLaVA-NeXT, Idefics2)
    if (mt === 'llama' || mt === 'mistral') {
      const ov: Record<string, any> = {}
      const hasHidden = cfg.hidden_size != null || cfg.n_embd != null || cfg.d_model != null
      const hasLayers = cfg.num_hidden_layers != null || cfg.n_layer != null || cfg.num_layers != null
      const isDiffVlm = Boolean(cfg._name_or_path) || outerMt === 'llava' || outerMt === 'llava_next' || outerMt === 'idefics2'
      if ((!hasHidden || !hasLayers) && isDiffVlm) {
        ov.hidden = 4096
        ov.layers = 32
        ov.heads = 32
        ov.intermediateSize = mt === 'mistral' ? 14336 : 11008
        ov.activation = 'silu'
        ov.diffNote = mt === 'mistral'
          ? 'Base MistralConfig defaults applied for omitted HF diff_dict fields'
          : 'Base LlamaConfig defaults applied for omitted HF diff_dict fields'
      }
      if (!cfg.alibi && cfg.rope_theta == null) {
        ov.defaultRopeTheta = 10000
      }
      return Object.keys(ov).length ? ov : null
    }
    return null
  },
  matchesVision(vmt) {
    return (
      vmt === 'vit' ||
      vmt.startsWith('clip') ||
      vmt.startsWith('siglip') ||
      vmt.startsWith('dinov2') ||
      vmt === 'pixtral' ||
      vmt === 'mllama' ||
      vmt === 'mllama_vision_model' ||
      vmt === 'intern_vit_6b' ||
      vmt === 'internvl_vision' ||
      vmt === 'paligemma' ||
      vmt === 'smolvlm_vision' ||
      vmt === 'idefics3_vision' ||
      vmt === 'idefics2' ||
      vmt === 'perception_encoder' ||
      vmt === 'inkling_mm_model' ||
      vmt.startsWith('kimi_')
    )
  },
  applyVisionOverrides({ vmt, outerArch, vcfg, isStandalone }) {
    const ov: VisionFamilyOverrides = {}
    const isSiglip = vmt.startsWith('siglip') || vmt === 'smolvlm_vision' || vmt === 'idefics3_vision' || vmt === 'idefics2'
    const isMoonVit = vmt.startsWith('kimi_')
    if (isSiglip || isMoonVit) {
      let diffApplied = false
      if (vcfg.hidden_size == null && vcfg.embed_dim == null && vcfg.d_model == null && vcfg.dim == null && vcfg.width == null) {
        ov.hidden = isMoonVit ? 1152 : vmt === 'idefics3_vision' ? 1152 : 768
        diffApplied = true
      }
      if (vcfg.num_hidden_layers == null && vcfg.depth == null && vcfg.num_layers == null && vcfg.layers == null && vcfg.n_layers == null) {
        ov.layers = isMoonVit ? 27 : vmt === 'idefics3_vision' ? 27 : 12
        diffApplied = true
      }
      if (vcfg.num_attention_heads == null && vcfg.num_heads == null && vcfg.heads == null && vcfg.attention_heads == null) {
        ov.heads = isMoonVit ? 16 : 12
        diffApplied = true
      }
      if (vcfg.intermediate_size == null && vcfg.ffn_dim == null && typeof vcfg.mlp_ratio !== 'number') {
        ov.intermediateSize = isMoonVit ? 4304 : 3072
        diffApplied = true
      }
      if (vcfg.patch_size == null) {
        ov.patchSize = isMoonVit ? 14 : 16
        diffApplied = true
      }
      const explicitNullImg = vcfg.image_size === null
      const hasExplicitNumPatches = typeof vcfg.num_patches === 'number' && vcfg.num_patches > 0
      if (vcfg.image_size == null && !explicitNullImg && !hasExplicitNumPatches) {
        ov.imageSize = 224
        diffApplied = true
      }
      if (diffApplied) {
        ov.diffNote = 'Base SiglipVisionConfig defaults applied for omitted HF diff_dict fields'
      }
      ov.hasClsToken = false
      ov.activation = vcfg.hidden_act ?? vcfg.hidden_activation ?? 'gelu_pytorch_tanh'
      ov.postNorm = true
      ov.attentionBiasDefault = true
      if (isStandalone && vcfg.vision_use_head !== false) {
        ov.headType = 'map_head'
      }
    }

    if (vmt === 'vit') {
      ov.postNorm = true
      ov.attentionBiasDefault = true
      if (isStandalone && !outerArch.includes('ForImageClassification')) {
        ov.headType = 'pooler'
      }
    }

    if (vmt.startsWith('clip')) {
      ov.activation = vcfg.hidden_act ?? vcfg.hidden_activation ?? 'quick_gelu'
      ov.preNorm = true
      ov.postNorm = true
      ov.attentionBiasDefault = true
      if (isStandalone && (outerArch === 'CLIPModel' || outerArch === 'CLIPVisionModelWithProjection')) {
        ov.headType = 'projection'
      }
    }

    if (vmt.startsWith('dinov2')) {
      ov.numRegisterTokens = vcfg.num_register_tokens ?? (vmt === 'dinov2_with_registers' ? 4 : 0)
      ov.layerscale = true
      ov.postNorm = true
      ov.attentionBiasDefault = true
      if (isStandalone && !outerArch.includes('ForImageClassification')) {
        ov.headType = 'pooler'
      }
    }

    if (vmt === 'pixtral') {
      ov.hasClsToken = false
      ov.positional = 'rope_2d'
      ov.mlpType = 'swiglu'
      ov.normType = 'rmsnorm'
      ov.attentionMode = 'block_diagonal'
      ov.preNorm = true
    }

    if (vmt === 'mllama' || vmt === 'mllama_vision_model') {
      ov.positional = 'gated_tile_learned'
      ov.preNorm = true
      ov.postNorm = true
    }

    if (vmt === 'intern_vit_6b' || vmt === 'internvl_vision') {
      ov.layerscale = true
      ov.qkvFused = true
    }

    if (vmt === 'paligemma') {
      ov.hasClsToken = false
    }

    return ov
  },
  buildProjector({ mt, vmt, rawCfg, vcfg, vision, textSpec, estimateParams }) {
    const outDim = textSpec.hidden_size

    if (mt === 'paligemma') {
      const spec: ProjectorSpec = {
        kind: 'linear',
        in_dim: vision.hidden_size,
        hidden_dim: null,
        out_dim: rawCfg.projection_dim ?? outDim,
        spatial_merge_size: 1,
        downsample_ratio: null,
        vision_feature_layer: null,
        vision_feature_select_strategy: null,
        tokens_per_image: vision.num_patches,
        activation: null,
        has_norm: false,
        estimated_params: 0,
      }
      spec.estimated_params = estimateParams(spec, vision.hidden_size)
      return spec
    }

    if (mt === 'mllama') {
      const interCount = vision.intermediate_layers_indices?.length ?? 0
      const inDim = vcfg.vision_output_dim ?? vision.hidden_size * (1 + interCount)
      const spec: ProjectorSpec = {
        kind: 'linear',
        in_dim: inDim,
        hidden_dim: null,
        out_dim: outDim,
        spatial_merge_size: 1,
        downsample_ratio: null,
        vision_feature_layer: vision.intermediate_layers_indices,
        vision_feature_select_strategy: 'full',
        tokens_per_image: vision.num_vision_tokens,
        activation: null,
        has_norm: false,
        estimated_params: 0,
      }
      spec.estimated_params = estimateParams(spec, vision.hidden_size)
      return spec
    }

    if (mt === 'internvl_chat' || mt === 'internvl' || 'downsample_ratio' in rawCfg) {
      const rawRatio = Number(rawCfg.downsample_ratio)
      const downsampleRatio = Number.isFinite(rawRatio) && rawRatio > 0 ? rawRatio : 0.5
      const mergeSize = Math.max(1, Math.round(1 / downsampleRatio))
      const inDim = vision.hidden_size * mergeSize * mergeSize
      const spec: ProjectorSpec = {
        kind: 'pixel_unshuffle_mlp',
        in_dim: inDim,
        hidden_dim: outDim,
        out_dim: outDim,
        spatial_merge_size: mergeSize,
        downsample_ratio: downsampleRatio,
        vision_feature_layer: rawCfg.select_layer ?? -1,
        vision_feature_select_strategy: 'default',
        tokens_per_image: vision.num_patches != null ? Math.floor(vision.num_patches / (mergeSize * mergeSize)) : null,
        activation: 'gelu',
        has_norm: true,
        estimated_params: 0,
      }
      spec.estimated_params = estimateParams(spec, vision.hidden_size)
      return spec
    }

    if (mt === 'mistral3' || ((mt === 'pixtral' || vmt === 'pixtral') && 'spatial_merge_size' in rawCfg)) {
      const mergeSize = rawCfg.spatial_merge_size ?? 2
      const inDim = vision.hidden_size * mergeSize * mergeSize
      const spec: ProjectorSpec = {
        kind: 'pixtral_patch_merger',
        in_dim: inDim,
        hidden_dim: null,
        out_dim: outDim,
        spatial_merge_size: mergeSize,
        downsample_ratio: null,
        vision_feature_layer: rawCfg.vision_feature_layer ?? -1,
        vision_feature_select_strategy: rawCfg.vision_feature_select_strategy ?? 'full',
        tokens_per_image: vision.num_patches != null ? Math.floor(vision.num_patches / (mergeSize * mergeSize)) : null,
        activation: null,
        has_norm: true,
        estimated_params: 0,
      }
      spec.estimated_params = estimateParams(spec, vision.hidden_size)
      return spec
    }

    return null
  },
  buildFusion(rawCfg, textRaw) {
    const mt = String(rawCfg.model_type || '').toLowerCase()
    if (mt === 'mllama') {
      return {
        strategy: 'cross_attention',
        cross_attention_layers: Array.isArray(textRaw.cross_attention_layers) ? textRaw.cross_attention_layers : [],
        image_token_bidirectional: false,
        mrope_section: null,
        image_token_index: rawCfg.image_token_index ?? rawCfg.image_token_id ?? null,
      }
    }
    return null
  },
}
