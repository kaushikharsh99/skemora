/**
 * Mistral / Mixtral / Ministral / Mistral-Large-4 / Pixtral native family plugin.
 * Handles sliding window attention, sparse Top-K Mixtral routing, and Pixtral spatial patch-merger VLMs.
 */
import type { ProjectorSpec } from '../spec'
import type { ArchFamilyPlugin } from './types'

export const mistralAndMixtralFamily: ArchFamilyPlugin = {
  id: 'mistral_and_mixtral',
  modelTypes: ['mistral', 'mixtral', 'ministral', 'mistral3', 'mistral_large4', 'pixtral'],
  architectures: ['MistralForCausalLM', 'MixtralForCausalLM', 'Mistral3ForConditionalGeneration', 'PixtralForConditionalGeneration'],
  applyTextOverrides({ mt, cfg }) {
    const hasSliding = typeof cfg.sliding_window === 'number' && cfg.sliding_window > 0
    return {
      isGatedMlp: true,
      normTypeDefault: 'rmsnorm',
      positional: 'rope',
      ...(hasSliding ? { slidingPattern: `Sliding W=${cfg.sliding_window}` } : {}),
      ...(mt === 'mistral_large4' ? { diffNote: 'Mistral-Large-4 Deep Sparse MoE + MLA/GQA Hybrid' } : {}),
    }
  },
  applyVisionOverrides({ vmt }) {
    if (vmt === 'pixtral') {
      return { hasClsToken: false, positional: 'rope_2d' }
    }
    return null
  },
  buildProjector({ mt, vmt, rawCfg, vision, textSpec, estimateParams }) {
    if (mt !== 'mistral3' && !((mt === 'pixtral' || vmt === 'pixtral') && 'spatial_merge_size' in rawCfg)) return null
    const mergeSize = rawCfg.spatial_merge_size ?? 2
    const spec: ProjectorSpec = {
      kind: 'pixtral_patch_merger',
      in_dim: vision.hidden_size * mergeSize * mergeSize,
      hidden_dim: textSpec.hidden_size,
      out_dim: textSpec.hidden_size,
      spatial_merge_size: mergeSize,
      downsample_ratio: mergeSize,
      vision_feature_layer: rawCfg.vision_feature_layer ?? -1,
      vision_feature_select_strategy: rawCfg.vision_feature_select_strategy ?? 'full',
      tokens_per_image: vision.num_patches != null ? Math.floor(vision.num_patches / (mergeSize * mergeSize)) : null,
      activation: 'gelu',
      has_norm: true,
      estimated_params: 0,
    }
    spec.estimated_params = estimateParams(spec, vision.hidden_size)
    return spec
  },
}
