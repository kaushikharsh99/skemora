/**
 * Multimodal Vision Tower & Projector Primitives (`src/modular/primitives/multimodal.ts`):
 *   - `prim.vision_tower` (ViT / SigLIP / Qwen2.5-VL 2D-RoPE / Windowed+Full / DINOv2 / Swin)
 *   - `prim.projector` (Spatial Merger / Pixel Unshuffle / AvgPool / MLP2x / Linear / Cross-Attn Fusion)
 */
import type { FlowStage } from '../../engine/semantic/flowSimulation'
import type { StageNarration } from '../../visualization/diagram/scene3dNarration'
import { projectorBlock } from '../blocks/projector'
import { visionTowerBlock } from '../blocks/vision-tower'
import type { ComponentPrimitive } from './types'

const VISION_STAGE_IDS = new Set([
  'image_input',
  'patch_embed',
  'cls_pos_embed',
  'vision_pre_norm',
  'vision_norm_1',
  'vision_attention',
  'vision_qkv_proj',
  'vision_qk_norm',
  'vision_rope_2d',
  'vision_attn_scores_softmax',
  'vision_attn_context',
  'vision_o_proj',
  'vision_layerscale_1',
  'vision_residual_1',
  'vision_norm_2',
  'vision_mlp',
  'vision_ffn_gate_up',
  'vision_ffn_down',
  'vision_ffn_fc1',
  'vision_ffn_fc2',
  'vision_layerscale_2',
  'vision_residual_2',
  'vision_post_norm',
  'vision_head',
])

const PROJECTOR_STAGE_IDS = new Set([
  'projector_merger',
  'proj_spatial_merge',
  'proj_pixel_unshuffle',
  'proj_avg_pool',
  'proj_mlp',
  'proj_linear',
  'mm_fusion',
  'cross_attention',
])

export const VISION_TOWER_PRIMITIVE: ComponentPrimitive = {
  id: 'prim.vision_tower',
  category: 'multimodal',
  displayName: 'Vision Transformer Backbone (Patchify + Bidirectional / Windowed Attn)',
  matchesEvidence(evidence, spec) {
    if (spec?.vision) return true
    if (evidence.rawConfig?.vision_config || evidence.subConfigs.vision_config) return true
    return evidence.schedule.allTensors.some(t => /(?:visual|vision_model|vision_tower)\./i.test(t.key))
  },
  atlasFlowIds({ spec }) {
    const out = [
      'image_input',
      'patch_embed',
      'vision_norm_1',
      'vision_attention',
      'vision_qkv_proj',
      'vision_attn_scores_softmax',
      'vision_attn_context',
      'vision_o_proj',
      'vision_residual_1',
      'vision_norm_2',
      'vision_mlp',
      'vision_residual_2',
      'vision_post_norm',
    ]
    const v = spec.vision
    if (v?.positional === 'rope_2d') out.push('vision_rope_2d')
    if (v?.has_cls_token || v?.positional === 'learned_abs') out.push('cls_pos_embed')
    if (v?.attention.qk_norm) out.push('vision_qk_norm')
    if (v?.mlp_type === 'swiglu') out.push('vision_ffn_gate_up', 'vision_ffn_down')
    else out.push('vision_ffn_fc1', 'vision_ffn_fc2')
    if (v?.layerscale) out.push('vision_layerscale_1', 'vision_layerscale_2')
    if (spec.modality === 'vision') out.push('vision_head')
    return out
  },
  enrichFlowStage(stage, ctx): FlowStage {
    if (!VISION_STAGE_IDS.has(stage.id) || !ctx.spec.vision) return stage
    const v = ctx.spec.vision
    if (stage.id === 'patch_embed' && v.patch_size) {
      const pTag = v.temporal_patch_size
        ? `${v.temporal_patch_size}x${v.patch_size}x${v.patch_width ?? v.patch_size} Conv3D`
        : `${v.patch_size}x${v.patch_width ?? v.patch_size} Conv2D`
      return {
        ...stage,
        subtitle: `${pTag} patchify -> d_v=${v.hidden_size.toLocaleString()}`,
      }
    }
    if (stage.id === 'vision_attention' || stage.id === 'vision_qkv_proj') {
      const winNote =
        v.attention.attention_mode === 'windowed_plus_full' && v.attention.window_size
          ? `Window=${v.attention.window_size} + Global`
          : 'Bidirectional Self-Attn'
      return {
        ...stage,
        subtitle: `${winNote} (${v.attention.num_heads} heads, d_h=${v.attention.head_dim})`,
      }
    }
    return stage
  },
  narrate(stage, base, ctx): StageNarration {
    if (!VISION_STAGE_IDS.has(stage.id) || !ctx.spec.vision) return base
    const detected = visionTowerBlock.detect({ spec: ctx.spec, layerIdx: ctx.visionLayer, role: 'vision' })
    if (!detected) return base
    return (
      visionTowerBlock.narrateStage?.(detected, stage, {
        spec: ctx.spec,
        tokens: ctx.tokens,
        grid: null,
        layer: ctx.layer,
        visionLayer: ctx.visionLayer,
      }) ?? base
    )
  },
}

export const PROJECTOR_PRIMITIVE: ComponentPrimitive = {
  id: 'prim.projector',
  category: 'multimodal',
  displayName: 'Multimodal Vision-to-Text Projector / Merger / Cross-Attn',
  matchesEvidence(evidence, spec) {
    if (spec?.projector && spec.projector.kind !== 'none') return true
    if (spec?.modality === 'vlm') return true
    return evidence.schedule.allTensors.some(t =>
      /(?:multi_modal_projector|visual\.merger|mm_projector|vision_proj)/i.test(t.key)
    )
  },
  atlasFlowIds({ spec }) {
    const out = ['projector_merger']
    const kind = spec.projector?.kind
    if (kind === 'qwen_spatial_merger' || kind === 'pixtral_patch_merger') out.push('proj_spatial_merge')
    if (kind === 'pixel_unshuffle_mlp') out.push('proj_pixel_unshuffle')
    if (kind === 'gemma3_avg_pool_proj') out.push('proj_avg_pool')
    if (kind === 'mlp2x_gelu') out.push('proj_mlp')
    if (kind === 'linear') out.push('proj_linear')
    out.push(spec.fusion?.strategy === 'cross_attention' ? 'cross_attention' : 'mm_fusion')
    return out
  },
  enrichFlowStage(stage, ctx): FlowStage {
    if (!PROJECTOR_STAGE_IDS.has(stage.id) || !ctx.spec.projector) return stage
    const p = ctx.spec.projector
    if (stage.id === 'projector_merger' || stage.id === 'proj_spatial_merge') {
      const m = p.spatial_merge_size
      const mergeNote = m > 1 ? `${m}x${m} merge (${m * m}:1 token compression)` : p.kind
      return {
        ...stage,
        subtitle: `${mergeNote}: d_v=${p.in_dim.toLocaleString()} -> d_model=${p.out_dim.toLocaleString()}`,
      }
    }
    if (stage.id === 'mm_fusion' && ctx.spec.fusion?.mrope_section?.length) {
      return {
        ...stage,
        subtitle: `Multimodal M-RoPE [${ctx.spec.fusion.mrope_section.join('/')}] + Text Stream Merge`,
      }
    }
    return stage
  },
  narrate(stage, base, ctx): StageNarration {
    if (!PROJECTOR_STAGE_IDS.has(stage.id) || !ctx.spec.projector) return base
    const detected = projectorBlock.detect({ spec: ctx.spec })
    if (!detected) return base
    return (
      projectorBlock.narrateStage?.(detected, stage, {
        spec: ctx.spec,
        tokens: ctx.tokens,
        grid: null,
        layer: ctx.layer,
        visionLayer: ctx.visionLayer,
      }) ?? base
    )
  },
}
