import type { SemanticNode } from '../../../engine/semantic/types'
import type { Block2DContext } from '../types'
import type { DitDetectedSpec } from './detect'

/**
 * Builds a structured 2D SemanticNode for a Diffusion Transformer / MMDiT AdaLN-Zero block.
 */
export function buildDit2D(detected: DitDetectedSpec, ctx: Block2DContext): SemanticNode {
  const { idPrefix, component } = ctx
  const H = detected.hiddenSize
  const children: SemanticNode[] = []

  const streamScale = detected.isMmDit ? 2 : 1
  if (detected.hasTimestep) {
    children.push({
      id: `${idPrefix}_dit_adaln`,
      kind: 'norm_1',
      label: 'AdaLN-Zero (gamma, beta, alpha)',
      sublabel: `Timestep + pooled prompt modulation [${H}]`,
      badge: 'ADALN',
      component,
      params: streamScale * H * 6 * H,
      verified_params: null,
      estimated_params: streamScale * H * 6 * H,
      param_source: 'config_estimate',
      shape_str: `[B, 6 * ${H}]`,
      is_expandable: false,
      default_detail_level: 2,
    })
  }

  children.push(
    {
      id: `${idPrefix}_dit_attn`,
      kind: 'attention',
      label: detected.isMmDit ? 'Dual-Stream Joint MMDiT Attention' : 'DiT Spatiotemporal Attention',
      sublabel: detected.isMmDit ? 'Concat([Q_img; Q_txt], [K_img; K_txt])' : `2D/3D RoPE latent self-attention [D=${H}]`,
      badge: detected.isMmDit ? 'MMDIT' : 'DIT ATTN',
      component,
      params: streamScale * 4 * H * H,
      verified_params: null,
      estimated_params: streamScale * 4 * H * H,
      param_source: 'config_estimate',
      shape_str: `[B, N_lat, ${H}]`,
      is_expandable: false,
      default_detail_level: 2,
    },
    {
      id: `${idPrefix}_dit_mlp`,
      kind: 'ffn',
      label: 'Modulated Pointwise MLP',
      sublabel: `${H} -> ${H * 4} -> ${H}`,
      badge: 'FFN',
      component,
      params: streamScale * 8 * H * H,
      verified_params: null,
      estimated_params: streamScale * 8 * H * H,
      param_source: 'config_estimate',
      shape_str: `[B, N_lat, ${H}]`,
      is_expandable: false,
      default_detail_level: 2,
    },
  )

  const perBlockParams = children.reduce((sum, c) => sum + (c.params ?? 0), 0)
  return {
    id: `${idPrefix}_dit`,
    kind: 'structural_component',
    label: detected.isMmDit ? `MMDiT Dual-Stream Flow Stack (${detected.numBlocks}x)` : `Diffusion Transformer (${detected.numBlocks}x)`,
    sublabel: `AdaLN-Zero conditioned latent flow [${H}d]`,
    badge: detected.isMmDit ? 'MMDIT' : 'DIT',
    component,
    params: detected.numBlocks * perBlockParams,
    verified_params: null,
    estimated_params: detected.numBlocks * perBlockParams,
    param_source: 'config_estimate',
    shape_str: `[B, N_lat, ${H}]`,
    is_expandable: true,
    default_detail_level: 1,
    description: 'Patchified latent diffusion transformer modulated per step via AdaLN-Zero timestep scale, shift, and residual gates.',
    children,
  }
}
