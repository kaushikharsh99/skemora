/**
 * Generative & Vision Primitive Adapters (`src/modular/primitives/generative.ts`).
 *
 * All blueprint definitions & micro-engines live inside vertical blocks:
 *   - `block.vae` (`../blocks/vae`)
 *   - `block.dit` (`../blocks/dit`)
 *   - `block.unet` (`../blocks/unet`)
 */
import type { ComponentPrimitive } from './types'
import { computeVaeDownsampleFactor } from '../blocks/vae'
import { DIT_BLUEPRINTS } from '../blocks/dit'
import { UNET_BLUEPRINTS } from '../blocks/unet'

export { computeVaeDownsampleFactor }

export const GENERATIVE_BLUEPRINTS = {
  ...DIT_BLUEPRINTS,
  ...UNET_BLUEPRINTS,
}

export const VAE_PRIMITIVE: ComponentPrimitive = {
  id: 'prim.vae',
  category: 'generative',
  displayName: 'Latent VAE Autoencoder (KL / Spatial Compress & Decode)',
  matchesEvidence(evidence, spec) {
    return (
      Boolean(evidence.subConfigs.vae) ||
      Boolean(spec?.subfamilyGraph?.nodes.some(n => n.componentKind === 'vae_encoder' || n.componentKind === 'vae_decoder')) ||
      evidence.schedule.allTensors.some(t => /^vae\.|quant_conv|post_quant_conv/i.test(t.key))
    )
  },
  atlasFlowIds() {
    return []
  },
}

export const DIT_BLOCK_PRIMITIVE: ComponentPrimitive = {
  id: 'prim.dit_block',
  category: 'generative',
  displayName: 'Diffusion Transformer / MMDiT AdaLN-Zero Flow Block',
  matchesEvidence(evidence, spec) {
    return (
      Boolean(evidence.subConfigs.transformer) ||
      Boolean(spec?.subfamilyGraph?.nodes.some(n => n.componentKind === 'dit_block')) ||
      evidence.schedule.allTensors.some(t => /(?:double_blocks|single_blocks|adaLN_modulation)/i.test(t.key))
    )
  },
  atlasFlowIds() {
    return []
  },
}

export const UNET_STAGE_PRIMITIVE: ComponentPrimitive = {
  id: 'prim.unet_stage',
  category: 'generative',
  displayName: 'Multi-Scale Spatial UNet + Skip Concatenation Pyramid',
  matchesEvidence(evidence, spec) {
    return (
      Boolean(evidence.subConfigs.unet) ||
      Boolean(spec?.subfamilyGraph?.nodes.some(n => n.componentKind === 'unet_down' || n.componentKind === 'unet_up')) ||
      evidence.schedule.allTensors.some(t => /down_blocks\.|up_blocks\.|mid_block\./i.test(t.key))
    )
  },
  atlasFlowIds() {
    return []
  },
}

export const CONV_STAGE_PRIMITIVE: ComponentPrimitive = {
  id: 'prim.conv_stage',
  category: 'generative',
  displayName: 'Convolutional ResNet / Depthwise Pyramid Stage',
  matchesEvidence(evidence, spec) {
    return (
      Boolean(spec?.subfamilyGraph?.nodes.some(n => n.componentKind === 'conv_pyramid')) ||
      evidence.schedule.allTensors.some(t => /stem\.|stages\.\d+\.blocks/i.test(t.key))
    )
  },
  atlasFlowIds() {
    return []
  },
}
