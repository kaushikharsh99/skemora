import type { ConcreteTopologyNode } from '../../../engine/domains/types'
import type { BlockDetectContext } from '../types'

export interface VaeDetectedSpec {
  downsampleFactor: number
  latentChannels: number
  hasEncoder: boolean
  hasDecoder: boolean
}

export function computeVaeDownsampleFactor(vaeConfig?: Record<string, unknown> | null): number {
  const ch = vaeConfig?.block_out_channels
  if (Array.isArray(ch) && ch.length >= 2) {
    return 2 ** (ch.length - 1)
  }
  return 8
}

export function computeVaeLatentChannels(vaeConfig?: Record<string, unknown> | null): number | null {
  const ch = vaeConfig?.latent_channels
  return typeof ch === 'number' && Number.isFinite(ch) && ch > 0 ? Math.floor(ch) : null
}

export function inferVaeComponentKind(
  node: Pick<ConcreteTopologyNode, 'id' | 'label' | 'badge' | 'summary' | 'componentKind'>,
  _subfamilyId = '',
): 'vae_encoder' | 'vae_decoder' | null {
  if (node.componentKind === 'vae_encoder' || node.componentKind === 'vae_decoder') {
    return node.componentKind
  }
  const text = `${node.id} ${node.label} ${node.badge} ${node.summary}`.toLowerCase().replace(/[_-]+/g, ' ')
  if (/\b(?:vae|autoencoderkl|kl vae|vqvae|vqgan|vq encoder|dcae)\b/.test(text)) {
    return /\b(?:enc|encoder|compress|compressor|quant|quantizer|moments?|posterior)\b/.test(text)
      ? 'vae_encoder'
      : 'vae_decoder'
  }
  return null
}

export function detectVae(ctx: BlockDetectContext): VaeDetectedSpec | null {
  const { spec } = ctx
  const nodes = spec.subfamilyGraph?.nodes ?? []
  let hasEncoder = false
  let hasDecoder = false
  for (const node of nodes) {
    const inferred = inferVaeComponentKind(node, spec.subfamilyGraph?.subfamilyId ?? '')
    if (inferred === 'vae_encoder') hasEncoder = true
    if (inferred === 'vae_decoder') hasDecoder = true
  }
  const hasStructuralVae = Boolean(spec.structural?.componentNames?.some(c => /vae/i.test(c)))
  if (!hasEncoder && !hasDecoder && !hasStructuralVae && !spec.vae_downsample_factor && !spec.vae_latent_channels) {
    return null
  }
  const factor = spec.vae_downsample_factor && spec.vae_downsample_factor > 0 ? spec.vae_downsample_factor : 8
  const latentChannels =
    spec.vae_latent_channels && spec.vae_latent_channels > 0 ? spec.vae_latent_channels : 4
  return {
    downsampleFactor: factor,
    latentChannels,
    hasEncoder: hasEncoder || hasStructuralVae || Boolean(spec.vae_downsample_factor || spec.vae_latent_channels),
    hasDecoder: hasDecoder || hasStructuralVae || Boolean(spec.vae_downsample_factor || spec.vae_latent_channels),
  }
}
