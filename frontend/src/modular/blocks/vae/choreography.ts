import type { SubStepBlueprint } from '../../primitives/blueprintTypes'
import type { BlockFlowStageInput, BlockNarrationContext, BlockStageNarration } from '../types'
import type { VaeDetectedSpec } from './detect'

export const VAE_BLUEPRINTS: Record<'vae_encoder' | 'vae_decoder', SubStepBlueprint[]> = {
  vae_encoder: [
    {
      suffix: 'vae_conv_down',
      title: node => `${node.label}: ConvIn & Downsample Pyramid`,
      headline: (_n, _H, _L, f = 8) => `Compress pixel space (H x W x 3) ${f}x into spatial latent grid`,
      body: (_n, _ir, _H, _L, f = 8) => [
        'A 3x3 input convolution expands raw RGB pixels into dense spatial feature channels, followed by stacked GroupNorm + SiLU ResNet blocks.',
        `Strided 2x2 downsampling stages compress spatial height and width by ${f}x (e.g., 1024x1024 -> ${Math.round(1024 / f)}x${Math.round(1024 / f)}) while preserving semantic structure.`,
      ],
      legend: [
        { role: 'vision', text: 'Purple spatial convolution filters scanning neighboring pixels.' },
        { role: 'act', text: 'Cyan compressed spatial feature maps.' },
      ],
      analogy: 'Like zooming out an architectural floor plan until fine wallpaper texture disappears and only room geometry remains.',
      formula: () => 'h_enc = DownBlocks(GroupNorm_SiLU(ConvIn(x_img)))',
      shape: (_n, _H, f = 8) => `[B, 512, H/${f}, W/${f}]`,
      role: 'vision',
      animKind: 'patchify',
      visualKind: 'vae_spatial',
      tensorPatterns: ['vae\\.encoder', 'encoder\\.conv_in', 'encoder\\.down_blocks'],
    },
    {
      suffix: 'vae_mid_attn',
      title: node => `${node.label}: Bottleneck Self-Attention`,
      headline: () => 'Exchange global spatial context across compressed feature patches',
      body: () => [
        'At the lowest spatial resolution inside the VAE encoder, global spatial self-attention links distant regions of the image.',
        'This ensures global lighting, object boundaries, and color harmony remain consistent before sampling.',
      ],
      legend: [{ role: 'weight', text: 'Bottleneck attention matrices correlating spatial grid locations.' }],
      formula: () => 'h_mid = h + Attn(GroupNorm(h))',
      shape: (_n, _H, f = 8) => `[B, H*W/${f * f}, 512]`,
      role: 'activation',
      animKind: 'softmax',
      visualKind: 'softmax',
      previewKind: 'bidirectional',
      tensorPatterns: ['encoder\\.mid_block'],
    },
    {
      suffix: 'vae_reparam',
      title: node => `${node.label}: Gaussian Moments & Reparameterization`,
      headline: () => 'Predict mean (mu), log-variance, and sample latent code z_0',
      body: () => [
        'The final encoder conv outputs 2*C_latent channels split cleanly into mean mu and log-variance log(sigma^2).',
        'Using the reparameterization trick z = mu + exp(0.5 * logvar) * eps (eps ~ N(0, I)), stochastic noise is injected smoothly while keeping gradients differentiable.',
      ],
      legend: [
        { role: 'agg', text: 'Amber Gaussian (mu, sigma) parameter distribution.' },
        { role: 'act', text: 'Cyan latent tensor z_0 passed to downstream backbone or decoder.' },
      ],
      analogy: 'Instead of memorizing one rigid coordinate per image, the encoder defines a smooth probabilistic cloud centered at mu.',
      formula: () => '[mu, logvar] = Split(Conv_quant(h_mid)), z_0 = scale * (mu + exp(0.5*logvar) * eps)',
      shape: node => node.shapeStr,
      role: 'adapter',
      animKind: 'norm',
      visualKind: 'vae_reparam',
      tensorPatterns: ['quant_conv', 'conv_norm_out'],
    },
  ],
  vae_decoder: [
    {
      suffix: 'vae_post_quant',
      title: node => `${node.label}: Post-Quant Conv & Mid Attention`,
      headline: () => 'Unscale denoised latent z_0 back into decoder feature channels',
      body: (_n, _ir, _H, _L, f = 8) => [
        `Latents z_0 ([B, 4 or 16, H/${f}, W/${f}]) are rescaled by the VAE scale factor and passed through post_quant_conv into 512-channel spatial features.`,
        'A mid-block ResNet + spatial self-attention stage restores global spatial coherence across the entire image grid before upsampling.',
      ],
      legend: [
        { role: 'act', text: 'Cyan denoised latent grid z_0.' },
        { role: 'vision', text: 'Purple spatial post-quant and self-attention weights.' },
      ],
      analogy: 'Unpacking a compact ZIP blueprint back onto a wide drafting desk before painting in textures.',
      formula: () => 'h_mid = MidBlock(PostQuantConv(z_0 / scale_factor))',
      shape: (_n, _H, f = 8) => `[B, 512, H/${f}, W/${f}]`,
      role: 'vision',
      animKind: 'patchify',
      visualKind: 'vae_reparam',
      tensorPatterns: ['post_quant_conv', 'decoder\\.mid_block'],
    },
    {
      suffix: 'vae_upsample_pyramid',
      title: node => `${node.label}: Multi-Scale Up-Block ResNet Pyramid`,
      headline: (_n, _H, _L, f = 8) => `Upsample spatial grid ${f}x from H/${f} back to full image resolution`,
      body: (_n, _ir, _H, _L, f = 8) => [
        'Repeated stages alternate nearest-neighbor 2x spatial interpolation with 3x3 convolutions, GroupNorm, and SiLU ResNet blocks.',
        `At each scale across ${f}x spatial expansion (H/${f} -> ... -> H), channel width steps down while spatial pixel count quadruples per 2x stage.`,
      ],
      legend: [
        { role: 'vision', text: 'Purple upsampling ResNet blocks expanding latent grid back to full H x W.' },
        { role: 'act', text: 'Cyan expanding high-resolution spatial feature map.' },
      ],
      formula: () => 'h_{s+1} = ResBlocks(Conv3x3(NearestUpsample_2x(h_s)))',
      shape: () => '[B, 128, H, W]',
      role: 'vision',
      animKind: 'patchify',
      visualKind: 'vae_spatial',
      isCascade: true,
      layerWords: ['VAE Up-Stage', 'VAE Up-Stage'],
      tensorPatterns: ['decoder\\.up_blocks', 'vae\\.decoder'],
    },
    {
      suffix: 'vae_rgb_out',
      title: node => `${node.label}: GroupNorm + ConvOut Pixel Synthesis`,
      headline: () => 'Project final spatial features into RGB pixels',
      body: node => [
        `${node.summary}`,
        'Final GroupNorm + SiLU activations feed a 3x3 ConvOut projection down to 3 RGB color channels (or audio waveform frames), clamped to [-1, 1] for display.',
      ],
      legend: [
        { role: 'weight', text: 'Blue 3x3 ConvOut RGB projection kernel.' },
        { role: 'io', text: 'Rendered pixel image [B, 3, H, W].' },
      ],
      formula: () => 'x_hat = ConvOut_3x3(SiLU(GroupNorm(h_final))) in R^{B x 3 x H x W}',
      shape: node => node.shapeStr,
      role: 'output',
      animKind: 'logits',
      visualKind: 'vae_spatial',
      tensorPatterns: ['decoder\\.conv_out', 'decoder\\.conv_norm_out'],
    },
  ],
}

export function narrateVaeStage(
  detected: VaeDetectedSpec,
  stage: BlockFlowStageInput,
  _ctx: BlockNarrationContext,
): BlockStageNarration | null {
  const idLower = stage.id.toLowerCase()
  const titleLower = stage.title.toLowerCase()
  if (!/vae|quant_conv|post_quant/.test(idLower) && !/\bvae\b/.test(titleLower)) {
    return null
  }
  const f = detected.downsampleFactor
  const ch = detected.latentChannels
  if (stage.richMeta) {
    return {
      chapter: stage.richMeta.chapter,
      headline: stage.richMeta.headline,
      body: stage.richMeta.body,
      legend: stage.richMeta.legend,
      analogy: stage.richMeta.analogy,
    }
  }
  const isEnc = /enc|compress/.test(idLower + ' ' + titleLower)
  return {
    chapter: 'Latent VAE Autoencoder',
    headline: isEnc
      ? `Compress pixels by ${f}x into ${ch}-channel continuous latents`
      : `Upsample denoised ${ch}-channel latents by ${f}x back to RGB`,
    body: [
      stage.subtitle ||
        `Spatial VAE autoencoder converts between [B, 3, H, W] pixels and [B, ${ch}, H/${f}, W/${f}] latent grids (${f * f}x fewer spatial tokens).`,
    ],
    legend: [
      { role: 'vision', text: `Violet spatial feature pyramid (${f}x downsample/upsample).` },
      { role: 'act', text: `Cyan ${ch}-channel latent tensor manifold.` },
    ],
  }
}
