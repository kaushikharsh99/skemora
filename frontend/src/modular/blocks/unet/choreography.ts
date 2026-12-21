import type { SubStepBlueprint } from '../../primitives/blueprintTypes'
import type { BlockFlowStageInput, BlockNarrationContext, BlockStageNarration } from '../types'
import type { UnetDetectedSpec } from './detect'

export const UNET_BLUEPRINTS: Record<'unet_down' | 'unet_bottleneck' | 'unet_up' | 'conv_pyramid', SubStepBlueprint[]> = {
  unet_down: [
    {
      suffix: 'conv_in',
      title: node => `${node.label}: Noisy Latent Stem (ConvIn 3x3)`,
      headline: () => 'Lift 4-channel noisy latent z_t into initial U-Net feature width',
      body: (_n, _ir, _H, _L, f = 8) => [
        `Every denoising step starts from noisy latent z_t of shape [B, 4, H/${f}, W/${f}] (16 channels for Flux/SD3).`,
        'A single 3x3 conv_in layer lifts 4 channels into the base model width (320 channels in SDXL) while preserving every spatial coordinate.',
      ],
      legend: [
        { role: 'act', text: 'Green noisy latent z_t at step t.' },
        { role: 'vision', text: 'Purple 3x3 spatial convolution stem.' },
      ],
      formula: (_n, f = 8) => `h_0 = Conv2d_3x3(z_t) in R^{B x C_0 x H/${f} x W/${f}}`,
      shape: (_n, _H, f = 8) => `[B, C_0, H/${f}, W/${f}]`,
      role: 'vision',
      animKind: 'patchify',
      visualKind: 'conv_scan',
      tensorPatterns: ['conv_in'],
    },
    {
      suffix: 'down_resblock',
      title: node => `${node.label}: AdaGN Time-Conditioned ResNet Blocks`,
      headline: () => 'Inject timestep scale/shift and emit high-res skip features',
      body: () => [
        'GroupNorm standardizes channel groups, and timestep embedding t_emb injects per-channel scale and shift so residual convolutions behave differently at high vs low noise levels.',
        'Residual outputs are saved onto the skip connection stack before every 2x spatial downsample so fine edges are never lost.',
      ],
      legend: [
        { role: 'agg', text: 'Amber GroupNorm + timestep modulation scale/shift.' },
        { role: 'act', text: 'Green skip activations queued for U-Net decoder concatenation.' },
      ],
      formula: () => 'h = h_skip + Conv2(SiLU(GN(Conv1(h)) * (1 + scale(t)) + shift(t)))',
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'norm',
      visualKind: 'adaln_mod',
      tensorPatterns: ['down_blocks\\..*resnets'],
    },
    {
      suffix: 'down_cross_attn',
      title: node => `${node.label}: Spatial Self-Attn & Prompt Cross-Attn`,
      headline: () => 'Spatial latent tokens attend to CLIP prompt words',
      body: () => [
        'Each 2D spatial position is flattened into a token query Q_img, attending first to other image pixels (spatial self-attention) and then cross-attending to CLIP prompt keys and values K_txt, V_txt.',
        'This binds words like "sunset" or "red hat" directly onto exact 2D regions inside the latent feature grid.',
      ],
      legend: [
        { role: 'weight', text: 'Blue Q/K/V cross-attention projection matrices.' },
        { role: 'adapter', text: 'Pink CLIP prompt conditioning attending onto spatial queries.' },
      ],
      analogy: 'Like each pixel asking every word in the prompt: "Am I supposed to paint part of you right here?"',
      formula: () => 'Z = Softmax((Q_img * K_txt^T) / sqrt(d_k)) * V_txt',
      shape: () => '[B, H_s*W_s, C_s]',
      role: 'activation',
      animKind: 'softmax',
      visualKind: 'softmax',
      previewKind: 'cross_attention',
      tensorPatterns: ['down_blocks\\..*attentions', 'transformer_blocks'],
    },
    {
      suffix: 'down_cascade',
      title: node => `${node.label}: Multi-Scale Downsample Sweep`,
      headline: node => `Sweep across ${Math.max(1, node.repeatCount)} encoder resolution stages`,
      body: node => [
        `${node.summary}`,
        'Each downsample resolution (H/8 -> H/16 -> H/32) doubles or preserves channel depth while storing high-resolution skip tensors on the U-Net bridge.',
      ],
      legend: [{ role: 'act', text: 'Progressive multi-scale encoder compression emitting skip rails.' }],
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'aggregate',
      animKind: 'patchify',
      visualKind: 'unet_skip',
      isCascade: true,
      layerWords: ['Down Stage', 'Down Stage'],
      tensorPatterns: ['down_blocks\\.'],
    },
  ],
  unet_bottleneck: [
    {
      suffix: 'mid_res',
      title: node => `${node.label}: Bottleneck Time ResBlock`,
      headline: () => 'Refine lowest-resolution semantic layout at U-turn',
      body: () => [
        'At the narrowest, deepest point of the U-Net (highest channel width, smallest H x W), residual convolutions combine global composition with timestep t_emb.',
      ],
      legend: [{ role: 'weight', text: 'Deepest bottleneck 3x3 convolutions (1280ch in SDXL).' }],
      formula: () => 'h_mid = h + Conv_mid2(SiLU(GN(Conv_mid1(h) + proj(t_emb))))',
      shape: node => node.shapeStr,
      role: 'weights',
      animKind: 'swiglu',
      visualKind: 'conv_scan',
      tensorPatterns: ['mid_block\\.resnets'],
    },
    {
      suffix: 'mid_xattn',
      title: node => `${node.label}: Bottleneck Spatial Cross-Attention`,
      headline: () => 'Synchronize whole-canvas semantics with prompt embeddings',
      body: node => [
        `${node.summary}`,
        'Because the grid is small here, full spatial self-attention + prompt cross-attention is cheap and coordinates global object relationships across the entire image.',
      ],
      legend: [{ role: 'adapter', text: 'Cross-attention matrix aligning global layout with prompt semantics.' }],
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'softmax',
      visualKind: 'softmax',
      previewKind: 'cross_attention',
      tensorPatterns: ['mid_block\\.attentions'],
    },
  ],
  unet_up: [
    {
      suffix: 'skip_concat',
      title: node => `${node.label}: Encoder-Decoder Skip Concatenation`,
      headline: () => 'Merge high-resolution encoder skip channels with decoder features',
      body: () => [
        'Each U-Net up-stage pops its paired skip activation tensor saved during downsampling and concatenates it along the channel axis.',
        'Skip connections prevent fine spatial detail from being washed out at the bottleneck.',
      ],
      legend: [
        { role: 'adapter', text: 'Pink skip connection bridging encoder stage s directly into decoder stage s.' },
        { role: 'act', text: 'Green channel-concatenated feature tensor.' },
      ],
      analogy: 'Like tracing fine outlines over a light-table copy of the original sketch while painting in the colors.',
      formula: () => 'h_cat = Concat(h_up, h_down_skip, dim=C)',
      shape: (_n, _H, f = 8) => `[B, 2*C_s, H/(${f}*2^s), W/(${f}*2^s)]`,
      role: 'adapter',
      animKind: 'merger',
      visualKind: 'unet_skip',
      tensorPatterns: ['up_blocks\\.'],
    },
    {
      suffix: 'up_attn',
      title: node => `${node.label}: Up-Block ResNet + Cross-Attention`,
      headline: () => 'Refine upsampled textures conditioned on text and timestep',
      body: () => [
        'Time-conditioned ResBlocks reduce the doubled concatenated channel width, followed by spatial self- and cross-attention to refine fine object details.',
        'Upsample convolutions then double H and W before moving up one scale.',
      ],
      legend: [{ role: 'weight', text: 'Decoder up-block ResNet + spatial cross-attention blocks.' }],
      formula: () => 'h_up^s = Upsample2x(CrossAttn(ResBlock(h_cat, t_emb), c_txt))',
      shape: (_n, _H, f = 8) => `[B, C_0, H/${f}, W/${f}]`,
      role: 'weights',
      animKind: 'softmax',
      visualKind: 'softmax',
      previewKind: 'cross_attention',
      tensorPatterns: ['up_blocks\\..*attentions', 'up_blocks\\..*resnets'],
    },
    {
      suffix: 'noise_pred_cfg',
      title: node => `${node.label}: Noise Prediction & Classifier-Free Guidance`,
      headline: () => 'Steer predicted noise away from unconditional baseline',
      body: () => [
        'A final ConvOut projects features back to C_lat latent noise channels (e.g. 4 in SD/SDXL, 16 in Flux/SD3). Under Classifier-Free Guidance (CFG), two passes (unconditional + prompted) are combined with guidance scale w.',
        'The guided residual eps_hat subtracts structured noise along the scheduler step size.',
      ],
      legend: [{ role: 'agg', text: 'Amber CFG weighted difference steering toward the text prompt.' }],
      formula: () => 'eps_hat = eps_uncond + w * (eps_cond - eps_uncond)',
      shape: (_n, _H, f = 8) => `[B, C_lat, H/${f}, W/${f}]`,
      role: 'aggregate',
      animKind: 'residual',
      visualKind: 'denoising_loop',
      tensorPatterns: ['conv_out'],
    },
    {
      suffix: 'denoise_loop',
      title: node => `${node.label}: Iterative Denoising Schedule Loop`,
      headline: () => 'Repeat U-Net denoising across T scheduler steps (t = T -> 0)',
      body: node => [
        `${node.summary}`,
        'Across 20-50 Euler/DPM-Solver denoising iterations, pure Gaussian noise z_T sharpens step-by-step: early high-noise steps settle global composition while late low-noise steps add crisp edges before passing clean latent z_0 to the VAE decoder.',
      ],
      legend: [{ role: 'act', text: 'Green latent z_t progressively clearing from pure noise into clean structure.' }],
      analogy: 'Like a sculptor carving coarse mass first and switching to fine sandpaper on the final passes.',
      formula: () => 'z_{t-1} = Step_Scheduler(z_t, eps_hat_t, sigma_t) for t = T .. 1 -> z_0',
      shape: node => node.shapeStr,
      role: 'vision',
      animKind: 'residual',
      visualKind: 'denoising_loop',
      isCascade: true,
      layerWords: ['Denoise Step', 'Denoise Step'],
      tensorPatterns: ['unet', 'conv_out'],
    },
  ],
  conv_pyramid: [
    {
      suffix: 'conv_stem',
      title: node => `${node.label}: Spatial / Temporal Convolution Stem`,
      headline: () => 'Extract local edges and patterns with sliding conv kernels',
      body: () => [
        'Sliding learned filter kernels (3x3, 5x5, or 7x7 depthwise) sweep across spatial/temporal positions to detect oriented edges, textures, and local gradients.',
      ],
      legend: [{ role: 'vision', text: 'Purple sliding convolution receptive field computing local dot products.' }],
      formula: () => 'y[p] = sum_{k in K} W[k] * x[p + k] + b',
      shape: node => node.shapeStr,
      role: 'vision',
      animKind: 'patchify',
      visualKind: 'conv_scan',
      tensorPatterns: ['conv', 'stem', 'downsample'],
    },
    {
      suffix: 'conv_res',
      title: node => `${node.label}: Depthwise / Bottleneck Residual Blocks`,
      headline: () => 'Mix channels pointwise and add skip residual across pyramid scales',
      body: node => [
        `${node.summary}`,
        'Each scale expands channels via 1x1 convolutions (or inverted bottleneck), applies GroupNorm/LayerNorm + SiLU/GELU, and adds the skip residual back cleanly.',
      ],
      legend: [{ role: 'act', text: 'Green pyramidal feature activations flowing across scales.' }],
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'residual',
      visualKind: 'layer_stack',
      isCascade: true,
      layerWords: ['Conv Block', 'Conv Block'],
      tensorPatterns: ['stages', 'layers', 'blocks'],
    },
    {
      suffix: 'conv_pool',
      title: node => `${node.label}: Multi-Scale Feature Aggregation`,
      headline: () => 'Pool spatial grids into compact semantic representation',
      body: () => [
        'Global average pooling or pyramidal feature concatenation compresses high-level semantic channels for downstream prediction heads.',
      ],
      legend: [{ role: 'agg', text: 'Amber channel-pooled summary vector.' }],
      formula: () => 'z_pool = Mean_{h, w}(h_final[b, :, h, w])',
      shape: node => node.shapeStr,
      role: 'aggregate',
      animKind: 'norm',
      visualKind: 'norm',
    },
  ],
}

export function narrateUnetStage(
  detected: UnetDetectedSpec,
  stage: BlockFlowStageInput,
  _ctx: BlockNarrationContext,
): BlockStageNarration | null {
  const idLower = stage.id.toLowerCase()
  const titleLower = stage.title.toLowerCase()
  if (!/unet|down_block|mid_block|up_block|skip_concat|conv_pyramid|conv_in/.test(idLower + ' ' + titleLower)) {
    return null
  }
  if (stage.richMeta) {
    return {
      chapter: stage.richMeta.chapter,
      headline: stage.richMeta.headline,
      body: stage.richMeta.body,
      legend: stage.richMeta.legend,
      analogy: stage.richMeta.analogy,
    }
  }
  return {
    chapter: detected.isConvPyramidOnly ? 'Convolutional Pyramid' : 'Spatial U-Net & Skip Bridges',
    headline: detected.isConvPyramidOnly
      ? 'Extract multi-scale local features via strided ResNet / Conv blocks'
      : 'Preserve high-frequency edges via encoder-decoder skip concatenations',
    body: [
      stage.subtitle ||
        'Multi-scale convolutions alternate resolution downsampling and upsampling while concatenating saved skip activations directly into matching decoder stages.',
    ],
    legend: [
      { role: 'adapter', text: 'Pink encoder-decoder skip concatenation rails.' },
      { role: 'vision', text: 'Violet spatial ResNet and cross-attention feature pyramid.' },
    ],
  }
}
