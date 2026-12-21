import { fmt, type SubStepBlueprint } from '../../primitives/blueprintTypes'
import type { BlockFlowStageInput, BlockNarrationContext, BlockStageNarration } from '../types'
import type { DitDetectedSpec } from './detect'

export const DIT_BLUEPRINTS: Record<'timestep_schedule' | 'dit_block', SubStepBlueprint[]> = {
  timestep_schedule: [
    {
      suffix: 'sinusoid',
      title: node => `${node.label}: Sinusoidal Timestep Frequencies`,
      headline: () => 'Encode scalar noise step t as multi-frequency sin/cos waves',
      body: () => [
        'Each diffusion/flow iteration feeds a single scalar timestep t in [0, T]. Because scalars alone lack expressivity, sinusoidal positional frequencies map t across logarithmically spaced wavelengths.',
        'High frequencies let the network tell fine final polish steps apart from coarse early layout steps.',
      ],
      legend: [{ role: 'act', text: 'Sine and cosine frequency vector representing current noise level t.' }],
      analogy: 'Like reading both the hour hand and second hand on a clock so you know both coarse progress and tiny final ticks.',
      formula: () => 'phi(t) = [cos(t * omega_k), sin(t * omega_k)]_{k=1..D/2}',
      shape: (_n, H) => `[B, ${Math.min(1280, Math.max(256, H))}]`,
      role: 'input',
      animKind: 'rope',
      visualKind: 'denoising_loop',
      tensorPatterns: ['time_proj', 'time_embed'],
    },
    {
      suffix: 'time_mlp',
      title: node => `${node.label}: Timestep Projection MLP`,
      headline: () => 'Transform frequency wave into channel scale and shift signals',
      body: (node, _ir, H) => [
        `${node.summary}`,
        `A two-layer SiLU MLP transforms the sinusoidal basis into embedding vector t_emb matching the model hidden width (~${fmt(H)}) so every AdaLN-Zero block can adjust normalization gain and shift for step t.`,
      ],
      legend: [
        { role: 'weight', text: 'Blue time_embedding linear projections.' },
        { role: 'agg', text: 'Amber modulation vector broadcasted into every residual block.' },
      ],
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'weights',
      animKind: 'swiglu',
      visualKind: 'adaln_mod',
      tensorPatterns: ['time_embedding', 'time_mlp'],
    },
  ],
  dit_block: [
    {
      suffix: 'dit_patch',
      title: node => `${node.label}: Latent Patchify + 2D/3D RoPE`,
      headline: () => 'Flatten spatial/video latents into patch tokens with rotary coords',
      body: () => [
        'Instead of 2D U-Net skip pyramids, Diffusion Transformers patchify VAE latents directly into a unified token sequence.',
        '2D or 3D Rotary Position Embeddings (RoPE) preserve aspect ratios and temporal frame coordinates natively.',
      ],
      legend: [{ role: 'vision', text: 'Purple latent patch projection + rotary coordinate grid.' }],
      formula: () => 'X_0 = PatchEmbed(z_t) in R^{B x N_lat x D}',
      shape: node => node.shapeStr,
      role: 'vision',
      animKind: 'patchify',
      visualKind: 'patchify',
      tensorPatterns: ['pos_embed', 'x_embedder', 'patch_embed'],
    },
    {
      suffix: 'dit_adaln',
      title: node => `${node.label}: AdaLN-Zero Scale, Shift & Gate`,
      headline: () => 'Modulate LayerNorm and residual gates directly from timestep t_emb',
      body: () => [
        'Each DiT block predicts 6 modulation vectors (shift/scale/gate for Attention and FFN) from the timestep + pooled text vector.',
        'Zero-initializing the residual gate alpha makes deep DiT blocks start near identity for stable flow-matching training.',
      ],
      legend: [{ role: 'agg', text: 'Amber (gamma, beta, alpha) modulation signals scaling token norms.' }],
      formula: () => 'x_mod = LayerNorm(x) * (1 + gamma(t)) + beta(t), out = x + alpha(t) * f(x_mod)',
      shape: node => node.shapeStr,
      role: 'aggregate',
      animKind: 'norm',
      visualKind: 'adaln_mod',
      tensorPatterns: ['norm1', 'adaLN_modulation'],
    },
    {
      suffix: 'dit_attn',
      title: node => `${node.label}: Joint / Cross-Modal DiT Attention`,
      headline: () => 'Jointly attend across latent patches and conditioning text tokens',
      body: () => [
        'MMDiT / DiT attention lets visual latent tokens and text prompt tokens communicate bidirectionally (with modality-specific QKV projections in dual-stream blocks).',
      ],
      legend: [{ role: 'weight', text: 'Blue joint or dual-stream attention Q/K/V weights.' }],
      formula: () => 'Attn([Q_img; Q_txt], [K_img; K_txt], [V_img; V_txt])',
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'softmax',
      visualKind: 'softmax',
      previewKind: 'bidirectional',
      tensorPatterns: ['attn', 'double_blocks', 'single_blocks'],
    },
    {
      suffix: 'dit_cascade',
      title: node => `${node.label}: Deep DiT Block Stack & Flow Denoising`,
      headline: node => `Sweep across ${Math.max(1, node.repeatCount)} DiT blocks & velocity steps`,
      body: node => [
        `${node.summary}`,
        'Repeating stacked DiT blocks predict the rectified-flow velocity v_theta(z_t, t), integrating cleanly along straight trajectories z_{t-dt} = z_t - dt * v_theta to yield clean latents.',
      ],
      legend: [{ role: 'act', text: 'Green latent trajectory integrating velocity across DiT depth & time.' }],
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'weights',
      animKind: 'swiglu',
      visualKind: 'denoising_loop',
      isCascade: true,
      layerWords: ['DiT Block', 'DiT Block'],
      tensorPatterns: ['blocks\\.', 'transformer_blocks'],
    },
  ],
}

export function narrateDitStage(
  detected: DitDetectedSpec,
  stage: BlockFlowStageInput,
  _ctx: BlockNarrationContext,
): BlockStageNarration | null {
  const idLower = stage.id.toLowerCase()
  const titleLower = stage.title.toLowerCase()
  if (!/\b(?:dit|mmdit|adaln|timestep|sinusoid|flow_step)\b/.test(idLower + ' ' + titleLower)) {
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
    chapter: detected.isMmDit ? 'MMDiT Flow Transformer' : 'Diffusion Transformer (DiT)',
    headline: `Modulate and attend over latent patches across ${detected.numBlocks} DiT blocks`,
    body: [
      stage.subtitle ||
        `Each DiT block receives AdaLN-Zero scale/shift/gate parameters conditioned on diffusion timestep t and updates latent tokens in ${fmt(detected.hiddenSize)} dims.`,
    ],
    legend: [
      { role: 'agg', text: 'Amber AdaLN-Zero modulation signals.' },
      { role: 'weight', text: 'Blue DiT / MMDiT attention and FFN weights.' },
    ],
  }
}
