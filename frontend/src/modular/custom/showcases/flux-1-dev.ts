import type { CustomShowcaseRecord } from '../types'

const FLUX_1_DEV_SHOWCASE: CustomShowcaseRecord = {
  id: 'flux-1-dev',
  repoIds: ['black-forest-labs/FLUX.1-dev', 'black-forest-labs/FLUX.1-schnell'],
  mode: 'bespoke',
  family: 'vision',
  subfamilyId: 'vision.diffusion_mmdit_flow_matching',
  archetypeId: 'diffusion_dit',
  displayName: 'FLUX.1 Dev (12B Hybrid MMDiT + T5-XXL/CLIP + 16ch VAE)',
  paperOrFamily: 'Black Forest Labs (FLUX.1)',
  architectureSummary:
    '12B Rectified-Flow Multimodal Diffusion Transformer pairing 19 dual-stream MMDiT blocks and 38 single-stream parallel DiT blocks (D=3072, 24 heads, 2D RoPE) with T5-XXL + CLIP-L conditioning and a 16-ch Flow KL-VAE.',
  distinctiveMechanisms: [
    '19 Dual-Stream MMDiT blocks + 38 Single-Stream DiT blocks (57 blocks, D=3072)',
    'Joint image-text attention with QK-Norm and 2D spatial Rotary Embeddings',
    'T5-XXL sequence conditioning (4096d -> 3072d) + CLIP-L pooled guidance vector',
    '16-channel rectified-flow KL-VAE (8x spatial downsample)',
  ],
  accentColor: '#5c6a8e',
  leftCallouts: [
    { title: '16-Ch Flow VAE', detail: '2x2 latent patchify + 2D RoPE' },
    { title: 'T5-XXL + CLIP-L', detail: 'Dual text K/V + pooled guidance' },
  ],
  rightCallouts: [
    { title: '19 Dual + 38 Single DiT', detail: '12B params · D=3,072 · 24 heads' },
  ],
  stageOverrides: {
    mmdit_joint: {
      label: '19 Dual + 38 Single MMDiT Stack',
      badge: '57x MMDiT',
      formula: 'Attn([Q_img; Q_txt], [K_img; K_txt], [V_img; V_txt]) -> v_theta',
      summary:
        'Runs 19 dual-stream modality-specific QKV/FFN blocks followed by 38 unified parallel single-stream DiT blocks.',
      innerBlocks: [
        { idSuffix: 'adaln1', label: 'AdaLN-Zero (t + cond)', sublabel: 'gamma_1, beta_1, alpha_1', kind: 'norm' },
        {
          idSuffix: 'hero',
          label: 'Dual-Stream & Single-Stream MMDiT Velocity Stack',
          sublabel: '[B, N_img + L_txt, D]',
          kind: 'attn',
          expandable: true,
        },
        { idSuffix: 'res1', label: '+', kind: 'residual' },
        { idSuffix: 'xattn', label: 'Joint Text-Image Stream', sublabel: 'K, V from T5-XXL + CLIP', kind: 'cross_attn' },
        { idSuffix: 'res2', label: '+', kind: 'residual' },
        { idSuffix: 'norm2', label: 'AdaLN Pre-FFN Norm', kind: 'norm' },
        { idSuffix: 'ffn', label: 'SwiGLU / Parallel FFN', kind: 'ffn', expandable: true },
        { idSuffix: 'res3', label: '+', kind: 'residual' },
      ],
    },
    mmdit_vae: {
      label: '16-Ch Flow KL-VAE Decoder',
      badge: '16-CH VAE',
      formula: 'x_0 = VAE_Dec(Unscale(z_0))',
      summary: 'Unscales clean 16-channel rectified-flow latents and upsamples 8x into crisp RGB pixels.',
      innerBlocks: [
        { idSuffix: 'gn', label: 'Channel GroupNorm + SiLU', kind: 'norm' },
        { idSuffix: 'hero', label: '16-Ch Flow KL-VAE Latent Decoder', sublabel: '[B, 3, H, W]', kind: 'conv', expandable: true },
        { idSuffix: 'res1', label: '+', kind: 'residual' },
      ],
    },
  },
  liveExplanationFocus:
    'Traces FLUX.1 Dev across T5-XXL + CLIP-L text conditioning, guidance-distilled AdaLN timestep modulation, 19+38 MMDiT velocity integration, and 16-ch Flow KL-VAE decoding.',
  narrationOverrides: {
    flow_mmdit_text: {
      headline: 'FLUX.1 Dev: Multi-Text Encoders (T5-XXL + CLIP-L)',
      summary: 'Encodes detailed prompt text via 4096d T5-XXL and pooled CLIP-L style vectors before joint MMDiT alignment.',
      formula: 'c_txt = Proj(Concat(T5_XXL, CLIP_L))',
    },
    flow_mmdit_joint: {
      headline: 'FLUX.1 Dev: 19 Dual-Stream + 38 Single-Stream MMDiT Velocity Stack',
      summary: 'Executes dual-stream modality-specific QKV/FFN blocks then 38 single-stream parallel DiT blocks for rectified-flow ODE denoising.',
      formula: 'Attn([Q_img; Q_txt], [K_img; K_txt], [V_img; V_txt]) -> v_theta',
    },
    flow_mmdit_vae: {
      headline: 'FLUX.1 Dev: 16-Ch Flow KL-VAE Latent Decoder',
      summary: 'Rescales denoised 16-channel rectified-flow latents and upsamples 8x through high-fidelity ResNet stages into RGB pixels.',
      formula: 'x_0 = VAE_Dec(Unscale(z_0))',
    },
  },
}

export default FLUX_1_DEV_SHOWCASE
