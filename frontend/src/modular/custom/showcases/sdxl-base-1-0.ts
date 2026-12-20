import type { CustomShowcaseRecord } from '../types'

const SDXL_BASE_SHOWCASE: CustomShowcaseRecord = {
  id: 'sdxl-base-1-0',
  repoIds: ['stabilityai/stable-diffusion-xl-base-1.0'],
  mode: 'polish',
  family: 'vision',
  subfamilyId: 'vision.diffusion_latent_unet',
  archetypeId: 'diffusion_unet',
  displayName: 'Stable Diffusion XL 1.0 (Dual-CLIP + UNet + 4ch KL-VAE)',
  paperOrFamily: 'Stability AI SDXL',
  architectureSummary:
    'Dual text conditioning (CLIP-L/14 + OpenCLIP-bigG/14 concatenated to 2048d + pooled micro-conditioning), heterogeneous 3-level UNet with encoder-decoder skip rails, and 4-channel 8x KL-VAE.',
  distinctiveMechanisms: [
    'Concatenates CLIP-ViT/L (768d) + OpenCLIP-ViT/bigG (1280d) into 2048d cross-attention memory',
    'Add-embedding micro-conditioning injects original size, crop coordinates, and aspect ratio into timestep AdaGN',
    'Asymmetric 3-stage UNet places heavier spatial transformer stacks at middle resolutions (32x32, 64x64)',
  ],
  accentColor: '#5c6a8e',
  liveExplanationFocus:
    'Follows dual-CLIP text conditioning through U-Net downsampling, bottleneck cross-attention, and skip-connected upsampling before 8x VAE pixel synthesis.',
}

export default SDXL_BASE_SHOWCASE
