/**
 * Audio Frontend & Codec Primitive Adapters (`src/modular/primitives/audio.ts`).
 *
 * Blueprint definitions live inside vertical `block.audio` (`../blocks/audio`).
 */
import type { ComponentPrimitive } from './types'

export { AUDIO_BLUEPRINTS } from '../blocks/audio'

export const AUDIO_FRONTEND_PRIMITIVE: ComponentPrimitive = {
  id: 'prim.audio_frontend',
  category: 'audio',
  displayName: 'Waveform / Mel-Spectrogram / Conformer Front-End',
  matchesEvidence(evidence, spec) {
    return (
      spec?.domainClassification?.domainFamily === 'audio' ||
      Boolean(spec?.subfamilyGraph?.nodes.some(n => n.componentKind === 'audio_frontend')) ||
      evidence.schedule.allTensors.some(t => /feature_extractor|mel|conv1d|dvae/i.test(t.key))
    )
  },
  atlasFlowIds() {
    return []
  },
}

export const AUDIO_CODEC_PRIMITIVE: ComponentPrimitive = {
  id: 'prim.audio_codec',
  category: 'audio',
  displayName: 'Residual Vector Quantizer (RVQ) + Neural Vocoder (Vocos / BigVGAN)',
  matchesEvidence(evidence, spec) {
    return (
      Boolean(spec?.subfamilyGraph?.nodes.some(n => n.componentKind === 'rvq_codebook' || n.componentKind === 'vocoder_synth')) ||
      evidence.schedule.allTensors.some(t => /quantizer|codebook|vocos|bigvgan|hifigan/i.test(t.key))
    )
  },
  atlasFlowIds() {
    return []
  },
}
