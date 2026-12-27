import { registerBlock3D } from '../atlas3dRegistry'
import type {
  BlockPlugin3D,
  ComposableBlock3DMotifContext,
  ComposableBlock3DMotifResult,
} from '../atlas3dTypes'
import { appendComposableSatellite3D } from '../../../visualization/diagram/atlas/domainFamilies'

/**
 * 3D Composable Motif Builder for Audio & Speech Codecs (`block.audio`).
 * Renders mel/STFT harmonic cylinder banks, stacked multi-codebook RVQ cylinders,
 * and waveform reconstruction prisms for vocoders.
 */
export function buildAudioComposableMotif3D(
  ctx: ComposableBlock3DMotifContext,
): ComposableBlock3DMotifResult {
  const { node, mainBlk } = ctx
  const text = `${node.id} ${node.label} ${node.badge} ${node.summary}`.toLowerCase()
  const dxOff = -mainBlk.dx * 0.78

  if (/\b(?:rvq|codebook|quantiz\w*|encodec|mimi|dac|snac|soundstream)\b/.test(text) || node.componentKind === 'rvq_codebook') {
    return appendComposableSatellite3D(ctx, [0, 1, 2, 3].map(lvl => ({
      suffix: `rvq_q${lvl + 1}`,
      label: lvl === 0 ? 'RVQ Q1 (coarse)' : lvl === 3 ? 'RVQ Q4..K' : `RVQ Q${lvl + 1}`,
      desc: `Residual vector quantizer codebook level ${lvl + 1}`,
      role: lvl === 0 ? 'adapter' : lvl % 2 === 0 ? 'weight' : 'act',
      shape3d: 'cylinder',
      dxOff: dxOff - lvl * 3.8,
      dyOff: 1.6 - lvl * 1.4,
      dzOff: -1.4 - lvl * 1.2,
      w: Math.max(2.8, 4.8 - lvl * 0.5),
      h: Math.max(2.8, 5.4 - lvl * 0.6),
      d: Math.max(2.8, 4.8 - lvl * 0.5),
      cells: [8, 24, 1],
    })))
  }

  if (/\b(?:vocoder|istft|hifi|wave|synth|audio_out)\b/.test(text) || node.opKind === 'renderer') {
    return appendComposableSatellite3D(ctx, [
      {
        suffix: 'vocoder_prism',
        label: 'HiFi-GAN / iSTFT',
        desc: 'Upsampling acoustic filterbank converting latent frames to waveform',
        role: 'vision',
        shape3d: 'prism',
        dxOff,
        dyOff: 0.4,
        dzOff: -1.8,
        w: 5.8,
        h: 5.8,
        d: 5.8,
        cells: [16, 24, 1],
      },
      {
        suffix: 'wave_coil',
        label: 'PCM Waveform',
        desc: 'Time-domain continuous audio sample stream',
        role: 'act',
        shape3d: 'torus',
        dxOff: dxOff - 7.8,
        dyOff: -0.2,
        dzOff: -2.4,
        w: 5.2,
        h: 5.2,
        d: 2.2,
        cells: [24, 8, 1],
      },
    ])
  }

  return appendComposableSatellite3D(ctx, [0, 1, 2].map(band => ({
    suffix: `mel_band_${band}`,
    label: band === 0 ? 'Mel Low' : band === 1 ? 'Mel Mid' : 'Mel High',
    desc: `Filterbank spectral energy band ${band + 1} extracted by STFT frontend`,
    role: band === 1 ? 'act' : 'vision',
    shape3d: 'cylinder',
    dxOff: dxOff - band * 4.0,
    dyOff: 1.0 - band * 1.1,
    dzOff: -1.6 - band * 0.9,
    w: 3.4,
    h: 5.6 - band * 0.6,
    d: 3.4,
    cells: [12, 24, 1],
  })))
}

export const audio3dPlugin: BlockPlugin3D = {
  blockId: 'block.audio',
  ownedFlowIds: ['flow_audio_in', 'flow_frontend', 'flow_rvq', 'flow_vocoder'],
  matchesComposableNode: (node, spec) => {
    const family = spec.subfamilyGraph?.domainFamily
    if (family !== 'audio' || node.opKind === 'io') return false
    if (node.componentKind === 'rvq_codebook' || node.opKind === 'conv' || node.opKind === 'renderer' || node.opKind === 'sampler') {
      return true
    }
    const text = `${node.id} ${node.label} ${node.badge} ${node.summary} ${spec.subfamilyGraph?.subfamilyId ?? ''}`.toLowerCase()
    return /\b(?:rvq|codebook|quantiz\w*|encodec|mimi|dac|snac|soundstream|mel|stft|spec|vocoder|istft|hifi)\b/.test(text)
  },
  buildComposableMotif3D: buildAudioComposableMotif3D,
}

registerBlock3D(audio3dPlugin)
