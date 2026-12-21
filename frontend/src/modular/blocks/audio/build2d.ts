import type { SemanticNode } from '../../../engine/semantic/types'
import type { Block2DContext } from '../types'
import type { AudioDetectedSpec } from './detect'

/**
 * Builds a structured 2D SemanticNode for Audio Frontend / RVQ Codebook / Neural Vocoder pipelines.
 */
export function buildAudio2D(detected: AudioDetectedSpec, ctx: Block2DContext): SemanticNode {
  const { idPrefix, component } = ctx
  const H = detected.hiddenSize
  const children: SemanticNode[] = []

  if (detected.hasFrontend) {
    children.push({
      id: `${idPrefix}_audio_frontend`,
      kind: 'structural_module',
      label: 'Mel / STFT Acoustic Front-End',
      sublabel: `Waveform -> spectrogram -> strided Conv1d [D=${H}]`,
      badge: 'MEL / CONV',
      component,
      params: null,
      verified_params: null,
      estimated_params: null,
      param_source: 'unknown',
      shape_str: `[B, T_frames, ${H}]`,
      is_expandable: false,
      default_detail_level: 2,
    })
  }
  if (detected.hasRvq) {
    children.push({
      id: `${idPrefix}_audio_rvq`,
      kind: 'structural_module',
      label: 'Residual Vector Quantizer (RVQ)',
      sublabel: 'Hierarchical coarse-to-fine discrete codebook levels',
      badge: 'RVQ',
      component,
      params: null,
      verified_params: null,
      estimated_params: null,
      param_source: 'unknown',
      shape_str: '[B, Q_codebooks, T_frames]',
      is_expandable: false,
      default_detail_level: 2,
    })
  }
  if (detected.hasVocoder) {
    children.push({
      id: `${idPrefix}_audio_vocoder`,
      kind: 'structural_module',
      label: 'Transposed Conv + Snake Vocoder',
      sublabel: 'Upsamples quantized frames into continuous waveform',
      badge: 'VOCODER',
      component,
      params: null,
      verified_params: null,
      estimated_params: null,
      param_source: 'unknown',
      shape_str: '[B, 1, T_samples]',
      is_expandable: false,
      default_detail_level: 2,
    })
  }

  return {
    id: `${idPrefix}_audio`,
    kind: 'structural_component',
    label: `Audio Codec & Acoustic Stack (${H}d)`,
    sublabel: 'Spectrogram / Acoustic Conv -> RVQ Codebooks -> Waveform Vocoder',
    badge: 'AUDIO',
    component,
    params: null,
    verified_params: null,
    estimated_params: null,
    param_source: 'unknown',
    shape_str: `[B, T_samples] <-> [B, T_frames, ${H}]`,
    is_expandable: true,
    default_detail_level: 1,
    children,
  }
}
