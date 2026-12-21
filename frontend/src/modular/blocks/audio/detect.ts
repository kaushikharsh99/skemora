import type { ConcreteTopologyNode, DomainFamilyId } from '../../../engine/domains/types'
import type { BlockDetectContext } from '../types'

export type AudioBlueprintKind = 'audio_frontend' | 'rvq_codebook' | 'vocoder_synth'

export interface AudioDetectedSpec {
  hiddenSize: number
  hasFrontend: boolean
  hasRvq: boolean
  hasVocoder: boolean
}

export function inferAudioComponentKind(
  node: Pick<ConcreteTopologyNode, 'id' | 'label' | 'badge' | 'summary' | 'componentKind' | 'opKind'>,
  domainFamily?: DomainFamilyId,
  _subfamilyId = '',
): AudioBlueprintKind | null {
  if (
    node.componentKind === 'audio_frontend' ||
    node.componentKind === 'rvq_codebook' ||
    node.componentKind === 'vocoder_synth'
  ) {
    return node.componentKind
  }
  const text = `${node.id} ${node.label} ${node.badge} ${node.summary}`.toLowerCase()
  if (
    domainFamily === 'audio' &&
    (node.opKind === 'io' || node.opKind === 'embed' || /\b(?:mel|stft|spectrogram|waveform|conformer|fbank)\b/.test(text))
  ) {
    return 'audio_frontend'
  }
  if (/\b(?:vocoder|hifigan|bigvgan|vocos|istft|waveform\s+synth)\b/.test(text)) return 'vocoder_synth'
  if (/\b(?:rvq|codebook|quantiz\w*|vector\s+quant|fsq)\b/.test(text)) return 'rvq_codebook'
  return null
}

export function detectAudio(ctx: BlockDetectContext): AudioDetectedSpec | null {
  const { spec } = ctx
  const ir = spec.subfamilyGraph
  const family = ir?.domainFamily ?? spec.domainClassification?.domainFamily
  const sfId = ir?.subfamilyId ?? ''
  let hasFrontend = false
  let hasRvq = false
  let hasVocoder = false
  for (const node of ir?.nodes ?? []) {
    const k = inferAudioComponentKind(node, family, sfId)
    if (k === 'audio_frontend') hasFrontend = true
    if (k === 'rvq_codebook') hasRvq = true
    if (k === 'vocoder_synth') hasVocoder = true
  }
  if (family !== 'audio' && !hasFrontend && !hasRvq && !hasVocoder) {
    return null
  }
  return {
    hiddenSize: spec.hidden_size || 768,
    hasFrontend: hasFrontend || family === 'audio',
    hasRvq,
    hasVocoder,
  }
}
