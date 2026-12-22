import type { SubStepBlueprint } from '../../primitives/blueprintTypes'
import type { BlockFlowStageInput, BlockNarrationContext, BlockStageNarration } from '../types'
import type { AudioDetectedSpec } from './detect'

export const AUDIO_BLUEPRINTS: Record<'audio_frontend' | 'rvq_codebook' | 'vocoder_synth', SubStepBlueprint[]> = {
  audio_frontend: [
    {
      suffix: 'audio_stft',
      title: node => `${node.label}: Waveform Framing & Mel Spectrogram`,
      headline: () => 'Convert continuous 1D waveform into time-frequency spectrogram frames',
      body: () => [
        'Raw audio pressure samples are sliced into overlapping Hamming/Hann frames, transformed via STFT, and projected onto perceptual Mel frequency bins.',
        'Each time slice becomes a frequency spectrum vector suitable for 1D/2D convolutions or transformer patches.',
      ],
      legend: [
        { role: 'io', text: '1D waveform pressure trace across sample time.' },
        { role: 'vision', text: 'Time-frequency Mel spectrogram heatmap.' },
      ],
      analogy: 'Like turning an orchestra recording into sheet music bars showing pitch height across time.',
      formula: () => 'S_mel = log(MelFilterbank * |STFT(waveform)|^2 + eps)',
      shape: node => node.shapeStr,
      role: 'input',
      animKind: 'patchify',
      visualKind: 'waveform_spec',
      tensorPatterns: ['feature_extractor', 'conv1', 'subsampling'],
    },
    {
      suffix: 'audio_conv',
      title: node => `${node.label}: Causal / Strided Acoustic Conv Stem`,
      headline: () => 'Downsample high-rate audio frames into semantic acoustic tokens',
      body: node => [
        `${node.summary}`,
        'Strided Conv1D blocks compress high frame rates (e.g., 100 Hz spectrograms or 24 kHz waveforms) down to 12.5-50 Hz semantic/acoustic embeddings.',
      ],
      legend: [{ role: 'weight', text: 'Blue strided temporal Conv1D feature extractors.' }],
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'vision',
      animKind: 'patchify',
      visualKind: 'conv_scan',
      tensorPatterns: ['feature_projection', 'encoder\\.conv'],
    },
    {
      suffix: 'audio_pos',
      title: node => `${node.label}: Subsampled Framing & Relative Pos Encoding`,
      headline: () => 'Add temporal positional structure to compressed acoustic frames',
      body: () => [
        'Compressed acoustic embeddings receive relative positional encodings, RoPE, or grouped conv-position embeddings so attention tracks syllable timing and prosodic phrasing.',
      ],
      legend: [{ role: 'act', text: 'Cyan temporally indexed acoustic frame stream.' }],
      formula: () => 'H_0 = LayerNorm(Proj(H_conv)) + RelPosEmb(t)',
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'rope',
      visualKind: 'rope',
      tensorPatterns: ['pos_conv_embed', 'embed_positions'],
    },
  ],
  rvq_codebook: [
    {
      suffix: 'rvq_lookup',
      title: node => `${node.label}: Multi-Level Residual Codebook Quantization`,
      headline: () => 'Approximate continuous audio vector across coarse-to-fine codebooks',
      body: node => [
        `${node.summary}`,
        'Level 1 matches the nearest semantic/coarse centroid e_1, then subtracts it (r_1 = z - e_1). Levels 2..Q repeatedly quantize the remaining acoustic residual error.',
      ],
      legend: [
        { role: 'agg', text: 'Amber stacked RVQ codebook levels refining residual precision.' },
        { role: 'act', text: 'Cyan quantized discrete code indices emitted per frame.' },
      ],
      analogy: 'Like describing a height first to the nearest foot, then remaining inches, then millimeters.',
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'adapter',
      animKind: 'moe',
      visualKind: 'rvq_codebook',
      isCascade: true,
      layerWords: ['RVQ Level', 'RVQ Level'],
      tensorPatterns: ['quantizer', 'codebook'],
    },
    {
      suffix: 'rvq_commit',
      title: node => `${node.label}: Residual Error Hierarchy & Codebook Alignment`,
      headline: () => 'Preserve semantic identity in Level-1 and acoustic texture in Levels 2..Q',
      body: () => [
        'Coarse quantizer levels encode phonetic identity and pitch contour while deeper residual levels capture speaker timbre, room acoustics, and high-frequency transients.',
      ],
      legend: [{ role: 'weight', text: 'Blue learned VQ/FSQ codebook tables across residual depths.' }],
      formula: () => 'r_q = r_{q-1} - e_q, idx_q = argmin_k ||r_{q-1} - C_q[k]||_2^2',
      shape: node => node.shapeStr,
      role: 'weights',
      animKind: 'moe',
      visualKind: 'rvq_codebook',
      tensorPatterns: ['codebook', 'vq'],
    },
    {
      suffix: 'rvq_reconstruct',
      title: node => `${node.label}: Summed Quantized Embedding Stream`,
      headline: () => 'Sum selected codebook vectors back into quantized acoustic latent',
      body: () => [
        'Discrete codebook lookups from levels 1..Q sum together cleanly to reconstruct the quantized latent frame fed to generation or decoding.',
      ],
      legend: [{ role: 'act', text: 'Cyan summed RVQ representation ready for vocoder or acoustic decoder.' }],
      formula: () => 'z_q = sum_{q=1}^{Q} Codebook_q[idx_q]',
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'residual',
      visualKind: 'residual',
    },
  ],
  vocoder_synth: [
    {
      suffix: 'vocoder_upsample',
      title: node => `${node.label}: Transposed Conv Upsampling & MRF`,
      headline: () => 'Expand acoustic frames by 256x-480x back to sample rate',
      body: () => [
        'Multi-scale transposed 1D convolutions (e.g. strides 8x, 8x, 2x, 2x) upsample compact acoustic frames toward 24 kHz or 44.1 kHz audio sample resolution.',
        'Multi-Receptive Field (MRF) dilated residual blocks with periodic Snake/LeakyReLU activations synthesize realistic harmonic phases.',
      ],
      legend: [{ role: 'vision', text: 'Purple multi-scale transposed 1D convolutions & MRF filters.' }],
      formula: () => 'h_up = Sum_k ResBlock_dilation_k(ConvTranspose1d(h))',
      shape: node => node.shapeStr,
      role: 'vision',
      animKind: 'patchify',
      visualKind: 'vae_spatial',
      isCascade: true,
      layerWords: ['Upsample Stage', 'Upsample Stage'],
      tensorPatterns: ['ups', 'resblocks'],
    },
    {
      suffix: 'vocoder_phase',
      title: node => `${node.label}: Harmonic Snake Activation & Spectral Filtering`,
      headline: () => 'Shape periodic vocal/instrument harmonics and magnitude/phase bins',
      body: () => [
        'Periodic Snake(x) = x + (1/alpha) sin^2(alpha * x) nonlinearities or inverse-STFT magnitude/phase branches build crisp glottal pulses and bright high-frequency overtones.',
      ],
      legend: [{ role: 'agg', text: 'Amber harmonic overtone spectra and periodic activation curves.' }],
      formula: () => 'h_harm = h_up + (1/alpha) * sin^2(alpha * h_up)',
      shape: node => node.shapeStr,
      role: 'aggregate',
      animKind: 'swiglu',
      visualKind: 'waveform_spec',
      tensorPatterns: ['snake', 'postnet', 'istft'],
    },
    {
      suffix: 'vocoder_wave',
      title: node => `${node.label}: Output Waveform Synthesis`,
      headline: () => 'Project harmonic activations into continuous mono/stereo waveform',
      body: node => [
        `${node.summary}`,
        'A final Conv1d / iSTFT head emits continuous pressure samples bounded by tanh to output clean speech or music audio.',
      ],
      legend: [{ role: 'io', text: 'Rendered continuous audio waveform [B, C, T_samples].' }],
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'output',
      animKind: 'logits',
      visualKind: 'waveform_spec',
      tensorPatterns: ['conv_post', 'istft'],
    },
  ],
}

export function narrateAudioStage(
  _detected: AudioDetectedSpec,
  stage: BlockFlowStageInput,
  _ctx: BlockNarrationContext,
): BlockStageNarration | null {
  const idLower = stage.id.toLowerCase()
  const titleLower = stage.title.toLowerCase()
  if (!/audio|rvq|vocoder|mel|stft|waveform|codebook/.test(idLower + ' ' + titleLower)) {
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
    chapter: 'Audio Signal & RVQ Vocoder',
    headline: 'Convert between waveforms, multi-level RVQ tokens, and synthesized speech/audio',
    body: [
      stage.subtitle ||
        'Acoustic Conv1D / Mel front-ends compress raw sound into discrete semantic/acoustic RVQ codebooks before neural vocoder synthesis.',
    ],
    legend: [
      { role: 'adapter', text: 'Pink/Amber stacked RVQ codebook levels.' },
      { role: 'io', text: 'Rendered audio waveform frames.' },
    ],
  }
}
