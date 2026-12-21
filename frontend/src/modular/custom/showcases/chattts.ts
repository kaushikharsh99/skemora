import type { CustomShowcaseRecord } from '../types'

const CHATTTS_SHOWCASE: CustomShowcaseRecord = {
  id: 'chattts',
  repoIds: ['2Noise/ChatTTS'],
  mode: 'bespoke',
  family: 'audio',
  subfamilyId: 'audio.flow_diffusion_tts',
  archetypeId: 'audio_cascade',
  displayName: 'ChatTTS (20-Layer Acoustic AR + 4-Level DVAE + Vocos)',
  paperOrFamily: '2Noise ChatTTS Dialogue TTS',
  architectureSummary:
    'Dialogue-tuned conversational TTS combining a 20-layer Llama-style prosodic/acoustic token transformer with speaker-conditioned Discrete VAE (DVAE) VQ latents and a high-rate Vocos iSTFT neural vocoder.',
  distinctiveMechanisms: [
    'Explicit prosody control tokens ([laugh], [uv_break], [lbreak]) modeled inside 20-layer acoustic AR trunk',
    '4-codebook Discrete VAE (DVAE) compresses 24 kHz mel/audio frames cleanly for autoregressive generation',
    'Vocos ConvNeXt backbone + iSTFT head synthesizes 24 kHz waveform without transposed-conv checkerboard artifacts',
  ],
  accentColor: '#b36b58',
  stageOverrides: {
    ftts_cond: {
      label: 'Prosody & Dialogue Control Conditioning',
      badge: 'PROSODY AR',
      summary: 'Tokenizes text plus explicit [laugh], [uv_break], and [lbreak] prosody tags for conversational pacing.',
    },
    ftts_voc: {
      label: 'Vocos ConvNeXt + iSTFT 24kHz Vocoder',
      badge: 'VOCOS ISTFT',
      formula: 'x_wav = iSTFT(VocosHead(ConvNeXt(z_dvae)))',
      summary: 'Decodes 4-codebook DVAE latents into crisp 24 kHz dialogue audio via complex STFT phase & magnitude estimation.',
    },
  },
  liveExplanationFocus:
    'Maps conversational text & laugh/pause tokens through the 20-layer prosodic AR trunk, 4-level DVAE codebook decoding, and Vocos iSTFT synthesis.',
  narrationOverrides: {
    flow_ftts_cond: {
      headline: 'ChatTTS: Prosody-Tagged Dialogue Conditioning ([laugh], [uv_break])',
      summary: 'Embeds conversational text alongside explicit laughter and pause control tokens inside a 20-layer Llama-style trunk.',
    },
    flow_ftts_voc: {
      headline: 'ChatTTS: 4-Level DVAE -> Vocos iSTFT 24kHz Waveform Synthesis',
      summary: 'Reconstructs continuous 24 kHz speech using spectral ConvNeXt blocks + inverse STFT without transposed-conv artifacts.',
    },
  },
}

export default CHATTTS_SHOWCASE
