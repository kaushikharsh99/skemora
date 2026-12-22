import type { CustomShowcaseRecord } from '../types'

const GEMMA3_4B_IT_SHOWCASE: CustomShowcaseRecord = {
  id: 'gemma-3-4b-it',
  repoIds: ['google/gemma-3-4b-it', 'google/gemma-3-12b-it', 'google/gemma-3-27b-it'],
  mode: 'polish',
  family: 'multimodal',
  subfamilyId: 'multimodal.token_fusion_mlp',
  archetypeId: 'vlm_dual_tower',
  displayName: 'Gemma 3 VLM (SigLIP + AvgPool 256-Tok + 5:1 Sliding Sandwich)',
  paperOrFamily: 'Google Gemma 3',
  architectureSummary:
    '896px SigLIP-400M vision encoder compressed via 4x4 spatial average pooling to 256 soft tokens per image, paired with a Gemma-3 decoder featuring 4-way sandwich RMSNorm, QK-Norm, and 5:1 local-sliding / global attention.',
  distinctiveMechanisms: [
    'Fixed 256 vision tokens per Pan&Scan crop via 4x4 spatial average pooling + soft emb RMSNorm',
    '4-norm sandwich block (`pre_attn`, `post_attn`, `pre_ffn`, `post_ffn`) + bidirectional image-prefix attention',
    '5:1 local (1024-token sliding) to global (128K context) attention cadence',
  ],
  accentColor: '#1d5bd6',
  liveExplanationFocus:
    'Highlights SigLIP 4x4 pooling down to 256 tokens and Gemma-3 sandwich norms across local/global blocks.',
}

export default GEMMA3_4B_IT_SHOWCASE
