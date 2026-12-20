import type { CustomShowcaseRecord } from '../types'

const QWEN3_30B_A3B_SHOWCASE: CustomShowcaseRecord = {
  id: 'qwen3-30b-a3b',
  repoIds: ['Qwen/Qwen3-30B-A3B', 'Qwen/Qwen3-235B-A22B'],
  mode: 'polish',
  family: 'text',
  subfamilyId: 'text.causal_moe',
  archetypeId: 'decoder_llm',
  displayName: 'Qwen3-30B-A3B (128 Experts Top-8 + QK-Norm)',
  paperOrFamily: 'Alibaba Qwen3 MoE',
  architectureSummary:
    'Fine-grained 128-expert sparse SwiGLU MoE (Top-8 routed, 3.3B active params) paired with head-wise Q/K RMSNorm before RoPE and 8:1 GQA.',
  distinctiveMechanisms: [
    'Per-head Q-Norm & K-Norm stabilize deep MoE attention logits prior to rotary rotation',
    '128 fine-grained experts (Top-8 active) with zero shared expert and no attention QKV biases',
  ],
  accentColor: '#cf973c',
  liveExplanationFocus:
    'Highlights pre-RoPE QK-Norm stabilization and 8/128 (6.25%) sparse expert activation per token.',
  narrationOverrides: {
    qk_norm: {
      headline: 'Per-Head QK-Norm Before RoPE Prevents Attention Entropy Collapse',
      analogy:
        'Normalizing each 128d query and key head separately keeps dot-product magnitudes bounded across all 48 MoE layers.',
    },
  },
}

export default QWEN3_30B_A3B_SHOWCASE
