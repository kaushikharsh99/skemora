import type { CustomShowcaseRecord } from '../types'

const DEEPSEEK_V3_SHOWCASE: CustomShowcaseRecord = {
  id: 'deepseek-v3',
  repoIds: ['deepseek-ai/DeepSeek-V3', 'deepseek-ai/DeepSeek-R1'],
  mode: 'polish',
  family: 'text',
  subfamilyId: 'text.causal_mla',
  archetypeId: 'decoder_llm',
  displayName: 'DeepSeek-V3 (671B MLA + MoE + MTP)',
  paperOrFamily: 'DeepSeek-AI (V3 / R1)',
  architectureSummary:
    'Multi-Head Latent Attention (kv_lora_rank=512, q_lora_rank=1536, decoupled 64d RoPE) paired with 3 dense warmup layers + 58 auxiliary-loss-free MoE layers (256 routed + 1 shared expert, Top-8), FP8 block scaling, and Multi-Token Prediction.',
  distinctiveMechanisms: [
    'Low-rank KV joint compression (kv_lora_rank=512) cuts KV cache >93% vs MHA',
    'Layers 0-2 dense SwiGLU warmup before 256-routed + 1-shared fine-grained MoE',
    'Block-wise FP8 (F8_E4M3) weights with 128x128 dequantization scales',
  ],
  accentColor: '#1d5bd6',
  branches: [
    {
      id: 'mtp_head',
      attachTo: 'head',
      placement: 'side_branch',
      blockId: 'block.io',
      label: 'MTP Lookahead Head (D=1)',
      badge: 'MTP',
      sublabel: 'Predicts t+2 token in parallel with hidden + embed(t+1)',
      narration:
        'Multi-Token Prediction branches off the final hidden state and fuses the shifted t+1 token embedding to speculate t+2 tokens during inference.',
    },
  ],
  liveExplanationFocus:
    'Traces low-rank MLA KV compression, dense-to-MoE layer schedule, and auxiliary-loss-free Top-8 routing.',
  narrationOverrides: {
    mla_latent_proj: {
      headline: 'Compress Keys & Values into a 512-dim Joint Latent (93% KV Cache Reduction)',
      analogy:
        'Instead of caching 128 full K/V heads per token, DeepSeek-V3 caches one compact 512d latent vector plus a 64d RoPE key, slashing KV cache memory by over 93%.',
    },
    moe_router: {
      headline: 'Aux-Loss-Free Sigmoid Gate Selects Top-8 of 256 Routed Experts (+1 Shared)',
      analogy:
        'Dynamic router bias terms balance load across all 256 routed experts without polluting cross-entropy gradients.',
    },
  },
}

export default DEEPSEEK_V3_SHOWCASE
