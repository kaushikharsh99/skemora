import type { CustomShowcaseRecord } from '../types'

const QWEN25_15B_SHOWCASE: CustomShowcaseRecord = {
  id: 'qwen2-5-1-5b',
  repoIds: ['Qwen/Qwen2.5-1.5B-Instruct', 'Qwen/Qwen2.5-7B-Instruct'],
  mode: 'polish',
  family: 'text',
  subfamilyId: 'text.causal_dense_llm',
  archetypeId: 'decoder_llm',
  displayName: 'Qwen2.5 Dense GQA Decoder (Biased QKV + SwiGLU)',
  paperOrFamily: 'Alibaba Qwen2.5',
  architectureSummary:
    'Dense causal decoder featuring asymmetric QKV attention biases (no o_proj bias), 6:1/7:1 GQA without QK-Norm, RoPE theta=1,000,000, and weight-tied embeddings on small variants.',
  distinctiveMechanisms: [
    'Biased Q/K/V projections (attention_bias=true, o_proj_bias=false) improve small-model calibration',
    '6:1 Grouped-Query Attention + 1M RoPE base supports 32K+ context with minimal KV cache',
  ],
  accentColor: '#1d5bd6',
  liveExplanationFocus:
    'Traces Qwen2.5 asymmetric QKV biases, SwiGLU gating, and tied vs untied vocabulary projection.',
}

export default QWEN25_15B_SHOWCASE
