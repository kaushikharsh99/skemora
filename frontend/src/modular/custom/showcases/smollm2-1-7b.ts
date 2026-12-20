import type { CustomShowcaseRecord } from '../types'

const SMOLLM2_17B_SHOWCASE: CustomShowcaseRecord = {
  id: 'smollm2-1-7b',
  repoIds: ['HuggingFaceTB/SmolLM2-1.7B', 'HuggingFaceTB/SmolLM2-1.7B-Instruct'],
  mode: 'polish',
  family: 'text',
  subfamilyId: 'text.causal_dense_llm',
  archetypeId: 'decoder_llm',
  displayName: 'SmolLM2-1.7B (High-Throughput Compact Llama)',
  paperOrFamily: 'HuggingFace SmolLM2',
  architectureSummary:
    'Compact edge-optimized Llama-family decoder (D=2048, 24 layers, 32 MHA heads, 4x SwiGLU, RoPE theta=130,000) with weight-tied 49,152-token embeddings trained on 11T tokens.',
  distinctiveMechanisms: [
    'Tied input/output embedding table saves >100M parameters in edge deployments',
    'Pre-norm RMSNorm + SwiGLU with bias-free projections across all 24 layers',
  ],
  accentColor: '#3b8c7a',
  liveExplanationFocus:
    'Showcases compact Llama-style MHA throughput and parameter savings from tied embeddings.',
}

export default SMOLLM2_17B_SHOWCASE
