import type { TensorSemanticRole } from '../../styles/tokens'

export type ProbeTab = 'range' | 'index' | 'config'

export const QUICK_COMPARE_PAIRS = [
  { label: 'Compare Qwen3 vs DeepSeek-V3 →', a: 'Qwen/Qwen3-0.6B', b: 'deepseek-ai/DeepSeek-V3' },
  { label: 'Compare ViT-Base vs Qwen2.5-VL →', a: 'google/vit-base-patch16-224', b: 'Qwen/Qwen2.5-VL-7B-Instruct' },
] as const

export const JARGON_GLOSSARY: Record<string, string> = {
  SafeTensors: 'A fast, safe file format whose tiny header lists every tensor name, shape, and offset with zero executable code.',
}

export const PROBE_TAB_DATA: Record<
  ProbeTab,
  { badge: string; headerBytes: string; rows: Array<{ key: string; dtype: string; shape: string; role: TensorSemanticRole }> }
> = {
  range: {
    badge: 'Illustrative 7B/8B header slice',
    headerBytes: '18,431 B / 14.2 GB · 0.00013%',
    rows: [
      { key: 'model.embed_tokens.weight', dtype: 'BF16', shape: '[151936, 4096]', role: 'weight' },
      { key: 'layers.0.self_attn.q_proj', dtype: 'BF16', shape: '[4096, 4096]', role: 'weight' },
      { key: 'layers.0.input_layernorm', dtype: 'BF16', shape: '[4096]', role: 'agg' },
      { key: 'data_offsets[0]', dtype: 'U64', shape: '[0, 1244659712]', role: 'act' },
    ],
  },
  index: {
    badge: 'model.safetensors.index.json',
    headerBytes: 'Sharded manifest · 0 tensor bytes',
    rows: [
      { key: 'metadata.total_size', dtype: 'JSON', shape: '14.22 GB', role: 'io' },
      { key: 'layers.0.*', dtype: 'MAP', shape: 'shard-00001-of-00004', role: 'weight' },
      { key: 'lm_head.weight', dtype: 'TIE', shape: 'shared w/ embed_tokens', role: 'adapter' },
    ],
  },
  config: {
    badge: 'Qwen/Qwen3-0.6B config.json',
    headerBytes: 'Verified architectural scalars',
    rows: [
      { key: 'num_attention_heads', dtype: 'INT', shape: '16 Q heads (d=128)', role: 'weight' },
      { key: 'num_key_value_heads', dtype: 'INT', shape: '8 KV (2:1 GQA)', role: 'act' },
      { key: 'tie_word_embeddings', dtype: 'BOOL', shape: 'true (596.05M uniq)', role: 'agg' },
    ],
  },
}
