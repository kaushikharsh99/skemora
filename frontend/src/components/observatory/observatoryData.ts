import type { LocalSafeTensorsPreview } from '../../engine/structural/localCheckpoint'
import type { TensorSemanticRole } from '../../styles/tokens'

export type LensMode = 'human' | 'matrix'
export type ProbeTab = 'range' | 'index' | 'config'
export type MaskMode = 'causal' | 'bidirectional' | 'sliding'
export type FfnMode = 'dense' | 'moe'
export type FamilyMorph = 'llm' | 'moe' | 'vision' | 'vlm'

export interface ObservatoryControlState {
  theme: 'light' | 'dark'
  lensMode: LensMode
  probeTab: ProbeTab
  hoveredTokenIdx: number | null
  maskMode: MaskMode
  activeQueryIdx: number
  ffnMode: FfnMode
  moeTokenIdx: 0 | 1 | 2
  familyMorph: FamilyMorph
  compareScale: boolean
  temperature: number
  localPreview: LocalSafeTensorsPreview | null
  reducedMotion: boolean
}

export interface ActDefinition {
  id: string
  index: number
  num: string
  shortLabel: string
  start: number
  end: number
  role: TensorSemanticRole
  humanName: string
  matrixKey: string
  dtype: string
  shape: string
  equation: string
  specs: string
}

export const OBSERVATORY_ACTS: ActDefinition[] = [
  {
    id: 'act-hero',
    index: 0,
    num: '00',
    shortLabel: 'Overview',
    start: 0.0,
    end: 0.10,
    role: 'weight',
    humanName: 'Full Qwen3-0.6B Spire',
    matrixKey: 'Qwen/Qwen3-0.6B (tied)',
    dtype: 'BF16',
    shape: '596.05M unique · 28L',
    equation: 'logits = LM_Head(RMSNorm(Block^28(W_E[ids])))',
    specs: 'H=1,024 · 16Q:8KV · d_head=128 · I=3,072 · V=151,936',
  },
  {
    id: 'act-vault',
    index: 1,
    num: '01',
    shortLabel: 'Header Slice',
    start: 0.10,
    end: 0.22,
    role: 'act',
    humanName: 'Table of Contents Wafer',
    matrixKey: 'safetensors.header_json',
    dtype: 'UTF-8',
    shape: '18,431 B / 14.2 GB',
    equation: 'N = readUint64LE(0..8) → JSON.parse(8..8+N)',
    specs: 'format: safetensors · header_cap: 100 MB · zero holes/no overlap · row-major LE',
  },
  {
    id: 'act-embed',
    index: 2,
    num: '02',
    shortLabel: 'Coordinates',
    start: 0.22,
    end: 0.35,
    role: 'weight',
    humanName: 'Dictionary Lookup',
    matrixKey: 'model.embed_tokens.weight',
    dtype: 'BF16',
    shape: '[151936, 1024]',
    equation: 'X_0 = W_E[ids] → [1, 5, 1024]',
    specs: '155.58M unique params (tied with lm_head.weight) · notched log scale',
  },
  {
    id: 'act-norm',
    index: 3,
    num: '03',
    shortLabel: 'Balance',
    start: 0.35,
    end: 0.46,
    role: 'agg',
    humanName: 'Volume Leveler + Skip Rail',
    matrixKey: 'model.layers.0.input_layernorm.weight',
    dtype: 'BF16',
    shape: '[1024]',
    equation: 'h = x / sqrt(mean(x^2) + eps) * gamma',
    specs: '4,096 FLOPs/tok (4 ops/elem) · eps=1e-6 · post_attention_layernorm kept on RMSNorm 2',
  },
  {
    id: 'act-attn',
    index: 4,
    num: '04',
    shortLabel: 'Attention',
    start: 0.46,
    end: 0.64,
    role: 'agg',
    humanName: 'Context Mixer & Mask Wall',
    matrixKey: 'model.layers.0.self_attn.*',
    dtype: 'BF16',
    shape: '[1, 16, 5, 5]',
    equation: 'Softmax(Q·K^T / sqrt(128) + M_causal) · V',
    specs: 'GQA 16Q:8KV (2:1) · RoPE theta=1,000,000 · KV cache: 112.0 KiB/tok across 28L (BF16)',
  },
  {
    id: 'act-ffn',
    index: 5,
    num: '05',
    shortLabel: 'Think / MoE',
    start: 0.64,
    end: 0.76,
    role: 'adapter',
    humanName: 'SwiGLU Workbench & Router',
    matrixKey: 'model.layers.0.mlp.*',
    dtype: 'BF16',
    shape: '[3072, 1024] × 2 + [1024, 3072]',
    equation: 'W_down · (SiLU(W_gate · h) ⊗ (W_up · h))',
    specs: '15.731M params/layer total · 9.437M MLP · 3× fan-out · post_attention_layernorm on RMSNorm 2',
  },
  {
    id: 'act-depth',
    index: 6,
    num: '06',
    shortLabel: '28 Layers',
    start: 0.76,
    end: 0.87,
    role: 'vision',
    humanName: 'Stacked Floors & Families',
    matrixKey: 'model.layers[0..27]',
    dtype: 'BF16',
    shape: '440.47M non-embed body',
    equation: 'H_{l+1} = H_l + FFN(Attn(H_l))  ∀ l ∈ [0..27]',
    specs: 'Unique: 596.05M · Non-embed: 440.47M · Tied W_E: 155.58M',
  },
  {
    id: 'act-logits',
    index: 7,
    num: '07',
    shortLabel: 'Winner',
    start: 0.87,
    end: 0.94,
    role: 'adapter',
    humanName: 'Next-Word Scoreboard',
    matrixKey: 'lm_head.weight (tied to W_E)',
    dtype: 'BF16',
    shape: '[151936, 1024] → [151936]',
    equation: 'P(w | prompt) = Softmax(RMSNorm(h_28) · W_E^T)',
    specs: 'tie_word_embeddings: true · Top: "Paris" 71.4% (illustrative prompt preview)',
  },
  {
    id: 'act-launch',
    index: 8,
    num: '08',
    shortLabel: 'Explore',
    start: 0.94,
    end: 1.0,
    role: 'io',
    humanName: 'Inspection Launchpad',
    matrixKey: '57 verified checkpoints',
    dtype: 'CLIENT',
    shape: '18 families · 268 subfamilies',
    equation: 'Zero backend · File.slice + HTTP Range headers',
    specs: 'Open any public Hugging Face repo or local .safetensors shard',
  },
]

export const PROMPT_TOKENS = [
  { text: 'The', id: 785 },
  { text: 'capital', id: 6722 },
  { text: 'of', id: 315 },
  { text: 'France', id: 9625 },
  { text: 'is', id: 374 },
] as const

export const MATRIX_TOKENS = ['The', 'capital', 'of', 'France', 'is', 'Paris'] as const

// Illustrative raw logits calibrated so row 4 ("is") reads: France 41%, capital 23%, is 18%, of 10%, The 8%
export const ACT4_RAW_AFFINITY: number[][] = [
  [2.40, 0.20, 0.15, 0.30, 0.15, 0.10],
  [0.65, 2.00, 0.55, 1.35, 0.45, 0.70],
  [0.15, 1.65, 1.25, 1.10, 0.35, 0.25],
  [0.25, 1.18, 0.52, 2.25, 0.35, 1.38],
  [0.15, 1.206, 0.373, 1.784, 0.961, 1.05], // causal -> The 8, capital 23, of 10, France 41, is 18
  [0.18, 1.10, 0.25, 2.15, 0.92, 1.75],
]

export function isMaskAllowed(queryIdx: number, keyIdx: number, mode: MaskMode): boolean {
  if (mode === 'bidirectional') return true
  if (mode === 'causal') return keyIdx <= queryIdx
  return keyIdx <= queryIdx && queryIdx - keyIdx < 3
}

/** Largest-remainder rounding guaranteeing active percentages sum strictly to 100%. */
export function largestRemainderPercents(weights: (number | null)[]): (number | null)[] {
  const scaled = weights.map(w => (w === null ? null : w * 100))
  const floored = scaled.map(v => (v === null ? null : Math.floor(v)))
  const baseSum = floored.reduce<number>((sum, v) => sum + (v ?? 0), 0)
  let remaining = Math.max(0, 100 - baseSum)
  const order = scaled
    .map((v, idx) => ({ idx, frac: v === null ? -1 : v - Math.floor(v) }))
    .filter(item => item.frac >= 0)
    .sort((a, b) => b.frac - a.frac || a.idx - b.idx)
  for (let i = 0; i < order.length && remaining > 0; i++, remaining--) {
    const k = order[i].idx
    floored[k] = (floored[k] ?? 0) + 1
  }
  return floored
}

export function computeAct4RowPercents(queryIdx: number, mode: MaskMode): {
  weights: (number | null)[]
  percents: (number | null)[]
} {
  const raw = ACT4_RAW_AFFINITY[queryIdx] ?? ACT4_RAW_AFFINITY[4]
  const allowed = raw.map((v, k) => (isMaskAllowed(queryIdx, k, mode) ? v : null))
  const valid = allowed.filter((v): v is number => v !== null)
  if (valid.length === 0) {
    return { weights: allowed, percents: allowed.map(() => null) }
  }
  const mx = Math.max(...valid)
  const exps = allowed.map(v => (v === null ? 0 : Math.exp(v - mx)))
  const sum = exps.reduce((a, b) => a + b, 0) || 1
  const weights = allowed.map((v, i) => (v === null ? null : exps[i] / sum))
  return { weights, percents: largestRemainderPercents(weights) }
}

export const ACT7_RAW_LOGITS = [
  { token: 'Paris', z: 14.20, freqRank: 420, role: 'adapter' as TensorSemanticRole },
  { token: 'a', z: 12.29, freqRank: 18, role: 'act' as TensorSemanticRole },
  { token: 'known', z: 11.69, freqRank: 640, role: 'weight' as TensorSemanticRole },
  { token: 'located', z: 11.51, freqRank: 1120, role: 'agg' as TensorSemanticRole },
  { token: 'the', z: 11.28, freqRank: 12, role: 'io' as TensorSemanticRole },
] as const

export function computeSoftmaxLogits(temperature: number): Array<{ token: string; pct: number; prob: number; z: number; freqRank: number; role: TensorSemanticRole }> {
  const T = Math.max(0.2, Math.min(2.0, temperature))
  const scaled = ACT7_RAW_LOGITS.map(item => item.z / T)
  const mx = Math.max(...scaled)
  const exps = scaled.map(v => Math.exp(v - mx))
  const sum = exps.reduce((a, b) => a + b, 0) || 1
  return ACT7_RAW_LOGITS.map((item, i) => {
    const prob = exps[i] / sum
    return {
      token: item.token,
      prob,
      pct: prob * 100,
      z: item.z,
      freqRank: item.freqRank,
      role: item.role,
    }
  })
}

/** Deterministic illustrative 24-dim normalized embedding sparkline per prompt token. */
export function tokenFingerprint(tokenIdx: number): number[] {
  const seed = [785, 6722, 315, 9625, 374][tokenIdx] ?? 785
  return Array.from({ length: 24 }, (_, k) => {
    const v = Math.sin(seed * 0.017 + k * 0.87) * Math.cos(k * 0.43 + tokenIdx * 1.1)
    return Math.max(-1, Math.min(1, v))
  })
}

export const ACT7_LOGITS = [
  { token: 'Paris', pct: 74.0, role: 'adapter' as TensorSemanticRole },
  { token: 'a', pct: 11.0, role: 'act' as TensorSemanticRole },
  { token: 'known', pct: 6.0, role: 'weight' as TensorSemanticRole },
  { token: 'located', pct: 5.0, role: 'agg' as TensorSemanticRole },
  { token: 'the', pct: 4.0, role: 'io' as TensorSemanticRole },
] as const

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

export function getActiveAct(progress: number): ActDefinition {
  const p = Math.max(0, Math.min(1, progress))
  for (let i = OBSERVATORY_ACTS.length - 1; i >= 0; i--) {
    if (p >= OBSERVATORY_ACTS[i].start) return OBSERVATORY_ACTS[i]
  }
  return OBSERVATORY_ACTS[0]
}
