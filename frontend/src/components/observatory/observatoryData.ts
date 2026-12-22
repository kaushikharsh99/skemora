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
  weightDial: number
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
  humanHint: string
  matrixKey: string
  dtype: string
  shape: string
  equation: string
  specs: string
}

/**
 * Hero (00) + 8 focused beginner chapters (01–08).
 * Progress bands strictly match AtlasObservatoryCanvas.tsx camera & prop cues.
 */
export const OBSERVATORY_ACTS: ActDefinition[] = [
  {
    id: 'act-hero',
    index: 0,
    num: '00',
    shortLabel: 'Overview',
    start: 0.0,
    end: 0.09,
    role: 'weight',
    humanName: 'Full Qwen3-0.6B Spire',
    humanHint: '596M learned numbers arranged in 28 repeating floors',
    matrixKey: 'Qwen/Qwen3-0.6B (tied)',
    dtype: 'BF16',
    shape: '596.05M unique · 28L',
    equation: 'logits = LM_Head(RMSNorm(Block^28(W_E[ids])))',
    specs: 'H=1,024 · 16Q:8KV · d_head=128 · I=3,072 · V=151,936',
  },
  {
    id: 'act-numbers',
    index: 1,
    num: '01',
    shortLabel: 'Just Numbers',
    start: 0.09,
    end: 0.19,
    role: 'weight',
    humanName: 'Stored Numbers, Not Rules',
    humanHint: 'No hand-written if/else branches—just decimal dials',
    matrixKey: 'model.parameters (unique)',
    dtype: 'BF16',
    shape: '596,049,920 dials',
    equation: 'y = f(x; θ) where θ ∈ BF16^{596.05M}',
    specs: 'Unique: 596.05M · Non-embed: 440.47M · Tied W_E: 155.58M',
  },
  {
    id: 'act-matrix',
    index: 2,
    num: '02',
    shortLabel: 'Matrix Math',
    start: 0.19,
    end: 0.33,
    role: 'weight',
    humanName: 'Grid of Multiply-and-Add Dials',
    humanHint: 'Incoming word numbers multiply row weights and sum up',
    matrixKey: 'model.layers.0.self_attn.q_proj.weight',
    dtype: 'BF16',
    shape: '[2048, 1024] (16 heads)',
    equation: 'y_i = Σ_j x_j · W_{i,j}',
    specs: 'Head 0 slice: [128, 1024] · 2× wider than K/V (GQA 2:1)',
  },
  {
    id: 'act-embed',
    index: 3,
    num: '03',
    shortLabel: 'Coordinates',
    start: 0.33,
    end: 0.44,
    role: 'act',
    humanName: 'Word-to-Coordinate Lookup',
    humanHint: 'Each word pulls one list of 1,024 numbers onto the stream',
    matrixKey: 'model.embed_tokens.weight',
    dtype: 'BF16',
    shape: '[151936, 1024]',
    equation: 'X_0 = W_E[ids] → [1, 5, 1024]',
    specs: '155.58M unique params (tied with lm_head.weight) · notched log scale',
  },
  {
    id: 'act-norm',
    index: 4,
    num: '04',
    shortLabel: 'Balance',
    start: 0.44,
    end: 0.54,
    role: 'agg',
    humanName: 'Signal Leveler + Memory Rail',
    humanHint: 'Levels wild spikes while keeping an untouched copy flowing past',
    matrixKey: 'model.layers.0.input_layernorm.weight',
    dtype: 'BF16',
    shape: '[1024]',
    equation: 'h = x / sqrt(mean(x^2) + eps) * gamma',
    specs: '4,096 FLOPs/tok (4 ops/elem) · eps=1e-6 · RMSNorm 1 only',
  },
  {
    id: 'act-attn',
    index: 5,
    num: '05',
    shortLabel: 'Attention',
    start: 0.54,
    end: 0.70,
    role: 'agg',
    humanName: 'Context Mixer & Mask Wall',
    humanHint: 'Words compare notes with earlier words—never peeking ahead',
    matrixKey: 'model.layers.0.self_attn.*',
    dtype: 'BF16',
    shape: '[1, 16, 5, 5]',
    equation: 'Softmax(Q·K^T / sqrt(128) + M_causal) · V',
    specs: 'GQA 16Q:8KV (2:1) · RoPE theta=1,000,000 · KV cache: 112.0 KiB/tok (28L BF16)',
  },
  {
    id: 'act-ffn',
    index: 6,
    num: '06',
    shortLabel: 'Think & Depth',
    start: 0.70,
    end: 0.82,
    role: 'adapter',
    humanName: 'Thinking Room & 28 Floors',
    humanHint: 'Widens 3× to digest facts, then repeats across all 28 layers',
    matrixKey: 'model.layers[0..27].mlp.*',
    dtype: 'BF16',
    shape: '[3072, 1024] × 2 + [1024, 3072]',
    equation: 'H_{l+1} = H_l + W_down(SiLU(W_gate·h) ⊗ (W_up·h))',
    specs: '15.731M params/layer · 9.437M MLP · 440.47M non-embed body',
  },
  {
    id: 'act-logits',
    index: 7,
    num: '07',
    shortLabel: 'Next Word',
    start: 0.82,
    end: 0.91,
    role: 'adapter',
    humanName: 'Next-Word Scoreboard',
    humanHint: 'Scores every word in the dictionary and picks the strongest',
    matrixKey: 'lm_head.weight (tied to W_E)',
    dtype: 'BF16',
    shape: '[151936, 1024] → [151936]',
    equation: 'P(w | prompt) = Softmax(RMSNorm(h_28) · W_E^T / T)',
    specs: 'tie_word_embeddings: true · 596.05M unique total · Temperature T reshapes tail',
  },
  {
    id: 'act-launch',
    index: 8,
    num: '08',
    shortLabel: 'Real Files',
    start: 0.91,
    end: 1.0,
    role: 'io',
    humanName: 'SafeTensors Header Reader',
    humanHint: 'Reads only the tiny table of contents to draw real shapes fast',
    matrixKey: 'safetensors.header_json',
    dtype: 'UTF-8',
    shape: '18,431 B / 14.2 GB',
    equation: 'N = readUint64LE(0..8) → JSON.parse(8..8+N)',
    specs: 'Zero backend · File.slice + HTTP Range headers · header cap 100 MB',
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

/** Illustrative 6x4 weight window + incoming activation vector for Chapter 2 live dial. */
export const DEMO_INPUT_VEC = [0.80, 0.50, -0.40, 0.60, 0.25, -0.30] as const
export const DEMO_WEIGHT_BASE: number[][] = [
  [0.18, -0.44, 0.62, 0.11, -0.28, 0.39],
  [0.36, 0.52, 0.42, -0.24, 0.18, 0.31], // row 1 (active), col 2 controlled by Weight Dial!
  [-0.51, 0.29, -0.14, 0.67, 0.08, -0.43],
  [0.24, 0.16, -0.58, 0.33, 0.49, 0.12],
]
export const DEMO_ACTIVE_ROW = 1
export const DEMO_DIAL_COL = 2

export function computeMatrixDemo(weightDial: number) {
  const clamped = Math.max(-1, Math.min(1, weightDial))
  const rows = DEMO_WEIGHT_BASE.map((r, ri) =>
    r.map((v, ci) => (ri === DEMO_ACTIVE_ROW && ci === DEMO_DIAL_COL ? clamped : v)),
  )
  const activeRow = rows[DEMO_ACTIVE_ROW]
  const products = activeRow.map((w, ci) => w * DEMO_INPUT_VEC[ci])
  const output = products.reduce((sum, p) => sum + p, 0)
  return {
    rows,
    activeRow,
    products,
    output,
    dialVal: clamped,
    dialInput: DEMO_INPUT_VEC[DEMO_DIAL_COL],
    dialProduct: clamped * DEMO_INPUT_VEC[DEMO_DIAL_COL],
  }
}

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
  const T = Math.max(0.1, Math.min(2.0, temperature))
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
