import type { CameraState, TensorBlockState, TensorRoleId } from './tensorProjection'

export interface StoryConnector {
  id: string
  fromId: string
  toId: string
  color: string
  dashed?: boolean
  pulse?: boolean
  /** Anchor offset ratio relative to block corners */
  fromSide?: 'top' | 'bottom' | 'left' | 'right' | 'center'
  toSide?: 'top' | 'bottom' | 'left' | 'right' | 'center'
}

export interface StoryCallout {
  blockId: string
  label: string
  shape: string
  role: TensorRoleId
  /** Offset in screen SVG units from projected block center */
  ox: number
  oy: number
  align?: 'left' | 'right'
}

export interface StoryChapter {
  id: string
  stepLabel: string
  hudTag: string
  title: string
  body: string
  formula?: string
  formulaNote?: string
  camera: CameraState
  blocks: TensorBlockState[]
  connectors: StoryConnector[]
  callouts: StoryCallout[]
  interactive?: 'probe' | 'mask' | 'moe' | 'cta'
  showHeaderBrackets?: boolean
  showMaskSlab?: boolean
  showLogitBars?: boolean
  showResidualArc?: boolean
}

const TOKENS = ['The', 'capital', 'of', 'France', 'is'] as const

/** Base coordinates shared across ALL 8 chapters so blocks physically morph instead of popping */
function makeBaseBlocks(): Record<string, TensorBlockState> {
  const b: Record<string, TensorBlockState> = {}

  // 5 discrete token input tiles
  TOKENS.forEach((tok, i) => {
    b[`tok_${i}`] = {
      id: `tok_${i}`,
      role: 'io',
      x: -88 + i * 44,
      y: -178,
      z: 0,
      dx: 32,
      dy: 10,
      dz: 22,
      gx: 1,
      gy: 1,
      gz: 1,
      opacity: 1,
      highlight: 0,
      label: tok,
      kind: 'tile',
    }
  })

  // Embedding matrix E
  b.embed = {
    id: 'embed',
    role: 'weight',
    x: -16,
    y: -134,
    z: 0,
    dx: 196,
    dy: 28,
    dz: 14,
    gx: 8,
    gy: 2,
    gz: 1,
    opacity: 1,
    highlight: 0,
    dots: true,
  }

  // Residual stream anchor nodes (right column)
  b.res_0 = { id: 'res_0', role: 'act', x: 112, y: -134, z: 0, dx: 24, dy: 28, dz: 20, gx: 1, gy: 2, gz: 2, opacity: 1, highlight: 0, dots: true }
  b.res_1 = { id: 'res_1', role: 'act', x: 112, y: -36, z: 0, dx: 24, dy: 34, dz: 20, gx: 1, gy: 2, gz: 2, opacity: 1, highlight: 0, dots: true }
  b.res_2 = { id: 'res_2', role: 'act', x: 112, y: 74, z: 0, dx: 24, dy: 34, dz: 20, gx: 1, gy: 2, gz: 2, opacity: 1, highlight: 0, dots: true }

  // SafeTensors header wafer (hovers directly on top of embed in Chapter 1)
  b.header_wafer = {
    id: 'header_wafer',
    role: 'act',
    x: -16,
    y: -146,
    z: 0,
    dx: 196,
    dy: 5,
    dz: 68,
    gx: 8,
    gy: 1,
    gz: 4,
    opacity: 0,
    highlight: 0,
    dots: true,
    kind: 'wafer',
  }

  // Norm 1 (pre-attention RMSNorm)
  b.norm_1 = { id: 'norm_1', role: 'agg', x: 66, y: -88, z: 0, dx: 34, dy: 12, dz: 26, gx: 3, gy: 1, gz: 2, opacity: 1, highlight: 0 }

  // 8 Z-fanned Attention Head slabs (collapsed into cohesive stack initially, fanned in Chapter 4!)
  for (let h = 0; h < 6; h++) {
    const isKv = h === 1 || h === 4
    b[`attn_h_${h}`] = {
      id: `attn_h_${h}`,
      role: isKv ? 'act' : 'weight',
      x: -24,
      y: -36,
      z: (h - 2.5) * 10,
      dx: 112,
      dy: 32,
      dz: 5,
      gx: 6,
      gy: 2,
      gz: 1,
      opacity: 1,
      highlight: 0,
      dots: true,
    }
  }

  // Attention Output Projection O
  b.attn_out = { id: 'attn_out', role: 'weight', x: -24, y: 12, z: 0, dx: 118, dy: 16, dz: 14, gx: 6, gy: 1, gz: 1, opacity: 0.9, highlight: 0 }

  // Norm 2 (pre-FFN RMSNorm)
  b.norm_2 = { id: 'norm_2', role: 'agg', x: 66, y: 36, z: 0, dx: 34, dy: 12, dz: 26, gx: 3, gy: 1, gz: 2, opacity: 1, highlight: 0 }

  // SwiGLU Gate / Up / Down slabs
  b.ffn_gate = { id: 'ffn_gate', role: 'adapter', x: -42, y: 74, z: 18, dx: 128, dy: 30, dz: 12, gx: 6, gy: 2, gz: 1, opacity: 1, highlight: 0, dots: true }
  b.ffn_up = { id: 'ffn_up', role: 'weight', x: -42, y: 74, z: -4, dx: 128, dy: 30, dz: 12, gx: 6, gy: 2, gz: 1, opacity: 1, highlight: 0, dots: true }
  b.ffn_down = { id: 'ffn_down', role: 'weight', x: -42, y: 114, z: 6, dx: 116, dy: 18, dz: 14, gx: 6, gy: 1, gz: 1, opacity: 1, highlight: 0 }

  // Sparse MoE expert slabs (hidden until Chapter 6)
  for (let e = 0; e < 6; e++) {
    b[`moe_${e}`] = {
      id: `moe_${e}`,
      role: e === 1 || e === 4 ? 'adapter' : 'vision',
      x: -102 + e * 30,
      y: 74,
      z: -36,
      dx: 22,
      dy: 32,
      dz: 12,
      gx: 2,
      gy: 2,
      gz: 1,
      opacity: 0,
      highlight: 0,
    }
  }
  b.router = { id: 'router', role: 'agg', x: 64, y: 74, z: -26, dx: 26, dy: 18, dz: 22, gx: 2, gy: 1, gz: 2, opacity: 0, highlight: 0 }

  // Stacked silhouette layers (Layers 1–27) + Final Norm + LM Head
  b.layers_rest = { id: 'layers_rest', role: 'weight', x: -16, y: 152, z: 0, dx: 182, dy: 20, dz: 24, gx: 8, gy: 2, gz: 2, opacity: 0.92, highlight: 0 }
  b.final_norm = { id: 'final_norm', role: 'agg', x: 66, y: 184, z: 0, dx: 36, dy: 11, dz: 24, gx: 3, gy: 1, gz: 2, opacity: 0.95, highlight: 0 }
  b.lm_head = { id: 'lm_head', role: 'io', x: -16, y: 210, z: 0, dx: 196, dy: 24, dz: 14, gx: 8, gy: 2, gz: 1, opacity: 0.96, highlight: 0, dots: true }

  // Softmax 6x6 mask slab (fades in on Chapter 5)
  b.mask_slab = {
    id: 'mask_slab',
    role: 'agg',
    x: -16,
    y: -18,
    z: 24,
    dx: 132,
    dy: 132,
    dz: 10,
    gx: 6,
    gy: 6,
    gz: 1,
    opacity: 0,
    highlight: 0,
    kind: 'mask6x6',
  }

  // Output logit probability bars (grow out in Chapter 7)
  const preds = [
    { label: 'Paris', ratio: 0.86, role: 'adapter' as const },
    { label: 'Lyon', ratio: 0.36, role: 'act' as const },
    { label: 'Nice', ratio: 0.22, role: 'weight' as const },
    { label: 'Rome', ratio: 0.14, role: 'io' as const },
  ]
  preds.forEach((p, i) => {
    b[`logit_${i}`] = {
      id: `logit_${i}`,
      role: p.role,
      x: -74 + i * 44,
      y: 248,
      z: 18,
      dx: 30,
      dy: 8,
      dz: 16,
      gx: 1,
      gy: 1,
      gz: 1,
      opacity: 0,
      highlight: 0,
      label: p.label,
      kind: 'logitbar',
      fillRatio: p.ratio,
    }
  })

  return b
}

function cloneWith(base: Record<string, TensorBlockState>, overrides: Record<string, Partial<TensorBlockState>>): TensorBlockState[] {
  return Object.values(base).map(item => {
    const ov = overrides[item.id]
    return ov ? { ...item, ...ov } : { ...item }
  })
}

const BASE = makeBaseBlocks()

export const STORY_CHAPTERS: StoryChapter[] = [
  // 0 — Majestic Full Transformer Silhouette
  {
    id: 'overview',
    stepLabel: '01 / 08',
    hudTag: 'Overview',
    title: 'A language model is geometry, not magic',
    body: 'Every transformer checkpoint stacks identical matrix blocks along a vertical residual stream. Scroll down to watch this live 3D tensor model open, slice, rotate, and route a prompt step by step.',
    formula: 'x₀ → Attn → FFN → … → logits',
    camera: { yaw: -32, pitch: -21, zoom: 1.04, panX: 110, panY: -12 },
    blocks: cloneWith(BASE, {
      embed: { highlight: 0.2 },
      attn_h_2: { highlight: 0.3 },
      ffn_gate: { highlight: 0.25 },
    }),
    connectors: [
      { id: 'sp0', fromId: 'res_0', toId: 'res_1', color: 'var(--tensor-act)', pulse: true },
      { id: 'sp1', fromId: 'res_1', toId: 'res_2', color: 'var(--tensor-act)', pulse: true },
      { id: 'sp2', fromId: 'res_2', toId: 'final_norm', color: 'var(--tensor-act)', pulse: true },
      { id: 'em0', fromId: 'embed', toId: 'res_0', color: 'var(--border-strong)' },
    ],
    callouts: [
      { blockId: 'embed', label: 'Embedding E', shape: '151k × 1,024', role: 'weight', ox: -158, oy: -12, align: 'right' },
      { blockId: 'attn_h_2', label: 'Attention stack', shape: '16 Q · 8 KV heads', role: 'weight', ox: -172, oy: -6, align: 'right' },
      { blockId: 'ffn_gate', label: 'SwiGLU FFN', shape: '1,024 → 3,072', role: 'adapter', ox: -162, oy: 10, align: 'right' },
      { blockId: 'lm_head', label: 'LM Head', shape: '1,024 × 151k', role: 'io', ox: -150, oy: 14, align: 'right' },
    ],
  },

  // 1 — SafeTensors Header Slice (Exploded Wafer!)
  {
    id: 'header',
    stepLabel: '02 / 08',
    hudTag: 'Header Slice',
    title: 'Read exact tensor shapes without downloading weights',
    body: 'Instead of pulling a 14 GB checkpoint, Skemora sends a tiny HTTP Range request to lift only the JSON header slab off the top of the weight stack. Local files are sliced privately in browser memory.',
    formula: 'Range: bytes=0-18431 → 0.0001%',
    camera: { yaw: -38, pitch: -28, zoom: 1.28, panX: 118, panY: 88 },
    blocks: cloneWith(BASE, {
      tok_0: { opacity: 0, y: -220 },
      tok_1: { opacity: 0, y: -220 },
      tok_2: { opacity: 0, y: -220 },
      tok_3: { opacity: 0, y: -220 },
      tok_4: { opacity: 0, y: -220 },
      header_wafer: { y: -196, opacity: 1, highlight: 1, dz: 78 },
      embed: { y: -112, dz: 68, opacity: 0.96, highlight: 0.25 },
      norm_1: { y: -74, x: -16, dx: 196, dz: 68, opacity: 0.92 },
      attn_h_0: { y: -40, x: -16, dx: 196, dz: 68, dy: 20, opacity: 0.85 },
      attn_h_1: { opacity: 0 },
      attn_h_2: { opacity: 0 },
      attn_h_3: { opacity: 0 },
      attn_h_4: { opacity: 0 },
      attn_h_5: { opacity: 0 },
      attn_out: { opacity: 0 },
      norm_2: { y: -8, x: -16, dx: 196, dz: 68, opacity: 0.82 },
      ffn_gate: { y: 26, x: -16, dx: 196, dz: 68, dy: 22, opacity: 0.82 },
      ffn_up: { opacity: 0 },
      ffn_down: { opacity: 0 },
      res_0: { opacity: 0 },
      res_1: { opacity: 0 },
      res_2: { opacity: 0 },
      layers_rest: { y: 60, opacity: 0.65, dx: 196, dz: 68 },
      final_norm: { opacity: 0 },
      lm_head: { opacity: 0 },
    }),
    connectors: [],
    callouts: [
      { blockId: 'header_wafer', label: 'Header JSON wafer', shape: '18.4 KB sliced', role: 'act', ox: 172, oy: -34, align: 'left' },
      { blockId: 'embed', label: 'Weight shards skipped', shape: '14.2 GB untouched', role: 'weight', ox: 186, oy: 26, align: 'left' },
    ],
    interactive: 'probe',
    showHeaderBrackets: true,
  },

  // 2 — Tokenize & Embed
  {
    id: 'embed',
    stepLabel: '03 / 08',
    hudTag: 'Embeddings',
    title: 'Text becomes integers, then dense vectors',
    body: 'The prompt is split into five subword tokens. Each integer looks up one row inside the embedding matrix E, seeding a 1,024-number vector per token on the residual stream.',
    formula: 'x = E[[785, 6722, 315, 9625, 374]] → [5, 1024]',
    camera: { yaw: -22, pitch: -20, zoom: 1.48, panX: 112, panY: 162 },
    blocks: cloneWith(BASE, {
      tok_0: { y: -188, highlight: 0.85 },
      tok_1: { y: -188, highlight: 0.85 },
      tok_2: { y: -188, highlight: 0.85 },
      tok_3: { y: -188, highlight: 1 },
      tok_4: { y: -188, highlight: 0.85 },
      embed: { highlight: 0.9, opacity: 1 },
      res_0: { highlight: 1, dx: 30, opacity: 1 },
      norm_1: { opacity: 0.25 },
      attn_h_0: { opacity: 0.14 },
      attn_h_1: { opacity: 0.14 },
      attn_h_2: { opacity: 0.14 },
      attn_h_3: { opacity: 0.14 },
      attn_h_4: { opacity: 0.14 },
      attn_h_5: { opacity: 0.14 },
      attn_out: { opacity: 0.14 },
      norm_2: { opacity: 0.1 },
      ffn_gate: { opacity: 0.1 },
      ffn_up: { opacity: 0.1 },
      ffn_down: { opacity: 0.1 },
      res_1: { opacity: 0.2 },
      res_2: { opacity: 0.1 },
      layers_rest: { opacity: 0.08 },
      final_norm: { opacity: 0.08 },
      lm_head: { opacity: 0.08 },
    }),
    connectors: [
      { id: 't0', fromId: 'tok_0', toId: 'embed', color: 'var(--tensor-io)', pulse: true },
      { id: 't1', fromId: 'tok_1', toId: 'embed', color: 'var(--tensor-io)', pulse: true },
      { id: 't2', fromId: 'tok_2', toId: 'embed', color: 'var(--tensor-io)', pulse: true },
      { id: 't3', fromId: 'tok_3', toId: 'embed', color: 'var(--tensor-adapter)', pulse: true },
      { id: 't4', fromId: 'tok_4', toId: 'embed', color: 'var(--tensor-io)', pulse: true },
      { id: 'er0', fromId: 'embed', toId: 'res_0', color: 'var(--tensor-act)', pulse: true },
    ],
    callouts: [
      { blockId: 'res_0', label: 'Hidden state x₀', shape: '[5, 1,024]', role: 'act', ox: 64, oy: -4, align: 'left' },
    ],
  },

  // 3 — RMSNorm & Residual Rail
  {
    id: 'norm',
    stepLabel: '04 / 08',
    hudTag: 'RMSNorm & Residual',
    title: 'RMSNorm stabilizes every layer while the residual rail keeps memory intact',
    body: 'Before attention touches the signal, RMSNorm rescales each vector by its root-mean-square length. Meanwhile, the raw stream bypasses the entire block along the residual rail so earlier information never vanishes.',
    formula: 'h = x + Attn(x / rms(x) · γ)',
    camera: { yaw: -28, pitch: -18, zoom: 1.54, panX: 108, panY: 76 },
    blocks: cloneWith(BASE, {
      tok_0: { opacity: 0.1 },
      tok_1: { opacity: 0.1 },
      tok_2: { opacity: 0.1 },
      tok_3: { opacity: 0.1 },
      tok_4: { opacity: 0.1 },
      embed: { opacity: 0.18 },
      res_0: { opacity: 0.9, highlight: 0.6 },
      norm_1: { opacity: 1, highlight: 1, dx: 56, dy: 20, x: 34, y: -88 },
      res_1: { opacity: 1, highlight: 0.95 },
      attn_h_0: { opacity: 0.35 },
      attn_h_1: { opacity: 0.35 },
      attn_h_2: { opacity: 0.35 },
      attn_h_3: { opacity: 0.35 },
      attn_h_4: { opacity: 0.35 },
      attn_h_5: { opacity: 0.35 },
      attn_out: { opacity: 0.25 },
      norm_2: { opacity: 0.16 },
      ffn_gate: { opacity: 0.12 },
      ffn_up: { opacity: 0.12 },
      ffn_down: { opacity: 0.12 },
      res_2: { opacity: 0.2 },
      layers_rest: { opacity: 0.08 },
      final_norm: { opacity: 0.08 },
      lm_head: { opacity: 0.08 },
    }),
    connectors: [
      { id: 'rn0', fromId: 'res_0', toId: 'norm_1', color: 'var(--tensor-agg)', pulse: true },
      { id: 'rn1', fromId: 'norm_1', toId: 'attn_h_2', color: 'var(--tensor-agg)' },
      { id: 'sp0', fromId: 'res_0', toId: 'res_1', color: 'var(--tensor-act)', pulse: true },
    ],
    callouts: [
      { blockId: 'norm_1', label: 'RMSNorm γ', shape: 'BF16 [1,024]', role: 'agg', ox: -116, oy: -28, align: 'right' },
      { blockId: 'res_1', label: 'Residual bypass', shape: 'x + Δx', role: 'act', ox: 64, oy: 0, align: 'left' },
    ],
    showResidualArc: true,
  },

  // 4 — Grouped-Query Attention (Dramatic Z-Axis Head Fan-Out!)
  {
    id: 'gqa',
    stepLabel: '05 / 08',
    hudTag: 'Grouped-Query Attn',
    title: 'Grouped-query attention fans open into parallel heads',
    body: 'We orbit sideways to reveal depth: sixteen query heads share just eight key/value groups (2:1). Adjacent query slabs pull from the same teal K/V cache slab, halving memory during long generations.',
    formula: 'GQA 2:1 · 16 Q heads → 8 KV groups',
    camera: { yaw: -54, pitch: -21, zoom: 1.38, panX: 112, panY: 36 },
    blocks: cloneWith(BASE, {
      tok_0: { opacity: 0.08 },
      tok_1: { opacity: 0.08 },
      tok_2: { opacity: 0.08 },
      tok_3: { opacity: 0.08 },
      tok_4: { opacity: 0.08 },
      embed: { opacity: 0.14 },
      res_0: { opacity: 0.4 },
      norm_1: { opacity: 0.55 },
      attn_h_0: { z: -85, y: -36, highlight: 0.8, opacity: 1, dx: 118, dy: 34 },
      attn_h_1: { z: -51, y: -36, highlight: 1, opacity: 1, dx: 118, dy: 34 },
      attn_h_2: { z: -17, y: -36, highlight: 0.8, opacity: 1, dx: 118, dy: 34 },
      attn_h_3: { z: 17, y: -36, highlight: 0.8, opacity: 1, dx: 118, dy: 34 },
      attn_h_4: { z: 51, y: -36, highlight: 1, opacity: 1, dx: 118, dy: 34 },
      attn_h_5: { z: 85, y: -36, highlight: 0.8, opacity: 1, dx: 118, dy: 34 },
      attn_out: { y: 18, opacity: 0.9, highlight: 0.5 },
      res_1: { opacity: 0.95, highlight: 0.7 },
      norm_2: { opacity: 0.12 },
      ffn_gate: { opacity: 0.08 },
      ffn_up: { opacity: 0.08 },
      ffn_down: { opacity: 0.08 },
      res_2: { opacity: 0.14 },
      layers_rest: { opacity: 0.06 },
      final_norm: { opacity: 0.06 },
      lm_head: { opacity: 0.06 },
    }),
    connectors: [
      { id: 'gq0', fromId: 'attn_h_0', toId: 'attn_h_1', color: 'var(--tensor-act)', dashed: true },
      { id: 'gq1', fromId: 'attn_h_2', toId: 'attn_h_1', color: 'var(--tensor-act)', dashed: true },
      { id: 'gq2', fromId: 'attn_h_3', toId: 'attn_h_4', color: 'var(--tensor-act)', dashed: true },
      { id: 'gq3', fromId: 'attn_h_5', toId: 'attn_h_4', color: 'var(--tensor-act)', dashed: true },
      { id: 'ao0', fromId: 'attn_h_3', toId: 'attn_out', color: 'var(--tensor-weight)', pulse: true },
      { id: 'ao1', fromId: 'attn_out', toId: 'res_1', color: 'var(--tensor-act)', pulse: true },
    ],
    callouts: [
      { blockId: 'attn_h_1', label: 'Shared KV group', shape: '2 Q share 1 KV', role: 'act', ox: -102, oy: -48, align: 'right' },
      { blockId: 'attn_out', label: 'Output W_O', shape: '[2,048, 1,024]', role: 'weight', ox: -120, oy: 26, align: 'right' },
    ],
  },

  // 5 — Causal Mask & Softmax (Flattens Face-On to Live 6x6 Matrix!)
  {
    id: 'mask',
    stepLabel: '06 / 08',
    hudTag: 'Attention Mask',
    title: 'Every token reads the past—never the future',
    body: 'The camera swings face-on to the 6×6 attention score matrix. Toggle the mask right inside this card to see causal decoding, full bidirectional BERT/ViT attention, and sliding-window memory caps update in real time.',
    formula: 'softmax(QKᵀ / √d + M) V',
    camera: { yaw: -12, pitch: -11, zoom: 1.56, panX: 118, panY: 20 },
    blocks: cloneWith(BASE, {
      tok_0: { opacity: 0 },
      tok_1: { opacity: 0 },
      tok_2: { opacity: 0 },
      tok_3: { opacity: 0 },
      tok_4: { opacity: 0 },
      embed: { opacity: 0.08 },
      res_0: { opacity: 0.1 },
      norm_1: { opacity: 0.1 },
      attn_h_0: { opacity: 0.1 },
      attn_h_1: { opacity: 0.1 },
      attn_h_2: { opacity: 0.1 },
      attn_h_3: { opacity: 0.1 },
      attn_h_4: { opacity: 0.1 },
      attn_h_5: { opacity: 0.1 },
      attn_out: { opacity: 0.1 },
      norm_2: { opacity: 0.08 },
      ffn_gate: { opacity: 0.08 },
      ffn_up: { opacity: 0.08 },
      ffn_down: { opacity: 0.08 },
      res_1: { opacity: 0.25 },
      res_2: { opacity: 0.1 },
      layers_rest: { opacity: 0.06 },
      final_norm: { opacity: 0.06 },
      lm_head: { opacity: 0.06 },
      mask_slab: { opacity: 1, highlight: 0.9, z: 30, y: -12, x: 0, dx: 146, dy: 146 },
    }),
    connectors: [],
    callouts: [],
    interactive: 'mask',
    showMaskSlab: true,
  },

  // 6 — SwiGLU & Sparse MoE Expert Fan-Out
  {
    id: 'ffn',
    stepLabel: '07 / 08',
    hudTag: 'SwiGLU & MoE',
    title: 'Feed-forward blocks filter—and MoE routes to specialists',
    body: 'After attention blends context across tokens, each token runs through its own gated feed-forward network. In sparse Mixture-of-Experts models like DeepSeek-V3 and Qwen3-MoE, an amber router lights up only Top-K experts.',
    formula: 'Σᵢ gᵢ · (SiLU(x Wgᵢ) ⊙ x Wuᵢ) Wdᵢ',
    camera: { yaw: 26, pitch: -21, zoom: 1.32, panX: 98, panY: -86 },
    blocks: cloneWith(BASE, {
      tok_0: { opacity: 0 },
      tok_1: { opacity: 0 },
      tok_2: { opacity: 0 },
      tok_3: { opacity: 0 },
      tok_4: { opacity: 0 },
      embed: { opacity: 0.06 },
      res_0: { opacity: 0.1 },
      norm_1: { opacity: 0.1 },
      attn_h_0: { opacity: 0.1 },
      attn_h_1: { opacity: 0.1 },
      attn_h_2: { opacity: 0.1 },
      attn_h_3: { opacity: 0.1 },
      attn_h_4: { opacity: 0.1 },
      attn_h_5: { opacity: 0.1 },
      attn_out: { opacity: 0.12 },
      norm_2: { opacity: 0.9, highlight: 0.6 },
      ffn_gate: { x: -46, y: 120, z: 36, dx: 126, dy: 20, opacity: 1, highlight: 0.85 },
      ffn_up: { x: -46, y: 120, z: 8, dx: 126, dy: 20, opacity: 0.92 },
      ffn_down: { x: -46, y: 152, z: 22, dx: 118, dy: 16, opacity: 0.96, highlight: 0.5 },
      router: { opacity: 1, highlight: 1, x: 56, y: 66, z: -20 },
      moe_0: { opacity: 0.36, y: 66, z: -36 },
      moe_1: { opacity: 1, highlight: 1, y: 54, z: -18 },
      moe_2: { opacity: 0.36, y: 66, z: -36 },
      moe_3: { opacity: 0.36, y: 66, z: -36 },
      moe_4: { opacity: 1, highlight: 1, y: 54, z: -18 },
      moe_5: { opacity: 0.36, y: 66, z: -36 },
      res_1: { opacity: 0.6 },
      res_2: { opacity: 1, highlight: 0.9 },
      layers_rest: { opacity: 0.08 },
      final_norm: { opacity: 0.1 },
      lm_head: { opacity: 0.1 },
    }),
    connectors: [
      { id: 'mr0', fromId: 'norm_2', toId: 'router', color: 'var(--tensor-agg)', pulse: true },
      { id: 'mr1', fromId: 'router', toId: 'moe_1', color: 'var(--tensor-adapter)', pulse: true },
      { id: 'mr2', fromId: 'router', toId: 'moe_4', color: 'var(--tensor-adapter)', pulse: true },
      { id: 'mr3', fromId: 'moe_1', toId: 'ffn_down', color: 'var(--tensor-adapter)', dashed: true },
      { id: 'mr4', fromId: 'moe_4', toId: 'ffn_down', color: 'var(--tensor-adapter)', dashed: true },
      { id: 'mr5', fromId: 'ffn_down', toId: 'res_2', color: 'var(--tensor-act)', pulse: true },
    ],
    callouts: [
      { blockId: 'router', label: 'Top-2 Router', shape: '2 / 6 active', role: 'agg', ox: 112, oy: -36, align: 'left' },
      { blockId: 'ffn_gate', label: 'SwiGLU Gate', shape: 'SiLU(x Wg) ⊙ x Wu', role: 'adapter', ox: -178, oy: 30, align: 'right' },
    ],
    interactive: 'moe',
  },

  // 7 — Full Pull-Back + Output Logits + Launch Studio
  {
    id: 'logits',
    stepLabel: '08 / 08',
    hudTag: 'Logit Projection',
    title: 'One projection turns hidden state into the next token',
    body: 'Pulling back across the whole stack: the final vector passes through RMSNorm and the LM Head matrix to score every word in the vocabulary. Now open any real Hugging Face checkpoint inside Skemora.',
    formula: 'P(next | prompt) = softmax(h_N W_lm)',
    camera: { yaw: -30, pitch: -22, zoom: 0.94, panX: 112, panY: -26 },
    blocks: cloneWith(BASE, {
      embed: { opacity: 0.72 },
      attn_h_0: { opacity: 0.65 },
      attn_h_1: { opacity: 0.65 },
      attn_h_2: { opacity: 0.72 },
      attn_h_3: { opacity: 0.72 },
      attn_h_4: { opacity: 0.65 },
      attn_h_5: { opacity: 0.65 },
      ffn_gate: { opacity: 0.75 },
      ffn_up: { opacity: 0.72 },
      ffn_down: { opacity: 0.72 },
      layers_rest: { opacity: 0.85 },
      final_norm: { opacity: 1, highlight: 0.85 },
      lm_head: { opacity: 1, highlight: 1 },
      logit_0: { opacity: 1, dy: 46, y: 262, highlight: 1 },
      logit_1: { opacity: 1, dy: 24, y: 251, highlight: 0.3 },
      logit_2: { opacity: 1, dy: 16, y: 247 },
      logit_3: { opacity: 1, dy: 11, y: 244 },
    }),
    connectors: [
      { id: 'sp0', fromId: 'res_0', toId: 'res_1', color: 'var(--tensor-act)', pulse: true },
      { id: 'sp1', fromId: 'res_1', toId: 'res_2', color: 'var(--tensor-act)', pulse: true },
      { id: 'sp2', fromId: 'res_2', toId: 'final_norm', color: 'var(--tensor-act)', pulse: true },
      { id: 'lg0', fromId: 'lm_head', toId: 'logit_0', color: 'var(--tensor-adapter)', pulse: true },
      { id: 'lg1', fromId: 'lm_head', toId: 'logit_1', color: 'var(--tensor-act)' },
    ],
    callouts: [
      { blockId: 'logit_0', label: '“Paris”', shape: '72.4%', role: 'adapter', ox: -124, oy: 10, align: 'right' },
    ],
    interactive: 'cta',
    showLogitBars: true,
  },
]
