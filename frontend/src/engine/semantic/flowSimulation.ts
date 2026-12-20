import { deltaAt, tableAt } from '../spec'
import { isLayerMoe, type ArchSpec, type VisionSpec } from '../spec'
import { compileBlockGraphFromSpec, findBlockTower } from '../../modular/graph'
import {
  buildAttentionMatrix,
  buildIoOutputHeadStages,
  buildMoeRoutingForSpec,
  buildNormFlowStage,
  buildVlmFusionFlowStages,
  ioBlock,
  normBlock,
  projectorBlock,
  runBlockFlowStagesForRole,
} from '../../modular/blocks'
import { buildComposableFlowTimeline } from '../domains/composableRenderer'
import type { RichFlowStepMeta } from '../domains/types'
import type { DetailPreset, DiagramLayout, SemanticNode } from './types'

export type FlowTokenRole = 'text' | 'vision_patch' | 'cls' | 'register' | 'special'

export interface FlowToken {
  index: number
  text: string
  tokenId: number
  role: FlowTokenRole
}

export type ImagePreset = 'native' | '224' | '384' | 'dynamic'

export interface VisionPatchGrid {
  rows: number
  cols: number
  patchSize: number
  patchWidth?: number
  numPatches: number
  hasCls: boolean
  numRegisters: number
  spatialMergeSize: number
  mergedTokens: number
  totalVisionTokens: number
  imageHeight: number
  imageWidth: number
  channels: number
  temporalPatchSize: number | null
}

export type FlowStageRole =
  | 'input'
  | 'tokenizer'
  | 'weights'
  | 'activation'
  | 'aggregate'
  | 'vision'
  | 'adapter'
  | 'output'

export type FlowAnimationKind =
  | 'tokens'
  | 'embed'
  | 'patchify'
  | 'norm'
  | 'qkv'
  | 'rope'
  | 'softmax'
  | 'swiglu'
  | 'moe'
  | 'merger'
  | 'residual'
  | 'logits'

export type AttentionMaskKind =
  | 'causal'
  | 'sliding_window'
  | 'bidirectional'
  | 'windowed'
  | 'prefix_bidirectional'
  | 'cross_attention'

export interface FlowAttentionMatrix {
  size: number
  mask: AttentionMaskKind
  weights: number[][]
  rowLabels?: string[]
  colLabels?: string[]
}

export interface FlowMoeRouting {
  numExperts: number
  expertsPerTok: number
  activeExperts: number[]
  gateWeights: number[]
  sharedExperts?: number
  sharedIntermediateSize?: number
}

export interface FlowPrediction {
  label: string
  prob: number
}

export interface FlowStage {
  id: string
  title: string
  subtitle: string
  formula: string
  role: FlowStageRole
  animationKind: FlowAnimationKind
  targetNodeIds: string[]
  edgeFlowFromIds: string[]
  edgeFlowToIds: string[]
  tensorShape: string
  attentionMatrix?: FlowAttentionMatrix
  moeRouting?: FlowMoeRouting
  topPredictions?: FlowPrediction[]
  minPreset: DetailPreset
  /** Relative playback time for this step (1 = normal). Long steps such as layer stacks get more. */
  dwell?: number
  /** For layer-stack steps: the layer indices this step walks through, in order. */
  layerRange?: [number, number]
  /** Rich component metadata (narration, legend, analogy, specialized visualKind, SafeTensors patterns). */
  richMeta?: RichFlowStepMeta
}

type RawFlowStage = Omit<FlowStage, 'animationKind'>

export interface FlowTimelineOptions {
  prompt: string
  preset?: DetailPreset
  selectedLayer: number
  selectedVisionLayer: number
  imagePreset?: ImagePreset
}

export const DEFAULT_FLOW_PROMPT = 'The capital of France is'

const COMMON_SUFFIXES = [
  'ization',
  'ational',
  'fulness',
  'lessness',
  'iveness',
  'ability',
  'ibility',
  'ement',
  'ment',
  'ness',
  'tion',
  'sion',
  'ance',
  'ence',
  'able',
  'ible',
  'ical',
  'ally',
  'ing',
  'est',
  'ed',
  'er',
  'ly',
]

function fnv1a32(input: string): number {
  let hash = 0x811c9dc5
  for (let i = 0; i < input.length; i++) {
    hash ^= input.charCodeAt(i)
    hash = Math.imul(hash, 0x01000193)
  }
  return hash >>> 0
}

function splitWordSubwords(word: string): string[] {
  if (word.length <= 7) return [word]

  // Split camelCase / PascalCase boundaries first if present
  const camelParts = word.replace(/([a-z])([A-Z])/g, '$1\0$2').split('\0')
  if (camelParts.length > 1) {
    return camelParts.flatMap(p => splitWordSubwords(p))
  }

  const lower = word.toLowerCase()
  for (const suffix of COMMON_SUFFIXES) {
    if (lower.endsWith(suffix) && word.length - suffix.length >= 3) {
      const stem = word.slice(0, word.length - suffix.length)
      const tail = word.slice(word.length - suffix.length)
      return [...splitWordSubwords(stem), tail]
    }
  }

  if (word.length > 10) {
    const mid = Math.ceil(word.length / 2)
    return [word.slice(0, mid), word.slice(mid)]
  }

  return [word]
}

/**
 * Deterministic subword/word tokenizer bounded by spec.vocab_size.
 */
export function tokenizePrompt(prompt: string, spec: ArchSpec): FlowToken[] {
  const trimmed = prompt.trim()
  if (!trimmed) return []

  const vocabSize = spec.vocab_size && spec.vocab_size > 0 ? spec.vocab_size : 32000
  const rawChunks = trimmed.match(/<image>|[A-Za-z]+(?:'[A-Za-z]+)?|\d+|[^\sA-Za-z\d]/g) ?? []

  const pieces: string[] = []
  for (const chunk of rawChunks) {
    if (chunk === '<image>') {
      pieces.push(chunk)
    } else if (/^[A-Za-z]+$/.test(chunk)) {
      pieces.push(...splitWordSubwords(chunk))
    } else if (/^\d+$/.test(chunk) && chunk.length > 4) {
      for (let i = 0; i < chunk.length; i += 3) {
        pieces.push(chunk.slice(i, i + 3))
      }
    } else {
      pieces.push(chunk)
    }
  }

  return pieces.map((piece, index) => {
    const hash = fnv1a32(piece)
    const tokenId = vocabSize > 1 ? 1 + (hash % (vocabSize - 1)) : 0
    return {
      index,
      text: piece,
      tokenId,
      role: 'text',
    }
  })
}

export function resolveEffectivePrompt(prompt: string): string {
  return prompt.trim() ? prompt : DEFAULT_FLOW_PROMPT
}

/**
 * Tokenize prompt with fallback to DEFAULT_FLOW_PROMPT when cleared/empty.
 */
export function tokenizeEffectivePrompt(prompt: string, spec: ArchSpec): FlowToken[] {
  return tokenizePrompt(resolveEffectivePrompt(prompt), spec)
}

function resolveImageDims(
  vision: VisionSpec,
  spatialMergeSize: number,
  imagePreset?: ImagePreset
): { height: number; width: number } {
  const patchSize = vision.patch_size && vision.patch_size > 0 ? vision.patch_size : 14
  if (imagePreset === '224') return { height: 224, width: 224 }
  if (imagePreset === '384') return { height: 384, width: 384 }

  if (imagePreset !== 'dynamic') {
    if (typeof vision.image_size === 'number' && vision.image_size > 0) {
      return { height: vision.image_size, width: vision.image_size }
    }
    if (Array.isArray(vision.image_size) && vision.image_size.length === 2) {
      return { height: vision.image_size[0], width: vision.image_size[1] }
    }
  }

  // Native fallback when image_size is null, or Dynamic resolution (e.g. Qwen2.5-VL / Pixtral)
  const snap = (size: number) => {
    const unit = size * Math.max(1, spatialMergeSize)
    return Math.max(unit, Math.round(448 / unit) * unit)
  }
  return { height: snap(patchSize), width: snap(vision.patch_width ?? patchSize) }
}

/**
 * Compute exact patch grid, special vision tokens, and projector-merged token counts.
 */
export function buildVisionPatches(
  spec: ArchSpec,
  imagePreset?: ImagePreset
): VisionPatchGrid {
  const vision = spec.vision
  if (!vision) {
    return {
      rows: 14,
      cols: 14,
      patchSize: 16,
      patchWidth: 16,
      numPatches: 196,
      hasCls: false,
      numRegisters: 0,
      spatialMergeSize: 1,
      mergedTokens: 196,
      totalVisionTokens: 196,
      imageHeight: 224,
      imageWidth: 224,
      channels: 3,
      temporalPatchSize: null,
    }
  }

  const patchSize = vision.patch_size && vision.patch_size > 0 ? vision.patch_size : 14
  const spatialMergeSize = Math.max(1, spec.projector?.spatial_merge_size ?? 1)
  const { height, width } = resolveImageDims(vision, spatialMergeSize, imagePreset)

  const rows = Math.max(1, Math.floor(height / patchSize))
  const patchWidth = vision.patch_width ?? patchSize
  const cols = Math.max(1, Math.floor(width / patchWidth))
  const numPatches = rows * cols
  const hasCls = vision.has_cls_token
  const numRegisters = vision.num_register_tokens ?? 0
  const totalVisionTokens = numPatches + (hasCls ? 1 : 0) + numRegisters

  let mergedTokens: number
  if (spatialMergeSize > 1) {
    const mergedRows = Math.max(1, Math.floor(rows / spatialMergeSize))
    const mergedCols = Math.max(1, Math.floor(cols / spatialMergeSize))
    mergedTokens = mergedRows * mergedCols
  } else if (spec.projector?.vision_feature_select_strategy === 'full') {
    mergedTokens = totalVisionTokens
  } else {
    mergedTokens = numPatches
  }

  return {
    rows,
    cols,
    patchSize,
    patchWidth,
    numPatches,
    hasCls,
    numRegisters,
    spatialMergeSize,
    mergedTokens,
    totalVisionTokens,
    imageHeight: height,
    imageWidth: width,
    channels: vision.num_channels ?? 3,
    temporalPatchSize: vision.temporal_patch_size ?? null,
  }
}

function buildMoeRouting(spec: ArchSpec, layerIdx: number, prompt: string): FlowMoeRouting | undefined {
  if (!isLayerMoe(spec, layerIdx) || !spec.moe) return undefined
  return buildMoeRoutingForSpec(spec, layerIdx, prompt)
}

function collectTreeIds(root: SemanticNode | null | undefined): Set<string> {
  const ids = new Set<string>()
  if (!root) return ids
  const stack: SemanticNode[] = [root]
  while (stack.length > 0) {
    const node = stack.pop()!
    ids.add(node.id)
    if (node.children) {
      for (const ch of node.children) stack.push(ch)
    }
  }
  return ids
}

interface IdResolver {
  pick: (candidates: string[], fallbacks?: string[]) => string[]
  has: (id: string) => boolean
}

function createIdResolver(tree: SemanticNode | null | undefined, layout: DiagramLayout | null | undefined): IdResolver {
  const treeIds = collectTreeIds(tree)
  const layoutIds = layout?.allNodes ? new Set(layout.allNodes.keys()) : new Set<string>()
  const hasLayout = layoutIds.size > 0

  const has = (id: string) => (hasLayout ? layoutIds.has(id) || treeIds.has(id) : treeIds.has(id))

  const pick = (candidates: string[], fallbacks: string[] = []): string[] => {
    if (hasLayout) {
      const inLayout = candidates.filter(id => layoutIds.has(id))
      if (inLayout.length > 0) return inLayout
      const fbLayout = fallbacks.filter(id => layoutIds.has(id))
      if (fbLayout.length > 0) return fbLayout
    }
    const inTree = candidates.filter(id => treeIds.has(id))
    if (inTree.length > 0) return inTree
    const fbTree = fallbacks.filter(id => treeIds.has(id))
    if (fbTree.length > 0) return fbTree
    return []
  }

  return { pick, has }
}

function buildTextStreamInputStages(opts: {
  spec: ArchSpec
  tokens: FlowToken[]
  prompt: string
  resolver: IdResolver
  afterEmbedTargets: string[]
}): RawFlowStage[] {
  const { spec, tokens, prompt, resolver, afterEmbedTargets } = opts
  const S = Math.max(1, tokens.length)
  const H = spec.hidden_size
  const tokTargets = resolver.pick(['tokens_io'], ['embed_tokens'])
  const embTargets = resolver.pick(['embed_tokens'])
  const vocabDisplay = spec.vocab_size != null ? spec.vocab_size.toLocaleString() : 'V'

  const stages: RawFlowStage[] = [
    {
      id: 'input_tokens',
      title: 'Input Prompt Stream',
      subtitle: `"${prompt}" (${S} token${S === 1 ? '' : 's'})`,
      formula: `text -> [${tokens.map(t => `"${t.text}"`).join(', ')}]`,
      role: 'input',
      targetNodeIds: tokTargets,
      edgeFlowFromIds: [],
      edgeFlowToIds: tokTargets,
      tensorShape: `[1, ${S}]`,
      minPreset: 1,
    },
    {
      id: 'tokenizer',
      title: 'Subword Tokenizer',
      subtitle: `Maps ${S} text piece${S === 1 ? '' : 's'} to vocab IDs (V=${vocabDisplay})`,
      formula: `ids = [${tokens.map(t => t.tokenId).join(', ')}]`,
      role: 'tokenizer',
      targetNodeIds: tokTargets,
      edgeFlowFromIds: tokTargets,
      edgeFlowToIds: embTargets,
      tensorShape: `[1, ${S}] (int32)`,
      minPreset: 1,
    },
    {
      id: 'embed_tokens',
      title: 'Token Embedding Lookup',
      subtitle: `Gathers ${S} rows from W_E [${vocabDisplay} x ${H}]`,
      formula: spec.positional === 'learned' ? 'X_0 = W_E[ids] + W_pos[0..S-1]' : 'X_0 = W_E[ids]',
      role: 'weights',
      targetNodeIds: resolver.pick(
        spec.positional === 'learned' ? ['embed_tokens', 'pos_embedding'] : ['embed_tokens']
      ),
      edgeFlowFromIds: tokTargets,
      edgeFlowToIds: afterEmbedTargets,
      tensorShape: `[1, ${S}, ${H}]`,
      minPreset: 1,
    },
  ]

  return stages
}

function buildDecoderLayerAndHeadStages(opts: {
  spec: ArchSpec
  tokens: FlowToken[]
  prompt: string
  L: number
  seqLen: number
  incomingNodeIds: string[]
  isVlmPrefixBidir: boolean
  prefixLen: number
  resolver: IdResolver
}): RawFlowStage[] {
  const { spec, tokens, prompt, L, seqLen: S, incomingNodeIds, isVlmPrefixBidir, prefixLen, resolver } = opts
  const H = spec.hidden_size
  const qHeads = spec.attention.num_heads
  const kvHeads = spec.attention.num_kv_heads
  const headDim = spec.attention.head_dim

  const norm1Id = `layer_${L}_norm1`
  const postAttnNormId = `layer_${L}_post_attn_norm`
  const isCrossLayer =
    spec.modality === 'vlm' &&
    spec.fusion?.strategy === 'cross_attention' &&
    spec.fusion.cross_attention_layers.includes(L)
  const attnId = isCrossLayer ? `layer_${L}_cross_attention` : `layer_${L}_attention`
  const res1Id = `layer_${L}_res1`
  const norm2Id = `layer_${L}_norm2`
  const postFfnNormId = `layer_${L}_post_ffn_norm`
  const isMoe = isLayerMoe(spec, L)
  const ffnId = isMoe ? `layer_${L}_moe` : `layer_${L}_ffn`
  const res2Id = `layer_${L}_res2`

  const isEncoder = spec.modality === 'encoder_only'
  const isSlidingLlm = Boolean(
    spec.attention.sliding_window && (!spec.layer_types || spec.layer_types[L] === 'sliding_attention')
  )
  const maskKind: AttentionMaskKind = isCrossLayer
    ? 'cross_attention'
    : isEncoder
      ? isSlidingLlm
        ? 'windowed'
        : 'bidirectional'
      : isVlmPrefixBidir
        ? 'prefix_bidirectional'
        : isSlidingLlm
          ? 'sliding_window'
          : 'causal'

  const tokLabels = Array.from({ length: Math.min(10, S) }, (_, idx) => {
    if (isVlmPrefixBidir && idx < prefixLen) return `V${idx}`
    const textIdx = isVlmPrefixBidir ? idx - prefixLen : idx
    return tokens[textIdx]?.text ?? `t${idx}`
  })

  const delta = deltaAt(spec, L)
  const attnMatrix = delta || spec.delta?.indexBudget ? undefined : buildAttentionMatrix({
    size: tokLabels.length,
    mask: maskKind,
    seed: fnv1a32(`${spec.name}:dec:${L}:${prompt}`),
    windowSize: spec.attention.sliding_window,
    prefixLen,
    rowLabels: tokLabels,
    colLabels: tokLabels,
  })

  const normDetected = normBlock.detect({ spec, layerIdx: L })!
  const ioDetected = ioBlock.detect({ spec, isEncoder })!
  const resolveIds = (candidates: string[], fallback?: string[]) => resolver.pick(candidates, fallback)
  const baseFlowCtx = {
    spec,
    layerIdx: L,
    preset: 3 as const,
    stagePrefix: '',
    activeMask: maskKind,
    hasRope: true,
    isEncoder,
    isVlmPrefixBidir,
    prefixLen,
    prompt,
    tokens: tokens.map(t => t.text),
    kvBytes: null,
    seqLen: S,
    attentionMatrix: attnMatrix,
    resolveIds,
    norm1Ids: resolver.pick([norm1Id]),
    res1Ids: resolver.pick([res1Id]),
    incomingIds: spec.norm_mode === 'post' ? incomingNodeIds : resolver.pick([norm1Id]),
    postAttnNormIds: resolver.pick([postAttnNormId]),
    norm2Ids: resolver.pick([norm2Id]),
    res2Ids: resolver.pick([res2Id]),
    postFfnNormIds: resolver.pick([postFfnNormId]),
    attnNodeId: attnId,
    ffnNodeId: ffnId,
    isMoe,
  }

  const stages: RawFlowStage[] = []
  const norm1Stage: RawFlowStage = buildNormFlowStage(normDetected, 'norm_1', baseFlowCtx)

  const table = tableAt(spec, L)
  if (table) {
    const lookup = resolver.pick([`layer_${L}_ngram_table`])
    const update = resolver.pick([`layer_${L}_ple_update`])
    const heads = (table.order - 1) * table.headsPerOrder
    stages.push({
      id: 'ngram_table', title: 'N-gram table lookup', role: 'weights',
      subtitle: `${heads} hashed rows per token · ${table.width} features per row`,
      formula: 'E = concat(table[hash(token history) % head sizes + offsets])',
      targetNodeIds: lookup, edgeFlowFromIds: resolver.pick(['tokens_io']), edgeFlowToIds: update,
      tensorShape: `[1, ${S}, ${heads * table.width}]`, minPreset: 1,
    }, {
      id: 'ple_update', title: 'Gated n-gram injection', role: 'aggregate',
      subtitle: `Per-stream gates · causal kernel ${table.kernel} · dilation ${table.order}`,
      formula: 'G = gate(X, K(E)) ⊙ V(E), X ← X + G + SiLU(Conv1d(RMSNorm(G)))',
      targetNodeIds: update, edgeFlowFromIds: [...incomingNodeIds, ...lookup], edgeFlowToIds: resolver.pick([norm1Id]),
      tensorShape: `[1, ${S}, ${(spec.delta?.streams ?? 1) * H}]`, minPreset: 1,
    })
    norm1Stage.edgeFlowFromIds = update
  }

  let attnStages: RawFlowStage[] = []
  if (delta) {
    attnStages = runBlockFlowStagesForRole('mixer', { spec, layerIdx: L }, baseFlowCtx) ?? []
  } else if (spec.attention.kind === 'MLA' && spec.attention.mla && !isCrossLayer) {
    const mlaMacroStage: RawFlowStage = {
      id: 'attention',
      title: `Multi-Head Latent Attention (L=${L})`,
      subtitle: `${qHeads} Q heads, ${kvHeads} KV groups, d=${headDim}${maskKind === 'sliding_window' ? ` · Sliding Window (W=${spec.attention.sliding_window})` : ' · Causal'}`,
      formula: 'Softmax((Q_nope·K_nope^T + Q_rope·K_rope^T) / sqrt(d_qk) + M) · V',
      role: 'activation',
      targetNodeIds: resolver.pick([attnId]),
      edgeFlowFromIds: spec.norm_mode === 'post' ? incomingNodeIds : resolver.pick([norm1Id]),
      edgeFlowToIds: resolver.pick(
        spec.norm_mode === 'sandwich' ? [postAttnNormId] : spec.norm_mode === 'post' ? [norm1Id] : spec.norm_mode === 'parallel' ? [res2Id] : [res1Id]
      ),
      tensorShape: `[1, ${S}, ${H}]`,
      attentionMatrix: attnMatrix,
      minPreset: 1,
    }
    const mlaDetails = runBlockFlowStagesForRole('attention', { spec, layerIdx: L }, baseFlowCtx) ?? []
    attnStages = [mlaMacroStage, ...mlaDetails]
  } else {
    attnStages = runBlockFlowStagesForRole('attention', { spec, layerIdx: L }, baseFlowCtx) ?? []
  }

  const [attnMacroStage, ...attnDetailStages] = attnStages
  if (spec.norm_mode === 'post') {
    if (attnMacroStage) stages.push(attnMacroStage, ...attnDetailStages)
    stages.push(norm1Stage)
  } else {
    stages.push(norm1Stage)
    if (attnMacroStage) stages.push(attnMacroStage, ...attnDetailStages)
  }

  if (spec.norm_mode === 'sandwich') {
    stages.push(buildNormFlowStage(normDetected, 'post_attn_norm', baseFlowCtx))
  }

  if (spec.norm_mode !== 'parallel') {
    stages.push(buildNormFlowStage(normDetected, 'residual_1', baseFlowCtx))
  }

  const norm2Stage = buildNormFlowStage(normDetected, 'norm_2', baseFlowCtx)
  const moeRouting = buildMoeRouting(spec, L, prompt)
  const ffnStages = runBlockFlowStagesForRole(
    'ffn',
    { spec, layerIdx: L },
    { ...baseFlowCtx, moeRouting },
  ) ?? []

  if (spec.norm_mode === 'parallel') {
    stages.push(...ffnStages)
  } else if (spec.norm_mode === 'post') {
    stages.push(...ffnStages, norm2Stage)
  } else {
    stages.push(norm2Stage, ...ffnStages)
  }

  if (spec.norm_mode === 'sandwich') {
    stages.push(buildNormFlowStage(normDetected, 'post_ffn_norm', baseFlowCtx))
  }

  stages.push(buildNormFlowStage(normDetected, 'residual_2', baseFlowCtx))

  const includeFinalNorm = (isEncoder && (ioDetected.encoderHeadType ?? 'pooler') !== 'masked_lm')
    ? resolver.has('final_norm')
    : resolver.has('final_norm') || !isEncoder
  if (includeFinalNorm) {
    stages.push(buildNormFlowStage(normDetected, 'final_norm', baseFlowCtx))
  }
  stages.push(...buildIoOutputHeadStages(ioDetected, baseFlowCtx))

  return stages
}

const STAGE_ANIMATION_KIND_MAP: Record<string, FlowAnimationKind> = {
  input_tokens: 'tokens',
  tokenizer: 'tokens',
  embed_tokens: 'embed',
  ngram_table: 'embed',
  image_input: 'patchify',
  patch_embed: 'patchify',
  cls_pos_embed: 'patchify',
  vision_global_encoder: 'patchify',
  vision_pre_norm: 'norm',
  vision_norm_1: 'norm',
  vision_norm_2: 'norm',
  vision_qk_norm: 'norm',
  vision_layerscale_1: 'norm',
  vision_layerscale_2: 'norm',
  vision_post_norm: 'norm',
  norm_1: 'norm',
  qk_norm: 'norm',
  post_attn_norm: 'norm',
  norm_2: 'norm',
  post_ffn_norm: 'norm',
  final_norm: 'norm',
  vision_qkv_proj: 'qkv',
  vision_o_proj: 'qkv',
  mla_latent_proj: 'qkv',
  mla_up_proj: 'qkv',
  qkv_proj: 'qkv',
  o_proj: 'qkv',
  vision_rope_2d: 'rope',
  rope: 'rope',
  enc_input: 'embed',
  enc_attention: 'softmax',
  enc_ffn: 'swiglu',
  vision_attention: 'softmax',
  vision_attn_scores_softmax: 'softmax',
  vision_attn_context: 'softmax',
  attention: 'softmax',
  attn_scores_softmax: 'softmax',
  attn_context: 'softmax',
  cross_attention: 'softmax',
  vision_residual_1: 'residual',
  vision_residual_2: 'residual',
  residual_1: 'residual',
  residual_2: 'residual',
  moe_router: 'moe',
  moe_experts: 'moe',
  vision_mlp: 'swiglu',
  vision_ffn_gate_up: 'swiglu',
  vision_ffn_down: 'swiglu',
  vision_ffn_fc1: 'swiglu',
  vision_ffn_fc2: 'swiglu',
  ffn_gate_up: 'swiglu',
  ffn_activation: 'swiglu',
  ffn_down: 'swiglu',
  ffn_fc1: 'swiglu',
  ffn_fc2: 'swiglu',
  projector_merger: 'merger',
  proj_spatial_merge: 'merger',
  proj_pixel_unshuffle: 'merger',
  proj_avg_pool: 'merger',
  proj_mlp: 'merger',
  proj_linear: 'merger',
  mm_fusion: 'merger',
  lm_head: 'logits',
  output_logits: 'logits',
  vision_head: 'logits',
}

function resolveAnimationKind(stage: RawFlowStage): FlowAnimationKind {
  if (stage.id === 'ffn_or_moe') {
    return stage.moeRouting ? 'moe' : 'swiglu'
  }
  return STAGE_ANIMATION_KIND_MAP[stage.id] ?? 'residual'
}

/**
 * Build a preset-filtered phase-by-phase forward-pass timeline for LLM, Vision, or VLM models.
 */
export function buildFlowTimeline(
  spec: ArchSpec,
  tree: SemanticNode | null | undefined,
  layout: DiagramLayout | null | undefined,
  options: FlowTimelineOptions
): FlowStage[] {
  const preset = options.preset ?? 2
  const prompt = resolveEffectivePrompt(options.prompt)
  const tokens = tokenizePrompt(prompt, spec)
  const L = Math.max(0, Math.min(Math.max(0, spec.num_layers - 1), options.selectedLayer || 0))
  const Lv = spec.vision
    ? Math.max(0, Math.min(Math.max(0, spec.vision.num_layers - 1), options.selectedVisionLayer || 0))
    : 0
  const ir = compileBlockGraphFromSpec(spec, { selectedLayer: L, selectedVisionLayer: Lv })
  const encoderTower = findBlockTower(ir, 'encoder')
  const decoderTower = findBlockTower(ir, 'decoder')
  const resolver = createIdResolver(tree, layout)

  let allStages: RawFlowStage[] = []

  if (ir.isStructural && spec.structural) {
    if (preset === 3 && spec.subfamilyGraph) {
      return buildComposableFlowTimeline(spec, preset)
    }
    const comps = spec.structural.root.children.length > 0 ? spec.structural.root.children : [spec.structural.root]
    allStages = comps.map((comp, idx) => ({
      id: `struct_comp_${idx}`,
      title: `${comp.name}`,
      subtitle: `${comp.opKind.toUpperCase()} · ${comp.tensorCount} SafeTensors · ${comp.params.toLocaleString()} params`,
      formula: comp.shapeSummary || comp.path || comp.name,
      role: comp.opKind === 'norm' ? 'aggregate' : comp.opKind === 'conv2d' || comp.opKind === 'conv3d' ? 'vision' : 'weights',
      targetNodeIds: [comp.id],
      edgeFlowFromIds: idx > 0 ? [comps[idx - 1].id] : [],
      edgeFlowToIds: idx < comps.length - 1 ? [comps[idx + 1].id] : [],
      tensorShape: comp.shapeSummary || `${comp.tensorCount} tensors`,
      minPreset: 1,
    }))
    return allStages.map(stage => ({ ...stage, animationKind: resolveAnimationKind(stage) }))
  }

  if (spec.subfamilyGraph) {
    const compStages = buildComposableFlowTimeline(spec, preset)
    return appendSideBranchStages(compStages, spec)
  }

  let visionStages: RawFlowStage[] = []
  let projStages: RawFlowStage[] = []
  let grid: VisionPatchGrid | null = null

  if (ir.hasVision && spec.vision) {
    grid = buildVisionPatches(spec, options.imagePreset)
    const emptyLayerFlow = {
      preset,
      stagePrefix: '',
      activeMask: 'bidirectional' as AttentionMaskKind,
      hasRope: Boolean(spec.vision.positional?.includes('rope')),
      isEncoder: ir.isEncoderDecoder,
      kvBytes: null,
      norm1Ids: [],
      res1Ids: [],
      incomingIds: [],
      postAttnNormIds: [],
      norm2Ids: [],
      res2Ids: [],
      postFfnNormIds: [],
      attnNodeId: `vision_layer_${Lv}_attention`,
      ffnNodeId: `vision_layer_${Lv}_ffn`,
    }
    visionStages =
      runBlockFlowStagesForRole(
        'vision',
        { spec, layerIdx: Lv, role: 'vision' },
        {
          ...emptyLayerFlow,
          spec,
          layerIdx: Lv,
          visionLayerIdx: Lv,
          visionGrid: grid,
          isStandalone: ir.modality === 'vision',
          resolveIds: resolver.pick,
        },
      ) ?? []

    if (ir.hasProjector && spec.projector) {
      projStages =
        runBlockFlowStagesForRole(
          'projector',
          { spec, role: 'projector' },
          {
            ...emptyLayerFlow,
            spec,
            layerIdx: L,
            visionLayerIdx: Lv,
            visionGrid: grid,
            isEncoder: ir.isEncoderDecoder,
            resolveIds: resolver.pick,
          },
        ) ?? []
    }
  }

  if (ir.modality === 'vision') {
    allStages = visionStages
  } else if (ir.isEncoderDecoder && encoderTower && decoderTower) {
    const encL = encoderTower.config?.selectedLayer ?? L
    const encHidden = encoderTower.config?.hiddenSize ?? spec.hidden_size
    const encAttnKind = encoderTower.config?.attention.kind ?? spec.attention.kind
    const decHidden = decoderTower.config?.hiddenSize ?? spec.hidden_size
    const encLabels = tokens.slice(0, 6).map(t => t.text)
    const encMatrix = buildAttentionMatrix({
      size: Math.max(2, encLabels.length),
      mask: 'bidirectional',
      seed: fnv1a32(`${spec.name}:enc:${encL}:${prompt}`),
      rowLabels: encLabels.length >= 2 ? encLabels : ['t0', 't1'],
      colLabels: encLabels.length >= 2 ? encLabels : ['t0', 't1'],
    })
    const crossCol = encLabels.length >= 2 ? encLabels.map((_, i) => `e${i}`) : ['e0', 'e1']
    const crossMatrix = buildAttentionMatrix({
      size: Math.max(2, encLabels.length),
      mask: 'cross_attention',
      seed: fnv1a32(`${spec.name}:encdec_cross:${L}:${prompt}`),
      rowLabels: encLabels.length >= 2 ? encLabels : ['t0', 't1'],
      colLabels: crossCol,
    })
    const encStages: RawFlowStage[] = [
      {
        id: 'enc_input',
        title: spec.encoder_decoder?.chronos ? 'Chronos Patch Input' : 'Encoder Source Tokens',
        subtitle: `Bidirectional encoder embeds source sequence into H=${encHidden}`,
        formula: `X_enc = E[src_ids] ∈ ℝ^{B × S_enc × ${encHidden}}`,
        role: 'input',
        targetNodeIds: resolver.pick(['enc_embed_tokens', 'enc_tokens_io']),
        edgeFlowFromIds: [],
        edgeFlowToIds: resolver.pick([`enc_layer_${encL}_norm1`, `enc_layer_${encL}_attention`]),
        tensorShape: `[1, ${Math.max(1, tokens.length)}, ${encHidden}]`,
        minPreset: 1,
      },
      {
        id: 'enc_attention',
        title: `Encoder Self-Attention (${encAttnKind}, Bidirectional)`,
        subtitle: `${encoderTower.layerCount} × bidirectional encoder blocks attend across all source positions`,
        formula: 'Attn_enc(Q, K, V) = Softmax((Q · K^T) / √d) · V (No Causal Mask)',
        role: 'aggregate',
        targetNodeIds: resolver.pick([`enc_layer_${encL}_attention`]),
        edgeFlowFromIds: resolver.pick(['enc_embed_tokens']),
        edgeFlowToIds: resolver.pick([`enc_layer_${encL}_ffn`]),
        tensorShape: `[1, ${Math.max(1, tokens.length)}, ${encHidden}]`,
        attentionMatrix: encMatrix,
        minPreset: 1,
      },
      {
        id: 'enc_ffn',
        title: 'Encoder Feed-Forward & Memory',
        subtitle: `Produces contextualized encoder memory H_enc [S_enc, ${encHidden}]`,
        formula: `H_enc = EncNorm(EncStack(X_enc))`,
        role: 'weights',
        targetNodeIds: resolver.pick([`enc_layer_${encL}_ffn`, 'enc_final_norm']),
        edgeFlowFromIds: resolver.pick([`enc_layer_${encL}_attention`]),
        edgeFlowToIds: resolver.pick([`layer_${L}_cross_attention`]),
        tensorShape: `[1, ${Math.max(1, tokens.length)}, ${encHidden}]`,
        minPreset: 1,
      },
      {
        id: 'cross_attention',
        title: `Decoder Cross-Attention (${decoderTower.layerCount} layers)`,
        subtitle: 'Each decoder layer queries full encoder memory H_enc for conditioning',
        formula: 'CrossAttn(Q_dec, K_enc, V_enc) = Softmax((Q_dec · K_enc^T) / √d) · V_enc',
        role: 'adapter',
        targetNodeIds: resolver.pick([`layer_${L}_cross_attention`], [`layer_${L}_attention`]),
        edgeFlowFromIds: resolver.pick(['enc_final_norm', `enc_layer_${encL}_ffn`]),
        edgeFlowToIds: resolver.pick([`layer_${L}_ffn`]),
        tensorShape: `[1, ${Math.max(1, tokens.length)}, ${decHidden}]`,
        attentionMatrix: crossMatrix,
        minPreset: 1,
      },
    ]
    const textInputStages = buildTextStreamInputStages({
      spec,
      tokens,
      prompt,
      resolver,
      afterEmbedTargets: resolver.pick([`layer_${L}_norm1`, `layer_${L}_attention`]),
    })
    const decoderStages = buildDecoderLayerAndHeadStages({
      spec,
      tokens,
      prompt,
      L,
      seqLen: Math.max(1, tokens.length),
      incomingNodeIds: resolver.pick(['embed_tokens']),
      isVlmPrefixBidir: false,
      prefixLen: 0,
      resolver,
    })
    allStages = [...visionStages, ...projStages, ...encStages, ...textInputStages, ...decoderStages]
  } else if (ir.modality === 'vlm' && spec.fusion && grid) {
    const isCrossAttn = spec.fusion.strategy === 'cross_attention'
    const textAfterEmbed = isCrossAttn
      ? resolver.pick([`layer_${L}_norm1`])
      : resolver.pick(['mm_fusion'])
    const textInputStages = buildTextStreamInputStages({
      spec,
      tokens,
      prompt,
      resolver,
      afterEmbedTargets: textAfterEmbed,
    })

    const projDetected = projectorBlock.detect({ spec, role: 'projector' })
    const fusionStages: RawFlowStage[] = projDetected
      ? buildVlmFusionFlowStages(projDetected, {
          spec,
          layerIdx: L,
          visionLayerIdx: Lv,
          visionGrid: grid,
          tokens: tokens.map(t => t.text),
          prompt,
          isCrossAttnFusion: isCrossAttn,
          preset,
          stagePrefix: '',
          activeMask: isCrossAttn ? 'cross_attention' : 'bidirectional',
          hasRope: Boolean(spec.rope_theta),
          isEncoder: false,
          kvBytes: null,
          norm1Ids: resolver.pick([`layer_${L}_norm1`]),
          res1Ids: resolver.pick([`layer_${L}_res1`]),
          incomingIds: resolver.pick(['vision_projector', 'embed_tokens']),
          postAttnNormIds: [],
          norm2Ids: resolver.pick([`layer_${L}_norm2`]),
          res2Ids: resolver.pick([`layer_${L}_res2`]),
          postFfnNormIds: [],
          attnNodeId: `layer_${L}_attention`,
          ffnNodeId: `layer_${L}_ffn`,
          resolveIds: resolver.pick,
        })
      : []

    const totalSeqLen = isCrossAttn ? Math.max(1, tokens.length) : grid.mergedTokens + tokens.length
    const prefixLen = Math.min(6, Math.max(2, Math.floor(Math.min(10, totalSeqLen) / 2)))
    const decoderStages = buildDecoderLayerAndHeadStages({
      spec,
      tokens,
      prompt,
      L,
      seqLen: totalSeqLen,
      incomingNodeIds: isCrossAttn ? resolver.pick(['embed_tokens', 'vision_projector']) : resolver.pick(['mm_fusion']),
      isVlmPrefixBidir: Boolean(spec.fusion.image_token_bidirectional),
      prefixLen,
      resolver,
    })

    allStages = [...visionStages, ...projStages, ...textInputStages, ...fusionStages, ...decoderStages]
  } else {
    const textInputStages = buildTextStreamInputStages({
      spec,
      tokens,
      prompt,
      resolver,
      afterEmbedTargets: resolver.pick([`layer_${L}_norm1`, `layer_${L}_attention`]),
    })
    const decoderStages = buildDecoderLayerAndHeadStages({
      spec,
      tokens,
      prompt,
      L,
      seqLen: Math.max(1, tokens.length),
      incomingNodeIds: resolver.pick(['embed_tokens']),
      isVlmPrefixBidir: false,
      prefixLen: 0,
      resolver,
    })
    allStages = [...textInputStages, ...decoderStages]
  }

  allStages = insertLayerStackStages(allStages, spec, L, Lv, resolver)

  const finalStages = allStages
    .filter(stage => stage.minPreset <= preset)
    .map(stage => ({
      ...stage,
      animationKind: resolveAnimationKind(stage),
    }))
  return appendSideBranchStages(finalStages, spec)
}

function appendSideBranchStages(stages: FlowStage[], spec: ArchSpec): FlowStage[] {
  const branches = spec.side_branches
  if (!branches || branches.length === 0) return stages
  const out = [...stages]
  for (const br of branches) {
    const id = `branch_${br.id}`
    if (out.some(s => s.id === id)) continue
    out.push({
      id,
      title: br.label,
      subtitle: br.sublabel ?? br.narration ?? `Declarative side branch (${br.attachTo})`,
      formula: `${br.badge ?? br.id}(H_${br.attachTo})`,
      role: 'adapter',
      animationKind: 'merger',
      targetNodeIds: [id],
      edgeFlowFromIds: br.attachTo === 'stem' ? ['embed_tokens'] : ['final_norm'],
      edgeFlowToIds: [],
      tensorShape: `[1, S, ${spec.hidden_size || 768}]`,
      minPreset: 1,
    })
  }
  return out
}

/**
 * The opened layer is animated op by op; every other layer has the same structure with its own
 * weights. Without explicit steps for them the tour would jump from layer L straight to the output,
 * so insert one step for the layers before L and one for the layers after it (text and vision).
 */
function insertLayerStackStages(
  stages: RawFlowStage[],
  spec: ArchSpec,
  L: number,
  Lv: number,
  resolver: IdResolver,
): RawFlowStage[] {
  const out = [...stages]
  const add = (opts: {
    prefix: '' | 'vision_' | 'enc_'
    count: number
    selected: number
    container: string
    firstIds: string[]
    lastId: string
    width: number
    word: string
  }) => {
    const { prefix, count, selected, container, firstIds, lastId, width, word } = opts
    if (count <= 1) return
    const ref = out.find(s => s.id === lastId)
    const shape = ref?.tensorShape ?? `[1, S, ${width}]`
    const dwellFor = (n: number) => Math.max(1.4, Math.min(5.5, 1.0 + n * 0.14))
    const firstIdx = out.findIndex(s => firstIds.includes(s.id))
    const stack = (from: number, to: number, where: 'before' | 'after'): RawFlowStage => {
      const n = to - from + 1
      return {
        id: `${prefix}layer_stack_${where}`,
        title: n === 1 ? `${word} ${from}` : `${word}s ${from}-${to}`,
        subtitle: `${n} ${n === 1 ? word.toLowerCase() : `${word.toLowerCase()}s`} with the same structure as ${word.toLowerCase()} ${selected}, each with its own weights ${shape}`,
        formula: n === 1 ? `x_${to + 1} = Block_${from}(x_${from})` : `x_{l+1} = Block_l(x_l),  l = ${from}..${to}`,
        role: prefix === 'vision_' ? 'vision' : prefix === 'enc_' ? 'aggregate' : 'activation',
        targetNodeIds: resolver.pick([container], ref?.targetNodeIds ?? []),
        edgeFlowFromIds: [],
        edgeFlowToIds: [],
        tensorShape: shape,
        minPreset: 1,
        dwell: dwellFor(n),
        layerRange: [from, to],
      }
    }
    if (selected > 0 && firstIdx >= 0) out.splice(firstIdx, 0, stack(0, selected - 1, 'before'))
    const lastIdx = out.findIndex(s => s.id === lastId)
    if (selected < count - 1 && lastIdx >= 0) out.splice(lastIdx + 1, 0, stack(selected + 1, count - 1, 'after'))
  }
  if (spec.vision && spec.modality !== 'llm') {
    add({
      prefix: 'vision_',
      count: spec.vision.num_layers,
      selected: Lv,
      container: 'vision_layers_container',
      firstIds: ['vision_norm_1', 'vision_attention'],
      lastId: 'vision_residual_2',
      width: spec.vision.hidden_size,
      word: 'Vision layer',
    })
  }
  if (spec.modality === 'encoder_decoder' && spec.encoder_decoder) {
    const ed = spec.encoder_decoder
    add({
      prefix: 'enc_',
      count: ed.encoder_layers,
      selected: Math.min(L, Math.max(0, ed.encoder_layers - 1)),
      container: 'enc_layers_container',
      firstIds: ['enc_attention'],
      lastId: 'enc_ffn',
      width: ed.encoder_hidden_size,
      word: 'Encoder layer',
    })
  }
  if (spec.modality !== 'vision') {
    const decCount = spec.modality === 'encoder_decoder' && spec.encoder_decoder
      ? spec.encoder_decoder.decoder_layers
      : spec.num_layers
    add({
      prefix: '',
      count: decCount,
      selected: Math.min(L, Math.max(0, decCount - 1)),
      container: 'layers_container',
      firstIds: ['ngram_table', 'norm_1', 'attention'],
      lastId: 'residual_2',
      width: spec.hidden_size,
      word: spec.modality === 'encoder_decoder' ? 'Decoder layer' : 'Layer',
    })
  }
  return out
}

function candidateStageIdsForNode(nodeId: string): string[] {
  if (nodeId === 'tokens_io') return ['input_tokens', 'tokenizer']
  if (nodeId === 'embed_tokens' || nodeId === 'pos_embedding') return ['embed_tokens']
  if (nodeId === 'image_input') return ['image_input']
  if (nodeId === 'vision_patch_embed') return ['patch_embed']
  if (nodeId === 'vision_cls_reg' || nodeId === 'vision_pos_embed') return ['cls_pos_embed', 'patch_embed']
  if (nodeId === 'vision_pre_norm') return ['vision_pre_norm', 'vision_norm_1', 'vision_attention']
  if (nodeId === 'vision_layers_container') return ['vision_attention']
  if (nodeId === 'vision_global_layers_container') return ['vision_global_encoder', 'vision_post_norm']
  if (nodeId === 'vision_post_norm') return ['vision_post_norm', 'projector_merger', 'vision_head']
  if (nodeId === 'vision_head') return ['vision_head']
  if (nodeId === 'vision_projector' || nodeId.startsWith('proj_')) {
    if (nodeId === 'proj_spatial_merge') return ['proj_spatial_merge', 'projector_merger']
    if (nodeId === 'proj_pixel_unshuffle') return ['proj_pixel_unshuffle', 'projector_merger']
    if (nodeId === 'proj_avg_pool') return ['proj_avg_pool', 'projector_merger']
    if (nodeId === 'proj_fc1' || nodeId === 'proj_act' || nodeId === 'proj_fc2') return ['proj_mlp', 'projector_merger']
    if (nodeId === 'proj_linear') return ['proj_linear', 'projector_merger']
    return ['projector_merger', 'proj_spatial_merge', 'proj_mlp', 'proj_linear']
  }
  if (nodeId === 'mm_fusion') return ['mm_fusion']
  if (nodeId === 'layers_container') return ['attention', 'norm_1']
  if (nodeId === 'final_norm') return ['final_norm']
  if (nodeId === 'lm_head') return ['lm_head', 'output_logits']

  if (nodeId.startsWith('vision_layer_')) {
    if (nodeId.endsWith('_norm1') || nodeId.endsWith('_ls1')) return ['vision_norm_1', 'vision_attention']
    if (nodeId.endsWith('_qkv_fused') || nodeId.endsWith('_q_proj') || nodeId.endsWith('_k_proj') || nodeId.endsWith('_v_proj')) {
      return ['vision_qkv_proj', 'vision_attention']
    }
    if (nodeId.endsWith('_qk_norm')) return ['vision_qk_norm', 'vision_attention']
    if (nodeId.endsWith('_rope_2d')) return ['vision_rope_2d', 'vision_attention']
    if (nodeId.endsWith('_scores') || nodeId.endsWith('_softmax_bidir')) return ['vision_attn_scores_softmax', 'vision_attention']
    if (nodeId.endsWith('_ctx')) return ['vision_attn_context', 'vision_attention']
    if (nodeId.endsWith('_o_proj')) return ['vision_o_proj', 'vision_attention']
    if (nodeId.endsWith('_attention')) return ['vision_attention']
    if (nodeId.endsWith('_res1')) return ['vision_residual_1', 'vision_attention']
    if (nodeId.endsWith('_norm2') || nodeId.endsWith('_ls2')) return ['vision_norm_2', 'vision_mlp', 'vision_attention']
    if (nodeId.endsWith('_gate_proj') || nodeId.endsWith('_up_proj')) return ['vision_ffn_gate_up', 'vision_mlp', 'vision_attention']
    if (nodeId.endsWith('_down_proj')) return ['vision_ffn_down', 'vision_mlp', 'vision_attention']
    if (nodeId.endsWith('_fc1') || nodeId.endsWith('_act')) return ['vision_ffn_fc1', 'vision_mlp', 'vision_attention']
    if (nodeId.endsWith('_fc2')) return ['vision_ffn_fc2', 'vision_mlp', 'vision_attention']
    if (nodeId.endsWith('_hadamard') || nodeId.endsWith('_ffn')) return ['vision_mlp', 'vision_attention']
    if (nodeId.endsWith('_res2')) return ['vision_residual_2', 'vision_mlp', 'vision_attention']
    return ['vision_attention', 'vision_mlp']
  }

  if (nodeId.startsWith('layer_')) {
    if (nodeId.endsWith('_ngram_table')) return ['ngram_table']
    if (nodeId.endsWith('_ple_update')) return ['ple_update']
    if (nodeId.endsWith('_norm1')) return ['norm_1']
    if (nodeId.endsWith('_post_attn_norm')) return ['post_attn_norm', 'residual_1']
    if (nodeId.endsWith('_res1')) return ['residual_1']
    if (nodeId.endsWith('_norm2')) return ['norm_2']
    if (nodeId.endsWith('_post_ffn_norm')) return ['post_ffn_norm', 'residual_2']
    if (nodeId.endsWith('_res2')) return ['residual_2']
    if (nodeId.includes('_cross_')) {
      if (nodeId.endsWith('_cross_q_proj') || nodeId.endsWith('_cross_k_proj') || nodeId.endsWith('_cross_v_proj')) {
        return ['qkv_proj', 'cross_attention', 'attention']
      }
      if (nodeId.endsWith('_cross_qk_norm')) return ['qk_norm', 'cross_attention', 'attention']
      if (nodeId.endsWith('_cross_scores') || nodeId.endsWith('_cross_softmax')) {
        return ['attn_scores_softmax', 'cross_attention', 'attention']
      }
      if (nodeId.endsWith('_cross_ctx')) return ['attn_context', 'cross_attention', 'attention']
      if (nodeId.endsWith('_cross_o_proj') || nodeId.endsWith('_cross_gate')) {
        return ['o_proj', 'cross_attention', 'attention']
      }
      return ['cross_attention', 'attention']
    }
    const deltaStep = nodeId.match(/_(delta_(?:qkv|conv|state|gate))$/)
    if (deltaStep) return [deltaStep[1], 'attention']
    if (nodeId.endsWith('_qa') || nodeId.endsWith('_qa_norm') || nodeId.endsWith('_kva') || nodeId.endsWith('_kva_norm')) {
      return ['mla_latent_proj', 'attention']
    }
    if (nodeId.endsWith('_qb') || nodeId.endsWith('_kvb')) return ['mla_up_proj', 'attention']
    if (nodeId.endsWith('_decoupled_rope') || nodeId.endsWith('_rope')) return ['rope', 'attention']
    if (nodeId.endsWith('_qkv_proj') || nodeId.endsWith('_q_proj') || nodeId.endsWith('_k_proj') || nodeId.endsWith('_v_proj')) {
      return ['qkv_proj', 'attention']
    }
    if (nodeId.endsWith('_qk_norm')) return ['qk_norm', 'attention']
    if (nodeId.endsWith('_attn_scores') || nodeId.endsWith('_softmax')) return ['attn_scores_softmax', 'attention']
    if (nodeId.endsWith('_attn_ctx')) return ['attn_context', 'attention']
    if (nodeId.endsWith('_o_proj')) return ['o_proj', 'attention']
    if (nodeId.endsWith('_attention')) return ['attention']
    if (nodeId.endsWith('_router')) return ['moe_router', 'ffn_or_moe']
    if (nodeId.endsWith('_routed_experts') || nodeId.endsWith('_shared_experts')) return ['moe_experts', 'ffn_or_moe']
    if (nodeId.endsWith('_gate_proj') || nodeId.endsWith('_up_proj') || nodeId.endsWith('_gate_up_fused')) {
      return ['ffn_gate_up', 'ffn_or_moe']
    }
    if (nodeId.endsWith('_fc1')) return ['ffn_fc1', 'ffn_or_moe']
    if (nodeId.endsWith('_act') || nodeId.endsWith('_hadamard')) return ['ffn_activation', 'ffn_or_moe']
    if (nodeId.endsWith('_down_proj')) return ['ffn_down', 'ffn_or_moe']
    if (nodeId.endsWith('_fc2')) return ['ffn_fc2', 'ffn_or_moe']
    if (nodeId.endsWith('_ffn') || nodeId.endsWith('_moe')) return ['ffn_or_moe']
  }

  return []
}

/**
 * Find the matching FlowStage index for a SemanticNode / Inspector walkthrough ID.
 */
export function findFlowStageIndexForNode(timeline: FlowStage[], nodeId: string | null): number {
  if (!nodeId || timeline.length === 0) return -1

  const exactIdx = timeline.findIndex(stage => stage.targetNodeIds.includes(nodeId))
  if (exactIdx >= 0) return exactIdx

  if (nodeId.includes('__mod_')) {
    const parentId = nodeId.split('__mod_')[0]
    const parentIdx = timeline.findIndex(stage => stage.targetNodeIds.includes(parentId))
    if (parentIdx >= 0) return parentIdx
  }

  const candidates = candidateStageIdsForNode(nodeId)
  for (const stageId of candidates) {
    const idx = timeline.findIndex(stage => stage.id === stageId)
    if (idx >= 0) return idx
  }

  return -1
}
