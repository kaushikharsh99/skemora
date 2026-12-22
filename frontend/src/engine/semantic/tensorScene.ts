import { SVG, escapeHtml } from '../render/svg'
import { textWidth } from '../render/widths'
import { type ArchSpec, type ModelModality } from '../spec'
import type {
  DetailPreset,
  DiagramLayout,
  LayoutedNode,
  WorkspaceState,
} from './types'

export interface DiagramCamera {
  yaw: number
  pitch: number
}

export type TensorRole = 'weights' | 'activation' | 'aggregate' | 'vision' | 'adapter'

export type MaskMode =
  | 'causal'
  | 'sliding_window'
  | 'bidirectional'
  | 'windowed_vision'
  | 'prefix_bidirectional'
  | 'cross_attention'

export interface TensorSceneOptions {
  highlightedId?: string | null
  spec?: ArchSpec | null
  state?: WorkspaceState | null
}

export interface TensorVolumeBlockSpec {
  nodeId: string
  label: string
  role: TensorRole
  center: [number, number, number]
  width: number
  height: number
  depth: number
  small: boolean
  dimLabels: { x?: string; y?: string; z?: string }
  headFanout?: { slices: number; label: string; grouped?: boolean }
  moeFanout?: { total: number; active: number; shared: number }
  maskMode?: MaskMode
  isNormStrip?: boolean
}

export interface TensorSceneSpec {
  preset: DetailPreset
  modality: ModelModality
  maskMode: MaskMode
  blocks: TensorVolumeBlockSpec[]
  totalNodes: number
}

type Point = [number, number, number]
type Projected = { x: number; y: number; depth: number }

const ROLE_COLORS: Record<TensorRole, [string, string, string]> = {
  weights: ['#a4bda0', '#1d5bd6', '#143d91'],
  activation: ['#9accc0', '#0b7285', '#074c59'],
  aggregate: ['#ead1a1', '#b45309', '#7a3806'],
  vision: ['#b3bdd4', '#6d28d9', '#491a94'],
  adapter: ['#ddb5a8', '#be123c', '#830c29'],
}

const WEIGHT_KINDS = new Set([
  'embedding',
  'lm_head',
  'q_proj',
  'k_proj',
  'v_proj',
  'qkv_fused',
  'o_proj',
  'gate_proj',
  'up_proj',
  'gate_up_fused',
  'down_proj',
  'fc1',
  'fc2',
  'moe_expert',
  'moe_shared',
  'vision_q_proj',
  'vision_k_proj',
  'vision_v_proj',
  'vision_o_proj',
  'vision_qkv_fused',
  'vision_fc1',
  'vision_fc2',
  'vision_gate_proj',
  'vision_up_proj',
  'vision_down_proj',
  'vision_head',
  'cross_q_proj',
  'cross_k_proj',
  'cross_v_proj',
  'cross_o_proj',
])

const ACTIVATION_KINDS = new Set([
  'sample_input',
  'tokenized_text',
  'tokens_io',
  'image_input',
  'attn_context',
  'output_logits',
  'attention',
  'ffn',
  'moe',
  'mla_latent',
  'act_op',
  'hadamard_op',
  'residual_add_1',
  'residual_add_2',
  'vision_attention',
  'vision_ffn',
  'cross_attention',
])

const AGGREGATE_KINDS = new Set([
  'norm_1',
  'norm_2',
  'post_attn_norm',
  'post_ffn_norm',
  'final_norm',
  'q_norm',
  'k_norm',
  'qk_norm',
  'mla_norm',
  'softmax_op',
  'softmax_bidir_op',
  'attn_scores',
  'moe_router',
  'moe_expert_group',
  'vision_pre_norm',
  'vision_norm_1',
  'vision_norm_2',
  'vision_post_norm',
  'vision_q_norm',
  'vision_k_norm',
  'vision_layerscale',
  'cross_gate',
])

const ADAPTER_KINDS = new Set([
  'projector',
  'spatial_merge',
  'pixel_unshuffle',
  'avg_pool_2d',
  'mm_fusion',
])

const VISION_KINDS = new Set([
  'patch_embed',
  'vision_cls_reg',
  'vision_pos_embed',
  'pos_embedding',
  'rope_op',
  'rope_2d_op',
  'mrope_op',
  'decoupled_rope',
])

const SMALL_VECTOR_KINDS = new Set([
  'residual_add_1',
  'residual_add_2',
  'q_norm',
  'k_norm',
  'qk_norm',
  'mla_norm',
  'vision_layerscale',
  'cross_gate',
  'vision_cls_reg',
  'vision_q_norm',
  'vision_k_norm',
])

const NORM_STRIP_KINDS = new Set([
  'norm_1',
  'norm_2',
  'post_attn_norm',
  'post_ffn_norm',
  'final_norm',
  'vision_pre_norm',
  'vision_norm_1',
  'vision_norm_2',
  'vision_post_norm',
  'mla_norm',
])

function dimScale(
  value: number | null | undefined,
  minPx: number,
  maxPx: number,
  refMin = 64,
  refMax = 131072,
): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) return minPx
  const lo = Math.log2(Math.max(2, refMin))
  const hi = Math.log2(Math.max(4, refMax))
  const t = Math.min(1, Math.max(0, (Math.log2(Math.max(2, value)) - lo) / (hi - lo)))
  return minPx + t * (maxPx - minPx)
}

function parseNumericDim(val: unknown): number | null {
  if (typeof val === 'number' && Number.isFinite(val) && val > 0) return val
  if (typeof val === 'string') {
    const cleaned = val.replace(/,/g, '').trim()
    if (/^\d+(\.\d+)?$/.test(cleaned)) {
      const n = Number(cleaned)
      return Number.isFinite(n) && n > 0 ? n : null
    }
  }
  return null
}

function classifyRole(node: LayoutedNode): TensorRole {
  const kind: string = node.kind
  if (ADAPTER_KINDS.has(kind) || node.component === 'projector') return 'adapter'
  if (AGGREGATE_KINDS.has(kind)) return 'aggregate'
  if (VISION_KINDS.has(kind)) return 'vision'
  if (kind.startsWith('vision_') && !WEIGHT_KINDS.has(kind) && !ACTIVATION_KINDS.has(kind)) {
    return 'vision'
  }
  if (WEIGHT_KINDS.has(kind) || kind.endsWith('_proj')) return 'weights'
  if (node.tensors?.length && !ACTIVATION_KINDS.has(kind)) return 'weights'
  if (ACTIVATION_KINDS.has(kind)) return 'activation'
  return 'aggregate'
}

export function inferPresetFromLayout(layout: DiagramLayout, state?: WorkspaceState | null): DetailPreset {
  if (state?.preset === 1 || state?.preset === 2 || state?.preset === 3) return state.preset
  if (layout.internalEdges && layout.internalEdges.length > 0) return 3
  if (layout.magnifiedInsets && layout.magnifiedInsets.length > 0) return 2
  return 1
}

export function resolveMaskMode(
  spec: ArchSpec | null | undefined,
  node?: Pick<LayoutedNode, 'kind' | 'is_causal' | 'component'> | null,
  state?: WorkspaceState | null,
): MaskMode {
  const kind = String(node?.kind ?? '')
  if (kind.startsWith('cross_') || (node as { id?: string } | null)?.id?.includes('cross_')) return 'cross_attention'
  if (
    node?.is_causal === false ||
    kind === 'softmax_bidir_op' ||
    kind.startsWith('vision_') ||
    node?.component === 'vision' ||
    spec?.modality === 'vision'
  ) {
    if (spec?.vision?.attention?.attention_mode === 'windowed_plus_full') {
      const vLayer = state?.selectedVisionLayer ?? 0
      const fullLayers = spec.vision.attention.fullatt_block_indexes ?? []
      return fullLayers.includes(vLayer) ? 'bidirectional' : 'windowed_vision'
    }
    return 'bidirectional'
  }
  if (spec?.modality === 'encoder_only') {
    if (spec.attention?.sliding_window) {
      const layer = state?.selectedLayer ?? 0
      const lt = spec.layer_types?.[layer]
      if (!lt || lt === 'sliding_attention') return 'windowed_vision'
    }
    return 'bidirectional'
  }
  if (spec?.modality === 'vlm' && spec.fusion?.image_token_bidirectional) {
    return 'prefix_bidirectional'
  }
  if (spec?.attention?.sliding_window) {
    const layer = state?.selectedLayer ?? 0
    const lt = spec.layer_types?.[layer]
    if (!lt || lt === 'sliding_attention') return 'sliding_window'
  }
  return 'causal'
}

export function visibleTensorNodes(layout: DiagramLayout): LayoutedNode[] {
  const inFlowOrder = (nodes: LayoutedNode[]) => nodes.slice().sort((a, b) => b.y - a.y || a.x - b.x)
  const seen = new Set<string>()
  const result: LayoutedNode[] = []
  const pushUnique = (node: LayoutedNode) => {
    if (!seen.has(node.id)) {
      seen.add(node.id)
      result.push(node)
    }
  }
  for (const node of inFlowOrder(layout.rootNodes)) {
    const hasContainer = Boolean(
      layout.repeatedBlockContainer ||
      layout.encoderRepeatedBlockContainer ||
      layout.visionRepeatedBlockContainer,
    )
    if (node.children?.length && !hasContainer) {
      for (const child of inFlowOrder(node.children)) pushUnique(child)
      continue
    }
    const inset = layout.magnifiedInsets?.find(candidate => candidate.sourceNodeId === node.id)
    if (inset) {
      pushUnique(node)
      for (const child of inFlowOrder(inset.children)) pushUnique(child)
    } else {
      pushUnique(node)
    }
  }
  return result
}

function fmtDimTag(n: number | null | undefined, prefix: string): string | undefined {
  if (typeof n !== 'number' || !Number.isFinite(n) || n <= 0) return undefined
  return `${prefix}=${n >= 1000 ? n.toLocaleString() : n}`
}

function computeBlockSpec(
  node: LayoutedNode,
  layoutHeight: number,
  preset: DetailPreset,
  spec?: ArchSpec | null,
  state?: WorkspaceState | null,
): TensorVolumeBlockSpec {
  const kind: string = node.kind
  const role = classifyRole(node)
  const isVisionNode = node.component === 'vision' || kind.startsWith('vision_') || kind === 'patch_embed' || kind === 'image_input'
  const H = isVisionNode ? (spec?.vision?.hidden_size ?? spec?.hidden_size ?? 1024) : (spec?.hidden_size ?? 1024)
  const I = isVisionNode ? (spec?.vision?.intermediate_size ?? H * 4) : (spec?.intermediate_size ?? H * 4)
  const Hq = isVisionNode ? (spec?.vision?.attention?.num_heads ?? 16) : (spec?.attention?.num_heads ?? 16)
  const Hkv = isVisionNode ? (spec?.vision?.attention?.num_kv_heads ?? Hq) : (spec?.attention?.num_kv_heads ?? Hq)
  const headDim = isVisionNode
    ? (spec?.vision?.attention?.head_dim ?? Math.floor(H / Math.max(1, Hq)))
    : (spec?.attention?.head_dim ?? Math.floor(H / Math.max(1, Hq)))
  const V = spec?.vocab_size ?? null

  const firstValidTensor = node.tensors?.find(t => Array.isArray(t.shape) && t.shape.length >= 2 && !/(?:scale|amax)$/i.test(t.name)) ?? node.tensors?.[0]
  const tensorShape = firstValidTensor?.shape
  const outDim =
    (tensorShape && tensorShape.length >= 2 ? tensorShape[0] : null) ??
    parseNumericDim(node.out_dim)
  const inDim =
    (tensorShape && tensorShape.length >= 2 ? tensorShape[tensorShape.length - 1] : null) ??
    parseNumericDim(node.in_dim)

  const residual = kind.startsWith('residual_add')
  const small = SMALL_VECTOR_KINDS.has(kind)

  let width = Math.max(64, Math.min(240, node.width * 0.72))
  let height = Math.max(28, Math.min(82, node.height * 0.65))
  let depth = role === 'weights' ? 86 : role === 'activation' ? 66 : role === 'vision' ? 76 : role === 'adapter' ? 74 : 46

  const dimLabels: { x?: string; y?: string; z?: string } = {}
  let headFanout: TensorVolumeBlockSpec['headFanout']
  let moeFanout: TensorVolumeBlockSpec['moeFanout']
  let maskMode: MaskMode | undefined

  if (residual) {
    width = 28
    height = 22
    depth = 28
    dimLabels.x = fmtDimTag(H, 'H')
  } else if (kind === 'embedding' || kind === 'lm_head') {
    const tensorVocab = tensorShape && tensorShape.length >= 2 ? tensorShape[0] : null
    const nodeVocab = kind === 'embedding' ? parseNumericDim(node.in_dim) : parseNumericDim(node.out_dim)
    const vocab = tensorVocab ?? nodeVocab ?? V
    width = dimScale(vocab ?? 32000, 165, 290, 1000, 260000)
    height = dimScale(H, 42, 64, 128, 8192)
    depth = dimScale(H, 74, 140, 128, 8192)
    dimLabels.x = vocab ? fmtDimTag(vocab, 'V') : 'V=?'
    dimLabels.z = fmtDimTag(H, 'H')
  } else if (kind === 'patch_embed' || kind === 'image_input') {
    const numPatches = spec?.vision?.num_patches ?? 256
    width = dimScale(numPatches, 128, 220, 16, 4096)
    height = dimScale(H, 48, 76, 128, 4096)
    depth = dimScale(numPatches, 64, 124, 16, 4096)
    dimLabels.x = spec?.vision?.patch_size ? `P=${spec.vision.patch_size}${spec.vision.patch_width ? `×${spec.vision.patch_width}` : ''}` : 'Patches'
    dimLabels.z = fmtDimTag(H, 'D_v')
  } else if (kind === 'q_proj' || kind === 'vision_q_proj' || kind === 'cross_q_proj') {
    const qDim = outDim ?? Hq * headDim
    width = dimScale(qDim, 94, 200, 128, 16384)
    height = dimScale(H, 34, 54, 128, 8192)
    depth = dimScale(Hq, 68, 134, 1, 128)
    dimLabels.x = fmtDimTag(qDim, 'Q_dim')
    dimLabels.z = fmtDimTag(Hq, 'H_q')
    if (preset >= 2) {
      headFanout = { slices: Math.min(8, Math.max(1, Hq)), label: `${Hq} Q heads` }
    }
  } else if (
    kind === 'k_proj' ||
    kind === 'v_proj' ||
    kind === 'vision_k_proj' ||
    kind === 'vision_v_proj' ||
    kind === 'cross_k_proj' ||
    kind === 'cross_v_proj'
  ) {
    const kvDim = outDim ?? Hkv * headDim
    width = dimScale(kvDim, 48, 200, 128, 16384)
    height = dimScale(H, 34, 54, 128, 8192)
    depth = dimScale(Hkv, 34, 134, 1, 128)
    dimLabels.x = fmtDimTag(kvDim, 'KV_dim')
    dimLabels.z = fmtDimTag(Hkv, 'H_kv')
    if (preset >= 2) {
      const qSlices = Math.min(8, Math.max(1, Hq))
      const kvSlices = Math.max(1, Math.round((qSlices * Hkv) / Math.max(1, Hq)))
      headFanout = {
        slices: kvSlices,
        label: Hkv < Hq ? `${Hkv} KV groups (${Math.round(Hq / Hkv)}:1 GQA)` : `${Hkv} heads`,
        grouped: Hkv < Hq,
      }
    }
  } else if (kind === 'qkv_fused' || kind === 'vision_qkv_fused') {
    const fusedDim = outDim ?? (Hq + 2 * Hkv) * headDim
    width = dimScale(fusedDim, 130, 235, 256, 32768)
    height = dimScale(H, 38, 58, 128, 8192)
    depth = dimScale(Hq, 66, 124, 1, 128)
    dimLabels.x = fmtDimTag(fusedDim, 'QKV')
    dimLabels.z = fmtDimTag(Hq, 'H')
  } else if (kind === 'o_proj' || kind === 'vision_o_proj' || kind === 'cross_o_proj') {
    const oIn = inDim ?? Hq * headDim
    width = dimScale(H, 100, 205, 128, 8192)
    height = dimScale(oIn, 34, 54, 128, 16384)
    depth = dimScale(H, 58, 114, 128, 8192)
    dimLabels.x = fmtDimTag(H, 'H')
    dimLabels.y = fmtDimTag(oIn, 'in')
  } else if (kind === 'q_a_proj' || kind === 'kv_a_proj' || kind === 'mla_latent') {
    const rank = outDim ?? spec?.attention?.mla?.kv_lora_rank ?? 512
    width = dimScale(rank, 54, 130, 64, 4096)
    height = dimScale(H, 32, 48, 128, 8192)
    depth = dimScale(rank, 44, 88, 64, 4096)
    dimLabels.x = fmtDimTag(rank, 'rank')
  } else if (kind === 'q_b_proj' || kind === 'kv_b_proj') {
    const rank = inDim ?? spec?.attention?.mla?.kv_lora_rank ?? 512
    const projOut = outDim ?? Hq * headDim
    width = dimScale(projOut, 108, 210, 128, 24576)
    height = dimScale(rank, 34, 52, 64, 4096)
    depth = dimScale(Hq, 60, 116, 1, 128)
    dimLabels.x = fmtDimTag(projOut, 'out')
    dimLabels.z = fmtDimTag(Hq, 'H')
  } else if (
    kind === 'gate_proj' ||
    kind === 'up_proj' ||
    kind === 'gate_up_fused' ||
    kind === 'down_proj' ||
    kind === 'fc1' ||
    kind === 'fc2' ||
    kind === 'vision_fc1' ||
    kind === 'vision_fc2' ||
    kind === 'vision_gate_proj' ||
    kind === 'vision_up_proj' ||
    kind === 'vision_down_proj' ||
    kind === 'ffn' ||
    kind === 'vision_ffn'
  ) {
    const wide = kind === 'down_proj' || kind === 'fc2' || kind === 'vision_fc2' || kind === 'vision_down_proj' ? (inDim ?? I) : (outDim ?? I)
    width = dimScale(wide, 124, 245, 256, 32768)
    height = dimScale(H, 38, 60, 128, 8192)
    depth = dimScale(H, 58, 114, 128, 8192)
    dimLabels.x = fmtDimTag(wide, 'I')
    dimLabels.z = fmtDimTag(H, 'H')
  } else if (kind === 'moe' || kind === 'moe_expert_group' || kind === 'moe_expert' || kind === 'moe_shared') {
    const moeI = spec?.moe?.moe_intermediate_size ?? I
    const numExp = spec?.moe?.num_experts ?? 8
    const activeExp = spec?.moe?.experts_per_tok ?? 2
    const sharedExp = spec?.moe?.shared_experts ?? 0
    width = dimScale(moeI, 120, 225, 256, 32768)
    height = dimScale(H, 42, 66, 128, 8192)
    depth = dimScale(numExp, 68, 138, 2, 256)
    dimLabels.x = fmtDimTag(moeI, 'I_exp')
    dimLabels.z = `${activeExp}/${numExp} active`
    if (preset >= 2 && kind !== 'moe_shared') {
      moeFanout = { total: numExp, active: activeExp, shared: sharedExp }
    }
  } else if (kind === 'attn_scores' || kind === 'softmax_op' || kind === 'softmax_bidir_op') {
    maskMode = resolveMaskMode(spec, node, state)
    width = maskMode === 'cross_attention' ? 128 : 112
    height = 76
    depth = dimScale(Hq, 52, 110, 1, 128)
    dimLabels.x = maskMode === 'cross_attention' ? (spec?.modality === 'encoder_decoder' ? 'S_enc' : 'N_vis') : 'S'
    dimLabels.y = maskMode === 'cross_attention' ? (spec?.modality === 'encoder_decoder' ? 'S_dec' : 'S_txt') : 'S'
    dimLabels.z = fmtDimTag(Hq, 'H')
  } else if (kind === 'attention' || kind === 'vision_attention' || kind === 'cross_attention') {
    maskMode = resolveMaskMode(spec, node, state)
    width = dimScale(H, 136, 232, 128, 8192)
    height = dimScale(H, 42, 64, 128, 8192)
    depth = dimScale(Hq, 62, 120, 1, 128)
    dimLabels.x = fmtDimTag(H, 'H')
    dimLabels.z = `${Hq}Q / ${Hkv}KV`
  } else if (NORM_STRIP_KINDS.has(kind)) {
    width = dimScale(H, 110, 200, 128, 8192)
    height = 20
    depth = 34
    dimLabels.x = fmtDimTag(H, 'H')
  } else if (ADAPTER_KINDS.has(kind)) {
    const merge = spec?.projector?.spatial_merge_size ?? 2
    width = dimScale(spec?.projector?.out_dim ?? H, 118, 210, 128, 8192)
    height = 38
    depth = dimScale(merge * merge, 52, 92, 1, 16)
    dimLabels.x = fmtDimTag(spec?.projector?.out_dim ?? H, 'D_llm')
    if (merge > 1) dimLabels.z = `${merge}×${merge} merge`
  } else if (small) {
    width = Math.max(66, Math.min(132, dimScale(H, 72, 132, 128, 8192)))
    height = 18
    depth = 28
    dimLabels.x = fmtDimTag(outDim ?? headDim, 'd')
  } else {
    width = dimScale(outDim ?? H, 108, 210, 128, 8192)
    height = Math.max(28, Math.min(64, node.height * 0.6))
    depth = dimScale(inDim ?? H, 52, 96, 128, 8192)
    dimLabels.x = fmtDimTag(outDim ?? H, 'dim')
  }

  const familyOffset =
    role === 'weights'
      ? 26
      : role === 'activation'
        ? -26
        : role === 'vision'
          ? -14
          : role === 'adapter'
            ? 14
            : 0

  const zFanOffset =
    kind === 'q_proj' || kind === 'vision_q_proj' || kind === 'cross_q_proj'
      ? -54
      : kind === 'v_proj' || kind === 'vision_v_proj' || kind === 'cross_v_proj'
        ? 54
        : kind === 'gate_proj' || kind === 'vision_gate_proj'
          ? -36
          : kind === 'down_proj' || kind === 'vision_down_proj'
            ? 36
            : 0

  return {
    nodeId: node.id,
    label: node.label,
    role,
    center: [node.cx, layoutHeight - (node.y + node.height / 2), familyOffset + zFanOffset],
    width,
    height,
    depth,
    small,
    dimLabels,
    headFanout,
    moeFanout,
    maskMode,
    isNormStrip: NORM_STRIP_KINDS.has(kind),
  }
}

export function buildTensorSceneSpec(
  layout: DiagramLayout,
  spec?: ArchSpec | null,
  state?: WorkspaceState | null,
): TensorSceneSpec {
  const preset = inferPresetFromLayout(layout, state)
  const nodes = visibleTensorNodes(layout)
  const blocks = nodes.map(node => computeBlockSpec(node, layout.height, preset, spec, state))
  return {
    preset,
    modality: spec?.modality ?? layout.modality ?? 'llm',
    maskMode: resolveMaskMode(spec, null, state),
    blocks,
    totalNodes: blocks.length,
  }
}

export function renderTensorScene(
  layout: DiagramLayout,
  camera: DiagramCamera,
  selectedId: string | null,
  viewportScale: number,
  spec?: ArchSpec | null,
  state?: WorkspaceState | null,
  options?: TensorSceneOptions,
): string {
  const effectiveSpec = spec ?? options?.spec ?? null
  const effectiveState = state ?? options?.state ?? null
  const highlightedId = options?.highlightedId ?? null
  const spotlightId = highlightedId || selectedId
  const preset = inferPresetFromLayout(layout, effectiveState)

  const svg = new SVG()
  const yaw = (camera.yaw * Math.PI) / 180
  const pitch = (camera.pitch * Math.PI) / 180
  const centerX = layout.width / 2
  const centerY = layout.height / 2
  const sinYaw = Math.sin(yaw)
  const cosYaw = Math.cos(yaw)
  const sinPitch = Math.sin(pitch)
  const cosPitch = Math.cos(pitch)

  const rawNodes = visibleTensorNodes(layout)
  const visibleNodes = rawNodes.filter(node => {
    if (preset === 1 && SMALL_VECTOR_KINDS.has(node.kind) && node.id !== spotlightId) return false
    return true
  })

  const blocksWithNodes = visibleNodes.map(node => ({
    node,
    spec: computeBlockSpec(node, layout.height, preset, effectiveSpec, effectiveState),
  }))
  const byId = new Map(blocksWithNodes.map(entry => [entry.node.id, entry]))

  // Clamped label size so zooming far out never explodes labels
  const safeScale = Math.max(
    0.45,
    Math.min(2.5, Number.isFinite(viewportScale) && viewportScale > 0 ? viewportScale : 1),
  )
  const labelSize = Math.max(11, Math.min(18, 12 / Math.sqrt(safeScale)))

  const project = ([x, y, z]: Point): Projected => {
    const horizontal = x - centerX
    const vertical = y - centerY
    const depth = -horizontal * sinYaw + z * cosYaw
    return {
      x: centerX + horizontal * cosYaw + z * sinYaw,
      y: centerY + vertical * cosPitch - depth * sinPitch,
      depth: vertical * sinPitch + depth * cosPitch,
    }
  }

  const line = (from: Projected, to: Projected, cls: string) =>
    svg.line(from.x, from.y, to.x, to.y, cls)

  // Determine connected spotlight neighbor set when spotlightId is active
  const connectedIds = new Set<string>()
  if (spotlightId) {
    connectedIds.add(spotlightId)
    for (const edge of layout.internalEdges ?? []) {
      if (edge.fromId === spotlightId) connectedIds.add(edge.toId)
      if (edge.toId === spotlightId) connectedIds.add(edge.fromId)
    }
    for (const edge of layout.spineEdges ?? []) {
      if (edge.fromId === spotlightId) connectedIds.add(edge.toId)
      if (edge.toId === spotlightId) connectedIds.add(edge.fromId)
    }
    for (const inset of layout.magnifiedInsets ?? []) {
      if (inset.sourceNodeId === spotlightId) {
        for (const child of inset.children) connectedIds.add(child.id)
      }
      if (inset.children.some(c => c.id === spotlightId)) {
        connectedIds.add(inset.sourceNodeId)
      }
    }
  }

  const connect = (from: Point, to: Point, selected: boolean) => {
    const a = project(from)
    const b = project(to)
    const middle = project([from[0], (from[1] + to[1]) / 2, from[2]])
    svg.path(
      `M ${a.x} ${a.y} C ${middle.x} ${middle.y}, ${b.x} ${middle.y}, ${b.x} ${b.y}`,
      selected ? 'connection connection-selected' : 'connection',
    )
  }

  svg.raw('<g class="diagram-scene-3d">')

  // Preset 1: Render stacked ghost slabs behind repeated layer container
  if (preset === 1 && (layout.repeatedBlockContainer || layout.encoderRepeatedBlockContainer || layout.visionRepeatedBlockContainer)) {
    const rbc = layout.repeatedBlockContainer ?? layout.encoderRepeatedBlockContainer ?? layout.visionRepeatedBlockContainer!
    const numLayers = rbc.numLayers
    if (numLayers > 1) {
      const ghostCount = Math.min(3, numLayers - 1)
      const ghostY = layout.height - (rbc.y + rbc.h / 2)
      const ghostW = Math.min(260, rbc.w * 0.72)
      const ghostH = Math.min(240, rbc.h * 0.75)
      for (let gIdx = ghostCount; gIdx >= 1; gIdx--) {
        const gz = -48 * gIdx - 34
        const gx = rbc.x + rbc.w / 2
        const gl = gx - ghostW / 2
        const gr = gx + ghostW / 2
        const gt = ghostY - ghostH / 2
        const gb = ghostY + ghostH / 2
        const pts = [
          project([gl, gt, gz]),
          project([gr, gt, gz]),
          project([gr, gb, gz]),
          project([gl, gb, gz]),
        ]
        svg.raw(
          `<polygon class="layer-ghost-slab" points="${pts.map(p => `${p.x},${p.y}`).join(' ')}" opacity="${(0.32 - gIdx * 0.07).toFixed(2)}"/>`,
        )
      }
    }
  }

  if (layout.spineEdges && layout.spineEdges.length > 0) {
    for (const edge of layout.spineEdges) {
      const from = byId.get(edge.fromId)
      const to = byId.get(edge.toId)
      if (from && to) {
        connect(
          from.spec.center,
          to.spec.center,
          from.node.id === spotlightId || to.node.id === spotlightId,
        )
      }
    }
  } else if (layout.repeatedBlockContainer || layout.encoderRepeatedBlockContainer || layout.visionRepeatedBlockContainer) {
    const spine = layout.rootNodes.slice().reverse()
    spine.slice(1).forEach((node, i) => {
      const from = byId.get(spine[i].id)
      const to = byId.get(node.id)
      if (from && to) {
        connect(
          from.spec.center,
          to.spec.center,
          from.node.id === spotlightId || node.id === spotlightId,
        )
      }
    })
  }

  for (const rail of layout.residualRails) {
    const points = [
      project([rail.startCx, layout.height - rail.startY, 0]),
      project([rail.railX, layout.height - rail.startY, 0]),
      project([rail.railX, layout.height - rail.endY, 0]),
      project([rail.endCx, layout.height - rail.endY, 0]),
    ]
    svg.raw(`<polyline class="connection residual-connection" points="${points.map(p => `${p.x},${p.y}`).join(' ')}"/>`)
  }

  for (const edge of layout.internalEdges ?? []) {
    const from = byId.get(edge.fromId)
    const to = byId.get(edge.toId)
    if (from && to) {
      connect(
        from.spec.center,
        to.spec.center,
        from.node.id === spotlightId || to.node.id === spotlightId,
      )
    }
  }

  for (const inset of layout.magnifiedInsets ?? []) {
    const source = byId.get(inset.sourceNodeId)
    if (!source) continue
    const inputs = inset.children.filter(child => !inset.edges.some(edge => edge.toId === child.id))
    for (const input of inputs) {
      const target = byId.get(input.id)
      if (target) connect(source.spec.center, target.spec.center, source.node.id === spotlightId)
    }
  }

  const drawMaskOverlay = (
    p: Projected[],
    mode: MaskMode,
  ) => {
    const gridN = 6
    const bilerp = (u: number, v: number): Projected => {
      const topX = p[0].x + (p[1].x - p[0].x) * u
      const topY = p[0].y + (p[1].y - p[0].y) * u
      const botX = p[3].x + (p[2].x - p[3].x) * u
      const botY = p[3].y + (p[2].y - p[3].y) * u
      return {
        x: topX + (botX - topX) * v,
        y: topY + (botY - topY) * v,
        depth: 0,
      }
    }
    for (let r = 0; r < gridN; r++) {
      for (let c = 0; c < gridN; c++) {
        let active = true
        if (mode === 'causal') active = c <= r
        else if (mode === 'sliding_window') active = c <= r && r - c <= 2
        else if (mode === 'windowed_vision') active = Math.floor(r / 3) === Math.floor(c / 3)
        else if (mode === 'prefix_bidirectional') active = (r < 2 && c < 2) || c <= r
        const q0 = bilerp(c / gridN, r / gridN)
        const q1 = bilerp((c + 1) / gridN, r / gridN)
        const q2 = bilerp((c + 1) / gridN, (r + 1) / gridN)
        const q3 = bilerp(c / gridN, (r + 1) / gridN)
        svg.raw(
          `<polygon class="${active ? 'mask-cell-active' : 'mask-cell-masked'}" points="${q0.x},${q0.y} ${q1.x},${q1.y} ${q2.x},${q2.y} ${q3.x},${q3.y}"/>`,
        )
      }
    }
  }

  const blocks = blocksWithNodes
    .map(entry => {
      const [x, y, z] = entry.spec.center
      const { width, height, depth } = entry.spec
      const left = x - width / 2
      const right = x + width / 2
      const top = y - height / 2
      const bottom = y + height / 2
      const back = z - depth / 2
      const front = z + depth / 2
      const corners = [
        project([left, top, back]),
        project([right, top, back]),
        project([right, bottom, back]),
        project([left, bottom, back]),
        project([left, top, front]),
        project([right, top, front]),
        project([right, bottom, front]),
        project([left, bottom, front]),
      ]
      const minX = Math.min(...corners.map(c => c.x)) - 5
      const maxX = Math.max(...corners.map(c => c.x)) + 5
      const minY = Math.min(...corners.map(c => c.y)) - 5
      const maxY = Math.max(...corners.map(c => c.y)) + 5
      return {
        ...entry,
        projected: project(entry.spec.center),
        bbox: { minX, maxX, minY, maxY },
      }
    })
    .sort((a, b) => a.projected.depth - b.projected.depth)

  for (const { node, spec: bSpec } of blocks) {
    const [x, y, z] = bSpec.center
    const { width, height, depth, role } = bSpec
    const color = ROLE_COLORS[role]
    const left = x - width / 2
    const right = x + width / 2
    const top = y - height / 2
    const bottom = y + height / 2
    const back = z - depth / 2
    const front = z + depth / 2

    const faces: { corners: [Point, Point, Point, Point]; axis: number }[] = [
      { corners: [[left, top, front], [right, top, front], [right, bottom, front], [left, bottom, front]], axis: 1 },
      { corners: [[right, top, back], [left, top, back], [left, bottom, back], [right, bottom, back]], axis: 1 },
      { corners: [[left, top, back], [right, top, back], [right, top, front], [left, top, front]], axis: 0 },
      { corners: [[left, bottom, front], [right, bottom, front], [right, bottom, back], [left, bottom, back]], axis: 0 },
      { corners: [[right, top, front], [right, top, back], [right, bottom, back], [right, bottom, front]], axis: 2 },
      { corners: [[left, top, back], [left, top, front], [left, bottom, front], [left, bottom, back]], axis: 2 },
    ]

    const selected = node.id === selectedId
    const dimmed = Boolean(spotlightId && !connectedIds.has(node.id))
    svg.raw(
      `<g class="interactive-node tensor-volume role-${role}${selected ? ' node-selected' : ''}${dimmed ? ' is-dimmed' : ''}" data-node-id="${escapeHtml(node.id)}" role="button" tabindex="0" aria-label="${escapeHtml(node.label)}" aria-pressed="${selected}"${node.is_expandable ? ` aria-expanded="${node.isExpanded}"` : ''}>`,
    )
    svg.raw(`<title>${escapeHtml(node.shape_str ? `${node.label} · ${node.shape_str}` : node.label)}</title>`)

    for (const { corners, axis } of faces) {
      const p = corners.map(project)
      const signedArea = (p[1].x - p[0].x) * (p[2].y - p[0].y) - (p[1].y - p[0].y) * (p[2].x - p[0].x)
      if (signedArea <= 0.01) continue
      svg.raw(`<polygon class="tensor-face" points="${p.map(v => `${v.x},${v.y}`).join(' ')}" fill="${color[axis]}"/>`)

      const interpolate = (a: Projected, b: Projected, t: number): Projected => ({
        x: a.x + (b.x - a.x) * t,
        y: a.y + (b.y - a.y) * t,
        depth: 0,
      })

      const cellStep = preset >= 3 ? 20 : 24
      const xCells = Math.min(12, Math.max(2, Math.round((axis === 2 ? depth : width) / cellStep)))
      const yCells = Math.min(8, Math.max(1, Math.round((axis === 0 ? depth : height) / cellStep)))

      for (let i = 1; i < xCells; i++) {
        const major = preset >= 2 && i % 4 === 0
        line(
          interpolate(p[0], p[1], i / xCells),
          interpolate(p[3], p[2], i / xCells),
          major ? 'tensor-cell tensor-cell-major' : 'tensor-cell',
        )
      }
      for (let i = 1; i < yCells; i++) {
        const major = preset >= 2 && i % 4 === 0
        line(
          interpolate(p[0], p[3], i / yCells),
          interpolate(p[1], p[2], i / yCells),
          major ? 'tensor-cell tensor-cell-major' : 'tensor-cell',
        )
      }

      // Per-head / KV-group Z-fanout slice lines on side/top faces
      if (bSpec.headFanout && bSpec.headFanout.slices > 1 && (axis === 0 || axis === 2)) {
        const slices = bSpec.headFanout.slices
        for (let s = 1; s < slices; s++) {
          const t = s / slices
          if (axis === 0) {
            line(interpolate(p[0], p[3], t), interpolate(p[1], p[2], t), 'tensor-head-slice')
          } else {
            line(interpolate(p[0], p[1], t), interpolate(p[3], p[2], t), 'tensor-head-slice')
          }
        }
      }

      // MoE active top_k vs inactive expert Z-slices
      if (bSpec.moeFanout && (axis === 0 || axis === 2)) {
        const total = Math.max(2, bSpec.moeFanout.total)
        const slots = Math.min(8, total)
        const activeBands = Math.min(slots - 1, Math.max(1, Math.round((bSpec.moeFanout.active / total) * slots)))
        for (let s = 1; s < slots; s++) {
          const t = s / slots
          const activeBand = s <= activeBands
          const cls = activeBand ? 'tensor-moe-active-slice' : 'tensor-head-slice'
          if (axis === 0) {
            line(interpolate(p[0], p[3], t), interpolate(p[1], p[2], t), cls)
          } else {
            line(interpolate(p[0], p[1], t), interpolate(p[3], p[2], t), cls)
          }
        }
      }

      // Preset 3: Accurate attention mask matrix geometry on front face
      if (preset >= 3 && bSpec.maskMode && axis === 1) {
        drawMaskOverlay(p, bSpec.maskMode)
      }
    }

    // Preset 3: Norm gamma/beta & mu/sigma aggregate strip adjacent to norm volumes
    if (preset >= 3 && bSpec.isNormStrip) {
      const stripY = top - 8
      const sPts = [
        project([left, stripY, front]),
        project([right, stripY, front]),
        project([right, stripY + 5, front]),
        project([left, stripY + 5, front]),
      ]
      svg.raw(
        `<polygon class="norm-stat-strip" points="${sPts.map(v => `${v.x},${v.y}`).join(' ')}"/>`,
      )
    }

    // Dimension callipers on selected/highlighted block or in Preset 3 on key blocks
    const showCallipers =
      node.id === spotlightId ||
      (preset >= 3 && (Boolean(bSpec.maskMode) || Boolean(bSpec.headFanout) || Boolean(bSpec.moeFanout)))

    if (showCallipers && (bSpec.dimLabels.x || bSpec.dimLabels.z)) {
      if (bSpec.dimLabels.x) {
        const cA = project([left, bottom + 14, front])
        const cB = project([right, bottom + 14, front])
        const midX = (cA.x + cB.x) / 2
        const midY = (cA.y + cB.y) / 2
        svg.line(cA.x, cA.y, cB.x, cB.y, 'dim-calliper-line')
        svg.text(midX, midY + 12, bSpec.dimLabels.x, 10, 'dim-calliper-text', 'middle', 700)
      }
      if (bSpec.dimLabels.z && depth >= 44) {
        const cA = project([right + 14, bottom, back])
        const cB = project([right + 14, bottom, front])
        const midX = (cA.x + cB.x) / 2 + 10
        const midY = (cA.y + cB.y) / 2
        svg.line(cA.x, cA.y, cB.x, cB.y, 'dim-calliper-line')
        svg.text(midX, midY + 3, bSpec.dimLabels.z, 10, 'dim-calliper-text', 'start', 700)
      }
    }

    svg.raw('</g>')
  }

  svg.raw('</g><g class="tensor-labels">')
  const rowHeight = labelSize * 1.6
  const placed: { minX: number; maxX: number; minY: number; maxY: number }[] = []
  const blockBoxes = blocks.map(b => b.bbox)
  const overlapArea = (
    a: { minX: number; maxX: number; minY: number; maxY: number },
    b: { minX: number; maxX: number; minY: number; maxY: number },
  ) => {
    const ox = Math.max(0, Math.min(a.maxX, b.maxX) - Math.max(a.minX, b.minX))
    const oy = Math.max(0, Math.min(a.maxY, b.maxY) - Math.max(a.minY, b.minY))
    return ox * oy
  }

  const ordered = blocks
    .slice()
    .reverse()
    .sort((a, b) => Number(b.node.id === spotlightId) - Number(a.node.id === spotlightId))

  for (const { node, projected, spec: bSpec } of ordered) {
    if (node.kind.startsWith('residual_add') && node.id !== spotlightId) continue
    const cleanLabel = node.label.replace(/\s*\([a-z0-9_]+\)$/i, '')
    const maskSuffix =
      preset >= 3 && bSpec.maskMode
        ? bSpec.maskMode === 'bidirectional'
          ? ' · Bidir'
          : bSpec.maskMode === 'windowed_vision'
            ? ' · Window'
            : bSpec.maskMode === 'sliding_window'
              ? ' · SWA'
              : bSpec.maskMode === 'cross_attention'
                ? ' · Cross'
                : bSpec.maskMode === 'prefix_bidirectional'
                  ? ' · Prefix'
                  : ''
        : ''
    const label = `${cleanLabel}${maskSuffix}`
    const chipW = Math.min(260, Math.min(layout.width - 24, textWidth(label, labelSize, true) + labelSize * 1.2))
    const xExtent = (Math.abs(cosYaw) * bSpec.width + Math.abs(sinYaw) * bSpec.depth) / 2
    const direction = projected.x >= centerX ? 1 : -1
    const clampX = (value: number) => Math.min(layout.width - chipW / 2 - 10, Math.max(chipW / 2 + 10, value))
    const clampY = (value: number) => Math.min(layout.height - rowHeight / 2 - 8, Math.max(rowHeight / 2 + 8, value))

    let bestX = clampX(projected.x + direction * (xExtent + chipW / 2 + labelSize * 1.25))
    let bestY = clampY(projected.y)
    let bestScore = Infinity
    let foundClear = false

    for (let step = 0; step < 26 && !foundClear; step++) {
      const row = step === 0 ? 0 : step % 2 === 1 ? Math.ceil(step / 2) : -Math.ceil(step / 2)
      const candY = clampY(projected.y + row * rowHeight)
      const yMin = candY - rowHeight / 2 - 2
      const yMax = candY + rowHeight / 2 + 2

      const rowBoxes = blockBoxes.filter(b => b.maxY >= yMin && b.minY <= yMax)
      const rawCandidates = [
        projected.x + direction * (xExtent + chipW / 2 + labelSize * 1.25),
        projected.x - direction * (xExtent + chipW / 2 + labelSize * 1.25),
        ...rowBoxes.flatMap(b => [b.maxX + chipW / 2 + 8, b.minX - chipW / 2 - 8]),
        chipW / 2 + 12,
        layout.width - chipW / 2 - 12,
      ]
      const seenCand = new Set<number>()
      for (const rawX of rawCandidates) {
        const candX = clampX(rawX)
        const key = Math.round(candX)
        if (seenCand.has(key)) continue
        seenCand.add(key)

        const rect = {
          minX: candX - chipW / 2 - 3,
          maxX: candX + chipW / 2 + 3,
          minY: candY - rowHeight / 2 - 2,
          maxY: candY + rowHeight / 2 + 2,
        }
        let chipPenalty = 0
        for (const p of placed) chipPenalty += overlapArea(rect, p)
        let blockPenalty = 0
        for (const b of blockBoxes) blockPenalty += overlapArea(rect, b)

        if (chipPenalty === 0 && blockPenalty === 0) {
          bestX = candX
          bestY = candY
          bestScore = 0
          foundClear = true
          break
        }
        const distPenalty = Math.hypot(candX - projected.x, candY - projected.y) * 0.05
        const score = chipPenalty * 12 + blockPenalty * 6 + distPenalty
        if (score < bestScore) {
          bestScore = score
          bestX = candX
          bestY = candY
        }
      }
    }

    const x = bestX
    const y = bestY
    placed.push({
      minX: x - chipW / 2 - 3,
      maxX: x + chipW / 2 + 3,
      minY: y - rowHeight / 2 - 2,
      maxY: y + rowHeight / 2 + 2,
    })
    const dimmed = Boolean(spotlightId && !connectedIds.has(node.id))
    svg.line(projected.x, projected.y, x, y, `tensor-label-leader${dimmed ? ' is-dimmed' : ''}`)
    svg.raw(
      `<g class="orbit-label-chip${node.id === selectedId ? ' is-selected' : ''}${dimmed ? ' is-dimmed' : ''}" data-node-id="${escapeHtml(node.id)}">`,
    )
    svg.rect(x - chipW / 2, y - rowHeight / 2 + 2, chipW, rowHeight - 4, 5)
    svg.text(
      x,
      y + labelSize * 0.34,
      label,
      Math.min(labelSize, (chipW - labelSize * 0.6) / Math.max(0.1, textWidth(label, 1, true))),
      '',
      'middle',
      700,
    )
    svg.raw('</g>')
  }
  svg.raw('</g>')
  return svg.document(layout.width, layout.height, sceneStyles, 'tensor-scene', true)
}

const sceneStyles = `
  #tensor-scene .surface { fill: transparent; }
  #tensor-scene .connection { stroke: #789491; stroke-width: 2.8; fill: none; opacity: 0.72; pointer-events: none; }
  #tensor-scene .residual-connection { stroke-dasharray: 5 5; opacity: 0.65; }
  #tensor-scene .connection-selected { stroke: #0b7285; stroke-width: 4.5; opacity: 1; }
  #tensor-scene .layer-ghost-slab { fill: #c1c5b2; stroke: #7d856f; stroke-width: 1.2; pointer-events: none; }
  #tensor-scene .tensor-volume, #tensor-scene .orbit-label-chip { cursor: pointer; }
  #tensor-scene .tensor-volume.is-dimmed, #tensor-scene .tensor-label-leader.is-dimmed { opacity: 0.34; }
  #tensor-scene .orbit-label-chip.is-dimmed rect { fill: #ffffff; stroke: #dcd7cc; fill-opacity: 0.94; }
  #tensor-scene .orbit-label-chip.is-dimmed text { fill: #434a58; }
  #tensor-scene .tensor-face { stroke: #3a4533; stroke-width: 1.3; stroke-linejoin: round; }
  #tensor-scene .tensor-volume:is(:hover, :focus-visible, .node-selected) .tensor-face { stroke: #0b6e64; stroke-width: 3; }
  #tensor-scene .tensor-volume:focus-visible { outline: none; }
  #tensor-scene .tensor-cell { stroke: #fff; opacity: .5; stroke-width: .75; pointer-events: none; }
  #tensor-scene .tensor-cell-major { stroke: #b45309; opacity: .72; stroke-width: 1.15; pointer-events: none; }
  #tensor-scene .tensor-head-slice { stroke: #14161a; opacity: .35; stroke-width: .9; stroke-dasharray: 3 2; pointer-events: none; }
  #tensor-scene .tensor-moe-active-slice { stroke: #0b6e64; opacity: .85; stroke-width: 1.4; pointer-events: none; }
  #tensor-scene .mask-cell-active { fill: rgba(16, 185, 129, 0.38); stroke: rgba(255, 255, 255, 0.45); stroke-width: 0.6; pointer-events: none; }
  #tensor-scene .mask-cell-masked { fill: rgba(15, 23, 42, 0.32); stroke: rgba(255, 255, 255, 0.2); stroke-width: 0.5; pointer-events: none; }
  #tensor-scene .norm-stat-strip { fill: #b45309; stroke: #7a3806; stroke-width: 0.8; opacity: 0.85; pointer-events: none; }
  #tensor-scene .dim-calliper-line { stroke: #14161a; stroke-width: 1.3; stroke-dasharray: 2 2; pointer-events: none; }
  #tensor-scene .dim-calliper-text { fill: #14161a; font-family: ui-monospace, monospace; paint-order: stroke; stroke: rgba(255, 255, 255, 0.94); stroke-width: 4px; stroke-linejoin: round; pointer-events: none; }
  #tensor-scene .tensor-label-leader { stroke: #7d856f; stroke-width: 1.4; pointer-events: none; }
  #tensor-scene .orbit-label-chip rect { fill: #ffffff; stroke: #dcd7cc; }
  #tensor-scene .orbit-label-chip:is(:hover, .is-selected) rect { fill: #e0f5ef; stroke: #0b6e64; stroke-width: 2; }
  #tensor-scene .orbit-label-chip text { fill: #14161a; font-family: system-ui, sans-serif; }
`
