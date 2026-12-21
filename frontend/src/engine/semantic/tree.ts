import { completeTable, deltaAt, tableAt } from '../spec'
import type { ArchSpec, ParamSource } from '../spec'
import { compileBlockGraphFromSpec, findBlockTower, type BlockGraphTower } from '../../modular/graph'
import {
  assembleNormedBlockChildren,
  buildEmbeddings2D,
  buildIoHead2D,
  buildMmFusion2D,
  buildNormNode as buildBlockNormNode,
  buildNorm2D,
  buildProjector2D,
  buildVisionNodesList,
  ioBlock,
  normBlock,
  projectorBlock,
  runBlock2DForRole,
  visionTowerBlock,
  type NormNodeOpts,
} from '../../modular/blocks'
import type { ModelComponent, TensorInfo, TensorRef } from '../../graph/types'
import { annotate } from '../../graph/mapping'
import { buildStructuralSemanticTree } from '../structural/structuralSemantic'
import { buildComposableSemanticTree } from '../domains/composableRenderer'
import { indexTensors, type TensorIndex } from '../../graph/tensors'
import type { SemanticNode } from './types'

function tref(t: TensorInfo): TensorRef {
  return {
    name: t.name,
    shape: t.shape,
    dtype: t.dtype,
    numel: t.numel,
    bytes: t.bytes,
    shard: t.shard,
  }
}

function sumVerifiedParams(ts: TensorInfo[]): number | null {
  if (ts.length === 0) return null
  let total = 0
  let hasVerified = false
  for (const t of ts) {
    if (t.category === 'quant_scale') continue
    if (t.is_verified_shape !== false && t.numel !== null && t.numel !== undefined) {
      total += t.numel
      hasVerified = true
    }
  }
  return hasVerified ? total : null
}

function resolveParamInfo(
  ts: TensorInfo[],
  estimated: number | null
): {
  params: number | null
  verified_params: number | null
  estimated_params: number | null
  param_source: ParamSource
} {
  const verified = sumVerifiedParams(ts)
  const hasUnverified = ts.some(t => t.category !== 'quant_scale' && (!t.is_verified_shape || t.numel == null))
  let param_source: ParamSource = 'unknown'
  if (verified !== null) {
    param_source = hasUnverified ? 'partial' : 'safetensors'
  } else if (estimated !== null) {
    param_source = 'config_estimate'
  }
  return {
    params: verified !== null ? verified : estimated,
    verified_params: verified,
    estimated_params: estimated,
    param_source,
  }
}

function getShapeStr(shape?: number[] | null): string | null {
  if (!shape || shape.length === 0) return null
  return `[${shape.join(' × ')}]`
}

function linearShapeStr(
  ts: TensorInfo[],
  inDim: number | null,
  outDim: number | null,
  transposedConv1D = false
): string | null {
  const w = ts.find(t => t.name.endsWith('.weight') && t.shape?.length) ?? ts.find(t => t.shape?.length)
  if (w?.shape) return getShapeStr(w.shape)
  if (inDim == null || outDim == null) return null
  return transposedConv1D ? `[${inDim} × ${outDim}] (Conv1D)` : `[${outDim} × ${inDim}]`
}

function findAny(idx: TensorIndex, layer: number | null, moduleOrCat: string, component?: ModelComponent): TensorInfo[] {
  if (component === 'encoder' || component === 'decoder') {
    const scoped = idx.find(layer, moduleOrCat, component)
    if (scoped.length > 0) return scoped
    return idx.find(layer, moduleOrCat, 'text')
  }
  const scoped = component ? idx.find(layer, moduleOrCat, component) : []
  if (scoped.length > 0) return scoped
  return idx.find(layer, moduleOrCat)
}

interface TextStackOpts {
  role: 'encoder' | 'decoder' | 'text'
  tower?: BlockGraphTower
  idPrefix?: string
  includeHead?: boolean
  crossOverEncoder?: boolean
}

function buildSeq2SeqCrossAttentionNode(
  spec: ArchSpec,
  idx: TensorIndex,
  L: number,
  tower?: BlockGraphTower
): SemanticNode {
  const cfg = tower?.config
  const h = cfg?.hiddenSize ?? spec.hidden_size
  const qHeads = cfg?.crossAttention?.numHeads ?? spec.attention.num_heads
  const kvHeads = cfg?.crossAttention?.numKvHeads ?? spec.attention.num_kv_heads
  const headDim = cfg?.crossAttention?.headDim ?? spec.attention.head_dim
  const qDim = qHeads * headDim
  const kvDim = kvHeads * headDim
  const bias = cfg?.attention.bias ?? spec.attention.attention_bias
  const qBias = bias ? qDim : 0
  const kvBias = bias ? kvDim : 0
  const oBias = bias ? h : 0
  const crossTs = findAny(idx, L, 'cross_attention', 'decoder')
  const encH = spec.encoder_decoder?.encoder_hidden_size ?? h
  const qTs = crossTs.filter(t => /\.(?:q|q_proj)\b/.test(t.name))
  const kTs = crossTs.filter(t => /\.(?:k|k_proj)\b/.test(t.name))
  const vTs = crossTs.filter(t => /\.(?:v|v_proj)\b/.test(t.name))
  const oTs = crossTs.filter(t => /\.(?:o|o_proj|out_proj)\b/.test(t.name))
  const crossEst = h * qDim + qBias + 2 * (encH * kvDim + kvBias) + qDim * h + oBias

  return {
    id: `layer_${L}_cross_attention`,
    kind: 'cross_attention',
    label: 'Cross-Attention (Q_dec · K_encᵀ)',
    sublabel: `${qHeads} Q_dec heads · ${kvHeads} K,V_enc groups`,
    badge: 'CROSS-ATTN',
    layerIndex: L,
    is_causal: false,
    component: 'decoder',
    tensors: crossTs.map(tref),
    ...resolveParamInfo(crossTs, crossEst),
    is_expandable: true,
    default_detail_level: 1,
    children: [
      {
        id: `layer_${L}_cross_q_proj`,
        kind: 'q_proj',
        label: 'Cross-Attn Query (Q_dec)',
        sublabel: `${h} → ${qDim} (${qHeads} × ${headDim})`,
        badge: 'LINEAR',
        layerIndex: L,
        component: 'decoder',
        tensors: qTs.map(tref),
        ...resolveParamInfo(qTs, h * qDim + qBias),
        in_dim: h,
        out_dim: qDim,
        shape_str: linearShapeStr(qTs, h, qDim),
        is_expandable: false,
        default_detail_level: 2,
        description: 'Projects decoder hidden state into queries that attend over encoder outputs.',
        evidence: qTs[0]?.name || `decoder.block.${L}.layer.1.EncDecAttention.q.weight`,
      },
      {
        id: `layer_${L}_cross_k_proj`,
        kind: 'k_proj',
        label: 'Encoder Key Projection (K_enc)',
        sublabel: `${encH} → ${kvDim} (${kvHeads} × ${headDim})`,
        badge: 'LINEAR',
        layerIndex: L,
        component: 'decoder',
        tensors: kTs.map(tref),
        ...resolveParamInfo(kTs, encH * kvDim + kvBias),
        in_dim: encH,
        out_dim: kvDim,
        shape_str: linearShapeStr(kTs, encH, kvDim),
        is_expandable: false,
        default_detail_level: 2,
        description: 'Projects encoder final memory states into cross-attention keys.',
        evidence: kTs[0]?.name || `decoder.block.${L}.layer.1.EncDecAttention.k.weight`,
      },
      {
        id: `layer_${L}_cross_v_proj`,
        kind: 'v_proj',
        label: 'Encoder Value Projection (V_enc)',
        sublabel: `${encH} → ${kvDim} (${kvHeads} × ${headDim})`,
        badge: 'LINEAR',
        layerIndex: L,
        component: 'decoder',
        tensors: vTs.map(tref),
        ...resolveParamInfo(vTs, encH * kvDim + kvBias),
        in_dim: encH,
        out_dim: kvDim,
        shape_str: linearShapeStr(vTs, encH, kvDim),
        is_expandable: false,
        default_detail_level: 2,
        description: 'Projects encoder final memory states into cross-attention values.',
        evidence: vTs[0]?.name || `decoder.block.${L}.layer.1.EncDecAttention.v.weight`,
      },
      {
        id: `layer_${L}_cross_scores`,
        kind: 'attn_scores',
        label: 'Cross Scores Softmax (Q_dec · K_encᵀ / √d)',
        sublabel: 'Bidirectional over full encoder memory',
        badge: 'SOFTMAX',
        layerIndex: L,
        component: 'decoder',
        is_causal: false,
        shape_str: `[${qHeads}, S_dec, S_enc]`,
        is_expandable: false,
        default_detail_level: 3,
        description: 'Every decoder step attends without masking to all encoder tokens.',
      },
      {
        id: `layer_${L}_cross_o_proj`,
        kind: 'o_proj',
        label: 'Cross-Attn Output (o_proj)',
        sublabel: `${qDim} → ${h}`,
        badge: 'LINEAR',
        layerIndex: L,
        component: 'decoder',
        tensors: oTs.map(tref),
        ...resolveParamInfo(oTs, qDim * h + oBias),
        in_dim: qDim,
        out_dim: h,
        shape_str: linearShapeStr(oTs, qDim, h),
        is_expandable: false,
        default_detail_level: 2,
        description: 'Projects attended encoder context back into decoder residual dimension.',
        evidence: oTs[0]?.name || `decoder.block.${L}.layer.1.EncDecAttention.o.weight`,
      },
    ],
    description: 'Cross-attention connecting decoder queries to bidirectional encoder memory states.',
    evidence: crossTs[0]?.name || `decoder.block.${L}.layer.1.EncDecAttention`,
  }
}

function buildNormNode(opts: Omit<NormNodeOpts, 'tref' | 'resolveParamInfo' | 'getShapeStr'>): SemanticNode {
  return buildBlockNormNode({
    ...opts,
    tref,
    resolveParamInfo,
    getShapeStr,
  })
}

/**
 * Build the Attention (or Cross-Attention) semantic subtree for a text decoder layer.
 */
function buildTextAttentionNode(
  spec: ArchSpec,
  idx: TensorIndex,
  L: number,
  stackOpts?: TextStackOpts
): SemanticNode {
  const comp: ModelComponent = stackOpts?.role ?? 'text'
  const prefix = stackOpts?.idPrefix ?? ''
  const isSeq2SeqEnc = stackOpts?.role === 'encoder'
  const h = stackOpts?.tower?.config?.hiddenSize ?? spec.hidden_size
  const qHeads = stackOpts?.tower?.config?.attention.numHeads ?? spec.attention?.num_heads ?? 32
  const headDim = stackOpts?.tower?.config?.attention.headDim ?? spec.attention?.head_dim ?? Math.floor(h / qHeads)
  const kvHeads = stackOpts?.tower?.config?.attention.numKvHeads ?? spec.attention?.num_kv_heads ?? qHeads
  const isEncoderOnly = spec.modality === 'encoder_only' || isSeq2SeqEnc
  const layerTypeTag = spec.layer_types?.[L]
  const modeHint =
    spec.modality === 'vlm' && spec.fusion?.image_token_bidirectional
      ? ' · Prefix-Bidir + Causal'
      : layerTypeTag === 'sliding_attention' && spec.attention.sliding_window
        ? ` · ${isEncoderOnly ? 'Local Window' : 'Sliding'} ${spec.attention.sliding_window}`
        : layerTypeTag === 'full_attention'
          ? spec.delta?.indexBudget ? ` · Index budget ${spec.delta.indexBudget}` : ' · Full Global'
          : ''

  const blockCtx = {
    spec,
    layerIdx: L,
    component: comp,
    idPrefix: `layer_${L}`,
    hiddenSize: h,
    numHeads: qHeads,
    numKvHeads: kvHeads,
    headDim,
    isSeq2SeqEnc,
    isCausal: !isEncoderOnly,
    modeHint,
    helpers: {
      tref,
      findAny: (mod: string, c?: ModelComponent) => findAny(idx, L, mod, c ?? comp),
      resolveParamInfo,
      getShapeStr,
      linearShapeStr,
    },
  }

  const ssmNode =
    Boolean(deltaAt(spec, L)) ||
    layerTypeTag === 'mamba' ||
    layerTypeTag === 'rwkv' ||
    layerTypeTag === 'linear_attention'
      ? runBlock2DForRole('mixer', { spec, layerIdx: L, role: stackOpts?.role }, blockCtx)
      : null
  if (ssmNode) {
    return prefix ? scopeNode(ssmNode, prefix, comp) : ssmNode
  }

  const attnNode = runBlock2DForRole('attention', { spec, layerIdx: L, role: stackOpts?.role }, blockCtx)
  if (attnNode) {
    return prefix ? scopeNode(attnNode, prefix, comp) : attnNode
  }
  throw new Error(`No attention or mixer BlockPlugin matched layer ${L}`)
}

function scopeNode(node: SemanticNode, prefix: string, comp: ModelComponent): SemanticNode {
  return {
    ...node,
    id: node.id.startsWith(prefix) ? node.id : `${prefix}${node.id}`,
    component: comp,
    children: node.children?.map(c => scopeNode(c, prefix, comp)),
  }
}

/**
 * Build the Dense FFN or Sparse MoE node for a text/encoder/decoder layer.
 */
function buildTextFfnNode(
  spec: ArchSpec,
  idx: TensorIndex,
  L: number,
  stackOpts?: TextStackOpts
): SemanticNode {
  const comp: ModelComponent = stackOpts?.role ?? 'text'
  const prefix = stackOpts?.idPrefix ?? ''
  const h = stackOpts?.tower?.config?.hiddenSize ?? spec.hidden_size
  const intermediate = stackOpts?.tower?.config?.intermediateSize ?? spec.intermediate_size
  const isGated = stackOpts?.tower?.config?.ffn?.gated ?? (spec.is_gated_mlp !== false)
  const actLabel = prettyActivation(stackOpts?.tower?.config?.ffn?.activation || spec.activation || (isGated ? 'silu' : 'gelu'))

  const ffnNode = runBlock2DForRole(
    'ffn',
    { spec, layerIdx: L },
    {
      spec,
      layerIdx: L,
      component: comp,
      idPrefix: `layer_${L}`,
      hiddenSize: h,
      intermediateSize: intermediate,
      activationLabel: actLabel,
      isCausal: false,
      helpers: {
        tref,
        findAny: (mod, c) => findAny(idx, L, mod, c ?? comp),
        moeByLayer: () => idx.byLayer(L, comp).filter(t => t.category === 'moe'),
        resolveParamInfo,
        getShapeStr,
        linearShapeStr,
      },
    },
  )
  if (ffnNode) {
    return prefix ? scopeNode(ffnNode, prefix, comp) : ffnNode
  }
  throw new Error(`No FFN BlockPlugin matched layer ${L}`)
}

/**
 * Build a full Text Encoder or Decoder block (supporting Pre-LN, Post-LN, Sandwich 4-norm, Parallel, and Cross-Attn).
 */
function buildTextDecoderNodes(
  spec: ArchSpec,
  idx: TensorIndex,
  L: number,
  stackOpts?: TextStackOpts
): {
  embNode: SemanticNode
  posEmbNode?: SemanticNode
  layersContainer: SemanticNode
  finNormNode?: SemanticNode
  lmHeadNode: SemanticNode
} {
  const comp: ModelComponent = stackOpts?.role ?? 'text'
  const prefix = stackOpts?.idPrefix ?? ''
  const isSeq2SeqEnc = stackOpts?.role === 'encoder'
  const isSeq2SeqDec = stackOpts?.role === 'decoder' && Boolean(stackOpts?.crossOverEncoder)
  const numLayersInStack = stackOpts?.tower?.layerCount ?? spec.num_layers
  const h = stackOpts?.tower?.config?.hiddenSize ?? spec.hidden_size
  const v = spec.vocab_size

  // 1. Token / Patch Embeddings
  const ioDetected = ioBlock.detect({ spec, isEncoder: isSeq2SeqEnc })!
  const ioCtx = {
    spec,
    layerIdx: L,
    component: comp,
    idPrefix: prefix ? `${prefix}embed` : 'embed',
    hiddenSize: h,
    vocabSize: v,
    isEncoder: spec.modality === 'encoder_only' || isSeq2SeqEnc,
    isSeq2SeqEnc,
    isSeq2SeqDec,
    isCausal: true,
    helpers: {
      tref,
      findAny: (mod: string, c?: ModelComponent) => findAny(idx, null, mod, c ?? comp),
      resolveParamInfo,
      getShapeStr,
      linearShapeStr,
    },
  }
  const { embNodeRaw, posEmbNode } = buildEmbeddings2D(ioDetected, ioCtx)
  const embNode = prefix ? scopeNode(embNodeRaw, prefix, comp) : embNodeRaw

  // 2. Active Text Layer Block
  const normLabelBase = spec.norm_type === 'layernorm' ? 'LayerNorm' : 'RMSNorm'
  const normDetected = normBlock.detect({ spec, layerIdx: L })!
  const attnNode = buildTextAttentionNode(spec, idx, L, stackOpts)
  const ffnNode = buildTextFfnNode(spec, idx, L, stackOpts)

  const blockCtxBase = {
    spec,
    layerIdx: L,
    component: comp,
    idPrefix: `layer_${L}`,
    hiddenSize: h,
    normLabelBase,
    isCausal: true,
    helpers: {
      tref,
      findAny: (mod: string, c?: ModelComponent) => findAny(idx, L, mod, c ?? comp),
      resolveParamInfo,
      getShapeStr,
      linearShapeStr,
    },
  }
  const assembled = assembleNormedBlockChildren(normDetected, {
    ...blockCtxBase,
    attnNode,
    ffnNode,
  })
  const blockChildren = assembled.children
  let blockOrderLabel = assembled.orderLabel

  if (isSeq2SeqDec) {
    const crossNormTs = findAny(idx, L, 'cross_attn_norm', comp)
    const crossAttnNode = buildSeq2SeqCrossAttentionNode(spec, idx, L, stackOpts?.tower)
    const crossNorm = buildNormNode({
      id: `layer_${L}_cross_norm`,
      kind: 'norm_2',
      label: `Cross-Attn ${normLabelBase}`,
      sublabel: `Enc-Dec Norm [${h}]`,
      h,
      normType: spec.norm_type,
      layerIndex: L,
      component: comp,
      ts: crossNormTs,
      fallbackEvidence: `decoder.block.${L}.layer.1.layer_norm.weight`,
      description: 'Normalization applied to decoder cross-attention.',
    })
    const resCrossNode: SemanticNode = {
      id: `layer_${L}_res_cross`,
      kind: 'residual_add_1',
      label: '⊕ Residual (Cross-Attn)',
      sublabel: 'Added to Cross-Attention output',
      badge: 'RESIDUAL',
      layerIndex: L,
      component: comp,
      shape_str: `[B, seq, ${h}]`,
      is_expandable: false,
      default_detail_level: 1,
      description: 'Residual connection after cross-attention.',
    }
    const r1Idx = blockChildren.findIndex(n => n.id === `layer_${L}_res1`)
    const spliceAt = r1Idx >= 0 ? r1Idx + 1 : 3
    const crossItems =
      spec.norm_mode === 'post'
        ? [crossAttnNode, crossNorm, resCrossNode]
        : [crossNorm, crossAttnNode, resCrossNode]
    blockChildren.splice(spliceAt, 0, ...crossItems)
    blockOrderLabel =
      spec.norm_mode === 'post'
        ? 'SelfAttn → Norm → Res → CrossAttn → Norm → Res → FFN → Norm → Res'
        : 'Norm → SelfAttn → Res → Norm → CrossAttn → Res → Norm → FFN → Res'
  }

  const table = tableAt(spec, L)
  if (table) {
    const ts = findAny(idx, L, 'ple', 'text')
    const weights = ts.filter(t => t.name.includes('.ngram_embedding.') && t.name.endsWith('.weight'))
    const update = ts.filter(t => !t.name.includes('.ple_embedding.'))
    const common = { component: 'text' as const, layerIndex: L, is_expandable: false, default_detail_level: 1 as const }
    blockChildren.unshift({
      ...common, id: `layer_${L}_ngram_table`, kind: 'ngram_table', label: `N-gram table · L${L}`,
      sublabel: `${table.rows.toLocaleString('en-US')} × ${table.width}`,
      shape_str: `[${table.rows}, ${table.width}]`, evidence: weights[0]?.name ?? 'ple_layer_ids',
      description: `Hash token IDs for orders 2 through ${table.order} with ${table.headsPerOrder} heads per order. Concatenate the retrieved rows.`,
      tensors: weights.map(tref), ...resolveParamInfo(completeTable(table, weights) ? weights : [], table.rows * table.width),
    }, {
      ...common, id: `layer_${L}_ple_update`, kind: 'ple_update', label: 'Gated n-gram injection',
      sublabel: `Conv1d kernel ${table.kernel} · dilation ${table.order}`,
      description: 'Gate projected values with normalized stream queries and keys. Add the gated values and their causal convolution to the residual streams.',
      tensors: update.map(tref), ...resolveParamInfo(update, null),
    })
  }

  const isEncoder = spec.modality === 'encoder_only' || isSeq2SeqEnc
  const layerBlockNodeRaw: SemanticNode = {
    id: `layer_${L}_block`,
    kind: 'layer_block',
    label: `${isEncoder ? 'Encoder' : isSeq2SeqDec ? 'Decoder' : 'Transformer'} Block (Layer ${L})`,
    sublabel: blockOrderLabel,
    badge: 'BLOCK',
    layerIndex: L,
    component: comp,
    is_expandable: true,
    default_detail_level: 1,
    children: blockChildren,
  }

  const layersContainer: SemanticNode = {
    id: prefix ? `${prefix}layers_container` : 'layers_container',
    kind: 'layers_container',
    label: isEncoder
      ? `${numLayersInStack} × Encoder Blocks`
      : isSeq2SeqDec
        ? `${numLayersInStack} × Decoder Blocks`
        : `${numLayersInStack} × Repeated Transformer Blocks`,
    badge: `×${numLayersInStack}`,
    component: comp,
    is_expandable: true,
    default_detail_level: 1,
    children: [prefix ? scopeNode(layerBlockNodeRaw, prefix, comp) : layerBlockNodeRaw],
    description: isEncoder
      ? `Sequence of ${numLayersInStack} bidirectional Transformer encoder layers.`
      : `Sequence of ${numLayersInStack} Transformer decoder layers.`,
  }

  // Final Norm (optional on post-LN encoders without final_norm tensor)
  const finTs = findAny(idx, null, 'final_norm', comp)
  const includeFinNorm = !isEncoder || finTs.length > 0 || spec.norm_mode === 'pre'
  const finNormNode = includeFinNorm
    ? buildNorm2D(normDetected, {
        ...ioCtx,
        idPrefix: prefix ? `${prefix}final_norm` : 'final_norm',
        normLabelBase,
      })
    : undefined

  // Output Head (LM head, Masked LM, Classifier/Reranker, or Encoder Pooler)
  const lmHeadNode = buildIoHead2D(ioDetected, ioCtx)

  return { embNode, posEmbNode, layersContainer, finNormNode, lmHeadNode }
}

/**
 * Build Vision Encoder subtree via vertical `block.vision_tower` plugin.
 */
function buildVisionNodes(
  spec: ArchSpec,
  idx: TensorIndex,
  Lv: number,
  isStandalone: boolean
): SemanticNode[] {
  const detected = visionTowerBlock.detect({ spec, layerIdx: Lv, role: 'vision' })
  if (!detected) return []
  return buildVisionNodesList(detected, {
    spec,
    layerIdx: Lv,
    component: 'vision',
    idPrefix: `vision_layer_${Lv}`,
    hiddenSize: detected.hiddenSize,
    isCausal: false,
    isStandalone,
    helpers: {
      tref,
      findAny: (mod, c) => findAny(idx, mod.startsWith('vision_layer') || mod.startsWith('vision_norm') || mod.startsWith('vision_q') || mod.startsWith('vision_k') || mod.startsWith('vision_v') || mod.startsWith('vision_o') || mod.startsWith('vision_ls') || mod.startsWith('vision_gate') || mod.startsWith('vision_up') || mod.startsWith('vision_down') || mod.startsWith('vision_fc') ? Lv : null, mod, c ?? 'vision'),
      resolveParamInfo,
      getShapeStr,
      linearShapeStr,
    },
  })
}

function buildProjectorNode(spec: ArchSpec, idx: TensorIndex): SemanticNode | null {
  const detected = projectorBlock.detect({ spec })
  if (!detected || !detected.projector || !detected.vision) return null
  return buildProjector2D(detected, {
    spec,
    layerIdx: 0,
    component: 'projector',
    idPrefix: 'proj',
    hiddenSize: spec.hidden_size,
    isCausal: false,
    helpers: {
      tref,
      findAny: (mod, c) => findAny(idx, null, mod, c ?? 'projector'),
      resolveParamInfo,
      getShapeStr,
      linearShapeStr,
    },
  })
}

function buildMmFusionNode(spec: ArchSpec): SemanticNode | null {
  const detected = projectorBlock.detect({ spec })
  if (!detected) return null
  return buildMmFusion2D(detected, {
    spec,
    layerIdx: 0,
    component: 'projector',
    idPrefix: 'mm_fusion',
    hiddenSize: spec.hidden_size,
    isCausal: false,
    helpers: {
      tref,
      findAny: () => [],
      resolveParamInfo,
      getShapeStr,
      linearShapeStr,
    },
  })
}

/**
 * Build the complete semantic architecture tree for LLM, Pure Vision, or VLM models.
 */

/** Activation names as papers write them (SiLU, GELU (tanh), QuickGELU, ...) instead of SILU. */
export function prettyActivation(raw: string): string {
  const a = raw.toLowerCase()
  if (a === 'silu' || a === 'swish' || a === 'swiglu') return 'SiLU'
  if (a === 'gelu_pytorch_tanh' || a === 'gelu_new' || a === 'gelu_fast' || a === 'gelu_tanh' || a === 'geglu') return 'GELU (tanh)'
  if (a === 'quick_gelu') return 'QuickGELU'
  if (a.startsWith('gelu')) return 'GELU'
  if (a === 'relu2' || a === 'squared_relu') return 'ReLU²'
  if (a === 'relu') return 'ReLU'
  if (a === 'tanh') return 'Tanh'
  return raw.toUpperCase()
}

export function buildSemanticTree(
  spec: ArchSpec,
  rawTensors: TensorInfo[] = [],
  selectedLayer = 0,
  selectedVisionLayer = 0
): SemanticNode {
  const needsAnnotate = rawTensors.length > 0 && rawTensors.some(t => t.component === undefined)
  const tensors = needsAnnotate ? annotate(rawTensors) : rawTensors
  const idx = indexTensors(tensors)

  const ir = compileBlockGraphFromSpec(spec, { selectedLayer, selectedVisionLayer, tensors })
  const encoderTower = findBlockTower(ir, 'encoder')
  const decoderTower = findBlockTower(ir, 'decoder')

  // 0. Composable Domain-Subfamily Topology IR takes precedence over raw SafeTensors folders
  if (spec.subfamilyGraph) {
    return buildComposableSemanticTree(spec, tensors)
  }

  // 0b. Universal Structural SafeTensors Graph (unclassified checkpoints fallback)
  if (ir.isStructural && spec.structural) {
    return buildStructuralSemanticTree(spec)
  }

  // 1. Pure Vision Encoder
  if (spec.modality === 'vision' && spec.vision) {
    const visionChildren = buildVisionNodes(spec, idx, selectedVisionLayer, true)
    return {
      id: 'model_root',
      kind: 'model',
      label: spec.name,
      badge: spec.architecture,
      is_causal: false,
      component: 'vision',
      is_expandable: true,
      default_detail_level: 1,
      children: visionChildren,
      details: {
        modality: 'vision',
        total_params: spec.total_params,
        verified_params: spec.verified_params,
        estimated_params: spec.estimated_params,
        vision: spec.vision,
      },
    }
  }

  // 1b. Encoder-Decoder (with optional Vision + Projector, e.g. Florence-2, T5, Chronos-Bolt)
  if (ir.isEncoderDecoder && encoderTower && decoderTower) {
    const rootChildren: SemanticNode[] = []
    if (ir.hasVision && spec.vision) {
      rootChildren.push(...buildVisionNodes(spec, idx, selectedVisionLayer, false))
      if (spec.projector) {
        const projNode = buildProjectorNode(spec, idx)
        if (projNode) rootChildren.push(projNode)
      }
    }
    const enc = buildTextDecoderNodes(spec, idx, encoderTower.config?.selectedLayer ?? selectedLayer, {
      role: 'encoder',
      tower: encoderTower,
      idPrefix: 'enc_',
      includeHead: false,
    })
    const dec = buildTextDecoderNodes(spec, idx, decoderTower.config?.selectedLayer ?? selectedLayer, {
      role: 'decoder',
      tower: decoderTower,
      idPrefix: '',
      includeHead: true,
      crossOverEncoder: true,
    })
    rootChildren.push(enc.embNode)
    if (enc.posEmbNode) rootChildren.push(scopeNode(enc.posEmbNode, 'enc_', 'encoder'))
    rootChildren.push(enc.layersContainer)
    if (enc.finNormNode) rootChildren.push(enc.finNormNode)
    rootChildren.push(dec.embNode)
    if (dec.posEmbNode) rootChildren.push(dec.posEmbNode)
    rootChildren.push(dec.layersContainer)
    if (dec.finNormNode) rootChildren.push(dec.finNormNode)
    if (spec.encoder_decoder?.chronos) {
      dec.lmHeadNode.label = 'Quantile Forecast Head'
      dec.lmHeadNode.badge = 'FORECAST'
      const cc = spec.encoder_decoder.chronos
      dec.lmHeadNode.sublabel = `Predict ${cc.prediction_length ?? 'H'} steps × ${cc.num_quantiles ?? 'Q'} quantiles`
    }
    rootChildren.push(dec.lmHeadNode)

    return {
      id: 'model_root',
      kind: 'model',
      label: spec.name,
      badge: spec.architecture,
      is_causal: true,
      is_expandable: true,
      default_detail_level: 1,
      children: rootChildren,
      details: {
        modality: 'encoder_decoder',
        total_params: spec.total_params,
        active_params: spec.active_params,
        verified_params: spec.verified_params,
        estimated_params: spec.estimated_params,
        num_layers: spec.num_layers,
        hidden_size: spec.hidden_size,
        vocab_size: spec.vocab_size,
        context_length: spec.context_length,
        attention: spec.attention,
        encoder_decoder: spec.encoder_decoder,
        vision: spec.vision,
        projector: spec.projector,
      },
    }
  }

  // 2. VLM (Composite Vision + Projector + Text Decoder)
  if (spec.modality === 'vlm' && spec.vision && spec.fusion) {
    const visionChildren = buildVisionNodes(spec, idx, selectedVisionLayer, false)
    const projNode = spec.projector ? buildProjectorNode(spec, idx) : null
    const { embNode, posEmbNode, layersContainer, finNormNode, lmHeadNode } = buildTextDecoderNodes(
      spec,
      idx,
      selectedLayer
    )

    const rootChildren: SemanticNode[] = [...visionChildren]
    if (projNode) rootChildren.push(projNode)
    rootChildren.push(embNode)
    if (posEmbNode) rootChildren.push(posEmbNode)
    if (spec.fusion.strategy === 'token_concat') {
      const mmNode = buildMmFusionNode(spec)
      if (mmNode) rootChildren.push(mmNode)
    }
    rootChildren.push(layersContainer)
    if (finNormNode) rootChildren.push(finNormNode)
    rootChildren.push(lmHeadNode)

    return {
      id: 'model_root',
      kind: 'model',
      label: spec.name,
      badge: spec.architecture,
      is_expandable: true,
      default_detail_level: 1,
      children: rootChildren,
      details: {
        modality: 'vlm',
        total_params: spec.total_params,
        active_params: spec.active_params,
        verified_params: spec.verified_params,
        estimated_params: spec.estimated_params,
        num_layers: spec.num_layers,
        hidden_size: spec.hidden_size,
        vocab_size: spec.vocab_size,
        context_length: spec.context_length,
        attention: spec.attention,
        moe: spec.moe,
        vision: spec.vision,
        projector: spec.projector,
        fusion: spec.fusion,
      },
    }
  }

  // 3. Standard LLM Decoder or Encoder-Only Stack
  const { embNode, posEmbNode, layersContainer, finNormNode, lmHeadNode } = buildTextDecoderNodes(
    spec,
    idx,
    selectedLayer
  )
  const children: SemanticNode[] = [embNode]
  if (posEmbNode) children.push(posEmbNode)
  children.push(layersContainer)
  if (finNormNode) children.push(finNormNode)
  children.push(lmHeadNode)

  return {
    id: 'model_root',
    kind: 'model',
    label: spec.name,
    badge: spec.architecture,
    is_causal: spec.modality !== 'encoder_only',
    is_expandable: true,
    default_detail_level: 1,
    children,
    details: {
      modality: spec.modality,
      total_params: spec.total_params,
      active_params: spec.active_params,
      verified_params: spec.verified_params,
      estimated_params: spec.estimated_params,
      num_layers: spec.num_layers,
      hidden_size: spec.hidden_size,
      vocab_size: spec.vocab_size,
      context_length: spec.context_length,
      attention: spec.attention,
      moe: spec.moe,
    },
  }
}
