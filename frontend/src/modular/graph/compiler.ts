/**
 * Unified BlockGraph IR Compiler (`src/modular/graph/compiler.ts`).
 *
 * Compiles `ModelEvidence` + `DetectionResult` + `ArchSpec` into ONE `BlockGraphIR`
 * covering all neural paradigms (Decoder LLM, MLA/MoE, Hybrid SSM Cycle, Encoder-Only,
 * Encoder-Decoder, Pure Vision, Dual-Tower VLM, DiT Multi-Branch, UNet Hourglass,
 * Audio Cascade, and Structural fallback checkpoints).
 */
import type { ConcreteTopologyNode, SubfamilyEngineIR } from '../../engine/domains/types'
import { deltaAt, isLayerMoe, usesRope, type ArchSpec, type StructuralModuleNode } from '../../engine/spec'
import { annotate } from '../../graph/mapping'
import type { TensorInfo } from '../../graph/types'
import type { BlockScheduleIR, DetectionResult, ModelEvidence, TensorEntry, TensorShapeMeta } from '../evidence/types'
import { createEvidenceFromFixtures } from '../evidence/loader'
import { resolveSolverIdForInput } from '../solvers/registry'
import type { SolverId } from '../solvers/types'
import type {
  BlockEdgeKind,
  BlockGraphEdge,
  BlockGraphIR,
  BlockGraphNode,
  BlockGraphTower,
  BlockMaskKind,
  BlockNodeRole,
  BlockTowerConfig,
  BlockTowerRole,
} from './types'

export interface CompileBlockGraphOptions {
  selectedLayer?: number
  selectedVisionLayer?: number
  selectedEncoderLayer?: number
}

function clampLayer(layer: number | undefined, count: number): number {
  const max = Math.max(0, count - 1)
  return Math.max(0, Math.min(max, layer ?? 0))
}

function buildTowerConfigVision(spec: ArchSpec, selectedVisionLayer: number): BlockTowerConfig | undefined {
  const v = spec.vision
  if (!v) return undefined
  const sel = clampLayer(selectedVisionLayer, v.num_layers)
  const isWindowed =
    v.attention.attention_mode === 'windowed_plus_full' &&
    !(v.attention.fullatt_block_indexes ?? []).includes(sel)
  const isBlockDiag = v.attention.attention_mode === 'block_diagonal'
  const maskMode: BlockMaskKind = isWindowed || isBlockDiag ? 'windowed' : 'bidirectional'

  return {
    selectedLayer: sel,
    hiddenSize: v.hidden_size,
    intermediateSize: v.intermediate_size,
    normType: v.norm_type,
    normMode: 'pre',
    positional: v.positional,
    usesRopeAtSelectedLayer: v.positional === 'rope_2d',
    attention: {
      kind: v.attention.kind,
      numHeads: v.attention.num_heads,
      numKvHeads: v.attention.num_kv_heads,
      headDim: v.attention.head_dim,
      isCausal: false,
      maskMode,
      slidingWindow: v.attention.window_size,
      qkNorm: v.attention.qk_norm,
      qkNormPerHead: true,
      bias: v.attention.bias,
      oProjBias: v.attention.bias,
      qkvFused: v.attention.qkv_fused,
      mla: null,
    },
    crossAttention: null,
    ffn: {
      gated: v.mlp_type === 'swiglu',
      activation: v.activation,
      isMoe: false,
      bias: v.mlp_type === 'mlp' && v.attention.bias,
    },
    head: {
      kind: 'vision_head',
      label: v.head_type,
      vocabSize: null,
      tiedEmbeddings: false,
      numLabels: v.num_labels,
    },
  }
}

function buildTowerConfigProjector(spec: ArchSpec): BlockTowerConfig | undefined {
  const p = spec.projector
  if (!p) return undefined
  return {
    selectedLayer: 0,
    hiddenSize: p.out_dim,
    intermediateSize: p.hidden_dim ?? p.out_dim,
    normType: p.has_norm ? spec.norm_type : 'none',
    normMode: 'pre',
    positional: 'nope',
    usesRopeAtSelectedLayer: false,
    attention: {
      kind: 'MHA',
      numHeads: 1,
      numKvHeads: 1,
      headDim: p.out_dim,
      isCausal: false,
      maskMode: 'bidirectional',
      slidingWindow: null,
      qkNorm: false,
      qkNormPerHead: false,
      bias: false,
      oProjBias: false,
      qkvFused: false,
      mla: null,
    },
    crossAttention: null,
    ffn: {
      gated: false,
      activation: p.activation ?? 'gelu',
      isMoe: false,
      bias: false,
    },
    head: {
      kind: 'none',
      label: p.kind,
      vocabSize: null,
      tiedEmbeddings: false,
      numLabels: null,
    },
  }
}

function resolveTextMaskMode(spec: ArchSpec, isCausal: boolean, selectedLayer: number): BlockMaskKind {
  if (!isCausal) {
    const sw = spec.attention.sliding_window
    const lt = spec.layer_types?.[selectedLayer]
    if (sw && (!lt || lt === 'sliding_attention')) return 'sliding_window'
    return 'bidirectional'
  }
  if (spec.modality === 'vlm' && spec.fusion?.image_token_bidirectional) {
    return 'prefix_bidirectional'
  }
  const lt = spec.layer_types?.[selectedLayer]
  if (lt === 'sliding_attention' || (!lt && spec.attention.sliding_window)) {
    return 'sliding_window'
  }
  return 'causal'
}

function resolveTextHead(spec: ArchSpec, role: 'encoder' | 'decoder'): BlockTowerConfig['head'] {
  if (spec.modality === 'encoder_decoder') {
    if (role === 'encoder') {
      return {
        kind: 'encoder_output',
        label: 'Encoder Memory States',
        vocabSize: null,
        tiedEmbeddings: false,
        numLabels: null,
      }
    }
    const isChronos = Boolean(spec.encoder_decoder?.chronos)
    return {
      kind: isChronos ? 'forecast_head' : 'lm_head',
      label: isChronos ? 'Quantile Forecast Head' : 'LM Head',
      vocabSize: spec.vocab_size,
      tiedEmbeddings: spec.tied_embeddings,
      numLabels: null,
    }
  }
  if (spec.modality === 'encoder_only') {
    const kind =
      spec.encoder_head_type === 'masked_lm'
        ? 'masked_lm'
        : spec.encoder_head_type === 'classifier'
          ? 'classifier'
          : 'pooler'
    return {
      kind,
      label:
        kind === 'masked_lm'
          ? 'Masked LM Head'
          : kind === 'classifier'
            ? 'Classification / Reranker Head'
            : 'Pooler / Sequence Output',
      vocabSize: spec.vocab_size,
      tiedEmbeddings: spec.tied_embeddings,
      numLabels: spec.num_labels ?? null,
    }
  }
  return {
    kind: 'lm_head',
    label: 'LM Head',
    vocabSize: spec.vocab_size,
    tiedEmbeddings: spec.tied_embeddings,
    numLabels: null,
  }
}

function toTensorInfoList(
  entries: TensorEntry[],
  tensorByName: Map<string, TensorInfo>
): TensorInfo[] {
  const out: TensorInfo[] = []
  for (const e of entries) {
    const hit = tensorByName.get(e.key)
    if (hit) {
      out.push(hit)
    } else {
      out.push({
        name: e.key,
        shape: e.shape ?? [],
        dtype: e.dtype ?? 'unknown',
        numel: e.numel ?? 0,
        bytes: 0,
        shard: e.shard,
        layer: e.layerIndex ?? null,
        module: e.relativeKey,
        category: 'weight',
        expert: null,
        is_verified_shape: Boolean(e.shape?.length),
      })
    }
  }
  return out
}

function filterTensorsByRegex(tensors: TensorInfo[], patterns: string[]): TensorInfo[] {
  if (!tensors.length || !patterns.length) return []
  const compiled = patterns
    .map(p => {
      try {
        return new RegExp(p, 'i')
      } catch {
        return null
      }
    })
    .filter((r): r is RegExp => Boolean(r))
  if (!compiled.length) return []
  return tensors.filter(t => compiled.some(rx => rx.test(t.name)))
}

function roleForComposableNode(node: ConcreteTopologyNode): BlockNodeRole {
  const ck = node.componentKind
  if (ck === 'dit_block') return 'dit'
  if (ck === 'unet_down') return 'unet_down'
  if (ck === 'unet_bottleneck') return 'unet_mid'
  if (ck === 'unet_up') return 'unet_up'
  if (ck === 'vae_encoder' || ck === 'vae_decoder') return 'vae'
  if (ck === 'rvq_codebook' || ck === 'vocoder_synth' || ck === 'audio_frontend') return 'audio_codec'
  if (ck === 'ssm_scan' || ck === 'linear_rnn') return 'ssm'
  if (ck === 'moe_router') return 'moe'
  switch (node.opKind) {
    case 'io':
      return 'input'
    case 'embed':
      return 'embed'
    case 'attention':
    case 'cross_attention':
      return 'attention'
    case 'ssm':
    case 'rnn':
      return 'ssm'
    case 'mlp':
      return 'mlp'
    case 'moe':
      return 'moe'
    case 'projector':
      return 'projector'
    case 'head':
      return 'head'
    default:
      return 'domain_stage'
  }
}

function primitiveForComposableNode(node: ConcreteTopologyNode): string | undefined {
  const ck = node.componentKind
  if (ck === 'dit_block') return 'prim.dit_block'
  if (ck === 'vae_encoder' || ck === 'vae_decoder') return 'prim.vae_codec'
  if (ck === 'unet_down' || ck === 'unet_bottleneck' || ck === 'unet_up') return 'prim.unet_stage'
  if (ck === 'ssm_scan' || ck === 'linear_rnn') return 'prim.ssm_hybrid'
  if (ck === 'moe_router') return 'prim.moe'
  if (ck === 'audio_frontend' || ck === 'rvq_codebook' || ck === 'vocoder_synth') return 'prim.audio_rvq'
  if (node.opKind === 'attention' || node.opKind === 'cross_attention') return 'prim.attention'
  if (node.opKind === 'projector') return 'prim.projector'
  if (node.opKind === 'embed') return 'prim.embed'
  if (node.opKind === 'head') return 'prim.head'
  return undefined
}

function towerRoleForComposableNode(node: ConcreteTopologyNode): BlockTowerRole {
  const ck = node.componentKind
  if (ck === 'vae_encoder' || ck === 'vae_decoder' || ck === 'rvq_codebook' || ck === 'vocoder_synth') {
    return 'codec'
  }
  if (ck === 'clip_text_encoder' || ck === 'timestep_schedule' || ck === 'audio_frontend' || node.column === 'left' || node.column === 'right') {
    return 'conditioning'
  }
  if (node.opKind === 'projector') return 'projector'
  return 'backbone'
}

function compileComposableSubfamilyGraph(params: {
  modelId: string
  archetypeId: string
  solverId: SolverId
  spec: ArchSpec
  ir: SubfamilyEngineIR
  schedule: BlockScheduleIR
  tensors: TensorInfo[]
  detection?: DetectionResult
}): BlockGraphIR {
  const { modelId, archetypeId, solverId, spec, ir, schedule, tensors, detection } = params
  const hasUnets = ir.nodes.some(
    n => n.componentKind === 'unet_down' || n.componentKind === 'unet_bottleneck' || n.componentKind === 'unet_up'
  )
  const effectiveSolver: SolverId = hasUnets ? 'hourglass' : solverId === 'hourglass' ? 'hourglass' : 'multi_branch'

  const nodes: BlockGraphNode[] = []
  const edges: BlockGraphEdge[] = []
  const towerMap = new Map<BlockTowerRole, BlockGraphTower>()
  const tensorBindingsByNodeId: Record<string, TensorInfo[]> = {}
  const claimedNames = new Set<string>()

  const getOrCreateTower = (role: BlockTowerRole): BlockGraphTower => {
    let t = towerMap.get(role)
    if (!t) {
      const labels: Record<BlockTowerRole, string> = {
        backbone: `${ir.domainLabel} Backbone`,
        conditioning: 'Conditioning & Prompts',
        codec: 'Latent / Audio Codec',
        projector: 'Cross-Modal Adapter',
        vision: 'Vision Encoder',
        encoder: 'Encoder',
        decoder: 'Decoder',
        auxiliary: 'Auxiliary Heads',
      }
      t = {
        id: `tower_${role}`,
        role,
        label: labels[role],
        solverId: effectiveSolver,
        layerCount: 0,
        nodeIds: [],
      }
      towerMap.set(role, t)
    }
    return t
  }

  for (let i = 0; i < ir.nodes.length; i++) {
    const cn = ir.nodes[i]
    const tRole = towerRoleForComposableNode(cn)
    const tower = getOrCreateTower(tRole)
    tower.layerCount = Math.max(tower.layerCount, cn.repeatCount || 1)
    tower.nodeIds.push(cn.id)

    const matched = filterTensorsByRegex(tensors, cn.tensorPatterns)
    for (const m of matched) claimedNames.add(m.name)
    tensorBindingsByNodeId[cn.id] = matched

    const subFlowIds = [`flow_${cn.id}`]
    if (cn.subSteps?.length) {
      for (let s = 0; s < cn.subSteps.length; s++) {
        const subId = `flow_${cn.id}_${cn.subSteps[s].id || s}`
        subFlowIds.push(subId)
      }
    }

    nodes.push({
      id: cn.id,
      towerId: tower.id,
      role: roleForComposableNode(cn),
      label: cn.label,
      sublabel: cn.badge,
      column: cn.column,
      primitiveId: primitiveForComposableNode(cn),
      componentKind: cn.componentKind,
      repeatCount: cn.repeatCount,
      layerRange: cn.repeatCount > 1 ? [0, cn.repeatCount - 1] : undefined,
      ports: {
        in: cn.opKind === 'io' ? [] : ['x'],
        out: cn.opKind === 'head' ? [] : ['y'],
      },
      atlasFlowIds: subFlowIds,
      claimedTensors: matched,
      metadata: {
        shapeStr: cn.shapeStr,
        previewKind: cn.previewKind,
        opKind: cn.opKind,
      },
    })
  }

  const idxById = new Map(ir.nodes.map((n, idx) => [n.id, idx]))
  for (let eIdx = 0; eIdx < ir.edges.length; eIdx++) {
    const e = ir.edges[eIdx]
    if (!idxById.has(e.from) || !idxById.has(e.to)) continue
    const sIdx = idxById.get(e.from)!
    const tIdx = idxById.get(e.to)!
    const isSkip = Math.abs(tIdx - sIdx) > 1
    const kind: BlockEdgeKind = isSkip
      ? 'skip'
      : e.dashed
        ? 'conditioning'
        : 'data'
    edges.push({
      id: `edge_${eIdx}_${e.from}_${e.to}`,
      source: e.from,
      target: e.to,
      sourcePort: 'y',
      targetPort: 'x',
      kind,
      label: e.label,
    })
  }

  // Fallback linear connectivity if an imported recipe omitted edges
  if (edges.length === 0 && nodes.length > 1) {
    for (let i = 1; i < nodes.length; i++) {
      edges.push({
        id: `edge_seq_${i - 1}_${i}`,
        source: nodes[i - 1].id,
        target: nodes[i].id,
        sourcePort: 'y',
        targetPort: 'x',
        kind: 'data',
      })
    }
  }

  const towers = Array.from(towerMap.values())
  const unmappedTensors = tensors.filter(t => !claimedNames.has(t.name)).map(t => t.name)
  const coverage = tensors.length > 0 ? Math.round(((tensors.length - unmappedTensors.length) / tensors.length) * 1000) / 10 : 0

  return {
    modelId,
    archetypeId,
    solverId: effectiveSolver,
    modality: spec.modality,
    hasVision: Boolean(towerMap.has('vision') || spec.modality === 'vision' || spec.modality === 'vlm'),
    hasProjector: Boolean(towerMap.has('projector')),
    hasEncoder: Boolean(towerMap.has('encoder')),
    hasDecoder: Boolean(towerMap.has('decoder')),
    isEncoderDecoder: spec.modality === 'encoder_decoder' || (towerMap.has('encoder') && towerMap.has('decoder')),
    isStructural: false,
    towers,
    nodes,
    edges,
    schedule,
    tensorBindingsByNodeId,
    unmappedTensors,
    tensorCoveragePct: coverage,
    domainClassification: detection?.classification ?? spec.domainClassification ?? null,
    subfamilyGraph: ir,
    perLayerSchedule: detection?.perLayerSchedule ?? spec.perLayerSchedule ?? null,
  }
}

function collectStructuralNodeTensors(node: StructuralModuleNode, byName: Map<string, TensorInfo>): TensorInfo[] {
  const out: TensorInfo[] = []
  const seen = new Set<string>()
  const walk = (n: StructuralModuleNode) => {
    for (const t of n.tensors ?? []) {
      if (seen.has(t.name)) continue
      seen.add(t.name)
      const hit = byName.get(t.name)
      out.push(
        hit ?? {
          name: t.name,
          shape: t.shape ?? [],
          dtype: t.dtype ?? 'unknown',
          numel: t.numel ?? 0,
          bytes: t.bytes ?? 0,
          shard: t.shard ?? '',
          layer: null,
          module: t.name,
          category: 'weight',
          expert: null,
          is_verified_shape: Boolean(t.shape?.length),
        }
      )
    }
    for (const name of n.memberTensorNames ?? []) {
      if (seen.has(name)) continue
      const hit = byName.get(name)
      if (!hit) continue
      seen.add(name)
      out.push(hit)
    }
    for (const c of n.children ?? []) walk(c)
  }
  walk(node)
  return out
}

function compileStructuralBlockGraph(params: {
  modelId: string
  archetypeId: string
  solverId: SolverId
  spec: ArchSpec
  schedule: BlockScheduleIR
  tensors: TensorInfo[]
  detection?: DetectionResult
}): BlockGraphIR {
  const { modelId, archetypeId, solverId, spec, schedule, tensors, detection } = params
  const root = spec.structural!.root
  const comps = root.children.length > 0 ? root.children : [root]
  const byName = new Map(tensors.map(t => [t.name, t]))

  const nodes: BlockGraphNode[] = []
  const edges: BlockGraphEdge[] = []
  const tensorBindingsByNodeId: Record<string, TensorInfo[]> = {}
  const claimed = new Set<string>()

  const towerConfig: BlockTowerConfig = {
    selectedLayer: 0,
    hiddenSize: spec.hidden_size,
    intermediateSize: spec.intermediate_size,
    normType: spec.norm_type,
    normMode: spec.norm_mode,
    positional: spec.positional,
    usesRopeAtSelectedLayer: false,
    attention: {
      kind: 'MHA',
      numHeads: 1,
      numKvHeads: 1,
      headDim: spec.hidden_size,
      isCausal: false,
      maskMode: 'bidirectional',
      slidingWindow: null,
      qkNorm: false,
      qkNormPerHead: false,
      bias: false,
      oProjBias: false,
      qkvFused: false,
      mla: null,
    },
    crossAttention: null,
    ffn: {
      gated: false,
      activation: spec.activation,
      isMoe: false,
      bias: false,
    },
    head: {
      kind: 'none',
      label: 'Checkpoint Output',
      vocabSize: null,
      tiedEmbeddings: false,
      numLabels: null,
    },
  }

  for (let i = 0; i < comps.length; i++) {
    const comp = comps[i]
    const bound = collectStructuralNodeTensors(comp, byName)
    for (const b of bound) claimed.add(b.name)
    tensorBindingsByNodeId[comp.id] = bound

    nodes.push({
      id: comp.id,
      towerId: 'tower_backbone',
      role: comp.opKind === 'norm' ? 'norm' : 'domain_stage',
      label: comp.name,
      sublabel: comp.shapeSummary || comp.opKind,
      ports: { in: i === 0 ? [] : ['x'], out: i === comps.length - 1 ? [] : ['y'] },
      atlasFlowIds: [`struct_comp_${i}`, `mod_${comp.id}`],
      claimedTensors: bound,
      metadata: {
        tensorCount: comp.tensorCount,
        params: comp.params,
      },
    })
    if (i > 0) {
      edges.push({
        id: `edge_struct_${i - 1}_${i}`,
        source: comps[i - 1].id,
        target: comp.id,
        sourcePort: 'y',
        targetPort: 'x',
        kind: 'data',
      })
    }
  }

  const unmappedTensors = tensors.filter(t => !claimed.has(t.name)).map(t => t.name)
  const coverage = tensors.length > 0 ? Math.round(((tensors.length - unmappedTensors.length) / tensors.length) * 1000) / 10 : 0

  return {
    modelId,
    archetypeId,
    solverId,
    modality: spec.modality,
    hasVision: false,
    hasProjector: false,
    hasEncoder: false,
    hasDecoder: false,
    isEncoderDecoder: false,
    isStructural: true,
    towers: [
      {
        id: 'tower_backbone',
        role: 'backbone',
        label: 'Checkpoint Modules',
        solverId,
        layerCount: comps.length,
        nodeIds: nodes.map(n => n.id),
        config: towerConfig,
      },
    ],
    nodes,
    edges,
    schedule,
    tensorBindingsByNodeId,
    unmappedTensors,
    tensorCoveragePct: coverage,
    domainClassification: detection?.classification ?? spec.domainClassification ?? null,
    subfamilyGraph: spec.subfamilyGraph ?? null,
    perLayerSchedule: detection?.perLayerSchedule ?? spec.perLayerSchedule ?? null,
  }
}

export function compileBlockGraph(
  evidence: ModelEvidence,
  detection: DetectionResult,
  spec: ArchSpec,
  opts?: CompileBlockGraphOptions
): BlockGraphIR {
  const tensors = evidence.inventory.tensors
  const solverId = resolveSolverIdForInput({
    root: { id: 'probe', kind: 'model', label: spec.name, is_expandable: false, default_detail_level: 1 },
    spec,
    state: {
      preset: 1,
      expandedIds: new Set(),
      collapsedIds: new Set(),
      selectedLayer: opts?.selectedLayer ?? 0,
      selectedVisionLayer: opts?.selectedVisionLayer ?? 0,
      activeStage: 'all',
      selectedNodeId: null,
      focusedNodeId: null,
    },
    schedule: evidence.schedule,
    archetypeId: detection.archetypeId,
  })

  if (spec.subfamilyGraph) {
    return compileComposableSubfamilyGraph({
      modelId: evidence.repoId,
      archetypeId: detection.archetypeId,
      solverId,
      spec,
      ir: spec.subfamilyGraph,
      schedule: evidence.schedule,
      tensors,
      detection,
    })
  }

  if (spec.modality === 'structural' && spec.structural) {
    return compileStructuralBlockGraph({
      modelId: evidence.repoId,
      archetypeId: detection.archetypeId,
      solverId: 'spine',
      spec,
      schedule: evidence.schedule,
      tensors,
      detection,
    })
  }

  const tensorByName = new Map(tensors.map(t => [t.name, t]))
  const globalTensorInfos = toTensorInfoList(evidence.schedule.globalTensors, tensorByName)
  const effectiveGlobal = globalTensorInfos.length > 0 ? globalTensorInfos : tensors.filter(t => t.layer === null || t.layer === undefined)
  const claimed = new Set<string>()
  const tensorBindingsByNodeId: Record<string, TensorInfo[]> = {}

  const claimByRegex = (nodeId: string, patterns: RegExp[], sourcePool: TensorInfo[] = tensors): TensorInfo[] => {
    const matched = sourcePool.filter(t => patterns.some(rx => rx.test(t.name)))
    for (const m of matched) claimed.add(m.name)
    tensorBindingsByNodeId[nodeId] = matched
    return matched
  }

  const hasLayerIndexData = Object.keys(evidence.schedule.layerTensorsByIndex).length > 0
  const claimLayerBand = (
    nodeId: string,
    layerIndices: number[],
    keyFilter: RegExp,
    opts?: { excludeClaimed?: boolean; recordClaimed?: boolean }
  ): TensorInfo[] => {
    const excludeClaimed = opts?.excludeClaimed ?? false
    const recordClaimed = opts?.recordClaimed ?? true
    const out: TensorInfo[] = []
    for (const idx of layerIndices) {
      const entries = evidence.schedule.layerTensorsByIndex[idx] ?? []
      for (const t of toTensorInfoList(entries, tensorByName)) {
        if (excludeClaimed && claimed.has(t.name)) continue
        if (keyFilter.test(t.name)) {
          out.push(t)
          if (recordClaimed) claimed.add(t.name)
        }
      }
    }
    if (out.length === 0 && !hasLayerIndexData) {
      // Fallback ONLY when layerTensorsByIndex isn't populated (e.g., config-only mode)
      for (const t of tensors) {
        if (excludeClaimed && claimed.has(t.name)) continue
        if (keyFilter.test(t.name)) {
          out.push(t)
          if (recordClaimed) claimed.add(t.name)
        }
      }
    }
    tensorBindingsByNodeId[nodeId] = out
    return out
  }

  const towers: BlockGraphTower[] = []
  const nodes: BlockGraphNode[] = []
  const edges: BlockGraphEdge[] = []

  const visionCfg = buildTowerConfigVision(spec, opts?.selectedVisionLayer ?? 0)
  const projCfg = spec.projector ? buildTowerConfigProjector(spec) : undefined
  let visionHeadNodeId: string | null = null
  let projectorOutNodeId: string | null = null

  // 1. Vision Tower (Pure Vision & VLM & Vision Enc-Dec)
  if (visionCfg && spec.vision) {
    const visTowerId = 'tower_vision'
    const visLayerCount = Math.max(1, spec.vision.num_layers)
    const visNodeIds: string[] = [
      'image_input',
      'patch_embed',
      'vision_norm_1',
      'vision_attention',
      'vision_norm_2',
      'vision_ffn',
      'vision_post_norm',
    ]
    const patchClaimed = claimByRegex('patch_embed', [/patch_embed|patch_embedding/i])
    const vAttnClaimed = claimByRegex('vision_attention', [/(visual|vision_model|vision_tower).*(attn|attention|qkv|q_proj|k_proj|v_proj|o_proj)/i])
    const vFfnClaimed = claimByRegex('vision_ffn', [/(visual|vision_model|vision_tower).*(mlp|fc1|fc2|gate_proj|up_proj|down_proj)/i])
    const vPostClaimed = claimByRegex('vision_post_norm', [/vision.*(post_layernorm|norm)|head\.probe/i])

    nodes.push(
      {
        id: 'image_input',
        towerId: visTowerId,
        role: 'input',
        label: 'Image Input',
        sublabel: `${spec.vision.image_size ?? 224}px`,
        ports: { in: [], out: ['pixels'] },
        atlasFlowIds: ['image_input'],
        claimedTensors: [],
      },
      {
        id: 'patch_embed',
        towerId: visTowerId,
        role: 'embed',
        label: 'Patch Embedding',
        sublabel: `${spec.vision.patch_size ?? 16}x${spec.vision.patch_width ?? spec.vision.patch_size ?? 16}`,
        primitiveId: 'prim.vision_tower',
        ports: { in: ['pixels'], out: ['x'] },
        atlasFlowIds: ['patch_embed', 'cls_pos_embed', 'vision_pre_norm'],
        claimedTensors: patchClaimed,
      },
      {
        id: 'vision_norm_1',
        towerId: visTowerId,
        role: 'norm',
        label: `Vision ${spec.vision.norm_type}`,
        primitiveId: 'prim.norm',
        repeatCount: visLayerCount,
        layerRange: [0, visLayerCount - 1],
        ports: { in: ['x'], out: ['x_norm'] },
        atlasFlowIds: ['vision_norm_1'],
        claimedTensors: [],
      },
      {
        id: 'vision_attention',
        towerId: visTowerId,
        role: 'attention',
        label: 'Vision Self-Attention',
        sublabel: `${spec.vision.attention.num_heads} heads`,
        primitiveId: 'prim.vision_tower',
        repeatCount: visLayerCount,
        layerRange: [0, visLayerCount - 1],
        ports: { in: ['x_norm'], out: ['attn_out'] },
        atlasFlowIds: [
          'vision_attention',
          'vision_qkv_proj',
          'vision_qk_norm',
          'vision_rope_2d',
          'vision_attn_scores_softmax',
          'vision_attn_context',
          'vision_o_proj',
          'vision_residual_1',
        ],
        claimedTensors: vAttnClaimed,
      },
      {
        id: 'vision_norm_2',
        towerId: visTowerId,
        role: 'norm',
        label: `Vision ${spec.vision.norm_type} 2`,
        primitiveId: 'prim.norm',
        repeatCount: visLayerCount,
        layerRange: [0, visLayerCount - 1],
        ports: { in: ['x'], out: ['x_norm2'] },
        atlasFlowIds: ['vision_norm_2'],
        claimedTensors: [],
      },
      {
        id: 'vision_ffn',
        towerId: visTowerId,
        role: 'mlp',
        label: 'Vision MLP',
        primitiveId: 'prim.mlp',
        repeatCount: visLayerCount,
        layerRange: [0, visLayerCount - 1],
        ports: { in: ['x_norm2'], out: ['ffn_out'] },
        atlasFlowIds: ['vision_mlp', 'vision_ffn_gate_up', 'vision_ffn_fc1', 'vision_ffn_down', 'vision_ffn_fc2', 'vision_residual_2'],
        claimedTensors: vFfnClaimed,
      },
      {
        id: 'vision_post_norm',
        towerId: visTowerId,
        role: 'head',
        label: spec.modality === 'vision' ? `Vision Head (${spec.vision.head_type})` : 'Vision Post-Norm',
        ports: { in: ['x'], out: ['z_vis'] },
        atlasFlowIds: spec.modality === 'vision' ? ['vision_post_norm', 'vision_head'] : ['vision_post_norm'],
        claimedTensors: vPostClaimed,
      }
    )

    for (let i = 1; i < visNodeIds.length; i++) {
      edges.push({
        id: `edge_vis_${i - 1}_${i}`,
        source: visNodeIds[i - 1],
        target: visNodeIds[i],
        kind: 'data',
      })
    }
    visionHeadNodeId = 'vision_post_norm'

    towers.push({
      id: visTowerId,
      role: 'vision',
      label: 'Vision Encoder',
      solverId: 'spine',
      layerCount: visLayerCount,
      nodeIds: visNodeIds,
      config: visionCfg,
    })
  }

  // 2. Projector Bridge Tower (VLMs & Multimodal Enc-Dec)
  if (projCfg && spec.projector) {
    const projTowerId = 'tower_projector'
    const projClaimed = claimByRegex('projector', [/merger|multi_modal_projector|mm_projector|visual.*proj/i])
    nodes.push({
      id: 'projector',
      towerId: projTowerId,
      role: 'projector',
      label: `Projector (${spec.projector.kind})`,
      sublabel: `${spec.projector.in_dim} -> ${spec.projector.out_dim}`,
      primitiveId: 'prim.projector',
      ports: { in: ['z_vis'], out: ['vis_tokens'] },
      atlasFlowIds: ['projector_merger', 'proj_spatial_merge', 'proj_pixel_unshuffle', 'proj_avg_pool', 'proj_mlp', 'proj_linear'],
      claimedTensors: projClaimed,
    })
    if (visionHeadNodeId) {
      edges.push({
        id: 'edge_vision_to_projector',
        source: visionHeadNodeId,
        target: 'projector',
        sourcePort: 'z_vis',
        targetPort: 'z_vis',
        kind: 'data',
      })
    }
    projectorOutNodeId = 'projector'
    towers.push({
      id: projTowerId,
      role: 'projector',
      label: `Projector (${spec.projector.kind.replace(/_/g, ' ')})`,
      solverId: 'dual_column',
      layerCount: 1,
      nodeIds: ['projector'],
      config: projCfg,
    })
  }

  const posEncoding: BlockTowerConfig['positional'] = spec.fusion?.mrope_section ? 'mrope' : spec.positional
  const gatedFfn = Boolean(spec.is_gated_mlp ?? ['silu', 'swiglu', 'geglu', 'reglu'].includes(spec.activation))

  const buildTextTowerNodes = (p: {
    towerId: string
    role: 'encoder' | 'decoder'
    idPrefix: string
    layers: number
    config: BlockTowerConfig
    includeCrossAttn: boolean
  }): string[] => {
    const { towerId, role, idPrefix, layers, config, includeCrossAttn } = p
    const tokensId = `${idPrefix}tokens_io`
    const embedId = `${idPrefix}embed_tokens`
    const norm1Id = `${idPrefix}norm_1`
    const attnId = `${idPrefix}attention`
    const crossId = `${idPrefix}cross_attention`
    const norm2Id = `${idPrefix}norm_2`
    const ffnId = `${idPrefix}ffn`
    const finalNormId = `${idPrefix}final_norm`
    const headId = `${idPrefix}lm_head`

    const embClaimed = claimByRegex(
      embedId,
      role === 'encoder' ? [/encoder.*embed|shared\.weight/i] : [/embed_tokens|wte|word_embeddings|decoder.*embed/i],
      effectiveGlobal
    )
    const finClaimed = claimByRegex(
      finalNormId,
      role === 'encoder' ? [/encoder\.(final_layer_norm|norm)/i] : [/(^|\.)(model\.)?(norm|final_layer_norm|ln_f)\.(weight|bias)/i],
      effectiveGlobal
    )
    const headClaimed = claimByRegex(
      headId,
      role === 'encoder' ? [/pooler|classifier|lm_head/i] : [/lm_head|output\.(weight|bias)|embed_out/i],
      effectiveGlobal
    )

    const allLayerIndices = Array.from({ length: layers }, (_, idx) => idx)
    const layerFilterPrefix =
      spec.modality === 'encoder_decoder'
        ? role === 'encoder'
          ? /encoder\./i
          : /decoder\./i
        : /.*/

    const attnRole: BlockNodeRole =
      spec.attention.kind === 'MLA'
        ? 'mla'
        : role === 'decoder' && deltaAt(spec, config.selectedLayer)
          ? 'ssm'
          : 'attention'
    const attnPrimId =
      attnRole === 'mla' ? 'prim.mla' : attnRole === 'ssm' ? 'prim.ssm_hybrid' : 'prim.attention'
    const ffnRole: BlockNodeRole = config.ffn.isMoe ? 'moe' : 'mlp'
    const ffnPrimId = ffnRole === 'moe' ? 'prim.moe' : 'prim.mlp'

    const attnClaimed = claimLayerBand(
      attnId,
      allLayerIndices,
      new RegExp(`${layerFilterPrefix.source}.*(attn|attention|q_proj|k_proj|v_proj|o_proj|qkv|linear_attn|mixer|mamba)`, 'i')
    )
    const ffnClaimed = claimLayerBand(
      ffnId,
      allLayerIndices,
      new RegExp(`${layerFilterPrefix.source}.*(mlp|ffn|gate_proj|up_proj|down_proj|fc1|fc2|experts|\\bwi(?:_\\d+)?\\b|\\bwo\\b)`, 'i'),
      { excludeClaimed: true }
    )
    const normClaimed = claimLayerBand(
      norm1Id,
      allLayerIndices,
      new RegExp(`${layerFilterPrefix.source}.*(norm|ln_)`, 'i')
    )

    const createdIds: string[] = [tokensId, embedId, norm1Id, attnId]
    nodes.push(
      {
        id: tokensId,
        towerId,
        role: 'input',
        label: role === 'encoder' ? 'Source Tokens' : 'Tokenized Input',
        ports: { in: [], out: ['ids'] },
        atlasFlowIds: role === 'encoder' && spec.modality === 'encoder_decoder' ? ['enc_input'] : ['input_tokens', 'tokenizer'],
        claimedTensors: [],
      },
      {
        id: embedId,
        towerId,
        role: 'embed',
        label: 'Token Embedding',
        primitiveId: 'prim.embed',
        ports: {
          in: role === 'decoder' && spec.modality === 'vlm' ? ['ids', 'vis_tokens'] : ['ids'],
          out: ['x'],
        },
        atlasFlowIds: role === 'encoder' && spec.modality === 'encoder_decoder' ? ['enc_input'] : ['embed_tokens'],
        claimedTensors: embClaimed,
      },
      {
        id: norm1Id,
        towerId,
        role: 'norm',
        label: `${config.normType} Pre-Attn`,
        primitiveId: 'prim.norm',
        repeatCount: layers,
        layerRange: [0, layers - 1],
        ports: { in: ['x'], out: ['x_norm'] },
        atlasFlowIds: role === 'encoder' && spec.modality === 'encoder_decoder' ? ['enc_attention'] : ['norm_1', 'post_attn_norm'],
        claimedTensors: normClaimed,
      },
      {
        id: attnId,
        towerId,
        role: attnRole,
        label: attnRole === 'mla' ? 'Multi-Head Latent Attention (MLA)' : attnRole === 'ssm' ? 'Hybrid SSM / Linear Mixer' : `Self-Attention (${config.attention.kind})`,
        primitiveId: attnPrimId,
        repeatCount: layers,
        layerRange: [0, layers - 1],
        ports: { in: ['x_norm'], out: ['attn_out'] },
        atlasFlowIds:
          role === 'encoder' && spec.modality === 'encoder_decoder'
            ? ['enc_attention']
            : [
                'attention',
                'qkv_proj',
                ...(config.attention.qkNorm ? ['qk_norm'] : []),
                ...(config.usesRopeAtSelectedLayer ? ['rope'] : []),
                ...(attnRole === 'mla' ? ['mla_latent_proj', 'mla_up_proj'] : []),
                ...(attnRole === 'ssm' ? ['delta_qkv', 'delta_conv', 'delta_state', 'delta_gate'] : []),
                'attn_scores_softmax',
                'attn_context',
                'o_proj',
                'residual_1',
              ],
        claimedTensors: attnClaimed,
      }
    )

    if (includeCrossAttn) {
      createdIds.push(crossId)
      const crossClaimed = claimLayerBand(crossId, allLayerIndices, /cross_attn|EncDecAttention|encoder_attn/i)
      nodes.push({
        id: crossId,
        towerId,
        role: 'attention',
        label: 'Cross-Attention',
        primitiveId: 'prim.attention',
        repeatCount: layers,
        layerRange: [0, layers - 1],
        ports: { in: ['attn_out', 'memory'], out: ['cross_out'] },
        atlasFlowIds: ['cross_attention'],
        claimedTensors: crossClaimed,
      })
    }

    createdIds.push(norm2Id, ffnId, finalNormId)
    nodes.push(
      {
        id: norm2Id,
        towerId,
        role: 'norm',
        label: `${config.normType} Pre-FFN`,
        primitiveId: 'prim.norm',
        repeatCount: layers,
        layerRange: [0, layers - 1],
        ports: { in: ['x'], out: ['x_norm2'] },
        atlasFlowIds: role === 'encoder' && spec.modality === 'encoder_decoder' ? ['enc_ffn'] : ['norm_2', 'post_ffn_norm'],
        claimedTensors: [],
      },
      {
        id: ffnId,
        towerId,
        role: ffnRole,
        label: ffnRole === 'moe' ? `Mixture of Experts (${spec.moe?.num_experts ?? 0}E Top-${spec.moe?.experts_per_tok ?? 2})` : `FFN (${config.ffn.activation})`,
        primitiveId: ffnPrimId,
        repeatCount: layers,
        layerRange: [0, layers - 1],
        ports: { in: ['x_norm2'], out: ['ffn_out'] },
        atlasFlowIds:
          role === 'encoder' && spec.modality === 'encoder_decoder'
            ? ['enc_ffn']
            : ffnRole === 'moe'
              ? ['ffn_or_moe', 'moe_router', 'moe_experts', 'residual_2']
              : ['ffn_or_moe', ...(config.ffn.gated ? ['ffn_gate_up', 'ffn_activation', 'ffn_down'] : ['ffn_fc1', 'ffn_fc2']), 'residual_2'],
        claimedTensors: ffnClaimed,
      },
      {
        id: finalNormId,
        towerId,
        role: 'norm',
        label: role === 'encoder' ? 'Encoder Final Norm' : `Final ${config.normType}`,
        primitiveId: 'prim.norm',
        ports: { in: ['x'], out: ['h_final'] },
        atlasFlowIds: role === 'encoder' && spec.modality === 'encoder_decoder' ? ['enc_ffn'] : ['final_norm'],
        claimedTensors: finClaimed,
      }
    )

    if (role !== 'encoder' || spec.modality !== 'encoder_decoder') {
      createdIds.push(headId)
      nodes.push({
        id: headId,
        towerId,
        role: 'head',
        label: config.head.label,
        primitiveId: 'prim.head',
        ports: { in: ['h_final'], out: ['logits'] },
        atlasFlowIds: ['lm_head', 'output_logits'],
        claimedTensors: headClaimed,
      })
    }

    // Heterogeneous variant summary nodes when SafeTensors detects staged_warmup / periodic_cycle
    if (evidence.schedule.variants.length >= 2) {
      for (const v of evidence.schedule.variants) {
        const varNodeId = `${idPrefix}variant_${v.variantId}`
        createdIds.push(varNodeId)
        const varTensors = claimLayerBand(varNodeId, v.layerIndices, layerFilterPrefix, { recordClaimed: false })
        nodes.push({
          id: varNodeId,
          towerId,
          parentId: ffnId,
          role: v.inferredLabel.toLowerCase().includes('moe')
            ? 'moe'
            : v.inferredLabel.toLowerCase().includes('delta') || v.inferredLabel.toLowerCase().includes('mamba')
              ? 'ssm'
              : 'domain_stage',
          label: `Schedule Variant ${v.variantId}: ${v.inferredLabel}`,
          sublabel: `${v.layerIndices.length} layers`,
          repeatCount: v.layerIndices.length,
          variantIndex: v.variantId,
          layerRange: [v.layerIndices[0] ?? 0, v.layerIndices[v.layerIndices.length - 1] ?? 0],
          ports: { in: ['x'], out: ['y'] },
          atlasFlowIds: ['attention', 'ffn_or_moe'],
          claimedTensors: varTensors,
        })
      }
    }

    const spineIds = createdIds.filter(id => !id.includes('variant_'))
    for (let i = 1; i < spineIds.length; i++) {
      edges.push({
        id: `edge_${towerId}_${i - 1}_${i}`,
        source: spineIds[i - 1],
        target: spineIds[i],
        kind: 'data',
      })
    }
    return createdIds
  }

  // 3. Text Encoder-Only / Encoder-Decoder / Decoder / VLM LLM Towers
  if (spec.modality === 'encoder_only') {
    const sel = clampLayer(opts?.selectedLayer, spec.num_layers)
    const encCfg: BlockTowerConfig = {
      selectedLayer: sel,
      hiddenSize: spec.hidden_size,
      intermediateSize: spec.intermediate_size,
      normType: spec.norm_type,
      normMode: spec.norm_mode,
      positional: posEncoding,
      usesRopeAtSelectedLayer: usesRope(spec, sel),
      attention: {
        kind: spec.attention.kind,
        numHeads: spec.attention.num_heads,
        numKvHeads: spec.attention.num_kv_heads,
        headDim: spec.attention.head_dim,
        isCausal: false,
        maskMode: resolveTextMaskMode(spec, false, sel),
        slidingWindow: spec.attention.sliding_window,
        qkNorm: spec.attention.qk_norm,
        qkNormPerHead: spec.attention.qk_norm_per_head !== false,
        bias: spec.attention.attention_bias,
        oProjBias: Boolean(spec.attention.o_proj_bias ?? spec.attention.attention_bias),
        qkvFused: Boolean(spec.attention.qkv_fused),
        mla: spec.attention.mla,
      },
      crossAttention: null,
      ffn: {
        gated: gatedFfn,
        activation: spec.activation,
        isMoe: isLayerMoe(spec, sel),
        bias: Boolean(spec.mlp_bias),
      },
      head: resolveTextHead(spec, 'encoder'),
    }
    const encNodeIds = buildTextTowerNodes({
      towerId: 'tower_encoder',
      role: 'encoder',
      idPrefix: '',
      layers: spec.num_layers,
      config: encCfg,
      includeCrossAttn: false,
    })
    towers.push({
      id: 'tower_encoder',
      role: 'encoder',
      label: 'Text Encoder',
      solverId: 'spine',
      layerCount: spec.num_layers,
      nodeIds: encNodeIds,
      config: encCfg,
    })
  } else if (spec.modality === 'encoder_decoder') {
    const ed = spec.encoder_decoder
    const encLayers = ed?.encoder_layers ?? spec.num_layers
    const decLayers = ed?.decoder_layers ?? spec.num_layers
    const selEnc = clampLayer(opts?.selectedEncoderLayer ?? opts?.selectedLayer, encLayers)
    const selDec = clampLayer(opts?.selectedLayer, decLayers)
    const encH = ed?.encoder_hidden_size ?? spec.hidden_size
    const decH = ed?.decoder_hidden_size ?? spec.hidden_size

    const encCfg: BlockTowerConfig = {
      selectedLayer: selEnc,
      hiddenSize: encH,
      intermediateSize: ed?.encoder_intermediate_size ?? spec.intermediate_size,
      normType: spec.norm_type,
      normMode: spec.norm_mode,
      positional: posEncoding,
      usesRopeAtSelectedLayer: usesRope(spec, selEnc),
      attention: {
        kind: spec.attention.kind,
        numHeads: ed?.encoder_heads ?? spec.attention.num_heads,
        numKvHeads: ed?.encoder_kv_heads ?? spec.attention.num_kv_heads,
        headDim: spec.attention.head_dim,
        isCausal: false,
        maskMode: 'bidirectional',
        slidingWindow: spec.attention.sliding_window,
        qkNorm: spec.attention.qk_norm,
        qkNormPerHead: spec.attention.qk_norm_per_head !== false,
        bias: spec.attention.attention_bias,
        oProjBias: Boolean(spec.attention.o_proj_bias ?? spec.attention.attention_bias),
        qkvFused: Boolean(spec.attention.qkv_fused),
        mla: null,
      },
      crossAttention: null,
      ffn: {
        gated: gatedFfn,
        activation: spec.activation,
        isMoe: false,
        bias: Boolean(spec.mlp_bias),
      },
      head: resolveTextHead(spec, 'encoder'),
    }

    const decCfg: BlockTowerConfig = {
      selectedLayer: selDec,
      hiddenSize: decH,
      intermediateSize: ed?.decoder_intermediate_size ?? spec.intermediate_size,
      normType: spec.norm_type,
      normMode: spec.norm_mode,
      positional: posEncoding,
      usesRopeAtSelectedLayer: usesRope(spec, selDec),
      attention: {
        kind: spec.attention.kind,
        numHeads: ed?.decoder_heads ?? spec.attention.num_heads,
        numKvHeads: ed?.decoder_kv_heads ?? spec.attention.num_kv_heads,
        headDim: spec.attention.head_dim,
        isCausal: true,
        maskMode: 'causal',
        slidingWindow: spec.attention.sliding_window,
        qkNorm: spec.attention.qk_norm,
        qkNormPerHead: spec.attention.qk_norm_per_head !== false,
        bias: spec.attention.attention_bias,
        oProjBias: Boolean(spec.attention.o_proj_bias ?? spec.attention.attention_bias),
        qkvFused: Boolean(spec.attention.qkv_fused),
        mla: spec.attention.mla,
      },
      crossAttention: {
        sourceTower: 'encoder',
        numHeads: ed?.decoder_heads ?? spec.attention.num_heads,
        numKvHeads: ed?.decoder_kv_heads ?? spec.attention.num_kv_heads,
        headDim: spec.attention.head_dim,
        everyLayer: true,
      },
      ffn: {
        gated: gatedFfn,
        activation: spec.activation,
        isMoe: false,
        bias: Boolean(spec.mlp_bias),
      },
      head: resolveTextHead(spec, 'decoder'),
    }

    const encNodeIds = buildTextTowerNodes({
      towerId: 'tower_encoder',
      role: 'encoder',
      idPrefix: 'enc_',
      layers: encLayers,
      config: encCfg,
      includeCrossAttn: false,
    })
    const decNodeIds = buildTextTowerNodes({
      towerId: 'tower_decoder',
      role: 'decoder',
      idPrefix: '',
      layers: decLayers,
      config: decCfg,
      includeCrossAttn: true,
    })

    if (projectorOutNodeId) {
      edges.push({
        id: 'edge_projector_to_encoder',
        source: projectorOutNodeId,
        target: 'enc_embed_tokens',
        kind: 'conditioning',
        label: 'Z_vis -> Encoder',
      })
    }

    edges.push({
      id: 'edge_encoder_to_decoder_cross_attn',
      source: 'enc_final_norm',
      target: 'cross_attention',
      sourcePort: 'h_final',
      targetPort: 'memory',
      kind: 'cross_attn',
      label: 'H_enc -> K,V_enc',
    })

    towers.push(
      {
        id: 'tower_encoder',
        role: 'encoder',
        label: 'Encoder Stack',
        solverId: 'dual_column',
        layerCount: encLayers,
        nodeIds: encNodeIds,
        config: encCfg,
      },
      {
        id: 'tower_decoder',
        role: 'decoder',
        label: 'Decoder Stack',
        solverId: 'dual_column',
        layerCount: decLayers,
        nodeIds: decNodeIds,
        config: decCfg,
      }
    )
  } else if (spec.modality === 'llm' || spec.modality === 'vlm') {
    const sel = clampLayer(opts?.selectedLayer, spec.num_layers)
    const crossLayers = spec.fusion?.strategy === 'cross_attention' ? spec.fusion.cross_attention_layers : []
    const isCrossVlm = spec.modality === 'vlm' && spec.fusion?.strategy === 'cross_attention'
    const decCfg: BlockTowerConfig = {
      selectedLayer: sel,
      hiddenSize: spec.hidden_size,
      intermediateSize: spec.intermediate_size,
      normType: spec.norm_type,
      normMode: spec.norm_mode,
      positional: posEncoding,
      usesRopeAtSelectedLayer: usesRope(spec, sel),
      attention: {
        kind: spec.attention.kind,
        numHeads: spec.attention.num_heads,
        numKvHeads: spec.attention.num_kv_heads,
        headDim: spec.attention.head_dim,
        isCausal: true,
        maskMode: resolveTextMaskMode(spec, true, sel),
        slidingWindow: spec.attention.sliding_window,
        qkNorm: spec.attention.qk_norm,
        qkNormPerHead: spec.attention.qk_norm_per_head !== false,
        bias: spec.attention.attention_bias,
        oProjBias: Boolean(spec.attention.o_proj_bias ?? spec.attention.attention_bias),
        qkvFused: Boolean(spec.attention.qkv_fused),
        mla: spec.attention.mla,
      },
      crossAttention: crossLayers.length
        ? {
            sourceTower: 'vision',
            numHeads: spec.attention.num_heads,
            numKvHeads: spec.attention.num_kv_heads,
            headDim: spec.attention.head_dim,
            everyLayer: false,
            layerIndexes: crossLayers,
          }
        : null,
      ffn: {
        gated: gatedFfn,
        activation: spec.activation,
        isMoe: isLayerMoe(spec, sel),
        bias: Boolean(spec.mlp_bias),
      },
      head: resolveTextHead(spec, 'decoder'),
    }

    const decNodeIds = buildTextTowerNodes({
      towerId: 'tower_decoder',
      role: 'decoder',
      idPrefix: '',
      layers: spec.num_layers,
      config: decCfg,
      includeCrossAttn: isCrossVlm,
    })

    if (projectorOutNodeId) {
      edges.push({
        id: 'edge_projector_to_decoder',
        source: projectorOutNodeId,
        target: isCrossVlm ? 'cross_attention' : 'embed_tokens',
        sourcePort: 'vis_tokens',
        targetPort: isCrossVlm ? 'memory' : 'vis_tokens',
        kind: isCrossVlm ? 'cross_attn' : 'conditioning',
        label: isCrossVlm ? 'K_vis, V_vis' : 'mm_fusion',
      })
    } else if (visionHeadNodeId) {
      edges.push({
        id: 'edge_vision_to_decoder',
        source: visionHeadNodeId,
        target: 'embed_tokens',
        kind: 'conditioning',
        label: 'mm_fusion',
      })
    }

    towers.push({
      id: 'tower_decoder',
      role: 'decoder',
      label: 'Text Decoder',
      solverId: spec.modality === 'vlm' ? 'dual_column' : deltaAt(spec, sel) ? 'cycle' : solverId,
      layerCount: spec.num_layers,
      nodeIds: decNodeIds,
      config: decCfg,
    })
  }

  const unmappedTensors = tensors.filter(t => !claimed.has(t.name)).map(t => t.name)
  const coverage = tensors.length > 0 ? Math.round(((tensors.length - unmappedTensors.length) / tensors.length) * 1000) / 10 : 0
  const hasVision = towers.some(t => t.role === 'vision')
  const hasProjector = towers.some(t => t.role === 'projector')
  const hasEncoder = towers.some(t => t.role === 'encoder')
  const hasDecoder = towers.some(t => t.role === 'decoder')

  return {
    modelId: evidence.repoId,
    archetypeId: detection.archetypeId,
    solverId,
    modality: spec.modality,
    hasVision,
    hasProjector,
    hasEncoder,
    hasDecoder,
    isEncoderDecoder: spec.modality === 'encoder_decoder',
    isStructural: false,
    towers,
    nodes,
    edges,
    schedule: evidence.schedule,
    tensorBindingsByNodeId,
    unmappedTensors,
    tensorCoveragePct: coverage,
    domainClassification: detection.classification ?? spec.domainClassification ?? null,
    subfamilyGraph: spec.subfamilyGraph ?? null,
    perLayerSchedule: detection.perLayerSchedule ?? spec.perLayerSchedule ?? null,
    ...(spec.side_branches?.length ? { sideBranches: spec.side_branches } : {}),
  }
}

/**
 * Fallback entry point for legacy spec-only callers (builds deterministic BlockScheduleIR
 * from raw spec + optional tensors and compiles through `compileBlockGraph`).
 */
export function compileBlockGraphFromSpec(
  spec: ArchSpec,
  opts?: CompileBlockGraphOptions & { tensors?: TensorInfo[] }
): BlockGraphIR {
  const rawTensors = opts?.tensors ?? []
  const tensors =
    rawTensors.length > 0 && rawTensors.some(t => t.component === undefined)
      ? annotate(rawTensors)
      : rawTensors

  const weightMap: Record<string, string> = {}
  const tensorMeta: Record<string, TensorShapeMeta> = {}
  for (const t of tensors) {
    weightMap[t.name] = t.shard || 'model.safetensors'
    if (t.shape && t.shape.length > 0) {
      tensorMeta[t.name] = { shape: t.shape, dtype: t.dtype ?? 'unknown' }
    }
  }

  const baseEvidence = createEvidenceFromFixtures({
    repoId: spec.name,
    weightMap,
    tensorMeta,
    safeTensorsSource: tensors.length > 0 ? 'local' : 'none',
  })
  const syntheticEvidence: ModelEvidence = {
    ...baseEvidence,
    schedule: {
      ...baseEvidence.schedule,
      layerCount: baseEvidence.schedule.layerCount || spec.num_layers,
      pattern: spec.layer_types?.length ? 'periodic_cycle' : baseEvidence.schedule.pattern,
    },
  }

  const archetypeId =
    spec.subfamilyGraph
      ? spec.subfamilyGraph.nodes.some(n => n.componentKind === 'unet_down')
        ? 'diffusion_unet'
        : spec.domainClassification?.domainFamily === 'audio'
          ? 'audio_cascade'
          : spec.subfamilyGraph.nodes.some(n => n.componentKind === 'dit_block')
            ? 'diffusion_dit'
            : 'composable_domain'
      : spec.modality === 'vlm'
        ? 'vlm_dual_tower'
        : spec.modality === 'vision'
          ? 'vision_backbone'
          : spec.modality === 'encoder_decoder'
            ? 'encoder_decoder'
            : spec.modality === 'encoder_only'
              ? 'encoder_only'
              : spec.delta
                ? 'hybrid_ssm'
                : 'decoder_llm'

  const syntheticDetection: DetectionResult = {
    level: spec.customArch ? 'custom' : spec.subfamilyGraph ? 'subfamily' : spec.modality === 'structural' ? 'structural' : 'archetype',
    archetypeId,
    subfamilyId: spec.domainClassification?.subfamilyId ?? spec.subfamilyGraph?.subfamilyId ?? 'text.causal_decoder',
    subfamilyTitle: spec.domainClassification?.subfamilyLabel ?? spec.subfamilyGraph?.subfamilyTitle ?? spec.architecture,
    domainFamily: spec.domainClassification?.domainFamily ?? spec.subfamilyGraph?.domainFamily ?? 'text',
    confidence: spec.domainClassification?.confidence ?? 'heuristic',
    classification: spec.domainClassification ?? {
      domainFamily: 'text',
      domainLabel: 'Language Model',
      subfamilyId: 'text.causal_decoder',
      subfamilyLabel: spec.architecture,
      archPluginId: null,
      inspectionMode: 'semantic_full',
      supportStage: 'semantic_full',
      confidence: 'heuristic',
      evidence: ['ArchSpec fallback'],
      generativeParadigms: [],
      trainingObjectives: [],
      taskHeads: [],
    },
    perLayerSchedule: spec.perLayerSchedule ?? {
      layerTypes: spec.layer_types ?? null,
      mlpLayerTypes: null,
      headsPerLayer: null,
      kvHeadsPerLayer: null,
      mtpLayerTypes: null,
      hasHeterogeneousSchedule: Boolean(spec.layer_types?.length),
    },
    customSpec: null,
    evidenceNotes: [],
  }

  return compileBlockGraph(syntheticEvidence, syntheticDetection, spec, opts)
}
