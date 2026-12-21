import type { ArchSpec, ParamSource, StructuralModuleNode } from '../spec'
import type { TensorInfo, TensorRef } from '../../graph/types'
import type {
  DetailPreset,
  DiagramLayout,
  SemanticNode,
  WorkspaceState,
} from '../semantic/types'
import type { ConcreteTopologyNode, PreviewMatrixKind } from './types'
import type { FlowAttentionMatrix, FlowStage, FlowStageRole } from '../semantic/flowSimulation'
import type { WalkthroughStep } from '../semantic/walkthroughSteps'
import { expandComposableNodeSteps, inferComponentKind } from '../../modular/primitives/composableExpander'
import { fmtShortParams, solveComposableDagLayout } from '../../modular/solvers'

function toTensorRef(t: TensorInfo): TensorRef {
  return {
    name: t.name,
    shape: t.shape,
    dtype: t.dtype,
    numel: t.numel,
    bytes: t.bytes,
    shard: t.shard,
  }
}

function mapOpKindToSemanticKind(opKind: ConcreteTopologyNode['opKind']): SemanticNode['kind'] {
  switch (opKind) {
    case 'attention':
      return 'attention'
    case 'cross_attention':
      return 'cross_attention'
    case 'moe':
      return 'moe'
    case 'projector':
      return 'projector'
    default:
      return 'structural_component'
  }
}

const SHORT_OP_BADGE: Record<string, string> = {
  CROSS_ATTENTION: 'X-ATTN',
  ATTENTION: 'ATTN',
  TIMESTEP_SCHEDULE: 'TIME',
  RENDERER: 'RENDER',
  SAMPLER: 'SAMPLE',
  PROJECTOR: 'PROJ',
  CONDITION: 'COND',
  SPATIAL: '3D',
  FIELD: 'FIELD',
  GRAPH: 'GRAPH',
  EMBEDDING: 'EMBED',
  LINEAR_RNN: 'RNN',
  SSM_SCAN: 'SSM',
  VOCODER: 'AUDIO',
  POLICY: 'ACTION',
  DYNAMICS: 'WORLD',
}

function compactOpBadge(opKind: string): string {
  const up = opKind.toUpperCase()
  return SHORT_OP_BADGE[up] || (up.length > 8 ? up.slice(0, 7) : up)
}

function mapInnerBlockKind(kind: string): SemanticNode['kind'] {
  switch (kind) {
    case 'norm':
      return 'norm_1'
    case 'attn':
      return 'attention'
    case 'cross_attn':
      return 'cross_attention'
    case 'ffn':
      return 'ffn'
    case 'residual':
      return 'residual_add_1'
    default:
      return 'structural_module'
  }
}

function buildModuleChildNodes(
  node: ConcreteTopologyNode,
  matchedTensors: TensorInfo[]
): SemanticNode[] {
  const badge = compactOpBadge(node.opKind)
  const items = node.innerBlocks?.length
    ? node.innerBlocks
    : node.subModules.map((subName, idx) => ({
        idSuffix: `mod_${idx}`,
        label: subName,
        sublabel: undefined as string | undefined,
        kind: 'structural_module',
        expandable: false,
      }))

  const children: SemanticNode[] = items.map((blk, idx) => {
    const matched = matchedTensors[idx]
    const subId = `${node.id}__mod_${idx}`
    const tRefs = matched ? [toTensorRef(matched)] : undefined
    const derivedShape = matched?.shape ? `[${matched.shape.join(' x ')}]` : node.shapeStr
    return {
      id: subId,
      kind: node.innerBlocks?.length ? mapInnerBlockKind(blk.kind) : 'structural_module',
      label: blk.label,
      sublabel: blk.sublabel ?? (matched?.shape ? `[${matched.shape.join(' x ')}]` : idx === 0 ? node.shapeStr : undefined),
      badge: node.innerBlocks?.length ? compactOpBadge(blk.kind) : badge,
      shape_str: derivedShape,
      dtype: matched?.dtype ?? null,
      params: matched?.numel ?? null,
      verified_params: matched?.numel ?? null,
      param_source: (matched?.numel ? 'safetensors' : 'unknown') as ParamSource,
      tensors: tRefs,
      is_expandable: Boolean(blk.expandable),
      default_detail_level: 2,
      description: node.summary,
      details: {
        idSuffix: blk.idSuffix,
        formula: node.formula,
        opKind: node.opKind,
      },
    }
  })

  if (matchedTensors.length > items.length) {
    for (const extra of matchedTensors.slice(items.length, items.length + 5)) {
      const leaf = extra.name.split('.').pop() || extra.name
      children.push({
        id: `${node.id}__tensor_${extra.name.replace(/[^A-Za-z0-9_]/g, '_')}`,
        kind: 'structural_module',
        label: leaf,
        sublabel: extra.dtype ?? undefined,
        shape_str: extra.shape ? `[${extra.shape.join(' x ')}]` : null,
        dtype: extra.dtype,
        params: extra.numel,
        verified_params: extra.numel,
        param_source: extra.numel ? 'safetensors' : 'unknown',
        tensors: [toTensorRef(extra)],
        is_expandable: false,
        default_detail_level: 3,
      })
    }
  }

  return children
}

export function buildComposableSemanticTree(spec: ArchSpec, tensors: TensorInfo[] = []): SemanticNode {
  const ir = spec.subfamilyGraph!
  const children: SemanticNode[] = ir.nodes.map((node, idx) => {
    const matchers = node.tensorPatterns.map(pat => {
      try {
        const re = new RegExp(pat, 'i')
        return (name: string) => re.test(name)
      } catch {
        const low = pat.toLowerCase()
        return (name: string) => name.toLowerCase().includes(low)
      }
    })
    const matched = matchers.length
      ? tensors.filter(t => matchers.some(fn => fn(t.name)))
      : []

    let verifiedParams: number | null = node.verifiedParams
    if (verifiedParams == null && matched.length > 0) {
      let total = 0
      let ok = false
      for (const t of matched) {
        if (t.category !== 'quant_scale' && t.numel != null && t.is_verified_shape !== false) {
          total += t.numel
          ok = true
        }
      }
      if (ok) verifiedParams = total
    }

    const pText = fmtShortParams(verifiedParams)
    const subParts = [
      node.repeatCount > 1 ? `${node.repeatCount}x blocks` : null,
      node.shapeStr,
      pText ? `${pText} verified` : null,
    ].filter(Boolean)

    const childNodes = buildModuleChildNodes(node, matched)
    const semKind = node.repeatCount > 1 ? 'structural_repeat' : mapOpKindToSemanticKind(node.opKind)
    const compKind = inferComponentKind(node, ir)

    return {
      id: node.id,
      kind: semKind,
      label: node.label,
      sublabel: subParts.join(' · '),
      badge: node.badge,
      shape_str: node.shapeStr,
      params: verifiedParams ?? node.params,
      verified_params: verifiedParams,
      param_source: verifiedParams != null ? 'safetensors' : node.paramSource,
      tensors: matched.slice(0, 12).map(toTensorRef),
      children: childNodes,
      is_expandable: childNodes.length > 0,
      default_detail_level: idx === 0 || idx === ir.nodes.length - 1 ? 1 : 2,
      description: `${node.summary} Formula: ${node.formula}`,
      evidence: matched.length > 0 ? `${matched.length} verified SafeTensors matched` : 'Derived from family/subfamily config schema',
      details: {
        domainFamily: ir.domainFamily,
        subfamilyId: ir.subfamilyId,
        componentKind: compKind,
        opKind: node.opKind,
        column: node.column,
        repeatCount: node.repeatCount,
        formula: node.formula,
        previewKind: node.previewKind,
      },
    }
  })

  return {
    id: 'model_root',
    kind: 'model',
    label: spec.name,
    badge: ir.subfamilyTitle,
    is_causal: false,
    is_expandable: true,
    default_detail_level: 1,
    children,
    details: {
      domainFamily: ir.domainFamily,
      domainLabel: ir.domainLabel,
      subfamilyId: ir.subfamilyId,
      subfamilyTitle: ir.subfamilyTitle,
      total_params: spec.total_params,
      verified_params: spec.verified_params,
      composableEdges: ir.edges,
    },
  }
}

export function computeComposableDiagramLayout(
  root: SemanticNode,
  spec: ArchSpec,
  state: WorkspaceState
): DiagramLayout {
  return solveComposableDagLayout({ root, spec, state })
}

function buildPreviewMatrixForKind(kind: PreviewMatrixKind): FlowAttentionMatrix {
  const size = 6
  const labels = Array.from({ length: size }, (_, i) => `s${i}`)
  const mask: FlowAttentionMatrix['mask'] =
    kind === 'causal'
      ? 'causal'
      : kind === 'sliding_window'
        ? 'sliding_window'
        : kind === 'windowed_vision'
          ? 'windowed'
          : kind === 'prefix_bidirectional'
            ? 'prefix_bidirectional'
            : kind === 'cross_attention'
              ? 'cross_attention'
              : 'bidirectional'

  const weights = Array.from({ length: size }, (_, r) =>
    Array.from({ length: size }, (_, c) => {
      if (mask === 'causal' && c > r) return 0
      if (mask === 'sliding_window' && (c > r || r - c > 2)) return 0
      if (mask === 'windowed' && Math.floor(r / 3) !== Math.floor(c / 3)) return 0
      if (mask === 'prefix_bidirectional' && r >= 2 && c > r) return 0
      const dist = Math.abs(r - c)
      return Number(Math.max(0.05, 0.9 - dist * 0.16).toFixed(3))
    })
  )

  return {
    size,
    mask,
    weights,
    rowLabels: labels,
    colLabels: labels.map((_, i) => (kind === 'cross_attention' ? `e${i}` : `s${i}`)),
  }
}

function roleForOp(opKind: ConcreteTopologyNode['opKind']): FlowStageRole {
  switch (opKind) {
    case 'io':
      return 'input'
    case 'embed':
      return 'tokenizer'
    case 'conv':
    case 'renderer':
      return 'vision'
    case 'projector':
    case 'moe':
    case 'sampler':
      return 'adapter'
    case 'head':
      return 'output'
    case 'pool':
    case 'memory':
      return 'aggregate'
    default:
      return 'activation'
  }
}

export function collectStructuralTensors(spec: ArchSpec, explicitTensors: TensorInfo[] = []): TensorRef[] {
  if (explicitTensors.length > 0) return explicitTensors.map(toTensorRef)
  if (!spec.structural?.root) return []
  const out: TensorRef[] = []
  const seen = new Set<string>()
  const walk = (n: StructuralModuleNode) => {
    for (const t of n.tensors ?? []) {
      if (!seen.has(t.name)) {
        seen.add(t.name)
        out.push(t)
      }
    }
    for (const c of n.children ?? []) walk(c)
  }
  walk(spec.structural.root)
  return out
}

export function buildComposableFlowTimeline(spec: ArchSpec, preset: DetailPreset = 3): FlowStage[] {
  const ir = spec.subfamilyGraph!
  const stages: FlowStage[] = []

  for (let i = 0; i < ir.nodes.length; i++) {
    const node = ir.nodes[i]
    const prevEdges = ir.edges.filter(e => e.to === node.id).map(e => e.from)
    const nextEdges = ir.edges.filter(e => e.from === node.id).map(e => e.to)
    const fallbackPrev = prevEdges.length ? prevEdges : (i > 0 ? [ir.nodes[i - 1].id] : [])
    const fallbackNext = nextEdges.length ? nextEdges : (i < ir.nodes.length - 1 ? [ir.nodes[i + 1].id] : [])
    const expanded = expandComposableNodeSteps(node, ir, spec, { prevIds: fallbackPrev, nextIds: fallbackNext }, i, ir.nodes.length)

    if (preset === 1) {
      const first = expanded[0]
      const kind = inferComponentKind(node, ir)
      stages.push({
        id: `flow_${node.id}`,
        title: node.label,
        subtitle: `${node.badge} · ${node.summary}`,
        formula: node.formula,
        role: roleForOp(node.opKind),
        animationKind: first?.animationKind ?? 'norm',
        targetNodeIds: [node.id],
        edgeFlowFromIds: fallbackPrev,
        edgeFlowToIds: fallbackNext,
        tensorShape: node.shapeStr,
        attentionMatrix:
          node.opKind === 'attention' || node.opKind === 'cross_attention' || node.opKind === 'graph_mp'
            ? buildPreviewMatrixForKind(node.previewKind)
            : undefined,
        minPreset: 1,
        dwell: node.repeatCount > 1 ? Math.min(4, 1 + node.repeatCount * 0.12) : 1.3,
        layerRange: node.repeatCount > 1 ? [0, node.repeatCount - 1] : undefined,
        richMeta: {
          chapter: `${ir.domainLabel} · Stage ${i + 1}/${ir.nodes.length}`,
          headline: node.label,
          body: [node.summary, first?.richMeta.body[1] ?? `Tensor shape ${node.shapeStr} feeding downstream stages.`],
          legend: first?.richMeta.legend ?? [{ role: 'weight', text: `${node.badge} weights and parameters.` }],
          analogy: first?.richMeta.analogy,
          visualKind: first?.richMeta.visualKind,
          componentKind: kind,
          repeatCount: node.repeatCount,
          tensorPatterns: node.tensorPatterns,
          flopsEstimate: first?.richMeta.flopsEstimate ?? null,
        },
      })
      continue
    }

    expanded.forEach((step, sIdx) => {
      const targetModId = sIdx < node.subModules.length ? `${node.id}__mod_${sIdx}` : null
      const prevStepId = sIdx === 0 ? fallbackPrev.map(id => `flow_${id}`) : [expanded[sIdx - 1].id]
      const nextStepId = sIdx === expanded.length - 1 ? fallbackNext.map(id => `flow_${id}`) : [expanded[sIdx + 1].id]
      stages.push({
        id: step.id,
        title: step.title,
        subtitle: step.subtitle,
        formula: step.formula,
        role: step.role,
        animationKind: step.animationKind,
        targetNodeIds: targetModId ? [node.id, targetModId] : [node.id],
        edgeFlowFromIds: prevStepId,
        edgeFlowToIds: nextStepId,
        tensorShape: step.tensorShape,
        attentionMatrix:
          step.animationKind === 'softmax'
            ? buildPreviewMatrixForKind(step.previewKind ?? node.previewKind)
            : undefined,
        minPreset: 2,
        dwell: step.dwell,
        layerRange: step.layerRange,
        richMeta: step.richMeta,
      })
    })
  }

  return stages
}

export function buildComposableWalkthroughSteps(spec: ArchSpec, explicitTensors: TensorInfo[] = []): WalkthroughStep[] {
  const ir = spec.subfamilyGraph!
  const tensors = collectStructuralTensors(spec, explicitTensors)
  const steps: WalkthroughStep[] = []
  let prevShape = ir.inputLabel

  for (let i = 0; i < ir.nodes.length; i++) {
    const node = ir.nodes[i]
    const prevEdges = ir.edges.filter(e => e.to === node.id).map(e => e.from)
    const nextEdges = ir.edges.filter(e => e.from === node.id).map(e => e.to)
    const expanded = expandComposableNodeSteps(node, ir, spec, { prevIds: prevEdges, nextIds: nextEdges }, i, ir.nodes.length)

    for (const step of expanded) {
      const pats = step.richMeta.tensorPatterns ?? node.tensorPatterns
      const matched = pats.length
        ? tensors.filter(t => pats.some(pat => {
            try { return new RegExp(pat, 'i').test(t.name) } catch { return t.name.toLowerCase().includes(pat.toLowerCase()) }
          }))
        : []
      const matrix = buildPreviewMatrixForKind(step.previewKind ?? node.previewKind)
      steps.push({
        id: step.id,
        phase: step.richMeta.chapter,
        title: step.title,
        nodeId: node.id,
        component:
          node.opKind === 'io'
            ? 'io'
            : node.opKind === 'conv' || node.opKind === 'renderer'
              ? 'vision'
              : node.opKind === 'projector'
                ? 'projector'
                : node.opKind === 'head'
                  ? 'head'
                  : 'text',
        summary: step.richMeta.body.join(' '),
        formula: step.formula,
        inputShape: prevShape,
        outputShape: step.tensorShape,
        pills: [
          { label: node.badge, role: 'dim' },
          { label: ir.subfamilyId, role: 'aggregate' },
          ...node.subModules.slice(0, 2).map(m => ({ label: m, role: 'weights' as const })),
        ],
        tensors: matched.slice(0, 8).map(t => ({
          name: t.name,
          shape: t.shape,
          dtype: t.dtype,
          numel: t.numel,
          verified: Boolean(t.shape),
        })),
        flopsPerToken: step.richMeta.flopsEstimate ?? null,
        kvCacheBytesPerToken: null,
        maskMode:
          node.opKind === 'attention' || node.opKind === 'cross_attention'
            ? node.previewKind === 'causal'
              ? 'causal'
              : node.previewKind === 'sliding_window'
                ? 'sliding_window'
                : node.previewKind === 'prefix_bidirectional'
                  ? 'prefix_bidirectional'
                  : node.previewKind === 'cross_attention'
                    ? 'cross_attention'
                    : 'bidirectional'
            : undefined,
        previewMatrix: {
          name: `${step.title} Slice`,
          values: matrix.weights,
          rowLabels: matrix.rowLabels,
          columnLabels: matrix.colLabels,
          formula: step.formula,
        },
      })
      prevShape = step.tensorShape
    }
  }

  return steps
}
