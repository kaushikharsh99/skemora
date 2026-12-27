import type { ArchSpec } from '../spec'
import type { DiagramLayout, LayoutedNode } from '../semantic/types'

export type StructuralNodeStatus = 'unchanged' | 'added' | 'removed' | 'resized' | 'changed'

export interface StructuralDiffEntry {
  key: string
  status: StructuralNodeStatus
  nodeA?: LayoutedNode
  nodeB?: LayoutedNode
  summary: string
}

export interface StructuralDiffSummary {
  entries: Map<string, StructuralDiffEntry>
  statusByNodeA: Map<string, StructuralNodeStatus>
  statusByNodeB: Map<string, StructuralNodeStatus>
  counts: Record<StructuralNodeStatus, number>
  ratioDeltas: Array<{ label: string; value: string }>
}

function normalizeNodeMatchKey(node: LayoutedNode): string {
  const normId = node.id
    .replace(/^vision_layer_\d+_/, 'vision_layer_X_')
    .replace(/^layer_\d+_/, 'layer_X_')
  return `${node.component ?? 'main'}|${node.kind}|${normId}`
}

function effectiveParams(n: LayoutedNode): number | null {
  return n.verified_params ?? n.params ?? n.estimated_params ?? null
}

function fmtDeltaRatio(a: number | null | undefined, b: number | null | undefined): string | null {
  if (!a || !b || a === b) return null
  const pct = ((b - a) / a) * 100
  const sign = pct > 0 ? '+' : ''
  return `${a.toLocaleString()} → ${b.toLocaleString()} (${sign}${pct.toFixed(0)}%)`
}

export function computeStructuralDiff(
  specA: ArchSpec,
  specB: ArchSpec,
  layoutA: DiagramLayout,
  layoutB: DiagramLayout,
): StructuralDiffSummary {
  const mapA = new Map<string, LayoutedNode>()
  const mapB = new Map<string, LayoutedNode>()
  for (const node of layoutA.allNodes.values()) {
    const key = normalizeNodeMatchKey(node)
    if (!mapA.has(key)) mapA.set(key, node)
  }
  for (const node of layoutB.allNodes.values()) {
    const key = normalizeNodeMatchKey(node)
    if (!mapB.has(key)) mapB.set(key, node)
  }

  const allKeys = new Set<string>([...mapA.keys(), ...mapB.keys()])
  const entries = new Map<string, StructuralDiffEntry>()
  const statusByNodeA = new Map<string, StructuralNodeStatus>()
  const statusByNodeB = new Map<string, StructuralNodeStatus>()
  const counts: Record<StructuralNodeStatus, number> = {
    unchanged: 0,
    added: 0,
    removed: 0,
    resized: 0,
    changed: 0,
  }

  for (const key of allKeys) {
    const a = mapA.get(key)
    const b = mapB.get(key)
    let status: StructuralNodeStatus = 'unchanged'
    let summary = 'Identical structure'

    if (a && !b) {
      status = 'removed'
      summary = `Only in model A (${a.label})`
    } else if (!a && b) {
      status = 'added'
      summary = `Added in model B (${b.label})`
    } else if (a && b) {
      const pA = effectiveParams(a)
      const pB = effectiveParams(b)
      const shapeChanged = (a.shape_str ?? '') !== (b.shape_str ?? '')
      const paramsChanged = pA !== null && pB !== null && pA !== pB
      const dtypeChanged = (a.dtype ?? '') !== (b.dtype ?? '')
      const causalChanged = a.is_causal !== b.is_causal
      const badgeChanged = (a.badge ?? '') !== (b.badge ?? '')
      if (shapeChanged || paramsChanged) {
        status = 'resized'
        const parts: string[] = []
        if (shapeChanged) parts.push(`${a.shape_str ?? '—'} → ${b.shape_str ?? '—'}`)
        if (paramsChanged) parts.push(fmtDeltaRatio(pA, pB) ?? 'param count changed')
        summary = parts.join(' · ')
      } else if (dtypeChanged || causalChanged || badgeChanged) {
        status = 'changed'
        const parts: string[] = []
        if (dtypeChanged) parts.push(`dtype ${a.dtype ?? '—'} → ${b.dtype ?? '—'}`)
        if (causalChanged) parts.push(`${a.is_causal ? 'causal' : 'bidir'} → ${b.is_causal ? 'causal' : 'bidir'}`)
        if (badgeChanged) parts.push(`${a.badge ?? '—'} → ${b.badge ?? '—'}`)
        summary = parts.join(' · ')
      }
    }

    counts[status] += 1
    entries.set(key, { key, status, nodeA: a, nodeB: b, summary })
    if (a) statusByNodeA.set(a.id, status)
    if (b) statusByNodeB.set(b.id, status)
  }

  const ratioDeltas: Array<{ label: string; value: string }> = []
  const layerDelta = fmtDeltaRatio(specA.num_layers, specB.num_layers)
  if (layerDelta) ratioDeltas.push({ label: 'Layers', value: layerDelta })
  const hiddenDelta = fmtDeltaRatio(specA.hidden_size, specB.hidden_size)
  if (hiddenDelta) ratioDeltas.push({ label: 'Hidden', value: hiddenDelta })
  const headDelta = fmtDeltaRatio(specA.attention?.num_heads, specB.attention?.num_heads)
  if (headDelta) ratioDeltas.push({ label: 'Heads', value: headDelta })
  const kvDelta = fmtDeltaRatio(specA.attention?.num_kv_heads, specB.attention?.num_kv_heads)
  if (kvDelta) ratioDeltas.push({ label: 'KV Heads', value: kvDelta })
  if (specA.attention?.kind !== specB.attention?.kind) {
    ratioDeltas.push({ label: 'Attention', value: `${specA.attention?.kind || '—'} → ${specB.attention?.kind || '—'}` })
  }

  return { entries, statusByNodeA, statusByNodeB, counts, ratioDeltas }
}

export { normalizeNodeMatchKey }
