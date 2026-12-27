import type { LayoutedNode } from '../../../engine/semantic/types'

export type FilterPredicate =
  | { kind: 'dtype'; value: string }
  | { kind: 'params'; op: '>' | '>=' | '<' | '<=' | '='; value: number }
  | { kind: 'layer'; value: number }
  | { kind: 'expert'; value: number }
  | { kind: 'module'; value: string }
  | { kind: 'text'; value: string }

const SCALE_SUFFIX: Record<string, number> = {
  k: 1e3,
  m: 1e6,
  b: 1e9,
  t: 1e12,
}

function parseParamThreshold(raw: string): number | null {
  const m = /^(\d+(?:\.\d+)?)\s*([kmbt])?$/i.exec(raw.trim())
  if (!m) return null
  const base = Number(m[1])
  if (!Number.isFinite(base)) return null
  const mult = m[2] ? (SCALE_SUFFIX[m[2].toLowerCase()] ?? 1) : 1
  return base * mult
}

/**
 * Parse a space-separated query string into structured predicates.
 * Supports: dtype:BF16, params>10M, params<=1B, layer:0, expert:3, module:moe, plus free text.
 */
export function parseNodeFilterQuery(raw: string): FilterPredicate[] {
  const tokens = raw.trim().split(/\s+/).filter(Boolean)
  const preds: FilterPredicate[] = []
  for (const tok of tokens) {
    const lower = tok.toLowerCase()
    const paramMatch = /^params\s*(>=|<=|>|<|=|:)\s*(.+)$/i.exec(tok)
    if (paramMatch) {
      const opRaw = paramMatch[1]
      const val = parseParamThreshold(paramMatch[2])
      if (val !== null) {
        preds.push({ kind: 'params', op: (opRaw === ':' ? '=' : opRaw) as '>' | '>=' | '<' | '<=' | '=', value: val })
        continue
      }
    }
    const kv = /^(dtype|layer|expert|module|mod|kind):(.+)$/i.exec(tok)
    if (kv) {
      const key = kv[1].toLowerCase()
      const val = kv[2].trim()
      if (!val) continue
      if (key === 'dtype') {
        preds.push({ kind: 'dtype', value: val.toLowerCase() })
        continue
      }
      if (key === 'layer') {
        const n = Number(val)
        if (Number.isInteger(n) && n >= 0) {
          preds.push({ kind: 'layer', value: n })
          continue
        }
      }
      if (key === 'expert') {
        const n = Number(val)
        if (Number.isInteger(n) && n >= 0) {
          preds.push({ kind: 'expert', value: n })
          continue
        }
      }
      if (key === 'module' || key === 'mod' || key === 'kind') {
        preds.push({ kind: 'module', value: val.toLowerCase() })
        continue
      }
    }
    preds.push({ kind: 'text', value: lower })
  }
  return preds
}

function getNodeParams(node: LayoutedNode): number | null {
  if (node.verified_params != null) return node.verified_params
  if (node.params != null) return node.params
  if (node.estimated_params != null) return node.estimated_params
  return null
}

function compareNum(lhs: number, op: '>' | '>=' | '<' | '<=' | '=', rhs: number): boolean {
  if (op === '>') return lhs > rhs
  if (op === '>=') return lhs >= rhs
  if (op === '<') return lhs < rhs
  if (op === '<=') return lhs <= rhs
  return lhs === rhs
}

export function nodeMatchesPredicates(node: LayoutedNode, preds: FilterPredicate[]): boolean {
  if (preds.length === 0) return true
  for (const p of preds) {
    if (p.kind === 'dtype') {
      const nodeDtype = (node.dtype ?? '').toLowerCase()
      const tensorMatch = Boolean(node.tensors?.some(t => (t.dtype ?? '').toLowerCase().includes(p.value)))
      if (!nodeDtype.includes(p.value) && !tensorMatch) return false
      continue
    }
    if (p.kind === 'params') {
      const val = getNodeParams(node)
      if (val === null || !compareNum(val, p.op, p.value)) return false
      continue
    }
    if (p.kind === 'layer') {
      const idMatch = new RegExp(`(?:^|_)layer_${p.value}(?:_|$)`).test(node.id)
      if (node.layerIndex !== p.value && !idMatch) return false
      continue
    }
    if (p.kind === 'expert') {
      const idMatch = new RegExp(`(?:^|_)expert_${p.value}(?:_|$)`).test(node.id)
      if (node.expertIndex !== p.value && !idMatch) return false
      continue
    }
    if (p.kind === 'module') {
      const hay = `${node.kind} ${node.component ?? ''} ${node.badge ?? ''} ${node.id} ${node.label}`.toLowerCase()
      if (!hay.includes(p.value)) return false
      continue
    }
    const hay = `${node.label} ${node.id} ${node.kind} ${node.badge ?? ''} ${node.sublabel ?? ''} ${node.dtype ?? ''} ${node.evidence ?? ''}`.toLowerCase()
    if (!hay.includes(p.value)) return false
  }
  return true
}

/**
 * Compute matching node IDs for a predicate filter query (returns null when query is empty).
 */
export function filterLayoutNodes(
  allNodes: ReadonlyMap<string, LayoutedNode>,
  rawQuery: string,
): { matched: Set<string>; total: number; predicates: FilterPredicate[] } | null {
  const predicates = parseNodeFilterQuery(rawQuery)
  if (predicates.length === 0) return null
  const matched = new Set<string>()
  for (const [id, node] of allNodes) {
    if (nodeMatchesPredicates(node, predicates)) matched.add(id)
  }
  return { matched, total: allNodes.size, predicates }
}
