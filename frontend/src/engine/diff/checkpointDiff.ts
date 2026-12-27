/**
 * Header-only structural tensor-level diff between two checkpoints or revisions.
 * Designed so optional weight-value delta statistics (`valueStats`) can be attached
 * later when a byte-level tensor reader is provided, without fabricating values.
 */
import type { TensorInfo } from '../../graph/types'

export type TensorDiffKind =
  | 'added'
  | 'removed'
  | 'renamed'
  | 'shape_changed'
  | 'dtype_changed'
  | 'shard_moved'
  | 'unchanged'

export interface TensorValueDeltaStats {
  l2Norm?: number
  cosineSimilarity?: number
  signAgreement?: number
  maxAbsDiff?: number
}

export interface TensorDiffEntry {
  kind: TensorDiffKind
  name: string
  /** Populated when `kind === 'renamed'`. */
  previousName?: string
  layer: number | null
  leftShape: number[] | null
  rightShape: number[] | null
  leftDtype: string | null
  rightDtype: string | null
  leftShard: string | null
  rightShard: string | null
  /** Optional weight-level delta metrics (always omitted for header-only structural diffs). */
  valueStats?: TensorValueDeltaStats
}

export interface LayerDiffCounts {
  added: number
  removed: number
  modified: number
}

export interface CheckpointDiffSummary {
  totalLeft: number
  totalRight: number
  addedCount: number
  removedCount: number
  renamedCount: number
  shapeChangedCount: number
  dtypeChangedCount: number
  shardMovedCount: number
  unchangedCount: number
  entries: TensorDiffEntry[]
  layerChanges: Record<string, LayerDiffCounts>
}

function shapesEqual(a: number[] | null, b: number[] | null): boolean {
  if (a === b) return true
  if (!a || !b || a.length !== b.length) return false
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false
  return true
}

function normalizeRenameKey(t: TensorInfo): string {
  // Strip common outer container prefixes so e.g. `language_model.model.layers.0.q_proj.weight`
  // pairs heuristically with `model.layers.0.q_proj.weight` when shape + dtype match exactly.
  const stripped = t.name.replace(/^(?:language_model\.|transformer\.|backbone\.|model\.model\.)+/, '')
  const shapeKey = t.shape ? t.shape.join('x') : 'nos'
  const dtypeKey = (t.dtype ?? 'nod').toUpperCase()
  return `${stripped}::${shapeKey}::${dtypeKey}`
}

function normalizeLeafRenameKey(t: TensorInfo): string {
  const parts = t.name.split('.')
  const suffix = parts.slice(-2).join('.')
  const layer = t.layer !== null && t.layer !== undefined ? `L${t.layer}` : 'G'
  const shapeKey = t.shape ? t.shape.join('x') : 'nos'
  const dtypeKey = (t.dtype ?? 'nod').toUpperCase()
  return `${layer}::${suffix}::${shapeKey}::${dtypeKey}`
}

function bumpLayer(
  map: Record<string, LayerDiffCounts>,
  layer: number | null,
  field: keyof LayerDiffCounts
): void {
  const key = layer !== null && layer !== undefined ? `L${layer}` : 'global'
  if (!map[key]) map[key] = { added: 0, removed: 0, modified: 0 }
  map[key][field]++
}

export function diffCheckpoints(
  leftTensors: TensorInfo[],
  rightTensors: TensorInfo[],
  options?: { includeUnchanged?: boolean; detectRenames?: boolean }
): CheckpointDiffSummary {
  const includeUnchanged = options?.includeUnchanged ?? false
  const detectRenames = options?.detectRenames ?? true

  const leftMap = new Map<string, TensorInfo>()
  const rightMap = new Map<string, TensorInfo>()
  for (const t of leftTensors) leftMap.set(t.name, t)
  for (const t of rightTensors) rightMap.set(t.name, t)

  const entries: TensorDiffEntry[] = []
  const layerChanges: Record<string, LayerDiffCounts> = {}
  const unmatchedLeft: TensorInfo[] = []
  const unmatchedRight: TensorInfo[] = []

  let unchangedCount = 0
  let shapeChangedCount = 0
  let dtypeChangedCount = 0
  let shardMovedCount = 0

  for (const [name, lt] of leftMap.entries()) {
    const rt = rightMap.get(name)
    if (!rt) {
      unmatchedLeft.push(lt)
      continue
    }
    const sameShape = shapesEqual(lt.shape, rt.shape)
    const sameDtype = (lt.dtype ?? null)?.toUpperCase() === (rt.dtype ?? null)?.toUpperCase()
    const sameShard = lt.shard === rt.shard
    const layer = rt.layer ?? lt.layer ?? null

    if (!sameShape) {
      shapeChangedCount++
      bumpLayer(layerChanges, layer, 'modified')
      entries.push({
        kind: 'shape_changed',
        name,
        layer,
        leftShape: lt.shape,
        rightShape: rt.shape,
        leftDtype: lt.dtype,
        rightDtype: rt.dtype,
        leftShard: lt.shard,
        rightShard: rt.shard,
      })
    } else if (!sameDtype) {
      dtypeChangedCount++
      bumpLayer(layerChanges, layer, 'modified')
      entries.push({
        kind: 'dtype_changed',
        name,
        layer,
        leftShape: lt.shape,
        rightShape: rt.shape,
        leftDtype: lt.dtype,
        rightDtype: rt.dtype,
        leftShard: lt.shard,
        rightShard: rt.shard,
      })
    } else if (!sameShard) {
      shardMovedCount++
      bumpLayer(layerChanges, layer, 'modified')
      entries.push({
        kind: 'shard_moved',
        name,
        layer,
        leftShape: lt.shape,
        rightShape: rt.shape,
        leftDtype: lt.dtype,
        rightDtype: rt.dtype,
        leftShard: lt.shard,
        rightShard: rt.shard,
      })
    } else {
      unchangedCount++
      if (includeUnchanged) {
        entries.push({
          kind: 'unchanged',
          name,
          layer,
          leftShape: lt.shape,
          rightShape: rt.shape,
          leftDtype: lt.dtype,
          rightDtype: rt.dtype,
          leftShard: lt.shard,
          rightShard: rt.shard,
        })
      }
    }
  }

  for (const [name, rt] of rightMap.entries()) {
    if (!leftMap.has(name)) unmatchedRight.push(rt)
  }

  let renamedCount = 0
  const consumedLeft = new Set<string>()
  const consumedRight = new Set<string>()

  if (detectRenames && unmatchedLeft.length > 0 && unmatchedRight.length > 0) {
    // Pass 1: normalized prefix match with identical shape + dtype
    const rightByPrefix = new Map<string, TensorInfo[]>()
    for (const rt of unmatchedRight) {
      const k = normalizeRenameKey(rt)
      const list = rightByPrefix.get(k) ?? []
      list.push(rt)
      rightByPrefix.set(k, list)
    }
    for (const lt of unmatchedLeft) {
      const k = normalizeRenameKey(lt)
      const bucket = rightByPrefix.get(k)
      const rt = bucket?.find(x => !consumedRight.has(x.name))
      if (!rt) continue
      consumedLeft.add(lt.name)
      consumedRight.add(rt.name)
      renamedCount++
      const layer = rt.layer ?? lt.layer ?? null
      bumpLayer(layerChanges, layer, 'modified')
      entries.push({
        kind: 'renamed',
        name: rt.name,
        previousName: lt.name,
        layer,
        leftShape: lt.shape,
        rightShape: rt.shape,
        leftDtype: lt.dtype,
        rightDtype: rt.dtype,
        leftShard: lt.shard,
        rightShard: rt.shard,
      })
    }

    // Pass 2: unique same-layer leaf suffix + shape + dtype match
    const remainingLeft = unmatchedLeft.filter(lt => !consumedLeft.has(lt.name))
    const remainingRight = unmatchedRight.filter(rt => !consumedRight.has(rt.name))
    const rightLeaf = new Map<string, TensorInfo[]>()
    for (const rt of remainingRight) {
      if (!rt.shape) continue
      const k = normalizeLeafRenameKey(rt)
      const list = rightLeaf.get(k) ?? []
      list.push(rt)
      rightLeaf.set(k, list)
    }
    for (const lt of remainingLeft) {
      if (!lt.shape) continue
      const k = normalizeLeafRenameKey(lt)
      const bucket = rightLeaf.get(k)
      if (!bucket || bucket.length !== 1 || consumedRight.has(bucket[0].name)) continue
      const rt = bucket[0]
      consumedLeft.add(lt.name)
      consumedRight.add(rt.name)
      renamedCount++
      const layer = rt.layer ?? lt.layer ?? null
      bumpLayer(layerChanges, layer, 'modified')
      entries.push({
        kind: 'renamed',
        name: rt.name,
        previousName: lt.name,
        layer,
        leftShape: lt.shape,
        rightShape: rt.shape,
        leftDtype: lt.dtype,
        rightDtype: rt.dtype,
        leftShard: lt.shard,
        rightShard: rt.shard,
      })
    }
  }

  let addedCount = 0
  let removedCount = 0

  for (const lt of unmatchedLeft) {
    if (consumedLeft.has(lt.name)) continue
    removedCount++
    bumpLayer(layerChanges, lt.layer ?? null, 'removed')
    entries.push({
      kind: 'removed',
      name: lt.name,
      layer: lt.layer ?? null,
      leftShape: lt.shape,
      rightShape: null,
      leftDtype: lt.dtype,
      rightDtype: null,
      leftShard: lt.shard,
      rightShard: null,
    })
  }
  for (const rt of unmatchedRight) {
    if (consumedRight.has(rt.name)) continue
    addedCount++
    bumpLayer(layerChanges, rt.layer ?? null, 'added')
    entries.push({
      kind: 'added',
      name: rt.name,
      layer: rt.layer ?? null,
      leftShape: null,
      rightShape: rt.shape,
      leftDtype: null,
      rightDtype: rt.dtype,
      leftShard: null,
      rightShard: rt.shard,
    })
  }

  const order: Record<TensorDiffKind, number> = {
    shape_changed: 0,
    dtype_changed: 1,
    renamed: 2,
    added: 3,
    removed: 4,
    shard_moved: 5,
    unchanged: 6,
  }
  entries.sort((a, b) => order[a.kind] - order[b.kind] || (a.name < b.name ? -1 : a.name > b.name ? 1 : 0))

  return {
    totalLeft: leftTensors.length,
    totalRight: rightTensors.length,
    addedCount,
    removedCount,
    renamedCount,
    shapeChangedCount,
    dtypeChangedCount,
    shardMovedCount,
    unchangedCount,
    entries,
    layerChanges,
  }
}
