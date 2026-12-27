import type { LayoutedNode } from '../../../engine/semantic/types'

export interface WorldRect {
  minX: number
  minY: number
  maxX: number
  maxY: number
}

export const CULL_NODE_THRESHOLD = 64
export const DEFAULT_CULL_MARGIN_PX = 200

/**
 * Convert the current screen-space viewport and pan/zoom transform into world SVG coordinates.
 */
export function computeVisibleWorldRect(
  viewportW: number,
  viewportH: number,
  tx: number,
  ty: number,
  scale: number,
  marginPx = DEFAULT_CULL_MARGIN_PX,
): WorldRect {
  const safeScale = Math.max(0.01, scale)
  const minX = (-tx - marginPx) / safeScale
  const minY = (-ty - marginPx) / safeScale
  const maxX = (viewportW - tx + marginPx) / safeScale
  const maxY = (viewportH - ty + marginPx) / safeScale
  return { minX, minY, maxX, maxY }
}

/**
 * True when a node's axis-aligned bounding box intersects the visible world rectangle.
 */
export function nodeIntersectsWorldRect(node: LayoutedNode, rect: WorldRect): boolean {
  return (
    node.rightX >= rect.minX &&
    node.leftX <= rect.maxX &&
    node.bottomY >= rect.minY &&
    node.topY <= rect.maxY
  )
}

/**
 * Partition diagram nodes into visible vs culled IDs for O(visible) DOM/paint work on huge graphs.
 * Selected, focused, and small-diagram nodes are always kept visible for accessibility and snappy UX.
 */
export function computeCulledNodeIds(
  allNodes: ReadonlyMap<string, LayoutedNode>,
  rect: WorldRect,
  pinnedIds: ReadonlySet<string> = new Set(),
  threshold = CULL_NODE_THRESHOLD,
): Set<string> {
  const culled = new Set<string>()
  if (allNodes.size < threshold) return culled
  for (const [id, node] of allNodes) {
    if (pinnedIds.has(id)) continue
    if (!nodeIntersectsWorldRect(node, rect)) {
      culled.add(id)
    }
  }
  return culled
}
