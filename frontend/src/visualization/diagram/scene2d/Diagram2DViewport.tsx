import { memo, useEffect, useLayoutEffect, useRef } from 'react'
import type { DiagramLayout } from '../../../engine/semantic/types'
import { computeCulledNodeIds, computeVisibleWorldRect } from './culling'

interface StaticSvgLayerProps {
  svgString: string
}

const StaticSvgLayer = memo(function StaticSvgLayer({ svgString }: StaticSvgLayerProps) {
  return <div dangerouslySetInnerHTML={{ __html: svgString }} />
})

export interface Diagram2DViewportProps {
  svgString: string
  layout: DiagramLayout | null
  tx: number
  ty: number
  scale: number
  stageRef: React.RefObject<HTMLDivElement>
  selectedNodeId: string | null
  focusedNodeId: string | null
  matchedNodeIds: ReadonlySet<string> | null
}

/**
 * Virtualized 2D SVG host:
 * - Regenerates/replaces DOM ONLY when `svgString` changes (model/layer/preset/expand/focus).
 * - Updates selection (`node-selected` / `aria-pressed`), predicate filter dimming,
 *   and viewport culling incrementally on live DOM nodes without rebuilding the SVG string.
 */
export function Diagram2DViewport({
  svgString,
  layout,
  tx,
  ty,
  scale,
  stageRef,
  selectedNodeId,
  focusedNodeId,
  matchedNodeIds,
}: Diagram2DViewportProps) {
  const wrapperRef = useRef<HTMLDivElement>(null)
  const prevSelectedRef = useRef<string | null>(null)
  const nodeMapRef = useRef<Map<string, Element>>(new Map())

  // Index live `[data-node-id]` elements once whenever the base SVG string changes.
  useLayoutEffect(() => {
    const root = wrapperRef.current
    const map = new Map<string, Element>()
    if (root) {
      for (const el of root.querySelectorAll('[data-node-id]')) {
        const id = el.getAttribute('data-node-id')
        if (id) map.set(id, el)
      }
    }
    nodeMapRef.current = map
    prevSelectedRef.current = null
  }, [svgString])

  // Incremental O(1) selection state sync (never triggers full SVG regeneration).
  useEffect(() => {
    const map = nodeMapRef.current
    const prevId = prevSelectedRef.current
    if (prevId && prevId !== selectedNodeId) {
      const prevEl = map.get(prevId)
      if (prevEl) {
        prevEl.classList.remove('node-selected')
        prevEl.setAttribute('aria-pressed', 'false')
      }
    }
    if (selectedNodeId) {
      const nextEl = map.get(selectedNodeId)
      if (nextEl) {
        nextEl.classList.add('node-selected')
        nextEl.setAttribute('aria-pressed', 'true')
      }
    }
    prevSelectedRef.current = selectedNodeId
  }, [selectedNodeId, svgString])

  // Incremental predicate filter dimming pass.
  useEffect(() => {
    const map = nodeMapRef.current
    if (!matchedNodeIds) {
      for (const el of map.values()) el.removeAttribute('data-filtered-out')
      return
    }
    for (const [id, el] of map) {
      if (matchedNodeIds.has(id)) el.removeAttribute('data-filtered-out')
      else el.setAttribute('data-filtered-out', 'true')
    }
  }, [matchedNodeIds, svgString])

  // Viewport culling pass for large graphs (>= 64 nodes) during pan/zoom.
  useEffect(() => {
    const map = nodeMapRef.current
    const stageEl = stageRef.current
    if (!layout || !stageEl || !stageEl.clientWidth || !stageEl.clientHeight) return
    const pinned = new Set<string>()
    if (selectedNodeId) pinned.add(selectedNodeId)
    if (focusedNodeId) pinned.add(focusedNodeId)
    const worldRect = computeVisibleWorldRect(stageEl.clientWidth, stageEl.clientHeight, tx, ty, scale)
    const culled = computeCulledNodeIds(layout.allNodes, worldRect, pinned)
    if (culled.size === 0) {
      for (const el of map.values()) el.removeAttribute('data-culled')
      return
    }
    for (const [id, el] of map) {
      if (culled.has(id)) el.setAttribute('data-culled', 'true')
      else el.removeAttribute('data-culled')
    }
  }, [layout, stageRef, tx, ty, scale, selectedNodeId, focusedNodeId, svgString])

  return (
    <div
      ref={wrapperRef}
      className="svg-viewport-wrapper"
      style={{
        transform: `translate(${tx}px, ${ty}px) scale(${scale})`,
        transformOrigin: 'top left',
      }}
    >
      <StaticSvgLayer svgString={svgString} />
    </div>
  )
}
