import { useMemo, useRef, useState } from 'react'
import type { DiagramLayout } from '../../../engine/semantic/types'

export interface DiagramMinimapProps {
  layout: DiagramLayout | null
  tx: number
  ty: number
  scale: number
  stageRef: React.RefObject<HTMLDivElement>
  selectedNodeId: string | null
  onPanToWorld: (worldX: number, worldY: number) => void
}

const MAX_MINIMAP_NODES = 240

export function DiagramMinimap({
  layout,
  tx,
  ty,
  scale,
  stageRef,
  selectedNodeId,
  onPanToWorld,
}: DiagramMinimapProps) {
  const [open, setOpen] = useState(true)
  const draggingRef = useRef(false)
  const svgRef = useRef<SVGSVGElement>(null)

  const sampleNodes = useMemo(() => {
    if (!layout) return []
    const all = Array.from(layout.allNodes.values())
    if (all.length <= MAX_MINIMAP_NODES) return all
    const step = Math.ceil(all.length / MAX_MINIMAP_NODES)
    return all.filter((n, idx) => n.id === selectedNodeId || idx % step === 0)
  }, [layout, selectedNodeId])

  if (!layout || layout.width <= 0 || layout.height <= 0) return null

  const stageW = stageRef.current?.clientWidth || 1000
  const stageH = stageRef.current?.clientHeight || 700
  const safeScale = Math.max(0.01, scale)
  const vpX = Math.max(0, Math.min(layout.width, -tx / safeScale))
  const vpY = Math.max(0, Math.min(layout.height, -ty / safeScale))
  const vpW = Math.min(layout.width, stageW / safeScale)
  const vpH = Math.min(layout.height, stageH / safeScale)

  const panFromClient = (clientX: number, clientY: number) => {
    const svg = svgRef.current
    if (!svg) return
    const rect = svg.getBoundingClientRect()
    if (!rect.width || !rect.height) return
    const fracX = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width))
    const fracY = Math.max(0, Math.min(1, (clientY - rect.top) / rect.height))
    onPanToWorld(fracX * layout.width, fracY * layout.height)
  }

  return (
    <div className="diagram-minimap-wrap" onPointerDown={e => e.stopPropagation()} onClick={e => e.stopPropagation()}>
      <button
        type="button"
        className="diagram-minimap-toggle"
        aria-expanded={open}
        aria-label={open ? 'Hide diagram minimap' : 'Show diagram minimap'}
        onClick={() => setOpen(v => !v)}
      >
        {open ? 'Hide map' : 'Map'}
      </button>
      {open && (
        <div className="diagram-minimap" aria-label="Diagram minimap">
          <svg
            ref={svgRef}
            viewBox={`0 0 ${layout.width} ${layout.height}`}
            preserveAspectRatio="xMidYMid meet"
            onPointerDown={e => {
              draggingRef.current = true
              try { e.currentTarget.setPointerCapture(e.pointerId) } catch { /* synthetic */ }
              panFromClient(e.clientX, e.clientY)
            }}
            onPointerMove={e => {
              if (!draggingRef.current) return
              panFromClient(e.clientX, e.clientY)
            }}
            onPointerUp={e => {
              draggingRef.current = false
              try { e.currentTarget.releasePointerCapture(e.pointerId) } catch { /* synthetic */ }
            }}
            onPointerCancel={() => {
              draggingRef.current = false
            }}
          >
            {sampleNodes.map(n => (
              <rect
                key={n.id}
                x={n.leftX}
                y={n.topY}
                width={Math.max(4, n.width)}
                height={Math.max(4, n.height)}
                rx={2}
                className={`diagram-minimap-node${n.id === selectedNodeId ? ' is-selected' : ''}`}
              />
            ))}
            <rect
              x={vpX}
              y={vpY}
              width={Math.max(12, vpW)}
              height={Math.max(12, vpH)}
              rx={4}
              className="diagram-minimap-viewport"
            />
          </svg>
        </div>
      )}
    </div>
  )
}
