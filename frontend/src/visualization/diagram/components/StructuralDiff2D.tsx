import { useEffect, useMemo, useRef, useState } from 'react'
import type { ArchSpec } from '../../../shared/model-metadata/types'
import type { TensorInfo } from '../../../graph/types'
import { buildSemanticTree } from '../../../engine/semantic/tree'
import { computeDiagramLayout } from '../../../engine/semantic/layout'
import { renderSemanticDiagram } from '../../../engine/semantic/render'
import { computeStructuralDiff, normalizeNodeMatchKey, type StructuralNodeStatus } from '../../../engine/diff/structuralDiff'
import type { DiagramLayout, WorkspaceState } from '../../../engine/semantic/types'

export interface StructuralDiff2DProps {
  modelAId: string
  modelBId: string
  specA: ArchSpec
  specB: ArchSpec
  tensorsA: TensorInfo[]
  tensorsB: TensorInfo[]
}

const DEFAULT_WS: WorkspaceState = {
  preset: 2,
  expandedIds: new Set(),
  collapsedIds: new Set(),
  selectedLayer: 0,
  selectedVisionLayer: 0,
  activeStage: 'all',
  selectedNodeId: null,
  focusedNodeId: null,
}

function applyDiffOverlay(
  container: HTMLDivElement | null,
  layout: DiagramLayout,
  statusMap: Map<string, StructuralNodeStatus>,
  selectedKey: string | null,
) {
  if (!container) return
  for (const el of container.querySelectorAll('[data-node-id]')) {
    const id = el.getAttribute('data-node-id')
    if (!id) continue
    const status = statusMap.get(id)
    if (status && status !== 'unchanged') el.setAttribute('data-diff-status', status)
    else el.removeAttribute('data-diff-status')
    const node = layout.allNodes.get(id)
    const key = node ? normalizeNodeMatchKey(node) : null
    if (selectedKey && key === selectedKey) el.setAttribute('data-diff-selected', 'true')
    else el.removeAttribute('data-diff-selected')
  }
}

export function StructuralDiff2D({
  modelAId,
  modelBId,
  specA,
  specB,
  tensorsA,
  tensorsB,
}: StructuralDiff2DProps) {
  const stageARef = useRef<HTMLDivElement>(null)
  const paneARef = useRef<HTMLDivElement>(null)
  const paneBRef = useRef<HTMLDivElement>(null)
  const [cam, setCam] = useState({ tx: 12, ty: 12, scale: 0.25 })
  const dragRef = useRef<{ x: number; y: number; tx: number; ty: number } | null>(null)
  const [selectedKey, setSelectedKey] = useState<string | null>(null)

  const built = useMemo(() => {
    const treeA = buildSemanticTree(specA, tensorsA, 0, 0)
    const treeB = buildSemanticTree(specB, tensorsB, 0, 0)
    const layoutA = computeDiagramLayout(treeA, specA, DEFAULT_WS)
    const layoutB = computeDiagramLayout(treeB, specB, DEFAULT_WS)
    const svgA = renderSemanticDiagram(layoutA, specA, DEFAULT_WS, { interactive: true })
    const svgB = renderSemanticDiagram(layoutB, specB, DEFAULT_WS, { interactive: true })
    const diff = computeStructuralDiff(specA, specB, layoutA, layoutB)
    return { layoutA, layoutB, svgA, svgB, diff }
  }, [specA, specB, tensorsA, tensorsB])

  // Auto-fit both panes cleanly on mount or when either architecture changes.
  useEffect(() => {
    const el = stageARef.current
    if (!el) return
    const fitBoth = () => {
      const w = el.clientWidth
      const h = el.clientHeight
      if (w <= 0 || h <= 0) return
      const maxW = Math.max(built.layoutA.width, built.layoutB.width, 1)
      const maxH = Math.max(built.layoutA.height, built.layoutB.height, 1)
      const s = Math.max(0.12, Math.min((w - 20) / maxW, (h - 20) / maxH, 0.9))
      setCam({
        scale: s,
        tx: (w - maxW * s) / 2,
        ty: Math.max(8, (h - maxH * s) / 2),
      })
    }
    fitBoth()
    const ro = new ResizeObserver(fitBoth)
    ro.observe(el)
    return () => ro.disconnect()
  }, [built.layoutA.width, built.layoutA.height, built.layoutB.width, built.layoutB.height])

  useEffect(() => {
    applyDiffOverlay(paneARef.current, built.layoutA, built.diff.statusByNodeA, selectedKey)
    applyDiffOverlay(paneBRef.current, built.layoutB, built.diff.statusByNodeB, selectedKey)
  }, [built, selectedKey])

  const onPointerDown = (e: React.PointerEvent) => {
    if (e.button !== 0) return
    dragRef.current = { x: e.clientX, y: e.clientY, tx: cam.tx, ty: cam.ty }
    try { e.currentTarget.setPointerCapture(e.pointerId) } catch { /* synthetic */ }
  }
  const onPointerMove = (e: React.PointerEvent) => {
    const d = dragRef.current
    if (!d) return
    setCam(c => ({ ...c, tx: d.tx + (e.clientX - d.x), ty: d.ty + (e.clientY - d.y) }))
  }
  const onPointerUp = () => { dragRef.current = null }
  const onWheel = (e: React.WheelEvent) => {
    e.preventDefault()
    const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12
    setCam(c => ({ ...c, scale: Math.max(0.12, Math.min(2.2, c.scale * factor)) }))
  }

  const handlePaneClick = (e: React.MouseEvent, layout: DiagramLayout) => {
    const el = (e.target as Element).closest('[data-node-id]')
    const id = el?.getAttribute('data-node-id')
    if (!id) return
    const node = layout.allNodes.get(id)
    if (node) setSelectedKey(normalizeNodeMatchKey(node))
  }

  const selectedEntry = selectedKey ? built.diff.entries.get(selectedKey) : null
  const { counts, ratioDeltas } = built.diff

  return (
    <div className="struct-diff-root">
      <div className="struct-diff-legend">
        <div className="struct-diff-badges">
          <span className="struct-diff-badge is-added">+{counts.added} added</span>
          <span className="struct-diff-badge is-removed">-{counts.removed} removed</span>
          <span className="struct-diff-badge is-resized">~{counts.resized} resized</span>
          <span className="struct-diff-badge is-changed">~{counts.changed} changed</span>
        </div>
        <span>Synced pan &amp; zoom · click any block to inspect delta</span>
      </div>

      {ratioDeltas.length > 0 && (
        <div className="struct-diff-ratios">
          {ratioDeltas.map(r => (
            <span key={r.label} className="struct-diff-ratio-chip">
              {r.label}: <b>{r.value}</b>
            </span>
          ))}
        </div>
      )}

      <div className="struct-diff-panes">
        <div className="struct-diff-pane">
          <div className="struct-diff-pane-head" title={modelAId}>{modelAId}</div>
          <div
            ref={stageARef}
            className="struct-diff-stage"
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={onPointerUp}
            onPointerCancel={onPointerUp}
            onWheel={onWheel}
            onClick={e => handlePaneClick(e, built.layoutA)}
          >
            <div
              ref={paneARef}
              style={{ transform: `translate(${cam.tx}px, ${cam.ty}px) scale(${cam.scale})`, transformOrigin: 'top left' }}
              dangerouslySetInnerHTML={{ __html: built.svgA }}
            />
          </div>
        </div>
        <div className="struct-diff-pane">
          <div className="struct-diff-pane-head" title={modelBId}>{modelBId}</div>
          <div
            className="struct-diff-stage"
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={onPointerUp}
            onPointerCancel={onPointerUp}
            onWheel={onWheel}
            onClick={e => handlePaneClick(e, built.layoutB)}
          >
            <div
              ref={paneBRef}
              style={{ transform: `translate(${cam.tx}px, ${cam.ty}px) scale(${cam.scale})`, transformOrigin: 'top left' }}
              dangerouslySetInnerHTML={{ __html: built.svgB }}
            />
          </div>
        </div>
      </div>

      <div className="struct-diff-detail" role="status">
        {selectedEntry
          ? `${(selectedEntry.nodeB?.label ?? selectedEntry.nodeA?.label ?? selectedEntry.key)} [${selectedEntry.status.toUpperCase()}]: ${selectedEntry.summary}`
          : 'Click any block in either diagram to highlight its counterpart and view exact dimension deltas.'}
      </div>
    </div>
  )
}
