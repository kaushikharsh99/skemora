import { useCallback, useEffect, useRef, useState } from 'react'
import type { DetailPreset, DiagramLayout, LayoutedNode } from '../../../engine/semantic/types'

export interface UseDiagramViewportArgs {
  model: string
  spatial: boolean
  preset: DetailPreset
  layout: DiagramLayout | null
  focusedNodeId: string | null
  loading: boolean
  err: string
}

export function useDiagramViewport({
  model,
  spatial,
  preset,
  layout,
  focusedNodeId,
  loading,
  err,
}: UseDiagramViewportArgs) {
  const [scale, setScale] = useState(1)
  const [tx, setTx] = useState(0)
  const [ty, setTy] = useState(0)
  const scaleRef = useRef(1)
  scaleRef.current = scale
  const txRef = useRef(0)
  txRef.current = tx
  const tyRef = useRef(0)
  tyRef.current = ty

  const drag = useRef<{
    pointerId: number
    x: number
    y: number
    tx: number
    ty: number
    moved: boolean
    startedOnNode: boolean
  } | null>(null)
  const activePointers = useRef<Map<number, { x: number; y: number }>>(new Map())
  const pinchRef = useRef<{ dist: number; midX: number; midY: number } | null>(null)
  const skipClick = useRef(false)
  const stage = useRef<HTMLDivElement>(null)
  const fittedKeyRef = useRef<string | null>(null)
  const prevFocusRef = useRef<string | null>(null)
  const pendingZoomNodeIdRef = useRef<string | null>(null)

  const diagramWidth = layout?.width
  const diagramHeight = layout?.height

  const panToNode = useCallback((node: LayoutedNode) => {
    const el = stage.current
    if (!el || !el.clientWidth || !el.clientHeight) return
    const curScale = scaleRef.current
    const targetScale = Math.max(curScale, 1.0)
    const volume = spatial
      ? Array.from(el.querySelectorAll<SVGGElement>('.tensor-volume')).find(v => v.dataset.nodeId === node.id)
      : undefined
    const bounds = volume?.getBoundingClientRect()
    const stageBounds = el.getBoundingClientRect()
    const x = bounds ? (bounds.left - stageBounds.left + bounds.width / 2 - txRef.current) / curScale : node.cx
    const y = bounds ? (bounds.top - stageBounds.top + bounds.height / 2 - tyRef.current) / curScale : node.topY + node.height / 2
    setScale(targetScale)
    setTx(el.clientWidth / 2 - x * targetScale)
    setTy(el.clientHeight / 2 - y * targetScale)
  }, [spatial])

  const panToWorld = useCallback((worldX: number, worldY: number) => {
    const el = stage.current
    if (!el || !el.clientWidth || !el.clientHeight) return
    const curScale = scaleRef.current
    setTx(el.clientWidth / 2 - worldX * curScale)
    setTy(el.clientHeight / 2 - worldY * curScale)
  }, [])

  const fit = useCallback((fitFullInsets = false) => {
    const el = stage.current
    if (!el || !diagramWidth || !diagramHeight || !el.clientWidth || !el.clientHeight) return
    const narrow = el.clientWidth < 768
    const pad = narrow ? 12 : 24
    const compactScene = spatial && el.clientWidth < 600
    const top = compactScene ? 82 : pad
    const bottom = compactScene ? 64 : narrow ? 78 : pad

    let targetW = diagramWidth
    let targetH = diagramHeight
    let originX = 0
    let originY = 0
    if (narrow && !spatial && !fitFullInsets && layout && layout.rootNodes.length > 0 && diagramWidth > 860) {
      let minX = Infinity
      let minY = Infinity
      let maxX = -Infinity
      let maxY = -Infinity
      for (const n of layout.rootNodes) {
        minX = Math.min(minX, n.leftX)
        minY = Math.min(minY, n.topY)
        maxX = Math.max(maxX, n.rightX)
        maxY = Math.max(maxY, n.bottomY)
      }
      if (Number.isFinite(minX) && maxX > minX && maxY > minY) {
        const marginX = 160
        const marginY = 56
        originX = Math.max(0, minX - marginX)
        originY = Math.max(0, minY - marginY)
        targetW = Math.min(diagramWidth - originX, maxX - minX + marginX * 1.4)
        targetH = Math.min(diagramHeight - originY, maxY - minY + marginY * 2)
      }
    }

    const availW = Math.max(120, el.clientWidth - pad * 2)
    const availH = Math.max(120, el.clientHeight - top - bottom)
    const targetScale = Math.max(0.08, Math.min(availW / targetW, availH / targetH, 1))
    setScale(targetScale)
    setTx((el.clientWidth - targetW * targetScale) / 2 - originX * targetScale)
    setTy(top + (availH - targetH * targetScale) / 2 - originY * targetScale)
  }, [diagramWidth, diagramHeight, spatial, layout])

  // Fit ONLY on initial model load, 2D <-> 3D view switch, or Focus Mode entry/exit — preserve pan/zoom on resize!
  useEffect(() => {
    const el = stage.current
    if (!el || loading || err || !diagramWidth || !diagramHeight) return
    const fitKey = `${model}|${spatial ? '3d' : '2d'}|p${preset}`
    const tryInitialFit = () => {
      if (fittedKeyRef.current !== fitKey && el.clientWidth > 0 && el.clientHeight > 0) {
        fit()
        fittedKeyRef.current = fitKey
      }
    }
    tryInitialFit()
    const observer = new ResizeObserver(tryInitialFit)
    observer.observe(el)
    return () => observer.disconnect()
  }, [fit, loading, err, model, spatial, preset, diagramWidth, diagramHeight])

  useEffect(() => {
    if (prevFocusRef.current !== focusedNodeId) {
      prevFocusRef.current = focusedNodeId
      if (diagramWidth && diagramHeight && fittedKeyRef.current) {
        fit()
      }
    }
  }, [focusedNodeId, fit, diagramWidth, diagramHeight])

  // Complete pending search-to-node zoom once layout updates
  useEffect(() => {
    const targetId = pendingZoomNodeIdRef.current
    if (!targetId || !layout) return
    const ln = layout.allNodes.get(targetId)
    if (ln) {
      pendingZoomNodeIdRef.current = null
      panToNode(ln)
    }
  }, [layout, panToNode])

  const zoomAt = useCallback((factor: number, x: number, y: number) => {
    const prevScale = scaleRef.current
    const nextScale = Math.min(6, Math.max(0.08, prevScale * factor))
    const ratio = nextScale / prevScale
    scaleRef.current = nextScale
    setScale(nextScale)
    setTx(prevTx => x - (x - prevTx) * ratio)
    setTy(prevTy => y - (y - prevTy) * ratio)
  }, [])

  useEffect(() => {
    const el = stage.current
    if (!el || spatial) return
    const fn = (e: WheelEvent) => {
      e.preventDefault()
      let delta = e.deltaY
      if (e.deltaMode === 1) delta *= 16
      else if (e.deltaMode === 2) delta *= 400
      const clampedDelta = Math.max(-180, Math.min(180, delta))
      const intensity = e.ctrlKey ? 0.008 : 0.0015
      const factor = Math.max(0.82, Math.min(1.22, Math.exp(-clampedDelta * intensity)))
      const bounds = el.getBoundingClientRect()
      zoomAt(factor, e.clientX - bounds.left, e.clientY - bounds.top)
    }
    el.addEventListener('wheel', fn, { passive: false })
    return () => el.removeEventListener('wheel', fn)
  }, [zoomAt, loading, err, spatial])

  const zoomFromCenter = (factor: number) => {
    const el = stage.current
    if (el) zoomAt(factor, el.clientWidth / 2, el.clientHeight / 2)
  }

  const onDown = (e: React.PointerEvent) => {
    if (spatial) return
    if (e.pointerType === 'mouse' && e.button !== 0) return
    if ((e.target as Element).closest('button')) return

    activePointers.current.set(e.pointerId, { x: e.clientX, y: e.clientY })
    if (activePointers.current.size === 2) {
      const [p1, p2] = Array.from(activePointers.current.values())
      const rect = e.currentTarget.getBoundingClientRect()
      pinchRef.current = {
        dist: Math.max(1, Math.hypot(p2.x - p1.x, p2.y - p1.y)),
        midX: (p1.x + p2.x) / 2 - rect.left,
        midY: (p1.y + p2.y) / 2 - rect.top,
      }
      drag.current = null
      skipClick.current = true
      return
    }
    if (activePointers.current.size > 2) return

    skipClick.current = false
    const startedOnNode = Boolean((e.target as Element).closest('[data-node-id]'))
    if (startedOnNode && e.pointerType === 'mouse') return
    drag.current = {
      pointerId: e.pointerId,
      x: e.clientX,
      y: e.clientY,
      tx: txRef.current,
      ty: tyRef.current,
      moved: false,
      startedOnNode,
    }
  }

  const onMove = (e: React.PointerEvent) => {
    if (activePointers.current.has(e.pointerId)) {
      activePointers.current.set(e.pointerId, { x: e.clientX, y: e.clientY })
    }

    if (activePointers.current.size === 2 && pinchRef.current) {
      const [p1, p2] = Array.from(activePointers.current.values())
      const rect = e.currentTarget.getBoundingClientRect()
      const nextDist = Math.max(1, Math.hypot(p2.x - p1.x, p2.y - p1.y))
      const nextMidX = (p1.x + p2.x) / 2 - rect.left
      const nextMidY = (p1.y + p2.y) / 2 - rect.top
      const prev = pinchRef.current
      const factor = nextDist / prev.dist
      pinchRef.current = { dist: nextDist, midX: nextMidX, midY: nextMidY }

      const prevScale = scaleRef.current
      const nextScale = Math.min(6, Math.max(0.08, prevScale * factor))
      const ratio = nextScale / prevScale
      scaleRef.current = nextScale
      setScale(nextScale)
      setTx(prevTx => nextMidX - (prev.midX - prevTx) * ratio)
      setTy(prevTy => nextMidY - (prev.midY - prevTy) * ratio)
      skipClick.current = true
      return
    }

    const start = drag.current
    if (!start || start.pointerId !== e.pointerId) return
    const dx = e.clientX - start.x
    const dy = e.clientY - start.y
    const threshold = start.startedOnNode ? 8 : 5
    if (!start.moved) {
      if (Math.hypot(dx, dy) < threshold) return
      try {
        e.currentTarget.setPointerCapture(e.pointerId)
      } catch {
        // Ignore synthetic pointers without capture support
      }
      start.moved = true
      skipClick.current = true
    }

    setTx(start.tx + dx)
    setTy(start.ty + dy)
  }

  const endDrag = (e: React.PointerEvent) => {
    activePointers.current.delete(e.pointerId)
    if (activePointers.current.size < 2) {
      pinchRef.current = null
    }
    if (drag.current?.pointerId === e.pointerId) {
      drag.current = null
    }
  }

  return {
    scale,
    tx,
    ty,
    stage,
    skipClick,
    fittedKeyRef,
    prevFocusRef,
    pendingZoomNodeIdRef,
    panToNode,
    panToWorld,
    fit,
    zoomFromCenter,
    onDown,
    onMove,
    endDrag,
  }
}
