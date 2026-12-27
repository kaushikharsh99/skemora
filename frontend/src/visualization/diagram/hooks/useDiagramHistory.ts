import { useCallback, useEffect, useRef, useState } from 'react'
import type { DetailPreset, DiagramStage } from '../../../engine/semantic/types'

export interface DiagramHistorySnapshot {
  preset: DetailPreset
  expandedIds: string[]
  collapsedIds: string[]
  selectedLayer: number
  selectedVisionLayer: number
  activeStage: DiagramStage
  selectedNodeId: string | null
  focusedNodeId: string | null
}

export const MAX_HISTORY_ENTRIES = 50

export function snapshotKey(s: DiagramHistorySnapshot): string {
  return JSON.stringify([
    s.preset,
    s.expandedIds,
    s.collapsedIds,
    s.selectedLayer,
    s.selectedVisionLayer,
    s.activeStage,
    s.selectedNodeId,
    s.focusedNodeId,
  ])
}

export interface HistoryStackState {
  entries: DiagramHistorySnapshot[]
  index: number
}

export function pushHistorySnapshot(
  prev: HistoryStackState,
  next: DiagramHistorySnapshot,
  maxEntries = MAX_HISTORY_ENTRIES,
): HistoryStackState {
  if (prev.entries.length > 0 && snapshotKey(prev.entries[prev.index]) === snapshotKey(next)) {
    return prev
  }
  const sliced = prev.entries.slice(0, prev.index + 1)
  sliced.push(next)
  const trimmed = sliced.length > maxEntries ? sliced.slice(sliced.length - maxEntries) : sliced
  return { entries: trimmed, index: trimmed.length - 1 }
}

export function useDiagramHistory(
  current: DiagramHistorySnapshot,
  applySnapshot: (snap: DiagramHistorySnapshot) => void,
  disabled = false,
) {
  const [stack, setStack] = useState<HistoryStackState>(() => ({ entries: [current], index: 0 }))
  const applyingRef = useRef(false)
  const applyRef = useRef(applySnapshot)
  applyRef.current = applySnapshot
  const currentKey = snapshotKey(current)

  useEffect(() => {
    if (applyingRef.current) {
      applyingRef.current = false
      return
    }
    setStack(prev => pushHistorySnapshot(prev, current))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [currentKey])

  const canUndo = stack.index > 0
  const canRedo = stack.index < stack.entries.length - 1

  const undo = useCallback(() => {
    setStack(prev => {
      if (prev.index <= 0) return prev
      const nextIdx = prev.index - 1
      applyingRef.current = true
      applyRef.current(prev.entries[nextIdx])
      return { ...prev, index: nextIdx }
    })
  }, [])

  const redo = useCallback(() => {
    setStack(prev => {
      if (prev.index >= prev.entries.length - 1) return prev
      const nextIdx = prev.index + 1
      applyingRef.current = true
      applyRef.current(prev.entries[nextIdx])
      return { ...prev, index: nextIdx }
    })
  }, [])

  useEffect(() => {
    if (disabled) return
    const onKeyDown = (e: KeyboardEvent) => {
      if (!(e.metaKey || e.ctrlKey) || e.altKey) return
      const target = e.target as Element | null
      if (
        target &&
        (target.closest('input, textarea, select, [role="textbox"], [role="combobox"], dialog, [role="dialog"]') ||
          (target instanceof HTMLElement && target.isContentEditable))
      ) {
        return
      }
      const key = e.key.toLowerCase()
      if (key === 'z' && !e.shiftKey) {
        e.preventDefault()
        undo()
      } else if ((key === 'z' && e.shiftKey) || (key === 'y' && e.ctrlKey && !e.shiftKey)) {
        e.preventDefault()
        redo()
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [disabled, undo, redo])

  return { canUndo, canRedo, undo, redo, historyLength: stack.entries.length, historyIndex: stack.index }
}
