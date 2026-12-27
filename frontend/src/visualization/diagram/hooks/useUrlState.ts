import { useCallback, useEffect, useRef, useState } from 'react'
import type { AtlasOptions } from '../atlas/core'
import type { DetailPreset, DiagramStage } from '../../../engine/semantic/types'

export interface UrlStateHydrationHandlers {
  setSpatial: (spatial: boolean) => void
  setPreset: (p: DetailPreset) => void
  setSelectedLayer: (l: number) => void
  setSelectedVisionLayer: (vl: number) => void
  setActiveStage: (stg: DiagramStage) => void
  setSelectedNodeId: (id: string | null) => void
  setFocusedNodeId: (id: string | null) => void
  setExpandedIds: (ids: Set<string>) => void
  setCollapsedIds: (ids: Set<string>) => void
  setDepth: (d: NonNullable<AtlasOptions['depth']>) => void
  setCompareModel: (id: string) => void
  setShowCompareModal: (open: boolean) => void
  prevFocusRef: React.MutableRefObject<string | null>
}

export interface ShareViewArgs {
  model: string
  preset: DetailPreset
  spatial: boolean
  depth: NonNullable<AtlasOptions['depth']>
  selectedLayer: number
  selectedVisionLayer: number
  activeStage: DiagramStage
  selectedNodeId: string | null
  focusedNodeId: string | null
  expandedIds: Set<string>
  collapsedIds: Set<string>
}

export function useUrlState(handlers: UrlStateHydrationHandlers) {
  const [shareToast, setShareToast] = useState<{ message: string; isError: boolean } | null>(null)
  const toastTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const handlersRef = useRef(handlers)
  handlersRef.current = handlers

  const showShareToast = useCallback((message: string, isError: boolean, durationMs = 2800) => {
    if (toastTimerRef.current !== null) {
      clearTimeout(toastTimerRef.current)
    }
    setShareToast({ message, isError })
    toastTimerRef.current = setTimeout(() => {
      toastTimerRef.current = null
      setShareToast(null)
    }, durationMs)
  }, [])

  useEffect(() => {
    return () => {
      if (toastTimerRef.current !== null) {
        clearTimeout(toastTimerRef.current)
      }
    }
  }, [])

  // The URL holds the shared view state. A parameter that is missing means the default, so that going back to a
  // URL without it undoes what a later URL set.
  const applyViewFromUrl = useCallback(() => {
    const h = handlersRef.current
    try {
      const params = new URLSearchParams(window.location.search)
      const is3d = params.get('view') === '3d'
      h.setSpatial(is3d)
      const spacing = params.get('spacing')
      h.setDepth(is3d && (spacing === 'compact' || spacing === 'expanded') ? spacing : 'standard')

      const p = parseInt(params.get('preset') || '', 10)
      h.setPreset(p === 2 || p === 3 ? p : 1)
      const l = parseInt(params.get('layer') || '', 10)
      h.setSelectedLayer(l >= 0 ? l : 0)
      const vl = parseInt(params.get('vlayer') || '', 10)
      h.setSelectedVisionLayer(vl >= 0 ? vl : 0)
      const stg = params.get('stage')
      h.setActiveStage(stg === 'vision' || stg === 'projector' || stg === 'text' ? stg : 'all')
      h.setSelectedNodeId(params.get('node') || null)
      h.setFocusedNodeId(params.get('focus') || null)
      h.setExpandedIds(new Set((params.get('expanded') ?? '').split(',').filter(Boolean)))
      h.setCollapsedIds(new Set((params.get('collapsed') ?? '').split(',').filter(Boolean)))

      const cmp = params.get('compare')
      if (cmp) h.setCompareModel(cmp)
      h.setShowCompareModal(Boolean(cmp))
    } catch {
      // Ignore URL parsing errors
    }
  }, [])

  // Restore state from URL query parameters on initial mount
  useEffect(() => {
    applyViewFromUrl()
    handlersRef.current.prevFocusRef.current = new URLSearchParams(window.location.search).get('focus') || null
  }, [applyViewFromUrl])

  // The query as of the last render, to tell back/forward apart from a jump to an anchor on this page.
  const lastSearchRef = useRef(window.location.search)
  useEffect(() => {
    lastSearchRef.current = window.location.search
  })

  // Back/forward between two URLs of the same model does not remount this component, so read the URL again.
  // An anchor such as "Skip to main content" fires popstate too, and must not reset what the user has chosen since.
  useEffect(() => {
    const onPop = () => {
      if (window.location.search !== lastSearchRef.current) applyViewFromUrl()
    }
    window.addEventListener('popstate', onPop)
    return () => window.removeEventListener('popstate', onPop)
  }, [applyViewFromUrl])

  // 1-Click Share: syncs view state into URL query params and awaits clipboard copy
  const handleShareView = useCallback(async (args: ShareViewArgs) => {
    try {
      const params = new URLSearchParams(window.location.search)
      params.set('model', args.model)
      params.set('preset', String(args.preset))
      if (args.spatial) params.set('view', '3d')
      else params.delete('view')
      if (args.spatial && args.depth !== 'standard') params.set('spacing', args.depth)
      else params.delete('spacing')
      params.set('layer', String(args.selectedLayer))
      if (args.selectedVisionLayer > 0) params.set('vlayer', String(args.selectedVisionLayer))
      else params.delete('vlayer')
      if (args.activeStage !== 'all') params.set('stage', args.activeStage)
      else params.delete('stage')
      if (args.selectedNodeId) params.set('node', args.selectedNodeId)
      else params.delete('node')
      if (args.focusedNodeId) params.set('focus', args.focusedNodeId)
      else params.delete('focus')
      if (args.expandedIds.size > 0) params.set('expanded', Array.from(args.expandedIds).join(','))
      else params.delete('expanded')
      if (args.collapsedIds.size > 0) params.set('collapsed', Array.from(args.collapsedIds).join(','))
      else params.delete('collapsed')

      const newUrl = window.location.pathname + '?' + params.toString()
      window.history.replaceState(null, '', newUrl)

      let copied = false
      if (navigator.clipboard?.writeText) {
        try {
          await navigator.clipboard.writeText(window.location.href)
          copied = true
        } catch {
          copied = false
        }
      }
      if (!copied && typeof document.execCommand === 'function') {
        const ta = document.createElement('textarea')
        ta.value = window.location.href
        ta.style.position = 'fixed'
        ta.style.opacity = '0'
        document.body.appendChild(ta)
        ta.select()
        try {
          copied = document.execCommand('copy')
        } catch {
          copied = false
        }
        document.body.removeChild(ta)
      }

      showShareToast(
        copied
          ? 'Link copied to clipboard with exact view state.'
          : 'URL updated in address bar (clipboard blocked by browser).',
        !copied,
        2800
      )
    } catch {
      showShareToast('Could not update share URL.', true, 2800)
    }
  }, [showShareToast])

  return { shareToast, showShareToast, handleShareView }
}
