import { useEffect, useMemo, useRef, useState } from 'react'
import type { CompiledModelScene } from '../../../modular'
import type { ArchSpec } from '../../../shared/model-metadata/types'
import type { TensorInfo } from '../../../graph/types'
import { buildSemanticTree } from '../../../engine/semantic/tree'
import type {
  DetailPreset,
  DiagramLayout,
  DiagramStage,
  LayoutedNode,
  SemanticNode,
} from '../../../engine/semantic/types'
import {
  collectSemanticTreeEntries,
  remapLayerNodeId,
  remapVisionLayerNodeId,
  treeContainsId,
  type SearchTreeEntry,
} from '../diagramHelpers'

export interface UseDiagramNavigationArgs {
  compiledScene: CompiledModelScene | null
  spec: ArchSpec | null
  tensors: TensorInfo[]
  semanticTree: SemanticNode | null
  layout: DiagramLayout | null
  preset: DetailPreset
  setPreset: React.Dispatch<React.SetStateAction<DetailPreset>>
  expandedIds: Set<string>
  setExpandedIds: React.Dispatch<React.SetStateAction<Set<string>>>
  setCollapsedIds: React.Dispatch<React.SetStateAction<Set<string>>>
  selectedLayer: number
  setSelectedLayer: React.Dispatch<React.SetStateAction<number>>
  selectedVisionLayer: number
  setSelectedVisionLayer: React.Dispatch<React.SetStateAction<number>>
  activeStage: DiagramStage
  setActiveStage: React.Dispatch<React.SetStateAction<DiagramStage>>
  selectedNodeId: string | null
  setSelectedNodeId: React.Dispatch<React.SetStateAction<string | null>>
  focusedNodeId: string | null
  setFocusedNodeId: React.Dispatch<React.SetStateAction<string | null>>
  spatial: boolean
  setReset3dTrigger: React.Dispatch<React.SetStateAction<number>>
  setFocus3dTrigger: React.Dispatch<React.SetStateAction<number>>
  fit: () => void
  panToNode: (node: LayoutedNode) => void
  pendingZoomNodeIdRef: React.MutableRefObject<string | null>
}

export function useDiagramNavigation({
  compiledScene,
  spec,
  tensors,
  semanticTree,
  layout,
  preset,
  setPreset,
  setExpandedIds,
  setCollapsedIds,
  selectedLayer,
  setSelectedLayer,
  selectedVisionLayer,
  setSelectedVisionLayer,
  activeStage,
  setActiveStage,
  selectedNodeId,
  setSelectedNodeId,
  focusedNodeId,
  setFocusedNodeId,
  spatial,
  setReset3dTrigger,
  setFocus3dTrigger,
  fit,
  panToNode,
  pendingZoomNodeIdRef,
}: UseDiagramNavigationArgs) {
  const [searchQuery, setSearchQuery] = useState('')
  const [showSearchDropdown, setShowSearchDropdown] = useState(false)
  const [searchHighlightIdx, setSearchHighlightIdx] = useState(-1)
  const searchRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const onMouseDown = (e: MouseEvent) => {
      if (searchRef.current && !searchRef.current.contains(e.target as Node)) {
        setShowSearchDropdown(false)
      }
    }
    document.addEventListener('mousedown', onMouseDown)
    return () => document.removeEventListener('mousedown', onMouseDown)
  }, [])

  const toggleNode = (nodeId: string, expanded: boolean) => {
    setExpandedIds(ids => {
      const next = new Set(ids)
      if (expanded) next.delete(nodeId)
      else next.add(nodeId)
      return next
    })
    setCollapsedIds(ids => {
      const next = new Set(ids)
      if (expanded) next.add(nodeId)
      else next.delete(nodeId)
      return next
    })
  }

  const activateNode = (element: EventTarget) => {
    const target = (element as Element).closest('[data-node-id]')
    const nodeId = target?.getAttribute('data-node-id')
    if (!target || !nodeId) return
    const node = layout?.allNodes.get(nodeId)
    setSelectedNodeId(nodeId)
    if (node?.is_expandable) toggleNode(nodeId, node.isExpanded)
  }

  const handleSelectPreset = (p: DetailPreset) => {
    setPreset(p)
    setExpandedIds(new Set())
    setCollapsedIds(new Set())
  }

  const handleSelectTextLayer = (newLayer: number) => {
    if (!spec) {
      setSelectedLayer(newLayer)
      return
    }
    const oldLayer = selectedLayer
    const nextTree = compiledScene
      ? compiledScene.buildSemanticTreeForLayer(newLayer, selectedVisionLayer)
      : buildSemanticTree(spec, tensors, newLayer, selectedVisionLayer)
    if (focusedNodeId) {
      const remapped = remapLayerNodeId(focusedNodeId, oldLayer, newLayer, spec)
      setFocusedNodeId(treeContainsId(nextTree, remapped) ? remapped : null)
    }
    if (selectedNodeId) {
      const remapped = remapLayerNodeId(selectedNodeId, oldLayer, newLayer, spec)
      setSelectedNodeId(treeContainsId(nextTree, remapped) ? remapped : null)
    }
    setExpandedIds(prev => new Set(Array.from(prev).map(id => remapLayerNodeId(id, oldLayer, newLayer, spec))))
    setCollapsedIds(prev => new Set(Array.from(prev).map(id => remapLayerNodeId(id, oldLayer, newLayer, spec))))
    setSelectedLayer(newLayer)
  }

  const handleSelectVisionLayer = (newVLayer: number) => {
    if (!spec) {
      setSelectedVisionLayer(newVLayer)
      return
    }
    const oldVLayer = selectedVisionLayer
    const nextTree = compiledScene
      ? compiledScene.buildSemanticTreeForLayer(selectedLayer, newVLayer)
      : buildSemanticTree(spec, tensors, selectedLayer, newVLayer)
    if (focusedNodeId) {
      const remapped = remapVisionLayerNodeId(focusedNodeId, oldVLayer, newVLayer)
      setFocusedNodeId(treeContainsId(nextTree, remapped) ? remapped : null)
    }
    if (selectedNodeId) {
      const remapped = remapVisionLayerNodeId(selectedNodeId, oldVLayer, newVLayer)
      setSelectedNodeId(treeContainsId(nextTree, remapped) ? remapped : null)
    }
    setExpandedIds(prev => new Set(Array.from(prev).map(id => remapVisionLayerNodeId(id, oldVLayer, newVLayer))))
    setCollapsedIds(prev => new Set(Array.from(prev).map(id => remapVisionLayerNodeId(id, oldVLayer, newVLayer))))
    setSelectedVisionLayer(newVLayer)
  }

  const handleResetDetail = () => {
    setPreset(1)
    setExpandedIds(new Set())
    setCollapsedIds(new Set())
    setActiveStage('all')
    setFocusedNodeId(null)
    setSelectedNodeId(null)
    if (spatial) setReset3dTrigger(n => n + 1)
    else fit()
  }

  const fullTreeEntries = useMemo(() => {
    if (!semanticTree) return []
    const dedup = new Map<string, SearchTreeEntry>()
    for (const entry of collectSemanticTreeEntries(semanticTree)) {
      if (!dedup.has(entry.node.id)) dedup.set(entry.node.id, entry)
    }
    return Array.from(dedup.values())
  }, [semanticTree])

  const searchMatches = useMemo(() => {
    const q = searchQuery.toLowerCase().trim()
    if (!q || fullTreeEntries.length === 0) return []
    const scored: Array<{ entry: SearchTreeEntry; score: number }> = []
    for (const entry of fullTreeEntries) {
      const n = entry.node
      let score = 0
      if (n.label.toLowerCase().includes(q) || n.id.toLowerCase().includes(q) || n.kind.toLowerCase().includes(q)) score = 3
      else if ((n.badge && n.badge.toLowerCase().includes(q)) || (n.sublabel && n.sublabel.toLowerCase().includes(q))) score = 2
      else if (n.evidence && n.evidence.toLowerCase().includes(q)) score = 1
      if (score > 0) scored.push({ entry, score })
    }
    scored.sort((a, b) => b.score - a.score)
    return scored.slice(0, 10).map(s => s.entry)
  }, [fullTreeEntries, searchQuery])

  const handleZoomToNode = (entry: SearchTreeEntry) => {
    const { node, ancestors } = entry
    setExpandedIds(prev => {
      const next = new Set(prev)
      for (const anc of ancestors) next.add(anc)
      return next
    })
    setCollapsedIds(prev => {
      const next = new Set(prev)
      for (const anc of ancestors) next.delete(anc)
      next.delete(node.id)
      return next
    })
    if (node.default_detail_level > preset) setPreset(node.default_detail_level)
    if (activeStage !== 'all' && node.component && node.component !== activeStage && node.component !== 'head') {
      setActiveStage('all')
    }
    setSelectedNodeId(node.id)
    setShowSearchDropdown(false)
    setSearchQuery('')
    setSearchHighlightIdx(-1)
    if (spatial) {
      setFocus3dTrigger(n => n + 1)
      return
    }
    const alreadyLaidOut = layout?.allNodes.get(node.id)
    if (alreadyLaidOut && node.default_detail_level <= preset && ancestors.every(a => layout?.allNodes.get(a)?.isExpanded !== false)) {
      panToNode(alreadyLaidOut)
    } else {
      pendingZoomNodeIdRef.current = node.id
    }
  }

  return {
    searchQuery,
    setSearchQuery,
    showSearchDropdown,
    setShowSearchDropdown,
    searchHighlightIdx,
    setSearchHighlightIdx,
    searchRef,
    searchMatches,
    toggleNode,
    activateNode,
    handleSelectPreset,
    handleSelectTextLayer,
    handleSelectVisionLayer,
    handleResetDetail,
    handleZoomToNode,
  }
}
