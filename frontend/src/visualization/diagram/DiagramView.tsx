import { useEffect, useState, useRef, useMemo, lazy, Suspense, useCallback } from 'react'
import { TokenizerDecodeModal } from '../../components/TokenizerDecodeModal'
import type { AtlasOptions } from './atlas/core'
import { buildSemanticTree } from '../../engine/semantic/tree'
import { computeDiagramLayout } from '../../engine/semantic/layout'
import { renderSemanticDiagram } from '../../engine/semantic/render'
import {
  DEFAULT_FLOW_PROMPT,
  buildFlowTimeline,
  buildVisionPatches,
  findFlowStageIndexForNode,
  tokenizeEffectivePrompt,
  type ImagePreset,
} from '../../engine/semantic/flowSimulation'
import type {
  WorkspaceState,
  DetailPreset,
  DiagramStage,
  LayoutedNode,
} from '../../engine/semantic/types'
import { ArrowLeftIcon, CheckIcon, FitIcon, InspectorIcon } from '../../shared/ui/Icons'
import CustomModelRequestModal from './CustomModelRequestModal'
import { useModelLoader } from './hooks/useModelLoader'
import { useUrlState } from './hooks/useUrlState'
import { useDiagramViewport } from './hooks/useDiagramViewport'
import { useDiagramExport } from './hooks/useDiagramExport'
import { useCompareController } from './hooks/useCompareController'
import { useDiagramNavigation } from './hooks/useDiagramNavigation'
import { useDiagramHistory } from './hooks/useDiagramHistory'
import { filterLayoutNodes } from './scene2d/nodeFilter'
import { Diagram2DViewport } from './scene2d/Diagram2DViewport'
import { DiagramMinimap } from './components/DiagramMinimap'
import { DiagramBreadcrumbs } from './components/DiagramBreadcrumbs'
import { ShortcutsModal } from './components/ShortcutsModal'
import { WorkspaceToolbar } from './components/WorkspaceToolbar'
import { InspectorSidebar } from './components/InspectorSidebar'
import { CompareModal } from './components/CompareModal'
import '../../styles/canvas2d.css'

const InferenceWalkthrough = lazy(() => import('../inference/InferenceWalkthrough'))
const Scene3DCanvas = lazy(() => import('./Scene3DCanvas'))

export default function DiagramView({ model }: { model: string }) {
  const [preset, setPreset] = useState<DetailPreset>(1)
  const [expandedIds, setExpandedIds] = useState<Set<string>>(new Set())
  const [collapsedIds, setCollapsedIds] = useState<Set<string>>(new Set())
  const [selectedLayer, setSelectedLayer] = useState<number>(0)
  const [selectedVisionLayer, setSelectedVisionLayer] = useState<number>(0)
  const [activeStage, setActiveStage] = useState<DiagramStage>('all')
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null)
  const [focusedNodeId, setFocusedNodeId] = useState<string | null>(null)
  const [spatial, setSpatial] = useState(() => new URLSearchParams(window.location.search).get('view') === '3d')
  const [depth, setDepth] = useState<NonNullable<AtlasOptions['depth']>>('standard')

  const [showTokenizerModal, setShowTokenizerModal] = useState(false)
  const [showInference, setShowInference] = useState(false)
  const [showCustomRequestModal, setShowCustomRequestModal] = useState(false)
  const [inspectorOpen, setInspectorOpen] = useState(false)
  const [mobileToolsOpen, setMobileToolsOpen] = useState(false)

  const [flowPrompt, setFlowPrompt] = useState(DEFAULT_FLOW_PROMPT)
  const [imagePreset, setImagePreset] = useState<ImagePreset>('native')
  const [activeStageIndex, setActiveStageIndex] = useState(0)
  const [reset3dTrigger, setReset3dTrigger] = useState(0)
  const [focus3dTrigger, setFocus3dTrigger] = useState(0)

  const shortcutDialogRef = useRef<HTMLDialogElement>(null)
  const shortcutCloseRef = useRef<HTMLButtonElement>(null)
  const shortcutTriggerRef = useRef<Element | null>(null)
  const shortcutButtonRef = useRef<HTMLButtonElement>(null)
  const tourTriggerRef = useRef<HTMLButtonElement | null>(null)
  const keyboardNode = useRef<string | null>(null)
  const fittedResetRef = useRef<() => void>(() => {})

  const onResetFitKey = useCallback(() => {
    fittedResetRef.current()
  }, [])
  const { compiledScene, spec, tensors, inventoryCoverage, inventoryNote, err, loading } = useModelLoader(
    model,
    selectedLayer,
    selectedVisionLayer,
    onResetFitKey,
  )
  const compare = useCompareController(model, !loading && spec !== null)

  const semanticTree = useMemo(() => {
    if (compiledScene) return compiledScene.buildSemanticTreeForLayer(selectedLayer, selectedVisionLayer)
    return spec ? buildSemanticTree(spec, tensors, selectedLayer, selectedVisionLayer) : null
  }, [compiledScene, spec, tensors, selectedLayer, selectedVisionLayer])

  const workspaceState: WorkspaceState = useMemo(
    () => ({
      preset,
      expandedIds,
      collapsedIds,
      selectedLayer,
      selectedVisionLayer,
      activeStage,
      selectedNodeId,
      focusedNodeId,
    }),
    [preset, expandedIds, collapsedIds, selectedLayer, selectedVisionLayer, activeStage, selectedNodeId, focusedNodeId]
  )

  const layout = useMemo(() => {
    if (compiledScene) return compiledScene.computeLayout(workspaceState)
    return semanticTree && spec ? computeDiagramLayout(semanticTree, spec, workspaceState) : null
  }, [compiledScene, semanticTree, spec, workspaceState])

  const viewport = useDiagramViewport({ model, spatial, preset, layout, focusedNodeId, loading, err })
  fittedResetRef.current = () => {
    viewport.fittedKeyRef.current = null
  }

  const nav = useDiagramNavigation({
    compiledScene,
    spec,
    tensors,
    semanticTree,
    layout,
    preset,
    setPreset,
    expandedIds,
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
    fit: viewport.fit,
    panToNode: viewport.panToNode,
    pendingZoomNodeIdRef: viewport.pendingZoomNodeIdRef,
  })

  const urlState = useUrlState({
    setSpatial,
    setPreset,
    setSelectedLayer,
    setSelectedVisionLayer,
    setActiveStage,
    setSelectedNodeId,
    setFocusedNodeId,
    setExpandedIds,
    setCollapsedIds,
    setDepth,
    setCompareModel: compare.setCompareModel,
    setShowCompareModal: compare.setShowCompareModal,
    prevFocusRef: viewport.prevFocusRef,
  })

  const exporter = useDiagramExport({
    model,
    spec,
    tensors,
    layout,
    workspaceState,
    spatial,
    preset,
    showShareToast: urlState.showShareToast,
  })

  useEffect(() => {
    if (showInference) return
    const trigger = tourTriggerRef.current
    tourTriggerRef.current = null
    if (trigger?.isConnected) trigger.focus({ preventScroll: true })
  }, [showInference])

  const openShortcuts = (trigger: Element) => {
    const dialog = shortcutDialogRef.current
    if (!dialog || dialog.open || showInference || compare.showCompareModal) return
    shortcutTriggerRef.current = trigger
    dialog.showModal()
    shortcutCloseRef.current?.focus()
  }

  const restoreShortcutFocus = () => {
    const trigger = shortcutTriggerRef.current
    if (!trigger) return
    shortcutTriggerRef.current = null
    if (trigger.isConnected && (trigger instanceof HTMLElement || trigger instanceof SVGElement)) {
      trigger.focus({ preventScroll: true })
    } else {
      shortcutButtonRef.current?.focus({ preventScroll: true })
    }
  }

  const closeShortcuts = () => {
    shortcutDialogRef.current?.close()
    restoreShortcutFocus()
  }

  const history = useDiagramHistory(
    useMemo(() => ({
      preset,
      expandedIds: Array.from(expandedIds).sort(),
      collapsedIds: Array.from(collapsedIds).sort(),
      selectedLayer,
      selectedVisionLayer,
      activeStage,
      selectedNodeId,
      focusedNodeId,
    }), [preset, expandedIds, collapsedIds, selectedLayer, selectedVisionLayer, activeStage, selectedNodeId, focusedNodeId]),
    useCallback(snap => {
      setPreset(snap.preset)
      setExpandedIds(new Set(snap.expandedIds))
      setCollapsedIds(new Set(snap.collapsedIds))
      setSelectedLayer(snap.selectedLayer)
      setSelectedVisionLayer(snap.selectedVisionLayer)
      setActiveStage(snap.activeStage)
      setSelectedNodeId(snap.selectedNodeId)
      setFocusedNodeId(snap.focusedNodeId)
    }, []),
    showInference || compare.showCompareModal || showCustomRequestModal,
  )

  const svgWorkspaceState: WorkspaceState = useMemo(
    () => ({ ...workspaceState, selectedNodeId: null }),
    // Decoupled from selectedNodeId so selecting or hovering never regenerates the SVG string.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [preset, expandedIds, collapsedIds, selectedLayer, selectedVisionLayer, activeStage, focusedNodeId]
  )

  const svgString = useMemo(() => {
    if (spatial) return ''
    if (compiledScene) return compiledScene.renderSvg(svgWorkspaceState, true)
    if (!layout || !spec) return ''
    return renderSemanticDiagram(layout, spec, svgWorkspaceState, { interactive: true, selectedNodeId: null, focusedNodeId })
  }, [compiledScene, layout, spec, svgWorkspaceState, focusedNodeId, spatial])

  const predicateFilter = useMemo(() => {
    if (!layout || spatial) return null
    const q = nav.searchQuery.trim()
    if (!q || !/[:><=]/.test(q)) return null
    return filterLayoutNodes(layout.allNodes, q)
  }, [layout, spatial, nav.searchQuery])

  const filterMatchLabel = predicateFilter
    ? `${predicateFilter.matched.size}/${predicateFilter.total}`
    : null

  const flowTokens = useMemo(
    () => (spec && spec.modality !== 'vision' ? tokenizeEffectivePrompt(flowPrompt, spec) : []),
    [spec, flowPrompt]
  )
  const visionGrid = useMemo(
    () => (spec && spec.modality !== 'llm' ? buildVisionPatches(spec, imagePreset) : null),
    [spec, imagePreset]
  )
  const flowTimeline = useMemo(() => {
    if (!spec || !spatial) return []
    const opts = { prompt: flowPrompt, preset, selectedLayer, selectedVisionLayer, imagePreset }
    return compiledScene ? compiledScene.buildFlowTimeline(opts) : buildFlowTimeline(spec, semanticTree, layout, opts)
  }, [compiledScene, spec, spatial, semanticTree, layout, flowPrompt, preset, selectedLayer, selectedVisionLayer, imagePreset])

  useEffect(() => {
    setActiveStageIndex(prev => (flowTimeline.length === 0 ? 0 : Math.min(prev, flowTimeline.length - 1)))
  }, [flowTimeline.length])

  useEffect(() => {
    if (!keyboardNode.current) return
    const nodes = viewport.stage.current?.querySelectorAll<SVGElement>('[data-node-id]')
    Array.from(nodes ?? []).find(node => node.dataset.nodeId === keyboardNode.current)?.focus()
    keyboardNode.current = null
  }, [svgString, viewport.stage])

  const selectedNode: LayoutedNode | null = useMemo(
    () => (selectedNodeId && layout ? layout.allNodes.get(selectedNodeId) || null : null),
    [selectedNodeId, layout]
  )
  const focusedNode: LayoutedNode | null = useMemo(
    () => (focusedNodeId && layout ? layout.allNodes.get(focusedNodeId) || null : null),
    [focusedNodeId, layout]
  )

  if (err) {
    return (
      <>
        <main className="error" role="alert">
          <h2>Architecture Unavailable</h2>
          <p>{err}</p>
          <p>The configuration for {model} could not be parsed.</p>
          <div className="error-actions">
            <button type="button" className="btn-error-primary" onClick={() => window.location.reload()}>Retry</button>
            <button type="button" className="btn-error-secondary" onClick={() => setShowCustomRequestModal(true)}>Request Architecture</button>
          </div>
        </main>
        <CustomModelRequestModal
          open={showCustomRequestModal}
          onClose={() => setShowCustomRequestModal(false)}
          modelId={model}
          spec={null}
          mode="subfamily"
          errorMessage={err}
        />
      </>
    )
  }

  if (loading || !spec) {
    return (
      <main className="loading" role="status">
        <div className="spinner" />
        <p>Generating interactive architecture diagram…</p>
      </main>
    )
  }

  const isCustomExpanded = expandedIds.size > 0 || collapsedIds.size > 0
  const focusCrumbLayerLabel = focusedNodeId?.startsWith('vision_') || focusedNode?.component === 'vision'
    ? `Vision Layer ${selectedVisionLayer}`
    : focusedNode?.component === 'projector'
      ? 'Multimodal Projector'
      : spec.modality === 'vlm'
        ? `Text Layer ${selectedLayer}`
        : `Layer ${selectedLayer}`

  return (
    <div
      className="interactive-diagram-workspace"
      onKeyDown={event => {
        if (event.key !== '?' || event.defaultPrevented || event.repeat || event.nativeEvent.isComposing ||
          event.ctrlKey || event.metaKey || event.altKey || showInference || compare.showCompareModal || showCustomRequestModal) return
        const target = event.target
        if (!(target instanceof Element) || target.closest('input, textarea, select, [role="textbox"], [role="combobox"], dialog, [role="dialog"]') ||
          (target instanceof HTMLElement && target.isContentEditable)) return
        event.preventDefault()
        openShortcuts(target)
      }}
    >
      <ShortcutsModal
        dialogRef={shortcutDialogRef}
        closeRef={shortcutCloseRef}
        onClose={closeShortcuts}
        onRestoreFocus={restoreShortcutFocus}
      />

      {showInference && (
        <Suspense
          fallback={
            <div className="inference-skeleton-backdrop" role="status" aria-live="polite" aria-label="Loading Watch Live Explanation">
              <div className="inference-skeleton-window">
                <div className="inference-skeleton-header">
                  <div className="skeleton-bar is-title" />
                  <div className="skeleton-bar is-subtitle" />
                </div>
                <div className="inference-skeleton-body">
                  <div className="skeleton-stage-panel" />
                  <div className="skeleton-side-panel">
                    <div className="skeleton-bar is-wide" />
                    <div className="skeleton-bar is-mid" />
                    <div className="skeleton-bar is-wide" />
                  </div>
                </div>
              </div>
            </div>
          }
        >
          <InferenceWalkthrough
            onClose={() => setShowInference(false)}
            spec={spec}
            tree={semanticTree}
            layout={layout}
            preset={preset}
            selectedLayer={selectedLayer}
            selectedVisionLayer={selectedVisionLayer}
            prompt={flowPrompt}
            onPromptChange={setFlowPrompt}
            imagePreset={imagePreset}
            onImagePresetChange={setImagePreset}
            scene={compiledScene}
          />
        </Suspense>
      )}

      <WorkspaceToolbar
        spec={spec}
        spatial={spatial}
        onSetSpatial={setSpatial}
        preset={preset}
        isCustomExpanded={isCustomExpanded}
        focusedNodeId={focusedNodeId}
        activeStage={activeStage}
        onSetActiveStage={setActiveStage}
        onSelectPreset={nav.handleSelectPreset}
        onResetDetail={nav.handleResetDetail}
        selectedLayer={selectedLayer}
        selectedVisionLayer={selectedVisionLayer}
        onSelectTextLayer={nav.handleSelectTextLayer}
        onSelectVisionLayer={nav.handleSelectVisionLayer}
        searchQuery={nav.searchQuery}
        onSearchQueryChange={nav.setSearchQuery}
        showSearchDropdown={nav.showSearchDropdown}
        onSetShowSearchDropdown={nav.setShowSearchDropdown}
        searchHighlightIdx={nav.searchHighlightIdx}
        onSetSearchHighlightIdx={nav.setSearchHighlightIdx}
        searchMatches={nav.searchMatches}
        searchRef={nav.searchRef}
        onZoomToNode={nav.handleZoomToNode}
        mobileToolsOpen={mobileToolsOpen}
        onSetMobileToolsOpen={setMobileToolsOpen}
        onOpenReportError={() => setShowCustomRequestModal(true)}
        shortcutButtonRef={shortcutButtonRef}
        onOpenShortcuts={openShortcuts}
        onOpenCompare={trigger => {
          compare.compareTriggerRef.current = trigger
          compare.setShowCompareModal(true)
        }}
        onOpenTokenizer={() => setShowTokenizerModal(true)}
        shareToast={urlState.shareToast}
        onShareView={() => urlState.handleShareView({
          model, preset, spatial, depth, selectedLayer, selectedVisionLayer,
          activeStage, selectedNodeId, focusedNodeId, expandedIds, collapsedIds,
        })}
        onFitOrReset3d={() => {
          if (spatial) setReset3dTrigger(n => n + 1)
          else viewport.fit(true)
        }}
        onZoomFromCenter={viewport.zoomFromCenter}
        canUndo={history.canUndo}
        canRedo={history.canRedo}
        onUndo={history.undo}
        onRedo={history.redo}
        filterMatchLabel={filterMatchLabel}
        showExportMenu={exporter.showExportMenu}
        onSetShowExportMenu={exporter.setShowExportMenu}
        exportRef={exporter.exportRef}
        onExportWorkspace={exporter.handleExportWorkspace}
        onExportStructured={exporter.handleExportStructured}
        onPresetDownload={exporter.handlePresetDownload}
      />

      {focusedNodeId ? (
        <div className="focus-mode-banner">
          <div className="focus-breadcrumb">
            <span className="crumb-root">Model</span>
            <span className="crumb-sep">/</span>
            <span className="crumb-layer">{focusCrumbLayerLabel}</span>
            <span className="crumb-sep">/</span>
            <span className="crumb-active">{focusedNode?.label || 'Component'}</span>
          </div>
          <button type="button" className="btn-exit-focus" onClick={() => setFocusedNodeId(null)}>
            <ArrowLeftIcon size={12} /> Return to Full Model Architecture
          </button>
        </div>
      ) : (
        <DiagramBreadcrumbs
          semanticTree={semanticTree}
          layout={layout}
          selectedNodeId={selectedNodeId}
          focusedNodeId={focusedNodeId}
          onSelectRoot={() => {
            setSelectedNodeId(null)
            setFocusedNodeId(null)
            if (spatial) setReset3dTrigger(n => n + 1)
            else viewport.fit()
          }}
          onSelectCrumb={id => {
            setSelectedNodeId(id)
            const ln = layout?.allNodes.get(id)
            if (ln && !spatial) viewport.panToNode(ln)
            else if (spatial) setFocus3dTrigger(n => n + 1)
          }}
        />
      )}

      <div className="diagram-canvas-row">
        <div
          className={`stage interactive-stage${spatial ? ' is-spatial' : ''}`}
          role={spatial ? 'region' : undefined}
          aria-label={spatial ? '3D architecture canvas' : undefined}
          tabIndex={spatial ? 0 : undefined}
          ref={viewport.stage}
          onPointerDown={viewport.onDown}
          onPointerMove={viewport.onMove}
          onPointerUp={viewport.endDrag}
          onPointerCancel={viewport.endDrag}
          onLostPointerCapture={viewport.endDrag}
          onClick={e => {
            if (spatial) return
            if (!viewport.skipClick.current || e.detail === 0) nav.activateNode(e.target)
            viewport.skipClick.current = false
          }}
          onKeyDown={e => {
            const tag = (e.target as HTMLElement)?.tagName
            if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return
            if (spatial) {
              if (e.key === 'r' || e.key === 'R') {
                e.preventDefault()
                setReset3dTrigger(n => n + 1)
              }
              return
            }
            if ((e.key === 'Enter' || e.key === ' ') && (e.target as Element).hasAttribute('data-node-id')) {
              e.preventDefault()
              const nextId = (e.target as SVGElement).dataset.nodeId ?? null
              const willToggle = nextId ? Boolean(layout?.allNodes.get(nextId)?.is_expandable) : false
              keyboardNode.current = nextId && (nextId !== selectedNodeId || willToggle) ? nextId : null
              nav.activateNode(e.target)
            }
          }}
        >
          {spatial && layout && spec ? (
            <div className="scene3d-host">
              <Suspense
                fallback={
                  <div className="loading" role="status">
                    <div className="spinner" />
                    <p>Loading 3D WebGL tensor scene…</p>
                  </div>
                }
              >
                <Scene3DCanvas
                  layout={layout}
                  spec={spec}
                  preset={preset}
                  selectedLayer={selectedLayer}
                  selectedVisionLayer={selectedVisionLayer}
                  selectedNodeId={selectedNodeId}
                  onSelectNode={id => {
                    setSelectedNodeId(id)
                    if (id) {
                      const matchedIdx = findFlowStageIndexForNode(flowTimeline, id)
                      if (matchedIdx >= 0) setActiveStageIndex(matchedIdx)
                    }
                  }}
                  flowTimeline={flowTimeline}
                  flowTokens={flowTokens}
                  visionGrid={visionGrid}
                  activeStageIndex={activeStageIndex}
                  isPlaying={false}
                  followCamera={false}
                  playbackSpeed={1}
                  resetTrigger={reset3dTrigger}
                  focusTrigger={focus3dTrigger}
                  stageFilter={activeStage}
                  paused={showInference}
                  onRegisterCapturePng={exporter.handleRegisterCapturePng}
                  onRegisterExportGlb={exporter.handleRegisterExportGlb}
                  onRegisterRecordWebM={exporter.handleRegisterRecordWebM}
                  buildAtlasOverride={compiledScene?.buildAtlas}
                  narrateStageOverride={compiledScene?.narrateStage}
                  mode="explore"
                  depth={depth}
                  onDepthChange={setDepth}
                />
              </Suspense>
            </div>
          ) : (
            <>
              <Diagram2DViewport
                svgString={svgString}
                layout={layout}
                tx={viewport.tx}
                ty={viewport.ty}
                scale={viewport.scale}
                stageRef={viewport.stage}
                selectedNodeId={selectedNodeId}
                focusedNodeId={focusedNodeId}
                matchedNodeIds={predicateFilter ? predicateFilter.matched : null}
              />
              <DiagramMinimap
                layout={layout}
                tx={viewport.tx}
                ty={viewport.ty}
                scale={viewport.scale}
                stageRef={viewport.stage}
                selectedNodeId={selectedNodeId}
                onPanToWorld={viewport.panToWorld}
              />
            </>
          )}

          <button
            type="button"
            className="stage-live-cta"
            onPointerDown={e => e.stopPropagation()}
            onClick={e => {
              e.stopPropagation()
              tourTriggerRef.current = e.currentTarget
              setShowInference(true)
            }}
            title="Watch an animated step-by-step live explanation of this model"
          >
            <svg className="stage-live-icon" width="14" height="14" viewBox="0 0 12 12" aria-hidden="true">
              <path d="M2.5 1.5v9L10.5 6z" fill="currentColor" />
            </svg>
            <span>Watch Live Explanation</span>
          </button>

          <div className="mobile-stage-dock" onPointerDown={e => e.stopPropagation()}>
            {!spatial && (
              <div className="mobile-zoom-pill" role="group" aria-label="Canvas zoom">
                <button type="button" aria-label="Zoom out" onClick={() => viewport.zoomFromCenter(1 / 1.25)}>{'\u2212'}</button>
                <button type="button" aria-label="Fit diagram" onClick={() => viewport.fit(false)}><FitIcon size={13} /></button>
                <button type="button" aria-label="Zoom in" onClick={() => viewport.zoomFromCenter(1.25)}>+</button>
              </div>
            )}
            <button
              type="button"
              className={`mobile-dock-btn${inspectorOpen ? ' is-active' : ''}`}
              aria-expanded={inspectorOpen}
              onClick={() => {
                setMobileToolsOpen(false)
                setInspectorOpen(v => !v)
              }}
            >
              <InspectorIcon size={14} />
              <span>{selectedNode ? selectedNode.label : 'Details'}</span>
            </button>
            <button
              type="button"
              className="mobile-dock-btn is-primary"
              onClick={e => {
                setInspectorOpen(false)
                setMobileToolsOpen(false)
                tourTriggerRef.current = e.currentTarget
                setShowInference(true)
              }}
            >
              <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
                <path d="M2.5 1.5v9L10.5 6z" fill="currentColor" />
              </svg>
              <span>Watch Live</span>
            </button>
          </div>
        </div>

        <InspectorSidebar
          model={model}
          spec={spec}
          selectedLayer={selectedLayer}
          selectedNode={selectedNode}
          focusedNodeId={focusedNodeId}
          inventoryCoverage={inventoryCoverage}
          inventoryNote={inventoryNote}
          inspectorOpen={inspectorOpen}
          onCloseInspector={() => setInspectorOpen(false)}
          onToggleNode={nav.toggleNode}
          onFocusNode={setFocusedNodeId}
        />
      </div>

      {urlState.shareToast && (
        <div className={`share-toast${urlState.shareToast.isError ? ' is-error' : ''}`} role="status">
          {!urlState.shareToast.isError && <CheckIcon size={13} />} {urlState.shareToast.message}
        </div>
      )}

      <CompareModal model={model} spec={spec} tensors={tensors} compare={compare} />

      <TokenizerDecodeModal
        open={showTokenizerModal}
        onClose={() => setShowTokenizerModal(false)}
        modelId={model}
        spec={spec}
        initialPrompt={flowPrompt}
      />

      <CustomModelRequestModal
        open={showCustomRequestModal}
        onClose={() => setShowCustomRequestModal(false)}
        modelId={model}
        spec={spec}
        mode="report"
        initialScope={spatial ? 'Incorrect 3D View' : 'Incorrect 2D Diagram'}
      />
    </div>
  )
}
