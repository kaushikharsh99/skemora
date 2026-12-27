import { useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import { useTheme } from '../../theme'
import {
  DEFAULT_FLOW_PROMPT,
  findFlowStageIndexForNode,
  tokenizePrompt,
} from '../../engine/semantic/flowSimulation'
import {
  buildModelAtlas,
  computeHeadWindowStart,
  resolveActiveHeadScope,
  resolveHeadIsolation,
  type AtlasHeadScope,
  type HeadIsolationState,
} from './scene3dModels'
import { narrateStage } from './scene3dNarration'
import { registerAtlasBuilder } from '../../modular/archetypes/llm/shared'
import {
  stepTourClock,
  type Engine,
  type FlowStage,
  type FlowToken,
  type HoverInfo,
  type LiveSceneState,
  type Scene3DCanvasProps,
  type TourClockState,
  type VisionPatchGrid,
} from './scene3d/types'
import {
  applyViewOffset,
  blockBox,
  CAM_DIR,
  computePanelPx,
  focusStageGoal,
  frameGoal,
  frameSectionGoal,
} from './scene3d/cameraRig'
import { buildContent } from './scene3d/sceneBuilder'
import { mountSceneEngine } from './scene3d/sceneEngine'
import { Scene3DOverlays } from './scene3d/Scene3DOverlays'
import {
  DEFAULT_TOOL_STATE,
  computeHeatPalette,
  type SceneToolState,
} from './scene3d/sceneTools'
import '../../styles/scene3d.css'

registerAtlasBuilder(buildModelAtlas)

export { stepTourClock }
export type { FlowStage, FlowToken, Scene3DCanvasProps, TourClockState, VisionPatchGrid }

export function Scene3DCanvas(props: Scene3DCanvasProps) {
  const { theme } = useTheme()
  const {
    spec,
    preset,
    selectedLayer,
    selectedVisionLayer = 0,
    selectedNodeId,
    onSelectNode,
    flowTimeline,
    flowTokens,
    visionGrid,
    activeStageIndex,
    isPlaying,
    followCamera,
    playbackSpeed,
    resetTrigger = 0,
    focusTrigger = 0,
    onRegisterCapturePng,
    onRegisterExportGlb,
    onRegisterRecordWebM,
    mode = 'tour',
    depth = 'standard',
    onDepthChange,
    stageFilter = 'all',
    onStartTour,
    paused = false,
    buildAtlasOverride,
    narrateStageOverride,
  } = props

  const navRef = useRef<HTMLElement>(null)
  const containerRef = useRef<HTMLDivElement | null>(null)
  const captionElRef = useRef<HTMLDivElement | null>(null)
  const readoutElRef = useRef<HTMLDivElement | null>(null)
  const engineRef = useRef<Engine | null>(null)
  const [webglUnavailable, setWebglUnavailable] = useState(false)
  const [contextLost, setContextLost] = useState(false)
  const [hover, setHover] = useState<HoverInfo | null>(null)
  const [guideOpen, setGuideOpen] = useState(true)
  const [guideExpanded, setGuideExpanded] = useState(false)
  const [selectedHead, setSelectedHead] = useState<number | null>(null)
  const [kvGroupFilter, setKvGroupFilter] = useState<number | null>(null)
  const [pinnedScopePrefix, setPinnedScopePrefix] = useState<string | null>(null)
  const [headWindow, setHeadWindow] = useState<{ start: number; prefix: string | null }>({ start: 0, prefix: null })
  const [tools, setTools] = useState<SceneToolState>(DEFAULT_TOOL_STATE)
  const [toolsOpen, setToolsOpen] = useState(false)
  const [kbFocusBlockId, setKbFocusBlockId] = useState<string | null>(null)
  const [ariaAnnouncement, setAriaAnnouncement] = useState('')

  useEffect(() => {
    setSelectedHead(null)
    setKvGroupFilter(null)
    setPinnedScopePrefix(null)
    setHeadWindow({ start: 0, prefix: null })
    setKbFocusBlockId(null)
  }, [spec, selectedLayer, selectedVisionLayer])

  useEffect(() => {
    if (preset < 3) {
      setSelectedHead(null)
      setKvGroupFilter(null)
      setPinnedScopePrefix(null)
      setHeadWindow({ start: 0, prefix: null })
    }
  }, [preset])

  const stageIdx = Math.max(0, Math.min(flowTimeline.length - 1, activeStageIndex))
  const activeStage = flowTimeline[stageIdx] ?? null

  const tokens = useMemo(() => {
    const src = flowTokens && flowTokens.length > 0 ? flowTokens : tokenizePrompt(DEFAULT_FLOW_PROMPT, spec)
    return src.map(t => ({ text: t.text, tokenId: t.tokenId }))
  }, [flowTokens, spec])
  const tokensKey = tokens.map(t => `${t.text}\u0001${t.tokenId}`).join('\u0002')

  const routing = useMemo(() => flowTimeline.find(s => s.moeRouting)?.moeRouting, [flowTimeline])
  const textPreds = useMemo(() => flowTimeline.find(s => s.id === 'output_logits')?.topPredictions ?? [], [flowTimeline])
  const visionPreds = useMemo(() => flowTimeline.find(s => s.id === 'vision_head')?.topPredictions ?? [], [flowTimeline])

  const atlas = useMemo(() => {
    const opts = {
      tokens,
      grid: visionGrid ?? null,
      preset,
      selectedLayer,
      selectedVisionLayer,
      routing,
      predictions: textPreds,
      visionPredictions: visionPreds,
      depth,
      headWindowStart: headWindow.start,
      headWindowPrefix: headWindow.prefix ?? undefined,
    }
    return buildAtlasOverride ? buildAtlasOverride(opts) : buildModelAtlas(spec, opts)
    // tokensKey captures token content changes
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [buildAtlasOverride, spec, preset, selectedLayer, selectedVisionLayer, tokensKey, visionGrid, routing, textPreds, visionPreds, depth, headWindow.start, headWindow.prefix])

  const currentStageId =
    mode === 'tour'
      ? activeStage?.id ?? null
      : selectedNodeId
        ? flowTimeline[findFlowStageIndexForNode(flowTimeline, selectedNodeId)]?.id ?? null
        : null
  const activeHeadScope: AtlasHeadScope | null = useMemo(
    () => resolveActiveHeadScope(atlas, currentStageId, selectedNodeId, preset, pinnedScopePrefix),
    [atlas, currentStageId, selectedNodeId, preset, pinnedScopePrefix],
  )
  const effectiveSelectedHead =
    activeHeadScope && selectedHead != null && selectedHead < activeHeadScope.totalHeads ? selectedHead : null
  const effectiveKvGroupFilter =
    activeHeadScope && kvGroupFilter != null && kvGroupFilter < activeHeadScope.kvHeads ? kvGroupFilter : null
  const isolation: HeadIsolationState = useMemo(
    () => resolveHeadIsolation(atlas, activeHeadScope, effectiveSelectedHead, effectiveKvGroupFilter),
    [atlas, activeHeadScope, effectiveSelectedHead, effectiveKvGroupFilter],
  )

  useEffect(() => {
    if (pinnedScopePrefix && activeHeadScope && activeHeadScope.prefix !== pinnedScopePrefix) {
      setSelectedHead(null)
      setKvGroupFilter(null)
      setPinnedScopePrefix(null)
      setHeadWindow({ start: 0, prefix: null })
    }
  }, [pinnedScopePrefix, activeHeadScope])

  useEffect(() => {
    setHover(null)
    if (engineRef.current) engineRef.current.hover = null
  }, [headWindow.start, headWindow.prefix])

  const applyHeadSelection = (nextHead: number | null, nextGroup: number | null, explicitPrefix?: string | null) => {
    const scope =
      explicitPrefix && atlas.headScopes?.[explicitPrefix]
        ? atlas.headScopes[explicitPrefix]
        : activeHeadScope
    if (!scope) {
      setSelectedHead(nextHead)
      setKvGroupFilter(nextGroup)
      setPinnedScopePrefix(explicitPrefix ?? null)
      return
    }
    const resolvedGroup =
      nextHead != null && scope.kvHeads < scope.totalHeads
        ? Math.floor(Math.max(0, Math.min(scope.totalHeads - 1, nextHead)) / Math.max(1, scope.groupSize))
        : nextGroup
    const nextStart = computeHeadWindowStart(nextHead, resolvedGroup, scope)
    const nextPin = nextHead != null || resolvedGroup != null ? scope.prefix : null
    if ((nextHead != null || resolvedGroup != null) && engineRef.current) {
      engineRef.current.userOverrideUntil = 0
    }
    setSelectedHead(nextHead)
    setKvGroupFilter(resolvedGroup)
    setPinnedScopePrefix(nextPin)
    setHeadWindow(prev => {
      if (prev.start === nextStart && prev.prefix === nextPin) return prev
      setHover(null)
      if (engineRef.current) engineRef.current.hover = null
      return { start: nextStart, prefix: nextPin }
    })
  }

  const applyHeadSelectionRef = useRef(applyHeadSelection)
  applyHeadSelectionRef.current = applyHeadSelection
  const heatPalette = useMemo(
    () => computeHeatPalette(atlas.blocks, spec, tools.heatLens, theme === 'dark'),
    [atlas.blocks, spec, tools.heatLens, theme],
  )
  const focusableBlocks = useMemo(() => atlas.blocks.filter(b => !b.ghost), [atlas.blocks])

  const live = useRef<LiveSceneState>({
    spec, preset, activeStage, stageIdx, isPlaying, playbackSpeed, followCamera,
    selectedNodeId, flowTimeline, tokens, mode, stageFilter, activeHeadScope, isolation, paused,
    tools, kbFocusBlockId, themeDark: theme === 'dark',
  })
  live.current = {
    spec, preset, activeStage, stageIdx, isPlaying, playbackSpeed, followCamera,
    selectedNodeId, flowTimeline, tokens, mode, stageFilter, activeHeadScope, isolation, paused,
    tools, kbFocusBlockId, themeDark: theme === 'dark',
  }
  const modeRef = useRef(mode)
  modeRef.current = mode
  const onSelectRef = useRef(onSelectNode)
  onSelectRef.current = onSelectNode
  const captureRef = useRef(onRegisterCapturePng)
  captureRef.current = onRegisterCapturePng
  const exportGlbRef = useRef(onRegisterExportGlb)
  exportGlbRef.current = onRegisterExportGlb
  const recordWebMRef = useRef(onRegisterRecordWebM)
  recordWebMRef.current = onRegisterRecordWebM

  useEffect(() => {
    const container = containerRef.current
    if (!container) return
    const mounted = mountSceneEngine({
      container,
      getLive: () => live.current,
      getCaptionEl: () => captionElRef.current,
      getReadoutEl: () => readoutElRef.current,
      onWebglUnavailable: () => setWebglUnavailable(true),
      onContextLost: setContextLost,
      onHoverChange: setHover,
      onSelectNode: id => onSelectRef.current(id),
      onApplyHeadSelection: (h, g, p) => applyHeadSelectionRef.current(h, g, p),
      onRegisterCapturePng: fn => captureRef.current?.(fn),
      onRegisterExportGlb: fn => exportGlbRef.current?.(fn),
      onRegisterRecordWebM: fn => recordWebMRef.current?.(fn),
    })
    if (!mounted) return
    engineRef.current = mounted.engine
    return () => {
      mounted.dispose()
      engineRef.current = null
    }
  }, [])

  useEffect(() => {
    const eng = engineRef.current
    if (!eng) return
    eng.guideWanted = mode === 'tour' && guideOpen
    eng.panelPx = computePanelPx(eng)
    applyViewOffset(eng)
  }, [guideOpen, webglUnavailable, mode])

  const prevModelKeyRef = useRef<string | null>(null)
  useEffect(() => {
    const eng = engineRef.current
    if (!eng || contextLost) return
    const old = eng.content
    const content = buildContent(eng.renderer, atlas, preset, theme === 'dark')
    eng.scene.add(content.root)
    eng.content = content
    if (old) {
      eng.scene.remove(old.root)
      old.lightMap.dispose()
      old.reg.disposeAll()
    }
    eng.guideWanted = mode === 'tour' && guideOpen
    eng.panelPx = computePanelPx(eng)
    applyViewOffset(eng)
    const modelKey = `${spec.name}:${spec.modality}:${spec.num_layers}`
    const modelChanged = prevModelKeyRef.current !== modelKey
    prevModelKeyRef.current = modelKey
    if (modelChanged || !old) {
      const box = new THREE.Box3()
      const tmp = new THREE.Box3()
      for (const id of atlas.heroIds) {
        const b = atlas.blockById.get(id)
        if (b) box.union(blockBox(b, tmp))
      }
      const explore = (modeRef.current ?? 'tour') === 'explore'
      const goal = explore ? frameGoal(eng, atlas.bounds, 1.04) : frameGoal(eng, box.isEmpty() ? atlas.bounds : box, 1.0)
      eng.camera.position.copy(goal.target).addScaledVector(goal.dir, goal.dist)
      eng.controls.target.copy(goal.target)
      eng.controls.update()
      eng.goal = null
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [atlas, theme, contextLost])

  const prevFilter = useRef(stageFilter)
  useEffect(() => {
    if (mode !== 'explore' || stageFilter === prevFilter.current) return
    prevFilter.current = stageFilter
    const eng = engineRef.current
    const c = eng?.content
    if (!eng || !c) return
    eng.userOverrideUntil = 0
    if (stageFilter === 'all') {
      eng.goal = frameGoal(eng, c.atlas.bounds, 1.04)
      return
    }
    const wantStream = stageFilter === 'projector' ? 'proj' : stageFilter
    const box = new THREE.Box3()
    const tmp = new THREE.Box3()
    for (const blk of c.atlas.blocks) {
      if (blk.stream === wantStream) box.union(blockBox(blk, tmp))
    }
    if (!box.isEmpty()) eng.goal = frameGoal(eng, box, 1.08, CAM_DIR)
  }, [stageFilter, mode])

  const lastFocusKey = useRef('')
  useEffect(() => {
    if (!followCamera || !engineRef.current) return
    const key = `${activeStage?.id ?? ''}:${stageIdx}:${atlas.blocks.length}:${effectiveSelectedHead ?? 'all'}:${effectiveKvGroupFilter ?? 'all'}`
    if (key === lastFocusKey.current) return
    lastFocusKey.current = key
    focusStageGoal(engineRef.current, modeRef.current, activeStage, selectedNodeId, flowTimeline, isolation, false)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [followCamera, activeStage, stageIdx, atlas, effectiveSelectedHead, effectiveKvGroupFilter])

  const prevFocusTrigger = useRef(focusTrigger)
  useEffect(() => {
    if (focusTrigger === prevFocusTrigger.current || !engineRef.current) return
    prevFocusTrigger.current = focusTrigger
    focusStageGoal(engineRef.current, modeRef.current, activeStage, selectedNodeId, flowTimeline, isolation, true)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [focusTrigger])

  const prevReset = useRef(resetTrigger)
  useEffect(() => {
    if (resetTrigger === prevReset.current) return
    prevReset.current = resetTrigger
    const eng = engineRef.current
    if (!eng?.content) return
    eng.userOverrideUntil = 0
    eng.goal = frameGoal(eng, eng.content.atlas.bounds, 1.04)
  }, [resetTrigger])

  const narration = useMemo(
    () =>
      activeStage
        ? (narrateStageOverride
            ? narrateStageOverride(activeStage, {
                tokens: tokens.map(t => t.text),
                grid: visionGrid ?? null,
                layer: selectedLayer,
                visionLayer: selectedVisionLayer,
                seqLen: atlas.columnLabels.length,
              })
            : narrateStage(activeStage, {
                spec,
                tokens: tokens.map(t => t.text),
                grid: visionGrid ?? null,
                layer: selectedLayer,
                visionLayer: selectedVisionLayer,
                seqLen: atlas.columnLabels.length,
              }))
        : null,
    [narrateStageOverride, activeStage, spec, tokens, visionGrid, selectedLayer, selectedVisionLayer, atlas],
  )

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const tag = (e.target as HTMLElement | null)?.tagName
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return
    const eng = engineRef.current
    if (!eng) return

    const orbitBy = (dTheta: number, dPhi: number, zoomFactor = 1) => {
      e.preventDefault()
      const off = new THREE.Vector3().copy(eng.camera.position).sub(eng.controls.target)
      const sph = new THREE.Spherical().setFromVector3(off)
      sph.theta += dTheta
      sph.phi = Math.max(0.12, Math.min(Math.PI - 0.12, sph.phi + dPhi))
      sph.radius = Math.max(eng.controls.minDistance, Math.min(eng.controls.maxDistance, sph.radius * zoomFactor))
      off.setFromSpherical(sph)
      eng.camera.position.copy(eng.controls.target).add(off)
      eng.controls.update()
      eng.goal = null
      eng.userOverrideUntil = performance.now() + 6000
    }

    if (e.key === 'ArrowLeft') orbitBy(-Math.PI / 12, 0)
    else if (e.key === 'ArrowRight') orbitBy(Math.PI / 12, 0)
    else if (e.key === 'ArrowUp') orbitBy(0, -Math.PI / 18)
    else if (e.key === 'ArrowDown') orbitBy(0, Math.PI / 18)
    else if (e.key === '+' || e.key === '=') orbitBy(0, 0, 0.84)
    else if (e.key === '-' || e.key === '_') orbitBy(0, 0, 1.19)
    else if (e.key === 'r' || e.key === 'R' || e.key === '0') {
      e.preventDefault()
      setKbFocusBlockId(null)
      eng.userOverrideUntil = 0
      eng.goal = frameGoal(eng, atlas.bounds, 1.04)
      setAriaAnnouncement('Camera reset to fit full model.')
    } else if (e.key === '[' || e.key === ']') {
      if (focusableBlocks.length === 0) return
      e.preventDefault()
      const curIdx = kbFocusBlockId ? focusableBlocks.findIndex(b => b.id === kbFocusBlockId) : -1
      const delta = e.key === ']' ? 1 : -1
      const nextIdx = (curIdx + delta + focusableBlocks.length) % focusableBlocks.length
      const next = focusableBlocks[nextIdx]
      setKbFocusBlockId(next.id)
      const box = blockBox(next, new THREE.Box3())
      eng.userOverrideUntil = 0
      eng.goal = frameGoal(eng, box, 1.25, CAM_DIR)
      const metric = heatPalette.colors.get(next.id)?.valueLabel
      setAriaAnnouncement(
        `${nextIdx + 1} of ${focusableBlocks.length}: ${next.name}, ${next.role}, shape ${next.shape}${metric ? `, ${metric}` : ''}.`,
      )
    } else if (e.key === 'Enter' && kbFocusBlockId) {
      const blk = atlas.blockById.get(kbFocusBlockId)
      if (!blk) return
      e.preventDefault()
      const ranked = blk.stages
        .map(sid => ({ sid, idx: flowTimeline.findIndex(s => s.id === sid) }))
        .filter(r => r.idx >= 0)
        .sort((a, b) => a.idx - b.idx)
      const st = ranked[0] ? flowTimeline[ranked[0].idx] : null
      const target = st?.targetNodeIds?.[0]
      if (target) onSelectNode(target)
      setAriaAnnouncement(`Selected ${blk.name} (${blk.shape}).`)
    } else if (e.key === 'Escape' && kbFocusBlockId) {
      setKbFocusBlockId(null)
      onSelectNode(null)
      setAriaAnnouncement('Cleared 3D block focus.')
    }
  }

  if (webglUnavailable) {
    return (
      <div className="scene3d-fallback" role="status">
        <h3>WebGL2 3D Context Unavailable</h3>
        <p>This browser or headless environment does not expose a WebGL/WebGL2 context. Switch to 2D mode or use Export 2D Schematic SVG to inspect the architecture.</p>
      </div>
    )
  }

  return (
    <div
      className="scene3d-root"
      tabIndex={0}
      role="region"
      aria-label="Interactive 3D tensor atlas. Arrow keys orbit, plus and minus zoom, brackets step blocks, Enter inspects, R resets camera."
      onKeyDown={handleKeyDown}
    >
      <div className="ui-visually-hidden" aria-live="polite" aria-atomic="true">
        {ariaAnnouncement}
      </div>
      <div ref={containerRef} className="scene3d-webgl-mount" />
      <div ref={captionElRef} className="scene3d-caption" aria-hidden="true" style={{ opacity: 0 }}>
        {activeStage && (
          <>
            <strong>{activeStage.title}</strong>
            <code>{activeStage.formula}</code>
          </>
        )}
        <div ref={readoutElRef} className="scene3d-readout" style={{ display: 'none' }} />
      </div>
      <Scene3DOverlays
        mode={mode}
        atlas={atlas}
        flowTimeline={flowTimeline}
        activeStage={activeStage}
        stageIdx={stageIdx}
        narration={narration}
        tokens={tokens}
        guideOpen={guideOpen}
        guideExpanded={guideExpanded}
        onSetGuideOpen={setGuideOpen}
        onToggleGuideExpanded={() => setGuideExpanded(v => !v)}
        activeHeadScope={activeHeadScope}
        effectiveSelectedHead={effectiveSelectedHead}
        effectiveKvGroupFilter={effectiveKvGroupFilter}
        isolation={isolation}
        onApplyHeadSelection={applyHeadSelection}
        navRef={navRef}
        onFrameSection={ids => {
          if (engineRef.current) frameSectionGoal(engineRef.current, atlas, navRef.current, ids)
        }}
        depth={depth}
        onDepthChange={onDepthChange}
        onStartTour={onStartTour}
        contextLost={contextLost}
        hover={hover}
        tools={tools}
        toolsOpen={toolsOpen}
        onToggleToolsOpen={() => setToolsOpen(v => !v)}
        onChangeTools={setTools}
        heatLegend={heatPalette.legend}
      />
    </div>
  )
}

export default Scene3DCanvas
