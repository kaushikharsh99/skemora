import {
  ATLAS_COLORS,
  type AtlasHeadScope,
  type AtlasLayout,
  type AtlasOptions,
  type AtlasRole,
  type HeadIsolationState,
} from '../scene3dModels'
import type { StageNarration } from '../scene3dNarration'
import { AttentionHeatmap } from './AttentionHeatmap'
import {
  DEFAULT_TOOL_STATE,
  HEAT_LENS_OPTIONS,
  type HeatLegendSwatch,
  type SceneToolState,
  type SliceAxis,
} from './sceneTools'
import type { FlowStage, HoverInfo } from './types'

export interface Scene3DOverlaysProps {
  mode: 'explore' | 'tour'
  atlas: AtlasLayout
  flowTimeline: FlowStage[]
  activeStage: FlowStage | null
  stageIdx: number
  narration: StageNarration | null
  tokens: Array<{ text: string; tokenId: number }>
  guideOpen: boolean
  guideExpanded: boolean
  onSetGuideOpen: (open: boolean) => void
  onToggleGuideExpanded: () => void
  activeHeadScope: AtlasHeadScope | null
  effectiveSelectedHead: number | null
  effectiveKvGroupFilter: number | null
  isolation: HeadIsolationState
  onApplyHeadSelection: (head: number | null, group: number | null, prefix?: string | null) => void
  navRef: React.RefObject<HTMLElement>
  onFrameSection: (ids?: string[]) => void
  depth: NonNullable<AtlasOptions['depth']>
  onDepthChange?: (depth: NonNullable<AtlasOptions['depth']>) => void
  onStartTour?: () => void
  contextLost: boolean
  hover: HoverInfo | null
  tools: SceneToolState
  toolsOpen: boolean
  onToggleToolsOpen: () => void
  onChangeTools: (next: SceneToolState) => void
  heatLegend: HeatLegendSwatch[]
}

export function Scene3DOverlays({
  mode,
  atlas,
  flowTimeline,
  activeStage,
  stageIdx,
  narration,
  tokens,
  guideOpen,
  guideExpanded,
  onSetGuideOpen,
  onToggleGuideExpanded,
  activeHeadScope,
  effectiveSelectedHead,
  effectiveKvGroupFilter,
  isolation,
  onApplyHeadSelection,
  navRef,
  onFrameSection,
  depth,
  onDepthChange,
  onStartTour,
  contextLost,
  hover,
  tools,
  toolsOpen,
  onToggleToolsOpen,
  onChangeTools,
  heatLegend,
}: Scene3DOverlaysProps) {
  const total = Math.max(1, flowTimeline.length)

  return (
    <>
      {mode === 'tour' && activeStage && narration && guideOpen && (
        <aside className={`scene3d-stage-hud scene3d-guide${guideExpanded ? ' is-sheet-expanded' : ''}`} aria-label="Step-by-step explanation">
          <button
            type="button"
            className="sg-sheet-handle"
            aria-label={guideExpanded ? 'Collapse explanation sheet' : 'Expand explanation sheet'}
            aria-expanded={guideExpanded}
            onClick={onToggleGuideExpanded}
          >
            <span className="sg-handle-bar" aria-hidden="true" />
          </button>
          <div className="sg-top">
            <span className="sg-chapter">{narration.chapter}</span>
            <span className="sg-count">Step {stageIdx + 1} / {total}</span>
            <button
              type="button"
              className="sg-hide sg-expand-btn"
              onClick={onToggleGuideExpanded}
              aria-label={guideExpanded ? 'Show compact explanation' : 'Expand explanation'}
            >
              {guideExpanded ? 'Less' : 'More'}
            </button>
            <button
              type="button"
              className="sg-hide"
              onClick={() => {
                if (guideExpanded) onToggleGuideExpanded()
                onSetGuideOpen(false)
              }}
              aria-label="Hide explanation panel"
            >
              Hide
            </button>
          </div>
          <div className="sg-progress" aria-hidden="true">
            {total <= 48 ? (
              flowTimeline.map((s, i) => (
                <span key={`${s.id}-${i}`} className={i < stageIdx ? 'is-done' : i === stageIdx ? 'is-active' : ''} />
              ))
            ) : (
              <span className="is-active" style={{ flex: `0 0 ${((stageIdx + 1) / total) * 100}%` }} />
            )}
          </div>
          <div className="sg-scroll">
            <div className="sg-kicker">{activeStage.title}</div>
            <h3 className="sg-headline">{narration.headline}</h3>
            {narration.body.map((p, i) => (
              <p key={i} className="sg-p">{p}</p>
            ))}
            {narration.analogy && <div className="sg-analogy">{narration.analogy}</div>}
            {narration.legend.length > 0 && (
              <div className="sg-section">
                <div className="sg-label">In the 3D view</div>
                {narration.legend.map((l, i) => (
                  <div key={i} className="sg-legend-row">
                    <i style={{ background: ATLAS_COLORS[l.role].base }} />
                    <span>{l.text}</span>
                  </div>
                ))}
              </div>
            )}
            <div className="sg-section">
              <div className="sg-label">The math</div>
              <code className="sg-formula">{activeStage.formula}</code>
              <div className="sg-shape">output shape <b>{activeStage.tensorShape}</b></div>
            </div>
            {(activeStage.id === 'input_tokens' || activeStage.id === 'tokenizer' || activeStage.id === 'embed_tokens') && (
              <div className="sg-section">
                <div className="sg-label">Tokens</div>
                <div className="sg-tokens">
                  {tokens.map((t, i) => (
                    <span key={i} className="sg-token">
                      <b>{t.text.replace(/\s/g, '\u00b7') || '\u2205'}</b>
                      <small>{t.tokenId}</small>
                    </span>
                  ))}
                </div>
              </div>
            )}
            {activeStage.attentionMatrix && (
              <div className="sg-section">
                <div className="sg-label">Attention pattern (one head, illustrative)</div>
                <AttentionHeatmap matrix={activeStage.attentionMatrix} />
              </div>
            )}
            {activeStage.moeRouting && (
              <div className="sg-section">
                <div className="sg-label">Router choice for the last token (illustrative)</div>
                {activeStage.moeRouting.activeExperts.map((e, i) => (
                  <div key={e} className="sg-bar">
                    <span>Expert {e}</span>
                    <div>
                      <i style={{ width: `${Math.round((activeStage.moeRouting!.gateWeights[i] ?? 0) * 100)}%`, background: ATLAS_COLORS.weight.base }} />
                    </div>
                    <em>{((activeStage.moeRouting!.gateWeights[i] ?? 0) * 100).toFixed(0)}%</em>
                  </div>
                ))}
              </div>
            )}
            {activeStage.topPredictions && activeStage.topPredictions.length > 0 && (
              <div className="sg-section">
                <div className="sg-label">Top predictions (illustrative)</div>
                {activeStage.topPredictions.slice(0, 5).map((p, i) => (
                  <div key={`${p.label}-${i}`} className="sg-bar">
                    <span>{p.label}</span>
                    <div>
                      <i style={{ width: `${Math.round(p.prob * 100)}%`, background: i === 0 ? 'var(--tensor-weight)' : 'var(--tensor-io)' }} />
                    </div>
                    <em>{(p.prob * 100).toFixed(1)}%</em>
                  </div>
                ))}
              </div>
            )}
          </div>
          <div className="sg-foot">
            <div className="sg-keys">
              {(['weight', 'act', 'agg', 'vision', 'adapter'] as AtlasRole[]).filter(r => atlas.blocks.some(b => b.role === r)).map(r => (
                <span key={r}>
                  <i style={{ background: ATLAS_COLORS[r].base }} />
                  {ATLAS_COLORS[r].label}
                </span>
              ))}
              <span><i className="sg-orange" /> every 256 cells</span>
            </div>
            Play or step with the controls above. Hover a tensor to see what feeds a cell; click it to jump to that step. Cell dots are illustrative values.
          </div>
        </aside>
      )}

      {mode === 'tour' && activeStage && !guideOpen && (
        <button type="button" className="scene3d-stage-hud sg-show" onClick={() => onSetGuideOpen(true)}>
          Explain step {stageIdx + 1}: {activeStage.title}
        </button>
      )}

      {activeHeadScope && (
        <div className={`scene3d-head-filter is-${mode}`} role="region" aria-label="Attention head and GQA group filter">
          <span className="shf-tag">
            {activeHeadScope.stream === 'vision' ? `Vision L${activeHeadScope.layer}` : activeHeadScope.prefix.startsWith('eL') ? `Enc L${activeHeadScope.layer}` : `Layer ${activeHeadScope.layer}`}
            {activeHeadScope.kvHeads < activeHeadScope.totalHeads
              ? ` · GQA ${activeHeadScope.groupSize}:1`
              : activeHeadScope.isMla ? ' · MLA' : ' · MHA'}
          </span>
          <label className="shf-control">
            <span className="shf-lbl">Head</span>
            <select
              className="shf-select"
              aria-label="Isolate attention head"
              value={effectiveSelectedHead != null ? String(effectiveSelectedHead) : 'all'}
              onChange={e => {
                const raw = e.target.value
                if (raw === 'all') {
                  onApplyHeadSelection(null, effectiveKvGroupFilter, activeHeadScope.prefix)
                } else {
                  const h = Number(raw)
                  const g = activeHeadScope.kvHeads < activeHeadScope.totalHeads
                    ? Math.floor(h / Math.max(1, activeHeadScope.groupSize))
                    : null
                  onApplyHeadSelection(h, g, activeHeadScope.prefix)
                }
              }}
            >
              <option value="all">All heads (0-{activeHeadScope.totalHeads - 1})</option>
              {Array.from({ length: activeHeadScope.totalHeads }, (_, h) => {
                const g = activeHeadScope.kvHeads < activeHeadScope.totalHeads
                  ? Math.floor(h / Math.max(1, activeHeadScope.groupSize))
                  : null
                return (
                  <option key={h} value={String(h)}>
                    {g != null ? `Head ${h} (KV Group ${g})` : `Head ${h}`}
                  </option>
                )
              })}
            </select>
          </label>
          {activeHeadScope.kvHeads < activeHeadScope.totalHeads && (
            <label className="shf-control">
              <span className="shf-lbl">KV Group</span>
              <select
                className="shf-select"
                aria-label="Filter GQA KV group"
                value={effectiveKvGroupFilter != null ? String(effectiveKvGroupFilter) : 'all'}
                onChange={e => {
                  const raw = e.target.value
                  onApplyHeadSelection(null, raw === 'all' ? null : Number(raw), activeHeadScope.prefix)
                }}
              >
                <option value="all">All KV groups ({activeHeadScope.kvHeads})</option>
                {Array.from({ length: activeHeadScope.kvHeads }, (_, g) => {
                  const start = g * activeHeadScope.groupSize
                  const end = Math.min(activeHeadScope.totalHeads - 1, (g + 1) * activeHeadScope.groupSize - 1)
                  return (
                    <option key={g} value={String(g)}>
                      Group {g} (K_{g}, V_{g} · H{start}-{end})
                    </option>
                  )
                })}
              </select>
            </label>
          )}
          {isolation.active && (
            <button
              type="button"
              className="shf-reset"
              onClick={() => onApplyHeadSelection(null, null, null)}
              title="Show all Z-fanned attention heads"
            >
              All
            </button>
          )}
        </div>
      )}

      {mode === 'explore' && (
        <div className="scene3d-explore-bar">
          {onStartTour && (
            <button type="button" className="scene3d-start-tour" onClick={onStartTour}>
              <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
                <path d="M3 1.8v8.4L10 6z" fill="currentColor" />
              </svg>
              Watch Live Explanation
            </button>
          )}
          <nav ref={navRef} className="atlas-nav" aria-label="3D camera shortcuts">
            <button type="button" onClick={() => onFrameSection()}>
              <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
                <path d="M2 6V2h4m4 0h4v4m0 4v4h-4m-4 0H2v-4" />
              </svg>
              Fit model
            </button>
            {atlas.sections.map((section, i) => (
              <button key={section.id} type="button" onClick={() => onFrameSection(section.blockIds)} title={section.subtitle}>
                <span>{String(i + 1).padStart(2, '0')}</span>{section.title}
              </button>
            ))}
          </nav>
          <div className="atlas-depth" role="group" aria-label="Tensor spacing">
            {(['compact', 'standard', 'expanded'] as const).map((choice, i) => (
              <button type="button" key={choice} aria-pressed={depth === choice} onClick={() => onDepthChange?.(choice)}>
                <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true">
                  {[-1, 0, 1].map(k => (
                    <path
                      key={k}
                      d="M2 9l7-3 7 3-7 3z"
                      transform={`translate(0 ${k * (2 + i * 1.5)})`}
                      fill="currentColor"
                      fillOpacity={0.25 + (k + 1) * 0.28}
                    />
                  ))}
                </svg>
                {['Compact', 'Standard', 'Spread'][i]}
              </button>
            ))}
          </div>
          <span className="scene3d-explore-hint">Drag to orbit · Shift + drag to pan · Scroll to zoom</span>
        </div>
      )}

      <div className={`scene3d-tools-wrap is-${mode}`}>
        {toolsOpen && (
          <div className="scene3d-tools-drawer" role="region" aria-label="3D engineering inspection tools">
            <div className="st-tool-head">
              <strong>3D Inspection Tools</strong>
              <button
                type="button"
                className="st-tool-reset"
                onClick={() => onChangeTools(DEFAULT_TOOL_STATE)}
              >
                Reset
              </button>
            </div>

            <div className="st-tool-group">
              <div className="st-tool-lbl">Cross-section slice</div>
              <div className="st-tool-pills" role="group" aria-label="Slice axis">
                {(['off', 'x', 'y', 'z'] as SliceAxis[]).map(ax => (
                  <button
                    key={ax}
                    type="button"
                    aria-pressed={tools.sliceAxis === ax}
                    onClick={() => onChangeTools({ ...tools, sliceAxis: ax })}
                  >
                    {ax === 'off' ? 'Off' : ax.toUpperCase()}
                  </button>
                ))}
              </div>
              {tools.sliceAxis !== 'off' && (
                <label className="st-tool-slider">
                  <span>Cut {Math.round(tools.sliceFrac * 100)}%</span>
                  <input
                    type="range"
                    min={0}
                    max={100}
                    value={Math.round(tools.sliceFrac * 100)}
                    aria-label={`Slice position along ${tools.sliceAxis.toUpperCase()} axis`}
                    onChange={e => onChangeTools({ ...tools, sliceFrac: Number(e.target.value) / 100 })}
                  />
                </label>
              )}
            </div>

            <div className="st-tool-group">
              <label className="st-tool-slider">
                <span>Explode layers <b>{Math.round(tools.explode * 100)}%</b></span>
                <input
                  type="range"
                  min={0}
                  max={100}
                  value={Math.round(tools.explode * 100)}
                  aria-label="Explode separation slider"
                  onChange={e => onChangeTools({ ...tools, explode: Number(e.target.value) / 100 })}
                />
              </label>
            </div>

            <div className="st-tool-group">
              <div className="st-tool-lbl">Metric color lens</div>
              <div className="st-tool-pills is-wrap" role="group" aria-label="Color heatmap lens">
                {HEAT_LENS_OPTIONS.map(opt => (
                  <button
                    key={opt.id}
                    type="button"
                    title={opt.title}
                    aria-pressed={tools.heatLens === opt.id}
                    onClick={() => onChangeTools({ ...tools, heatLens: opt.id })}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
              {heatLegend.length > 0 && (
                <div className="st-tool-ramp">
                  {heatLegend.map(sw => (
                    <span key={sw.label}>
                      <i style={{ background: sw.color }} />
                      {sw.label}
                    </span>
                  ))}
                </div>
              )}
            </div>

            <div className="st-tool-kbd">
              Keys: Arrows orbit · +/- zoom · [ / ] step · Enter inspect · R reset
            </div>
          </div>
        )}
        <button
          type="button"
          className={`scene3d-tools-toggle${toolsOpen || tools.sliceAxis !== 'off' || tools.explode > 0 || tools.heatLens !== 'role' ? ' is-active' : ''}`}
          aria-expanded={toolsOpen}
          onClick={onToggleToolsOpen}
        >
          Inspect tools
          {(tools.sliceAxis !== 'off' || tools.explode > 0 || tools.heatLens !== 'role') ? ' · On' : ''}
        </button>
      </div>

      {!(mode === 'tour' && activeStage && guideOpen) && (
        <div className="scene3d-legend sg-legend" aria-label="Color legend">
          {tools.heatLens !== 'role' && heatLegend.length > 0 ? (
            <>
              {heatLegend.map(sw => (
                <span key={sw.label}>
                  <i style={{ background: sw.color }} />
                  {sw.label}
                </span>
              ))}
              <span className="sg-legend-note">
                {HEAT_LENS_OPTIONS.find(o => o.id === tools.heatLens)?.label} lens (*estimated)
              </span>
            </>
          ) : (
            <>
              {(['weight', 'act', 'agg', 'vision', 'adapter'] as AtlasRole[]).filter(r => atlas.blocks.some(b => b.role === r)).map(r => (
                <span key={r}>
                  <i style={{ background: ATLAS_COLORS[r].base }} />
                  {ATLAS_COLORS[r].label}
                </span>
              ))}
              <span className="sg-legend-note"><i className="sg-orange" /> every 256 cells</span>
              <span className="sg-legend-note">cell dots: illustrative values</span>
            </>
          )}
        </div>
      )}

      {contextLost && (
        <div className="scene3d-context-lost" role="alert">
          <strong>WebGL Context Interrupted</strong>
          <span>The GPU context was temporarily lost. Waiting for automatic restoration, or switch to 2D view.</span>
        </div>
      )}

      {hover && (
        <div className="scene3d-tooltip" style={{ left: hover.x, top: hover.y }}>
          <div className="st-head">
            <i style={{ background: ATLAS_COLORS[hover.role].base }} />
            <strong>{hover.name}</strong>
          </div>
          {hover.headMeta && <div className="st-headmeta">{hover.headMeta}</div>}
          <div className="st-shape">{hover.shape}</div>
          {hover.cell && <div className="st-cell">{hover.cell}</div>}
          <div className="st-desc">{hover.desc}</div>
        </div>
      )}
    </>
  )
}
