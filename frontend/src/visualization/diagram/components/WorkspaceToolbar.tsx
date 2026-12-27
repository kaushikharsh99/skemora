import type { ArchSpec } from '../../../shared/model-metadata/types'
import { tableAt, deltaAt, usesRope, isLayerMoe } from '../../../engine/spec'
import type { DetailPreset, DiagramStage } from '../../../engine/semantic/types'
import {
  CheckIcon,
  ChevronDownIcon,
  CloseIcon,
  CompareIcon,
  FitIcon,
  ResetIcon,
  SearchIcon,
  ShareIcon,
  SlidersIcon,
} from '../../../shared/ui/Icons'
import { DETAIL_MODE_META, type SearchTreeEntry } from '../diagramHelpers'
import type { StructuredExportKind } from '../hooks/useDiagramExport'

export interface WorkspaceToolbarProps {
  spec: ArchSpec
  spatial: boolean
  onSetSpatial: (v: boolean) => void
  preset: DetailPreset
  isCustomExpanded: boolean
  focusedNodeId: string | null
  activeStage: DiagramStage
  onSetActiveStage: (stg: DiagramStage) => void
  onSelectPreset: (p: DetailPreset) => void
  onResetDetail: () => void
  selectedLayer: number
  selectedVisionLayer: number
  onSelectTextLayer: (layer: number) => void
  onSelectVisionLayer: (vLayer: number) => void
  searchQuery: string
  onSearchQueryChange: (q: string) => void
  showSearchDropdown: boolean
  onSetShowSearchDropdown: (v: boolean) => void
  searchHighlightIdx: number
  onSetSearchHighlightIdx: React.Dispatch<React.SetStateAction<number>>
  searchMatches: SearchTreeEntry[]
  searchRef: React.RefObject<HTMLDivElement>
  onZoomToNode: (entry: SearchTreeEntry) => void
  mobileToolsOpen: boolean
  onSetMobileToolsOpen: React.Dispatch<React.SetStateAction<boolean>>
  onOpenReportError: () => void
  shortcutButtonRef: React.RefObject<HTMLButtonElement>
  onOpenShortcuts: (trigger: Element) => void
  onOpenCompare: (trigger: HTMLButtonElement) => void
  onOpenTokenizer: () => void
  shareToast: { message: string; isError: boolean } | null
  onShareView: () => void
  onFitOrReset3d: () => void
  onZoomFromCenter: (factor: number) => void
  canUndo: boolean
  canRedo: boolean
  onUndo: () => void
  onRedo: () => void
  filterMatchLabel: string | null
  showExportMenu: boolean
  onSetShowExportMenu: React.Dispatch<React.SetStateAction<boolean>>
  exportRef: React.RefObject<HTMLDivElement>
  onExportWorkspace: (format: 'svg' | 'png') => void
  onExportStructured: (kind: StructuredExportKind) => void
  onPresetDownload: (mode: 'preset1' | 'preset2' | 'preset3', format: 'svg' | 'png') => void
}

export function WorkspaceToolbar(props: WorkspaceToolbarProps) {
  const {
    spec,
    spatial,
    onSetSpatial,
    preset,
    isCustomExpanded,
    focusedNodeId,
    activeStage,
    onSetActiveStage,
    onSelectPreset,
    onResetDetail,
    selectedLayer,
    selectedVisionLayer,
    onSelectTextLayer,
    onSelectVisionLayer,
    searchQuery,
    onSearchQueryChange,
    showSearchDropdown,
    onSetShowSearchDropdown,
    searchHighlightIdx,
    onSetSearchHighlightIdx,
    searchMatches,
    searchRef,
    onZoomToNode,
    mobileToolsOpen,
    onSetMobileToolsOpen,
    onOpenReportError,
    shortcutButtonRef,
    onOpenShortcuts,
    onOpenCompare,
    onOpenTokenizer,
    shareToast,
    onShareView,
    onFitOrReset3d,
    onZoomFromCenter,
    canUndo,
    canRedo,
    onUndo,
    onRedo,
    filterMatchLabel,
    showExportMenu,
    onSetShowExportMenu,
    exportRef,
    onExportWorkspace,
    onExportStructured,
    onPresetDownload,
  } = props

  const isPureVision = spec.modality === 'vision'
  const isStructural = spec.modality === 'structural'
  const isVlm = spec.modality === 'vlm'
  const visionLayersCount = spec.vision?.num_layers ?? (isPureVision ? spec.num_layers : 0)
  const textLayersCount = isPureVision || isStructural ? 0 : spec.num_layers

  return (
    <div className={`diagram-workspace-toolbar${mobileToolsOpen ? ' is-mobile-tools-open' : ''}`} role="toolbar" aria-label="Diagram Controls">
      {mobileToolsOpen && (
        <div className="mobile-tools-backdrop" onClick={() => onSetMobileToolsOpen(false)} aria-hidden="true" />
      )}
      <div className="toolbar-left-group">
        <div className="slider-pills diagram-view-switch" role="group" aria-label="Diagram view">
          <button type="button" aria-pressed={!spatial} onClick={() => onSetSpatial(false)}>2D</button>
          <button type="button" aria-pressed={spatial} onClick={() => onSetSpatial(true)}>3D</button>
        </div>
        <div className="detail-slider-control">
          <div className="slider-pills" role="radiogroup" aria-label="Detail Preset">
            {([1, 2, 3] as DetailPreset[]).map(p => (
              <button
                key={p}
                type="button"
                role="radio"
                aria-checked={preset === p && !isCustomExpanded}
                className={`slider-pill-btn ${preset === p ? 'is-active' : ''}`}
                onClick={() => onSelectPreset(p)}
                title={DETAIL_MODE_META[p].summary}
              >
                {DETAIL_MODE_META[p].label}
              </button>
            ))}
          </div>
          {isCustomExpanded && <span className="custom-indicator-tag">Custom</span>}
        </div>

        {(isCustomExpanded || focusedNodeId || activeStage !== 'all') && (
          <button
            type="button"
            className="toolbar-btn btn-reset-detail"
            onClick={onResetDetail}
            title="Reset all sections to base preset"
          >
            <ResetIcon size={13} /> Reset
          </button>
        )}

        {isVlm && (
          <div className="stage-picker" role="group" aria-label="VLM Stage Filter">
            {([
              ['all', 'All'],
              ['vision', 'Vision'],
              ['projector', 'Projector'],
              ['text', 'Text'],
            ] as const).map(([stg, lbl]) => (
              <button
                key={stg}
                type="button"
                aria-pressed={activeStage === stg}
                className={`stage-pill-btn ${activeStage === stg ? 'is-active' : ''}`}
                onClick={() => onSetActiveStage(stg)}
              >
                {lbl}
              </button>
            ))}
          </div>
        )}

        {(isPureVision || isVlm) && !spec.subfamilyGraph && visionLayersCount > 1 && (
          <div className="layer-picker">
            <label htmlFor="diagram-vision-layer-select" className="ui-visually-hidden">Vision Layer:</label>
            <select
              id="diagram-vision-layer-select"
              value={selectedVisionLayer}
              onChange={e => onSelectVisionLayer(Number(e.target.value))}
            >
              {Array.from({ length: visionLayersCount }, (_, i) => {
                const fullIdx = spec.vision?.attention.fullatt_block_indexes
                const tag = fullIdx
                  ? fullIdx.includes(i)
                    ? ' (Full Attn)'
                    : ' (Windowed)'
                  : ''
                return (
                  <option key={i} value={i}>
                    Vision {i}{tag}
                  </option>
                )
              })}
            </select>
          </div>
        )}

        {!isPureVision && !isStructural && textLayersCount > 1 && (
          <div className="layer-picker">
            <label htmlFor="diagram-layer-select" className={isVlm ? 'ui-visually-hidden' : undefined}>{isVlm ? 'Text Layer:' : 'Layer:'}</label>
            <select
              id="diagram-layer-select"
              value={selectedLayer}
              onChange={e => onSelectTextLayer(Number(e.target.value))}
            >
              {Array.from({ length: textLayersCount }, (_, i) => {
                const tags: string[] = []
                if (spec.fusion?.cross_attention_layers?.includes(i)) tags.push('Cross-Attn')
                const lt = spec.layer_types?.[i]
                if (tableAt(spec, i)) tags.push('N-gram table')
                if (deltaAt(spec, i)) tags.push('DeltaNet')
                else if (spec.delta?.indexBudget && lt === 'full_attention') tags.push('Indexed GQA')
                else if (spec.rope_layers) tags.push(usesRope(spec, i) ? 'RoPE' : 'NoPE')
                else if (lt === 'full_attention') tags.push('Full Attn')
                else if (lt === 'sliding_attention') tags.push('Sliding')
                if (spec.moe && !isLayerMoe(spec, i)) tags.push('Dense')
                const suffix = tags.length > 0 ? ` (${tags.join(', ')})` : ''
                return (
                  <option key={i} value={i}>
                    {isVlm ? `Text ${i}` : `Layer ${i}`}{suffix}
                  </option>
                )
              })}
            </select>
          </div>
        )}

        <div className="component-search-wrap" ref={searchRef}>
          <span className="component-search-icon" aria-hidden="true">
            <SearchIcon size={13} />
          </span>
          <input
            type="text"
            role="combobox"
            className={`component-search-input${filterMatchLabel ? ' has-filter-count' : ''}`}
            aria-label="Search architecture components"
            aria-expanded={showSearchDropdown && searchMatches.length > 0}
            aria-autocomplete="list"
            aria-controls="component-search-listbox"
            aria-activedescendant={showSearchDropdown && searchHighlightIdx >= 0 && searchMatches[searchHighlightIdx] ? `component-search-opt-${searchHighlightIdx}` : undefined}
            placeholder="Search (q_proj, dtype:BF16, layer:0)…"
            value={searchQuery}
            onChange={e => {
              onSearchQueryChange(e.target.value)
              onSetSearchHighlightIdx(-1)
              onSetShowSearchDropdown(true)
            }}
            onFocus={() => onSetShowSearchDropdown(true)}
            onKeyDown={e => {
              if (e.key === 'Escape') {
                onSetShowSearchDropdown(false)
                onSetSearchHighlightIdx(-1)
                return
              }
              if (e.key === 'ArrowDown' && searchMatches.length > 0) {
                e.preventDefault()
                onSetShowSearchDropdown(true)
                onSetSearchHighlightIdx(prev => Math.min(prev + 1, searchMatches.length - 1))
                return
              }
              if (e.key === 'ArrowUp' && searchMatches.length > 0) {
                e.preventDefault()
                onSetSearchHighlightIdx(prev => Math.max(prev - 1, 0))
                return
              }
              if (e.key === 'Enter' && searchMatches.length > 0) {
                e.preventDefault()
                const target = searchMatches[Math.max(0, searchHighlightIdx)]
                if (target) onZoomToNode(target)
              }
            }}
          />
          {showSearchDropdown && searchMatches.length > 0 && (
            <div id="component-search-listbox" className="component-search-dropdown" role="listbox" aria-label="Component search results">
              {searchMatches.map((entry, idx) => (
                <button
                  key={entry.node.id}
                  id={`component-search-opt-${idx}`}
                  type="button"
                  role="option"
                  aria-selected={idx === searchHighlightIdx}
                  className={`search-match-item ${idx === searchHighlightIdx ? 'is-highlighted' : ''}`}
                  onClick={() => onZoomToNode(entry)}
                >
                  <span className="search-match-label" title={entry.node.label}>
                    {entry.node.label}
                  </span>
                  <span className="search-match-badge">{entry.node.badge || entry.node.kind}</span>
                </button>
              ))}
            </div>
          )}
          {filterMatchLabel && (
            <span className="diagram-filter-count" role="status" aria-live="polite">
              {filterMatchLabel}
            </span>
          )}
        </div>
      </div>

      <button
        type="button"
        className={`toolbar-btn mobile-tools-toggle${mobileToolsOpen ? ' is-active' : ''}`}
        aria-label={mobileToolsOpen ? 'Close tools menu' : 'Open diagram tools'}
        aria-expanded={mobileToolsOpen}
        onClick={() => onSetMobileToolsOpen(v => !v)}
      >
        {mobileToolsOpen ? <CloseIcon size={14} /> : <SlidersIcon size={14} />}
        <span>Tools</span>
      </button>

      <div className="toolbar-right-group">
        <div className="mobile-tools-header">
          <strong>Diagram tools</strong>
          <button type="button" className="btn-close-panel" aria-label="Close tools" onClick={() => onSetMobileToolsOpen(false)}>
            <CloseIcon size={14} />
          </button>
        </div>
        <button
          type="button"
          className="toolbar-btn btn-report-error"
          onClick={onOpenReportError}
          title="Report an error, inaccuracy, or correction for this model"
        >
          Report Error
        </button>
        <button
          ref={shortcutButtonRef}
          type="button"
          className="toolbar-btn toolbar-icon-only"
          aria-label="Keyboard shortcuts"
          aria-haspopup="dialog"
          title="Keyboard shortcuts (?)"
          onClick={event => onOpenShortcuts(event.currentTarget)}
        >
          <span aria-hidden="true">?</span>
        </button>
        <button
          type="button"
          className="toolbar-btn btn-compare"
          onClick={event => onOpenCompare(event.currentTarget)}
          title="Compare with another architecture"
        >
          <CompareIcon size={13} /> Compare
        </button>
        <button
          type="button"
          className="toolbar-btn"
          onClick={() => {
            onOpenTokenizer()
            onSetMobileToolsOpen(false)
          }}
          title="Inspect real HF tokenizer.json & KV-cache decode growth"
        >
          Tokens/KV
        </button>
        <button
          type="button"
          className="toolbar-btn btn-share toolbar-icon-only"
          onClick={onShareView}
          title={shareToast && !shareToast.isError ? 'Link copied' : 'Copy a shareable link to this view'}
          aria-label={shareToast && !shareToast.isError ? 'Link copied' : 'Share view link'}
        >
          {shareToast && !shareToast.isError ? <CheckIcon size={14} /> : <ShareIcon size={14} />}
        </button>
        <button
          type="button"
          className="toolbar-btn toolbar-icon-only"
          onClick={() => {
            onFitOrReset3d()
            onSetMobileToolsOpen(false)
          }}
          title={spatial ? 'Reset 3D camera (R)' : 'Fit entire diagram'}
          aria-label={spatial ? 'Reset 3D camera' : 'Fit to screen'}
        >
          <FitIcon size={14} />
        </button>
        <div className="diagram-history-group" role="group" aria-label="History">
          <button
            type="button"
            className="toolbar-btn toolbar-icon-only"
            disabled={!canUndo}
            onClick={onUndo}
            title="Undo (Ctrl/Cmd+Z)"
            aria-label="Undo"
          >
            <svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M5 3L2 6l3 3" /><path d="M2 6h8a4 4 0 1 1 0 8H7" />
            </svg>
          </button>
          <button
            type="button"
            className="toolbar-btn toolbar-icon-only"
            disabled={!canRedo}
            onClick={onRedo}
            title="Redo (Ctrl/Cmd+Shift+Z)"
            aria-label="Redo"
          >
            <svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M11 3l3 3-3 3" /><path d="M14 6H6a4 4 0 1 0 0 8h3" />
            </svg>
          </button>
        </div>
        {!spatial && (
          <div className="toolbar-zoom-group" role="group" aria-label="Zoom">
            <button
              type="button"
              className="toolbar-btn"
              onClick={() => onZoomFromCenter(1 / 1.2)}
              title="Zoom Out"
              aria-label="Zoom Out"
            >
              {'\u2212'}
            </button>
            <button
              type="button"
              className="toolbar-btn"
              onClick={() => onZoomFromCenter(1.2)}
              title="Zoom In"
              aria-label="Zoom In"
            >
              +
            </button>
          </div>
        )}

        <div className="toolbar-export-stack">
          <div className="export-dropdown-wrap" ref={exportRef}>
            <button
              type="button"
              className="toolbar-btn btn-export-main"
              onClick={() => onSetShowExportMenu(prev => !prev)}
              aria-expanded={showExportMenu}
            >
              {spatial ? 'Export 3D' : 'Export 2D'} <ChevronDownIcon size={12} />
            </button>

            {showExportMenu && (
              <div className="export-menu-dropdown" role="menu">
                <div className="export-menu-section-title">Current Active View</div>
                <button type="button" role="menuitem" onClick={() => onExportWorkspace('svg')}>
                  <b>{spatial ? 'Export 2D Schematic SVG' : 'Export 2D SVG (Current)'}</b>
                  <small>{spatial ? 'Schematic vector projection (not live 3D angle)' : 'Exact current arrangement · SVG vector'}</small>
                </button>
                <button type="button" role="menuitem" onClick={() => onExportWorkspace('png')}>
                  <b>{spatial ? 'Export 3D PNG (Live Camera)' : 'Export 2D PNG (Current)'}</b>
                  <small>{spatial ? 'Exact live WebGL2 orbit & selection · PNG' : 'Exact current arrangement · PNG'}</small>
                </button>
                {spatial && (
                  <>
                    <button type="button" role="menuitem" onClick={() => onExportStructured('glb')}>
                      <b>Export 3D GLB Scene</b>
                      <small>Binary glTF (.glb) for Blender / viewers</small>
                    </button>
                    <button type="button" role="menuitem" onClick={() => onExportStructured('webm')}>
                      <b>Record 3D WebM Clip</b>
                      <small>3-second live canvas recording</small>
                    </button>
                  </>
                )}

                <div className="export-menu-divider" />
                <div className="export-menu-section-title">Structured, Code & Embed</div>
                <button type="button" role="menuitem" onClick={() => onExportStructured('mermaid')}>
                  <b>Mermaid Flowchart (.mmd)</b>
                  <small>Docs / GitHub Markdown diagram</small>
                </button>
                <button type="button" role="menuitem" onClick={() => onExportStructured('dot')}>
                  <b>Graphviz DOT (.dot)</b>
                  <small>Directed graph source</small>
                </button>
                <button type="button" role="menuitem" onClick={() => onExportStructured('csv')}>
                  <b>Tensor BOM (.csv)</b>
                  <small>Shapes, dtypes, bytes &amp; shards</small>
                </button>
                <button type="button" role="menuitem" onClick={() => onExportStructured('json')}>
                  <b>ArchSpec Bundle (.json)</b>
                  <small>Canonical JSON IR + tensor metadata</small>
                </button>
                <button type="button" role="menuitem" onClick={() => onExportStructured('pytorch')}>
                  <b>PyTorch Skeleton (.py)</b>
                  <small>torch.nn.Module starter + meta check</small>
                </button>
                <button type="button" role="menuitem" onClick={() => onExportStructured('embed')}>
                  <b>Copy Embed Snippet</b>
                  <small>Responsive iframe (?embed=1) &amp; Markdown badge</small>
                </button>

                <div className="export-menu-divider" />
                <div className="export-menu-section-title">2D Publication Presets</div>
                <button type="button" role="menuitem" onClick={() => onPresetDownload('preset1', 'svg')}>
                  <b>Preset 1 · Overview</b>
                  <small>2D SVG vector</small>
                </button>
                <button type="button" role="menuitem" onClick={() => onPresetDownload('preset1', 'png')}>
                  <b>Preset 1 · Overview</b>
                  <small>2D PNG (High-res)</small>
                </button>
                <button type="button" role="menuitem" onClick={() => onPresetDownload('preset2', 'svg')}>
                  <b>Preset 2 · Modules</b>
                  <small>2D SVG vector</small>
                </button>
                <button type="button" role="menuitem" onClick={() => onPresetDownload('preset2', 'png')}>
                  <b>Preset 2 · Modules</b>
                  <small>2D PNG (High-res)</small>
                </button>
                <button type="button" role="menuitem" onClick={() => onPresetDownload('preset3', 'svg')}>
                  <b>Preset 3 · Deep Detail</b>
                  <small>2D SVG vector</small>
                </button>
                <button type="button" role="menuitem" onClick={() => onPresetDownload('preset3', 'png')}>
                  <b>Preset 3 · Deep Detail</b>
                  <small>2D PNG (High-res)</small>
                </button>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
