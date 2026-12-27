import { useState } from 'react'
import { fmtNum, fmtParams, type ArchSpec } from '../../../shared/model-metadata/types'
import type { TensorInfo } from '../../../graph/types'
import { CompareInsightsPanel } from '../../../components/CompareInsightsPanel'
import { StructuralDiff2D } from './StructuralDiff2D'
import { CloseIcon } from '../../../shared/ui/Icons'
import { cleanCompareModelId, formatBytes, formatModalityLabel, formatPatchSize } from '../diagramHelpers'
import type { CompareController } from '../hooks/useCompareController'

interface CompareModalProps {
  model: string
  spec: ArchSpec
  tensors: TensorInfo[]
  compare: CompareController
}

export function CompareModal({ model, spec, tensors, compare }: CompareModalProps) {
  const [tab, setTab] = useState<'table' | 'graph'>('table')
  const {
    showCompareModal,
    setShowCompareModal,
    compareDialogRef,
    compareInputRef,
    placingCompareFocus,
    compareModel,
    setCompareModel,
    compareSpec,
    setCompareSpec,
    compareTensors,
    compareLoading,
    setCompareLoading,
    compareError,
    setCompareError,
    compareSuggestions,
    setCompareSuggestions,
    compareSearchLoading,
    compareSearchError,
    setCompareSearchError,
    setShowCompareSuggestions,
    hasVisibleCompareSuggestions,
    compareHighlightIdx,
    setCompareHighlightIdx,
    selectCompareSuggestion,
  } = compare

  if (!showCompareModal) return null

  const compareHasVisionOrVlm =
    spec.modality === 'vision' ||
    spec.modality === 'vlm' ||
    (compareSpec != null && (compareSpec.modality === 'vision' || compareSpec.modality === 'vlm'))
  const compareIncompatible =
    compareSpec != null &&
    ((spec.modality === 'vision') !== (compareSpec.modality === 'vision') ||
      (spec.modality === 'structural') !== (compareSpec.modality === 'structural'))

  const fmtCompareParams = (s: ArchSpec) => {
    const v = s.verified_params ?? s.total_params
    if (s.verified_params != null) {
      return s.param_source === 'partial'
        ? `~${fmtParams(s.total_params)} (${fmtParams(s.verified_params)} partial)`
        : `${fmtParams(s.verified_params)} (verified)`
    }
    return `~${fmtParams(v)} (est.)`
  }

  return (
    <dialog
      ref={compareDialogRef}
      className="compare-modal-backdrop"
      aria-labelledby="compare-modal-title"
      onCancel={event => {
        event.preventDefault()
        setShowCompareModal(false)
      }}
      onClick={event => {
        if (event.target === event.currentTarget) setShowCompareModal(false)
      }}
      onKeyDown={event => {
        if (event.key !== 'Tab' || event.defaultPrevented) return
        // Keep focus in the dialog even when the browser would tab into its chrome.
        const controls = Array.from(event.currentTarget.querySelectorAll<HTMLElement>(
          'button, input, select, textarea, a[href], [tabindex]'
        )).filter(control => control.tabIndex >= 0 && !control.matches(':disabled') && control.getClientRects().length > 0)
        const first = controls[0]
        const last = controls[controls.length - 1]
        const edge = event.shiftKey ? first : last
        const next = event.shiftKey ? last : first
        if (event.target === edge && next) {
          event.preventDefault()
          next.focus()
        }
      }}
    >
      <div className={`compare-modal${tab === 'graph' ? ' is-diff-wide' : ''}`}>
        <div className="compare-modal-header">
          <h3 id="compare-modal-title">Side-by-Side Architecture Comparison</h3>
          <button
            type="button"
            className="btn-close-panel"
            onClick={() => setShowCompareModal(false)}
            aria-label="Close Comparison"
          >
            <CloseIcon size={14} />
          </button>
        </div>
        <div className="compare-modal-body">
          <div className="compare-selector-row">
            <label htmlFor="compare-model-input">Compare with Model:</label>
            <div className="compare-input-wrap">
              <input
                id="compare-model-input"
                ref={compareInputRef}
                type="text"
                role="combobox"
                aria-autocomplete="list"
                aria-expanded={hasVisibleCompareSuggestions}
                aria-controls="compare-model-suggestions"
                aria-activedescendant={
                  compareHighlightIdx >= 0
                    ? `compare-model-suggestion-${compareHighlightIdx}`
                    : undefined
                }
                value={compareModel}
                onChange={e => {
                  setCompareModel(e.target.value)
                  setCompareSpec(null)
                  setCompareError(null)
                  setCompareLoading(false)
                  setCompareSuggestions([])
                  setCompareSearchError(null)
                  setCompareHighlightIdx(-1)
                  setShowCompareSuggestions(true)
                }}
                onFocus={() => {
                  if (!placingCompareFocus.current) setShowCompareSuggestions(true)
                }}
                onBlur={() => setShowCompareSuggestions(false)}
                onKeyDown={e => {
                  if (e.key === 'ArrowDown' && compareSuggestions.length > 0) {
                    e.preventDefault()
                    setCompareHighlightIdx(index => Math.min(index + 1, compareSuggestions.length - 1))
                  } else if (e.key === 'ArrowUp' && compareSuggestions.length > 0) {
                    e.preventDefault()
                    setCompareHighlightIdx(index => Math.max(index - 1, -1))
                  } else if (e.key === 'Enter') {
                    e.preventDefault()
                    const selected = compareSuggestions[compareHighlightIdx]
                    if (selected) {
                      selectCompareSuggestion(selected.id)
                    } else {
                      const cleaned = cleanCompareModelId(compareModel)
                      if (cleaned) {
                        setCompareModel(cleaned)
                        setShowCompareSuggestions(false)
                      }
                    }
                  } else if (e.key === 'Escape' && hasVisibleCompareSuggestions) {
                    e.preventDefault()
                    e.stopPropagation()
                    setShowCompareSuggestions(false)
                    setCompareHighlightIdx(-1)
                  }
                }}
                placeholder="Search Hugging Face or enter org/model"
              />
              {hasVisibleCompareSuggestions && (
                <ul
                  id="compare-model-suggestions"
                  className="compare-suggestions"
                  role="listbox"
                  aria-label="Hugging Face model suggestions"
                >
                  {compareSuggestions.map((suggestion, index) => (
                    <li key={suggestion.id}>
                      <button
                        id={`compare-model-suggestion-${index}`}
                        type="button"
                        role="option"
                        tabIndex={-1}
                        aria-selected={index === compareHighlightIdx}
                        className={index === compareHighlightIdx ? 'is-highlighted' : ''}
                        onMouseDown={e => e.preventDefault()}
                        onClick={() => selectCompareSuggestion(suggestion.id)}
                      >
                        <strong>{suggestion.id}</strong>
                        <small>
                          {suggestion.author || ''}
                          {suggestion.pipeline_tag ? ` · ${suggestion.pipeline_tag}` : ''}
                        </small>
                      </button>
                    </li>
                  ))}
                </ul>
              )}
              {compareSearchLoading && (
                <span className="compare-search-status" role="status">Searching Hugging Face…</span>
              )}
              {compareSearchError && (
                <span className="compare-search-error" role="alert">{compareSearchError}</span>
              )}
            </div>
          </div>

          {compareLoading ? (
            <div className="compare-loading-state">
              <div className="spinner" />
              <p>Loading {cleanCompareModelId(compareModel) || compareModel} architecture…</p>
            </div>
          ) : compareError ? (
            <p className="compare-error" role="alert">{compareError}</p>
          ) : compareSpec ? (
            compareIncompatible ? (
              <p className="compare-incompatibility-message" role="alert">
                {(spec.modality === 'structural') !== (compareSpec.modality === 'structural')
                  ? 'Cannot compare a structural SafeTensors graph with a standard Transformer/Vision spec directly.'
                  : 'You cannot compare an LLM with a Pure Vision model. Compare compatible architectures such as LLM vs LLM, LLM vs VLM, or Vision vs Vision instead.'}
              </p>
            ) : (
              <>
                <div className="compare-mode-tabs" role="tablist" aria-label="Comparison view mode">
                  <button
                    type="button"
                    role="tab"
                    aria-selected={tab === 'table'}
                    className={`compare-mode-tab${tab === 'table' ? ' is-active' : ''}`}
                    onClick={() => setTab('table')}
                  >
                    Metrics Table
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={tab === 'graph'}
                    className={`compare-mode-tab${tab === 'graph' ? ' is-active' : ''}`}
                    onClick={() => setTab('graph')}
                  >
                    2D Structural Diff
                  </button>
                </div>
                {tab === 'graph' ? (
                  <StructuralDiff2D
                    modelAId={model}
                    modelBId={cleanCompareModelId(compareModel) || compareModel}
                    specA={spec}
                    specB={compareSpec}
                    tensorsA={tensors}
                    tensorsB={compareTensors}
                  />
                ) : (
                <>
                <table className="compare-table">
                  <thead>
                    <tr>
                      <th>Specification Metric</th>
                      <th className="col-model-a">{model}</th>
                      <th className="col-model-b">{cleanCompareModelId(compareModel) || compareModel}</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr className="compare-modality-row">
                      <th>Modality</th>
                      <td className="col-model-a">{formatModalityLabel(spec.modality)}</td>
                      <td className="col-model-b">
                        {formatModalityLabel(compareSpec.modality)}
                        {spec.modality !== compareSpec.modality && <span className="compare-diff-badge">Diff</span>}
                      </td>
                    </tr>
                    {(spec.domainClassification || compareSpec.domainClassification) && (
                      <tr>
                        <th>Domain Family</th>
                        <td className="col-model-a">{spec.domainClassification?.domainLabel || '—'}</td>
                        <td className="col-model-b">
                          {compareSpec.domainClassification?.domainLabel || '—'}
                          {spec.domainClassification?.domainFamily !== compareSpec.domainClassification?.domainFamily && (
                            <span className="compare-diff-badge">Diff</span>
                          )}
                        </td>
                      </tr>
                    )}
                    {(() => {
                      const paramValA = spec.verified_params ?? spec.total_params
                      const paramValB = compareSpec.verified_params ?? compareSpec.total_params
                      const bothPureVision = spec.modality === 'vision' && compareSpec.modality === 'vision'
                      return (
                        <>
                          <tr>
                            <th>Total Parameters</th>
                            <td className="col-model-a">{fmtCompareParams(spec)}</td>
                            <td className="col-model-b">
                              {fmtCompareParams(compareSpec)}
                              {paramValA !== paramValB && <span className="compare-diff-badge">Diff</span>}
                            </td>
                          </tr>
                          {compareHasVisionOrVlm && (
                            <>
                              <tr>
                                <th>Vision Hidden</th>
                                <td className="col-model-a">{spec.vision ? fmtNum(spec.vision.hidden_size) : '—'}</td>
                                <td className="col-model-b">
                                  {compareSpec.vision ? fmtNum(compareSpec.vision.hidden_size) : '—'}
                                  {spec.vision?.hidden_size !== compareSpec.vision?.hidden_size && (
                                    <span className="compare-diff-badge">Diff</span>
                                  )}
                                </td>
                              </tr>
                              <tr>
                                <th>Patch Size</th>
                                <td className="col-model-a">{formatPatchSize(spec.vision)}</td>
                                <td className="col-model-b">
                                  {formatPatchSize(compareSpec.vision)}
                                  {formatPatchSize(spec.vision) !== formatPatchSize(compareSpec.vision) && (
                                    <span className="compare-diff-badge">Diff</span>
                                  )}
                                </td>
                              </tr>
                              <tr>
                                <th>Vision Layers</th>
                                <td className="col-model-a">{spec.vision ? fmtNum(spec.vision.num_layers) : '—'}</td>
                                <td className="col-model-b">
                                  {compareSpec.vision ? fmtNum(compareSpec.vision.num_layers) : '—'}
                                  {spec.vision?.num_layers !== compareSpec.vision?.num_layers && (
                                    <span className="compare-diff-badge">Diff</span>
                                  )}
                                </td>
                              </tr>
                              {!bothPureVision && (
                                <tr>
                                  <th>Projector / Merge</th>
                                  <td className="col-model-a">
                                    {spec.projector && spec.projector.kind !== 'none'
                                      ? `${spec.projector.kind} (${spec.projector.spatial_merge_size}×${spec.projector.spatial_merge_size})`
                                      : '—'}
                                  </td>
                                  <td className="col-model-b">
                                    {compareSpec.projector && compareSpec.projector.kind !== 'none'
                                      ? `${compareSpec.projector.kind} (${compareSpec.projector.spatial_merge_size}×${compareSpec.projector.spatial_merge_size})`
                                      : '—'}
                                    {(spec.projector?.kind !== compareSpec.projector?.kind ||
                                      spec.projector?.spatial_merge_size !== compareSpec.projector?.spatial_merge_size) && (
                                      <span className="compare-diff-badge">Diff</span>
                                    )}
                                  </td>
                                </tr>
                              )}
                            </>
                          )}
                          {!bothPureVision && (
                            <>
                              <tr>
                                <th>Layers</th>
                                <td className="col-model-a">
                                  {spec.encoder_decoder
                                    ? `${fmtNum(spec.encoder_decoder.encoder_layers)} enc + ${fmtNum(spec.encoder_decoder.decoder_layers)} dec`
                                    : fmtNum(spec.num_layers)}
                                </td>
                                <td className="col-model-b">
                                  {compareSpec.encoder_decoder
                                    ? `${fmtNum(compareSpec.encoder_decoder.encoder_layers)} enc + ${fmtNum(compareSpec.encoder_decoder.decoder_layers)} dec`
                                    : fmtNum(compareSpec.num_layers)}
                                  {((spec.encoder_decoder
                                    ? `${spec.encoder_decoder.encoder_layers}+${spec.encoder_decoder.decoder_layers}`
                                    : String(spec.num_layers)) !==
                                    (compareSpec.encoder_decoder
                                      ? `${compareSpec.encoder_decoder.encoder_layers}+${compareSpec.encoder_decoder.decoder_layers}`
                                      : String(compareSpec.num_layers))) && (
                                    <span className="compare-diff-badge">Diff</span>
                                  )}
                                </td>
                              </tr>
                              <tr>
                                <th>Hidden Dimension</th>
                                <td className="col-model-a">{fmtNum(spec.hidden_size)}</td>
                                <td className="col-model-b">
                                  {fmtNum(compareSpec.hidden_size)}
                                  {spec.hidden_size !== compareSpec.hidden_size && (
                                    <span className="compare-diff-badge">Diff</span>
                                  )}
                                </td>
                              </tr>
                            </>
                          )}
                        </>
                      )
                    })()}
                    <tr>
                      <th>Attention Kind</th>
                      <td className="col-model-a">{spec.attention?.kind || '—'}</td>
                      <td className="col-model-b">
                        {compareSpec.attention?.kind || '—'}
                        {spec.attention?.kind !== compareSpec.attention?.kind && <span className="compare-diff-badge">Diff</span>}
                      </td>
                    </tr>
                    <tr>
                      <th>Attention Heads</th>
                      <td className="col-model-a">{fmtNum(spec.attention?.num_heads)}</td>
                      <td className="col-model-b">
                        {fmtNum(compareSpec.attention?.num_heads)}
                        {spec.attention?.num_heads !== compareSpec.attention?.num_heads && <span className="compare-diff-badge">Diff</span>}
                      </td>
                    </tr>
                    <tr>
                      <th>KV Heads / Groups</th>
                      <td className="col-model-a">{fmtNum(spec.attention?.num_kv_heads)}</td>
                      <td className="col-model-b">
                        {fmtNum(compareSpec.attention?.num_kv_heads)}
                        {spec.attention?.num_kv_heads !== compareSpec.attention?.num_kv_heads && <span className="compare-diff-badge">Diff</span>}
                      </td>
                    </tr>
                    <tr>
                      <th>Intermediate Dimension</th>
                      <td className="col-model-a">{fmtNum(spec.intermediate_size)}</td>
                      <td className="col-model-b">
                        {fmtNum(compareSpec.intermediate_size)}
                        {spec.intermediate_size !== compareSpec.intermediate_size && <span className="compare-diff-badge">Diff</span>}
                      </td>
                    </tr>
                    <tr>
                      <th>Normalization</th>
                      <td className="col-model-a">{spec.norm_type || '—'}</td>
                      <td className="col-model-b">
                        {compareSpec.norm_type || '—'}
                        {spec.norm_type !== compareSpec.norm_type && <span className="compare-diff-badge">Diff</span>}
                      </td>
                    </tr>
                    <tr>
                      <th>Positional Embedding</th>
                      <td className="col-model-a">{spec.positional || '—'}</td>
                      <td className="col-model-b">
                        {compareSpec.positional || '—'}
                        {spec.positional !== compareSpec.positional && <span className="compare-diff-badge">Diff</span>}
                      </td>
                    </tr>
                    {!((spec.modality === 'vision' || spec.modality === 'encoder_only') &&
                      (compareSpec.modality === 'vision' || compareSpec.modality === 'encoder_only')) && (
                      <>
                        <tr>
                          <th>KV Cache / Token</th>
                          <td className="col-model-a">{formatBytes(spec.kv_cache_per_token_bytes)}</td>
                          <td className="col-model-b">
                            {formatBytes(compareSpec.kv_cache_per_token_bytes)}
                            {spec.kv_cache_per_token_bytes !== compareSpec.kv_cache_per_token_bytes && (
                              <span className="compare-diff-badge">Diff</span>
                            )}
                          </td>
                        </tr>
                        <tr>
                          <th>Context Window</th>
                          <td className="col-model-a">
                            {spec.context_length ? `${fmtNum(spec.context_length)} tokens` : '—'}
                          </td>
                          <td className="col-model-b">
                            {compareSpec.context_length ? `${fmtNum(compareSpec.context_length)} tokens` : '—'}
                            {spec.context_length !== compareSpec.context_length && (
                              <span className="compare-diff-badge">Diff</span>
                            )}
                          </td>
                        </tr>
                        <tr>
                          <th>Vocab Size</th>
                          <td className="col-model-a">{fmtNum(spec.vocab_size)}</td>
                          <td className="col-model-b">
                            {fmtNum(compareSpec.vocab_size)}
                            {spec.vocab_size !== compareSpec.vocab_size && (
                              <span className="compare-diff-badge">Diff</span>
                            )}
                          </td>
                        </tr>
                      </>
                    )}
                  </tbody>
                </table>
                <CompareInsightsPanel
                  modelAId={model}
                  modelBId={cleanCompareModelId(compareModel) || compareModel}
                  specA={spec}
                  specB={compareSpec}
                  tensorsA={tensors}
                  tensorsB={compareTensors}
                  adapterOverlay={spec.adapterOverlay}
                />
                </>
                )}
              </>
            )
          ) : (
            <p className="compare-help-text">
              Search Hugging Face, choose a suggestion, or enter a valid org/model ID or model URL.
            </p>
          )}
        </div>
      </div>
    </dialog>
  )
}
