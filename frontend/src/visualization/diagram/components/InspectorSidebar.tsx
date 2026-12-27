import { Fragment } from 'react'
import { fmtNum, fmtParams, type ArchSpec } from '../../../shared/model-metadata/types'
import { deltaAt, usesRope } from '../../../engine/spec'
import type { MetadataCoverage } from '../../../graph/types'
import type { LayoutedNode } from '../../../engine/semantic/types'
import {
  ChevronDownIcon,
  ChevronUpIcon,
  CloseIcon,
  ExternalLinkIcon,
  FocusIcon,
} from '../../../shared/ui/Icons'
import { formatBytes, formatImageSize, formatModalityLabel, formatPatchSize } from '../diagramHelpers'
import { extractSubfamilyCommonTraits } from '../../../engine/domains/subfamilyMetadata'

const TIER_BADGE_MAP: Record<string, { label: string; cls: string }> = {
  verified_native: { label: 'Native Renderer', cls: 'is-verified' },
  verified_template: { label: 'Verified Template', cls: 'is-verified' },
  declarative_preview: { label: 'Declarative Preview', cls: 'is-config' },
  optional: { label: 'Optional Spec', cls: 'is-partial' },
}

export interface InspectorSidebarProps {
  model: string
  spec: ArchSpec
  selectedLayer: number
  selectedNode: LayoutedNode | null
  focusedNodeId: string | null
  inventoryCoverage: MetadataCoverage | null
  inventoryNote: string | null
  inspectorOpen: boolean
  onCloseInspector: () => void
  onToggleNode: (nodeId: string, expanded: boolean) => void
  onFocusNode: (nodeId: string) => void
}

export function InspectorSidebar({
  model,
  spec,
  selectedLayer,
  selectedNode,
  focusedNodeId,
  inventoryCoverage,
  inventoryNote,
  inspectorOpen,
  onCloseInspector,
  onToggleNode,
  onFocusNode,
}: InspectorSidebarProps) {
  const verificationStatus =
    spec.verification?.status ??
    (spec.param_source === 'safetensors'
      ? 'verified'
      : spec.param_source === 'partial'
        ? 'partial'
        : 'unverified')

  const badgeInfo =
    spec.modality === 'structural'
      ? verificationStatus === 'verified'
        ? { cls: 'is-verified', label: 'SafeTensors Verified' }
        : verificationStatus === 'partial'
          ? {
              cls: 'is-partial',
              label: inventoryCoverage
                ? `Partial Shards (${inventoryCoverage.shardsInspected}/${inventoryCoverage.shardsInspected + inventoryCoverage.shardsNotInspected})`
                : 'Partial Shards',
            }
          : { cls: 'is-config', label: 'Config Estimate' }
      : verificationStatus === 'verified'
        ? { cls: 'is-verified', label: 'SafeTensors Verified' }
        : verificationStatus === 'mismatch'
          ? { cls: 'is-mismatch', label: 'Mismatch Warning' }
          : verificationStatus === 'partial'
            ? {
                cls: 'is-partial',
                label: inventoryCoverage
                  ? `Partial Shards (${inventoryCoverage.shardsInspected}/${inventoryCoverage.shardsInspected + inventoryCoverage.shardsNotInspected})`
                  : 'Partial Shards',
              }
            : { cls: 'is-config', label: 'Config Estimate' }

  const isPureVision = spec.modality === 'vision'
  const isStructural = spec.modality === 'structural'
  const isVlm = spec.modality === 'vlm'
  const domainMeta = spec.domainClassification
  const effectiveModalityDisplay =
    spec.subfamilyGraph && domainMeta
      ? (spec.customArch?.paperOrFamily ?? domainMeta.subfamilyLabel)
      : formatModalityLabel(spec.modality)
  const effectiveModalityBadge =
    spec.subfamilyGraph && domainMeta
      ? (spec.customArch?.archKey ?? domainMeta.domainFamily).toUpperCase().replace(/_/g, ' ')
      : formatModalityLabel(spec.modality)

  const rows: [string, string, string?][] = [
    ['Modality', effectiveModalityDisplay],
    ...(domainMeta
      ? ([
          ['Domain Family', domainMeta.domainLabel],
          ['Subfamily', domainMeta.subfamilyId],
        ] as [string, string, string?][])
      : []),
    ['Model ID', model],
    ['Architecture', spec.architecture],
    ['Model Type', spec.model_type],
    ...(domainMeta?.taskHeads?.length
      ? ([['Task Head', domainMeta.taskHeads.map(h => h.replace(/^head\./, '')).join(', ')]] as [string, string, string?][])
      : []),
    ...(() => {
      const q = spec.quantization ?? domainMeta?.quantization
      if (!q) return [] as [string, string, string?][]
      const parts = [`${q.method.toUpperCase()}${q.bits ? ` (${q.bits}-bit)` : ''}`]
      if (q.subType) parts.push(q.subType)
      if (q.groupSize) parts.push(`g${q.groupSize}`)
      if (q.effectiveBitsPerWeight != null) parts.push(`${q.effectiveBitsPerWeight.toFixed(2)} bpw eff.`)
      const out: [string, string, string?][] = [['Quantization', parts.join(' · ')]]
      if (q.unquantizedLayers && q.unquantizedLayers.length > 0) {
        out.push(['Unquantized', `${q.unquantizedLayers.length} full-precision tensor${q.unquantizedLayers.length === 1 ? '' : 's'}`])
      }
      return out
    })(),
    ...(spec.adapterOverlay
      ? ([
          [
            'Adapter',
            `${spec.adapterOverlay.config.kind.toUpperCase()}${spec.adapterOverlay.config.r != null ? ` r=${spec.adapterOverlay.config.r}` : ''}${spec.adapterOverlay.config.scaling != null ? ` · scale=${spec.adapterOverlay.config.scaling}` : ''} · ${spec.adapterOverlay.trainablePct.toFixed(2)}% trainable`,
          ],
        ] as [string, string, string?][])
      : []),
    ...(domainMeta?.requiresTrustRemoteCode
      ? ([['Custom Code', 'auto_map (trust_remote_code)']] as [string, string, string?][])
      : []),
    [
      spec.delta && spec.param_source !== 'safetensors'
        ? 'Core estimate'
        : !spec.is_moe && spec.tied_embeddings
          ? 'Unique Total (tied)'
          : 'Unique Total',
      spec.verified_params != null
        ? spec.param_source === 'partial' || (inventoryCoverage?.shardsNotInspected ?? 0) > 0
          ? `~${fmtParams(spec.total_params)} est. (${fmtParams(spec.verified_params)} verified in partial shards)`
          : `${fmtParams(spec.verified_params)} (verified)`
        : `~${fmtParams(spec.total_params)} (est.)`,
    ],
    spec.is_moe
      ? [spec.delta ? 'Active estimate' : 'Active Parameters', fmtParams(spec.active_params)]
      : (() => {
          const isPartial = spec.param_source === 'partial' || (inventoryCoverage?.shardsNotInspected ?? 0) > 0
          const baseTotal = isPartial ? spec.total_params : (spec.verified_params ?? spec.total_params)
          const bodyVal = Math.max(0, baseTotal - (spec.embed_params || 0))
          return ['Non-Embedding Body', `${isPartial ? '~' : ''}${fmtParams(bodyVal)}`] as [string, string]
        })(),
  ]

  if (spec.vision) {
    const v = spec.vision
    rows.push(
      ['Vision Hidden', fmtNum(v.hidden_size)],
      [
        'Vision Layers',
        v.num_global_layers > 0
          ? `${fmtNum(v.num_layers)} local + ${fmtNum(v.num_global_layers)} global`
          : fmtNum(v.num_layers),
      ],
      ['Vision Heads', fmtNum(v.attention.num_heads)],
      ['Patch Size', v.patch_size != null ? `${formatPatchSize(v)} (${v.patch_embed_kind})` : '—'],
      ['Image Size', formatImageSize(v.image_size)],
      ['Vision Tokens', v.num_vision_tokens != null ? fmtNum(v.num_vision_tokens) : 'Dynamic'],
      [
        'Vision Attention',
        v.attention.attention_mode === 'windowed_plus_full'
          ? 'Bidirectional (Windowed + Full)'
          : 'Bidirectional (Non-Causal)',
      ]
    )
  }

  if (spec.projector && spec.projector.kind !== 'none') {
    const p = spec.projector
    rows.push(
      [
        'Projector / Merge',
        `${p.kind} (${p.in_dim} → ${p.out_dim}${p.spatial_merge_size > 1 ? `, ${p.spatial_merge_size}×${p.spatial_merge_size}` : ''})`,
      ],
      ['Tokens / Image', p.tokens_per_image != null ? fmtNum(p.tokens_per_image) : 'Dynamic'],
      [
        'Fusion Strategy',
        spec.fusion?.strategy === 'cross_attention'
          ? `Cross-Attention (${spec.fusion.cross_attention_layers.length} layers)`
          : 'Token Concatenation',
      ]
    )
  }

  if (spec.subfamilyGraph) {
    rows.push(
      ['Pipeline Stages', fmtNum(spec.subfamilyGraph.nodes.length)],
      ['Hidden Dimension', fmtNum(spec.hidden_size)],
      ['Core Layers', fmtNum(spec.num_layers)],
      ['Normalization', `${spec.norm_type || 'rmsnorm'} (${spec.norm_mode})`],
    )
    const posMixing = spec.customArch?.distinctiveMechanisms?.[0] || spec.positional || spec.subfamilyGraph.subfamilyTitle
    if (posMixing && posMixing !== effectiveModalityBadge) {
      rows.push(['Position / Mixing', posMixing])
    }
    if (spec.vocab_size) rows.push(['Vocabulary Size', fmtNum(spec.vocab_size)])
  } else if (isStructural && spec.structural) {
    const st = spec.structural
    rows.push(
      ['Source Mode', st.pipelineClass || st.sourceKind.replace(/_/g, ' ')],
      ['Top Components', st.componentNames.join(', ')],
      ['Verified Tensors', fmtNum(st.tensorCount)],
    )
    if (st.notes.length > 0) {
      rows.push(['Discovery Notes', st.notes.join(' · ')])
    }
  } else if (!isPureVision) {
    const delta = deltaAt(spec, selectedLayer)
    if (spec.delta) {
      rows.push(['Layer schedule', spec.hybrid_note ?? 'Hybrid'])
      if (spec.delta.streams) rows.push(['Residual streams', String(spec.delta.streams), 'Grouped in the diagram'])
      for (const t of spec.delta.tables) {
        rows.push([`N-gram table · Text ${t.layer}`, `${fmtNum(t.rows)} × ${t.width}`, 'Padded rows derived from the configured prime hash buckets.'])
        rows.push(['Table parameters', `${(t.rows * t.width / 1e9).toFixed(3)}B · ${t.shards} shards`, 'Counted separately from the core estimate.'])
        rows.push(['N-gram lookup', `2–${t.order} grams · ${t.headsPerOrder} heads each`])
      }
      if (delta) rows.push(['Convolution kernel', String(delta.kernel)], ['State per head', `${delta.keyDim} × ${delta.valueDim}`])
      else if (spec.delta.indexBudget) rows.push(['Index budget', fmtNum(spec.delta.indexBudget)])
      rows.push(['Estimate scope', 'Core model', 'Excludes auxiliary prediction, n-gram tables, indexer and hyper-connection overhead.'])
    }
    const isEncoderOnly = spec.modality === 'encoder_only'
    const isEncDec = spec.modality === 'encoder_decoder' && spec.encoder_decoder
    rows.push(
      ...(isEncDec
        ? ([
            ['Encoder Layers', fmtNum(spec.encoder_decoder!.encoder_layers)],
            ['Decoder Layers', fmtNum(spec.encoder_decoder!.decoder_layers)],
          ] as [string, string][])
        : ([[isVlm ? 'Text Layers' : isEncoderOnly ? 'Encoder Layers' : 'Layers', fmtNum(spec.num_layers)]] as [string, string][])),
      ['Hidden Dimension', fmtNum(spec.hidden_size)],
      ['Head Dimension', fmtNum(delta?.valueDim ?? spec.attention?.head_dim)],
      ['Attention Kind', delta ? 'Gated DeltaNet' : spec.delta?.indexBudget ? 'Indexed GQA' : spec.attention?.kind || '—'],
      ...(isEncoderOnly
        ? [[
            'Attention Mask',
            spec.attention?.sliding_window ? `Bidirectional (Local W=${fmtNum(spec.attention.sliding_window)} + Global)` : 'Bidirectional (Non-Causal)',
          ] as [string, string]]
        : []),
      [delta ? 'Value heads' : 'Attention Heads', fmtNum(delta?.valueHeads ?? spec.attention?.num_heads)],
      [delta ? 'Key heads' : 'KV Heads / Groups', fmtNum(delta?.keyHeads ?? spec.attention?.num_kv_heads)],
      [spec.moe ? 'Expert intermediate' : 'FFN Intermediate', fmtNum(spec.moe?.moe_intermediate_size ?? spec.intermediate_size)],
      ['Normalization', `${spec.norm_type || '—'} (${spec.norm_mode})`],
      ['Position Encoding', delta ? 'Causal convolution' : spec.fusion?.mrope_section ? 'M-RoPE' : spec.rope_layers ? (usesRope(spec, selectedLayer) ? 'RoPE' : 'NoPE') : spec.positional || '—'],
      isEncoderOnly
        ? [
            'Output Head',
            spec.encoder_head_type === 'masked_lm'
              ? spec.tied_embeddings
                ? 'Masked LM (tied to embed)'
                : 'Masked LM'
              : spec.encoder_head_type === 'classifier'
                ? (() => {
                    const nl = spec.num_labels ?? 2
                    return `Classifier (${nl} ${nl === 1 ? 'label' : 'labels'})`
                  })()
                : 'Pooler / Sequence Output',
          ]
        : ['Tied Embeddings', spec.tied_embeddings ? 'Yes (shared with embed_tokens)' : 'No (separate lm_head)'],
      ...(isEncoderOnly
        ? []
        : [['KV Cache / Token', formatBytes(spec.kv_cache_per_token_bytes), spec.kv_cache_note || undefined] as [string, string, string?]]),
      ['Context Length', spec.context_length ? `${fmtNum(spec.context_length)} tokens` : '—'],
      ['Vocabulary Size', fmtNum(spec.vocab_size)]
    )
  }

  return (
    <>
      {inspectorOpen && (
        <div
          className="mobile-inspector-backdrop"
          onClick={onCloseInspector}
          aria-hidden="true"
        />
      )}

      <aside className={`panel contextual-inspector-panel${inspectorOpen ? ' is-sheet-open' : ''}`}>
        <button
          type="button"
          className="mobile-sheet-grab"
          aria-label="Close architecture details"
          onClick={onCloseInspector}
        >
          <span className="mobile-sheet-bar" aria-hidden="true" />
        </button>
        <div className="panel-header">
          <h3>{selectedNode ? selectedNode.label : 'Architecture'}</h3>
          <button
            type="button"
            className="btn-close-panel mobile-inspector-close"
            aria-label="Close details sheet"
            onClick={onCloseInspector}
          >
            <CloseIcon size={15} />
          </button>
        </div>

        <div className="inspector-badges-bar">
          <span className={`modality-pill is-${spec.modality}`}>
            {effectiveModalityBadge}
          </span>
          <span className={`verif-badge ${badgeInfo.cls}`} title={inventoryNote || spec.metadata_note || undefined}>
            {badgeInfo.label}
          </span>
          {domainMeta?.subfamilyId && (() => {
            const traits = extractSubfamilyCommonTraits(domainMeta.subfamilyId, domainMeta)
            const tier = TIER_BADGE_MAP[traits.status]
            return tier ? (
              <span className={`verif-badge ${tier.cls}`} title={`Catalog tier: ${traits.status}`}>
                {tier.label}
              </span>
            ) : null
          })()}
        </div>

        {spec.verification?.issues && spec.verification.issues.length > 0 && (
          <ul className="verif-issues" role="alert">
            {spec.verification.issues.map((issue, idx) => (
              <li key={`${issue.code}-${idx}`}>{issue.message}</li>
            ))}
          </ul>
        )}

        {selectedNode ? (
          <div className="inspector-selected-content">
            <div className="inspector-kind-row">
              <span className="inspector-badge">{selectedNode.badge || selectedNode.kind.toUpperCase()}</span>
              {selectedNode.is_expandable && !focusedNodeId && (
                <button
                  type="button"
                  className="btn-inline-toggle"
                  onClick={() => onToggleNode(selectedNode.id, selectedNode.isExpanded)}
                >
                  {selectedNode.isExpanded ? (
                    <>Collapse <ChevronUpIcon size={11} /></>
                  ) : (
                    <>Expand <ChevronDownIcon size={11} /></>
                  )}
                </button>
              )}
            </div>

            {selectedNode.description && (
              <p className="inspector-desc">{selectedNode.description}</p>
            )}

            <table className="inspector-specs-table">
              <tbody>
                {(selectedNode.verified_params != null || selectedNode.params != null) && (
                  <tr>
                    <th>Parameters</th>
                    <td>
                      {selectedNode.verified_params != null
                        ? selectedNode.param_source === 'partial'
                          ? `${fmtParams(selectedNode.verified_params)} (partial)`
                          : `${fmtParams(selectedNode.verified_params)} (verified)`
                        : selectedNode.params === 0 && selectedNode.kind === 'lm_head' && spec.tied_embeddings
                          ? '0 (tied to embed_tokens)'
                          : selectedNode.param_source === 'config_estimate' || selectedNode.estimated_params != null
                            ? `~${fmtParams(selectedNode.params ?? selectedNode.estimated_params)} (config)`
                            : fmtParams(selectedNode.params)}
                    </td>
                  </tr>
                )}
                {selectedNode.shape_str && (
                  <tr>
                    <th>Dimensions</th>
                    <td><code>{selectedNode.shape_str}</code></td>
                  </tr>
                )}
                {selectedNode.dtype && (
                  <tr>
                    <th>Dtype</th>
                    <td><code>{selectedNode.dtype}</code></td>
                  </tr>
                )}
                {selectedNode.is_causal !== undefined && (
                  <tr>
                    <th>Masking</th>
                    <td>{selectedNode.is_causal ? 'Causal (Lower-Triangular)' : 'Bidirectional (No causal mask)'}</td>
                  </tr>
                )}
                {selectedNode.evidence && (
                  <tr>
                    <th>Evidence</th>
                    <td className="evidence-cell">
                      {selectedNode.evidence.split('.').map((part, idx, arr) => (
                        <Fragment key={idx}>
                          {part}
                          {idx < arr.length - 1 ? (<>.<wbr /></>) : null}
                        </Fragment>
                      ))}
                    </td>
                  </tr>
                )}
              </tbody>
            </table>

            {['attention', 'ffn', 'moe', 'vision_attention', 'vision_ffn', 'projector', 'cross_attention'].includes(selectedNode.kind) &&
              focusedNodeId !== selectedNode.id && (
                <button
                  type="button"
                  className="btn-focus-section"
                  onClick={() => onFocusNode(selectedNode.id)}
                >
                  <FocusIcon size={13} /> Focus Section in Isolation
                </button>
              )}

            {selectedNode.tensors && selectedNode.tensors.length > 0 && (
              <div className="inspector-tensors-box">
                <h4>Associated SafeTensors ({selectedNode.tensors.length})</h4>
                <div className="tensors-table-scroll">
                  <table>
                    <thead>
                      <tr>
                        <th>Tensor</th>
                        <th>Shape</th>
                        <th>Dtype</th>
                        <th>Params</th>
                      </tr>
                    </thead>
                    <tbody>
                      {selectedNode.tensors.map(t => (
                        <tr key={t.name}>
                          <td title={t.name}><code>{t.name}</code></td>
                          <td>{t.shape ? `[${t.shape.join('×')}]` : '—'}</td>
                          <td>{t.dtype || '—'}</td>
                          <td>{t.numel ? fmtParams(t.numel) : '—'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        ) : (
          <div className="inspector-model-overview">
            <table>
              <tbody>
                {rows.map(([k, v, sub]) => (
                  <tr key={k}>
                    <th>{k}</th>
                    <td>
                      {v ?? '—'}
                      {sub && <span className="inspector-subnote">{sub}</span>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            {(inventoryNote || spec.metadata_note) && (
              <p className="note">{inventoryNote || spec.metadata_note}</p>
            )}
            <p className="note">
              Click any module directly in the diagram to inspect its internal operations and SafeTensors weights.
            </p>
            <a
              href={`https://huggingface.co/${model}`}
              target="_blank"
              rel="noreferrer"
              className="hf-external-link"
            >
              Open on Hugging Face <ExternalLinkIcon size={12} />
            </a>
          </div>
        )}
      </aside>
    </>
  )
}
