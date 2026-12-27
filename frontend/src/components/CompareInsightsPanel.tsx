/**
 * Interactive Compare / Diff / Merge / Adapter Overlay panel (`#194`).
 */
import { useMemo, useState } from 'react'
import { diffCheckpoints, type TensorDiffKind } from '../engine/diff/checkpointDiff'
import { analyzeMergeCompatibility, type MergeMethod } from '../engine/merge/compatibility'
import type { AdapterOverlaySummary } from '../engine/adapters'
import type { TensorInfo } from '../graph/types'
import type { ArchSpec } from '../engine/spec'

interface Props {
  modelAId: string
  modelBId: string
  specA: ArchSpec
  specB: ArchSpec
  tensorsA: TensorInfo[]
  tensorsB: TensorInfo[]
  adapterOverlay?: AdapterOverlaySummary | null
}

type InsightsTab = 'diff' | 'merge' | 'adapter'
type DiffFilter = 'all' | Exclude<TensorDiffKind, 'unchanged'>

const MERGE_METHODS: Array<{ id: MergeMethod; label: string }> = [
  { id: 'linear', label: 'Linear' },
  { id: 'slerp', label: 'SLERP' },
  { id: 'ties', label: 'TIES' },
  { id: 'dare', label: 'DARE' },
  { id: 'task_arithmetic', label: 'Task Arithmetic' },
]

function fmtShape(shape: number[] | null): string {
  return shape && shape.length > 0 ? `[${shape.join(', ')}]` : '—'
}

export function CompareInsightsPanel({
  modelAId,
  modelBId,
  specA,
  specB,
  tensorsA,
  tensorsB,
  adapterOverlay,
}: Props) {
  const [tab, setTab] = useState<InsightsTab>('diff')
  const [diffFilter, setDiffFilter] = useState<DiffFilter>('all')
  const [diffQuery, setDiffQuery] = useState('')
  const [mergeMethod, setMergeMethod] = useState<MergeMethod>('linear')

  const hasTensors = tensorsA.length > 0 || tensorsB.length > 0
  const diff = useMemo(
    () => (hasTensors ? diffCheckpoints(tensorsA, tensorsB) : null),
    [hasTensors, tensorsA, tensorsB]
  )

  const mergeReport = useMemo(
    () =>
      analyzeMergeCompatibility(
        [
          { id: modelAId, spec: specA, tensors: tensorsA },
          { id: modelBId, spec: specB, tensors: tensorsB },
        ],
        mergeMethod
      ),
    [modelAId, modelBId, specA, specB, tensorsA, tensorsB, mergeMethod]
  )

  const filteredEntries = useMemo(() => {
    if (!diff) return []
    const q = diffQuery.trim().toLowerCase()
    return diff.entries
      .filter(e => (diffFilter === 'all' ? true : e.kind === diffFilter))
      .filter(e => (!q ? true : e.name.toLowerCase().includes(q) || (e.previousName?.toLowerCase().includes(q) ?? false)))
      .slice(0, 120)
  }, [diff, diffFilter, diffQuery])

  const layerBadges = useMemo(() => {
    if (!diff) return []
    return Object.entries(diff.layerChanges).slice(0, 24)
  }, [diff])

  return (
    <section
      className="compare-insights-panel"
      style={{
        marginTop: '14px',
        paddingTop: '12px',
        borderTop: '1px solid var(--border-subtle, #2E3442)',
      }}
    >
      <div role="tablist" aria-label="Checkpoint analysis" style={{ display: 'flex', gap: '8px', marginBottom: '10px', flexWrap: 'wrap' }}>
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'diff'}
          onClick={() => setTab('diff')}
          className={tab === 'diff' ? 'btn-pill is-active' : 'btn-pill'}
        >
          Tensor Diff{diff ? ` (${diff.entries.length})` : ''}
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'merge'}
          onClick={() => setTab('merge')}
          className={tab === 'merge' ? 'btn-pill is-active' : 'btn-pill'}
        >
          Merge Check ({mergeReport.blockers.length} blockers)
        </button>
        {adapterOverlay && (
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'adapter'}
            onClick={() => setTab('adapter')}
            className={tab === 'adapter' ? 'btn-pill is-active' : 'btn-pill'}
          >
            Adapter Overlay ({adapterOverlay.config.kind.toUpperCase()})
          </button>
        )}
      </div>

      {tab === 'diff' && (
        <div>
          {!diff ? (
            <p className="compare-help-text">Tensor headers are not loaded yet for these checkpoints; architectural metrics are shown above.</p>
          ) : (
            <>
              <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap', marginBottom: '8px', fontSize: '12px' }}>
                {([
                  ['all', `All ${diff.entries.length}`],
                  ['added', `+${diff.addedCount} added`],
                  ['removed', `-${diff.removedCount} removed`],
                  ['renamed', `${diff.renamedCount} renamed`],
                  ['shape_changed', `${diff.shapeChangedCount} shape`],
                  ['dtype_changed', `${diff.dtypeChangedCount} dtype`],
                  ['shard_moved', `${diff.shardMovedCount} shard`],
                ] as Array<[DiffFilter, string]>).map(([id, label]) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setDiffFilter(id)}
                    style={{
                      padding: '2px 8px',
                      borderRadius: '999px',
                      border: '1px solid var(--border-subtle, #2E3442)',
                      background: diffFilter === id ? 'var(--accent-cta, #F2A93B)' : 'transparent',
                      color: diffFilter === id ? '#0C0D10' : 'inherit',
                      cursor: 'pointer',
                    }}
                  >
                    {label}
                  </button>
                ))}
                <span style={{ opacity: 0.7, alignSelf: 'center' }}>{diff.unchangedCount} unchanged</span>
              </div>

              {layerBadges.length > 0 && (
                <div style={{ display: 'flex', gap: '4px', flexWrap: 'wrap', marginBottom: '8px', fontSize: '11px' }}>
                  {layerBadges.map(([layer, counts]) => (
                    <span
                      key={layer}
                      style={{
                        padding: '1px 6px',
                        borderRadius: '4px',
                        border: '1px solid var(--border-subtle, #2E3442)',
                      }}
                    >
                      {layer}: +{counts.added}/-{counts.removed}/~{counts.modified}
                    </span>
                  ))}
                </div>
              )}

              <input
                type="search"
                value={diffQuery}
                onChange={e => setDiffQuery(e.target.value)}
                placeholder="Filter tensor names…"
                aria-label="Filter tensor diff"
                style={{
                  width: '100%',
                  marginBottom: '8px',
                  padding: '5px 8px',
                  borderRadius: '6px',
                  border: '1px solid var(--border-subtle, #2E3442)',
                  background: 'transparent',
                  color: 'inherit',
                }}
              />

              {filteredEntries.length === 0 ? (
                <p className="compare-help-text">No tensor header differences match this filter.</p>
              ) : (
                <div style={{ maxHeight: '220px', overflowY: 'auto' }}>
                  <table className="compare-table" style={{ fontSize: '12px' }}>
                    <thead>
                      <tr>
                        <th>Kind</th>
                        <th>Tensor</th>
                        <th>Shape A → B</th>
                        <th>Dtype A → B</th>
                      </tr>
                    </thead>
                    <tbody>
                      {filteredEntries.map(entry => (
                        <tr key={`${entry.kind}:${entry.previousName ?? ''}:${entry.name}`}>
                          <td><code>{entry.kind}</code></td>
                          <td>
                            <code>{entry.name}</code>
                            {entry.previousName && (
                              <div style={{ opacity: 0.7, fontSize: '11px' }}>from {entry.previousName}</div>
                            )}
                          </td>
                          <td>{fmtShape(entry.leftShape)} → {fmtShape(entry.rightShape)}</td>
                          <td>{entry.leftDtype ?? '—'} → {entry.rightDtype ?? '—'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </>
          )}
        </div>
      )}

      {tab === 'merge' && (
        <div>
          <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap', marginBottom: '10px' }}>
            {MERGE_METHODS.map(m => (
              <button
                key={m.id}
                type="button"
                onClick={() => setMergeMethod(m.id)}
                style={{
                  padding: '3px 9px',
                  borderRadius: '6px',
                  border: '1px solid var(--border-subtle, #2E3442)',
                  background: mergeMethod === m.id ? 'var(--accent-cta, #F2A93B)' : 'transparent',
                  color: mergeMethod === m.id ? '#0C0D10' : 'inherit',
                  cursor: 'pointer',
                }}
              >
                {m.label}
              </button>
            ))}
          </div>
          <p style={{ fontWeight: 600, marginBottom: '6px' }}>
            {mergeReport.compatible ? 'Compatible for pre-flight merge' : `Blocked (${mergeReport.blockers.length} conflict${mergeReport.blockers.length === 1 ? '' : 's'})`}
          </p>
          {mergeReport.issues.length === 0 ? (
            <p className="compare-help-text">No structural, precision, or quantization conflicts detected for {mergeMethod.toUpperCase()}.</p>
          ) : (
            <ul style={{ listStyle: 'none', padding: 0, margin: 0, display: 'grid', gap: '6px', fontSize: '12px' }}>
              {mergeReport.issues.map((issue, idx) => (
                <li
                  key={`${issue.code}:${idx}`}
                  style={{
                    padding: '6px 8px',
                    borderRadius: '6px',
                    border: '1px solid var(--border-subtle, #2E3442)',
                  }}
                >
                  <strong style={{ textTransform: 'uppercase', marginRight: '6px' }}>{issue.severity}</strong>
                  <span>{issue.message}</span>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}

      {tab === 'adapter' && adapterOverlay && (
        <div style={{ fontSize: '12px', display: 'grid', gap: '6px' }}>
          <div>
            <strong>{adapterOverlay.config.kind.toUpperCase()}</strong>
            {adapterOverlay.config.r != null && ` · r=${adapterOverlay.config.r}`}
            {adapterOverlay.config.loraAlpha != null && ` · alpha=${adapterOverlay.config.loraAlpha}`}
            {adapterOverlay.config.scaling != null && ` · scale=${adapterOverlay.config.scaling}`}
          </div>
          <div>
            Trainable: <strong>{adapterOverlay.trainableParams.toLocaleString()}</strong> ({adapterOverlay.trainablePct.toFixed(3)}%)
            {' · '}Matched targets: {Math.round(adapterOverlay.matchRate * 100)}% ({adapterOverlay.matchedModules.join(', ') || 'none'})
          </div>
          {adapterOverlay.warnings.length > 0 && (
            <ul style={{ margin: 0, paddingLeft: '18px' }}>
              {adapterOverlay.warnings.map((w, i) => <li key={i}>{w}</li>)}
            </ul>
          )}
        </div>
      )}
    </section>
  )
}
