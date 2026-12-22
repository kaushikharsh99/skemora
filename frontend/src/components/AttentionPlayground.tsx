import { useMemo, useState } from 'react'
import { motion } from 'framer-motion'

type MaskMode = 'causal' | 'bidirectional' | 'sliding'

const TOKENS = ['The', 'capital', 'of', 'France', 'is', 'Paris'] as const
const WINDOW = 3

// Illustrative raw affinity matrix (educational schematic — not live model weights)
const RAW_AFFINITY: number[][] = [
  [2.4, 0.3, 0.2, 0.4, 0.2, 0.2],
  [0.7, 1.9, 0.6, 1.4, 0.5, 0.8],
  [0.2, 1.6, 1.2, 1.1, 0.4, 0.3],
  [0.3, 1.2, 0.6, 2.2, 0.4, 1.5],
  [0.2, 1.3, 0.5, 1.9, 1.1, 0.7],
  [0.2, 1.2, 0.3, 2.1, 1.0, 1.8],
]

const MASK_INFO: Record<MaskMode, { label: string; badge: string; note: string }> = {
  causal: {
    label: 'Causal',
    badge: 'Decoder LLMs',
    note: 'Each token attends only to itself and earlier tokens.',
  },
  bidirectional: {
    label: 'Bidirectional',
    badge: 'BERT / ViT',
    note: 'Every token reads the full sequence in both directions.',
  },
  sliding: {
    label: 'Sliding (w=3)',
    badge: 'Local Window',
    note: 'Each query sees only the 3 most recent tokens to bound KV memory.',
  },
}

function isAllowed(queryIdx: number, keyIdx: number, mode: MaskMode): boolean {
  if (mode === 'bidirectional') return true
  if (mode === 'causal') return keyIdx <= queryIdx
  return keyIdx <= queryIdx && queryIdx - keyIdx < WINDOW
}

function largestRemainderPercents(weights: (number | null)[]): (number | null)[] {
  const scaled = weights.map(w => (w === null ? null : w * 100))
  const floored = scaled.map(v => (v === null ? null : Math.floor(v)))
  const activeSum = floored.reduce<number>((acc, v) => acc + (v ?? 0), 0)
  let rem = Math.max(0, 100 - activeSum)
  const order = scaled
    .map((v, idx) => ({ idx, frac: v === null ? -1 : v - Math.floor(v) }))
    .filter(x => x.frac >= 0)
    .sort((a, b) => b.frac - a.frac || a.idx - b.idx)
  for (let i = 0; i < order.length && rem > 0; i++, rem--) {
    const k = order[i].idx
    floored[k] = (floored[k] ?? 0) + 1
  }
  return floored
}

function softmaxRow(row: number[], queryIdx: number, mode: MaskMode): (number | null)[] {
  const allowed = row.map((v, k) => (isAllowed(queryIdx, k, mode) ? v : null))
  const maxVal = Math.max(...allowed.filter((v): v is number => v !== null))
  const exps = allowed.map(v => (v === null ? 0 : Math.exp(v - maxVal)))
  const sum = exps.reduce((a, b) => a + b, 0) || 1
  return allowed.map((v, i) => (v === null ? null : exps[i] / sum))
}

export default function AttentionPlayground() {
  const [mode, setMode] = useState<MaskMode>('causal')
  const [queryIdx, setQueryIdx] = useState(4) // "is" → attends to "France" & "capital"

  const matrix = useMemo(
    () => RAW_AFFINITY.map((row, q) => softmaxRow(row, q, mode)),
    [mode],
  )

  const activeRow = matrix[queryIdx]
  const activePcts = useMemo(() => largestRemainderPercents(activeRow), [activeRow])
  const matrixPcts = useMemo(() => matrix.map(r => largestRemainderPercents(r)), [matrix])
  const topTargets = useMemo(() => {
    return activeRow
      .map((w, k) => ({ token: TOKENS[k], weight: w, pct: activePcts[k], k }))
      .filter((item): item is { token: (typeof TOKENS)[number]; weight: number; pct: number; k: number } => item.weight !== null && item.pct !== null)
      .sort((a, b) => b.weight - a.weight)
      .slice(0, 3)
  }, [activeRow, activePcts])

  const svgW = 540
  const padX = 48
  const stepX = (svgW - padX * 2) / (TOKENS.length - 1)
  const baseY = 108

  return (
    <div className="attn-play" aria-label="Interactive attention mask explorer">
      <div className="attn-play-head">
        <div className="attn-play-title">
          <h2>Try an attention mask</h2>
        </div>
        <div className="story-mini-tabs" role="tablist" aria-label="Attention mask mode">
          {(['causal', 'bidirectional', 'sliding'] as MaskMode[]).map(m => {
            const active = mode === m
            return (
              <button
                key={m}
                type="button"
                role="tab"
                aria-selected={active}
                className={`story-mini-tab${active ? ' is-active' : ''}`}
                onClick={() => setMode(m)}
              >
                {active && (
                  <motion.span
                    layoutId="attn-mask-indicator"
                    className="tab-slide-bg"
                    transition={{ type: 'spring', stiffness: 460, damping: 36 }}
                  />
                )}
                <span className="tab-slide-label">{MASK_INFO[m].label}</span>
              </button>
            )
          })}
        </div>
      </div>

      <div className="attn-play-grid">
        <div className="attn-arcs-panel">
          <div className="attn-arcs-meta">
            <span className="attn-mode-pill">{MASK_INFO[mode].badge}</span>
            <span>{MASK_INFO[mode].note}</span>
          </div>

          <svg
            viewBox={`0 0 ${svgW} 130`}
            className="attn-arcs-svg"
            role="img"
            aria-label={`Attention arcs from query token ${TOKENS[queryIdx]}`}
          >
            {activeRow.map((w, k) => {
              if (w === null) return null
              const x1 = padX + queryIdx * stepX
              const x2 = padX + k * stepX
              const isPrimary = topTargets[0]?.k === k
              if (k === queryIdx) {
                return (
                  <motion.path
                    key={`self-${mode}-${queryIdx}-${k}`}
                    d={`M ${x1 - 10} ${baseY} C ${x1 - 24} ${baseY - 46}, ${x1 + 24} ${baseY - 46}, ${x1 + 10} ${baseY}`}
                    fill="none"
                    stroke="var(--tensor-adapter)"
                    strokeWidth={1.6 + w * 4.5}
                    strokeOpacity={Math.max(0.32, w * 1.15)}
                    strokeLinecap="round"
                    initial={{ pathLength: 0 }}
                    animate={{ pathLength: 1 }}
                    transition={{ duration: 0.34, ease: [0.22, 1, 0.36, 1] }}
                  />
                )
              }
              const dist = Math.abs(x2 - x1)
              const arcH = Math.min(86, 26 + dist * 0.24)
              const cx = (x1 + x2) / 2
              return (
                <motion.path
                  key={`arc-${mode}-${queryIdx}-${k}`}
                  d={`M ${x1} ${baseY} Q ${cx} ${baseY - arcH * 1.4} ${x2} ${baseY}`}
                  fill="none"
                  stroke={isPrimary ? 'var(--tensor-adapter)' : 'var(--tensor-weight)'}
                  strokeWidth={1.4 + w * 7.5}
                  strokeOpacity={Math.min(0.96, Math.max(0.22, w * 1.5))}
                  strokeLinecap="round"
                  initial={{ pathLength: 0 }}
                  animate={{ pathLength: 1 }}
                  transition={{ duration: 0.38, ease: [0.22, 1, 0.36, 1] }}
                />
              )
            })}

            {TOKENS.map((tok, i) => {
              const x = padX + i * stepX
              const isQ = i === queryIdx
              const weight = activeRow[i]
              return (
                <g key={tok} transform={`translate(${x}, ${baseY})`}>
                  <circle
                    r={isQ ? 6 : weight === null ? 3 : 4 + weight * 3}
                    fill={isQ ? 'var(--tensor-adapter)' : weight === null ? 'var(--border-strong)' : 'var(--tensor-weight)'}
                  />
                </g>
              )
            })}
          </svg>

          <div className="attn-token-row" role="group" aria-label="Select query token">
            {TOKENS.map((tok, i) => {
              const w = activeRow[i]
              const isQ = i === queryIdx
              const isMasked = w === null
              return (
                <button
                  key={tok}
                  type="button"
                  aria-pressed={isQ}
                  className={`attn-token-btn${isQ ? ' is-query' : ''}${isMasked ? ' is-masked' : ''}`}
                  onClick={() => setQueryIdx(i)}
                >
                  <strong>{tok}</strong>
                  <small>{isMasked ? 'masked' : `${activePcts[i] ?? 0}%`}</small>
                </button>
              )
            })}
          </div>

          <div className="attn-readout">
            <span>Query <code>&quot;{TOKENS[queryIdx]}&quot;</code> top weights:</span>
            <div className="attn-readout-pills">
              {topTargets.map(t => (
                <span key={t.token} className="attn-weight-chip">
                  {t.token} <code>{t.pct}%</code>
                </span>
              ))}
            </div>
          </div>
        </div>

        <div className="attn-matrix-panel">
          <div className="attn-matrix-caption">
            <span>softmax(QKᵀ / √d)</span>
            <small>Illustrative</small>
          </div>
          <div className="attn-matrix-grid" role="grid" aria-label="Attention score matrix">
            <div className="attn-matrix-row" role="row">
              <div className="attn-corner" role="columnheader" aria-label="Query token" />
              {TOKENS.map(t => (
                <div key={`col-${t}`} className="attn-axis-label" role="columnheader">{t}</div>
              ))}
            </div>
            {matrix.map((row, r) => (
              <div key={`row-wrap-${TOKENS[r]}`} className="attn-matrix-row" role="row">
                <div role="rowheader" className="attn-rowheader-cell">
                  <button
                    type="button"
                    className={`attn-row-label${r === queryIdx ? ' is-active' : ''}`}
                    onClick={() => setQueryIdx(r)}
                  >
                    {TOKENS[r]}
                  </button>
                </div>
                {row.map((val, c) => {
                  const isActiveRow = r === queryIdx
                  const pct = matrixPcts[r][c]
                  if (val === null || pct === null) {
                    return (
                      <div key={`cell-${r}-${c}`} role="gridcell" className="attn-gridcell">
                        <button
                          type="button"
                          className={`attn-cell is-masked${isActiveRow ? ' is-row' : ''}`}
                          onClick={() => setQueryIdx(r)}
                          aria-label={`${TOKENS[r]} cannot attend to ${TOKENS[c]}`}
                        />
                      </div>
                    )
                  }
                  const alpha = Math.min(0.95, 0.14 + val * 1.15)
                  return (
                    <div key={`cell-${r}-${c}`} role="gridcell" className="attn-gridcell">
                      <button
                        type="button"
                        className={`attn-cell${isActiveRow ? ' is-row' : ''}`}
                        style={{ backgroundColor: `color-mix(in srgb, var(--tensor-adapter) ${Math.round(alpha * 100)}%, transparent)` }}
                        onClick={() => setQueryIdx(r)}
                        title={`${TOKENS[r]} → ${TOKENS[c]}: ${pct}%`}
                        aria-label={`${TOKENS[r]} to ${TOKENS[c]} ${pct} percent`}
                      >
                        <span className={val >= 0.34 ? 'is-light' : ''}>{pct}</span>
                      </button>
                    </div>
                  )
                })}
              </div>
            ))}
          </div>
          <p className="attn-matrix-note">
            Click any token or row to inspect its attention weights. Striped cells are masked out before softmax.
          </p>
        </div>
      </div>
    </div>
  )
}
