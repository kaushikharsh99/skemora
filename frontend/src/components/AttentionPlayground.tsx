import { useMemo, useState } from 'react'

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
    note: 'Every token can read the entire sequence in both directions.',
  },
  sliding: {
    label: 'Sliding (w=3)',
    badge: 'Local Window',
    note: 'Each query sees only the 3 most recent tokens to bound memory.',
  },
}

function isAllowed(queryIdx: number, keyIdx: number, mode: MaskMode): boolean {
  if (mode === 'bidirectional') return true
  if (mode === 'causal') return keyIdx <= queryIdx
  return keyIdx <= queryIdx && queryIdx - keyIdx < WINDOW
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
  const [queryIdx, setQueryIdx] = useState(4) // "is" -> attends to "France" & "capital"

  const matrix = useMemo(
    () => RAW_AFFINITY.map((row, q) => softmaxRow(row, q, mode)),
    [mode]
  )

  const activeRow = matrix[queryIdx]
  const topTargets = useMemo(() => {
    return activeRow
      .map((w, k) => ({ token: TOKENS[k], weight: w, k }))
      .filter((item): item is { token: (typeof TOKENS)[number]; weight: number; k: number } => item.weight !== null)
      .sort((a, b) => b.weight - a.weight)
      .slice(0, 3)
  }, [activeRow])

  // Token centers in 540px SVG arc viewport
  const svgW = 540
  const padX = 48
  const stepX = (svgW - padX * 2) / (TOKENS.length - 1)
  const baseY = 108

  return (
    <div className="attn-play" aria-label="Interactive attention mask explorer">
      <div className="attn-play-head">
        <div className="attn-play-title">
          <span className="attn-play-eyebrow">Interactive schematic</span>
          <h3>Try an attention mask</h3>
        </div>
        <div className="story-mini-tabs" role="tablist" aria-label="Attention mask mode">
          {(['causal', 'bidirectional', 'sliding'] as MaskMode[]).map(m => (
            <button
              key={m}
              type="button"
              role="tab"
              aria-selected={mode === m}
              className={`story-mini-tab${mode === m ? ' is-active' : ''}`}
              onClick={() => setMode(m)}
            >
              {MASK_INFO[m].label}
            </button>
          ))}
        </div>
      </div>

      <div className="attn-play-grid">
        {/* Left: Arc graph + clickable token strip */}
        <div className="attn-arcs-panel">
          <div className="attn-arcs-meta">
            <span className="attn-mode-pill">{MASK_INFO[mode].badge}</span>
            <span>{MASK_INFO[mode].note}</span>
          </div>

          <svg viewBox={`0 0 ${svgW} 130`} className="attn-arcs-svg" role="img" aria-label={`Attention arcs from query token ${TOKENS[queryIdx]}`}>
            {activeRow.map((w, k) => {
              if (w === null) return null
              const x1 = padX + queryIdx * stepX
              const x2 = padX + k * stepX
              if (k === queryIdx) {
                return (
                  <path
                    key={`self-${k}`}
                    d={`M ${x1 - 10} ${baseY} C ${x1 - 24} ${baseY - 46}, ${x1 + 24} ${baseY - 46}, ${x1 + 10} ${baseY}`}
                    fill="none"
                    stroke="var(--ui-primary)"
                    strokeWidth={1.6 + w * 4.5}
                    strokeOpacity={Math.max(0.28, w * 1.15)}
                    strokeLinecap="round"
                  />
                )
              }
              const dist = Math.abs(x2 - x1)
              const arcH = Math.min(86, 26 + dist * 0.24)
              const cx = (x1 + x2) / 2
              const isPrimary = topTargets[0]?.k === k
              return (
                <path
                  key={`arc-${k}`}
                  d={`M ${x1} ${baseY} Q ${cx} ${baseY - arcH * 1.4} ${x2} ${baseY}`}
                  fill="none"
                  stroke={isPrimary ? 'var(--ui-primary)' : 'var(--tensor-act-deep)'}
                  strokeWidth={1.4 + w * 7.5}
                  strokeOpacity={Math.min(0.96, Math.max(0.18, w * 1.55))}
                  strokeLinecap="round"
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
                    fill={isQ ? 'var(--ui-primary)' : weight === null ? 'var(--border-strong)' : 'var(--tensor-act)'}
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
                  <small>{isMasked ? 'masked' : `${Math.round(w * 100)}%`}</small>
                </button>
              )
            })}
          </div>

          <div className="attn-readout">
            <span>Query <code>&quot;{TOKENS[queryIdx]}&quot;</code> top weights:</span>
            <div className="attn-readout-pills">
              {topTargets.map(t => (
                <span key={t.token} className="attn-weight-chip">
                  {t.token} <code>{Math.round(t.weight * 100)}%</code>
                </span>
              ))}
            </div>
          </div>
        </div>

        {/* Right: Interactive 6x6 softmax heatmap */}
        <div className="attn-matrix-panel">
          <div className="attn-matrix-caption">
            <span>softmax(QK^T / sqrt(d))</span>
            <small>Illustrative</small>
          </div>
          <div className="attn-matrix-grid" role="grid" aria-label="Attention score matrix">
            <div className="attn-corner" />
            {TOKENS.map(t => (
              <div key={`col-${t}`} className="attn-axis-label">{t.slice(0, 4)}</div>
            ))}
            {matrix.map((row, r) => (
              <div key={`row-wrap-${TOKENS[r]}`} className="attn-matrix-row">
                <button
                  type="button"
                  className={`attn-row-label${r === queryIdx ? ' is-active' : ''}`}
                  onClick={() => setQueryIdx(r)}
                >
                  {TOKENS[r].slice(0, 5)}
                </button>
                {row.map((val, c) => {
                  const isActiveRow = r === queryIdx
                  if (val === null) {
                    return (
                      <button
                        key={`cell-${r}-${c}`}
                        type="button"
                        className={`attn-cell is-masked${isActiveRow ? ' is-row' : ''}`}
                        onClick={() => setQueryIdx(r)}
                        aria-label={`${TOKENS[r]} cannot attend to ${TOKENS[c]}`}
                      />
                    )
                  }
                  const alpha = Math.min(0.95, 0.14 + val * 1.15)
                  return (
                    <button
                      key={`cell-${r}-${c}`}
                      type="button"
                      className={`attn-cell${isActiveRow ? ' is-row' : ''}`}
                      style={{ backgroundColor: `color-mix(in srgb, var(--ui-primary) ${Math.round(alpha * 100)}%, transparent)` }}
                      onClick={() => setQueryIdx(r)}
                      title={`${TOKENS[r]} -> ${TOKENS[c]}: ${Math.round(val * 100)}%`}
                      aria-label={`${TOKENS[r]} to ${TOKENS[c]} ${Math.round(val * 100)} percent`}
                    >
                      <span className={val >= 0.34 ? 'is-light' : ''}>{Math.round(val * 100)}</span>
                    </button>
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
