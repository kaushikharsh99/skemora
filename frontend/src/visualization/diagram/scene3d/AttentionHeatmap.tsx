import type { FlowStage } from './types'

export function AttentionHeatmap({ matrix }: { matrix: NonNullable<FlowStage['attentionMatrix']> }) {
  const n = Math.min(10, matrix.size, matrix.weights.length)
  const cell = n > 0 ? Math.floor(200 / n) : 20
  const labelW = 64
  const rows = (matrix.rowLabels ?? []).slice(0, n)
  const cols = (matrix.colLabels ?? []).slice(0, n)
  const max = Math.max(1e-6, ...matrix.weights.slice(0, n).flatMap(r => r.slice(0, n)))
  return (
    <svg width={labelW + n * cell + 2} height={n * cell + 40} role="img" aria-label="Attention weights heatmap" style={{ display: 'block' }}>
      {cols.map((c, j) => (
        <text key={`c${j}`} x={labelW + j * cell + cell / 2} y={12} fontSize={9.5} textAnchor="middle" fill="var(--text-subtle)">
          {c.trim().slice(0, 5)}
        </text>
      ))}
      {Array.from({ length: n }, (_, i) => (
        <g key={i}>
          <text x={labelW - 5} y={20 + i * cell + cell / 2 + 3} fontSize={10} textAnchor="end" fill="var(--text-muted)" fontWeight={600}>
            {(rows[i] ?? `t${i}`).trim().slice(0, 8)}
          </text>
          {Array.from({ length: n }, (_, j) => {
            const w = matrix.weights[i]?.[j] ?? 0
            const masked =
              matrix.mask === 'causal'
                ? j > i
                : matrix.mask === 'sliding_window'
                  ? j > i || i - j >= 3
                  : matrix.mask === 'windowed'
                    ? Math.floor(i / 3) !== Math.floor(j / 3)
                    : matrix.mask === 'prefix_bidirectional'
                      ? i >= 2 && j > i
                      : false
            const t = Math.sqrt(w / max)
            return (
              <rect
                key={j}
                x={labelW + j * cell}
                y={20 + i * cell}
                width={cell - 1.5}
                height={cell - 1.5}
                rx={2}
                fill={masked ? 'var(--bg-surface-subtle)' : `rgba(207, 151, 60, ${0.18 + 0.82 * t})`}
                stroke={masked ? 'var(--border-subtle)' : 'none'}
              >
                <title>{`${(rows[i] ?? `t${i}`).trim()} -> ${(cols[j] ?? `t${j}`).trim()}: ${masked ? 'masked' : w.toFixed(3)}`}</title>
              </rect>
            )
          })}
        </g>
      ))}
    </svg>
  )
}
