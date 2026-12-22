import { useEffect, useMemo, useState } from 'react'
import type { FlowStage } from '../../engine/semantic/flowSimulation'
import type { StepVisualKind } from '../../engine/domains/types'
import {
  AdaLnModVisual,
  ConvScanVisual,
  DenoisingLoopVisual,
  GraphMessageVisual,
  RvqCodebookVisual,
  Spatial3DVisual,
  SsmScanVisual,
  TreeEnsembleVisual,
  UnetSkipVisual,
  VaeReparamVisual,
  VaeSpatialVisual,
  WaveformSpecVisual,
  WorldRolloutVisual,
} from './ComponentStepVisuals'

/**
 * Animated schematic of one forward-pass step for the Summary cards view.
 * Grids are schematic (a few cells stand in for thousands); every label carries the real dimension.
 */

interface VisualProps {
  stage: FlowStage
  tokens: Array<{ text: string; tokenId: number }>
  dims: {
    H: number
    I: number
    V: number | null
    dh: number
    heads: number
    kvHeads: number
    modality?: string
    encoderHead?: string | null
    numLabels?: number | null
  }
  playing?: boolean
  speed?: number
}

const C = {
  weight: '#1d5bd6',
  weightDark: 'var(--tensor-weight-ink, #1e314f)',
  act: '#0b7285',
  actDark: 'var(--tensor-act-ink, #144540)',
  agg: '#b45309',
  aggDark: 'var(--tensor-agg-ink, #6e420b)',
  vision: '#6d28d9',
  adapter: '#be123c',
  grid: '#ffffff',
  ink: 'var(--text-main, #14161a)',
  muted: 'var(--text-subtle, #5e6574)',
  hot: '#b45309',
  empty: 'var(--bg-surface-subtle, #efece5)',
}

function useTick(intervalMs: number, period: number, active = true): number {
  const [t, setT] = useState(0)
  useEffect(() => {
    setT(0)
  }, [intervalMs, period])
  useEffect(() => {
    if (!active || typeof window === 'undefined') return
    const id = window.setInterval(() => setT(v => (v + 1) % period), intervalMs)
    return () => window.clearInterval(id)
  }, [intervalMs, period, active])
  return t
}

function hashVal(i: number, j: number, seed: number): number {
  const x = Math.sin(i * 127.1 + j * 311.7 + seed * 74.7) * 43758.5453
  return (x - Math.floor(x)) * 2 - 1
}

const fmt = (n: number | null | undefined) => (typeof n === 'number' && Number.isFinite(n) ? n.toLocaleString('en-US') : '?')

function Grid({
  x,
  y,
  cols,
  rows,
  cell,
  color,
  dark,
  seed,
  fillCols,
  fillRows,
  hotCol,
  hotRow,
  hotCell,
  label,
  sub,
  mask,
}: {
  x: number
  y: number
  cols: number
  rows: number
  cell: number
  color: string
  dark: string
  seed: number
  fillCols?: number
  fillRows?: number
  hotCol?: number
  hotRow?: number
  hotCell?: [number, number]
  label: string
  sub?: string
  mask?: 'causal' | null
}) {
  const w = cols * cell
  const h = rows * cell
  const cells = []
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const masked = mask === 'causal' && c > r
      const notYet = (fillCols != null && c > fillCols) || (fillRows != null && r > fillRows)
      const v = hashVal(r, c, seed)
      const isHot = (hotCol === c) || (hotRow === r)
      const isCell = hotCell && hotCell[0] === c && hotCell[1] === r
      cells.push(
        <rect
          key={`${r}-${c}`}
          x={x + c * cell + 0.75}
          y={y + r * cell + 0.75}
          width={cell - 1.5}
          height={cell - 1.5}
          rx={Math.min(3, cell * 0.18)}
          fill={masked ? C.empty : notYet ? 'var(--bg-surface-subtle, #efece5)' : color}
          opacity={masked || notYet ? 1 : 0.72 + 0.28 * Math.abs(v)}
          stroke={isCell ? '#b45309' : isHot ? C.hot : 'none'}
          strokeWidth={isCell ? 2.4 : isHot ? 1.4 : 0}
        />,
      )
      if (!masked && !notYet && cell >= 14) {
        cells.push(
          <circle
            key={`d${r}-${c}`}
            cx={x + c * cell + cell / 2}
            cy={y + r * cell + cell / 2}
            r={cell * 0.17 * (0.45 + 0.55 * Math.abs(v))}
            fill={v >= 0 ? '#ffffff' : dark}
            opacity={0.85}
          />,
        )
      }
      if (masked && cell >= 10) {
        cells.push(
          <line
            key={`m${r}-${c}`}
            x1={x + c * cell + 3}
            y1={y + r * cell + cell - 3}
            x2={x + c * cell + cell - 3}
            y2={y + r * cell + 3}
            stroke="var(--border-strong, #dcd7cc)"
            strokeWidth={1}
          />,
        )
      }
    }
  }
  return (
    <g>
      <rect x={x - 2} y={y - 2} width={w + 4} height={h + 4} rx={5} fill="none" stroke={dark} strokeOpacity={0.55} strokeWidth={1.2} />
      {cells}
      {hotCol != null && <rect x={x + hotCol * cell} y={y} width={cell} height={h} fill="none" stroke={C.hot} strokeWidth={2} rx={3} />}
      {hotRow != null && <rect x={x} y={y + hotRow * cell} width={w} height={cell} fill="none" stroke={C.hot} strokeWidth={2} rx={3} />}
      <text x={x + w / 2} y={y - 10} textAnchor="middle" fontSize={12.5} fontWeight={800} fill={C.ink}>
        {label}
      </text>
      {sub && (
        <text x={x + w / 2} y={y + h + 17} textAnchor="middle" fontSize={11} fontWeight={600} fill={C.muted} fontFamily="ui-monospace, Menlo, monospace">
          {sub}
        </text>
      )}
    </g>
  )
}

function Arrow({ x1, y1, x2, y2, color = '#848b78', pulse = 0 }: { x1: number; y1: number; x2: number; y2: number; color?: string; pulse?: number }) {
  const dx = x2 - x1
  const dy = y2 - y1
  const len = Math.hypot(dx, dy) || 1
  const ux = dx / len
  const uy = dy / len
  const px = x1 + dx * pulse
  const py = y1 + dy * pulse
  return (
    <g>
      <line x1={x1} y1={y1} x2={x2 - ux * 8} y2={y2 - uy * 8} stroke={color} strokeWidth={2.5} strokeLinecap="round" />
      <polygon points={`${x2},${y2} ${x2 - ux * 10 - uy * 6},${y2 - uy * 10 + ux * 6} ${x2 - ux * 10 + uy * 6},${y2 - uy * 10 - ux * 6}`} fill={color} />
      <circle cx={px} cy={py} r={4.5} fill={C.hot} />
    </g>
  )
}

function OpBubble({ x, y, text, color = C.ink }: { x: number; y: number; text: string; color?: string }) {
  const w = Math.max(44, text.length * 8.4 + 18)
  return (
    <g>
      <rect x={x - w / 2} y={y - 15} width={w} height={30} rx={15} fill="var(--bg-surface, #ffffff)" stroke={color} strokeWidth={1.6} />
      <text x={x} y={y + 5} textAnchor="middle" fontSize={13} fontWeight={800} fill={color}>
        {text}
      </text>
    </g>
  )
}

/* ------------------------------------------------------------------------------------------------ */

function MatmulVisual({ inLabel, wLabel, outLabel, inSub, wSub, outSub, seed, wColor = C.weight, wDark = C.weightDark, T, playing = true, speed = 1 }: {
  inLabel: string
  wLabel: string
  outLabel: string
  inSub: string
  wSub: string
  outSub: string
  seed: number
  wColor?: string
  wDark?: string
  T: number
  playing?: boolean
  speed?: number
}) {
  const cols = Math.max(2, Math.min(7, T))
  const inRows = 8
  const outRows = 6
  const period = cols * outRows
  const t = useTick(Math.max(35, Math.round(140 / Math.max(0.25, speed))), period + 6, playing)
  const step = Math.min(period - 1, t)
  const col = Math.floor(step / outRows)
  const row = step % outRows
  const cell = 20
  return (
    <svg viewBox="0 0 640 300" className="tsv-svg" role="img" aria-label={`${outLabel} = ${inLabel} times ${wLabel}`}>
      <Grid x={40} y={70} cols={cols} rows={inRows} cell={cell} color={C.act} dark={C.actDark} seed={seed} hotCol={col} label={inLabel} sub={inSub} />
      <text x={40 + cols * cell + 26} y={70 + (inRows * cell) / 2 + 6} fontSize={22} fontWeight={800} fill={C.muted} textAnchor="middle">
        x
      </text>
      <Grid x={40 + cols * cell + 52} y={70} cols={inRows} rows={outRows} cell={cell} color={wColor} dark={wDark} seed={seed + 3} hotRow={row} label={wLabel} sub={wSub} />
      <Arrow x1={40 + cols * cell + 52 + inRows * cell + 16} y1={130} x2={470} y2={130} pulse={(t % 8) / 8} />
      <Grid
        x={486}
        y={70}
        cols={cols}
        rows={outRows}
        cell={cell}
        color={C.act}
        dark={C.actDark}
        seed={seed + 7}
        fillCols={col}
        hotCell={[col, row]}
        label={outLabel}
        sub={outSub}
      />
      <text x={320} y={278} textAnchor="middle" fontSize={11.5} fill={C.muted}>
        output cell = dot product of the highlighted token column and weight row (schematic grid, real dims labelled)
      </text>
    </svg>
  )
}

function AttentionVisual({ stage, tokens, playing = true, speed = 1 }: { stage: FlowStage; tokens: string[]; playing?: boolean; speed?: number }) {
  const m = stage.attentionMatrix
  const n = Math.max(2, Math.min(8, m?.size ?? tokens.length))
  const rowsL = (m?.rowLabels ?? tokens).slice(0, n)
  const colsL = (m?.colLabels ?? tokens).slice(0, n)
  const t = useTick(Math.max(30, Math.round(110 / Math.max(0.25, speed))), n * n + 8, playing)
  const step = Math.min(n * n - 1, t)
  const qi = Math.floor(step / n)
  const kj = step % n
  const cell = Math.min(30, Math.floor(210 / n))
  const ox = 230
  const oy = 46
  const causal = m?.mask === 'causal' || m?.mask === 'sliding_window'
  const slidingWin = m?.mask === 'sliding_window' ? 3 : 0
  const maxW = Math.max(1e-6, ...(m?.weights ?? []).slice(0, n).flatMap(r => r.slice(0, n)))
  return (
    <svg viewBox="0 0 640 300" className="tsv-svg" role="img" aria-label="Attention pattern being computed">
      <text x={ox + (n * cell) / 2} y={oy - 26} textAnchor="middle" fontSize={12.5} fontWeight={800} fill={C.ink}>
        softmax(Q . K^T / sqrt(d)) {causal ? '  (causal mask)' : ''}
      </text>
      {colsL.map((c, j) => (
        <text key={`c${j}`} x={ox + j * cell + cell / 2} y={oy - 6} textAnchor="middle" fontSize={10} fill={j === kj ? '#b45309' : C.muted} fontWeight={j === kj ? 800 : 500}>
          {c.trim().slice(0, 8)}
        </text>
      ))}
      {rowsL.map((r, i) => (
        <text key={`r${i}`} x={ox - 8} y={oy + i * cell + cell / 2 + 4} textAnchor="end" fontSize={10.5} fill={i === qi ? '#b45309' : C.ink} fontWeight={i === qi ? 800 : 600}>
          {r.trim().slice(0, 9)}
        </text>
      ))}
      {Array.from({ length: n }, (_, i) =>
        Array.from({ length: n }, (_, j) => {
          const masked = causal && (j > i || (slidingWin > 0 && i - j >= slidingWin))
          const done = i < qi || (i === qi && j <= kj)
          const w = m?.weights?.[i]?.[j] ?? 0
          const a = Math.sqrt(Math.max(0, w) / maxW)
          return (
            <rect
              key={`${i}-${j}`}
              x={ox + j * cell + 1}
              y={oy + i * cell + 1}
              width={cell - 2}
              height={cell - 2}
              rx={3}
              fill={masked ? C.empty : done ? `rgba(207,151,60,${0.18 + 0.82 * a})` : 'var(--bg-app, #f7f5f0)'}
              stroke={i === qi && j === kj ? '#7a3806' : 'var(--border-subtle, #dcd7cc)'}
              strokeWidth={i === qi && j === kj ? 2.4 : 1}
            />
          )
        }),
      )}
      <Grid x={40} y={70} cols={1} rows={6} cell={18} color={C.act} dark={C.actDark} seed={11} hotRow={undefined} label={`Q[${(rowsL[qi] ?? '').trim().slice(0, 8)}]`} sub="query" />
      <Grid x={120} y={70} cols={1} rows={6} cell={18} color={C.act} dark={C.actDark} seed={23} label={`K[${(colsL[kj] ?? '').trim().slice(0, 8)}]`} sub="key" />
      <Arrow x1={150} y1={124} x2={ox - 64} y2={oy + qi * cell + cell / 2} color="var(--border-strong, #dcd7cc)" pulse={(t % 8) / 8} />
      <text x={ox + n * cell + 18} y={oy + 20} fontSize={11.5} fill={C.muted}>
        <tspan x={ox + n * cell + 18} dy={0}>row = query token</tspan>
        <tspan x={ox + n * cell + 18} dy={18}>column = key token</tspan>
        <tspan x={ox + n * cell + 18} dy={18}>darker = more attention</tspan>
        {causal && <tspan x={ox + n * cell + 18} dy={18}>{slidingWin > 0 ? 'grey = masked / expired' : 'grey = masked future'}</tspan>}
        <tspan x={ox + n * cell + 18} dy={18}>each row sums to 1</tspan>
      </text>
    </svg>
  )
}

function VectorOpVisual({ op, inLabel, outLabel, sub, second, T, seed, color = C.act, dark = C.actDark, playing = true, speed = 1 }: {
  op: string
  inLabel: string
  outLabel: string
  sub: string
  second?: string
  T: number
  seed: number
  color?: string
  dark?: string
  playing?: boolean
  speed?: number
}) {
  const cols = Math.max(2, Math.min(7, T))
  const t = useTick(Math.max(95, Math.round(380 / Math.max(0.25, speed))), cols + 3, playing)
  const col = Math.min(cols - 1, t)
  const cell = 22
  return (
    <svg viewBox="0 0 640 300" className="tsv-svg" role="img" aria-label={`${outLabel} = ${op}(${inLabel})`}>
      <Grid x={50} y={60} cols={cols} rows={7} cell={cell} color={C.act} dark={C.actDark} seed={seed} hotCol={col} label={inLabel} sub={sub} />
      {second && <Grid x={50} y={60 + 7 * cell + 40} cols={cols} rows={1} cell={cell} color={C.agg} dark={C.aggDark} seed={seed + 5} hotCol={col} label="" sub={second} />}
      <Arrow x1={60 + cols * cell + 10} y1={137} x2={270} y2={137} pulse={((t % 4) + 1) / 5} />
      <OpBubble x={320} y={137} text={op} color={dark} />
      <Arrow x1={372} y1={137} x2={440} y2={137} pulse={((t % 4) + 1) / 5} />
      <Grid x={456} y={60} cols={cols} rows={7} cell={cell} color={color} dark={dark} seed={seed + 9} fillCols={col} hotCol={col} label={outLabel} sub={sub} />
      <text x={320} y={second ? 26 : 285} textAnchor="middle" fontSize={11.5} fill={C.muted}>
        applied to each token column independently (schematic)
      </text>
    </svg>
  )
}

function TokensVisual({ tokens, ids, embed, playing = true, speed = 1 }: { tokens: string[]; ids: number[]; embed: boolean; playing?: boolean; speed?: number }) {
  const n = Math.max(1, Math.min(8, tokens.length))
  const t = useTick(Math.max(110, Math.round(450 / Math.max(0.25, speed))), n + 3, playing)
  const cur = Math.min(n - 1, t)
  const w = Math.min(84, Math.floor(560 / n))
  const ox = 320 - (n * w) / 2
  return (
    <svg viewBox="0 0 640 300" className="tsv-svg" role="img" aria-label="Tokens becoming IDs">
      {tokens.slice(0, n).map((tk, i) => (
        <g key={i} opacity={i <= cur ? 1 : 0.45}>
          <rect x={ox + i * w + 4} y={40} width={w - 8} height={46} rx={9} fill={i === cur ? 'light-dark(#fdf0de, #3b2d14)' : 'var(--bg-app, #f7f5f0)'} stroke={i === cur ? C.hot : 'var(--border-strong, #dcd7cc)'} strokeWidth={i === cur ? 2 : 1.2} />
          <text x={ox + i * w + w / 2} y={69} textAnchor="middle" fontSize={14} fontWeight={800} fill={C.ink}>
            {tk.replace(/\s/g, '\u00b7').slice(0, 8) || '\u2205'}
          </text>
          <line x1={ox + i * w + w / 2} y1={90} x2={ox + i * w + w / 2} y2={embed ? 118 : 140} stroke={i <= cur ? C.actDark : 'var(--border-strong, #dcd7cc)'} strokeWidth={2} strokeDasharray="4 3" />
          <rect x={ox + i * w + 10} y={embed ? 120 : 142} width={w - 20} height={26} rx={6} fill="var(--tensor-act-tint)" stroke="var(--tensor-act)" />
          <text x={ox + i * w + w / 2} y={embed ? 137 : 159} textAnchor="middle" fontSize={11} fontWeight={700} fill="var(--tensor-act-ink)" fontFamily="ui-monospace, Menlo, monospace">
            {ids[i] ?? '?'}
          </text>
          {embed && (
            <g>
              <line x1={ox + i * w + w / 2} y1={150} x2={ox + i * w + w / 2} y2={170} stroke={i <= cur ? C.actDark : 'var(--border-strong, #dcd7cc)'} strokeWidth={2} />
              {Array.from({ length: 5 }, (_, k) => (
                <rect
                  key={k}
                  x={ox + i * w + w / 2 - 10}
                  y={174 + k * 18}
                  width={20}
                  height={16}
                  rx={3}
                  fill={i <= cur ? C.act : 'var(--bg-surface-subtle, #efece5)'}
                  opacity={i <= cur ? 0.65 + 0.35 * Math.abs(hashVal(i, k, 3)) : 1}
                />
              ))}
            </g>
          )}
        </g>
      ))}
      <text x={320} y={embed ? 290 : 200} textAnchor="middle" fontSize={11.5} fill={C.muted}>
        {embed ? 'each ID selects one learned row of the embedding table, giving one vector per token' : 'each text piece is replaced by its vocabulary index'}
      </text>
    </svg>
  )
}

function BarsVisual({
  items,
  title,
  color,
  subtitle,
  playing = true,
  speed = 1,
}: {
  items: Array<{ label: string; value: number }>
  title: string
  color: string
  subtitle?: string
  playing?: boolean
  speed?: number
}) {
  const t = useTick(Math.max(20, Math.round(60 / Math.max(0.25, speed))), 40, playing)
  const grow = Math.min(1, t / 20)
  const shown = items.slice(0, 10)
  const maxV = Math.max(1e-6, ...shown.map(i => i.value))
  const rowStep = shown.length > 6 ? Math.floor((subtitle ? 206 : 224) / shown.length) : 36
  const barH = Math.min(22, Math.max(14, rowStep - 7))
  const yStart = subtitle ? 52 : 56
  const fontSz = shown.length > 6 ? 11.5 : 13
  return (
    <svg viewBox="0 0 640 300" className="tsv-svg" role="img" aria-label={title}>
      <text x={320} y={28} textAnchor="middle" fontSize={13} fontWeight={800} fill={C.ink}>
        {title}
      </text>
      {subtitle && (
        <text x={320} y={44} textAnchor="middle" fontSize={11} fontWeight={700} fill={C.actDark}>
          {subtitle}
        </text>
      )}
      {shown.map((it, i) => {
        const yTop = yStart + i * rowStep
        const yText = yTop + barH * 0.72
        return (
          <g key={`${it.label}-${i}`}>
            <text x={170} y={yText} textAnchor="end" fontSize={fontSz} fontWeight={700} fill={C.ink}>
              {it.label.slice(0, 14)}
            </text>
            <rect x={184} y={yTop} width={360} height={barH} rx={Math.min(6, barH / 3)} fill="var(--bg-surface-subtle, #efece5)" />
            <rect x={184} y={yTop} width={360 * (it.value / maxV) * grow} height={barH} rx={Math.min(6, barH / 3)} fill={i === 0 ? color : '#475569'} />
            <text x={554} y={yText} fontSize={11.5} fontWeight={700} fill={C.muted} fontFamily="ui-monospace, Menlo, monospace">
              {(it.value * 100).toFixed(1)}%
            </text>
          </g>
        )
      })}
    </svg>
  )
}

/* ------------------------------------------------------------------------------------------------ */

/** Remaining layers: the residual stream passes down the stack one layer at a time. */
function LayerStackVisual({
  from,
  to,
  word,
  blocks = ['attention', 'MLP'],
  H,
  tok,
  dwell = 1.5,
  playing = true,
  speed = 1,
}: {
  from: number
  to: number
  word: string
  blocks?: [string, string]
  H: string
  tok: string
  dwell?: number
  playing?: boolean
  speed?: number
}) {
  const totalCount = Math.max(1, to - from + 1)
  const stepMs = Math.max(110, Math.round((2350 * dwell) / Math.max(0.25, speed) / Math.max(2, totalCount + 1)))
  const t = useTick(stepMs, totalCount + 2, playing)
  const curLayerOffset = Math.min(totalCount - 1, t)
  const activeLayer = from + curLayerOffset
  const maxRows = 9
  let winStart = 0
  if (totalCount > maxRows) {
    winStart = Math.max(0, Math.min(totalCount - maxRows, curLayerOffset - Math.floor(maxRows / 2)))
  }
  const winCount = Math.min(totalCount, maxRows)
  const shown = Array.from({ length: winCount }, (_, i) => from + winStart + i)
  const hiddenAbove = winStart
  const hiddenBelow = Math.max(0, totalCount - (winStart + winCount))
  const rowH = 24
  const top = 36 + Math.max(0, (maxRows - shown.length) * rowH) / 2
  return (
    <svg viewBox="0 0 640 300" className="tsv-svg" role="img" aria-label={`Residual stream passing through ${word}s ${from} to ${to}`}>
      <text x={320} y={18} textAnchor="middle" fontSize={11.5} fill={C.muted}>
        {`layer ${activeLayer} active (${curLayerOffset + 1} of ${totalCount}, own weights per ${word.toLowerCase()})`}
      </text>
      {hiddenAbove > 0 && (
        <text x={320} y={top - 6} textAnchor="middle" fontSize={10.5} fill={C.actDark} fontWeight={700}>
          {`↑ ${hiddenAbove} earlier ${word.toLowerCase()}${hiddenAbove === 1 ? '' : 's'} completed`}
        </text>
      )}
      {shown.map((l, i) => {
        const y = top + i * rowH
        const done = l < activeLayer
        const active = l === activeLayer
        const resFill = done ? C.act : active ? '#fde68a' : C.empty
        return (
          <g key={l}>
            <text x={150} y={y + 15} textAnchor="end" fontSize={11} fontWeight={active ? 800 : 600} fill={active ? C.ink : C.muted}>
              {word} {l}
            </text>
            <rect x={160} y={y + 3} width={120} height={rowH - 7} rx={4} fill={active ? C.weightDark : C.weight} opacity={done || active ? 1 : 0.45} />
            <text x={220} y={y + 15} textAnchor="middle" fontSize={10} fill="#fff" fontWeight={700}>{blocks[0]}</text>
            <rect x={290} y={y + 3} width={120} height={rowH - 7} rx={4} fill={active ? C.weightDark : C.weight} opacity={done || active ? 1 : 0.45} />
            <text x={350} y={y + 15} textAnchor="middle" fontSize={10} fill="#fff" fontWeight={700}>{blocks[1]}</text>
            <line x1={410} y1={y + rowH / 2} x2={446} y2={y + rowH / 2} stroke={active ? C.hot : 'var(--border-strong, #dcd7cc)'} strokeWidth={active ? 2.2 : 1.2} />
            <rect x={450} y={y + 2} width={40} height={rowH - 5} rx={3} fill={resFill} stroke={active ? C.hot : C.actDark} strokeWidth={active ? 2 : 0.8} />
          </g>
        )
      })}
      {hiddenBelow > 0 && (
        <text x={320} y={top + shown.length * rowH + 15} textAnchor="middle" fontSize={10.5} fill={C.muted} fontWeight={600}>
          {`↓ ${hiddenBelow} more ${word.toLowerCase()}${hiddenBelow === 1 ? '' : 's'} remaining`}
        </text>
      )}
      <line x1={470} y1={top - 6} x2={470} y2={top + shown.length * rowH + 4} stroke={C.actDark} strokeWidth={1} strokeDasharray="3 3" opacity={0.5} />
      <text x={505} y={top + 12} fontSize={10.5} fill={C.actDark} fontWeight={700}>residual</text>
      <text x={505} y={top + 26} fontSize={10.5} fill={C.muted}>{`[${tok}, ${H}]`}</text>
    </svg>
  )
}

function resolveStructuralVisualKind(stage: FlowStage): StepVisualKind | null {
  if (stage.richMeta?.visualKind) return stage.richMeta.visualKind
  const text = `${stage.id} ${stage.title}`.toLowerCase()
  if (/vae|autoencoder/.test(text)) return /reparam|quant|mu|logvar/.test(text) ? 'vae_reparam' : 'vae_spatial'
  if (/unet|down_block|up_block|skip/.test(text)) return 'unet_skip'
  if (/denois|timestep|scheduler|sigma/.test(text)) return 'denoising_loop'
  if (/adaln|modulat/.test(text)) return 'adaln_mod'
  if (/conv|resnet/.test(text)) return 'conv_scan'
  if (/ssm|mamba|recur|deltanet|rwkv|xlstm/.test(text)) return 'ssm_scan'
  if (/mel|stft|vocoder|wave|audio/.test(text)) return 'waveform_spec'
  if (/rvq|codebook|quantiz/.test(text)) return 'rvq_codebook'
  if (/graph|gnn|gat|message/.test(text)) return 'graph_mp'
  if (/tree|xgboost|forest|gbdt/.test(text)) return 'tree_ensemble'
  if (/world|rollout|action|policy/.test(text)) return 'world_rollout'
  if (/splat|nerf|voxel|3d/.test(text)) return 'spatial_3d'
  return null
}

function layerBlocksForStage(stage: FlowStage): [string, string] {
  const kind = stage.richMeta?.componentKind
  if (kind === 'unet_down' || kind === 'unet_up' || kind === 'unet_bottleneck') return ['ResNet', 'CrossAttn']
  if (kind === 'dit_block') return ['AdaLN', 'DiT Attn']
  if (kind === 'vae_encoder' || kind === 'vae_decoder' || kind === 'vocoder_synth') return ['Conv / Up', 'ResBlock']
  if (kind === 'ssm_scan' || kind === 'linear_rnn') return ['Conv1D', 'Recurrent']
  if (kind === 'conv_pyramid') return ['Conv', 'ResBlock']
  if (kind === 'rvq_codebook') return ['Lookup', 'Residual']
  if (kind === 'graph_mp') return ['Message', 'Aggregate']
  if (kind === 'tabular_tree') return ['Split', 'Leaf Sum']
  if (kind === 'world_dynamics' || kind === 'action_policy') return ['State', 'Rollout']
  return ['attention', 'MLP']
}

export default function TourStepVisual({ stage, tokens: tokenObjs, dims, playing = true, speed = 1 }: VisualProps) {
  const tokens = tokenObjs.map(t => t.text)
  const ids = tokenObjs.map(t => t.tokenId)
  const T = Math.max(1, tokens.length)
  const seed = useMemo(() => stage.id.length * 7 + stage.title.length, [stage.id, stage.title])
  const id = stage.id
  const isVision = id.startsWith('vision') || id === 'image_input' || id === 'patch_embed' || id === 'cls_pos_embed'
  const Tseq = isVision ? 7 : T
  const H = fmt(dims.H)
  const tok = isVision ? 'N' : 'T'
  const vKind = resolveStructuralVisualKind(stage)

  if (stage.layerRange && (vKind == null || vKind === 'layer_stack' || !['denoising_loop', 'vae_spatial', 'unet_skip', 'ssm_scan', 'rvq_codebook', 'graph_mp', 'tree_ensemble', 'world_rollout', 'spatial_3d'].includes(vKind))) {
    const isV = id.startsWith('vision')
    const word = stage.richMeta?.layerWords?.[0] ?? (isV ? 'Vision layer' : 'Layer')
    return (
      <LayerStackVisual
        from={stage.layerRange[0]}
        to={stage.layerRange[1]}
        word={word}
        blocks={layerBlocksForStage(stage)}
        H={stage.tensorShape.match(/(\d[\d,]*)\]\s*$/)?.[1] ?? H}
        tok={isV ? 'N' : 'T'}
        dwell={stage.dwell ?? 1.5}
        playing={playing}
        speed={speed}
      />
    )
  }

  switch (vKind) {
    case 'vae_reparam':
      return <VaeReparamVisual shape={stage.tensorShape} isDecode={stage.richMeta?.componentKind === 'vae_decoder'} playing={playing} speed={speed} />
    case 'vae_spatial':
      return <VaeSpatialVisual title={stage.title} shape={stage.tensorShape} isUpsample={stage.richMeta?.componentKind === 'vae_decoder' || stage.richMeta?.componentKind === 'vocoder_synth'} playing={playing} speed={speed} />
    case 'unet_skip':
      return <UnetSkipVisual title={stage.title} shape={stage.tensorShape} playing={playing} speed={speed} />
    case 'denoising_loop':
      return <DenoisingLoopVisual title={stage.title} shape={stage.tensorShape} playing={playing} speed={speed} />
    case 'adaln_mod':
      return <AdaLnModVisual title={stage.title} shape={stage.tensorShape} playing={playing} speed={speed} />
    case 'conv_scan':
      return <ConvScanVisual title={stage.title} shape={stage.tensorShape} playing={playing} speed={speed} />
    case 'ssm_scan':
      return <SsmScanVisual title={stage.title} shape={stage.tensorShape} playing={playing} speed={speed} />
    case 'waveform_spec':
      return <WaveformSpecVisual title={stage.title} shape={stage.tensorShape} playing={playing} speed={speed} />
    case 'rvq_codebook':
      return <RvqCodebookVisual title={stage.title} shape={stage.tensorShape} playing={playing} speed={speed} />
    case 'graph_mp':
      return <GraphMessageVisual title={stage.title} shape={stage.tensorShape} playing={playing} speed={speed} />
    case 'tree_ensemble':
      return <TreeEnsembleVisual title={stage.title} shape={stage.tensorShape} playing={playing} speed={speed} />
    case 'world_rollout':
      return <WorldRolloutVisual title={stage.title} shape={stage.tensorShape} playing={playing} speed={speed} />
    case 'spatial_3d':
      return <Spatial3DVisual title={stage.title} shape={stage.tensorShape} playing={playing} speed={speed} />
    default:
      break
  }

  if (id === 'input_tokens' || id === 'tokenizer' || vKind === 'tokens') {
    return <TokensVisual tokens={tokens} ids={ids} embed={false} playing={playing} speed={speed} />
  }
  if (id === 'embed_tokens' || vKind === 'embed') {
    return <TokensVisual tokens={tokens} ids={ids} embed playing={playing} speed={speed} />
  }
  if (stage.attentionMatrix || stage.animationKind === 'softmax') {
    return <AttentionVisual stage={stage} tokens={tokens} playing={playing} speed={speed} />
  }
  if (stage.moeRouting) {
    const r = stage.moeRouting
    return (
      <BarsVisual
        title={`Router: top ${r.expertsPerTok} of ${r.numExperts} experts for the last token (illustrative)`}
        subtitle={r.sharedExperts && r.sharedExperts > 0 ? `+ ${r.sharedExperts} always-on Shared Expert${r.sharedExperts > 1 ? 's' : ''}` : undefined}
        color={C.weight}
        items={r.activeExperts.map((e, i) => ({ label: `Expert ${e}`, value: r.gateWeights[i] ?? 0 }))}
        playing={playing}
        speed={speed}
      />
    )
  }
  if (stage.topPredictions && stage.topPredictions.length > 0) {
    return (
      <BarsVisual
        title="Next-token probabilities (illustrative)"
        color="#1d5bd6"
        items={stage.topPredictions.map(p => ({ label: p.label, value: p.prob }))}
        playing={playing}
        speed={speed}
      />
    )
  }
  switch (stage.animationKind) {
    case 'qkv': {
      const headSub = dims.kvHeads !== dims.heads
        ? `${fmt(dims.heads)}Q / ${fmt(dims.kvHeads)}KV x ${fmt(dims.dh)}`
        : `${fmt(dims.heads)} x ${fmt(dims.dh)}`
      const outSub = dims.kvHeads !== dims.heads
        ? `[${fmt(dims.heads)}Q/${fmt(dims.kvHeads)}KV, ${tok}, ${fmt(dims.dh)}]`
        : `[${fmt(dims.heads)} heads, ${tok}, ${fmt(dims.dh)}]`
      return (
        <MatmulVisual
          inLabel="X (normalized)"
          wLabel="W_Q / W_K / W_V"
          outLabel="Q, K, V"
          inSub={`[${tok}, ${H}]`}
          wSub={`[${H}, ${headSub}]`}
          outSub={outSub}
          seed={seed}
          T={Tseq}
          playing={playing}
          speed={speed}
        />
      )
    }
    case 'swiglu':
      return (
        <MatmulVisual
          inLabel="X"
          wLabel={/down|fc2/.test(id) ? 'W_down' : 'W_up / W_gate'}
          outLabel={/down|fc2/.test(id) ? 'MLP out' : 'hidden'}
          inSub={/down|fc2/.test(id) ? `[${tok}, ${fmt(dims.I)}]` : `[${tok}, ${H}]`}
          wSub={/down|fc2/.test(id) ? `[${fmt(dims.I)}, ${H}]` : `[${H}, ${fmt(dims.I)}]`}
          outSub={/down|fc2/.test(id) ? `[${tok}, ${H}]` : `[${tok}, ${fmt(dims.I)}]`}
          seed={seed}
          T={Tseq}
          playing={playing}
          speed={speed}
        />
      )
    case 'logits':
      if (dims.modality === 'encoder_only' && dims.encoderHead !== 'masked_lm') {
        if (dims.encoderHead === 'classifier') {
          const nl = dims.numLabels ?? 2
          return (
            <MatmulVisual
              inLabel="pooled [CLS]"
              wLabel="classifier"
              outLabel="class scores"
              inSub={`[1, ${H}]`}
              wSub={`[${H}, ${nl}]`}
              outSub={`[1, ${nl}]`}
              seed={seed}
              T={1}
              playing={playing}
              speed={speed}
            />
          )
        }
        return (
          <VectorOpVisual
            op="pool"
            inLabel="hidden states"
            outLabel="embedding"
            sub={`[${tok}, ${H}] -> [1, ${H}]`}
            second="[CLS] / mean pooler"
            T={Tseq}
            seed={seed}
            playing={playing}
            speed={speed}
          />
        )
      }
      return (
        <MatmulVisual
          inLabel="final hidden"
          wLabel={dims.modality === 'encoder_only' ? 'MLM head' : 'LM head'}
          outLabel={dims.modality === 'encoder_only' ? 'masked logits' : 'logits'}
          inSub={`[${tok}, ${H}]`}
          wSub={`[${H}, ${fmt(dims.V)}]`}
          outSub={`[${tok}, ${fmt(dims.V)}]`}
          seed={seed}
          T={Tseq}
          playing={playing}
          speed={speed}
        />
      )
    case 'patchify':
      return (
        <MatmulVisual
          inLabel="image patches"
          wLabel="W_patch"
          outLabel="patch tokens"
          inSub="[N, C x p x p]"
          wSub={`[C x p x p, ${H}]`}
          outSub={`[N, ${H}]`}
          seed={seed}
          wColor={C.vision}
          wDark="#491a94"
          T={7}
          playing={playing}
          speed={speed}
        />
      )
    case 'merger':
      return (
        <MatmulVisual
          inLabel="vision tokens"
          wLabel="projector"
          outLabel="image tokens"
          inSub="[N, D_vision]"
          wSub={`[D_vision, ${H}]`}
          outSub={`[N', ${H}]`}
          seed={seed}
          wColor={C.adapter}
          wDark="#c24a84"
          T={7}
          playing={playing}
          speed={speed}
        />
      )
    case 'embed':
      return <TokensVisual tokens={tokens} ids={ids} embed playing={playing} speed={speed} />
    case 'norm':
      return <VectorOpVisual op="normalize" inLabel="residual x" outLabel="norm(x)" sub={`[${tok}, ${H}]`} second="RMS / mean, std per token" T={Tseq} seed={seed} playing={playing} speed={speed} />
    case 'rope':
      return <VectorOpVisual op="rotate" inLabel="Q, K" outLabel="rotated Q, K" sub={`[${tok}, ${fmt(dims.dh)}] per head`} T={Tseq} seed={seed} playing={playing} speed={speed} />
    case 'residual':
      return <VectorOpVisual op="+" inLabel="residual x" outLabel="x + f(x)" sub={`[${tok}, ${H}]`} second="sub-layer output f(x)" T={Tseq} seed={seed} playing={playing} speed={speed} />
    default:
      return <VectorOpVisual op={stage.title.split(' ')[0]?.slice(0, 10) || 'op'} inLabel="input" outLabel="output" sub={stage.tensorShape} T={Tseq} seed={seed} playing={playing} speed={speed} />
  }
}
