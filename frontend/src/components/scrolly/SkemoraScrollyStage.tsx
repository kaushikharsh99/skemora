import { useEffect, useMemo, useRef, useState } from 'react'
import { motion, useMotionValueEvent, useScroll, useSpring } from 'framer-motion'
import { ArrowRightIcon } from '../../shared/ui/Icons'
import {
  clamp01,
  interpolateBlock,
  interpolateCamera,
  projectPoint,
  renderCuboid,
  ROLE_SHADING,
  ROLE_SHADING_DARK,
  type CameraState,
  type RenderedBlock,
  type TensorBlockState,
} from './tensorProjection'
import { STORY_CHAPTERS, type StoryChapter } from './storyChapters'

type ProbeTab = 'range' | 'index' | 'config'
type MaskMode = 'causal' | 'bidirectional' | 'sliding'

interface SkemoraScrollyStageProps {
  isDark: boolean
  onSelect: (id: string, opts?: { view?: '2d' | '3d'; preset?: 1 | 2 | 3 }) => void
  onOpenGallery: () => void
}

const PROBE_ROWS: Record<ProbeTab, { bytes: string; rows: Array<[string, string, string]> }> = {
  range: {
    bytes: '18,431 B / 14.2 GB',
    rows: [
      ['q_proj.weight', 'BF16 [4096, 4096]', 'weight'],
      ['k_proj.weight', 'BF16 [1024, 4096]', 'act'],
      ['input_layernorm', 'BF16 [4096]', 'agg'],
    ],
  },
  index: {
    bytes: 'model.safetensors.index.json',
    rows: [
      ['metadata.total_size', '14.22 GB', 'io'],
      ['layers.0.*', 'shard-00001', 'weight'],
      ['lm_head.weight', 'tied to embed', 'adapter'],
    ],
  },
  config: {
    bytes: 'config.json scalars',
    rows: [
      ['num_attention_heads', '32 Q heads', 'weight'],
      ['num_key_value_heads', '8 KV (4:1)', 'act'],
      ['rope_theta', '1,000,000', 'agg'],
    ],
  },
}

const MASK_LABELS: Record<MaskMode, string> = {
  causal: 'Causal',
  bidirectional: 'Bidirectional',
  sliding: 'Sliding (w=3)',
}

const MASK_TOKENS = ['The', 'cap.', 'of', 'Fr.', 'is', 'Par.'] as const

const RAW_SCORES = [
  [2.4, 0.3, 0.2, 0.4, 0.2, 0.2],
  [0.7, 1.9, 0.6, 1.4, 0.5, 0.8],
  [0.2, 1.6, 1.2, 1.1, 0.4, 0.3],
  [0.3, 1.2, 0.6, 2.2, 0.4, 1.5],
  [0.2, 1.3, 0.5, 1.9, 1.1, 0.7],
  [0.2, 1.2, 0.3, 2.1, 1.0, 1.8],
]

function maskAllows(q: number, k: number, mode: MaskMode): boolean {
  if (mode === 'bidirectional') return true
  if (mode === 'causal') return k <= q
  return k <= q && q - k < 3
}

function getAnchor(blk: RenderedBlock, side: 'top' | 'bottom' | 'left' | 'right' | 'center' = 'center') {
  if (side === 'center') return blk.center
  if (side === 'top') return { x: blk.center.x, y: Math.min(...blk.corners.map(c => c.y)) }
  if (side === 'bottom') return { x: blk.center.x, y: Math.max(...blk.corners.map(c => c.y)) }
  if (side === 'left') return { x: Math.min(...blk.corners.map(c => c.x)), y: blk.center.y }
  return { x: Math.max(...blk.corners.map(c => c.x)), y: blk.center.y }
}

/**
 * Flourish-style pinned full-viewport scrollytelling stage rendered 100% in code.
 * Zero raster images, zero Three.js preload, crisp SVG 3D isometric tensor blocks
 * that physically morph, orbit, explode, fan open, and route as the reader scrolls.
 */
export default function SkemoraScrollyStage({
  isDark,
  onSelect,
  onOpenGallery,
}: SkemoraScrollyStageProps) {
  const containerRef = useRef<HTMLDivElement>(null)
  const stickyRef = useRef<HTMLDivElement>(null)
  const stepRefs = useRef<Array<HTMLElement | null>>([])
  const [stageWidth, setStageWidth] = useState(1280)
  const [rawProgress, setRawProgress] = useState(0)
  const [activeIndex, setActiveIndex] = useState(0)
  const [probeTab, setProbeTab] = useState<ProbeTab>('range')
  const [maskMode, setMaskMode] = useState<MaskMode>('causal')
  const [moePair, setMoePair] = useState<0 | 1 | 2>(0)
  const [dragOffset, setDragOffset] = useState({ yaw: 0, pitch: 0 })
  const dragState = useRef<{ active: boolean; x: number; y: number; yaw: number; pitch: number }>({
    active: false,
    x: 0,
    y: 0,
    yaw: 0,
    pitch: 0,
  })
  const [pulsePhase, setPulsePhase] = useState(0)

  const { scrollYProgress } = useScroll({
    target: containerRef,
    offset: ['start start', 'end end'],
  })
  const smoothProgress = useSpring(scrollYProgress, {
    stiffness: 110,
    damping: 26,
    mass: 0.45,
    restDelta: 0.0005,
  })

  useMotionValueEvent(smoothProgress, 'change', latest => {
    const clamped = clamp01(latest)
    setRawProgress(clamped)
    const idx = Math.min(
      STORY_CHAPTERS.length - 1,
      Math.max(0, Math.round(clamped * (STORY_CHAPTERS.length - 1))),
    )
    setActiveIndex(idx)
  })

  // Track viewport width so compact/mobile frames keep the 3D stack unobstructed above the card
  useEffect(() => {
    const el = stickyRef.current
    if (!el || typeof window === 'undefined') return
    const update = () => {
      const w = el.getBoundingClientRect().width || window.innerWidth
      if (w > 0) setStageWidth(w)
    }
    update()
    if (typeof ResizeObserver === 'undefined') return
    const ro = new ResizeObserver(update)
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  // Gentle traveling pulse along active connections (disabled under reduced-motion via CSS media query)
  useEffect(() => {
    if (typeof window === 'undefined') return
    if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) return
    let raf = 0
    let start = performance.now()
    const tick = (now: number) => {
      const elapsed = (now - start) / 2400
      setPulsePhase(elapsed % 1)
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [])

  // Continuous chapter interpolation (exact Flourish-style camera & block morphing!)
  const maxSeg = STORY_CHAPTERS.length - 1
  const scaled = rawProgress * maxSeg
  const segA = Math.min(maxSeg, Math.floor(scaled))
  const segB = Math.min(maxSeg, segA + 1)
  const localT = clamp01(scaled - segA)

  const chapterA: StoryChapter = STORY_CHAPTERS[segA]
  const chapterB: StoryChapter = STORY_CHAPTERS[segB]
  const activeChapter: StoryChapter = STORY_CHAPTERS[activeIndex]

  const isTablet = stageWidth <= 960 && stageWidth > 520
  const isMobile = stageWidth <= 520
  const isCompact = isTablet || isMobile

  const viewW = isMobile ? 460 : isTablet ? 820 : 1280
  const viewH = isMobile ? 820 : isTablet ? 900 : 760
  const cx = viewW / 2
  const cy = isMobile ? 222 : isTablet ? 290 : viewH / 2 + 12

  const { camera, renderedBlocks, byId } = useMemo(() => {
    const baseCam = interpolateCamera(chapterA.camera, chapterB.camera, localT)
    const cam: CameraState = {
      ...baseCam,
      yaw: baseCam.yaw + dragOffset.yaw,
      pitch: Math.max(-46, Math.min(-4, baseCam.pitch + dragOffset.pitch)),
      zoom: isMobile ? baseCam.zoom * 0.60 : isTablet ? baseCam.zoom * 0.88 : baseCam.zoom,
      panX: isCompact ? 0 : baseCam.panX,
      panY: isMobile ? baseCam.panY * 0.14 : isTablet ? baseCam.panY * 0.44 : baseCam.panY,
    }

    const mapB = new Map<string, TensorBlockState>(chapterB.blocks.map(bl => [bl.id, bl]))
    const activeMoeSet =
      moePair === 0 ? new Set(['moe_1', 'moe_4']) : moePair === 1 ? new Set(['moe_0', 'moe_3']) : new Set(['moe_2', 'moe_5'])

    const morphed: TensorBlockState[] = chapterA.blocks.map(blA => {
      const blB = mapB.get(blA.id) ?? blA
      let m = interpolateBlock(blA, blB, localT)
      // Allow live interactive MoE routing toggle on Chapter 6
      if (activeIndex === 6 && blA.id.startsWith('moe_')) {
        const on = activeMoeSet.has(blA.id)
        m = {
          ...m,
          role: on ? 'adapter' : 'vision',
          opacity: on ? 1 : 0.34,
          highlight: on ? 1 : 0,
          y: on ? 54 : 68,
        }
      }
      return m
    })

    const rendered = morphed
      .filter(b => b.opacity > 0.025)
      .map(b => renderCuboid(b, cam, cx, cy, isDark))
      .sort((a, b) => a.depth - b.depth)

    const lookup = new Map<string, RenderedBlock>()
    for (const r of rendered) lookup.set(r.id, r)
    return { camera: cam, renderedBlocks: rendered, byId: lookup }
  }, [chapterA, chapterB, localT, dragOffset, isDark, activeIndex, moePair, cx, cy, isCompact, isMobile, isTablet])

  // Header slice corner projection lines (Chapter 1)
  const waferBlk = byId.get('header_wafer')
  const embedBlk = byId.get('embed')
  const showBrackets = activeIndex === 1 && waferBlk && embedBlk && waferBlk.opacity > 0.35

  // Mask slab overlay (Chapter 5)
  const maskBlk = byId.get('mask_slab')
  const showMask = (activeIndex === 5 || chapterA.showMaskSlab || chapterB.showMaskSlab) && maskBlk && maskBlk.opacity > 0.3

  const maskCells = useMemo(() => {
    if (!showMask || !maskBlk) return []
    const [p0, p1, p2, p3] = maskBlk.corners
    const cells: Array<{ key: string; points: string; fill: string; text?: string; cx: number; cy: number; masked: boolean }> = []
    for (let r = 0; r < 6; r++) {
      const allowed = RAW_SCORES[r].map((v, c) => (maskAllows(r, c, maskMode) ? v : null))
      const mx = Math.max(...allowed.filter((v): v is number => v !== null))
      const exps = allowed.map(v => (v === null ? 0 : Math.exp(v - mx)))
      const sum = exps.reduce((a, b) => a + b, 0) || 1
      for (let c = 0; c < 6; c++) {
        const pt = (u: number, v: number) => {
          const topX = p0.x + (p1.x - p0.x) * u
          const topY = p0.y + (p1.y - p0.y) * u
          const botX = p3.x + (p2.x - p3.x) * u
          const botY = p3.y + (p2.y - p3.y) * u
          return { x: topX + (botX - topX) * v, y: topY + (botY - topY) * v }
        }
        const a = pt(c / 6, r / 6)
        const b = pt((c + 1) / 6, r / 6)
        const d = pt((c + 1) / 6, (r + 1) / 6)
        const e = pt(c / 6, (r + 1) / 6)
        const w = allowed[c] === null ? null : exps[c] / sum
        const fill =
          w === null
            ? isDark
              ? 'rgba(242,233,219,0.06)'
              : 'rgba(28,21,16,0.08)'
            : `rgba(184, 68, 30, ${(0.22 + w * 0.72).toFixed(2)})`
        cells.push({
          key: `${r}-${c}`,
          points: `${a.x.toFixed(1)},${a.y.toFixed(1)} ${b.x.toFixed(1)},${b.y.toFixed(1)} ${d.x.toFixed(1)},${d.y.toFixed(1)} ${e.x.toFixed(1)},${e.y.toFixed(1)}`,
          fill,
          text: w === null ? '—' : `${Math.round(w * 100)}`,
          cx: (a.x + b.x + d.x + e.x) / 4,
          cy: (a.y + b.y + d.y + e.y) / 4,
          masked: w === null,
        })
      }
    }
    return cells
  }, [showMask, maskBlk, maskMode, isDark])

  // Pointer orbit handlers (user can peek around the live 3D tensor model!)
  const onPointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    dragState.current = { active: true, x: e.clientX, y: e.clientY, yaw: dragOffset.yaw, pitch: dragOffset.pitch }
    e.currentTarget.setPointerCapture(e.pointerId)
  }
  const onPointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!dragState.current.active) return
    const dyaw = (e.clientX - dragState.current.x) * 0.22
    const dpitch = -(e.clientY - dragState.current.y) * 0.16
    setDragOffset({
      yaw: Math.max(-36, Math.min(36, dragState.current.yaw + dyaw)),
      pitch: Math.max(-18, Math.min(14, dragState.current.pitch + dpitch)),
    })
  }
  const onPointerUp = () => {
    dragState.current.active = false
  }

  const jumpToChapter = (idx: number) => {
    const el = stepRefs.current[idx]
    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'center' })
  }

  // Dynamic connector lines from active chapter (crossfaded gently)
  const activeConnectors = localT > 0.5 ? chapterB.connectors : chapterA.connectors
  const activeCallouts = activeChapter.callouts
  const palette = isDark ? ROLE_SHADING_DARK : ROLE_SHADING

  // Compute residual bypass arc on Chapter 3
  const res0 = byId.get('res_0')
  const res1 = byId.get('res_1')
  const norm1 = byId.get('norm_1')

  return (
    <section
      ref={containerRef}
      className="scrolly-stage-root"
      aria-label="Interactive 3D neural network scrollytelling walkthrough"
    >
      {/* PINNED FULL-VIEWPORT LIVE 3D CODE STAGE */}
      <div ref={stickyRef} className="scrolly-sticky-viewport">
        <div className="scrolly-canvas-grid" aria-hidden="true" />

        <svg
          viewBox={`0 0 ${viewW} ${viewH}`}
          className="scrolly-svg"
          role="img"
          aria-label={`Live 3D isometric transformer diagram: ${activeChapter.title}`}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onPointerCancel={onPointerUp}
          onDoubleClick={() => setDragOffset({ yaw: 0, pitch: 0 })}
        >
          <defs>
            <pattern id="scrolly-hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <line x1="0" y1="0" x2="0" y2="8" stroke={isDark ? 'rgba(242,233,219,0.2)' : 'rgba(28,21,16,0.18)'} strokeWidth="2" />
            </pattern>
          </defs>

          {/* Subtle projected drafting floor plane for grounding */}
          <g opacity={0.45} aria-hidden="true">
            {[-120, -60, 0, 60, 120].map(gx => {
              const p1 = projectPoint({ x: gx, y: 244, z: -90 }, camera, cx, cy)
              const p2 = projectPoint({ x: gx, y: 244, z: 90 }, camera, cx, cy)
              return (
                <line
                  key={`fx-${gx}`}
                  x1={p1.x}
                  y1={p1.y}
                  x2={p2.x}
                  y2={p2.y}
                  stroke="var(--border-subtle)"
                  strokeWidth="1"
                />
              )
            })}
            {[-80, -40, 0, 40, 80].map(gz => {
              const p1 = projectPoint({ x: -140, y: 244, z: gz }, camera, cx, cy)
              const p2 = projectPoint({ x: 140, y: 244, z: gz }, camera, cx, cy)
              return (
                <line
                  key={`fz-${gz}`}
                  x1={p1.x}
                  y1={p1.y}
                  x2={p2.x}
                  y2={p2.y}
                  stroke="var(--border-subtle)"
                  strokeWidth="1"
                />
              )
            })}
          </g>

          {/* Back connectors */}
          {activeConnectors.map(conn => {
            const a = byId.get(conn.fromId)
            const b = byId.get(conn.toId)
            if (!a || !b) return null
            const p1 = getAnchor(a, conn.fromSide)
            const p2 = getAnchor(b, conn.toSide)
            const mx = (p1.x + p2.x) / 2
            const my = (p1.y + p2.y) / 2 - 12
            const pulseX = (1 - pulsePhase) * (1 - pulsePhase) * p1.x + 2 * (1 - pulsePhase) * pulsePhase * mx + pulsePhase * pulsePhase * p2.x
            const pulseY = (1 - pulsePhase) * (1 - pulsePhase) * p1.y + 2 * (1 - pulsePhase) * pulsePhase * my + pulsePhase * pulsePhase * p2.y
            return (
              <g key={conn.id}>
                <path
                  d={`M ${p1.x.toFixed(1)} ${p1.y.toFixed(1)} Q ${mx.toFixed(1)} ${my.toFixed(1)} ${p2.x.toFixed(1)} ${p2.y.toFixed(1)}`}
                  fill="none"
                  stroke={conn.color}
                  strokeWidth={conn.dashed ? 1.5 : 2.1}
                  strokeDasharray={conn.dashed ? '5 4' : undefined}
                  strokeOpacity={0.78}
                  strokeLinecap="round"
                />
                {conn.pulse && (
                  <circle cx={pulseX} cy={pulseY} r={3.8} fill={conn.color} opacity={0.95} />
                )}
              </g>
            )
          })}

          {/* SafeTensors lifted-header dashed projection lines (Chapter 1) */}
          {showBrackets && waferBlk && embedBlk && (
            <g opacity={0.85}>
              {[0, 1, 4, 5].map(ci => {
                const top = waferBlk.corners[ci]
                const bot = embedBlk.corners[ci]
                return (
                  <line
                    key={`br-${ci}`}
                    x1={top.x}
                    y1={top.y}
                    x2={bot.x}
                    y2={bot.y}
                    stroke="var(--tensor-act)"
                    strokeWidth="1.4"
                    strokeDasharray="4 4"
                  />
                )
              })}
            </g>
          )}

          {/* Painter-sorted 3D matte tensor blocks */}
          {renderedBlocks.map(blk => {
            const pal = palette[blk.role]
            return (
              <g key={blk.id} opacity={blk.opacity}>
                {blk.faces.map(f => (
                  <g key={f.faceKey}>
                    <polygon
                      points={f.points}
                      fill={f.fill}
                      stroke={f.stroke}
                      strokeWidth={f.strokeWidth}
                      strokeLinejoin="round"
                    />
                    {f.gridLines.length > 0 && (
                      <path
                        d={f.gridLines.join('')}
                        fill="none"
                        stroke={pal.grid}
                        strokeWidth={blk.highlight > 0.5 ? 0.95 : 0.72}
                        strokeOpacity={blk.kind === 'wafer' ? 0.92 : 0.65}
                      />
                    )}
                    {f.dots.map((dt, di) => (
                      <circle key={di} cx={dt.cx} cy={dt.cy} r={dt.r} fill={pal.dot} />
                    ))}
                  </g>
                ))}
                {/* Token & logit crisp 3D labels */}
                {blk.kind === 'tile' && blk.label && blk.opacity > 0.45 && (
                  <text
                    x={blk.center.x}
                    y={blk.center.y - 12}
                    textAnchor="middle"
                    className="scrolly-token-label"
                  >
                    {blk.label}
                  </text>
                )}
                {blk.kind === 'logitbar' && blk.label && blk.opacity > 0.45 && (
                  <text
                    x={blk.center.x}
                    y={Math.max(...blk.corners.map(c => c.y)) + 18}
                    textAnchor="middle"
                    className="scrolly-logit-label"
                  >
                    {blk.label}
                  </text>
                )}
              </g>
            )
          })}

          {/* Residual bypass curved arc (Chapter 3) */}
          {activeIndex === 3 && res0 && res1 && norm1 && (
            <path
              d={`M ${(res0.center.x + 26).toFixed(1)} ${res0.center.y.toFixed(1)} C ${(res0.center.x + 92).toFixed(1)} ${res0.center.y.toFixed(1)}, ${(res1.center.x + 92).toFixed(1)} ${res1.center.y.toFixed(1)}, ${(res1.center.x + 26).toFixed(1)} ${res1.center.y.toFixed(1)}`}
              fill="none"
              stroke="var(--tensor-act)"
              strokeWidth="2.4"
              strokeDasharray="6 4"
            />
          )}

          {/* Live projected 6×6 Softmax Mask matrix (Chapter 5) */}
          {showMask && maskBlk && (
            <g opacity={maskBlk.opacity}>
              {maskCells.map(cell => (
                <g key={cell.key}>
                  <polygon
                    points={cell.points}
                    fill={cell.masked ? 'url(#scrolly-hatch)' : cell.fill}
                    stroke={isDark ? 'rgba(242,233,219,0.2)' : 'rgba(28,21,16,0.16)'}
                    strokeWidth="0.9"
                  />
                  <text
                    x={cell.cx}
                    y={cell.cy + 4}
                    textAnchor="middle"
                    fontSize="11"
                    fontFamily="var(--font-mono)"
                    fontWeight="600"
                    fill={cell.masked ? 'var(--text-subtle)' : '#ffffff'}
                  >
                    {cell.text}
                  </text>
                </g>
              ))}
              {MASK_TOKENS.map((t, idx) => {
                const [p0, p1, , p3] = maskBlk.corners
                const colX = p0.x + ((p1.x - p0.x) * (idx + 0.5)) / 6
                const colY = p0.y + ((p1.y - p0.y) * (idx + 0.5)) / 6 - 14
                const rowX = p0.x + ((p3.x - p0.x) * (idx + 0.5)) / 6 - 26
                const rowY = p0.y + ((p3.y - p0.y) * (idx + 0.5)) / 6 + 4
                return (
                  <g key={t} className="scrolly-mask-axis">
                    <text x={colX} y={colY} textAnchor="middle">{t}</text>
                    <text x={rowX} y={rowY} textAnchor="end">{t}</text>
                  </g>
                )
              })}
            </g>
          )}

          {/* Dynamic 3D-projected vector callouts */}
          {!isMobile && activeCallouts.map(co => {
            const blk = byId.get(co.blockId)
            if (!blk || blk.opacity < 0.35) return null
            const pillW = Math.max(142, Math.max(co.label.length * 7.2, co.shape.length * 6.6) + 34)
            const halfW = pillW / 2
            const offsetScale = isTablet ? 0.78 : 1
            const rawLx = blk.center.x + co.ox * offsetScale
            const lx = Math.max(halfW + 14, Math.min(viewW - halfW - 14, rawLx))
            const ly = Math.max(40, Math.min(viewH - 40, blk.center.y + co.oy * offsetScale))
            const edgeX = lx >= blk.center.x ? lx - halfW + 4 : lx + halfW - 4
            return (
              <g key={`${activeChapter.id}-${co.blockId}`} className="scrolly-callout-group">
                <line
                  x1={blk.center.x}
                  y1={blk.center.y}
                  x2={edgeX}
                  y2={ly}
                  stroke={palette[co.role].front}
                  strokeWidth="1.2"
                  strokeDasharray="3 3"
                />
                <circle cx={blk.center.x} cy={blk.center.y} r="3.5" fill={palette[co.role].front} />
                <g transform={`translate(${lx}, ${ly})`}>
                  <rect
                    x={-halfW}
                    y={-22}
                    width={pillW}
                    height={40}
                    rx={8}
                    fill="var(--bg-surface)"
                    stroke="var(--border-strong)"
                    strokeWidth="1"
                  />
                  <rect x={-halfW + 10} y={-11} width={7} height={7} rx={2} fill={palette[co.role].front} />
                  <text x={-halfW + 23} y={-4} className="scrolly-callout-title">{co.label}</text>
                  <text x={-halfW + 23} y={11} className="scrolly-callout-shape">{co.shape}</text>
                </g>
              </g>
            )
          })}
        </svg>

        {/* Minimal corner HUD — live chapter indicator & orbit hint */}
        <div className="scrolly-hud-bar" aria-hidden="true">
          <span className="scrolly-hud-step">{activeChapter.stepLabel}</span>
          <span className="scrolly-hud-name">{activeChapter.hudTag}</span>
        </div>

        <div className="scrolly-orbit-hint" aria-hidden="true">
          {Math.abs(dragOffset.yaw) > 0.5 || Math.abs(dragOffset.pitch) > 0.5 ? (
            <button type="button" className="scrolly-reset-btn" onClick={() => setDragOffset({ yaw: 0, pitch: 0 })}>
              Reset angle
            </button>
          ) : (
            <span>Drag diagram to orbit · Scroll to step</span>
          )}
        </div>

        {/* Right-edge clickable chapter progress dots (classic scrollytelling nav) */}
        <nav className="scrolly-progress-dots" aria-label="Story chapter navigation">
          {STORY_CHAPTERS.map((ch, idx) => (
            <button
              key={ch.id}
              type="button"
              className={`scrolly-dot${activeIndex === idx ? ' is-active' : ''}`}
              aria-label={`Jump to chapter ${idx + 1}: ${ch.title}`}
              aria-current={activeIndex === idx ? 'step' : undefined}
              onClick={() => jumpToChapter(idx)}
            >
              <span className="scrolly-dot-pip" />
            </button>
          ))}
        </nav>
      </div>

      {/* SCROLLING FLOATING FROSTED EDITORIAL STORY CARDS */}
      <div className="scrolly-steps-column">
        {STORY_CHAPTERS.map((ch, idx) => {
          const isCurrent = activeIndex === idx
          return (
            <article
              key={ch.id}
              ref={el => {
                stepRefs.current[idx] = el
              }}
              className={`scrolly-step-slot${idx === STORY_CHAPTERS.length - 1 ? ' is-last' : ''}`}
            >
              <motion.div
                className={`scrolly-card${isCurrent ? ' is-active' : ''}`}
                initial={{ opacity: 0.72, y: 12 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ amount: 0.35 }}
                transition={{ duration: 0.38, ease: [0.22, 1, 0.36, 1] }}
              >
                <span className="scrolly-card-step">{ch.stepLabel}</span>
                <h2>{ch.title}</h2>
                <p>{ch.body}</p>

                {ch.formula && <code className="scrolly-card-formula">{ch.formula}</code>}

                {/* Chapter 1 Interactive SafeTensors Probe */}
                {ch.interactive === 'probe' && (
                  <div className="story-probe-widget scrolly-inline-widget">
                    <div className="story-mini-tabs" role="tablist" aria-label="Header probe mode">
                      {(['range', 'index', 'config'] as ProbeTab[]).map(t => (
                        <button
                          key={t}
                          type="button"
                          role="tab"
                          aria-selected={probeTab === t}
                          className={`story-mini-tab${probeTab === t ? ' is-active' : ''}`}
                          onClick={() => setProbeTab(t)}
                        >
                          <span className="tab-slide-label">
                            {t === 'range' ? 'Range slice' : t === 'index' ? 'index.json' : 'config.json'}
                          </span>
                        </button>
                      ))}
                    </div>
                    <div className="story-probe-rows">
                      {PROBE_ROWS[probeTab].rows.map(([k, v, r]) => (
                        <div key={k} className="story-probe-row">
                          <code>{k}</code>
                          <span className={`story-role-tag is-${r}`}>{v}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* Chapter 5 Interactive Live 3D Mask Mode */}
                {ch.interactive === 'mask' && (
                  <div className="scrolly-inline-controls">
                    <div className="story-mini-tabs" role="tablist" aria-label="3D attention mask mode">
                      {(['causal', 'bidirectional', 'sliding'] as MaskMode[]).map(m => (
                        <button
                          key={m}
                          type="button"
                          role="tab"
                          aria-selected={maskMode === m}
                          className={`story-mini-tab${maskMode === m ? ' is-active' : ''}`}
                          onClick={() => setMaskMode(m)}
                        >
                          <span className="tab-slide-label">{MASK_LABELS[m]}</span>
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {/* Chapter 6 Interactive Live MoE Expert Router */}
                {ch.interactive === 'moe' && (
                  <div className="scrolly-inline-controls">
                    <div className="story-mini-tabs" role="tablist" aria-label="Route token to MoE expert pair">
                      {([
                        [0, 'Route: “France”'],
                        [1, 'Route: “capital”'],
                        [2, 'Route: “is”'],
                      ] as const).map(([pair, lbl]) => (
                        <button
                          key={pair}
                          type="button"
                          role="tab"
                          aria-selected={moePair === pair}
                          className={`story-mini-tab${moePair === pair ? ' is-active' : ''}`}
                          onClick={() => setMoePair(pair)}
                        >
                          <span className="tab-slide-label">{lbl}</span>
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {/* Chapter 7 Final Launch CTAs */}
                {ch.interactive === 'cta' && (
                  <div className="scrolly-card-ctas">
                    <button
                      type="button"
                      className="poster-btn-primary"
                      onClick={() => onSelect('Qwen/Qwen3-0.6B', { view: '3d', preset: 3 })}
                    >
                      Open Qwen3 in 3D <ArrowRightIcon size={14} />
                    </button>
                    <button
                      type="button"
                      className="poster-btn-secondary"
                      onClick={onOpenGallery}
                    >
                      Browse 57 models
                    </button>
                  </div>
                )}
              </motion.div>
            </article>
          )
        })}
      </div>
    </section>
  )
}
