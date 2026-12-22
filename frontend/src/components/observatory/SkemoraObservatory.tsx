import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import gsap from 'gsap'
import { ScrollTrigger } from 'gsap/ScrollTrigger'
import Lenis from 'lenis'
import { AnimatePresence, motion } from 'framer-motion'
import { useTheme } from '../../theme'
import { searchModels } from '../../shared/api/api'
import {
  previewSafeTensorsHeaderFromFiles,
  registerLocalCheckpointFiles,
  type LocalSafeTensorsPreview,
} from '../../engine/structural/localCheckpoint'
import { EXAMPLES } from '../../data/curatedModels'
import { GALLERY_MODELS } from '../../data/galleryModels'
import {
  ArrowRightIcon,
  CloseIcon,
  ExternalLinkIcon,
  SearchIcon,
  UploadIcon,
} from '../../shared/ui/Icons'
import {
  ACT4_RAW_AFFINITY,
  computeAct4RowPercents,
  computeMatrixDemo,
  computeSoftmaxLogits,
  DEMO_INPUT_VEC,
  getActiveAct,
  isMaskAllowed,
  MATRIX_TOKENS,
  OBSERVATORY_ACTS,
  PROBE_TAB_DATA,
  PROMPT_TOKENS,
  tokenFingerprint,
  type FamilyMorph,
  type FfnMode,
  type LensMode,
  type MaskMode,
  type ObservatoryControlState,
  type ProbeTab,
} from './observatoryData'
import '../../styles/observatory.css'

const AtlasObservatoryCanvas = lazy(() => import('./AtlasObservatoryCanvas'))

gsap.registerPlugin(ScrollTrigger)

interface SkemoraObservatoryProps {
  onSelect: (id: string, opts?: { view?: '2d' | '3d'; preset?: 1 | 2 | 3 }) => void
  onOpenGallery: () => void
  onOpenTheme?: () => void
  cleanModelId: (raw: string) => string | null
  isFullHfUrl: (raw: string) => boolean
}

const HERO_QUICK_PICKS = [
  { label: 'Qwen3 0.6B', id: 'Qwen/Qwen3-0.6B', preset: 3 as const },
  { label: 'DeepSeek-V3', id: 'deepseek-ai/DeepSeek-V3' },
  { label: 'Qwen2.5-VL', id: 'Qwen/Qwen2.5-VL-7B-Instruct', preset: 2 as const },
  { label: 'FLUX.1 Lite 8B', id: 'Freepik/flux.1-lite-8B-alpha' },
] as const

const FAMILY_MORPH_ITEMS: Array<{ id: FamilyMorph; label: string; note: string; targetId: string }> = [
  { id: 'llm', label: 'LLM · Qwen3', note: '28 stacked attention + thinking layers', targetId: 'Qwen/Qwen3-0.6B' },
  { id: 'moe', label: 'MoE · DeepSeek-V2', note: 'Latent attention + 64 routed specialists', targetId: 'deepseek-ai/DeepSeek-V2-Lite' },
  { id: 'vision', label: 'Vision · ViT-Base', note: '12 bidirectional image-patch layers', targetId: 'google/vit-base-patch16-224' },
  { id: 'vlm', label: 'VLM · Qwen2.5-VL', note: 'Vision tower bridged into a language model', targetId: 'Qwen/Qwen2.5-VL-7B-Instruct' },
]

function fmtBytes(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)} GB`
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)} MB`
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)} KB`
  return `${n} B`
}

function fmtSigned(v: number): string {
  return `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(2)}`
}

/**
 * Skemora Tungsten Optical Studio Homepage:
 * Hero (00) + 8 focused beginner chapters (01–08) backed by the live 3D Tensor Atlas.
 * Chapters 1–7 render inside a pinned safe viewport zone so cards NEVER clip under the navbar.
 */
export default function SkemoraObservatory({
  onSelect,
  onOpenGallery,
  cleanModelId,
  isFullHfUrl,
}: SkemoraObservatoryProps) {
  const { theme } = useTheme()
  const rootRef = useRef<HTMLDivElement>(null)
  const actRefs = useRef<Array<HTMLElement | null>>([])
  const progressRef = useRef(0)
  const searchFormRef = useRef<HTMLFormElement>(null)
  const localFileRef = useRef<HTMLInputElement>(null)

  const [progress, setProgress] = useState(0)
  const [launchVisible, setLaunchVisible] = useState(false)
  const [lensMode, setLensMode] = useState<LensMode>('human')
  const [hudOpen, setHudOpen] = useState(false)
  const [probeTab, setProbeTab] = useState<ProbeTab>('range')
  const [weightDial, setWeightDial] = useState(0.42)
  const [hoveredTokenIdx, setHoveredTokenIdx] = useState<number | null>(null)
  const [maskMode, setMaskMode] = useState<MaskMode>('causal')
  const [activeQueryIdx, setActiveQueryIdx] = useState(4) // "is"
  const [ffnMode, setFfnMode] = useState<FfnMode>('dense')
  const [moeTokenIdx, setMoeTokenIdx] = useState<0 | 1 | 2>(0)
  const [familyMorph, setFamilyMorph] = useState<FamilyMorph>('llm')
  const [temperature, setTemperature] = useState(1.0)
  const [reducedMotion, setReducedMotion] = useState(false)

  // Search & local SafeTensors drag-and-drop state
  const [q, setQ] = useState('')
  const [sug, setSug] = useState<Array<{ id: string; author?: string; pipeline_tag?: string; downloads?: number }>>([])
  const [idx, setIdx] = useState(-1)
  const [err, setErr] = useState('')
  const [loading, setLoading] = useState(false)
  const [showSug, setShowSug] = useState(false)
  const [isDraggingFile, setIsDraggingFile] = useState(false)
  const [localPreview, setLocalPreview] = useState<LocalSafeTensorsPreview | null>(null)
  const [pendingFiles, setPendingFiles] = useState<File[] | null>(null)

  // Launchpad filter
  const [categoryFilter, setCategoryFilter] = useState<'all' | 'llm' | 'vision' | 'vlm'>('all')

  const activeAct = useMemo(() => getActiveAct(progress), [progress])
  const activeActIdx = activeAct.index
  const showPinnedCard = activeActIdx >= 1 && activeActIdx <= 7 && !launchVisible

  useEffect(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)')
    setReducedMotion(mq.matches)
    const onChange = (e: MediaQueryListEvent) => setReducedMotion(e.matches)
    mq.addEventListener?.('change', onChange)
    return () => mq.removeEventListener?.('change', onChange)
  }, [])

  // DOM-anchored progress mapping + Lenis smooth scroll synced to gsap.ticker.
  useEffect(() => {
    const el = rootRef.current
    if (!el || typeof window === 'undefined') return

    const computeDomProgress = (): number => {
      const vh = Math.max(1, window.innerHeight)
      const scrollY = window.scrollY || document.documentElement.scrollTop || 0
      const maxScroll = Math.max(1, document.documentElement.scrollHeight - vh)
      if (scrollY <= 2) return 0
      if (scrollY >= maxScroll - 2) return 1

      const anchors: Array<{ y: number; p: number }> = []
      OBSERVATORY_ACTS.forEach((act, i) => {
        const sec = actRefs.current[i]
        if (!sec) return
        const rect = sec.getBoundingClientRect()
        const absTop = rect.top + scrollY
        if (i === 0) {
          anchors.push({ y: 0, p: 0 })
        } else if (i === OBSERVATORY_ACTS.length - 1) {
          anchors.push({ y: Math.max(1, absTop - vh * 0.55), p: act.start })
        } else {
          const midY = absTop + rect.height * 0.5 - vh * 0.5
          anchors.push({ y: Math.max(1, midY), p: (act.start + act.end) * 0.5 })
        }
      })
      anchors.push({ y: maxScroll, p: 1 })
      anchors.sort((a, b) => a.y - b.y)

      for (let i = 0; i < anchors.length - 1; i++) {
        const a = anchors[i]
        const b = anchors[i + 1]
        if (scrollY <= b.y) {
          const span = Math.max(1, b.y - a.y)
          const t = Math.max(0, Math.min(1, (scrollY - a.y) / span))
          return a.p + (b.p - a.p) * t
        }
      }
      return 1
    }

    const syncProgress = () => {
      const next = computeDomProgress()
      progressRef.current = next
      setProgress(next)
      const launchEl = actRefs.current[8]
      if (launchEl) {
        const rect = launchEl.getBoundingClientRect()
        setLaunchVisible(rect.top < window.innerHeight * 0.72)
      }
    }

    let lenis: Lenis | null = null
    let tickerFn: ((t: number) => void) | null = null

    if (!reducedMotion && typeof window.requestAnimationFrame === 'function') {
      try {
        lenis = new Lenis({
          duration: 1.0,
          easing: (t: number) => Math.min(1, 1.001 - Math.pow(2, -10 * t)),
          smoothWheel: true,
        })
        lenis.on('scroll', () => {
          ScrollTrigger.update()
          syncProgress()
        })
        tickerFn = (time: number) => {
          lenis?.raf(time * 1000)
        }
        gsap.ticker.add(tickerFn)
        gsap.ticker.lagSmoothing(0)
      } catch {
        lenis = null
      }
    }

    const st = ScrollTrigger.create({
      trigger: el,
      start: 'top top',
      end: 'bottom bottom',
      scrub: reducedMotion ? false : 0.7,
      onUpdate: syncProgress,
    })

    window.addEventListener('scroll', syncProgress, { passive: true })
    window.addEventListener('resize', syncProgress, { passive: true })
    syncProgress()

    return () => {
      window.removeEventListener('scroll', syncProgress)
      window.removeEventListener('resize', syncProgress)
      st.kill()
      if (tickerFn) gsap.ticker.remove(tickerFn)
      lenis?.destroy()
    }
  }, [reducedMotion])

  const jumpToAct = useCallback((actIndex: number) => {
    const clamped = Math.max(0, Math.min(OBSERVATORY_ACTS.length - 1, actIndex))
    const el = actRefs.current[clamped]
    if (!el || typeof el.scrollIntoView !== 'function') return
    el.scrollIntoView({
      behavior: reducedMotion ? 'auto' : 'smooth',
      block: clamped === 8 ? 'start' : 'center',
    })
  }, [reducedMotion])

  // Optional ← / → keyboard chapter stepping (never steals keys from form controls)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null
      if (target && /^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName)) return
      if (target?.isContentEditable || target?.getAttribute('role') === 'slider') return
      if (e.metaKey || e.ctrlKey || e.altKey) return
      if (e.key === 'ArrowRight') {
        e.preventDefault()
        jumpToAct(activeActIdx + 1)
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault()
        jumpToAct(activeActIdx - 1)
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [activeActIdx, jumpToAct])

  // Search autocomplete
  useEffect(() => {
    const trimmed = q.trim()
    if (!trimmed || isFullHfUrl(trimmed)) {
      setSug([])
      setShowSug(false)
      return
    }
    const c = new AbortController()
    setLoading(true)
    const t = setTimeout(() => {
      searchModels(trimmed, c.signal)
        .then(res => {
          if (c.signal.aborted) return
          setSug(res)
          setShowSug(res.length > 0)
        })
        .catch(() => {
          if (!c.signal.aborted) setErr('Model search failed. Try again or paste a full Hugging Face repo ID.')
        })
        .finally(() => {
          if (!c.signal.aborted) setLoading(false)
        })
    }, 260)
    return () => {
      clearTimeout(t)
      c.abort()
    }
  }, [q, isFullHfUrl])

  useEffect(() => {
    const onDocDown = (e: MouseEvent) => {
      if (searchFormRef.current && !searchFormRef.current.contains(e.target as Node)) {
        setShowSug(false)
      }
    }
    document.addEventListener('mousedown', onDocDown)
    return () => document.removeEventListener('mousedown', onDocDown)
  }, [])

  const submitSearch = (e: React.FormEvent) => {
    e.preventDefault()
    const chosen = idx >= 0 && sug[idx] ? sug[idx].id : q.trim()
    const cleaned = cleanModelId(chosen)
    if (!cleaned) {
      setErr('Enter a valid Hugging Face repository ID (org/name) or full URL.')
      return
    }
    setShowSug(false)
    onSelect(cleaned)
  }

  const handleLocalDropOrPick = useCallback(
    async (files: FileList | null, previewFirst: boolean) => {
      if (!files || files.length === 0) return
      setErr('')
      const arr = Array.from(files)
      try {
        if (previewFirst) {
          const prev = await previewSafeTensorsHeaderFromFiles(arr)
          setLocalPreview(prev)
          setPendingFiles(arr)
        } else {
          const localId = await registerLocalCheckpointFiles(arr)
          onSelect(localId)
        }
      } catch (e: unknown) {
        setErr(e instanceof Error ? e.message : 'Could not inspect local SafeTensors file.')
      }
    },
    [onSelect],
  )

  const launchPendingLocal = useCallback(async () => {
    if (!pendingFiles) return
    try {
      const localId = await registerLocalCheckpointFiles(pendingFiles)
      setLocalPreview(null)
      setPendingFiles(null)
      onSelect(localId)
    } catch (e: unknown) {
      setErr(e instanceof Error ? e.message : 'Could not register local SafeTensors file.')
    }
  }, [pendingFiles, onSelect])

  const act4Row = useMemo(
    () => computeAct4RowPercents(activeQueryIdx, maskMode),
    [activeQueryIdx, maskMode],
  )
  const act4Matrix = useMemo(
    () => ACT4_RAW_AFFINITY.map((_, r) => computeAct4RowPercents(r, maskMode)),
    [maskMode],
  )
  const matrixDemo = useMemo(() => computeMatrixDemo(weightDial), [weightDial])

  const visibleExamples = useMemo(() => {
    if (categoryFilter === 'all') return EXAMPLES
    return EXAMPLES.filter(x => x.category === categoryFilter)
  }, [categoryFilter])

  const observatoryState: ObservatoryControlState = useMemo(
    () => ({
      theme,
      lensMode,
      probeTab,
      weightDial,
      hoveredTokenIdx,
      maskMode,
      activeQueryIdx,
      ffnMode,
      moeTokenIdx,
      familyMorph,
      compareScale: false,
      temperature,
      localPreview,
      reducedMotion,
    }),
    [
      theme,
      lensMode,
      probeTab,
      weightDial,
      hoveredTokenIdx,
      maskMode,
      activeQueryIdx,
      ffnMode,
      moeTokenIdx,
      familyMorph,
      temperature,
      localPreview,
      reducedMotion,
    ],
  )

  const embedLocal = Math.max(0, Math.min(1, (progress - 0.33) / 0.11))
  const normLocal = Math.max(0, Math.min(1, (progress - 0.44) / 0.10))
  const ffnLocal = Math.max(0, Math.min(1, (progress - 0.70) / 0.12))
  const depthLocal = Math.max(0, Math.min(1, (progress - 0.76) / 0.06))
  const activeEmbedIdx = hoveredTokenIdx !== null ? hoveredTokenIdx : Math.min(4, Math.floor(embedLocal * 5))
  const embedBars = useMemo(() => tokenFingerprint(activeEmbedIdx), [activeEmbedIdx])
  const liveSoftmax = useMemo(() => computeSoftmaxLogits(temperature), [temperature])
  const activeCascadeLayer = Math.min(27, Math.floor(depthLocal * 27.99))
  const isParisBlocked = !isMaskAllowed(activeQueryIdx, 5, maskMode)

  const renderPinnedChapterCard = () => {
    switch (activeActIdx) {
      case 1:
        return (
          <article className="obs-card obs-panel" aria-labelledby="ch-title-1">
            <span className="obs-card-kicker">
              {lensMode === 'matrix' ? '01 · model.parameters (BF16)' : '01 · What Is Inside?'}
            </span>
            <h2 id="ch-title-1">Not <code>if / else</code> code. <em className="obs-italic">Just numbers.</em></h2>
            <p>
              Nobody wrote rules for every question you could ask. Inside the model are zero Python branches—just <strong>596 million learned decimal numbers</strong> packed into stacked blue blocks.
            </p>
            <pre className="obs-code-sample" aria-label="Rule-based code replaced by weights">
              <span className="is-kw">if</span> prompt == <span className="is-str">&quot;capital of France&quot;</span>:{'\n'}
              {'    '}<span className="is-kw">return</span> <span className="is-str">&quot;Paris&quot;</span>{'\n'}
              <span className="is-kw">elif</span> ... <span className="is-cmt">// would need endless rules</span>
            </pre>
            <div className="obs-stat-pair">
              <div className="obs-stat-tile">
                <strong>596.05M</strong>
                <small>unique decimal dials</small>
              </div>
              <div className="obs-stat-tile">
                <strong>28 layers</strong>
                <small>repeating weight blocks</small>
              </div>
            </div>
          </article>
        )
      case 2:
        return (
          <article className="obs-card obs-panel" aria-labelledby="ch-title-2">
            <span className="obs-card-kicker">
              {lensMode === 'matrix' ? '02 · layers.0.self_attn.q_proj [2048, 1024]' : '02 · Inside One Block'}
            </span>
            <h2 id="ch-title-2">Multiply, add, and <em className="obs-italic">move on.</em></h2>
            <p>
              Each cell on this zoomed-in blue slab holds one learned number. Incoming word values multiply across a row and add up into a single signal.
            </p>
            <div className="obs-temp-row">
              <label htmlFor="obs-weight-dial">
                Turn a weight dial <code>w = {fmtSigned(matrixDemo.dialVal)}</code>
              </label>
              <input
                id="obs-weight-dial"
                type="range"
                min="-1"
                max="1"
                step="0.02"
                value={weightDial}
                onChange={e => setWeightDial(parseFloat(e.target.value))}
              />
            </div>
            <div className="obs-dial-equation">
              <span>x[{DEMO_INPUT_VEC[2].toFixed(2)}] × w[{fmtSigned(matrixDemo.dialVal)}] = {fmtSigned(matrixDemo.dialProduct)}</span>
              <span className="obs-dial-out">sum → {fmtSigned(matrixDemo.output)}</span>
            </div>
            <span className="obs-micro-note">
              Illustrative 6×4 window · cell texture zooms live on the 3D slab
            </span>
          </article>
        )
      case 3:
        return (
          <article className="obs-card obs-panel" aria-labelledby="ch-title-3">
            <span className="obs-card-kicker">
              {lensMode === 'matrix' ? '03 · model.embed_tokens.weight [151936, 1024]' : '03 · Words Become Coordinates'}
            </span>
            <h2 id="ch-title-3">AI reads <em className="obs-italic">coordinates.</em></h2>
            <p>
              Your sentence splits into 5 pieces called <strong>tokens</strong>. Each token looks up its own row of 1,024 numbers—placing related meanings like <strong>France</strong> and <strong>Paris</strong> close together.
            </p>
            <div className="obs-token-strip" role="group" aria-label="Hover or focus prompt tokens">
              {PROMPT_TOKENS.map((t, i) => (
                <button
                  key={t.text}
                  type="button"
                  className={`obs-token-chip${activeEmbedIdx === i ? ' is-active' : ''}`}
                  onMouseEnter={() => setHoveredTokenIdx(i)}
                  onMouseLeave={() => setHoveredTokenIdx(null)}
                  onFocus={() => setHoveredTokenIdx(i)}
                  onBlur={() => setHoveredTokenIdx(null)}
                >
                  <strong>{t.text}</strong>
                  <small>{t.id}</small>
                </button>
              ))}
            </div>
            <div className="obs-mini-viz" aria-label="Illustrative token embedding fingerprint">
              <div className="obs-mini-head">
                <span>Vector <code>{PROMPT_TOKENS[activeEmbedIdx].text}</code> · 24 of 1,024 dims</span>
                <span>cos(France, Paris) ≈ 0.84</span>
              </div>
              <div className="obs-spark-bars">
                {embedBars.map((v, i) => (
                  <span
                    key={i}
                    className={v >= 0 ? 'is-pos' : 'is-neg'}
                    style={{ height: `${Math.round(Math.abs(v) * 100)}%` }}
                  />
                ))}
              </div>
            </div>
          </article>
        )
      case 4:
        return (
          <article className="obs-card obs-panel" aria-labelledby="ch-title-4">
            <span className="obs-card-kicker">
              {lensMode === 'matrix' ? '04 · layers.0.input_layernorm.weight [1024]' : '04 · Balance & Memory Highway'}
            </span>
            <h2 id="ch-title-4">Keep every signal <em className="obs-italic">balanced.</em></h2>
            <p>
              Before each step, an amber volume leveler (<strong>RMSNorm</strong>) calms wild number spikes, while a clean cyan bypass lane carries an untouched copy right past so earlier context is never lost.
            </p>
            <div className="obs-mini-viz" aria-label="Scroll-synced RMSNorm leveling indicator">
              <div className="obs-mini-head">
                <span>Signal balance</span>
                <span>RMS: {(1 + (1 - normLocal) * 2.1).toFixed(2)} → 1.00</span>
              </div>
              <div className="obs-norm-eq">
                {[0.95, 0.24, 1.0, 0.30, 0.86, 0.18, 0.78, 0.42].map((spiky, i) => {
                  const h = spiky + (0.52 - spiky) * normLocal
                  return (
                    <span
                      key={i}
                      style={{
                        height: `${Math.round(h * 100)}%`,
                        background: normLocal > 0.6 ? 'var(--tensor-act)' : 'var(--tensor-agg)',
                      }}
                    />
                  )
                })}
              </div>
            </div>
          </article>
        )
      case 5:
        return (
          <article className="obs-card obs-card-wide obs-panel" aria-labelledby="ch-title-5">
            <span className="obs-card-kicker">
              {lensMode === 'matrix' ? '05 · GQA 16Q:8KV · QK-Norm · RoPE θ=1M' : '05 · How Words Compare Notes'}
            </span>
            <h2 id="ch-title-5">Every word looks back—<em className="obs-italic">never ahead.</em></h2>
            <p>
              Inside attention, each token asks a <strong>Query</strong>, advertises a <strong>Key</strong>, and passes a <strong>Value</strong>—rotated by amber position rings (<strong>RoPE</strong>). Switch the mask wall to update the 3D blocks live.
            </p>

            <div className="obs-seg" role="tablist" aria-label="Attention mask mode">
              {(['causal', 'bidirectional', 'sliding'] as MaskMode[]).map(m => (
                <button key={m} type="button" role="tab" aria-selected={maskMode === m} className={maskMode === m ? 'is-active' : ''} onClick={() => setMaskMode(m)}>
                  {m === 'causal' ? 'Causal' : m === 'bidirectional' ? 'Bidirectional' : 'Sliding (w=3)'}
                </button>
              ))}
            </div>

            <div className="obs-curiosity-row">
              <button type="button" className="obs-quick-chip" onClick={() => { setMaskMode('causal'); setActiveQueryIdx(4) }}>
                Follow &ldquo;is&rdquo; →
              </button>
              <button type="button" className="obs-quick-chip" onClick={() => setActiveQueryIdx(5)}>
                Why is &ldquo;Paris&rdquo; {isParisBlocked ? 'blocked?' : 'unlocked?'} →
              </button>
            </div>

            <div className="obs-attn-matrix" role="grid" aria-label="Interactive attention score matrix">
              <div className="obs-attn-row obs-attn-head" role="row">
                <span role="columnheader" />
                {MATRIX_TOKENS.map(tok => (
                  <span key={`col-${tok}`} role="columnheader" className="obs-attn-axis">{tok}</span>
                ))}
              </div>
              {act4Matrix.map((rowData, r) => (
                <div key={`row-${MATRIX_TOKENS[r]}`} className="obs-attn-row" role="row">
                  <button
                    type="button"
                    role="rowheader"
                    className={`obs-attn-row-lbl${r === activeQueryIdx ? ' is-active' : ''}`}
                    onClick={() => setActiveQueryIdx(r)}
                  >
                    {MATRIX_TOKENS[r]}
                  </button>
                  {rowData.percents.map((pct, c) => {
                    const isRow = r === activeQueryIdx
                    const isMasked = pct === null
                    const alpha = isMasked ? 0 : Math.min(0.92, 0.16 + (rowData.weights[c] ?? 0) * 1.35)
                    return (
                      <button
                        key={`cell-${r}-${c}`}
                        type="button"
                        role="gridcell"
                        className={`obs-attn-cell${isMasked ? ' is-masked' : ''}${isRow ? ' is-row' : ''}`}
                        style={isMasked ? undefined : { backgroundColor: `color-mix(in srgb, var(--tensor-adapter) ${Math.round(alpha * 100)}%, transparent)` }}
                        onClick={() => setActiveQueryIdx(r)}
                        aria-label={isMasked ? `${MATRIX_TOKENS[r]} cannot attend to ${MATRIX_TOKENS[c]}` : `${MATRIX_TOKENS[r]} to ${MATRIX_TOKENS[c]} ${pct}%`}
                      >
                        {isMasked ? '—' : `${pct}%`}
                      </button>
                    )
                  })}
                </div>
              ))}
            </div>

            <div className="obs-attn-chips">
              {act4Row.percents.map((pct, k) =>
                pct !== null ? (
                  <span key={MATRIX_TOKENS[k]} className="obs-role-badge is-act">
                    {MATRIX_TOKENS[k]} {pct}%
                  </span>
                ) : null,
              )}
              {isParisBlocked && (
                <span className="obs-role-badge is-agg">Paris masked</span>
              )}
            </div>
          </article>
        )
      case 6:
        return (
          <article className="obs-card obs-panel" aria-labelledby="ch-title-6">
            <span className="obs-card-kicker">
              {lensMode === 'matrix' ? '06 · layers[0..27].mlp · SwiGLU 3×' : '06 · Thinking Room & All 28 Layers'}
            </span>
            <h2 id="ch-title-6">Think wide—then repeat <em className="obs-italic">28 times.</em></h2>
            <p>
              After comparing words, each layer expands every token <strong>3× wider</strong> to process facts (or routes it to specialist experts in MoE models). Then the whole cycle repeats across all 28 floors.
            </p>
            <div className="obs-seg" role="tablist" aria-label="FFN architecture mode">
              <button type="button" role="tab" aria-selected={ffnMode === 'dense'} className={ffnMode === 'dense' ? 'is-active' : ''} onClick={() => setFfnMode('dense')}>
                Dense FFN (Qwen3)
              </button>
              <button type="button" role="tab" aria-selected={ffnMode === 'moe'} className={ffnMode === 'moe' ? 'is-active' : ''} onClick={() => setFfnMode('moe')}>
                Sparse MoE (DeepSeek)
              </button>
            </div>
            {ffnMode === 'moe' && (
              <div className="obs-curiosity-row" role="group" aria-label="Route token to MoE specialists">
                {(['France', 'capital', 'is'] as const).map((tok, ti) => (
                  <button
                    key={tok}
                    type="button"
                    className={`obs-quick-chip${moeTokenIdx === ti ? ' is-active' : ''}`}
                    onClick={() => setMoeTokenIdx(ti as 0 | 1 | 2)}
                  >
                    Route &ldquo;{tok}&rdquo;
                  </button>
                ))}
              </div>
            )}
            <div className="obs-family-grid" role="tablist" aria-label="Switch live 3D architecture family">
              {FAMILY_MORPH_ITEMS.map(item => (
                <button
                  key={item.id}
                  type="button"
                  role="tab"
                  aria-selected={familyMorph === item.id}
                  className={`obs-family-btn${familyMorph === item.id ? ' is-active' : ''}`}
                  onClick={() => setFamilyMorph(item.id)}
                >
                  {item.label}
                </button>
              ))}
            </div>
            <div className="obs-mini-viz" aria-label="28-layer scroll cascade progress">
              <div className="obs-mini-head">
                <span>Layer wave · {ffnMode === 'moe' ? 'MoE routed' : `SiLU x = ${(-2.5 + ffnLocal * 5.0).toFixed(1)}`}</span>
                <span>L{String(activeCascadeLayer).padStart(2, '0')} / L27</span>
              </div>
              <div className="obs-layer-strip">
                {Array.from({ length: 28 }, (_, li) => (
                  <span
                    key={li}
                    className={li === activeCascadeLayer ? 'is-active' : li < activeCascadeLayer ? 'is-done' : ''}
                  />
                ))}
              </div>
            </div>
          </article>
        )
      case 7:
        return (
          <article className="obs-card obs-panel" aria-labelledby="ch-title-7">
            <span className="obs-card-kicker">
              {lensMode === 'matrix' ? '07 · lm_head.weight (tied W_E) · [151936]' : '07 · The Next-Word Guess'}
            </span>
            <h2 id="ch-title-7">151,936 candidates. <em className="obs-italic">One winner.</em></h2>
            <p>
              At the end of layer 28, the model scores every word in its dictionary. Drag <strong>Temperature</strong> low for safe top picks, or high to spread odds across creative surprises.
            </p>
            <div className="obs-temp-row">
              <label htmlFor="obs-temp-slider">Temperature / Creativity <code>T = {temperature.toFixed(2)}</code></label>
              <input
                id="obs-temp-slider"
                type="range"
                min="0.2"
                max="2.0"
                step="0.05"
                value={temperature}
                onChange={e => setTemperature(parseFloat(e.target.value))}
              />
            </div>
            <div className="obs-logit-bars" role="list" aria-label="Illustrative next-token probabilities">
              {liveSoftmax.map(item => (
                <div key={item.token} className="obs-logit-row" role="listitem">
                  <span className="obs-logit-tok">{item.token}</span>
                  <div className="obs-logit-track">
                    <div className={`obs-logit-fill is-${item.role}`} style={{ width: `${item.pct}%` }} />
                  </div>
                  <code>{item.pct.toFixed(1)}%</code>
                </div>
              ))}
            </div>
          </article>
        )
      default:
        return null
    }
  }

  return (
    <main
      id="main-content"
      ref={rootRef}
      className={`obs-home${isDraggingFile ? ' is-file-drag' : ''}`}
      onDragOver={e => {
        e.preventDefault()
        if (!isDraggingFile) setIsDraggingFile(true)
      }}
      onDragLeave={e => {
        if (e.currentTarget.contains(e.relatedTarget as Node)) return
        setIsDraggingFile(false)
      }}
      onDrop={e => {
        e.preventDefault()
        setIsDraggingFile(false)
        void handleLocalDropOrPick(e.dataTransfer.files, true)
      }}
    >
      {/* Top 2px tungsten scroll-progress hairline */}
      <div
        className="obs-progress-hairline"
        style={{ transform: `scaleX(${Math.max(0.004, progress)})` }}
        aria-hidden="true"
      />

      {/* PINNED FULL-VIEWPORT LIVE 3D TENSOR ATLAS ENGINE */}
      <div className="obs-sticky-stage" aria-hidden="true">
        <Suspense fallback={<div className="obs-stage-loading" />}>
          <AtlasObservatoryCanvas progressRef={progressRef} state={observatoryState} />
        </Suspense>
        <div className="obs-film-grain" />
      </div>

      {/* RIGHT-SIDE CHAPTER SCRUBBER RAIL (00–08 + ↑/↓ arrows) */}
      <aside className="obs-chapter-rail" aria-label="Chapter navigation">
        <button
          type="button"
          className="obs-rail-arrow"
          aria-label="Previous chapter"
          disabled={activeActIdx <= 0}
          onClick={() => jumpToAct(activeActIdx - 1)}
        >
          ↑
        </button>
        <div className="obs-rail-dots">
          {OBSERVATORY_ACTS.map(act => (
            <button
              key={act.id}
              type="button"
              className={`obs-rail-dot${activeActIdx === act.index ? ' is-active' : ''}`}
              aria-label={`Jump to chapter ${act.num}: ${act.shortLabel}`}
              aria-current={activeActIdx === act.index ? 'step' : undefined}
              title={`${act.num} · ${act.shortLabel}`}
              onClick={() => jumpToAct(act.index)}
            >
              <span className="obs-rail-num">{act.num}</span>
              <span className="obs-rail-pip" />
            </button>
          ))}
        </div>
        <button
          type="button"
          className="obs-rail-arrow"
          aria-label="Next chapter"
          disabled={activeActIdx >= OBSERVATORY_ACTS.length - 1}
          onClick={() => jumpToAct(activeActIdx + 1)}
        >
          ↓
        </button>
      </aside>

      {/* BOTTOM-RIGHT COMPACT TELEMETRY HUD + Simple ↔ Specs TOGGLE */}
      <aside
        className={`obs-telemetry-hud${launchVisible || activeActIdx === 8 ? ' is-hidden' : ''}`}
        aria-label="Active tensor telemetry"
      >
        <div className="obs-hud-head">
          <button
            type="button"
            className="obs-hud-toggle"
            aria-expanded={hudOpen}
            onClick={() => setHudOpen(o => !o)}
          >
            <span className={`obs-role-pip is-${activeAct.role}`} aria-hidden="true" />
            <span className="obs-hud-lines">
              <strong>{lensMode === 'matrix' ? activeAct.matrixKey : activeAct.humanName}</strong>
              <small>
                {lensMode === 'matrix'
                  ? `${activeAct.dtype} · ${activeAct.shape}`
                  : activeAct.humanHint}
              </small>
            </span>
          </button>
          <button
            type="button"
            className={`obs-lens-btn${lensMode === 'matrix' ? ' is-matrix' : ''}`}
            aria-pressed={lensMode === 'matrix'}
            onClick={() => setLensMode(m => (m === 'human' ? 'matrix' : 'human'))}
          >
            {lensMode === 'matrix' ? 'Specs' : 'Simple'}
          </button>
        </div>
        {hudOpen && (
          <div className="obs-hud-detail">
            <code>{activeAct.equation}</code>
            <p>{activeAct.specs}</p>
            <span className="obs-hud-honest">cell texture: illustrative · tensor shapes: verified</span>
          </div>
        )}
      </aside>

      {/* PINNED SAFE VIEWPORT ZONE FOR CHAPTERS 1–7 (ZERO navbar clipping!) */}
      <div className={`obs-pinned-cards${showPinnedCard ? ' is-visible' : ''}`}>
        <div className="obs-pinned-slot">
          <AnimatePresence mode="wait" initial={false}>
            {showPinnedCard && (
              <motion.div
                key={`pinned-act-${activeActIdx}`}
                className="obs-pinned-card-wrap"
                initial={{ opacity: 0, y: reducedMotion ? 0 : 12 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: reducedMotion ? 0 : -10 }}
                transition={{ duration: reducedMotion ? 0 : 0.22, ease: [0.22, 1, 0.36, 1] }}
              >
                {renderPinnedChapterCard()}
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      </div>

      {/* Full-hero drag-and-drop overlay */}
      {isDraggingFile && (
        <div className="obs-drop-veil" role="status">
          <div className="obs-drop-card">
            <UploadIcon size={24} />
            <strong>Drop `.safetensors` (+ optional `config.json`)</strong>
            <span>Reads only the 8-byte header prefix locally. Zero upload.</span>
          </div>
        </div>
      )}

      {/* Hidden local file input shared by Hero & Launchpad */}
      <input
        ref={localFileRef}
        type="file"
        accept=".safetensors,.json"
        multiple
        hidden
        onChange={e => {
          void handleLocalDropOrPick(e.target.files, false)
          e.target.value = ''
        }}
      />

      {/* =================================================================
          SCROLLING TRACK: Hero + 7 scroll spacer anchors + Ch 8 Launchpad
          ================================================================= */}
      <div className="obs-acts-track">
        {/* ACT 0 — HERO */}
        <section
          id="act-hero"
          ref={el => {
            actRefs.current[0] = el
          }}
          className="obs-act obs-act-hero"
        >
          <div className="obs-hero-col">
            <h1 className="obs-display-h1">
              What lives inside an <em className="obs-italic">AI model?</em>
            </h1>
            <p className="obs-hero-copy">
              Scroll straight inside a live 3D map of <strong>Qwen3-0.6B</strong>—or paste any Hugging Face model to inspect its real layers.
            </p>

            {/* Front-Door Search & Explore */}
            <form ref={searchFormRef} className="obs-search-form" onSubmit={submitSearch} role="search">
              <div className="obs-search-wrap">
                <SearchIcon size={15} className="obs-search-icon" />
                <input
                  role="combobox"
                  aria-label="Model search"
                  aria-expanded={showSug && sug.length > 0}
                  aria-autocomplete="list"
                  aria-controls="obs-model-suggestions"
                  aria-activedescendant={showSug && idx >= 0 && sug[idx] ? `obs-sug-${idx}` : undefined}
                  placeholder="org/model or HF URL…"
                  value={q}
                  onChange={e => {
                    setQ(e.target.value)
                    setIdx(-1)
                    setErr('')
                  }}
                  onFocus={() => {
                    if (sug.length > 0) setShowSug(true)
                  }}
                  onKeyDown={e => {
                    if (e.key === 'ArrowDown' && sug.length > 0) {
                      e.preventDefault()
                      setShowSug(true)
                      setIdx(Math.min(idx + 1, sug.length - 1))
                    } else if (e.key === 'ArrowUp') {
                      e.preventDefault()
                      setIdx(Math.max(idx - 1, -1))
                    } else if (e.key === 'Escape') {
                      setShowSug(false)
                      setIdx(-1)
                    }
                  }}
                />
                {q && (
                  <button
                    type="button"
                    className="obs-search-clear"
                    aria-label="Clear search input"
                    onClick={() => {
                      setQ('')
                      setSug([])
                      setShowSug(false)
                      setIdx(-1)
                    }}
                  >
                    <CloseIcon size={13} />
                  </button>
                )}
              </div>
              <button type="submit" className="obs-btn-cta">
                {loading ? 'Searching…' : 'Explore →'}
              </button>
              {showSug && sug.length > 0 && (
                <ul id="obs-model-suggestions" className="sug obs-sug-list" role="listbox" aria-label="Model suggestions">
                  {sug.map((s, i) => (
                    <li
                      key={s.id}
                      id={`obs-sug-${i}`}
                      role="option"
                      aria-selected={i === idx}
                      className={i === idx ? 'is-sel' : ''}
                      onMouseDown={() => onSelect(s.id)}
                    >
                      <strong>{s.id}</strong>
                      <small>{s.author || ''}{s.pipeline_tag ? ` · ${s.pipeline_tag}` : ''}</small>
                    </li>
                  ))}
                </ul>
              )}
            </form>

            <div className="obs-hero-actions">
              <button type="button" className="obs-btn-bone" onClick={() => localFileRef.current?.click()}>
                <UploadIcon size={14} /> Inspect local .safetensors
              </button>
              <button type="button" className="obs-btn-ghost" onClick={onOpenGallery}>
                Browse {GALLERY_MODELS.length} models
              </button>
            </div>

            <div className="obs-quick-row" aria-label="Quick-start models">
              {HERO_QUICK_PICKS.map(pick => (
                <button
                  key={pick.id}
                  type="button"
                  className="obs-quick-chip"
                  onClick={() => onSelect(pick.id, 'preset' in pick ? { preset: pick.preset } : undefined)}
                >
                  {pick.label}
                </button>
              ))}
            </div>

            {err && <p className="obs-error" role="alert">{err}</p>}

            {localPreview && (
              <div className="obs-local-preview obs-panel">
                <div className="obs-local-preview-head">
                  <span className="obs-role-pip is-act" />
                  <strong>{localPreview.fileName}</strong>
                  <button type="button" aria-label="Dismiss preview" onClick={() => { setLocalPreview(null); setPendingFiles(null) }}>
                    <CloseIcon size={13} />
                  </button>
                </div>
                <p className="obs-local-meta">
                  Header {fmtBytes(localPreview.headerBytes)} / {fmtBytes(localPreview.fileBytes)} · {localPreview.tensorCount} tensors · {localPreview.dtypes.join(', ')}
                </p>
                <div className="obs-local-keys">
                  {localPreview.topKeys.map(tk => (
                    <div key={tk.name} className="obs-local-key-row">
                      <code>{tk.name}</code>
                      <span>{tk.dtype} [{tk.shape.join(', ')}]</span>
                    </div>
                  ))}
                </div>
                <button type="button" className="obs-btn-cta" onClick={() => void launchPendingLocal()}>
                  Open in Studio →
                </button>
              </div>
            )}

            <button type="button" className="obs-scroll-prompt" onClick={() => jumpToAct(1)}>
              Scroll to explore <span aria-hidden="true">↓</span>
            </button>
          </div>
        </section>

        {/* Scroll Anchor Spacers for Chapters 1–7 (cards stay safely pinned inside viewport!) */}
        <section id="act-numbers" ref={el => { actRefs.current[1] = el }} className="obs-act-spacer" aria-label="Chapter 1: Just Numbers" />
        <section id="act-matrix" ref={el => { actRefs.current[2] = el }} className="obs-act-spacer" aria-label="Chapter 2: Matrix Math" />
        <section id="act-embed" ref={el => { actRefs.current[3] = el }} className="obs-act-spacer" aria-label="Chapter 3: Word Coordinates" />
        <section id="act-norm" ref={el => { actRefs.current[4] = el }} className="obs-act-spacer" aria-label="Chapter 4: Balance and Skip Highway" />
        <section id="act-attn" ref={el => { actRefs.current[5] = el }} className="obs-act-spacer obs-act-spacer-tall" aria-label="Chapter 5: Q, K, V and Attention Mask" />
        <section id="act-ffn" ref={el => { actRefs.current[6] = el }} className="obs-act-spacer obs-act-spacer-tall" aria-label="Chapter 6: Thinking Room and 28 Layers" />
        <section id="act-logits" ref={el => { actRefs.current[7] = el }} className="obs-act-spacer" aria-label="Chapter 7: Next-Word Guess" />

        {/* CHAPTER 8 — SKEMORA REVEAL + BALANCED 18-CARD LAUNCHPAD */}
        <section id="act-launch" ref={el => { actRefs.current[8] = el }} className="obs-launchpad">
          <div className="obs-launchpad-inner">
            <div className="obs-reveal-grid">
              <div>
                <span className="obs-card-kicker">08 · Real Files, Zero Backend</span>
                <h2 className="obs-display-h2">Every block you flew through <em className="obs-italic">is real.</em></h2>
                <p className="obs-launch-sub">
                  Skemora reads only the tiny <code>18 KB</code> SafeTensors header prefix in your browser—mapping real shapes without downloading gigabytes of weights.
                </p>
                <div className="obs-launch-ctas" style={{ marginTop: 18 }}>
                  <button type="button" className="obs-btn-cta" onClick={() => onSelect('Qwen/Qwen3-0.6B', { view: '3d', preset: 3 })}>
                    Open Qwen3-0.6B in 3D Atlas →
                  </button>
                  <button type="button" className="obs-btn-bone" onClick={() => onSelect('Qwen/Qwen3-0.6B', { view: '2d', preset: 3 })}>
                    Open 2D Vector Graph →
                  </button>
                  <button type="button" className="obs-btn-ghost" onClick={() => localFileRef.current?.click()}>
                    <UploadIcon size={14} /> Drop .safetensors
                  </button>
                </div>
              </div>

              <div className="obs-reveal-probe obs-panel">
                <div className="obs-seg" role="tablist" aria-label="Header probe mode">
                  {(['range', 'index', 'config'] as ProbeTab[]).map(t => (
                    <button key={t} type="button" role="tab" aria-selected={probeTab === t} className={probeTab === t ? 'is-active' : ''} onClick={() => setProbeTab(t)}>
                      {t === 'range' ? 'Range slice' : t === 'index' ? 'index.json' : 'config.json'}
                    </button>
                  ))}
                </div>
                <div className="obs-probe-box">
                  <div className="obs-probe-head">
                    <small>{PROBE_TAB_DATA[probeTab].badge}</small>
                    <code>{PROBE_TAB_DATA[probeTab].headerBytes}</code>
                  </div>
                  {PROBE_TAB_DATA[probeTab].rows.map(r => (
                    <div key={r.key} className="obs-probe-row">
                      <code>{r.key}</code>
                      <span className={`obs-role-badge is-${r.role}`}>{r.dtype} {r.shape}</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            <div className="obs-launch-toolbar">
              <div className="obs-seg" role="tablist" aria-label="Filter curated models by modality">
                {([
                  ['all', 'All'],
                  ['llm', 'LLMs'],
                  ['vision', 'Vision'],
                  ['vlm', 'VLMs'],
                ] as const).map(([key, label]) => (
                  <button key={key} type="button" role="tab" aria-selected={categoryFilter === key} className={categoryFilter === key ? 'is-active' : ''} onClick={() => setCategoryFilter(key)}>
                    {label}
                  </button>
                ))}
              </div>
              <button type="button" className="obs-btn-ghost" onClick={onOpenGallery}>
                Full gallery ({GALLERY_MODELS.length}) →
              </button>
            </div>

            <div className="checkpoint-index-grid obs-launch-grid">
              {visibleExamples.map(x => (
                <button
                  key={x.id}
                  type="button"
                  className="example-chip obs-launch-card"
                  onClick={() => onSelect(x.id)}
                >
                  <div className="obs-launch-card-top">
                    <span className={`obs-role-pip is-${x.category === 'vision' ? 'vision' : x.category === 'vlm' ? 'adapter' : 'weight'}`} aria-hidden="true" />
                    <span className="obs-launch-tag">{x.tag}</span>
                    <ArrowRightIcon size={13} className="obs-launch-arrow" />
                  </div>
                  <strong>{x.label}</strong>
                  <code>{x.id}</code>
                </button>
              ))}
            </div>
          </div>

          <footer className="obs-footer">
            <div className="obs-footer-inner">
              <div>
                <span className="obs-footer-brand">Skemora</span>
                <p>Open-source neural architecture explorer running directly in your browser.</p>
              </div>
              <nav aria-label="Footer navigation" className="obs-footer-links">
                <button type="button" onClick={onOpenGallery}>Model gallery</button>
                <a href="https://github.com/kaushikharsh99/skemora" target="_blank" rel="noreferrer">
                  GitHub <ExternalLinkIcon size={13} />
                </a>
              </nav>
            </div>
          </footer>
        </section>
      </div>
    </main>
  )
}
