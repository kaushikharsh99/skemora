import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import gsap from 'gsap'
import { ScrollTrigger } from 'gsap/ScrollTrigger'
import Lenis from 'lenis'
import { motion } from 'framer-motion'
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
  computeSoftmaxLogits,
  isMaskAllowed,
  MATRIX_TOKENS,
  OBSERVATORY_ACTS,
  PROBE_TAB_DATA,
  PROMPT_TOKENS,
  tokenFingerprint,
  type FamilyMorph,
  type FfnMode,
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
  { id: 'llm', label: 'LLM · Qwen3', note: '28 stacked GQA + SwiGLU decoder blocks', targetId: 'Qwen/Qwen3-0.6B' },
  { id: 'moe', label: 'MoE · DeepSeek-V2', note: 'MLA latent attention + 64 routed + 2 shared experts', targetId: 'deepseek-ai/DeepSeek-V2-Lite' },
  { id: 'vision', label: 'Vision · ViT-Base', note: '12-layer bidirectional patch encoder', targetId: 'google/vit-base-patch16-224' },
  { id: 'vlm', label: 'VLM · Qwen2.5-VL', note: 'Vision tower bridged via spatial merger to LLM', targetId: 'Qwen/Qwen2.5-VL-7B-Instruct' },
]

function fmtBytes(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)} GB`
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)} MB`
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)} KB`
  return `${n} B`
}

/**
 * Pure-code 8-Act Homepage powered directly by Skemora's REAL Centralized 3D Tensor Atlas Engine.
 * Focused strictly on the picture-accurate live 3D architecture — zero clutter panels.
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
  const [probeTab, setProbeTab] = useState<ProbeTab>('range')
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
    }

    let lenis: Lenis | null = null
    let tickerFn: ((t: number) => void) | null = null

    if (!reducedMotion && typeof window.requestAnimationFrame === 'function') {
      try {
        lenis = new Lenis({
          duration: 1.05,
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
      scrub: reducedMotion ? false : 0.75,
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

  const jumpToAct = (actIndex: number) => {
    const el = actRefs.current[actIndex]
    if (el && typeof el.scrollIntoView === 'function') {
      el.scrollIntoView({ behavior: reducedMotion ? 'auto' : 'smooth', block: 'center' })
    }
  }

  const act4Row = useMemo(
    () => computeAct4RowPercents(activeQueryIdx, maskMode),
    [activeQueryIdx, maskMode],
  )
  const act4Matrix = useMemo(
    () => ACT4_RAW_AFFINITY.map((_, r) => computeAct4RowPercents(r, maskMode)),
    [maskMode],
  )

  const visibleExamples = useMemo(() => {
    if (categoryFilter === 'all') return EXAMPLES
    return EXAMPLES.filter(x => x.category === categoryFilter)
  }, [categoryFilter])

  const observatoryState: ObservatoryControlState = useMemo(
    () => ({
      theme,
      lensMode: 'human',
      probeTab,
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
      probeTab,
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

  const embedLocal = Math.max(0, Math.min(1, (progress - 0.22) / 0.13))
  const normLocal = Math.max(0, Math.min(1, (progress - 0.35) / 0.11))
  const ffnLocal = Math.max(0, Math.min(1, (progress - 0.64) / 0.12))
  const depthLocal = Math.max(0, Math.min(1, (progress - 0.76) / 0.11))
  const activeEmbedIdx = hoveredTokenIdx !== null ? hoveredTokenIdx : Math.min(4, Math.floor(embedLocal * 5))
  const embedBars = useMemo(() => tokenFingerprint(activeEmbedIdx), [activeEmbedIdx])
  const liveSoftmax = useMemo(() => computeSoftmaxLogits(temperature), [temperature])
  const activeCascadeLayer = Math.min(27, Math.floor(depthLocal * 27.99))

  const isParisBlocked = !isMaskAllowed(activeQueryIdx, 5, maskMode)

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

      {/* PINNED FULL-VIEWPORT REAL CENTRALIZED 3D TENSOR ATLAS ENGINE */}
      <div className="obs-sticky-stage" aria-hidden="true">
        <Suspense fallback={<div className="obs-stage-loading" />}>
          <AtlasObservatoryCanvas progressRef={progressRef} state={observatoryState} />
        </Suspense>
        <div className="obs-film-grain" />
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

      {/* Hidden local file input shared by Hero */}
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
          SCROLLING 8-ACT NARRATIVE TRACK (strict left lane, crisp copy)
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
              Scroll straight inside a live, picture-accurate 3D tensor atlas of <strong>Qwen3-0.6B</strong>—or paste any Hugging Face model to map its weights.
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

        {/* ACT 1 — OPENING THE VAULT */}
        <section id="act-vault" ref={el => { actRefs.current[1] = el }} className="obs-act">
          <motion.article className="obs-card obs-panel" initial={{ opacity: 0.72, y: 12 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ amount: 0.35 }} transition={{ duration: 0.35 }}>
            <span className="obs-card-kicker">01 · SafeTensors Header</span>
            <h2>Peek inside <em className="obs-italic">without downloading.</em></h2>
            <p>
              Every <code>.safetensors</code> file opens with an 8-byte length prefix and JSON table of contents. We fetch only that tiny header to map exact shapes immediately.
            </p>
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
          </motion.article>
        </section>

        {/* ACT 2 — WORDS BECOME COORDINATES */}
        <section id="act-embed" ref={el => { actRefs.current[2] = el }} className="obs-act">
          <motion.article className="obs-card obs-panel" initial={{ opacity: 0.72, y: 12 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ amount: 0.35 }} transition={{ duration: 0.35 }}>
            <span className="obs-card-kicker">02 · Token Embeddings</span>
            <h2>AI reads <em className="obs-italic">coordinates.</em></h2>
            <p>
              <strong>&ldquo;The capital of France is&rdquo;</strong> splits into five token IDs. Each ID pulls a 1,024-number row from <code>W_E [151,936 × 1,024]</code> onto the residual stream.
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
          </motion.article>
        </section>

        {/* ACT 3 — BALANCE & SKIP RAIL */}
        <section id="act-norm" ref={el => { actRefs.current[3] = el }} className="obs-act">
          <motion.article className="obs-card obs-panel" initial={{ opacity: 0.72, y: 12 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ amount: 0.35 }} transition={{ duration: 0.35 }}>
            <span className="obs-card-kicker">03 · RMSNorm &amp; Skip Stream</span>
            <h2>Keep every signal <em className="obs-italic">balanced.</em></h2>
            <p>
              <code>input_layernorm</code> rescales each token vector before attention while the cyan residual stream carries an untouched copy right past the layer.
            </p>
            <div className="obs-mini-viz" aria-label="Scroll-synced RMSNorm leveling indicator">
              <div className="obs-mini-head">
                <span>Channel magnitudes</span>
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
          </motion.article>
        </section>

        {/* ACT 4 — ATTENTION & INTEGRATED MASK */}
        <section id="act-attn" ref={el => { actRefs.current[4] = el }} className="obs-act obs-act-tall">
          <motion.article className="obs-card obs-card-wide obs-panel" initial={{ opacity: 0.72, y: 12 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ amount: 0.25 }} transition={{ duration: 0.35 }}>
            <span className="obs-card-kicker">04 · GQA 16Q:8KV · QK-Norm · RoPE</span>
            <h2>Every word looks back—<em className="obs-italic">never ahead.</em></h2>
            <p>
              Tokens project into 16 <strong>Query</strong> heads sharing 8 <strong>Key/Value</strong> groups, rotated by <strong>RoPE</strong> rings. Toggle the mask below to update the live 3D attention matrices.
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

            <div className="obs-mini-viz" aria-label="RoPE frequency spectrum">
              <div className="obs-mini-head">
                <span>RoPE frequencies (θ = 1,000,000)</span>
                <span>low → high</span>
              </div>
              <svg viewBox="0 0 240 28" className="obs-rope-svg" aria-hidden="true">
                <path
                  d="M0 14 Q 30 2, 60 14 T 120 14 T 180 14 T 240 14"
                  fill="none"
                  stroke="var(--tensor-act)"
                  strokeWidth="1.5"
                  opacity="0.7"
                />
                <path
                  d="M0 14 Q 10 3, 20 14 T 40 14 T 60 14 T 80 14 T 100 14 T 120 14 T 140 14 T 160 14 T 180 14 T 200 14 T 220 14 T 240 14"
                  fill="none"
                  stroke="var(--tensor-agg)"
                  strokeWidth="1.5"
                />
              </svg>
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
          </motion.article>
        </section>

        {/* ACT 5 — SWIGLU & REAL DEEPSEEK MOE */}
        <section id="act-ffn" ref={el => { actRefs.current[5] = el }} className="obs-act">
          <motion.article className="obs-card obs-panel" initial={{ opacity: 0.72, y: 12 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ amount: 0.35 }} transition={{ duration: 0.35 }}>
            <span className="obs-card-kicker">05 · Feed-Forward &amp; Experts</span>
            <h2>Think wide—<em className="obs-italic">or route to a specialist.</em></h2>
            <p>
              SwiGLU expands each token <strong>3× wider</strong> (<code>1,024 → 3,072 → 1,024</code>). Switch below to swap the live 3D model to <strong>DeepSeek-V2-Lite</strong> with 64 routed MoE experts.
            </p>
            <div className="obs-seg" role="tablist" aria-label="FFN architecture mode">
              <button type="button" role="tab" aria-selected={ffnMode === 'dense'} className={ffnMode === 'dense' ? 'is-active' : ''} onClick={() => setFfnMode('dense')}>
                Dense FFN (Qwen3-0.6B)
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
            <div className="obs-mini-viz" aria-label="SiLU gating curve">
              <div className="obs-mini-head">
                <span>SiLU gate: x · σ(x)</span>
                <span>x = {(-2.5 + ffnLocal * 5.0).toFixed(1)}</span>
              </div>
              <svg viewBox="0 0 200 44" className="obs-rope-svg" aria-hidden="true">
                <line x1="0" y1="34" x2="200" y2="34" stroke="var(--border-strong)" strokeWidth="1" />
                <line x1="100" y1="4" x2="100" y2="42" stroke="var(--border-subtle)" strokeWidth="1" />
                <path
                  d="M4 34 C 38 35, 68 38, 100 34 C 132 29, 160 18, 196 5"
                  fill="none"
                  stroke="var(--tensor-adapter)"
                  strokeWidth="2"
                />
                <circle
                  cx={4 + ffnLocal * 192}
                  cy={34 - Math.pow(ffnLocal, 1.8) * 29}
                  r="4"
                  fill="var(--accent-tungsten)"
                />
              </svg>
            </div>
          </motion.article>
        </section>

        {/* ACT 6 — DEPTH & REAL LIVE ARCHITECTURE SWITCHING */}
        <section id="act-depth" ref={el => { actRefs.current[6] = el }} className="obs-act">
          <motion.article className="obs-card obs-panel" initial={{ opacity: 0.72, y: 12 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ amount: 0.35 }} transition={{ duration: 0.35 }}>
            <span className="obs-card-kicker">06 · Full Stack &amp; Families</span>
            <h2>Repeat 28 times. <em className="obs-italic">Switch families live.</em></h2>
            <p>
              Pick any architecture below to rebuild the live 3D engine directly from its real Hugging Face configuration.
            </p>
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
                <span>Layer cascade</span>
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
          </motion.article>
        </section>

        {/* ACT 7 — ONE CLEAR WINNER */}
        <section id="act-logits" ref={el => { actRefs.current[7] = el }} className="obs-act">
          <motion.article className="obs-card obs-panel" initial={{ opacity: 0.72, y: 12 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ amount: 0.35 }} transition={{ duration: 0.35 }}>
            <span className="obs-card-kicker">07 · Tied LM Head</span>
            <h2>151,936 candidates. <em className="obs-italic">One winner.</em></h2>
            <p>
              The final vector multiplies against the tied <code>W_E</code> matrix to score every token in the vocabulary via Softmax.
            </p>
            <div className="obs-temp-row">
              <label htmlFor="obs-temp-slider">Temperature <code>T = {temperature.toFixed(2)}</code></label>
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
          </motion.article>
        </section>

        {/* ACT 8 — CLEAN 18-CARD LAUNCHPAD (NO STICKERS, NO FIELD NOTES, NO DESIGN SYSTEM) */}
        <section id="act-launch" ref={el => { actRefs.current[8] = el }} className="obs-launchpad">
          <div className="obs-launchpad-inner">
            <div className="obs-launch-head">
              <div>
                <h2 className="obs-display-h2">Inspect <em className="obs-italic">any real model.</em></h2>
              </div>
              <div className="obs-launch-ctas">
                <button type="button" className="obs-btn-cta" onClick={() => onSelect('Qwen/Qwen3-0.6B', { view: '3d', preset: 3 })}>
                  Open Qwen3-0.6B in 3D Atlas →
                </button>
                <button type="button" className="obs-btn-bone" onClick={() => onSelect('Qwen/Qwen3-0.6B', { view: '2d', preset: 3 })}>
                  Open 2D Vector Graph →
                </button>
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
