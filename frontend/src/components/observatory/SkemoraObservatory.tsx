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
import { TensorSticker, type StickerId } from '../TensorStickers'
import {
  ACT4_RAW_AFFINITY,
  ACT7_LOGITS,
  computeAct4RowPercents,
  getActiveAct,
  isMaskAllowed,
  MATRIX_TOKENS,
  OBSERVATORY_ACTS,
  PROBE_TAB_DATA,
  PROMPT_TOKENS,
  type FamilyMorph,
  type FfnMode,
  type LensMode,
  type MaskMode,
  type ObservatoryControlState,
  type ProbeTab,
} from './observatoryData'
import '../../styles/observatory.css'

const OpticalObservatoryCanvas = lazy(() => import('./OpticalObservatoryCanvas'))

gsap.registerPlugin(ScrollTrigger)

interface SkemoraObservatoryProps {
  onSelect: (id: string, opts?: { view?: '2d' | '3d'; preset?: 1 | 2 | 3 }) => void
  onOpenGallery: () => void
  onOpenTheme: () => void
  cleanModelId: (raw: string) => string | null
  isFullHfUrl: (raw: string) => boolean
}

const HERO_QUICK_PICKS = [
  { label: 'Qwen3 0.6B', id: 'Qwen/Qwen3-0.6B', preset: 3 as const },
  { label: 'DeepSeek-V3', id: 'deepseek-ai/DeepSeek-V3' },
  { label: 'Qwen2.5-VL', id: 'Qwen/Qwen2.5-VL-7B-Instruct', preset: 2 as const },
  { label: 'FLUX.1 Lite 8B', id: 'Freepik/flux.1-lite-8B-alpha' },
] as const

const FIELD_NOTE_STICKERS: StickerId[] = [
  'mascot_attn_head',
  'mascot_kv_cache',
  'mascot_rope_spin',
  'mascot_moe_boss',
  'mascot_swiglu_gate',
  'mascot_rmsnorm_zen',
]

const FAMILY_MORPH_ITEMS: Array<{ id: FamilyMorph; label: string; note: string; targetId: string }> = [
  { id: 'llm', label: 'LLM · Qwen3', note: '28 stacked GQA + SwiGLU decoder blocks', targetId: 'Qwen/Qwen3-0.6B' },
  { id: 'moe', label: 'MoE · DeepSeek-V3', note: 'MLA latent compression + 256 routed experts', targetId: 'deepseek-ai/DeepSeek-V3' },
  { id: 'vision', label: 'Vision · ViT-Base', note: '14×14 Spectral Violet bidirectional patch grid', targetId: 'google/vit-base-patch16-224' },
  { id: 'vlm', label: 'VLM · Qwen2.5-VL', note: 'Violet vision tower bridged via Signal Coral merger', targetId: 'Qwen/Qwen2.5-VL-7B-Instruct' },
]

function fmtBytes(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)} GB`
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)} MB`
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)} KB`
  return `${n} B`
}

/**
 * Pure-code 8-Act "Tungsten Optical Observatory" Homepage.
 * Driven by ONE unified Scene State Machine (`progressRef ∈ [0, 1]`),
 * scrubbed via GSAP ScrollTrigger + Lenis smooth scroll.
 */
export default function SkemoraObservatory({
  onSelect,
  onOpenGallery,
  onOpenTheme,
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
  const [lensMode, setLensMode] = useState<LensMode>('human')
  const [hudOpen, setHudOpen] = useState(false)
  const [probeTab, setProbeTab] = useState<ProbeTab>('range')
  const [hoveredTokenIdx, setHoveredTokenIdx] = useState<number | null>(null)
  const [maskMode, setMaskMode] = useState<MaskMode>('causal')
  const [activeQueryIdx, setActiveQueryIdx] = useState(4) // "is"
  const [ffnMode, setFfnMode] = useState<FfnMode>('dense')
  const [moeTokenIdx, setMoeTokenIdx] = useState<0 | 1 | 2>(0)
  const [familyMorph, setFamilyMorph] = useState<FamilyMorph>('llm')
  const [compareScale, setCompareScale] = useState(false)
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

  // Single DOM-anchored progress mapping + Lenis smooth scroll synced to gsap.ticker.
  // Anchors each OBSERVATORY_ACTS envelope directly to the actual DOM position of #act-hero .. #act-launch
  // so every card, rail dot, Telemetry HUD readout, and 3D camera beat stays 100% in sync at any viewport size.
  useEffect(() => {
    const el = rootRef.current
    if (!el || typeof window === 'undefined') return

    const computeDomProgress = (): number => {
      const vh = Math.max(1, window.innerHeight)
      const scrollY = window.scrollY || document.documentElement.scrollTop || 0
      const maxScroll = Math.max(1, document.documentElement.scrollHeight - vh)
      if (scrollY <= 2) return 0
      if (scrollY >= maxScroll - 2) return 1

      // Build anchor scrollY -> canonical act progress pairs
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

  const activeAct = useMemo(() => getActiveAct(progress), [progress])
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
      lensMode,
      probeTab,
      hoveredTokenIdx,
      maskMode,
      activeQueryIdx,
      ffnMode,
      moeTokenIdx,
      familyMorph,
      compareScale,
      localPreview,
      reducedMotion,
    }),
    [
      theme,
      lensMode,
      probeTab,
      hoveredTokenIdx,
      maskMode,
      activeQueryIdx,
      ffnMode,
      moeTokenIdx,
      familyMorph,
      compareScale,
      localPreview,
      reducedMotion,
    ],
  )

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

      {/* PINNED FULL-VIEWPORT 5-PLANE WEBGL2 OPTICAL OBSERVATORY */}
      <div className="obs-sticky-stage" aria-hidden="true">
        <Suspense fallback={<div className="obs-stage-loading" />}>
          <OpticalObservatoryCanvas progressRef={progressRef} state={observatoryState} />
        </Suspense>
        <div className="obs-film-grain" />
        {/* Quiet Zeiss-style optical framing reticles */}
        <div className="obs-reticle is-tl" />
        <div className="obs-reticle is-tr" />
        <div className="obs-reticle is-bl" />
        <div className="obs-reticle is-br" />
      </div>

      {/* Full-hero drag-and-drop overlay indicator */}
      {isDraggingFile && (
        <div className="obs-drop-veil" role="status">
          <div className="obs-drop-card">
            <UploadIcon size={24} />
            <strong>Drop `.safetensors` (+ optional `config.json`)</strong>
            <span>Reads only the 8-byte length prefix &amp; JSON header via File.slice(). Zero upload.</span>
          </div>
        </div>
      )}

      {/* Right-side vertical chapter scrubber rail (00 - 08 + Prev/Next) */}
      <nav className="obs-chapter-rail" aria-label="Observatory chapter navigation">
        <button
          type="button"
          className="obs-rail-arrow"
          aria-label="Previous act"
          disabled={activeAct.index === 0}
          onClick={() => jumpToAct(Math.max(0, activeAct.index - 1))}
        >
          ←
        </button>
        <div className="obs-rail-dots">
          {OBSERVATORY_ACTS.map(act => {
            const active = act.index === activeAct.index
            return (
              <button
                key={act.id}
                type="button"
                className={`obs-rail-dot${active ? ' is-active' : ''}`}
                aria-label={`Jump to Act ${act.num}: ${act.shortLabel}`}
                aria-current={active ? 'step' : undefined}
                onClick={() => jumpToAct(act.index)}
                title={`${act.num} · ${act.shortLabel}`}
              >
                <span className="obs-rail-num">{act.num}</span>
                <span className="obs-rail-pip" />
              </button>
            )
          })}
        </div>
        <button
          type="button"
          className="obs-rail-arrow"
          aria-label="Next act"
          disabled={activeAct.index >= OBSERVATORY_ACTS.length - 1}
          onClick={() => jumpToAct(Math.min(OBSERVATORY_ACTS.length - 1, activeAct.index + 1))}
        >
          →
        </button>
      </nav>

      {/* Bottom-right Live Tensor Telemetry HUD + Human ↔ Matrix Optical Lens Toggle */}
      <aside
        className={`obs-telemetry-hud is-${activeAct.role}${hudOpen ? ' is-expanded' : ''}${activeAct.index === 8 ? ' is-hidden' : ''}`}
        aria-label="Live tensor telemetry"
        aria-hidden={activeAct.index === 8}
      >
        <div className="obs-hud-head">
          <button
            type="button"
            className="obs-hud-toggle"
            aria-expanded={hudOpen}
            onClick={() => setHudOpen(v => !v)}
          >
            <span className={`obs-role-pip is-${activeAct.role}`} aria-hidden="true" />
            <span className="obs-hud-lines">
              <strong>
                {lensMode === 'human' ? activeAct.humanName : activeAct.matrixKey}
              </strong>
              <small>
                {activeAct.dtype} · {activeAct.shape}
              </small>
            </span>
          </button>
          <button
            type="button"
            className={`obs-lens-btn${lensMode === 'matrix' ? ' is-matrix' : ''}`}
            aria-label="Toggle Human intuition versus raw Matrix telemetry labels"
            aria-pressed={lensMode === 'matrix'}
            onClick={() => setLensMode(m => (m === 'human' ? 'matrix' : 'human'))}
          >
            {lensMode === 'human' ? 'Human' : 'Matrix'}
          </button>
        </div>
        {hudOpen && (
          <div className="obs-hud-detail">
            <code>{activeAct.equation}</code>
            <p>{activeAct.specs}</p>
            <small className="obs-hud-honest">cell texture: illustrative · tensor shapes: verified</small>
          </div>
        )}
      </aside>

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
          SCROLLING 8-ACT NARRATIVE TRACK (strictly left reading lane!)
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
            <p className="obs-eyebrow">
              SKEMORA · {GALLERY_MODELS.length} VERIFIED CHECKPOINTS · 18 FAMILIES · 268 SUBFAMILIES
            </p>
            <h1 className="obs-display-h1">
              What lives inside an <em className="obs-italic">AI model?</em>
            </h1>
            <p className="obs-hero-copy">
              Type five words, and half a billion frozen numbers wake up to guess the sixth. Scroll to fly straight inside—or paste any Hugging Face model to map its real weights.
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

            {/* Live Cyan Laser-Slice Preview Card on Local `.safetensors` Drop */}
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
                {Object.keys(localPreview.unverifiedMetadata).length > 0 && (
                  <small className="obs-local-warn">
                    __metadata__ creator labels shown as unverified strings ({Object.keys(localPreview.unverifiedMetadata).length} keys)
                  </small>
                )}
                <button type="button" className="obs-btn-cta" onClick={() => void launchPendingLocal()}>
                  Open in Studio →
                </button>
              </div>
            )}

            <button type="button" className="obs-scroll-prompt" onClick={() => jumpToAct(1)}>
              Scroll to open the file <span aria-hidden="true">↓</span>
            </button>
          </div>
        </section>

        {/* ACT 1 — OPENING THE VAULT */}
        <section id="act-vault" ref={el => { actRefs.current[1] = el }} className="obs-act">
          <motion.article className="obs-card obs-panel" initial={{ opacity: 0.72, y: 12 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ amount: 0.35 }} transition={{ duration: 0.35 }}>
            <span className="obs-card-kicker">01 · {lensMode === 'human' ? 'Opening the vault' : 'SafeTensors header'}</span>
            <h2>First, peek inside <em className="obs-italic">without downloading.</em></h2>
            <p>
              Real AI models weigh tens of gigabytes—naive loading can drag on for minutes. Fortunately, every <code>.safetensors</code> file begins with an 8-byte label announcing its table of contents. We fetch just that tiny header—about 18 kilobytes out of 14.2 gigabytes—and map every tensor shape in a blink. Zero weights downloaded. Zero code run.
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
            <span className="obs-card-kicker">02 · {lensMode === 'human' ? 'Words to coordinates' : 'W_E [151936, 1024]'}</span>
            <h2>AI doesn’t read words. <em className="obs-italic">It reads coordinates.</em></h2>
            <p>
              Inside the weights, there isn’t a single sentence or grammar rule. First, <strong>&ldquo;The capital of France is&rdquo;</strong> splits into five tokens, each stamped with an ID. Those five IDs dart into a massive 151,936-row dictionary and pull out a 1,024-number fingerprint for every word—plotting &ldquo;France&rdquo; right down the block from &ldquo;Europe&rdquo; and &ldquo;Paris.&rdquo;
            </p>
            <div className="obs-token-strip" role="group" aria-label="Hover or focus prompt tokens">
              {PROMPT_TOKENS.map((t, i) => (
                <button
                  key={t.text}
                  type="button"
                  className={`obs-token-chip${hoveredTokenIdx === i ? ' is-active' : ''}`}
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
            <small className="obs-micro-note">Illustrative subword IDs · Blue W_E slab shown with notched log-scale break</small>
          </motion.article>
        </section>

        {/* ACT 3 — BALANCE & THE MEMORY RAIL */}
        <section id="act-norm" ref={el => { actRefs.current[3] = el }} className="obs-act">
          <motion.article className="obs-card obs-panel" initial={{ opacity: 0.72, y: 12 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ amount: 0.35 }} transition={{ duration: 0.35 }}>
            <span className="obs-card-kicker">03 · {lensMode === 'human' ? 'Balance & skip rail' : 'input_layernorm [1024]'}</span>
            <h2>Before thinking, keep <em className="obs-italic">every signal balanced.</em></h2>
            <p>
              As numbers travel through dozens of layers, loud channels can explode and quiet ones can fade. Before every big calculation, each token slides through a volume leveler called RMSNorm—taming spikes so every signal stays healthy. Meanwhile, a frosted glass bypass rail carries an untouched copy right around the block so memory never fades.
            </p>
            <div className="obs-spec-strip">
              <code>model.layers.0.input_layernorm.weight</code>
              <span>BF16 [1024] · 4,096 FLOPs/tok</span>
            </div>
          </motion.article>
        </section>

        {/* ACT 4 — SIGNATURE CLIMAX: WORDS TALKING + INTEGRATED ATTENTION MASK */}
        <section id="act-attn" ref={el => { actRefs.current[4] = el }} className="obs-act obs-act-tall">
          <motion.article className="obs-card obs-card-wide obs-panel" initial={{ opacity: 0.72, y: 12 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ amount: 0.25 }} transition={{ duration: 0.35 }}>
            <span className="obs-card-kicker">04 · {lensMode === 'human' ? 'Context mixer & mask wall' : 'GQA 16Q:8KV · RoPE θ=1M'}</span>
            <h2>Now every word looks back—<em className="obs-italic">never peeking ahead.</em></h2>
            <p>
              Until now, <strong>&ldquo;is&rdquo;</strong> has no idea <strong>&ldquo;France&rdquo;</strong> is even in the sentence. Every word splits into a <strong>Query</strong> (what am I hunting for?), a <strong>Key</strong> (what label do I advertise?), and a <strong>Value</strong> (what knowledge will I share?). Amber <strong>RoPE</strong> rings twist Q and K by position. When <strong>&ldquo;is&rdquo;</strong> scans backward, it locks onto <strong>&ldquo;France&rdquo;</strong> and <strong>&ldquo;capital&rdquo;</strong> while a frosted glass wall seals off future words.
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

            {/* Integrated Attention Matrix — full token labels & largest-remainder rounding = 100%! */}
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

            <div className="obs-attn-summary">
              <span>Query <code>&ldquo;{MATRIX_TOKENS[activeQueryIdx]}&rdquo;</code> sums to <strong>100%</strong>:</span>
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
            </div>
            <small className="obs-micro-note">Illustrative weights (largest-remainder rounded to 100%) · KV cache: 112.0 KiB/tok across 28L (BF16)</small>
          </motion.article>
        </section>

        {/* ACT 5 — THINKING & SPECIALISTS */}
        <section id="act-ffn" ref={el => { actRefs.current[5] = el }} className="obs-act">
          <motion.article className="obs-card obs-panel" initial={{ opacity: 0.72, y: 12 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ amount: 0.35 }} transition={{ duration: 0.35 }}>
            <span className="obs-card-kicker">05 · {lensMode === 'human' ? 'Thinking & specialists' : 'SwiGLU [3072, 1024]'}</span>
            <h2>Then each word thinks alone—<em className="obs-italic">or calls in a specialist.</em></h2>
            <p>
              After Blue <code>W_O</code> merges attention back onto the highway, each word expands <strong>3× wider</strong>—from 1,024 numbers to 3,072—passes through a learned amber valve that decides what matters, and compresses back to 1,024. In huge sparse models like DeepSeek-V3, a <strong>Router</strong> taps just a handful of specialist experts on the shoulder.
            </p>
            <div className="obs-seg" role="tablist" aria-label="FFN architecture mode">
              <button type="button" role="tab" aria-selected={ffnMode === 'dense'} className={ffnMode === 'dense' ? 'is-active' : ''} onClick={() => setFfnMode('dense')}>
                Dense FFN (Qwen3-0.6B)
              </button>
              <button type="button" role="tab" aria-selected={ffnMode === 'moe'} className={ffnMode === 'moe' ? 'is-active' : ''} onClick={() => setFfnMode('moe')}>
                Sparse MoE (Top-K)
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
            <small className="obs-micro-note">
              {ffnMode === 'dense'
                ? '15.731M total params/layer · gate/up: [3072, 1024] · down: [1024, 3072]'
                : 'Conceptual routing illustration · 2 of 8 specialist vaults lit by Signal Coral router'}
            </small>
          </motion.article>
        </section>

        {/* ACT 6 — DEPTH & OTHER FAMILIES */}
        <section id="act-depth" ref={el => { actRefs.current[6] = el }} className="obs-act">
          <motion.article className="obs-card obs-panel" initial={{ opacity: 0.72, y: 12 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ amount: 0.35 }} transition={{ duration: 0.35 }}>
            <span className="obs-card-kicker">06 · {lensMode === 'human' ? 'Depth & families' : '28 layers · 440.47M body'}</span>
            <h2>Repeat that 28 times. <em className="obs-italic">Every family bends the blueprint.</em></h2>
            <p>
              One floor catches simple phrasing. <strong>Twenty-eight stacked floors</strong> turn loose associations into reasoning, geography, tone, and memory. Other AI families bend the exact same blueprint—vision swaps words for patches, VLMs snap both together with a bridge.
            </p>
            <div className="obs-family-grid" role="tablist" aria-label="Morph 3D architecture family">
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
            <div className="obs-curiosity-row">
              <button
                type="button"
                className={`obs-quick-chip${compareScale ? ' is-active' : ''}`}
                aria-pressed={compareScale}
                onClick={() => setCompareScale(v => !v)}
              >
                {compareScale ? 'Hide size ghosts' : 'Compare size →'}
              </button>
            </div>
            <small className="obs-micro-note">
              {FAMILY_MORPH_ITEMS.find(x => x.id === familyMorph)?.note}
              {compareScale ? ' · Bounding ghosts: Qwen3-30B-A3B & DeepSeek-V3' : ''}
            </small>
          </motion.article>
        </section>

        {/* ACT 7 — ONE CLEAR WINNER */}
        <section id="act-logits" ref={el => { actRefs.current[7] = el }} className="obs-act">
          <motion.article className="obs-card obs-panel" initial={{ opacity: 0.72, y: 12 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ amount: 0.35 }} transition={{ duration: 0.35 }}>
            <span className="obs-card-kicker">07 · {lensMode === 'human' ? 'Next-word scoreboard' : 'lm_head (tied W_E^T)'}</span>
            <h2>151,936 possible answers. <em className="obs-italic">One clear winner.</em></h2>
            <p>
              The final vector for <strong>&ldquo;is&rdquo;</strong> multiplies against the exact same <code>W_E</code> table flipped around (<code>tie_word_embeddings: true</code>)—scoring all <strong>151,936 possible next words</strong>. Softmax turns raw scores into odds, and one bar towers above the field.
            </p>
            <div className="obs-logit-bars" role="list" aria-label="Illustrative next-token probabilities">
              {ACT7_LOGITS.map(item => (
                <div key={item.token} className="obs-logit-row" role="listitem">
                  <span className="obs-logit-tok">{item.token}</span>
                  <div className="obs-logit-track">
                    <div className={`obs-logit-fill is-${item.role}`} style={{ width: `${item.pct}%` }} />
                  </div>
                  <code>{item.pct.toFixed(1)}%</code>
                </div>
              ))}
              <small className="obs-micro-note">Remaining 151,931 tokens share ~9.8% · illustrative prompt preview</small>
            </div>
          </motion.article>
        </section>

        {/* ACT 8 — BALANCED LAUNCHPAD (18-CARD 3x6 GRID, ZERO ORPHANS) */}
        <section id="act-launch" ref={el => { actRefs.current[8] = el }} className="obs-launchpad">
          <div className="obs-launchpad-inner">
            <div className="obs-launch-head">
              <div>
                <p className="obs-eyebrow">08 · INSPECTION LAUNCHPAD</p>
                <h2 className="obs-display-h2">Now inspect <em className="obs-italic">any real model.</em></h2>
                <p className="obs-launch-sub">
                  Verified ungated presets ready to open directly in 2D Vector Graph or WebGL2 3D Atlas—or browse all {GALLERY_MODELS.length} checkpoints.
                </p>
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

            {/* Clean Visual Tensor Field Notes Preview Grid */}
            <div className="obs-field-notes">
              <div className="obs-field-head">
                <div>
                  <h3>Tensor Field Notes</h3>
                  <p>Visual mnemonics for the mechanisms powering modern architectures.</p>
                </div>
                <button type="button" className="obs-btn-ghost" onClick={onOpenTheme}>
                  Design system →
                </button>
              </div>
              <div className="obs-field-grid">
                {FIELD_NOTE_STICKERS.map((sid, i) => (
                  <div key={sid} className="obs-field-tile obs-panel">
                    <TensorSticker id={sid} rotate={((i % 3) - 1) * 1.5} className="is-inline" />
                  </div>
                ))}
              </div>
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
                <a href="https://github.com/kaushikharsh99/skemora/blob/main/docs/media/demo.mp4" target="_blank" rel="noreferrer">
                  Watch demo <ExternalLinkIcon size={13} />
                </a>
                <a href="https://github.com/kaushikharsh99/skemora" target="_blank" rel="noreferrer">
                  GitHub <ExternalLinkIcon size={13} />
                </a>
                <button type="button" onClick={onOpenTheme}>Design system</button>
              </nav>
            </div>
          </footer>
        </section>
      </div>
    </main>
  )
}
