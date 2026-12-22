import { useEffect, useRef, useState } from 'react'
import { motion, useScroll, useSpring } from 'framer-motion'
import { useTheme } from '../theme'
import { searchModels } from '../shared/api/api'
import { registerLocalCheckpointFiles } from '../engine/structural/localCheckpoint'
import { EXAMPLES } from '../data/curatedModels'
import { GALLERY_MODELS } from '../data/galleryModels'
import {
  ArrowRightIcon,
  CloseIcon,
  ExternalLinkIcon,
  SearchIcon,
  UploadIcon,
} from '../shared/ui/Icons'
import AttentionPlayground from './AttentionPlayground'
import SkemoraScrollyStage from './scrolly/SkemoraScrollyStage'
import { TensorSticker, type StickerId } from './TensorStickers'

interface HomePageProps {
  onSelect: (id: string, opts?: { view?: '2d' | '3d'; preset?: 1 | 2 | 3 }) => void
  onOpenGallery: () => void
  onOpenTheme: () => void
  cleanModelId: (raw: string) => string | null
  isFullHfUrl: (raw: string) => boolean
}

const EASE_EDITORIAL = [0.22, 1, 0.36, 1] as const

const HERO_QUICK_PICKS = [
  { label: 'Qwen 3 0.6B', id: 'Qwen/Qwen3-0.6B', preset: 3 as const },
  { label: 'DeepSeek-V3', id: 'deepseek-ai/DeepSeek-V3' },
  { label: 'Qwen2.5-VL', id: 'Qwen/Qwen2.5-VL-7B-Instruct', preset: 2 as const },
  { label: 'FLUX.1 Lite 8B', id: 'Freepik/flux.1-lite-8B-alpha' },
] as const

const MULTIMODAL_MEDIA_PICKS = GALLERY_MODELS
  .filter(m => m.category === 'diffusion' || m.category === 'audio')
  .slice(0, 9)
  .map(m => ({
    label: m.name,
    id: m.id,
    category: m.category === 'diffusion' ? 'vision' : 'llm',
    tag: m.badge,
  }))

const ALL_STICKER_IDS: StickerId[] = [
  'mascot_attn_head', 'mascot_kv_cache', 'mascot_rope_spin', 'mascot_moe_boss',
  'mascot_softmax_cool', 'mascot_cls_star', 'mascot_swiglu_gate', 'mascot_rmsnorm_zen',
  'mascot_causal_mask', 'mascot_mtp_peek', 'mascot_oom_sweat', 'mascot_grad_vanish',
  'mascot_grad_explode', 'mascot_residual_bro', 'mascot_overfit_kid', 'mascot_dead_relu',
  'mascot_lora_tiny', 'mascot_flash_zoom', 'meme_one_more_head', 'meme_on2_panic',
  'meme_vram_full', 'meme_loss_vibes', 'meme_attn_need', 'meme_zero_weights',
  'meme_skip_saved', 'meme_bf16', 'meme_shape_err', 'meme_128k_ctx',
  'meme_batch_one', 'meme_brrr', 'meme_no_future', 'meme_zero_backend',
  'meme_dropout', 'meme_dot_club', 'meme_temp_zero', 'meme_bias_false',
]

export default function HomePage({
  onSelect,
  onOpenGallery,
  onOpenTheme,
  cleanModelId,
  isFullHfUrl,
}: HomePageProps) {
  const { theme } = useTheme()
  const [q, setQ] = useState('')
  const [sug, setSug] = useState<Array<{ id: string; author?: string; pipeline_tag?: string; downloads?: number }>>([])
  const [idx, setIdx] = useState(-1)
  const [err, setErr] = useState('')
  const [loading, setLoading] = useState(false)
  const [showSug, setShowSug] = useState(false)
  const [categoryFilter, setCategoryFilter] = useState<'all' | 'llm' | 'vision' | 'vlm' | 'media'>('all')
  const [showStickers, setShowStickers] = useState(false)

  const searchFormRef = useRef<HTMLFormElement>(null)
  const localFileRef = useRef<HTMLInputElement>(null)
  const isDark = theme === 'dark'

  const { scrollYProgress } = useScroll()
  const progressScale = useSpring(scrollYProgress, { stiffness: 180, damping: 28, restDelta: 0.001 })

  const handleLocalFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return
    setErr('')
    try {
      const localId = await registerLocalCheckpointFiles(files)
      onSelect(localId)
    } catch (e: unknown) {
      setErr(e instanceof Error ? e.message : 'Could not inspect local SafeTensors file.')
    }
  }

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
          if (c.signal.aborted) return
          setErr('Model search failed. Try again or paste a full Hugging Face repo ID.')
        })
        .finally(() => {
          if (!c.signal.aborted) setLoading(false)
        })
    }, 280)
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

  const submit = (e: React.FormEvent) => {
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

  const visibleExamples =
    categoryFilter === 'all'
      ? EXAMPLES
      : categoryFilter === 'media'
        ? MULTIMODAL_MEDIA_PICKS
        : EXAMPLES.filter(x => x.category === categoryFilter)

  return (
    <main className="poster-home" id="main-content">
      {/* Hairline reading progress rail */}
      <motion.div
        className="scroll-progress-rail"
        style={{ scaleX: progressScale }}
        aria-hidden="true"
      />

      {/* ===============================================================
          BAND 1 — Clean Centered Typographic Hero (Flourish cadence)
          Zero generated images. Top of live 3D stage peeks up right below.
          =============================================================== */}
      <section className="scrolly-hero">
        <div className="scrolly-hero-inner">
          <motion.h1
            className="scrolly-hero-h1"
            initial={{ opacity: 0, y: 14 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.46, ease: EASE_EDITORIAL }}
          >
            What lives inside a model?
          </motion.h1>

          <motion.p
            className="scrolly-hero-lead"
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.44, delay: 0.08, ease: EASE_EDITORIAL }}
          >
            Scroll through a live 3D transformer rendered purely in code—or inspect any Hugging Face checkpoint in 2D and WebGL2 directly in your browser.
          </motion.p>

          <motion.div
            className="scrolly-hero-controls"
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.44, delay: 0.16, ease: EASE_EDITORIAL }}
          >
            <form className="search poster-search scrolly-search" ref={searchFormRef} onSubmit={submit} role="search">
              <div className="search-input-wrap">
                <SearchIcon size={16} className="studio-search-icon" />
                <input
                  role="combobox"
                  aria-label="Model search"
                  aria-expanded={showSug && sug.length > 0}
                  aria-autocomplete="list"
                  aria-controls="home-model-suggestions"
                  aria-activedescendant={showSug && idx >= 0 && sug[idx] ? `home-sug-${idx}` : undefined}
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
                    if (e.key === 'ArrowDown') {
                      e.preventDefault()
                      if (sug.length > 0) {
                        setShowSug(true)
                        setIdx(Math.min(idx + 1, sug.length - 1))
                      }
                    }
                    if (e.key === 'ArrowUp') {
                      e.preventDefault()
                      setIdx(Math.max(idx - 1, -1))
                    }
                    if (e.key === 'Escape') {
                      setShowSug(false)
                      setIdx(-1)
                    }
                  }}
                />
                {q && (
                  <button
                    type="button"
                    className="clear-input-btn"
                    onClick={() => {
                      setQ('')
                      setSug([])
                      setShowSug(false)
                      setIdx(-1)
                    }}
                    aria-label="Clear search input"
                  >
                    <CloseIcon size={14} />
                  </button>
                )}
              </div>
              <button type="submit" className="poster-submit-btn">
                {loading ? 'Searching…' : 'Explore'}
              </button>

              {showSug && sug.length > 0 && (
                <ul id="home-model-suggestions" className="sug" role="listbox" aria-label="Model suggestions">
                  {sug.map((s, i) => (
                    <li
                      key={s.id}
                      id={`home-sug-${i}`}
                      role="option"
                      aria-selected={i === idx}
                      className={i === idx ? 'sel' : ''}
                      onMouseDown={() => onSelect(s.id)}
                    >
                      <div className="sug-title">
                        <b>{s.id}</b>
                        {s.downloads != null && (
                          <span className="sug-downloads">{s.downloads.toLocaleString()} dl</span>
                        )}
                      </div>
                      <div className="sug-meta">
                        <small>{s.author || ''} · {s.pipeline_tag || 'model'}</small>
                      </div>
                    </li>
                  ))}
                </ul>
              )}
            </form>

            <input
              ref={localFileRef}
              type="file"
              accept=".safetensors,.json"
              multiple
              hidden
              onChange={e => {
                void handleLocalFiles(e.target.files)
                e.target.value = ''
              }}
            />

            <div className="scrolly-hero-actions">
              <button
                type="button"
                className="poster-gallery-link"
                onClick={onOpenGallery}
              >
                Browse {GALLERY_MODELS.length} models <ArrowRightIcon size={14} />
              </button>
              <button
                type="button"
                className="poster-secondary-link"
                onClick={() => localFileRef.current?.click()}
              >
                <UploadIcon size={15} /> Inspect local .safetensors
              </button>
            </div>

            <div className="poster-quick-picks scrolly-quick-picks" aria-label="Quick-start models">
              <span className="poster-quick-label">Try:</span>
              {HERO_QUICK_PICKS.map(pick => (
                <button
                  key={pick.id}
                  type="button"
                  className="poster-quick-chip"
                  onClick={() => onSelect(pick.id, 'preset' in pick ? { preset: pick.preset } : undefined)}
                >
                  {pick.label}
                </button>
              ))}
            </div>

            {err && <p className="poster-err" role="alert">{err}</p>}
          </motion.div>
        </div>
      </section>

      {/* ===============================================================
          BAND 2 — Pinned 8-Chapter Live 3D Code Scrollytelling Stage
          =============================================================== */}
      <SkemoraScrollyStage
        isDark={isDark}
        onSelect={onSelect}
        onOpenGallery={onOpenGallery}
      />

      {/* ===============================================================
          BAND 3 — Interactive Attention Mask Lab (100% Pure Code)
          =============================================================== */}
      <section className="poster-band is-tinted">
        <motion.div
          className="poster-band-inner"
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, amount: 0.18 }}
          transition={{ duration: 0.48, ease: EASE_EDITORIAL }}
        >
          <AttentionPlayground />
        </motion.div>
      </section>

      {/* ===============================================================
          BAND 4 — Curated Checkpoints Index
          =============================================================== */}
      <section className="poster-band" id="explore">
        <div className="poster-band-inner">
          <div className="chips-header-row explorer-header">
            <div>
              <h2>Start from a curated checkpoint</h2>
              <p>Ungated presets ready to inspect, or browse all {GALLERY_MODELS.length} verified entries.</p>
            </div>
            <div className="explorer-controls">
              <div className="preset-filter-tabs" role="tablist" aria-label="Filter curated models by modality">
                {([
                  ['all', 'All'],
                  ['llm', 'LLMs'],
                  ['vision', 'Vision'],
                  ['vlm', 'VLMs'],
                  ['media', 'Diffusion & Audio'],
                ] as const).map(([key, label]) => {
                  const active = categoryFilter === key
                  return (
                    <button
                      key={key}
                      type="button"
                      role="tab"
                      aria-selected={active}
                      className={`preset-filter-tab${active ? ' is-active' : ''}`}
                      onClick={() => setCategoryFilter(key)}
                    >
                      {active && (
                        <motion.span
                          layoutId="explore-filter-indicator"
                          className="tab-slide-bg"
                          transition={{ type: 'spring', stiffness: 460, damping: 36 }}
                        />
                      )}
                      <span className="tab-slide-label">{label}</span>
                    </button>
                  )
                })}
              </div>
              <button type="button" className="poster-btn-primary" onClick={onOpenGallery}>
                Full gallery ({GALLERY_MODELS.length})
              </button>
            </div>
          </div>

          <motion.div
            key={categoryFilter}
            className="checkpoint-index-grid"
            initial={{ opacity: 0, y: 5 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.18, ease: EASE_EDITORIAL }}
          >
            {visibleExamples.map(x => (
              <button
                key={x.id}
                type="button"
                className={`example-chip checkpoint-index-row chip-cat-${x.category}`}
                onClick={() => onSelect(x.id)}
              >
                <span className="checkpoint-index-main">
                  <span className={`checkpoint-role-dot is-${x.category}`} aria-hidden="true" />
                  <span className="checkpoint-index-title">{x.label}</span>
                  <span className={`chip-modality-pill is-${x.category}`}>{x.tag}</span>
                </span>
                <span className="checkpoint-index-meta">
                  <code>{x.id}</code>
                  <ArrowRightIcon size={14} className="checkpoint-index-arrow" />
                </span>
              </button>
            ))}
          </motion.div>

          <div className="poster-stickers-tray">
            <div className="poster-stickers-bar">
              <span>Field notes and tensor stickers ({ALL_STICKER_IDS.length})</span>
              <button
                type="button"
                className="poster-btn-secondary"
                aria-expanded={showStickers}
                onClick={() => setShowStickers(v => !v)}
              >
                {showStickers ? 'Hide stickers' : 'Show stickers'}
              </button>
            </div>
            <div className={`poster-sticker-grid${showStickers ? ' is-open' : ''}`} aria-hidden={!showStickers}>
              {ALL_STICKER_IDS.map((id, i) => (
                <div key={id} className="poster-sticker-cell">
                  <TensorSticker id={id} rotate={((i % 5) - 2) * 2.5} className="is-inline" />
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* ===============================================================
          BAND 5 — Quiet Closing Footer
          =============================================================== */}
      <footer className="poster-closing">
        <div className="poster-closing-inner">
          <div className="poster-closing-left">
            <span className="poster-closing-mark">Skemora</span>
            <p>Open-source neural architecture explorer running directly in your browser.</p>
          </div>
          <nav className="poster-closing-links" aria-label="Footer navigation">
            <button type="button" onClick={onOpenGallery}>Model gallery</button>
            <a href="https://github.com/kaushikharsh99/skemora/blob/main/docs/media/demo.mp4" target="_blank" rel="noreferrer">
              Watch demo <ExternalLinkIcon size={14} />
            </a>
            <a href="https://github.com/kaushikharsh99/skemora" target="_blank" rel="noreferrer">
              GitHub <ExternalLinkIcon size={14} />
            </a>
            <button type="button" onClick={onOpenTheme}>Design system</button>
          </nav>
        </div>
      </footer>
    </main>
  )
}
