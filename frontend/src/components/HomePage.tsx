import { useEffect, useRef, useState } from 'react'
import { useTheme } from '../theme'
import { searchModels } from '../shared/api/api'
import { registerLocalCheckpointFiles } from '../engine/structural/localCheckpoint'
import { EXAMPLES } from '../data/curatedModels'
import { GALLERY_MODELS } from '../data/galleryModels'
import {
  ArrowRightIcon,
  CloseIcon,
  ExternalLinkIcon,
  GridIcon,
  SearchIcon,
  UploadIcon,
} from '../shared/ui/Icons'
import AttentionPlayground from './AttentionPlayground'
import TensorStack3D from './TensorStack3D'
import { TensorSticker } from './TensorStickers'

interface HomePageProps {
  onSelect: (id: string, opts?: { view?: '2d' | '3d'; preset?: 1 | 2 | 3 }) => void
  onOpenGallery: () => void
  onOpenTheme: () => void
  cleanModelId: (raw: string) => string | null
  isFullHfUrl: (raw: string) => boolean
}

type HeroPreviewKey = 'tour' | '2d' | '3d'
type ProbeTab = 'range' | 'index' | 'config'
type DepthTab = 'overview' | 'modules' | 'deep'

const HERO_PREVIEWS: Record<
  HeroPreviewKey,
  {
    label: string
    hudTag: string
    caption: string
    light: string
    dark: string
    model: string
    view?: '2d' | '3d'
    preset?: 1 | 2 | 3
    alt: string
  }
> = {
  tour: {
    label: 'Live Walkthrough',
    hudTag: 'STEP 9/22 · SOFTMAX',
    caption: 'Qwen3 0.6B · Animated Q, K, V projections & causal attention sweep',
    light: '/media/showcase-tour.jpg',
    dark: '/media/showcase-tour-dark.jpg',
    model: 'Qwen/Qwen3-0.6B',
    preset: 3,
    alt: 'Skemora live forward-pass walkthrough showing RoPE and causal attention tensors in 3D',
  },
  '2d': {
    label: '2D Diagram',
    hudTag: 'P1 · RESIDUAL SPINE',
    caption: 'Qwen3 0.6B · Clean flat 2D architecture graph & parameter counts',
    light: '/media/showcase-2d.jpg',
    dark: '/media/showcase-2d-dark.jpg',
    model: 'Qwen/Qwen3-0.6B',
    view: '2d',
    alt: 'Skemora 2D architecture diagram showing attention, RMSNorm, residual rails, and shapes',
  },
  '3d': {
    label: '3D Tensor Atlas',
    hudTag: 'WEBGL2 · PROPORTIONAL',
    caption: 'Qwen4 35B A3B · Vision, spatial merger, and hybrid text volumes',
    light: '/media/showcase-3d.jpg',
    dark: '/media/showcase-3d-dark.jpg',
    model: 'Qwen/Qwen4-35B-A3B',
    view: '3d',
    alt: 'Skemora WebGL2 3D tensor atlas showing vision encoder, spatial merger, and hybrid text blocks',
  },
}

const PROBE_SNIPPETS: Record<ProbeTab, { title: string; bytes: string; lines: { key: string; val: string; role: string }[] }> = {
  range: {
    title: 'HTTP Range header read (illustrative slice)',
    bytes: 'Bytes 0-18,431 of 14.2 GB (0.0001%)',
    lines: [
      { key: 'layers.0.self_attn.q_proj.weight', val: 'BF16 [4096, 4096]', role: 'weight' },
      { key: 'layers.0.self_attn.k_proj.weight', val: 'BF16 [1024, 4096]', role: 'act' },
      { key: 'layers.0.input_layernorm.weight', val: 'BF16 [4096]', role: 'agg' },
      { key: 'layers.0.mlp.gate_proj.weight', val: 'BF16 [12288, 4096]', role: 'weight' },
    ],
  },
  index: {
    title: 'model.safetensors.index.json',
    bytes: 'Shard map resolved in browser memory',
    lines: [
      { key: 'metadata.total_size', val: '14,218,342,400 B', role: 'io' },
      { key: 'weight_map["layers.0.*"]', val: 'shard-00001', role: 'weight' },
      { key: 'weight_map["visual.*"]', val: 'shard-00003', role: 'vision' },
      { key: 'weight_map["lm_head.weight"]', val: 'tied -> embed', role: 'adapter' },
    ],
  },
  config: {
    title: 'config.json runtime scalars',
    bytes: 'Fused with SafeTensors header metadata',
    lines: [
      { key: 'num_attention_heads', val: '32 (Q heads)', role: 'weight' },
      { key: 'num_key_value_heads', val: '8 (4:1 GQA)', role: 'act' },
      { key: 'rope_theta', val: '1,000,000', role: 'agg' },
      { key: 'max_position_embeddings', val: '40,960 tokens', role: 'io' },
    ],
  },
}

const WALKTHROUGH_STOPS = [
  {
    id: 'tok',
    label: 'Tokenize',
    role: 'io',
    formula: 'ids = [785, 6722, 315, 9625, 374]',
    title: 'Split prompt text into subword IDs',
    body: 'Each word or fragment maps to an integer index in the vocabulary before any matrix math runs.',
  },
  {
    id: 'emb',
    label: 'Embed',
    role: 'act',
    formula: 'x = E[ids] -> [5, 1024]',
    title: 'Look up dense vectors for every token',
    body: 'The embedding matrix converts discrete IDs into continuous hidden vectors flowing up the residual stream.',
  },
  {
    id: 'norm',
    label: 'RMSNorm',
    role: 'agg',
    formula: 'x / rms(x) * gamma',
    title: 'Stabilize magnitudes before attention',
    body: 'Root-mean-square normalization rescales each token vector without shifting its mean.',
  },
  {
    id: 'rope',
    label: 'RoPE',
    role: 'vision',
    formula: 'R(m, theta) * [Q, K]',
    title: 'Rotate queries and keys by position',
    body: 'Paired coordinates turn by a position-dependent angle so dot products measure relative distance.',
  },
  {
    id: 'gqa',
    label: 'GQA',
    role: 'weight',
    formula: 'softmax(Q K^T / sqrt(d)) V',
    title: 'Share key/value heads across query groups',
    body: 'Grouped-query attention cuts KV cache memory dramatically while letting every query head attend to context.',
  },
  {
    id: 'mlp',
    label: 'SwiGLU',
    role: 'adapter',
    formula: '(SiLU(x W_g) * x W_u) W_d',
    title: 'Transform each token independently',
    body: 'A gated feed-forward block expands hidden width, filters multiplicatively, and projects back to the stream.',
  },
] as const

const ROLE_LEGEND = [
  { id: 'weight', label: 'Weights', note: 'Linear matrices & Q/K/V' },
  { id: 'act', label: 'Activations', note: 'Per-token hidden states' },
  { id: 'agg', label: 'Norm / Gate', note: 'RMSNorm, Softmax, gates' },
  { id: 'vision', label: 'Vision', note: 'Patchify & ViT blocks' },
  { id: 'adapter', label: 'Projector', note: 'Cross-modal bridges' },
  { id: 'io', label: 'Tokens / IO', note: 'Embeds & logits' },
] as const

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
  const [categoryFilter, setCategoryFilter] = useState<'all' | 'llm' | 'vision' | 'vlm'>('all')
  const [heroPreview, setHeroPreview] = useState<HeroPreviewKey>('tour')
  const [probeTab, setProbeTab] = useState<ProbeTab>('range')
  const [depthTab, setDepthTab] = useState<DepthTab>('deep')
  const [activeStop, setActiveStop] = useState(3)

  const pageRef = useRef<HTMLElement>(null)
  const searchFormRef = useRef<HTMLFormElement>(null)
  const localFileRef = useRef<HTMLInputElement>(null)
  const isDark = theme === 'dark'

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
          setSug(res)
          setShowSug(res.length > 0)
        })
        .catch(() => {})
        .finally(() => setLoading(false))
    }, 280)
    return () => {
      clearTimeout(t)
      c.abort()
      setLoading(false)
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

  useEffect(() => {
    const root = pageRef.current
    if (!root || typeof window === 'undefined') return
    const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
    const reveals = Array.from(root.querySelectorAll<HTMLElement>('[data-reveal]'))
    if (reduced || typeof IntersectionObserver === 'undefined') {
      reveals.forEach(el => el.classList.add('is-visible'))
      return
    }

    const io = new IntersectionObserver(
      entries => {
        for (const entry of entries) {
          if (entry.isIntersecting) entry.target.classList.add('is-visible')
        }
      },
      { threshold: 0.12, rootMargin: '0px 0px -32px 0px' }
    )
    reveals.forEach(el => io.observe(el))

    let raf = 0
    const onScroll = () => {
      if (!raf) {
        raf = window.requestAnimationFrame(() => {
          raf = 0
          root.style.setProperty('--scroll-y', String(Math.min(window.scrollY || 0, 900)))
        })
      }
    }
    onScroll()
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => {
      io.disconnect()
      window.removeEventListener('scroll', onScroll)
      if (raf) window.cancelAnimationFrame(raf)
    }
  }, [])

  const submit = (e: React.FormEvent) => {
    e.preventDefault()
    const chosen = idx >= 0 && sug[idx] ? sug[idx].id : q.trim()
    const cleaned = cleanModelId(chosen)
    if (!cleaned) {
      setErr('Enter a valid Hugging Face repository ID (org/name) or full Hugging Face URL.')
      return
    }
    setShowSug(false)
    onSelect(cleaned)
  }

  const visibleExamples =
    categoryFilter === 'all' ? EXAMPLES : EXAMPLES.filter(x => x.category === categoryFilter)
  const preview = HERO_PREVIEWS[heroPreview]
  const currentStop = WALKTHROUGH_STOPS[activeStop]
  const probe = PROBE_SNIPPETS[probeTab]

  return (
    <main className="studio-home" ref={pageRef}>
      {/* ===============================================================
          BAND 1 — Hero + Custom 3D Specimen Stage (No macOS Chrome!)
          =============================================================== */}
      <section className="studio-hero">
        <div className="studio-hero-media" aria-hidden="true">
          <img
            src={isDark ? '/media/hero-dark.jpg' : '/media/hero-light.jpg'}
            alt=""
            className="studio-hero-bg-img"
          />
          <div className="studio-hero-fade" />
        </div>

        {/* 8 rounded 3D meme tensor mascots & chips around open hero gutters */}
        <div className="sticker-layer" aria-hidden="false">
          <TensorSticker id="mascot_attn_head" rotate={-8} className="stk-pos hero-stk-1" />
          <TensorSticker id="meme_one_more_head" rotate={7} className="stk-pos hero-stk-2" />
          <TensorSticker id="mascot_softmax_cool" rotate={-6} className="stk-pos hero-stk-3" />
          <TensorSticker id="mascot_flash_zoom" rotate={-5} className="stk-pos hero-stk-7" />
          <TensorSticker id="mascot_kv_cache" rotate={8} className="stk-pos hero-stk-4" />
          <TensorSticker id="meme_zero_weights" rotate={-7} className="stk-pos hero-stk-5" />
          <TensorSticker id="meme_brrr" rotate={6} className="stk-pos hero-stk-6" />
          <TensorSticker id="mascot_lora_tiny" rotate={7} className="stk-pos hero-stk-8" />
        </div>

        <div className="studio-hero-inner">
          <div className="hero-live-eyebrow">
            <span className="hero-eyebrow-cube is-w" />
            <span className="hero-eyebrow-cube is-a" />
            <span className="hero-eyebrow-cube is-g" />
            <span>3D Tensor Specimen Studio · 18 Families · 268 Subfamilies</span>
          </div>

          <h1>See inside every model before you run it.</h1>
          <p className="studio-hero-lead">
            Paste any Hugging Face repo ID to inspect proportional 3D chamfered tensor blocks, residual 2D graphs, and animated forward-pass walkthroughs directly in your browser.
          </p>

          <form className="search studio-search" ref={searchFormRef} onSubmit={submit} role="search">
            <div className="search-input-wrap">
              <SearchIcon size={16} className="studio-search-icon" />
              <input
                aria-label="Model search"
                placeholder="Paste HF URL or model ID (org/model)..."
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
                  }}
                  aria-label="Clear search input"
                >
                  <CloseIcon size={14} />
                </button>
              )}
            </div>
            <button type="submit" className="search-submit-btn">
              {loading ? 'Searching...' : 'Explore'}
            </button>

            {showSug && sug.length > 0 && (
              <ul className="sug" role="listbox" aria-label="Model suggestions">
                {sug.map((s, i) => (
                  <li
                    key={s.id}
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

          <div className="studio-hero-actions">
            <button
              type="button"
              className="studio-primary-btn is-chunky"
              onClick={onOpenGallery}
            >
              <GridIcon size={14} /> Browse {GALLERY_MODELS.length} Models
            </button>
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
            <button
              type="button"
              className="local-upload-btn studio-action-pill"
              onClick={() => localFileRef.current?.click()}
            >
              <UploadIcon size={13} /> Inspect local .safetensors
            </button>
          </div>

          {err && <p className="err" role="alert">{err}</p>}
        </div>

        {/* Custom 3D Specimen Stage — NO macOS dots! */}
        <div className="specimen-stage">
          <div className="specimen-stage-corner-tabs" role="tablist" aria-label="Preview studio mode">
            {(['tour', '2d', '3d'] as HeroPreviewKey[]).map(key => (
              <button
                key={key}
                type="button"
                role="tab"
                aria-selected={heroPreview === key}
                className={`specimen-deck-tab is-${key}${heroPreview === key ? ' is-active' : ''}`}
                onClick={() => setHeroPreview(key)}
              >
                <span className="specimen-deck-pip" />
                {HERO_PREVIEWS[key].label}
              </button>
            ))}
          </div>

          <div className="specimen-stage-box">
            <div className="specimen-stage-viewport">
              <img
                key={`${heroPreview}-${theme}`}
                src={isDark ? preview.dark : preview.light}
                alt={preview.alt}
                className="studio-preview-img"
              />
              {/* Floating 3D HUD chips matching the actual live walkthrough */}
              <div className="specimen-hud-tl">
                <span className="specimen-live-pulse" />
                <span>{preview.hudTag}</span>
              </div>
              <button
                type="button"
                className="specimen-hud-launch"
                onClick={() => onSelect(preview.model, { view: preview.view, preset: preview.preset })}
              >
                Enter Live Studio <ArrowRightIcon size={13} />
              </button>
            </div>
            <div className="specimen-stage-ribbon">
              <div className="specimen-ribbon-caption">
                <span className="specimen-ribbon-chip">LIVE VIEWPORT</span>
                <span>{preview.caption}</span>
              </div>
              <div className="specimen-ribbon-legend" aria-hidden="true">
                <span><i className="is-w" /> Weights</span>
                <span><i className="is-a" /> Activations</span>
                <span><i className="is-g" /> Softmax</span>
                <span><i className="is-v" /> Vision</span>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ===============================================================
          BAND 2 — Interactive 3D Extruded SafeTensors Slab Stack
          =============================================================== */}
      <section className="story-band is-vibrant-tint">
        <div className="sticker-band-wrap">
          <TensorSticker id="meme_zero_backend" rotate={-8} className="stk-pos b2-stk-1" />
          <TensorSticker id="mascot_oom_sweat" rotate={6} className="stk-pos b2-stk-5" />
          <TensorSticker id="meme_bf16" rotate={10} className="stk-pos b2-stk-2" />
          <TensorSticker id="mascot_rmsnorm_zen" rotate={-5} className="stk-pos b2-stk-3" />
          <TensorSticker id="meme_temp_zero" rotate={-7} className="stk-pos b2-stk-6" />
          <TensorSticker id="meme_batch_one" rotate={6} className="stk-pos b2-stk-4" />
        </div>

        <div className="story-band-inner story-grid" data-reveal>
          <div className="story-3d-slab-wrap">
            <TensorStack3D activeTab={probeTab} />
          </div>

          <div className="story-copy-col">
            <span className="band-eyebrow is-mint">Step 1 · Header Probe</span>
            <h2>Read exact tensor shapes without downloading weights.</h2>
            <p>
              Skemora fetches <code>config.json</code> and issues bounded HTTP <code>Range</code> requests for SafeTensors headers only. Local checkpoints stay strictly in browser memory via file slicing.
            </p>

            <div className="story-probe-widget">
              <div className="story-mini-tabs">
                {(['range', 'index', 'config'] as ProbeTab[]).map(t => (
                  <button
                    key={t}
                    type="button"
                    className={`story-mini-tab${probeTab === t ? ' is-active' : ''}`}
                    onClick={() => setProbeTab(t)}
                  >
                    {t === 'range' ? 'Range Slice' : t === 'index' ? 'index.json' : 'config.json'}
                  </button>
                ))}
              </div>
              <div className="story-probe-meta">
                <span>{probe.title}</span>
                <code>{probe.bytes}</code>
              </div>
              <div className="story-probe-rows">
                {probe.lines.map(row => (
                  <div key={row.key} className="story-probe-row">
                    <code>{row.key}</code>
                    <span className={`story-role-tag is-${row.role}`}>{row.val}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ===============================================================
          BAND 3 — Progressive 2D Depth
          =============================================================== */}
      <section className="story-band">
        <div className="sticker-band-wrap">
          <TensorSticker id="meme_skip_saved" rotate={7} className="stk-pos b3-stk-1" />
          <TensorSticker id="mascot_residual_bro" rotate={-6} className="stk-pos b3-stk-4" />
          <TensorSticker id="mascot_dead_relu" rotate={5} className="stk-pos b3-stk-5" />
          <TensorSticker id="meme_shape_err" rotate={9} className="stk-pos b3-stk-3" />
          <TensorSticker id="mascot_swiglu_gate" rotate={-6} className="stk-pos b3-stk-2" />
        </div>

        <div className="story-band-inner story-grid is-reverse" data-reveal>
          <div className="story-visual-col">
            <div className="story-depth-widget">
              <div className="story-mini-tabs" aria-label="2D detail level">
                {(['overview', 'modules', 'deep'] as DepthTab[]).map(d => (
                  <button
                    key={d}
                    type="button"
                    className={`story-mini-tab${depthTab === d ? ' is-active' : ''}`}
                    onClick={() => setDepthTab(d)}
                  >
                    {d === 'overview' ? 'Overview' : d === 'modules' ? 'Modules' : 'Deep'}
                  </button>
                ))}
              </div>
              <div className="story-depth-canvas">
                {depthTab === 'overview' && (
                  <div className="story-layer-tile is-weight is-tall">
                    <strong>Transformer Layer Block (x28)</strong>
                    <code>[1, T, 1024] -&gt; [1, T, 1024]</code>
                  </div>
                )}
                {depthTab === 'modules' && (
                  <>
                    <div className="story-layer-tile is-agg">
                      <strong>Attention + RMSNorm</strong>
                      <code>GQA 2:1 · 16 Q / 8 KV</code>
                    </div>
                    <div className="story-layer-tile is-act">
                      <strong>SwiGLU Feed-Forward</strong>
                      <code>1024 -&gt; 3072 -&gt; 1024</code>
                    </div>
                  </>
                )}
                {depthTab === 'deep' && (
                  <>
                    <div className="story-depth-3">
                      <div className="story-layer-cell is-weight"><strong>Q</strong><code>[5,128]</code></div>
                      <div className="story-layer-cell is-act"><strong>K</strong><code>[5,128]</code></div>
                      <div className="story-layer-cell is-act"><strong>V</strong><code>[5,128]</code></div>
                    </div>
                    <div className="story-layer-tile is-agg">
                      <strong>QK-Norm + RoPE (theta = 1M)</strong>
                      <code>R(m, theta) * [Q, K]</code>
                    </div>
                    <div className="story-layer-tile is-adapter">
                      <strong>Gate / Up / Down Projections</strong>
                      <code>BF16 · Verified Header</code>
                    </div>
                  </>
                )}
              </div>
            </div>
            <figure className="story-shot-frame">
              <img
                src={isDark ? '/media/showcase-2d-dark.jpg' : '/media/showcase-2d.jpg'}
                alt="Skemora 2D architecture diagram"
              />
            </figure>
          </div>

          <div className="story-copy-col">
            <span className="band-eyebrow is-cobalt">Step 2 · 2D Vector Graph</span>
            <h2>Unfold a layer from macro spine to atomic math.</h2>
            <p>
              Start at a clean publication overview, expand into attention and MLP modules, or drill straight into projections, residual rails, and MoE routing insets. Export flat vector SVG or crisp PNG straight from any preset.
            </p>
            <div className="story-btn-row">
              <button
                type="button"
                className="studio-primary-btn"
                onClick={() => onSelect('Qwen/Qwen4-35B-A3B', { view: '2d' })}
              >
                Open Qwen4 in 2D <ArrowRightIcon size={13} />
              </button>
              <button type="button" className="studio-ghost-btn" onClick={onOpenGallery}>
                Explore Gallery
              </button>
            </div>
          </div>
        </div>
      </section>

      {/* ===============================================================
          BAND 4 — Zoomed Real 3D Tensor Atlas Showcase
          =============================================================== */}
      <section className="story-band is-vibrant-tint">
        <div className="sticker-band-wrap">
          <TensorSticker id="mascot_moe_boss" rotate={-7} className="stk-pos b4-stk-1" />
          <TensorSticker id="mascot_grad_explode" rotate={6} className="stk-pos b4-stk-5" />
          <TensorSticker id="meme_vram_full" rotate={8} className="stk-pos b4-stk-2" />
          <TensorSticker id="mascot_cls_star" rotate={-9} className="stk-pos b4-stk-3" />
          <TensorSticker id="mascot_overfit_kid" rotate={7} className="stk-pos b4-stk-6" />
          <TensorSticker id="meme_dot_club" rotate={5} className="stk-pos b4-stk-4" />
        </div>

        <div className="story-band-inner story-grid" data-reveal>
          <div className="story-visual-col">
            <figure className="story-shot-frame is-hero-3d">
              <img
                src={isDark ? '/media/tour-zoom-dark.jpg' : '/media/tour-zoom-light.jpg'}
                alt="Zoomed-in WebGL2 3D chamfered tensor blocks with orange 256-cell dividers"
              />
              <figcaption className="story-shot-cap">
                <span className="story-cap-dot" /> Real WebGL2 3D blocks · every orange line = 256 cells
              </figcaption>
            </figure>
            <div className="story-role-legend">
              {ROLE_LEGEND.map(r => (
                <div key={r.id} className={`story-legend-item is-lip-${r.id}`}>
                  <span className={`story-legend-dot is-${r.id}`} />
                  <div>
                    <strong>{r.label}</strong>
                    <small>{r.note}</small>
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="story-copy-col">
            <span className="band-eyebrow is-violet">Step 3 · 3D Tensor Atlas</span>
            <h2>Every dimension keeps its true visual proportion in 3D.</h2>
            <p>
              The WebGL2 Tensor Atlas maps matrix dimensions directly onto chamfered rounded volumes with glowing orange 256-cell rules—color-coded consistently across all 18 families and 268 subfamilies so LLMs, VLMs, vision towers, and U-Nets speak one bold visual language.
            </p>
            <div className="story-btn-row">
              <button
                type="button"
                className="studio-primary-btn"
                onClick={() => onSelect('google/vit-base-patch16-224', { view: '3d', preset: 2 })}
              >
                Open ViT-Base in 3D <ArrowRightIcon size={13} />
              </button>
              <button type="button" className="studio-ghost-btn" onClick={onOpenGallery}>
                Browse 3D Gallery
              </button>
            </div>
          </div>
        </div>
      </section>

      {/* ===============================================================
          BAND 5 — Live Forward-Pass Walkthrough
          =============================================================== */}
      <section className="story-band">
        <div className="sticker-band-wrap">
          <TensorSticker id="mascot_rope_spin" rotate={9} className="stk-pos b5-stk-1" />
          <TensorSticker id="mascot_grad_vanish" rotate={-6} className="stk-pos b5-stk-4" />
          <TensorSticker id="mascot_mtp_peek" rotate={-8} className="stk-pos b5-stk-2" />
          <TensorSticker id="meme_loss_vibes" rotate={6} className="stk-pos b5-stk-3" />
        </div>

        <div className="story-band-inner" data-reveal>
          <div className="story-center-head">
            <span className="band-eyebrow is-coral">Step 4 · Live Walkthrough</span>
            <h2>Follow a forward pass one step at a time.</h2>
            <p>
              Switch between the 3D walkthrough and step cards without losing your place. Animations illustrate how tokens transform using parsed model dimensions rather than executing weights.
            </p>
          </div>

          <div className="story-walk-card">
            <div className="story-walk-top">
              <div className="story-walk-strip" role="tablist" aria-label="Forward pass step preview">
                {WALKTHROUGH_STOPS.map((stop, i) => (
                  <button
                    key={stop.id}
                    type="button"
                    role="tab"
                    aria-selected={activeStop === i}
                    className={`story-walk-btn is-${stop.role}${activeStop === i ? ' is-active' : ''}`}
                    onClick={() => setActiveStop(i)}
                  >
                    {stop.label}
                  </button>
                ))}
              </div>
              <button
                type="button"
                className="studio-primary-btn"
                onClick={() => onSelect('Qwen/Qwen3-0.6B', { preset: 3 })}
              >
                Launch Qwen3 0.6B <ArrowRightIcon size={12} />
              </button>
            </div>

            <div className="story-walk-body">
              <div className={`story-walk-info is-${currentStop.role}`}>
                <code className="story-walk-formula">{currentStop.formula}</code>
                <h3>{currentStop.title}</h3>
                <p>{currentStop.body}</p>
              </div>
              <div className="walk-3d-mini" aria-label={`3D tensor step preview: ${currentStop.label}`}>
                <div className="walk-3d-row">
                  {WALKTHROUGH_STOPS.map((stop, i) => {
                    const isActive = i === activeStop
                    const isDone = i < activeStop
                    return (
                      <button
                        key={stop.id}
                        type="button"
                        className={`walk-3d-cube is-${stop.role}${isActive ? ' is-active' : ''}${isDone ? ' is-done' : ''}`}
                        onClick={() => setActiveStop(i)}
                        aria-label={`Jump to ${stop.label}`}
                      >
                        <span className="walk-3d-cube-top" />
                        <span className="walk-3d-cube-front">
                          <small>{i + 1}</small>
                        </span>
                        <span className="walk-3d-cube-label">{stop.label}</span>
                      </button>
                    )
                  })}
                </div>
                <div className="walk-3d-status">
                  <span className={`walk-3d-pill is-${currentStop.role}`}>{currentStop.label}</span>
                  <code>{currentStop.formula}</code>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ===============================================================
          BAND 6 — Interactive Attention Mask Lab (Moved nicely down here!)
          =============================================================== */}
      <section className="story-band is-vibrant-tint">
        <div className="sticker-band-wrap">
          <TensorSticker id="mascot_causal_mask" rotate={-7} className="stk-pos b6-stk-1" />
          <TensorSticker id="meme_no_future" rotate={8} className="stk-pos b6-stk-2" />
          <TensorSticker id="meme_on2_panic" rotate={-9} className="stk-pos b6-stk-3" />
          <TensorSticker id="meme_attn_need" rotate={5} className="stk-pos b6-stk-4" />
        </div>

        <div className="story-band-inner" data-reveal>
          <AttentionPlayground />
        </div>
      </section>

      {/* ===============================================================
          BAND 7 — Curated Checkpoints (Preserves App.test.tsx contracts)
          =============================================================== */}
      <section className="story-band" id="explore">
        <div className="sticker-band-wrap">
          <TensorSticker id="meme_128k_ctx" rotate={-6} className="stk-pos b7-stk-1" />
          <TensorSticker id="meme_dropout" rotate={8} className="stk-pos b7-stk-2" />
        </div>

        <div className="story-band-inner">
          <div className="chips-header-row explorer-header">
            <div>
              <h2>Start from a curated checkpoint</h2>
              <p>Ungated presets ready to open immediately, or jump into the full {GALLERY_MODELS.length}-model 3D gallery.</p>
            </div>
            <div className="explorer-controls">
              <div className="preset-filter-tabs" role="tablist" aria-label="Filter curated models by modality">
                {([
                  ['all', 'All'],
                  ['llm', 'LLMs'],
                  ['vision', 'Pure Vision'],
                  ['vlm', 'Vision-Language (VLMs)'],
                ] as const).map(([key, label]) => (
                  <button
                    key={key}
                    type="button"
                    role="tab"
                    aria-selected={categoryFilter === key}
                    className={`preset-filter-tab ${categoryFilter === key ? 'is-active' : ''}`}
                    onClick={() => setCategoryFilter(key)}
                  >
                    {label}
                  </button>
                ))}
              </div>
              <button type="button" className="studio-primary-btn" onClick={onOpenGallery}>
                Full Gallery ({GALLERY_MODELS.length}) <ArrowRightIcon size={13} />
              </button>
            </div>
          </div>

          <div className="chips specimen-chips">
            {visibleExamples.map(x => (
              <button
                key={x.id}
                type="button"
                className={`example-chip chip-cat-${x.category} specimen-chip`}
                onClick={() => onSelect(x.id)}
              >
                <span className={`chip-modality-pill is-${x.category}`}>{x.tag}</span>
                <span className="chip-tag">{x.label}</span>
                <code>{x.id}</code>
              </button>
            ))}
          </div>
        </div>
      </section>

      {/* ===============================================================
          BAND 8 — Vibrant Multi-Tensor Closing Band
          =============================================================== */}
      <section className="studio-closing">
        <div className="sticker-band-wrap">
          <TensorSticker id="meme_bias_false" rotate={6} className="stk-pos b8-stk-1" />
        </div>
        <div className="closing-color-bar" aria-hidden="true">
          <span className="is-w" />
          <span className="is-a" />
          <span className="is-g" />
          <span className="is-v" />
          <span className="is-p" />
        </div>
        <div className="studio-closing-inner">
          <span className="studio-closing-mark">Skemora</span>
          <p>Open-source neural architecture explorer running 100% client-side.</p>
          <div className="studio-closing-links">
            <button type="button" onClick={onOpenGallery}>Model Gallery</button>
            <a href="https://github.com/kaushikharsh99/skemora/blob/main/docs/media/demo.mp4" target="_blank" rel="noreferrer">
              Watch Demo <ExternalLinkIcon size={12} />
            </a>
            <a href="https://github.com/kaushikharsh99/skemora" target="_blank" rel="noreferrer">
              GitHub <ExternalLinkIcon size={12} />
            </a>
            <button type="button" onClick={onOpenTheme}>Design System</button>
          </div>
        </div>
      </section>
    </main>
  )
}
