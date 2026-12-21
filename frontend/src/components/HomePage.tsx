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
  SearchIcon,
  UploadIcon,
} from '../shared/ui/Icons'
import AttentionPlayground from './AttentionPlayground'
import FieldHeroScene from './FieldHeroScene'
import TensorStack3D from './TensorStack3D'
import { TensorSticker, type StickerId } from './TensorStickers'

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
    caption: string
    meta: string
    light: string
    dark: string
    model: string
    view?: '2d' | '3d'
    preset?: 1 | 2 | 3
    alt: string
  }
> = {
  tour: {
    label: 'Walkthrough',
    caption: 'Qwen3 0.6B — RoPE, Q/K/V projections, and causal attention step by step',
    meta: 'Step 9 of 22',
    light: '/media/showcase-tour.jpg',
    dark: '/media/showcase-tour-dark.jpg',
    model: 'Qwen/Qwen3-0.6B',
    preset: 3,
    alt: 'Skemora forward-pass walkthrough showing RoPE and causal attention tensors in 3D',
  },
  '2d': {
    label: '2D diagram',
    caption: 'Qwen3 0.6B — Flat vector graph with residual rails and verified dimensions',
    meta: 'Overview to deep',
    light: '/media/showcase-2d.jpg',
    dark: '/media/showcase-2d-dark.jpg',
    model: 'Qwen/Qwen3-0.6B',
    view: '2d',
    alt: 'Skemora 2D architecture diagram showing attention, RMSNorm, residual rails, and shapes',
  },
  '3d': {
    label: '3D atlas',
    caption: 'Qwen3 0.6B — Proportional WebGL2 3D attention, MLP, and residual blocks',
    meta: 'WebGL2 proportional',
    light: '/media/showcase-3d.jpg',
    dark: '/media/showcase-3d-dark.jpg',
    model: 'Qwen/Qwen3-0.6B',
    view: '3d',
    preset: 3,
    alt: 'Skemora WebGL2 3D tensor atlas showing proportional attention, MLP, and residual blocks',
  },
}

const PROBE_SNIPPETS: Record<ProbeTab, { title: string; bytes: string; lines: { key: string; val: string; role: string }[] }> = {
  range: {
    title: 'HTTP Range header read (illustrative slice)',
    bytes: '18,431 B of 14.2 GB',
    lines: [
      { key: 'layers.0.self_attn.q_proj.weight', val: 'BF16 [4096, 4096]', role: 'weight' },
      { key: 'layers.0.self_attn.k_proj.weight', val: 'BF16 [1024, 4096]', role: 'act' },
      { key: 'layers.0.input_layernorm.weight', val: 'BF16 [4096]', role: 'agg' },
      { key: 'layers.0.mlp.gate_proj.weight', val: 'BF16 [12288, 4096]', role: 'weight' },
    ],
  },
  index: {
    title: 'model.safetensors.index.json',
    bytes: 'Resolved in browser memory',
    lines: [
      { key: 'metadata.total_size', val: '14,218,342,400 B', role: 'io' },
      { key: 'weight_map["layers.0.*"]', val: 'shard-00001', role: 'weight' },
      { key: 'weight_map["visual.*"]', val: 'shard-00003', role: 'vision' },
      { key: 'weight_map["lm_head.weight"]', val: 'tied to embed', role: 'adapter' },
    ],
  },
  config: {
    title: 'config.json runtime scalars',
    bytes: 'Fused with SafeTensors headers',
    lines: [
      { key: 'num_attention_heads', val: '32 Q heads', role: 'weight' },
      { key: 'num_key_value_heads', val: '8 KV heads (4:1)', role: 'act' },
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
    body: 'Paired coordinates turn by a position-dependent angle so dot products encode relative distance.',
  },
  {
    id: 'gqa',
    label: 'GQA',
    role: 'weight',
    formula: 'softmax(Q K^T / sqrt(d)) V',
    title: 'Share key and value heads across query groups',
    body: 'Grouped-query attention cuts KV cache memory while letting every query head attend to context.',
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
  { id: 'agg', label: 'Norm / gate', note: 'RMSNorm, Softmax, gates' },
  { id: 'vision', label: 'Vision', note: 'Patchify & ViT blocks' },
  { id: 'adapter', label: 'Projector', note: 'Cross-modal bridges' },
  { id: 'io', label: 'Tokens / IO', note: 'Embeds & logits' },
] as const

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
  const [heroPreview, setHeroPreview] = useState<HeroPreviewKey>('tour')
  const [probeTab, setProbeTab] = useState<ProbeTab>('range')
  const [depthTab, setDepthTab] = useState<DepthTab>('deep')
  const [activeStop, setActiveStop] = useState(3)
  const [showStickers, setShowStickers] = useState(false)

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
  const preview = HERO_PREVIEWS[heroPreview]
  const currentStop = WALKTHROUGH_STOPS[activeStop]
  const probe = PROBE_SNIPPETS[probeTab]

  return (
    <main className="poster-home">
      {/* ===============================================================
          BAND 1 — Monumental Horizon Poster Hero (Calm Negative Space)
          =============================================================== */}
      <section className="poster-hero">
        <FieldHeroScene isDark={isDark} imageSrc="/media/hero-field-light.webp" />

        <div className="poster-sky-mark" aria-hidden="true">
          <span>skemora</span>
          <span className="poster-sky-sep">/</span>
          <span>18 families · 268 subfamilies</span>
        </div>

        <div className="poster-hero-grid">
          <div className="poster-hero-left">
            <h1 className="poster-display-h1">
              <span>what</span>
              <span>lives</span>
              <span>inside</span>
              <span>a model?</span>
            </h1>

            <div className="poster-depth-col" aria-hidden="true">
              {'depth'.split('').map(ch => (
                <span key={ch}>{ch}</span>
              ))}
            </div>
          </div>

          <div className="poster-hero-right">
            <aside className="poster-hero-whisper" aria-label="Introduction">
              <p>
                perhaps a map<br />
                of every tensor<br />
                inside the weights
              </p>
            </aside>

            <div className="poster-hero-controls">
              <form className="search poster-search" ref={searchFormRef} onSubmit={submit} role="search">
                <div className="search-input-wrap">
                  <SearchIcon size={16} className="studio-search-icon" />
                  <input
                    role="combobox"
                    aria-label="Model search"
                    aria-expanded={showSug && sug.length > 0}
                    aria-autocomplete="list"
                    aria-controls="home-model-suggestions"
                    aria-activedescendant={showSug && idx >= 0 && sug[idx] ? `home-sug-${idx}` : undefined}
                    placeholder="org/model or HF URL"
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
                  {loading ? 'Searching' : 'Explore'}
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
              <div className="poster-hero-action-row">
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

              <div className="poster-quick-picks" aria-label="Quick-start models">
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
            </div>
          </div>
        </div>
      </section>

      {/* ===============================================================
          BAND 1.5 — Live Studio Viewport (Quiet Hairline Frame)
          =============================================================== */}
      <section className="poster-stage-band">
        <div className="poster-stage-wrap">
          <div className="poster-stage-bar">
            <div className="specimen-stage-corner-tabs poster-tabs" role="tablist" aria-label="Preview studio mode">
              {(['tour', '2d', '3d'] as HeroPreviewKey[]).map(key => (
                <button
                  key={key}
                  type="button"
                  role="tab"
                  aria-selected={heroPreview === key}
                  className={`poster-tab${heroPreview === key ? ' is-active' : ''}`}
                  onClick={() => setHeroPreview(key)}
                >
                  {HERO_PREVIEWS[key].label}
                </button>
              ))}
            </div>
            <span className="poster-stage-meta">{preview.meta}</span>
          </div>

          <div className="poster-stage-frame">
            <button
              type="button"
              className="poster-stage-img-btn"
              onClick={() => onSelect(preview.model, { view: preview.view, preset: preview.preset })}
              aria-label={`Open ${preview.label} for ${preview.model}`}
            >
              <img
                key={`${heroPreview}-${theme}`}
                src={isDark ? preview.dark : preview.light}
                alt={preview.alt}
                className="studio-preview-img"
              />
            </button>
            <div className="poster-stage-foot">
              <p>{preview.caption}</p>
              <button
                type="button"
                className="poster-btn-primary"
                onClick={() => onSelect(preview.model, { view: preview.view, preset: preview.preset })}
              >
                Open {preview.label.toLowerCase()} <ArrowRightIcon size={15} />
              </button>
            </div>
          </div>
        </div>
      </section>

      {/* ===============================================================
          BAND 2 — Layer 01: Header Probe
          =============================================================== */}
      <section className="poster-band">
        <div className="poster-band-inner poster-split">
          <div className="poster-visual-col">
            <TensorStack3D activeTab={probeTab} />
          </div>

          <div className="poster-copy-col">
            <span className="poster-index">01 · Header probe</span>
            <h2>Read exact tensor shapes without downloading weights</h2>
            <p>
              Skemora fetches <code>config.json</code> and issues bounded HTTP <code>Range</code> requests for SafeTensors headers only. Local checkpoints stay in browser memory via file slicing.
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
                    {t === 'range' ? 'Range slice' : t === 'index' ? 'index.json' : 'config.json'}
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
          BAND 3 — Layer 02: 2D Vector Graph
          =============================================================== */}
      <section className="poster-band is-tinted">
        <div className="poster-band-inner poster-split is-reverse">
          <div className="poster-visual-col">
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
                      <strong>Attention and RMSNorm</strong>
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
                      <code>BF16 · Verified header</code>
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

          <div className="poster-copy-col">
            <span className="poster-index">02 · 2D vector graph</span>
            <h2>Unfold a layer from macro spine to atomic math</h2>
            <p>
              Start at a clean overview, expand into attention and MLP modules, or drill straight into projections, residual rails, and MoE routing insets. Export flat vector SVG or PNG from any preset.
            </p>
            <div className="story-btn-row">
              <button
                type="button"
                className="poster-btn-primary"
                onClick={() => onSelect('Qwen/Qwen4-35B-A3B', { view: '2d' })}
              >
                Open Qwen4 in 2D <ArrowRightIcon size={15} />
              </button>
              <button type="button" className="poster-btn-secondary" onClick={onOpenGallery}>
                Browse gallery
              </button>
            </div>
          </div>
        </div>
      </section>

      {/* ===============================================================
          BAND 4 — Layer 03: 3D Tensor Atlas
          =============================================================== */}
      <section className="poster-band">
        <div className="poster-band-inner poster-split">
          <div className="poster-visual-col">
            <figure className="story-shot-frame">
              <img
                src={isDark ? '/media/tour-zoom-dark.jpg' : '/media/tour-zoom-light.jpg'}
                alt="ViT-Base (google/vit-base-patch16-224) rendered in Skemora WebGL2 3D Tensor Atlas"
              />
              <figcaption className="poster-shot-cap">
                ViT-Base in 3D · 16×16 patches on a 14×14 grid into 197 × 768 tokens across 12 layers
              </figcaption>
            </figure>
            <div className="story-role-legend">
              {ROLE_LEGEND.map(r => (
                <div key={r.id} className="story-legend-item">
                  <span className={`story-legend-dot is-${r.id}`} />
                  <div>
                    <strong>{r.label}</strong>
                    <small>{r.note}</small>
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="poster-copy-col">
            <span className="poster-index">03 · 3D tensor atlas</span>
            <h2>Every dimension keeps its true proportion in 3D</h2>
            <p>
              The WebGL2 Tensor Atlas maps matrix shapes directly onto chamfered volumes divided every 256 cells. Consistent role colors let LLMs, VLMs, vision towers, and U-Nets read through one visual language.
            </p>
            <div className="story-btn-row">
              <button
                type="button"
                className="poster-btn-primary"
                onClick={() => onSelect('google/vit-base-patch16-224', { view: '3d', preset: 2 })}
              >
                Open ViT-Base in 3D <ArrowRightIcon size={15} />
              </button>
              <button type="button" className="poster-btn-secondary" onClick={onOpenGallery}>
                Model gallery
              </button>
            </div>
          </div>
        </div>
      </section>

      {/* ===============================================================
          BAND 5 — Layer 04: Forward-Pass Walkthrough
          =============================================================== */}
      <section className="poster-band is-tinted">
        <div className="poster-band-inner">
          <div className="poster-section-head">
            <span className="poster-index">04 · Forward pass</span>
            <h2>Follow a forward pass one step at a time</h2>
            <p>
              Switch between the 3D walkthrough and step cards without losing your place. Animations illustrate data flow using parsed model dimensions rather than executing weights.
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
                className="poster-btn-primary"
                onClick={() => onSelect('Qwen/Qwen3-0.6B', { preset: 3 })}
              >
                Launch Qwen3 0.6B <ArrowRightIcon size={15} />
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
                  <span className="walk-3d-pill">{currentStop.label}</span>
                  <code>{currentStop.formula}</code>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ===============================================================
          BAND 6 — Interactive Attention Mask Lab
          =============================================================== */}
      <section className="poster-band">
        <div className="poster-band-inner">
          <AttentionPlayground />
        </div>
      </section>

      {/* ===============================================================
          BAND 7 — Curated Checkpoints
          =============================================================== */}
      <section className="poster-band is-tinted" id="explore">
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
                  ['vision', 'Pure Vision'],
                  ['vlm', 'Vision-Language (VLMs)'],
                  ['media', 'Diffusion & Audio'],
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
              <button type="button" className="poster-btn-primary" onClick={onOpenGallery}>
                Full gallery ({GALLERY_MODELS.length}) <ArrowRightIcon size={15} />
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

          {/* Tucked optional Field Sticker Sheet — keeps hero calm & preserves all 36 stickers */}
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
          BAND 8 — Quiet Closing Footer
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
