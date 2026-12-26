import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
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
import { PROBE_TAB_DATA, QUICK_COMPARE_PAIRS, type ProbeTab } from './observatoryData'
import { JargonTerm } from './ObservatoryUI'
import FilmStory from '../film/FilmStory'
import '../../styles/observatory.css'

interface SkemoraObservatoryProps {
  onSelect: (id: string, opts?: { view?: '2d' | '3d'; preset?: 1 | 2 | 3; compare?: string }) => void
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

function fmtBytes(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)} GB`
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)} MB`
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)} KB`
  return `${n} B`
}

/**
 * Homepage: the opening text over the standing model, the scroll-driven film
 * (FilmStory), then the launch area with real models.
 */
export default function SkemoraObservatory({
  onSelect,
  onOpenGallery,
  cleanModelId,
  isFullHfUrl,
}: SkemoraObservatoryProps) {
  const searchFormRef = useRef<HTMLFormElement>(null)
  const localFileRef = useRef<HTMLInputElement>(null)

  const [probeTab, setProbeTab] = useState<ProbeTab>('range')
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

  const launchPendingLocal = useCallback(async (view?: '2d' | '3d') => {
    if (!pendingFiles) return
    try {
      const localId = await registerLocalCheckpointFiles(pendingFiles)
      setLocalPreview(null)
      setPendingFiles(null)
      onSelect(localId, view ? { view } : undefined)
    } catch (e: unknown) {
      setErr(e instanceof Error ? e.message : 'Could not register local SafeTensors file.')
    }
  }, [pendingFiles, onSelect])

  const visibleExamples = useMemo(() => {
    if (categoryFilter === 'all') return EXAMPLES
    return EXAMPLES.filter(x => x.category === categoryFilter)
  }, [categoryFilter])

  return (
    <main
      id="main-content"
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
      {/* Full-viewport SafeTensors X-Ray overlay */}
      {localPreview && (
        <div className="obs-xray-backdrop" role="dialog" aria-modal="true" aria-label="Local SafeTensors header inspection">
          <div className="obs-xray-modal obs-panel">
            <div className="obs-local-preview-head">
              <span className="obs-role-pip is-act" />
              <strong>{localPreview.fileName}</strong>
              <button type="button" aria-label="Dismiss preview" onClick={() => { setLocalPreview(null); setPendingFiles(null) }}>
                <CloseIcon size={14} />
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
            <div className="obs-launch-ctas">
              <button type="button" className="obs-btn-cta" onClick={() => void launchPendingLocal('3d')}>
                Inspect in 3D Atlas →
              </button>
              <button type="button" className="obs-btn-bone" onClick={() => void launchPendingLocal('2d')}>
                Inspect in 2D Graph →
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Full-hero drag-and-drop overlay */}
      {isDraggingFile && (
        <div className="obs-drop-veil" role="status">
          <div className="obs-drop-card">
            <UploadIcon size={24} />
            <strong>Drop `.safetensors`, `.gguf`, `.onnx`, `.pt` (+ optional `config.json`)</strong>
            <span>Reads only the 8-byte header prefix locally. Zero upload.</span>
          </div>
        </div>
      )}

      {/* Hidden local file input shared by Hero & Launchpad */}
      <input
        ref={localFileRef}
        type="file"
        accept=".safetensors,.gguf,.onnx,.pt,.pth,.bin,.tflite,.mlmodel,.metadata,.json"
        multiple
        hidden
        onChange={e => {
          void handleLocalDropOrPick(e.target.files, false)
          e.target.value = ''
        }}
      />

      <FilmStory>
        <div className="obs-hero-col">
          <h1 className="obs-display-h1">
            What lives inside an <em className="obs-italic">AI model?</em>
          </h1>
          <p className="obs-hero-copy">
            Take a real AI model apart, all the way down to a single number.
          </p>
          <div className="obs-hero-start">
            <button type="button" className="obs-btn-cta" onClick={() => window.dispatchEvent(new CustomEvent('skemora:jump-act', { detail: 0 }))}>
              Start the tour <span aria-hidden="true">↓</span>
            </button>
            <span>or just scroll</span>
          </div>

          <p id="obs-search-title" className="obs-search-title">Already have a model in mind?</p>
          {/* Front-Door Search & Explore */}
          <form ref={searchFormRef} className="obs-search-form" onSubmit={submitSearch} role="search" aria-labelledby="obs-search-title">
            <div className="obs-search-wrap">
              <SearchIcon size={15} className="obs-search-icon" />
              <input
                role="combobox"
                aria-label="Model search"
                aria-expanded={showSug && sug.length > 0}
                aria-autocomplete="list"
                aria-controls="obs-model-suggestions"
                aria-activedescendant={showSug && idx >= 0 && sug[idx] ? `obs-sug-${idx}` : undefined}
                placeholder="Model name or link"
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
            <button type="submit" className="obs-btn-ghost">
              {loading ? 'Searching…' : 'Explore'}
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

          {err && <p className="obs-error" role="alert">{err}</p>}

          <div className="obs-quick-row" aria-label="Quick-start models">
            <span>Try</span>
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

          <div className="obs-hero-links">
            <button type="button" onClick={onOpenGallery}>Browse {GALLERY_MODELS.length} models</button>
            <button type="button" onClick={() => localFileRef.current?.click()}>Open a model file</button>
          </div>
        </div>
      </FilmStory>

      <section id="act-launch" className="obs-launchpad">
        <div className="obs-launchpad-inner">
          <div className="obs-reveal-grid">
            <div>
              <h2 className="obs-display-h2">Every number you just saw <em className="obs-italic">is real.</em></h2>
              <p className="obs-launch-sub">
                Skemora reads only the tiny <code>18 KB</code> <JargonTerm term="SafeTensors">SafeTensors</JargonTerm> header in your browser, so you see real shapes without downloading gigabytes of weights.
              </p>
              <div className="obs-launch-ctas" style={{ marginTop: 18 }}>
                <button type="button" className="obs-btn-cta" onClick={() => onSelect('Qwen/Qwen3-0.6B', { view: '3d', preset: 3 })}>
                  Open Qwen3-0.6B in 3D
                </button>
                <button type="button" className="obs-btn-bone" onClick={() => onSelect('Qwen/Qwen3-0.6B', { view: '2d', preset: 3 })}>
                  See the 2D diagram
                </button>
                <button type="button" className="obs-btn-ghost" onClick={() => localFileRef.current?.click()}>
                  <UploadIcon size={15} /> Open a file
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

          <div className="obs-compare-strip" aria-label="Quick architecture comparisons">
            {QUICK_COMPARE_PAIRS.map(pair => (
              <button
                key={pair.a + pair.b}
                type="button"
                className="obs-quick-chip"
                onClick={() => onSelect(pair.a, { view: '2d', compare: pair.b })}
              >
                {pair.label}
              </button>
            ))}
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
    </main>
  )
}
