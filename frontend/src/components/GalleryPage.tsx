import { useMemo, useState } from 'react'
import { motion } from 'framer-motion'
import {
  GALLERY_CATEGORIES,
  GALLERY_COLLECTIONS,
  GALLERY_MODELS,
  matchesGalleryCollection,
  type GalleryCategory,
  type GalleryCollectionId,
  type GalleryModelItem,
} from '../data/galleryModels'
import { decodeCompactSubfamilies } from '../modular/subfamilies/index.generated'
import {
  ArrowLeftIcon,
  ArrowRightIcon,
  CloseIcon,
  SearchIcon,
} from '../shared/ui/Icons'

interface GalleryPageProps {
  onSelect: (id: string, opts?: { view?: '2d' | '3d'; preset?: 1 | 2 | 3 }) => void
  onHome: () => void
  cleanModelId?: (raw: string) => string | null
}

function defaultCleanRepoId(raw: string): string | null {
  const s = raw.trim().replace(/^https?:\/\/huggingface\.co\//i, '').replace(/\/+$/, '')
  const parts = s.split('/')
  if (parts.length === 2 && parts[0] && parts[1]) return `${parts[0]}/${parts[1]}`
  return null
}

export default function GalleryPage({ onSelect, onHome, cleanModelId = defaultCleanRepoId }: GalleryPageProps) {
  const [category, setCategory] = useState<GalleryCategory | 'all'>('all')
  const [collection, setCollection] = useState<GalleryCollectionId | null>(null)
  const [query, setQuery] = useState('')
  const [customRepo, setCustomRepo] = useState('')
  const [customErr, setCustomErr] = useState('')

  const counts = useMemo(() => {
    const map = new Map<string, number>()
    map.set('all', GALLERY_MODELS.length)
    for (const item of GALLERY_MODELS) {
      map.set(item.category, (map.get(item.category) ?? 0) + 1)
    }
    return map
  }, [])

  const collectionCounts = useMemo(() => {
    const map = new Map<GalleryCollectionId, number>()
    for (const col of GALLERY_COLLECTIONS) {
      map.set(col.id, GALLERY_MODELS.filter(m => matchesGalleryCollection(m, col.id)).length)
    }
    return map
  }, [])

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    return GALLERY_MODELS.filter(m => {
      if (collection && !matchesGalleryCollection(m, collection)) return false
      if (category !== 'all' && m.category !== category) return false
      if (!q) return true
      return (
        m.name.toLowerCase().includes(q) ||
        m.id.toLowerCase().includes(q) ||
        m.org.toLowerCase().includes(q) ||
        m.badge.toLowerCase().includes(q) ||
        m.mechanism.toLowerCase().includes(q)
      )
    })
  }, [category, collection, query])

  const tierSummary = useMemo(() => {
    const subs = decodeCompactSubfamilies()
    let native = 0
    let template = 0
    let preview = 0
    let optional = 0
    for (const s of subs) {
      if (s.status === 'verified_native') native++
      else if (s.status === 'verified_template') template++
      else if (s.status === 'optional') optional++
      else preview++
    }
    return { native, template, preview, optional }
  }, [])

  const featuredModels = useMemo(() => GALLERY_MODELS.filter(m => m.featured), [])
  const activeCollectionObj = collection
    ? GALLERY_COLLECTIONS.find(c => c.id === collection) ?? null
    : null

  const launchModel = (m: GalleryModelItem, viewOverride?: '2d' | '3d') => {
    onSelect(m.id, {
      view: viewOverride ?? m.defaultView,
      preset: m.defaultPreset,
    })
  }

  const toggleCollection = (id: GalleryCollectionId) => {
    setCategory('all')
    setCollection(prev => (prev === id ? null : id))
  }

  const submitCustomRepo = (e: React.FormEvent) => {
    e.preventDefault()
    const cleaned = cleanModelId(customRepo)
    if (!cleaned) {
      setCustomErr('Enter a valid Hugging Face repo ID (org/model) or URL.')
      return
    }
    setCustomErr('')
    onSelect(cleaned)
  }

  const dirTitle = activeCollectionObj
    ? activeCollectionObj.title
    : category === 'all'
      ? 'All verified architectures'
      : GALLERY_CATEGORIES.find(c => c.id === category)?.label

  return (
    <main className="gallery-page" id="main-content">
      <section className="gallery-hero">
        <div className="gallery-hero-inner">
          <div className="gallery-hero-copy">
            <button type="button" className="gallery-back-btn" onClick={onHome}>
              <ArrowLeftIcon size={14} /> Home
            </button>
            <h1>Model gallery</h1>
            <p className="gallery-hero-lead">
              Browse curated checkpoints across dense LLMs, sparse MoE, vision backbones, VLMs, diffusion pipelines, audio codecs, and spatial models.
            </p>
            <div className="gallery-inline-stats" aria-label="Catalog coverage">
              <span className="gallery-stat-item"><strong>{GALLERY_MODELS.length}</strong> checkpoints</span>
              <span className="gallery-stat-item"><strong>18</strong> families</span>
              <span className="gallery-stat-item"><strong>268</strong> subfamilies</span>
              <span
                className="gallery-stat-item"
                title="Honest subfamily support tiers: native parametric renderers, SafeTensors-backed templates, declarative previews, and optional specs"
              >
                <strong>{tierSummary.native}</strong> native · <strong>{tierSummary.template}</strong> verified templates · <strong>{tierSummary.preview}</strong> preview · <strong>{tierSummary.optional}</strong> optional
              </span>
            </div>
          </div>

          <div className="gallery-hero-search-col">
            <div className="gallery-search-box">
              <SearchIcon size={16} className="gallery-search-icon" />
              <input
                type="search"
                aria-label="Filter model gallery"
                placeholder="Search models, orgs, or mechanisms…"
                value={query}
                onChange={e => setQuery(e.target.value)}
              />
              {query && (
                <button
                  type="button"
                  className="gallery-search-clear"
                  aria-label="Clear gallery filter"
                  onClick={() => setQuery('')}
                >
                  <CloseIcon size={14} />
                </button>
              )}
            </div>
            <p className="gallery-search-hint">
              Try <code>MLA</code>, <code>Qwen3</code>, <code>DeltaNet</code>, <code>U-Net</code>, or <code>RVQ</code>
            </p>
          </div>
        </div>
      </section>

      <div className="gallery-content">
        <section className="gallery-collections" aria-label="Curated collections">
          <div className="gallery-section-head">
            <h2>Collections</h2>
            {collection ? (
              <button
                type="button"
                className="gallery-clear-link"
                onClick={() => setCollection(null)}
              >
                Show all models
              </button>
            ) : (
              <span>Collections overlap across {GALLERY_MODELS.length} unique checkpoints</span>
            )}
          </div>
          <div className="gallery-collection-row">
            {GALLERY_COLLECTIONS.map(col => {
              const active = collection === col.id
              return (
                <button
                  key={col.id}
                  type="button"
                  aria-pressed={active}
                  className={`gallery-collection-card is-${col.role}${active ? ' is-active' : ''}`}
                  onClick={() => toggleCollection(col.id)}
                >
                  <div className="gallery-collection-top">
                    <span className={`gallery-role-dot is-${col.role}`} aria-hidden="true" />
                    <strong>{col.title}</strong>
                    <span className="gallery-collection-count">{collectionCounts.get(col.id) ?? 0}</span>
                  </div>
                  <small>{col.note}</small>
                </button>
              )
            })}
          </div>
        </section>

        <div className="gallery-filter-bar" role="tablist" aria-label="Filter gallery by architecture category">
          {GALLERY_CATEGORIES.map(cat => {
            const active = category === cat.id && !collection
            return (
              <button
                key={cat.id}
                type="button"
                role="tab"
                aria-selected={active}
                className={`gallery-cat-pill is-${cat.role}${active ? ' is-active' : ''}`}
                onClick={() => {
                  setCollection(null)
                  setCategory(cat.id)
                }}
              >
                {active && (
                  <motion.span
                    layoutId="gallery-cat-indicator"
                    className="tab-slide-bg"
                    transition={{ type: 'spring', stiffness: 460, damping: 36 }}
                  />
                )}
                <span className="tab-slide-label">{cat.label}</span>
                <span className="tab-slide-label gallery-cat-count">{counts.get(cat.id) ?? 0}</span>
              </button>
            )
          })}
        </div>

        {category === 'all' && !collection && !query.trim() && (
          <section className="gallery-section" aria-labelledby="gallery-featured-title">
            <div className="gallery-section-head">
              <h2 id="gallery-featured-title">Start here</h2>
              <span>{featuredModels.length} standout architectures</span>
            </div>
            <div className="gallery-featured-grid">
              {featuredModels.map(m => (
                <article key={`feat-${m.id}`} className={`gallery-card is-featured is-${m.role}`}>
                  <div className="gallery-card-top">
                    <span className={`gallery-role-label is-${m.role}`}>
                      <span className={`gallery-role-dot is-${m.role}`} aria-hidden="true" />
                      {m.badge}
                    </span>
                    <span className="gallery-org">{m.org}</span>
                  </div>
                  <button type="button" className="gallery-card-title-btn" onClick={() => launchModel(m)}>
                    <h3>{m.name}</h3>
                    <code className="gallery-repo-id">{m.id}</code>
                  </button>
                  <p className="gallery-mechanism">{m.mechanism}</p>
                  <div className="gallery-card-actions">
                    <button type="button" className="gallery-open-btn" onClick={() => launchModel(m, '2d')}>
                      Open 2D
                    </button>
                    <button type="button" className="gallery-open-btn is-subtle" onClick={() => launchModel(m, '3d')}>
                      3D Atlas
                    </button>
                  </div>
                </article>
              ))}
            </div>
          </section>
        )}

        <section className="gallery-section" aria-labelledby="gallery-dir-title">
          <div className="gallery-section-head">
            <h2 id="gallery-dir-title">{dirTitle}</h2>
            <span>{filtered.length} {filtered.length === 1 ? 'model' : 'models'}</span>
          </div>

          {filtered.length === 0 ? (
            <motion.div
              key="empty"
              className="gallery-empty"
              initial={{ opacity: 0, y: 5 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.16 }}
            >
              <h3>No matching models in the gallery</h3>
              <p>Try a broader keyword or clear your filter to browse all {GALLERY_MODELS.length} curated checkpoints.</p>
              <button
                type="button"
                className="theme-secondary-btn"
                onClick={() => {
                  setQuery('')
                  setCategory('all')
                  setCollection(null)
                }}
              >
                Reset filters
              </button>
            </motion.div>
          ) : (
            <motion.div
              key={`${collection ?? 'all'}-${category}-${query.trim()}`}
              className="gallery-grid"
              initial={{ opacity: 0, y: 5 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.16 }}
            >
              {filtered.map(m => (
                <article key={m.id} className={`gallery-card is-${m.role}`}>
                  <div className="gallery-card-top">
                    <span className={`gallery-role-label is-${m.role}`}>
                      <span className={`gallery-role-dot is-${m.role}`} aria-hidden="true" />
                      {m.badge}
                    </span>
                    <span className="gallery-org">{m.org}</span>
                  </div>
                  <button type="button" className="gallery-card-title-btn" onClick={() => launchModel(m)}>
                    <h3>{m.name}</h3>
                    <code className="gallery-repo-id">{m.id}</code>
                  </button>
                  <p className="gallery-mechanism">{m.mechanism}</p>
                  <div className="gallery-card-actions">
                    <button type="button" className="gallery-open-btn" onClick={() => launchModel(m)}>
                      Open <ArrowRightIcon size={12} />
                    </button>
                    <button type="button" className="gallery-open-btn is-subtle" onClick={() => launchModel(m, '3d')}>
                      3D
                    </button>
                  </div>
                </article>
              ))}
            </motion.div>
          )}
        </section>

        <section className="gallery-custom-bar" aria-label="Open any Hugging Face repository">
          <div className="gallery-custom-copy">
            <strong>Don’t see your checkpoint?</strong>
            <span>Paste any public Hugging Face repo ID or URL to inspect its headers directly.</span>
          </div>
          <form className="gallery-custom-form" onSubmit={submitCustomRepo}>
            <input
              type="text"
              aria-label="Custom Hugging Face repository ID"
              placeholder="Model name or link"
              value={customRepo}
              onChange={e => {
                setCustomRepo(e.target.value)
                setCustomErr('')
              }}
            />
            <button type="submit" className="gallery-open-btn">
              Inspect
            </button>
          </form>
          {customErr && <p className="gallery-custom-err" role="alert">{customErr}</p>}
        </section>
      </div>
    </main>
  )
}
