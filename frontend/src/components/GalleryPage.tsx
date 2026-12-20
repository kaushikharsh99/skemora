import { useMemo, useState } from 'react'
import {
  GALLERY_CATEGORIES,
  GALLERY_MODELS,
  type GalleryCategory,
  type GalleryModelItem,
} from '../data/galleryModels'
import {
  ArrowLeftIcon,
  ArrowRightIcon,
  CloseIcon,
  SearchIcon,
} from '../shared/ui/Icons'

interface GalleryPageProps {
  onSelect: (id: string, opts?: { view?: '2d' | '3d'; preset?: 1 | 2 | 3 }) => void
  onHome: () => void
}

export default function GalleryPage({ onSelect, onHome }: GalleryPageProps) {
  const [category, setCategory] = useState<GalleryCategory | 'all'>('all')
  const [query, setQuery] = useState('')

  const counts = useMemo(() => {
    const map = new Map<string, number>()
    map.set('all', GALLERY_MODELS.length)
    for (const item of GALLERY_MODELS) {
      map.set(item.category, (map.get(item.category) ?? 0) + 1)
    }
    return map
  }, [])

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    return GALLERY_MODELS.filter(m => {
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
  }, [category, query])

  const featuredModels = useMemo(() => GALLERY_MODELS.filter(m => m.featured), [])

  const launchModel = (m: GalleryModelItem, viewOverride?: '2d' | '3d') => {
    onSelect(m.id, {
      view: viewOverride ?? m.defaultView,
      preset: m.defaultPreset,
    })
  }

  return (
    <main className="gallery-page">
      <section className="gallery-hero">
        <div className="gallery-hero-inner">
          <div className="gallery-hero-copy">
            <button type="button" className="gallery-back-btn" onClick={onHome}>
              <ArrowLeftIcon size={13} /> Back to Home
            </button>
            <h1>Model Gallery</h1>
            <p>
              Pick any verified Hugging Face architecture across dense LLMs, MoE, encoders, vision backbones, VLMs, diffusion pipelines, audio codecs, and spatial models—or paste your own repo ID anytime.
            </p>
            <div className="gallery-search-box">
              <SearchIcon size={16} className="gallery-search-icon" />
              <input
                type="search"
                aria-label="Filter model gallery"
                placeholder="Search models, orgs, or mechanisms..."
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
          </div>

          <div className="gallery-hero-summary">
            <div className="gallery-stat-chip">
              <strong>{GALLERY_MODELS.length}</strong>
              <span>Verified checkpoints</span>
            </div>
            <div className="gallery-stat-chip">
              <strong>18</strong>
              <span>Model families</span>
            </div>
            <div className="gallery-stat-chip">
              <strong>268</strong>
              <span>Subfamilies</span>
            </div>
          </div>
        </div>
      </section>

      <div className="gallery-content">
        {/* Category Pill Bar */}
        <div className="gallery-filter-bar" role="tablist" aria-label="Filter gallery by architecture category">
          {GALLERY_CATEGORIES.map(cat => {
            const active = category === cat.id
            return (
              <button
                key={cat.id}
                type="button"
                role="tab"
                aria-selected={active}
                className={`gallery-cat-pill is-${cat.role}${active ? ' is-active' : ''}`}
                onClick={() => setCategory(cat.id)}
              >
                <span>{cat.label}</span>
                <span className="gallery-cat-count">{counts.get(cat.id) ?? 0}</span>
              </button>
            )
          })}
        </div>

        {/* Featured Strip when browsing All with empty search */}
        {category === 'all' && !query.trim() && (
          <section className="gallery-section" aria-labelledby="gallery-featured-title">
            <div className="gallery-section-head">
              <h2 id="gallery-featured-title">Featured Architectures</h2>
              <span>6 featured highlights</span>
            </div>
            <div className="gallery-featured-grid">
              {featuredModels.slice(0, 6).map(m => (
                <article key={`feat-${m.id}`} className={`gallery-card is-featured is-${m.role}`}>
                  <div className="gallery-card-top">
                    <span className={`gallery-badge is-${m.role}`}>{m.badge}</span>
                    <span className="gallery-org">{m.org}</span>
                  </div>
                  <h3>{m.name}</h3>
                  <code className="gallery-repo-id">{m.id}</code>
                  <p className="gallery-mechanism">{m.mechanism}</p>
                  <div className="gallery-card-actions">
                    <button type="button" className="gallery-open-btn" onClick={() => launchModel(m, '2d')}>
                      Open 2D
                    </button>
                    <button type="button" className="gallery-open-btn is-subtle" onClick={() => launchModel(m, '3d')}>
                      3D Atlas <ArrowRightIcon size={12} />
                    </button>
                  </div>
                </article>
              ))}
            </div>
          </section>
        )}

        {/* Full Filtered Directory */}
        <section className="gallery-section" aria-labelledby="gallery-dir-title">
          <div className="gallery-section-head">
            <h2 id="gallery-dir-title">
              {category === 'all'
                ? 'All Verified Architectures'
                : GALLERY_CATEGORIES.find(c => c.id === category)?.label}
            </h2>
            <span>{filtered.length} {filtered.length === 1 ? 'model' : 'models'}</span>
          </div>

          {filtered.length === 0 ? (
            <div className="gallery-empty">
              <h3>No matching models in the gallery</h3>
              <p>Try a broader keyword or clear your filter to browse all {GALLERY_MODELS.length} curated checkpoints.</p>
              <button
                type="button"
                className="theme-secondary-btn"
                onClick={() => {
                  setQuery('')
                  setCategory('all')
                }}
              >
                Reset filters
              </button>
            </div>
          ) : (
            <div className="gallery-grid">
              {filtered.map(m => (
                <article key={m.id} className={`gallery-card is-${m.role}`}>
                  <div className="gallery-card-top">
                    <span className={`gallery-badge is-${m.role}`}>{m.badge}</span>
                    <span className="gallery-org">{m.org}</span>
                  </div>
                  <h3>{m.name}</h3>
                  <code className="gallery-repo-id">{m.id}</code>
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
            </div>
          )}
        </section>

        <p className="gallery-footnote">
          Showing {GALLERY_MODELS.length} popular checkpoints from Skemora&apos;s verified 18-family, 268-subfamily engine. Any public Hugging Face checkpoint can also be pasted directly into the search bar on the homepage.
        </p>
      </div>
    </main>
  )
}
