import { useEffect, useState, useRef } from 'react'
import { useTheme } from './theme'
import DiagramView from './visualization/diagram/DiagramView'
import HomePage from './components/HomePage'
import GalleryPage from './components/GalleryPage'
import ThemePage from './components/ThemePage'
import { searchModels } from './shared/api/api'
import { EXAMPLES, type CuratedExample } from './data/curatedModels'
export { EXAMPLES, type CuratedExample }
import {
  ArrowLeftIcon,
  BrandLogoIcon,
  CloseIcon,
  ExternalLinkIcon,
  GridIcon,
  SearchIcon,
} from './shared/ui/Icons'

import { GALLERY_MODELS } from './data/galleryModels'

export function cleanModelId(raw: string): string | null {
  let s = raw.trim()
  if (!s) return null
  s = s.replace(/^https?:\/\/huggingface\.co\//i, '')
  s = s.replace(/^huggingface\.co\//i, '')
  s = s.replace(/\/(?:tree|blob)\/[^/]+(?:\/.*)?$/i, '')
  s = s.replace(/\/+$/, '')
  const parts = s.split('/')
  if (parts.length === 2 && parts[0] && parts[1]) {
    return `${parts[0]}/${parts[1]}`
  }
  if (parts.length === 1 && parts[0] && !parts[0].includes(' ')) {
    return parts[0]
  }
  return null
}

function isFullHfUrl(raw: string): boolean {
  const s = raw.trim()
  return /^https?:\/\//i.test(s) || /^huggingface\.co\//i.test(s)
}

type AppView = 'home' | 'gallery' | 'theme'

function parseRouteFromLocation(): { model: string | null; view: AppView } {
  const params = new URLSearchParams(window.location.search)
  const m = params.get('model')
  if (m) return { model: m, view: 'home' }
  const v = params.get('view')
  if (v === 'gallery') return { model: null, view: 'gallery' }
  if (v === 'theme') return { model: null, view: 'theme' }
  const path = window.location.pathname.replace(/^\/+/, '').replace(/\/+$/, '')
  if (path === 'gallery') return { model: null, view: 'gallery' }
  if (path === 'theme') return { model: null, view: 'theme' }
  if (path && path.includes('/') && !path.includes('.')) {
    return { model: path, view: 'home' }
  }
  return { model: null, view: 'home' }
}

export default function App() {
  const { theme, toggleTheme } = useTheme()
  const [route, setRoute] = useState<{ model: string | null; view: AppView }>(parseRouteFromLocation)
  const { model, view } = route

  useEffect(() => {
    const onPop = () => setRoute(parseRouteFromLocation())
    window.addEventListener('popstate', onPop)
    return () => window.removeEventListener('popstate', onPop)
  }, [])

  const selectModel = (id: string | null, opts?: { view?: '2d' | '3d'; preset?: 1 | 2 | 3 }) => {
    setRoute({ model: id, view: 'home' })
    const url = new URL(window.location.href)
    if (url.pathname === '/gallery' || url.pathname === '/theme') url.pathname = '/'
    if (id) {
      url.searchParams.set('model', id)
      // A different model starts at Standard spacing: never restore the previous model's spacing from the URL.
      if (id !== model) url.searchParams.delete('spacing')
      if (opts?.view) url.searchParams.set('view', opts.view)
      else url.searchParams.delete('view')
      if (opts?.preset) url.searchParams.set('preset', String(opts.preset))
      else url.searchParams.delete('preset')
    } else {
      url.searchParams.delete('model')
      url.searchParams.delete('view')
      url.searchParams.delete('spacing')
      url.searchParams.delete('preset')
      url.searchParams.delete('layer')
      url.searchParams.delete('vlayer')
      url.searchParams.delete('stage')
      url.searchParams.delete('node')
      url.searchParams.delete('focus')
      url.searchParams.delete('expanded')
      url.searchParams.delete('collapsed')
    }
    window.history.pushState(null, '', `${url.pathname}${url.search}${url.hash}`)
    if (!id) window.scrollTo({ top: 0, behavior: 'auto' })
  }

  const openView = (nextView: 'gallery' | 'theme') => {
    setRoute({ model: null, view: nextView })
    const url = new URL(window.location.href)
    if (url.pathname === '/gallery' || url.pathname === '/theme') url.pathname = '/'
    url.searchParams.delete('model')
    url.searchParams.delete('preset')
    url.searchParams.set('view', nextView)
    window.history.pushState(null, '', `${url.pathname}${url.search}`)
    window.scrollTo({ top: 0, behavior: 'auto' })
  }

  return (
    <div className={`app-shell${model ? ' is-viewer' : ''}`}>
      <header className="nav">
        <div className="nav-left">
          <a
            href="#"
            className="brand"
            onClick={e => {
              e.preventDefault()
              selectModel(null)
            }}
          >
            <span className="brand-mark" aria-hidden="true">
              <BrandLogoIcon size={22} />
            </span>
            <span className="brand-name">Skemora</span>
          </a>
        </div>

        <nav className="nav-links">
          <button
            type="button"
            className={`nav-link-btn nav-gallery-pill${!model && view === 'gallery' ? ' is-active' : ''}`}
            onClick={() => openView('gallery')}
          >
            <GridIcon size={13} />
            <span>Gallery</span>
            <span className="nav-gallery-count">{GALLERY_MODELS.length}</span>
          </button>
          <button
            type="button"
            className="theme-toggle"
            onClick={toggleTheme}
            aria-label={theme === 'dark' ? 'Light mode' : 'Dark mode'}
            aria-pressed={theme === 'dark'}
          >
            {theme === 'dark' ? 'Light mode' : 'Dark mode'}
          </button>
          <a
            href="https://github.com/kaushikharsh99/skemora"
            target="_blank"
            rel="noreferrer"
            className="github-nav-link"
          >
            GitHub <ExternalLinkIcon size={12} />
          </a>
        </nav>
      </header>

      {model ? (
        <Viewer model={model} onSelectModel={selectModel} onHome={() => selectModel(null)} />
      ) : view === 'gallery' ? (
        <GalleryPage onSelect={selectModel} onHome={() => selectModel(null)} cleanModelId={cleanModelId} />
      ) : view === 'theme' ? (
        <ThemePage onHome={() => selectModel(null)} />
      ) : (
        <HomePage
          onSelect={selectModel}
          onOpenGallery={() => openView('gallery')}
          onOpenTheme={() => openView('theme')}
          cleanModelId={cleanModelId}
          isFullHfUrl={isFullHfUrl}
        />
      )}
    </div>
  )
}

function Viewer({
  model,
  onSelectModel,
  onHome,
}: {
  model: string
  onSelectModel: (id: string) => void
  onHome: () => void
}) {
  const [quickSearch, setQuickSearch] = useState('')
  const [quickSug, setQuickSug] = useState<Array<{ id: string; author?: string; pipeline_tag?: string }>>([])
  const [quickIdx, setQuickIdx] = useState(-1)
  const [showSearchDropdown, setShowSearchDropdown] = useState(false)
  const [mobileSwitcherOpen, setMobileSwitcherOpen] = useState(false)
  const quickSearchRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const trimmed = quickSearch.trim()
    if (!trimmed || isFullHfUrl(trimmed)) {
      setQuickSug([])
      return
    }
    const c = new AbortController()
    const t = setTimeout(() => {
      searchModels(trimmed, c.signal)
        .then(res => {
          setQuickSug(res)
          setQuickIdx(-1)
        })
        .catch(() => {})
    }, 250)
    return () => {
      clearTimeout(t)
      c.abort()
    }
  }, [quickSearch])

  useEffect(() => {
    const onDocDown = (e: MouseEvent) => {
      if (quickSearchRef.current && !quickSearchRef.current.contains(e.target as Node)) {
        setShowSearchDropdown(false)
      }
    }
    document.addEventListener('mousedown', onDocDown)
    return () => document.removeEventListener('mousedown', onDocDown)
  }, [])

  const commitQuickSwitch = (targetId: string | null) => {
    if (!targetId) return
    onSelectModel(targetId)
    setQuickSearch('')
    setQuickIdx(-1)
    setShowSearchDropdown(false)
    setMobileSwitcherOpen(false)
  }

  return (
    <main className="viewer-layout">
      <div className={`viewer-top-bar${mobileSwitcherOpen ? ' is-mobile-switcher-open' : ''}`}>
        <div className="viewer-model-meta">
          <button type="button" className="btn-back-home" onClick={onHome} title="Return to home">
            <ArrowLeftIcon size={13} /> Models
          </button>
          <div className="viewer-model-title-wrap">
            <span className="viewer-model-id" title={model}>{model}</span>
          </div>
          <button
            type="button"
            className="mobile-switch-model-btn"
            aria-label={mobileSwitcherOpen ? 'Close model switcher' : 'Switch model'}
            aria-expanded={mobileSwitcherOpen}
            onClick={() => setMobileSwitcherOpen(v => !v)}
          >
            {mobileSwitcherOpen ? <CloseIcon size={14} /> : <SearchIcon size={14} />}
          </button>

          <div className="quick-switcher-wrap" ref={quickSearchRef}>
            <input
              type="search"
              role="combobox"
              aria-label="Switch model"
              aria-expanded={showSearchDropdown && quickSug.length > 0}
              aria-autocomplete="list"
              aria-controls="quick-switcher-listbox"
              aria-activedescendant={showSearchDropdown && quickIdx >= 0 && quickSug[quickIdx] ? `quick-sug-${quickIdx}` : undefined}
              placeholder="Switch model (e.g. google/vit-base-patch16-224)..."
              value={quickSearch}
              onChange={e => {
                setQuickSearch(e.target.value)
                setShowSearchDropdown(true)
              }}
              onFocus={() => setShowSearchDropdown(true)}
              onKeyDown={e => {
                if (e.key === 'Escape') {
                  setShowSearchDropdown(false)
                  setQuickIdx(-1)
                  return
                }
                if (e.key === 'ArrowDown' && quickSug.length > 0) {
                  e.preventDefault()
                  setShowSearchDropdown(true)
                  setQuickIdx(prev => Math.min(prev + 1, quickSug.length - 1))
                  return
                }
                if (e.key === 'ArrowUp' && quickSug.length > 0) {
                  e.preventDefault()
                  setQuickIdx(prev => Math.max(prev - 1, -1))
                  return
                }
                if (e.key === 'Enter') {
                  e.preventDefault()
                  if (quickIdx >= 0 && quickSug[quickIdx]) {
                    commitQuickSwitch(quickSug[quickIdx].id)
                  } else {
                    const cleaned = cleanModelId(quickSearch)
                    if (cleaned) commitQuickSwitch(cleaned)
                  }
                }
              }}
              className="quick-switcher-input"
            />
            {showSearchDropdown && quickSug.length > 0 && (
              <ul id="quick-switcher-listbox" className="quick-switcher-dropdown" role="listbox" aria-label="Quick model suggestions">
                {quickSug.map((s, i) => (
                  <li
                    key={s.id}
                    id={`quick-sug-${i}`}
                    role="option"
                    aria-selected={i === quickIdx}
                    className={i === quickIdx ? 'is-highlighted' : ''}
                    onMouseDown={() => commitQuickSwitch(s.id)}
                  >
                    <b>{s.id}</b>
                    <small>{s.author || ''}{s.pipeline_tag ? ` · ${s.pipeline_tag}` : ''}</small>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      </div>

      <div className="viewer-content">
        <DiagramView key={model} model={model} />
      </div>
    </main>
  )
}
