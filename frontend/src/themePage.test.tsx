import { describe, it, expect, beforeEach } from 'vitest'
import { createRoot } from 'react-dom/client'
import { act } from 'react'
import App from './App'
import { GALLERY_MODELS } from './data/galleryModels'
import { ATLAS_COLORS } from './visualization/diagram/atlas/core'
import { CHAPTERS } from './components/film/filmScript'
import { previewSafeTensorsHeaderFromFiles } from './engine/structural/localCheckpoint'

describe('Tungsten Optical Observatory, Model Gallery & Theme Guide', () => {
  beforeEach(() => {
    ;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
    window.history.replaceState(null, '', '/')
  })

  it('shows Gallery and ⌘K search trigger (not Theme) in the top bar and maintains equal balanced grids', async () => {
    const container = document.createElement('div')
    document.body.appendChild(container)
    const root = createRoot(container)

    await act(async () => {
      root.render(<App />)
    })

    const navButtons = Array.from(container.querySelectorAll<HTMLButtonElement>('header nav button'))
    const navLabels = navButtons.map(b => b.textContent?.trim() ?? '')
    expect(navLabels.some(l => l.startsWith('Gallery'))).toBe(true)
    expect(navLabels.some(l => l.includes('Search model'))).toBe(true)
    expect(navLabels).not.toContain('Theme')

    await act(async () => {
      navButtons.find(b => b.textContent?.trim().startsWith('Gallery'))!.click()
    })

    expect(window.location.search).toContain('view=gallery')
    expect(container.querySelector('.gallery-page h1')?.textContent).toBe('Model gallery')
    expect(container.querySelectorAll('.gallery-grid .gallery-card').length).toBe(GALLERY_MODELS.length)
    // Balanced 3x3 Start here (9 featured models, zero orphans) & 3x2 Collections
    expect(container.querySelectorAll('.gallery-featured-grid .gallery-card').length).toBe(9)
    expect(container.querySelectorAll('.gallery-collection-row .gallery-collection-card').length).toBe(6)
    expect(container.textContent).toContain('Collections overlap across')

    // Filter by Audio & Speech
    const audioTab = Array.from(container.querySelectorAll<HTMLButtonElement>('.gallery-cat-pill'))
      .find(b => b.textContent?.includes('Audio & Speech'))!
    await act(async () => audioTab.click())
    const audioText = container.querySelector('.gallery-grid')?.textContent ?? ''
    expect(audioText).toContain('Whisper v3 Turbo')
    expect(audioText).not.toContain('FLUX.1 dev')

    // Search filter
    const input = container.querySelector<HTMLInputElement>('input[aria-label="Filter model gallery"]')!
    const proto = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')
    await act(async () => {
      proto?.set?.call(input, 'ChatTTS')
      input.dispatchEvent(new Event('input', { bubbles: true }))
    })
    expect(container.querySelectorAll('.gallery-grid .gallery-card').length).toBe(1)
    expect(container.querySelector('.gallery-grid')?.textContent).toContain('2Noise/ChatTTS')

    // Back home
    await act(async () => {
      container.querySelector<HTMLButtonElement>('.gallery-back-btn')!.click()
    })
    expect(container.querySelector('.obs-home')).not.toBeNull()

    await act(async () => root.unmount())
    container.remove()
  })

  it('renders the hero, the scroll-driven film with its chapters, and the 18-card launchpad', async () => {
    const container = document.createElement('div')
    document.body.appendChild(container)
    const root = createRoot(container)

    await act(async () => {
      root.render(<App />)
    })

    // Zero raster images, zero duplicate standalone Attention Mask section, zero clutter panels
    expect(container.querySelectorAll('img').length).toBe(0)
    expect(container.querySelector('.attn-play')).toBeNull()
    expect(container.querySelector('.obs-field-notes')).toBeNull()
    expect(container.textContent).not.toContain('Tensor Field Notes')
    expect(container.textContent).not.toContain('Watch demo')
    expect(container.querySelectorAll('.obs-launch-grid .obs-launch-card').length).toBe(18) // balanced 3x6
    expect(container.querySelector('.obs-chapter-rail')).toBeNull()
    expect(container.querySelector('.obs-telemetry-hud')).toBeNull()
    // The hero stands inside the film, above the first chapter
    expect(container.querySelector('.film .film-hero h1')?.textContent).toBe('What lives inside an AI model?')
    expect(container.querySelector('.film .film-stage')).not.toBeNull()
    // One main action, then search
    expect(Array.from(container.querySelectorAll('.film-hero .obs-btn-cta')).map(b => b.textContent)).toEqual(['Start the tour ↓'])
    expect(container.querySelector('.film-hero [role="search"]')?.getAttribute('aria-labelledby')).toBe('obs-search-title')
    expect(Array.from(container.querySelectorAll('.film-foot button')).map(b => b.textContent)).toEqual([
      ...CHAPTERS.map(c => c.label),
      'Skip to explorer',
    ])

    // Launch area SafeTensors probe switcher
    const configBtn = Array.from(container.querySelectorAll<HTMLButtonElement>('#act-launch .obs-reveal-probe .obs-seg button'))
      .find(b => b.textContent?.trim() === 'config.json')!
    await act(async () => configBtn.click())
    expect(container.querySelector('#act-launch .obs-probe-box')?.textContent).toContain('num_key_value_heads')
    expect(container.querySelector('#act-launch .obs-probe-box')?.textContent).toContain('596.05M')

    expect(container.querySelectorAll('#act-launch').length).toBe(1)

    await act(async () => root.unmount())
    container.remove()
  })

  it('switches theme for the whole page, tells the film, and remembers the choice', async () => {
    const container = document.createElement('div')
    document.body.appendChild(container)
    const root = createRoot(container)
    await act(async () => {
      root.render(<App />)
    })
    let heard = 0
    const count = () => { heard++ }
    window.addEventListener('themechange', count)
    const button = container.querySelector<HTMLButtonElement>('[role="switch"][aria-label="Dark mode"]')!
    const isDark = () => document.documentElement.dataset.theme === 'dark'
    const before = isDark()
    for (const expected of [!before, before]) {
      await act(async () => button.click())
      expect(isDark()).toBe(expected)
      expect(button.getAttribute('aria-checked')).toBe(String(expected))
      expect(document.documentElement.style.colorScheme).toBe(expected ? 'dark' : 'light')
      expect(window.localStorage.getItem('skemora-theme')).toBe(expected ? 'dark' : 'light')
    }
    expect(heard).toBe(2)
    window.removeEventListener('themechange', count)
    window.localStorage.removeItem('skemora-theme')
    await act(async () => root.unmount())
    container.remove()
  })

  it('validates SafeTensors header strictly (starts with {, contiguous offsets, unverified __metadata__)', async () => {
    const json = JSON.stringify({
      __metadata__: { format: 'pt', creator_note: 'unverified label' },
      'w.weight': { dtype: 'F32', shape: [2], data_offsets: [0, 8] },
    })
    const header = new TextEncoder().encode(json)
    const buf = new Uint8Array(8 + header.length + 8)
    new DataView(buf.buffer).setBigUint64(0, BigInt(header.length), true)
    buf.set(header, 8)
    const preview = await previewSafeTensorsHeaderFromFiles([new File([buf], 'demo.safetensors')])
    expect(preview.tensorCount).toBe(1)
    expect(preview.dtypes).toEqual(['F32'])
    expect(preview.unverifiedMetadata.creator_note).toBe('unverified label')

    // Reject hole in buffer
    const badJson = JSON.stringify({
      'a': { dtype: 'F32', shape: [1], data_offsets: [0, 4] },
      'b': { dtype: 'F32', shape: [1], data_offsets: [8, 12] },
    })
    const badH = new TextEncoder().encode(badJson)
    const badBuf = new Uint8Array(8 + badH.length + 12)
    new DataView(badBuf.buffer).setBigUint64(0, BigInt(badH.length), true)
    badBuf.set(badH, 8)
    await expect(previewSafeTensorsHeaderFromFiles([new File([badBuf], 'hole.safetensors')]))
      .rejects.toThrow(/Hole in SafeTensors buffer/)
  })

  it('keeps the ?view=theme Design System page synced to ATLAS_COLORS via footer link', async () => {
    window.history.replaceState(null, '', '/?view=theme')
    const container = document.createElement('div')
    document.body.appendChild(container)
    const root = createRoot(container)

    await act(async () => {
      root.render(<App />)
    })

    const text = container.textContent ?? ''
    for (const key of ['weight', 'act', 'agg', 'vision', 'adapter', 'io'] as const) {
      expect(text).toContain(ATLAS_COLORS[key].base)
      expect(text).toContain(`--tensor-${key}`)
    }

    await act(async () => root.unmount())
    container.remove()
  })
})
