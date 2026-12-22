import { describe, it, expect, beforeEach } from 'vitest'
import { createRoot } from 'react-dom/client'
import { act } from 'react'
import App from './App'
import { GALLERY_MODELS } from './data/galleryModels'
import { ATLAS_COLORS } from './visualization/diagram/atlas/core'

describe('Model Gallery, Theme Guide & Adaptive HomePage interactions', () => {
  beforeEach(() => {
    ;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
    window.history.replaceState(null, '', '/')
  })

  it('shows Gallery (not Theme) in the top bar and filters/searches verified models', async () => {
    const container = document.createElement('div')
    document.body.appendChild(container)
    const root = createRoot(container)

    await act(async () => {
      root.render(<App />)
    })

    const navButtons = Array.from(container.querySelectorAll<HTMLButtonElement>('header nav button'))
    const navLabels = navButtons.map(b => b.textContent?.trim() ?? '')
    expect(navLabels.some(l => l.startsWith('Gallery'))).toBe(true)
    expect(navLabels).not.toContain('Theme')

    await act(async () => {
      navButtons.find(b => b.textContent?.trim().startsWith('Gallery'))!.click()
    })

    expect(window.location.search).toContain('view=gallery')
    expect(container.querySelector('.gallery-page h1')?.textContent).toBe('Model gallery')
    expect(container.querySelectorAll('.gallery-grid .gallery-card').length).toBe(GALLERY_MODELS.length)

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
    expect(container.querySelector('.poster-home')).not.toBeNull()

    await act(async () => root.unmount())
    container.remove()
  })

  it('renders pure-code 8-chapter scrollytelling stage with zero raster images and interactive controls', async () => {
    const container = document.createElement('div')
    document.body.appendChild(container)
    const root = createRoot(container)

    await act(async () => {
      root.render(<App />)
    })

    // Zero raster images on the homepage (everything rendered purely in code!)
    expect(container.querySelectorAll('img').length).toBe(0)
    expect(container.querySelector('.scrolly-stage-root')).not.toBeNull()
    expect(container.querySelectorAll('.scrolly-step-slot').length).toBe(8)
    expect(container.querySelectorAll('.scrolly-dot').length).toBe(8)

    const tabByText = (scope: string, label: string) =>
      Array.from(container.querySelectorAll<HTMLButtonElement>(`${scope} button`)).find(
        b => b.textContent?.trim() === label
      )!

    // Chapter 1 inline header probe tabs
    await act(async () => tabByText('.scrolly-inline-widget .story-mini-tabs', 'config.json').click())
    expect(container.querySelector('.scrolly-inline-widget .story-probe-rows')?.textContent).toContain('num_key_value_heads')

    // Chapter 5 inline live 3D mask toggle
    await act(async () => tabByText('.scrolly-step-slot:nth-child(6) .story-mini-tabs', 'Bidirectional').click())
    expect(container.querySelector('.scrolly-step-slot:nth-child(6) button[aria-selected="true"]')?.textContent).toContain('Bidirectional')

    // Chapter 6 inline MoE route toggle
    await act(async () => tabByText('.scrolly-step-slot:nth-child(7) .story-mini-tabs', 'Route: “capital”').click())
    expect(container.querySelector('.scrolly-step-slot:nth-child(7) button[aria-selected="true"]')?.textContent).toContain('capital')

    // 36 die-cut vinyl meme stickers tucked cleanly in the optional field sticker sheet
    expect(container.querySelectorAll('.tensor-sticker').length).toBe(36)

    // Interactive Attention Mask Playground
    await act(async () => tabByText('.attn-play .story-mini-tabs', 'Sliding (w=3)').click())
    expect(container.querySelector('.attn-mode-pill')?.textContent).toBe('Local Window')
    const parisBtn = Array.from(container.querySelectorAll<HTMLButtonElement>('.attn-token-btn')).find(
      b => b.textContent?.includes('Paris')
    )!
    await act(async () => parisBtn.click())
    expect(container.querySelector('.attn-readout')?.textContent).toContain('"Paris"')

    await act(async () => root.unmount())
    container.remove()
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
