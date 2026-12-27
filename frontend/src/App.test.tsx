import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest'
import { createRoot } from 'react-dom/client'
import { act, StrictMode } from 'react'
import App, { cleanModelId, EXAMPLES } from './App'
import { clearApiCache } from './shared/api/api'

declare const process: { cwd(): string }
const loadNodeMod = (id: string): Promise<any> => import(/* @vite-ignore */ id)

vi.mock('./visualization/diagram/Scene3DCanvas', () => ({
  default: (props: any) => (
    <div
      data-testid="scene-3d-canvas"
      data-preset={String(props.preset)}
      data-stage-index={String(props.activeStageIndex)}
      data-playing={String(props.isPlaying)}
      data-follow-camera={String(props.followCamera)}
      data-speed={String(props.playbackSpeed)}
      data-reset-trigger={String(props.resetTrigger ?? 0)}
      data-focus-trigger={String(props.focusTrigger ?? 0)}
      data-tokens={props.flowTokens?.map((t: any) => t.text).join('|') ?? ''}
      data-mode={String(props.mode ?? '')}
    >
      <span data-testid="scene-3d-stage-title">
        {props.flowTimeline?.[props.activeStageIndex]?.title ?? ''}
      </span>
      <button type="button" data-testid="scene-3d-start-tour" onClick={() => props.onStartTour?.()}>
        Watch Live Explanation
      </button>
      <button
        type="button"
        data-testid="scene-3d-select-attn"
        onClick={() => props.onSelectNode('layer_0_attention')}
      >
        Select Attention 3D
      </button>
    </div>
  ),
}))

function setNativeInputValue(input: HTMLInputElement, value: string) {
  const proto = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')
  proto?.set?.call(input, value)
  input.dispatchEvent(new Event('input', { bubbles: true }))
}

async function waitForResult<T>(getResult: () => T | null, timeoutMs = 2000): Promise<T | null> {
  const deadline = Date.now() + timeoutMs
  let result: T | null = null
  while (Date.now() < deadline) {
    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 25))
      result = getResult()
    })
    if (result) return result
  }
  return result ?? getResult()
}

describe('homepage, curated Vision/VLM presets, and URL cleaner', () => {
  beforeEach(() => {
    ;(globalThis as any).IS_REACT_ACT_ENVIRONMENT = true
    clearApiCache()
    window.history.replaceState(null, '', '/')
  })

  it('cleans various Hugging Face URLs and IDs correctly', () => {
    expect(cleanModelId('Qwen/Qwen2.5-1.5B-Instruct')).toBe('Qwen/Qwen2.5-1.5B-Instruct')
    expect(cleanModelId('https://huggingface.co/meta-llama/Llama-3.2-1B')).toBe('meta-llama/Llama-3.2-1B')
    expect(cleanModelId('huggingface.co/deepseek-ai/DeepSeek-V3/tree/main')).toBe('deepseek-ai/DeepSeek-V3')
    expect(cleanModelId('https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json')).toBe('Qwen/Qwen3-30B-A3B')
    expect(cleanModelId('   meta-llama/Llama-3.2-3B   ')).toBe('meta-llama/Llama-3.2-3B')
    expect(cleanModelId('')).toBeNull()
  })

  it('renders curated LLM, Vision, and VLM preset cards and filters by modality', async () => {
    expect(EXAMPLES.some(e => e.category === 'vision')).toBe(true)
    expect(EXAMPLES.some(e => e.category === 'vlm')).toBe(true)

    const container = document.createElement('div')
    document.body.appendChild(container)
    const root = createRoot(container)

    await act(async () => {
      root.render(<App />)
    })

    const chipsText = () => Array.from(container.querySelectorAll('.example-chip code')).map(el => el.textContent)
    expect(chipsText()).toContain('openbmb/MiniCPM5-15B-A2.5B')
    expect(chipsText()).toContain('google/vit-base-patch16-224')
    expect(chipsText()).toContain('Qwen/Qwen2.5-VL-7B-Instruct')
    expect(chipsText()).toContain('Qwen/Qwen3-VL-30B-A3B-Instruct')
    expect(chipsText()).toContain('mistralai/Mistral-Small-3.1-24B-Instruct-2503')
    expect(chipsText()).not.toContain('meta-llama/Llama-3.1-8B-Instruct')
    expect(chipsText()).not.toContain('google/gemma-3-4b-it')
    expect(chipsText()).not.toContain('meta-llama/Llama-3.2-11B-Vision-Instruct')

    const tab = (label: string) =>
      Array.from(container.querySelectorAll<HTMLButtonElement>('[role="tab"]')).find(b => b.textContent === label)!

    await act(async () => tab('Vision').click())
    expect(chipsText()).toContain('google/vit-base-patch16-224')
    expect(chipsText()).toContain('google/siglip-so400m-patch14-384')
    expect(chipsText()).not.toContain('deepseek-ai/DeepSeek-V3')

    await act(async () => tab('VLMs').click())
    expect(chipsText()).toContain('Qwen/Qwen2.5-VL-7B-Instruct')
    expect(chipsText()).toContain('mistralai/Mistral-Small-3.1-24B-Instruct-2503')
    expect(chipsText()).not.toContain('google/vit-base-patch16-224')

    await act(async () => {
      root.unmount()
    })
    container.remove()
  })

  it('allows org-scoped autocomplete when search query contains /', async () => {
    const requestedUrls: string[] = []
    const origFetch = globalThis.fetch
    globalThis.fetch = async (url: any) => {
      requestedUrls.push(String(url))
      if (String(url).includes('huggingface.co/api/models')) {
        return {
          ok: true,
          status: 200,
          json: async () => [{ id: 'Qwen/Qwen3-0.6B', author: 'Qwen', pipeline_tag: 'text-generation', downloads: 1000 }],
        } as any
      }
      return { ok: false, status: 404 } as any
    }

    const container = document.createElement('div')
    document.body.appendChild(container)
    const root = createRoot(container)

    await act(async () => {
      root.render(<App />)
    })

    const input = container.querySelector<HTMLInputElement>('input[aria-label="Model search"]')!
    await act(async () => {
      setNativeInputValue(input, 'Qwen/Qwen3')
    })

    await act(async () => {
      await new Promise(r => setTimeout(r, 340))
    })

    expect(requestedUrls.some(u => u.includes('search=Qwen%2FQwen3'))).toBe(true)
    expect(container.querySelector('.sug')?.textContent).toContain('Qwen/Qwen3-0.6B')

    await act(async () => {
      root.unmount()
    })
    container.remove()
    globalThis.fetch = origFetch
  })
})

/** jsdom has no ResizeObserver, DOMMatrixReadOnly or modal dialogs. */
function stubMissingBrowserApis() {
  ;(globalThis as any).ResizeObserver = class {
    observe() {}
    unobserve() {}
    disconnect() {}
  } as any
  if (typeof (globalThis as any).DOMMatrixReadOnly === 'undefined') {
    ;(globalThis as any).DOMMatrixReadOnly = class {} as any
  }
  if (typeof HTMLDialogElement !== 'undefined') {
    if (!HTMLDialogElement.prototype.showModal) {
      HTMLDialogElement.prototype.showModal = function () {
        this.setAttribute('open', '')
      }
    }
    if (!HTMLDialogElement.prototype.close) {
      HTMLDialogElement.prototype.close = function () {
        this.removeAttribute('open')
        this.dispatchEvent(new Event('close'))
      }
    }
  }
}

describe('unified interactive diagram viewer test', () => {
  beforeEach(() => {
    ;(globalThis as any).IS_REACT_ACT_ENVIRONMENT = true
    clearApiCache()
    stubMissingBrowserApis()
  })

  it('renders unified interactive diagram with detail presets and persists model state', async () => {
    const originalLocation = window.location
    delete (window as any).location
    window.location = {
      ...originalLocation,
      search: '?model=Qwen/Qwen2.5-1.5B-Instruct',
      href: 'http://localhost:5173/?model=Qwen/Qwen2.5-1.5B-Instruct',
      pathname: '/',
    } as any

    const mockSpecJson = {
      architectures: ['Qwen2ForCausalLM'],
      model_type: 'qwen2',
      hidden_size: 1024,
      num_hidden_layers: 24,
      num_attention_heads: 16,
      num_key_value_heads: 8,
      intermediate_size: 2816,
      vocab_size: 151936,
      max_position_embeddings: 32768,
      hidden_act: 'silu',
    }

    const origFetch = globalThis.fetch
    globalThis.fetch = (url: any, init?: RequestInit) =>
      new Promise((resolve, reject) => {
        if (init?.signal?.aborted) {
          reject(new DOMException('Aborted', 'AbortError'))
          return
        }
        const onAbort = () => reject(new DOMException('Aborted', 'AbortError'))
        init?.signal?.addEventListener('abort', onAbort, { once: true })
        queueMicrotask(() => {
          init?.signal?.removeEventListener('abort', onAbort)
          if (init?.signal?.aborted) {
            reject(new DOMException('Aborted', 'AbortError'))
            return
          }
          if (String(url).includes('config.json')) {
            resolve({
              ok: true,
              status: 200,
              json: async () => mockSpecJson,
            } as any)
            return
          }
          resolve({
            ok: false,
            status: 404,
          } as any)
        })
      })

    const errors: any[] = []
    const origError = console.error
    console.error = (...args: any[]) => {
      errors.push(args)
      origError(...args)
    }

    const container = document.createElement('div')
    document.body.appendChild(container)
    const root = createRoot(container)

    await act(async () => {
      root.render(<StrictMode><App /></StrictMode>)
    })

    await act(async () => {
      const deadline = Date.now() + 2000
      while (container.querySelectorAll('.slider-pill-btn').length < 3 && Date.now() < deadline) {
        await new Promise(r => setTimeout(r, 15))
      }
    })

    // Detail preset slider buttons (1 · Overview, 2 · Modules, 3 · Deep)
    const presetButtons = container.querySelectorAll('.slider-pill-btn')
    expect(presetButtons.length).toBe(3)
    const [preset1, preset2, preset3] = Array.from(presetButtons) as HTMLButtonElement[]

    expect(preset1.textContent).toContain('Overview')
    expect(preset2.textContent).toContain('Modules')
    expect(preset3.textContent).toContain('Deep')
    expect(preset1.classList.contains('is-active')).toBe(true)
    expect(preset2.classList.contains('is-active')).toBe(false)

    // Switch to Preset 2 (Modules)
    await act(async () => {
      preset2.click()
    })

    expect(preset1.classList.contains('is-active')).toBe(false)
    expect(preset2.classList.contains('is-active')).toBe(true)

    // Switch to Preset 3 (Deep)
    await act(async () => {
      preset3.click()
    })

    expect(preset3.classList.contains('is-active')).toBe(true)

    const attention = () => container.querySelector<SVGElement>('.interactive-node[data-node-id="layer_0_attention"]')!
    const viewButton = (name: string) => Array.from(container.querySelectorAll<HTMLButtonElement>(
      '[aria-label="Diagram view"] button'
    )).find(button => button.textContent === name)!

    expect(attention()).not.toBeNull()

    // Inspector is always visible (no Close Inspector button, no toolbar toggle, no walkthrough box)
    expect(container.querySelector('.contextual-inspector-panel')).not.toBeNull()
    expect(container.querySelector('button[aria-label="Close Inspector"]')).toBeNull()
    expect(
      Array.from(container.querySelectorAll('.diagram-workspace-toolbar button')).find(b =>
        b.textContent?.trim() === 'Inspector'
      )
    ).toBeUndefined()
    expect(container.querySelector('.tensor-walkthrough')).toBeNull()

    // Switch to 3D: lazy-loads Scene3DCanvas as a full-model explorer (playback lives in the Full Tour)
    await act(async () => viewButton('3D').click())
    await act(async () => {
      await new Promise(r => setTimeout(r, 25))
    })
    expect(viewButton('3D').getAttribute('aria-pressed')).toBe('true')
    const scene3d = () => container.querySelector<HTMLElement>('[data-testid="scene-3d-canvas"]')!
    expect(scene3d()).not.toBeNull()
    expect(scene3d().getAttribute('data-preset')).toBe('3')
    expect(scene3d().getAttribute('data-tokens')).toContain('The|capital|of|France|is')
    expect(scene3d().getAttribute('data-mode')).toBe('explore')
    expect(scene3d().getAttribute('data-playing')).toBe('false')
    expect(scene3d().getAttribute('data-follow-camera')).toBe('false')
    expect(container.querySelector('.flow-sim-bar')).toBeNull()
    expect(container.querySelector('.tensor-walkthrough')).toBeNull()

    // Clicking a node in Scene3DCanvas syncs with Inspector AND FlowStage
    await act(async () => {
      container.querySelector<HTMLButtonElement>('[data-testid="scene-3d-select-attn"]')!.click()
    })
    expect(container.querySelector('.contextual-inspector-panel h3')?.textContent).toMatch(/attention/i)
    const stageAfterAttn = Number(scene3d().getAttribute('data-stage-index'))
    expect(stageAfterAttn).toBeGreaterThan(0)

    // 3D stage keyboard shortcut: r resets the camera
    const stageEl = container.querySelector<HTMLElement>('.interactive-stage.is-spatial')!
    const resetBefore = Number(scene3d().getAttribute('data-reset-trigger'))
    await act(async () => {
      stageEl.dispatchEvent(new KeyboardEvent('keydown', { key: 'r', bubbles: true }))
    })
    expect(Number(scene3d().getAttribute('data-reset-trigger'))).toBeGreaterThan(resetBefore)

    // The 3D view exposes a single prominent floating canvas CTA (.stage-live-cta), separate from Export
    expect(container.querySelectorAll('.stage-live-cta').length).toBe(1)

    // Switch back to 2D and toggle attention via keyboard Enter
    await act(async () => viewButton('2D').click())
    expect(container.querySelector('[data-testid="scene-3d-canvas"]')).toBeNull()
    await act(async () => {
      attention().focus()
      attention().dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }))
    })
    expect(attention().getAttribute('aria-expanded')).toBe('false')
    expect(attention().getAttribute('aria-pressed')).toBe('true')
    expect(document.activeElement).toBe(attention())

    // Watch Live Explanation sits on the canvas (outside .toolbar-export-stack), separate from Export
    const exportStack = container.querySelector<HTMLElement>('.toolbar-right-group .toolbar-export-stack')!
    expect(exportStack).not.toBeNull()
    expect(exportStack.querySelector('.stage-live-cta')).toBeNull()
    expect(exportStack.querySelector('.export-dropdown-wrap')).not.toBeNull()
    const liveBtn = container.querySelector<HTMLButtonElement>('.interactive-stage > .stage-live-cta')!
    expect(liveBtn).not.toBeNull()
    expect(liveBtn.textContent?.trim()).toBe('Watch Live Explanation')
    expect(document.activeElement).toBe(attention())
    await act(async () => {
      liveBtn.click()
    })
    for (let i = 0; i < 40 && !container.querySelector('dialog.inference-dialog'); i++) {
      await act(async () => {
        await new Promise(r => setTimeout(r, 25))
      })
    }
    expect(container.querySelector('dialog.inference-dialog')).not.toBeNull()
    await act(async () => {
      container.querySelector<HTMLButtonElement>('button[aria-label="Close tour"]')?.click()
    })
    expect(container.querySelector('dialog.inference-dialog')).toBeNull()
    expect.soft(document.activeElement).toBe(liveBtn)

    await act(async () => {
      root.unmount()
    })
    container.remove()
    globalThis.fetch = origFetch
    console.error = origError
    delete (window as any).location
    ;(window as any).location = originalLocation

    const realErrors = errors.filter(e => !e.some?.((x: any) => typeof x === 'string' && (x.includes('not wrapped in act') || x.includes('width and a height'))))
    expect(realErrors.length).toBe(0)
  })

  it('supports full-tree search, Focus+Layer sync, and Compare debounce/Vision rows', async () => {
    const originalLocation = window.location
    delete (window as any).location
    window.location = {
      ...originalLocation,
      search: '?model=Qwen/Qwen2.5-1.5B-Instruct',
      href: 'http://localhost:5173/?model=Qwen/Qwen2.5-1.5B-Instruct',
      pathname: '/',
    } as any

    const llmConfig = {
      architectures: ['Qwen2ForCausalLM'],
      model_type: 'qwen2',
      hidden_size: 1024,
      num_hidden_layers: 4,
      num_attention_heads: 16,
      num_key_value_heads: 8,
      intermediate_size: 2816,
      vocab_size: 151936,
      max_position_embeddings: 32768,
      hidden_act: 'silu',
    }
    const vitConfig = {
      architectures: ['ViTModel'],
      model_type: 'vit',
      hidden_size: 768,
      num_hidden_layers: 12,
      num_attention_heads: 12,
      intermediate_size: 3072,
      image_size: 224,
      patch_size: 16,
      num_channels: 3,
      hidden_act: 'gelu',
    }
    const vlmConfig = {
      architectures: ['Qwen2_5_VLForConditionalGeneration'],
      model_type: 'qwen2_5_vl',
      hidden_size: 3584,
      num_hidden_layers: 4,
      num_attention_heads: 28,
      num_key_value_heads: 4,
      intermediate_size: 18944,
      vocab_size: 152064,
      vision_config: {
        model_type: 'qwen2_5_vl',
        hidden_size: 1280,
        depth: 4,
        num_heads: 16,
        patch_size: 14,
        spatial_merge_size: 2,
      },
    }

    let compareFetches = 0
    const configRequests: string[] = []
    const compareSearchQueries: string[] = []
    const origFetch = globalThis.fetch
    globalThis.fetch = async (url: any) => {
      const s = String(url)
      if (s.includes('/raw/main/config.json')) configRequests.push(s)
      if (s.includes('huggingface.co/api/models?search=')) {
        compareSearchQueries.push(new URL(s).searchParams.get('search') ?? '')
        return {
          ok: true,
          status: 200,
          json: async () => [{
            id: 'Qwen/Qwen2.5-VL-7B-Instruct',
            author: 'Qwen',
            pipeline_tag: 'image-text-to-text',
          }],
        } as any
      }
      if (s.includes('vit-base-patch16-224/raw/main/config.json')) {
        compareFetches++
        return { ok: true, status: 200, json: async () => vitConfig } as any
      }
      if (s.includes('Qwen2.5-VL-7B-Instruct/raw/main/config.json')) {
        return { ok: true, status: 200, json: async () => vlmConfig } as any
      }
      if (s.includes('private/gated/raw/main/config.json')) {
        return { ok: false, status: 401 } as any
      }
      if (s.includes('org/missing/raw/main/config.json')) {
        return { ok: false, status: 404 } as any
      }
      if (s.includes('org/network-failure/raw/main/config.json')) {
        throw new TypeError('Failed to fetch')
      }
      if (s.includes('Qwen2.5-1.5B-Instruct/raw/main/config.json')) {
        return { ok: true, status: 200, json: async () => llmConfig } as any
      }
      return { ok: false, status: 404 } as any
    }

    const container = document.createElement('div')
    document.body.appendChild(container)
    const root = createRoot(container)

    await act(async () => {
      root.render(<App />)
    })
    await act(async () => {
      await new Promise(r => setTimeout(r, 25))
    })

    // 1. In-diagram search finds collapsed children (q_proj) even in Preset 1 (Overview)
    const searchInput = container.querySelector<HTMLInputElement>('input[aria-label="Search architecture components"]')!
    await act(async () => {
      setNativeInputValue(searchInput, 'q_proj')
    })
    const dropdownItems = container.querySelectorAll('.search-match-item')
    expect(dropdownItems.length).toBeGreaterThan(0)

    await act(async () => {
      searchInput.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true }))
      searchInput.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }))
    })
    // Should auto-expand attention and select q_proj
    expect(container.querySelector('.contextual-inspector-panel h3')?.textContent).toMatch(/Query/i)

    // 2. Focus Mode + Layer Switcher sync (no stale layer_0 banner)
    const attnNode = container.querySelector<SVGElement>('.interactive-node[data-node-id="layer_0_attention"]')!
    await act(async () => {
      attnNode.dispatchEvent(new MouseEvent('click', { bubbles: true }))
    })
    const focusBtn = container.querySelector<HTMLButtonElement>('.btn-focus-section')!
    await act(async () => {
      focusBtn.click()
    })
    expect(container.querySelector('.focus-mode-banner')).not.toBeNull()
    expect(container.querySelector('.crumb-layer')?.textContent).toBe('Layer 0')

    const layerSelect = container.querySelector<HTMLSelectElement>('#diagram-layer-select')!
    await act(async () => {
      layerSelect.value = '2'
      layerSelect.dispatchEvent(new Event('change', { bubbles: true }))
    })
    expect(container.querySelector('.crumb-layer')?.textContent).toBe('Layer 2')
    expect(container.querySelector('.interactive-node[data-node-id="layer_2_q_proj"]')).not.toBeNull()
    expect(container.querySelector('.interactive-node[data-node-id="layer_0_q_proj"]')).toBeNull()

    // Exit Focus Mode returns to Layer 2 full diagram cleanly
    await act(async () => {
      container.querySelector<HTMLButtonElement>('.btn-exit-focus')!.click()
    })
    expect(container.querySelector('.focus-mode-banner')).toBeNull()
    expect(container.querySelector('.interactive-node[data-node-id="layer_2_attention"]')).not.toBeNull()

    // Verify Pan/Zoom is preserved when selecting nodes (Inspector remains always visible)
    const zoomInBtn = container.querySelector<HTMLButtonElement>('button[aria-label="Zoom In"]')!
    await act(async () => {
      zoomInBtn.click()
    })
    const wrapper = () => container.querySelector<HTMLDivElement>('.svg-viewport-wrapper')!
    const zoomedTransform = wrapper().style.transform
    expect(container.querySelector('.contextual-inspector-panel')).not.toBeNull()
    expect(container.querySelector('button[aria-label="Close Inspector"]')).toBeNull()
    await act(async () => {
      container.querySelector<SVGElement>('.interactive-node[data-node-id="layer_2_attention"]')!
        .dispatchEvent(new MouseEvent('click', { bubbles: true }))
    })
    expect(wrapper().style.transform).toBe(zoomedTransform)
    expect(container.querySelector('.contextual-inspector-panel')).not.toBeNull()

    // 3. Compare modal debounces input & renders Vision comparison rows
    const compareBtn = container.querySelector<HTMLButtonElement>('.btn-compare')!
    const shortcutsBtn = container.querySelector<HTMLButtonElement>('[aria-label="Keyboard shortcuts"]')!
    const shortcuts = () => container.querySelector<HTMLDialogElement>('dialog.keyboard-shortcuts')
    const pressQuestion = (target: Element, modifiers: KeyboardEventInit = {}) =>
      target.dispatchEvent(new KeyboardEvent('keydown', { key: '?', bubbles: true, ...modifiers }))

    expect(shortcutsBtn).not.toBeNull()
    await act(async () => {
      compareBtn.focus()
      pressQuestion(compareBtn, { ctrlKey: true })
    })
    expect(shortcuts()?.open).toBe(false)
    await act(async () => { pressQuestion(compareBtn) })
    const shortcutClose = shortcuts()!.querySelector<HTMLButtonElement>('button')!
    expect(shortcuts()?.open).toBe(true)
    expect(document.activeElement).toBe(shortcutClose)
    await act(async () => escapeShortcutDialog())
    expect(shortcuts()?.open).toBe(false)
    expect(document.activeElement).toBe(compareBtn)
    await act(async () => shortcutsBtn.click())
    expect(shortcuts()?.open).toBe(true)
    await act(async () => shortcutClose.click())
    expect(document.activeElement).toBe(shortcutsBtn)

    function escapeShortcutDialog() {
      const dialog = shortcuts()!
      if (dialog.dispatchEvent(new Event('cancel', { cancelable: true }))) dialog.close()
    }
    await act(async () => {
      compareBtn.click()
    })
    const configRequestsBeforePartialSearch = configRequests.length
    const compareInput = container.querySelector<HTMLInputElement>('#compare-model-input')!
    expect.soft(document.activeElement).toBe(compareInput)
    await act(async () => {
      pressQuestion(compareInput)
      pressQuestion(container.querySelector('button[aria-label="Close Comparison"]')!)
    })
    expect(shortcuts()?.open).toBe(false)
    await act(async () => {
      setNativeInputValue(compareInput, 'qwen')
    })
    await waitForResult(() => container.querySelector('.compare-suggestions'))
    expect(compareSearchQueries).toContain('qwen')
    expect(container.querySelector('.compare-suggestions')).not.toBeNull()
    expect(configRequests).toHaveLength(configRequestsBeforePartialSearch)
    expect(compareFetches).toBe(0)

    await act(async () => {
      compareInput.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true }))
    })
    await act(async () => {
      compareInput.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }))
    })
    await waitForResult(() =>
      container.querySelector('.compare-table') ||
      container.querySelector('.compare-error')
    )
    const vlmCompareText = container.querySelector('.compare-table')?.textContent ?? ''
    expect(vlmCompareText).toContain('Vision-Language (VLM)')
    expect(vlmCompareText).toContain('Vision Hidden')
    expect(vlmCompareText).toContain('Vocab Size')

    await act(async () => {
      setNativeInputValue(compareInput, 'https://huggingface.co/google/vit-base-patch16-224')
    })
    expect(compareFetches).toBe(0) // Not fetched immediately before the 350ms debounce
    await waitForResult(() =>
      container.querySelector('.compare-incompatibility-message') ||
      container.querySelector('.compare-error')
    )
    expect(compareFetches).toBe(1)
    expect(container.querySelector('.compare-table')).toBeNull()
    expect(container.querySelector('.compare-incompatibility-message')?.textContent).toContain(
      'You cannot compare an LLM with a Pure Vision model.'
    )

    await act(async () => {
      setNativeInputValue(compareInput, 'private/gated')
    })
    await waitForResult(() => container.querySelector('.compare-error'))
    expect(container.querySelector('.compare-error')?.textContent).toContain('HTTP 401')
    expect(container.querySelector('.compare-error')?.textContent).toContain('Gated or private')

    await act(async () => {
      setNativeInputValue(compareInput, 'org/missing')
    })
    await waitForResult(() => container.querySelector('.compare-error'))
    expect(container.querySelector('.compare-error')?.textContent).toContain('HTTP 404')
    expect(container.querySelector('.compare-error')?.textContent).toContain('config.json')

    await act(async () => {
      setNativeInputValue(compareInput, 'org/network-failure')
    })
    await waitForResult(() => container.querySelector('.compare-error'))
    expect(container.querySelector('.compare-error')?.textContent).toContain('Network or CORS error')

    // JSDOM does not synthesize native dialog cancellation from Escape.
    function escapeCompareDialog() {
      const dialog = container.querySelector<HTMLDialogElement>('dialog.compare-modal-backdrop')!
      expect(dialog.open).toBe(true)
      if (dialog.dispatchEvent(new Event('cancel', { cancelable: true }))) dialog.close()
    }
    await act(async () => escapeCompareDialog())
    expect(container.querySelector('.compare-modal')).toBeNull()
    expect.soft(document.activeElement).toBe(compareBtn)

    await act(async () => compareBtn.click())
    const reopenedCompare = container.querySelector<HTMLInputElement>('#compare-model-input')!
    expect.soft(document.activeElement).toBe(reopenedCompare)
    await act(async () => escapeCompareDialog())
    expect(container.querySelector('.compare-modal')).toBeNull()
    expect.soft(document.activeElement).toBe(compareBtn)

    for (const closeSelector of ['button[aria-label="Close Comparison"]', '.compare-modal-backdrop']) {
      await act(async () => compareBtn.click())
      expect.soft(document.activeElement).toBe(container.querySelector('#compare-model-input'))
      await act(async () => container.querySelector<HTMLElement>(closeSelector)!.click())
      expect(container.querySelector('.compare-modal')).toBeNull()
      expect.soft(document.activeElement).toBe(compareBtn)
    }

    await act(async () => {
      root.unmount()
    })
    container.remove()
    globalThis.fetch = origFetch
    delete (window as any).location
    ;(window as any).location = originalLocation
  })

  it('renders pure Vision model without LLM Vocab/Context rows and shows Vision Layer selector', async () => {
    const originalLocation = window.location
    delete (window as any).location
    window.location = {
      ...originalLocation,
      search: '?model=google/vit-base-patch16-224',
      href: 'http://localhost:5173/?model=google/vit-base-patch16-224',
      pathname: '/',
    } as any

    const vitConfig = {
      architectures: ['ViTModel'],
      model_type: 'vit',
      hidden_size: 768,
      num_hidden_layers: 12,
      num_attention_heads: 12,
      intermediate_size: 3072,
      image_size: 224,
      patch_size: 16,
      num_channels: 3,
      hidden_act: 'gelu',
    }

    const origFetch = globalThis.fetch
    globalThis.fetch = async (url: any) => {
      if (String(url).includes('config.json')) {
        return { ok: true, status: 200, json: async () => vitConfig } as any
      }
      if (String(url).includes('huggingface.co/api/models?search=')) {
        return {
          ok: true,
          status: 200,
          json: async () => [{ id: 'google/vit-base-patch16-224', author: 'google', pipeline_tag: 'image-classification' }],
        } as any
      }
      return { ok: false, status: 404 } as any
    }

    const container = document.createElement('div')
    document.body.appendChild(container)
    const root = createRoot(container)

    await act(async () => {
      root.render(<App />)
    })
    await act(async () => {
      await new Promise(r => setTimeout(r, 25))
    })

    expect(container.querySelector('.modality-pill')?.textContent).toBe('Vision Encoder')
    expect(container.querySelector('.verif-badge')?.textContent).toBe('Config Estimate')
    expect(container.querySelector('#diagram-vision-layer-select')).not.toBeNull()
    expect(container.querySelector('#diagram-layer-select')).toBeNull()

    const overviewText = container.querySelector('.inspector-model-overview')?.textContent ?? ''
    expect(overviewText).toContain('Vision Hidden')
    expect(overviewText).toContain('16px')
    expect(overviewText).not.toContain('Vocabulary Size')
    expect(overviewText).not.toContain('Context Length')

    // Verify Export menu label updates for 2D/3D and closes on Escape & click-outside
    const exportBtn = () => container.querySelector<HTMLButtonElement>('.btn-export-main')!
    expect(exportBtn().textContent).toContain('Export 2D')
    await act(async () => exportBtn().click())
    expect(container.querySelector('.export-menu-dropdown')).not.toBeNull()
    await act(async () => {
      document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }))
    })
    expect(container.querySelector('.export-menu-dropdown')).toBeNull()

    // Switch to 3D and verify Export 3D label; the image preset now lives in the Full Tour
    const view3dBtn = Array.from(container.querySelectorAll<HTMLButtonElement>('[aria-label="Diagram view"] button'))
      .find(b => b.textContent === '3D')!
    await act(async () => view3dBtn.click())
    await act(async () => {
      await new Promise(r => setTimeout(r, 25))
    })
    expect(exportBtn().textContent).toContain('Export 3D')
    expect(container.querySelector('#flow-sim-image-preset')).toBeNull()

    // Compare pure Vision vs pure Vision hides LLM-only rows
    await act(async () => container.querySelector<HTMLButtonElement>('.btn-compare')!.click())
    const cmpInput = container.querySelector<HTMLInputElement>('#compare-model-input')!
    await act(async () => {
      setNativeInputValue(cmpInput, 'vit')
    })
    await waitForResult(() => container.querySelector('.compare-suggestions'))
    await act(async () => {
      container.querySelector<HTMLButtonElement>('.compare-suggestions button')!.click()
    })
    await waitForResult(() =>
      container.querySelector('.compare-table') ||
      container.querySelector('.compare-error')
    )
    const visionCmpText = container.querySelector('.compare-table')?.textContent ?? ''
    expect(visionCmpText).toContain('Vision Hidden')
    expect(visionCmpText).not.toContain('Vocab Size')
    expect(visionCmpText).not.toContain('KV Cache / Token')
    await act(async () => {
      document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }))
    })

    // Quick Switcher Enter submit switches model
    const quickInput = container.querySelector<HTMLInputElement>('input[aria-label="Switch model"]')!
    await act(async () => {
      setNativeInputValue(quickInput, 'Qwen/Qwen3-0.6B')
      quickInput.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }))
    })
    expect(container.querySelector('.viewer-model-id')?.textContent).toBe('Qwen/Qwen3-0.6B')

    await act(async () => {
      root.unmount()
    })
    container.remove()
    globalThis.fetch = origFetch
    delete (window as any).location
    ;(window as any).location = originalLocation
  })

  it('hides auto-discovery/Tier 3 banners and opens unified Report Error modal for any model', async () => {
    const originalLocation = window.location
    delete (window as any).location
    window.location = {
      ...originalLocation,
      search: '?model=unlisted-org/experimental-auto-ssm',
      href: 'http://localhost:5173/?model=unlisted-org/experimental-auto-ssm',
      pathname: '/',
    } as any

    const customSsmConfig = {
      model_type: 'experimental_ssm_v9',
      architectures: ['ExperimentalSsmForCausalLM'],
      hidden_size: 768,
      num_hidden_layers: 24,
      state_size: 16,
      vocab_size: 50280,
    }
    const origFetch = globalThis.fetch
    globalThis.fetch = (async (url: any) => {
      const s = String(url)
      if (s.includes('/raw/main/config.json')) {
        return { ok: true, status: 200, json: async () => customSsmConfig }
      }
      if (s.includes('/api/models/')) {
        return { ok: true, status: 200, json: async () => [] }
      }
      return { ok: false, status: 404, json: async () => ({}) }
    }) as any

    const container = document.createElement('div')
    document.body.appendChild(container)
    const root = createRoot(container)
    await act(async () => {
      root.render(<App />)
    })

    const waitForEl = async <T extends Element>(fn: () => T | null, tries = 40): Promise<T> => {
      for (let i = 0; i < tries; i++) {
        const hit = fn()
        if (hit) return hit
        await act(async () => {
          await new Promise(r => setTimeout(r, 25))
        })
      }
      throw new Error('Timed out waiting for element')
    }

    const reportBtn = await waitForEl(() =>
      container.querySelector<HTMLButtonElement>('.btn-report-error')
    )
    expect(container.querySelector('.autodiscovery-notice-bar')).toBeNull()
    expect(container.querySelector('.btn-request-custom')).toBeNull()
    expect(container.querySelector('.custom-arch-card')).toBeNull()
    expect(container.textContent).not.toContain('Tier 3')

    await act(async () => {
      reportBtn.click()
    })

    const modal = await waitForEl(() => container.querySelector<HTMLDivElement>('.custom-request-modal'))
    expect(modal.textContent).toContain('Report Error or Incorrectness')
    expect(modal.textContent).toContain('unlisted-org/experimental-auto-ssm')
    const ghLink = modal.querySelector<HTMLAnchorElement>('a[href*="issues/new"]')
    expect(ghLink?.getAttribute('href')).toContain('issues/new')

    await act(async () => {
      modal.querySelector<HTMLButtonElement>('button[aria-label="Close request window"]')?.click()
    })
    expect(container.querySelector('.custom-request-modal')).toBeNull()

    await act(async () => {
      root.unmount()
    })
    container.remove()
    globalThis.fetch = origFetch
    delete (window as any).location
    ;(window as any).location = originalLocation
  })

  it('shows Report Error button on custom-made models and opens Report modal with bug template', async () => {
    const originalLocation = window.location
    delete (window as any).location
    window.location = {
      ...originalLocation,
      search: '?model=Qwen/Qwen3-0.6B',
      href: 'http://localhost:5173/?model=Qwen/Qwen3-0.6B',
      pathname: '/',
    } as any

    const qwenConfig = {
      model_type: 'qwen3',
      architectures: ['Qwen3ForCausalLM'],
      hidden_size: 1024,
      num_hidden_layers: 28,
      num_attention_heads: 16,
      num_key_value_heads: 8,
      intermediate_size: 3072,
      vocab_size: 151936,
    }
    const origFetch = globalThis.fetch
    globalThis.fetch = (async (url: any) => {
      const s = String(url)
      if (s.includes('/raw/main/config.json')) {
        return { ok: true, status: 200, json: async () => qwenConfig }
      }
      if (s.includes('/api/models/')) {
        return { ok: true, status: 200, json: async () => [] }
      }
      return { ok: false, status: 404, json: async () => ({}) }
    }) as any

    const container = document.createElement('div')
    document.body.appendChild(container)
    const root = createRoot(container)
    await act(async () => {
      root.render(<App />)
    })

    const waitForEl = async <T extends Element>(fn: () => T | null, tries = 40): Promise<T> => {
      for (let i = 0; i < tries; i++) {
        const hit = fn()
        if (hit) return hit
        await act(async () => {
          await new Promise(r => setTimeout(r, 25))
        })
      }
      throw new Error('Timed out waiting for element')
    }

    const reportBtn = await waitForEl(() =>
      container.querySelector<HTMLButtonElement>('.btn-report-error')
    )
    expect(container.querySelector('.autodiscovery-notice-bar')).toBeNull()
    expect(container.querySelector('.custom-arch-card')).toBeNull()

    await act(async () => {
      reportBtn.click()
    })

    const modal = await waitForEl(() => container.querySelector<HTMLDivElement>('.custom-request-modal'))
    expect(modal.textContent).toContain('Report Error or Incorrectness')
    expect(modal.textContent).toContain('Qwen/Qwen3-0.6B')
    const ghLink = modal.querySelector<HTMLAnchorElement>('a[href*="issues/new"]')
    expect(ghLink?.getAttribute('href')).toContain('bug')

    await act(async () => {
      root.unmount()
    })
    container.remove()
    globalThis.fetch = origFetch
    delete (window as any).location
    ;(window as any).location = originalLocation
  })

  it('shows Architecture Unavailable with Request Architecture secondary button opening Request for a Subfamily template', async () => {
    const originalLocation = window.location
    delete (window as any).location
    window.location = {
      ...originalLocation,
      search: '?model=stabilityai/stable-fast-3d',
      href: 'http://localhost:5173/?model=stabilityai/stable-fast-3d',
      pathname: '/',
    } as any

    const origFetch = globalThis.fetch
    globalThis.fetch = (async () => ({
      ok: false,
      status: 401,
      json: async () => ({ error: 'Gated' }),
    })) as any

    const container = document.createElement('div')
    document.body.appendChild(container)
    const root = createRoot(container)
    await act(async () => {
      root.render(<App />)
    })

    const waitForEl = async <T extends Element>(fn: () => T | null, tries = 40): Promise<T> => {
      for (let i = 0; i < tries; i++) {
        const hit = fn()
        if (hit) return hit
        await act(async () => {
          await new Promise(r => setTimeout(r, 25))
        })
      }
      throw new Error('Timed out waiting for element')
    }

    const reqBtn = await waitForEl(() =>
      container.querySelector<HTMLButtonElement>('.error .btn-error-secondary')
    )
    const errorMain = container.querySelector<HTMLElement>('.error')
    expect(errorMain?.textContent).toContain('Architecture Unavailable')
    expect(errorMain?.textContent).toContain("Authentication required for 'stabilityai/stable-fast-3d' (HTTP 401)")
    expect(errorMain?.textContent).toContain('The configuration for stabilityai/stable-fast-3d could not be parsed.')
    expect(container.querySelector('.error .btn-error-primary')?.textContent).toBe('Retry')
    expect(reqBtn.textContent).toBe('Request Architecture')

    await act(async () => {
      reqBtn.click()
    })

    const modal = await waitForEl(() => container.querySelector<HTMLDivElement>('.custom-request-modal'))
    expect(modal.textContent).toContain('Request for a Subfamily')
    expect(modal.textContent).toContain('stabilityai/stable-fast-3d')
    const ghLink = modal.querySelector<HTMLAnchorElement>('a[href*="issues/new"]')
    const href = ghLink?.getAttribute('href') || ''
    expect(href).toContain('template=request_subfamily.md')
    expect(decodeURIComponent(href)).toContain('[Request for a Subfamily]: stabilityai/stable-fast-3d')
    expect(decodeURIComponent(href)).toContain('HTTP 401')

    await act(async () => {
      root.unmount()
    })
    container.remove()
    globalThis.fetch = origFetch
    delete (window as any).location
    ;(window as any).location = originalLocation
  })
})

describe('view state in the URL', () => {
  const origFetch = globalThis.fetch
  let container: HTMLElement
  let root: ReturnType<typeof createRoot>

  beforeEach(() => {
    ;(globalThis as any).IS_REACT_ACT_ENVIRONMENT = true
    clearApiCache()
    stubMissingBrowserApis()
    globalThis.fetch = (async (url: any) =>
      String(url).includes('config.json')
        ? {
            ok: true,
            status: 200,
            json: async () => ({
              architectures: ['Qwen3ForCausalLM'],
              model_type: 'qwen3',
              hidden_size: 1024,
              num_hidden_layers: 24,
              num_attention_heads: 16,
              num_key_value_heads: 8,
              intermediate_size: 2816,
              vocab_size: 151936,
              max_position_embeddings: 32768,
              hidden_act: 'silu',
            }),
          }
        : { ok: false, status: 404 }) as any
    container = document.createElement('div')
    document.body.appendChild(container)
    root = createRoot(container)
  })

  afterEach(async () => {
    await act(async () => root.unmount())
    container.remove()
    globalThis.fetch = origFetch
    window.history.replaceState(null, '', '/')
  })

  const open = async (url: string) => {
    window.history.replaceState(null, '', url)
    await act(async () => root.render(<App />))
  }
  const currentUrl = () => window.location.pathname + window.location.search + window.location.hash
  const click = (selector: string) => act(async () => container.querySelector<HTMLElement>(selector)!.click())
  const goTo = async (url: string) => {
    // jsdom moves through its history asynchronously, so set the address and send the event a browser would send.
    window.history.replaceState(null, '', url)
    await act(async () => {
      window.dispatchEvent(new PopStateEvent('popstate'))
    })
  }
  const shown = () => ({
    view: container.querySelector('[aria-label="Diagram view"] button[aria-pressed="true"]')?.textContent,
    preset: container.querySelector('.slider-pill-btn.is-active')?.textContent?.match(/Overview|Modules|Deep/)?.[0],
  })

  it('leaves nothing of an /org/repo page behind when another page is opened', async () => {
    await open('/Qwen/Qwen3-0.6B?layer=5&focus=attn&spacing=compact&expanded=a,b&utm_source=x#top')
    await click('.nav-gallery-pill')
    expect(currentUrl()).toBe('/?utm_source=x&view=gallery#top')
  })

  it('leaves nothing of an /org/repo page behind when the home page is opened', async () => {
    await open('/Qwen/Qwen3-0.6B?layer=5&focus=attn#top')
    await click('header.nav .brand')
    expect(currentUrl()).toBe('/#top')
  })

  it('opens another model without the previous model\'s layer and selection', async () => {
    await open('/Qwen/Qwen3-0.6B?layer=5&node=layer_5_attention&stage=text&view=3d&spacing=compact')
    await click('.cmdk-trigger')
    await click('.cmdk-list li:last-child .cmdk-item')
    const params = new URLSearchParams(window.location.search)
    expect(window.location.pathname).toBe('/')
    expect(Array.from(params.keys())).toEqual(['model'])
    expect(params.get('model')).not.toBe('Qwen/Qwen3-0.6B')
  })

  it('follows back and forward between two views of the same model', async () => {
    const overview = '/?model=Qwen/Qwen3-0.6B&view=2d&preset=1'
    const deep = '/?model=Qwen/Qwen3-0.6B&view=3d&preset=3&layer=2'
    await open(overview)
    await waitForResult(() => container.querySelector('.slider-pill-btn'))
    expect(shown()).toEqual({ view: '2D', preset: 'Overview' })

    await goTo(deep)
    expect(shown()).toEqual({ view: '3D', preset: 'Deep' })
    await goTo(overview)
    expect(shown()).toEqual({ view: '2D', preset: 'Overview' })
  })

  it('keeps the chosen view when an anchor on the page fires popstate', async () => {
    await open('/?model=Qwen/Qwen3-0.6B')
    await waitForResult(() => container.querySelector('.slider-pill-btn'))
    await click('.slider-pill-btn:nth-child(3)')
    expect(shown().preset).toBe('Deep')
    await goTo('/?model=Qwen/Qwen3-0.6B#main-content')
    expect(shown().preset).toBe('Deep')
  })
})

describe('UI hygiene: zero Unicode emojis across frontend sources', () => {
  it('contains no disallowed Unicode emojis, pictographs, or dingbats in frontend/src', async () => {
    const { readdirSync, readFileSync, statSync } = await loadNodeMod('node:fs')
    const { resolve, join } = await loadNodeMod('node:path')
    const collectSourceFiles = (dir: string, out: string[] = []): string[] => {
      for (const name of readdirSync(dir) as string[]) {
        if (name === 'node_modules' || name === 'dist' || name === '__pycache__') continue
        const full = join(dir, name)
        if (statSync(full).isDirectory()) {
          collectSourceFiles(full, out)
        } else if (/\.(ts|tsx|py|css|html)$/.test(name)) {
          out.push(full)
        }
      }
      return out
    }

    const frontendSrc = resolve(process.cwd(), 'src')
    const files = collectSourceFiles(frontendSrc)
    expect(files.length).toBeGreaterThan(20)

    const emojiRe = /[\u{1F300}-\u{1FAFF}\u2600-\u27BF\u24C2-\u24FF\u25C8]/u
    const violations: string[] = []
    for (const file of files) {
      const lines: string[] = readFileSync(file, 'utf8').split('\n')
      lines.forEach((line: string, idx: number) => {
        // Ignore the test regex definition itself in App.test.tsx
        if (file.endsWith('App.test.tsx') && line.includes('const emojiRe')) return
        if (emojiRe.test(line)) {
          violations.push(`${file}:${idx + 1}: ${line.trim()}`)
        }
      })
    }
    expect(violations).toEqual([])
  })
})

