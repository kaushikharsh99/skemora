/**
 * Embeddable read-only iframe mode (`?embed=1`) helpers & snippet generator.
 */

export function isEmbedMode(search = typeof window !== 'undefined' ? window.location.search : ''): boolean {
  const params = new URLSearchParams(search)
  const raw = params.get('embed')
  return raw === '1' || raw === 'true'
}

export function buildEmbedUrl(
  origin: string,
  modelId: string,
  options?: { view?: '2d' | '3d'; preset?: number; theme?: 'light' | 'dark' }
): string {
  const params = new URLSearchParams({ model: modelId, embed: '1' })
  if (options?.view === '3d') params.set('view', '3d')
  if (options?.preset) params.set('preset', String(options.preset))
  if (options?.theme) params.set('theme', options.theme)
  return `${origin.replace(/\/+$/, '')}/?${params.toString()}`
}

export function buildEmbedIframeSnippet(
  origin: string,
  modelId: string,
  options?: { view?: '2d' | '3d'; preset?: number; width?: string; height?: number }
): string {
  const src = buildEmbedUrl(origin, modelId, options)
  const width = options?.width ?? '100%'
  const height = options?.height ?? 620
  const safeTitle = `Skemora diagram for ${modelId}`.replace(/"/g, '&quot;')
  return `<iframe src="${src}" title="${safeTitle}" width="${width}" height="${height}" style="border:0;border-radius:12px;" loading="lazy"></iframe>`
}

export function buildEmbedMarkdownSnippet(origin: string, modelId: string): string {
  const url = `${origin.replace(/\/+$/, '')}/?model=${encodeURIComponent(modelId)}`
  return `[![Explore ${modelId} on Skemora](https://img.shields.io/badge/Skemora-Inspect%20Architecture-F2A93B)](${url})`
}

export function postEmbedMessage(type: 'ready' | 'resize' | 'select', payload: Record<string, unknown>): void {
  if (typeof window === 'undefined' || window.parent === window) return
  try {
    window.parent.postMessage({ source: 'skemora', type, ...payload }, '*')
  } catch {
    // ignore cross-origin postMessage restrictions
  }
}
