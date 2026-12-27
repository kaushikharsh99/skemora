import { type ArchSpec } from '../../engine/spec'
import { isSafeHfRepoId } from '../../formats/common/hfUrl'
import { fetchInventory, clearTensorCache, type InventoryResult } from '../../graph/tensors'
import type { WorkspaceState } from '../../engine/semantic/types'
import {
  clearEvidenceCache,
  compileModelScene,
  EvidenceHttpError,
  loadModelEvidence,
  probeLayerShardIntoEvidence,
  updateEvidenceCache,
  type CompiledModelScene,
} from '../../modular'

// In-memory cache for fast tab-switching and duplicate requests
const cache = {
  scenes: new Map<string, Promise<CompiledModelScene>>(),
  resolvedScenes: new Map<string, CompiledModelScene>(),
  specs: new Map<string, Promise<ArchSpec>>(),
  inventories: new Map<string, Promise<InventoryResult>>(),
}

export function clearApiCache(): void {
  cache.scenes.clear()
  cache.resolvedScenes.clear()
  cache.specs.clear()
  cache.inventories.clear()
  clearEvidenceCache()
  clearTensorCache()
}

export function getCachedCompiledScene(modelId: string): CompiledModelScene | null {
  return cache.resolvedScenes.get(modelId) ?? null
}

export class HuggingFaceApiError extends Error {
  status?: number
  category: 'auth' | 'forbidden' | 'not_found' | 'network' | 'aborted' | 'unknown'

  constructor(
    message: string,
    category: 'auth' | 'forbidden' | 'not_found' | 'network' | 'aborted' | 'unknown',
    status?: number
  ) {
    super(message)
    this.name = 'HuggingFaceApiError'
    this.category = category
    this.status = status
  }
}

export function classifyHttpError(status: number, modelId: string): HuggingFaceApiError {
  if (status === 401) {
    return new HuggingFaceApiError(
      `Authentication required for '${modelId}' (HTTP 401). Gated or private Hugging Face models cannot be fetched anonymously.`,
      'auth',
      401
    )
  }
  if (status === 403) {
    return new HuggingFaceApiError(
      `Access denied for '${modelId}' (HTTP 403). This repository may be gated — accept its license on Hugging Face first.`,
      'forbidden',
      403
    )
  }
  if (status === 404) {
    return new HuggingFaceApiError(
      `Model '${modelId}' or its config.json was not found on Hugging Face (HTTP 404). Check the repository ID.`,
      'not_found',
      404
    )
  }
  return new HuggingFaceApiError(
    `Failed to fetch config for '${modelId}' (HTTP ${status}).`,
    'unknown',
    status
  )
}

function classifyCaughtError(err: unknown, modelId: string): Error {
  if (err instanceof HuggingFaceApiError) return err
  if (err instanceof EvidenceHttpError) {
    if (err.status === 404 && modelId.startsWith('local/')) {
      return new HuggingFaceApiError(err.message, 'not_found', 404)
    }
    return classifyHttpError(err.status, modelId)
  }
  if (err && typeof err === 'object' && 'name' in err && (err as any).name === 'AbortError') {
    return err as Error
  }
  if (err instanceof TypeError) {
    return new HuggingFaceApiError(
      `Network or CORS error while fetching '${modelId}'. Check your connection or whether Hugging Face is reachable.`,
      'network'
    )
  }
  return err instanceof Error ? err : new Error(String(err))
}

export async function searchModels(query: string, signal?: AbortSignal): Promise<any[]> {
  if (!query.trim()) return []
  const url = `https://huggingface.co/api/models?search=${encodeURIComponent(query)}&limit=8&full=false`
  const res = await fetch(url, { signal })
  if (!res.ok) return []
  const list = await res.json()
  return list.map((m: any) => ({
    id: m.id,
    author: m.author || (m.id.includes('/') ? m.id.split('/')[0] : ''),
    pipeline_tag: m.pipeline_tag,
    downloads: m.downloads,
    likes: m.likes,
  }))
}

function raceWithAbort<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return promise
  if (signal.aborted) {
    return Promise.reject(new DOMException('Aborted', 'AbortError'))
  }
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => reject(new DOMException('Aborted', 'AbortError'))
    signal.addEventListener('abort', onAbort, { once: true })
    promise.then(
      val => {
        signal.removeEventListener('abort', onAbort)
        resolve(val)
      },
      err => {
        signal.removeEventListener('abort', onAbort)
        reject(err)
      }
    )
  })
}

export async function resolveSubConfigBase(json: Record<string, any>, modelId: string): Promise<Record<string, any>> {
  const keys = ['text_config', 'llm_config', 'vision_config', 'img_processor'] as const
  let updated = json
  for (const key of keys) {
    const sub = updated[key]
    if (!sub || typeof sub !== 'object') continue
    const hasHidden =
      sub.hidden_size != null ||
      sub.n_embd != null ||
      sub.d_model != null ||
      sub.embed_dim != null ||
      sub.dim != null ||
      (Array.isArray(sub.hidden_sizes) && sub.hidden_sizes.length > 0)
    const hasLayers =
      sub.num_hidden_layers != null ||
      sub.n_layer != null ||
      sub.num_layers != null ||
      sub.depth != null ||
      (Array.isArray(sub.depths) && sub.depths.length > 0)
    if (hasHidden && hasLayers) continue

    const rawBase =
      typeof sub._name_or_path === 'string' && sub._name_or_path.trim()
        ? sub._name_or_path.trim()
        : typeof sub.model_name === 'string'
          ? sub.model_name.trim()
          : ''
    if (!isSafeHfRepoId(rawBase) || rawBase === modelId) continue

    try {
      const baseRes = await fetch(`https://huggingface.co/${rawBase}/raw/main/config.json`)
      if (baseRes.ok && typeof baseRes.json === 'function') {
        const baseJson = await baseRes.json()
        if (baseJson && typeof baseJson === 'object') {
          const unwrappedVision =
            key === 'img_processor' && baseJson.vision_config && typeof baseJson.vision_config === 'object'
              ? baseJson.vision_config
              : baseJson
          const merged = { ...unwrappedVision, ...sub }
          updated = { ...updated, [key]: merged }
          if (key === 'img_processor' && !updated.vision_config) {
            updated = { ...updated, vision_config: merged }
          }
        }
      }
    } catch {
      // Fall back to parseConfig defaults if base repo config is unreachable
    }
  }
  return updated
}

export function fetchCompiledScene(modelId: string, signal?: AbortSignal): Promise<CompiledModelScene> {
  if (signal?.aborted) {
    return Promise.reject(new DOMException('Aborted', 'AbortError'))
  }
  let p = cache.scenes.get(modelId)
  if (!p) {
    p = (async () => {
      try {
        const evidence = await loadModelEvidence(modelId)
        const scene = compileModelScene(evidence)
        cache.resolvedScenes.set(modelId, scene)
        return scene
      } catch (err) {
        throw classifyCaughtError(err, modelId)
      }
    })()

    cache.scenes.set(modelId, p)
    p.catch(() => {
      if (cache.scenes.get(modelId) === p) {
        cache.scenes.delete(modelId)
        cache.resolvedScenes.delete(modelId)
      }
    })
  }
  return raceWithAbort(p, signal)
}

export function fetchArchSpec(modelId: string, signal?: AbortSignal): Promise<ArchSpec> {
  if (signal?.aborted) {
    return Promise.reject(new DOMException('Aborted', 'AbortError'))
  }
  let p = cache.specs.get(modelId)
  if (!p) {
    p = fetchCompiledScene(modelId).then(scene => scene.archSpec)
    cache.specs.set(modelId, p)
    p.catch(() => {
      if (cache.specs.get(modelId) === p) {
        cache.specs.delete(modelId)
      }
    })
  }
  return raceWithAbort(p, signal)
}

const probeLocks = new Map<string, Promise<void>>()

function withProbeLock<T>(key: string, fn: () => Promise<T>): Promise<T> {
  const prev = probeLocks.get(key) ?? Promise.resolve()
  const run = prev.catch(() => {}).then(fn)
  const tail = run.then(
    () => undefined,
    () => undefined
  )
  probeLocks.set(key, tail)
  tail.finally(() => {
    if (probeLocks.get(key) === tail) probeLocks.delete(key)
  })
  return run
}

export function fetchModelInventory(
  modelId: string,
  signal?: AbortSignal,
  activeLayer?: number | null,
  revision = 'main',
  stack: 'text' | 'vision' = 'text'
): Promise<InventoryResult> {
  if (signal?.aborted) {
    return Promise.reject(new DOMException('Aborted', 'AbortError'))
  }
  const hasLayer = activeLayer !== undefined && activeLayer !== null
  const baseKey = `${modelId}@${revision}`
  const cacheKey = hasLayer ? `${baseKey}:${stack}:layer=${activeLayer}` : baseKey
  let p = cache.inventories.get(cacheKey)
  if (!p) {
    const existingScene = revision === 'main' ? cache.scenes.get(modelId) : undefined
    if (existingScene) {
      p = withProbeLock(baseKey, async () => {
        const scene = cache.resolvedScenes.get(modelId) ?? (await existingScene)
        if (hasLayer && scene.evidence.inventory.available && scene.evidence.inventory.coverage.shardsNotInspected > 0) {
          const updatedEvidence = await probeLayerShardIntoEvidence(scene.evidence, activeLayer!, { stack })
          if (updatedEvidence !== scene.evidence) {
            updateEvidenceCache(modelId, revision, updatedEvidence)
            const nextScene = compileModelScene(updatedEvidence)
            cache.resolvedScenes.set(modelId, nextScene)
            cache.scenes.set(modelId, Promise.resolve(nextScene))
            cache.specs.set(modelId, Promise.resolve(nextScene.archSpec))
          }
          // Evict if any shard for this layer/stack is still unprobed so retries can finish loading it.
          const rawLayerTensors = updatedEvidence.schedule.layerTensorsByIndex[activeLayer!] ?? []
          const isVisionKey = (k: string) => /(?:^|\.)(?:visual|vision_tower|vision_model|vision_encoder|img_processor|image_encoder|vit|siglip|clip_vision|dinov2)\./i.test(k)
          const scoped = stack === 'vision'
            ? rawLayerTensors.filter(t => isVisionKey(t.key))
            : rawLayerTensors.filter(t => !isVisionKey(t.key))
          const layerTensors = scoped.length > 0 ? scoped : rawLayerTensors
          const probedSet = new Set(updatedEvidence.probedShards)
          const hasRemaining = layerTensors.some(t => t.shard && !probedSet.has(t.shard))
          if (hasRemaining && cache.inventories.get(cacheKey) === p) {
            cache.inventories.delete(cacheKey)
          }
          return updatedEvidence.inventory
        }
        return scene.evidence.inventory
      })
    } else {
      let base = cache.inventories.get(baseKey)
      if (!base) {
        base = fetchInventory(modelId, undefined, revision)
        cache.inventories.set(baseKey, base)
        base.catch(() => {
          if (cache.inventories.get(baseKey) === base) cache.inventories.delete(baseKey)
        })
      }
      p = hasLayer
        ? base.then(inv =>
            inv.available && inv.coverage.shardsNotInspected > 0
              ? fetchInventory(modelId, undefined, revision, activeLayer)
              : inv
          )
        : base
    }
    cache.inventories.set(cacheKey, p)
    p.catch(() => {
      if (cache.inventories.get(cacheKey) === p) {
        cache.inventories.delete(cacheKey)
      }
    })
  }

  return raceWithAbort(p, signal)
}

/**
 * Generate standalone vector SVG for any preset (1, 2, 3) or custom workspace arrangement
 * through the unified `CompiledModelScene` pipeline (preserving patches, badges, and verified tensors).
 */
export async function generateDiagramSvg(
  modelId: string,
  mode: 'preset1' | 'preset2' | 'preset3' | 'workspace',
  workspaceState?: Partial<WorkspaceState>,
  signal?: AbortSignal
): Promise<string> {
  const scene = await fetchCompiledScene(modelId, signal)
  if (workspaceState?.selectedLayer != null && scene.evidence.inventory.coverage.shardsNotInspected > 0) {
    await fetchModelInventory(modelId, signal, workspaceState.selectedLayer).catch(err => {
      if (err instanceof DOMException && err.name === 'AbortError') throw err
      if (err && typeof err === 'object' && 'name' in err && err.name === 'AbortError') throw err
      return null
    })
  }
  const latestScene = getCachedCompiledScene(modelId) ?? scene
  return latestScene.exportAll4Modes(workspaceState)[mode].svg
}

function parseSvgDimensions(svgString: string): { width: number; height: number } {
  const vbMatch = /viewBox=["'][\d.\-]+\s+[\d.\-]+\s+([\d.]+)\s+([\d.]+)["']/.exec(svgString)
  if (vbMatch) {
    const w = Number(vbMatch[1])
    const h = Number(vbMatch[2])
    if (Number.isFinite(w) && Number.isFinite(h) && w > 0 && h > 0) {
      return { width: w, height: h }
    }
  }
  const wMatch = /\bwidth=["']([\d.]+)["']/.exec(svgString)
  const hMatch = /\bheight=["']([\d.]+)["']/.exec(svgString)
  return {
    width: wMatch ? Number(wMatch[1]) || 1400 : 1400,
    height: hMatch ? Number(hMatch[1]) || 900 : 900,
  }
}

// Client-side SVG -> PNG conversion using HTML5 Canvas with safe dimension clamping
export function svgToPngBlob(svgString: string, scale = 2): Promise<Blob> {
  return new Promise((resolve, reject) => {
    const img = new Image()
    const blob = new Blob([svgString], { type: 'image/svg+xml;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    img.onload = () => {
      URL.revokeObjectURL(url)
      const fallback = parseSvgDimensions(svgString)
      const w = img.naturalWidth || fallback.width
      const h = img.naturalHeight || fallback.height

      // Clamp canvas size so Safari / mobile browsers do not exceed max canvas area (~16.7M px) or 4096px edge
      const MAX_DIM = 4096
      const MAX_AREA = 16_777_216
      const dimScale = Math.min(scale, MAX_DIM / w, MAX_DIM / h)
      const areaScale = Math.sqrt(MAX_AREA / (w * h))
      const safeScale = Math.max(0.25, Math.min(dimScale, areaScale))

      const canvas = document.createElement('canvas')
      canvas.width = Math.max(1, Math.round(w * safeScale))
      canvas.height = Math.max(1, Math.round(h * safeScale))
      const ctx = canvas.getContext('2d')
      if (!ctx) {
        reject(new Error('Canvas context not available'))
        return
      }
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height)
      canvas.toBlob(b => {
        if (b) resolve(b)
        else reject(new Error('PNG export failed'))
      }, 'image/png')
    }
    img.onerror = () => {
      URL.revokeObjectURL(url)
      reject(new Error('Failed to load SVG into image for PNG rendering'))
    }
    img.src = url
  })
}

export function triggerDownload(content: Blob | string, filename: string): void {
  const blob =
    typeof content === 'string'
      ? new Blob([content], { type: 'image/svg+xml;charset=utf-8' })
      : content
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  document.body.appendChild(a)
  a.click()
  document.body.removeChild(a)
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

/** Sanitize a model identifier for safe use in exported filenames. */
export function sanitizeExportFilename(modelId: string): string {
  return modelId.replace(/[/:\s]+/g, '_')
}

/**
 * Advanced export with 4 export modes:
 * - preset1 (Overview)
 * - preset2 (Module Detail)
 * - preset3 (Deep Detail)
 * - workspace (Current Arrangement)
 */
export async function downloadArchitectureDiagram(
  modelId: string,
  mode: 'preset1' | 'preset2' | 'preset3' | 'workspace',
  format: 'svg' | 'png',
  workspaceState?: Partial<WorkspaceState>,
  scale = 2
): Promise<void> {
  const svg = await generateDiagramSvg(modelId, mode, workspaceState)
  const safeName = sanitizeExportFilename(modelId)
  const filename = `${safeName}-${mode}.${format}`

  if (format === 'svg') {
    triggerDownload(svg, filename)
  } else {
    const blob = await svgToPngBlob(svg, scale)
    triggerDownload(blob, filename)
  }
}

// Backward-compatible wrapper for existing downloads
export async function downloadDiagram(modelId: string, format: 'svg' | 'png', scale = 2): Promise<void> {
  return downloadArchitectureDiagram(modelId, 'preset1', format, undefined, scale)
}

export function fetchDiagramSvg(modelId: string, signal?: AbortSignal): Promise<string> {
  return generateDiagramSvg(modelId, 'preset1', undefined, signal)
}

// Backward-compatibility wrappers
export async function fetchGraph(
  modelId: string,
  layer?: number | null,
  level = 0,
  signal?: AbortSignal
): Promise<any> {
  const spec = await fetchArchSpec(modelId, signal)
  return {
    model_id: modelId,
    architecture: spec.architecture,
    level,
    active_layer: layer,
    nodes: [],
    edges: [],
  }
}

export async function downloadGraphExport(
  modelId: string,
  format: 'svg' | 'png',
  _level = 0,
  _layer?: number | null
): Promise<void> {
  return downloadArchitectureDiagram(modelId, 'preset1', format)
}
