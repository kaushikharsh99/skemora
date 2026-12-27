import type { TensorInfo, MetadataCoverage, ConfidenceLevel, ModelComponent } from './types'
import { buildRepoDiscoveryPlan, type DiscoveredWeightSource, type RepoTreeEntry } from './discovery'
import { getLocalCheckpoint } from '../engine/structural/localCheckpoint'

import { DTYPE_BYTES, computeTensorBytes } from '../engine/quantization/dtypes'
import { MAX_HEADER_BYTES } from '../formats/common/binaryReader'
import { encodeHfPath, encodeHfRevision } from '../formats/common/hfUrl'

export { DTYPE_BYTES }

// In-memory cache keyed by modelId@revision
interface CacheEntry {
  tensors: TensorInfo[]
  coverage: MetadataCoverage
  available: boolean
  note?: string | null
  weightMap?: Record<string, string>
  prefixByShard?: Record<string, string>
  allShards?: string[]
  inspectedShards?: Set<string>
}

const INVENTORY_CACHE = new Map<string, CacheEntry>()
const SHARD_HEADER_CACHE = new Map<string, Record<string, any>>()

export function clearTensorCache(): void {
  INVENTORY_CACHE.clear()
  SHARD_HEADER_CACHE.clear()
}

function fastCompareName(a: TensorInfo, b: TensorInfo): number {
  return a.name < b.name ? -1 : a.name > b.name ? 1 : 0
}

function isAbortError(err: unknown, signal?: AbortSignal): boolean {
  if (signal?.aborted) return true
  if (err && typeof err === 'object' && 'name' in err && (err as any).name === 'AbortError') return true
  return false
}

function isSafeRangeResponse(res: Response, maxUnrangedBytes: number): boolean {
  if (res.status === 206) return true
  if (res.status !== 200) return false
  const contentRange = res.headers?.get?.('Content-Range') || res.headers?.get?.('content-range')
  if (contentRange) return true
  const contentLengthRaw = res.headers?.get?.('Content-Length') || res.headers?.get?.('content-length')
  if (contentLengthRaw !== null && contentLengthRaw !== undefined && contentLengthRaw !== '') {
    const contentLength = Number(contentLengthRaw)
    if (Number.isFinite(contentLength) && contentLength >= 0 && contentLength <= maxUnrangedBytes) {
      return true
    }
  }
  return false
}

async function cancelAndAbortResponse(res: Response, controller: AbortController): Promise<void> {
  try {
    await res.body?.cancel?.()
  } catch {
    // ignore stream cancel errors
  }
  controller.abort()
}

function linkAbortSignal(outer?: AbortSignal): { controller: AbortController; cleanup: () => void } {
  const controller = new AbortController()
  if (!outer) {
    return { controller, cleanup: () => {} }
  }
  if (outer.aborted) {
    controller.abort(outer.reason)
    return { controller, cleanup: () => {} }
  }
  const onAbort = () => controller.abort(outer.reason)
  outer.addEventListener('abort', onAbort, { once: true })
  return {
    controller,
    cleanup: () => outer.removeEventListener('abort', onAbort),
  }
}

/**
 * Fetch a safetensors file header safely using HTTP Range requests.
 * Requires HTTP 206 (or bounded Content-Range / small Content-Length) and aborts HTTP 200 streams
 * so multi-GB files are never downloaded.
 */
export async function fetchShardHeader(
  fileUrl: string,
  cacheKey: string,
  signal?: AbortSignal
): Promise<Record<string, any> | null> {
  if (signal?.aborted) {
    throw new DOMException('Aborted', 'AbortError')
  }
  if (SHARD_HEADER_CACHE.has(cacheKey)) {
    return SHARD_HEADER_CACHE.get(cacheKey)!
  }

  const probeLink = linkAbortSignal(signal)
  try {
    // 128KB initial probe
    const probeRes = await fetch(fileUrl, {
      headers: { Range: 'bytes=0-131071' },
      signal: probeLink.controller.signal,
    })

    if (!probeRes.ok && probeRes.status !== 206) {
      return null
    }

    if (!isSafeRangeResponse(probeRes, 2_000_000)) {
      await cancelAndAbortResponse(probeRes, probeLink.controller)
      return null
    }

    const buf = await probeRes.arrayBuffer()
    if (buf.byteLength < 8) return null

    const view = new DataView(buf)
    const low = view.getUint32(0, true)
    const high = view.getUint32(4, true)
    const headerLength = low + high * 0x100000000

    // Safety checks: header length must be positive and within unified MAX_HEADER_BYTES cap
    if (headerLength <= 0 || headerLength > MAX_HEADER_BYTES) {
      return null
    }

    let jsonBuf: ArrayBuffer
    if (headerLength <= buf.byteLength - 8) {
      jsonBuf = buf.slice(8, 8 + headerLength)
    } else {
      // Header is larger than initial 128 KB probe, fetch exact header range
      const endByte = 8 + headerLength - 1
      const restLink = linkAbortSignal(signal)
      try {
        const restRes = await fetch(fileUrl, {
          headers: { Range: `bytes=8-${endByte}` },
          signal: restLink.controller.signal,
        })
        if (!restRes.ok && restRes.status !== 206) {
          return null
        }
        if (!isSafeRangeResponse(restRes, MAX_HEADER_BYTES)) {
          await cancelAndAbortResponse(restRes, restLink.controller)
          return null
        }
        const restRaw = await restRes.arrayBuffer()
        const restRange = restRes.headers?.get?.('content-range') ?? ''
        const startsAtZero = restRes.status === 200 || /^bytes\s+0-/i.test(restRange)
        jsonBuf = startsAtZero && restRaw.byteLength >= 8 + headerLength
          ? restRaw.slice(8, 8 + headerLength)
          : restRaw.byteLength > headerLength
            ? restRaw.slice(0, headerLength)
            : restRaw
      } finally {
        restLink.cleanup()
      }
    }

    const text = new TextDecoder('utf-8').decode(jsonBuf)
    const parsed = JSON.parse(text)
    SHARD_HEADER_CACHE.set(cacheKey, parsed)
    return parsed
  } catch (err) {
    if (isAbortError(err, signal)) {
      throw err
    }
    return null
  } finally {
    probeLink.cleanup()
  }
}

/**
 * Run tasks with a maximum concurrency limit
 */
async function runConcurrent<T, R>(
  items: T[],
  concurrency: number,
  fn: (item: T) => Promise<R>
): Promise<R[]> {
  const results: R[] = new Array(items.length)
  let index = 0

  async function worker() {
    while (index < items.length) {
      const i = index++
      results[i] = await fn(items[i])
    }
  }

  const workers = Array.from({ length: Math.min(concurrency, items.length) }, () => worker())
  await Promise.all(workers)
  return results
}

export interface InventoryResult {
  tensors: TensorInfo[]
  available: boolean
  note?: string | null
  coverage: MetadataCoverage
}

export interface TensorIndex {
  find(layer: number | null, moduleOrCat: string, component?: ModelComponent): TensorInfo[]
  byLayer(layer: number | null, component?: ModelComponent): TensorInfo[]
}

/**
 * Build an O(1) lookup index over TensorInfo[] by (component, layer, module/category)
 */
export function indexTensors(tensors: TensorInfo[]): TensorIndex {
  const byMod = new Map<string, TensorInfo[]>()
  const byCat = new Map<string, TensorInfo[]>()
  const byLayerAll = new Map<string, TensorInfo[]>()

  const pushMap = (map: Map<string, TensorInfo[]>, key: string, t: TensorInfo) => {
    let arr = map.get(key)
    if (!arr) {
      arr = []
      map.set(key, arr)
    }
    arr.push(t)
  }

  for (const t of tensors) {
    const lKey = t.layer === null || t.layer === undefined ? 'null' : String(t.layer)
    const comp = t.component ?? 'unknown'

    pushMap(byLayerAll, `*:${lKey}`, t)
    pushMap(byLayerAll, `${comp}:${lKey}`, t)

    if (t.category !== 'quant_scale') {
      pushMap(byMod, `*:${lKey}:${t.module}`, t)
      pushMap(byMod, `${comp}:${lKey}:${t.module}`, t)
      if (t.category !== t.module) {
        pushMap(byCat, `*:${lKey}:${t.category}`, t)
        pushMap(byCat, `${comp}:${lKey}:${t.category}`, t)
      }
    } else {
      pushMap(byMod, `*:${lKey}:quant_scale`, t)
      pushMap(byMod, `${comp}:${lKey}:quant_scale`, t)
    }
  }

  return {
    find(layer: number | null, moduleOrCat: string, component?: ModelComponent): TensorInfo[] {
      const lKey = layer === null || layer === undefined ? 'null' : String(layer)
      const cKey = component ?? '*'
      const mList = byMod.get(`${cKey}:${lKey}:${moduleOrCat}`)
      const cList = byCat.get(`${cKey}:${lKey}:${moduleOrCat}`)
      if (mList && cList) return [...mList, ...cList]
      return mList ?? cList ?? []
    },
    byLayer(layer: number | null, component?: ModelComponent): TensorInfo[] {
      const lKey = layer === null || layer === undefined ? 'null' : String(layer)
      const cKey = component ?? '*'
      return byLayerAll.get(`${cKey}:${lKey}`) ?? []
    },
  }
}

function isPriorityTensorName(
  name: string,
  activeLayer?: number | null,
  activeVisionLayer?: number | null
): boolean {
  if (
    name.includes('embed_tokens') ||
    name.includes('wte') ||
    name.includes('wpe') ||
    name.includes('lm_head') ||
    name.includes('model.norm') ||
    name.includes('ln_f') ||
    name.includes('vision_') ||
    name.includes('visual.') ||
    name.includes('vit.') ||
    name.includes('dinov2.') ||
    name.includes('patch_embed') ||
    name.includes('patch_conv') ||
    name.includes('multi_modal_projector') ||
    name.includes('merger') ||
    name.includes('mlp1') ||
    name.includes('cross_attn')
  ) {
    return true
  }
  if (activeLayer !== undefined && activeLayer !== null) {
    if (name.includes(`layers.${activeLayer}.`) || name.includes(`.h.${activeLayer}.`)) {
      return true
    }
  }
  if (activeVisionLayer !== undefined && activeVisionLayer !== null) {
    if (name.includes(`blocks.${activeVisionLayer}.`) || name.includes(`layer.${activeVisionLayer}.`)) {
      return true
    }
  }
  return false
}

function buildTensorFromMeta(
  name: string,
  meta: any,
  shard: string
): TensorInfo {
  const hasShape = Boolean(meta && Array.isArray(meta.shape))
  const shape: number[] | null = hasShape ? meta.shape : null
  const numel: number | null = shape ? shape.reduce((a, b) => a * b, 1) : null
  const dtype: string | null = hasShape && meta.dtype ? String(meta.dtype).toUpperCase() : null
  const offsets = hasShape ? meta.data_offsets : null
  const nbytes =
    offsets && offsets.length === 2
      ? offsets[1] - offsets[0]
      : numel !== null && dtype
        ? computeTensorBytes(dtype, numel)
        : null

  return {
    name,
    shape,
    dtype,
    numel,
    bytes: nbytes,
    shard,
    module: 'unknown',
    category: 'unknown',
    layer: null,
    expert: null,
    is_verified_shape: hasShape,
  }
}

/**
 * Fetch tensor inventory and metadata coverage for a model checkpoint.
 * Supports sharded checkpoints via model.safetensors.index.json and single safetensors files.
 * Checks index.json first to avoid spurious 404 probes on sharded models.
 * Inspects all shard headers up to a safe limit (default 24 shards) using concurrent bounded HTTP Range requests.
 */
export async function fetchInventory(
  modelId: string,
  signal?: AbortSignal,
  revision = 'main',
  activeLayer?: number | null,
  activeVisionLayer: number | null = 0
): Promise<InventoryResult> {
  if (signal?.aborted) {
    throw new DOMException('Aborted', 'AbortError')
  }

  const localBundle = getLocalCheckpoint(modelId)
  if (localBundle) {
    return localBundle.inventory
  }

  const cacheKey = `${modelId}@${revision}`
  const encodedRev = encodeHfRevision(revision)
  if (INVENTORY_CACHE.has(cacheKey)) {
    const cached = INVENTORY_CACHE.get(cacheKey)!
    // If partial sharded checkpoint and activeLayer needs uninspected shards, fetch those missing shards
    if (
      cached.available &&
      cached.coverage.shardsNotInspected > 0 &&
      cached.weightMap &&
      cached.allShards &&
      cached.inspectedShards &&
      activeLayer !== undefined &&
      activeLayer !== null
    ) {
      const neededShards = new Set<string>()
      for (const [name, shard] of Object.entries(cached.weightMap)) {
        if (
          !cached.inspectedShards.has(shard) &&
          (name.includes(`layers.${activeLayer}.`) || name.includes(`.h.${activeLayer}.`))
        ) {
          neededShards.add(shard)
        }
      }
      if (neededShards.size > 0) {
        const extraHeaders = new Map<string, Record<string, any>>()
        await runConcurrent(Array.from(neededShards), 4, async shardName => {
          const shardUrl = `https://huggingface.co/${modelId}/resolve/${encodedRev}/${encodeHfPath(shardName)}`
          const header = await fetchShardHeader(shardUrl, `${cacheKey}:${shardName}`, signal)
          if (header) {
            extraHeaders.set(shardName, header)
            cached.inspectedShards!.add(shardName)
          }
        })
        if (extraHeaders.size > 0) {
          for (const t of cached.tensors) {
            const h = extraHeaders.get(t.shard)
            if (!h) continue
            const pfx = cached.prefixByShard?.[t.shard] ?? ''
            const rawKey = pfx && t.name.startsWith(pfx) ? t.name.slice(pfx.length) : t.name
            const entryMeta = h[rawKey] ?? h[t.name]
            if (entryMeta && Array.isArray(entryMeta.shape)) {
              const updated = buildTensorFromMeta(t.name, entryMeta, t.shard)
              t.shape = updated.shape
              t.dtype = updated.dtype
              t.numel = updated.numel
              t.bytes = updated.bytes
              t.is_verified_shape = true
            }
          }
          const verifiedCount = cached.tensors.filter(t => t.is_verified_shape).length
          const shardsNotInspected = cached.allShards.length - cached.inspectedShards.size
          cached.coverage = {
            ...cached.coverage,
            tensorsWithVerifiedShapes: verifiedCount,
            tensorsWithoutShapeMetadata: cached.tensors.length - verifiedCount,
            shardsInspected: cached.inspectedShards.size,
            shardsNotInspected,
            confidence: verifiedCount === cached.tensors.length ? 'verified' : 'partial',
          }
          cached.note =
            shardsNotInspected === 0
              ? `All ${cached.allShards.length} shards inspected (${verifiedCount} / ${cached.tensors.length} tensors verified)`
              : `${cached.inspectedShards.size} / ${cached.allShards.length} shards inspected (${verifiedCount} verified, ${cached.tensors.length - verifiedCount} uninspected)`
        }
      }
    }

    return {
      tensors: cached.tensors,
      available: cached.available,
      note: cached.note,
      coverage: cached.coverage,
    }
  }

  try {
    // -------------------------------------------------------------
    // Strategy 0: Check HF file tree API when available to avoid 404 console probes
    // -------------------------------------------------------------
    let hasIndex: boolean | null = null
    let hasSingle: boolean | null = null
    let treeEntries: RepoTreeEntry[] | null = null
    let modelIndexJson: Record<string, any> | null = null
    try {
      const treeUrl = `https://huggingface.co/api/models/${modelId}/tree/${encodedRev}?recursive=true`
      const treeRes = await fetch(treeUrl, { signal })
      if (treeRes.ok && typeof treeRes.json === 'function') {
        const files = await treeRes.json()
        if (Array.isArray(files)) {
          treeEntries = files
          hasIndex = files.some((f: any) => f?.path === 'model.safetensors.index.json')
          hasSingle = files.some((f: any) => f?.path === 'model.safetensors')
        }
      }
    } catch (err) {
      if (isAbortError(err, signal)) throw err
    }

    // If tree reveals multi-container / Diffusers subfolders or custom filenames beyond root model.safetensors*,
    // use the canonical multi-container discovery plan without double-counting .fp16 / monolithic mirrors.
    if (treeEntries && treeEntries.length > 0) {
      if (treeEntries.some(e => e.path === 'model_index.json')) {
        try {
          const miRes = await fetch(`https://huggingface.co/${modelId}/raw/${encodedRev}/model_index.json`, { signal })
          if (miRes.ok && typeof miRes.json === 'function') {
            modelIndexJson = await miRes.json()
          }
        } catch (err) {
          if (isAbortError(err, signal)) throw err
        }
      }

      const plan = buildRepoDiscoveryPlan(treeEntries, modelIndexJson)
      const isMultiContainer =
        plan.weightSources.length > 1 ||
        plan.weightSources.some(
          w => w.componentPrefix !== '' || (w.path !== 'model.safetensors' && w.path !== 'model.safetensors.index.json')
        )

      if (isMultiContainer && plan.weightSources.length > 0) {
        const tensors: TensorInfo[] = []
        const allShardKeys: string[] = []
        const inspectedShards = new Set<string>()
        const weightMap: Record<string, string> = {}
        const MAX_MULTI_SHARDS = 24
        const tasks: Array<{ prefix: string; shardPath: string; nameMap?: Array<[string, string]> }> = []
        const prefixByShard: Record<string, string> = {}

        const resolvedSources: Array<{
          src: DiscoveredWeightSource
          indexWeightMap?: Record<string, string>
        }> = []

        await runConcurrent(plan.weightSources, 4, async src => {
          if (src.kind === 'index') {
            try {
              const idxRes = await fetch(`https://huggingface.co/${modelId}/raw/${encodedRev}/${encodeHfPath(src.path)}`, { signal })
              if (idxRes.ok && typeof idxRes.json === 'function') {
                const idxJson = await idxRes.json()
                resolvedSources.push({ src, indexWeightMap: idxJson?.weight_map || {} })
              }
            } catch (err) {
              if (isAbortError(err, signal)) throw err
            }
          } else {
            resolvedSources.push({ src })
          }
        })

        for (const { src, indexWeightMap } of resolvedSources) {
          if (src.kind === 'index' && indexWeightMap) {
            const slash = src.path.lastIndexOf('/')
            const baseDir = slash >= 0 ? src.path.slice(0, slash + 1) : ''
            const shardSet = new Set<string>()
            for (const [rawName, relShard] of Object.entries(indexWeightMap)) {
              const fullShard = `${baseDir}${relShard}`
              const namespaced = `${src.componentPrefix}${rawName}`
              weightMap[namespaced] = fullShard
              shardSet.add(fullShard)
            }
            for (const sPath of shardSet) {
              if (!allShardKeys.includes(sPath)) allShardKeys.push(sPath)
              if (src.componentPrefix) prefixByShard[sPath] = src.componentPrefix
              if (tasks.length < MAX_MULTI_SHARDS) {
                tasks.push({ prefix: src.componentPrefix, shardPath: sPath })
              }
            }
          } else if (src.kind === 'single') {
            if (!allShardKeys.includes(src.path)) allShardKeys.push(src.path)
            if (src.componentPrefix) prefixByShard[src.path] = src.componentPrefix
            if (tasks.length < MAX_MULTI_SHARDS) {
              tasks.push({ prefix: src.componentPrefix, shardPath: src.path })
            }
          }
        }

        const headerByShard = new Map<string, Record<string, any>>()
        await runConcurrent(tasks, 6, async item => {
          const url = `https://huggingface.co/${modelId}/resolve/${encodedRev}/${encodeHfPath(item.shardPath)}`
          const header = await fetchShardHeader(url, `${cacheKey}:${item.shardPath}`, signal)
          if (header) {
            headerByShard.set(item.shardPath, header)
            inspectedShards.add(item.shardPath)
          }
        })

        const seenNames = new Set<string>()
        for (const [namespaced, fullShard] of Object.entries(weightMap)) {
          const srcObj = resolvedSources.find(rs => rs.indexWeightMap && `${rs.src.componentPrefix}` === (namespaced.includes('.') ? '' : ''))
          void srcObj
          const hdr = headerByShard.get(fullShard)
          // Match either exact raw tensor name or strip prefix added above
          let rawKey = namespaced
          if (hdr && !(rawKey in hdr)) {
            const firstDot = namespaced.indexOf('.')
            if (firstDot > 0) rawKey = namespaced.slice(firstDot + 1)
          }
          const meta = hdr ? hdr[rawKey] ?? hdr[namespaced] : null
          if (!seenNames.has(namespaced)) {
            seenNames.add(namespaced)
            tensors.push(buildTensorFromMeta(namespaced, meta, fullShard))
          }
        }

        for (const item of tasks) {
          const hdr = headerByShard.get(item.shardPath)
          if (!hdr) continue
          // Single-file components not represented in weightMap
          const usedByIndex = Object.values(weightMap).includes(item.shardPath)
          if (usedByIndex) continue
          for (const [rawName, meta] of Object.entries<any>(hdr)) {
            if (rawName === '__metadata__') continue
            const namespaced = `${item.prefix}${rawName}`
            if (!seenNames.has(namespaced)) {
              seenNames.add(namespaced)
              tensors.push(buildTensorFromMeta(namespaced, meta, item.shardPath))
            }
          }
        }

        tensors.sort(fastCompareName)
        const verifiedCount = tensors.filter(t => t.is_verified_shape).length
        const shardsNotInspected = Math.max(0, allShardKeys.length - inspectedShards.size)
        const confidence: ConfidenceLevel =
          verifiedCount > 0 && verifiedCount === tensors.length && shardsNotInspected === 0
            ? 'verified'
            : verifiedCount > 0
              ? 'partial'
              : 'config'

        const coverage: MetadataCoverage = {
          totalNamedTensors: tensors.length,
          tensorsWithVerifiedShapes: verifiedCount,
          tensorsWithoutShapeMetadata: tensors.length - verifiedCount,
          shardsInspected: inspectedShards.size,
          shardsNotInspected,
          confidence,
          modelRevision: revision,
        }
        const compsLabel = plan.weightSources.map(s => s.componentName).join(', ')
        const note = `${inspectedShards.size} / ${allShardKeys.length} component file(s) inspected (${compsLabel} · ${verifiedCount} verified)`

        const entry: CacheEntry = {
          tensors,
          available: tensors.length > 0,
          note,
          coverage,
          weightMap,
          prefixByShard,
          allShards: allShardKeys,
          inspectedShards,
        }
        INVENTORY_CACHE.set(cacheKey, entry)
        return { tensors, available: tensors.length > 0, note, coverage }
      }
    }

    // -------------------------------------------------------------
    // Strategy 1: Sharded model via model.safetensors.index.json
    // -------------------------------------------------------------
    const indexRes =
      hasIndex !== false
        ? await fetch(`https://huggingface.co/${modelId}/raw/${encodedRev}/model.safetensors.index.json`, { signal })
        : null

    if (indexRes && indexRes.ok) {
      const indexJson = await indexRes.json()
      const weightMap: Record<string, string> = indexJson.weight_map || {}
      const allShards: string[] = Array.from(new Set(Object.values(weightMap)))

      const MAX_SHARDS_TO_INSPECT = 24
      const shardsToInspect = new Set<string>()

      if (allShards.length <= MAX_SHARDS_TO_INSPECT) {
        allShards.forEach(s => shardsToInspect.add(s))
      } else {
        // Prioritize embeddings, lm_head, final_norm, vision/projector/cross_attn, and active layers
        for (const [name, shard] of Object.entries(weightMap)) {
          if (isPriorityTensorName(name, activeLayer, activeVisionLayer)) {
            shardsToInspect.add(shard)
          }
          if (shardsToInspect.size >= MAX_SHARDS_TO_INSPECT) break
        }
        // Fill remaining budget from beginning of shard list
        for (const shard of allShards) {
          if (shardsToInspect.size >= MAX_SHARDS_TO_INSPECT) break
          shardsToInspect.add(shard)
        }
      }

      const shardsList = Array.from(shardsToInspect)
      const shardHeaderMap = new Map<string, Record<string, any>>()
      await runConcurrent(shardsList, 6, async shardName => {
        const shardUrl = `https://huggingface.co/${modelId}/resolve/${encodedRev}/${encodeHfPath(shardName)}`
        const header = await fetchShardHeader(shardUrl, `${cacheKey}:${shardName}`, signal)
        if (header) {
          shardHeaderMap.set(shardName, header)
        }
      })

      const tensors: TensorInfo[] = []
      const inspectedShards = new Set<string>()
      for (const shard of allShards) {
        if (shardHeaderMap.has(shard)) {
          inspectedShards.add(shard)
        }
      }

      for (const [name, shard] of Object.entries(weightMap)) {
        const shardMeta = shardHeaderMap.get(shard)
        const meta = shardMeta ? shardMeta[name] : null
        tensors.push(buildTensorFromMeta(name, meta, shard))
      }

      tensors.sort(fastCompareName)

      const verifiedCount = tensors.filter(t => t.is_verified_shape).length
      const shardsNotInspected = allShards.length - inspectedShards.size
      const confidence: ConfidenceLevel =
        verifiedCount === tensors.length && shardsNotInspected === 0
          ? 'verified'
          : verifiedCount > 0
            ? 'partial'
            : 'config'

      const coverage: MetadataCoverage = {
        totalNamedTensors: tensors.length,
        tensorsWithVerifiedShapes: verifiedCount,
        tensorsWithoutShapeMetadata: tensors.length - verifiedCount,
        shardsInspected: inspectedShards.size,
        shardsNotInspected,
        confidence,
        modelRevision: revision,
      }

      const note =
        shardsNotInspected === 0
          ? `All ${allShards.length} shards inspected (${verifiedCount} / ${tensors.length} tensors verified)`
          : `${inspectedShards.size} / ${allShards.length} shards inspected (${verifiedCount} verified, ${tensors.length - verifiedCount} uninspected)`

      const entry: CacheEntry = {
        tensors,
        available: true,
        note,
        coverage,
        weightMap,
        allShards,
        inspectedShards,
      }
      INVENTORY_CACHE.set(cacheKey, entry)
      return { tensors, available: true, note, coverage }
    }

    // -------------------------------------------------------------
    // Strategy 2: Try single model.safetensors
    // -------------------------------------------------------------
    const singleUrl = `https://huggingface.co/${modelId}/resolve/${encodedRev}/model.safetensors`
    const singleHeader =
      hasSingle !== false
        ? await fetchShardHeader(singleUrl, `${cacheKey}:single`, signal)
        : null

    if (singleHeader) {
      const tensors: TensorInfo[] = []
      for (const [name, meta] of Object.entries<any>(singleHeader)) {
        if (name === '__metadata__') continue
        tensors.push(buildTensorFromMeta(name, meta, 'model.safetensors'))
      }

      tensors.sort(fastCompareName)

      const verifiedCount = tensors.filter(t => t.is_verified_shape).length
      const coverage: MetadataCoverage = {
        totalNamedTensors: tensors.length,
        tensorsWithVerifiedShapes: verifiedCount,
        tensorsWithoutShapeMetadata: tensors.length - verifiedCount,
        shardsInspected: 1,
        shardsNotInspected: 0,
        confidence: verifiedCount === tensors.length ? 'verified' : 'partial',
        modelRevision: revision,
      }

      const res: InventoryResult = {
        tensors,
        available: true,
        note: `Single-file safetensors checkpoint verified (${tensors.length} tensors)`,
        coverage,
      }
      INVENTORY_CACHE.set(cacheKey, res)
      return res
    }

    // -------------------------------------------------------------
    // Strategy 3: No safetensors found on Hugging Face
    // -------------------------------------------------------------
    const emptyCoverage: MetadataCoverage = {
      totalNamedTensors: 0,
      tensorsWithVerifiedShapes: 0,
      tensorsWithoutShapeMetadata: 0,
      shardsInspected: 0,
      shardsNotInspected: 0,
      confidence: 'unknown',
      modelRevision: revision,
    }

    return {
      tensors: [],
      available: false,
      note: 'No safetensors checkpoint found on Hugging Face (config only)',
      coverage: emptyCoverage,
    }
  } catch (err: any) {
    if (isAbortError(err, signal)) {
      throw err
    }
    const errorCoverage: MetadataCoverage = {
      totalNamedTensors: 0,
      tensorsWithVerifiedShapes: 0,
      tensorsWithoutShapeMetadata: 0,
      shardsInspected: 0,
      shardsNotInspected: 0,
      confidence: 'unknown',
      modelRevision: revision,
    }
    return {
      tensors: [],
      available: false,
      note: `Safetensors metadata extraction error: ${err?.message || String(err)}`,
      coverage: errorCoverage,
    }
  }
}
