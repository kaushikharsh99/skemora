/**
 * Unified Parallel Dual-Source Evidence Loader (`src/modular/evidence/loader.ts`).
 *
 * Fetches `config.json` (plus sub-component configs) AND SafeTensors manifests / minimal Range shard headers
 * in ONE cached flow so DiagramView and SVG export never fire duplicate HF shard probes.
 */
import { getLocalCheckpoint } from '../../engine/structural/localCheckpoint'
import { buildRepoDiscoveryPlan } from '../../graph/discovery'
import { annotate } from '../../graph/mapping'
import { computeTensorBytes } from '../../engine/quantization/dtypes'
import { MAX_HEADER_BYTES, MAX_UNRANGED_PROBE_BYTES, isSafeRangeResponse } from '../../formats/common/binaryReader'
import { encodeHfPath, encodeHfRevision, isSafeHfRepoId } from '../../formats/common/hfUrl'
import type { InventoryResult } from '../../graph/tensors'
import type { MetadataCoverage, TensorInfo } from '../../graph/types'
import { preloadShowcaseForRepo } from '../custom/registry'
import { preloadSubfamiliesForEvidence } from '../subfamilies/registry'
import { computeShapeAlgebra, parseBlockSchedule } from './topology'
import type { BlockScheduleIR, ModelEvidence, SafeTensorsSourceKind, TensorShapeMeta } from './types'

const HEADER_LIMIT_BYTES = MAX_HEADER_BYTES

const SKIP_MODEL_INDEX_KEYS = new Set([
  '_class_name',
  '_diffusers_version',
  '_name_or_path',
  'scheduler',
  'tokenizer',
  'tokenizer_2',
  'tokenizer_3',
  'feature_extractor',
  'image_processor',
  'safety_checker',
])

const EVIDENCE_CACHE = new Map<string, Promise<ModelEvidence>>()

export function clearEvidenceCache(): void {
  EVIDENCE_CACHE.clear()
}

export function updateEvidenceCache(repoId: string, revision: string | undefined, evidence: ModelEvidence): void {
  const rev = revision ?? evidence.revision ?? 'main'
  EVIDENCE_CACHE.set(`${repoId}@${rev}`, Promise.resolve(evidence))
}

export class EvidenceHttpError extends Error {
  status: number
  constructor(message: string, status: number) {
    super(message)
    this.name = 'EvidenceHttpError'
    this.status = status
  }
}

export function parseSafeTensorsHeaderLength(bytes8: Uint8Array): number {
  if (bytes8.byteLength < 8) {
    throw new Error('SafeTensors header prefix requires at least 8 bytes')
  }
  const dv = new DataView(bytes8.buffer, bytes8.byteOffset, 8)
  const low = dv.getUint32(0, true)
  const high = dv.getUint32(4, true)
  const len = low + high * 2 ** 32
  if (!Number.isFinite(len) || len <= 0 || len > HEADER_LIMIT_BYTES) {
    throw new Error(`Invalid SafeTensors header length: ${len}`)
  }
  return len
}

export function extractMetaFromSafeTensorsHeader(
  headerObj: Record<string, any>
): Record<string, TensorShapeMeta> {
  const out: Record<string, TensorShapeMeta> = {}
  for (const [k, v] of Object.entries(headerObj)) {
    if (k === '__metadata__' || !v || typeof v !== 'object') continue
    const validShape = Array.isArray(v.shape) && v.shape.every((d: unknown) => typeof d === 'number' && Number.isSafeInteger(d) && d >= 0)
    const dtype = typeof v.dtype === 'string' ? v.dtype : 'unknown'
    out[k] = validShape ? { shape: v.shape, dtype } : { shape: [], dtype, invalidShape: true }
  }
  return out
}

async function cancelBody(res: Response): Promise<void> {
  try { await res.body?.cancel?.() } catch { /* ignore */ }
}

/** Reads a body from its start in bounded steps, so the rest can be cancelled instead of downloaded. */
function openBodyPrefix(res: Response) {
  const reader = res.body?.getReader?.()
  let bytes = new Uint8Array(0)
  let ended = false
  return {
    /** The first `count` bytes, or fewer when the body is shorter. */
    async read(count: number): Promise<Uint8Array> {
      const chunks = [bytes]
      let total = bytes.byteLength
      while (!ended && total < count) {
        const chunk = reader ? (await reader.read()).value : new Uint8Array(await res.arrayBuffer())
        ended = !reader || !chunk
        if (!chunk) break
        chunks.push(chunk)
        total += chunk.byteLength
      }
      bytes = new Uint8Array(total)
      let offset = 0
      for (const chunk of chunks) {
        bytes.set(chunk, offset)
        offset += chunk.byteLength
      }
      return bytes.subarray(0, count)
    },
    /** Not awaited by callers: the bytes they need are already here. */
    cancel(): void {
      reader?.cancel().catch(() => { /* ignore */ })
    },
  }
}

async function fetchShardHeaderMeta(
  url: string,
  fetchFn: typeof fetch,
  signal?: AbortSignal
): Promise<Record<string, TensorShapeMeta>> {
  const headRes = await fetchFn(url, { headers: { Range: 'bytes=0-7' }, signal })
  if (headRes.status === 401 || headRes.status === 403) {
    await cancelBody(headRes)
    throw new EvidenceHttpError(`HTTP ${headRes.status} accessing '${url}'`, headRes.status)
  }
  if (!headRes.ok && headRes.status !== 206) {
    await cancelBody(headRes)
    throw new EvidenceHttpError(`HTTP ${headRes.status} probing '${url}'`, headRes.status)
  }
  if (!isSafeRangeResponse(headRes, MAX_UNRANGED_PROBE_BYTES)) {
    await cancelBody(headRes)
    throw new Error(`Unsafe unranged HTTP 200 stream refused for ${url}`)
  }
  const probe = openBodyPrefix(headRes)
  let buf: Uint8Array
  let headerLen: number
  try {
    buf = await probe.read(8)
    if (buf.byteLength < 8) {
      throw new Error(`Short response (${buf.byteLength} bytes) for SafeTensors header at ${url}`)
    }
    headerLen = parseSafeTensorsHeaderLength(buf)
    buf = await probe.read(8 + headerLen)
  } finally {
    probe.cancel()
  }
  // If mock or server returned full prefix + header in first response (<= headerLen + 8), parse directly
  if (buf.byteLength >= 8 + headerLen) {
    const text = new TextDecoder('utf-8').decode(buf.subarray(8, 8 + headerLen))
    return extractMetaFromSafeTensorsHeader(JSON.parse(text))
  }
  const jsonRes = await fetchFn(url, {
    headers: { Range: `bytes=8-${8 + headerLen - 1}` },
    signal,
  })
  if (!jsonRes.ok && jsonRes.status !== 206) {
    await cancelBody(jsonRes)
    throw new EvidenceHttpError(`HTTP ${jsonRes.status} reading SafeTensors JSON header at ${url}`, jsonRes.status)
  }
  if (!isSafeRangeResponse(jsonRes, headerLen + 1024)) {
    await cancelBody(jsonRes)
    throw new Error(`Unsafe unranged HTTP 200 stream refused for ${url}`)
  }
  const jsonBody = openBodyPrefix(jsonRes)
  let jsonRaw: Uint8Array
  try {
    jsonRaw = await jsonBody.read(8 + headerLen)
  } finally {
    jsonBody.cancel()
  }
  const contentRange = jsonRes.headers?.get?.('content-range') ?? ''
  const startsAtZero = jsonRes.status === 200 || /^bytes\s+0-/i.test(contentRange)
  const jsonSlice = startsAtZero && jsonRaw.byteLength >= 8 + headerLen
    ? jsonRaw.subarray(8, 8 + headerLen)
    : jsonRaw.byteLength > headerLen
      ? jsonRaw.subarray(0, headerLen)
      : jsonRaw
  const jsonText = new TextDecoder('utf-8').decode(jsonSlice)
  return extractMetaFromSafeTensorsHeader(JSON.parse(jsonText))
}

async function tryFetchJson(
  url: string,
  fetchFn: typeof fetch,
  signal?: AbortSignal
): Promise<{ status: number; json: any | null }> {
  try {
    const res = await fetchFn(url, { signal })
    if (res.status === 401 || res.status === 403) {
      return { status: res.status, json: null }
    }
    if (!res.ok) return { status: res.status, json: null }
    return { status: res.status, json: await res.json() }
  } catch (err) {
    if (err && typeof err === 'object' && 'name' in err && (err as any).name === 'AbortError') {
      throw err
    }
    return { status: 0, json: null }
  }
}

async function resolveCompositeSubConfigs(
  json: Record<string, any>,
  repoId: string,
  fetchFn: typeof fetch,
  signal?: AbortSignal
): Promise<Record<string, any>> {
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
    if (!isSafeHfRepoId(rawBase) || rawBase === repoId) continue

    const baseRes = await tryFetchJson(`https://huggingface.co/${rawBase}/raw/main/config.json`, fetchFn, signal)
    if (baseRes.json && typeof baseRes.json === 'object') {
      const unwrappedVision =
        key === 'img_processor' && baseRes.json.vision_config && typeof baseRes.json.vision_config === 'object'
          ? baseRes.json.vision_config
          : baseRes.json
      const merged = { ...unwrappedVision, ...sub }
      updated = { ...updated, [key]: merged }
      if (key === 'img_processor' && !updated.vision_config) {
        updated = { ...updated, vision_config: merged }
      }
    }
  }
  return updated
}

function inferConfidenceLevel(
  shardsInspected: number,
  totalShards: number,
  withShape: number,
  totalTensors: number,
  failedComponentsCount = 0
): MetadataCoverage['confidence'] {
  if (totalShards <= 0 || shardsInspected <= 0) return 'config'
  if (failedComponentsCount > 0) return withShape > 0 ? 'partial' : 'inferred'
  if (shardsInspected >= totalShards && withShape === totalTensors) return 'verified'
  if (withShape > 0) return 'partial'
  return 'inferred'
}

interface ComponentCoverageMeta {
  componentOutcomes?: Record<string, 'loaded' | 'disabled' | 'failed'>
  failedComponents?: string[]
  disabledComponents?: string[]
}

function buildInventoryFromEvidence(
  weightMap: Record<string, string>,
  tensorMeta: Record<string, TensorShapeMeta>,
  probedShards: string[],
  source: SafeTensorsSourceKind,
  modelRevision = 'main',
  componentMeta?: ComponentCoverageMeta
): InventoryResult {
  const allShards = Array.from(new Set(Object.values(weightMap))).filter(Boolean)
  const keys = Object.keys(weightMap).sort()
  const failedComponents = componentMeta?.failedComponents ?? []
  const disabledComponents = componentMeta?.disabledComponents ?? []
  const componentOutcomes = componentMeta?.componentOutcomes
  if (keys.length === 0) {
    return {
      available: false,
      tensors: [],
      note: failedComponents.length > 0
        ? `No safetensors checkpoint loaded (missing component weights: ${failedComponents.join(', ')})`
        : 'No safetensors checkpoint found on Hugging Face (config only)',
      coverage: {
        totalNamedTensors: 0,
        tensorsWithVerifiedShapes: 0,
        tensorsWithoutShapeMetadata: 0,
        shardsInspected: 0,
        shardsNotInspected: 0,
        confidence: 'config',
        modelRevision,
        ...(componentOutcomes ? { componentOutcomes } : {}),
        ...(failedComponents.length > 0 ? { failedComponents } : {}),
        ...(disabledComponents.length > 0 ? { disabledComponents } : {}),
      },
    }
  }

  let withShape = 0
  const rawTensors: TensorInfo[] = keys.map(name => {
    const meta = tensorMeta[name]
    const shard = weightMap[name] ?? 'model.safetensors'
    const hasShape = Array.isArray(meta?.shape) && !meta.invalidShape
    if (hasShape) withShape++
    let numel: number | null = null
    if (hasShape && meta) {
      numel = meta.shape.reduce((acc, d) => acc * d, 1)
    }
    const dtype = meta?.dtype ?? null
    const bytes = numel != null && dtype ? computeTensorBytes(dtype, numel) : null
    return {
      name,
      shape: hasShape ? meta.shape : null,
      dtype,
      numel,
      bytes,
      shard,
      layer: null,
      module: 'other',
      category: 'other',
      expert: null,
      is_verified_shape: hasShape,
    }
  })

  const annotated = annotate(rawTensors)
  const totalShards = Math.max(1, allShards.length)
  const inspected = Math.min(totalShards, Math.max(probedShards.length, withShape > 0 ? 1 : 0))
  const uninspected = Math.max(0, totalShards - inspected)

  const inspectedShards = new Set(probedShards)
  const missing = rawTensors.find(t => !t.is_verified_shape && inspectedShards.has(t.shard))
  const summaryParts = [
    source === 'index_json' && uninspected > 0
      ? `Probed ${inspected}/${totalShards} shards (${withShape}/${keys.length} tensor shapes verified)`
      : `${keys.length} SafeTensors keys (${withShape} shapes verified)`,
  ]
  if (missing) summaryParts.push(`Missing or invalid shape for ${missing.name} in ${missing.shard}`)
  if (failedComponents.length > 0) summaryParts.push(`Missing component weights: ${failedComponents.join(', ')}`)

  return {
    available: true,
    tensors: annotated,
    note: summaryParts.join('. '),
    coverage: {
      totalNamedTensors: keys.length,
      tensorsWithVerifiedShapes: withShape,
      tensorsWithoutShapeMetadata: Math.max(0, keys.length - withShape),
      shardsInspected: inspected,
      shardsNotInspected: uninspected,
      confidence: inferConfidenceLevel(inspected, totalShards, withShape, keys.length, failedComponents.length),
      modelRevision,
      ...(componentOutcomes ? { componentOutcomes } : {}),
      ...(failedComponents.length > 0 ? { failedComponents } : {}),
      ...(disabledComponents.length > 0 ? { disabledComponents } : {}),
    },
  }
}

export function selectProbeShards(schedule: BlockScheduleIR, maxShards = 4): string[] {
  const picked: string[] = []
  const add = (shard?: string) => {
    if (!shard || picked.includes(shard) || picked.length >= maxShards) return
    picked.push(shard)
  }

  const embedRec = schedule.globalTensors.find(t => /(?:embed_tokens|wte|word_embeddings|patch_embed)/i.test(t.key))
  add(embedRec?.shard)

  for (const grp of schedule.variants) {
    const repIdx = grp.layerIndices[0]
    const recs = schedule.layerTensorsByIndex[repIdx] ?? []
    const core =
      recs.find(t => /(?:q_proj|k_proj|gate_proj|linear_attn|kv_a_proj_with_mqa|qkv)/i.test(t.relativeKey)) ?? recs[0]
    add(core?.shard)
  }

  const headRec = schedule.globalTensors.find(t => /(?:lm_head|proj_out|classifier)/i.test(t.key))
  add(headRec?.shard)

  if (picked.length === 0) {
    for (const rec of schedule.allTensors) {
      add(rec.shard)
      if (picked.length >= maxShards) break
    }
  }
  return picked
}

export interface LoadEvidenceOptions {
  revision?: string
  maxProbeShards?: number
  fetchFn?: typeof fetch
  signal?: AbortSignal
}

async function resolveEvidenceUncached(repoId: string, opts: LoadEvidenceOptions): Promise<ModelEvidence> {
  const rev = opts.revision ?? 'main'
  const fetchFn = opts.fetchFn ?? fetch
  const signal = opts.signal
  const maxProbeShards = opts.maxProbeShards ?? 4

  // 1. Local checkpoint short-circuit
  const localBundle = getLocalCheckpoint(repoId)
  if (repoId.startsWith('local/') && !localBundle) {
    throw new EvidenceHttpError(
      `Local checkpoint '${repoId}' is not loaded in this browser tab. Re-select the local .safetensors file from the home screen.`,
      404
    )
  }
  if (localBundle) {
    const weightMap: Record<string, string> = {}
    const tensorMeta: Record<string, TensorShapeMeta> = {}
    for (const t of localBundle.inventory.tensors) {
      weightMap[t.name] = t.shard
      if (Array.isArray(t.shape)) {
        tensorMeta[t.name] = { shape: t.shape, dtype: t.dtype ?? 'BF16' }
      }
    }
    const localShards = Array.from(new Set(localBundle.inventory.tensors.map(t => t.shard).filter(Boolean)))
    const schedule = parseBlockSchedule(weightMap, tensorMeta, 'local')
    const subConfigs: Record<string, Record<string, any>> = {}
    if (localBundle.rawConfig?.vision_config) subConfigs.vision_config = localBundle.rawConfig.vision_config
    if (localBundle.rawConfig?.text_config) subConfigs.text_config = localBundle.rawConfig.text_config
    const algebra = computeShapeAlgebra({ rawConfig: localBundle.rawConfig, subConfigs, schedule, tensorMeta })
    return {
      repoId,
      rawConfig: localBundle.rawConfig,
      subConfigs,
      modelIndex: localBundle.modelIndex,
      modulesJson: null,
      adapterConfig: null,
      repoMeta: null,
      safeTensorsSource: localBundle.inventory.tensors.length > 0 ? 'local' : 'none',
      weightMap,
      tensorMeta,
      probedShards: localShards,
      inventory: localBundle.inventory,
      schedule,
      algebra,
    }
  }

  const encodedRev = encodeHfRevision(rev)
  const baseRaw = `https://huggingface.co/${repoId}/raw/${encodedRev}`
  const baseResolve = `https://huggingface.co/${repoId}/resolve/${encodedRev}`

  // 2. Parallel primary metadata fetch: config.json + model.safetensors.index.json
  const [cfgRes, idxRes] = await Promise.all([
    tryFetchJson(`${baseRaw}/config.json`, fetchFn, signal),
    tryFetchJson(`${baseRaw}/model.safetensors.index.json`, fetchFn, signal),
  ])

  for (const res of [cfgRes, idxRes]) {
    if (res.status === 401 || res.status === 403) {
      throw new EvidenceHttpError(`HTTP ${res.status} accessing '${repoId}' on Hugging Face`, res.status)
    }
  }

  let rawConfig: Record<string, any> | null =
    cfgRes.json && typeof cfgRes.json === 'object' ? cfgRes.json : null
  let modelIndex: Record<string, any> | null = null
  let modulesJson: Array<Record<string, any>> | null = null
  const subConfigs: Record<string, Record<string, any>> = {}

  let safeTensorsSource: SafeTensorsSourceKind = 'none'
  let weightMap: Record<string, string> = {}
  const componentByShard: Record<string, string> = {}
  let tensorMeta: Record<string, TensorShapeMeta> = {}
  const probedShards: string[] = []
  let totalSizeBytes: number | undefined

  // Case A: Root model.safetensors.index.json
  if (idxRes.json?.weight_map && Object.keys(idxRes.json.weight_map).length > 0) {
    safeTensorsSource = 'index_json'
    weightMap = idxRes.json.weight_map
    const rawTotal = Number(idxRes.json.metadata?.total_size)
    if (Number.isFinite(rawTotal) && rawTotal > 0) totalSizeBytes = rawTotal

    const preSchedule = parseBlockSchedule(weightMap, {}, safeTensorsSource)
    const shards = selectProbeShards(preSchedule, maxProbeShards)
    await Promise.all(
      shards.map(async shard => {
        try {
          const meta = await fetchShardHeaderMeta(`${baseResolve}/${shard}`, fetchFn, signal)
          for (const [name, value] of Object.entries(meta)) {
            if (weightMap[name] === shard) tensorMeta[name] = value
          }
          probedShards.push(shard)
        } catch (err) {
          if (err instanceof EvidenceHttpError && (err.status === 401 || err.status === 403)) throw err
        }
      })
    )
  }

  // Check modules.json independently of hidden_size (Sentence-Transformers repos often define hidden_size at root).
  // Check model_index.json only when root config is absent or lacks hidden dims (Diffusers pipelines).
  const shouldCheckModelIndex = !(rawConfig?.hidden_size || rawConfig?.d_model || rawConfig?.n_embd)
  const [miRes, modRes] = await Promise.all([
    shouldCheckModelIndex
      ? tryFetchJson(`${baseRaw}/model_index.json`, fetchFn, signal)
      : Promise.resolve({ status: 404, json: null }),
    tryFetchJson(`${baseRaw}/modules.json`, fetchFn, signal),
  ])
  if (miRes.status === 401 || miRes.status === 403) {
    throw new EvidenceHttpError(`HTTP ${miRes.status} accessing '${repoId}' on Hugging Face`, miRes.status)
  }
  if (miRes.json && typeof miRes.json === 'object') modelIndex = miRes.json
  if (Array.isArray(modRes.json)) modulesJson = modRes.json

  // Case B: Multi-component repo (Diffusers model_index.json or Sentence-Transformers modules.json) + subcomponent configs
  const componentFolders: string[] = []
  const declaredPipelineComponents = new Set<string>()
  const componentOutcomes: Record<string, 'loaded' | 'disabled' | 'failed'> = {}
  const disabledComponents: string[] = []
  if (modelIndex) {
    for (const k of Object.keys(modelIndex)) {
      if (k.startsWith('_')) continue
      const val = modelIndex[k]
      if (val === null || (Array.isArray(val) && !val.some(Boolean))) {
        componentOutcomes[k] = 'disabled'
        disabledComponents.push(k)
        continue
      }
      if (SKIP_MODEL_INDEX_KEYS.has(k)) continue
      if (Array.isArray(val)) {
        componentFolders.push(k)
        declaredPipelineComponents.add(k)
      }
    }
  }
  let hasRootModuleJsonEntry = false
  if (modulesJson) {
    for (const m of modulesJson) {
      if (typeof m?.path !== 'string') continue
      const p = m.path.trim()
      if (p === '') {
        hasRootModuleJsonEntry = true
      } else if (!componentFolders.includes(p)) {
        componentFolders.push(p)
      }
    }
  }

  if (componentFolders.length > 0) {
    const needComponentWeights = safeTensorsSource === 'none'
    await Promise.all(
      componentFolders.map(async comp => {
        if (!needComponentWeights) {
          const compCfgRes = await tryFetchJson(`${baseRaw}/${comp}/config.json`, fetchFn, signal)
          if (compCfgRes.json && typeof compCfgRes.json === 'object') {
            subConfigs[comp] = compCfgRes.json
          }
          if (declaredPipelineComponents.has(comp)) componentOutcomes[comp] = 'loaded'
          return
        }

        const [compCfgRes, idxA, idxB] = await Promise.all([
          tryFetchJson(`${baseRaw}/${comp}/config.json`, fetchFn, signal),
          tryFetchJson(`${baseRaw}/${comp}/model.safetensors.index.json`, fetchFn, signal),
          tryFetchJson(`${baseRaw}/${comp}/diffusion_pytorch_model.safetensors.index.json`, fetchFn, signal),
        ])
        if (compCfgRes.json && typeof compCfgRes.json === 'object') {
          subConfigs[comp] = compCfgRes.json
        }
        const subIdx = idxA.json?.weight_map ? idxA.json : idxB.json?.weight_map ? idxB.json : null
        if (subIdx?.weight_map) {
          for (const [k, shard] of Object.entries(subIdx.weight_map as Record<string, string>)) {
            weightMap[`${comp}.${k}`] = `${comp}/${shard}`
            componentByShard[`${comp}/${shard}`] = comp
          }
          const firstShard = Object.values(subIdx.weight_map as Record<string, string>)[0]
          let loadedShard = false
          if (firstShard) {
            try {
              const rawMeta = await fetchShardHeaderMeta(`${baseResolve}/${comp}/${firstShard}`, fetchFn, signal)
              for (const [tk, tv] of Object.entries(rawMeta)) {
                const key = `${comp}.${tk}`
                if (weightMap[key] === `${comp}/${firstShard}`) tensorMeta[key] = tv
              }
              probedShards.push(`${comp}/${firstShard}`)
              loadedShard = Object.keys(rawMeta).length > 0
            } catch { /* stay keys-only */ }
          }
          const sz = Number(subIdx.metadata?.total_size)
          if (Number.isFinite(sz) && sz > 0) totalSizeBytes = (totalSizeBytes ?? 0) + sz
          safeTensorsSource = 'multi_component_index'
          if (declaredPipelineComponents.has(comp)) componentOutcomes[comp] = loadedShard ? 'loaded' : 'failed'
          return
        }

        let loadedSingle = false
        for (const singleName of ['diffusion_pytorch_model.safetensors', 'model.safetensors']) {
          try {
            const rawMeta = await fetchShardHeaderMeta(`${baseResolve}/${comp}/${singleName}`, fetchFn, signal)
            for (const [tk, tv] of Object.entries(rawMeta)) {
              weightMap[`${comp}.${tk}`] = `${comp}/${singleName}`
              tensorMeta[`${comp}.${tk}`] = tv
            }
            if (Object.keys(rawMeta).length > 0) {
              probedShards.push(`${comp}/${singleName}`)
              componentByShard[`${comp}/${singleName}`] = comp
              safeTensorsSource = 'multi_component_index'
              loadedSingle = true
              break
            }
          } catch { /* try next */ }
        }
        if (declaredPipelineComponents.has(comp)) componentOutcomes[comp] = loadedSingle ? 'loaded' : 'failed'
      })
    )
  }
  const failedComponents = Object.entries(componentOutcomes)
    .filter(([, state]) => state === 'failed')
    .map(([name]) => name)
    .sort()

  // Case C: Single-shard root `model.safetensors` (also probed when Sentence-Transformers modules.json declares path: "")
  let triedRootModelSafetensors = false
  if (safeTensorsSource === 'none' || (hasRootModuleJsonEntry && !probedShards.includes('model.safetensors'))) {
    triedRootModelSafetensors = true
    try {
      const meta = await fetchShardHeaderMeta(`${baseResolve}/model.safetensors`, fetchFn, signal)
      if (Object.keys(meta).length > 0) {
        for (const [k, v] of Object.entries(meta)) {
          tensorMeta[k] = v
          weightMap[k] = 'model.safetensors'
        }
        probedShards.push('model.safetensors')
        if (safeTensorsSource === 'none') safeTensorsSource = 'single_header'
      }
    } catch (err) {
      if (err instanceof EvidenceHttpError && (err.status === 401 || err.status === 403)) throw err
    }
  }

  // Case D: If root config is missing (404) & no model_index, probe HF API meta + adapter_config + discovered custom/PEFT SafeTensors
  let adapterConfig: Record<string, any> | null = null
  let repoMeta: ModelEvidence['repoMeta'] = null
  if (!rawConfig || (!modelIndex && safeTensorsSource === 'none')) {
    const metaUrl = `https://huggingface.co/api/models/${repoId}`
    const [metaRes, adapterRes] = await Promise.all([
      tryFetchJson(rev === 'main' ? metaUrl : `${metaUrl}/revision/${encodeURIComponent(rev)}`, fetchFn, signal),
      !rawConfig ? tryFetchJson(`${baseRaw}/adapter_config.json`, fetchFn, signal) : Promise.resolve({ status: 404, json: null }),
    ])
    if (adapterRes.json && typeof adapterRes.json === 'object') adapterConfig = adapterRes.json
    if (metaRes.json && typeof metaRes.json === 'object') {
      const siblings: string[] | undefined = Array.isArray(metaRes.json.siblings)
        ? metaRes.json.siblings.map((s: any) => String(s?.rfilename ?? '')).filter(Boolean)
        : undefined
      repoMeta = {
        pipelineTag: typeof metaRes.json.pipeline_tag === 'string' ? metaRes.json.pipeline_tag.trim() || null : null,
        libraryName: typeof metaRes.json.library_name === 'string' ? metaRes.json.library_name.trim() || null : null,
        siblings,
      }
      if (!rawConfig && siblings) {
        const nestedPath =
          siblings.find((f: string) => f === 'transformer/config.json' || f === 'unet/config.json' || f === 'asset/gpt/config.json') ||
          siblings.find((f: string) => f.endsWith('/config.json') && !f.includes('tokenizer') && !f.includes('safety'))
        if (nestedPath) {
          const nestedRes = await tryFetchJson(`${baseRaw}/${nestedPath}`, fetchFn, signal)
          if (nestedRes.json && typeof nestedRes.json === 'object') rawConfig = nestedRes.json
        }
      }
      if (safeTensorsSource === 'none' && siblings && siblings.length > 0) {
        const plan = buildRepoDiscoveryPlan(
          siblings.map(path => ({ path, type: 'file' })),
          modelIndex
        )
        const sourcesToProbe = plan.weightSources.filter(
          src => !(triedRootModelSafetensors && src.kind === 'single' && src.path === 'model.safetensors')
        )
        await Promise.all(
          sourcesToProbe.map(async src => {
            if (src.kind === 'index') {
              const idxDisc = await tryFetchJson(`${baseRaw}/${src.path}`, fetchFn, signal)
              const wm = idxDisc.json?.weight_map
              if (!wm || typeof wm !== 'object' || Object.keys(wm).length === 0) return
              const comp = src.componentPrefix ? src.componentPrefix.slice(0, -1) : ''
              for (const [tk, shard] of Object.entries(wm as Record<string, string>)) {
                const shardPath = comp ? `${comp}/${shard}` : shard
                weightMap[`${src.componentPrefix}${tk}`] = shardPath
                if (comp) componentByShard[shardPath] = comp
              }
              const pre = parseBlockSchedule(weightMap, {}, 'index_json')
              const shards = selectProbeShards(pre, maxProbeShards)
              await Promise.all(
                shards.map(async shard => {
                  if (probedShards.includes(shard)) return
                  try {
                    const meta = await fetchShardHeaderMeta(`${baseResolve}/${shard}`, fetchFn, signal)
                    const sComp = componentByShard[shard]
                    for (const [tk, tv] of Object.entries(meta)) {
                      const key = sComp ? `${sComp}.${tk}` : tk
                      if (weightMap[key] === shard) tensorMeta[key] = tv
                    }
                    probedShards.push(shard)
                  } catch (err) {
                    if (err instanceof EvidenceHttpError && (err.status === 401 || err.status === 403)) throw err
                  }
                })
              )
              const sz = Number(idxDisc.json.metadata?.total_size)
              if (Number.isFinite(sz) && sz > 0) totalSizeBytes = (totalSizeBytes ?? 0) + sz
              safeTensorsSource = comp ? 'multi_component_index' : 'index_json'
            } else {
              try {
                const meta = await fetchShardHeaderMeta(`${baseResolve}/${src.path}`, fetchFn, signal)
                if (Object.keys(meta).length > 0) {
                  const comp = src.componentPrefix ? src.componentPrefix.slice(0, -1) : ''
                  for (const [tk, tv] of Object.entries(meta)) {
                    const key = `${src.componentPrefix}${tk}`
                    weightMap[key] = src.path
                    tensorMeta[key] = tv
                  }
                  if (comp) componentByShard[src.path] = comp
                  probedShards.push(src.path)
                  safeTensorsSource = comp ? 'multi_component_index' : 'single_header'
                }
              } catch (err) {
                if (err instanceof EvidenceHttpError && (err.status === 401 || err.status === 403)) throw err
              }
            }
          })
        )
      }
    }
  }

  // Populate sub-component configs for multimodal / nested configs
  if (rawConfig) {
    rawConfig = await resolveCompositeSubConfigs(rawConfig, repoId, fetchFn, signal)
  }
  if (rawConfig?.vision_config && typeof rawConfig.vision_config === 'object') {
    subConfigs.vision_config = rawConfig.vision_config
  }
  if (rawConfig?.text_config && typeof rawConfig.text_config === 'object') {
    subConfigs.text_config = rawConfig.text_config
  }

  // If config fetch failed (404 / 5xx / network) AND every fallback is empty, surface the exact HTTP or network failure
  if (
    !rawConfig &&
    !modelIndex &&
    !modulesJson &&
    !adapterConfig &&
    safeTensorsSource === 'none' &&
    !repoMeta?.pipelineTag &&
    !repoMeta?.libraryName
  ) {
    if (cfgRes.status >= 400) {
      throw new EvidenceHttpError(`Model '${repoId}' config fetch failed (HTTP ${cfgRes.status}).`, cfgRes.status)
    }
    if (cfgRes.status === 0) {
      throw new TypeError(`Network or CORS failure while fetching '${repoId}'`)
    }
  }

  await Promise.all([
    preloadSubfamiliesForEvidence({
      repoId,
      rawConfig,
      subConfigs,
      modelIndex,
      modulesJson,
      weightMap,
      pipelineTag: repoMeta?.pipelineTag ?? null,
      libraryName: repoMeta?.libraryName ?? null,
    }),
    preloadShowcaseForRepo(repoId),
  ])

  const componentMeta: ComponentCoverageMeta | undefined = Object.keys(componentOutcomes).length > 0
    ? { componentOutcomes, failedComponents, disabledComponents }
    : undefined
  const schedule = parseBlockSchedule(weightMap, tensorMeta, safeTensorsSource)
  const algebra = computeShapeAlgebra({ rawConfig, subConfigs, schedule, tensorMeta })
  const inventory = buildInventoryFromEvidence(weightMap, tensorMeta, probedShards, safeTensorsSource, rev, componentMeta)

  return {
    repoId,
    revision: rev,
    rawConfig,
    subConfigs,
    modelIndex,
    modulesJson,
    adapterConfig,
    repoMeta,
    safeTensorsSource,
    weightMap,
    tensorMeta,
    ...(Object.keys(componentByShard).length ? { componentByShard } : {}),
    ...(componentOutcomes && Object.keys(componentOutcomes).length ? { componentOutcomes } : {}),
    ...(failedComponents.length ? { failedComponents } : {}),
    ...(disabledComponents.length ? { disabledComponents } : {}),
    ...(totalSizeBytes ? { totalSizeBytes } : {}),
    probedShards,
    inventory,
    schedule,
    algebra,
  }
}

/** Deterministic in-memory builder for unit tests and offline fixtures. */
export function createEvidenceFromFixtures(params: {
  repoId: string
  rawConfig?: Record<string, any> | null
  subConfigs?: Record<string, Record<string, any>>
  modelIndex?: Record<string, any> | null
  modulesJson?: Array<Record<string, any>> | null
  adapterConfig?: Record<string, any> | null
  repoMeta?: ModelEvidence['repoMeta']
  safeTensorsSource?: SafeTensorsSourceKind
  weightMap?: Record<string, string>
  tensorMeta?: Record<string, TensorShapeMeta>
  probedShards?: string[]
  totalSizeBytes?: number
}): ModelEvidence {
  const rawConfig = params.rawConfig ?? null
  const subConfigs = params.subConfigs ?? {}
  const weightMap = params.weightMap ?? {}
  const tensorMeta = params.tensorMeta ?? {}
  const safeTensorsSource: SafeTensorsSourceKind =
    params.safeTensorsSource ?? (Object.keys(weightMap).length > 0 ? 'index_json' : 'none')
  const probedShards = params.probedShards ?? (Object.keys(tensorMeta).length > 0 ? ['model.safetensors'] : [])
  const schedule = parseBlockSchedule(weightMap, tensorMeta, safeTensorsSource)
  const algebra = computeShapeAlgebra({ rawConfig, subConfigs, schedule, tensorMeta })
  const inventory = buildInventoryFromEvidence(weightMap, tensorMeta, probedShards, safeTensorsSource)
  return {
    repoId: params.repoId,
    rawConfig,
    subConfigs,
    modelIndex: params.modelIndex ?? null,
    modulesJson: params.modulesJson ?? null,
    adapterConfig: params.adapterConfig ?? null,
    repoMeta: params.repoMeta ?? null,
    safeTensorsSource,
    weightMap,
    tensorMeta,
    ...(params.totalSizeBytes ? { totalSizeBytes: params.totalSizeBytes } : {}),
    probedShards,
    inventory,
    schedule,
    algebra,
  }
}

export async function loadModelEvidence(
  repoId: string,
  options: LoadEvidenceOptions = {}
): Promise<ModelEvidence> {
  const signal = options.signal
  if (signal?.aborted) {
    throw new DOMException('Aborted', 'AbortError')
  }
  const useCache = !options.fetchFn
  const cacheKey = `${repoId}@${options.revision ?? 'main'}#max=${options.maxProbeShards ?? 'default'}`
  let promise = useCache ? EVIDENCE_CACHE.get(cacheKey) : undefined
  if (!promise) {
    // Do not pass per-caller abort signal into the shared cache promise
    const sharedOpts = { ...options, signal: undefined }
    promise = resolveEvidenceUncached(repoId, sharedOpts)
    if (useCache) {
      EVIDENCE_CACHE.set(cacheKey, promise)
      promise.catch(() => {
        if (EVIDENCE_CACHE.get(cacheKey) === promise) EVIDENCE_CACHE.delete(cacheKey)
      })
    }
  }
  if (!signal) return promise
  return new Promise<ModelEvidence>((resolve, reject) => {
    const onAbort = () => reject(new DOMException('Aborted', 'AbortError'))
    signal.addEventListener('abort', onAbort, { once: true })
    promise.then(
      val => { signal.removeEventListener('abort', onAbort); resolve(val) },
      err => { signal.removeEventListener('abort', onAbort); reject(err) }
    )
  })
}

const VISION_TENSOR_KEY_RE = /(?:^|\.)(?:visual|vision_tower|vision_model|vision_encoder|img_processor|image_encoder|vit|siglip|clip_vision|dinov2)\./i
const LAZY_PROBE_CONCURRENCY = 4

/**
 * Lazily probes ALL uninspected shard(s) for a specific layer index (scoped by stack: 'text' | 'vision')
 * on partial checkpoints with bounded concurrency, preserving component namespaces.
 */
export async function probeLayerShardIntoEvidence(
  evidence: ModelEvidence,
  layerIndex: number,
  options: { revision?: string; fetchFn?: typeof fetch; signal?: AbortSignal; stack?: 'text' | 'vision' } = {}
): Promise<ModelEvidence> {
  const rawLayerTensors = evidence.schedule.layerTensorsByIndex[layerIndex] ?? []
  const stack = options.stack ?? 'text'
  const scopedTensors =
    stack === 'vision'
      ? rawLayerTensors.filter(t => VISION_TENSOR_KEY_RE.test(t.key))
      : rawLayerTensors.filter(t => !VISION_TENSOR_KEY_RE.test(t.key))
  const layerTensors = scopedTensors.length > 0 ? scopedTensors : rawLayerTensors
  const probedSet = new Set(evidence.probedShards)
  const targetShards = Array.from(new Set(layerTensors.map(t => t.shard).filter(s => s && !probedSet.has(s))))
  if (targetShards.length === 0) return evidence

  const fetchFn = options.fetchFn ?? fetch
  // Changing the revision requires loading its weight map first.
  const pinned = evidence.revision ?? evidence.inventory.coverage?.modelRevision
  if (evidence.repoId.startsWith('local/') || evidence.safeTensorsSource === 'local') return evidence
  if (pinned != null && options.revision != null && options.revision !== pinned) return evidence
  const rev = pinned ?? options.revision ?? 'main'
  const encodedRev = encodeHfRevision(rev)

  const fetchedResults: Array<{ shard: string; meta: Record<string, TensorShapeMeta> }> = []
  let firstError: unknown = null
  for (let i = 0; i < targetShards.length; i += LAZY_PROBE_CONCURRENCY) {
    const batch = targetShards.slice(i, i + LAZY_PROBE_CONCURRENCY)
    const settled = await Promise.all(
      batch.map(async shard => {
        const url = `https://huggingface.co/${evidence.repoId}/resolve/${encodedRev}/${encodeHfPath(shard)}`
        try {
          const meta = await fetchShardHeaderMeta(url, fetchFn, options.signal)
          return { shard, meta }
        } catch (err) {
          if (err && typeof err === 'object' && 'name' in err && (err as any).name === 'AbortError') {
            throw err
          }
          if (firstError === null) firstError = err
          return null
        }
      })
    )
    for (const item of settled) {
      if (item) fetchedResults.push(item)
    }
  }
  if (fetchedResults.length === 0) {
    if (firstError !== null) throw firstError
    return evidence
  }

  const nextMeta = { ...evidence.tensorMeta }
  const nextProbed = [...evidence.probedShards]
  for (const { shard, meta } of fetchedResults) {
    const component = evidence.componentByShard?.[shard]
    for (const [key, value] of Object.entries(meta)) {
      const name = component ? `${component}.${key}` : key
      if (evidence.weightMap[name] === shard) nextMeta[name] = value
    }
    if (!nextProbed.includes(shard)) nextProbed.push(shard)
  }

  const componentMeta: ComponentCoverageMeta | undefined = evidence.componentOutcomes
    ? {
        componentOutcomes: evidence.componentOutcomes,
        failedComponents: evidence.failedComponents,
        disabledComponents: evidence.disabledComponents,
      }
    : undefined
  const nextSchedule = parseBlockSchedule(evidence.weightMap, nextMeta, evidence.safeTensorsSource)
  const nextAlgebra = computeShapeAlgebra({
    rawConfig: evidence.rawConfig,
    subConfigs: evidence.subConfigs,
    schedule: nextSchedule,
    tensorMeta: nextMeta,
  })
  const nextInventory = buildInventoryFromEvidence(
    evidence.weightMap,
    nextMeta,
    nextProbed,
    evidence.safeTensorsSource,
    rev,
    componentMeta
  )
  return {
    ...evidence,
    tensorMeta: nextMeta,
    probedShards: nextProbed,
    schedule: nextSchedule,
    algebra: nextAlgebra,
    inventory: nextInventory,
  }
}
