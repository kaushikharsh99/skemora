/**
 * Client-side local `.safetensors` (+ optional `config.json` / `model_index.json`) header reader.
 * Strictly follows the SafeTensors binary specification using ONLY `File.slice()` in browser memory:
 *   - 8-byte unsigned little-endian uint64 header length N (0 < N <= 100 MB)
 *   - N-byte UTF-8 JSON header beginning with `{`
 *   - Contiguous, hole-free, non-overlapping little-endian row-major tensor `data_offsets`
 *   - Optional `__metadata__` string-to-string pairs treated strictly as unverified creator labels
 * Zero code execution. Zero network uploads.
 */
import type { MetadataCoverage, TensorInfo } from '../../graph/types'
import type { InventoryResult } from '../../graph/tensors'
import { annotate } from '../../graph/mapping'
import { computeTensorBytes, getScalarByteWidth } from '../quantization/dtypes'
import { MAX_HEADER_BYTES, detectDiffusersSingleFileCheckpoint, resolveFormatReaderForFiles, type FormatGraphIR } from '../../formats'

export { MAX_HEADER_BYTES }

export interface LocalSafeTensorsPreview {
  fileName: string
  headerBytes: number
  fileBytes: number
  tensorCount: number
  dtypes: string[]
  topKeys: Array<{ name: string; dtype: string; shape: number[] }>
  /** Unverified creator labels from optional `__metadata__` (never trusted as authoritative specs). */
  unverifiedMetadata: Record<string, string>
}

export type LocalCheckpointSlot = 'base' | 'adapter' | 'compare'

export interface LocalCheckpointBundle {
  modelId: string
  displayName: string
  slot?: LocalCheckpointSlot
  rawConfig: Record<string, unknown> | null
  modelIndex: Record<string, unknown> | null
  adapterConfig?: Record<string, unknown> | null
  inventory: InventoryResult
  unverifiedMetadata: Record<string, string>
  format?: string
  graphIr?: FormatGraphIR
  warnings?: string[]
}

const LOCAL_BUNDLES = new Map<string, LocalCheckpointBundle>()
const LOCAL_SLOT_IDS = new Map<LocalCheckpointSlot, string>()

export function getLocalCheckpoint(modelId: string): LocalCheckpointBundle | null {
  return LOCAL_BUNDLES.get(modelId) ?? null
}

export function getLocalCheckpointBySlot(slot: LocalCheckpointSlot): LocalCheckpointBundle | null {
  const id = LOCAL_SLOT_IDS.get(slot)
  return id ? LOCAL_BUNDLES.get(id) ?? null : null
}

export function getAllLocalCheckpointSlots(): Partial<Record<LocalCheckpointSlot, LocalCheckpointBundle>> {
  const out: Partial<Record<LocalCheckpointSlot, LocalCheckpointBundle>> = {}
  for (const [slot, id] of LOCAL_SLOT_IDS.entries()) {
    const bundle = LOCAL_BUNDLES.get(id)
    if (bundle) out[slot] = bundle
  }
  return out
}

export function clearLocalCheckpoints(): void {
  LOCAL_BUNDLES.clear()
  LOCAL_SLOT_IDS.clear()
}

function readBlobAsBuffer(blob: Blob): Promise<ArrayBuffer> {
  if (typeof blob.arrayBuffer === 'function') {
    return blob.arrayBuffer()
  }
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(reader.result as ArrayBuffer)
    reader.onerror = () => reject(reader.error ?? new Error('Failed to read local file bytes'))
    reader.readAsArrayBuffer(blob)
  })
}

async function readBlobAsText(blob: Blob): Promise<string> {
  if (typeof blob.text === 'function') {
    return blob.text()
  }
  const buf = await readBlobAsBuffer(blob)
  return new TextDecoder('utf-8', { fatal: true }).decode(buf)
}

function extractSafeMetadata(raw: unknown): Record<string, string> {
  if (raw === undefined) return {}
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    throw new Error('Invalid SafeTensors __metadata__: expected a plain string-to-string object.')
  }
  const out: Record<string, string> = {}
  for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
    if (typeof v !== 'string') {
      throw new Error(`Invalid SafeTensors __metadata__ value for '${k}': expected string.`)
    }
    out[k] = v
  }
  return out
}

interface ParsedHeaderResult {
  header: Record<string, unknown>
  headerBytes: number
  unverifiedMetadata: Record<string, string>
}

async function parseSafeTensorsHeaderStrict(file: File): Promise<ParsedHeaderResult> {
  if (file.size < 8) {
    throw new Error(`'${file.name}' is too small to be a valid SafeTensors file.`)
  }
  const lenBuf = await readBlobAsBuffer(file.slice(0, 8))
  const view = new DataView(lenBuf)
  const headerLenBig = view.getBigUint64(0, true)
  if (headerLenBig <= 0n || headerLenBig > BigInt(MAX_HEADER_BYTES)) {
    throw new Error(`'${file.name}' has invalid SafeTensors header length (${headerLenBig.toString()} bytes; cap 100 MB).`)
  }
  const headerLen = Number(headerLenBig)
  if (8 + headerLen > file.size) {
    throw new Error(`'${file.name}' appears truncated (header exceeds file size).`)
  }
  const jsonText = await readBlobAsText(file.slice(8, 8 + headerLen))
  if (!jsonText.startsWith('{')) {
    throw new Error(`'${file.name}' SafeTensors header must be a UTF-8 JSON object starting with '{'.`)
  }
  const parsed: unknown = JSON.parse(jsonText)
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error(`Could not parse JSON metadata header in '${file.name}'.`)
  }
  const header = parsed as Record<string, unknown>
  const unverifiedMetadata = extractSafeMetadata(header.__metadata__)

  // Validate contiguous, hole-free, non-overlapping row-major buffer offsets
  const expectedDataLen = file.size - 8 - headerLen
  const ranges: Array<{ name: string; start: number; end: number; numel: number; bpe: number | null }> = []
  for (const [name, rawMeta] of Object.entries(header)) {
    if (name === '__metadata__') continue
    if (!rawMeta || typeof rawMeta !== 'object' || Array.isArray(rawMeta)) {
      throw new Error(`Invalid tensor entry '${name}' in '${file.name}'.`)
    }
    const meta = rawMeta as Record<string, unknown>
    if (!Array.isArray(meta.shape)) {
      throw new Error(`Tensor '${name}' in '${file.name}' is missing shape array.`)
    }
    const shape = meta.shape.map(d => Number(d))
    if (!shape.every(d => Number.isSafeInteger(d) && d >= 0)) {
      throw new Error(`Tensor '${name}' in '${file.name}' contains invalid dimensions.`)
    }
    const dtype = String(meta.dtype || 'BF16').toUpperCase()
    const numel = shape.reduce((a, b) => a * b, 1)
    const bpe = getScalarByteWidth(dtype)
    const expectedBytes = computeTensorBytes(dtype, numel)
    if (Array.isArray(meta.data_offsets)) {
      if (meta.data_offsets.length !== 2) {
        throw new Error(`Tensor '${name}' in '${file.name}' has invalid data_offsets tuple.`)
      }
      const start = Number(meta.data_offsets[0])
      const end = Number(meta.data_offsets[1])
      if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end < start) {
        throw new Error(`Tensor '${name}' in '${file.name}' has invalid offset bounds.`)
      }
      if (expectedBytes !== null && end - start !== expectedBytes) {
        throw new Error(`Tensor '${name}' byte span (${end - start}) does not match ${dtype} shape size (${expectedBytes}).`)
      }
      ranges.push({ name, start, end, numel, bpe })
    }
  }

  if (ranges.length > 0) {
    ranges.sort((a, b) => a.start - b.start || a.end - b.end)
    let cursor = 0
    for (const r of ranges) {
      if (r.start < cursor) {
        throw new Error(`Overlapping SafeTensors buffer detected at '${r.name}' in '${file.name}'.`)
      }
      if (r.start > cursor) {
        throw new Error(`Hole in SafeTensors buffer detected before '${r.name}' in '${file.name}'.`)
      }
      cursor = r.end
    }
    if (expectedDataLen > 0 && cursor !== expectedDataLen) {
      throw new Error(`SafeTensors buffer length mismatch in '${file.name}' (indexed ${cursor} B vs ${expectedDataLen} B payload).`)
    }
  }

  return { header, headerBytes: headerLen, unverifiedMetadata }
}

export async function parseSafeTensorsHeaderFromFile(file: File): Promise<Record<string, unknown>> {
  const { header } = await parseSafeTensorsHeaderStrict(file)
  return header
}

function buildLocalTensors(header: Record<string, unknown>, shardName: string): TensorInfo[] {
  const out: TensorInfo[] = []
  for (const [name, rawMeta] of Object.entries(header)) {
    if (name === '__metadata__' || !rawMeta || typeof rawMeta !== 'object') continue
    const meta = rawMeta as Record<string, unknown>
    if (!Array.isArray(meta.shape)) continue
    const shape = meta.shape.map(d => Number(d))
    if (!shape.every(d => Number.isSafeInteger(d) && d >= 0)) continue
    const dtype = String(meta.dtype || 'BF16').toUpperCase()
    const numel = shape.reduce((a, b) => a * b, 1)
    const bytes = computeTensorBytes(dtype, numel)
    out.push({
      name,
      shape,
      dtype,
      numel,
      bytes,
      shard: shardName,
      layer: null,
      module: 'unknown',
      category: 'unknown',
      expert: null,
      is_verified_shape: true,
    })
  }
  return out.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0))
}

/**
 * Fast, non-mutating header slice preview for the homepage drag-and-drop cyan laser-slice card.
 */
export async function previewSafeTensorsHeaderFromFiles(files: FileList | File[]): Promise<LocalSafeTensorsPreview> {
  const list = Array.from(files)
  const sf = list.find(f => f.name.toLowerCase().endsWith('.safetensors'))
  if (!sf) {
    const reader = await resolveFormatReaderForFiles(list)
    if (!reader) {
      throw new Error('Drop at least one .safetensors, .gguf, .onnx, .pt, .pth, .bin, .tflite, .mlmodel, or .metadata file to inspect its header.')
    }
    const res = await reader.readFiles(list)
    const entries = Object.entries(res.tensorMeta)
    const dtypeSet = new Set<string>()
    for (const [, meta] of entries) if (meta.dtype) dtypeSet.add(meta.dtype)
    const primary = list.find(f => reader.canReadFile(f.name)) ?? list[0]
    return {
      fileName: primary.name,
      headerBytes: Math.min(primary.size, MAX_HEADER_BYTES),
      fileBytes: primary.size,
      tensorCount: entries.length,
      dtypes: Array.from(dtypeSet).sort(),
      topKeys: entries.slice(0, 5).map(([name, meta]) => ({ name, dtype: meta.dtype, shape: meta.shape })),
      unverifiedMetadata: res.unverifiedMetadata,
    }
  }
  const { header, headerBytes, unverifiedMetadata } = await parseSafeTensorsHeaderStrict(sf)
  const tensors = buildLocalTensors(header, sf.name)
  const dtypeSet = new Set<string>()
  for (const t of tensors) if (t.dtype) dtypeSet.add(t.dtype)
  return {
    fileName: sf.name,
    headerBytes,
    fileBytes: sf.size,
    tensorCount: tensors.length,
    dtypes: Array.from(dtypeSet).sort(),
    topKeys: tensors.slice(0, 5).map(t => ({ name: t.name, dtype: t.dtype ?? 'BF16', shape: t.shape ?? [] })),
    unverifiedMetadata,
  }
}

/**
 * Parse one or more user-selected local checkpoint files (`*.safetensors`, optional `config.json`)
 * and register a synthetic `local/<slug>` model ID for DiagramView.
 */
export async function registerLocalCheckpointFiles(
  files: FileList | File[],
  slot: LocalCheckpointSlot = 'base'
): Promise<string> {
  const list = Array.from(files)
  const stFiles = list.filter(f => f.name.toLowerCase().endsWith('.safetensors'))
  if (stFiles.length === 0) {
    const reader = await resolveFormatReaderForFiles(list)
    if (!reader) {
      throw new Error('Please select at least one supported checkpoint file (.safetensors, .gguf, .onnx, .pt, .pth, .bin, .tflite, .mlmodel, or .metadata).')
    }
    const parsed = await reader.readFiles(list)
    let rawConfig = parsed.rawConfig
    let adapterConfig: Record<string, unknown> | null = null
    for (const jf of list) {
      const lower = jf.name.toLowerCase()
      if (lower === 'config.json') {
        rawConfig = JSON.parse(await readBlobAsText(jf)) as Record<string, unknown>
      } else if (lower === 'adapter_config.json') {
        adapterConfig = JSON.parse(await readBlobAsText(jf)) as Record<string, unknown>
      }
    }
    const allTensors: TensorInfo[] = Object.entries(parsed.tensorMeta)
      .map(([name, meta]) => {
        const shape = Array.isArray(meta.shape) ? meta.shape : null
        const numel = shape && shape.every(d => Number.isSafeInteger(d) && d >= 0) ? shape.reduce((a, b) => a * b, 1) : null
        const dtype = meta.dtype ?? null
        const bytes = parsed.tensorBytes?.[name] !== undefined
          ? parsed.tensorBytes[name]!
          : numel !== null && dtype
            ? computeTensorBytes(dtype, numel)
            : null
        return {
          name,
          shape,
          dtype,
          numel,
          bytes,
          shard: parsed.weightMap[name] ?? list[0].name,
          layer: null,
          module: 'unknown',
          category: 'unknown',
          expert: null,
          is_verified_shape: shape !== null && shape.every(d => Number.isSafeInteger(d) && d >= 0),
        } satisfies TensorInfo
      })
      .sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0))
    annotate(allTensors)
    const primaryFile = list.find(f => reader.canReadFile(f.name)) ?? list[0]
    const slug = primaryFile.name.replace(/\.[^.]+$/, '').replace(/[^A-Za-z0-9._-]+/g, '-')
    const slotPrefix = slot === 'base' ? '' : `${slot}-`
    const baseId = `local/${slotPrefix}${slug || 'checkpoint'}`
    let modelId = baseId
    for (let suffix = 2; LOCAL_BUNDLES.has(modelId); suffix++) modelId = `${baseId}-${suffix}`
    const missingShards = parsed.missingShards ?? []
    const isPartial = missingShards.length > 0
    const coverage: MetadataCoverage = {
      totalNamedTensors: allTensors.length,
      tensorsWithVerifiedShapes: allTensors.filter(t => t.is_verified_shape).length,
      tensorsWithoutShapeMetadata: allTensors.filter(t => !t.is_verified_shape).length,
      shardsInspected: Math.max(1, list.filter(f => reader.canReadFile(f.name)).length),
      shardsNotInspected: missingShards.length,
      expectedShards: parsed.expectedShards ?? Math.max(1, list.filter(f => reader.canReadFile(f.name)).length),
      ...(missingShards.length > 0 ? { missingShards } : {}),
      confidence: isPartial ? 'partial' : allTensors.length > 0 ? 'verified' : 'unknown',
      modelRevision: 'local',
    }
    const note = [
      `Local ${parsed.format.toUpperCase()} header inspected (${allTensors.length} tensors)`,
      ...parsed.warnings,
    ].join(' · ')
    LOCAL_BUNDLES.set(modelId, {
      modelId,
      displayName: primaryFile.name,
      slot,
      rawConfig,
      modelIndex: null,
      adapterConfig,
      unverifiedMetadata: parsed.unverifiedMetadata,
      format: parsed.format,
      ...(parsed.graphIr ? { graphIr: parsed.graphIr } : {}),
      warnings: parsed.warnings,
      inventory: {
        tensors: allTensors,
        available: allTensors.length > 0 || parsed.graphIr !== undefined,
        note,
        coverage,
      },
    })
    LOCAL_SLOT_IDS.set(slot, modelId)
    return modelId
  }

  let rawConfig: Record<string, unknown> | null = null
  let modelIndex: Record<string, unknown> | null = null
  let adapterConfig: Record<string, unknown> | null = null
  const indexWeightMap: Record<string, string> = {}
  let hasIndexJson = false
  for (const jf of list) {
    const lower = jf.name.toLowerCase()
    if (lower === 'config.json') {
      rawConfig = JSON.parse(await readBlobAsText(jf)) as Record<string, unknown>
    } else if (lower === 'model_index.json') {
      modelIndex = JSON.parse(await readBlobAsText(jf)) as Record<string, unknown>
    } else if (lower === 'adapter_config.json') {
      adapterConfig = JSON.parse(await readBlobAsText(jf)) as Record<string, unknown>
    } else if (lower.endsWith('.safetensors.index.json')) {
      const idx = JSON.parse(await readBlobAsText(jf)) as { weight_map?: Record<string, string> }
      if (idx && typeof idx.weight_map === 'object' && idx.weight_map) {
        hasIndexJson = true
        for (const [k, shard] of Object.entries(idx.weight_map)) {
          if (typeof shard === 'string' && shard) indexWeightMap[k] = shard
        }
      }
    }
  }

  const allTensors: TensorInfo[] = []
  const shardByTensorName = new Map<string, string>()
  const mergedMeta: Record<string, string> = {}
  const providedShardNames = new Set<string>()
  for (const sf of stFiles) {
    providedShardNames.add(sf.name)
    const { header, unverifiedMetadata } = await parseSafeTensorsHeaderStrict(sf)
    Object.assign(mergedMeta, unverifiedMetadata)
    for (const tensor of buildLocalTensors(header, sf.name)) {
      const previousShard = shardByTensorName.get(tensor.name)
      if (previousShard !== undefined) {
        throw new Error(`Tensor '${tensor.name}' appears in both '${previousShard}' and '${sf.name}'. Select files with distinct tensor names.`)
      }
      shardByTensorName.set(tensor.name, sf.name)
      allTensors.push(tensor)
    }
  }
  annotate(allTensors)

  // Detect incomplete local shard sets from supplied *.safetensors.index.json and/or *-00001-of-00002.safetensors filenames.
  const missingShards = new Set<string>()
  let expectedShards = stFiles.length
  let missingIndexTensors = 0
  if (hasIndexJson) {
    const indexedShards = new Set(Object.values(indexWeightMap))
    expectedShards = Math.max(expectedShards, indexedShards.size)
    for (const shard of indexedShards) {
      if (!providedShardNames.has(shard)) missingShards.add(shard)
    }
    for (const tensorName of Object.keys(indexWeightMap)) {
      if (!shardByTensorName.has(tensorName)) missingIndexTensors++
    }
  }

  const shardGroups = new Map<string, { total: number; present: Set<number>; padWidth: number }>()
  for (const sf of stFiles) {
    const m = sf.name.match(/^(.*)-(\d+)-of-(\d+)\.safetensors$/i)
    if (!m) continue
    const total = Number(m[3])
    const index = Number(m[2])
    if (!Number.isInteger(total) || total < 1 || !Number.isInteger(index) || index < 1) continue
    const key = `${m[1]}::${total}`
    let grp = shardGroups.get(key)
    if (!grp) {
      grp = { total, present: new Set(), padWidth: m[2].length }
      shardGroups.set(key, grp)
    }
    grp.present.add(index)
  }
  for (const [key, grp] of shardGroups.entries()) {
    const prefix = key.slice(0, key.lastIndexOf('::'))
    for (let i = 1; i <= grp.total; i++) {
      if (!grp.present.has(i)) {
        const expectedName = `${prefix}-${String(i).padStart(grp.padWidth, '0')}-of-${String(grp.total).padStart(grp.padWidth, '0')}.safetensors`
        missingShards.add(expectedName)
      }
    }
    expectedShards = Math.max(expectedShards, stFiles.length + missingShards.size)
  }
  const missingShardList = Array.from(missingShards).sort()
  const shardsNotInspected = missingShardList.length
  const isPartial = shardsNotInspected > 0 || missingIndexTensors > 0
  const totalNamedTensors = hasIndexJson ? Math.max(allTensors.length, Object.keys(indexWeightMap).length) : allTensors.length

  const primaryName = stFiles[0].name.replace(/\.safetensors$/i, '').replace(/[^A-Za-z0-9._-]+/g, '-')
  const slotPrefix = slot === 'base' ? '' : `${slot}-`
  const baseId = `local/${slotPrefix}${primaryName || 'checkpoint'}`
  let modelId = baseId
  for (let suffix = 2; LOCAL_BUNDLES.has(modelId); suffix++) {
    modelId = `${baseId}-${suffix}`
  }
  const coverage: MetadataCoverage = {
    totalNamedTensors,
    tensorsWithVerifiedShapes: allTensors.length,
    tensorsWithoutShapeMetadata: missingIndexTensors,
    shardsInspected: stFiles.length,
    shardsNotInspected,
    expectedShards: Math.max(expectedShards, stFiles.length + shardsNotInspected),
    ...(missingShardList.length > 0 ? { missingShards: missingShardList } : {}),
    confidence: isPartial ? 'partial' : 'verified',
    modelRevision: 'local',
  }
  const noteParts = [
    `Local SafeTensors header inspected (${allTensors.length} tensors across ${stFiles.length}${coverage.expectedShards && coverage.expectedShards > stFiles.length ? `/${coverage.expectedShards}` : ''} file${(coverage.expectedShards ?? stFiles.length) === 1 ? '' : 's'})`,
  ]
  if (missingShardList.length > 0) {
    noteParts.push(`Missing shard${missingShardList.length === 1 ? '' : 's'}: ${missingShardList.join(', ')}`)
  }
  if (missingIndexTensors > 0) {
    noteParts.push(`${missingIndexTensors} indexed tensor${missingIndexTensors === 1 ? '' : 's'} without header metadata`)
  }

  const singleFileInfo = detectDiffusersSingleFileCheckpoint(allTensors.map(t => t.name))
  if (singleFileInfo.isSingleFile) {
    noteParts.push(`Detected Diffusers single-file checkpoint (${singleFileInfo.variant}: ${singleFileInfo.components.join(', ')})`)
  }

  LOCAL_BUNDLES.set(modelId, {
    modelId,
    displayName: stFiles.length === 1 ? stFiles[0].name : `${stFiles[0].name} (+${stFiles.length - 1})`,
    slot,
    rawConfig,
    modelIndex,
    adapterConfig,
    unverifiedMetadata: mergedMeta,
    format: singleFileInfo.isSingleFile ? 'diffusers_single_file' : 'safetensors',
    inventory: {
      tensors: allTensors,
      available: true,
      note: noteParts.join(' · '),
      coverage,
    },
  })
  LOCAL_SLOT_IDS.set(slot, modelId)

  return modelId
}

/**
 * Convenience helper to register files into a named role slot (`base`, `adapter`, or `compare`)
 * without colliding with tensor names stored in other slots.
 */
export function registerLocalCheckpointSlot(
  files: FileList | File[],
  slot: LocalCheckpointSlot
): Promise<string> {
  return registerLocalCheckpointFiles(files, slot)
}
