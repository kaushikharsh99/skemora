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

export const MAX_HEADER_BYTES = 100 * 1024 * 1024 // 100 MB spec safety cap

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

export interface LocalCheckpointBundle {
  modelId: string
  displayName: string
  rawConfig: Record<string, unknown> | null
  modelIndex: Record<string, unknown> | null
  inventory: InventoryResult
  unverifiedMetadata: Record<string, string>
}

const LOCAL_BUNDLES = new Map<string, LocalCheckpointBundle>()

export function getLocalCheckpoint(modelId: string): LocalCheckpointBundle | null {
  return LOCAL_BUNDLES.get(modelId) ?? null
}

export function clearLocalCheckpoints(): void {
  LOCAL_BUNDLES.clear()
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

const DTYPE_BYTES: Record<string, number> = {
  BF16: 2, F16: 2, F32: 4, F64: 8,
  I8: 1, U8: 1, I16: 2, U16: 2, I32: 4, U32: 4, I64: 8, U64: 8,
  BOOL: 1, F8_E4M3: 1, F8_E5M2: 1,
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
    const bpe = DTYPE_BYTES[dtype] ?? null
    if (Array.isArray(meta.data_offsets)) {
      if (meta.data_offsets.length !== 2) {
        throw new Error(`Tensor '${name}' in '${file.name}' has invalid data_offsets tuple.`)
      }
      const start = Number(meta.data_offsets[0])
      const end = Number(meta.data_offsets[1])
      if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end < start) {
        throw new Error(`Tensor '${name}' in '${file.name}' has invalid offset bounds.`)
      }
      if (bpe !== null && end - start !== numel * bpe) {
        throw new Error(`Tensor '${name}' byte span (${end - start}) does not match ${dtype} shape size (${numel * bpe}).`)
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
    const bpe = DTYPE_BYTES[dtype] ?? 2
    out.push({
      name,
      shape,
      dtype,
      numel,
      bytes: numel * bpe,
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
    throw new Error('Drop at least one .safetensors file to inspect its header slice.')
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
export async function registerLocalCheckpointFiles(files: FileList | File[]): Promise<string> {
  const list = Array.from(files)
  const stFiles = list.filter(f => f.name.toLowerCase().endsWith('.safetensors'))
  if (stFiles.length === 0) {
    throw new Error('Please select at least one .safetensors checkpoint file (optionally alongside config.json).')
  }

  let rawConfig: Record<string, unknown> | null = null
  let modelIndex: Record<string, unknown> | null = null
  for (const jf of list) {
    const lower = jf.name.toLowerCase()
    if (lower === 'config.json') {
      rawConfig = JSON.parse(await readBlobAsText(jf)) as Record<string, unknown>
    } else if (lower === 'model_index.json') {
      modelIndex = JSON.parse(await readBlobAsText(jf)) as Record<string, unknown>
    }
  }

  const allTensors: TensorInfo[] = []
  const shardByTensorName = new Map<string, string>()
  const mergedMeta: Record<string, string> = {}
  for (const sf of stFiles) {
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

  const primaryName = stFiles[0].name.replace(/\.safetensors$/i, '').replace(/[^A-Za-z0-9._-]+/g, '-')
  const baseId = `local/${primaryName || 'checkpoint'}`
  let modelId = baseId
  for (let suffix = 2; LOCAL_BUNDLES.has(modelId); suffix++) {
    modelId = `${baseId}-${suffix}`
  }
  const coverage: MetadataCoverage = {
    totalNamedTensors: allTensors.length,
    tensorsWithVerifiedShapes: allTensors.length,
    tensorsWithoutShapeMetadata: 0,
    shardsInspected: stFiles.length,
    shardsNotInspected: 0,
    confidence: 'verified',
    modelRevision: 'local',
  }

  LOCAL_BUNDLES.set(modelId, {
    modelId,
    displayName: stFiles.length === 1 ? stFiles[0].name : `${stFiles[0].name} (+${stFiles.length - 1})`,
    rawConfig,
    modelIndex,
    unverifiedMetadata: mergedMeta,
    inventory: {
      tensors: allTensors,
      available: true,
      note: `Local SafeTensors header inspected (${allTensors.length} tensors across ${stFiles.length} file${stFiles.length === 1 ? '' : 's'})`,
      coverage,
    },
  })

  return modelId
}
