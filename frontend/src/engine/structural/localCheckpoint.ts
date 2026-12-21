/**
 * Client-side local `.safetensors` (+ optional `config.json` / `model_index.json`) header reader.
 * Reads ONLY the 8-byte header size prefix and JSON tensor metadata header via `File.slice()`.
 */
import type { MetadataCoverage, TensorInfo } from '../../graph/types'
import type { InventoryResult } from '../../graph/tensors'
import { annotate } from '../../graph/mapping'

const MAX_HEADER_BYTES = 64 * 1024 * 1024 // 64 MiB safety cap

export interface LocalCheckpointBundle {
  modelId: string
  displayName: string
  rawConfig: Record<string, any> | null
  modelIndex: Record<string, any> | null
  inventory: InventoryResult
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
  return new TextDecoder().decode(buf)
}

export async function parseSafeTensorsHeaderFromFile(file: File): Promise<Record<string, any>> {
  if (file.size < 8) {
    throw new Error(`'${file.name}' is too small to be a valid SafeTensors file.`)
  }
  const lenBuf = await readBlobAsBuffer(file.slice(0, 8))
  const view = new DataView(lenBuf)
  const headerLenBig = view.getBigUint64(0, true)
  if (headerLenBig <= 0n || headerLenBig > BigInt(MAX_HEADER_BYTES)) {
    throw new Error(`'${file.name}' has invalid SafeTensors header length (${headerLenBig.toString()} bytes).`)
  }
  const headerLen = Number(headerLenBig)
  if (8 + headerLen > file.size) {
    throw new Error(`'${file.name}' appears truncated (header exceeds file size).`)
  }
  const jsonText = await readBlobAsText(file.slice(8, 8 + headerLen))
  const parsed = JSON.parse(jsonText)
  if (!parsed || typeof parsed !== 'object') {
    throw new Error(`Could not parse JSON metadata header in '${file.name}'.`)
  }
  return parsed as Record<string, any>
}

const DTYPE_BYTES: Record<string, number> = {
  BF16: 2, F16: 2, F32: 4, F64: 8,
  I8: 1, U8: 1, I16: 2, U16: 2, I32: 4, U32: 4, I64: 8, U64: 8,
  BOOL: 1, F8_E4M3: 1, F8_E5M2: 1,
}

function buildLocalTensors(header: Record<string, any>, shardName: string): TensorInfo[] {
  const out: TensorInfo[] = []
  for (const [name, meta] of Object.entries<any>(header)) {
    if (name === '__metadata__' || !meta || !Array.isArray(meta.shape)) continue
    const shape = meta.shape.map((d: any) => Number(d))
    if (!shape.every((d: number) => Number.isSafeInteger(d) && d >= 0)) continue
    const dtype = String(meta.dtype || 'BF16').toUpperCase()
    const numel = shape.reduce((a: number, b: number) => a * b, 1)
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
 * Parse one or more user-selected local checkpoint files (`*.safetensors`, optional `config.json`)
 * and register a synthetic `local/<slug>` model ID for DiagramView.
 */
export async function registerLocalCheckpointFiles(files: FileList | File[]): Promise<string> {
  const list = Array.from(files)
  const stFiles = list.filter(f => f.name.toLowerCase().endsWith('.safetensors'))
  if (stFiles.length === 0) {
    throw new Error('Please select at least one .safetensors checkpoint file (optionally alongside config.json).')
  }

  let rawConfig: Record<string, any> | null = null
  let modelIndex: Record<string, any> | null = null
  for (const jf of list) {
    const lower = jf.name.toLowerCase()
    if (lower === 'config.json') {
      rawConfig = JSON.parse(await readBlobAsText(jf))
    } else if (lower === 'model_index.json') {
      modelIndex = JSON.parse(await readBlobAsText(jf))
    }
  }

  const allTensors: TensorInfo[] = []
  const shardByTensorName = new Map<string, string>()
  for (const sf of stFiles) {
    const header = await parseSafeTensorsHeaderFromFile(sf)
    for (const tensor of buildLocalTensors(header, sf.name)) {
      const previousShard = shardByTensorName.get(tensor.name)
      if (previousShard !== undefined) {
        throw new Error(`Tensor '${tensor.name}' appears in both '${previousShard}' and '${sf.name}'. Select files with distinct tensor names.`)
      }
      shardByTensorName.set(tensor.name, sf.name)
      allTensors.push(tensor)
    }
  }
  // Run the same module/layer annotation the remote (Hugging Face) loading
  // path applies, so local checkpoints get real `layer`/`module`/`category`
  // values instead of the 'unknown' placeholders `buildLocalTensors` sets.
  annotate(allTensors)

  const primaryName = stFiles[0].name.replace(/\.safetensors$/i, '').replace(/[^A-Za-z0-9._-]+/g, '-')
  // Evidence, scenes and exports share this cache key. Never replace a previous import.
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
    inventory: {
      tensors: allTensors,
      available: true,
      note: `Local SafeTensors header inspected (${allTensors.length} tensors across ${stFiles.length} file${stFiles.length === 1 ? '' : 's'})`,
      coverage,
    },
  })

  return modelId
}
