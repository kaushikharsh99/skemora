/**
 * Edge & distributed checkpoint metadata readers:
 *   - LiteRT / TensorFlow Lite `.tflite` FlatBuffer header (`TFL3`)
 *   - CoreML `.mlmodel` (Protobuf header) and `.mlpackage` (`Manifest.json`)
 *   - PyTorch Distributed Checkpoint (DCP) `.metadata`
 *   - Megatron shard map hints (`mp_rank_*`)
 *   - Diffusers single-file checkpoint detection (SD1.5 / SDXL / FLUX SafeTensors keys)
 */
import { computeTensorBytes } from '../../engine/quantization/dtypes'
import type { TensorShapeMeta } from '../../modular/evidence/types'
import { MAX_HEADER_BYTES, isTfliteMagic, readFileSlice } from '../common/binaryReader'
import type { FormatGraphIR, FormatReadResult, FormatReader, FormatReaderOptions } from '../types'

// FlatBuffers TensorType enum in LiteRT/TFLite schema
const TFLITE_DTYPE_MAP: Record<number, string> = {
  0: 'F32',
  1: 'F16',
  2: 'I32',
  3: 'U8',
  4: 'I64',
  5: 'STRING',
  6: 'BOOL',
  7: 'I16',
  8: 'COMPLEX64',
  9: 'I8',
  10: 'F64',
  11: 'COMPLEX128',
  12: 'U64',
  15: 'U32',
  16: 'U16',
  17: 'I4',
}

const UTF8 = new TextDecoder('utf-8', { fatal: false })

function readFbUOffsetTable(dv: DataView, tablePos: number): { vtablePos: number; vtableLen: number; tableLen: number } {
  const soff = dv.getInt32(tablePos, true)
  const vtablePos = tablePos - soff
  if (vtablePos < 0 || vtablePos + 4 > dv.byteLength) {
    throw new Error('Invalid FlatBuffer vtable offset in .tflite file')
  }
  return {
    vtablePos,
    vtableLen: dv.getUint16(vtablePos, true),
    tableLen: dv.getUint16(vtablePos + 2, true),
  }
}

function fbFieldPos(dv: DataView, tablePos: number, fieldIndex: number): number | null {
  const { vtablePos, vtableLen } = readFbUOffsetTable(dv, tablePos)
  const slotOff = 4 + fieldIndex * 2
  if (slotOff + 2 > vtableLen) return null
  const rel = dv.getUint16(vtablePos + slotOff, true)
  if (rel === 0) return null
  const abs = tablePos + rel
  return abs < dv.byteLength ? abs : null
}

function fbReadString(dv: DataView, bytes: Uint8Array, refPos: number): string {
  const strTable = refPos + dv.getUint32(refPos, true)
  if (strTable + 4 > dv.byteLength) return ''
  const len = dv.getUint32(strTable, true)
  if (strTable + 4 + len > dv.byteLength) return ''
  return UTF8.decode(bytes.subarray(strTable + 4, strTable + 4 + len))
}

function fbReadVectorPos(dv: DataView, refPos: number): { start: number; count: number } {
  const vecPos = refPos + dv.getUint32(refPos, true)
  if (vecPos + 4 > dv.byteLength) return { start: 0, count: 0 }
  return { start: vecPos + 4, count: dv.getUint32(vecPos, true) }
}

export function parseTfliteHeader(bytes: Uint8Array): FormatReadResult {
  if (!isTfliteMagic(bytes)) {
    throw new Error('Invalid .tflite file: missing TFL3 FlatBuffer identifier')
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const rootPos = dv.getUint32(0, true)
  if (rootPos + 4 > dv.byteLength) {
    throw new Error('Truncated .tflite FlatBuffer root table')
  }

  const versionPos = fbFieldPos(dv, rootPos, 0)
  const version = versionPos !== null ? dv.getUint32(versionPos, true) : 0
  const descPos = fbFieldPos(dv, rootPos, 3)
  const description = descPos !== null ? fbReadString(dv, bytes, descPos) : ''

  const opCodesPos = fbFieldPos(dv, rootPos, 1)
  const opCodeCount = opCodesPos !== null ? fbReadVectorPos(dv, opCodesPos).count : 0

  const weightMap: Record<string, string> = {}
  const tensorMeta: Record<string, TensorShapeMeta> = {}
  const tensorBytes: Record<string, number | null> = {}
  const subgraphsPos = fbFieldPos(dv, rootPos, 2)
  let subgraphCount = 0

  if (subgraphsPos !== null) {
    const sgVec = fbReadVectorPos(dv, subgraphsPos)
    subgraphCount = sgVec.count
    for (let s = 0; s < sgVec.count; s++) {
      const sgRef = sgVec.start + s * 4
      if (sgRef + 4 > dv.byteLength) break
      const sgTable = sgRef + dv.getUint32(sgRef, true)
      const tensorsPos = fbFieldPos(dv, sgTable, 0)
      if (tensorsPos === null) continue
      const tVec = fbReadVectorPos(dv, tensorsPos)
      for (let i = 0; i < tVec.count; i++) {
        const tRef = tVec.start + i * 4
        if (tRef + 4 > dv.byteLength) break
        const tTable = tRef + dv.getUint32(tRef, true)
        const namePos = fbFieldPos(dv, tTable, 3)
        const name = namePos !== null ? fbReadString(dv, bytes, namePos) : `tensor_${s}_${i}`
        const shapePos = fbFieldPos(dv, tTable, 0)
        const shape: number[] = []
        if (shapePos !== null) {
          const sVec = fbReadVectorPos(dv, shapePos)
          for (let d = 0; d < sVec.count; d++) {
            const dp = sVec.start + d * 4
            if (dp + 4 > dv.byteLength) break
            shape.push(dv.getInt32(dp, true))
          }
        }
        const typePos = fbFieldPos(dv, tTable, 1)
        const typeId = typePos !== null ? dv.getUint8(typePos) : -1
        const dtype = TFLITE_DTYPE_MAP[typeId] ?? 'unknown'
        weightMap[name] = 'model.tflite'
        tensorMeta[name] = { shape, dtype }
        const numel = shape.every(d => d >= 0) ? shape.reduce((a, b) => a * b, 1) : 0
        tensorBytes[name] = dtype !== 'unknown' && shape.every(d => d >= 0) ? computeTensorBytes(dtype, numel) : null
      }
    }
  }

  const graphIr: FormatGraphIR = {
    format: 'tflite',
    name: description || 'tflite_model',
    nodes: [],
    edges: [],
    inputs: [],
    outputs: [],
  }

  return {
    format: 'tflite',
    sourceKind: 'local',
    rawConfig: null,
    weightMap,
    tensorMeta,
    tensorBytes,
    quantMeta: null,
    graphIr,
    warnings: ['LiteRT .tflite FlatBuffer metadata extracted (operator graph summary only)'],
    unverifiedMetadata: {
      'tflite.schema_version': String(version),
      'tflite.subgraphs': String(subgraphCount),
      'tflite.operator_codes': String(opCodeCount),
      ...(description ? { 'tflite.description': description } : {}),
    },
  }
}

export function parseCoreMlPackageManifest(text: string): FormatReadResult {
  const parsed = JSON.parse(text) as Record<string, any>
  const meta: Record<string, string> = { 'coreml.container': 'mlpackage_manifest' }
  if (parsed.fileFormatVersion) meta['coreml.file_format_version'] = String(parsed.fileFormatVersion)
  if (parsed.rootModelIdentifier) meta['coreml.root_model_id'] = String(parsed.rootModelIdentifier)
  const itemCount = parsed.itemInfoEntries && typeof parsed.itemInfoEntries === 'object'
    ? Object.keys(parsed.itemInfoEntries).length
    : 0
  meta['coreml.item_count'] = String(itemCount)
  return {
    format: 'coreml',
    sourceKind: 'local',
    rawConfig: null,
    weightMap: {},
    tensorMeta: {},
    quantMeta: null,
    warnings: ['CoreML .mlpackage Manifest.json inspected (no tensor weight shapes present in manifest alone)'],
    unverifiedMetadata: meta,
  }
}

export function parseCoreMlModelHeader(fileName: string, bytes: Uint8Array): FormatReadResult {
  // Minimal Protobuf field scan for CoreML Model.specificationVersion (field 1, varint)
  let specVersion: number | null = null
  let pos = 0
  if (bytes.byteLength >= 2 && bytes[0] === 0x08) {
    pos = 1
    let v = 0
    let shift = 0
    while (pos < bytes.byteLength && pos < 11) {
      const b = bytes[pos++]
      v |= (b & 0x7f) << shift
      if ((b & 0x80) === 0) break
      shift += 7
    }
    specVersion = v
  }
  return {
    format: 'coreml',
    sourceKind: 'local',
    rawConfig: null,
    weightMap: {},
    tensorMeta: {},
    quantMeta: null,
    warnings: [`CoreML .mlmodel '${fileName}' header detected; full MLProgram weight extraction requires package weights`],
    unverifiedMetadata: {
      'coreml.container': 'mlmodel',
      ...(specVersion !== null ? { 'coreml.specification_version': String(specVersion) } : {}),
    },
  }
}

export function parseDcpMetadata(fileName: string, text: string): FormatReadResult {
  const warnings: string[] = []
  const weightMap: Record<string, string> = {}
  const tensorMeta: Record<string, TensorShapeMeta> = {}
  const meta: Record<string, string> = { 'dcp.file': fileName }
  if (text.trimStart().startsWith('{')) {
    const json = JSON.parse(text) as Record<string, any>
    const stateMeta = json.state_dict_metadata
    if (stateMeta && typeof stateMeta === 'object') {
      for (const [k, v] of Object.entries(stateMeta as Record<string, any>)) {
        const size = Array.isArray(v?.size) ? v.size.map(Number) : []
        const dtype = typeof v?.properties?.dtype === 'string'
          ? v.properties.dtype.replace(/^torch\./i, '').toUpperCase()
          : 'unknown'
        weightMap[k] = fileName
        tensorMeta[k] = { shape: size, dtype }
      }
    }
    const storageMeta = json.storage_data
    if (storageMeta && typeof storageMeta === 'object') {
      meta['dcp.storage_entries'] = String(Object.keys(storageMeta).length)
    }
  } else {
    warnings.push('PyTorch DCP .metadata appears to be pickled binary format; only JSON/manifest DCP metadata is expanded without code execution')
  }
  return {
    format: 'dcp_metadata',
    sourceKind: 'local',
    rawConfig: null,
    weightMap,
    tensorMeta,
    quantMeta: null,
    warnings,
    unverifiedMetadata: meta,
  }
}

/**
 * Detect Diffusers / LDM monolithic single-file SafeTensors checkpoints (SD1.5, SDXL, FLUX).
 */
export function detectDiffusersSingleFileCheckpoint(tensorNames: string[]): {
  isSingleFile: boolean
  variant: 'sdxl_or_sd' | 'flux_or_dit' | null
  components: string[]
} {
  let hasDiffusion = false
  let hasVae = false
  let hasCond = false
  let hasFlux = false
  for (const name of tensorNames) {
    if (name.startsWith('model.diffusion_model.')) {
      hasDiffusion = true
      if (/double_blocks\.|single_blocks\./.test(name)) hasFlux = true
    } else if (name.startsWith('first_stage_model.')) {
      hasVae = true
    } else if (name.startsWith('cond_stage_model.') || name.startsWith('conditioner.')) {
      hasCond = true
    }
  }
  const components = [
    ...(hasDiffusion ? ['diffusion_model'] : []),
    ...(hasVae ? ['vae'] : []),
    ...(hasCond ? ['text_encoder'] : []),
  ]
  const isSingleFile = hasDiffusion && (hasVae || hasCond)
  return {
    isSingleFile,
    variant: !isSingleFile ? null : hasFlux ? 'flux_or_dit' : 'sdxl_or_sd',
    components,
  }
}

export const tfliteFormatReader: FormatReader = {
  id: 'tflite',
  extensions: ['.tflite'],
  canReadFile(fileName: string, prefix?: Uint8Array): boolean {
    if (fileName.toLowerCase().endsWith('.tflite')) return true
    return prefix ? isTfliteMagic(prefix) : false
  },
  async readFiles(files: File[], options?: FormatReaderOptions): Promise<FormatReadResult> {
    const f = files.find(x => x.name.toLowerCase().endsWith('.tflite'))
    if (!f) throw new Error('Expected a .tflite file.')
    const maxBytes = options?.maxHeaderBytes ?? MAX_HEADER_BYTES
    if (f.size > maxBytes) {
      throw new Error(`'${f.name}' exceeds bounded inspection cap (${Math.round(maxBytes / (1024 * 1024))} MB).`)
    }
    return parseTfliteHeader(await readFileSlice(f, 0, f.size))
  },
}

export const coreMlFormatReader: FormatReader = {
  id: 'coreml',
  extensions: ['.mlmodel', 'manifest.json'],
  canReadFile(fileName: string): boolean {
    const low = fileName.toLowerCase()
    return low.endsWith('.mlmodel') || low === 'manifest.json'
  },
  async readFiles(files: File[]): Promise<FormatReadResult> {
    const manifest = files.find(x => x.name.toLowerCase() === 'manifest.json')
    if (manifest) {
      return parseCoreMlPackageManifest(await manifest.text())
    }
    const mlmodel = files.find(x => x.name.toLowerCase().endsWith('.mlmodel'))
    if (!mlmodel) throw new Error('Expected a .mlmodel file or CoreML Manifest.json.')
    return parseCoreMlModelHeader(mlmodel.name, await readFileSlice(mlmodel, 0, Math.min(mlmodel.size, 65536)))
  },
}

export const dcpMetadataFormatReader: FormatReader = {
  id: 'dcp_metadata',
  extensions: ['.metadata'],
  canReadFile(fileName: string): boolean {
    return fileName.toLowerCase().endsWith('.metadata')
  },
  async readFiles(files: File[], options?: FormatReaderOptions): Promise<FormatReadResult> {
    const f = files.find(x => x.name.toLowerCase().endsWith('.metadata'))
    if (!f) throw new Error('Expected a PyTorch DCP .metadata file.')
    const maxBytes = options?.maxHeaderBytes ?? MAX_HEADER_BYTES
    if (f.size > maxBytes) {
      throw new Error(`'${f.name}' exceeds bounded inspection cap (${Math.round(maxBytes / (1024 * 1024))} MB).`)
    }
    const bytes = await readFileSlice(f, 0, f.size)
    return parseDcpMetadata(f.name, UTF8.decode(bytes))
  },
}
