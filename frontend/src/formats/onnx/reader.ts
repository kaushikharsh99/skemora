/**
 * Dependency-free ONNX Protobuf wire decoder (`ModelProto` / `GraphProto` / `NodeProto` /
 * `TensorProto` / `ValueInfoProto` / `AttributeProto`).
 * Extracts opsets, operator DAG, initializer shapes/dtypes, and external-data references
 * without loading large weight payloads.
 */
import { computeTensorBytes } from '../../engine/quantization/dtypes'
import type { TensorShapeMeta } from '../../modular/evidence/types'
import { MAX_HEADER_BYTES, readFileSlice } from '../common/binaryReader'
import type { FormatGraphEdge, FormatGraphIR, FormatGraphNode, FormatReadResult, FormatReader, FormatReaderOptions } from '../types'

// Protobuf TensorProto.DataType enum -> canonical Skemora dtype
const ONNX_DTYPE_MAP: Record<number, string> = {
  1: 'F32',
  2: 'U8',
  3: 'I8',
  4: 'U16',
  5: 'I16',
  6: 'I32',
  7: 'I64',
  8: 'STRING',
  9: 'BOOL',
  10: 'F16',
  11: 'F64',
  12: 'U32',
  13: 'U64',
  14: 'COMPLEX64',
  15: 'COMPLEX128',
  16: 'BF16',
  17: 'F8_E4M3FN',
  18: 'F8_E4M3FNUZ',
  19: 'F8_E5M2',
  20: 'F8_E5M2FNUZ',
  21: 'U4',
  22: 'I4',
  23: 'E2M1',
}

const UTF8 = new TextDecoder('utf-8', { fatal: false })

class ProtoCursor {
  readonly bytes: Uint8Array
  readonly end: number
  pos: number

  constructor(bytes: Uint8Array, start = 0, end = bytes.byteLength) {
    this.bytes = bytes
    this.pos = start
    this.end = end
  }

  readVarintBig(): bigint {
    let result = 0n
    let shift = 0n
    for (let i = 0; i < 10; i++) {
      if (this.pos >= this.end) throw new Error('ONNX protobuf truncated inside varint')
      const b = this.bytes[this.pos++]
      result |= BigInt(b & 0x7f) << shift
      if ((b & 0x80) === 0) return result
      shift += 7n
    }
    throw new Error('ONNX protobuf varint overflow')
  }

  readVarint(): number {
    const v = this.readVarintBig()
    if (v > BigInt(Number.MAX_SAFE_INTEGER)) {
      return Number(BigInt.asIntN(64, v))
    }
    return Number(v)
  }

  readTag(): { field: number; wire: number } | null {
    if (this.pos >= this.end) return null
    const tag = this.readVarintBig()
    return { field: Number(tag >> 3n), wire: Number(tag & 7n) }
  }

  readLengthDelimited(): Uint8Array {
    const len = this.readVarint()
    if (len < 0 || this.pos + len > this.end) {
      throw new Error(`ONNX protobuf length-delimited field out of bounds (${len} bytes)`)
    }
    const slice = this.bytes.subarray(this.pos, this.pos + len)
    this.pos += len
    return slice
  }

  readString(): string {
    return UTF8.decode(this.readLengthDelimited())
  }

  readFloat32(): number {
    if (this.pos + 4 > this.end) throw new Error('ONNX protobuf truncated f32')
    const dv = new DataView(this.bytes.buffer, this.bytes.byteOffset + this.pos, 4)
    this.pos += 4
    return dv.getFloat32(0, true)
  }

  skipField(wire: number): void {
    switch (wire) {
      case 0:
        this.readVarintBig()
        return
      case 1:
        if (this.pos + 8 > this.end) throw new Error('ONNX protobuf truncated 64-bit field')
        this.pos += 8
        return
      case 2: {
        const len = this.readVarint()
        if (len < 0 || this.pos + len > this.end) throw new Error('ONNX protobuf truncated bytes field')
        this.pos += len
        return
      }
      case 5:
        if (this.pos + 4 > this.end) throw new Error('ONNX protobuf truncated 32-bit field')
        this.pos += 4
        return
      default:
        throw new Error(`Unsupported ONNX protobuf wire type: ${wire}`)
    }
  }
}

function parsePackedInt64s(bytes: Uint8Array): number[] {
  const c = new ProtoCursor(bytes)
  const out: number[] = []
  while (c.pos < c.end) {
    out.push(c.readVarint())
  }
  return out
}

function parseStringEntry(bytes: Uint8Array): { key: string; value: string } {
  const c = new ProtoCursor(bytes)
  let key = ''
  let value = ''
  while (c.pos < c.end) {
    const t = c.readTag()
    if (!t) break
    if (t.field === 1 && t.wire === 2) key = c.readString()
    else if (t.field === 2 && t.wire === 2) value = c.readString()
    else c.skipField(t.wire)
  }
  return { key, value }
}

function parseTensorProto(bytes: Uint8Array): {
  name: string
  dims: number[]
  dtype: string | null
  dataLocation: number
  externalData: Record<string, string>
} {
  const c = new ProtoCursor(bytes)
  let name = ''
  const dims: number[] = []
  let dataType = 0
  let dataLocation = 0
  const externalData: Record<string, string> = {}
  while (c.pos < c.end) {
    const t = c.readTag()
    if (!t) break
    if (t.field === 1) {
      if (t.wire === 0) dims.push(c.readVarint())
      else if (t.wire === 2) dims.push(...parsePackedInt64s(c.readLengthDelimited()))
      else c.skipField(t.wire)
    } else if (t.field === 2 && t.wire === 0) {
      dataType = c.readVarint()
    } else if (t.field === 8 && t.wire === 2) {
      name = c.readString()
    } else if (t.field === 13 && t.wire === 2) {
      const entry = parseStringEntry(c.readLengthDelimited())
      if (entry.key) externalData[entry.key] = entry.value
    } else if (t.field === 14 && t.wire === 0) {
      dataLocation = c.readVarint()
    } else {
      c.skipField(t.wire)
    }
  }
  return {
    name,
    dims,
    dtype: ONNX_DTYPE_MAP[dataType] ?? null,
    dataLocation,
    externalData,
  }
}

function parseTensorShape(bytes: Uint8Array): number[] {
  const c = new ProtoCursor(bytes)
  const dims: number[] = []
  while (c.pos < c.end) {
    const t = c.readTag()
    if (!t) break
    if (t.field === 1 && t.wire === 2) {
      const dimMsg = new ProtoCursor(c.readLengthDelimited())
      let dimVal = -1
      while (dimMsg.pos < dimMsg.end) {
        const dt = dimMsg.readTag()
        if (!dt) break
        if (dt.field === 1 && dt.wire === 0) dimVal = dimMsg.readVarint()
        else dimMsg.skipField(dt.wire)
      }
      dims.push(dimVal)
    } else {
      c.skipField(t.wire)
    }
  }
  return dims
}

function parseValueInfo(bytes: Uint8Array): { name: string; dtype: string | null; shape: number[] | null } {
  const c = new ProtoCursor(bytes)
  let name = ''
  let dtype: string | null = null
  let shape: number[] | null = null
  while (c.pos < c.end) {
    const t = c.readTag()
    if (!t) break
    if (t.field === 1 && t.wire === 2) {
      name = c.readString()
    } else if (t.field === 2 && t.wire === 2) {
      const typeMsg = new ProtoCursor(c.readLengthDelimited())
      while (typeMsg.pos < typeMsg.end) {
        const tt = typeMsg.readTag()
        if (!tt) break
        if (tt.field === 1 && tt.wire === 2) {
          const tensorTypeMsg = new ProtoCursor(typeMsg.readLengthDelimited())
          while (tensorTypeMsg.pos < tensorTypeMsg.end) {
            const st = tensorTypeMsg.readTag()
            if (!st) break
            if (st.field === 1 && st.wire === 0) {
              dtype = ONNX_DTYPE_MAP[tensorTypeMsg.readVarint()] ?? null
            } else if (st.field === 2 && st.wire === 2) {
              shape = parseTensorShape(tensorTypeMsg.readLengthDelimited())
            } else {
              tensorTypeMsg.skipField(st.wire)
            }
          }
        } else {
          typeMsg.skipField(tt.wire)
        }
      }
    } else {
      c.skipField(t.wire)
    }
  }
  return { name, dtype, shape }
}

function parseAttribute(bytes: Uint8Array): { name: string; value?: string | number | boolean | number[] } {
  const c = new ProtoCursor(bytes)
  let name = ''
  let attrType = 0
  let fVal: number | undefined
  let iVal: number | undefined
  let sVal: string | undefined
  const ints: number[] = []
  while (c.pos < c.end) {
    const t = c.readTag()
    if (!t) break
    if (t.field === 1 && t.wire === 2) name = c.readString()
    else if (t.field === 2 && t.wire === 5) fVal = c.readFloat32()
    else if (t.field === 3 && t.wire === 0) iVal = c.readVarint()
    else if (t.field === 4 && t.wire === 2) sVal = c.readString()
    else if (t.field === 8) {
      if (t.wire === 0) ints.push(c.readVarint())
      else if (t.wire === 2) ints.push(...parsePackedInt64s(c.readLengthDelimited()))
      else c.skipField(t.wire)
    } else if (t.field === 20 && t.wire === 0) {
      attrType = c.readVarint()
    } else {
      c.skipField(t.wire)
    }
  }
  if (attrType === 1 && fVal !== undefined) return { name, value: fVal }
  if (attrType === 2 && iVal !== undefined) return { name, value: iVal }
  if (attrType === 3 && sVal !== undefined) return { name, value: sVal }
  if (attrType === 7 && ints.length > 0) return { name, value: ints }
  if (ints.length > 0) return { name, value: ints }
  if (iVal !== undefined) return { name, value: iVal }
  if (fVal !== undefined) return { name, value: fVal }
  if (sVal !== undefined) return { name, value: sVal }
  return { name }
}

function parseNodeProto(bytes: Uint8Array, index: number): FormatGraphNode {
  const c = new ProtoCursor(bytes)
  const inputs: string[] = []
  const outputs: string[] = []
  let name = ''
  let opType = 'Unknown'
  const attrs: Record<string, string | number | boolean | number[]> = {}
  while (c.pos < c.end) {
    const t = c.readTag()
    if (!t) break
    if (t.field === 1 && t.wire === 2) inputs.push(c.readString())
    else if (t.field === 2 && t.wire === 2) outputs.push(c.readString())
    else if (t.field === 3 && t.wire === 2) name = c.readString()
    else if (t.field === 4 && t.wire === 2) opType = c.readString()
    else if (t.field === 5 && t.wire === 2) {
      const a = parseAttribute(c.readLengthDelimited())
      if (a.name && a.value !== undefined) attrs[a.name] = a.value
    } else {
      c.skipField(t.wire)
    }
  }
  return {
    id: name || `${opType}_${index}`,
    opType,
    name: name || undefined,
    inputs,
    outputs,
    ...(Object.keys(attrs).length > 0 ? { attrs } : {}),
  }
}

export interface ParsedOnnxModel {
  irVersion: number | null
  producerName: string | null
  producerVersion: string | null
  docString: string | null
  opsetVersion: number | null
  graphName: string
  nodes: FormatGraphNode[]
  initializers: Array<{ name: string; dims: number[]; dtype: string | null; dataLocation: number; externalData: Record<string, string> }>
  inputs: Array<{ name: string; dtype: string | null; shape: number[] | null }>
  outputs: Array<{ name: string; dtype: string | null; shape: number[] | null }>
  valueInfo: Array<{ name: string; dtype: string | null; shape: number[] | null }>
}

export function parseOnnxModel(bytes: Uint8Array): ParsedOnnxModel {
  const c = new ProtoCursor(bytes)
  let irVersion: number | null = null
  let producerName: string | null = null
  let producerVersion: string | null = null
  let docString: string | null = null
  let opsetVersion: number | null = null
  let graphName = 'onnx_graph'
  const nodes: FormatGraphNode[] = []
  const initializers: ParsedOnnxModel['initializers'] = []
  const inputs: ParsedOnnxModel['inputs'] = []
  const outputs: ParsedOnnxModel['outputs'] = []
  const valueInfo: ParsedOnnxModel['valueInfo'] = []

  while (c.pos < c.end) {
    const t = c.readTag()
    if (!t) break
    if (t.field === 1 && t.wire === 0) irVersion = c.readVarint()
    else if (t.field === 2 && t.wire === 2) producerName = c.readString()
    else if (t.field === 3 && t.wire === 2) producerVersion = c.readString()
    else if (t.field === 6 && t.wire === 2) docString = c.readString()
    else if (t.field === 8 && t.wire === 2) {
      const opMsg = new ProtoCursor(c.readLengthDelimited())
      let domain = ''
      let ver: number | null = null
      while (opMsg.pos < opMsg.end) {
        const ot = opMsg.readTag()
        if (!ot) break
        if (ot.field === 1 && ot.wire === 2) domain = opMsg.readString()
        else if (ot.field === 2 && ot.wire === 0) ver = opMsg.readVarint()
        else opMsg.skipField(ot.wire)
      }
      if ((domain === '' || domain === 'ai.onnx') && ver !== null) opsetVersion = ver
      else if (opsetVersion === null && ver !== null) opsetVersion = ver
    } else if (t.field === 7 && t.wire === 2) {
      const g = new ProtoCursor(c.readLengthDelimited())
      while (g.pos < g.end) {
        const gt = g.readTag()
        if (!gt) break
        if (gt.field === 1 && gt.wire === 2) nodes.push(parseNodeProto(g.readLengthDelimited(), nodes.length))
        else if (gt.field === 2 && gt.wire === 2) graphName = g.readString()
        else if (gt.field === 5 && gt.wire === 2) initializers.push(parseTensorProto(g.readLengthDelimited()))
        else if (gt.field === 11 && gt.wire === 2) inputs.push(parseValueInfo(g.readLengthDelimited()))
        else if (gt.field === 12 && gt.wire === 2) outputs.push(parseValueInfo(g.readLengthDelimited()))
        else if (gt.field === 13 && gt.wire === 2) valueInfo.push(parseValueInfo(g.readLengthDelimited()))
        else g.skipField(gt.wire)
      }
    } else {
      c.skipField(t.wire)
    }
  }

  return {
    irVersion,
    producerName,
    producerVersion,
    docString,
    opsetVersion,
    graphName,
    nodes,
    initializers,
    inputs,
    outputs,
    valueInfo,
  }
}

export function buildOnnxFormatResult(
  fileName: string,
  model: ParsedOnnxModel,
  sourceKind: 'local' | 'remote_range' = 'local'
): FormatReadResult {
  const weightMap: Record<string, string> = {}
  const tensorMeta: Record<string, TensorShapeMeta> = {}
  const tensorBytes: Record<string, number | null> = {}
  const externalDataRefs: NonNullable<FormatGraphIR['externalDataRefs']> = []
  const warnings: string[] = []

  for (const init of model.initializers) {
    if (!init.name) continue
    weightMap[init.name] = init.externalData.location || fileName
    tensorMeta[init.name] = { shape: init.dims, dtype: init.dtype ?? 'unknown' }
    const numel = init.dims.reduce((a, b) => a * b, 1)
    tensorBytes[init.name] = init.dtype ? computeTensorBytes(init.dtype, numel) : null
    if (init.dataLocation === 1 || init.externalData.location) {
      externalDataRefs.push({
        tensor: init.name,
        location: init.externalData.location ?? 'external',
        ...(init.externalData.offset !== undefined ? { offset: Number(init.externalData.offset) } : {}),
        ...(init.externalData.length !== undefined ? { length: Number(init.externalData.length) } : {}),
      })
    }
  }

  const producerByTensor = new Map<string, string>()
  for (const node of model.nodes) {
    for (const out of node.outputs) {
      if (out) producerByTensor.set(out, node.id)
    }
  }
  const edges: FormatGraphEdge[] = []
  for (const node of model.nodes) {
    for (const inp of node.inputs) {
      const from = producerByTensor.get(inp)
      if (from) edges.push({ from, to: node.id, tensor: inp })
    }
  }

  const graphIr: FormatGraphIR = {
    format: 'onnx',
    name: model.graphName,
    opsetVersion: model.opsetVersion,
    nodes: model.nodes,
    edges,
    inputs: model.inputs,
    outputs: model.outputs,
    ...(externalDataRefs.length > 0 ? { externalDataRefs } : {}),
  }

  const unverifiedMetadata: Record<string, string> = {}
  if (model.producerName) unverifiedMetadata['onnx.producer_name'] = model.producerName
  if (model.producerVersion) unverifiedMetadata['onnx.producer_version'] = model.producerVersion
  if (model.irVersion !== null) unverifiedMetadata['onnx.ir_version'] = String(model.irVersion)
  if (model.opsetVersion !== null) unverifiedMetadata['onnx.opset_version'] = String(model.opsetVersion)
  if (model.docString) unverifiedMetadata['onnx.doc_string'] = model.docString

  if (externalDataRefs.length > 0) {
    warnings.push(`${externalDataRefs.length} ONNX initializer(s) reference external weight data`)
  }

  return {
    format: 'onnx',
    sourceKind,
    rawConfig: null,
    weightMap,
    tensorMeta,
    tensorBytes,
    quantMeta: null,
    graphIr,
    warnings,
    unverifiedMetadata,
  }
}

export const onnxFormatReader: FormatReader = {
  id: 'onnx',
  extensions: ['.onnx'],
  canReadFile(fileName: string): boolean {
    return fileName.toLowerCase().endsWith('.onnx')
  },
  async readFiles(files: File[], options?: FormatReaderOptions): Promise<FormatReadResult> {
    const onnxFile = files.find(f => f.name.toLowerCase().endsWith('.onnx'))
    if (!onnxFile) throw new Error('Expected an .onnx file.')
    const maxBytes = options?.maxHeaderBytes ?? MAX_HEADER_BYTES
    if (onnxFile.size > maxBytes) {
      throw new Error(`'${onnxFile.name}' exceeds the ${Math.round(maxBytes / (1024 * 1024))} MB bounded ONNX inspection limit.`)
    }
    const bytes = await readFileSlice(onnxFile, 0, onnxFile.size)
    return buildOnnxFormatResult(onnxFile.name, parseOnnxModel(bytes), 'local')
  },
}
