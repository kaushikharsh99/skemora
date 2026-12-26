/**
 * GGUF v2/v3 header parser with full tensor info table, GGML quantization type lookup,
 * tokenizer metadata stats, HF-compatible config synthesis, multi-shard stitching,
 * and bounded local (`File.slice`) / remote HTTP `Range` probing.
 */
import { computeTensorBytes, getDtypeByGgmlId } from '../../engine/quantization/dtypes'
import type { QuantizationInfo } from '../../engine/domains/types'
import type { TensorShapeMeta } from '../../modular/evidence/types'
import {
  BinaryReader,
  BufferUnderflowError,
  MAX_HEADER_BYTES,
  fetchBoundedRange,
  isGgufMagic,
  readFileSlice,
} from '../common/binaryReader'
import type { FormatReadResult, FormatReader, FormatReaderOptions } from '../types'

const GGUF_VALUE_TYPES: Record<number, string> = {
  0: 'u8',
  1: 'i8',
  2: 'u16',
  3: 'i16',
  4: 'u32',
  5: 'i32',
  6: 'f32',
  7: 'bool',
  8: 'str',
  9: 'arr',
  10: 'u64',
  11: 'i64',
  12: 'f64',
}

const GGUF_SCALAR_SIZES: Record<string, number> = {
  u8: 1,
  i8: 1,
  u16: 2,
  i16: 2,
  u32: 4,
  i32: 4,
  f32: 4,
  bool: 1,
  u64: 8,
  i64: 8,
  f64: 8,
}

const WANTED_SUFFIXES = [
  'block_count',
  'embedding_length',
  'feed_forward_length',
  'context_length',
  'attention.head_count',
  'attention.head_count_kv',
  'attention.key_length',
  'attention.value_length',
  'rope.freq_base',
  'expert_count',
  'expert_used_count',
  'expert_feed_forward_length',
  'expert_shared_count',
  'vocab_size',
  'attention.layer_norm_rms_epsilon',
  'attention.layer_norm_epsilon',
  'sliding_window',
  'attention.sliding_window',
]

const WANTED_KEYS = new Set([
  'general.architecture',
  'general.name',
  'general.size_label',
  'general.file_type',
  'general.quantization_version',
  'tokenizer.ggml.model',
  'split.no',
  'split.count',
])

export interface GgufTensorEntry {
  name: string
  /** Logical shape in row-major `[out, in, ...]` order (reversed from GGML innermost-first dims). */
  shape: number[]
  ggmlTypeId: number
  dtype: string
  offset: number
  bytes: number | null
}

export interface ParsedGgufHeader {
  version: number
  tensorCount: number
  kvCount: number
  metadata: Record<string, any>
  tokenizerVocabSize: number | null
  tensors: GgufTensorEntry[]
  headerEndOffset: number
}

function readGgufString(r: BinaryReader): string {
  const len = r.u64(true)
  return r.utf8(len)
}

function readGgufScalar(r: BinaryReader, kind: string): number | boolean | bigint {
  switch (kind) {
    case 'u8': return r.u8()
    case 'i8': return r.i8()
    case 'u16': return r.u16(true)
    case 'i16': return r.i16(true)
    case 'u32': return r.u32(true)
    case 'i32': return r.i32(true)
    case 'f32': return r.f32(true)
    case 'bool': return r.bool()
    case 'u64': return r.u64(true)
    case 'i64': return r.i64(true)
    case 'f64': return r.f64(true)
    default: throw new Error(`Unsupported GGUF scalar type: ${kind}`)
  }
}

function readGgufValue(r: BinaryReader, kind: string, want: boolean): any {
  if (kind === 'str') {
    if (want) return readGgufString(r)
    const len = r.u64(true)
    r.skip(len)
    return null
  }
  if (kind === 'arr') {
    const elemTypeId = r.u32(true)
    const elemKind = GGUF_VALUE_TYPES[elemTypeId]
    if (!elemKind) throw new Error(`Unsupported GGUF array element type id: ${elemTypeId}`)
    const count = r.u64(true)
    if (!want) {
      const scalarSize = GGUF_SCALAR_SIZES[elemKind]
      if (scalarSize !== undefined) {
        r.skip(scalarSize * count)
      } else {
        for (let i = 0; i < count; i++) {
          readGgufValue(r, elemKind, false)
        }
      }
      return count
    }
    if (count > 200_000) {
      // Avoid allocating massive arrays for metadata values we didn't expect
      const scalarSize = GGUF_SCALAR_SIZES[elemKind]
      if (scalarSize !== undefined) r.skip(scalarSize * count)
      else for (let i = 0; i < count; i++) readGgufValue(r, elemKind, false)
      return count
    }
    const items: any[] = []
    for (let i = 0; i < count; i++) {
      items.push(readGgufValue(r, elemKind, true))
    }
    return items
  }
  return readGgufScalar(r, kind)
}

export function parseGgufHeader(bytes: Uint8Array): ParsedGgufHeader {
  const r = new BinaryReader(bytes)
  const magic = r.ascii(4)
  if (magic !== 'GGUF') {
    throw new Error(`Invalid GGUF magic '${magic}' (expected 'GGUF')`)
  }
  const version = r.u32(true)
  if (version < 2 || version > 3) {
    throw new Error(`Unsupported GGUF version ${version} (supported: v2, v3)`)
  }
  const tensorCount = r.u64(true)
  const kvCount = r.u64(true)

  const metadata: Record<string, any> = {}
  let tokenizerVocabSize: number | null = null

  for (let i = 0; i < kvCount; i++) {
    const key = readGgufString(r)
    const valTypeId = r.u32(true)
    const valKind = GGUF_VALUE_TYPES[valTypeId]
    if (!valKind) throw new Error(`Unsupported GGUF metadata type id ${valTypeId} for key '${key}'`)
    const want = WANTED_KEYS.has(key) || WANTED_SUFFIXES.some(sfx => key.endsWith(sfx))
    const val = readGgufValue(r, valKind, want)
    if (want) {
      metadata[key] = val
    } else if (key === 'tokenizer.ggml.tokens' && valKind === 'arr' && typeof val === 'number') {
      tokenizerVocabSize = val
    }
  }

  const tensors: GgufTensorEntry[] = []
  for (let i = 0; i < tensorCount; i++) {
    const name = readGgufString(r)
    const nDims = r.u32(true)
    if (nDims > 8) {
      throw new Error(`Invalid GGUF tensor rank ${nDims} for '${name}'`)
    }
    const rawDims: number[] = []
    for (let d = 0; d < nDims; d++) {
      rawDims.push(r.u64(true))
    }
    // GGML stores dims innermost-first; reverse to standard row-major `[out, in, ...]`
    const shape = rawDims.slice().reverse()
    const ggmlTypeId = r.u32(true)
    const offset = r.u64(true)
    const dtypeSpec = getDtypeByGgmlId(ggmlTypeId)
    const dtype = dtypeSpec?.name ?? `GGML_${ggmlTypeId}`
    const numel = shape.reduce((a, b) => a * b, 1)
    const bytesLen = computeTensorBytes(dtype, numel)
    tensors.push({
      name,
      shape,
      ggmlTypeId,
      dtype,
      offset,
      bytes: bytesLen,
    })
  }

  return {
    version,
    tensorCount,
    kvCount,
    metadata,
    tokenizerVocabSize,
    tensors,
    headerEndOffset: r.pos,
  }
}

export function ggufMetadataToConfig(meta: Record<string, any>, tokenizerVocabSize: number | null): Record<string, unknown> {
  const arch = String(meta['general.architecture'] ?? 'llama')
  const g = (...suffixes: string[]): any => {
    for (const sfx of suffixes) {
      const k = `${arch}.${sfx}`
      if (meta[k] !== undefined) return meta[k]
    }
    return undefined
  }
  const pickHeadScalar = (v: any) => {
    if (Array.isArray(v)) {
      const nums = v.filter((x): x is number => typeof x === 'number' && x > 0)
      return nums.length > 0 ? Math.max(...nums) : undefined
    }
    return v
  }
  const cfg: Record<string, unknown> = {
    model_type: arch,
    architectures: [String(meta['general.name'] ?? arch)],
    hidden_size: g('embedding_length'),
    num_hidden_layers: g('block_count'),
    num_attention_heads: pickHeadScalar(g('attention.head_count')),
    num_key_value_heads: pickHeadScalar(g('attention.head_count_kv')),
    intermediate_size: g('feed_forward_length'),
    max_position_embeddings: g('context_length'),
    rope_theta: g('rope.freq_base'),
    vocab_size: g('vocab_size') ?? tokenizerVocabSize ?? undefined,
    head_dim: g('attention.key_length'),
    num_experts: g('expert_count'),
    num_experts_per_tok: g('expert_used_count'),
    moe_intermediate_size: g('expert_feed_forward_length'),
    n_shared_experts: g('expert_shared_count'),
    sliding_window: g('sliding_window', 'attention.sliding_window'),
    rms_norm_eps: g('attention.layer_norm_rms_epsilon'),
    layer_norm_epsilon: g('attention.layer_norm_epsilon'),
    hidden_act: ['gpt2', 'gptj', 'gpt_neox', 'falcon', 'starcoder'].includes(arch) ? 'gelu' : 'silu',
  }
  const clean: Record<string, unknown> = {}
  for (const [k, v] of Object.entries(cfg)) {
    if (v !== undefined && v !== null) clean[k] = v
  }
  return clean
}

function summarizeGgufQuant(tensors: GgufTensorEntry[]): QuantizationInfo | null {
  const counts = new Map<string, number>()
  let totalWeightBytes = 0
  let totalParams = 0
  let hasUnknown = false
  for (const t of tensors) {
    if (/^Q[2-8]_|^IQ[1-4]_|^TQ[12]_/.test(t.dtype) || t.dtype === 'MXFP4') {
      counts.set(t.dtype, (counts.get(t.dtype) ?? 0) + 1)
      const numel = t.shape.reduce((a, b) => a * b, 1)
      if (t.bytes === null) {
        hasUnknown = true
      } else {
        totalWeightBytes += t.bytes
        totalParams += numel
      }
    }
  }
  if (counts.size === 0) return null
  let top = ''
  let topN = 0
  for (const [dt, n] of counts.entries()) {
    if (n > topN) {
      top = dt
      topN = n
    }
  }
  const bits = totalParams > 0 && !hasUnknown
    ? Number(((totalWeightBytes * 8) / totalParams).toFixed(2))
    : null
  return {
    method: 'ggml',
    subType: top.toLowerCase(),
    bits,
    effectiveBitsPerWeight: bits,
    totalWeightBytes: totalParams > 0 ? totalWeightBytes : null,
    detectedFrom: 'tensors',
  }
}

export async function readGgufHeaderFromFile(
  file: File,
  maxHeaderBytes = MAX_HEADER_BYTES
): Promise<ParsedGgufHeader> {
  const limit = Math.min(file.size, maxHeaderBytes)
  let readLen = Math.min(limit, 8 * 1024 * 1024)
  for (;;) {
    const slice = await readFileSlice(file, 0, readLen)
    try {
      return parseGgufHeader(slice)
    } catch (err) {
      if (err instanceof BufferUnderflowError && readLen < limit) {
        readLen = Math.min(limit, readLen * 4)
        continue
      }
      throw err
    }
  }
}

export async function fetchGgufHeaderRemote(
  url: string,
  options?: FormatReaderOptions
): Promise<ParsedGgufHeader> {
  const maxBytes = options?.maxHeaderBytes ?? MAX_HEADER_BYTES
  let readLen = Math.min(maxBytes, 4 * 1024 * 1024)
  for (;;) {
    const slice = await fetchBoundedRange(url, 0, readLen - 1, {
      fetchFn: options?.fetchFn,
      signal: options?.signal,
      maxBytes,
    })
    try {
      return parseGgufHeader(slice)
    } catch (err) {
      if (err instanceof BufferUnderflowError && readLen < maxBytes) {
        readLen = Math.min(maxBytes, readLen * 4)
        continue
      }
      throw err
    }
  }
}

export function buildGgufFormatResult(
  shards: Array<{ fileName: string; header: ParsedGgufHeader }>,
  sourceKind: 'local' | 'remote_range' = 'local'
): FormatReadResult {
  const weightMap: Record<string, string> = {}
  const tensorMeta: Record<string, TensorShapeMeta> = {}
  const tensorBytes: Record<string, number | null> = {}
  const allTensors: GgufTensorEntry[] = []
  const warnings: string[] = []
  const unverifiedMetadata: Record<string, string> = {}
  let primaryHeader = shards[0].header

  const shardGroups = new Map<string, { total: number; present: Set<number>; padWidth: number }>()
  for (const s of shards) {
    if (Object.keys(s.header.metadata).length >= Object.keys(primaryHeader.metadata).length) {
      primaryHeader = s.header
    }
    const m = s.fileName.match(/^(.*)-(\d+)-of-(\d+)\.gguf$/i)
    if (m) {
      const total = Number(m[3])
      const index = Number(m[2])
      if (total >= 1 && index >= 1) {
        const key = `${m[1]}::${total}`
        let grp = shardGroups.get(key)
        if (!grp) {
          grp = { total, present: new Set(), padWidth: m[2].length }
          shardGroups.set(key, grp)
        }
        grp.present.add(index)
      }
    }
    for (const t of s.header.tensors) {
      if (weightMap[t.name] && weightMap[t.name] !== s.fileName) {
        warnings.push(`Duplicate GGUF tensor '${t.name}' across '${weightMap[t.name]}' and '${s.fileName}'`)
        continue
      }
      weightMap[t.name] = s.fileName
      tensorMeta[t.name] = { shape: t.shape, dtype: t.dtype }
      tensorBytes[t.name] = t.bytes
      allTensors.push(t)
    }
  }

  const missingShards: string[] = []
  let expectedShards = shards.length
  for (const [key, grp] of shardGroups.entries()) {
    const prefix = key.slice(0, key.lastIndexOf('::'))
    for (let i = 1; i <= grp.total; i++) {
      if (!grp.present.has(i)) {
        missingShards.push(`${prefix}-${String(i).padStart(grp.padWidth, '0')}-of-${String(grp.total).padStart(grp.padWidth, '0')}.gguf`)
      }
    }
    expectedShards = Math.max(expectedShards, shards.length + missingShards.length)
  }

  for (const k of ['general.name', 'general.architecture', 'general.size_label', 'tokenizer.ggml.model']) {
    if (primaryHeader.metadata[k] !== undefined) {
      unverifiedMetadata[k] = String(primaryHeader.metadata[k])
    }
  }
  if (primaryHeader.tokenizerVocabSize !== null) {
    unverifiedMetadata['tokenizer.vocab_size'] = String(primaryHeader.tokenizerVocabSize)
  }
  unverifiedMetadata['gguf.version'] = String(primaryHeader.version)

  if (missingShards.length > 0) {
    warnings.push(`Missing GGUF shard${missingShards.length === 1 ? '' : 's'}: ${missingShards.join(', ')}`)
  }

  return {
    format: 'gguf',
    sourceKind,
    rawConfig: ggufMetadataToConfig(primaryHeader.metadata, primaryHeader.tokenizerVocabSize),
    weightMap,
    tensorMeta,
    tensorBytes,
    quantMeta: summarizeGgufQuant(allTensors),
    warnings,
    unverifiedMetadata,
    ...(missingShards.length > 0 ? { missingShards } : {}),
    expectedShards,
  }
}

export const ggufFormatReader: FormatReader = {
  id: 'gguf',
  extensions: ['.gguf'],
  canReadFile(fileName: string, prefix?: Uint8Array): boolean {
    if (fileName.toLowerCase().endsWith('.gguf')) return true
    return prefix ? isGgufMagic(prefix) : false
  },
  async readFiles(files: File[], options?: FormatReaderOptions): Promise<FormatReadResult> {
    const ggufFiles = files.filter(f => f.name.toLowerCase().endsWith('.gguf'))
    if (ggufFiles.length === 0) {
      throw new Error('Expected at least one .gguf file.')
    }
    const maxBytes = options?.maxHeaderBytes ?? MAX_HEADER_BYTES
    const parsed: Array<{ fileName: string; header: ParsedGgufHeader }> = []
    for (const f of ggufFiles) {
      if (options?.signal?.aborted) throw new DOMException('Aborted', 'AbortError')
      const header = await readGgufHeaderFromFile(f, maxBytes)
      parsed.push({ fileName: f.name, header })
    }
    return buildGgufFormatResult(parsed, 'local')
  },
}
