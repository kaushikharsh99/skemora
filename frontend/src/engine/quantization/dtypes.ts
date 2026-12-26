/**
 * Canonical dtype registry for Skemora.
 * Single source of truth for scalar, sub-byte, complex, FP8/FP4, and GGML block dtypes.
 *
 * Unknown dtypes always return `null` from byte-width / tensor-byte helpers so callers
 * never silently fabricate `2 B/elem` sizes during verification or bpw calculations.
 */

export type DtypeCategory =
  | 'float'
  | 'int'
  | 'uint'
  | 'bool'
  | 'complex'
  | 'subbyte'
  | 'ggml_block'

export interface DtypeSpec {
  name: string
  category: DtypeCategory
  bitsPerWeight: number
  blockElements: number
  blockBytes: number
  isPacked: boolean
  isFloat: boolean
  ggmlTypeId?: number
}

const RAW_DTYPE_SPECS: readonly DtypeSpec[] = [
  // Floating-point scalar dtypes
  { name: 'F64', category: 'float', bitsPerWeight: 64, blockElements: 1, blockBytes: 8, isPacked: false, isFloat: true, ggmlTypeId: 28 },
  { name: 'F32', category: 'float', bitsPerWeight: 32, blockElements: 1, blockBytes: 4, isPacked: false, isFloat: true, ggmlTypeId: 0 },
  { name: 'TF32', category: 'float', bitsPerWeight: 32, blockElements: 1, blockBytes: 4, isPacked: false, isFloat: true },
  { name: 'BF16', category: 'float', bitsPerWeight: 16, blockElements: 1, blockBytes: 2, isPacked: false, isFloat: true, ggmlTypeId: 30 },
  { name: 'F16', category: 'float', bitsPerWeight: 16, blockElements: 1, blockBytes: 2, isPacked: false, isFloat: true, ggmlTypeId: 1 },
  { name: 'F8_E4M3', category: 'float', bitsPerWeight: 8, blockElements: 1, blockBytes: 1, isPacked: false, isFloat: true },
  { name: 'F8_E4M3FN', category: 'float', bitsPerWeight: 8, blockElements: 1, blockBytes: 1, isPacked: false, isFloat: true },
  { name: 'F8_E4M3FNUZ', category: 'float', bitsPerWeight: 8, blockElements: 1, blockBytes: 1, isPacked: false, isFloat: true },
  { name: 'F8_E5M2', category: 'float', bitsPerWeight: 8, blockElements: 1, blockBytes: 1, isPacked: false, isFloat: true },
  { name: 'F8_E5M2FNUZ', category: 'float', bitsPerWeight: 8, blockElements: 1, blockBytes: 1, isPacked: false, isFloat: true },
  // Microscaling exponent scale (MX / E8M0 unsigned 8-bit shared exponent)
  { name: 'F8_E8M0', category: 'uint', bitsPerWeight: 8, blockElements: 1, blockBytes: 1, isPacked: false, isFloat: false },
  { name: 'E8M0', category: 'uint', bitsPerWeight: 8, blockElements: 1, blockBytes: 1, isPacked: false, isFloat: false },

  // Integer & boolean scalar dtypes
  { name: 'I64', category: 'int', bitsPerWeight: 64, blockElements: 1, blockBytes: 8, isPacked: false, isFloat: false, ggmlTypeId: 27 },
  { name: 'U64', category: 'uint', bitsPerWeight: 64, blockElements: 1, blockBytes: 8, isPacked: false, isFloat: false },
  { name: 'I32', category: 'int', bitsPerWeight: 32, blockElements: 1, blockBytes: 4, isPacked: false, isFloat: false, ggmlTypeId: 26 },
  { name: 'U32', category: 'uint', bitsPerWeight: 32, blockElements: 1, blockBytes: 4, isPacked: false, isFloat: false },
  { name: 'I16', category: 'int', bitsPerWeight: 16, blockElements: 1, blockBytes: 2, isPacked: false, isFloat: false, ggmlTypeId: 25 },
  { name: 'U16', category: 'uint', bitsPerWeight: 16, blockElements: 1, blockBytes: 2, isPacked: false, isFloat: false },
  { name: 'I8', category: 'int', bitsPerWeight: 8, blockElements: 1, blockBytes: 1, isPacked: false, isFloat: false, ggmlTypeId: 24 },
  { name: 'U8', category: 'uint', bitsPerWeight: 8, blockElements: 1, blockBytes: 1, isPacked: false, isFloat: false },
  { name: 'BOOL', category: 'bool', bitsPerWeight: 8, blockElements: 1, blockBytes: 1, isPacked: false, isFloat: false },

  // Complex scalar dtypes
  { name: 'COMPLEX64', category: 'complex', bitsPerWeight: 64, blockElements: 1, blockBytes: 8, isPacked: false, isFloat: true },
  { name: 'COMPLEX128', category: 'complex', bitsPerWeight: 128, blockElements: 1, blockBytes: 16, isPacked: false, isFloat: true },

  // Sub-byte scalar/packed dtypes
  { name: 'FP6_E2M3', category: 'subbyte', bitsPerWeight: 6, blockElements: 4, blockBytes: 3, isPacked: true, isFloat: true },
  { name: 'FP6_E3M2', category: 'subbyte', bitsPerWeight: 6, blockElements: 4, blockBytes: 3, isPacked: true, isFloat: true },
  { name: 'FP4', category: 'subbyte', bitsPerWeight: 4, blockElements: 2, blockBytes: 1, isPacked: true, isFloat: true },
  { name: 'E2M1', category: 'subbyte', bitsPerWeight: 4, blockElements: 2, blockBytes: 1, isPacked: true, isFloat: true },
  { name: 'NVFP4', category: 'subbyte', bitsPerWeight: 4, blockElements: 2, blockBytes: 1, isPacked: true, isFloat: true },
  { name: 'NF4', category: 'subbyte', bitsPerWeight: 4, blockElements: 2, blockBytes: 1, isPacked: true, isFloat: true },
  { name: 'I4', category: 'subbyte', bitsPerWeight: 4, blockElements: 2, blockBytes: 1, isPacked: true, isFloat: false },
  { name: 'U4', category: 'subbyte', bitsPerWeight: 4, blockElements: 2, blockBytes: 1, isPacked: true, isFloat: false },

  // GGML quantized block types (exact block element counts & block byte sizes from llama.cpp)
  { name: 'Q4_0', category: 'ggml_block', bitsPerWeight: (18 * 8) / 32, blockElements: 32, blockBytes: 18, isPacked: true, isFloat: false, ggmlTypeId: 2 },
  { name: 'Q4_1', category: 'ggml_block', bitsPerWeight: (20 * 8) / 32, blockElements: 32, blockBytes: 20, isPacked: true, isFloat: false, ggmlTypeId: 3 },
  { name: 'Q5_0', category: 'ggml_block', bitsPerWeight: (22 * 8) / 32, blockElements: 32, blockBytes: 22, isPacked: true, isFloat: false, ggmlTypeId: 6 },
  { name: 'Q5_1', category: 'ggml_block', bitsPerWeight: (24 * 8) / 32, blockElements: 32, blockBytes: 24, isPacked: true, isFloat: false, ggmlTypeId: 7 },
  { name: 'Q8_0', category: 'ggml_block', bitsPerWeight: (34 * 8) / 32, blockElements: 32, blockBytes: 34, isPacked: true, isFloat: false, ggmlTypeId: 8 },
  { name: 'Q8_1', category: 'ggml_block', bitsPerWeight: (36 * 8) / 32, blockElements: 32, blockBytes: 36, isPacked: true, isFloat: false, ggmlTypeId: 9 },
  { name: 'Q2_K', category: 'ggml_block', bitsPerWeight: (84 * 8) / 256, blockElements: 256, blockBytes: 84, isPacked: true, isFloat: false, ggmlTypeId: 10 },
  { name: 'Q3_K', category: 'ggml_block', bitsPerWeight: (110 * 8) / 256, blockElements: 256, blockBytes: 110, isPacked: true, isFloat: false, ggmlTypeId: 11 },
  { name: 'Q4_K', category: 'ggml_block', bitsPerWeight: (144 * 8) / 256, blockElements: 256, blockBytes: 144, isPacked: true, isFloat: false, ggmlTypeId: 12 },
  { name: 'Q5_K', category: 'ggml_block', bitsPerWeight: (176 * 8) / 256, blockElements: 256, blockBytes: 176, isPacked: true, isFloat: false, ggmlTypeId: 13 },
  { name: 'Q6_K', category: 'ggml_block', bitsPerWeight: (210 * 8) / 256, blockElements: 256, blockBytes: 210, isPacked: true, isFloat: false, ggmlTypeId: 14 },
  { name: 'Q8_K', category: 'ggml_block', bitsPerWeight: (292 * 8) / 256, blockElements: 256, blockBytes: 292, isPacked: true, isFloat: false, ggmlTypeId: 15 },
  { name: 'IQ2_XXS', category: 'ggml_block', bitsPerWeight: (66 * 8) / 256, blockElements: 256, blockBytes: 66, isPacked: true, isFloat: false, ggmlTypeId: 16 },
  { name: 'IQ2_XS', category: 'ggml_block', bitsPerWeight: (74 * 8) / 256, blockElements: 256, blockBytes: 74, isPacked: true, isFloat: false, ggmlTypeId: 17 },
  { name: 'IQ3_XXS', category: 'ggml_block', bitsPerWeight: (98 * 8) / 256, blockElements: 256, blockBytes: 98, isPacked: true, isFloat: false, ggmlTypeId: 18 },
  { name: 'IQ1_S', category: 'ggml_block', bitsPerWeight: (50 * 8) / 256, blockElements: 256, blockBytes: 50, isPacked: true, isFloat: false, ggmlTypeId: 19 },
  { name: 'IQ4_NL', category: 'ggml_block', bitsPerWeight: (18 * 8) / 32, blockElements: 32, blockBytes: 18, isPacked: true, isFloat: false, ggmlTypeId: 20 },
  { name: 'IQ3_S', category: 'ggml_block', bitsPerWeight: (110 * 8) / 256, blockElements: 256, blockBytes: 110, isPacked: true, isFloat: false, ggmlTypeId: 21 },
  { name: 'IQ2_S', category: 'ggml_block', bitsPerWeight: (82 * 8) / 256, blockElements: 256, blockBytes: 82, isPacked: true, isFloat: false, ggmlTypeId: 22 },
  { name: 'IQ4_XS', category: 'ggml_block', bitsPerWeight: (136 * 8) / 256, blockElements: 256, blockBytes: 136, isPacked: true, isFloat: false, ggmlTypeId: 23 },
  { name: 'IQ1_M', category: 'ggml_block', bitsPerWeight: (56 * 8) / 256, blockElements: 256, blockBytes: 56, isPacked: true, isFloat: false, ggmlTypeId: 29 },
  { name: 'TQ1_0', category: 'ggml_block', bitsPerWeight: (54 * 8) / 256, blockElements: 256, blockBytes: 54, isPacked: true, isFloat: false, ggmlTypeId: 34 },
  { name: 'TQ2_0', category: 'ggml_block', bitsPerWeight: (66 * 8) / 256, blockElements: 256, blockBytes: 66, isPacked: true, isFloat: false, ggmlTypeId: 35 },
  { name: 'MXFP4', category: 'ggml_block', bitsPerWeight: (17 * 8) / 32, blockElements: 32, blockBytes: 17, isPacked: true, isFloat: true, ggmlTypeId: 39 },
]

const DTYPE_ALIASES: Record<string, string> = {
  FLOAT64: 'F64',
  DOUBLE: 'F64',
  FLOAT32: 'F32',
  FLOAT: 'F32',
  BFLOAT16: 'BF16',
  FLOAT16: 'F16',
  HALF: 'F16',
  FP16: 'F16',
  FP32: 'F32',
  FP64: 'F64',
  FLOAT8_E4M3FN: 'F8_E4M3FN',
  FLOAT8_E4M3FNUZ: 'F8_E4M3FNUZ',
  FLOAT8_E5M2: 'F8_E5M2',
  FLOAT8_E5M2FNUZ: 'F8_E5M2FNUZ',
  FLOAT8_E8M0FNU: 'F8_E8M0',
  F8_E8M0FNU: 'F8_E8M0',
  FLOAT4_E2M1FN: 'E2M1',
  INT64: 'I64',
  UINT64: 'U64',
  INT32: 'I32',
  UINT32: 'U32',
  INT16: 'I16',
  UINT16: 'U16',
  INT8: 'I8',
  UINT8: 'U8',
  INT4: 'I4',
  UINT4: 'U4',
  C64: 'COMPLEX64',
  C128: 'COMPLEX128',
  // Common llama.cpp aliases
  Q4_K_M: 'Q4_K',
  Q4_K_S: 'Q4_K',
  Q3_K_S: 'Q3_K',
  Q3_K_M: 'Q3_K',
  Q3_K_L: 'Q3_K',
  Q5_K_M: 'Q5_K',
  Q5_K_S: 'Q5_K',
  Q2_K_S: 'Q2_K',
}

export const DTYPE_REGISTRY: ReadonlyMap<string, DtypeSpec> = new Map(
  RAW_DTYPE_SPECS.map(spec => [spec.name, spec])
)

export const GGML_DTYPE_BY_ID: ReadonlyMap<number, DtypeSpec> = new Map(
  RAW_DTYPE_SPECS.filter(spec => spec.ggmlTypeId !== undefined).map(spec => [spec.ggmlTypeId!, spec])
)

/**
 * Backward-compatible byte width table for exact scalar (non-packed, non-block) dtypes.
 * For sub-byte and GGML block types, use `computeTensorBytes(dtype, numel)`.
 */
export const DTYPE_BYTES: Readonly<Record<string, number>> = Object.freeze(
  Object.fromEntries(
    RAW_DTYPE_SPECS.filter(spec => spec.blockElements === 1).map(spec => [spec.name, spec.blockBytes])
  )
)

/**
 * Floating-point dtypes that indicate runtime KV cache precision when found on K/V weights.
 */
export const FLOAT_KV_DTYPES: ReadonlySet<string> = new Set([
  'BF16',
  'F16',
  'F32',
  'F64',
])

export function normalizeDtypeName(dtype?: string | null): string {
  if (!dtype) return ''
  const upper = dtype.trim().toUpperCase()
  return DTYPE_ALIASES[upper] ?? upper
}

export function getDtypeSpec(dtype?: string | null): DtypeSpec | null {
  const norm = normalizeDtypeName(dtype)
  if (!norm) return null
  return DTYPE_REGISTRY.get(norm) ?? null
}

export function getDtypeByGgmlId(typeId: number): DtypeSpec | null {
  return GGML_DTYPE_BY_ID.get(typeId) ?? null
}

/**
 * Exact byte width per scalar element, or `null` for unknown, sub-byte, or GGML block dtypes.
 */
export function getScalarByteWidth(dtype?: string | null): number | null {
  const spec = getDtypeSpec(dtype)
  if (!spec || spec.blockElements !== 1) return null
  return spec.blockBytes
}

/**
 * Exact storage byte count for `numel` elements of `dtype`, or `null` when unknown.
 */
export function computeTensorBytes(dtype: string | null | undefined, numel: number): number | null {
  if (!Number.isFinite(numel) || numel < 0) return null
  const spec = getDtypeSpec(dtype)
  if (!spec) return null
  if (numel === 0) return 0
  if (spec.blockElements === 1) {
    return numel * spec.blockBytes
  }
  return Math.ceil(numel / spec.blockElements) * spec.blockBytes
}

export function isPackedIntStorageDtype(dtype?: string | null): boolean {
  const norm = normalizeDtypeName(dtype)
  return norm === 'I32' || norm === 'U32' || norm === 'I64' || norm === 'U64' || norm === 'U8'
}

export function listAllDtypeSpecs(): readonly DtypeSpec[] {
  return RAW_DTYPE_SPECS
}
