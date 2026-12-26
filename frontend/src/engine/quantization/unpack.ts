/**
 * Logical `[out, in]` shape unpacking for packed quantized weights and exact effective
 * bits-per-weight (bpw) calculation including scale, zero-point, and metadata overhead.
 */
import type { QuantizationInfo } from '../domains/types'
import type { TensorInfo } from '../../graph/types'
import { computeTensorBytes, getDtypeSpec, normalizeDtypeName } from './dtypes'
import {
  groupQuantizedTensors,
  inferQuantizationFromConfig,
  isQuantAuxTensorName,
  type QuantizedLayerGroup,
} from './schemes'

export interface UnpackedWeightInfo {
  logicalShape: number[]
  scheme: string
  bits: number | null
  groupSize: number | null
  weightBlockSize: [number, number] | null
  packAxis: number | null
  packFactor: number | null
  /** Byte size of the primary packed weight tensor only (null when dtype is unknown). */
  weightBytes: number | null
}

export interface QuantizationSummary {
  info: QuantizationInfo
  groups: QuantizedLayerGroup[]
  quantizedLayerCount: number
  unquantizedLayers: string[]
  totalLogicalParams: number
  totalWeightBytes: number | null
  totalAuxBytes: number | null
  effectiveBitsPerWeight: number | null
  hasUnknownDtypeBytes: boolean
}

function numel(shape: number[]): number {
  return shape.reduce((acc, d) => acc * d, 1)
}

function tensorExactBytes(t: TensorInfo): number | null {
  if (typeof t.bytes === 'number' && Number.isFinite(t.bytes) && t.bytes >= 0) {
    return t.bytes
  }
  if (!t.shape || t.shape.length === 0 || !t.dtype) return null
  return computeTensorBytes(t.dtype, numel(t.shape))
}

function inferWeightBlockSizeFromScales(
  primaryShape: number[],
  auxTensors: TensorInfo[]
): [number, number] | null {
  if (primaryShape.length !== 2) return null
  const scaleInv = auxTensors.find(
    t => (t.name.endsWith('.weight_scale_inv') || t.name.endsWith('.weight_scale')) && t.shape?.length === 2
  )
  if (!scaleInv?.shape) return null
  const [outDim, inDim] = primaryShape
  const [sOut, sIn] = scaleInv.shape
  if (sOut <= 0 || sIn <= 0) return null
  if (sOut === 1 && sIn === 1) return null // per-tensor
  if (sOut === outDim && sIn === 1) return [1, inDim] // per-channel
  const bOut = Math.ceil(outDim / sOut)
  const bIn = Math.ceil(inDim / sIn)
  if (Math.ceil(outDim / bOut) === sOut && Math.ceil(inDim / bIn) === sIn) {
    return [bOut, bIn]
  }
  return null
}

/**
 * Compute the logical `[out, in]` shape for a packed quantized weight tensor using companion
 * aux tensor shapes and `quantization_config`. Returns `null` when layout cannot be proven.
 */
export function unpackLogicalWeightShape(
  group: QuantizedLayerGroup,
  rawConfig?: Record<string, any> | null
): UnpackedWeightInfo | null {
  const primary = group.primaryWeight
  if (!primary?.shape || primary.shape.length === 0) return null

  const w = primary.shape
  const dtype = normalizeDtypeName(primary.dtype)
  const cfgQuant = inferQuantizationFromConfig(rawConfig)
  const bits = group.bits ?? cfgQuant?.bits ?? null
  const weightBytes = tensorExactBytes(primary)

  // 1. NVFP4 / MXFP4 packed U8 weights with companion `_scale` tensor (16:2 or 32:2 block scaling)
  if (dtype === 'U8') {
    const scaleTensor = group.auxTensors.find(t => t.name === `${primary.name}_scale` || t.name.endsWith('_scale'))
    if (scaleTensor?.shape && scaleTensor.shape.length === w.length) {
      const s = scaleTensor.shape
      const samePrefix = s.slice(0, -1).every((dim, i) => dim === w[i])
      if (samePrefix) {
        const lastW = w[w.length - 1]
        const lastS = s[s.length - 1]
        if (lastS * 16 === lastW * 2) {
          return {
            logicalShape: [...w.slice(0, -1), lastW * 2],
            scheme: 'nvfp4',
            bits: 4,
            groupSize: 16,
            weightBlockSize: null,
            packAxis: w.length - 1,
            packFactor: 2,
            weightBytes,
          }
        }
        if (lastS * 32 === lastW * 2) {
          return {
            logicalShape: [...w.slice(0, -1), lastW * 2],
            scheme: 'mxfp4',
            bits: 4,
            groupSize: 32,
            weightBlockSize: null,
            packAxis: w.length - 1,
            packFactor: 2,
            weightBytes,
          }
        }
      }
    }
  }

  // 2. GPTQ / AWQ packed I32 / U32 qweight matrices
  if (
    w.length === 2 &&
    (dtype === 'I32' || dtype === 'U32') &&
    (primary.name.endsWith('.qweight') || group.scheme === 'gptq' || group.scheme === 'awq' || group.scheme === 'gptq_or_awq')
  ) {
    const qBits = bits && [2, 3, 4, 8].includes(bits) ? bits : 4
    const packFactor = qBits === 3 ? null : Math.floor(32 / qBits)
    if (packFactor && packFactor > 1) {
      const scalesTensor = group.auxTensors.find(t => t.name.endsWith('.scales') && t.shape?.length === 2)
      const qzerosTensor = group.auxTensors.find(t => t.name.endsWith('.qzeros') && t.shape?.length === 2)
      const isAwqGemm =
        group.scheme === 'awq' &&
        (cfgQuant?.subType !== 'gemv') &&
        (!scalesTensor?.shape || scalesTensor.shape[1] === w[1] * packFactor)
      const isAwqGemv = group.scheme === 'awq' && cfgQuant?.subType === 'gemv'

      if (isAwqGemm) {
        // AWQ GEMM packs along output dim: qweight=[in, out/pack], logical=[out, in]
        const logicalOut = w[1] * packFactor
        const logicalIn = w[0]
        const groupSize = scalesTensor?.shape && scalesTensor.shape[0] > 0
          ? Math.round(logicalIn / scalesTensor.shape[0])
          : group.groupSize
        return {
          logicalShape: [logicalOut, logicalIn],
          scheme: 'awq',
          bits: qBits,
          groupSize,
          weightBlockSize: null,
          packAxis: 1,
          packFactor,
          weightBytes,
        }
      }
      if (isAwqGemv) {
        // AWQ GEMV packs along input dim: qweight=[out, in/pack], logical=[out, in]
        const logicalOut = w[0]
        const logicalIn = w[1] * packFactor
        const groupSize = scalesTensor?.shape && scalesTensor.shape[1] > 0
          ? Math.round(logicalIn / scalesTensor.shape[1])
          : group.groupSize
        return {
          logicalShape: [logicalOut, logicalIn],
          scheme: 'awq',
          bits: qBits,
          groupSize,
          weightBlockSize: null,
          packAxis: 1,
          packFactor,
          weightBytes,
        }
      }
      // Standard GPTQ packs along input dim: qweight=[in/pack, out], logical=[out, in]
      if (
        !scalesTensor?.shape ||
        scalesTensor.shape[1] === w[1] ||
        (qzerosTensor?.shape && qzerosTensor.shape[1] * packFactor === w[1])
      ) {
        const logicalIn = w[0] * packFactor
        const logicalOut = w[1]
        const groupSize = scalesTensor?.shape && scalesTensor.shape[0] > 0
          ? Math.round(logicalIn / scalesTensor.shape[0])
          : group.groupSize
        return {
          logicalShape: [logicalOut, logicalIn],
          scheme: group.scheme === 'gptq_or_awq' ? 'gptq' : group.scheme,
          bits: qBits,
          groupSize,
          weightBlockSize: null,
          packAxis: 0,
          packFactor,
          weightBytes,
        }
      }
    }
  }

  // 3. BitsAndBytes NF4/FP4 packed U8 weights
  if (
    (group.scheme === 'bitsandbytes_4bit' || group.auxRoles.has('quant_state') || group.auxRoles.has('absmax')) &&
    dtype === 'U8'
  ) {
    const absmax = group.auxTensors.find(t => t.name.endsWith('.absmax') && !t.name.includes('nested_'))
    const packedCount = numel(w)
    const logicalCount = packedCount * 2
    const inferredGroupSize =
      absmax?.shape && numel(absmax.shape) > 0
        ? Math.round(logicalCount / numel(absmax.shape))
        : group.groupSize ?? 64
    return {
      logicalShape: w.length === 2 && w[1] === 1 ? [logicalCount] : [...w.slice(0, -1), w[w.length - 1] * 2],
      scheme: 'bitsandbytes_4bit',
      bits: 4,
      groupSize: inferredGroupSize > 0 ? inferredGroupSize : null,
      weightBlockSize: null,
      packAxis: w.length === 2 && w[1] === 1 ? 0 : w.length - 1,
      packFactor: 2,
      weightBytes,
    }
  }

  // 4. FP8 weights (including 128x128 block-scaled weight_scale_inv)
  if (dtype.startsWith('F8_E4M3') || dtype.startsWith('F8_E5M2')) {
    const blockSize = inferWeightBlockSizeFromScales(w, group.auxTensors) ?? cfgQuant?.weightBlockSize ?? null
    return {
      logicalShape: [...w],
      scheme: 'fp8',
      bits: 8,
      groupSize: null,
      weightBlockSize: blockSize,
      packAxis: null,
      packFactor: null,
      weightBytes,
    }
  }

  // 5. GGML block-quantized tensors already carry logical shapes in GGUF tensor headers
  const spec = getDtypeSpec(dtype)
  if (spec && spec.category === 'ggml_block') {
    return {
      logicalShape: [...w],
      scheme: dtype === 'MXFP4' ? 'mxfp4' : 'ggml',
      bits: spec.bitsPerWeight,
      groupSize: spec.blockElements,
      weightBlockSize: null,
      packAxis: null,
      packFactor: null,
      weightBytes,
    }
  }

  // 6. Unrecognized packed formats (e.g. EXL2 variable-bit, HQQ without meta): do not fabricate shapes
  if (primary.name.endsWith('.q_weight') || primary.name.endsWith('.W_q')) {
    return null
  }

  return {
    logicalShape: [...w],
    scheme: group.scheme,
    bits,
    groupSize: group.groupSize,
    weightBlockSize: cfgQuant?.weightBlockSize ?? null,
    packAxis: null,
    packFactor: null,
    weightBytes,
  }
}

/**
 * Convenience helper to check whether a single tensor matches an expected `[out, in]` shape
 * once packed integer layouts (GPTQ, AWQ, NVFP4/MXFP4, BnB 4-bit) are unpacked.
 */
export function resolvePackedTensorLogicalShape(
  tensor: TensorInfo,
  allTensors: TensorInfo[],
  rawConfig?: Record<string, any> | null
): UnpackedWeightInfo | null {
  const groups = groupQuantizedTensors(allTensors, rawConfig)
  const hit = groups.find(g => g.primaryWeight?.name === tensor.name)
  if (!hit) return null
  return unpackLogicalWeightShape(hit, rawConfig)
}

/**
 * Compute full checkpoint quantization summary including exact effective bits-per-weight
 * (weight bytes + scale/zero/index/absmax aux bytes) and unquantized layers kept in full precision.
 */
export function computeEffectiveQuantSummary(
  tensors: TensorInfo[],
  rawConfig?: Record<string, any> | null
): QuantizationSummary | null {
  const configQuant = inferQuantizationFromConfig(rawConfig)
  const groups = groupQuantizedTensors(tensors, rawConfig)

  if (!configQuant && groups.length === 0) {
    return null
  }

  const quantizedBases = new Set<string>()
  let totalLogicalParams = 0
  let totalWeightBytes = 0
  let totalAuxBytes = 0
  let hasUnknownDtypeBytes = false
  let sawAnyBytes = false

  for (const g of groups) {
    quantizedBases.add(g.basePath)
    const unpacked = unpackLogicalWeightShape(g, rawConfig)
    if (unpacked) {
      g.logicalShape = unpacked.logicalShape
      g.scheme = unpacked.scheme
      g.bits = unpacked.bits ?? g.bits
      g.groupSize = unpacked.groupSize ?? g.groupSize
      g.weightBlockSize = unpacked.weightBlockSize ?? g.weightBlockSize
    }

    const wBytes = g.primaryWeight ? tensorExactBytes(g.primaryWeight) : null
    if (g.primaryWeight && wBytes === null) {
      hasUnknownDtypeBytes = true
    } else if (wBytes !== null) {
      totalWeightBytes += wBytes
      sawAnyBytes = true
    }
    g.weightBytes = wBytes

    let gAuxBytes = 0
    let gAuxComplete = true
    for (const aux of g.auxTensors) {
      const ab = tensorExactBytes(aux)
      if (ab === null) {
        gAuxComplete = false
        hasUnknownDtypeBytes = true
      } else {
        gAuxBytes += ab
        sawAnyBytes = true
      }
    }
    g.auxBytes = gAuxComplete ? gAuxBytes : null
    totalAuxBytes += gAuxBytes

    const logicalParams = g.logicalShape ? numel(g.logicalShape) : 0
    if (logicalParams > 0) {
      totalLogicalParams += logicalParams
    }
    if (logicalParams > 0 && wBytes !== null && gAuxComplete) {
      g.effectiveBitsPerWeight = Number((((wBytes + gAuxBytes) * 8) / logicalParams).toFixed(2))
    }
  }

  // Collect layers kept unquantized (e.g. embed_tokens, lm_head, norms, routers)
  const unquantizedSet = new Set<string>()
  for (const t of tensors) {
    if (t.category === 'quant_scale' || isQuantAuxTensorName(t.name)) continue
    if (!t.name.endsWith('.weight')) continue
    const base = t.name.slice(0, -'.weight'.length)
    if (quantizedBases.has(base)) continue
    // Only report full-precision weights that carry meaningful parameter precision (F16/BF16/F32/F64)
    const dt = normalizeDtypeName(t.dtype)
    if (dt === 'BF16' || dt === 'F16' || dt === 'F32' || dt === 'F64') {
      unquantizedSet.add(base)
    }
  }
  const unquantizedLayers = Array.from(unquantizedSet).sort()

  const schemeCounts = new Map<string, number>()
  for (const g of groups) {
    schemeCounts.set(g.scheme, (schemeCounts.get(g.scheme) ?? 0) + 1)
  }
  let dominantScheme = configQuant?.method ?? (groups[0]?.scheme ?? 'quantized')
  if (!configQuant && schemeCounts.size > 0) {
    let bestCount = -1
    for (const [s, count] of schemeCounts.entries()) {
      if (count > bestCount) {
        dominantScheme = s
        bestCount = count
      }
    }
  }

  const firstDetailed = groups.find(g => g.scheme === dominantScheme) ?? groups[0]
  const totalBytesKnown = sawAnyBytes && !hasUnknownDtypeBytes
  const effectiveBitsPerWeight =
    totalBytesKnown && totalLogicalParams > 0
      ? Number((((totalWeightBytes + totalAuxBytes) * 8) / totalLogicalParams).toFixed(2))
      : null

  const bits =
    configQuant?.bits ??
    firstDetailed?.bits ??
    (dominantScheme === 'fp8' ? 8 : dominantScheme === 'bitsandbytes_8bit' ? 8 : null)
  const groupSize = configQuant?.groupSize ?? firstDetailed?.groupSize ?? null
  const weightBlockSize = configQuant?.weightBlockSize ?? firstDetailed?.weightBlockSize ?? null
  const subType =
    configQuant?.subType ??
    (weightBlockSize ? `block_${weightBlockSize[0]}x${weightBlockSize[1]}` : null)

  const info: QuantizationInfo = {
    ...(configQuant ?? { method: dominantScheme }),
    method: configQuant?.method ?? dominantScheme,
    bits,
    groupSize,
    ...(subType ? { subType } : {}),
    ...(weightBlockSize ? { weightBlockSize } : {}),
    effectiveBitsPerWeight,
    totalWeightBytes: sawAnyBytes ? totalWeightBytes : null,
    auxBytes: sawAnyBytes ? totalAuxBytes : null,
    unquantizedLayers: unquantizedLayers.slice(0, 12),
    detectedFrom: configQuant && groups.length > 0 ? 'config+tensors' : configQuant ? 'config' : 'tensors',
  }

  return {
    info,
    groups,
    quantizedLayerCount: groups.length,
    unquantizedLayers,
    totalLogicalParams,
    totalWeightBytes: sawAnyBytes ? totalWeightBytes : null,
    totalAuxBytes: sawAnyBytes ? totalAuxBytes : null,
    effectiveBitsPerWeight,
    hasUnknownDtypeBytes,
  }
}
