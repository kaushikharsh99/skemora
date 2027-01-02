/**
 * Quantization scheme detectors, config parsers, auxiliary tensor classifiers,
 * and per-layer quantized tensor grouping.
 */
import type { QuantizationConfigGroup, QuantizationInfo } from '../domains/types'
import type { TensorInfo } from '../../graph/types'

export type QuantAuxRole =
  | 'scale'
  | 'zero_point'
  | 'group_index'
  | 'absmax'
  | 'quant_map'
  | 'quant_state'
  | 'perm'
  | 'meta'
  | 'activation_scale'
  | 'amax'

export type QuantWeightRole = 'primary' | 'qweight' | 'q_weight' | 'W_q'

const QUANT_AUX_RULES: ReadonlyArray<{ role: QuantAuxRole; re: RegExp }> = [
  { role: 'activation_scale', re: /(?:^|\.)(?:input_scale|input_global_scale|activation_scale|input_zero_point|input_amax|input_quantizer\._amax|output_scale|output_zero_point)$/i },
  { role: 'amax', re: /(?:^|\.)(?:weight_amax|weight_quantizer\._amax|amax)$|\.weight_amax$/i },
  { role: 'zero_point', re: /(?:^|\.)(?:qzeros|weight_zero_point|zero_point|zeros)$/i },
  { role: 'group_index', re: /(?:^|\.)(?:g_idx|q_groups)$/i },
  { role: 'perm', re: /(?:^|\.)(?:q_invperm|q_perm)$/i },
  { role: 'absmax', re: /(?:^|\.)(?:nested_absmax|absmax)$/i },
  { role: 'quant_map', re: /(?:^|\.)(?:nested_quant_map|quant_map|nested_offset)$/i },
  { role: 'quant_state', re: /(?:^|\.)quant_state(?:\.[^.]+)?$/i },
  { role: 'scale', re: /(?:^|\.)(?:weight_scale(?:_inv)?|weight_global_scale|scale_inv|q_scale_max|q_scale|scales|outer_scale_denominator)$|\.weight_(?:scale(?:_inv)?|global_scale|outer_scale_denominator)$/i },
  { role: 'meta', re: /(?:^|\.)(?:hqq_meta|q_meta)$/i },
]

const QUANT_WEIGHT_SUFFIX_RE = /\.(qweight|q_weight|W_q)$/

/**
 * Return the auxiliary quantization role for a tensor name, or `null` if it is not an aux tensor.
 * Quantized primary weights (`qweight`, `q_weight`, `W_q`) return `null`.
 */
export function classifyQuantAuxRole(name: string): QuantAuxRole | null {
  for (const rule of QUANT_AUX_RULES) {
    if (rule.re.test(name)) return rule.role
  }
  return null
}

export function isQuantAuxTensorName(name: string): boolean {
  return classifyQuantAuxRole(name) !== null
}

/**
 * If `name` is a packed quantization weight tensor (`*.qweight`, `*.q_weight`, `*.W_q`),
 * return its weight role and base layer path (e.g. `model.layers.0.self_attn.q_proj`).
 */
export function parseQuantWeightTensorName(name: string): { basePath: string; role: QuantWeightRole } | null {
  const m = QUANT_WEIGHT_SUFFIX_RE.exec(name)
  if (m) {
    return {
      basePath: name.slice(0, m.index),
      role: m[1] as QuantWeightRole,
    }
  }
  if (name.endsWith('.weight')) {
    return {
      basePath: name.slice(0, -'.weight'.length),
      role: 'primary',
    }
  }
  return null
}

/**
 * Strip auxiliary quantization suffixes to recover the owning module prefix.
 */
export function getQuantOwnerBasePath(name: string): string | null {
  if (/\.quant_state(?:\.[^.]+)?$/i.test(name)) {
    return name.replace(/\.weight\.quant_state(?:\.[^.]+)?$/i, '').replace(/\.quant_state(?:\.[^.]+)?$/i, '')
  }
  if (/\.weight_(scale(?:_inv)?|global_scale|amax|outer_scale_denominator)$/i.test(name)) {
    return name.replace(/\.weight_(scale(?:_inv)?|global_scale|amax|outer_scale_denominator)$/i, '')
  }
  const suffixes = [
    '.weight_scale_inv',
    '.weight_global_scale',
    '.weight_scale',
    '.scale_inv',
    '.weight_zero_point',
    '.weight_quantizer._amax',
    '.weight_amax',
    '.input_global_scale',
    '.input_scale',
    '.activation_scale',
    '.input_zero_point',
    '.input_quantizer._amax',
    '.input_amax',
    '.output_scale',
    '.output_zero_point',
    '.outer_scale_denominator',
    '.q_scale_max',
    '.q_scale',
    '.q_invperm',
    '.q_perm',
    '.q_groups',
    '.qzeros',
    '.g_idx',
    '.scales',
    '.zeros',
    '.zero_point',
    '.nested_absmax',
    '.nested_quant_map',
    '.nested_offset',
    '.absmax',
    '.quant_map',
    '.amax',
    '.meta',
    '.hqq_meta',
    '.q_meta',
  ]
  const low = name.toLowerCase()
  for (const sfx of suffixes) {
    if (low.endsWith(sfx)) {
      const stripped = name.slice(0, -sfx.length)
      return stripped.endsWith('.weight') ? stripped.slice(0, -'.weight'.length) : stripped
    }
  }
  return null
}

function parseWeightBlockSize(raw: unknown): [number, number] | null {
  if (Array.isArray(raw) && raw.length === 2) {
    const a = Number(raw[0])
    const b = Number(raw[1])
    if (Number.isSafeInteger(a) && Number.isSafeInteger(b) && a > 0 && b > 0) {
      return [a, b]
    }
  }
  return null
}

function parseCompressedTensorsGroups(qc: Record<string, any>): QuantizationConfigGroup[] {
  const cg = qc.config_groups
  if (!cg || typeof cg !== 'object' || Array.isArray(cg)) return []
  const out: QuantizationConfigGroup[] = []
  for (const [groupName, rawGroup] of Object.entries(cg as Record<string, any>)) {
    if (!rawGroup || typeof rawGroup !== 'object') continue
    const w = rawGroup.weights && typeof rawGroup.weights === 'object' ? rawGroup.weights : null
    const numBits = typeof w?.num_bits === 'number' ? w.num_bits : null
    const groupSize = typeof w?.group_size === 'number' ? w.group_size : null
    const strategy = typeof w?.strategy === 'string' ? w.strategy : null
    const targets = Array.isArray(rawGroup.targets)
      ? rawGroup.targets.map((t: unknown) => String(t))
      : undefined
    const typeStr = typeof w?.type === 'string' ? w.type : null
    const scheme =
      typeStr && numBits != null
        ? `${typeStr}${numBits}`
        : strategy ?? undefined
    out.push({
      name: groupName,
      scheme,
      numBits,
      groupSize,
      strategy,
      targets,
    })
  }
  return out
}

/**
 * Parse `config.json`'s `quantization_config` across BitsAndBytes, GPTQ, AWQ, EXL2, HQQ,
 * MXFP4/NVFP4, FP8 (including block-128x128), and `compressed-tensors` `config_groups`.
 */
export function inferQuantizationFromConfig(cfg: Record<string, any> | null | undefined): QuantizationInfo | null {
  const qc = cfg?.quantization_config
  if (!qc || typeof qc !== 'object') return null

  const rawMethod = String(qc.quant_method ?? qc.quantization_method ?? qc.format ?? '').toLowerCase()
  const isFp8 =
    rawMethod.includes('fp8') ||
    rawMethod.includes('e4m3') ||
    rawMethod.includes('e5m2') ||
    qc.fmt === 'e4m3' ||
    qc.fmt === 'e5m2'
  const weightBlockSize = parseWeightBlockSize(qc.weight_block_size ?? qc.block_size)
  const isHqq =
    rawMethod.includes('hqq') ||
    Boolean(qc.quant_config && typeof qc.quant_config === 'object' && qc.quant_config.weight_quant_params)
  const isExl2 = rawMethod.includes('exl2') || rawMethod.includes('exllamav2') || typeof qc.head_bits === 'number'

  let method = rawMethod || 'quantized'
  let subType: string | null = null
  let doubleQuant: boolean | null = null
  let descAct: boolean | null = null
  let sym: boolean | null = typeof qc.sym === 'boolean' ? qc.sym : null
  let configGroups: QuantizationConfigGroup[] | undefined

  if (qc.load_in_8bit) {
    method = 'bitsandbytes_8bit'
    subType = 'llm_int8'
  } else if (qc.load_in_4bit || qc.bnb_4bit_quant_type) {
    method = 'bitsandbytes_4bit'
    subType = typeof qc.bnb_4bit_quant_type === 'string' ? qc.bnb_4bit_quant_type.toLowerCase() : 'nf4'
    doubleQuant = typeof qc.bnb_4bit_use_double_quant === 'boolean' ? qc.bnb_4bit_use_double_quant : null
  } else if (rawMethod.includes('nvfp4')) {
    method = 'nvfp4'
    subType = 'e2m1_block16'
  } else if (rawMethod.includes('mxfp4')) {
    method = 'mxfp4'
    subType = 'e2m1_e8m0_block32'
  } else if (isFp8) {
    method = 'fp8'
    if (weightBlockSize) {
      subType = `block_${weightBlockSize[0]}x${weightBlockSize[1]}`
    } else if (qc.activation_scheme === 'dynamic') {
      subType = 'dynamic'
    } else if (qc.activation_scheme === 'static') {
      subType = 'static'
    }
  } else if (rawMethod.includes('awq')) {
    method = 'awq'
    subType = typeof qc.version === 'string' ? qc.version.toLowerCase() : null
    sym = typeof qc.zero_point === 'boolean' ? !qc.zero_point : sym
  } else if (rawMethod.includes('gptq')) {
    method = 'gptq'
    descAct = typeof qc.desc_act === 'boolean' ? qc.desc_act : null
    subType = typeof qc.checkpoint_format === 'string' ? qc.checkpoint_format.toLowerCase() : (qc.format ? String(qc.format).toLowerCase() : null)
  } else if (isExl2) {
    method = 'exl2'
    subType = 'variable_bpw'
  } else if (isHqq) {
    method = 'hqq'
    const wp = qc.quant_config?.weight_quant_params
    if (wp && typeof wp.axis === 'number') {
      subType = `axis_${wp.axis}`
    }
  } else if (rawMethod.includes('compressed-tensors') || rawMethod.includes('compressed_tensors')) {
    method = 'compressed_tensors'
    configGroups = parseCompressedTensorsGroups(qc)
    if (configGroups.length > 0 && configGroups[0].strategy) {
      subType = configGroups[0].strategy
    }
  }

  let bits: number | null = null
  if (typeof qc.bits === 'number') {
    bits = qc.bits
  } else if (typeof qc.bpw === 'number') {
    bits = qc.bpw
  } else if (isHqq && typeof qc.quant_config?.weight_quant_params?.nbits === 'number') {
    bits = qc.quant_config.weight_quant_params.nbits
  } else if (configGroups && configGroups.length > 0 && configGroups[0].numBits != null) {
    bits = configGroups[0].numBits
  } else if (qc.load_in_8bit || isFp8) {
    bits = 8
  } else if (qc.load_in_4bit || rawMethod.includes('4')) {
    bits = 4
  } else if (rawMethod.includes('8')) {
    bits = 8
  }

  let groupSize: number | null = null
  if (typeof qc.group_size === 'number') {
    groupSize = qc.group_size
  } else if (isHqq && typeof qc.quant_config?.weight_quant_params?.group_size === 'number') {
    groupSize = qc.quant_config.weight_quant_params.group_size
  } else if (configGroups && configGroups.length > 0 && configGroups[0].groupSize != null) {
    groupSize = configGroups[0].groupSize
  } else if (method === 'nvfp4') {
    groupSize = 16
  } else if (method === 'mxfp4') {
    groupSize = 32
  }

  return {
    method,
    bits,
    groupSize,
    ...(subType ? { subType } : {}),
    ...(doubleQuant !== null ? { doubleQuant } : {}),
    ...(descAct !== null ? { descAct } : {}),
    ...(sym !== null ? { sym } : {}),
    ...(weightBlockSize ? { weightBlockSize } : {}),
    ...(configGroups && configGroups.length > 0 ? { configGroups } : {}),
  }
}

export interface QuantizedLayerGroup {
  basePath: string
  scheme: string
  primaryWeight: TensorInfo | null
  auxTensors: TensorInfo[]
  auxRoles: Set<QuantAuxRole>
  logicalShape: number[] | null
  weightBlockSize: [number, number] | null
  groupSize: number | null
  bits: number | null
  weightBytes: number | null
  auxBytes: number | null
  effectiveBitsPerWeight: number | null
}

function inferGroupScheme(
  primary: TensorInfo | null,
  auxRoles: Set<QuantAuxRole>,
  auxTensors: TensorInfo[],
  configQuant: QuantizationInfo | null
): string {
  const auxNames = auxTensors.map(t => t.name.toLowerCase())
  const primaryName = primary?.name ?? ''
  const primaryDtype = (primary?.dtype ?? '').toUpperCase()

  if (primaryName.endsWith('.q_weight') || auxNames.some(n => n.endsWith('.q_invperm') || n.endsWith('.q_scale_max') || n.endsWith('.q_groups'))) {
    return 'exl2'
  }
  if (primaryName.endsWith('.W_q') || auxNames.some(n => n.endsWith('.hqq_meta') || n.endsWith('.q_meta') || n.endsWith('.meta'))) {
    return 'hqq'
  }
  if (auxRoles.has('quant_state') || auxRoles.has('absmax') || auxRoles.has('quant_map')) {
    return configQuant?.method === 'bitsandbytes_8bit' ? 'bitsandbytes_8bit' : 'bitsandbytes_4bit'
  }
  if (primaryName.endsWith('.qweight') || auxRoles.has('zero_point') || auxRoles.has('group_index')) {
    if (configQuant?.method === 'awq') return 'awq'
    if (configQuant?.method === 'gptq') return 'gptq'
    return auxRoles.has('group_index') ? 'gptq' : 'gptq_or_awq'
  }
  if (primaryDtype === 'U8' && auxTensors.some(t => t.name.endsWith('_scale'))) {
    const scale = auxTensors.find(t => t.name.endsWith('_scale'))
    const sd = (scale?.dtype ?? '').toUpperCase()
    if (sd === 'F8_E8M0' || sd === 'E8M0') return 'mxfp4'
    return 'nvfp4'
  }
  if (primaryDtype === 'MXFP4' || (primaryDtype === 'U8' && auxTensors.some(t => (t.dtype ?? '').toUpperCase() === 'F8_E8M0' || (t.dtype ?? '').toUpperCase() === 'E8M0'))) {
    return 'mxfp4'
  }
  if (primaryDtype.startsWith('F8_E4M3') || primaryDtype.startsWith('F8_E5M2')) {
    return 'fp8'
  }
  if (/^Q[2-8]_|^IQ[1-4]_|^TQ[12]_/.test(primaryDtype)) {
    return 'ggml'
  }
  if (configQuant && auxTensors.length > 0) {
    return configQuant.method
  }
  if (auxTensors.some(t => t.name.endsWith('.weight_scale_inv') || t.name.endsWith('.weight_scale'))) {
    return configQuant?.method ?? 'fp8'
  }
  return configQuant?.method ?? 'quantized'
}

/**
 * Group primary weight tensors (`weight`, `qweight`, `q_weight`, `W_q`) together with their
 * companion quantization auxiliary tensors (scales, zeros, g_idx, absmax, quant_map, quant_state, etc.).
 */
export function groupQuantizedTensors(
  tensors: TensorInfo[],
  rawConfig?: Record<string, any> | null
): QuantizedLayerGroup[] {
  const configQuant = inferQuantizationFromConfig(rawConfig)
  const buckets = new Map<string, { primary: TensorInfo | null; aux: TensorInfo[]; roles: Set<QuantAuxRole> }>()

  const getBucket = (basePath: string) => {
    let b = buckets.get(basePath)
    if (!b) {
      b = { primary: null, aux: [], roles: new Set() }
      buckets.set(basePath, b)
    }
    return b
  }

  for (const t of tensors) {
    const auxRole = classifyQuantAuxRole(t.name)
    if (auxRole) {
      const owner = getQuantOwnerBasePath(t.name)
      if (!owner) continue
      const bucket = getBucket(owner)
      bucket.aux.push(t)
      bucket.roles.add(auxRole)
      continue
    }
    // HQQ stores metadata at `<layer>.meta` beside `<layer>.W_q`
    if (t.name.endsWith('.meta')) {
      const owner = t.name.slice(0, -'.meta'.length)
      if (tensors.some(other => other.name === `${owner}.W_q`)) {
        const bucket = getBucket(owner)
        bucket.aux.push(t)
        bucket.roles.add('meta')
        continue
      }
    }
    const weightParsed = parseQuantWeightTensorName(t.name)
    if (weightParsed) {
      const bucket = getBucket(weightParsed.basePath)
      // Prefer explicit quantized weight tensor over plain `.weight` if both somehow exist
      if (!bucket.primary || weightParsed.role !== 'primary') {
        bucket.primary = t
      }
    }
  }

  const out: QuantizedLayerGroup[] = []
  for (const [basePath, bucket] of buckets.entries()) {
    const primary = bucket.primary
    const primaryDtype = (primary?.dtype ?? '').toUpperCase()
    const isGgmlWeight = /^Q[2-8]_|^IQ[1-4]_|^TQ[12]_/.test(primaryDtype) || primaryDtype === 'MXFP4'
    const isFp8Weight = primaryDtype.startsWith('F8_E4M3') || primaryDtype.startsWith('F8_E5M2')
    const isPackedWeight = primary ? (primary.name.endsWith('.qweight') || primary.name.endsWith('.q_weight') || primary.name.endsWith('.W_q')) : false
    if (bucket.aux.length === 0 && !isPackedWeight && !isGgmlWeight && !isFp8Weight) {
      continue
    }
    const scheme = inferGroupScheme(primary, bucket.roles, bucket.aux, configQuant)
    out.push({
      basePath,
      scheme,
      primaryWeight: primary,
      auxTensors: bucket.aux,
      auxRoles: bucket.roles,
      logicalShape: null,
      weightBlockSize: null,
      groupSize: configQuant?.groupSize ?? null,
      bits: configQuant?.bits ?? null,
      weightBytes: primary?.bytes ?? null,
      auxBytes: null,
      effectiveBitsPerWeight: null,
    })
  }

  return out.sort((a, b) => (a.basePath < b.basePath ? -1 : a.basePath > b.basePath ? 1 : 0))
}

/**
 * Detect dominant quantization metadata from tensor inventory alone (fallback when config.json omits `quantization_config`).
 */
export function detectQuantizationFromTensors(
  tensors: TensorInfo[],
  rawConfig?: Record<string, any> | null
): QuantizationInfo | null {
  const groups = groupQuantizedTensors(tensors, rawConfig)
  if (groups.length === 0) return null
  const counts = new Map<string, number>()
  for (const g of groups) {
    counts.set(g.scheme, (counts.get(g.scheme) ?? 0) + 1)
  }
  let topScheme = groups[0].scheme
  let topCount = 0
  for (const [scheme, count] of counts.entries()) {
    if (count > topCount) {
      topScheme = scheme
      topCount = count
    }
  }
  const bits =
    topScheme === 'fp8'
      ? 8
      : topScheme === 'bitsandbytes_8bit'
        ? 8
        : topScheme === 'bitsandbytes_4bit' || topScheme === 'nvfp4' || topScheme === 'mxfp4' || topScheme === 'gptq' || topScheme === 'awq'
          ? 4
          : null
  const groupSize = topScheme === 'nvfp4' ? 16 : topScheme === 'mxfp4' ? 32 : null
  const sampleFp8 = groups.find(g => g.scheme === 'fp8')
  const hasBlock128 = Boolean(
    sampleFp8?.primaryWeight?.shape?.length === 2 &&
    sampleFp8.auxTensors.some(t => t.name.endsWith('.weight_scale_inv') && t.shape?.length === 2)
  )
  return {
    method: topScheme,
    bits,
    groupSize,
    ...(hasBlock128 ? { subType: 'block_128x128', weightBlockSize: [128, 128] } : {}),
    detectedFrom: 'tensors',
  }
}
