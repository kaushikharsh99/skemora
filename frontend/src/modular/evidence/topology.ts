/**
 * Deterministic BlockScheduleIR Cycle Detector & Fused Shape Algebra (`src/modular/evidence/topology.ts`).
 *
 * Extracts physical layer structure, heterogeneous schedules (uniform, staged warmup, periodic cycles,
 * multi-component containers), and verified shapes from SafeTensors + config.json scalars without
 * ever overwriting config.json runtime scalars with hardcoded guesses.
 */
import { isQuantAuxTensorName } from '../../engine/quantization/schemes'
import type {
  BlockScheduleIR,
  BlockSchedulePattern,
  BlockVariantCluster,
  ProvenanceTag,
  SafeTensorsSourceKind,
  ShapeAlgebraMetrics,
  TensorEntry,
  TensorShapeMeta,
} from './types'

const DEFAULT_LAYER_KEY_RE =
  /^((?:[a-z0-9_]+\.)*?(?:layers|h|block|blocks|encoder\.layer|decoder\.layer|transformer_blocks|single_transformer_blocks|double_blocks|single_blocks|joint_blocks|down_blocks|up_blocks|stages))\.(\d+)\.(.+)$/i

const QUANT_SCALE_KEY_RE = (name: string) => isQuantAuxTensorName(name)

function numelOf(shape?: number[]): number | null {
  if (!shape || shape.length === 0) return null
  let total = 1
  for (const d of shape) {
    if (!Number.isFinite(d) || d <= 0) return null
    total *= d
  }
  return total
}

function normalizeFingerprintKey(relKey: string): string {
  return relKey
    .replace(/\.experts\.(\d+)\./g, '.experts.*.')
    .replace(/\.layer\.(\d+)\./g, '.layer.*.')
    .replace(/\.resnets\.(\d+)\./g, '.resnets.*.')
    .replace(/\.attentions\.(\d+)\./g, '.attentions.*.')
}

function formatIndexRanges(indices: number[]): string {
  if (indices.length === 0) return ''
  const sorted = [...indices].sort((a, b) => a - b)
  const ranges: string[] = []
  let start = sorted[0]
  let prev = sorted[0]
  for (let i = 1; i < sorted.length; i++) {
    if (sorted[i] === prev + 1) {
      prev = sorted[i]
    } else {
      ranges.push(start === prev ? `${start}` : `${start}-${prev}`)
      start = prev = sorted[i]
    }
  }
  ranges.push(start === prev ? `${start}` : `${start}-${prev}`)
  return ranges.join(', ')
}

function inferClusterLabel(relKeys: string[], indices: number[]): string {
  const joined = relKeys.join(' ').toLowerCase()
  const mixer = joined.includes('linear_attn')
    ? 'Gated DeltaNet / Linear Attn'
    : joined.includes('kv_a_proj_with_mqa')
      ? 'MLA Attention'
      : joined.includes('mixer.') || joined.includes('ssm')
        ? 'SSM / Mamba Mixer'
        : joined.includes('q_norm')
          ? 'Attention + QK-Norm'
          : joined.includes('self_attn') || joined.includes('q_proj') || joined.includes('qkv')
            ? 'Self-Attention'
            : 'Backbone Block'

  const ffn = joined.includes('shared_expert')
    ? 'Shared+Routed MoE'
    : joined.includes('experts.') || joined.includes('block_sparse_moe')
      ? 'Sparse MoE'
      : joined.includes('gate_proj') || joined.includes('gate_up_proj')
        ? 'Dense SwiGLU'
        : joined.includes('fc1')
          ? 'Dense MLP'
          : ''

  const tag = ffn ? `${mixer} + ${ffn}` : mixer
  const rangeStr = formatIndexRanges(indices)
  return rangeStr ? `${tag} (Layers ${rangeStr})` : tag
}

function matchLayerKey(
  key: string,
  customMatchers: RegExp[]
): { prefix: string; layerIndex: number; relativeKey: string } | null {
  if (/(?:^|\.)(?:quantizer|rvq|vq)\.layers\.\d+\./i.test(key)) {
    return null
  }
  for (const re of customMatchers) {
    const m = re.exec(key)
    if (m) {
      const idx = Number(m[1] ?? m[2])
      if (Number.isFinite(idx)) {
        const marker = `.${idx}.`
        const pos = key.indexOf(marker)
        if (pos > 0) {
          const prefix = key.slice(0, pos)
          const rel = key.slice(pos + marker.length)
          if (prefix && rel) return { prefix, layerIndex: idx, relativeKey: rel }
        }
      }
    }
  }
  const def = DEFAULT_LAYER_KEY_RE.exec(key)
  if (!def) return null
  return {
    prefix: def[1],
    layerIndex: Number(def[2]),
    relativeKey: def[3],
  }
}

function detectPeriodicCycle(variantMap: number[]): number | undefined {
  if (variantMap.length < 4 || new Set(variantMap).size < 2) return undefined
  for (let period = 2; period <= Math.min(8, Math.floor(variantMap.length / 2)); period++) {
    let matches = true
    for (let i = 0; i < variantMap.length; i++) {
      if (variantMap[i] !== variantMap[i % period]) {
        matches = false
        break
      }
    }
    if (matches) return period
  }
  return undefined
}

export function parseBlockSchedule(
  weightMap: Record<string, string>,
  tensorMeta: Record<string, TensorShapeMeta> = {},
  source: SafeTensorsSourceKind = 'index_json',
  customLayerPrefixPatterns: string[] = []
): BlockScheduleIR {
  const customMatchers = customLayerPrefixPatterns.map(p => new RegExp(p))
  const allTensors: TensorEntry[] = []
  const globalTensors: TensorEntry[] = []
  const layerTensorsByIndex: Record<number, TensorEntry[]> = {}
  const layerTensorsByTower = new Map<string, { prefix: string; layerIndex: number; recs: TensorEntry[] }>()
  const prefixSet = new Set<string>()
  const quantizedScaleKeys: string[] = []

  const entries = Object.entries(weightMap).sort(([a], [b]) => a.localeCompare(b))
  for (const k of Object.keys(tensorMeta)) {
    if (!(k in weightMap) && QUANT_SCALE_KEY_RE(k)) quantizedScaleKeys.push(k)
  }
  for (const [key, shard] of entries) {
    const meta = tensorMeta[key]
    if (QUANT_SCALE_KEY_RE(key)) quantizedScaleKeys.push(key)

    const matched = matchLayerKey(key, customMatchers)
    if (matched && Number.isSafeInteger(matched.layerIndex) && matched.layerIndex >= 0) {
      prefixSet.add(matched.prefix)
      const rec: TensorEntry = {
        key,
        relativeKey: matched.relativeKey,
        shard,
        shape: meta?.shape,
        dtype: meta?.dtype,
        numel: numelOf(meta?.shape),
        layerIndex: matched.layerIndex,
      }
      allTensors.push(rec)
      if (!layerTensorsByIndex[matched.layerIndex]) layerTensorsByIndex[matched.layerIndex] = []
      layerTensorsByIndex[matched.layerIndex].push(rec)
      const towerKey = `${matched.prefix}::${matched.layerIndex}`
      let towerBucket = layerTensorsByTower.get(towerKey)
      if (!towerBucket) {
        towerBucket = { prefix: matched.prefix, layerIndex: matched.layerIndex, recs: [] }
        layerTensorsByTower.set(towerKey, towerBucket)
      }
      towerBucket.recs.push(rec)
    } else {
      const rec: TensorEntry = {
        key,
        relativeKey: key,
        shard,
        shape: meta?.shape,
        dtype: meta?.dtype,
        numel: numelOf(meta?.shape),
      }
      allTensors.push(rec)
      globalTensors.push(rec)
    }
  }

  const layerIndices = Object.keys(layerTensorsByIndex)
    .map(Number)
    .filter(n => Number.isSafeInteger(n) && n >= 0)
    .sort((a, b) => a - b)
  const hasMultiplePrefixes = prefixSet.size > 1
  const hasIndexGap =
    layerIndices.length > 0 &&
    (layerIndices[0] !== 0 || layerIndices.some((idx, pos) => pos > 0 && idx !== layerIndices[pos - 1] + 1))
  const layerCount = layerIndices.length > 0 ? Math.max(...layerIndices) + 1 : 0

  const groupByFp = new Map<string, BlockVariantCluster>()
  // Default unpopulated slots to -1 so missing indices never masquerade as variant 0.
  const variantMap: number[] = Array.from({ length: layerCount }, () => -1)

  const sortedTowers = Array.from(layerTensorsByTower.values()).sort(
    (a, b) => a.prefix.localeCompare(b.prefix) || a.layerIndex - b.layerIndex
  )
  for (const { prefix, layerIndex, recs } of sortedTowers) {
    const uniqueNorm = Array.from(new Set(recs.map(r => normalizeFingerprintKey(r.relativeKey)))).sort()
    const fp = `${prefix}::${uniqueNorm.join('|')}`

    let cluster = groupByFp.get(fp)
    if (!cluster) {
      const relKeys = Array.from(new Set(recs.map(r => r.relativeKey))).sort()
      cluster = {
        variantId: groupByFp.size,
        fingerprint: fp,
        layerIndices: [],
        samplePrefix: prefix,
        relativeKeys: relKeys,
        inferredLabel: '',
      }
      groupByFp.set(fp, cluster)
    }
    cluster.layerIndices.push(layerIndex)
    if (!hasMultiplePrefixes && layerIndex >= 0 && layerIndex < variantMap.length) {
      variantMap[layerIndex] = cluster.variantId
    }
  }

  const variants = Array.from(groupByFp.values())
  for (const v of variants) {
    v.inferredLabel = inferClusterLabel(v.relativeKeys, v.layerIndices)
  }

  // Count dense prefix layers before first sparse/heterogeneous variant (only when contiguous single tower)
  let densePrefixCount = 0
  if (!hasMultiplePrefixes && !hasIndexGap && variants.length > 1) {
    const isDenseCluster = (v: BlockVariantCluster) =>
      !v.relativeKeys.some(k => /(?:experts\.|block_sparse_moe)/i.test(k))
    for (let i = 0; i < variantMap.length; i++) {
      const vid = variantMap[i]
      if (vid < 0) break
      const cluster = variants[vid]
      if (cluster && isDenseCluster(cluster)) densePrefixCount++
      else break
    }
  }

  const cyclePeriod = !hasMultiplePrefixes && !hasIndexGap ? detectPeriodicCycle(variantMap) : undefined
  let pattern: BlockSchedulePattern = 'uniform'
  if (source === 'declarative_classical') {
    pattern = 'declarative_classical'
  } else if (source === 'multi_component_index' || hasMultiplePrefixes) {
    pattern = 'multi_component'
  } else if (cyclePeriod) {
    pattern = 'periodic_cycle'
  } else if (variants.length > 1) {
    pattern = 'staged_warmup'
  }

  return {
    pattern,
    layerCount,
    variantMap,
    variants,
    globalTensors,
    layerTensorsByIndex,
    allTensors,
    quantizedScaleKeys,
    layerPrefixes: Array.from(prefixSet),
    ...(cyclePeriod ? { cyclePeriod } : {}),
    densePrefixCount,
  }
}

function numVal(obj: Record<string, any> | null | undefined, ...keys: string[]): number | undefined {
  if (!obj) return undefined
  for (const k of keys) {
    const v = obj[k]
    if (typeof v === 'number' && Number.isFinite(v) && v > 0) return v
  }
  return undefined
}

function inferStandardHeadDim(hiddenSize: number, kvProjDim: number): number | undefined {
  for (const cand of [128, 64, 96, 256, 80, 48, 32]) {
    if (hiddenSize % cand === 0 && kvProjDim % cand === 0) return cand
  }
  const minVal = Math.min(hiddenSize, kvProjDim)
  for (let d = Math.min(256, minVal); d >= 16; d -= 8) {
    if (hiddenSize % d === 0 && kvProjDim % d === 0) return d
  }
  return undefined
}

export function computeShapeAlgebra(input: {
  rawConfig: Record<string, any> | null
  subConfigs: Record<string, Record<string, any>>
  schedule: BlockScheduleIR
  tensorMeta: Record<string, TensorShapeMeta>
}): ShapeAlgebraMetrics {
  const { rawConfig, subConfigs, schedule, tensorMeta } = input
  const textCfg = rawConfig?.text_config ?? rawConfig?.llm_config ?? subConfigs.transformer ?? rawConfig ?? {}

  const findShape = (re: RegExp, excludeVision = true, excludeExperts = false): number[] | undefined => {
    for (const [k, v] of Object.entries(tensorMeta)) {
      if (excludeVision && /^(?:visual|vision_model|vision_tower|model\.visual|audio_tower)\./i.test(k)) {
        continue
      }
      if (excludeExperts && /\.(?:experts|routed_experts|shared_experts?)\b/i.test(k)) {
        continue
      }
      if (v.shape?.length && re.test(k)) return v.shape
    }
    return undefined
  }

  const embedShape = findShape(/(?:^|\.)(?:embed_tokens|word_embeddings|wte|tok_embeddings|shared)(?:\.weight)?$/i, false)
  const qShape = findShape(/(?:^|\.)(?:(?:self_attn|attn|attention)\.(?:q_proj|wq)|SelfAttention\.q)(?:\.weight)?$/i)
  const kShape = findShape(/(?:^|\.)(?:(?:self_attn|attn|attention)\.(?:k_proj|wk)|SelfAttention\.k)(?:\.weight)?$/i)
  const qkvFusedShape = findShape(
    /(?:^|\.)(?:(?:self_attn|attn|attention)\.(?:qkv_proj|wqkv|qkv|W_pack|query_key_value)|wqkv|c_attn)(?:\.weight)?$/i,
  )
  const oProjShape = findShape(
    /(?:^|\.)(?:(?:self_attn|attn|attention)\.(?:o_proj|wo|out_proj|dense)|c_proj)(?:\.weight)?$/i,
  )
  const qNormShape = findShape(/(?:^|\.)(?:q_norm|q_layernorm)(?:\.weight)?$/i)
  // Scope norm matching strictly to layer-level norms or top-level final norm — never head-dim norms like linear_attn.norm.weight
  const norm1DShape = findShape(
    /(?:(?:^|\.)(?:input_layernorm|post_attention_layernorm|ln_1|ln_2|self_attn_layer_norm|final_layer_norm|ln_f)|^(?:(?:model|language_model\.model|transformer)\.)?(?:norm|rms_norm))(?:\.weight)?$/i,
  )
  const gateShape = findShape(
    /(?:^|\.)(?:(?:mlp|ffn|feed_forward)\.(?:gate_proj|w1)|DenseReluDense\.wi(?:_0)?)(?:\.weight)?$/i,
    true,
    true,
  )
  const gateUpFusedShape = findShape(
    /(?:^|\.)(?:(?:mlp|ffn|feed_forward)\.(?:gate_up_proj|w13|w_gate_up|fc_in|gate_up)|w13|gate_up_proj)(?:\.weight)?$/i,
    true,
    true,
  )
  const downShape = findShape(
    /(?:^|\.)(?:(?:mlp|ffn|feed_forward)\.(?:down_proj|w2|fc2|fc_out)|w2|down_proj)(?:\.weight)?$/i,
    true,
    true,
  )
  const moeGateShape = findShape(/(?:^|\.)(?:experts|routed_experts)\.\d+\.(?:gate_proj|w1)(?:\.weight)?$/i)
  const stackedExpertGateUpShape = findShape(/(?:^|\.)(?:experts|routed_experts)\.(?:gate_up_proj|w13)(?:\.weight)?$/i)
  const stackedExpertGateShape = findShape(/(?:^|\.)(?:experts|routed_experts)\.(?:gate_proj|w1)(?:\.weight)?$/i)
  const stackedExpertDownShape = findShape(/(?:^|\.)(?:experts|routed_experts)\.(?:down_proj|w2)(?:\.weight)?$/i)
  const stackedExpertBareShape = findShape(/(?:^|\.)(?:experts|routed_experts)(?:\.weight)?$/i)
  const stackedExpertShape =
    stackedExpertGateUpShape ?? stackedExpertGateShape ?? stackedExpertDownShape ?? stackedExpertBareShape
  const sharedGateShape = findShape(/(?:^|\.)shared_experts?\.(?:gate_proj|w1)(?:\.weight)?$/i)
  const kvAShape = findShape(/(?:^|\.)(?:kv_a_proj_with_mqa|kv_a_proj|wkv_a)(?:\.weight)?$/i)
  const qAShape = findShape(/(?:^|\.)(?:q_a_proj|wq_a)(?:\.weight)?$/i)

  const cfgHidden = numVal(textCfg, 'hidden_size', 'd_model', 'n_embd')
  const anyLayer2DInDim = Object.entries(tensorMeta).find(
    ([k, v]) =>
      !/^(?:visual|vision_model|vision_tower|model\.visual|audio_tower)\./i.test(k) &&
      /(?:attn|attention|mlp|ffn|linear|mixer)/i.test(k) &&
      !/lora_[ab]|lora_down|lora_up|ia3_/i.test(k) &&
      v.shape?.length === 2 &&
      v.shape[1] >= 128 &&
      v.shape[0] >= 128 &&
      Math.max(v.shape[0], v.shape[1]) >= 256,
  )?.[1]?.shape[1]
  // For 3D stacked experts: gate/gate_up are [E, out, D], while down_proj is [E, D, d_ff]
  const stackedExpertHidden =
    stackedExpertGateUpShape?.length === 3
      ? stackedExpertGateUpShape[2]
      : stackedExpertGateShape?.length === 3
        ? stackedExpertGateShape[2]
        : stackedExpertDownShape?.length === 3
          ? stackedExpertDownShape[1]
          : stackedExpertBareShape?.length === 3
            ? stackedExpertBareShape[2]
            : undefined
  const stEmbedHidden = embedShape && embedShape.length >= 2 ? embedShape[1] : undefined
  const stHiddenFromLayers =
    stEmbedHidden ??
    (norm1DShape && norm1DShape.length === 1 && norm1DShape[0] >= 64 ? norm1DShape[0] : undefined) ??
    (oProjShape && oProjShape.length === 2 ? oProjShape[0] : undefined) ??
    (downShape && downShape.length === 2 ? downShape[0] : undefined) ??
    (qkvFusedShape && qkvFusedShape.length === 2 ? qkvFusedShape[1] : undefined) ??
    (gateUpFusedShape && gateUpFusedShape.length === 2 ? gateUpFusedShape[1] : undefined) ??
    stackedExpertHidden ??
    anyLayer2DInDim
  // Prefer config.json hidden_size unless absent or explicitly overridden by verified embed_tokens.
  const resolvedHiddenSize = stEmbedHidden ?? cfgHidden ?? stHiddenFromLayers
  const resolvedHiddenProv: ProvenanceTag | undefined = stEmbedHidden
    ? 'verified_safetensors'
    : cfgHidden
      ? 'config_json'
      : stHiddenFromLayers
        ? 'verified_safetensors'
        : undefined

  const cfgVocab = numVal(textCfg, 'vocab_size')
  const stVocab = embedShape && embedShape.length >= 2 ? embedShape[0] : undefined
  const vocabSize = stVocab ?? cfgVocab
  const vocabProvenance: ProvenanceTag | undefined = stVocab
    ? 'verified_safetensors'
    : cfgVocab
      ? 'config_json'
      : undefined

  const cfgLayers = numVal(textCfg, 'num_hidden_layers', 'num_layers', 'n_layer')
  const numLayers = schedule.layerCount > 0 ? schedule.layerCount : cfgLayers ?? 0
  const numLayersProvenance: ProvenanceTag =
    schedule.layerCount > 0 ? 'verified_safetensors' : cfgLayers ? 'config_json' : 'inferred'

  const cfgHeads = numVal(textCfg, 'num_attention_heads', 'num_heads', 'n_head')
  const cfgKvHeads = numVal(textCfg, 'num_key_value_heads', 'num_kv_heads')
  const cfgHeadDim = numVal(textCfg, 'head_dim', 'd_kv')
  const stHeadDim = qNormShape && qNormShape.length === 1 ? qNormShape[0] : undefined

  // Fused QKV geometry algebra ([Q + 2*KV, D] solved with config head counts/head_dim first)
  let fusedQDim: number | undefined
  let fusedKvDim: number | undefined
  if (qkvFusedShape && qkvFusedShape.length === 2 && resolvedHiddenSize) {
    const [r, c] = qkvFusedShape
    const outRows = c === resolvedHiddenSize ? r : r === resolvedHiddenSize ? c : r
    const knownHeadDim = cfgHeadDim ?? stHeadDim ?? (cfgHeads && resolvedHiddenSize ? Math.round(resolvedHiddenSize / cfgHeads) : undefined)
    if (cfgHeads && knownHeadDim && cfgHeads * knownHeadDim < outRows) {
      const qCand = cfgHeads * knownHeadDim
      const kvRem = outRows - qCand
      if (kvRem > 0 && kvRem % 2 === 0) {
        fusedQDim = qCand
        fusedKvDim = kvRem / 2
      }
    } else if (cfgHeads && cfgKvHeads && knownHeadDim && (cfgHeads + 2 * cfgKvHeads) * knownHeadDim === outRows) {
      fusedQDim = cfgHeads * knownHeadDim
      fusedKvDim = cfgKvHeads * knownHeadDim
    } else if (outRows === 3 * resolvedHiddenSize) {
      fusedQDim = resolvedHiddenSize
      fusedKvDim = resolvedHiddenSize
    } else if (outRows > resolvedHiddenSize && outRows < 3 * resolvedHiddenSize) {
      const kvTotal = outRows - resolvedHiddenSize
      if (kvTotal > 0 && kvTotal % 2 === 0) {
        fusedQDim = resolvedHiddenSize
        fusedKvDim = kvTotal / 2
      }
    }
  }
  const inferredQkvHeadDim =
    !cfgHeadDim && !stHeadDim && !cfgHeads && resolvedHiddenSize && fusedKvDim
      ? inferStandardHeadDim(resolvedHiddenSize, fusedKvDim)
      : undefined
  const headDim =
    cfgHeadDim ??
    stHeadDim ??
    inferredQkvHeadDim ??
    (resolvedHiddenSize && cfgHeads ? Math.round(resolvedHiddenSize / cfgHeads) : undefined)
  const headDimProvenance: ProvenanceTag | undefined = cfgHeadDim
    ? 'config_json'
    : stHeadDim
      ? 'verified_safetensors'
      : headDim
        ? 'inferred'
        : undefined

  const rawQDim = qShape?.[0] ?? fusedQDim
  const rawKDim = kShape?.[0] ?? fusedKvDim
  const stHeads = rawQDim && headDim ? Math.round(rawQDim / headDim) : undefined
  const numAttentionHeads = cfgHeads ?? stHeads
  const headsProvenance: ProvenanceTag | undefined = cfgHeads
    ? 'config_json'
    : stHeads
      ? 'verified_safetensors'
      : undefined

  const stKvHeads = rawKDim && headDim ? Math.round(rawKDim / headDim) : undefined
  const numKvHeads = cfgKvHeads ?? stKvHeads ?? numAttentionHeads
  const kvHeadsProvenance: ProvenanceTag | undefined = cfgKvHeads
    ? 'config_json'
    : stKvHeads
      ? 'verified_safetensors'
      : numKvHeads
        ? 'inferred'
        : undefined

  // Fused Gated MLP geometry algebra ([2 * d_ff, D] + [D, d_ff] -> SwiGLU/GeGLU)
  const cfgInter = numVal(textCfg, 'intermediate_size', 'd_ff', 'n_inner')
  const downInDim =
    downShape && downShape.length === 2
      ? downShape[0] === resolvedHiddenSize
        ? downShape[1]
        : downShape[0]
      : undefined
  const gateUpOutDim =
    gateUpFusedShape && gateUpFusedShape.length === 2
      ? gateUpFusedShape[1] === resolvedHiddenSize
        ? gateUpFusedShape[0]
        : gateUpFusedShape[1]
      : undefined
  const isFusedGatedMlp = Boolean(
    gateUpOutDim &&
      ((downInDim && gateUpOutDim === 2 * downInDim) || (!downInDim && gateUpOutDim % 2 === 0)),
  )
  const stInter =
    gateShape?.[0] ??
    downInDim ??
    (gateUpOutDim ? Math.round(gateUpOutDim / 2) : undefined)
  const intermediateSize = stInter ?? cfgInter
  const intermediateProvenance: ProvenanceTag | undefined = stInter
    ? 'verified_safetensors'
    : cfgInter
      ? 'config_json'
      : undefined
  const mlpGated = Boolean(gateShape || isFusedGatedMlp)
  const mlpExpansionRatio =
    intermediateSize && resolvedHiddenSize && resolvedHiddenSize > 0
      ? Number((intermediateSize / resolvedHiddenSize).toFixed(2))
      : undefined

  // Physical expert counting from weight_map keys OR stacked 3D expert tensors [E, d_ff, D]
  let maxExpertIdx = -1
  let hasSharedExpert = false
  let hasLmHead = false
  let hasEmbed = false
  let hasQkNorm = Boolean(qNormShape)
  let hasAttnBias = false

  for (const t of schedule.allTensors) {
    const expM = /\.(?:experts|routed_experts)\.(\d+)\./.exec(t.key)
    if (expM) {
      const idx = Number(expM[1])
      if (idx > maxExpertIdx) maxExpertIdx = idx
    }
    if (/shared_expert/i.test(t.key)) hasSharedExpert = true
    if (
      /(?:^|\.)(?:lm_head|output)(?:\.weight)?$/i.test(t.key) &&
      !/(?:^|\.)(?:encoder|decoder)\.layers?\.\d+\./i.test(t.key)
    ) {
      hasLmHead = true
    }
    if (/(?:^|\.)(?:embed_tokens|word_embeddings|wte|tok_embeddings|shared)(?:\.weight)?$/i.test(t.key)) {
      hasEmbed = true
    }
    if (/(?:q_norm|k_norm|q_layernorm|k_layernorm)(?:\.weight)?$/i.test(t.key)) hasQkNorm = true
    if (/(?:self_attn\.(?:q_proj|k_proj|v_proj)|c_attn)\.bias$/i.test(t.key)) hasAttnBias = true
  }

  const stackedExpertsCount =
    stackedExpertShape && stackedExpertShape.length === 3 && stackedExpertShape[0] >= 2
      ? stackedExpertShape[0]
      : undefined
  const routedExperts =
    maxExpertIdx >= 0
      ? maxExpertIdx + 1
      : stackedExpertsCount ??
        numVal(textCfg, 'n_routed_experts', 'num_local_experts', 'num_experts')
  const cfgTopK = numVal(textCfg, 'num_experts_per_tok', 'top_k', 'moe_k')
  const topK = cfgTopK ?? (routedExperts ? (routedExperts >= 128 ? 8 : routedExperts >= 32 ? 4 : 2) : undefined)
  const topKProvenance: ProvenanceTag | undefined = cfgTopK ? 'config_json' : topK ? 'inferred' : undefined

  // Name-agnostic low-rank latent bottleneck (MLA) detection — strictly exclude LoRA/IA3 adapters
  let agnosticKvLora: number | undefined
  if (!kvAShape && !qShape && !qkvFusedShape && resolvedHiddenSize) {
    const attnMetas = Object.entries(tensorMeta).filter(
      ([k, v]) =>
        !/^(?:visual|vision_model|vision_tower|model\.visual|audio_tower)\./i.test(k) &&
        /(?:attn|attention)/i.test(k) &&
        !/\.(?:k_proj|v_proj|q_proj|o_proj)\b/i.test(k) &&
        !/(?:lora_[ab]|lora_down|lora_up|lora_magnitude_vector|adapter|ia3_)/i.test(k) &&
        v.shape?.length === 2,
    )
    for (const [, downMeta] of attnMetas) {
      const [r, c] = downMeta.shape
      if (c === resolvedHiddenSize && r >= 64 && r <= resolvedHiddenSize * 0.45) {
        const pairedUp = attnMetas.some(([, upMeta]) => {
          const [ur, uc] = upMeta.shape
          return (uc === r || (r > 64 && uc === r - 64)) && ur >= resolvedHiddenSize * 0.5
        })
        if (pairedUp) {
          agnosticKvLora = r
          break
        }
      }
    }
  }

  const qkNopeHeadDim = numVal(textCfg, 'qk_nope_head_dim')
  const qkRopeHeadDim = numVal(textCfg, 'qk_rope_head_dim')
  const kvLoraRank =
    numVal(textCfg, 'kv_lora_rank') ??
    (kvAShape && qkRopeHeadDim && kvAShape[0] > qkRopeHeadDim
      ? kvAShape[0] - qkRopeHeadDim
      : kvAShape
        ? Math.max(1, kvAShape[0] - 64)
        : agnosticKvLora)
  const qLoraRank = numVal(textCfg, 'q_lora_rank') ?? qAShape?.[0]
  const inferredMla = Boolean(kvLoraRank && kvLoraRank > 0)
  const mlaCompressionRatioPct =
    inferredMla && kvLoraRank && resolvedHiddenSize
      ? Math.max(1, Math.min(99, Math.round((1 - kvLoraRank / (2 * resolvedHiddenSize)) * 100)))
      : undefined

  let inferredAttentionKind: 'MHA' | 'GQA' | 'MQA' | 'MLA' | undefined
  if (inferredMla) inferredAttentionKind = 'MLA'
  else if (numAttentionHeads && numKvHeads) {
    if (numKvHeads === 1) inferredAttentionKind = 'MQA'
    else if (numKvHeads < numAttentionHeads) inferredAttentionKind = 'GQA'
    else inferredAttentionKind = 'MHA'
  }
  const kvRatio =
    numAttentionHeads && numKvHeads ? `${numAttentionHeads}:${numKvHeads}` : undefined
  const kvCacheSavingsPct =
    numAttentionHeads && numKvHeads && numKvHeads < numAttentionHeads
      ? Math.round((1 - numKvHeads / numAttentionHeads) * 100)
      : numAttentionHeads && numKvHeads
        ? 0
        : undefined

  let totalVerifiedParams: number | null = null
  for (const t of schedule.allTensors) {
    if (QUANT_SCALE_KEY_RE(t.key)) continue
    if (t.numel && t.numel > 0) {
      totalVerifiedParams = (totalVerifiedParams ?? 0) + t.numel
    }
  }

  const tiedEmbeddings =
    typeof textCfg?.tie_word_embeddings === 'boolean'
      ? textCfg.tie_word_embeddings
      : hasEmbed && schedule.allTensors.length > 0 && !hasLmHead

  // 3D stacked experts: gate_up_proj/w13 is [E, 2*d_ff, D], gate/w1 is [E, d_ff, D], down/w2 is [E, D, d_ff]
  const moeInterFromStacked =
    stackedExpertGateUpShape?.length === 3
      ? Math.floor(stackedExpertGateUpShape[1] / 2)
      : stackedExpertGateShape?.length === 3
        ? stackedExpertGateShape[1]
        : stackedExpertDownShape?.length === 3
          ? stackedExpertDownShape[2]
          : stackedExpertBareShape?.length === 3
            ? stackedExpertBareShape[1]
            : undefined
  const cfgMoeInter = numVal(textCfg, 'moe_intermediate_size')

  return {
    hiddenSize: resolvedHiddenSize,
    hiddenProvenance: resolvedHiddenProv,
    vocabSize,
    vocabProvenance,
    numLayers,
    numLayersProvenance,
    numAttentionHeads,
    headsProvenance,
    numKvHeads,
    kvHeadsProvenance,
    headDim,
    headDimProvenance,
    intermediateSize,
    intermediateProvenance,
    moeIntermediateSize:
      cfgMoeInter ?? moeGateShape?.[0] ?? moeInterFromStacked,
    sharedExpertIntermediateSize:
      sharedGateShape?.[0] ?? numVal(textCfg, 'shared_expert_intermediate_size'),
    routedExperts,
    sharedExperts: numVal(textCfg, 'n_shared_experts', 'num_shared_experts') ?? (hasSharedExpert ? 1 : undefined),
    topK,
    topKProvenance,
    qLoraRank,
    kvLoraRank,
    qkNopeHeadDim,
    qkRopeHeadDim,
    vHeadDim: numVal(textCfg, 'v_head_dim'),
    qkvFused: Boolean(qkvFusedShape) && !qShape,
    gateUpFused: isFusedGatedMlp && !gateShape,
    hasQkNorm,
    hasAttnBias,
    tiedEmbeddings,
    isQuantizedFp8: schedule.quantizedScaleKeys.length > 0,
    inferredAttentionKind,
    kvRatio,
    kvCacheSavingsPct,
    mlpGated,
    mlpExpansionRatio,
    inferredMla,
    mlaCompressionRatioPct,
    totalVerifiedParams,
    estimatedParams: null,
  }
}
