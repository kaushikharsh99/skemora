/**
 * Unified 3-Level Classifier (`src/modular/evidence/classifier.ts`).
 *
 * Detects cleanly in cascading order using BOTH SafeTensors keys/schedules AND `config.json`:
 *   Level 3: Custom Showcase match
 *   Level 2: Rich Sub-Family match (with `config.json` + SafeTensors rules)
 *   Level 1: Archetype Engine assignment (`decoder_llm`, `hybrid_ssm`, `encoder_only`, `encoder_decoder`,
 *            `vlm_dual_tower`, `vision_backbone`, `diffusion_dit`, `diffusion_unet`, `audio_cascade`,
 *            `composable_domain`, `structural`)
 */
import { classifyDomainArchitecture } from './domainClassifier'
import { getShowcaseIndexEntry, resolveShowcaseSpecSync } from '../custom/registry'
import { matchDeclarativeArchitecture } from '../grammar'
import type { DetectionResult, ModelEvidence } from './types'

export function synthesizeDay0TransformerConfig(evidence: ModelEvidence): Record<string, any> | null {
  const alg = evidence.algebra
  if (
    evidence.schedule.layerCount <= 0 ||
    !alg.hiddenSize ||
    alg.hiddenSize <= 0 ||
    alg.numLayers <= 0 ||
    (!alg.numAttentionHeads && !alg.intermediateSize && !alg.inferredMla)
  ) {
    return null
  }
  const hasSsm = evidence.schedule.allTensors.some(t => /(?:linear_attn|ssm|mamba|rwkv)/i.test(t.key))
  const modelType = alg.inferredMla
    ? 'deepseek_v3'
    : hasSsm
      ? 'qwen3_next'
      : alg.routedExperts && alg.routedExperts > 1
        ? 'mixtral'
        : 'llama'
  return {
    model_type: modelType,
    hidden_size: alg.hiddenSize,
    num_hidden_layers: alg.numLayers,
    ...(alg.numAttentionHeads ? { num_attention_heads: alg.numAttentionHeads } : {}),
    ...(alg.numKvHeads ? { num_key_value_heads: alg.numKvHeads } : {}),
    ...(alg.headDim ? { head_dim: alg.headDim } : {}),
    ...(alg.intermediateSize ? { intermediate_size: alg.intermediateSize } : {}),
    vocab_size: alg.vocabSize ?? 32000,
    ...(alg.mlpGated ? { hidden_act: 'silu' } : {}),
    ...(alg.routedExperts && alg.routedExperts > 1
      ? { num_local_experts: alg.routedExperts, num_experts_per_tok: alg.topK ?? 2 }
      : {}),
    ...(alg.kvLoraRank ? { kv_lora_rank: alg.kvLoraRank } : {}),
    ...(alg.qLoraRank ? { q_lora_rank: alg.qLoraRank } : {}),
  }
}

function hasSsmEvidence(evidence: ModelEvidence): boolean {
  return evidence.schedule.allTensors.some(t => /(?:linear_attn|ssm|mamba|rwkv)/i.test(t.key))
}

function inferArchetypeIdFromEvidence(
  subfamilyId: string,
  domainFamily: string,
  usesNative: boolean,
  evidence: ModelEvidence
): string {
  const cfg = evidence.rawConfig ?? {}
  const sub = subfamilyId.toLowerCase()
  const mt = String(cfg.model_type ?? '').toLowerCase()
  const isEncDec =
    Boolean(cfg.is_encoder_decoder) ||
    sub.includes('encoder_decoder') ||
    sub.includes('seq2seq') ||
    sub.includes('t5') ||
    mt === 't5' ||
    mt === 'bart' ||
    mt === 'florence2'

  if (domainFamily === 'multimodal' || Boolean(cfg.vision_config && (cfg.text_config || cfg.hidden_size))) {
    return isEncDec ? 'encoder_decoder' : usesNative || sub.includes('vlm') ? 'vlm_dual_tower' : 'composable_domain'
  }
  if (isEncDec) return 'encoder_decoder'

  if (domainFamily === 'vision') {
    if (sub.includes('mmdit') || sub.includes('class_dit') || sub.includes('diffusion_dit') || evidence.subConfigs.transformer) {
      return 'diffusion_dit'
    }
    if (sub.includes('unet')) return 'diffusion_unet'
    if (usesNative || sub.includes('vit') || sub.includes('siglip') || sub.includes('hierarchical_transformer')) {
      return 'vision_backbone'
    }
    return 'composable_domain'
  }

  if (domainFamily === 'audio') {
    return 'audio_cascade'
  }

  if (domainFamily === 'text') {
    if (
      (evidence.schedule.pattern === 'periodic_cycle' && hasSsmEvidence(evidence)) ||
      sub.includes('hybrid') ||
      sub.includes('ssm') ||
      sub.includes('mamba') ||
      sub.includes('deltanet') ||
      sub.includes('rwkv')
    ) {
      return 'hybrid_ssm'
    }
    if (sub.includes('encoder_') || sub.includes('bert') || sub.includes('roberta')) {
      return 'encoder_only'
    }
    return 'decoder_llm'
  }

  return 'composable_domain'
}

export function detectArchitectureFromEvidence(evidence: ModelEvidence): DetectionResult {
  const hasExplicitCfgStructure = Boolean(
    evidence.rawConfig?.hidden_size ||
      evidence.rawConfig?.d_model ||
      evidence.rawConfig?.n_embd ||
      evidence.rawConfig?.text_config ||
      evidence.rawConfig?.llm_config ||
      evidence.rawConfig?.vision_config ||
      evidence.rawConfig?.encoder ||
      evidence.rawConfig?.decoder ||
      evidence.modelIndex ||
      Object.keys(evidence.subConfigs).length > 0,
  )
  const day0AlgebraCfg = !hasExplicitCfgStructure ? synthesizeDay0TransformerConfig(evidence) : null

  const effectiveCfg =
    day0AlgebraCfg
      ? { ...(evidence.rawConfig ?? {}), ...day0AlgebraCfg }
      : evidence.rawConfig ??
        evidence.subConfigs.transformer ??
        evidence.subConfigs.text_config ??
        evidence.subConfigs.vision_config ??
        {}

  const { classification, matchedEntry, perLayerSchedule } = classifyDomainArchitecture({
    modelId: evidence.repoId,
    rawConfig: effectiveCfg,
    modelIndex: evidence.modelIndex,
    modulesJson: evidence.modulesJson,
    adapterConfig: evidence.adapterConfig,
    tensors: evidence.inventory.tensors,
    pipelineTag: evidence.repoMeta?.pipelineTag ?? null,
    libraryName: evidence.repoMeta?.libraryName ?? null,
  })
  const showcaseHit = getShowcaseIndexEntry(evidence.repoId)
  const customSpec = resolveShowcaseSpecSync(evidence.repoId)
  const declHit = matchDeclarativeArchitecture(evidence)

  const subfamilyId = matchedEntry?.id ?? classification.subfamilyId
  const usesNative = Boolean(matchedEntry?.usesNativeTransformerRenderer)
  const archetypeId =
    (showcaseHit?.mode === 'bespoke' && showcaseHit.archetypeId) ||
    inferArchetypeIdFromEvidence(subfamilyId, classification.domainFamily, usesNative, evidence)

  // Prefer SafeTensors-detected heterogeneous schedule if config omitted explicit layer_types
  const hasHetero = perLayerSchedule.hasHeterogeneousSchedule || evidence.schedule.variants.length > 1
  const fusedSchedule = {
    ...perLayerSchedule,
    hasHeterogeneousSchedule: hasHetero,
  }

  const evidenceNotes = [
    ...classification.evidence,
    evidence.safeTensorsSource !== 'none'
      ? `SafeTensors (${evidence.safeTensorsSource}): ${evidence.schedule.allTensors.length} keys, ${evidence.schedule.variants.length} block variant(s)`
      : 'Config-only inspection (no SafeTensors index)',
    ...(evidence.rawConfig ? ['config.json loaded'] : []),
  ]

  const isCustom = Boolean(customSpec?.isCustomCurated)
  const resolvedConfidence =
    day0AlgebraCfg && classification.confidence === 'explicit' ? 'tensor_signature' : classification.confidence
  return {
    level: isCustom ? 'custom' : matchedEntry ? 'subfamily' : 'archetype',
    archetypeId,
    subfamilyId,
    subfamilyTitle: matchedEntry?.title ?? classification.subfamilyLabel,
    domainFamily: classification.domainFamily,
    ...(showcaseHit ? { customShowcaseId: showcaseHit.id } : {}),
    ...(declHit ? { declarativeArchId: declHit.id } : {}),
    confidence: resolvedConfidence,
    classification,
    perLayerSchedule: fusedSchedule,
    customSpec: customSpec ?? null,
    evidenceNotes,
  }
}
