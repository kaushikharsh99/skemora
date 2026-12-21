import rawCatalog from '../../engine/domains/catalog.json'
import { getShowcaseIndexEntry, type CustomArchitectureSpec } from '../custom/registry'
import {
  getAllCatalogSubfamilies,
  getCatalogSubfamilyById,
} from '../subfamilies/registry'
import type { TensorInfo } from '../../graph/types'
import type {
  ConcreteTopologyEdge,
  ConcreteTopologyNode,
  DomainCatalogFile,
  DomainClassification,
  DomainFamilyId,
  DomainFamilyMeta,
  GenerativeParadigmId,
  PerLayerSchedule,
  QuantizationInfo,
  SubfamilyCatalogEntry,
  SubfamilyEngineIR,
  TaskHeadId,
  TopologyStageTemplate,
  TrainingObjectiveId,
} from '../../engine/domains/types'

const baseCatalog = rawCatalog as DomainCatalogFile
const CATALOG_FAMILIES: DomainFamilyMeta[] = baseCatalog.families

export const DOMAIN_FAMILIES: readonly DomainFamilyMeta[] = CATALOG_FAMILIES
export const DOMAIN_FAMILY_MAP: ReadonlyMap<DomainFamilyId, DomainFamilyMeta> = new Map(
  CATALOG_FAMILIES.map(f => [f.id, f])
)

export function getCatalogSubfamilies(): readonly SubfamilyCatalogEntry[] {
  return getAllCatalogSubfamilies()
}

export function getDomainFamilyMeta(id: DomainFamilyId): DomainFamilyMeta {
  return DOMAIN_FAMILY_MAP.get(id) ?? DOMAIN_FAMILIES[0]
}

const SUBCONFIG_SUFFIX_RE =
  /(?:_text_model|_vision_model|_vision_tower|_text_encoder|_vision_encoder|_audio_encoder|_encoder|_decoder|_backbone)$/

export function normalizeModelTypeToken(raw?: string | null): string {
  return String(raw ?? '').trim().toLowerCase()
}

export function collapseSubConfigModelType(mt: string): string {
  const clean = normalizeModelTypeToken(mt)
  if (!clean) return ''
  return clean.replace(SUBCONFIG_SUFFIX_RE, '')
}

export interface UnwrappedCompositeConfig {
  isCompositeWrapper: boolean
  collapsedSubConfigs: string[]
  effectiveConfig: Record<string, any>
  outerModelType: string
  outerArchitectures: string[]
}

const COMPOSITE_WRAPPER_TYPES = new Set([
  'encoder-decoder',
  'encoder_decoder',
  'vision-encoder-decoder',
  'vision_encoder_decoder',
  'speech-encoder-decoder',
  'speech_encoder_decoder',
  'vision-text-dual-encoder',
  'vision_text_dual_encoder',
  'rag',
  'bert-generation',
])

export function unwrapCompositeConfig(rawCfg: Record<string, any>): UnwrappedCompositeConfig {
  const outerMt = normalizeModelTypeToken(rawCfg?.model_type)
  const outerArchs = Array.isArray(rawCfg?.architectures)
    ? rawCfg.architectures.map((a: unknown) => String(a))
    : []
  const collapsedSubConfigs: string[] = []
  const isWrapper = COMPOSITE_WRAPPER_TYPES.has(outerMt) || Boolean(rawCfg?.encoder && rawCfg?.decoder)
  let effective = { ...rawCfg }

  for (const key of ['encoder', 'decoder', 'question_encoder', 'generator', 'text_config', 'llm_config', 'vision_config', 'audio_config']) {
    const sub = rawCfg?.[key]
    if (sub && typeof sub === 'object' && !Array.isArray(sub)) {
      const subMt = normalizeModelTypeToken(sub.model_type)
      if (subMt) collapsedSubConfigs.push(subMt)
    }
  }

  if (isWrapper) {
    const dec = rawCfg.decoder && typeof rawCfg.decoder === 'object' ? rawCfg.decoder : null
    const enc = rawCfg.encoder && typeof rawCfg.encoder === 'object' ? rawCfg.encoder : null
    const gen = rawCfg.generator && typeof rawCfg.generator === 'object' ? rawCfg.generator : null
    const mergedSource = dec ?? gen ?? enc
    if (mergedSource) {
      effective = {
        ...mergedSource,
        ...rawCfg,
        hidden_size: rawCfg.hidden_size ?? mergedSource.hidden_size ?? enc?.hidden_size,
        num_hidden_layers: rawCfg.num_hidden_layers ?? mergedSource.num_hidden_layers ?? enc?.num_hidden_layers,
        num_attention_heads: rawCfg.num_attention_heads ?? mergedSource.num_attention_heads ?? enc?.num_attention_heads,
        intermediate_size: rawCfg.intermediate_size ?? mergedSource.intermediate_size ?? enc?.intermediate_size,
        vocab_size: rawCfg.vocab_size ?? mergedSource.vocab_size ?? enc?.vocab_size,
      }
      if (enc && (enc.vision_config || /vit|swin|convnext|deit|beit|siglip|clip|dinov2|pixtral/i.test(String(enc.model_type ?? '')))) {
        effective.vision_config = effective.vision_config ?? enc
      }
      if (enc && /whisper|wav2vec2|hubert|wavlm|conformer|speech/i.test(String(enc.model_type ?? ''))) {
        effective.audio_config = effective.audio_config ?? enc
      }
    }
  }

  return {
    isCompositeWrapper: isWrapper,
    collapsedSubConfigs,
    effectiveConfig: effective,
    outerModelType: outerMt,
    outerArchitectures: outerArchs,
  }
}

export function extractPerLayerSchedule(cfg: Record<string, any>): PerLayerSchedule {
  const layerTypes = Array.isArray(cfg?.layer_types) ? cfg.layer_types.map(String) : null
  const mlpLayerTypes = Array.isArray(cfg?.mlp_layer_types) ? cfg.mlp_layer_types.map(String) : null
  const headsPerLayer = Array.isArray(cfg?.num_attention_heads_per_layer)
    ? cfg.num_attention_heads_per_layer.map(Number)
    : null
  const kvHeadsPerLayer = Array.isArray(cfg?.num_key_value_heads_per_layer)
    ? cfg.num_key_value_heads_per_layer.map(Number)
    : null
  const mtpLayerTypes = Array.isArray(cfg?.mtp_layer_types) ? cfg.mtp_layer_types.map(String) : null
  const hasPerLayerCfg = Boolean(cfg?.per_layer_config && typeof cfg.per_layer_config === 'object')

  const distinct = (arr: (string | number)[] | null) => (arr ? new Set(arr).size > 1 : false)
  const hasHeterogeneousSchedule =
    hasPerLayerCfg ||
    distinct(layerTypes) ||
    distinct(mlpLayerTypes) ||
    distinct(headsPerLayer) ||
    distinct(kvHeadsPerLayer) ||
    Boolean(mtpLayerTypes?.length)

  return {
    layerTypes,
    mlpLayerTypes,
    headsPerLayer,
    kvHeadsPerLayer,
    mtpLayerTypes,
    hasHeterogeneousSchedule,
  }
}

export function inferQuantization(cfg: Record<string, any>): QuantizationInfo | null {
  const qc = cfg?.quantization_config
  if (!qc || typeof qc !== 'object') return null
  const rawMethod = String(qc.quant_method ?? qc.quantization_method ?? qc.format ?? '').toLowerCase()
  const isFp8 =
    rawMethod.includes('fp8') ||
    rawMethod.includes('e4m3') ||
    rawMethod.includes('e5m2') ||
    qc.fmt === 'e4m3' ||
    qc.fmt === 'e5m2'
  let method = rawMethod || 'quantized'
  if (qc.load_in_8bit) method = 'bitsandbytes_8bit'
  else if (qc.load_in_4bit || qc.bnb_4bit_quant_type) method = 'bitsandbytes_4bit'
  else if (rawMethod.includes('mxfp4')) method = 'mxfp4'
  else if (isFp8) method = 'fp8'
  else if (rawMethod.includes('awq')) method = 'awq'
  else if (rawMethod.includes('gptq')) method = 'gptq'
  else if (rawMethod.includes('compressed-tensors') || rawMethod.includes('compressed_tensors')) method = 'compressed_tensors'

  const bits =
    typeof qc.bits === 'number'
      ? qc.bits
      : qc.load_in_8bit || isFp8
        ? 8
        : qc.load_in_4bit || rawMethod.includes('4')
          ? 4
          : rawMethod.includes('8')
            ? 8
            : null
  const groupSize = typeof qc.group_size === 'number' ? qc.group_size : null
  return { method, bits, groupSize }
}

export function inferTaskHeads(cfg: Record<string, any>, modelId = ''): TaskHeadId[] {
  const archs = Array.isArray(cfg?.architectures) ? cfg.architectures.map(String) : []
  const archStr = archs.join(' ')
  const lowId = modelId.toLowerCase()
  const out = new Set<TaskHeadId>()

  if (/ForSequenceClassification/i.test(archStr)) {
    if (/rerank|cross[-_]?encoder/i.test(lowId)) {
      out.add('head.cross_encoder_score')
    } else {
      out.add('head.sequence_classification')
    }
  }
  if (/ForTokenClassification|ForQuestionAnswering/i.test(archStr)) {
    out.add('head.token_classification')
  }
  if (/ForCTC/i.test(archStr)) out.add('head.asr_ctc')
  if (/ForXVector|ForAudioFrameClassification|Embedding|SentenceTransformer/i.test(archStr)) {
    out.add('head.embedding_pooling')
  }
  if (/ForObjectDetection/i.test(archStr)) out.add('head.object_detection')
  if (/ForInstanceSegmentation|ForMaskGeneration|Sam.*Model/i.test(archStr)) out.add('head.instance_segmentation')
  if (/ForSemanticSegmentation|ForUniversalSegmentation/i.test(archStr)) out.add('head.semantic_segmentation')
  if (/ForDepthEstimation/i.test(archStr)) out.add('head.depth_normal')
  if (/ForProteinFolding|ESMFold/i.test(archStr)) out.add('head.molecular_coordinates')
  if (/ForForecasting|Chronos/i.test(archStr)) out.add('head.forecast_distribution')
  if (/ForCausalLM|LMHeadModel|ForConditionalGeneration/i.test(archStr) && cfg?.architectures) {
    // Generative head handled via generativeParadigms; keep classification if also reranker
    if (/rerank/i.test(lowId)) out.add('head.cross_encoder_score')
  }
  return Array.from(out)
}

export interface DomainClassifierInput {
  rawConfig?: Record<string, any> | null
  modelIndex?: Record<string, any> | null
  modulesJson?: Array<Record<string, any>> | null
  adapterConfig?: Record<string, any> | null
  modelId?: string
  tensors?: TensorInfo[]
  pipelineTag?: string | null
  libraryName?: string | null
}

function classifyDiffusersClass(pipelineClass: string): {
  family: DomainFamilyId
  subfamilyId: string
  paradigms: GenerativeParadigmId[]
} {
  const low = pipelineClass.toLowerCase()
  if (/stableaudiopipeline|acestep/.test(low)) {
    return { family: 'audio', subfamilyId: 'audio.flow_diffusion_tts', paradigms: ['generative.flow_matching'] }
  }
  if (/audio|music|audioldm/.test(low)) {
    return { family: 'audio', subfamilyId: 'audio.diffusion_spectrogram_latent', paradigms: ['generative.diffusion_score'] }
  }
  if (/svd|stablevideodiffusion|animatediff|i2vgen/.test(low)) {
    return { family: 'video', subfamilyId: 'video.diffusion_unet_temporal', paradigms: ['generative.diffusion_score'] }
  }
  if (/wan|ltx|cogvideo|hunyuanvideo|mochi|cosmos|allegro|latte|video/.test(low)) {
    return {
      family: 'video',
      subfamilyId: 'video.diffusion_dit_flow_generation',
      paradigms: /wan|ltx|flux|sd3|mochi|cogvideo|hunyuan/.test(low) ? ['generative.flow_matching'] : ['generative.diffusion_score'],
    }
  }
  if (/shap|point|trellis|zero123|3d/.test(low)) {
    return { family: 'spatial_3d', subfamilyId: 'spatial_3d.3d_latent_diffusion', paradigms: ['generative.diffusion_score'] }
  }
  if (/proteina|rfdiffusion|protein/.test(low)) {
    return { family: 'bio_omics', subfamilyId: 'bio_omics.protein_structure_diffusion', paradigms: ['generative.diffusion_score'] }
  }
  if (/sana/.test(low)) {
    return { family: 'vision', subfamilyId: 'vision.diffusion_linear_attention_dit', paradigms: ['generative.flow_matching'] }
  }
  if (/pixart|hunyuandit|lumina|cogview/.test(low)) {
    return { family: 'vision', subfamilyId: 'vision.diffusion_class_dit', paradigms: ['generative.flow_matching'] }
  }
  if (/flux|sd3|stable_?diffusion_?3|auraflow|chroma|qwenimage|zimage|omnigen|hidream/.test(low)) {
    return { family: 'vision', subfamilyId: 'vision.diffusion_mmdit_flow_matching', paradigms: ['generative.flow_matching'] }
  }
  return {
    family: 'vision',
    subfamilyId: 'vision.diffusion_latent_unet',
    paradigms: ['generative.diffusion_score'],
  }
}

export function classifyDomainArchitecture(input: DomainClassifierInput): {
  classification: DomainClassification
  matchedEntry: SubfamilyCatalogEntry | null
  perLayerSchedule: PerLayerSchedule
} {
  const rawCfg = input.rawConfig ?? {}
  const modelId = input.modelId ?? ''
  const unwrapped = unwrapCompositeConfig(rawCfg)
  const cfg = unwrapped.effectiveConfig
  const perLayerSchedule = extractPerLayerSchedule(cfg)
  const quantization = inferQuantization(cfg)
  const requiresTrustRemoteCode = Boolean(rawCfg?.auto_map && typeof rawCfg.auto_map === 'object')
  const taskHeads = inferTaskHeads(cfg, modelId)

  const mt = normalizeModelTypeToken(cfg.model_type || rawCfg.model_type)
  const collapsedMt = collapseSubConfigModelType(mt)
  const archs = unwrapped.outerArchitectures
  const archLower = archs.map(a => a.toLowerCase())
  const cfgKeys = new Set(Object.keys(cfg))
  const tensors = input.tensors ?? []
  const tensorNamesSample = tensors.slice(0, 200).map(t => t.name.toLowerCase())
  const pipelineTag = normalizeModelTypeToken(input.pipelineTag)
  const libName = normalizeModelTypeToken(input.libraryName || rawCfg.library_name || (input.modelIndex ? 'diffusers' : ''))
  const lowId = modelId.toLowerCase()
  const hasStructuralTensors = tensors.length > 0

  // Helper to finalize DomainClassification cleanly
  const buildResult = (opts: {
    entry: SubfamilyCatalogEntry | null
    family: DomainFamilyId
    confidence: DomainClassification['confidence']
    evidence: string[]
    paradigms?: GenerativeParadigmId[]
    objectives?: TrainingObjectiveId[]
    forceStructural?: boolean
  }): {
    classification: DomainClassification
    matchedEntry: SubfamilyCatalogEntry | null
    perLayerSchedule: PerLayerSchedule
  } => {
    const famMeta = getDomainFamilyMeta(opts.entry?.domainFamily ?? opts.family)
    const entry = opts.entry
    const hasAnyHidden = Boolean(
      rawCfg?.hidden_size ||
        rawCfg?.d_model ||
        rawCfg?.n_embd ||
        (rawCfg?.text_config &&
          typeof rawCfg.text_config === 'object' &&
          (rawCfg.text_config.hidden_size || rawCfg.text_config.d_model || rawCfg.text_config.n_embd)),
    )
    const isStructural = Boolean(opts.forceStructural) || (!entry && hasStructuralTensors && !hasAnyHidden)
    const inspectionMode: DomainClassification['inspectionMode'] =
      isStructural
        ? 'structural_checkpoint_tree'
        : entry?.status === 'supported'
          ? 'semantic_full'
          : entry || Object.keys(cfg).length > 0
            ? 'semantic_partial'
            : 'metadata_only'

    const supportStage: DomainClassification['supportStage'] =
      isStructural
        ? 'structural_only'
        : entry?.status === 'supported'
          ? 'semantic_full'
          : entry
            ? 'semantic_partial'
            : 'planned'

    const paradigms = Array.from(new Set([...(entry?.generativeParadigms ?? []), ...(opts.paradigms ?? [])]))
    const objectives = Array.from(new Set([...(entry?.trainingObjectives ?? []), ...(opts.objectives ?? [])]))
    const mergedHeads = Array.from(new Set([...taskHeads, ...(entry?.taskHeads ?? [])]))

    return {
      classification: {
        domainFamily: famMeta.id,
        domainLabel: famMeta.label,
        subfamilyId: entry?.id ?? `${famMeta.id}.generic_domain`,
        subfamilyLabel: entry?.title ?? `${famMeta.shortLabel} Architecture`,
        archPluginId: mt || archs[0] || null,
        inspectionMode,
        supportStage,
        confidence: opts.confidence,
        evidence: opts.evidence,
        generativeParadigms: paradigms,
        trainingObjectives: objectives,
        taskHeads: mergedHeads,
        libraryName: libName || null,
        quantization,
        requiresTrustRemoteCode,
        isCompositeWrapper: unwrapped.isCompositeWrapper,
        collapsedSubConfigs: unwrapped.collapsedSubConfigs,
        compatibilityAliases: entry?.compatibilityAliases,
      },
      matchedEntry: entry,
      perLayerSchedule,
    }
  }

  const lookupEntry = (id: string) => getCatalogSubfamilyById(id) ?? null
  const subfamilies = getAllCatalogSubfamilies()
  const chronosEntry = lookupEntry('time_series.encoder_forecaster')
  if (cfg.chronos_config || archs.some(a => /Chronos2Model/i.test(a))) {
    return buildResult({
      entry: chronosEntry,
      family: 'time_series',
      confidence: 'explicit',
      evidence: ['chronos_config / Chronos2Model matched time_series'],
    })
  }
  if (archs.some(a => /ChronosBolt/i.test(a))) {
    return buildResult({
      entry: chronosEntry,
      family: 'time_series',
      confidence: 'explicit',
      evidence: ['ChronosBoltModelForForecasting matched time_series'],
    })
  }

  // Rung 2: Priority bespoke showcases, modality overrides & explicit catalog matching
  if (modelId) {
    const bespokeHit = getShowcaseIndexEntry(modelId)
    if (bespokeHit?.mode === 'bespoke') {
      const modEntry = lookupEntry(bespokeHit.subfamilyId)
      if (modEntry) {
        return buildResult({
          entry: modEntry,
          family: modEntry.domainFamily,
          confidence: 'explicit',
          evidence: [`bespoke showcase (${bespokeHit.id}) matched ${modEntry.id}`],
        })
      }
    }
  }
  const rawClassName = String(rawCfg._class_name ?? cfg._class_name ?? '').trim().toLowerCase()
  const hasVlmTower = Boolean(rawCfg.vision_config || rawCfg.visual)
  const isVlmPipeline =
    pipelineTag === 'image-text-to-text' ||
    pipelineTag === 'image-to-text' ||
    pipelineTag === 'visual-question-answering'

  if (pipelineTag === 'text-to-audio' || /\b(tangoflux|riffusion)\b/i.test(lowId)) {
    const audDif = lookupEntry('audio.diffusion_latent_and_dit')
    if (audDif) {
      return buildResult({
        entry: audDif,
        family: 'audio',
        confidence: 'explicit',
        evidence: [`audio diffusion override (${pipelineTag || lowId}) matched ${audDif.id}`],
      })
    }
  }
  if (
    (pipelineTag === 'text-to-speech' || /\b(orpheus|llasa|neutts|outetts|maya1)\b/i.test(lowId)) &&
    !hasVlmTower &&
    !rawCfg.talker_config
  ) {
    const codecTts = lookupEntry('audio.ar_codec_tts_music')
    if (codecTts) {
      return buildResult({
        entry: codecTts,
        family: 'audio',
        confidence: 'explicit',
        evidence: [`TTS codec/LM override (${pipelineTag || lowId}) matched ${codecTts.id}`],
      })
    }
  }
  if (
    pipelineTag === 'text-to-video' ||
    pipelineTag === 'image-to-video' ||
    pipelineTag === 'image-text-to-video' ||
    /sana[-_]?video|pyramid[-_]?flow|minimax[-_]?h3(?!-image)/i.test(lowId) ||
    rawClassName === 'minimaxh3modularpipeline'
  ) {
    const vidEntry = lookupEntry('video.diffusion_dit_flow_generation')
    if (vidEntry && !/MotifForCausalLM/i.test(archs.join(' '))) {
      return buildResult({
        entry: vidEntry,
        family: 'video',
        confidence: 'explicit',
        evidence: [`video pipeline override (${pipelineTag || rawClassName || lowId}) matched ${vidEntry.id}`],
      })
    }
  }
  if (pipelineTag === 'text-to-3d' || /craftsman/i.test(lowId)) {
    const s3d = lookupEntry('spatial_3d.3d_shape_generation')
    if (s3d) {
      return buildResult({
        entry: s3d,
        family: 'spatial_3d',
        confidence: 'explicit',
        evidence: [`text-to-3d / CraftsMan override matched ${s3d.id}`],
      })
    }
  }
  if (
    archs.some(a => /NomicVisionModel/i.test(a)) ||
    (mt === 'nomic_bert' && Number(cfg.img_size ?? 0) > 0 && (!cfg.vocab_size || Number(cfg.vocab_size) === 0))
  ) {
    const vitEntry = lookupEntry('vision.isotropic_vit')
    if (vitEntry) {
      return buildResult({
        entry: vitEntry,
        family: 'vision',
        confidence: 'explicit',
        evidence: ['NomicVisionModel / pixel nomic_bert routed to vision.isotropic_vit'],
      })
    }
  }
  if ((pipelineTag === 'text-to-image' || /omnigen/i.test(lowId)) && !hasVlmTower && !rawClassName && mt === 'phi3') {
    const mmditEntry = lookupEntry('vision.diffusion_mmdit_flow_matching')
    if (mmditEntry) {
      return buildResult({
        entry: mmditEntry,
        family: 'vision',
        confidence: 'explicit',
        evidence: ['OmniGen / T2I phi3 backbone routed to vision.diffusion_mmdit_flow_matching'],
      })
    }
  }

  for (const entry of subfamilies) {
    const promoteTextToVlm = (evidence: string) => {
      if (
        entry.domainFamily === 'text' &&
        (hasVlmTower || isVlmPipeline || archLower.some(a => a.includes('conditionalgeneration') && hasVlmTower))
      ) {
        const vlmEntry = lookupEntry('multimodal.spatial_merger_vlm')
        if (vlmEntry) {
          return buildResult({
            entry: vlmEntry,
            family: 'multimodal',
            confidence: 'explicit',
            evidence: [`${evidence}; promoted VLM tower -> ${vlmEntry.id}`],
          })
        }
      }
      return buildResult({
        entry,
        family: entry.domainFamily,
        confidence: 'explicit',
        evidence: [evidence],
      })
    }
    const mts = (entry.modelTypes ?? []).map(x => x.toLowerCase())
    if (mt && mts.includes(mt)) {
      return promoteTextToVlm(`model_type=${mt} matched ${entry.id}`)
    }
    const entryArchs = (entry.architectures ?? []).map(x => x.toLowerCase())
    if (entryArchs.length > 0 && archLower.some(a => entryArchs.includes(a))) {
      return promoteTextToVlm(`architectures=${archs[0]} matched ${entry.id}`)
    }
    const entryDiffCls = (entry.diffusersClasses ?? []).map(x => x.toLowerCase())
    if (rawClassName && entryDiffCls.includes(rawClassName)) {
      return promoteTextToVlm(`_class_name=${rawCfg._class_name ?? cfg._class_name} matched ${entry.id}`)
    }
  }
  if (collapsedMt && collapsedMt !== mt) {
    for (const entry of subfamilies) {
      const mts = (entry.modelTypes ?? []).map(x => x.toLowerCase())
      if (mts.includes(collapsedMt)) {
        return buildResult({
          entry,
          family: entry.domainFamily,
          confidence: 'explicit',
          evidence: [`collapsed model_type=${collapsedMt} matched ${entry.id}`],
        })
      }
    }
  }

  // Sparse Tier-3 Showcase lookup when bespoke override routes modality or config lacks explicit model_type
  if (modelId) {
    const showcaseHit = getShowcaseIndexEntry(modelId)
    if (showcaseHit && (showcaseHit.mode === 'bespoke' || !mt)) {
      const modEntry = lookupEntry(showcaseHit.subfamilyId)
      if (modEntry) {
        return buildResult({
          entry: modEntry,
          family: modEntry.domainFamily,
          confidence: 'manifest',
          evidence: [`curated showcase (${showcaseHit.id}) matched ${modEntry.id}`],
          forceStructural:
            hasStructuralTensors &&
            !(
              rawCfg?.hidden_size ||
              rawCfg?.d_model ||
              rawCfg?.n_embd ||
              (rawCfg?.text_config &&
                typeof rawCfg.text_config === 'object' &&
                (rawCfg.text_config.hidden_size || rawCfg.text_config.d_model || rawCfg.text_config.n_embd))
            ),
        })
      }
    }
  }

  // Rung 3: Library manifest routing (Diffusers model_index.json, sentence-transformers modules.json, peft, timm, classical)
  if (input.modelIndex && typeof input.modelIndex === 'object') {
    const clsName = String(input.modelIndex._class_name ?? 'DiffusionPipeline')
    const diff = classifyDiffusersClass(clsName)
    const componentClasses = Object.values(input.modelIndex)
      .filter((v): v is [unknown, unknown] => Array.isArray(v) && v.length >= 2 && typeof v[1] === 'string')
      .map(v => String(v[1]).toLowerCase())
    const byCompClass = componentClasses.length
      ? subfamilies.find(s =>
          (s.diffusersClasses ?? []).some(dc => componentClasses.includes(dc.toLowerCase()))
        ) ?? null
      : null
    const exactEntry =
      byCompClass ??
      lookupEntry(diff.subfamilyId) ??
      subfamilies.find(s => s.domainFamily === diff.family && s.stages?.length) ??
      subfamilies.find(s => s.domainFamily === diff.family) ??
      null
    return buildResult({
      entry: exactEntry,
      family: exactEntry?.domainFamily ?? diff.family,
      confidence: 'manifest',
      evidence: [`diffusers model_index.json (_class_name=${clsName})`],
      paradigms: diff.paradigms,
      forceStructural: true,
    })
  }

  if (Array.isArray(input.modulesJson) && input.modulesJson.length > 0) {
    const stTypes = input.modulesJson.map(m => String(m.type ?? '')).join(', ')
    const encEntry = lookupEntry('text.encoder_only_postln')
    return buildResult({
      entry: encEntry,
      family: 'text',
      confidence: 'manifest',
      evidence: [`sentence-transformers modules.json (${stTypes || 'Transformer+Pooling'})`],
      objectives: ['objective.contrastive_alignment'],
    })
  }

  if (input.adapterConfig && typeof input.adapterConfig === 'object') {
    const peftType = String(input.adapterConfig.peft_type ?? 'LORA')
    const baseName = String(input.adapterConfig.base_model_name_or_path ?? '')
    const baseEntry = lookupEntry('text.causal_dense_llm')
    return buildResult({
      entry: baseEntry,
      family: 'text',
      confidence: 'manifest',
      evidence: [`peft adapter_config.json (peft_type=${peftType}${baseName ? `, base=${baseName}` : ''})`],
      forceStructural: hasStructuralTensors && !rawCfg?.hidden_size,
    })
  }

  const matchesRepoKeyword = (kw: string): boolean => {
    const lkw = kw.toLowerCase()
    if (!lkw) return false
    if (lkw.length <= 4) {
      const escaped = lkw.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
      return new RegExp(`(?:^|[/\\-_.0-9])${escaped}(?:$|[/\\-_.0-9])`).test(lowId)
    }
    return lowId.includes(lkw)
  }

  const matchByLongestRepoKeyword = (preferDomains?: Set<DomainFamilyId>): { entry: SubfamilyCatalogEntry; kw: string } | null => {
    let best: { entry: SubfamilyCatalogEntry; kw: string } | null = null
    for (const entry of subfamilies) {
      if (preferDomains && !preferDomains.has(entry.domainFamily)) continue
      for (const kw of entry.repoKeywords ?? []) {
        if (kw && matchesRepoKeyword(kw)) {
          if (!best || kw.length > best.kw.length) {
            best = { entry, kw }
          }
        }
      }
    }
    return best
  }

  if (libName) {
    // Allow explicit high-specificity repo keywords (e.g., mahmoodlab/uni on timm, flux-2 on diffusers) before generic library defaults
    if (libName.includes('timm') || libName.includes('diffusers') || libName.includes('transformers')) {
      const kwHit = matchByLongestRepoKeyword()
      if (kwHit && kwHit.kw.length >= 4) {
        return buildResult({
          entry: kwHit.entry,
          family: kwHit.entry.domainFamily,
          confidence: 'heuristic',
          evidence: [`repo keyword '${kwHit.kw}' + library=${libName} matched ${kwHit.entry.id}`],
          forceStructural:
            hasStructuralTensors &&
            !(
              rawCfg?.hidden_size ||
              rawCfg?.d_model ||
              rawCfg?.n_embd ||
              (rawCfg?.text_config &&
                typeof rawCfg.text_config === 'object' &&
                (rawCfg.text_config.hidden_size || rawCfg.text_config.d_model || rawCfg.text_config.n_embd))
            ),
        })
      }
    }
    for (const entry of subfamilies) {
      if ((entry.libraryNames ?? []).some(l => libName.includes(l))) {
        return buildResult({
          entry,
          family: entry.domainFamily,
          confidence: 'manifest',
          evidence: [`library_name=${libName} matched ${entry.domainFamily}`],
        })
      }
    }
    if (libName.includes('timm') || libName.includes('ultralytics')) {
      return buildResult({
        entry: lookupEntry(libName.includes('ultralytics') ? 'vision.object_detection_set' : 'vision.isotropic_vit'),
        family: 'vision',
        confidence: 'manifest',
        evidence: [`library_name=${libName} routed to vision`],
        forceStructural: hasStructuralTensors,
      })
    }
    if (libName.includes('open_clip')) {
      return buildResult({
        entry: lookupEntry('multimodal.dual_contrastive'),
        family: 'multimodal',
        confidence: 'manifest',
        evidence: ['library_name=open_clip routed to multimodal dual-encoder'],
        objectives: ['objective.contrastive_alignment'],
        forceStructural: hasStructuralTensors && !rawCfg?.hidden_size,
      })
    }
  }

  // Rung 4: Config signature keys across all 18 families
  for (const entry of subfamilies) {
    if (entry.id === 'multimodal.early_fusion_moe_vlm' && !hasVlmTower && !isVlmPipeline) continue
    const keys = entry.configKeys ?? []
    const hitKey = keys.find(k => cfgKeys.has(k))
    if (hitKey) {
      return buildResult({
        entry,
        family: entry.domainFamily,
        confidence: 'config_signature',
        evidence: [`config key '${hitKey}' matched ${entry.domainFamily}`],
      })
    }
  }

  // Standard Transformer keys check for text/vision/vlm when config is unknown vendor variant
  if (cfg.vision_config && (cfg.text_config || cfg.llm_config || cfg.hidden_size)) {
    const vlmEntry = lookupEntry('multimodal.token_fusion_mlp')
    return buildResult({
      entry: vlmEntry,
      family: 'multimodal',
      confidence: 'config_signature',
      evidence: ['vision_config + text config signature matched multimodal'],
    })
  }
  if (cfg.is_encoder_decoder) {
    const edEntry = lookupEntry('text.encoder_decoder')
    return buildResult({
      entry: edEntry,
      family: 'text',
      confidence: 'config_signature',
      evidence: ['is_encoder_decoder=true matched text'],
    })
  }
  if ((cfg.hidden_size || cfg.d_model || cfg.n_embd) && (cfg.num_hidden_layers || cfg.n_layer || cfg.num_layers)) {
    const denseEntry = lookupEntry('text.causal_dense_llm')
    return buildResult({
      entry: denseEntry,
      family: 'text',
      confidence: 'config_signature',
      evidence: ['hidden_size + num_hidden_layers matched text backbone'],
    })
  }

  // Rung 5: SafeTensors tensor signature heuristic
  if (tensorNamesSample.length > 0) {
    for (const entry of subfamilies) {
      const pats = entry.tensorPatterns ?? []
      if (pats.length > 0 && pats.some(p => {
        const re = new RegExp(p, 'i')
        return tensorNamesSample.some(t => re.test(t))
      })) {
        return buildResult({
          entry,
          family: entry.domainFamily,
          confidence: 'tensor_signature',
          evidence: [`tensor pattern matched ${entry.domainFamily}`],
          forceStructural: true,
        })
      }
    }
    if (tensorNamesSample.some(t => t.includes('unet.') || t.includes('down_blocks.') || t.includes('double_blocks.'))) {
      return buildResult({
        entry: null,
        family: 'vision',
        confidence: 'tensor_signature',
        evidence: ['diffusion UNet/DiT tensor prefix matched vision'],
        paradigms: ['generative.diffusion_score'],
        forceStructural: true,
      })
    }
    if (tensorNamesSample.some(t => t.includes('conv1') || t.includes('downsample.') || t.includes('layer1.'))) {
      return buildResult({
        entry: null,
        family: 'vision',
        confidence: 'tensor_signature',
        evidence: ['conv / ResNet tensor prefix matched vision'],
        forceStructural: true,
      })
    }
  }

  // Rung 6: Specific repo keywords (longest match first) before broad pipeline_tag defaults
  const kwMatch = matchByLongestRepoKeyword()
  if (kwMatch) {
    return buildResult({
      entry: kwMatch.entry,
      family: kwMatch.entry.domainFamily,
      confidence: 'heuristic',
      evidence: [`repo keyword '${kwMatch.kw}' matched ${kwMatch.entry.id}`],
      forceStructural: hasStructuralTensors,
    })
  }

  const PIPELINE_TAG_CANONICAL: Record<string, string> = {
    'text-generation': 'text.causal_dense_llm',
    'text2text-generation': 'text.encoder_decoder',
    'translation': 'text.encoder_decoder',
    'summarization': 'text.encoder_decoder',
    'fill-mask': 'text.encoder_only_postln',
    'feature-extraction': 'text.encoder_only_rope',
    'sentence-similarity': 'text.encoder_only_rope',
    'text-ranking': 'text.encoder_only_rope',
    'text-to-image': 'vision.diffusion_latent_unet',
    'image-to-image': 'vision.diffusion_latent_unet',
    'image-classification': 'vision.isotropic_vit',
    'object-detection': 'vision.object_detection_set',
    'image-segmentation': 'vision.dense_segmentation',
    'depth-estimation': 'vision.depth_estimation_and_dpt',
    'image-text-to-text': 'multimodal.spatial_merger_vlm',
    'any-to-any': 'multimodal.unified_any_to_any',
    'audio-text-to-text': 'multimodal.audio_language_model',
    'visual-document-retrieval': 'multimodal.late_interaction_retrieval',
    'zero-shot-image-classification': 'multimodal.dual_contrastive',
    'text-to-video': 'video.diffusion_dit_flow_generation',
    'image-to-video': 'video.diffusion_dit_flow_generation',
    'text-to-speech': 'audio.flow_diffusion_tts',
    'text-to-audio': 'audio.diffusion_latent_and_dit',
    'automatic-speech-recognition': 'audio.asr_seq2seq',
    'audio-to-audio': 'audio.enhancement_separation',
    'image-to-3d': 'spatial_3d.3d_shape_generation',
    'time-series-forecasting': 'time_series.seq2seq_forecaster',
    'robotics': 'robotics_control.vla_robotics',
  }

  if (pipelineTag) {
    const canonicalSid = PIPELINE_TAG_CANONICAL[pipelineTag]
    if (canonicalSid) {
      const cEntry = lookupEntry(canonicalSid)
      if (cEntry) {
        return buildResult({
          entry: cEntry,
          family: cEntry.domainFamily,
          confidence: 'heuristic',
          evidence: [`pipeline_tag=${pipelineTag} matched ${cEntry.id}`],
          forceStructural: hasStructuralTensors,
        })
      }
    }
    for (const entry of subfamilies) {
      if ((entry.pipelineTags ?? []).includes(pipelineTag)) {
        return buildResult({
          entry,
          family: entry.domainFamily,
          confidence: 'heuristic',
          evidence: [`pipeline_tag=${pipelineTag} matched ${entry.domainFamily}`],
          forceStructural: hasStructuralTensors,
        })
      }
    }
  }

  // Universal fallback: route safely to text generic domain
  return buildResult({
    entry: null,
    family: 'text',
    confidence: 'heuristic',
    evidence: ['default domain router fallback'],
    forceStructural: hasStructuralTensors,
  })
}

function interpolateStageString(tmpl: string, cfg: Record<string, any>): string {
  const numLayers = cfg.num_hidden_layers ?? cfg.num_layers ?? cfg.n_layer ?? cfg.encoder_layers ?? 12
  const hidden = cfg.hidden_size ?? cfg.d_model ?? cfg.n_embd ?? 768
  return tmpl
    .replace(/\bD_enc\b/g, String(hidden))
    .replace(/\bL_layers\b/g, String(numLayers))
}

export function buildSubfamilyEngineIR(opts: {
  entry: SubfamilyCatalogEntry
  cfg: Record<string, any>
  tensors?: TensorInfo[]
  allowFallback?: boolean
  customSpec?: CustomArchitectureSpec | null
}): SubfamilyEngineIR | null {
  const famMeta = getDomainFamilyMeta(opts.entry.domainFamily)
  const rawStages = opts.entry.stages
  const stages: TopologyStageTemplate[] | null =
    rawStages && rawStages.length > 0
      ? rawStages
      : opts.allowFallback
        ? [
            {
              id: `${opts.entry.domainFamily}_stem`,
              label: `${famMeta.shortLabel} Input Stem`,
              badge: 'STEM',
              opKind: 'embed',
              componentKind: 'token_embed',
              shapeExpr: '[B, L, D_enc]',
              formula: 'x_0 = Stem(input)',
              summary: `Projects ${famMeta.defaultInput} into hidden representations of width D_enc.`,
              subModules: ['Input Tokenizer / Encoder', 'Position Encoding'],
              previewKind: 'embed',
            },
            {
              id: `${opts.entry.domainFamily}_core`,
              label: `${opts.entry.title} Backbone`,
              badge: 'BACKBONE',
              opKind: opts.entry.domainFamily === 'vision' ? 'conv' : 'attention',
              componentKind: 'attention_block',
              shapeExpr: '[B, L, D_enc]',
              formula: 'h_l = h_{l-1} + Mixer(Norm(h_{l-1})) + FFN(Norm(h_l))',
              summary: `Core ${opts.entry.title} repeated layers processing representations.`,
              subModules: ['Token / Spatial Mixer', 'Feed-Forward / Projection'],
              repeatCountKey: 'num_hidden_layers',
              defaultRepeatCount: 12,
              previewKind: 'causal',
              edgesFrom: [`${opts.entry.domainFamily}_stem`],
            },
            {
              id: `${opts.entry.domainFamily}_head`,
              label: `${famMeta.shortLabel} Output Head`,
              badge: 'HEAD',
              opKind: 'head',
              componentKind: 'task_head',
              shapeExpr: '[B, L, D_out]',
              formula: 'y = Head(Norm(h_L))',
              summary: `Maps final features to ${famMeta.defaultOutput}.`,
              subModules: ['Final Normalization', 'Task Projection Head'],
              previewKind: 'head',
              edgesFrom: [`${opts.entry.domainFamily}_core`],
            },
          ]
        : null
  if (!stages || stages.length === 0) return null

  const tensors = opts.tensors ?? []
  const nodes: ConcreteTopologyNode[] = []
  const edges: ConcreteTopologyEdge[] = []

  for (const st of stages) {
    const repeatRaw = st.repeatCountKey ? opts.cfg?.[st.repeatCountKey] : null
    const repeatCount =
      typeof repeatRaw === 'number' && repeatRaw > 0
        ? repeatRaw
        : (st.defaultRepeatCount ?? 1)

    const matchedTensors = st.tensorPatterns?.length
      ? tensors.filter(t => st.tensorPatterns!.some(pat => new RegExp(pat, 'i').test(t.name)))
      : []

    let verifiedParams: number | null = null
    if (matchedTensors.length > 0) {
      let sum = 0
      let hasShape = false
      for (const t of matchedTensors) {
        if (t.category !== 'quant_scale' && t.numel != null && t.is_verified_shape !== false) {
          sum += t.numel
          hasShape = true
        }
      }
      if (hasShape) verifiedParams = sum
    }

    const delta = opts.customSpec?.stageDeltas?.[st.id]
    nodes.push({
      id: st.id,
      label: delta?.label ?? st.label,
      badge: delta?.badge ?? (repeatCount > 1 ? `${repeatCount}x ${st.badge}` : st.badge),
      opKind: st.opKind,
      componentKind: st.componentKind,
      visualKind: st.visualKind,
      column: st.column ?? 'center',
      repeatCount,
      shapeStr: interpolateStageString(st.shapeExpr, opts.cfg),
      dimSummary: st.dimExpr ? interpolateStageString(st.dimExpr, opts.cfg) : `${repeatCount}x stage`,
      formula: delta?.formula ?? st.formula,
      summary: delta?.summary ?? st.summary,
      subModules: st.subModules,
      subSteps: st.subSteps,
      tensorPatterns: st.tensorPatterns ?? [],
      previewKind: st.previewKind ?? 'embed',
      params: verifiedParams,
      verifiedParams,
      paramSource: verifiedParams != null ? 'safetensors' : 'unknown',
    })

    for (const srcId of st.edgesFrom ?? []) {
      edges.push({
        from: srcId,
        to: st.id,
        label: st.edgeLabel,
        dashed: st.isDashedEdge,
      })
    }
  }

  return {
    domainFamily: famMeta.id,
    domainLabel: famMeta.label,
    subfamilyId: opts.entry.id,
    subfamilyTitle: opts.entry.title,
    inputLabel: famMeta.defaultInput,
    outputLabel: famMeta.defaultOutput,
    nodes,
    edges,
  }
}
