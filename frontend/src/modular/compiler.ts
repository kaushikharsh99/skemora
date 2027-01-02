/**
 * Single Entrypoint Modular Model Compiler (`src/modular/compiler.ts`).
 *
 * Compiles dual-source `ModelEvidence` (SafeTensors physical truth + `config.json` runtime scalars)
 * into ONE unified `CompiledModelScene` consumed identically by:
 *   - `DiagramView` (Layer 0 AND `selectedLayer > 0`)
 *   - Focus Mode & Weight Inspector
 *   - 4-Mode SVG / PNG Export (`api.ts`)
 *   - 2D Walkthrough Cards (`TourStepVisual`) AND 3D Atlas (`Scene3DCanvas`)
 */
import { buildFlowTimeline, type FlowTimelineOptions } from '../engine/semantic/flowSimulation'
import { renderSemanticDiagram } from '../engine/semantic/render'
import { buildSemanticTree } from '../engine/semantic/tree'
import type { DetailPreset, DiagramLayout, SemanticNode, WorkspaceState } from '../engine/semantic/types'
import { getWalkthroughSteps } from '../engine/semantic/walkthroughSteps'
import { computeKvCachePerTokenBytes, estimateTextParams, parseConfig, UnsupportedConfigError, verifySpecAgainstTensors, type ArchSpec } from '../engine/spec'
import { computeEffectiveQuantSummary } from '../engine/quantization'
import { bindAdapterToTensors, inferAdapterConfigFromTensors, parseAdapterConfig } from '../engine/adapters'
import { buildStructuralArchSpec } from '../engine/structural/structuralGraph'
import type { AtlasOptions } from '../visualization/diagram/atlas/core'
import { narrateStage } from '../visualization/diagram/scene3dNarration'
import './primitives'
import './archetypes'
import './grammar'
import { buildSpecAtlas } from './archetypes/llm/shared'
import { resolveArchetypeForEvidence } from './archetypes/registry'
import type { ArchetypeContext } from './archetypes/types'
import { applyCustomShowcaseToSpec, resolveShowcaseSync } from './custom/registry'
import { detectArchitectureFromEvidence, synthesizeDay0TransformerConfig } from './evidence/classifier'
import type { CompiledModelScene, ExportRenderMode, ModelEvidence } from './evidence/types'
import { collectDeclarativeBranches, matchDeclarativeArchitecture } from './grammar'
import { resolveMatchingPrimitives } from './primitives/registry'
import { computeVaeLatentChannels } from './blocks/vae/detect'
import { computeVaeDownsampleFactor } from './primitives/generative'
import { solveDiagramLayout } from './solvers'
import { compileBlockGraph } from './graph'
import { buildDataProbe, directChoreography, directFlowTimeline } from './choreography'

function resolveEffectiveRawConfig(evidence: ModelEvidence): Record<string, any> | null {
  if (evidence.rawConfig) return evidence.rawConfig
  if (evidence.modelIndex) {
    const tf = evidence.subConfigs.transformer ?? evidence.subConfigs.unet ?? {}
    const heads = Number(tf.num_attention_heads ?? 0)
    const headDim = Number(tf.attention_head_dim ?? 0)
    const derivedHidden = tf.hidden_size ?? (heads > 0 && headDim > 0 ? heads * headDim : undefined)
    return {
      ...tf,
      ...(derivedHidden ? { hidden_size: derivedHidden } : {}),
      _class_name: evidence.modelIndex._class_name ?? tf._class_name,
    }
  }
  if (evidence.subConfigs.transformer) return evidence.subConfigs.transformer
  if (evidence.subConfigs.unet) return evidence.subConfigs.unet
  if (evidence.subConfigs.text_config) return evidence.subConfigs.text_config
  if (evidence.subConfigs.vision_config) return evidence.subConfigs.vision_config
  return synthesizeDay0TransformerConfig(evidence)
}

/**
 * Overlays SafeTensors physical ground truth onto `ArchSpec` while strictly preserving
 * `config.json` runtime scalars (`num_attention_heads`, `num_key_value_heads`, `head_dim`,
 * `experts_per_tok`, `rope_theta`, `context_length`, `sliding_window`, `vision`, `projector`, `fusion`).
 */
function fusePhysicalEvidenceIntoSpec(spec: ArchSpec, evidence: ModelEvidence): ArchSpec {
  const alg = evidence.algebra
  const sch = evidence.schedule
  const next: ArchSpec = { ...spec }

  // Fill physical layer count from SafeTensors when config.json omitted num_layers
  if (sch.layerCount > 0 && (!next.num_layers || next.num_layers <= 0) && next.modality !== 'vision' && next.modality !== 'encoder_decoder') {
    next.num_layers = sch.layerCount
  }

  // Fill only missing dims from SafeTensors shapes; never overwrite real config.json scalars
  const hadMissing = Boolean(next.missing_dims && next.missing_dims.length > 0)
  if ((!next.hidden_size || next.hidden_size <= 0) && alg.hiddenSize) {
    next.hidden_size = alg.hiddenSize
  }
  if (!next.vocab_size && alg.vocabSize) {
    next.vocab_size = alg.vocabSize
  }
  if ((!next.intermediate_size || next.intermediate_size <= 0) && alg.intermediateSize) {
    next.intermediate_size = alg.intermediateSize
  }

  if (next.attention) {
    const nextAttn = { ...next.attention }
    if (!nextAttn.num_heads && alg.numAttentionHeads) nextAttn.num_heads = alg.numAttentionHeads
    if (!nextAttn.num_kv_heads && alg.numKvHeads) nextAttn.num_kv_heads = alg.numKvHeads
    if (!nextAttn.head_dim && alg.headDim) nextAttn.head_dim = alg.headDim
    if (alg.hasQkNorm) nextAttn.qk_norm = true
    if (alg.hasAttnBias) nextAttn.attention_bias = true
    if (alg.qkvFused) nextAttn.qkv_fused = true
    if (nextAttn.mla) {
      nextAttn.mla = {
        ...nextAttn.mla,
        ...(nextAttn.mla.kv_lora_rank ? {} : alg.kvLoraRank ? { kv_lora_rank: alg.kvLoraRank } : {}),
        ...(nextAttn.mla.q_lora_rank ? {} : alg.qLoraRank ? { q_lora_rank: alg.qLoraRank } : {}),
      }
    }
    next.attention = nextAttn
  }
  if (hadMissing && next.missing_dims) {
    next.missing_dims = next.missing_dims.filter(dim => {
      if (dim === 'num_attention_heads') return !(next.attention?.num_heads > 0)
      if (dim === 'intermediate_size') return !(next.intermediate_size > 0)
      if (dim === 'vocab_size') return !(next.vocab_size && next.vocab_size > 0)
      return true
    })
    if (next.missing_dims.length === 0) {
      delete next.missing_dims
      const dt = (next.kv_cache_dtype || 'BF16').toUpperCase()
      const bytes = dt === 'F32' ? 4 : dt === 'F64' ? 8 : dt === 'F8_E4M3' || dt === 'F8_E5M2' ? 1 : 2
      estimateTextParams(next, bytes, next.kv_cache_dtype ?? 'BF16', next.kv_cache_dtype_assumed ?? true)
      next.param_source = 'config_estimate'
    }
  }

  // Reconcile MoE physical expert counts + dense warmup prefix detected from SafeTensors weight_map
  if (alg.routedExperts && alg.routedExperts > 1) {
    const existingMoe = next.moe
    next.is_moe = true
    next.moe = {
      num_experts: alg.routedExperts,
      experts_per_tok: existingMoe?.experts_per_tok ?? alg.topK ?? 2,
      shared_experts: existingMoe?.shared_experts ?? alg.sharedExperts ?? 0,
      moe_intermediate_size: existingMoe?.moe_intermediate_size || alg.moeIntermediateSize || next.intermediate_size,
      shared_expert_intermediate_size:
        existingMoe?.shared_expert_intermediate_size ?? alg.sharedExpertIntermediateSize ?? null,
      dense_layers:
        existingMoe?.dense_layers && existingMoe.dense_layers > 0
          ? existingMoe.dense_layers
          : sch.densePrefixCount,
      ...(existingMoe?.decoder_sparse_step ? { decoder_sparse_step: existingMoe.decoder_sparse_step } : {}),
      ...(existingMoe?.mlp_only_layers ? { mlp_only_layers: existingMoe.mlp_only_layers } : {}),
    }
  }

  if (alg.tiedEmbeddings && !next.tied_embeddings && evidence.safeTensorsSource !== 'none') {
    next.tied_embeddings = alg.tiedEmbeddings
  }

  const quantSummary = computeEffectiveQuantSummary(evidence.inventory.tensors, evidence.rawConfig)
  if (quantSummary) {
    next.quantization = next.quantization
      ? {
          ...next.quantization,
          ...quantSummary.info,
          method: next.quantization.method || quantSummary.info.method,
          bits: next.quantization.bits ?? quantSummary.info.bits,
          groupSize: next.quantization.groupSize ?? quantSummary.info.groupSize,
        }
      : quantSummary.info
    // Do not treat quantized weight precision as confirmed runtime KV cache precision.
    if (next.kv_cache_dtype_assumed) {
      next.kv_cache_per_token_bytes = computeKvCachePerTokenBytes(next, 2)
    }
  } else if (alg.isQuantizedFp8 && !next.quantization) {
    next.quantization = { method: 'fp8', bits: 8 }
    if (next.kv_cache_dtype_assumed) {
      next.kv_cache_per_token_bytes = computeKvCachePerTokenBytes(next, 2)
    }
  }

  const parsedAdapter =
    parseAdapterConfig(evidence.adapterConfig, evidence.repoId) ??
    inferAdapterConfigFromTensors(evidence.inventory.tensors.map(t => t.name), evidence.repoId)
  if (parsedAdapter) {
    next.adapterOverlay = bindAdapterToTensors(parsedAdapter, evidence.inventory.tensors, {
      baseTotalParams: next.verified_params ?? next.total_params,
    })
  }

  const vaeCfg = evidence.subConfigs.vae ?? evidence.rawConfig?.vae_config ?? null
  const vaeFactor = computeVaeDownsampleFactor(vaeCfg)
  if (vaeCfg?.block_out_channels || next.subfamilyGraph?.nodes.some(n => /vae|unet|dit|latent/i.test(n.id))) {
    next.vae_downsample_factor = vaeFactor
  }
  const vaeLatentChannels = computeVaeLatentChannels(vaeCfg) ?? computeVaeLatentChannels(evidence.rawConfig)
  if (vaeLatentChannels !== null) {
    next.vae_latent_channels = vaeLatentChannels
  }
  if (vaeFactor !== 8 && next.subfamilyGraph) {
    const rewriteVaeText = (text: string) =>
      text
        .replace(/\bH\/8\b/g, `H/${vaeFactor}`)
        .replace(/\bW\/8\b/g, `W/${vaeFactor}`)
        .replace(/\b8x(?=\s+(?:spatial|downsample|upsample|vae|latent|compress|scale))/gi, `${vaeFactor}x`)
    next.subfamilyGraph = {
      ...next.subfamilyGraph,
      nodes: next.subfamilyGraph.nodes.map(node =>
        node.componentKind === 'vae_encoder' ||
        node.componentKind === 'vae_decoder' ||
        /vae|latent|unet/i.test(node.id)
          ? {
              ...node,
              shapeStr: rewriteVaeText(node.shapeStr),
              formula: rewriteVaeText(node.formula),
              summary: rewriteVaeText(node.summary),
              subModules: node.subModules.map(rewriteVaeText),
            }
          : node
      ),
    }
  }

  return next
}

export function compileModelScene(evidence: ModelEvidence): CompiledModelScene {
  const detection = detectArchitectureFromEvidence(evidence)
  const effectiveCfg = resolveEffectiveRawConfig(evidence)
  const tensors = evidence.inventory.tensors

  let rawSpec: ArchSpec
  if (effectiveCfg) {
    try {
      rawSpec = parseConfig(effectiveCfg, evidence.repoId, {
        modelIndex: evidence.modelIndex,
        modulesJson: evidence.modulesJson,
        adapterConfig: evidence.adapterConfig,
        tensors,
        pipelineTag: evidence.repoMeta?.pipelineTag ?? null,
        libraryName: evidence.repoMeta?.libraryName ?? null,
      })
    } catch (err) {
      if (!(err instanceof UnsupportedConfigError)) {
        throw err
      }
      const day0Cfg = tensors.length > 0 ? synthesizeDay0TransformerConfig(evidence) : null
      if (day0Cfg) {
        rawSpec = parseConfig(day0Cfg, evidence.repoId, {
          modelIndex: evidence.modelIndex,
          modulesJson: evidence.modulesJson,
          adapterConfig: evidence.adapterConfig,
          tensors,
          pipelineTag: evidence.repoMeta?.pipelineTag ?? null,
          libraryName: evidence.repoMeta?.libraryName ?? null,
        })
      } else if (tensors.length > 0) {
        rawSpec = buildStructuralArchSpec(evidence.repoId, tensors, {
          rawConfig: effectiveCfg,
          modelIndex: evidence.modelIndex,
          modulesJson: evidence.modulesJson,
          adapterConfig: evidence.adapterConfig,
          coverage: evidence.inventory.coverage,
          isLocal: evidence.safeTensorsSource === 'local',
          pipelineTag: evidence.repoMeta?.pipelineTag ?? null,
          libraryName: evidence.repoMeta?.libraryName ?? null,
        })
      } else {
        throw err
      }
    }
  } else if (tensors.length > 0) {
    rawSpec = buildStructuralArchSpec(evidence.repoId, tensors, {
      rawConfig: null,
      modelIndex: evidence.modelIndex,
      modulesJson: evidence.modulesJson,
      adapterConfig: evidence.adapterConfig,
      coverage: evidence.inventory.coverage,
      isLocal: evidence.safeTensorsSource === 'local',
      pipelineTag: evidence.repoMeta?.pipelineTag ?? null,
      libraryName: evidence.repoMeta?.libraryName ?? null,
    })
  } else {
    rawSpec = parseConfig({}, evidence.repoId, {
      modelIndex: evidence.modelIndex,
      modulesJson: evidence.modulesJson,
      adapterConfig: evidence.adapterConfig,
      tensors,
      pipelineTag: evidence.repoMeta?.pipelineTag ?? null,
      libraryName: evidence.repoMeta?.libraryName ?? null,
    })
  }

  const initialFusedSpec = fusePhysicalEvidenceIntoSpec(rawSpec, evidence)
  const showcase = resolveShowcaseSync(evidence.repoId)
  const declarativeSpec = matchDeclarativeArchitecture(evidence)
  const isStructuralFallback = rawSpec.modality === 'structural'
  const primitives = resolveMatchingPrimitives(evidence, initialFusedSpec)
  const archetype = isStructuralFallback ? undefined : resolveArchetypeForEvidence(evidence, detection)

  const preCtx: ArchetypeContext = {
    evidence,
    detection,
    rawSpec,
    fusedSpec: initialFusedSpec,
    primitives,
  }
  const archRefined = archetype?.refineSpec ? archetype.refineSpec(preCtx) : initialFusedSpec
  const withShowcase = applyCustomShowcaseToSpec(archRefined, showcase, preCtx)
  const mergedBranches = collectDeclarativeBranches(declarativeSpec, withShowcase.side_branches)
  const archSpec: ArchSpec =
    mergedBranches.length > 0 ? { ...withShowcase, side_branches: mergedBranches } : withShowcase
  const ctx: ArchetypeContext = {
    ...preCtx,
    fusedSpec: archSpec,
    primitives: resolveMatchingPrimitives(evidence, archSpec),
  }

  if (tensors.length > 0) {
    verifySpecAgainstTensors(archSpec, tensors, evidence.inventory.coverage)
  }

  const blockGraph = compileBlockGraph(evidence, detection, archSpec)

  const attachCanonicalTensors = (node: SemanticNode): SemanticNode => {
    const bound = blockGraph.tensorBindingsByNodeId[node.id]
    const nextTensors =
      node.tensors && node.tensors.length > 0
        ? node.tensors
        : bound && bound.length > 0
          ? bound.slice(0, 12).map(t => ({
              name: t.name,
              shape: t.shape,
              dtype: t.dtype,
              numel: t.numel,
              bytes: t.bytes,
              shard: t.shard,
            }))
          : node.tensors
    const nextChildren = node.children?.map(attachCanonicalTensors)
    if (nextTensors === node.tensors && nextChildren === node.children) return node
    return {
      ...node,
      ...(nextTensors ? { tensors: nextTensors } : {}),
      ...(nextChildren ? { children: nextChildren } : {}),
    }
  }

  const treeCache = new Map<string, SemanticNode>()
  const buildSemanticTreeForLayer = (selectedLayer: number, selectedVisionLayer = 0): SemanticNode => {
    const key = `${selectedLayer}:${selectedVisionLayer}`
    let hit = treeCache.get(key)
    if (!hit) {
      const rawTree = archetype
        ? archetype.buildSemanticTree(ctx, selectedLayer, selectedVisionLayer)
        : buildSemanticTree(archSpec, tensors, selectedLayer, selectedVisionLayer)
      hit = attachCanonicalTensors(rawTree)
      treeCache.set(key, hit)
    }
    return hit
  }

  const computeLayout = (state: WorkspaceState): DiagramLayout => {
    const tree = buildSemanticTreeForLayer(state.selectedLayer, state.selectedVisionLayer ?? 0)
    return archetype
      ? archetype.computeLayout(tree, ctx, state)
      : solveDiagramLayout({
          root: tree,
          spec: archSpec,
          state,
          schedule: evidence.schedule,
          archetypeId: detection.archetypeId,
        })
  }

  const renderSvg = (state: WorkspaceState, interactive = false): string => {
    const layout = computeLayout(state)
    return renderSemanticDiagram(layout, archSpec, state, {
      interactive,
      selectedNodeId: state.selectedNodeId,
      focusedNodeId: state.focusedNodeId,
    })
  }

  const buildAtlas = (opts: AtlasOptions) => {
    const atlasOpts: AtlasOptions = { ...opts, blockGraph }
    return archetype ? archetype.buildAtlas(ctx, atlasOpts) : buildSpecAtlas(archSpec, atlasOpts)
  }

  const highlightBlockIds = declarativeSpec?.storyOverrides?.highlightBlockIds ?? []

  const buildTimeline = (opts: FlowTimelineOptions) => {
    const tree = buildSemanticTreeForLayer(opts.selectedLayer, opts.selectedVisionLayer)
    const state: WorkspaceState = {
      preset: opts.preset ?? 2,
      expandedIds: new Set(),
      collapsedIds: new Set(),
      selectedLayer: opts.selectedLayer,
      selectedVisionLayer: opts.selectedVisionLayer,
      activeStage: 'all',
      selectedNodeId: null,
      focusedNodeId: null,
    }
    const layout = computeLayout(state)
    const rawStages = archetype
      ? archetype.buildFlowTimeline(ctx, tree, layout, opts)
      : buildFlowTimeline(archSpec, tree, layout, opts)
    return directFlowTimeline(rawStages, archSpec, highlightBlockIds)
  }

  const getSteps = (preset: DetailPreset, selectedLayer: number, selectedVisionLayer: number) => {
    const tree = buildSemanticTreeForLayer(selectedLayer, selectedVisionLayer)
    const state: WorkspaceState = {
      preset,
      expandedIds: new Set(),
      collapsedIds: new Set(),
      selectedLayer,
      selectedVisionLayer,
      activeStage: 'all',
      selectedNodeId: null,
      focusedNodeId: null,
    }
    const layout = computeLayout(state)
    return archetype
      ? archetype.getWalkthroughSteps(ctx, tree, layout, preset, selectedLayer, selectedVisionLayer)
      : getWalkthroughSteps(archSpec, tree, layout, preset, selectedLayer, selectedVisionLayer)
  }

  const exportAll4Modes = (
    workspaceOverrides?: Partial<WorkspaceState>
  ): Record<ExportRenderMode, { layout: DiagramLayout; svg: string }> => {
    const selectedLayer = workspaceOverrides?.selectedLayer ?? 0
    const selectedVisionLayer = workspaceOverrides?.selectedVisionLayer ?? 0
    const activeStage = workspaceOverrides?.activeStage ?? 'all'
    const base = (p: DetailPreset, custom = false): WorkspaceState => ({
      preset: p,
      expandedIds: custom ? (workspaceOverrides?.expandedIds ?? new Set()) : new Set(),
      collapsedIds: custom ? (workspaceOverrides?.collapsedIds ?? new Set()) : new Set(),
      selectedLayer,
      selectedVisionLayer,
      activeStage,
      selectedNodeId: null,
      focusedNodeId: custom ? (workspaceOverrides?.focusedNodeId ?? null) : null,
    })
    const mk = (st: WorkspaceState) => {
      const layout = computeLayout(st)
      const svg = renderSemanticDiagram(layout, archSpec, st, {
        interactive: false,
        focusedNodeId: st.focusedNodeId,
      })
      return { layout, svg }
    }
    return {
      workspace: mk(base(workspaceOverrides?.preset ?? 1, true)),
      preset1: mk(base(1)),
      preset2: mk(base(2)),
      preset3: mk(base(3)),
    }
  }

  const buildChoreography = (opts: FlowTimelineOptions) =>
    directChoreography({
      stages: buildTimeline(opts),
      blockGraph,
      spec: archSpec,
      highlightBlockIds,
    }).steps

  const buildDataProbeForScene = (opts?: Partial<FlowTimelineOptions>) => {
    const timeline = buildTimeline({
      prompt: opts?.prompt ?? 'The capital of France is',
      preset: opts?.preset ?? 2,
      selectedLayer: opts?.selectedLayer ?? 0,
      selectedVisionLayer: opts?.selectedVisionLayer ?? 0,
      imagePreset: opts?.imagePreset,
    })
    return buildDataProbe(archSpec, timeline, blockGraph)
  }

  let cachedDefaultProbe: ReturnType<typeof buildDataProbe> | null = null
  const getDefaultDataProbe = () => {
    if (!cachedDefaultProbe) cachedDefaultProbe = buildDataProbeForScene()
    return cachedDefaultProbe
  }

  return {
    modelId: evidence.repoId,
    evidence,
    detection,
    archSpec,
    blockGraph,
    tensors,
    curationLevel: detection.level,
    buildSemanticTreeForLayer,
    computeLayout,
    renderSvg,
    buildAtlas,
    buildFlowTimeline: buildTimeline,
    buildChoreography,
    get dataProbe() {
      return getDefaultDataProbe()
    },
    buildDataProbe: buildDataProbeForScene,
    getWalkthroughSteps: getSteps,
    narrateStage: (stage, narrCtx) => {
      const base = archetype
        ? archetype.narrateStage(ctx, stage, narrCtx)
        : narrateStage(stage, { spec: archSpec, ...narrCtx })
      const declOv = declarativeSpec?.storyOverrides?.stageNarrations?.[stage.id]
      const ov =
        showcase?.narrationOverrides?.[stage.id] ??
        Object.entries(showcase?.narrationOverrides ?? {}).find(([k]) => stage.id.startsWith(k))?.[1]
      const merged = declOv
        ? {
            ...base,
            ...(declOv.chapter ? { chapter: declOv.chapter } : {}),
            ...(declOv.headline ? { headline: declOv.headline } : {}),
            ...(declOv.body ? { body: declOv.body } : {}),
            ...(declOv.analogy ? { analogy: declOv.analogy } : {}),
          }
        : base
      if (!ov) return merged
      return {
        ...merged,
        ...(ov.headline ? { headline: ov.headline } : {}),
        ...(ov.summary ? { body: [ov.summary, ...merged.body.slice(1)] } : {}),
        ...(ov.formula ? { formula: ov.formula } : {}),
        ...(ov.analogy ? { analogy: ov.analogy } : {}),
      }
    },
    exportAll4Modes,
  }
}
