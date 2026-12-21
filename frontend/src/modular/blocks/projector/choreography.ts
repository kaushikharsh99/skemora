import type { FlowStage, VisionPatchGrid } from '../../../engine/semantic/flowSimulation'
import type { WalkthroughStep } from '../../../engine/semantic/walkthroughSteps'
import type { ProjectorSpec } from '../../../engine/spec'
import { buildAttentionMatrix } from '../attention'
import type {
  BlockFlowContext,
  BlockFlowStageInput,
  BlockNarrationContext,
  BlockStageNarration,
  BlockWalkthroughContext,
} from '../types'
import type { ProjectorDetectedSpec } from './detect'

const fmt = (v: number | null | undefined) =>
  typeof v === 'number' && Number.isFinite(v) ? v.toLocaleString('en-US') : '?'

function fnv1a32(input: string): number {
  let hash = 0x811c9dc5
  for (let i = 0; i < input.length; i++) {
    hash ^= input.charCodeAt(i)
    hash = Math.imul(hash, 0x01000193)
  }
  return hash >>> 0
}

function projectorDesc(proj: ProjectorSpec, grid: VisionPatchGrid): { title: string; subtitle: string; formula: string } {
  const np = grid.numPatches
  const nm = grid.mergedTokens
  switch (proj.kind) {
    case 'qwen_spatial_merger':
      return {
        title: `${proj.spatial_merge_size}x${proj.spatial_merge_size} Spatial Merger`,
        subtitle: `Merges ${np} patches into ${nm} multimodal tokens`,
        formula: `MLP(RMSNorm(concat_${proj.spatial_merge_size}x${proj.spatial_merge_size}(Z_vis)))`,
      }
    case 'pixel_unshuffle_mlp':
      return {
        title: 'Pixel-Unshuffle + MLP Projector',
        subtitle: `Downsamples ${np} patches to ${nm} tokens (${proj.in_dim} -> ${proj.out_dim})`,
        formula: 'Linear2(GELU(Linear1(LN(PixelUnshuffle(Z_vis)))))',
      }
    case 'gemma3_avg_pool_proj':
      return {
        title: 'AvgPool2d + Linear Projector',
        subtitle: `Pools ${np} patches to ${nm} visual tokens`,
        formula: 'RMSNorm(AvgPool2d(Z_vis)) · W_mm',
      }
    case 'pixtral_patch_merger':
      return {
        title: 'Pixtral Patch Merger',
        subtitle: `Merges ${proj.spatial_merge_size}x${proj.spatial_merge_size} spatial blocks (${np} -> ${nm})`,
        formula: 'W_merge · RMSNorm(concat(Z_vis))',
      }
    case 'mlp2x_gelu':
      return {
        title: '2-Layer MLP Projector',
        subtitle: `Projects ${nm} visual tokens (${proj.in_dim} -> ${proj.out_dim})`,
        formula: 'W_2 · GELU(W_1 · Z_vis + b_1) + b_2',
      }
    default:
      return {
        title: 'Linear Multimodal Projector',
        subtitle: `Projects ${nm} visual tokens (${proj.in_dim} -> ${proj.out_dim})`,
        formula: 'W_mm · Z_vis',
      }
  }
}

export function buildProjectorFlowStages(detected: ProjectorDetectedSpec, ctx: BlockFlowContext): FlowStage[] {
  const p = detected.projector
  const grid = ctx.visionGrid
  if (!p || !grid) return []

  const { spec, layerIdx: L, resolveIds } = ctx
  const Lv = ctx.visionLayerIdx ?? 0
  const projAfter =
    ctx.isEncoder
      ? resolveIds(['enc_embed_tokens'])
      : spec.fusion?.strategy === 'cross_attention'
        ? resolveIds([`layer_${L}_cross_attention`, `layer_${L}_attention`])
        : resolveIds(['mm_fusion'])

  const pInfo = projectorDesc(p, grid)
  const stages: FlowStage[] = [
    {
      id: 'projector_merger',
      title: pInfo.title,
      subtitle: pInfo.subtitle,
      formula: pInfo.formula,
      role: 'adapter',
      animationKind: 'merger',
      targetNodeIds: resolveIds(['vision_projector']),
      edgeFlowFromIds: resolveIds(['vision_post_norm', `vision_layer_${Lv}_res2`]),
      edgeFlowToIds: projAfter,
      tensorShape: `[1, ${grid.mergedTokens}, ${p.out_dim}]`,
      minPreset: 1,
    },
  ]

  if (p.kind === 'qwen_spatial_merger' || p.kind === 'pixtral_patch_merger') {
    stages.push({
      id: 'proj_spatial_merge',
      title: `Spatial Merge (${p.spatial_merge_size}x${p.spatial_merge_size})`,
      subtitle: `${grid.numPatches} patches -> ${grid.mergedTokens} tokens (${detected.vision?.hidden_size ?? p.in_dim} -> ${p.in_dim})`,
      formula: `reshape([B, H/${p.spatial_merge_size}, W/${p.spatial_merge_size}, ${p.in_dim}])`,
      role: 'adapter',
      animationKind: 'merger',
      targetNodeIds: resolveIds(['proj_spatial_merge', 'proj_norm'], ['vision_projector']),
      edgeFlowFromIds: resolveIds(['vision_post_norm', `vision_layer_${Lv}_res2`]),
      edgeFlowToIds: resolveIds(['proj_fc1', 'proj_linear'], ['vision_projector']),
      tensorShape: `[1, ${grid.mergedTokens}, ${p.in_dim}]`,
      minPreset: 2,
    })
  } else if (p.kind === 'pixel_unshuffle_mlp') {
    stages.push({
      id: 'proj_pixel_unshuffle',
      title: '2x2 Pixel-Unshuffle',
      subtitle: `${grid.numPatches} -> ${grid.mergedTokens} tokens (${detected.vision?.hidden_size ?? p.in_dim} -> ${p.in_dim})`,
      formula: 'PixelUnshuffle(Z_vis, r=0.5)',
      role: 'adapter',
      animationKind: 'merger',
      targetNodeIds: resolveIds(['proj_pixel_unshuffle', 'proj_norm'], ['vision_projector']),
      edgeFlowFromIds: resolveIds(['vision_post_norm', `vision_layer_${Lv}_res2`]),
      edgeFlowToIds: resolveIds(['proj_fc1'], ['vision_projector']),
      tensorShape: `[1, ${grid.mergedTokens}, ${p.in_dim}]`,
      minPreset: 2,
    })
  } else if (p.kind === 'gemma3_avg_pool_proj') {
    stages.push({
      id: 'proj_avg_pool',
      title: `AvgPool2d (${p.spatial_merge_size}x${p.spatial_merge_size})`,
      subtitle: `${grid.numPatches} -> ${grid.mergedTokens} visual tokens`,
      formula: `AvgPool2d(Z_vis, k=${p.spatial_merge_size})`,
      role: 'adapter',
      animationKind: 'merger',
      targetNodeIds: resolveIds(['proj_avg_pool', 'proj_norm'], ['vision_projector']),
      edgeFlowFromIds: resolveIds(['vision_post_norm', `vision_layer_${Lv}_res2`]),
      edgeFlowToIds: resolveIds(['proj_linear'], ['vision_projector']),
      tensorShape: `[1, ${grid.mergedTokens}, ${p.in_dim}]`,
      minPreset: 2,
    })
  }

  if (p.kind === 'qwen_spatial_merger' || p.kind === 'pixel_unshuffle_mlp' || p.kind === 'mlp2x_gelu' || p.kind === 'pixtral_patch_merger') {
    stages.push({
      id: 'proj_mlp',
      title: 'Projector 2-Layer MLP',
      subtitle: `${p.in_dim} -> ${p.hidden_dim ?? p.out_dim} -> ${p.out_dim}`,
      formula: 'W_2 · GELU(W_1 · Z_merged)',
      role: 'adapter',
      animationKind: 'merger',
      targetNodeIds: resolveIds(['proj_fc1', 'proj_act', 'proj_fc2'], ['vision_projector']),
      edgeFlowFromIds: resolveIds(['proj_spatial_merge', 'proj_pixel_unshuffle'], ['vision_projector']),
      edgeFlowToIds: projAfter,
      tensorShape: `[1, ${grid.mergedTokens}, ${p.out_dim}]`,
      minPreset: 2,
    })
  } else {
    stages.push({
      id: 'proj_linear',
      title: 'Projector Linear Alignment',
      subtitle: `${p.in_dim} -> ${p.out_dim}`,
      formula: 'W_mm · Z_merged',
      role: 'adapter',
      animationKind: 'merger',
      targetNodeIds: resolveIds(['proj_linear'], ['vision_projector']),
      edgeFlowFromIds: resolveIds(['proj_avg_pool', 'proj_spatial_merge'], ['vision_projector']),
      edgeFlowToIds: projAfter,
      tensorShape: `[1, ${grid.mergedTokens}, ${p.out_dim}]`,
      minPreset: 2,
    })
  }

  return stages
}

export function buildVlmFusionFlowStages(detected: ProjectorDetectedSpec, ctx: BlockFlowContext): FlowStage[] {
  const { spec, layerIdx: L, resolveIds } = ctx
  const grid = ctx.visionGrid
  const fusion = detected.fusion
  if (!grid || !fusion) return []

  const tokenLabels = ctx.tokens ?? ['a', 'b']
  const prompt = ctx.prompt ?? ''

  if (ctx.isCrossAttnFusion || fusion.strategy === 'cross_attention') {
    const crossLayerIdx = fusion.cross_attention_layers.includes(L)
      ? L
      : (fusion.cross_attention_layers[0] ?? L)
    const crossTargets = resolveIds(
      [`layer_${L}_cross_attention`, 'vision_projector'],
      [`layer_${L}_attention`, 'vision_projector'],
    )
    const crossLabelsRow = tokenLabels.slice(0, 6)
    const nVisCols = Math.min(6, Math.max(2, grid.mergedTokens))
    const crossLabelsCol = Array.from({ length: nVisCols }, (_, i) => `V${i}`)
    const crossMatrix = buildAttentionMatrix({
      size: Math.max(2, crossLabelsRow.length),
      mask: 'cross_attention',
      seed: fnv1a32(`${spec.name}:cross:${crossLayerIdx}:${prompt}`),
      rowLabels: crossLabelsRow.length >= 2 ? crossLabelsRow : ['t0', 't1'],
      colLabels: crossLabelsCol,
    })
    return [
      {
        id: 'cross_attention',
        title: `Cross-Attention Bus (${fusion.cross_attention_layers.length} layers)`,
        subtitle: `Injects ${grid.mergedTokens} visual K,V tokens into decoder layers [${fusion.cross_attention_layers.join(', ')}]`,
        formula: 'X_txt + tanh(gate) · Softmax(Q_txt · K_vis^T / sqrt(d)) · V_vis',
        role: 'adapter',
        animationKind: 'softmax',
        targetNodeIds: crossTargets,
        edgeFlowFromIds: resolveIds(['vision_projector', 'embed_tokens']),
        edgeFlowToIds: resolveIds([`layer_${L}_norm1`, `layer_${L}_attention`]),
        tensorShape: `[1, ${tokenLabels.length}, ${spec.hidden_size}] <- [1, ${grid.mergedTokens}, ${spec.hidden_size}]`,
        attentionMatrix: crossMatrix,
        minPreset: 1,
      },
    ]
  }

  return [
    {
      id: 'mm_fusion',
      title: 'Multimodal Token Fusion',
      subtitle: `Combines ${grid.mergedTokens} visual + ${tokenLabels.length} text tokens = ${grid.mergedTokens + tokenLabels.length} sequence`,
      formula: fusion.image_token_bidirectional
        ? 'H_0 = Scatter(Z_vis_prefix_bidir, E_txt)'
        : 'H_0 = Scatter(Z_vis, E_txt[<image>])',
      role: 'adapter',
      animationKind: 'merger',
      targetNodeIds: resolveIds(['mm_fusion']),
      edgeFlowFromIds: resolveIds(['vision_projector', 'embed_tokens']),
      edgeFlowToIds: resolveIds([`layer_${L}_norm1`]),
      tensorShape: `[1, ${grid.mergedTokens + tokenLabels.length}, ${spec.hidden_size}]`,
      minPreset: 1,
    },
  ]
}

export function buildProjectorWalkthroughSteps(
  detected: ProjectorDetectedSpec,
  ctx: BlockWalkthroughContext,
): WalkthroughStep[] {
  const proj = detected.projector
  if (!proj) return []
  const m = proj.spatial_merge_size
  return [
    {
      id: 'tour_projector',
      phase: 'Multimodal Bridge',
      title: `Projector & Spatial Merger (${proj.kind.replace(/_/g, ' ')})`,
      nodeId: ctx.projectorNodeId,
      component: 'projector',
      summary: `Aligns vision features (${proj.in_dim}) into the LLM hidden space (D_llm=${proj.out_dim})${m > 1 ? ` while merging ${m}×${m} patches (${m * m}:1 token compression)` : ''}.`,
      formula:
        m > 1
          ? `PatchMerge([N_p, D_v]) → [N_p/${m * m}, ${proj.in_dim}] → MLP → [N_merged, ${proj.out_dim}]`
          : `Projector: [${proj.in_dim}] → [${proj.out_dim}]`,
      inputShape: `[B, N_vis, ${detected.vision?.hidden_size ?? proj.in_dim}]`,
      outputShape: `[B, ${proj.tokens_per_image ?? 'N_merged'}, ${proj.out_dim}]`,
      pills: [
        ...(m > 1 ? [{ label: `${m}×${m} Merge`, role: 'adapter' as const }] : [{ label: proj.kind.replace(/_/g, ' '), role: 'adapter' as const }]),
        { label: `D_llm=${proj.out_dim}`, role: 'dim' },
      ],
      tensors: ctx.projectorTensors ?? [],
      flopsPerToken: 2 * proj.in_dim * (proj.hidden_dim ?? proj.out_dim),
      kvCacheBytesPerToken: 0,
      previewMatrix: ctx.projectorPreviewMatrix,
    },
  ]
}

export function narrateProjectorStage(
  detected: ProjectorDetectedSpec,
  stage: BlockFlowStageInput,
  ctx: BlockNarrationContext,
): BlockStageNarration | null {
  const { spec } = ctx
  const H = detected.hiddenSize
  const v = detected.vision
  const grid = ctx.grid
  const Np = grid ? grid.numPatches + (grid.hasCls ? 1 : 0) + (grid.numRegisters || 0) : v?.num_patches ?? 0

  switch (stage.id) {
    case 'projector_merger':
    case 'proj_spatial_merge':
    case 'proj_pixel_unshuffle':
    case 'proj_avg_pool':
    case 'proj_mlp':
    case 'proj_linear':
      return {
        chapter: 'Projector',
        headline: 'Translate image features into "word" space',
        body: [
          detected.projector?.kind === 'gemma3_avg_pool_proj'
            ? `2D average pooling (${detected.projector.spatial_merge_size} x ${detected.projector.spatial_merge_size} window) downsamples ${fmt(Np)} patches down to ${fmt(grid?.mergedTokens)} image tokens, followed by mm_soft_emb_norm.`
            : detected.projector && detected.projector.spatial_merge_size > 1
              ? `Neighboring ${detected.projector.spatial_merge_size} x ${detected.projector.spatial_merge_size} patches are merged into one token, cutting ${fmt(Np)} patches down to ${fmt(grid?.mergedTokens)} image tokens.`
              : 'The vision features are selected for the language model.',
          `A small learned network then maps them to ${fmt(detected.projector?.out_dim ?? H)} numbers each, the same width as the text embeddings, so the language model can read them like words.`,
        ],
        legend: [
          { role: 'adapter', text: 'Pink projector tensors between the two towers.' },
          { role: 'weight', text: 'Blue projector weights.' },
        ],
      }
    case 'mm_fusion':
    case 'cross_attention':
      if (stage.id === 'cross_attention' && spec.modality === 'encoder_decoder') {
        return null
      }
      const mrope = spec.fusion?.mrope_section
      return {
        chapter: 'Fusion',
        headline: stage.id === 'cross_attention' ? 'Text attends to the image' : 'Image tokens join the sentence',
        body: [
          stage.id === 'cross_attention'
            ? 'Selected decoder layers get extra cross-attention: text queries look up keys and values computed from the image.'
            : `The ${fmt(grid?.mergedTokens)} image tokens are inserted where the <image> placeholder sits, and from now on the language model treats them like any other tokens.`,
          ...(mrope ? [`M-RoPE allocates [${mrope.join(', ')}] rotational channels across (temporal, height, width) axes.`] : []),
        ],
        legend: [{ role: 'adapter', text: 'Pink arrow from the projector into the text column.' }],
        analogy: mrope
          ? `3D M-RoPE splits rotary dimensions [${mrope.join('/')}] across time, row, and col so visual grid coordinates stay intact inside the LLM.`
          : spec.fusion?.image_token_bidirectional
            ? 'Image tokens can attend to one another bidirectionally while causal text still attends left-to-right.'
            : 'Like translating a photo caption into token IDs and placing them right inside the prompt stream.',
      }
    default:
      return null
  }
}
