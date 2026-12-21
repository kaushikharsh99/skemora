import type { AttentionMaskKind, FlowPrediction, FlowStage } from '../../../engine/semantic/flowSimulation'
import type { VisionSpec } from '../../../engine/spec'
import type { WalkthroughStep } from '../../../engine/semantic/walkthroughSteps'
import { buildAttentionMatrix } from '../attention'
import type {
  BlockFlowContext,
  BlockFlowStageInput,
  BlockNarrationContext,
  BlockStageNarration,
  BlockWalkthroughContext,
} from '../types'
import type { VisionTowerDetectedSpec } from './detect'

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

function longestToken(tokens: string[]): string {
  const best = [...tokens].map(t => t.trim()).filter(Boolean).sort((a, b) => b.length - a.length)[0]
  return best ? `"${best}"` : 'an earlier token'
}

export function buildVisionPredictions(vision: VisionSpec): FlowPrediction[] {
  if (vision.head_type === 'classifier') {
    return [
      { label: 'tabby cat', prob: 0.62 },
      { label: 'tiger cat', prob: 0.18 },
      { label: 'Egyptian cat', prob: 0.11 },
      { label: 'lynx', prob: 0.05 },
      { label: 'Siamese cat', prob: 0.04 },
    ]
  }
  if (vision.head_type === 'projection') {
    return [
      { label: 'a photo of a subject', prob: 0.48 },
      { label: 'close-up studio shot', prob: 0.23 },
      { label: 'natural daylight scene', prob: 0.14 },
      { label: 'textured foreground', prob: 0.09 },
      { label: 'high-contrast object', prob: 0.06 },
    ]
  }
  return [
    { label: '[CLS] global feature', prob: 0.51 },
    { label: 'salient foreground', prob: 0.22 },
    { label: 'spatial structure', prob: 0.13 },
    { label: 'texture descriptor', prob: 0.09 },
    { label: 'background context', prob: 0.05 },
  ]
}

export function buildVisionTowerFlowStages(detected: VisionTowerDetectedSpec, ctx: BlockFlowContext): FlowStage[] {
  const { spec, resolveIds } = ctx
  const vision = detected.vision
  const grid = ctx.visionGrid
  if (!grid) return []

  const Lv = ctx.visionLayerIdx ?? ctx.layerIdx
  const isStandalone = ctx.isStandalone ?? detected.isStandalone
  const Dv = vision.hidden_size
  const Iv = vision.intermediate_size
  const vHeads = vision.attention.num_heads
  const vHeadDim = vision.attention.head_dim
  const vQDim = vHeads * vHeadDim
  const vKvHeads = vision.attention.num_kv_heads
  const vKvDim = vKvHeads * vHeadDim
  const Np = grid.numPatches
  const Ntok = grid.totalVisionTokens

  const isFullWindowBlock =
    vision.attention.attention_mode === 'windowed_plus_full' &&
    Boolean(vision.attention.fullatt_block_indexes?.includes(Lv))
  const vMask: AttentionMaskKind =
    vision.attention.attention_mode === 'windowed_plus_full' && !isFullWindowBlock
      ? 'windowed'
      : 'bidirectional'

  const { patchSize, patchWidth = patchSize } = grid
  const stride = patchSize === patchWidth ? patchSize : `(${patchSize},${patchWidth})`
  const patchLabels = Array.from({ length: Math.min(8, Ntok) }, (_, i) =>
    grid.hasCls && i === 0 ? '[CLS]' : `P${i}`,
  )
  const visAttnMatrix = buildAttentionMatrix({
    size: patchLabels.length,
    mask: vMask,
    seed: fnv1a32(`${spec.name}:vis:${Lv}`),
    windowSize: vision.attention.window_size ? Math.max(2, Math.round(vision.attention.window_size / patchSize)) : null,
    rowLabels: patchLabels,
    colLabels: patchLabels,
  })

  const stages: FlowStage[] = []
  const imgShape =
    grid.temporalPatchSize != null
      ? `[1, ${grid.channels}, ${grid.temporalPatchSize}, ${grid.imageHeight}, ${grid.imageWidth}]`
      : `[1, ${grid.channels}, ${grid.imageHeight}, ${grid.imageWidth}]`

  stages.push({
    id: 'image_input',
    title: 'Input Image',
    subtitle: `${grid.imageWidth}x${grid.imageHeight} RGB (${grid.rows}x${grid.cols} patch grid)`,
    formula: `I in R^{${grid.channels} x ${grid.imageHeight} x ${grid.imageWidth}}`,
    role: 'input',
    animationKind: 'patchify',
    targetNodeIds: resolveIds(['image_input']),
    edgeFlowFromIds: [],
    edgeFlowToIds: resolveIds(['vision_patch_embed']),
    tensorShape: imgShape,
    minPreset: 1,
  })

  const patchAfterIds = resolveIds(
    ['vision_cls_reg', 'vision_pos_embed', 'vision_pre_norm', `vision_layer_${Lv}_norm1`],
    ['vision_layers_container'],
  )
  stages.push({
    id: 'patch_embed',
    title:
      vision.patch_embed_kind === 'conv3d'
        ? 'Conv3d Patchify Sweep'
        : vision.patch_embed_kind === 'linear'
          ? 'Linear Patch Projection'
          : 'Conv2d Patchify Sweep',
    subtitle: `${grid.rows}x${grid.cols} = ${Np} patches (${patchSize}x${patchWidth}px -> D_v=${Dv})`,
    formula:
      vision.patch_embed_kind === 'conv3d'
        ? `Conv3d(I, k=(${grid.temporalPatchSize ?? 2},${patchSize},${patchWidth}), s=(${grid.temporalPatchSize ?? 2},${patchSize},${patchWidth}))`
        : vision.patch_embed_kind === 'linear'
          ? `Linear(Flatten(patches ${patchSize}x${patchWidth}), ${grid.channels * patchSize * patchWidth} -> ${Dv})`
          : `Conv2d(I, k=${patchSize}x${patchWidth}, s=${stride})`,
    role: 'vision',
    animationKind: 'patchify',
    targetNodeIds: resolveIds(['vision_patch_embed']),
    edgeFlowFromIds: resolveIds(['image_input']),
    edgeFlowToIds: patchAfterIds,
    tensorShape: `[1, ${Np}, ${Dv}]`,
    minPreset: 1,
  })

  if (
    vision.has_cls_token ||
    vision.num_register_tokens > 0 ||
    vision.positional === 'learned_abs' ||
    vision.positional === 'gated_tile_learned'
  ) {
    const clsPosTargets = resolveIds(['vision_cls_reg', 'vision_pos_embed'], ['vision_patch_embed'])
    const parts: string[] = []
    if (vision.has_cls_token) parts.push('[CLS]')
    if (vision.num_register_tokens > 0) parts.push(`${vision.num_register_tokens} Reg`)
    if (vision.positional === 'learned_abs' || vision.positional === 'gated_tile_learned') {
      parts.push('PosEmbed')
    }
    const hasLearnedPos =
      vision.positional === 'learned_abs' || vision.positional === 'gated_tile_learned'
    const baseSeq =
      vision.has_cls_token || vision.num_register_tokens > 0
        ? `[${vision.has_cls_token ? 'x_cls; ' : ''}${vision.num_register_tokens > 0 ? 'x_reg; ' : ''}P_1..P_${Np}]`
        : 'P'
    stages.push({
      id: 'cls_pos_embed',
      title: parts.join(' + '),
      subtitle: `${Ntok} vision tokens (${Np} patches${vision.has_cls_token ? ' + 1 CLS' : ''}${vision.num_register_tokens > 0 ? ` + ${vision.num_register_tokens} Reg` : ''})`,
      formula: hasLearnedPos ? `Z_0 = ${baseSeq} + E_pos` : `Z_0 = ${baseSeq}`,
      role: 'vision',
      animationKind: 'patchify',
      targetNodeIds: clsPosTargets,
      edgeFlowFromIds: resolveIds(['vision_patch_embed']),
      edgeFlowToIds: resolveIds(['vision_pre_norm', `vision_layer_${Lv}_norm1`]),
      tensorShape: `[1, ${Ntok}, ${Dv}]`,
      minPreset: 1,
    })
  }

  if (vision.pre_norm) {
    stages.push({
      id: 'vision_pre_norm',
      title: `Vision Pre-${vision.norm_type === 'rmsnorm' ? 'RMSNorm' : 'LayerNorm'}`,
      subtitle: `Normalizes ${Ntok} patch embeddings before encoder blocks`,
      formula: vision.norm_type === 'rmsnorm' ? 'Z_0 / RMS(Z_0) * gamma' : 'LN(Z_0)',
      role: 'aggregate',
      animationKind: 'norm',
      targetNodeIds: resolveIds(['vision_pre_norm']),
      edgeFlowFromIds: resolveIds(['vision_pos_embed', 'vision_cls_reg', 'vision_patch_embed']),
      edgeFlowToIds: resolveIds([`vision_layer_${Lv}_norm1`]),
      tensorShape: `[1, ${Ntok}, ${Dv}]`,
      minPreset: isStandalone ? 1 : 2,
    })
  }

  const vAttnId = `vision_layer_${Lv}_attention`
  const vNorm1Id = `vision_layer_${Lv}_norm1`
  const vRes1Id = `vision_layer_${Lv}_res1`
  const vNorm2Id = `vision_layer_${Lv}_norm2`
  const vFfnId = `vision_layer_${Lv}_ffn`
  const vRes2Id = `vision_layer_${Lv}_res2`

  stages.push({
    id: 'vision_norm_1',
    title: `Vision ${vision.norm_type === 'rmsnorm' ? 'RMSNorm' : 'LayerNorm'} 1 (Lv=${Lv})`,
    subtitle: `Pre-attention patch normalization [${Dv}]`,
    formula: vision.norm_type === 'rmsnorm' ? 'x / RMS(x) * gamma_1' : 'LN_1(x)',
    role: 'aggregate',
    animationKind: 'norm',
    targetNodeIds: resolveIds([vNorm1Id]),
    edgeFlowFromIds: resolveIds(['vision_pre_norm', 'vision_pos_embed', 'vision_cls_reg', 'vision_patch_embed']),
    edgeFlowToIds: resolveIds([vAttnId]),
    tensorShape: `[1, ${Ntok}, ${Dv}]`,
    minPreset: isStandalone ? 1 : 2,
  })

  stages.push({
    id: 'vision_attention',
    title: isStandalone
      ? `Vision ${vMask === 'windowed' ? 'Windowed ' : ''}Bidirectional Attention`
      : `Vision Encoder (L=${vision.num_layers}, Lv=${Lv})`,
    subtitle: `${vHeads} heads, d=${vHeadDim} · ${vMask === 'windowed' ? `Windowed (${vision.attention.window_size}px)` : 'All-to-all bidirectional (no causal mask)'}`,
    formula: `Softmax((Q_v · K_v^T) / sqrt(${vHeadDim})) · V_v`,
    role: 'vision',
    animationKind: 'softmax',
    targetNodeIds: resolveIds([vAttnId], ['vision_layers_container']),
    edgeFlowFromIds: resolveIds([vNorm1Id]),
    edgeFlowToIds: resolveIds([vRes1Id]),
    tensorShape: `[1, ${Ntok}, ${Dv}]`,
    attentionMatrix: visAttnMatrix,
    minPreset: 1,
  })

  const visQkvIds = vision.attention.qkv_fused
    ? [`vision_layer_${Lv}_qkv_fused`]
    : [`vision_layer_${Lv}_q_proj`, `vision_layer_${Lv}_k_proj`, `vision_layer_${Lv}_v_proj`]

  stages.push({
    id: 'vision_qkv_proj',
    title: 'Vision Q, K, V Projections',
    subtitle: `${Dv} -> Q[${vQDim}], K[${vKvDim}], V[${vKvDim}]`,
    formula: 'Q_v, K_v, V_v = x · W_qkv',
    role: 'weights',
    animationKind: 'qkv',
    targetNodeIds: resolveIds(visQkvIds, [vAttnId]),
    edgeFlowFromIds: resolveIds([vNorm1Id]),
    edgeFlowToIds: resolveIds([
      `vision_layer_${Lv}_qk_norm`,
      `vision_layer_${Lv}_rope_2d`,
      `vision_layer_${Lv}_scores`,
      vAttnId,
    ]),
    tensorShape:
      vKvHeads !== vHeads
        ? `Q:[1,${vHeads},${Ntok},${vHeadDim}], KV:[1,${vKvHeads},${Ntok},${vHeadDim}]`
        : `[1, ${vHeads}, ${Ntok}, ${vHeadDim}]`,
    minPreset: 2,
  })

  if (vision.attention.qk_norm) {
    stages.push({
      id: 'vision_qk_norm',
      title: 'Vision QK-Norm',
      subtitle: `Normalizes vision Q & K [${Dv}]`,
      formula: 'Q_v = Norm(Q_v), K_v = Norm(K_v)',
      role: 'aggregate',
      animationKind: 'norm',
      targetNodeIds: resolveIds([`vision_layer_${Lv}_qk_norm`], [vAttnId]),
      edgeFlowFromIds: resolveIds(visQkvIds, [vAttnId]),
      edgeFlowToIds: resolveIds([`vision_layer_${Lv}_rope_2d`, `vision_layer_${Lv}_scores`, vAttnId]),
      tensorShape: `[1, ${vHeads}, ${Ntok}, ${vHeadDim}]`,
      minPreset: 2,
    })
  }

  if (vision.positional === 'rope_2d') {
    stages.push({
      id: 'vision_rope_2d',
      title: '2D Spatial RoPE (Row, Col)',
      subtitle: `Rotates Q_v & K_v by (y, x) patch coords (theta=${vision.rope_theta ?? 10000})`,
      formula: 'R_2D(row, col) · [Q_v, K_v]',
      role: 'vision',
      animationKind: 'rope',
      targetNodeIds: resolveIds([`vision_layer_${Lv}_rope_2d`], [vAttnId]),
      edgeFlowFromIds: resolveIds([`vision_layer_${Lv}_qk_norm`, ...visQkvIds], [vAttnId]),
      edgeFlowToIds: resolveIds([`vision_layer_${Lv}_scores`, vAttnId]),
      tensorShape: `[1, ${vHeads}, ${Ntok}, ${vHeadDim}]`,
      minPreset: 2,
    })
  }

  stages.push(
    {
      id: 'vision_attn_scores_softmax',
      title: vMask === 'windowed' ? 'Windowed Bidirectional Softmax' : 'Bidirectional Attention Softmax',
      subtitle:
        vMask === 'windowed'
          ? `Windowed patch attention [${vHeads}, ${Ntok}, ${Ntok}] (W=${vision.attention.window_size ?? 'local'}px, no causal mask)`
          : `Full patch-to-patch matrix [${vHeads}, ${Ntok}, ${Ntok}] (no causal mask)`,
      formula:
        vMask === 'windowed'
          ? `A_vis = Softmax(Q_v · K_v^T / sqrt(${vHeadDim}) + M_win)`
          : `A_vis = Softmax(Q_v · K_v^T / sqrt(${vHeadDim}))`,
      role: 'aggregate',
      animationKind: 'softmax',
      targetNodeIds: resolveIds([`vision_layer_${Lv}_scores`, `vision_layer_${Lv}_softmax_bidir`], [vAttnId]),
      edgeFlowFromIds: resolveIds([`vision_layer_${Lv}_rope_2d`, ...visQkvIds], [vAttnId]),
      edgeFlowToIds: resolveIds([`vision_layer_${Lv}_ctx`, vAttnId]),
      tensorShape: `[1, ${vHeads}, ${Ntok}, ${Ntok}]`,
      attentionMatrix: visAttnMatrix,
      minPreset: 3,
    },
    {
      id: 'vision_attn_context',
      title: 'Patch Value Aggregation',
      subtitle: `Weighted sum over all visible patches [1, ${Ntok}, ${vQDim}]`,
      formula: 'Context_v = A_vis · V_v',
      role: 'vision',
      animationKind: 'softmax',
      targetNodeIds: resolveIds([`vision_layer_${Lv}_ctx`], [vAttnId]),
      edgeFlowFromIds: resolveIds([`vision_layer_${Lv}_softmax_bidir`], [vAttnId]),
      edgeFlowToIds: resolveIds([`vision_layer_${Lv}_o_proj`], [vAttnId]),
      tensorShape: `[1, ${Ntok}, ${vQDim}]`,
      minPreset: 3,
    },
    {
      id: 'vision_o_proj',
      title: 'Vision Output Projection',
      subtitle: `${vQDim} -> ${Dv}`,
      formula: 'O_v = Context_v · W_o',
      role: 'weights',
      animationKind: 'qkv',
      targetNodeIds: resolveIds([`vision_layer_${Lv}_o_proj`], [vAttnId]),
      edgeFlowFromIds: resolveIds([`vision_layer_${Lv}_ctx`], [vAttnId]),
      edgeFlowToIds: resolveIds([`vision_layer_${Lv}_ls1`, vRes1Id]),
      tensorShape: `[1, ${Ntok}, ${Dv}]`,
      minPreset: 2,
    },
  )

  if (vision.layerscale) {
    stages.push({
      id: 'vision_layerscale_1',
      title: 'Vision LayerScale lambda_1',
      subtitle: `Per-channel residual scaling [${Dv}]`,
      formula: 'diag(lambda_1) · Attn_v(x)',
      role: 'aggregate',
      animationKind: 'norm',
      targetNodeIds: resolveIds([`vision_layer_${Lv}_ls1`], [vRes1Id]),
      edgeFlowFromIds: resolveIds([vAttnId]),
      edgeFlowToIds: resolveIds([vRes1Id]),
      tensorShape: `[1, ${Ntok}, ${Dv}]`,
      minPreset: 2,
    })
  }

  stages.push(
    {
      id: 'vision_residual_1',
      title: 'Vision Residual Add 1',
      subtitle: `Skip connection around bidirectional attention [1, ${Ntok}, ${Dv}]`,
      formula: 'h_v = Z_v + Attn_v(Norm1(Z_v))',
      role: 'activation',
      animationKind: 'residual',
      targetNodeIds: resolveIds([vRes1Id]),
      edgeFlowFromIds: resolveIds([`vision_layer_${Lv}_ls1`, vAttnId]),
      edgeFlowToIds: resolveIds([vNorm2Id]),
      tensorShape: `[1, ${Ntok}, ${Dv}]`,
      minPreset: isStandalone ? 1 : 2,
    },
    {
      id: 'vision_norm_2',
      title: `Vision ${vision.norm_type === 'rmsnorm' ? 'RMSNorm' : 'LayerNorm'} 2`,
      subtitle: `Pre-MLP patch normalization [${Dv}]`,
      formula: vision.norm_type === 'rmsnorm' ? 'h_v / RMS(h_v) * gamma_2' : 'LN_2(h_v)',
      role: 'aggregate',
      animationKind: 'norm',
      targetNodeIds: resolveIds([vNorm2Id]),
      edgeFlowFromIds: resolveIds([vRes1Id]),
      edgeFlowToIds: resolveIds([vFfnId]),
      tensorShape: `[1, ${Ntok}, ${Dv}]`,
      minPreset: isStandalone ? 1 : 2,
    },
  )

  const isVisSwiglu = vision.mlp_type === 'swiglu'
  stages.push({
    id: 'vision_mlp',
    title: isVisSwiglu ? 'Vision SwiGLU Feed-Forward' : 'Vision MLP Feed-Forward',
    subtitle: `${Dv} -> ${Iv} -> ${Dv} (${vision.activation.toUpperCase()})`,
    formula: isVisSwiglu
      ? 'W_down · (SiLU(W_gate · x) * (W_up · x))'
      : `W_fc2 · ${vision.activation.toUpperCase()}(W_fc1 · x)`,
    role: 'weights',
    animationKind: 'swiglu',
    targetNodeIds: resolveIds([vFfnId]),
    edgeFlowFromIds: resolveIds([vNorm2Id]),
    edgeFlowToIds: resolveIds([`vision_layer_${Lv}_ls2`, vRes2Id]),
    tensorShape: `[1, ${Ntok}, ${Dv}]`,
    minPreset: isStandalone ? 1 : 2,
  })

  if (isVisSwiglu) {
    stages.push(
      {
        id: 'vision_ffn_gate_up',
        title: 'Vision Gate & Up Projections',
        subtitle: `Expands ${Dv} -> ${Iv}`,
        formula: 'g = x · W_gate, u = x · W_up',
        role: 'weights',
        animationKind: 'swiglu',
        targetNodeIds: resolveIds([`vision_layer_${Lv}_gate_proj`, `vision_layer_${Lv}_up_proj`], [vFfnId]),
        edgeFlowFromIds: resolveIds([vNorm2Id]),
        edgeFlowToIds: resolveIds([`vision_layer_${Lv}_act`, `vision_layer_${Lv}_hadamard`], [vFfnId]),
        tensorShape: `[1, ${Ntok}, ${Iv}]`,
        minPreset: 3,
      },
      {
        id: 'vision_ffn_down',
        title: 'Vision Down Projection',
        subtitle: `Compresses ${Iv} -> ${Dv}`,
        formula: 'y = (SiLU(g) * u) · W_down',
        role: 'weights',
        animationKind: 'swiglu',
        targetNodeIds: resolveIds([`vision_layer_${Lv}_down_proj`], [vFfnId]),
        edgeFlowFromIds: resolveIds([`vision_layer_${Lv}_hadamard`], [vFfnId]),
        edgeFlowToIds: resolveIds([vRes2Id]),
        tensorShape: `[1, ${Ntok}, ${Dv}]`,
        minPreset: 3,
      },
    )
  } else {
    stages.push(
      {
        id: 'vision_ffn_fc1',
        title: 'Vision MLP FC1 + Activation',
        subtitle: `Expands ${Dv} -> ${Iv} (${vision.activation.toUpperCase()})`,
        formula: `a = ${vision.activation.toUpperCase()}(x · W_fc1 + b_1)`,
        role: 'weights',
        animationKind: 'swiglu',
        targetNodeIds: resolveIds([`vision_layer_${Lv}_fc1`, `vision_layer_${Lv}_act`], [vFfnId]),
        edgeFlowFromIds: resolveIds([vNorm2Id]),
        edgeFlowToIds: resolveIds([`vision_layer_${Lv}_fc2`], [vFfnId]),
        tensorShape: `[1, ${Ntok}, ${Iv}]`,
        minPreset: 3,
      },
      {
        id: 'vision_ffn_fc2',
        title: 'Vision MLP FC2',
        subtitle: `Projects ${Iv} -> ${Dv}`,
        formula: 'y = a · W_fc2 + b_2',
        role: 'weights',
        animationKind: 'swiglu',
        targetNodeIds: resolveIds([`vision_layer_${Lv}_fc2`], [vFfnId]),
        edgeFlowFromIds: resolveIds([`vision_layer_${Lv}_act`], [vFfnId]),
        edgeFlowToIds: resolveIds([vRes2Id]),
        tensorShape: `[1, ${Ntok}, ${Dv}]`,
        minPreset: 3,
      },
    )
  }

  if (vision.layerscale) {
    stages.push({
      id: 'vision_layerscale_2',
      title: 'Vision LayerScale lambda_2',
      subtitle: `Per-channel MLP scaling [${Dv}]`,
      formula: 'diag(lambda_2) · MLP_v(h_v)',
      role: 'aggregate',
      animationKind: 'norm',
      targetNodeIds: resolveIds([`vision_layer_${Lv}_ls2`], [vRes2Id]),
      edgeFlowFromIds: resolveIds([vFfnId]),
      edgeFlowToIds: resolveIds([vRes2Id]),
      tensorShape: `[1, ${Ntok}, ${Dv}]`,
      minPreset: 2,
    })
  }

  stages.push({
    id: 'vision_residual_2',
    title: 'Vision Residual Add 2',
    subtitle: `Completes vision encoder block ${Lv + 1}/${vision.num_layers} [1, ${Ntok}, ${Dv}]`,
    formula: 'Z_{Lv+1} = h_v + MLP_v(Norm2(h_v))',
    role: 'activation',
    animationKind: 'residual',
    targetNodeIds: resolveIds([vRes2Id]),
    edgeFlowFromIds: resolveIds([`vision_layer_${Lv}_ls2`, vFfnId]),
    edgeFlowToIds: resolveIds(
      vision.num_global_layers > 0
        ? ['vision_global_layers_container']
        : vision.post_norm
          ? ['vision_post_norm']
          : isStandalone
            ? ['vision_head']
            : ['vision_projector'],
    ),
    tensorShape: `[1, ${Ntok}, ${Dv}]`,
    minPreset: isStandalone ? 1 : 2,
  })

  if (vision.num_global_layers > 0) {
    stages.push({
      id: 'vision_global_encoder',
      title: `${vision.num_global_layers}x Global Gated Vision Blocks`,
      subtitle: `Cross-tile global attention across ${vision.max_num_tiles ?? 4} image tiles`,
      formula: 'Z_g = Z + tanh(g_attn) * GlobalAttn(Z)',
      role: 'vision',
      animationKind: 'patchify',
      targetNodeIds: resolveIds(['vision_global_layers_container'], [vRes2Id]),
      edgeFlowFromIds: resolveIds([vRes2Id]),
      edgeFlowToIds: resolveIds(['vision_post_norm', 'vision_projector']),
      tensorShape: `[1, ${Ntok}, ${Dv}]`,
      minPreset: 1,
    })
  }

  if (vision.post_norm) {
    stages.push({
      id: 'vision_post_norm',
      title: `Vision Post-${vision.norm_type === 'rmsnorm' ? 'RMSNorm' : 'LayerNorm'}`,
      subtitle: `Final vision encoder normalization [${Dv}]`,
      formula: vision.norm_type === 'rmsnorm' ? 'Z_L / RMS(Z_L) * gamma' : 'LN_post(Z_L)',
      role: 'aggregate',
      animationKind: 'norm',
      targetNodeIds: resolveIds(['vision_post_norm']),
      edgeFlowFromIds: resolveIds(['vision_global_layers_container', vRes2Id]),
      edgeFlowToIds: resolveIds(isStandalone ? ['vision_head'] : ['vision_projector']),
      tensorShape: `[1, ${Ntok}, ${Dv}]`,
      minPreset: 1,
    })
  }

  if (isStandalone) {
    const outDim = vision.num_labels ?? vision.projection_dim ?? Dv
    stages.push({
      id: 'vision_head',
      title:
        vision.head_type === 'classifier'
          ? 'Image Classifier Head'
          : vision.head_type === 'projection'
            ? 'Contrastive Projection Head'
            : vision.head_type === 'map_head'
              ? 'SigLIP MAP Attention Pool'
              : 'Vision Pooler Head',
      subtitle:
        vision.head_type === 'classifier'
          ? `Softmax over ${outDim} visual classes`
          : `Pools ${Ntok} visual tokens into [${outDim}]`,
      formula:
        vision.head_type === 'classifier'
          ? 'Softmax(W_cls · Pool(Z_L) + b)'
          : 'Head(Z_L)',
      role: 'output',
      animationKind: 'logits',
      targetNodeIds: resolveIds(['vision_head'], ['vision_post_norm', vRes2Id]),
      edgeFlowFromIds: resolveIds(['vision_post_norm', vRes2Id]),
      edgeFlowToIds: [],
      tensorShape: `[1, ${outDim}]`,
      topPredictions: buildVisionPredictions(vision),
      minPreset: 1,
    })
  }

  return stages
}

export function buildVisionTowerWalkthroughSteps(
  detected: VisionTowerDetectedSpec,
  ctx: BlockWalkthroughContext,
): WalkthroughStep[] {
  const vis = detected.vision
  const Dv = vis.hidden_size
  const P = vis.patch_size ?? 14
  const W = vis.patch_width ?? P
  const kernel = P === W ? P : `(${P}, ${W})`
  const C = vis.num_channels ?? 3
  const Np = vis.num_patches
  const Nv = vis.num_vision_tokens ?? Np
  const vHeads = vis.attention.num_heads
  const vHeadDim = vis.attention.head_dim ?? Math.floor(Dv / Math.max(1, vHeads))
  const vI = vis.intermediate_size ?? Dv * 4
  const selectedVisionLayer = ctx.visionLayerIdx ?? ctx.layerIdx
  const visMask = ctx.visionMaskMode ?? (
    vis.attention.attention_mode === 'windowed_plus_full' &&
    !(vis.attention.fullatt_block_indexes ?? []).includes(selectedVisionLayer)
      ? 'windowed_vision'
      : 'bidirectional'
  )

  const imgH = Array.isArray(vis.image_size) ? vis.image_size[0] : (vis.image_size ?? 'H')
  const imgW = Array.isArray(vis.image_size) ? vis.image_size[1] : (vis.image_size ?? 'W')
  const hasSpecialToks = Boolean(vis.has_cls_token || (vis.num_register_tokens ?? 0) > 0)

  return [
    {
      id: 'tour_vision_patch',
      phase: 'Vision Input',
      title: 'Patchify & Vision Embeddings',
      nodeId: ctx.visionPatchNodeId,
      component: 'vision',
      summary: `${vis.patch_embed_kind === 'conv3d' ? 'Conv3d spatio-temporal patch projection' : vis.patch_embed_kind === 'linear' ? 'Linear flattened patch projection' : 'Conv2d patch projection'} converts input pixels into ${Np ?? 'N_p'} patches of width D_v=${Dv}${vis.has_cls_token ? ' plus [CLS]' : ''}${vis.num_register_tokens ? ` + ${vis.num_register_tokens} register tokens` : ''}.`,
      formula:
        vis.patch_embed_kind === 'conv3d'
          ? `Conv3d(C=${C}, D_v=${Dv}, k=[${vis.temporal_patch_size ?? 2}, ${P}, ${W}]) → [B, ${Np ?? 'N_p'}, ${Dv}]`
          : vis.patch_embed_kind === 'linear'
            ? `Linear(${C}×${P}×${W} → ${Dv}) → [B, ${Np ?? 'N_p'}, ${Dv}]${hasSpecialToks ? ` (+special → ${Nv ?? 'N_v'})` : ''}`
            : `Conv2d(C=${C}, D_v=${Dv}, k=${kernel}, s=${kernel}) → Flatten → [B, ${Np ?? 'N_p'}, ${Dv}]${hasSpecialToks ? ` (+special → ${Nv ?? 'N_v'})` : ''}`,
      inputShape:
        vis.patch_embed_kind === 'conv3d'
          ? `[B, ${C}, T, ${imgH}, ${imgW}]`
          : `[B, ${C}, ${imgH}, ${imgW}]`,
      outputShape: `[B, ${Nv ?? 'N_v'}, ${Dv}]`,
      pills: [
        { label: `P=${kernel}`, role: 'dim' },
        { label: `D_v=${Dv}`, role: 'dim' },
        { label: vis.positional === 'rope_2d' ? '2D RoPE' : 'Pos Embed', role: 'vision' },
      ],
      tensors: ctx.visionPatchTensors ?? [],
      flopsPerToken: P ? 2 * C * P * W * Dv : null,
      kvCacheBytesPerToken: 0,
      previewMatrix: ctx.visionPatchPreviewMatrix,
    },
    {
      id: 'tour_vision_attn',
      phase: `Vision Layer ${selectedVisionLayer}`,
      title: `Bidirectional Vision Attention (${visMask === 'windowed_vision' ? 'Windowed' : 'Full'})`,
      nodeId: ctx.visionAttnNodeId,
      component: 'vision',
      summary: `Vision encoder block ${selectedVisionLayer} applies ${visMask === 'windowed_vision' ? 'windowed self-attention' : 'full bidirectional self-attention'} across all patch tokens — NO causal mask is applied.`,
      formula:
        visMask === 'windowed_vision'
          ? `Attn(Q, K, V) = softmax((Q·Kᵀ)/√${vHeadDim} + M_win) · V`
          : `Attn(Q, K, V) = softmax((Q·Kᵀ)/√${vHeadDim}) · V  (Bidirectional, No Causal Mask)`,
      inputShape: `[B, ${Nv ?? 'N_p'}, ${Dv}]`,
      outputShape: `[B, ${Nv ?? 'N_p'}, ${Dv}]`,
      pills: [
        { label: `H_v=${vHeads}`, role: 'dim' },
        { label: `d_v=${vHeadDim}`, role: 'dim' },
        { label: 'Bidirectional', role: 'vision' },
        { label: 'Q/K/V/O Weights', role: 'weights' },
      ],
      tensors: ctx.visionAttnTensors ?? [],
      flopsPerToken: 8 * Dv * Dv,
      kvCacheBytesPerToken: 0,
      maskMode: visMask,
      previewMatrix: ctx.visionAttnPreviewMatrix,
    },
    {
      id: 'tour_vision_mlp',
      phase: `Vision Layer ${selectedVisionLayer}`,
      title: `Vision MLP (${vis.mlp_type === 'swiglu' ? 'SwiGLU' : '2-Layer MLP'})`,
      nodeId: ctx.visionFfnNodeId,
      component: 'vision',
      summary: `Projects patch representations from D_v=${Dv} to I_v=${vI} and back to D_v=${Dv}${vis.layerscale ? ' with LayerScale λ scaling' : ''}.`,
      formula:
        vis.mlp_type === 'swiglu'
          ? `y = (SiLU(x W_gateᵀ) ⊙ (x W_upᵀ)) W_downᵀ`
          : `y = W_fc2 · ${vis.activation ?? 'GELU'}(W_fc1 · x)`,
      inputShape: `[B, ${Nv ?? 'N_p'}, ${Dv}]`,
      outputShape: `[B, ${Nv ?? 'N_p'}, ${Dv}]`,
      pills: [
        { label: `I_v=${vI}`, role: 'dim' },
        { label: vis.activation ?? 'gelu', role: 'activation' },
      ],
      tensors: ctx.visionFfnTensors ?? [],
      flopsPerToken: vis.mlp_type === 'swiglu' ? 6 * Dv * vI : 4 * Dv * vI,
      kvCacheBytesPerToken: 0,
      previewMatrix: ctx.visionFfnPreviewMatrix,
    },
  ]
}

export function narrateVisionTowerStage(
  detected: VisionTowerDetectedSpec,
  stage: BlockFlowStageInput,
  ctx: BlockNarrationContext,
): BlockStageNarration | null {
  const v = detected.vision
  const Hv = detected.hiddenSize
  const vh = detected.numHeads
  const grid = ctx.grid
  const Np = grid ? grid.numPatches : v.num_patches ?? 0
  const vLayerChapter = `Vision layer ${ctx.visionLayer} of ${v.num_layers ?? '?'}`

  switch (stage.id) {
    case 'image_input':
      return {
        chapter: 'Vision input',
        headline: 'The image is cut into patches',
        body: [
          grid
            ? `A ${grid.imageWidth} x ${grid.imageHeight} image is divided into a ${grid.rows} x ${grid.cols} grid of ${grid.patchSize}×${grid.patchWidth ?? grid.patchSize}px patches: ${fmt(grid.numPatches)} patches.`
            : 'The image is divided into a grid of small square patches.',
          'Each patch will be treated exactly like a word token: it becomes one column in every vision tensor below.',
        ],
        legend: [{ role: 'vision', text: 'The picture at the top with its patch grid drawn on it.' }],
      }
    case 'patch_embed':
      return {
        chapter: 'Vision input',
        headline: `Each patch becomes a ${fmt(Hv)}-number vector`,
        body: [
          `The pixels of each patch are flattened and multiplied by the learned patch-embedding matrix W_P, producing ${fmt(Hv)} features per patch.`,
          `Stacking all patches gives a ${fmt(Np)} x ${fmt(Hv)} matrix: the vision residual stream.`,
        ],
        legend: [
          { role: 'weight', text: 'Blue W_P: the learned patch projection.' },
          { role: 'act', text: 'Green patch embeddings, computed patch by patch.' },
        ],
      }
    case 'cls_pos_embed':
      return {
        chapter: 'Vision input',
        headline: 'Add position (and summary) tokens',
        body: [
          'Patches carry no notion of where they came from, so a position signal is added to each one.',
          grid?.hasCls ? 'A learned [CLS] token is prepended; after the encoder it summarizes the whole image.' : 'This model has no [CLS] token; image features are read from all patches.',
        ],
        legend: [{ role: 'act', text: 'The patch-embedding matrix being updated in place.' }],
      }
    case 'vision_pre_norm':
    case 'vision_norm_1':
    case 'vision_norm_2': {
      const which = stage.id.endsWith('2') ? 'MLP' : 'attention'
      return {
        chapter: vLayerChapter,
        headline: `Normalize before ${which}`,
        body: [
          `Each token column is rescaled to a standard size (${v.norm_type === 'layernorm' ? 'subtract the mean, divide by the standard deviation' : 'divide by its root-mean-square'}) and multiplied by a learned gain.`,
          'This keeps the numbers in a healthy range no matter how much earlier layers have added to the stream. It works on each token independently.',
        ],
        legend: [
          { role: 'agg', text: 'Thin amber strip: the per-token statistics.' },
          { role: 'act', text: 'Green normalized copy, branching off the residual stream to the left.' },
        ],
      }
    }
    case 'vision_attention':
      return {
        chapter: vLayerChapter,
        headline: 'Self-attention: tokens talk to each other',
        body: [
          `This is the only place where information moves between tokens. The layer runs ${vh} attention heads in parallel; each head can learn a different kind of relationship.`,
          'In the vision encoder every patch may look at every other patch (no causal mask).',
        ],
        legend: [
          { role: 'weight', text: 'Blue W_Q / W_K / W_V per head, stacked in depth.' },
          { role: 'act', text: 'Green Q, K, V vectors and attention outputs.' },
          { role: 'agg', text: 'Amber softmax matrices: who looks at whom.' },
        ],
        analogy: 'Like each image patch asking every other patch what it sees and blending the answers it gets back.',
      }
    case 'vision_qkv_proj': {
      const kv = v.attention?.num_kv_heads ?? vh
      const d = v.attention?.head_dim ?? 0
      return {
        chapter: vLayerChapter,
        headline: 'Make queries, keys and values',
        body: [
          `Three learned matrices turn each token into a Query ("what am I looking for?"), a Key ("what do I contain?") and a Value ("what will I share?"), each ${d} numbers per head.`,
          'Each output number is a dot product: one row of the weight matrix times one token column. Watch the highlighted row and column meet at the glowing cell.',
          kv < vh ? `Grouped-query attention: ${vh} query heads share only ${kv} key/value heads, which shrinks the KV cache ${Math.round(vh / Math.max(1, kv))}x.` : `Every one of the ${vh} heads has its own keys and values.`,
        ],
        legend: [
          { role: 'weight', text: 'Blue weight matrix: highlighted row = output feature being computed.' },
          { role: 'act', text: 'Green input (right) and Q/K/V outputs (middle), filling column by column.' },
        ],
      }
    }
    case 'vision_qk_norm':
      return {
        chapter: vLayerChapter,
        headline: 'Normalize queries and keys',
        body: ['Each head normalizes its queries and keys before computing attention scores.'],
        legend: [{ role: 'act', text: 'The Q and K blocks being rescaled.' }],
      }
    case 'vision_rope_2d':
      return {
        chapter: vLayerChapter,
        headline: 'Rotate by 2D patch position',
        body: [
          'Pairs of numbers in each query and key are rotated by an angle that depends on position. After rotation, the dot product between two tokens depends on how far apart they are.',
          'For images the rotation uses both the row and the column of the patch.',
        ],
        legend: [{ role: 'act', text: 'Q and K updated in place, token by token.' }],
      }
    case 'vision_attn_scores_softmax': {
      const m = stage.attentionMatrix?.mask
      return {
        chapter: vLayerChapter,
        headline: 'Score every pair of tokens, then softmax',
        body: [
          `For each query token (a row) the model takes the dot product with every key token (a column) and divides by sqrt(${v.attention?.head_dim ?? ''}). Big score = "this token is relevant to me".`,
          m === 'windowed'
            ? 'Hatched cells lie outside the local window and are ignored.'
            : 'There is no mask here: every token can attend to every other token.',
          'Softmax then turns each row into probabilities that add up to 1.',
        ],
        legend: [
          { role: 'act', text: 'Green T x T score matrix (rows = queries, columns = keys).' },
          { role: 'agg', text: 'Amber softmax matrix to its left: the attention pattern.' },
        ],
      }
    }
    case 'vision_attn_context':
      return {
        chapter: vLayerChapter,
        headline: 'Blend the values',
        body: [
          'Each token builds its output as a weighted average of the value vectors of the tokens it attends to, using its row of the softmax matrix as the weights.',
          `This is how context from other patches such as ${longestToken(ctx.tokens)} flows into every spatial patch representation across the image.`,
        ],
        legend: [
          { role: 'agg', text: 'Highlighted softmax row = weights for the current token.' },
          { role: 'act', text: 'Green "Attn @ V" output filling in.' },
        ],
      }
    case 'vision_o_proj':
      return {
        chapter: vLayerChapter,
        headline: 'Merge the heads',
        body: [
          `The outputs of all heads are concatenated (${vh} x ${v.attention?.head_dim ?? ''} numbers per token) and multiplied by W_O, bringing them back to ${fmt(Hv)} numbers per token.`,
        ],
        legend: [
          { role: 'weight', text: 'Blue W_O output projection.' },
          { role: 'act', text: 'Green attention output, next to the residual stream.' },
        ],
      }
    case 'vision_residual_1':
    case 'vision_residual_2':
      return {
        chapter: vLayerChapter,
        headline: 'Add back onto the residual stream',
        body: [
          `The ${stage.id.endsWith('1') ? 'attention' : 'MLP'} output is added element by element to the residual stream (x = x + f(x)). Nothing is overwritten; each sub-layer only adds a correction.`,
          'This skip connection is what lets very deep stacks of layers train well: the original signal always has a direct path down.',
        ],
        legend: [{ role: 'act', text: 'The center column (the residual stream) receiving the arrow from the left.' }],
      }
    case 'vision_layerscale_1':
    case 'vision_layerscale_2':
      return {
        chapter: vLayerChapter,
        headline: 'Scale the update (LayerScale)',
        body: ['A learned per-channel factor scales the sub-layer output before it is added to the stream, which stabilizes deep vision encoders.'],
        legend: [{ role: 'act', text: 'The sub-layer output being scaled.' }],
      }
    case 'vision_mlp':
      return {
        chapter: vLayerChapter,
        headline: 'The MLP: think about each token',
        body: [
          `Each token is processed on its own: expanded from ${fmt(Hv)} to ${fmt(v.intermediate_size)} numbers, passed through a non-linearity, and compressed back.`,
          "No information moves between tokens here. Research suggests MLP layers store much of the model's factual knowledge.",
        ],
        legend: [
          { role: 'weight', text: 'Wide blue matrices: the up and down projections.' },
          { role: 'act', text: 'Wide green blocks: the hidden activations (tokens are rows here).' },
        ],
      }
    case 'vision_ffn_gate_up':
    case 'vision_ffn_fc1':
      return {
        chapter: vLayerChapter,
        headline: 'Expand into a wide hidden layer',
        body: [
          `Every token vector is multiplied by ${stage.id.includes('gate') ? 'two matrices (gate and up)' : 'the first MLP matrix'}, going from ${fmt(Hv)} to ${fmt(v.intermediate_size)} numbers. More room lets the model represent more combinations of features.`,
        ],
        legend: [
          { role: 'weight', text: 'Blue weight: highlighted column = hidden unit being computed.' },
          { role: 'act', text: 'Green hidden activations filling row by row (one row per token).' },
        ],
      }
    case 'vision_ffn_down':
    case 'vision_ffn_fc2':
      return {
        chapter: vLayerChapter,
        headline: 'Compress back to the stream width',
        body: [`The wide hidden vector is multiplied by the down projection, back to ${fmt(Hv)} numbers per token, ready to be added to the residual stream.`],
        legend: [
          { role: 'weight', text: 'Blue down-projection matrix.' },
          { role: 'act', text: 'Green MLP output next to the residual stream.' },
        ],
      }
    case 'vision_global_encoder': {
      const nGlobal = v.num_global_layers || v.num_layers
      return {
        chapter: 'Vision encoder',
        headline: 'The remaining vision layers',
        body: [`The same block repeats ${fmt(nGlobal)} times. The thin slabs in the tower are the other layers, each with its own weights.`],
        legend: [{ role: 'weight', text: 'Stacked slabs: one per layer.' }],
      }
    }
    case 'vision_post_norm':
      return {
        chapter: 'Vision output',
        headline: 'Final vision normalization',
        body: ['After the last encoder layer every patch vector is normalized one final time.'],
        legend: [{ role: 'act', text: 'Normalized patch features.' }],
      }
    case 'vision_head':
      return {
        chapter: 'Vision output',
        headline: v.head_type === 'classifier' ? 'Classify the image' : 'Produce the image embedding',
        body: [
          v.head_type === 'classifier'
            ? `The [CLS] vector is multiplied by a classifier matrix, giving one score for each of ${fmt(v.num_labels ?? 1000)} classes.`
            : 'Pooled patch features are projected to the final image embedding.',
        ],
        legend: [
          { role: 'weight', text: 'Classifier / head weights.' },
          { role: 'agg', text: 'Class scores.' },
        ],
      }
    default:
      return null
  }
}
