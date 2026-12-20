import type { SemanticNode } from '../../../engine/semantic/types'
import type { TensorInfo } from '../../../graph/types'
import { buildNormNode } from '../norm'
import type { Block2DContext } from '../types'
import type { VisionTowerDetectedSpec } from './detect'

function formatVisionAct(raw: string): string {
  const a = raw.toLowerCase()
  if (a === 'silu' || a === 'swish' || a === 'swiglu') return 'SiLU'
  if (a === 'gelu_pytorch_tanh' || a === 'gelu_new' || a === 'gelu_fast' || a === 'gelu_tanh' || a === 'geglu') {
    return 'GELU (tanh)'
  }
  if (a === 'quick_gelu') return 'QuickGELU'
  if (a.startsWith('gelu')) return 'GELU'
  if (a === 'relu2' || a === 'squared_relu') return 'ReLU²'
  if (a === 'relu') return 'ReLU'
  if (a === 'tanh') return 'Tanh'
  return raw.toUpperCase()
}

export function buildVisionNodesList(detected: VisionTowerDetectedSpec, ctx: Block2DContext): SemanticNode[] {
  const { vision } = detected
  const { layerIdx: Lv, helpers } = ctx
  const { tref, findAny, resolveParamInfo, getShapeStr, linearShapeStr } = helpers
  const isStandalone = ctx.isStandalone ?? detected.isStandalone

  const Dv = vision.hidden_size
  const Iv = vision.intermediate_size
  const P = vision.patch_size
  const W = vision.patch_width ?? P
  const C = vision.num_channels
  const qHeads = vision.attention.num_heads
  const kvHeads = vision.attention.num_kv_heads
  const headDim = vision.attention.head_dim

  const imgDims =
    typeof vision.image_size === 'number'
      ? `${vision.image_size} × ${vision.image_size}`
      : Array.isArray(vision.image_size)
        ? `${vision.image_size[0]} × ${vision.image_size[1]}`
        : 'H × W (dynamic)'
  const imgShapeStr =
    typeof vision.image_size === 'number'
      ? `[B, ${C}, ${vision.image_size}, ${vision.image_size}]`
      : Array.isArray(vision.image_size)
        ? `[B, ${C}, ${vision.image_size[0]}, ${vision.image_size[1]}]`
        : vision.patch_embed_kind === 'conv3d'
          ? `[B, ${C}, T, H, W]`
          : `[B, ${C}, H, W]`

  const imageInputNode: SemanticNode = {
    id: 'image_input',
    kind: 'image_input',
    label: 'Input Image',
    sublabel: `${imgDims} · ${C} channels`,
    badge: 'IMAGE',
    component: 'vision',
    shape_str: imgShapeStr,
    is_expandable: false,
    default_detail_level: 1,
    description: 'Raw input image (or video frames) before patch tokenization.',
  }

  const patchTs = findAny('vision_patch_embed', 'vision')
  const patchEst =
    P != null && W != null
      ? vision.patch_embed_kind === 'conv3d'
        ? Dv * C * (vision.temporal_patch_size ?? 2) * P * W
        : Dv * C * P * W
      : null
  const patchFallbackShape =
    P != null && W != null
      ? vision.patch_embed_kind === 'conv3d'
        ? `[${Dv} × ${C} × ${vision.temporal_patch_size ?? 2} × ${P} × ${W}]`
        : vision.patch_embed_kind === 'linear'
          ? `[${Dv} × ${C * P * W}]`
          : `[${Dv} × ${C} × ${P} × ${W}]`
      : null
  const npStr = vision.num_patches != null ? String(vision.num_patches) : 'N_p'

  const patchEmbedNode: SemanticNode = {
    id: 'vision_patch_embed',
    kind: 'patch_embed',
    label:
      vision.patch_embed_kind === 'conv3d'
        ? 'Patchify (Conv3d)'
        : vision.patch_embed_kind === 'linear'
          ? 'Patchify (Linear)'
          : 'Patchify (Conv2d)',
    sublabel: P != null
      ? `Patch ${P}×${W}${vision.temporal_patch_size ? `×${vision.temporal_patch_size}` : ''} → [B, ${npStr}, ${Dv}]`
      : `Patchify → [B, ${npStr}, ${Dv}]`,
    badge:
      vision.patch_embed_kind === 'conv3d'
        ? 'CONV3D'
        : vision.patch_embed_kind === 'linear'
          ? 'LINEAR'
          : 'CONV2D',
    component: 'vision',
    tensors: patchTs.map(tref),
    ...resolveParamInfo(patchTs, patchEst),
    in_dim: C,
    out_dim: Dv,
    shape_str: patchTs[0]?.shape ? getShapeStr(patchTs[0].shape) : patchFallbackShape,
    dtype: patchTs[0]?.dtype || null,
    is_expandable: false,
    default_detail_level: 1,
    description: 'Splits image into non-overlapping patches and projects each patch into D_v.',
    evidence: patchTs[0]?.name || 'vision_model.embeddings.patch_embedding.weight',
  }

  const visionNodes: SemanticNode[] = [imageInputNode, patchEmbedNode]

  const clsTs = findAny('vision_cls_token', 'vision')
  const regTs = findAny('vision_reg_tokens', 'vision')
  if (vision.has_cls_token || vision.num_register_tokens > 0 || clsTs.length > 0 || regTs.length > 0) {
    const clsRegTs = [...clsTs, ...regTs]
    const clsRegEst = (vision.has_cls_token ? 1 : 0) * Dv + vision.num_register_tokens * Dv
    const tokenParts: string[] = []
    if (vision.has_cls_token || clsTs.length > 0) tokenParts.push('[CLS]')
    if (vision.num_register_tokens > 0 || regTs.length > 0) tokenParts.push(`${vision.num_register_tokens || 4} Registers`)
    visionNodes.push({
      id: 'vision_cls_reg',
      kind: 'vision_cls_reg',
      label: `Prepend ${tokenParts.join(' + ')}`,
      sublabel: `[B, ${vision.num_vision_tokens ?? 'N_tok'}, ${Dv}]`,
      badge: 'TOKENS',
      component: 'vision',
      tensors: clsRegTs.map(tref),
      ...resolveParamInfo(clsRegTs, clsRegEst),
      shape_str: clsRegTs[0]?.shape ? getShapeStr(clsRegTs[0].shape) : `[1, ${(vision.has_cls_token ? 1 : 0) + vision.num_register_tokens}, ${Dv}]`,
      dtype: clsRegTs[0]?.dtype || null,
      is_expandable: false,
      default_detail_level: 1,
      description: 'Prepends learnable classification and/or register tokens to the patch sequence.',
      evidence: clsRegTs[0]?.name || 'embeddings.class_embedding',
    })
  }

  const visPosTs = findAny('vision_pos_embed', 'vision')
  if (vision.positional === 'learned_abs' || vision.positional === 'gated_tile_learned' || visPosTs.length > 0) {
    const posEst = vision.num_vision_tokens != null ? vision.num_vision_tokens * Dv : null
    visionNodes.push({
      id: 'vision_pos_embed',
      kind: 'vision_pos_embed',
      label: vision.positional === 'gated_tile_learned' ? 'Gated Tile Pos Embed' : 'Vision Pos Embed',
      sublabel: vision.num_vision_tokens != null ? `[${vision.num_vision_tokens} × ${Dv}]` : `[N_tok × ${Dv}]`,
      badge: 'POS EMBED',
      component: 'vision',
      tensors: visPosTs.map(tref),
      ...resolveParamInfo(visPosTs, posEst),
      shape_str: visPosTs[0]?.shape ? getShapeStr(visPosTs[0].shape) : vision.num_vision_tokens != null ? `[${vision.num_vision_tokens} × ${Dv}]` : null,
      dtype: visPosTs[0]?.dtype || null,
      is_expandable: false,
      default_detail_level: 1,
      description: 'Adds spatial positional embeddings to patch tokens.',
      evidence: visPosTs[0]?.name || 'embeddings.position_embedding.weight',
    })
  }

  const visPreNormTs = findAny('vision_pre_norm', 'vision')
  if (vision.pre_norm || visPreNormTs.length > 0) {
    visionNodes.push(
      buildNormNode({
        id: 'vision_pre_norm',
        kind: 'vision_pre_norm',
        label: vision.norm_type === 'rmsnorm' ? 'Vision Pre-RMSNorm' : 'Vision Pre-LayerNorm',
        sublabel: `Pre-Encoder Norm [${Dv}]`,
        h: Dv,
        normType: vision.norm_type,
        component: 'vision',
        ts: visPreNormTs,
        fallbackEvidence: 'vision_model.pre_layrnorm.weight',
        description: 'Normalizes patch embeddings before entering the vision transformer blocks.',
        tref,
        resolveParamInfo,
        getShapeStr,
      }),
    )
  }

  const vNormLabel = vision.norm_type === 'rmsnorm' ? 'RMSNorm' : 'LayerNorm'
  const vNorm1Ts = findAny('vision_norm1', 'vision')
  const vNorm2Ts = findAny('vision_norm2', 'vision')
  const vQkvFusedTs = findAny('vision_qkv_fused', 'vision')
  const vQTs = findAny('vision_q_proj', 'vision')
  const vKTs = findAny('vision_k_proj', 'vision')
  const vVTs = findAny('vision_v_proj', 'vision')
  const vOTs = findAny('vision_o_proj', 'vision')
  const vQNormTs = findAny('vision_q_norm', 'vision')
  const vKNormTs = findAny('vision_k_norm', 'vision')
  const vLs1Ts = findAny('vision_ls1', 'vision')
  const vLs2Ts = findAny('vision_ls2', 'vision')

  const isFullWindowBlock =
    vision.attention.attention_mode === 'windowed_plus_full' &&
    Boolean(vision.attention.fullatt_block_indexes?.includes(Lv))

  const visAttnTitle =
    vision.attention.attention_mode === 'windowed_plus_full'
      ? isFullWindowBlock
        ? 'Bidirectional Full Self-Attention'
        : `Bidirectional Windowed Attention (W=${vision.attention.window_size})`
      : vision.attention.attention_mode === 'block_diagonal'
        ? 'Bidirectional Block-Diagonal Attention'
        : 'Bidirectional Self-Attention'

  const vAttnChildren: SemanticNode[] = []
  const qDimV = qHeads * headDim
  const kvDimV = kvHeads * headDim
  const useVisFused = Boolean(vision.attention.qkv_fused || (vQkvFusedTs.length > 0 && vQTs.length === 0))

  if (useVisFused) {
    const fusedOut = qDimV + 2 * kvDimV
    vAttnChildren.push({
      id: `vision_layer_${Lv}_qkv_fused`,
      kind: 'vision_qkv_fused',
      label: 'Vision Fused QKV (attn.qkv)',
      sublabel: `${Dv} → ${fusedOut} (Q+K+V)`,
      badge: 'FUSED QKV',
      layerIndex: Lv,
      component: 'vision',
      tensors: vQkvFusedTs.map(tref),
      ...resolveParamInfo(vQkvFusedTs, Dv * fusedOut + (vision.attention.bias ? fusedOut : 0)),
      in_dim: Dv,
      out_dim: fusedOut,
      shape_str: linearShapeStr(vQkvFusedTs, Dv, fusedOut),
      dtype: vQkvFusedTs[0]?.dtype || null,
      is_expandable: false,
      default_detail_level: 2,
      description: 'Fused query, key, value linear projection for vision patches.',
      evidence: vQkvFusedTs[0]?.name || `visual.blocks.${Lv}.attn.qkv.weight`,
    })
  } else {
    const qBias = vision.attention.bias ? qDimV : 0
    const kvBias = vision.attention.bias ? kvDimV : 0
    vAttnChildren.push(
      {
        id: `vision_layer_${Lv}_q_proj`,
        kind: 'q_proj',
        label: 'Vision Query (q_proj)',
        sublabel: `${Dv} → ${qDimV} (${qHeads} × ${headDim})`,
        badge: 'LINEAR',
        layerIndex: Lv,
        component: 'vision',
        tensors: vQTs.map(tref),
        ...resolveParamInfo(vQTs, Dv * qDimV + qBias),
        in_dim: Dv,
        out_dim: qDimV,
        shape_str: linearShapeStr(vQTs, Dv, qDimV),
        dtype: vQTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Projects vision patch embeddings to queries.',
        evidence: vQTs[0]?.name || `vision_model.encoder.layers.${Lv}.self_attn.q_proj.weight`,
      },
      {
        id: `vision_layer_${Lv}_k_proj`,
        kind: 'k_proj',
        label: 'Vision Key (k_proj)',
        sublabel: `${Dv} → ${kvDimV} (${kvHeads} × ${headDim})`,
        badge: 'LINEAR',
        layerIndex: Lv,
        component: 'vision',
        tensors: vKTs.map(tref),
        ...resolveParamInfo(vKTs, Dv * kvDimV + kvBias),
        in_dim: Dv,
        out_dim: kvDimV,
        shape_str: linearShapeStr(vKTs, Dv, kvDimV),
        dtype: vKTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Projects vision patch embeddings to keys.',
        evidence: vKTs[0]?.name || `vision_model.encoder.layers.${Lv}.self_attn.k_proj.weight`,
      },
      {
        id: `vision_layer_${Lv}_v_proj`,
        kind: 'v_proj',
        label: 'Vision Value (v_proj)',
        sublabel: `${Dv} → ${kvDimV} (${kvHeads} × ${headDim})`,
        badge: 'LINEAR',
        layerIndex: Lv,
        component: 'vision',
        tensors: vVTs.map(tref),
        ...resolveParamInfo(vVTs, Dv * kvDimV + kvBias),
        in_dim: Dv,
        out_dim: kvDimV,
        shape_str: linearShapeStr(vVTs, Dv, kvDimV),
        dtype: vVTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Projects vision patch embeddings to values.',
        evidence: vVTs[0]?.name || `vision_model.encoder.layers.${Lv}.self_attn.v_proj.weight`,
      },
    )
  }

  if (vision.attention.qk_norm || vQNormTs.length > 0) {
    vAttnChildren.push({
      id: `vision_layer_${Lv}_qk_norm`,
      kind: 'qk_norm',
      label: 'Vision QK-Norm',
      sublabel: `[${Dv}]`,
      badge: 'NORM',
      layerIndex: Lv,
      component: 'vision',
      tensors: [...vQNormTs, ...vKNormTs].map(tref),
      ...resolveParamInfo([...vQNormTs, ...vKNormTs], 2 * Dv),
      shape_str: vQNormTs[0]?.shape ? getShapeStr(vQNormTs[0].shape) : `[${Dv}]`,
      is_expandable: false,
      default_detail_level: 2,
      description: 'Normalizes vision queries and keys before attention scoring.',
    })
  }

  if (vision.positional === 'rope_2d') {
    vAttnChildren.push({
      id: `vision_layer_${Lv}_rope_2d`,
      kind: 'rope_2d_op',
      label: '2D RoPE (Row, Col)',
      sublabel: `Spatial 2D rotary · θ = ${vision.rope_theta || 10000}`,
      badge: '2D ROPE',
      layerIndex: Lv,
      component: 'vision',
      is_expandable: false,
      default_detail_level: 2,
      description: 'Applies 2D rotary position embeddings over (height, width) patch coordinates.',
    })
  }

  const bidirSoftmaxSub =
    vision.attention.attention_mode === 'windowed_plus_full' && !isFullWindowBlock
      ? `${vision.attention.window_size}px windows, bidir`
      : vision.attention.attention_mode === 'block_diagonal'
        ? 'per image, bidirectional'
        : 'all-to-all patches'

  vAttnChildren.push(
    {
      id: `vision_layer_${Lv}_scores`,
      kind: 'attn_scores',
      label: 'Scaled Dot-Product (Q · Kᵀ / √d_v)',
      sublabel: `[${qHeads}, N_tok, N_tok]`,
      badge: 'MATMUL',
      layerIndex: Lv,
      component: 'vision',
      shape_str: `[${qHeads}, N_tok, N_tok]`,
      is_expandable: false,
      default_detail_level: 3,
      description: 'Computes pairwise patch-to-patch similarity scores.',
    },
    {
      id: `vision_layer_${Lv}_softmax_bidir`,
      kind: 'softmax_bidir_op',
      label: 'Bidirectional Softmax (All-to-All)',
      sublabel: bidirSoftmaxSub,
      badge: 'BIDIR',
      layerIndex: Lv,
      is_causal: false,
      component: 'vision',
      shape_str: `[${qHeads}, N_tok, N_tok]`,
      is_expandable: false,
      default_detail_level: 3,
      description: 'Full bidirectional softmax allowing every patch token to attend to all other patches.',
    },
    {
      id: `vision_layer_${Lv}_ctx`,
      kind: 'attn_context',
      label: 'Patch Value Aggregation (Scores · V)',
      sublabel: `[B, N_tok, ${qDimV}]`,
      badge: 'MATMUL',
      layerIndex: Lv,
      component: 'vision',
      shape_str: `[B, N_tok, ${qDimV}]`,
      is_expandable: false,
      default_detail_level: 3,
      description: 'Aggregates patch value vectors using bidirectional attention weights.',
    },
    {
      id: `vision_layer_${Lv}_o_proj`,
      kind: 'o_proj',
      label: 'Vision Output Proj (o_proj)',
      sublabel: `${qDimV} → ${Dv}`,
      badge: 'LINEAR',
      layerIndex: Lv,
      component: 'vision',
      tensors: vOTs.map(tref),
      ...resolveParamInfo(vOTs, qDimV * Dv + (vision.attention.bias ? Dv : 0)),
      in_dim: qDimV,
      out_dim: Dv,
      shape_str: linearShapeStr(vOTs, qDimV, Dv),
      dtype: vOTs[0]?.dtype || null,
      is_expandable: false,
      default_detail_level: 2,
      description: 'Projects vision multi-head output back into D_v.',
      evidence: vOTs[0]?.name || `vision_model.encoder.layers.${Lv}.self_attn.out_proj.weight`,
    },
  )

  const vAttnTs = [...vQkvFusedTs, ...vQTs, ...vKTs, ...vVTs, ...vOTs, ...vQNormTs, ...vKNormTs]
  const vAttnEst =
    Dv * qDimV +
    2 * Dv * kvDimV +
    qDimV * Dv +
    (vision.attention.bias ? qDimV + 2 * kvDimV + Dv : 0) +
    (vision.attention.qk_norm ? 2 * Dv : 0)

  const visAttnNode: SemanticNode = {
    id: `vision_layer_${Lv}_attention`,
    kind: 'vision_attention',
    label: visAttnTitle,
    sublabel: `${qHeads} heads, head_dim ${headDim} · Bidirectional`,
    badge: 'BIDIR ATTN',
    layerIndex: Lv,
    is_causal: false,
    component: 'vision',
    tensors: vAttnTs.map(tref),
    ...resolveParamInfo(vAttnTs, vAttnEst),
    is_expandable: true,
    default_detail_level: 1,
    children: vAttnChildren,
    description: 'Bidirectional multi-head self-attention across image patches (no causal mask).',
    evidence: vAttnTs[0]?.name || `vision_model.encoder.layers.${Lv}.self_attn`,
  }

  const vGateTs = findAny('vision_gate_proj', 'vision')
  const vUpTs = findAny('vision_up_proj', 'vision')
  const vDownTs = findAny('vision_down_proj', 'vision')
  const vFc1Ts = findAny('vision_fc1', 'vision')
  const vFc2Ts = findAny('vision_fc2', 'vision')

  const isVisSwiglu = vision.mlp_type === 'swiglu' || vGateTs.length > 0
  const vActLabel = formatVisionAct(vision.activation || 'gelu')
  const vFfnChildren: SemanticNode[] = []
  let vFfnTs: TensorInfo[] = []
  let vFfnEst: number | null = null

  if (isVisSwiglu) {
    vFfnTs = [...vGateTs, ...vUpTs, ...vDownTs]
    vFfnEst = 3 * Dv * Iv
    vFfnChildren.push(
      {
        id: `vision_layer_${Lv}_gate_proj`,
        kind: 'gate_proj',
        label: 'Vision Gate (gate_proj)',
        sublabel: `${Dv} → ${Iv}`,
        badge: 'LINEAR',
        layerIndex: Lv,
        component: 'vision',
        tensors: vGateTs.map(tref),
        ...resolveParamInfo(vGateTs, Dv * Iv),
        in_dim: Dv,
        out_dim: Iv,
        shape_str: linearShapeStr(vGateTs, Dv, Iv),
        dtype: vGateTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
      },
      {
        id: `vision_layer_${Lv}_act`,
        kind: 'act_op',
        label: `${vActLabel} Non-Linearity`,
        badge: 'ACTIVATION',
        layerIndex: Lv,
        component: 'vision',
        shape_str: `[B, N_tok, ${Iv}]`,
        is_expandable: false,
        default_detail_level: 3,
      },
      {
        id: `vision_layer_${Lv}_up_proj`,
        kind: 'up_proj',
        label: 'Vision Up (up_proj)',
        sublabel: `${Dv} → ${Iv}`,
        badge: 'LINEAR',
        layerIndex: Lv,
        component: 'vision',
        tensors: vUpTs.map(tref),
        ...resolveParamInfo(vUpTs, Dv * Iv),
        in_dim: Dv,
        out_dim: Iv,
        shape_str: linearShapeStr(vUpTs, Dv, Iv),
        dtype: vUpTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
      },
      {
        id: `vision_layer_${Lv}_hadamard`,
        kind: 'hadamard_op',
        label: 'Gate ⊗ Up',
        badge: 'MULTIPLY',
        layerIndex: Lv,
        component: 'vision',
        shape_str: `[B, N_tok, ${Iv}]`,
        is_expandable: false,
        default_detail_level: 3,
      },
      {
        id: `vision_layer_${Lv}_down_proj`,
        kind: 'down_proj',
        label: 'Vision Down (down_proj)',
        sublabel: `${Iv} → ${Dv}`,
        badge: 'LINEAR',
        layerIndex: Lv,
        component: 'vision',
        tensors: vDownTs.map(tref),
        ...resolveParamInfo(vDownTs, Iv * Dv),
        in_dim: Iv,
        out_dim: Dv,
        shape_str: linearShapeStr(vDownTs, Iv, Dv),
        dtype: vDownTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
      },
    )
  } else {
    const vMlpBias1 = vision.attention.bias ? Iv : 0
    const vMlpBias2 = vision.attention.bias ? Dv : 0
    vFfnTs = [...vFc1Ts, ...vFc2Ts]
    vFfnEst = 2 * Dv * Iv + vMlpBias1 + vMlpBias2
    vFfnChildren.push(
      {
        id: `vision_layer_${Lv}_fc1`,
        kind: 'fc1',
        label: 'Vision MLP FC1',
        sublabel: `${Dv} → ${Iv}`,
        badge: 'LINEAR',
        layerIndex: Lv,
        component: 'vision',
        tensors: vFc1Ts.map(tref),
        ...resolveParamInfo(vFc1Ts, Dv * Iv + vMlpBias1),
        in_dim: Dv,
        out_dim: Iv,
        shape_str: linearShapeStr(vFc1Ts, Dv, Iv),
        dtype: vFc1Ts[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        evidence: vFc1Ts[0]?.name || `vision_model.encoder.layers.${Lv}.mlp.fc1.weight`,
      },
      {
        id: `vision_layer_${Lv}_act`,
        kind: 'act_op',
        label: `${vActLabel} Activation`,
        sublabel: `[B, N_tok, ${Iv}]`,
        badge: 'ACTIVATION',
        layerIndex: Lv,
        component: 'vision',
        shape_str: `[B, N_tok, ${Iv}]`,
        is_expandable: false,
        default_detail_level: 3,
      },
      {
        id: `vision_layer_${Lv}_fc2`,
        kind: 'fc2',
        label: 'Vision MLP FC2',
        sublabel: `${Iv} → ${Dv}`,
        badge: 'LINEAR',
        layerIndex: Lv,
        component: 'vision',
        tensors: vFc2Ts.map(tref),
        ...resolveParamInfo(vFc2Ts, Iv * Dv + vMlpBias2),
        in_dim: Iv,
        out_dim: Dv,
        shape_str: linearShapeStr(vFc2Ts, Iv, Dv),
        dtype: vFc2Ts[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        evidence: vFc2Ts[0]?.name || `vision_model.encoder.layers.${Lv}.mlp.fc2.weight`,
      },
    )
  }

  const visFfnNode: SemanticNode = {
    id: `vision_layer_${Lv}_ffn`,
    kind: 'vision_ffn',
    label: isVisSwiglu ? 'Vision SwiGLU' : 'Vision MLP',
    sublabel: isVisSwiglu ? `SwiGLU: ${Dv} → ${Iv} → ${Dv}` : `MLP (${vActLabel}): ${Dv} → ${Iv} → ${Dv}`,
    badge: isVisSwiglu ? 'SWIGLU' : 'MLP',
    layerIndex: Lv,
    component: 'vision',
    tensors: vFfnTs.map(tref),
    ...resolveParamInfo(vFfnTs, vFfnEst),
    is_expandable: true,
    default_detail_level: 1,
    children: vFfnChildren,
    description: isVisSwiglu
      ? 'Gated SwiGLU feed-forward block inside Vision Encoder.'
      : `2-layer Vision MLP (fc1 → ${vActLabel} → fc2).`,
    evidence: vFfnTs[0]?.name || `vision_model.encoder.layers.${Lv}.mlp`,
  }

  const visBlockChildren: SemanticNode[] = [
    buildNormNode({
      id: `vision_layer_${Lv}_norm1`,
      kind: 'vision_norm_1',
      label: `Vision ${vNormLabel} 1`,
      sublabel: `Pre-Attention Norm [${Dv}]`,
      h: Dv,
      normType: vision.norm_type,
      layerIndex: Lv,
      component: 'vision',
      ts: vNorm1Ts,
      fallbackEvidence: `vision_model.encoder.layers.${Lv}.layer_norm1.weight`,
      description: 'Normalizes patch representations prior to bidirectional self-attention.',
      tref,
      resolveParamInfo,
      getShapeStr,
    }),
    visAttnNode,
  ]

  if (vision.layerscale || vLs1Ts.length > 0) {
    visBlockChildren.push({
      id: `vision_layer_${Lv}_ls1`,
      kind: 'vision_layerscale',
      label: 'LayerScale λ₁',
      sublabel: `Per-channel scale [${Dv}]`,
      badge: 'SCALE',
      layerIndex: Lv,
      component: 'vision',
      tensors: vLs1Ts.map(tref),
      ...resolveParamInfo(vLs1Ts, Dv),
      shape_str: vLs1Ts[0]?.shape ? getShapeStr(vLs1Ts[0].shape) : `[${Dv}]`,
      is_expandable: false,
      default_detail_level: 2,
      description: 'Learnable diagonal LayerScale multiplier λ₁ stabilizing deep ViTs.',
      evidence: vLs1Ts[0]?.name || `encoder.layer.${Lv}.layer_scale1.lambda1`,
    })
  }

  visBlockChildren.push(
    {
      id: `vision_layer_${Lv}_res1`,
      kind: 'residual_add_1',
      label: '⊕ Vision Residual 1',
      badge: 'RESIDUAL',
      layerIndex: Lv,
      component: 'vision',
      shape_str: `[B, N_tok, ${Dv}]`,
      is_expandable: false,
      default_detail_level: 1,
    },
    buildNormNode({
      id: `vision_layer_${Lv}_norm2`,
      kind: 'vision_norm_2',
      label: `Vision ${vNormLabel} 2`,
      sublabel: `Pre-MLP Norm [${Dv}]`,
      h: Dv,
      normType: vision.norm_type,
      layerIndex: Lv,
      component: 'vision',
      ts: vNorm2Ts,
      fallbackEvidence: `vision_model.encoder.layers.${Lv}.layer_norm2.weight`,
      description: 'Normalizes patch representations prior to the Vision MLP.',
      tref,
      resolveParamInfo,
      getShapeStr,
    }),
    visFfnNode,
  )

  if (vision.layerscale || vLs2Ts.length > 0) {
    visBlockChildren.push({
      id: `vision_layer_${Lv}_ls2`,
      kind: 'vision_layerscale',
      label: 'LayerScale λ₂',
      sublabel: `Per-channel scale [${Dv}]`,
      badge: 'SCALE',
      layerIndex: Lv,
      component: 'vision',
      tensors: vLs2Ts.map(tref),
      ...resolveParamInfo(vLs2Ts, Dv),
      shape_str: vLs2Ts[0]?.shape ? getShapeStr(vLs2Ts[0].shape) : `[${Dv}]`,
      is_expandable: false,
      default_detail_level: 2,
      description: 'Learnable diagonal LayerScale multiplier λ₂ after Vision MLP.',
      evidence: vLs2Ts[0]?.name || `encoder.layer.${Lv}.layer_scale2.lambda1`,
    })
  }

  visBlockChildren.push({
    id: `vision_layer_${Lv}_res2`,
    kind: 'residual_add_2',
    label: '⊕ Vision Residual 2',
    badge: 'RESIDUAL',
    layerIndex: Lv,
    component: 'vision',
    shape_str: `[B, N_tok, ${Dv}]`,
    is_expandable: false,
    default_detail_level: 1,
  })

  const visBlockNode: SemanticNode = {
    id: `vision_layer_${Lv}_block`,
    kind: 'vision_layer_block',
    label: `Vision Block (Layer ${Lv})`,
    sublabel: 'Norm1 → Bidirectional Attn → Res1 → Norm2 → MLP → Res2',
    badge: 'VISION BLOCK',
    layerIndex: Lv,
    is_causal: false,
    component: 'vision',
    is_expandable: true,
    default_detail_level: 1,
    children: visBlockChildren,
  }

  visionNodes.push({
    id: 'vision_layers_container',
    kind: 'vision_layers_container',
    label: `${vision.num_layers} × Bidirectional Vision Blocks`,
    badge: `×${vision.num_layers}`,
    is_causal: false,
    component: 'vision',
    is_expandable: true,
    default_detail_level: 1,
    children: [visBlockNode],
    description: `Stack of ${vision.num_layers} bidirectional Vision Transformer encoder blocks.`,
  })

  if (vision.num_global_layers > 0) {
    visionNodes.push({
      id: 'vision_global_layers_container',
      kind: 'vision_global_layers_container',
      label: `${vision.num_global_layers} × Global Gated Vision Blocks`,
      sublabel: 'Cross-tile global attention with tanh gates',
      badge: `×${vision.num_global_layers} GLOBAL`,
      is_causal: false,
      component: 'vision',
      is_expandable: false,
      default_detail_level: 1,
      description: 'Global vision transformer layers attending across image tiles (Mllama).',
    })
  }

  const visPostNormTs = findAny('vision_post_norm', 'vision')
  if (vision.post_norm || visPostNormTs.length > 0) {
    visionNodes.push(
      buildNormNode({
        id: 'vision_post_norm',
        kind: 'vision_post_norm',
        label: vision.norm_type === 'rmsnorm' ? 'Vision Post-RMSNorm' : 'Vision Post-LayerNorm',
        sublabel: `Post-Encoder Norm [${Dv}]`,
        h: Dv,
        normType: vision.norm_type,
        component: 'vision',
        ts: visPostNormTs,
        fallbackEvidence: 'vision_model.post_layernorm.weight',
        description: 'Final normalization applied to encoded visual patch tokens.',
        tref,
        resolveParamInfo,
        getShapeStr,
      }),
    )
  }

  if (isStandalone) {
    const poolTs = findAny('vision_pooler', 'vision')
    const clsHeadTs = findAny('vision_classifier', 'vision')
    const projHeadTs = findAny('vision_projection', 'vision')
    const mapHeadTs = findAny('vision_map_head', 'vision')

    let headLabel = 'Vision Features Output'
    let headSub = `[B, ${vision.num_vision_tokens ?? 'N_tok'}, ${Dv}]`
    let headBadge = 'FEATURES'
    let headTs: TensorInfo[] = []
    let headEst: number | null = null
    let headShape: string | null = `[B, N_tok, ${Dv}]`

    if (vision.head_type === 'classifier') {
      headLabel = 'Image Classifier Head'
      headSub = `${Dv} → ${vision.num_labels ?? '?'} classes`
      headBadge = 'CLASSIFIER'
      headTs = clsHeadTs
      headEst = vision.num_labels ? Dv * vision.num_labels + vision.num_labels : null
      headShape = linearShapeStr(headTs, Dv, vision.num_labels)
    } else if (vision.head_type === 'projection') {
      headLabel = 'Visual Projection Head'
      headSub = `${Dv} → ${vision.projection_dim ?? '?'} contrastive embed`
      headBadge = 'PROJECTION'
      headTs = projHeadTs
      headEst = vision.projection_dim ? Dv * vision.projection_dim : null
      headShape = linearShapeStr(headTs, Dv, vision.projection_dim)
    } else if (vision.head_type === 'map_head') {
      headLabel = 'SigLIP MAP Attention Pool'
      headSub = `Multihead Attention Pooling [B, ${Dv}]`
      headBadge = 'MAP HEAD'
      headTs = mapHeadTs
      headEst = Dv + 4 * Dv * Dv + 4 * Dv + 2 * Dv + 2 * Dv * Iv + Iv + Dv
      headShape = `[B, ${Dv}]`
    } else if (vision.head_type === 'pooler') {
      headLabel = 'Vision Pooler ([CLS])'
      headSub = `[CLS] → Linear(${Dv} → ${Dv}) + tanh`
      headBadge = 'POOLER'
      headTs = poolTs
      headEst = Dv * Dv + Dv
      headShape = linearShapeStr(headTs, Dv, Dv)
    }

    visionNodes.push({
      id: 'vision_head',
      kind: 'vision_head',
      label: headLabel,
      sublabel: headSub,
      badge: headBadge,
      component: 'vision',
      tensors: headTs.map(tref),
      ...resolveParamInfo(headTs, headEst),
      in_dim: Dv,
      out_dim: vision.num_labels ?? vision.projection_dim ?? Dv,
      shape_str: headShape,
      dtype: headTs[0]?.dtype || null,
      is_expandable: false,
      default_detail_level: 1,
      description: 'Standalone Vision Encoder output / pooling / classification head.',
      evidence: headTs[0]?.name || `vision_head (${vision.head_type})`,
    })
  }

  return visionNodes
}

export function buildVisionTower2D(detected: VisionTowerDetectedSpec, ctx: Block2DContext): SemanticNode {
  const children = buildVisionNodesList(detected, ctx)
  return {
    id: 'vision_layers_container',
    kind: 'vision_layers_container',
    label: 'Vision Tower',
    component: 'vision',
    is_causal: false,
    is_expandable: true,
    default_detail_level: 1,
    children,
  }
}
