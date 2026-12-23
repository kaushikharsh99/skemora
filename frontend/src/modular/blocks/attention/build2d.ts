import type { SemanticNode } from '../../../engine/semantic/types'
import { usesRope } from '../../../engine/spec'
import type { TensorInfo } from '../../../graph/types'
import type { Block2DContext } from '../types'
import type { AttentionDetectedSpec } from './detect'

/**
 * Builds 2D SemanticNode subtrees for Cross-Attention and standard Self-Attention
 * (MHA, GQA, MQA, Sliding Window, QK-Norm, RoPE, 3D M-RoPE, Indexed GQA).
 */
export function buildAttention2D(detected: AttentionDetectedSpec, ctx: Block2DContext): SemanticNode {
  const { spec, layerIdx: L, component: comp, idPrefix, hiddenSize: h, isSeq2SeqEnc, helpers } = ctx
  const { tref, findAny, resolveParamInfo, linearShapeStr, getShapeStr } = helpers
  const qHeads = ctx.numHeads ?? detected.numHeads
  const kvHeads = ctx.numKvHeads ?? detected.numKvHeads
  const headDim = ctx.headDim ?? detected.headDim
  const isGpt2 = spec.model_type.toLowerCase() === 'gpt2'
  const isBloom = spec.model_type.toLowerCase() === 'bloom'

  if (detected.isCrossLayer) {
    const cqTs = findAny('cross_q_proj', 'text')
    const ckTs = findAny('cross_k_proj', 'text')
    const cvTs = findAny('cross_v_proj', 'text')
    const coTs = findAny('cross_o_proj', 'text')
    const cqnTs = findAny('cross_q_norm', 'text')
    const cknTs = findAny('cross_k_norm', 'text')
    const cGateTs = findAny('cross_attn_gate', 'text')
    const allCrossTs = [...cqTs, ...ckTs, ...cvTs, ...coTs, ...cqnTs, ...cknTs, ...cGateTs]
    const qDim = qHeads * headDim
    const kvDim = kvHeads * headDim

    const children: SemanticNode[] = [
      {
        id: `${idPrefix}_cross_q_proj`,
        kind: 'q_proj',
        label: 'Cross-Attn Query (Q_text)',
        sublabel: `Text ${h} → ${qDim} (${qHeads} × ${headDim})`,
        badge: 'LINEAR',
        layerIndex: L,
        component: 'text',
        tensors: cqTs.map(tref),
        ...resolveParamInfo(cqTs, h * qDim),
        in_dim: h,
        out_dim: qDim,
        shape_str: linearShapeStr(cqTs, h, qDim),
        dtype: cqTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Projects text decoder hidden states into query vectors.',
        evidence: cqTs[0]?.name || `model.layers.${L}.cross_attn.q_proj.weight`,
      },
      {
        id: `${idPrefix}_cross_k_proj`,
        kind: 'k_proj',
        label: 'Cross-Attn Key (K_vis)',
        sublabel: `Vision ${h} → ${kvDim} (${kvHeads} × ${headDim})`,
        badge: 'LINEAR',
        layerIndex: L,
        component: 'text',
        tensors: ckTs.map(tref),
        ...resolveParamInfo(ckTs, h * kvDim),
        in_dim: h,
        out_dim: kvDim,
        shape_str: linearShapeStr(ckTs, h, kvDim),
        dtype: ckTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Projects projected vision features into cross-attention keys.',
        evidence: ckTs[0]?.name || `model.layers.${L}.cross_attn.k_proj.weight`,
      },
      {
        id: `${idPrefix}_cross_v_proj`,
        kind: 'v_proj',
        label: 'Cross-Attn Value (V_vis)',
        sublabel: `Vision ${h} → ${kvDim} (${kvHeads} × ${headDim})`,
        badge: 'LINEAR',
        layerIndex: L,
        component: 'text',
        tensors: cvTs.map(tref),
        ...resolveParamInfo(cvTs, h * kvDim),
        in_dim: h,
        out_dim: kvDim,
        shape_str: linearShapeStr(cvTs, h, kvDim),
        dtype: cvTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Projects projected vision features into cross-attention values.',
        evidence: cvTs[0]?.name || `model.layers.${L}.cross_attn.v_proj.weight`,
      },
      {
        id: `${idPrefix}_cross_qk_norm`,
        kind: 'qk_norm',
        label: 'Cross-Attn QK-Norm',
        sublabel: `RMSNorm [${headDim}] on Q_text & K_vis`,
        badge: 'NORM',
        layerIndex: L,
        component: 'text',
        tensors: [...cqnTs, ...cknTs].map(tref),
        ...resolveParamInfo([...cqnTs, ...cknTs], 2 * headDim),
        shape_str: cqnTs[0]?.shape ? getShapeStr(cqnTs[0].shape) : `[${headDim}]`,
        dtype: cqnTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Normalizes text queries and vision keys before cross-attention scoring.',
        evidence: cqnTs[0]?.name || `model.layers.${L}.cross_attn.q_norm.weight`,
      },
      {
        id: `${idPrefix}_cross_scores`,
        kind: 'attn_scores',
        label: 'Cross-Attn Dot-Product (Q_text · K_visᵀ / √d)',
        sublabel: `Non-square [${qHeads}, S_text, N_vis]`,
        badge: 'MATMUL',
        layerIndex: L,
        component: 'text',
        shape_str: `[${qHeads}, S_text, N_vis]`,
        is_expandable: false,
        default_detail_level: 3,
        description: 'Computes similarity between every text token and every projected visual token.',
      },
      {
        id: `${idPrefix}_cross_softmax`,
        kind: 'softmax_bidir_op',
        label: 'Cross-Attention Softmax (Full Vision)',
        sublabel: 'every image token',
        badge: 'SOFTMAX',
        layerIndex: L,
        is_causal: false,
        component: 'text',
        shape_str: `[${qHeads}, S_text, N_vis]`,
        is_expandable: false,
        default_detail_level: 3,
        description: 'Normalizes cross-attention scores across all vision tokens without a causal mask.',
      },
      {
        id: `${idPrefix}_cross_ctx`,
        kind: 'attn_context',
        label: 'Visual Context (Scores · V_vis)',
        sublabel: `[B, S_text, ${qDim}]`,
        badge: 'MATMUL',
        layerIndex: L,
        component: 'text',
        shape_str: `[B, S_text, ${qDim}]`,
        is_expandable: false,
        default_detail_level: 3,
        description: 'Aggregates visual values into text token representations.',
      },
      {
        id: `${idPrefix}_cross_o_proj`,
        kind: 'o_proj',
        label: 'Cross-Attn Output (o_proj)',
        sublabel: `${qDim} → ${h}`,
        badge: 'LINEAR',
        layerIndex: L,
        component: 'text',
        tensors: coTs.map(tref),
        ...resolveParamInfo(coTs, qDim * h),
        in_dim: qDim,
        out_dim: h,
        shape_str: linearShapeStr(coTs, qDim, h),
        dtype: coTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Projects cross-attention output back into the LLM hidden dimension.',
        evidence: coTs[0]?.name || `model.layers.${L}.cross_attn.o_proj.weight`,
      },
      {
        id: `${idPrefix}_cross_gate`,
        kind: 'cross_gate',
        label: 'tanh(cross_attn_attn_gate)',
        sublabel: 'Learnable gated visual injection [1]',
        badge: 'GATE',
        layerIndex: L,
        component: 'text',
        tensors: cGateTs.map(tref),
        ...resolveParamInfo(cGateTs, 1),
        shape_str: cGateTs[0]?.shape ? getShapeStr(cGateTs[0].shape) : '[1]',
        dtype: cGateTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Modulates visual cross-attention residual contribution during training and inference.',
        evidence: cGateTs[0]?.name || `model.layers.${L}.cross_attn_attn_gate`,
      },
    ]

    const crossEst = h * qDim + 2 * h * kvDim + qDim * h + 2 * headDim + 1
    return {
      id: `${idPrefix}_cross_attention`,
      kind: 'cross_attention',
      label: 'Cross-Attention (Q_text · K_visᵀ)',
      sublabel: `${qHeads} Q_text heads · ${kvHeads} K,V_vis groups + tanh(gate)`,
      badge: 'CROSS-ATTN',
      layerIndex: L,
      is_causal: false,
      component: 'text',
      tensors: allCrossTs.map(tref),
      ...resolveParamInfo(allCrossTs, crossEst),
      is_expandable: true,
      default_detail_level: 1,
      children,
      description: 'Gated cross-attention injecting projected vision features into the text decoder residual stream.',
      evidence: allCrossTs[0]?.name || `model.layers.${L}.cross_attn`,
    }
  }

  // Standard / GQA / MQA / Sliding Self-Attention
  const qTs = findAny('q_proj', comp)
  const kTs = findAny('k_proj', comp)
  const vTs = findAny('v_proj', comp)
  const oTs = findAny('o_proj', comp)
  const qkvFusedTs = findAny('attention_qkv_fused', comp)
  const qNormTs = findAny('q_norm', comp)
  const kNormTs = findAny('k_norm', comp)
  const attnRawTs = findAny('attention', comp)

  const attnChildren: SemanticNode[] = []
  let attnAllTs: TensorInfo[] = []
  const qDim = qHeads * headDim
  const qWidth = spec.delta ? qDim * 2 : qDim
  const kvDim = kvHeads * headDim
  const useFusedQkv = Boolean(spec.attention?.qkv_fused || (qkvFusedTs.length > 0 && qTs.length === 0))

  if (useFusedQkv) {
    const fusedOut = qDim + 2 * kvDim
    const fusedBias = spec.attention?.attention_bias ? fusedOut : 0
    attnChildren.push({
      id: `${idPrefix}_qkv_proj`,
      kind: 'qkv_fused',
      label: isGpt2
        ? 'Fused QKV (c_attn)'
        : isBloom
          ? 'Fused QKV (query_key_value)'
          : 'Fused QKV Projection (qkv_proj)',
      sublabel: `${h} → ${fusedOut} (Q:${qDim} + K:${kvDim} + V:${kvDim})`,
      badge: 'FUSED QKV',
      layerIndex: L,
      component: 'text',
      tensors: qkvFusedTs.map(tref),
      ...resolveParamInfo(qkvFusedTs, h * fusedOut + fusedBias),
      in_dim: h,
      out_dim: fusedOut,
      shape_str: linearShapeStr(qkvFusedTs, h, fusedOut, isGpt2),
      dtype: qkvFusedTs[0]?.dtype || null,
      is_expandable: false,
      default_detail_level: 2,
      description: 'Computes Q, K, and V projections in a single fused linear transformation.',
      evidence:
        qkvFusedTs[0]?.name ||
        (isGpt2
          ? `transformer.h.${L}.attn.c_attn.weight`
          : isBloom
            ? `h.${L}.self_attention.query_key_value.weight`
            : `model.layers.${L}.self_attn.qkv_proj.weight`),
    })
    attnAllTs = [...qkvFusedTs, ...qNormTs, ...kNormTs, ...oTs]
  } else {
    const qBias = spec.attention?.attention_bias ? qDim : 0
    const kvBias = spec.attention?.attention_bias ? kvDim : 0
    attnChildren.push(
      {
        id: `${idPrefix}_q_proj`,
        kind: 'q_proj',
        label: spec.delta ? 'Query + output gate' : 'Query Projection (q_proj)',
        sublabel: spec.delta ? `${h} → 2 × ${qDim}` : `${h} → ${qDim} (${qHeads} heads × ${headDim})`,
        badge: 'LINEAR',
        layerIndex: L,
        component: 'text',
        tensors: qTs.map(tref),
        ...resolveParamInfo(qTs, h * qWidth + qBias),
        in_dim: h,
        out_dim: qWidth,
        shape_str: linearShapeStr(qTs, h, qWidth, false),
        dtype: qTs[0]?.dtype || null,
        is_expandable: true,
        default_detail_level: 2,
        description: 'Projects normalized token representations into query vectors for attention routing.',
        evidence: qTs[0]?.name || `model.layers.${L}.self_attn.q_proj.weight`,
      },
      {
        id: `${idPrefix}_k_proj`,
        kind: 'k_proj',
        label: 'Key Projection (k_proj)',
        sublabel: `${h} → ${kvDim} (${kvHeads} KV groups × ${headDim})`,
        badge: 'LINEAR',
        layerIndex: L,
        component: 'text',
        tensors: kTs.map(tref),
        ...resolveParamInfo(kTs, h * kvDim + kvBias),
        in_dim: h,
        out_dim: kvDim,
        shape_str: linearShapeStr(kTs, h, kvDim, false),
        dtype: kTs[0]?.dtype || null,
        is_expandable: true,
        default_detail_level: 2,
        description: 'Projects normalized token representations into key vectors used for dot-product matching.',
        evidence: kTs[0]?.name || `model.layers.${L}.self_attn.k_proj.weight`,
      },
      {
        id: `${idPrefix}_v_proj`,
        kind: 'v_proj',
        label: 'Value Projection (v_proj)',
        sublabel: `${h} → ${kvDim} (${kvHeads} KV groups × ${headDim})`,
        badge: 'LINEAR',
        layerIndex: L,
        component: 'text',
        tensors: vTs.map(tref),
        ...resolveParamInfo(vTs, h * kvDim + kvBias),
        in_dim: h,
        out_dim: kvDim,
        shape_str: linearShapeStr(vTs, h, kvDim, false),
        dtype: vTs[0]?.dtype || null,
        is_expandable: true,
        default_detail_level: 2,
        description: 'Projects token representations into value vectors aggregated by attention weights.',
        evidence: vTs[0]?.name || `model.layers.${L}.self_attn.v_proj.weight`,
      },
    )
    attnAllTs = [...qTs, ...kTs, ...vTs, ...qNormTs, ...kNormTs, ...oTs]
  }

  const hasQkNorm = Boolean(spec.attention?.qk_norm || qNormTs.length > 0 || kNormTs.length > 0)
  if (hasQkNorm) {
    const perHead = spec.attention?.qk_norm_per_head !== false
    const qkNormEst = perHead ? 2 * headDim : qDim + kvDim
    attnChildren.push({
      id: `${idPrefix}_qk_norm`,
      kind: 'qk_norm',
      label: 'Query & Key RMSNorm (QK-Norm)',
      sublabel: perHead ? `Per-head [${headDim}]` : `Full Q[${qDim}] / K[${kvDim}]`,
      badge: 'NORM',
      layerIndex: L,
      component: 'text',
      tensors: [...qNormTs, ...kNormTs].map(tref),
      ...resolveParamInfo([...qNormTs, ...kNormTs], qkNormEst),
      shape_str: qNormTs[0]?.shape ? getShapeStr(qNormTs[0].shape) : `[${perHead ? headDim : qDim}]`,
      dtype: qNormTs[0]?.dtype || null,
      is_expandable: false,
      default_detail_level: 2,
      description: 'Normalizes query and key vectors before RoPE to stabilize attention logits.',
      evidence: qNormTs[0]?.name || `model.layers.${L}.self_attn.q_norm.weight`,
    })
  }

  if (spec.modality === 'vlm' && spec.fusion?.mrope_section) {
    attnChildren.push({
      id: `${idPrefix}_rope`,
      kind: 'mrope_op',
      label: '3D M-RoPE (T, H, W)',
      sublabel: `Sections [${spec.fusion.mrope_section.join(', ')}] · θ = ${spec.rope_theta || 1000000}`,
      badge: 'M-ROPE',
      layerIndex: L,
      component: 'text',
      is_expandable: false,
      default_detail_level: 2,
      description: 'Multimodal 3D Rotary Position Embedding partitioning head dims across temporal, height, and width coordinates.',
    })
  } else if (usesRope(spec, L)) {
    attnChildren.push({
      id: `${idPrefix}_rope`,
      kind: 'rope_op',
      label: 'Rotary Position Embedding (RoPE)',
      sublabel: `Base θ = ${spec.rope_theta || 10000}`,
      badge: 'ROTARY',
      layerIndex: L,
      component: 'text',
      is_expandable: false,
      default_detail_level: 2,
      description: 'Rotates query and key vectors in 2D subspaces according to token position.',
    })
  }

  const layerType = spec.layer_types?.[L]
  const isEncoder = spec.modality === 'encoder_only' || Boolean(isSeq2SeqEnc)
  const isPrefixBidir = Boolean(spec.modality === 'vlm' && spec.fusion?.image_token_bidirectional)
  const isSliding = Boolean(spec.attention?.sliding_window && (!spec.layer_types || layerType === 'sliding_attention'))
  const maskLabel = isEncoder
    ? isSliding
      ? `Bidirectional Window (W=${spec.attention.sliding_window}) + Softmax`
      : 'Bidirectional Attention + Softmax'
    : isPrefixBidir
      ? isSliding
        ? `Prefix-Bidirectional (Image) + Sliding (W=${spec.attention.sliding_window})`
        : spec.layer_types
          ? 'Prefix-Bidirectional (Image) + Full Causal'
          : 'Prefix-Bidirectional (Image) + Causal (Text) + Softmax'
      : isSliding
        ? `Sliding Window Causal (W=${spec.attention.sliding_window}) + Softmax`
        : 'Causal Mask + Softmax'
  const maskSublabel = isEncoder
    ? isSliding
      ? `window ${spec.attention.sliding_window}, bidirectional`
      : 'all tokens attend bidirectionally'
    : isPrefixBidir
      ? isSliding
        ? `image bidir, text W=${spec.attention.sliding_window} causal`
        : 'image bidir, text causal'
      : isSliding
        ? `window ${spec.attention.sliding_window}, causal`
        : 'causal, rows sum to 1'

  attnChildren.push(
    {
      id: `${idPrefix}_attn_scores`,
      kind: 'attn_scores',
      label: 'Scaled Dot-Product (Q · Kᵀ / √d)',
      sublabel:
        (kvHeads < qHeads
          ? `÷√${headDim}, K shared ×${Math.round(qHeads / kvHeads)}`
          : `scaled by 1/√${headDim}`) + (spec.positional === 'alibi' ? ' + ALiBi bias' : ''),
      badge: 'MATMUL',
      layerIndex: L,
      component: 'text',
      shape_str: `[${qHeads}, seq, seq]`,
      is_expandable: false,
      default_detail_level: 3,
      description: 'Computes pairwise attention compatibility scores between queries and keys.',
    },
    {
      id: `${idPrefix}_softmax`,
      kind: isEncoder ? 'softmax_bidir_op' : 'softmax_op',
      label: maskLabel,
      sublabel: maskSublabel,
      badge: 'SOFTMAX',
      layerIndex: L,
      is_causal: !isEncoder,
      component: 'text',
      shape_str: `[${qHeads}, seq, seq]`,
      is_expandable: false,
      default_detail_level: 3,
      description: 'Applies attention mask and normalizes scores into attention probabilities.',
    },
    {
      id: `${idPrefix}_attn_ctx`,
      kind: 'attn_context',
      label: 'Value Aggregation (Scores · V)',
      sublabel: `${qHeads} heads × ${headDim} concatenated`,
      badge: 'MATMUL',
      layerIndex: L,
      component: 'text',
      shape_str: `[B, seq, ${qDim}]`,
      is_expandable: false,
      default_detail_level: 3,
      description: 'Multiplies attention probabilities by value vectors.',
    },
  )

  const oBias = spec.attention?.o_proj_bias ? h : 0
  attnChildren.push({
    id: `${idPrefix}_o_proj`,
    kind: 'o_proj',
    label: isGpt2 ? 'Output Projection (c_proj)' : isBloom ? 'Output Projection (dense)' : 'Output Projection (o_proj)',
    sublabel: `${qDim} → ${h}`,
    badge: 'LINEAR',
    layerIndex: L,
    component: 'text',
    tensors: oTs.map(tref),
    ...resolveParamInfo(oTs, qDim * h + oBias),
    in_dim: qDim,
    out_dim: h,
    shape_str: linearShapeStr(oTs, qDim, h, isGpt2),
    dtype: oTs[0]?.dtype || null,
    is_expandable: true,
    default_detail_level: 2,
    description: 'Combines multi-head attention outputs back into the residual stream dimension.',
    evidence:
      oTs[0]?.name ||
      (isGpt2
        ? `transformer.h.${L}.attn.c_proj.weight`
        : isBloom
          ? `h.${L}.self_attention.dense.weight`
          : `model.layers.${L}.self_attn.o_proj.weight`),
  })

  const attnEstParams =
    h * qWidth +
    2 * h * kvDim +
    qDim * h +
    (spec.attention?.attention_bias ? qDim + 2 * kvDim : 0) +
    oBias +
    (hasQkNorm ? (spec.attention?.qk_norm_per_head !== false ? 2 * headDim : qDim + kvDim) : 0)

  const attnKindLabel = spec.delta?.indexBudget
    ? 'Indexed grouped-query attention'
    : isEncoder
      ? spec.attention?.kind === 'GQA'
        ? 'Bidirectional grouped-query attention'
        : spec.attention?.kind === 'MQA'
          ? 'Bidirectional multi-query attention'
          : 'Bidirectional multi-head attention'
      : spec.attention?.kind === 'GQA'
        ? 'Masked grouped-query attention'
        : spec.attention?.kind === 'MQA'
          ? 'Masked multi-query attention'
          : 'Masked multi-head attention'

  const scopedAttnTs = attnAllTs.length > 0 ? attnAllTs : attnRawTs
  return {
    id: `${idPrefix}_attention`,
    kind: 'attention',
    label: attnKindLabel,
    sublabel: `${qHeads} heads, ${kvHeads} KV groups, head_dim ${headDim}${ctx.modeHint ?? ''}`,
    badge: 'ATTENTION',
    layerIndex: L,
    is_causal: !isEncoder,
    component: comp,
    tensors: scopedAttnTs.map(tref),
    ...resolveParamInfo(scopedAttnTs, attnEstParams),
    is_expandable: true,
    default_detail_level: 1,
    children: attnChildren,
    description: `${isEncoder ? 'Bidirectional' : 'Causal'} self-attention with ${qHeads} query heads and ${kvHeads} KV groups.`,
    evidence: scopedAttnTs[0]?.name || `model.layers.${L}.self_attn`,
  }
}
