import type { SemanticNode } from '../../../engine/semantic/types'
import type { Block2DContext } from '../types'
import type { MlaDetectedSpec } from './detect'

/**
 * Builds the complete Preset 1/2/3 SemanticNode subtree for Multi-Head Latent Attention (MLA).
 */
export function buildMla2D(detected: MlaDetectedSpec, ctx: Block2DContext): SemanticNode {
  const { spec, layerIdx: L, component: comp, idPrefix, hiddenSize: h, isCausal, helpers } = ctx
  const { tref, findAny, resolveParamInfo, linearShapeStr, getShapeStr } = helpers
  const m = detected.mla
  const qHeads = ctx.numHeads ?? detected.numHeads
  const kvHeads = ctx.numKvHeads ?? detected.numKvHeads
  const headDim = ctx.headDim ?? detected.headDim

  const qaTs = findAny('attention_q_a', comp)
  const qbTs = findAny('attention_q_b', comp)
  const kvaAllTs = findAny('attention_kv_a', comp)
  const attnNormTs = findAny('attention_norm', comp)
  const qaNormTs = [...attnNormTs, ...kvaAllTs].filter(t => t.name.includes('q_a_layernorm'))
  const kvaNormTs = [...attnNormTs, ...kvaAllTs].filter(t => t.name.includes('kv_a_layernorm'))
  const kvaTs = kvaAllTs.filter(t => !t.name.includes('layernorm'))
  const kvbTs = findAny('attention_kv_b', comp)
  const oTs = findAny('o_proj', comp)

  const qkDim = m.qk_nope_head_dim + m.qk_rope_head_dim
  const qOutDim = qHeads * qkDim
  const kvOutDim = qHeads * (m.qk_nope_head_dim + m.v_head_dim)
  const oInDim = qHeads * m.v_head_dim

  const attnChildren: SemanticNode[] = []

  if (m.q_lora_rank) {
    attnChildren.push(
      {
        id: `${idPrefix}_qa`,
        kind: 'mla_latent',
        label: 'Q Latent Down-Proj (q_a_proj)',
        sublabel: `${h} → ${m.q_lora_rank}`,
        badge: 'LINEAR',
        layerIndex: L,
        component: 'text',
        tensors: qaTs.map(tref),
        ...resolveParamInfo(qaTs, h * m.q_lora_rank),
        in_dim: h,
        out_dim: m.q_lora_rank,
        shape_str: linearShapeStr(qaTs, h, m.q_lora_rank),
        dtype: qaTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Compresses queries into low-rank latent q_c.',
        evidence: qaTs[0]?.name || `model.layers.${L}.self_attn.q_a_proj.weight`,
      },
      {
        id: `${idPrefix}_qa_norm`,
        kind: 'mla_norm',
        label: 'Q Latent RMSNorm (q_a_layernorm)',
        sublabel: `[${m.q_lora_rank}]`,
        badge: 'NORM',
        layerIndex: L,
        component: 'text',
        tensors: qaNormTs.map(tref),
        ...resolveParamInfo(qaNormTs, m.q_lora_rank),
        in_dim: m.q_lora_rank,
        out_dim: m.q_lora_rank,
        shape_str: qaNormTs[0]?.shape ? getShapeStr(qaNormTs[0].shape) : `[${m.q_lora_rank}]`,
        dtype: qaNormTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Normalizes compressed query latent before up-projection.',
        evidence: qaNormTs[0]?.name || `model.layers.${L}.self_attn.q_a_layernorm.weight`,
      },
    )
  }

  const qbInDim = m.q_lora_rank ?? h
  attnChildren.push(
    {
      id: `${idPrefix}_qb`,
      kind: 'q_proj',
      label: 'Q Latent Up-Proj (q_b_proj)',
      sublabel: `${qbInDim} → ${qOutDim} (${qHeads}×(${m.qk_nope_head_dim}+${m.qk_rope_head_dim}))`,
      badge: 'LINEAR',
      layerIndex: L,
      component: 'text',
      tensors: qbTs.map(tref),
      ...resolveParamInfo(qbTs, qbInDim * qOutDim),
      in_dim: qbInDim,
      out_dim: qOutDim,
      shape_str: linearShapeStr(qbTs, qbInDim, qOutDim),
      dtype: qbTs[0]?.dtype || null,
      is_expandable: false,
      default_detail_level: 2,
      description: 'Up-projects latent query into per-head nope and decoupled RoPE query parts.',
      evidence: qbTs[0]?.name || `model.layers.${L}.self_attn.q_b_proj.weight`,
    },
    {
      id: `${idPrefix}_kva`,
      kind: 'mla_latent',
      label: 'KV Latent Down-Proj (kv_a_proj)',
      sublabel: `${h} → ${m.kv_lora_rank} + ${m.qk_rope_head_dim} (c_KV + k_rope)`,
      badge: 'LINEAR',
      layerIndex: L,
      component: 'text',
      tensors: kvaTs.map(tref),
      ...resolveParamInfo(kvaTs, h * (m.kv_lora_rank + m.qk_rope_head_dim)),
      in_dim: h,
      out_dim: m.kv_lora_rank + m.qk_rope_head_dim,
      shape_str: linearShapeStr(kvaTs, h, m.kv_lora_rank + m.qk_rope_head_dim),
      dtype: kvaTs[0]?.dtype || null,
      is_expandable: false,
      default_detail_level: 2,
      description: 'Compresses KV cache into shared latent c_KV plus decoupled MQA RoPE key.',
      evidence: kvaTs[0]?.name || `model.layers.${L}.self_attn.kv_a_proj_with_mqa.weight`,
    },
    {
      id: `${idPrefix}_kva_norm`,
      kind: 'mla_norm',
      label: 'KV Latent RMSNorm (kv_a_layernorm)',
      sublabel: `[${m.kv_lora_rank}]`,
      badge: 'NORM',
      layerIndex: L,
      component: 'text',
      tensors: kvaNormTs.map(tref),
      ...resolveParamInfo(kvaNormTs, m.kv_lora_rank),
      in_dim: m.kv_lora_rank,
      out_dim: m.kv_lora_rank,
      shape_str: kvaNormTs[0]?.shape ? getShapeStr(kvaNormTs[0].shape) : `[${m.kv_lora_rank}]`,
      dtype: kvaNormTs[0]?.dtype || null,
      is_expandable: false,
      default_detail_level: 2,
      description: 'Normalizes compressed KV latent c_KV cached per token.',
      evidence: kvaNormTs[0]?.name || `model.layers.${L}.self_attn.kv_a_layernorm.weight`,
    },
    {
      id: `${idPrefix}_kvb`,
      kind: 'v_proj',
      label: 'KV Latent Up-Proj (kv_b_proj)',
      sublabel: `${m.kv_lora_rank} → ${kvOutDim} (${qHeads}×(${m.qk_nope_head_dim}+${m.v_head_dim}))`,
      badge: 'LINEAR',
      layerIndex: L,
      component: 'text',
      tensors: kvbTs.map(tref),
      ...resolveParamInfo(kvbTs, m.kv_lora_rank * kvOutDim),
      in_dim: m.kv_lora_rank,
      out_dim: kvOutDim,
      shape_str: linearShapeStr(kvbTs, m.kv_lora_rank, kvOutDim),
      dtype: kvbTs[0]?.dtype || null,
      is_expandable: false,
      default_detail_level: 2,
      description: 'Up-projects compressed c_KV into per-head K_nope and V heads.',
      evidence: kvbTs[0]?.name || `model.layers.${L}.self_attn.kv_b_proj.weight`,
    },
    {
      id: `${idPrefix}_decoupled_rope`,
      kind: 'decoupled_rope',
      label: 'Decoupled RoPE (q_rope, k_rope)',
      sublabel: `d_rope = ${m.qk_rope_head_dim} · θ = ${spec.rope_theta || 10000}`,
      badge: 'ROTARY',
      layerIndex: L,
      component: 'text',
      shape_str: `[${qHeads}, S, ${m.qk_rope_head_dim}]`,
      is_expandable: false,
      default_detail_level: 2,
      description: 'Applies rotary embeddings strictly to the decoupled RoPE slices of Q and K.',
    },
    {
      id: `${idPrefix}_attn_scores`,
      kind: 'attn_scores',
      label: 'MLA Dot-Product (Q·Kᵀ / √(d_nope+d_rope))',
      sublabel: `[${qHeads}, S, S] · d_qk=${qkDim}`,
      badge: 'MATMUL',
      layerIndex: L,
      component: 'text',
      shape_str: `[${qHeads}, seq, seq]`,
      is_expandable: false,
      default_detail_level: 3,
      description: 'Combines nope and decoupled RoPE dot products for attention scores.',
    },
    {
      id: `${idPrefix}_softmax`,
      kind: 'softmax_op',
      label: 'Causal Mask + Softmax',
      sublabel: 'causal, rows sum to 1',
      badge: 'SOFTMAX',
      layerIndex: L,
      is_causal: true,
      component: 'text',
      shape_str: `[${qHeads}, seq, seq]`,
      is_expandable: false,
      default_detail_level: 3,
      description: 'Applies causal mask and row-wise softmax over MLA attention scores.',
    },
    {
      id: `${idPrefix}_attn_ctx`,
      kind: 'attn_context',
      label: 'Value Aggregation (Scores · V)',
      sublabel: `[B, S, ${oInDim}] (${qHeads} × ${m.v_head_dim})`,
      badge: 'MATMUL',
      layerIndex: L,
      component: 'text',
      shape_str: `[B, seq, ${oInDim}]`,
      is_expandable: false,
      default_detail_level: 3,
      description: 'Aggregates MLA V heads into context tensor.',
    },
    {
      id: `${idPrefix}_o_proj`,
      kind: 'o_proj',
      label: 'Output Projection (o_proj)',
      sublabel: `${oInDim} → ${h}`,
      badge: 'LINEAR',
      layerIndex: L,
      component: 'text',
      tensors: oTs.map(tref),
      ...resolveParamInfo(oTs, oInDim * h),
      in_dim: oInDim,
      out_dim: h,
      shape_str: linearShapeStr(oTs, oInDim, h),
      dtype: oTs[0]?.dtype || null,
      is_expandable: false,
      default_detail_level: 2,
      description: 'Projects MLA head outputs back to residual stream dimension.',
      evidence: oTs[0]?.name || `model.layers.${L}.self_attn.o_proj.weight`,
    },
  )

  const attnAllTs = [...qaTs, ...qbTs, ...kvaAllTs, ...kvbTs, ...oTs]
  const attnEstParams =
    (m.q_lora_rank ? h * m.q_lora_rank + m.q_lora_rank + m.q_lora_rank * qOutDim : h * qOutDim) +
    h * (m.kv_lora_rank + m.qk_rope_head_dim) +
    m.kv_lora_rank +
    m.kv_lora_rank * kvOutDim +
    oInDim * h

  return {
    id: `${idPrefix}_attention`,
    kind: 'attention',
    label: 'Multi-head Latent Attention',
    sublabel: `${qHeads} heads, ${kvHeads} KV groups, head_dim ${headDim}${ctx.modeHint ?? ''}`,
    badge: 'ATTENTION',
    layerIndex: L,
    is_causal: isCausal,
    component: comp,
    tensors: attnAllTs.map(tref),
    ...resolveParamInfo(attnAllTs, attnEstParams),
    in_dim: h,
    out_dim: h,
    is_expandable: true,
    default_detail_level: 1,
    children: attnChildren,
  }
}
