import type { FlowStage } from '../../../engine/semantic/flowSimulation'
import type { WalkthroughStep } from '../../../engine/semantic/walkthroughSteps'
import type {
  BlockFlowContext,
  BlockFlowStageInput,
  BlockNarrationContext,
  BlockStageNarration,
  BlockWalkthroughContext,
} from '../types'
import { detectAttention } from '../attention/detect'
import { narrateAttentionStage } from '../attention/choreography'
import { computeMlaKvSavings, type MlaDetectedSpec } from './detect'

const fmt = (v: number | null | undefined) =>
  typeof v === 'number' && Number.isFinite(v) ? v.toLocaleString('en-US') : '?'

export function buildMlaFlowStages(detected: MlaDetectedSpec, ctx: BlockFlowContext): FlowStage[] {
  const { spec, layerIdx: L, stagePrefix: sp, resolveIds, attnNodeId } = ctx
  const H = spec.hidden_size
  const S = ctx.seqLen ?? ctx.tokens?.length ?? 4
  const m = detected.mla
  const qHeads = detected.numHeads
  const qkDim = m.qk_nope_head_dim + m.qk_rope_head_dim
  const fromNorm1 = spec.norm_mode === 'post' ? ctx.incomingIds : ctx.norm1Ids

  return [
    {
      id: `${sp}mla_latent_proj`,
      title: 'MLA Low-Rank Latent Compression',
      subtitle: `Compresses KV to c_KV[${m.kv_lora_rank}] + k_rope[${m.qk_rope_head_dim}]`,
      formula: 'c_KV, k_rope = kv_a_proj(x); c_Q = q_a_proj(x)',
      role: 'weights',
      animationKind: 'qkv',
      targetNodeIds: resolveIds([`layer_${L}_qa`, `layer_${L}_qa_norm`, `layer_${L}_kva`, `layer_${L}_kva_norm`], [attnNodeId]),
      edgeFlowFromIds: fromNorm1,
      edgeFlowToIds: resolveIds([`layer_${L}_qb`, `layer_${L}_kvb`, attnNodeId]),
      tensorShape: `[1, ${S}, ${m.kv_lora_rank + m.qk_rope_head_dim}]`,
      minPreset: 2,
    },
    {
      id: `${sp}mla_up_proj`,
      title: 'MLA Head Up-Projection',
      subtitle: `Expands latents into ${qHeads} heads (d_nope=${m.qk_nope_head_dim}, d_v=${m.v_head_dim})`,
      formula: 'Q = q_b_proj(Norm(c_Q)), [K_nope, V] = kv_b_proj(Norm(c_KV))',
      role: 'weights',
      animationKind: 'qkv',
      targetNodeIds: resolveIds([`layer_${L}_qb`, `layer_${L}_kvb`], [attnNodeId]),
      edgeFlowFromIds: resolveIds([`layer_${L}_qa_norm`, `layer_${L}_kva_norm`], [attnNodeId]),
      edgeFlowToIds: resolveIds([`layer_${L}_decoupled_rope`, `layer_${L}_attn_scores`, attnNodeId]),
      tensorShape: `[1, ${qHeads}, ${S}, ${qkDim}]`,
      minPreset: 2,
    },
    {
      id: `${sp}rope`,
      title: 'Decoupled RoPE (q_rope, k_rope)',
      subtitle: `Rotates d_rope=${m.qk_rope_head_dim} (theta=${spec.rope_theta ?? 10000})`,
      formula: 'q_rope = R(m) · q_rope, k_rope = R(m) · k_rope',
      role: 'activation',
      animationKind: 'rope',
      targetNodeIds: resolveIds([`layer_${L}_decoupled_rope`], [attnNodeId]),
      edgeFlowFromIds: resolveIds([`layer_${L}_qb`, `layer_${L}_kva`], [attnNodeId]),
      edgeFlowToIds: resolveIds([`layer_${L}_attn_scores`, attnNodeId]),
      tensorShape: `[1, ${qHeads}, ${S}, ${m.qk_rope_head_dim}]`,
      minPreset: 2,
    },
    {
      id: `${sp}attn_scores_softmax`,
      title: 'Causal Mask + Softmax',
      subtitle: `Upper triangle masked to 0 [${qHeads}, ${S}, ${S}]`,
      formula: `Softmax((Q·K^T) / sqrt(${qkDim}) + M_causal)`,
      role: 'aggregate',
      animationKind: 'softmax',
      targetNodeIds: resolveIds([`layer_${L}_attn_scores`, `layer_${L}_softmax`], [attnNodeId]),
      edgeFlowFromIds: resolveIds([`layer_${L}_decoupled_rope`], [attnNodeId]),
      edgeFlowToIds: resolveIds([`layer_${L}_attn_ctx`, attnNodeId]),
      tensorShape: `[1, ${qHeads}, ${S}, ${S}]`,
      attentionMatrix: ctx.attentionMatrix,
      minPreset: 3,
    },
    {
      id: `${sp}attn_context`,
      title: 'MLA Value Aggregation',
      subtitle: `Weighted sum over ${qHeads} V heads`,
      formula: 'Context = Softmax_scores · V',
      role: 'activation',
      animationKind: 'softmax',
      targetNodeIds: resolveIds([`layer_${L}_attn_ctx`], [attnNodeId]),
      edgeFlowFromIds: resolveIds([`layer_${L}_softmax`], [attnNodeId]),
      edgeFlowToIds: resolveIds([`layer_${L}_o_proj`, attnNodeId]),
      tensorShape: `[1, ${S}, ${qHeads * m.v_head_dim}]`,
      minPreset: 3,
    },
    {
      id: `${sp}o_proj`,
      title: 'Output Projection (o_proj)',
      subtitle: `${qHeads * m.v_head_dim} -> ${H}`,
      formula: 'O = Context · W_o',
      role: 'weights',
      animationKind: 'qkv',
      targetNodeIds: resolveIds([`layer_${L}_o_proj`], [attnNodeId]),
      edgeFlowFromIds: resolveIds([`layer_${L}_attn_ctx`], [attnNodeId]),
      edgeFlowToIds: ctx.res1Ids,
      tensorShape: `[1, ${S}, ${H}]`,
      minPreset: 2,
    },
  ]
}

export function buildMlaWalkthroughSteps(
  detected: MlaDetectedSpec,
  ctx: BlockWalkthroughContext,
): WalkthroughStep[] {
  const mla = detected.mla
  const H = detected.hiddenSize
  const Hq = detected.numHeads
  const dFull = mla.qk_nope_head_dim + mla.qk_rope_head_dim
  const phasePrefix = ctx.isEncoder ? 'Encoder' : 'Decoder'
  return [
    {
      id: 'tour_attn',
      phase: `${phasePrefix} Layer ${ctx.layerIdx}`,
      title: `MLA Attention${detected.qkNorm ? ' + QK-Norm' : ''}`,
      nodeId: ctx.attnNodeId,
      component: 'text',
      summary: `Multi-Head Latent Attention compresses KV into rank ${mla.kv_lora_rank} + decoupled ${mla.qk_rope_head_dim} RoPE dims, then up-projects per head.`,
      formula: `c_KV = W_kv_a · x (${mla.kv_lora_rank}d), k_rope = RoPE(W_kr · x), Attn = softmax(Q·Kᵀ/√${dFull} + M) · V`,
      inputShape: `[B, S, ${H}]`,
      outputShape: `[B, S, ${H}]`,
      pills: [
        { label: `H_q=${Hq}`, role: 'dim' },
        { label: `kv_rank=${mla.kv_lora_rank}`, role: 'dim' },
        { label: `d_qk=${dFull}`, role: 'dim' },
        { label: 'MLA', role: 'weights' },
        { label: ctx.activeMask.replace(/_/g, ' '), role: 'aggregate' },
      ],
      tensors: ctx.attnTensors,
      flopsPerToken: ctx.attnFlops,
      kvCacheBytesPerToken: ctx.kvBytes,
      maskMode: ctx.activeMask,
      previewMatrix: ctx.previewMatrix,
    },
  ]
}

export function narrateMlaStage(
  detected: MlaDetectedSpec,
  stage: BlockFlowStageInput,
  ctx: BlockNarrationContext,
): BlockStageNarration | null {
  const { spec } = ctx
  const H = detected.hiddenSize
  const m = detected.mla
  const nh = detected.numHeads
  const layerChapter = `Layer ${ctx.layer} of ${spec.num_layers}`
  const savings = computeMlaKvSavings(spec, detected)

  switch (stage.id) {
    case 'mla_latent_proj':
      return {
        chapter: layerChapter,
        headline: 'Compress keys and values into a small latent code',
        body: [
          `Instead of caching separate K and V tensors per head (${fmt(savings.standardMhaDimsPerLayer)} numbers per token), Multi-Head Latent Attention projects each ${fmt(H)}-dim token into one compact ${m.kv_lora_rank}-dim latent vector c_KV plus a ${m.qk_rope_head_dim}-dim RoPE key.`,
          `Only those ${fmt(savings.cachedDimsPerLayer)} numbers per token live in the KV cache (${savings.ratioText}).`,
          ...(m.q_lora_rank ? [`Queries also pass through a ${m.q_lora_rank}-dim low-rank bottleneck before head expansion.`] : []),
        ],
        legend: [
          { role: 'weight', text: 'Blue compression matrices (kv_a / q_a).' },
          { role: 'act', text: 'Cyan compact latent code (what the KV cache stores).' },
        ],
        analogy: `Think of MLA as zipping the KV cache down (${savings.ratioText}) into a shared latent bottle before unpacking on the fly.`,
      }
    case 'mla_up_proj':
      return {
        chapter: layerChapter,
        headline: `Unpack ${nh} heads from the compressed latent code`,
        body: [
          `W_kv_b expands the ${m.kv_lora_rank}-dim latent vector into ${nh} per-head keys (${m.qk_nope_head_dim} dims each) and values (${m.v_head_dim} dims each).`,
          'At inference time, this matrix can be absorbed into Q and O weights so decompression happens implicitly with near-zero extra memory traffic.',
        ],
        legend: [
          { role: 'weight', text: 'Blue expansion matrix W_kv_b (and W_qb).' },
          { role: 'act', text: `Cyan expanded Q / K / V across ${nh} heads.` },
        ],
      }
    case 'attention':
      return {
        chapter: layerChapter,
        headline: `Multi-Head Latent Attention across ${nh} heads`,
        body: [
          `Tokens exchange information across ${nh} attention heads using compressed KV latents (rank ${m.kv_lora_rank}) paired with ${m.qk_rope_head_dim} decoupled RoPE dims.`,
          `Each cached token requires only ${fmt(savings.cachedDimsPerLayer)} latent dims per layer (${savings.ratioText}).`,
        ],
        legend: [
          { role: 'weight', text: 'Blue latent compression & up-projection matrices.' },
          { role: 'act', text: 'Cyan query/latent/context vectors.' },
          { role: 'agg', text: 'Amber attention score & softmax weights.' },
        ],
        analogy: `MLA shrinks long-context KV cache memory by ~${(savings.standardMhaDimsPerLayer / Math.max(1, savings.cachedDimsPerLayer)).toFixed(0)}x while keeping full ${nh}-head expressivity.`,
      }
    default: {
      const fallbackDetected = detectAttention({ ...ctx, spec, layerIdx: ctx.layer }) ?? {
        kind: 'MHA' as const,
        numHeads: nh,
        numKvHeads: nh,
        headDim: m.qk_rope_head_dim + m.qk_nope_head_dim,
        hiddenSize: H,
        slidingWindow: null,
        qkNorm: detected.qkNorm,
        qkNormPerHead: true,
        qkvFused: false,
        attentionBias: false,
        oProjBias: false,
        attnLogitSoftcapping: null,
        isCrossLayer: false,
        isEncoder: spec.modality === 'encoder_only',
        indexBudget: null,
      }
      return narrateAttentionStage(fallbackDetected, stage, ctx)
    }
  }
}
