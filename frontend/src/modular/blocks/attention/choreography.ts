import type { AttentionMaskKind, FlowAttentionMatrix, FlowStage } from '../../../engine/semantic/flowSimulation'
import type { WalkthroughStep } from '../../../engine/semantic/walkthroughSteps'
import { usesRope } from '../../../engine/spec'
import type {
  BlockFlowContext,
  BlockFlowStageInput,
  BlockNarrationContext,
  BlockStageNarration,
  BlockWalkthroughContext,
} from '../types'
import type { AttentionDetectedSpec } from './detect'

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

function softmaxMaskedRow(logits: number[], allowed: boolean[]): number[] {
  let maxVal = -Infinity
  for (let j = 0; j < logits.length; j++) {
    if (allowed[j] && logits[j] > maxVal) maxVal = logits[j]
  }
  if (!Number.isFinite(maxVal)) return logits.map(() => 0)
  const exps = new Array<number>(logits.length)
  let sum = 0
  for (let j = 0; j < logits.length; j++) {
    if (!allowed[j]) {
      exps[j] = 0
    } else {
      const e = Math.exp(logits[j] - maxVal)
      exps[j] = e
      sum += e
    }
  }
  if (sum <= 0) return exps.map(() => 0)
  return exps.map(e => (e === 0 ? 0 : e / sum))
}

function pseudoLogit(i: number, j: number, seed: number): number {
  const h = fnv1a32(`${seed}:${i}:${j}`)
  const jitter = ((h % 1000) / 1000) * 1.4 - 0.3
  const dist = Math.abs(i - j)
  return -0.22 * dist + (j === 0 ? 0.55 : 0) + jitter
}

export function buildAttentionMatrix(opts: {
  size: number
  mask: AttentionMaskKind
  seed: number
  windowSize?: number | null
  prefixLen?: number
  rowLabels?: string[]
  colLabels?: string[]
}): FlowAttentionMatrix {
  const size = Math.max(2, Math.min(12, opts.size))
  const weights: number[][] = []
  const prefixLen = Math.max(1, Math.min(size - 1, opts.prefixLen ?? Math.floor(size / 2)))
  const winSpan = opts.windowSize && opts.windowSize > 0
    ? Math.max(2, Math.min(size - 1, opts.windowSize))
    : Math.max(2, Math.floor(size / 2))
  const causalWinSpan = opts.windowSize && opts.windowSize > 0
    ? opts.windowSize
    : Math.max(2, Math.floor(size / 2))

  for (let i = 0; i < size; i++) {
    const logits: number[] = []
    const allowed: boolean[] = []
    for (let j = 0; j < size; j++) {
      logits.push(pseudoLogit(i, j, opts.seed))
      switch (opts.mask) {
        case 'causal':
          allowed.push(j <= i)
          break
        case 'sliding_window':
          allowed.push(j <= i && i - j < causalWinSpan)
          break
        case 'bidirectional':
        case 'cross_attention':
          allowed.push(true)
          break
        case 'windowed':
          allowed.push(Math.abs(i - j) <= Math.floor(winSpan / 2))
          break
        case 'prefix_bidirectional':
          allowed.push(i < prefixLen ? j < prefixLen : j <= i)
          break
      }
    }
    weights.push(softmaxMaskedRow(logits, allowed))
  }

  return {
    size,
    mask: opts.mask,
    weights,
    rowLabels: opts.rowLabels,
    colLabels: opts.colLabels,
  }
}

export function buildAttentionFlowStages(detected: AttentionDetectedSpec, ctx: BlockFlowContext): FlowStage[] {
  const { spec, layerIdx: L, activeMask: maskKind, isEncoder, isVlmPrefixBidir, resolveIds, attnNodeId } = ctx
  const H = spec.hidden_size
  const S = ctx.seqLen ?? ctx.tokens?.length ?? 4
  const qHeads = ctx.qHeads ?? detected.numHeads
  const kvHeads = ctx.kvHeads ?? detected.numKvHeads
  const headDim = ctx.headDim ?? detected.headDim
  const qDim = qHeads * headDim
  const kvDim = kvHeads * headDim
  const isCrossLayer = detected.isCrossLayer
  const isSlidingLlm = Boolean(spec.attention.sliding_window && (!spec.layer_types || spec.layer_types[L] === 'sliding_attention'))
  const norm1Id = `layer_${L}_norm1`
  const postAttnNormId = `layer_${L}_post_attn_norm`
  const res1Id = `layer_${L}_res1`
  const res2Id = `layer_${L}_res2`

  const macroStage: FlowStage = {
    id: 'attention',
    title: detected.indexBudget
      ? `Indexed GQA (L=${L})`
      : isCrossLayer
        ? `Cross-Attention (L=${L})`
        : `${spec.attention.kind} Self-Attention (L=${L})`,
    subtitle: detected.indexBudget
      ? `Sparse attention · index budget ${detected.indexBudget} tokens`
      : isCrossLayer
        ? `${qHeads} Q_text heads attending to K_vis, V_vis`
        : `${qHeads} Q heads, ${kvHeads} KV groups, d=${headDim}${
            isEncoder
              ? maskKind === 'windowed'
                ? ` · Bidirectional Window (W=${spec.attention.sliding_window})`
                : ' · Bidirectional'
              : isVlmPrefixBidir
                ? isSlidingLlm
                  ? ` · Prefix-Bidir + Sliding (W=${spec.attention.sliding_window})`
                  : ' · Prefix-Bidir + Full Causal'
                : maskKind === 'sliding_window'
                  ? ` · Sliding Window (W=${spec.attention.sliding_window})`
                  : ' · Causal'
          }`,
    formula: detected.indexBudget
      ? 'Softmax(Q · Kᵀ / √d + indexed causal mask) · V'
      : isEncoder
        ? maskKind === 'windowed'
          ? `Softmax(Q·K^T / sqrt(${headDim}) + M_window) · V`
          : `Softmax(Q·K^T / sqrt(${headDim})) · V`
        : isVlmPrefixBidir
          ? `Softmax(Q·K^T / sqrt(${headDim}) + M_prefix_bidir) · V`
          : maskKind === 'sliding_window'
            ? `Softmax(Q·K^T / sqrt(${headDim}) + M_sliding) · V`
            : `Softmax(Q·K^T / sqrt(${headDim}) + M_causal) · V`,
    role: 'activation',
    animationKind: 'softmax',
    targetNodeIds: resolveIds([attnNodeId]),
    edgeFlowFromIds: spec.norm_mode === 'post' ? ctx.incomingIds : resolveIds([norm1Id]),
    edgeFlowToIds: resolveIds(
      spec.norm_mode === 'sandwich'
        ? [postAttnNormId]
        : spec.norm_mode === 'post'
          ? [norm1Id]
          : spec.norm_mode === 'parallel'
            ? [res2Id]
            : [res1Id],
    ),
    tensorShape: `[1, ${S}, ${H}]`,
    attentionMatrix: ctx.attentionMatrix,
    minPreset: 1,
  }

  const qkvTargets = isCrossLayer
    ? [`layer_${L}_cross_q_proj`, `layer_${L}_cross_k_proj`, `layer_${L}_cross_v_proj`]
    : spec.attention.qkv_fused
      ? [`layer_${L}_qkv_proj`]
      : [`layer_${L}_q_proj`, `layer_${L}_k_proj`, `layer_${L}_v_proj`]
  const qkNormId = isCrossLayer ? `layer_${L}_cross_qk_norm` : `layer_${L}_qk_norm`
  const ropeId = `layer_${L}_rope`
  const scoresId = isCrossLayer ? `layer_${L}_cross_scores` : `layer_${L}_attn_scores`
  const softmaxId = isCrossLayer ? `layer_${L}_cross_softmax` : `layer_${L}_softmax`
  const ctxId = isCrossLayer ? `layer_${L}_cross_ctx` : `layer_${L}_attn_ctx`
  const oProjId = isCrossLayer ? `layer_${L}_cross_o_proj` : `layer_${L}_o_proj`

  const details: FlowStage[] = [
    {
      id: 'qkv_proj',
      title: isCrossLayer ? 'Cross-Attn Q_text, K_vis, V_vis Projections' : 'Q, K, V Projections',
      subtitle: `${H} -> Q[${qDim}], K[${kvDim}], V[${kvDim}]`,
      formula: isCrossLayer ? 'Q = X_txt·W_q, K = Z_vis·W_k, V = Z_vis·W_v' : 'Q = x·W_q, K = x·W_k, V = x·W_v',
      role: 'weights',
      animationKind: 'qkv',
      targetNodeIds: resolveIds(qkvTargets, [attnNodeId]),
      edgeFlowFromIds: spec.norm_mode === 'post' ? ctx.incomingIds : resolveIds([norm1Id]),
      edgeFlowToIds: resolveIds([qkNormId, ropeId, scoresId, attnNodeId]),
      tensorShape: isCrossLayer
        ? `Q:[1,${qHeads},${S},${headDim}], KV:[1,${kvHeads},N_vis,${headDim}]`
        : kvHeads !== qHeads
          ? `Q:[1,${qHeads},${S},${headDim}], KV:[1,${kvHeads},${S},${headDim}]`
          : `[1, ${qHeads}, ${S}, ${headDim}]`,
      minPreset: 2,
    },
  ]

  if (spec.attention.qk_norm || isCrossLayer) {
    details.push({
      id: 'qk_norm',
      title: 'QK-Norm (RMSNorm on Q & K)',
      subtitle: spec.attention.qk_norm_per_head === false
        ? `Before splitting heads: Q[${qDim}], K[${kvDim}]`
        : `Per-head stabilization [${headDim}]`,
      formula: 'Q = RMSNorm(Q), K = RMSNorm(K)',
      role: 'aggregate',
      animationKind: 'norm',
      targetNodeIds: resolveIds([qkNormId], [attnNodeId]),
      edgeFlowFromIds: resolveIds(qkvTargets, [attnNodeId]),
      edgeFlowToIds: resolveIds([ropeId, scoresId, attnNodeId]),
      tensorShape: `[1, ${qHeads}, ${S}, ${headDim}]`,
      minPreset: 2,
    })
  }

  if (!isCrossLayer && (usesRope(spec, L) || spec.fusion?.mrope_section)) {
    const isMrope = Boolean(spec.modality === 'vlm' && spec.fusion?.mrope_section)
    details.push({
      id: 'rope',
      title: isMrope ? '3D M-RoPE (T, H, W)' : 'Rotary Position Embedding (RoPE)',
      subtitle: isMrope
        ? `Sections [${spec.fusion!.mrope_section!.join(', ')}] · theta=${spec.rope_theta ?? 1000000}`
        : `Rotates Q, K by token index (theta=${spec.rope_theta ?? 10000})`,
      formula: isMrope ? 'R_3D(t, h, w) · [Q, K]' : 'R(m, theta) · [Q, K]',
      role: 'activation',
      animationKind: 'rope',
      targetNodeIds: resolveIds([ropeId], [attnNodeId]),
      edgeFlowFromIds: resolveIds([qkNormId, ...qkvTargets], [attnNodeId]),
      edgeFlowToIds: resolveIds([scoresId, attnNodeId]),
      tensorShape: `[1, ${qHeads}, ${S}, ${headDim}]`,
      minPreset: 2,
    })
  }

  details.push(
    {
      id: 'attn_scores_softmax',
      title: detected.indexBudget
        ? 'Indexed causal mask + softmax'
        : isCrossLayer
          ? 'Cross-Attention Softmax'
          : isEncoder
            ? maskKind === 'windowed'
              ? `Bidirectional Window (W=${spec.attention.sliding_window}) + Softmax`
              : 'Bidirectional Attention + Softmax'
            : isVlmPrefixBidir
              ? 'Prefix-Bidirectional + Causal Softmax'
              : maskKind === 'sliding_window'
                ? `Sliding Window Causal (W=${spec.attention.sliding_window}) + Softmax`
                : 'Causal Mask + Softmax',
      subtitle: detected.indexBudget
        ? `Input-dependent selection · budget ${detected.indexBudget}`
        : isCrossLayer
          ? `Full attention over visual keys [${qHeads}, ${S}, N_vis]`
          : isEncoder
            ? maskKind === 'windowed'
              ? `Bidirectional local window of ${spec.attention.sliding_window} tokens [${qHeads}, ${S}, ${S}]`
              : `Every token attends to all other tokens [${qHeads}, ${S}, ${S}]`
            : isVlmPrefixBidir
              ? `Bidirectional on image prefix, causal on text [${qHeads}, ${S}, ${S}]`
              : maskKind === 'sliding_window'
                ? `Banded lower-triangular i - ${spec.attention.sliding_window} < j <= i [${qHeads}, ${S}, ${S}]`
                : `Lower-triangular causal mask (upper triangle = 0) [${qHeads}, ${S}, ${S}]`,
      formula: detected.indexBudget
        ? 'Softmax(Q · Kᵀ / √d + indexed causal mask)'
        : isCrossLayer
          ? `Softmax(Q_txt · K_vis^T / sqrt(${headDim}))`
          : isEncoder
            ? maskKind === 'windowed'
              ? `Softmax(Q · K^T / sqrt(${headDim}) + M_window)`
              : `Softmax(Q · K^T / sqrt(${headDim}))`
            : isVlmPrefixBidir
              ? `Softmax(Q · K^T / sqrt(${headDim}) + M_prefix_bidir)`
              : maskKind === 'sliding_window'
                ? `Softmax(Q · K^T / sqrt(${headDim}) + M_sliding)`
                : `Softmax(Q · K^T / sqrt(${headDim}) + M_causal)`,
      role: 'aggregate',
      animationKind: 'softmax',
      targetNodeIds: resolveIds([scoresId, softmaxId], [attnNodeId]),
      edgeFlowFromIds: resolveIds([ropeId, qkNormId, ...qkvTargets], [attnNodeId]),
      edgeFlowToIds: resolveIds([ctxId, attnNodeId]),
      tensorShape: isCrossLayer ? `[1, ${qHeads}, ${S}, N_vis]` : `[1, ${qHeads}, ${S}, ${S}]`,
      attentionMatrix: ctx.attentionMatrix,
      minPreset: 3,
    },
    {
      id: 'attn_context',
      title: 'Attention Context (Scores · V)',
      subtitle: `Aggregates V vectors across ${qHeads} heads [1, ${S}, ${qDim}]`,
      formula: 'Context = P_attn · V',
      role: 'activation',
      animationKind: 'softmax',
      targetNodeIds: resolveIds([ctxId], [attnNodeId]),
      edgeFlowFromIds: resolveIds([softmaxId], [attnNodeId]),
      edgeFlowToIds: resolveIds([oProjId], [attnNodeId]),
      tensorShape: `[1, ${S}, ${qDim}]`,
      minPreset: 3,
    },
    {
      id: 'o_proj',
      title: 'Output Projection (o_proj)',
      subtitle: `${qDim} -> ${H}`,
      formula: isCrossLayer ? 'O = tanh(gate) * (Context · W_o)' : 'O = Context · W_o',
      role: 'weights',
      animationKind: 'qkv',
      targetNodeIds: resolveIds(isCrossLayer ? [oProjId, `layer_${L}_cross_gate`] : [oProjId], [attnNodeId]),
      edgeFlowFromIds: resolveIds([ctxId], [attnNodeId]),
      edgeFlowToIds: spec.norm_mode === 'post' ? resolveIds([norm1Id]) : resolveIds([postAttnNormId, res1Id]),
      tensorShape: `[1, ${S}, ${H}]`,
      minPreset: 2,
    },
  )

  return [macroStage, ...details]
}

export function buildAttentionWalkthroughSteps(
  detected: AttentionDetectedSpec,
  ctx: BlockWalkthroughContext,
): WalkthroughStep[] {
  const { spec, layerIdx } = ctx
  const H = detected.hiddenSize
  const Hq = detected.numHeads
  const Hkv = detected.numKvHeads
  const headDim = detected.headDim
  const isCrossLayer = detected.isCrossLayer
  const phasePrefix = ctx.isEncoder ? 'Encoder' : 'Decoder'
  return [
    {
      id: 'tour_attn',
      phase: `${phasePrefix} Layer ${layerIdx}`,
      title: isCrossLayer
        ? 'Cross-Attention (Q_text · K_visᵀ) + Gated Residual'
        : `${spec.attention.kind} Attention${spec.attention.qk_norm ? ' + QK-Norm' : ''}`,
      nodeId: ctx.attnNodeId,
      component: 'text',
      summary: isCrossLayer
        ? `Text queries [B, ${Hq}, S_t, ${headDim}] attend bidirectionally to projected vision keys/values [B, ${Hkv}, N_vis, ${headDim}] (no causal mask over vision keys), modulated by tanh(cross_attn_attn_gate).`
        : `Projects H=${H} into ${Hq} Query heads and ${Hkv} KV groups (head_dim=${headDim})${spec.attention.qk_norm ? ', normalizes Q/K' : ''}${ctx.hasRope ? `, applies ${spec.fusion?.mrope_section ? '3D M-RoPE' : 'RoPE'}` : ''}, and masks scores (${ctx.activeMask.replace(/_/g, ' ')}).`,
      formula: isCrossLayer
        ? `CrossAttn(Q_text, K_vis, V_vis) = tanh(g_attn) · softmax((Q_text · K_visᵀ)/√${headDim}) · V_vis`
        : `Attn(Q,K,V) = softmax((Q·Kᵀ)/√${headDim} + M_${ctx.activeMask}) · V`,
      inputShape: isCrossLayer ? `[B, S_t, ${H}] + [B, N_vis, ${H}]` : `[B, S, ${H}]`,
      outputShape: isCrossLayer ? `[B, S_t, ${H}]` : `[B, S, ${H}]`,
      pills: [
        { label: `H_q=${Hq}`, role: 'dim' },
        { label: `H_kv=${Hkv}`, role: 'dim' },
        { label: `d=${headDim}`, role: 'dim' },
        { label: isCrossLayer ? 'Cross-Attention' : spec.attention.kind, role: isCrossLayer ? 'adapter' : 'weights' },
        { label: ctx.activeMask.replace(/_/g, ' '), role: 'aggregate' },
      ],
      tensors: ctx.attnTensors,
      flopsPerToken: ctx.attnFlops,
      kvCacheBytesPerToken: isCrossLayer ? 0 : ctx.kvBytes,
      maskMode: ctx.activeMask,
      previewMatrix: ctx.previewMatrix,
    },
  ]
}

function longestToken(tokens: string[]): string {
  const best = [...tokens].map(t => t.trim()).filter(Boolean).sort((a, b) => b.length - a.length)[0]
  return best ? `"${best}"` : 'an earlier token'
}

export function narrateAttentionStage(
  detected: AttentionDetectedSpec,
  stage: BlockFlowStageInput,
  ctx: BlockNarrationContext,
): BlockStageNarration | null {
  if (stage.id.startsWith('vision')) return null
  const { spec } = ctx
  const H = detected.hiddenSize
  const nh = detected.numHeads
  const nkv = detected.numKvHeads
  const dh = detected.headDim
  const layerChapter = `Layer ${ctx.layer} of ${spec.num_layers}`

  if (stage.id === 'attention' && detected.indexBudget) {
    return {
      chapter: layerChapter,
      headline: 'Indexed grouped-query attention',
      body: [
        `The indexer selects past context with a token budget of ${fmt(detected.indexBudget)}. The diagram illustrates causal eligibility. Actual selections depend on the input and weights.`,
      ],
      legend: [],
    }
  }

  switch (stage.id) {
    case 'attention':
      return {
        chapter: layerChapter,
        headline: 'Self-attention: tokens talk to each other',
        body: [
          `This is the only place where information moves between tokens. The layer runs ${nh} attention heads in parallel; each head can learn a different kind of relationship.`,
          'In a language model each token may only look at itself and earlier tokens, so it cannot peek at the answer.',
        ],
        legend: [
          { role: 'weight', text: 'Blue W_Q / W_K / W_V per head, stacked in depth.' },
          { role: 'act', text: 'Green Q, K, V vectors and attention outputs.' },
          { role: 'agg', text: 'Amber softmax matrices: who looks at whom.' },
        ],
        analogy: 'Like each word asking a question to the earlier words and blending the answers it gets back.',
      }
    case 'qkv_proj': {
      const ratio = nkv > 0 ? Math.max(1, Math.round(nh / nkv)) : 1
      const kvSaving = ratio > 1 ? Math.round((1 - 1 / ratio) * 100) : 0
      return {
        chapter: layerChapter,
        headline: 'Make queries, keys and values',
        body: [
          `Three learned matrices turn each token into a Query ("what am I looking for?"), a Key ("what do I contain?") and a Value ("what will I share?"), each ${dh} numbers per head.`,
          'Each output number is a dot product: one row of the weight matrix times one token column. Watch the highlighted row and column meet at the glowing cell.',
          nkv < nh
            ? `Grouped-query attention: ${nh} query heads share only ${nkv} key/value heads, which shrinks the KV cache ${ratio}x.`
            : `Every one of the ${nh} heads has its own keys and values.`,
        ],
        legend: [
          { role: 'weight', text: 'Blue weight matrix: highlighted row = output feature being computed.' },
          { role: 'act', text: 'Green input (right) and Q/K/V outputs (middle), filling column by column.' },
        ],
        ...(ratio > 1 ? { analogy: `${ratio}:1 GQA (${nh}Q / ${nkv}KV) cuts KV cache footprint by ${kvSaving}%.` } : {}),
      }
    }
    case 'qk_norm':
      return {
        chapter: layerChapter,
        headline: 'Normalize queries and keys',
        body: [
          !detected.qkNormPerHead
            ? 'RMSNorm rescales each entire query and key projection before it is split into heads.'
            : 'Each head normalizes its queries and keys before computing attention scores.',
        ],
        legend: [{ role: 'act', text: 'The Q and K blocks being rescaled.' }],
      }
    case 'rope':
      return {
        chapter: layerChapter,
        headline: 'Rotate by token position (RoPE)',
        body: [
          'Pairs of numbers in each query and key are rotated by an angle that depends on position. After rotation, the dot product between two tokens depends on how far apart they are.',
          `Rotation speeds are set by theta = ${fmt(spec.rope_theta ?? 10000)}.`,
        ],
        legend: [
          { role: 'act', text: 'Q and K updated in place, token by token.' },
          ...(spec.rope_theta ? [{ role: 'act' as const, text: `RoPE theta=${fmt(spec.rope_theta)} · ctx=${fmt(spec.context_length)}` }] : []),
        ],
      }
    case 'attn_scores_softmax': {
      const m = stage.attentionMatrix?.mask
      const softcap = detected.attnLogitSoftcapping
      return {
        chapter: layerChapter,
        headline: 'Score every pair of tokens, then softmax',
        body: [
          `For each query token (a row) the model takes the dot product with every key token (a column) and divides by sqrt(${dh}). Big score = "this token is relevant to me".`,
          m === 'prefix_bidirectional'
            ? `Image prefix tokens attend to all image tokens bidirectionally; text tokens use causal masking${spec.attention?.sliding_window && spec.layer_types?.[ctx.layer] === 'sliding_attention' ? ` with a local window of ${fmt(spec.attention.sliding_window)} tokens` : ''}.`
            : m === 'causal' || m === 'sliding_window'
              ? 'The hatched upper triangle is the causal mask: future tokens get a score of minus infinity, so they receive exactly zero attention.'
              : m === 'windowed'
                ? 'Hatched cells lie outside the local window and are ignored.'
                : 'There is no mask here: every token can attend to every other token.',
          'Softmax then turns each row into probabilities that add up to 1.',
        ],
        legend: [
          { role: 'act', text: 'Green T x T score matrix (rows = queries, columns = keys).' },
          { role: 'agg', text: 'Amber softmax matrix to its left: the attention pattern.' },
          ...(softcap ? [{ role: 'act' as const, text: `attn_logit_softcapping=${softcap} (bounded logits)` }] : []),
        ],
        ...(softcap
          ? { analogy: `Soft-caps pre-softmax attention logits with ${softcap} * tanh(scores / ${softcap}) to prevent logit spikes.` }
          : {}),
      }
    }
    case 'attn_context':
      return {
        chapter: layerChapter,
        headline: 'Blend the values',
        body: [
          'Each token builds its output as a weighted average of the value vectors of the tokens it attends to, using its row of the softmax matrix as the weights.',
          `This is how information from an earlier word such as ${longestToken(ctx.tokens)} can flow into the last position, the one that must predict the next word.`,
        ],
        legend: [
          { role: 'agg', text: 'Highlighted softmax row = weights for the current token.' },
          { role: 'act', text: 'Green "Attn @ V" output filling in.' },
        ],
      }
    case 'o_proj':
      return {
        chapter: layerChapter,
        headline: 'Merge the heads',
        body: [
          `The outputs of all heads are concatenated (${nh} x ${dh} numbers per token) and multiplied by W_O, bringing them back to ${fmt(H)} numbers per token.`,
        ],
        legend: [
          { role: 'weight', text: 'Blue W_O output projection.' },
          { role: 'act', text: 'Green attention output, next to the residual stream.' },
        ],
      }
    case 'enc_attention':
      return {
        chapter: 'Encoder Layer',
        headline: 'Bidirectional encoder self-attention',
        body: [
          `Every encoder position attends bidirectionally across the entire source sequence across ${fmt(spec.encoder_decoder?.encoder_heads ?? nh)} heads — no causal mask restricts future tokens.`,
          'This lets each source position incorporate left and right context simultaneously before writing cross-attention memory H_enc.',
        ],
        legend: [
          { role: 'weight', text: 'Blue encoder Q/K/V projection matrices.' },
          { role: 'agg', text: 'Amber bidirectional attention matrix.' },
        ],
      }
    default:
      return null
  }
}
