import type { ArchSpec } from '../../../engine/spec'
import type { FlowPrediction } from '../../../engine/semantic/flowSimulation'
import { ACT_COLOR, AGG_COLOR, GAP_X, GAP_Y, WEIGHT_COLOR, featLen, fmtNum, sectionHeader, type AtlasBlock, type AtlasBuilder, type ColumnState } from './core'

/* ------------------------------------------------------------------------------------------------
 * Embedding / output sections
 * ---------------------------------------------------------------------------------------------- */

export function buildTextInput(
  st: ColumnState,
  spec: ArchSpec,
  tokens: Array<{ text: string; tokenId: number }>,
  spans: number[],
  T: number,
  top: number,
  imageTokens: number,
  idPrefix = '',
) {
  const { b, WT } = st
  const H = spec.hidden_size
  const V = spec.vocab_size ?? 32000
  const fH = featLen(H)
  const textOnly = tokens.slice(imageTokens > 0 ? 1 : 0)
  sectionHeader(
    b,
    `${idPrefix}emb_hdr`,
    idPrefix ? 'Encoder input and embedding' : 'Input and embedding',
    imageTokens > 0
      ? `${imageTokens} image tokens + "${textOnly.map(t => t.text).join('')}" (${textOnly.length} text tokens) -> ${T} vectors of ${fmtNum(H)}`
      : `"${tokens.map(t => t.text).join('')}" -> ${T} tokens -> ${T} vectors of ${fmtNum(H)} numbers`,
    WT / 2 + 4,
    top + 0.4,
    ['input_tokens', 'embed_tokens'],
  )
  const tiles = b.mk({
    id: `${idPrefix}tokens_row`,
    name: idPrefix ? 'Encoder tokens' : 'Input tokens',
    desc: 'Tokens processed into sequence vectors.',
    role: 'io',
    render: 'tokens',
    xc: 0,
    w: tokens.length * 3.4,
    top: top - 3.2,
    h: 3.4 * (264 / 220),
    d: 0.5,
    cells: [tokens.length, 1, 1],
    shape: imageTokens > 0 ? `[${imageTokens} image + ${textOnly.length} text]` : `[${T}] text pieces`,
    stream: 'text',
    tokens,
    tileSpans: spans,
    label: null,
  })
  const ids = b.mk({
    id: `${idPrefix}token_ids`,
    name: 'Token IDs',
    desc: `Each token is replaced by its integer index in the ${fmtNum(V)}-entry vocabulary.`,
    role: 'io',
    xc: 0,
    w: WT,
    top: tiles.y - tiles.dy / 2 - 4.2,
    h: 1.0,
    cells: [T, 1, 1],
    shape: `[${T}]`,
    dimX: `T = ${T}`,
    tokenAxis: 'x',
    stream: 'text',
    labelSize: 0.7,
  })
  const yE = ids.y - ids.dy / 2 - GAP_Y
  const we = b.mk({
    id: `${idPrefix}w_embed`,
    name: 'Token embedding W_E',
    desc: `A learned table with one ${fmtNum(H)}-dim row per vocabulary entry (${fmtNum(V)} rows). Looking up a token ID copies its row.`,
    role: 'weight',
    right: -WT / 2 - GAP_X,
    w: featLen(V),
    top: yE,
    h: fH,
    cells: [V, H, 1],
    shape: `[${fmtNum(V)}, ${fmtNum(H)}]`,
    dimX: `V = ${fmtNum(V)}`,
    dimY: `C = ${fmtNum(H)}`,
    stream: 'text',
  })
  const res0 = b.mk({
    id: `${idPrefix}resid0`,
    name: idPrefix ? 'Encoder embeddings X0' : 'Input embeddings X0',
    desc: 'One column per token: the token\u2019s embedding vector. This tensor is the start of the residual stream that runs through every layer.',
    role: 'act',
    xc: 0,
    w: WT,
    top: yE,
    h: fH,
    cells: [T, H, 1],
    shape: `[${T}, ${fmtNum(H)}]`,
    dimX: `T = ${T}`,
    dimY: `C = ${fmtNum(H)}`,
    tokenAxis: 'x',
    stream: 'text',
  })
  b.flow('input_tokens', 'focus', [], [tiles.id])
  b.flow('tokenizer', 'map', [{ dst: ids.id }], [tiles.id])
  b.flow('embed_tokens', 'lookup', [{ dst: res0.id, a: ids.id, b: we.id }])
  b.arrow(`${idPrefix}a_ids_res`, [0, ids.y - ids.dy / 2 - 0.2], [0, yE + 0.4], ACT_COLOR, ['embed_tokens'])
  b.arrow(`${idPrefix}a_we_res`, [-WT / 2 - GAP_X + 0.2, yE - fH * 0.5], [-WT / 2 - 0.4, yE - fH * 0.5], WEIGHT_COLOR, ['embed_tokens'])
  if (spec.positional === 'learned') {
    const pe = b.mk({
      id: `${idPrefix}w_pos`,
      name: 'Position embedding',
      desc: 'A learned vector per position, added so the model knows token order.',
      role: 'weight',
      left: WT / 2 + GAP_X,
      w: WT,
      top: yE,
      h: fH,
      cells: [T, H, 1],
      shape: `[${T}, ${fmtNum(H)}]`,
      tokenAxis: 'x',
      stream: 'text',
    })
    b.flow('embed_tokens', 'lookup', [{ dst: res0.id, a: ids.id, b: pe.id }])
    b.arrow(`${idPrefix}a_pe_res`, [WT / 2 + GAP_X - 0.2, yE - fH * 0.5], [WT / 2 + 0.4, yE - fH * 0.5], WEIGHT_COLOR, ['embed_tokens'])
  }
  return { res0, bottom: yE - fH }
}

export function buildEncoderMemoryOutput(st: ColumnState, spec: ArchSpec, T: number, top: number, residIn: AtlasBlock) {
  const { b, WT } = st
  const H = spec.hidden_size
  const fH = featLen(H)
  const normName = spec.norm_type === 'layernorm' ? 'LayerNorm' : 'RMSNorm'
  sectionHeader(b, 'enc_out_hdr', 'Encoder memory H_enc', `K_enc, V_enc memory [${T}, ${fmtNum(H)}] -> Decoder cross-attention`, WT / 2 + 4, top + 0.4, ['final_norm', 'cross_attention'])
  const y = top - 3.2
  const mem = b.mk({
    id: 'enc_memory',
    name: `Encoder ${normName} H_enc`,
    desc: 'Final bidirectional encoder hidden states held as static cross-attention keys and values for all decoder layers.',
    role: 'agg',
    xc: 0,
    w: WT,
    top: y,
    h: fH,
    cells: [T, H, 1],
    shape: `[${T}, ${fmtNum(H)}]`,
    dimX: `T_enc = ${T}`,
    dimY: `C = ${fmtNum(H)}`,
    tokenAxis: 'x',
    stream: 'text',
  })
  b.flow('final_norm', 'map', [{ dst: mem.id, a: residIn.id }])
  b.arrow('a_enc_res_mem', [0, y + 0.4], [0, y + GAP_Y], ACT_COLOR, ['final_norm'])
  return { out: mem, bottom: y - fH }
}

export function buildTextOutput(st: ColumnState, spec: ArchSpec, T: number, top: number, residIn: AtlasBlock, predictions: FlowPrediction[]) {
  const { b, WT } = st
  const H = spec.hidden_size
  const V = spec.vocab_size ?? 32000
  const fH = featLen(H)
  const lnR = -WT / 2 - GAP_X
  const lnC = lnR - WT / 2
  const normName = spec.norm_type === 'layernorm' ? 'LayerNorm' : 'RMSNorm'
  const isEncoderOnly = spec.modality === 'encoder_only'
  const encHead = spec.encoder_head_type ?? 'pooler'
  const hasFinalNormBlock = !isEncoderOnly || spec.norm_mode === 'pre'

  if (isEncoderOnly && encHead !== 'masked_lm') {
    const outCols = encHead === 'classifier' ? (spec.num_labels ?? 2) : H
    const hdrTitle = encHead === 'classifier' ? 'Output: classification scores' : 'Output: contextual embeddings'
    const hdrSub = encHead === 'classifier'
      ? `pool [CLS] -> linear classifier (${fmtNum(outCols)} scores)`
      : `bidirectional encoder representations [T=${T}, H=${fmtNum(H)}]`
    sectionHeader(b, 'out_hdr', hdrTitle, hdrSub, WT / 2 + 4, top + 0.4, ['final_norm', 'lm_head', 'output_logits'])
    const y = top - 3.2
    const lnf = b.mk({
      id: 'ln_f',
      name: hasFinalNormBlock ? `Final ${normName}` : 'Contextual states',
      desc: hasFinalNormBlock
        ? 'Normalizes the final encoder hidden states.'
        : 'Final hidden state vectors from the bidirectional encoder stack.',
      role: 'act',
      xc: lnC,
      w: WT,
      top: y,
      h: fH,
      cells: [T, H, 1],
      shape: `[${T}, ${fmtNum(H)}]`,
      dimX: `T = ${T}`,
      dimY: `C = ${fmtNum(H)}`,
      tokenAxis: 'x',
      stream: 'text',
    })
    const wh = b.mk({
      id: 'w_lm',
      name: encHead === 'classifier' ? 'Classifier W_cls' : 'Pooler W_pool',
      desc: encHead === 'classifier'
        ? `Projects pooled [CLS] vector onto ${fmtNum(outCols)} output class/reranker logits.`
        : `Pools [CLS] or mean token features into a ${fmtNum(H)}-dim sequence embedding.`,
      role: 'weight',
      right: lnC - WT / 2 - GAP_X,
      w: featLen(outCols),
      top: y,
      h: fH,
      cells: [outCols, H, 1],
      shape: `[${fmtNum(H)}, ${fmtNum(outCols)}]`,
      dimX: encHead === 'classifier' ? `K = ${fmtNum(outCols)}` : `C = ${fmtNum(H)}`,
      dimY: `C = ${fmtNum(H)}`,
      stream: 'text',
    })
    const yL = y - fH - GAP_Y
    const logits = b.mk({
      id: 'logits',
      name: encHead === 'classifier' ? 'Score logits' : 'Pooled embedding',
      desc: encHead === 'classifier'
        ? 'Sequence classification or cross-encoder relevance scores.'
        : 'Dense sequence representation ready for retrieval or similarity.',
      role: 'agg',
      right: wh.x + wh.dx / 2,
      w: featLen(outCols),
      top: yL,
      h: 1.4,
      cells: [outCols, 1, 1],
      shape: `[${fmtNum(outCols)}]`,
      dimX: encHead === 'classifier' ? `K = ${fmtNum(outCols)}` : `C = ${fmtNum(H)}`,
      stream: 'text',
    })
    b.flow('final_norm', 'map', [{ dst: lnf.id, a: residIn.id }])
    b.flow('lm_head', 'matmul', [{ dst: logits.id, a: lnf.id, b: wh.id }])
    b.flow('output_logits', 'map', [{ dst: logits.id, a: logits.id }])
    b.arrow('a_res_lnf', [-WT * 0.22, y - fH * 0.3], [lnR + 0.3, y - fH * 0.3], ACT_COLOR, ['final_norm'])
    b.arrow('a_lnf_logits', [lnC, y - fH - 0.2], [lnC - WT / 2 - GAP_X - 2, yL - 0.7], ACT_COLOR, ['lm_head'], 0.9)
    b.arrow('a_wh_logits', [wh.x, y - fH - 0.2], [wh.x, yL + 0.4], WEIGHT_COLOR, ['lm_head'], 0.9)
    b.stream('s_final', residIn.y - residIn.dy / 2, y - fH * 0.3, WT * 0.38, ['final_norm'])
    return { bottom: logits.y - logits.dy / 2 }
  }

  sectionHeader(
    b,
    'out_hdr',
    isEncoderOnly ? 'Output: predict masked tokens' : 'Output: predict the next token',
    isEncoderOnly ? `MLM transform -> unembed to ${fmtNum(V)} logits -> softmax` : `final ${normName} -> unembed to ${fmtNum(V)} logits -> softmax`,
    WT / 2 + 4,
    top + 0.4,
    ['final_norm', 'lm_head', 'output_logits']
  )
  const y = top - 3.2
  const lnf = b.mk({
    id: 'ln_f',
    name: isEncoderOnly && !hasFinalNormBlock ? 'MLM transform' : `Final ${normName}`,
    desc: isEncoderOnly && !hasFinalNormBlock
      ? 'Dense + LayerNorm projection on masked positions before unembedding.'
      : 'Normalizes the residual stream after the last layer.',
    role: 'act',
    xc: lnC,
    w: WT,
    top: y,
    h: fH,
    cells: [T, H, 1],
    shape: `[${T}, ${fmtNum(H)}]`,
    dimX: `T = ${T}`,
    dimY: `C = ${fmtNum(H)}`,
    tokenAxis: 'x',
    stream: 'text',
  })
  const wl = b.mk({
    id: 'w_lm',
    name: spec.tied_embeddings ? 'LM head (= W_E, tied)' : 'LM head W_U',
    desc: `Compares each final token vector with all ${fmtNum(V)} vocabulary vectors (a dot product each) to score every possible next token.${spec.tied_embeddings ? ' The weights are shared with the input embedding.' : ''}`,
    role: 'weight',
    right: lnC - WT / 2 - GAP_X,
    w: featLen(V),
    top: y,
    h: fH,
    cells: [V, H, 1],
    shape: `[${fmtNum(H)}, ${fmtNum(V)}]`,
    dimX: `V = ${fmtNum(V)}`,
    dimY: `C = ${fmtNum(H)}`,
    stream: 'text',
  })
  const yL = y - fH - GAP_Y
  const logits = b.mk({
    id: 'logits',
    name: 'Logits',
    desc: 'One raw score per vocabulary entry for every position (tokens are rows here).',
    role: 'act',
    right: wl.x + wl.dx / 2,
    w: featLen(V),
    top: yL,
    h: WT,
    cells: [V, T, 1],
    shape: `[${T}, ${fmtNum(V)}]`,
    dimX: `V = ${fmtNum(V)}`,
    dimY: `T = ${T}`,
    tokenAxis: 'y',
    stream: 'text',
  })
  const probs = b.mk({
    id: 'probs',
    name: 'Softmax probabilities',
    desc: 'Logits turned into probabilities that sum to 1 across the vocabulary. The last row predicts the next token.',
    role: 'agg',
    right: wl.x + wl.dx / 2,
    w: featLen(V),
    top: yL - WT - GAP_Y,
    h: WT,
    cells: [V, T, 1],
    shape: `[${T}, ${fmtNum(V)}]`,
    dimX: `V = ${fmtNum(V)}`,
    dimY: `T = ${T}`,
    tokenAxis: 'y',
    stream: 'text',
  })
  const preds = b.mk({
    id: 'predictions',
    name: 'Next-token prediction',
    desc: 'Most likely next tokens from the last position (illustrative values; no weights are loaded in the browser).',
    role: 'io',
    render: 'predictions',
    left: WT / 2 + 4,
    w: 32,
    top: yL + 2,
    h: (32 * (150 + Math.max(1, Math.min(5, predictions.length || 1)) * 104)) / 1000,
    d: 0.5,
    cells: [1, 1, 1],
    shape: 'top-k',
    stream: 'text',
    predictions,
    label: null,
  })
  b.flow('final_norm', 'map', [{ dst: lnf.id, a: residIn.id }])
  b.flow('lm_head', 'matmul', [{ dst: logits.id, a: lnf.id, b: wl.id }])
  b.flow('output_logits', 'map', [{ dst: probs.id, a: logits.id }], [preds.id])
  b.arrow('a_res_lnf', [-WT * 0.22, y - fH * 0.3], [lnR + 0.3, y - fH * 0.3], ACT_COLOR, ['final_norm'])
  b.arrow('a_lnf_logits', [lnC, y - fH - 0.2], [lnC - WT / 2 - GAP_X - 2, yL - WT / 2], ACT_COLOR, ['lm_head'], 0.9)
  b.arrow('a_wl_logits', [wl.x, y - fH - 0.2], [wl.x, yL + 0.4], WEIGHT_COLOR, ['lm_head'], 0.9)
  b.arrow('a_logits_probs', [wl.x, yL - WT - 0.2], [wl.x, yL - WT - GAP_Y + 0.4], AGG_COLOR, ['output_logits'], 0.9)
  b.stream('s_final', residIn.y - residIn.dy / 2, y - fH * 0.3, WT * 0.38, ['final_norm'])
  return { bottom: Math.min(probs.y - probs.dy / 2, preds.y - preds.dy / 2) }
}

export function appendAtlasSideBranches(
  b: AtlasBuilder,
  spec: ArchSpec,
  anchors: { stem?: AtlasBlock | null; backbone?: AtlasBlock | null; head?: AtlasBlock | null },
): void {
  const branches = spec.side_branches
  if (!branches || branches.length === 0) return

  branches.forEach((br, idx) => {
    const anchor =
      br.attachTo === 'stem'
        ? anchors.stem ?? anchors.backbone ?? b.blocks[0]
        : br.attachTo === 'backbone'
          ? anchors.backbone ?? anchors.head ?? b.blocks[0]
          : anchors.head ?? anchors.backbone ?? b.blocks[b.blocks.length - 1]
    if (!anchor) return

    const sat = b.mk({
      id: `atlas_branch_${br.id}`,
      name: br.label,
      desc: br.narration ?? br.sublabel ?? br.label,
      role: 'adapter',
      xc: anchor.x + anchor.dx / 2 + 16,
      top: anchor.y + anchor.dy / 2 - idx * 6.5,
      z: anchor.z,
      w: 18,
      h: 4.4,
      d: 1.8,
      cells: [Math.max(4, Math.min(16, anchor.cx)), Math.min(256, spec.hidden_size || 512), 1],
      shape: `[1, S, ${fmtNum(spec.hidden_size || 768)}]`,
      dimX: br.badge ?? br.id,
      dimY: `attach: ${br.attachTo}`,
      tokenAxis: 'x',
      stream: 'text',
      meta: br.badge ?? 'BRANCH',
      label: br.label,
      labelSize: 0.72,
    })
    const flowId = `branch_${br.id}`
    b.flow(flowId, 'map', [{ dst: sat.id, a: anchor.id }], [sat.id, anchor.id])
    b.arrow(
      `arr_branch_${br.id}`,
      [anchor.x + anchor.dx / 2 + 0.3, anchor.y],
      [sat.x - sat.dx / 2 - 0.3, sat.y],
      '#b36b58',
      [flowId],
      0.95,
      anchor.z,
    )
  })
}



