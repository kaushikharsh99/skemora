import { registerBlock3D } from '../atlas3dRegistry'
import type { BlockPlugin3D } from '../atlas3dTypes'
import { ACT_COLOR, AGG_COLOR, GAP_Y, WEIGHT_COLOR, type AtlasBlock, type FlowPair } from '../../../visualization/diagram/atlas/core'
import { maskSentence } from '../../../visualization/diagram/atlas/layerConfig'
import type { LayerCtx, MixerResult } from '../../../visualization/diagram/atlas/parts/context'

/**
 * 3D Softmax self-attention (`block.attention`): per-head W_Q/W_K/W_V, Q.K^T scores, softmax,
 * and Attn @ V. Heads are stacked in depth; K/V of GQA groups are drawn once and shared (ghosted).
 */
export function buildSoftmaxAttention3D(ctx: LayerCtx, ln1: AtlasBlock, top: number): MixerResult {
  const { b, WT, T, H, sk, stream, p, fH, fDh, lnL, vecR, vecL, wR, tokenDim, chanDim, layer, cfg } = ctx
  const y = top
  let bandBottom = ln1.y - ln1.dy / 2
  const vouts: AtlasBlock[] = []
  const yA = y
  const hs = cfg.headsShown
  const groupSize = Math.max(1, Math.round(cfg.nh / cfg.nkv))
  const headOffset = Math.max(0, Math.min(Math.max(0, cfg.nh - hs), cfg.headWindowStart ?? 0))

  const ownerSlotByGroup = new Map<number, number>()
  for (let slot = 0; slot < hs; slot++) {
    const logicalH = headOffset + slot
    const group = cfg.nkv === cfg.nh ? logicalH : Math.floor(logicalH / groupSize)
    if (!ownerSlotByGroup.has(group)) ownerSlotByGroup.set(group, slot)
  }

  for (let slot = hs - 1; slot >= 0; slot--) {
    const logicalH = headOffset + slot
    const ox = 0
    const oz = -slot * 4.2
    const oy = 0
    const hp = `${p}h${slot}_`
    const group = cfg.nkv === cfg.nh ? logicalH : Math.floor(logicalH / groupSize)
    const ownerSlot = ownerSlotByGroup.get(group) ?? slot
    const ownerLogicalH = headOffset + ownerSlot
    const ownsKv = cfg.nkv === cfg.nh || slot === ownerSlot
    const stagesQkv = [sk('qkv_proj'), sk('attention')]
    const headFields = {
      headIndex: logicalH,
      kvGroup: group,
      kvOwnerHead: ownerLogicalH,
      headPrefix: p,
    }

    const mkW = (key: string, name: string, row: number) =>
      b.mk({
        id: `${hp}w${key}`,
        name,
        desc: `Learned projection that turns each ${H.toLocaleString('en-US')}-dim token vector into a ${cfg.dh}-dim ${key.toUpperCase()} vector for head ${logicalH}.`,
        role: 'weight',
        right: wR + ox,
        w: fH,
        top: yA + oy - row * (fDh + 1.5),
        h: fDh,
        z: oz,
        cells: [H, cfg.dh, 1],
        shape: `[${H.toLocaleString('en-US')}, ${cfg.dh}]`,
        dimX: chanDim,
        dimY: `d_head = ${cfg.dh}`,
        stream,
        layer,
        label: slot === 0 ? name : null,
        ...headFields,
        ...(key === 'k' || key === 'v' ? { isKvTensor: true } : {}),
      })

    const mkV = (key: string, name: string, row: number, extra: string) =>
      b.mk({
        id: `${hp}${key}`,
        name,
        desc: `${name} for head ${logicalH}: one ${cfg.dh}-dim vector per token. ${extra}`,
        role: 'act',
        right: vecR + ox,
        w: WT,
        top: yA + oy - row * (fDh + 1.5),
        h: fDh,
        z: oz,
        cells: [T, cfg.dh, 1],
        shape: `[${T}, ${cfg.dh}]`,
        dimX: tokenDim,
        dimY: `d = ${cfg.dh}`,
        tokenAxis: 'x',
        stream,
        layer,
        label: slot === 0 ? name : null,
        ...headFields,
        ...(key === 'k' || key === 'v' ? { isKvTensor: true } : {}),
      })

    const wq = mkW('q', 'W_Q', 0)
    if (cfg.gatedQuery) {
      const gate = mkW('gate', 'W_gate', 0)
      gate.z = oz - 1.3
      gate.dz = 1
      wq.z = oz + 0.55
      wq.dz = 1
      gate.desc = 'Output gate slice of the packed query projection. Its sigmoid scales the context before W_O.'
      gate.label = null
      b.flow(sk('qkv_proj'), 'focus', [], [gate.id])
      b.flow(sk('o_proj'), 'focus', [], [gate.id])
    }

    const q = mkV('q', 'Q', 0, 'Queries ask "what am I looking for?"')
    const k = mkV('k', ownsKv ? 'K' : `K (shared, group ${group})`, 1, 'Keys advertise "what do I contain?"')
    const v = mkV('v', ownsKv ? 'V' : `V (shared, group ${group})`, 2, 'Values carry the content that gets mixed.')
    const pairs: FlowPair[] = [{ dst: q.id, a: ln1.id, b: wq.id }]
    if (ownsKv) {
      const wk = mkW('k', 'W_K', 1)
      const wv = mkW('v', 'W_V', 2)
      pairs.push({ dst: k.id, a: ln1.id, b: wk.id }, { dst: v.id, a: ln1.id, b: wv.id })
    } else {
      k.ghost = true
      v.ghost = true
      b.flow(sk('qkv_proj'), 'focus', [], [k.id, v.id])
      b.conduit({
        id: `${hp}gqa_k`,
        fromBlockId: `${p}h${ownerSlot}_k`,
        toBlockId: k.id,
        color: '#5c6a8e',
        width: 0.16,
        headPrefix: p,
        kvGroup: group,
        headIndex: logicalH,
        stages: [sk('qkv_proj'), sk('attn_scores_softmax'), sk('attention')],
      })
      b.conduit({
        id: `${hp}gqa_v`,
        fromBlockId: `${p}h${ownerSlot}_v`,
        toBlockId: v.id,
        color: '#0f766e',
        width: 0.16,
        headPrefix: p,
        kvGroup: group,
        headIndex: logicalH,
        stages: [sk('qkv_proj'), sk('attn_context'), sk('attention')],
      })
    }

    b.flow(sk('qkv_proj'), 'matmul', pairs)
    if (cfg.qkNorm) b.flow(sk('qk_norm'), 'map', [{ dst: q.id, a: q.id }, { dst: k.id, a: k.id }])
    if (cfg.rope !== 'none') b.flow(sk('rope'), 'map', [{ dst: q.id, a: q.id }, { dst: k.id, a: k.id }])

    const yAtt = yA - 3 * (fDh + 1.5) - GAP_Y + 1.5
    const scores = b.mk({
      id: `${hp}scores`,
      name: cfg.indexBudget ? 'Indexed scores (causal envelope)' : 'Q.K^T scores',
      desc: `Head ${logicalH}: every query token (row) is dot-producted with every key token (column), then divided by sqrt(${cfg.dh}). ${maskSentence(cfg.mask, cfg.slidingWindow)}`,
      role: 'act',
      right: vecR + ox,
      w: WT,
      top: yAtt + oy,
      h: WT,
      z: oz,
      cells: [T, T, 1],
      shape: `[${T}, ${T}]`,
      dimX: 'keys',
      dimY: 'queries',
      tokenAxis: 'y',
      mask: cfg.mask,
      maskParam: cfg.maskParam,
      stream,
      layer,
      label: slot === 0 ? 'Q.K^T' : null,
      ...headFields,
    })

    const probs = b.mk({
      id: `${hp}softmax`,
      name: 'Softmax',
      desc: `Head ${logicalH}: each row is exponentiated and normalized to sum to 1, giving how much each query attends to each key. Masked cells become exactly 0.`,
      role: 'agg',
      right: wR + ox,
      w: WT,
      top: yAtt + oy,
      h: WT,
      z: oz,
      cells: [T, T, 1],
      shape: `[${T}, ${T}]`,
      dimX: 'keys',
      dimY: 'queries',
      tokenAxis: 'y',
      mask: cfg.mask,
      maskParam: cfg.maskParam,
      stream,
      layer,
      label: slot === 0 ? 'Softmax' : null,
      ...headFields,
    })
    b.flow(sk('attn_scores_softmax'), 'attn', [{ dst: scores.id, a: q.id, b: k.id }, { dst: probs.id, a: scores.id }])

    const yV = yAtt - WT - GAP_Y
    const vout = b.mk({
      id: `${hp}vout`,
      name: 'Attn @ V',
      desc: `Head ${logicalH}: each token's output is the attention-weighted average of the V vectors of the tokens it may see.`,
      role: 'act',
      right: vecR + ox,
      w: WT,
      top: yV + oy,
      h: fDh,
      z: oz,
      cells: [T, cfg.dh, 1],
      shape: `[${T}, ${cfg.dh}]`,
      dimX: tokenDim,
      dimY: `d = ${cfg.dh}`,
      tokenAxis: 'x',
      stream,
      layer,
      label: slot === 0 ? 'Attn @ V' : null,
      ...headFields,
    })
    vouts.push(vout)

    if (slot > 0) {
      b.text({
        id: `${hp}tag`,
        text: `Head ${logicalH}`,
        x: vecR - WT + ox,
        y: yA + oy + 1.4 + slot * 1.35,
        z: oz + 0.5,
        size: 1.0,
        weight: 750,
        color: '#485042',
        stages: [sk('attention'), sk('qkv_proj'), sk('attn_scores_softmax'), sk('attn_context')],
      })
    }

    b.flow(sk('attn_context'), 'context', [{ dst: vout.id, a: probs.id, b: v.id }])
    for (const id of [wq.id, q.id, k.id, v.id, scores.id, probs.id, vout.id]) b.flow(sk('attention'), 'focus', [], [id])
    for (const id of [q.id]) b.flow(sk('qkv_proj'), 'focus', [], [id])
    b.flow(stagesQkv[1], 'focus', [], [ln1.id])

    if (slot === 0) {
      b.text({
        id: `${hp}tag`,
        text: `Head ${logicalH} of ${cfg.nh}`,
        x: vecR - WT,
        y: yA + 1.4,
        z: oz + 0.5,
        size: 1.05,
        weight: 700,
        color: '#485042',
        stages: [sk('attention')],
      })
      b.arrow(`${p}a_ln_q`, [lnL - 0.2, yA - fDh / 2], [vecR + 0.4, yA - fDh / 2], ACT_COLOR, [sk('qkv_proj')], 0.9)
      b.arrow(`${p}a_wq_q`, [wR + 0.2, yA - fDh / 2], [vecL - 0.4, yA - fDh / 2], WEIGHT_COLOR, [sk('qkv_proj')], 0.9)
      b.arrow(`${p}a_v_att`, [vecR - WT / 2, yA - 3 * (fDh + 1.5) + 1.3], [vecR - WT / 2, yAtt + 0.4], ACT_COLOR, [sk('attn_scores_softmax')], 0.9)
      b.arrow(`${p}a_att_sm`, [vecL - 0.2, yAtt - WT / 2], [wR + 0.4, yAtt - WT / 2], AGG_COLOR, [sk('attn_scores_softmax')], 0.9)
      b.arrow(`${p}a_sm_out`, [wR - WT / 2, yAtt - WT - 0.2], [vecL - 0.3, yV - fDh / 2], AGG_COLOR, [sk('attn_context')], 0.9)
    }

    if (slot === hs - 1 && hs < cfg.nh) {
      b.text({
        id: `${p}more_heads`,
        text:
          headOffset > 0
            ? `Heads ${headOffset}..${headOffset + hs - 1} of ${cfg.nh}`
            : `+ ${cfg.nh - hs} more heads not drawn`,
        x: wR - fH + ox,
        y: yA + oy + 1.6,
        z: oz,
        size: 0.95,
        weight: 600,
        color: '#636d57',
        stages: [sk('attention')],
      })
    }
    bandBottom = Math.min(bandBottom, yV - fDh)
  }

  b.registerHeadScope({
    prefix: p,
    stream,
    layer,
    totalHeads: cfg.nh,
    kvHeads: cfg.nkv,
    groupSize,
    windowStart: headOffset,
    headsShown: hs,
    isMla: cfg.mla,
  })

  if (cfg.nkv < cfg.nh) {
    b.text({
      id: `${p}gqa`,
      text: `GQA: ${cfg.nh} query heads share ${cfg.nkv} K/V heads (${groupSize} per group)`,
      x: wR - fH,
      y: yA + 6.4,
      z: 0.5,
      size: 1.1,
      weight: 650,
      color: '#3346ad',
      stages: [sk('qkv_proj'), sk('attention')],
    })
  }
  return { outputs: vouts, bottom: bandBottom }
}

export const attention3dPlugin: BlockPlugin3D = {
  blockId: 'block.attention',
  ownedFlowIds: ['attention', 'qkv_proj', 'qk_norm', 'rope', 'attn_scores_softmax', 'attn_context', 'o_proj'],
  matchesMixer: cfg => cfg.hasAttention && !cfg.mla,
  labelMixer: cfg => `self-attention, ${cfg.nh} heads`,
  buildMixer3D: buildSoftmaxAttention3D,
}

registerBlock3D(attention3dPlugin)
