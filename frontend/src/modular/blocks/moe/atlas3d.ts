import { registerBlock3D } from '../atlas3dRegistry'
import type { BlockPlugin3D } from '../atlas3dTypes'
import { ACT_COLOR, AGG_COLOR, GAP_Y, WEIGHT_COLOR, featLen, fmtNum, type AtlasBlock } from '../../../visualization/diagram/atlas/core'
import { appendComposableSatellite3D } from '../../../visualization/diagram/atlas/domainFamilies'
import type { FfnResult, LayerCtx } from '../../../visualization/diagram/atlas/parts/context'

/**
 * 3D Mixture-of-Experts FFN (`block.moe`): router gate + expert softmax scores,
 * routed expert slabs (active experts lit in green, idle experts dimmed in weight blue),
 * optional always-on shared expert, and gate-weighted combination output.
 */
export function buildMoeFfn3D(ctx: LayerCtx, ln2: AtlasBlock, top: number): FfnResult {
  const { b, WT, T, H, sk, stream, p, fH, lnL, lnC, vecR, wR, tokenDim, chanDim, layer, cfg } = ctx
  const mlpStages = [sk('ffn_or_moe')]
  let y2 = top
  const moeCfg = cfg.moe!
  const E = moeCfg.E

  const router = b.mk({
    id: `${p}router`,
    name: `Router weights W_r (${E} experts)`,
    desc: `Scores all ${E} experts for each token. Only the top ${moeCfg.k} are used.`,
    role: 'weight',
    right: wR,
    w: fH,
    top: y2,
    h: 1.5,
    cells: [H, E, 1],
    shape: `[${fmtNum(H)}, ${E}]`,
    dimX: chanDim,
    dimY: `${E} experts`,
    stream,
    layer,
    label: 'Router W_r',
  })

  const logitsTop = y2 - fH - 0.5
  const logits = b.mk({
    id: `${p}router_logits`,
    name: `Expert probabilities (${E})`,
    desc: `Router softmax over ${E} experts for each token; the ${moeCfg.k} highest win.`,
    role: 'agg',
    right: vecR,
    w: WT,
    top: logitsTop,
    h: 1.5,
    cells: [T, E, 1],
    shape: `[${T}, ${E}]`,
    dimX: tokenDim,
    dimY: `${E} probs`,
    tokenAxis: 'x',
    stream,
    layer,
    label: 'Expert probs',
  })

  b.flow(sk('moe_router'), 'matmul', [{ dst: logits.id, a: ln2.id, b: router.id }])
  b.arrow(`${p}a_ln2_rt`, [lnC, ln2.y - fH / 2 - 0.2], [router.x + router.dx / 2 + 0.4, logitsTop - WT / 2], ACT_COLOR, [sk('moe_router')], 0.9)
  b.arrow(`${p}a_wr_scores`, [router.x, y2 - fH - 0.2], [logits.x, logitsTop + 0.4], WEIGHT_COLOR, [sk('moe_router')], 0.9)

  const active = new Set<number>((moeCfg.routing?.activeExperts ?? []).slice(0, moeCfg.k))
  if (active.size === 0) for (let i = 0; i < moeCfg.k; i++) active.add(i)

  const showE = Math.min(8, E)
  const expTop = logitsTop - 2.4
  const fIm = featLen(moeCfg.I)
  const expertIds: string[] = []
  let firstExp: AtlasBlock | null = null

  for (let e = showE - 1; e >= 0; e--) {
    const isAct = active.has(e)
    const blk = b.mk({
      id: `${p}exp_${e}`,
      name: isAct ? `Expert ${e} (SELECTED)` : `Expert ${e} (idle)`,
      desc: isAct
        ? `Expert ${e} was selected by the router for this token; it is a full ${cfg.gated ? 'gated ' : ''}MLP of width ${fmtNum(moeCfg.I)}.`
        : `Expert ${e} is idle for this token (not in the top ${moeCfg.k}). Its weights still exist but are skipped.`,
      role: isAct ? 'act' : 'weight',
      right: wR,
      w: fIm,
      top: expTop,
      h: 1.2,
      z: -e * 2.1,
      cells: [moeCfg.I, H, cfg.gated ? 3 : 2],
      shape: `[${fmtNum(moeCfg.I)}, ${fmtNum(H)}] x ${cfg.gated ? 3 : 2}`,
      dimX: `I = ${fmtNum(moeCfg.I)}`,
      dimY: chanDim,
      stream,
      layer,
      ghost: !isAct,
      label: isAct ? `Expert ${e} (active)` : null,
    })
    expertIds.push(blk.id)
    if (e === 0) firstExp = blk
  }

  if (firstExp) {
    const fe: AtlasBlock = firstExp
    b.arrow(`${p}a_scores_exp`, [logits.x - logits.dx / 2 - 0.2, logits.y], [fe.x + fe.dx / 2 + 0.4, fe.y], AGG_COLOR, [sk('moe_experts')], 0.9)
  }

  let sharedBlk: AtlasBlock | null = null
  if (moeCfg.shared > 0) {
    const shI = moeCfg.sharedI || moeCfg.I
    const fSh = featLen(shI)
    sharedBlk = b.mk({
      id: `${p}shared_expert`,
      name: `Shared expert${moeCfg.shared > 1 ? `s x${moeCfg.shared}` : ''}`,
      desc: `Always-on dense expert (I=${fmtNum(shI)}) that every token passes through alongside the top-${moeCfg.k} routed experts.`,
      role: 'weight',
      right: wR - fIm - 1.8,
      w: fSh,
      top: expTop,
      h: 1.6,
      z: 0,
      cells: [shI, H, cfg.gated ? 3 : 2],
      shape: moeCfg.shared > 1 ? `${moeCfg.shared} x [${fmtNum(shI)}, ${fmtNum(H)}]` : `[${fmtNum(shI)}, ${fmtNum(H)}]`,
      dimX: `I_sh = ${fmtNum(shI)}`,
      dimY: chanDim,
      stream,
      layer,
      label: null,
    })
    b.text({
      id: `${p}shared_lbl`,
      text: moeCfg.shared > 1 ? `Shared experts x${moeCfg.shared}` : 'Shared expert (always on)',
      x: sharedBlk.x - sharedBlk.dx / 2,
      y: sharedBlk.y + sharedBlk.dy / 2 + 1.0,
      z: 0.4,
      size: 0.85,
      weight: 650,
      color: '#1d5bd6',
      stages: [...mlpStages, sk('moe_experts')],
    })
    expertIds.push(sharedBlk.id)
  }

  if (showE < E) {
    b.text({
      id: `${p}more_exp`,
      text: `+ ${E - showE} more experts (only ${moeCfg.k} active per token)`,
      x: wR - fIm,
      y: expTop + 1.4,
      z: -(showE - 1) * 2.1,
      size: 0.95,
      weight: 600,
      color: '#636d57',
      stages: [...mlpStages, sk('moe_experts')],
    })
  }

  const downTop = expTop - fIm - GAP_Y
  const mlpOut = b.mk({
    id: `${p}mlp_out`,
    name: 'MoE combined output',
    desc: `Gate-weighted sum of the selected top-${moeCfg.k} experts${moeCfg.shared > 0 ? ' plus shared expert output' : ''} for each token.`,
    role: 'act',
    right: vecR,
    w: WT,
    top: downTop,
    h: fH,
    cells: [T, H, 1],
    shape: `[${T}, ${fmtNum(H)}]`,
    dimX: tokenDim,
    dimY: chanDim,
    tokenAxis: 'x',
    stream,
    layer,
    label: 'MoE out',
  })

  if (firstExp) {
    const fe: AtlasBlock = firstExp
    b.arrow(`${p}a_exp_out`, [fe.x, fe.y - fe.dy / 2 - 0.2], [lnL - 0.4, downTop - fH / 2], WEIGHT_COLOR, [sk('moe_experts')])
  }
  if (sharedBlk) {
    b.arrow(`${p}a_sh_out`, [sharedBlk.x + sharedBlk.dx / 2 + 0.2, sharedBlk.y], [lnL - 0.4, downTop - fH / 2], WEIGHT_COLOR, [sk('moe_experts')], 0.9)
  }

  b.flow(sk('moe_experts'), 'map', [{ dst: mlpOut.id, a: ln2.id }], expertIds.filter(id => !b.blockById.get(id)?.ghost))
  b.flow(sk('ffn_or_moe'), 'focus', [], [router.id, logits.id, ...expertIds, mlpOut.id])
  y2 = downTop - fH
  void y2
  return { out: mlpOut }
}

export const moe3dPlugin: BlockPlugin3D = {
  blockId: 'block.moe',
  ownedFlowIds: ['moe_router', 'moe_experts', 'ffn_or_moe'],
  condensedMetaTag: cfg => (cfg.moe ? `MoE Top-${cfg.moe.k}` : undefined),
  matchesFfn: cfg => Boolean(cfg.moe),
  labelFfn: cfg => `MoE ${cfg.moe!.k}/${cfg.moe!.E} experts`,
  describeFfn: cfg => ({
    title: `Mixture of Experts (${cfg.moe!.k} of ${cfg.moe!.E} experts per token)`,
    subtitle: `router picks experts per token; expert width ${fmtNum(cfg.moe!.I)}`,
  }),
  buildFfn3D: buildMoeFfn3D,
  matchesComposableNode: (node, spec) =>
    spec.subfamilyGraph?.domainFamily === 'text' && node.opKind === 'moe',
  buildComposableMotif3D: ctx =>
    appendComposableSatellite3D(ctx, [
      {
        suffix: 'router',
        label: 'Top-K Router',
        desc: 'Sparse expert gating distribution',
        role: 'adapter',
        dxOff: -ctx.mainBlk.dx * 0.74,
        dyOff: 0,
        dzOff: -1.2,
        w: 7.6,
        h: 4.0,
        d: 1.2,
        cells: [8, 16, 1],
      },
    ]),
}

registerBlock3D(moe3dPlugin)
