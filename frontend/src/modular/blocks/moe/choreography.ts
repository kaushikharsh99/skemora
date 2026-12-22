import type { FlowMoeRouting, FlowStage } from '../../../engine/semantic/flowSimulation'
import type { ArchSpec } from '../../../engine/spec'
import type { WalkthroughStep } from '../../../engine/semantic/walkthroughSteps'
import type {
  BlockFlowContext,
  BlockFlowStageInput,
  BlockNarrationContext,
  BlockStageNarration,
  BlockWalkthroughContext,
} from '../types'
import { computeMoeSparsityStats, type MoeDetectedSpec } from './detect'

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

/**
 * Deterministic router simulation for any MoE layer given prompt text.
 */
export function buildMoeRoutingForSpec(
  spec: ArchSpec,
  layerIdx: number,
  prompt: string,
): FlowMoeRouting | undefined {
  if (!spec.moe) return undefined
  const numExperts = Math.max(1, spec.moe.num_experts)
  const k = Math.max(1, Math.min(numExperts, spec.moe.experts_per_tok))
  const chosen = new Set<number>()
  let state = fnv1a32(`${spec.name}:${layerIdx}:${prompt}`)
  while (chosen.size < k) {
    state = Math.imul(state ^ 0x9e3779b9, 1664525) + 1013904223
    chosen.add(Math.abs(state) % numExperts)
  }
  const activeExperts = Array.from(chosen).sort((a, b) => a - b)
  const rawWeights = activeExperts.map((e, i) => 1 / (1 + i * 0.55 + (e % 3) * 0.1))
  const sumW = rawWeights.reduce((acc, w) => acc + w, 0) || 1
  const sharedExperts = spec.moe.shared_experts || undefined
  const sharedIntermediateSize =
    sharedExperts && sharedExperts > 0
      ? spec.moe.shared_expert_intermediate_size || spec.moe.moe_intermediate_size || spec.intermediate_size
      : undefined
  return {
    numExperts,
    expertsPerTok: k,
    activeExperts,
    gateWeights: rawWeights.map(w => Number((w / sumW).toFixed(3))),
    sharedExperts,
    sharedIntermediateSize,
  }
}

export function buildMoeFlowStages(detected: MoeDetectedSpec, ctx: BlockFlowContext): FlowStage[] {
  const { spec, layerIdx: L, stagePrefix: sp, resolveIds, ffnNodeId, moeRouting } = ctx
  const H = detected.hiddenSize
  const S = ctx.seqLen ?? ctx.tokens?.length ?? 4
  const E = detected.numExperts
  const k = detected.expertsPerTok
  const I = detected.moeIntermediateSize
  const sh = detected.sharedExperts
  const sharedI = moeRouting?.sharedIntermediateSize ?? I
  const activePreview = moeRouting
    ? moeRouting.activeExperts.slice(0, 4).join(', ') +
      (moeRouting.activeExperts.length > 4 ? ', ...' : '')
    : '0'
  const macroFrom = spec.norm_mode === 'post' ? ctx.res1Ids : [...ctx.norm2Ids, ...ctx.res1Ids]
  const macroTo = spec.norm_mode === 'post' ? ctx.norm2Ids : [...ctx.postFfnNormIds, ...ctx.res2Ids]

  return [
    {
      id: `${sp}ffn_or_moe`,
      title: `Sparse MoE (Top-${k} of ${E})`,
      subtitle: `Routes each token to ${k} active experts${sh > 0 ? ` + ${sh} shared` : ''}`,
      formula: `sum_{e in TopK} g_e(x) · Expert_e(x)${sh > 0 ? ' + Shared(x)' : ''}`,
      role: 'weights',
      animationKind: 'moe',
      targetNodeIds: resolveIds([ffnNodeId]),
      edgeFlowFromIds: macroFrom,
      edgeFlowToIds: macroTo,
      tensorShape: `[1, ${S}, ${H}]`,
      moeRouting,
      minPreset: 1,
    },
    {
      id: `${sp}moe_router`,
      title: `MoE Router Gating (Top-${k})`,
      subtitle: `Softmax scores over ${E} experts -> active [${moeRouting?.activeExperts.join(', ') ?? ''}]`,
      formula: `g = Softmax(TopK(x · W_router, k=${k}))`,
      role: 'aggregate',
      animationKind: 'moe',
      targetNodeIds: resolveIds([`layer_${L}_router`], [ffnNodeId]),
      edgeFlowFromIds: ctx.norm2Ids,
      edgeFlowToIds: resolveIds([`layer_${L}_routed_experts`, `layer_${L}_moe_expert_gate_up`, `layer_${L}_shared_experts`], [ffnNodeId]),
      tensorShape: `[1, ${S}, ${E}]`,
      moeRouting,
      minPreset: 2,
    },
    {
      id: `${sp}moe_experts`,
      title: sh > 0 ? 'Active Routed & Shared Experts' : 'Active Routed Experts',
      subtitle: `${k} active expert FFNs [I=${I}]${sh > 0 ? ` + ${sh} shared [I=${sharedI}]` : ''}`,
      formula: `sum_{e in [${activePreview}]} g_e · FFN_e(x)${sh > 0 ? ' + Shared(x)' : ''}`,
      role: 'weights',
      animationKind: 'moe',
      targetNodeIds: resolveIds(
        [`layer_${L}_routed_experts`, `layer_${L}_moe_expert_gate_up`, `layer_${L}_moe_expert_down`, `layer_${L}_moe_combine`, `layer_${L}_shared_experts`],
        [ffnNodeId],
      ),
      edgeFlowFromIds: resolveIds([`layer_${L}_router`], [ffnNodeId]),
      edgeFlowToIds: ctx.res2Ids,
      tensorShape: `[1, ${S}, ${H}] -> ${k}x[1, ${S}, ${I}]${sh > 0 ? ` (+[1, ${S}, ${sharedI}])` : ''} -> [1, ${S}, ${H}]`,
      moeRouting,
      minPreset: 2,
    },
  ]
}

export function buildMoeWalkthroughSteps(
  detected: MoeDetectedSpec,
  ctx: BlockWalkthroughContext,
): WalkthroughStep[] {
  const H = detected.hiddenSize
  const E = detected.numExperts
  const k = detected.expertsPerTok
  const I = detected.moeIntermediateSize
  const sh = detected.sharedExperts
  const phasePrefix = ctx.isEncoder ? 'Encoder' : 'Decoder'
  const mult = detected.gated ? 3 : 2
  const sharedI = detected.sharedExpertIntermediateSize ?? I
  const ffnFlops = Math.round(2 * mult * H * (I * k + sharedI * sh))
  const activePct = ((k / Math.max(1, E)) * 100).toFixed(1)

  return [
    {
      id: 'tour_ffn',
      phase: `${phasePrefix} Layer ${ctx.layerIdx}`,
      title: `Mixture-of-Experts FFN (Top-${k}/${E})`,
      nodeId: ctx.ffnNodeId,
      component: 'text',
      summary: `Router scores all ${E} experts and selects Top-${k} per token (active expert fraction: ${activePct}% of routed FFN capacity)${sh > 0 ? ` alongside ${sh} always-active shared expert(s)` : ''}.`,
      formula: sh > 0
        ? `y = sum_{e in Top-${k}(softmax(W_g x))} g_e E_e(x) + E_shared(x)`
        : `y = sum_{e in Top-${k}(softmax(W_g x))} g_e E_e(x)`,
      inputShape: `[B, S, ${H}]`,
      outputShape: `[B, S, ${H}]`,
      pills: [
        { label: `Top-${k}/${E}`, role: 'aggregate' },
        { label: `I=${fmt(I)}`, role: 'dim' },
        ...(sh > 0 ? [{ label: `+${sh} shared`, role: 'weights' as const }] : []),
        { label: `${activePct}% active`, role: 'activation' },
      ],
      tensors: ctx.ffnTensors,
      flopsPerToken: ffnFlops,
      kvCacheBytesPerToken: null,
      previewMatrix: ctx.previewMatrix,
    },
  ]
}

export function narrateMoeStage(
  detected: MoeDetectedSpec,
  stage: BlockFlowStageInput,
  ctx: BlockNarrationContext,
): BlockStageNarration | null {
  const { spec } = ctx
  const E = detected.numExperts
  const k = detected.expertsPerTok
  const sh = detected.sharedExperts
  const I = detected.moeIntermediateSize
  const H = detected.hiddenSize
  const layerChapter = `Layer ${ctx.layer} of ${spec.num_layers}`
  const stats = computeMoeSparsityStats(detected)
  const routedIdxStr = stage.moeRouting?.activeExperts?.length
    ? ` (active indices e.g. ${stage.moeRouting.activeExperts.slice(0, 4).map(e => `E${e}`).join(', ')})`
    : ''

  switch (stage.id) {
    case 'moe_router':
      return {
        chapter: layerChapter,
        headline: `Router scores all ${E} experts and picks Top-${k}`,
        body: [
          `This layer holds ${E} specialist expert MLPs (width ${fmt(I)} each), yet each token only evaluates ${k} routed experts (${stats.activeFractionPct}% active).`,
          `The router projects the ${fmt(H)}-dim token vector to ${E} scores and keeps the top ${k}${routedIdxStr}; their softmax weights decide how much say each expert gets.`,
          ...(detected.denseLayers > 0
            ? [`First ${detected.denseLayers} layer(s) stay dense before MoE routing begins at layer ${detected.denseLayers}.`]
            : []),
        ],
        legend: [
          { role: 'weight', text: 'Blue router weight matrix.' },
          { role: 'agg', text: `Amber scores picking the top ${k} experts.` },
        ],
        analogy: `Instead of hiring a generalist committee for every question, the router calls ${k} specialists out of ${E} (${stats.activeFractionPct}% active).`,
      }
    case 'moe_experts':
      return {
        chapter: layerChapter,
        headline: `Only ${k} routed experts${sh > 0 ? ` + ${sh} shared` : ''} compute on each token`,
        body: [
          `Lit coral/cyan slabs are the chosen top-${k} experts (each ${fmt(H)} -> ${fmt(I)} -> ${fmt(H)}); dimmed slabs stay idle for this token, keeping active compute small.`,
          ...(sh > 0
            ? [`${sh} always-on shared expert(s)${detected.sharedExpertIntermediateSize ? ` (width ${fmt(detected.sharedExpertIntermediateSize)})` : ''} run for every token in parallel to capture common patterns.`]
            : []),
        ],
        legend: [
          { role: 'act', text: 'Cyan active expert slabs (bright) vs idle experts (dimmed).' },
          ...(sh > 0 ? [{ role: 'weight' as const, text: 'Always-on shared expert running for every token.' }] : []),
        ],
      }
    case 'ffn_or_moe':
      return {
        chapter: layerChapter,
        headline: `Sparse Mixture-of-Experts (${stats.multiplierLabel})`,
        body: [
          `Tokens dynamically route to top-${k} of ${E} experts (width ${fmt(I)})${sh > 0 ? ` plus ${sh} always-active shared expert(s)` : ''}.`,
          `Sparse routing activates just ${stats.activeFractionPct}% of routed FFN capacity per token while preserving ${E}-expert knowledge capacity.`,
        ],
        legend: [
          { role: 'weight', text: 'Router + active expert FFN weights.' },
          { role: 'agg', text: `Top-${k} routing gate probabilities.` },
          { role: 'act', text: 'Combined token representation returning to residual stream.' },
        ],
        analogy: `Total capacity scales to ${E} experts while token latency stays proportional to just ${k} routed expert(s).`,
      }
    default:
      return null
  }
}
