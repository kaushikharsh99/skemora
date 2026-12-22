import { deltaSteps } from '../../../engine/semantic/delta'
import type { FlowStage } from '../../../engine/semantic/flowSimulation'
import type {
  BlockFlowContext,
  BlockFlowStageInput,
  BlockNarrationContext,
  BlockStageNarration,
} from '../types'
import type { SsmDetectedSpec } from './detect'

export function buildSsmFlowStages(detected: SsmDetectedSpec, ctx: BlockFlowContext): FlowStage[] {
  const { spec, layerIdx: L, resolveIds, attnNodeId } = ctx
  const H = detected.hiddenSize
  const S = ctx.seqLen ?? ctx.tokens?.length ?? 4
  const d = detected.delta
  const norm1Id = `layer_${L}_norm1`
  const postAttnNormId = `layer_${L}_post_attn_norm`
  const res1Id = `layer_${L}_res1`
  const res2Id = `layer_${L}_res2`

  if (!d) {
    return [
      {
        id: 'attention',
        title: detected.kind === 'rwkv' ? `RWKV Time-Mix (L=${L})` : `Mamba Selective Scan (L=${L})`,
        subtitle: `Linear-time O(1)-state sequence mixer (H=${H})`,
        formula: 'h_t = A_bar(x_t) * h_{t-1} + B_bar(x_t) * x_t',
        role: 'activation',
        animationKind: 'qkv',
        targetNodeIds: resolveIds([attnNodeId]),
        edgeFlowFromIds: spec.norm_mode === 'post' ? ctx.incomingIds : resolveIds([norm1Id]),
        edgeFlowToIds: resolveIds([res1Id]),
        tensorShape: `[1, ${S}, ${H}]`,
        minPreset: 1,
      },
    ]
  }

  const macroStage: FlowStage = {
    id: 'attention',
    title: `Gated DeltaNet (L=${L})`,
    subtitle: `${d.keyHeads} key heads · ${d.valueHeads} value heads`,
    formula: 'Causal convolution → recurrent delta update → gated output',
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
    minPreset: 1,
  }

  const steps = deltaSteps(d, H)
  const target = (i: number) => resolveIds([`layer_${L}_${steps[i].id}`], [attnNodeId])
  const details: FlowStage[] = steps.map(({ id, title, subtitle, formula, width }, i) => ({
    id,
    title,
    subtitle,
    formula,
    role: id === 'o_proj' ? 'weights' : 'activation',
    animationKind: id === 'o_proj' || id === 'delta_qkv' ? 'qkv' : 'residual',
    targetNodeIds: target(i),
    edgeFlowFromIds: i ? target(i - 1) : resolveIds([norm1Id]),
    edgeFlowToIds: i + 1 < steps.length ? target(i + 1) : resolveIds([res1Id]),
    tensorShape: id === 'delta_state' ? `[1, ${d.valueHeads}, ${d.keyDim}, ${d.valueDim}]` : `[1, ${S}, ${width}]`,
    minPreset: 2,
  }))

  return [macroStage, ...details]
}

export function narrateSsmStage(
  detected: SsmDetectedSpec,
  stage: BlockFlowStageInput,
  ctx: BlockNarrationContext,
): BlockStageNarration | null {
  if (!detected.delta && stage.id !== 'attention' && !stage.id.startsWith('delta_')) {
    return null
  }
  const layerChapter = `Layer ${ctx.layer} of ${ctx.spec.num_layers}`
  if (detected.delta && (stage.id === 'attention' || stage.id.startsWith('delta_') || stage.id === 'o_proj')) {
    return {
      chapter: layerChapter,
      headline: stage.title,
      body: [
        stage.subtitle,
        'A short causal convolution mixes recent tokens. Each value head updates a fixed-size memory and reads it with the current query. This layer skips rotary embeddings and softmax.',
      ],
      legend: [{ role: 'agg', text: 'Recurrent state shared across token positions.' }],
    }
  }
  if (stage.id === 'attention' && !stage.id.startsWith('vision')) {
    return {
      chapter: layerChapter,
      headline: detected.kind === 'rwkv' ? 'RWKV Linear-Time Recurrence' : 'Selective State-Space Scan',
      body: [
        stage.subtitle || `Recurrent state update compresses past context into fixed-size memory per channel (H=${detected.hiddenSize}).`,
      ],
      legend: [{ role: 'act', text: 'Cyan recurrent hidden state flowing in linear O(S) time.' }],
    }
  }
  return null
}
