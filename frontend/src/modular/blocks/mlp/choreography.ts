import type { FlowStage } from '../../../engine/semantic/flowSimulation'
import type { WalkthroughStep } from '../../../engine/semantic/walkthroughSteps'
import type {
  BlockFlowContext,
  BlockFlowStageInput,
  BlockNarrationContext,
  BlockStageNarration,
  BlockWalkthroughContext,
} from '../types'
import type { MlpDetectedSpec } from './detect'

const fmt = (v: number | null | undefined) =>
  typeof v === 'number' && Number.isFinite(v) ? v.toLocaleString('en-US') : '?'

export function buildMlpFlowStages(detected: MlpDetectedSpec, ctx: BlockFlowContext): FlowStage[] {
  const { spec, layerIdx: L, resolveIds, hasResolvedId, ffnNodeId } = ctx
  const H = detected.hiddenSize
  const I = ctx.intermediateSize ?? detected.intermediateSize
  const S = ctx.seqLen ?? ctx.tokens?.length ?? 4
  const actLabel = (detected.activation || 'silu').toUpperCase()
  const isGated = detected.isGated

  const macroStage: FlowStage = {
    id: 'ffn_or_moe',
    title: isGated ? `${actLabel === 'SILU' ? 'SwiGLU' : actLabel} Feed-Forward` : '2-Layer MLP Feed-Forward',
    subtitle: `${H} -> ${I} -> ${H}`,
    formula: isGated
      ? `W_down · (${actLabel}(W_gate · x) * (W_up · x))`
      : `W_fc2 · ${actLabel}(W_fc1 · x)`,
    role: 'weights',
    animationKind: 'swiglu',
    targetNodeIds: resolveIds([ffnNodeId]),
    edgeFlowFromIds: spec.norm_mode === 'post' ? ctx.res1Ids : [...ctx.norm2Ids, ...ctx.res1Ids],
    edgeFlowToIds: spec.norm_mode === 'post' ? ctx.norm2Ids : [...ctx.postFfnNormIds, ...ctx.res2Ids],
    tensorShape: `[1, ${S}, ${H}]`,
    minPreset: 1,
  }

  const details: FlowStage[] = []
  if (isGated) {
    const hasFused = Boolean(hasResolvedId?.(`layer_${L}_gate_up_fused`))
    const gateUpIds = hasFused ? [`layer_${L}_gate_up_fused`] : [`layer_${L}_gate_proj`, `layer_${L}_up_proj`]
    details.push(
      {
        id: 'ffn_gate_up',
        title: hasFused ? 'Fused Gate+Up Projection' : 'Gate & Up Projections',
        subtitle: `Expands ${H} -> ${I}`,
        formula: hasFused ? '[g, u] = x · W_gate_up' : 'g = x · W_gate, u = x · W_up',
        role: 'weights',
        animationKind: 'swiglu',
        targetNodeIds: resolveIds(gateUpIds, [ffnNodeId]),
        edgeFlowFromIds: spec.norm_mode === 'post' ? ctx.res1Ids : [...ctx.norm2Ids, ...ctx.res1Ids],
        edgeFlowToIds: resolveIds([`layer_${L}_act`, `layer_${L}_hadamard`], [ffnNodeId]),
        tensorShape: `[1, ${S}, ${I}]`,
        minPreset: 2,
      },
      {
        id: 'ffn_activation',
        title: `${actLabel}(Gate) * Up`,
        subtitle: `Gated elementwise product [1, ${S}, ${I}]`,
        formula: `h_ffn = ${actLabel}(g) * u`,
        role: 'activation',
        animationKind: 'swiglu',
        targetNodeIds: resolveIds([`layer_${L}_act`, `layer_${L}_hadamard`], [ffnNodeId]),
        edgeFlowFromIds: resolveIds(gateUpIds, [ffnNodeId]),
        edgeFlowToIds: resolveIds([`layer_${L}_down_proj`], [ffnNodeId]),
        tensorShape: `[1, ${S}, ${I}]`,
        minPreset: 3,
      },
      {
        id: 'ffn_down',
        title: 'Down Projection (down_proj)',
        subtitle: `Projects ${I} -> ${H}`,
        formula: 'y_ffn = h_ffn · W_down',
        role: 'weights',
        animationKind: 'swiglu',
        targetNodeIds: resolveIds([`layer_${L}_down_proj`], [ffnNodeId]),
        edgeFlowFromIds: resolveIds([`layer_${L}_hadamard`], [ffnNodeId]),
        edgeFlowToIds: spec.norm_mode === 'post' ? ctx.norm2Ids : [...ctx.postFfnNormIds, ...ctx.res2Ids],
        tensorShape: `[1, ${S}, ${H}]`,
        minPreset: 2,
      },
    )
  } else {
    details.push(
      {
        id: 'ffn_fc1',
        title: 'MLP Up Projection (fc1)',
        subtitle: `Expands ${H} -> ${I}`,
        formula: 'h_1 = x · W_fc1 + b_1',
        role: 'weights',
        animationKind: 'swiglu',
        targetNodeIds: resolveIds([`layer_${L}_fc1`], [ffnNodeId]),
        edgeFlowFromIds: spec.norm_mode === 'post' ? ctx.res1Ids : [...ctx.norm2Ids, ...ctx.res1Ids],
        edgeFlowToIds: resolveIds([`layer_${L}_act`], [ffnNodeId]),
        tensorShape: `[1, ${S}, ${I}]`,
        minPreset: 2,
      },
      {
        id: 'ffn_activation',
        title: `${actLabel} Activation`,
        subtitle: `Elementwise non-linearity [1, ${S}, ${I}]`,
        formula: `h_act = ${actLabel}(h_1)`,
        role: 'activation',
        animationKind: 'swiglu',
        targetNodeIds: resolveIds([`layer_${L}_act`], [ffnNodeId]),
        edgeFlowFromIds: resolveIds([`layer_${L}_fc1`], [ffnNodeId]),
        edgeFlowToIds: resolveIds([`layer_${L}_fc2`], [ffnNodeId]),
        tensorShape: `[1, ${S}, ${I}]`,
        minPreset: 3,
      },
      {
        id: 'ffn_fc2',
        title: 'MLP Down Projection (fc2)',
        subtitle: `Projects ${I} -> ${H}`,
        formula: 'y_ffn = h_act · W_fc2 + b_2',
        role: 'weights',
        animationKind: 'swiglu',
        targetNodeIds: resolveIds([`layer_${L}_fc2`], [ffnNodeId]),
        edgeFlowFromIds: resolveIds([`layer_${L}_act`], [ffnNodeId]),
        edgeFlowToIds: spec.norm_mode === 'post' ? ctx.norm2Ids : [...ctx.postFfnNormIds, ...ctx.res2Ids],
        tensorShape: `[1, ${S}, ${H}]`,
        minPreset: 2,
      },
    )
  }

  return [macroStage, ...details]
}

export function buildMlpWalkthroughSteps(
  detected: MlpDetectedSpec,
  ctx: BlockWalkthroughContext,
): WalkthroughStep[] {
  const H = detected.hiddenSize
  const I = detected.intermediateSize
  const act = detected.activation
  const actLow = act.toLowerCase()
  const gatedTitle =
    actLow === 'silu' || actLow === 'swish' || actLow === 'swiglu'
      ? 'SwiGLU'
      : actLow.startsWith('gelu') || actLow === 'geglu'
        ? 'GeGLU'
        : actLow === 'relu2' || actLow === 'squared_relu'
          ? 'ReLU²GLU'
          : actLow === 'relu' || actLow === 'reglu'
            ? 'ReGLU'
            : `${act} GLU`
  const phasePrefix = ctx.isEncoder ? 'Encoder' : 'Decoder'
  return [
    {
      id: 'tour_ffn',
      phase: `${phasePrefix} Layer ${ctx.layerIdx}`,
      title: !detected.isGated
        ? `Feed-Forward MLP (${act.toUpperCase()})`
        : `Gated FFN (${gatedTitle})`,
      nodeId: ctx.ffnNodeId,
      component: 'text',
      summary: !detected.isGated
        ? `Expands H=${H} → I=${I} via W_fc1, applies ${act}, and projects back to H=${H}.`
        : `Projects H=${H} → I=${I} through parallel gate & up matrices, multiplies elementwise, and down-projects to H=${H}.`,
      formula: !detected.isGated
        ? `FFN(x) = W_fc2 · ${act}(W_fc1 · x)`
        : `FFN(x) = (${act}(x W_gateᵀ) ⊙ (x W_upᵀ)) W_downᵀ`,
      inputShape: `[B, S, ${H}]`,
      outputShape: `[B, S, ${H}]`,
      pills: [
        { label: `I=${I}`, role: 'dim' },
        { label: act, role: 'activation' },
      ],
      tensors: ctx.ffnTensors,
      flopsPerToken: !detected.isGated ? 4 * H * I : 6 * H * I,
      kvCacheBytesPerToken: 0,
      previewMatrix: ctx.previewMatrix,
    },
  ]
}

export function narrateMlpStage(
  detected: MlpDetectedSpec,
  stage: BlockFlowStageInput,
  ctx: BlockNarrationContext,
): BlockStageNarration | null {
  if (stage.id.startsWith('vision')) return null
  const { spec } = ctx
  const H = detected.hiddenSize
  const I = detected.intermediateSize
  const layerChapter = `Layer ${ctx.layer} of ${spec.num_layers}`

  switch (stage.id) {
    case 'ffn_or_moe':
      return {
        chapter: layerChapter,
        headline: 'The MLP: think about each token',
        body: [
          `Each token is processed on its own: expanded from ${fmt(H)} to ${fmt(I)} numbers, passed through a non-linearity, and compressed back.`,
          "No information moves between tokens here. Research suggests MLP layers store much of the model's factual knowledge.",
        ],
        legend: [
          { role: 'weight', text: 'Wide blue matrices: the up and down projections.' },
          { role: 'act', text: 'Wide green blocks: the hidden activations (tokens are rows here).' },
        ],
      }
    case 'ffn_gate_up':
    case 'ffn_fc1':
      return {
        chapter: layerChapter,
        headline: 'Expand into a wide hidden layer',
        body: [
          `Every token vector is multiplied by ${stage.id.includes('gate') ? 'two matrices (gate and up)' : 'the first MLP matrix'}, going from ${fmt(H)} to ${fmt(I)} numbers. More room lets the model represent more combinations of features.`,
        ],
        legend: [
          { role: 'weight', text: 'Blue weight: highlighted column = hidden unit being computed.' },
          { role: 'act', text: 'Green hidden activations filling row by row (one row per token).' },
        ],
      }
    case 'ffn_activation':
      return {
        chapter: layerChapter,
        headline: 'Apply the non-linearity',
        body: [
          detected.isGated
            ? `The gate branch goes through ${detected.activation.toUpperCase()} and is multiplied element-wise with the up branch. This lets each hidden unit decide how much of itself to pass through.`
            : `${detected.activation.toUpperCase()} is applied to every hidden value. Without a non-linearity, stacking layers would collapse into one big linear map.`,
        ],
        legend: [{ role: 'act', text: 'The activated hidden block.' }],
      }
    case 'ffn_down':
    case 'ffn_fc2':
      return {
        chapter: layerChapter,
        headline: 'Compress back to the stream width',
        body: [`The wide hidden vector is multiplied by the down projection, back to ${fmt(H)} numbers per token, ready to be added to the residual stream.`],
        legend: [
          { role: 'weight', text: 'Blue down-projection matrix.' },
          { role: 'act', text: 'Green MLP output next to the residual stream.' },
        ],
      }
    case 'enc_ffn':
      return {
        chapter: 'Encoder Layer',
        headline: 'Encoder feed-forward MLP & residual update',
        body: [
          `Expands normalized encoder representations to FFN width ${fmt(spec.encoder_decoder?.encoder_intermediate_size ?? I)} and projects back into the encoder residual stream.`,
          'Repeating across all encoder layers refines the bidirectional memory H_enc queried later by decoder cross-attention.',
        ],
        legend: [
          { role: 'weight', text: 'Blue encoder FFN expansion & contraction projections.' },
          { role: 'act', text: 'Green refined encoder memory stream.' },
        ],
      }
    default:
      return null
  }
}
