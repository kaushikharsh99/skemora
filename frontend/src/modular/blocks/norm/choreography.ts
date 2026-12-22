import type { FlowStage } from '../../../engine/semantic/flowSimulation'
import type {
  BlockFlowContext,
  BlockFlowStageInput,
  BlockNarrationContext,
  BlockStageNarration,
} from '../types'
import type { NormDetectedSpec } from './detect'

export function buildNormStage(
  detected: NormDetectedSpec,
  which: 'norm_1' | 'post_attn_norm' | 'residual_1' | 'norm_2' | 'post_ffn_norm' | 'residual_2' | 'final_norm',
  ctx: BlockFlowContext & { isMoe?: boolean },
): FlowStage {
  const { spec, layerIdx: L, resolveIds, attnNodeId, ffnNodeId } = ctx
  const H = detected.hiddenSize
  const S = ctx.seqLen ?? ctx.tokens?.length ?? 4
  const normName = detected.normLabelBase
  const norm1Id = `layer_${L}_norm1`
  const postAttnNormId = `layer_${L}_post_attn_norm`
  const res1Id = `layer_${L}_res1`
  const norm2Id = `layer_${L}_norm2`
  const postFfnNormId = `layer_${L}_post_ffn_norm`
  const res2Id = `layer_${L}_res2`

  switch (which) {
    case 'norm_1':
      return detected.deltaStreams
        ? {
            id: 'norm_1',
            title: 'Attention hyper-connection',
            subtitle: `Mix ${detected.deltaStreams} residual streams`,
            formula: 'X = mix(residual streams)',
            role: 'aggregate',
            animationKind: 'norm',
            targetNodeIds: resolveIds([norm1Id]),
            edgeFlowFromIds: spec.norm_mode === 'post' ? resolveIds([attnNodeId]) : ctx.incomingIds,
            edgeFlowToIds: spec.norm_mode === 'post' ? resolveIds([res1Id]) : resolveIds([attnNodeId]),
            tensorShape: `[1, ${S}, ${H}]`,
            minPreset: 1,
          }
        : {
            id: 'norm_1',
            title: spec.norm_mode === 'post' ? `Post-Attn ${normName} (L=${L})` : `${normName} 1 (L=${L})`,
            subtitle: spec.norm_mode === 'post' ? `Normalizes attention output [${H}]` : `Normalizes residual stream [${H}]`,
            formula: spec.norm_type === 'layernorm' ? 'LN_1(x) = (x - mu)/sigma * gamma + beta' : 'RMSNorm(x) = x / sqrt(mean(x^2)+eps) * gamma',
            role: 'aggregate',
            animationKind: 'norm',
            targetNodeIds: resolveIds([norm1Id]),
            edgeFlowFromIds: spec.norm_mode === 'post' ? resolveIds([attnNodeId]) : ctx.incomingIds,
            edgeFlowToIds: spec.norm_mode === 'post' ? resolveIds([res1Id]) : resolveIds([attnNodeId]),
            tensorShape: `[1, ${S}, ${H}]`,
            minPreset: 1,
          }
    case 'post_attn_norm':
      return {
        id: 'post_attn_norm',
        title: `Post-Attn ${normName} (L=${L})`,
        subtitle: `Sandwich norm before residual add [${H}]`,
        formula: 'RMSNorm_post_attn(O)',
        role: 'aggregate',
        animationKind: 'norm',
        targetNodeIds: resolveIds([postAttnNormId]),
        edgeFlowFromIds: resolveIds([attnNodeId]),
        edgeFlowToIds: resolveIds([res1Id]),
        tensorShape: `[1, ${S}, ${H}]`,
        minPreset: 2,
      }
    case 'residual_1':
      return {
        id: 'residual_1',
        title: 'Residual Add 1',
        subtitle: `Adds attention output to residual stream [1, ${S}, ${H}]`,
        formula: 'x_mid = x + Attn_out',
        role: 'activation',
        animationKind: 'residual',
        targetNodeIds: resolveIds([res1Id]),
        edgeFlowFromIds: resolveIds([postAttnNormId, norm1Id, attnNodeId]),
        edgeFlowToIds: resolveIds([norm2Id, ffnNodeId]),
        tensorShape: `[1, ${S}, ${H}]`,
        minPreset: 1,
      }
    case 'norm_2':
      return {
        id: 'norm_2',
        title: detected.deltaStreams
          ? 'MLP hyper-connection'
          : spec.norm_mode === 'post'
            ? `Post-FFN ${normName} (L=${L})`
            : `${normName} 2 (L=${L})`,
        subtitle: detected.deltaStreams
          ? `Mix ${detected.deltaStreams} residual streams`
          : spec.norm_mode === 'post'
            ? `Normalizes FFN output [${H}]`
            : `Normalizes activations before ${ctx.isMoe ? 'MoE' : 'FFN'} [${H}]`,
        formula: detected.deltaStreams
          ? 'X = mix(residual streams)'
          : spec.norm_mode === 'post'
            ? 'RMSNorm_2(FFN(x_mid))'
            : spec.norm_type === 'layernorm'
              ? 'LN_2(x_mid)'
              : 'RMSNorm_2(x_mid)',
        role: 'aggregate',
        animationKind: 'norm',
        targetNodeIds: resolveIds([norm2Id]),
        edgeFlowFromIds: spec.norm_mode === 'post' ? resolveIds([ffnNodeId]) : resolveIds([res1Id]),
        edgeFlowToIds: spec.norm_mode === 'post' ? resolveIds([res2Id]) : resolveIds([ffnNodeId]),
        tensorShape: `[1, ${S}, ${H}]`,
        minPreset: 1,
      }
    case 'post_ffn_norm':
      return {
        id: 'post_ffn_norm',
        title: `Post-FFN ${normName} (L=${L})`,
        subtitle: `Sandwich norm before residual add [${H}]`,
        formula: 'RMSNorm_post_ffn(y_ffn)',
        role: 'aggregate',
        animationKind: 'norm',
        targetNodeIds: resolveIds([postFfnNormId]),
        edgeFlowFromIds: resolveIds([ffnNodeId]),
        edgeFlowToIds: resolveIds([res2Id]),
        tensorShape: `[1, ${S}, ${H}]`,
        minPreset: 2,
      }
    case 'residual_2':
      return {
        id: 'residual_2',
        title: 'Residual Add 2',
        subtitle: `Completes transformer block ${L + 1}/${spec.num_layers} [1, ${S}, ${H}]`,
        formula: 'x_out = x_mid + FFN_out',
        role: 'activation',
        animationKind: 'residual',
        targetNodeIds: resolveIds([res2Id]),
        edgeFlowFromIds: resolveIds([postFfnNormId, norm2Id, ffnNodeId]),
        edgeFlowToIds: resolveIds(['final_norm']),
        tensorShape: `[1, ${S}, ${H}]`,
        minPreset: 1,
      }
    case 'final_norm':
      return {
        id: 'final_norm',
        title: `Final ${normName}`,
        subtitle: ctx.isEncoder
          ? `Normalizes final encoder output after ${spec.num_layers} layers [${H}]`
          : `Normalizes final layer output after ${spec.num_layers} layers [${H}]`,
        formula: spec.norm_type === 'layernorm' ? 'LN_final(X_L)' : 'RMSNorm_final(X_L)',
        role: 'aggregate',
        animationKind: 'norm',
        targetNodeIds: resolveIds(['final_norm']),
        edgeFlowFromIds: resolveIds([res2Id]),
        edgeFlowToIds: resolveIds(['lm_head']),
        tensorShape: `[1, ${S}, ${H}]`,
        minPreset: 1,
      }
  }
}

export function narrateNormStage(
  detected: NormDetectedSpec,
  stage: BlockFlowStageInput,
  ctx: BlockNarrationContext,
): BlockStageNarration | null {
  if (stage.id.startsWith('vision')) return null
  const { spec } = ctx
  const L = spec.num_layers
  const layerChapter = `Layer ${ctx.layer} of ${L}`

  if (detected.deltaStreams && (stage.id === 'norm_1' || stage.id === 'norm_2')) {
    return {
      chapter: layerChapter,
      headline: stage.title,
      body: [
        `This branch mixes ${detected.deltaStreams} residual streams before scaling activations and gating outputs back into the multi-stream highway.`,
        'Keeping per-stream RMSNorm scales prevents magnitude drift across the parallel token-mixing and FFN branches.',
      ],
      legend: [{ role: 'agg', text: 'Hyper-connection norm weights fuse streams before mixing.' }],
    }
  }

  switch (stage.id) {
    case 'norm_1':
    case 'norm_2': {
      if (detected.normMode === 'post') {
        return {
          chapter: layerChapter,
          headline: stage.id === 'norm_1' ? 'Normalize the attention output' : 'Normalize the MLP output',
          body: ['Rescale each token vector before adding this branch back to the residual stream. The skip connection carries the original input unchanged.'],
          legend: [{ role: 'agg', text: 'Amber block showing the normalized branch output.' }],
        }
      }
      const which = stage.id.endsWith('2') ? 'MLP' : 'attention'
      return {
        chapter: layerChapter,
        headline: `Normalize before ${which}`,
        body: [
          `Each token column is rescaled to a standard size (${detected.normType === 'layernorm' ? 'subtract the mean, divide by the standard deviation' : 'divide by its root-mean-square'}) and multiplied by a learned gain.`,
          'This keeps the numbers in a healthy range no matter how much earlier layers have added to the stream. It works on each token independently.',
        ],
        legend: [
          { role: 'agg', text: 'Thin amber strip: the per-token statistics.' },
          { role: 'act', text: 'Cyan normalized copy, branching off the residual stream to the left.' },
        ],
      }
    }
    case 'post_attn_norm':
    case 'post_ffn_norm':
      return {
        chapter: layerChapter,
        headline: 'Extra normalization',
        body: ['This model also normalizes the sub-layer output before adding it back to the stream ("sandwich" norm).'],
        legend: [{ role: 'act', text: 'The sub-layer output being rescaled.' }],
      }
    case 'residual_1':
    case 'residual_2':
      return {
        chapter: layerChapter,
        headline: 'Add back onto the residual stream',
        body: [
          `The ${stage.id.endsWith('1') ? 'attention' : 'MLP'} output is added element by element to the residual stream (x = x + f(x)). Nothing is overwritten; each sub-layer only adds a correction.`,
          'This skip connection is what lets very deep stacks of layers train well: the original signal always has a direct path down.',
        ],
        legend: [{ role: 'act', text: 'The center column (the residual stream) receiving the arrow from the left.' }],
      }
    case 'final_norm':
      return {
        chapter: 'Output',
        headline: `After all ${L} layers: final normalization`,
        body: ['The residual stream has passed through every layer. It is normalized one last time before being turned into predictions.'],
        legend: [{ role: 'act', text: 'Final normalized stream.' }],
      }
    default:
      return null
  }
}
