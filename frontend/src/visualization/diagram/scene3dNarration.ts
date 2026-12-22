import { isLayerMoe, type ArchSpec } from '../../engine/spec'
import type { FlowStage, VisionPatchGrid } from '../../engine/semantic/flowSimulation'
import type { AtlasRole } from './scene3dModels'
import { runBlockNarration } from '../../modular/blocks'

export interface StageNarration {
  chapter: string
  headline: string
  body: string[]
  legend: Array<{ role: AtlasRole; text: string }>
  analogy?: string
}

interface NarrationCtx {
  spec: ArchSpec
  tokens: string[]
  grid: VisionPatchGrid | null
  layer: number
  visionLayer: number
  /** Full decoder sequence length (VLMs include image tokens). */
  seqLen?: number
}

const n = (v: number | null | undefined) => (typeof v === 'number' && Number.isFinite(v) ? v.toLocaleString('en-US') : '?')

/**
 * Plain-English, model-specific explanation for one walkthrough stage. Numbers come from the parsed
 * config only; nothing here invents weights or probabilities.
 */
export function narrateStage(stage: FlowStage, ctx: NarrationCtx): StageNarration {
  const { spec } = ctx
  const H = spec.hidden_size
  const attn = spec.attention ?? null
  const nh = attn?.num_heads ?? 0
  const I = spec.intermediate_size
  const v = spec.vision

  if (stage.richMeta) {
    const matchedLine =
      spec.structural?.tensorCount && stage.richMeta.tensorPatterns?.length
        ? [`SafeTensors evidence lookup targets keys matching: ${stage.richMeta.tensorPatterns.slice(0, 4).join(', ')}.`]
        : []
    const customContext =
      spec.customArch && stage.richMeta.chapter === 'Input & Preprocessing'
        ? [
            `${spec.customArch.displayName}: ${spec.customArch.architectureSummary}`,
            ...(spec.customArch.liveExplanationFocus ? [spec.customArch.liveExplanationFocus] : []),
          ]
        : []
    return {
      chapter: spec.customArch ? `${spec.customArch.archKey} · ${stage.richMeta.chapter}` : stage.richMeta.chapter,
      headline: stage.richMeta.headline,
      body: [...customContext, ...stage.richMeta.body, ...matchedLine],
      legend: stage.richMeta.legend,
      analogy: stage.richMeta.analogy,
    }
  }

  if (stage.id.startsWith('branch_') && spec.side_branches?.length) {
    const br = spec.side_branches.find(b => `branch_${b.id}` === stage.id)
    if (br) {
      return {
        chapter: `Side Branch · ${br.badge ?? br.id}`,
        headline: br.label,
        body: [br.narration ?? br.sublabel ?? stage.subtitle],
        legend: [{ role: 'adapter', text: `Auxiliary branch anchored to ${br.attachTo}.` }],
      }
    }
  }

  const blockNarration = runBlockNarration(stage, ctx)
  if (blockNarration) {
    return blockNarration
  }

  if (spec.modality === 'structural' && spec.structural) {
    const compName = stage.title.toLowerCase()
    const roleHint = /vae/.test(compName)
      ? 'Compresses pixels/audio into compact continuous latents during encoding and upsamples denoised latents back to output space during decoding.'
      : /unet|transformer|dit/.test(compName)
        ? 'Iteratively predicts and removes structured noise (or rectified-flow velocity) conditioned on prompt embeddings and timestep t.'
        : /text_enc|clip|t5/.test(compName)
          ? 'Encodes prompt text tokens into dense contextual embeddings used as Cross-Attention Keys & Values.'
          : 'Discovered directly from verified SafeTensors checkpoint headers and grouped by parameter signature.'
    return {
      chapter: spec.structural.pipelineClass || 'Structural Hierarchy',
      headline: stage.title,
      body: [
        stage.subtitle,
        roleHint,
        `Verified across ${spec.structural.componentNames.length} top-level component${spec.structural.componentNames.length === 1 ? '' : 's'} (${n(spec.structural.tensorCount)} SafeTensors total).`,
      ],
      legend: [
        { role: 'weight', text: 'Cobalt Blue parameter tensors sized from verified checkpoint shapes.' },
        { role: 'act', text: 'Cyan highlighted stream passing tensors to the downstream stage.' },
      ],
    }
  }

  switch (stage.id) {
    case 'enc_input':
      return {
        chapter: 'Encoder Input',
        headline: `Embed source sequence into encoder stream (D=${n(spec.encoder_decoder?.encoder_hidden_size ?? H)})`,
        body: [
          `Source tokens (or merged vision/time-series patch embeddings) enter the bidirectional encoder stack with width ${n(spec.encoder_decoder?.encoder_hidden_size ?? H)}.`,
          'Unlike a causal decoder, encoder positions are processed in parallel with full bidirectional visibility.',
        ],
        legend: [
          { role: 'weight', text: 'Cobalt Blue encoder token/patch embedding projections.' },
          { role: 'act', text: 'Cyan encoder residual stream before bidirectional self-attention.' },
        ],
      }
    case 'enc_attention':
      return {
        chapter: `Encoder Layer`,
        headline: 'Bidirectional encoder self-attention',
        body: [
          `Every encoder position attends bidirectionally across the entire source sequence across ${n(spec.encoder_decoder?.encoder_heads ?? nh)} heads — no causal mask restricts future tokens.`,
          'This lets each source position incorporate left and right context simultaneously before writing cross-attention memory H_enc.',
        ],
        legend: [
          { role: 'weight', text: 'Cobalt Blue encoder Q/K/V projection matrices.' },
          { role: 'agg', text: 'Amber bidirectional attention matrix.' },
        ],
      }
    case 'enc_ffn':
      return {
        chapter: `Encoder Layer`,
        headline: 'Encoder feed-forward MLP & residual update',
        body: [
          `Expands normalized encoder representations to FFN width ${n(spec.encoder_decoder?.encoder_intermediate_size ?? I)} and projects back into the encoder residual stream.`,
          'Repeating across all encoder layers refines the bidirectional memory H_enc queried later by decoder cross-attention.',
        ],
        legend: [
          { role: 'weight', text: 'Cobalt Blue encoder FFN expansion & contraction projections.' },
          { role: 'act', text: 'Cyan refined encoder memory stream.' },
        ],
      }
    case 'cross_attention': {
      const ed = spec.encoder_decoder
      return {
        chapter: 'Cross-Attention',
        headline: 'Decoder attends to encoder memory',
        body: [
          `Each of the ${ed?.decoder_layers ?? spec.num_layers} decoder layers runs cross-attention where decoder hidden states form queries Q and the encoder output H_enc supplies keys K and values V.`,
          spec.vision
            ? `Because ${spec.name} merges vision embeddings into the encoder input, H_enc carries both visual and text context.`
            : 'Encoder K/V projections are computed once from the source sequence and reused at every autoregressive decoding step.',
        ],
        legend: [{ role: 'adapter', text: 'Signal Coral connector carrying encoder memory H_enc into decoder cross-attention.' }],
      }
    }
    case 'layer_stack_before':
    case 'layer_stack_after':
    case 'enc_layer_stack_before':
    case 'enc_layer_stack_after':
    case 'vision_layer_stack_before':
    case 'vision_layer_stack_after': {
      const isVision = stage.id.startsWith('vision')
      const isEnc = stage.id.startsWith('enc_')
      const [from, to] = stage.layerRange ?? [0, 0]
      const count = to - from + 1
      const word = isVision ? 'vision layer' : isEnc ? 'encoder layer' : spec.modality === 'encoder_decoder' ? 'decoder layer' : 'layer'
      const opened = isVision ? ctx.visionLayer : ctx.layer
      const facts: string[] = []
      if (!isVision && !isEnc) {
        const types = spec.layer_types ?? []
        if (types.length) {
          let sliding = 0
          let full = 0
          for (let l = from; l <= to; l++) {
            if (types[l] === 'sliding_attention') sliding += 1
            else if (types[l] === 'full_attention') full += 1
          }
          if (sliding && full) facts.push(`In this range, ${sliding} layers use sliding-window attention (window ${n(spec.attention?.sliding_window)}) and ${full} use full attention, following the config's layer_types.`)
        }
        if (spec.moe) {
          let moeCount = 0
          for (let l = from; l <= to; l++) if (isLayerMoe(spec, l)) moeCount += 1
          if (moeCount && moeCount < count) facts.push(`${moeCount} of these ${count} layers use the Mixture-of-Experts MLP; the rest use a dense MLP.`)
          else if (moeCount === count) facts.push(`Every one of them routes each token to ${spec.moe.experts_per_tok} of ${spec.moe.num_experts} experts.`)
        }
      } else {
        const fullIdx = v?.attention?.fullatt_block_indexes ?? []
        if (v?.attention?.attention_mode === 'windowed_plus_full' && fullIdx.length) {
          const inRange = fullIdx.filter(i => i >= from && i <= to)
          if (inRange.length) facts.push(`Layers ${inRange.join(', ')} use full attention over the whole image; the others attend inside local windows.`)
        }
      }
      return {
        chapter: isVision ? `Vision layers ${from}-${to}` : isEnc ? `Encoder layers ${from}-${to}` : spec.modality === 'encoder_decoder' ? `Decoder layers ${from}-${to}` : `Layers ${from}-${to}`,
        headline:
          stage.id.endsWith('before')
            ? `First, ${count} ${word}${count === 1 ? '' : 's'} before the one we opened`
            : `Repeat for the remaining ${count} ${word}${count === 1 ? '' : 's'}`,
        body: [
          `The residual stream connects these layers to ${word} ${opened}. Each layer uses its own weights.`,
          ...facts,
          'Watch the residual stream pass down the stack one layer at a time. Early layers tend to handle local patterns; later layers build more abstract features.',
        ],
        legend: [
          { role: 'act', text: 'Cyan residual stream filling layer by layer.' },
          { role: 'weight', text: 'Each layer\u2019s attention and MLP weights (condensed).' },
        ],
        analogy: 'Like an assembly line of identical stations: each station refines the same product a little more, using its own tools.',
      }
    }
    default:
      return {
        chapter: stage.role === 'vision' ? 'Vision' : 'Forward pass',
        headline: stage.title,
        body: [stage.subtitle],
        legend: [],
      }
  }
}
