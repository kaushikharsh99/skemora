import type { FlowPrediction, FlowStage } from '../../../engine/semantic/flowSimulation'
import type { ArchSpec } from '../../../engine/spec'
import type {
  BlockFlowContext,
  BlockFlowStageInput,
  BlockNarrationContext,
  BlockStageNarration,
} from '../types'
import type { IoDetectedSpec } from './detect'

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

export function buildTextPredictions(prompt: string, spec: ArchSpec): FlowPrediction[] {
  const lower = prompt.trim().toLowerCase()
  if (lower.includes('france') && (lower.endsWith('is') || lower.endsWith('is:'))) {
    return [
      { label: 'Paris', prob: 0.74 },
      { label: 'a', prob: 0.11 },
      { label: 'known', prob: 0.06 },
      { label: 'located', prob: 0.05 },
      { label: 'the', prob: 0.04 },
    ]
  }
  if (lower.includes('def ') || lower.includes('function')) {
    return [
      { label: 'return', prob: 0.42 },
      { label: '(', prob: 0.24 },
      { label: 'const', prob: 0.14 },
      { label: 'if', prob: 0.11 },
      { label: 'x', prob: 0.09 },
    ]
  }
  if (spec.modality === 'vlm') {
    return [
      { label: 'The', prob: 0.36 },
      { label: 'image', prob: 0.27 },
      { label: 'shows', prob: 0.18 },
      { label: 'a', prob: 0.12 },
      { label: 'scene', prob: 0.07 },
    ]
  }
  const seed = fnv1a32(`${spec.name}:${prompt}`)
  const baseWords = ['the', 'a', 'of', 'in', 'to', 'and', 'is', 'that', 'for', 'with']
  const picked: FlowPrediction[] = []
  const probs = [0.44, 0.23, 0.15, 0.1, 0.08]
  for (let i = 0; i < 5; i++) {
    const w = baseWords[(seed + i * 7) % baseWords.length]
    if (!picked.some(p => p.label === w)) {
      picked.push({ label: w, prob: probs[i] })
    }
  }
  return picked.length ? picked : [{ label: 'the', prob: 0.5 }, { label: 'a', prob: 0.3 }]
}

export function buildIoOutputHeadStages(detected: IoDetectedSpec, ctx: BlockFlowContext): FlowStage[] {
  const { spec, isEncoder, resolveIds } = ctx
  const H = detected.hiddenSize
  const S = ctx.seqLen ?? ctx.tokens?.length ?? 4
  const vocabLabel = detected.vocabSize != null ? detected.vocabSize.toLocaleString() : 'vocab'
  const vocabShape = detected.vocabSize != null ? String(detected.vocabSize) : 'V'
  const res2Id = `layer_${ctx.layerIdx}_res2`
  const prompt = ctx.prompt ?? ''

  if (isEncoder && detected.encoderHeadType !== 'masked_lm') {
    const nl = detected.numLabels ?? 2
    return [
      {
        id: 'lm_head',
        title: detected.encoderHeadType === 'classifier' ? 'Classifier / Reranker Head' : 'Sequence Pooling ([CLS] / Mean)',
        subtitle:
          detected.encoderHeadType === 'classifier'
            ? `Projects pooled vector ${H} -> ${nl} score${nl === 1 ? '' : 's'}`
            : `Produces contextualized token & pooled sentence embeddings [${H}]`,
        formula: detected.encoderHeadType === 'classifier' ? 'y = W_cls · tanh(W_pool · h_[CLS])' : 'z = Pool(H_final) ∈ R^H',
        role: detected.encoderHeadType === 'classifier' ? 'weights' : 'output',
        animationKind: 'logits',
        targetNodeIds: resolveIds(['lm_head']),
        edgeFlowFromIds: resolveIds(['final_norm', res2Id]),
        edgeFlowToIds: [],
        tensorShape: detected.encoderHeadType === 'classifier' ? `[1, ${nl}]` : `[1, ${S}, ${H}]`,
        minPreset: 1,
      },
    ]
  }

  return [
    {
      id: 'lm_head',
      title: isEncoder
        ? detected.tiedEmbeddings
          ? 'Masked LM Head (Tied)'
          : 'Masked LM Head'
        : detected.tiedEmbeddings
          ? 'LM Head (Tied to Embed)'
          : 'LM Head Unembedding',
      subtitle: `Projects ${H} -> ${vocabLabel} vocabulary logits`,
      formula: 'logits = h_final · W_lm_head^T',
      role: 'weights',
      animationKind: 'logits',
      targetNodeIds: resolveIds(['lm_head']),
      edgeFlowFromIds: resolveIds(['final_norm', res2Id]),
      edgeFlowToIds: resolveIds(['lm_head']),
      tensorShape: `[1, ${S}, ${vocabShape}]`,
      minPreset: 1,
    },
    {
      id: 'output_logits',
      title: isEncoder ? 'Masked Token Probabilities' : 'Next-Token Probabilities',
      subtitle: isEncoder ? `Softmax over masked positions [1, ${vocabLabel}]` : `Softmax over last-position logits [1, ${vocabLabel}]`,
      formula: isEncoder ? 'P(x_mask | context) = Softmax(logits[mask])' : 'P(x_{t+1} | x_{<=t}) = Softmax(logits[-1])',
      role: 'output',
      animationKind: 'logits',
      targetNodeIds: resolveIds(['lm_head']),
      edgeFlowFromIds: resolveIds(['lm_head']),
      edgeFlowToIds: [],
      tensorShape: `[1, ${vocabShape}]`,
      topPredictions: buildTextPredictions(prompt, spec),
      minPreset: 1,
    },
  ]
}

export function narrateIoStage(
  detected: IoDetectedSpec,
  stage: BlockFlowStageInput,
  ctx: BlockNarrationContext,
): BlockStageNarration | null {
  const { spec } = ctx
  const H = detected.hiddenSize
  const V = detected.vocabSize
  const T = Math.max(1, ctx.tokens.length)
  const S = Math.max(T, ctx.seqLen ?? T)
  const imgTok = ctx.grid || spec.modality === 'vlm' ? Math.max(0, S - T) : 0
  const quoted = ctx.tokens.map(t => `"${t}"`).join(' ')
  const layerChapter = `Layer ${ctx.layer} of ${spec.num_layers}`

  switch (stage.id) {
    case 'ngram_table':
    case 'ple_update':
      return {
        chapter: layerChapter,
        headline: stage.title,
        body: [
          stage.subtitle,
          stage.id === 'ngram_table'
            ? 'Each order hashes recent token IDs into separate prime-sized buckets. The retrieved rows are concatenated. Shards partition one logical table.'
            : 'Each normalized residual stream scores a projected key. A signed square root and sigmoid turn that score into a gate for the shared value. A dilated convolution adds local context before the stream mixer.',
        ],
        legend: [],
      }
    case 'input_tokens':
      return {
        chapter: 'Input',
        headline: 'Text is split into tokens',
        body: [
          `The prompt is cut into ${T} pieces: ${quoted}. Models never see letters directly; they see a sequence of these tokens.`,
          'From here on, every tensor in the 3D view has one column per token, so you can follow each word down the model.',
        ],
        legend: [{ role: 'io', text: 'The tile row at the top: one tile per token, with its vocabulary ID underneath.' }],
      }
    case 'tokenizer':
      return {
        chapter: 'Input',
        headline: 'Each token becomes an integer',
        body: [
          `The tokenizer looks every piece up in a fixed vocabulary of ${fmt(V)} entries and replaces it with that entry's index.`,
          'These IDs are the only integers in the whole model. Everything after this is floating-point math.',
        ],
        legend: [{ role: 'io', text: 'The thin "Token IDs" strip: one cell per token.' }],
      }
    case 'embed_tokens':
      return {
        chapter: 'Embedding',
        headline: `Look up a ${fmt(H)}-number vector for every token`,
        body: [
          `The embedding table W_E has one learned row of ${fmt(H)} numbers for each of the ${fmt(V)} vocabulary entries. For each token, the model simply copies the row at its ID.`,
          imgTok > 0
            ? `Result: a ${S} x ${fmt(H)} matrix: ${imgTok} columns are image tokens from the projector, ${T} are text tokens. This is the start of the residual stream, the "conveyor belt" every later layer reads from and adds to.`
            : `Result: a ${T} x ${fmt(H)} matrix, one column per token. This is the start of the residual stream, the main "conveyor belt" that every later layer reads from and adds to.`,
          spec.rope_layers?.includes(false)
            ? 'Only some layers rotate queries and keys. NoPE layers skip this rotation.'
            : detected.positional === 'rope'
              ? 'Position is not added here; this model encodes position later by rotating queries and keys (RoPE).'
              : detected.positional === 'learned'
                ? 'A learned position vector is added to each column so the model knows the token order.'
                : 'Position information is handled inside attention.',
        ],
        legend: [
          { role: 'weight', text: 'Blue W_E: the big learned lookup table (highlighted column = the row being copied).' },
          { role: 'act', text: 'Green X0: the embeddings, filling in one token column at a time.' },
        ],
        analogy: 'Like a dictionary where every word maps to a long list of numbers describing its meaning.',
      }
    case 'enc_input':
      return {
        chapter: 'Encoder Input',
        headline: `Embed source sequence into encoder stream (D=${fmt(spec.encoder_decoder?.encoder_hidden_size ?? H)})`,
        body: [
          `Source tokens (or merged vision/time-series patch embeddings) enter the bidirectional encoder stack with width ${fmt(spec.encoder_decoder?.encoder_hidden_size ?? H)}.`,
          'Unlike a causal decoder, encoder positions are processed in parallel with full bidirectional visibility.',
        ],
        legend: [
          { role: 'weight', text: 'Blue encoder token/patch embedding projections.' },
          { role: 'act', text: 'Green encoder residual stream before bidirectional self-attention.' },
        ],
      }
    case 'lm_head': {
      const softcap = detected.finalLogitSoftcapping
      if (spec.modality === 'encoder_only' && detected.encoderHeadType !== 'masked_lm') {
        const isCls = detected.encoderHeadType === 'classifier'
        const nl = detected.numLabels ?? 2
        return {
          chapter: 'Output',
          headline: isCls ? 'Score the sequence or pair' : 'Pool contextual embeddings',
          body: [
            isCls
              ? `Pools the [CLS] representation into a ${nl}-score linear classification or reranking head.`
              : `Combines contextualized token vectors into a dense ${fmt(H)}-dimensional sequence embedding for retrieval or similarity.`,
          ],
          legend: [
            { role: 'weight', text: isCls ? 'Classifier projection matrix.' : 'Pooling projection weights.' },
            { role: 'act', text: isCls ? 'Classification / relevance scores.' : 'Contextualized sequence embedding.' },
            ...(softcap ? [{ role: 'act' as const, text: `final_logit_softcapping=${softcap}` }] : []),
          ],
          analogy: 'Uses a dedicated sequence-level projection head on top of the pooled encoder representation.',
        }
      }
      return {
        chapter: 'Output',
        headline: spec.modality === 'encoder_only' ? 'Predict masked tokens' : 'Score every word in the vocabulary',
        body: [
          spec.modality === 'encoder_only'
            ? `Each masked position vector is compared with all ${fmt(V)} vocabulary vectors to score candidate fill-in tokens.`
            : `Each final token vector is compared (dot product) with all ${fmt(V)} vocabulary vectors. The result is one score ("logit") per possible next token.`,
          detected.tiedEmbeddings
            ? 'This model reuses the embedding table for this step (tied weights).'
            : 'This model has a separate un-embedding matrix.',
        ],
        legend: [
          { role: 'weight', text: 'Huge blue LM-head matrix (one column per vocabulary entry).' },
          { role: 'act', text: 'Green logits (tokens are rows).' },
          ...(softcap ? [{ role: 'act' as const, text: `final_logit_softcapping=${softcap}` }] : []),
        ],
        analogy: detected.tiedEmbeddings
          ? 'Output projection shares weights (weight-tying) directly with the input token embedding table.'
          : 'Untied output projection uses dedicated learned weights separate from input embeddings.',
      }
    }
    case 'output_logits': {
      const softcap = detected.finalLogitSoftcapping
      if (spec.modality === 'encoder_only') {
        return {
          chapter: 'Output',
          headline: 'Pick masked token candidates',
          body: [
            'Softmax turns each masked position row into probabilities across the vocabulary.',
            'Probabilities shown here are illustrative because no weights are loaded in the browser.',
          ],
          legend: [
            { role: 'agg', text: 'Amber probability matrix.' },
            { role: 'io', text: 'Top candidate tokens.' },
            ...(softcap ? [{ role: 'act' as const, text: `final_logit_softcapping=${softcap} (tanh-bounded output logits)` }] : []),
          ],
        }
      }
      return {
        chapter: 'Output',
        headline: 'Pick the next token',
        body: [
          'Softmax turns the last row of logits into probabilities. The most likely token is appended to the prompt, and the whole forward pass runs again to produce the next one.',
          'Probabilities shown here are illustrative because no weights are loaded in the browser.',
        ],
        legend: [
          { role: 'agg', text: 'Amber probability matrix.' },
          { role: 'io', text: 'Prediction card with the top candidates.' },
          ...(softcap ? [{ role: 'act' as const, text: `final_logit_softcapping=${softcap} (tanh-bounded output logits)` }] : []),
        ],
      }
    }
    default:
      return null
  }
}
