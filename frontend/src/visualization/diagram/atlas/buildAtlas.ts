import * as THREE from 'three'
import type { ArchSpec } from '../../../engine/spec'
import { buildVisionPatches, type VisionPatchGrid } from '../../../engine/semantic/flowSimulation'
import { compileBlockGraphFromSpec, findBlockTower, findPrimaryTextTower } from '../../../modular/graph'
import { AtlasBuilder, GAP_X, GAP_Y, featLen, fmtNum, seqLen, type AtlasBlock, type AtlasLayout, type AtlasOptions, type AtlasSection, type ColumnState } from './core'
import { textLayerCfg, visionLayerCfg } from './layerConfig'
import { buildLayerStack } from './layer'
import { resolveProjector, resolveVision } from './plugins'
import { appendAtlasSideBranches, buildEncoderMemoryOutput, buildTextInput, buildTextOutput } from './sections'
import { buildStructuralAtlas } from './structuralAtlas'
import { buildComposableAtlas } from './composableAtlas'
import './builtins'

/* ------------------------------------------------------------------------------------------------
 * Entry point: vision column (if any) -> projector -> text column, each a stack of plugin-built layers.
 * ---------------------------------------------------------------------------------------------- */

function shiftBlocks(b: AtlasBuilder, fromBlock: number, fromArrow: number, fromText: number, fromStream: number, dx: number, dy: number) {
  for (let i = fromBlock; i < b.blocks.length; i++) {
    b.blocks[i].x += dx
    b.blocks[i].y += dy
  }
  for (let i = fromArrow; i < b.arrows.length; i++) {
    const a = b.arrows[i]
    a.from = [a.from[0] + dx, a.from[1] + dy]
    a.to = [a.to[0] + dx, a.to[1] + dy]
  }
  for (let i = fromText; i < b.texts.length; i++) {
    b.texts[i].x += dx
    b.texts[i].y += dy
  }
  for (let i = fromStream; i < b.streams.length; i++) {
    b.streams[i].x += dx
    b.streams[i].top += dy
    b.streams[i].bottom += dy
  }
}

function blocksMinX(b: AtlasBuilder, from: number, to: number): number {
  let m = Infinity
  for (let i = from; i < to; i++) m = Math.min(m, b.blocks[i].x - b.blocks[i].dx / 2)
  return m
}

function blocksMaxX(b: AtlasBuilder, from: number, to: number): number {
  let m = -Infinity
  for (let i = from; i < to; i++) m = Math.max(m, b.blocks[i].x + b.blocks[i].dx / 2)
  return m
}

export function buildModelAtlas(spec: ArchSpec, opts: AtlasOptions): AtlasLayout {
  const graph =
    opts.blockGraph ??
    compileBlockGraphFromSpec(spec, {
      selectedLayer: opts.selectedLayer,
      selectedVisionLayer: opts.selectedVisionLayer,
    })
  if (graph.isStructural && spec.structural) {
    return buildStructuralAtlas(spec, opts)
  }
  if (spec.subfamilyGraph) {
    return buildComposableAtlas(spec, opts)
  }
  const encoderTower = findBlockTower(graph, 'encoder')
  const decoderTower = findBlockTower(graph, 'decoder')
  const primaryTextTower = findPrimaryTextTower(graph)
  const b = new AtlasBuilder()
  const tokens = opts.tokens.length > 0 ? opts.tokens : [{ text: '<s>', tokenId: 1 }]
  const detailed = opts.preset >= 2
  const heroIds: string[] = []

  const hasVision = graph.hasVision && Boolean(spec.vision)
  let projOut: AtlasBlock | null = null
  let encOut: AtlasBlock | null = null
  let imageTokens = 0
  let columnLabels: string[] = tokens.map(t => t.text)
  let columnTokenIds: number[] = tokens.map(t => t.tokenId)

  if (hasVision && spec.vision) {
    const grid: VisionPatchGrid = opts.grid ?? buildVisionPatches(spec)
    const Tv = Math.max(1, grid.numPatches + (grid.hasCls ? 1 : 0) + (grid.numRegisters || 0))
    const st: ColumnState = { b, WT: seqLen(Tv), tokenLabels: [], stream: 'vision' }
    const visionPlugin = resolveVision(spec)
    const vinStart = b.blocks.length
    const vin = visionPlugin.buildInput(st, spec, grid, Tv, 0)
    b.section('vision_input', 'Image -> patches', `${grid.rows}x${grid.cols} patches -> ${Tv} x ${fmtNum(spec.vision.hidden_size)}`, b.blocks.slice(vinStart).map(x => x.id), '#6337b3')
    heroIds.push('image', 'w_patch', 'v_resid0')
    const vCfgFor = (l: number) => visionLayerCfg(spec, Tv, opts, l)!
    const nL = Math.max(1, spec.vision.num_layers)
    const sel = Math.max(0, Math.min(nL - 1, opts.selectedVisionLayer))
    const stack = buildLayerStack(st, nL, sel, vin.bottom - GAP_Y, vin.res0, detailed, vCfgFor, 'vision_global_encoder')
    if (spec.modality === 'vision') heroIds.push(...stack.openedIds.slice(0, 18))
    const voutStart = b.blocks.length
    const vout = visionPlugin.buildOutput(st, spec, Tv, stack.bottom - 1, stack.residOut, opts.visionPredictions ?? [])
    const voutSub =
      spec.modality !== 'vision'
        ? 'post-norm features'
        : spec.vision.head_type === 'map_head'
          ? 'post-norm + MAP attention pool'
          : spec.vision.head_type === 'projection'
            ? 'post-norm + projection'
            : spec.vision.head_type === 'pooler'
              ? 'post-norm + [CLS] pooler'
              : spec.vision.head_type === 'classifier'
                ? 'post-norm + classifier'
                : 'post-norm features'
    b.section('vision_output', 'Vision output', voutSub, b.blocks.slice(voutStart).map(x => x.id), '#6337b3')
    if (spec.modality === 'vlm' && spec.projector && spec.fusion?.strategy !== 'cross_attention') {
      imageTokens = Math.max(1, grid.mergedTokens || 1)
    }
    if (spec.projector) {
      const pjStart = b.blocks.length
      const pj = resolveProjector(spec).build(st, spec, grid, Tv, vout.bottom - GAP_Y, vout.post)
      b.section('projector', 'Projector', 'image features -> text space', b.blocks.slice(pjStart).map(x => x.id), '#a22e66')
      projOut = pj.out
    }
  }

  if (graph.isEncoderDecoder && encoderTower) {
    const Te = tokens.length
    const stEnc: ColumnState = { b, WT: seqLen(Te), tokenLabels: columnLabels, stream: 'text', sectionPrefix: 'enc', word: 'Encoder layer' }
    const startEncBlock = b.blocks.length
    const startEncArrow = b.arrows.length
    const startEncText = b.texts.length
    const startEncStream = b.streams.length
    const einStart = b.blocks.length
    const ein = buildTextInput(stEnc, spec, tokens, tokens.map(() => 1), Te, 0, 0, 'enc_')
    const encHidden = encoderTower.config?.hiddenSize ?? spec.hidden_size
    b.section('enc_input', 'Encoder input', `${Te} source tokens · ${Te} × ${fmtNum(encHidden)}`, b.blocks.slice(einStart).map(x => x.id), '#0f766e')
    const encNL = Math.max(1, encoderTower.layerCount)
    const encSel = encoderTower.config?.selectedLayer ?? opts.selectedLayer
    const encCfgFor = (l: number) => textLayerCfg(spec, Te, l, opts, 0, encoderTower)
    const encStack = buildLayerStack(stEnc, encNL, encSel, ein.bottom - GAP_Y, ein.res0, detailed, encCfgFor, null)
    const eoutStart = b.blocks.length
    const eout = buildEncoderMemoryOutput(stEnc, spec, Te, encStack.bottom - 1, encStack.residOut)
    b.section('enc_output', 'Encoder memory', `K_enc, V_enc -> cross-attention`, b.blocks.slice(eoutStart).map(x => x.id), '#0f766e')
    encOut = eout.out
    // Bind seq2seq encoder flow stages ('enc_input', 'enc_attention', 'enc_ffn') directly to the encoder tower blocks
    if (b.flows.has('enc_embed_tokens')) {
      const f = b.flows.get('enc_embed_tokens')!
      b.flow('enc_input', f.kind, f.pairs, f.focus)
    } else {
      b.flow('enc_input', 'lookup', [{ dst: ein.res0.id, a: ein.res0.id }], [ein.res0.id])
    }
    const encAttnBlocks = b.blocks.slice(einStart, eoutStart).filter(x => x.id.startsWith('eL') && (x.id.includes('_scores') || x.id.includes('_softmax') || x.id.includes('_q')))
    const encFfnBlocks = b.blocks.slice(einStart, eoutStart).filter(x => x.id.startsWith('eL') && (x.id.includes('_fc') || x.id.includes('_gate') || x.id.includes('_up') || x.id.includes('_res2')))
    b.flow('enc_attention', 'attn', [{ dst: (encAttnBlocks[0] ?? encStack.residOut).id, a: ein.res0.id }], encAttnBlocks.length ? encAttnBlocks.map(x => x.id) : [ein.res0.id, encStack.residOut.id])
    b.flow('enc_ffn', 'matmul', [{ dst: eout.out.id, a: (encFfnBlocks[0] ?? encStack.residOut).id }], encFfnBlocks.length ? [...encFfnBlocks.map(x => x.id), eout.out.id] : [encStack.residOut.id, eout.out.id])
    if (hasVision && startEncBlock > 0) {
      const prevMaxX = blocksMaxX(b, 0, startEncBlock)
      const curMinX = blocksMinX(b, startEncBlock, b.blocks.length)
      const dx = prevMaxX - curMinX + 34
      const dy = (projOut?.y ?? 0) - ein.res0.y
      shiftBlocks(b, startEncBlock, startEncArrow, startEncText, startEncStream, dx, dy)
      if (projOut) {
        b.arrow('a_proj_enc', [projOut.x + projOut.dx / 2 + 0.3, projOut.y], [ein.res0.x - ein.res0.dx / 2 - 2, ein.res0.y], '#c24a84', ['projector_merger', 'mm_fusion'], 1.4)
      }
    }
  }

  if (spec.modality !== 'vision') {
    const T = imageTokens + tokens.length
    const tiles = imageTokens > 0 ? [{ text: `<image> x${imageTokens}`, tokenId: spec.fusion?.image_token_index ?? 0 }, ...tokens] : tokens
    const spans = imageTokens > 0 ? [imageTokens, ...tokens.map(() => 1)] : tokens.map(() => 1)
    if (imageTokens > 0) {
      columnLabels = [...Array.from({ length: imageTokens }, (_, i) => `image ${i}`), ...tokens.map(t => t.text)]
      columnTokenIds = [...Array.from({ length: imageTokens }, () => spec.fusion?.image_token_index ?? 0), ...tokens.map(t => t.tokenId)]
    }
    const st: ColumnState = { b, WT: seqLen(T), tokenLabels: columnLabels, stream: 'text' }
    const startBlock = b.blocks.length
    const startArrow = b.arrows.length
    const startText = b.texts.length
    const startStream = b.streams.length
    const tinStart = b.blocks.length
    const tin = buildTextInput(st, spec, tiles, spans, T, 0, imageTokens)
    b.section('text_input', 'Token embedding', `${T} tokens · ${T} × ${fmtNum(spec.hidden_size)}`, b.blocks.slice(tinStart).map(x => x.id), '#17714f')
    heroIds.push('tokens_row', 'token_ids', 'w_embed', 'resid0')
    const nL = Math.max(1, decoderTower?.layerCount ?? spec.num_layers)
    const sel = Math.max(0, Math.min(nL - 1, opts.selectedLayer))
    const cfgFor = (l: number) => textLayerCfg(spec, T, l, opts, imageTokens, primaryTextTower ?? undefined)
    const stack = buildLayerStack(st, nL, sel, tin.bottom - GAP_Y, tin.res0, detailed, cfgFor, null)
    if (spec.modality !== 'vlm') heroIds.push(...stack.openedIds.slice(0, 18))
    const toutStart = b.blocks.length
    buildTextOutput(st, spec, T, stack.bottom - 1, stack.residOut, opts.predictions ?? [])
    const textOutSub =
      spec.modality !== 'encoder_only'
        ? spec.encoder_decoder?.chronos
          ? `quantile forecast output`
          : `${fmtNum(spec.vocab_size ?? 0)} vocabulary logits`
        : spec.encoder_head_type === 'masked_lm'
          ? `${fmtNum(spec.vocab_size ?? 0)} masked LM logits`
          : spec.encoder_head_type === 'classifier'
            ? (() => {
                const nl = spec.num_labels ?? 2
                return `${fmtNum(nl)} classification score${nl === 1 ? '' : 's'}`
              })()
            : `${T} × ${fmtNum(spec.hidden_size)} contextual embeddings`
    b.section('text_output', 'Output head', textOutSub, b.blocks.slice(toutStart).map(x => x.id), '#9a5a0b')

    const leftOut = encOut ?? (hasVision ? projOut : null)
    if (leftOut && startBlock > 0) {
      const leftMaxX = blocksMaxX(b, 0, startBlock)
      const textMinX = blocksMinX(b, startBlock, b.blocks.length)
      const dx = leftMaxX - textMinX + (spec.modality === 'encoder_decoder' ? 34 : 26)
      const dy = leftOut.y - (b.blockById.get('resid0')!.y)
      shiftBlocks(b, startBlock, startArrow, startText, startStream, dx, dy)
      const r0 = b.blockById.get('resid0')!
      b.flow('mm_fusion', 'add', [{ dst: r0.id, a: leftOut.id, b: 'token_ids' }])
      b.flow('cross_attention', 'map', [{ dst: r0.id, a: leftOut.id }])
      b.arrow(
        'a_proj_text',
        [leftOut.x + leftOut.dx / 2 + 0.3, leftOut.y],
        [r0.x - r0.dx / 2 - featLen(spec.vocab_size ?? 32000) - GAP_X - 1.2, leftOut.y],
        encOut ? '#0f766e' : '#c24a84',
        ['mm_fusion', 'cross_attention', 'projector_merger'],
        1.4
      )
      b.text({
        id: 'fusion_note',
        text: encOut ? 'encoder K_enc, V_enc -> decoder cross-attn' : 'image tokens join the text sequence',
        x: leftOut.x + leftOut.dx / 2 + 2,
        y: leftOut.y + 2.2,
        z: 0.6,
        size: 1.1,
        weight: 650,
        color: encOut ? '#0f766e' : '#a22e66',
        stages: ['mm_fusion', 'cross_attention'],
      })
      heroIds.push(leftOut.id)
    }
  }

  appendAtlasSideBranches(b, spec, {
    stem: b.blockById.get('embed') ?? b.blockById.get('w_e') ?? b.blocks[0],
    backbone: b.blocks[Math.floor(b.blocks.length / 2)],
    head: b.blockById.get('ln_f') ?? b.blockById.get('logits') ?? b.blocks[b.blocks.length - 1],
  })

  // Stage membership per block.
  for (const [stage, f] of b.flows) {
    for (const id of f.focus) {
      const blk = b.blockById.get(id)
      if (blk && !blk.stages.includes(stage)) blk.stages.push(stage)
    }
  }

  // Give the long decoder stack more horizontal space. Apply the same layout transform
  // to connectors and labels before measuring sections, hit targets and camera bounds.
  if (spec.modality === 'llm' || spec.modality === 'encoder_only') {
    const widthScale = detailed ? 1.65 : 1.35
    for (const block of b.blocks) {
      block.x *= widthScale
      block.dx *= widthScale
    }
    for (const arrow of b.arrows) {
      arrow.from[0] *= widthScale
      arrow.to[0] *= widthScale
    }
    for (const text of b.texts) text.x *= widthScale
    for (const stream of b.streams) {
      stream.x *= widthScale
      stream.w *= widthScale
    }
  }

  // Increase physical separation without changing the logical cell axes. Depth is
  // scaled around z=0, so the front head stays aligned with its incoming arrows.
  const spread = opts.depth === 'expanded' ? 4.5 : opts.depth === 'compact' ? 1 : 2.4
  for (const block of b.blocks) {
    block.z *= spread
    if (block.render === 'tensor') {
      const thickness = block.condensed ? Math.min(1.25, spread) : Math.min(2.2, spread)
      block.dz *= thickness
    }
  }
  for (const text of b.texts) text.z *= spread
  for (const arrow of b.arrows) arrow.z *= spread
  for (const stream of b.streams) stream.z *= spread

  const bounds = new THREE.Box3()
  for (const blk of b.blocks) {
    bounds.expandByPoint(new THREE.Vector3(blk.x - blk.dx / 2, blk.y - blk.dy / 2, blk.z - blk.dz / 2))
    bounds.expandByPoint(new THREE.Vector3(blk.x + blk.dx / 2, blk.y + blk.dy / 2, blk.z + blk.dz / 2))
  }
  for (const t of b.texts) bounds.expandByPoint(new THREE.Vector3(t.x + t.text.length * t.size * 0.42, t.y, t.z))

  const sections: AtlasSection[] = []
  for (const def of b.sectionDefs) {
    let top = -Infinity
    let bottom = Infinity
    let maxX = -Infinity
    for (const id of def.ids) {
      const blk = b.blockById.get(id)
      if (!blk) continue
      top = Math.max(top, blk.y + blk.dy / 2)
      bottom = Math.min(bottom, blk.y - blk.dy / 2)
      if (blk.render === 'tensor' || blk.render === 'predictions') maxX = Math.max(maxX, blk.x + blk.dx / 2)
    }
    if (!Number.isFinite(top) || !Number.isFinite(maxX)) continue
    sections.push({ blockIds: def.ids, id: def.id, title: def.title, subtitle: def.subtitle, x: maxX + 30, top, bottom, z: 0, color: def.color })
  }

  return {
    columnLabels,
    columnTokenIds,
    sections,
    blocks: b.blocks,
    blockById: b.blockById,
    flows: b.flows,
    arrows: b.arrows,
    texts: b.texts,
    streams: b.streams,
    conduits: b.conduits,
    headScopes: b.headScopes,
    bounds,
    heroIds: heroIds.filter(id => b.blockById.has(id)),
  }
}

