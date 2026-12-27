/**
 * Solver 3: Multi-Tower Dual/Triple Column Layout (`dual_column`).
 *
 * Handles Vision-Language dual towers (`vlm`: Token-Concat & Cross-Attention side tower)
 * and Encoder-Decoder seq2seq towers (`encoder_decoder`: 2-col T5/BART/Whisper & 3-col Florence-2).
 */
import { fmtCount } from '../../engine/render/svg'
import type {
  DataflowEdge,
  DiagramLayout,
  LayoutedNode,
  MagnifiedInset,
  SemanticNode,
  WorkspaceState,
} from '../../engine/semantic/types'
import { deltaAt, type ArchSpec } from '../../engine/spec'
import {
  findNodeById,
  isNodeExpanded,
  layoutBlockStack,
  makeLayouted,
  pushMagnifiedInset,
  solveComposableDagLayout,
  solveFocusLayout,
  vocabStr,
} from './geometry'
import { solveSpineLayout } from './spineSolver'
import type { LayoutSolver, LayoutSolverInput } from './types'

function solveVlmDualColumn(
  root: SemanticNode,
  spec: ArchSpec,
  state: WorkspaceState
): DiagramLayout {
  const allNodes = new Map<string, LayoutedNode>()
  const v = spec.vision!
  const fusion = spec.fusion!
  const isCrossAttn = fusion.strategy === 'cross_attention'
  const children = root.children || []

  const headNode = children.find(c => c.kind === 'lm_head')
  const finNormNode = children.find(c => c.kind === 'final_norm')
  const llmLayersContainer = children.find(c => c.kind === 'layers_container')
  const llmBlock = llmLayersContainer?.children?.[0]
  const mmFusionNode = children.find(c => c.kind === 'mm_fusion')
  const embNode = children.find(c => c.kind === 'embedding')
  const projNode = children.find(c => c.kind === 'projector')
  const visPostNormNode = children.find(c => c.kind === 'vision_post_norm')
  const visGlobalContainer = children.find(c => c.kind === 'vision_global_layers_container')
  const visContainer = children.find(c => c.kind === 'vision_layers_container')
  const visBlock = visContainer?.children?.[0]
  const visPreNormNode = children.find(c => c.kind === 'vision_pre_norm')
  const visPosNode = children.find(c => c.kind === 'vision_pos_embed')
  const visClsNode = children.find(c => c.kind === 'vision_cls_reg')
  const patchNode = children.find(c => c.kind === 'patch_embed')
  const imgInputNode = children.find(c => c.kind === 'image_input')

  const rootNodes: LayoutedNode[] = []
  const spineEdges: DataflowEdge[] = []
  const residualRails: DiagramLayout['residualRails'] = []
  const magnifiedInsets: MagnifiedInset[] = []
  const internalEdges: DataflowEdge[] = []

  const llmCx = isCrossAttn ? 740 : 520
  const blkW = 460
  const blkX = llmCx - blkW / 2

  let y = 210
  const headLn = headNode ? makeLayouted(headNode, llmCx, y, 300, 50) : undefined
  if (headLn) {
    rootNodes.push(headLn)
    allNodes.set(headLn.id, headLn)
    y += 50 + 30
  }

  const finLn = finNormNode ? makeLayouted(finNormNode, llmCx, y, 260, 46) : undefined
  if (finLn) {
    rootNodes.push(finLn)
    allNodes.set(finLn.id, finLn)
    y += 46 + 34
  }
  if (finLn && headLn) {
    spineEdges.push({ fromId: finLn.id, toId: headLn.id, fromX: llmCx, fromY: finLn.topY, toX: llmCx, toY: headLn.bottomY + 3 })
  }

  const llmBlkTop = y
  const llmStack = layoutBlockStack({
    childrenList: llmBlock?.children || [],
    cx: llmCx,
    blkTop: llmBlkTop,
    blkW,
    normMode: spec.norm_mode,
    allNodes,
    state,
    isVisionBlock: false,
  })
  rootNodes.push(...llmStack.layoutedChildren)
  spineEdges.push(...llmStack.spineEdges)
  residualRails.push(...llmStack.residualRails)

  const llmTopNode = llmStack.layoutedChildren[0]
  if (llmTopNode && finLn) {
    spineEdges.push({ fromId: llmTopNode.id, toId: finLn.id, fromX: llmCx, fromY: llmTopNode.topY - 12, toX: llmCx, toY: finLn.bottomY + 3 })
  }

  const llmBotNode = llmStack.layoutedChildren.find(n => n.kind === 'ple_update') ?? llmStack.layoutedChildren[llmStack.layoutedChildren.length - 1]
  y = llmStack.blkBot + 42

  let visOuterBox: DiagramLayout['visionOuterContainer']
  let visBlockBox: DiagramLayout['visionRepeatedBlockContainer']
  let projLn: LayoutedNode | undefined
  let visAttnLn: LayoutedNode | undefined
  let visFfnLn: LayoutedNode | undefined

  if (isCrossAttn) {
    const embLn = embNode ? makeLayouted(embNode, llmCx, y, 320, 50) : undefined
    if (embLn) {
      rootNodes.push(embLn)
      allNodes.set(embLn.id, embLn)
      if (llmBotNode) {
        spineEdges.push({ fromId: embLn.id, toId: llmBotNode.id, fromX: llmCx, fromY: embLn.topY, toX: llmCx, toY: llmBotNode.bottomY + 3 })
      }
      y += 50 + 50
    }
    const tokLn = makeLayouted(
      { id: 'tokens_io', kind: 'tokenized_text', label: 'Text Tokens', sublabel: '[B, S_text]', is_expandable: false, default_detail_level: 1 },
      llmCx,
      y,
      240,
      46
    )
    rootNodes.push(tokLn)
    allNodes.set(tokLn.id, tokLn)
    if (embLn) {
      spineEdges.push({ fromId: tokLn.id, toId: embLn.id, fromX: llmCx, fromY: tokLn.topY, toX: llmCx, toY: embLn.bottomY + 3 })
    }

    const visCx = 250
    const visBlkW = 290
    let vy = llmBlkTop + 10

    if (projNode) {
      const exp = isNodeExpanded(projNode.id, projNode.kind, state.preset, state.expandedIds, state.collapsedIds, state.activeStage)
      projLn = makeLayouted(projNode, visCx, vy, 270, 50, exp)
      rootNodes.push(projLn)
      allNodes.set(projLn.id, projLn)
      vy += 50 + 26
    }
    let vPostLn: LayoutedNode | undefined
    if (visPostNormNode) {
      vPostLn = makeLayouted(visPostNormNode, visCx, vy, 240, 42)
      rootNodes.push(vPostLn)
      allNodes.set(vPostLn.id, vPostLn)
      vy += 42 + 24
      if (projLn) spineEdges.push({ fromId: vPostLn.id, toId: projLn.id, fromX: visCx, fromY: vPostLn.topY, toX: visCx, toY: projLn.bottomY + 3 })
    }
    let vGlobLn: LayoutedNode | undefined
    if (visGlobalContainer) {
      vGlobLn = makeLayouted(visGlobalContainer, visCx, vy, 280, 48)
      rootNodes.push(vGlobLn)
      allNodes.set(vGlobLn.id, vGlobLn)
      vy += 48 + 26
      const target = vPostLn ?? projLn
      if (target) spineEdges.push({ fromId: vGlobLn.id, toId: target.id, fromX: visCx, fromY: vGlobLn.topY, toX: visCx, toY: target.bottomY + 3 })
    }

    const vBlkTop = vy
    const vStack = layoutBlockStack({
      childrenList: visBlock?.children || [],
      cx: visCx,
      blkTop: vBlkTop,
      blkW: visBlkW,
      normMode: 'pre',
      allNodes,
      state,
      isVisionBlock: true,
    })
    rootNodes.push(...vStack.layoutedChildren)
    spineEdges.push(...vStack.spineEdges)
    residualRails.push(...vStack.residualRails)
    visAttnLn = vStack.attnLayouted
    visFfnLn = vStack.ffnLayouted
    vy = vStack.blkBot + 24

    const vTopNode = vStack.layoutedChildren[0]
    const vAbove = vGlobLn ?? vPostLn ?? projLn
    if (vTopNode && vAbove) {
      spineEdges.push({ fromId: vTopNode.id, toId: vAbove.id, fromX: visCx, fromY: vTopNode.topY - 10, toX: visCx, toY: vAbove.bottomY + 3 })
    }

    let prevVisNode: LayoutedNode | undefined = vStack.layoutedChildren[vStack.layoutedChildren.length - 1]
    for (const vn of [visPosNode, visClsNode, patchNode, imgInputNode]) {
      if (!vn) continue
      const ln = makeLayouted(vn, visCx, vy, 260, 44)
      rootNodes.push(ln)
      allNodes.set(ln.id, ln)
      if (prevVisNode) {
        spineEdges.push({ fromId: ln.id, toId: prevVisNode.id, fromX: visCx, fromY: ln.topY, toX: visCx, toY: prevVisNode.bottomY + 3 })
      }
      prevVisNode = ln
      vy += 44 + 24
    }

    if (projLn && llmStack.attnLayouted) {
      spineEdges.push({
        fromId: projLn.id,
        toId: llmStack.attnLayouted.id,
        fromX: projLn.rightX,
        fromY: projLn.y + projLn.height / 2,
        toX: llmStack.attnLayouted.leftX - 4,
        toY: llmStack.attnLayouted.y + llmStack.attnLayouted.height / 2,
        label: 'K_vis, V_vis (Cross-Attn Bus)',
        style: 'dashed',
      })
    }

    visBlockBox = {
      x: visCx - visBlkW / 2,
      y: vBlkTop,
      w: visBlkW,
      h: vStack.blkBot - vBlkTop,
      numLayers: v.num_layers,
      numGlobalLayers: v.num_global_layers,
      label: `${v.num_layers} × Local Vision (${v.num_global_layers}× Global)`,
    }
    visOuterBox = {
      x: visCx - visBlkW / 2 - 18,
      y: (projLn?.topY ?? vBlkTop) - 18,
      w: visBlkW + 36,
      h: (prevVisNode?.bottomY ?? vStack.blkBot) - ((projLn?.topY ?? vBlkTop) - 18) + 18,
      label: 'Vision Tower',
    }
  } else {
    const fusionLn = mmFusionNode ? makeLayouted(mmFusionNode, llmCx, y, 450, 52) : undefined
    if (fusionLn) {
      rootNodes.push(fusionLn)
      allNodes.set(fusionLn.id, fusionLn)
      if (llmBotNode) {
        spineEdges.push({ fromId: fusionLn.id, toId: llmBotNode.id, fromX: llmCx, fromY: fusionLn.topY, toX: llmCx, toY: llmBotNode.bottomY + 3 })
      }
      y += 52 + 48
    }

    const visCx = 255
    const txtCx = 785
    const visBlkW = 340

    const embLn = embNode ? makeLayouted(embNode, txtCx, y, 280, 50) : undefined
    if (embLn) {
      rootNodes.push(embLn)
      allNodes.set(embLn.id, embLn)
      if (fusionLn) {
        spineEdges.push({
          fromId: embLn.id,
          toId: fusionLn.id,
          fromX: embLn.cx,
          fromY: embLn.topY,
          toX: fusionLn.cx + 70,
          toY: fusionLn.bottomY + 3,
          label: 'Text [B, S_t, D]',
        })
      }
    }
    const tokLn = makeLayouted(
      { id: 'tokens_io', kind: 'tokenized_text', label: 'Text Tokens', sublabel: '[B, S_text]', is_expandable: false, default_detail_level: 1 },
      txtCx,
      y + 84,
      230,
      46
    )
    rootNodes.push(tokLn)
    allNodes.set(tokLn.id, tokLn)
    if (embLn) {
      spineEdges.push({ fromId: tokLn.id, toId: embLn.id, fromX: txtCx, fromY: tokLn.topY, toX: txtCx, toY: embLn.bottomY + 3 })
    }

    let vy = y
    if (projNode) {
      const exp = isNodeExpanded(projNode.id, projNode.kind, state.preset, state.expandedIds, state.collapsedIds, state.activeStage)
      projLn = makeLayouted(projNode, visCx, vy, 300, 50, exp)
      rootNodes.push(projLn)
      allNodes.set(projLn.id, projLn)
      if (fusionLn) {
        spineEdges.push({
          fromId: projLn.id,
          toId: fusionLn.id,
          fromX: projLn.cx,
          fromY: projLn.topY,
          toX: fusionLn.cx - 70,
          toY: fusionLn.bottomY + 3,
          label: 'Visual [B, N_m, D]',
        })
      }
      vy += 50 + 30
    }

    let vPostLn: LayoutedNode | undefined
    if (visPostNormNode) {
      vPostLn = makeLayouted(visPostNormNode, visCx, vy, 250, 44)
      rootNodes.push(vPostLn)
      allNodes.set(vPostLn.id, vPostLn)
      const target = projLn ?? fusionLn
      if (target) spineEdges.push({ fromId: vPostLn.id, toId: target.id, fromX: visCx, fromY: vPostLn.topY, toX: target.cx, toY: target.bottomY + 3 })
      vy += 44 + 30
    }

    const vBlkTop = vy
    const vStack = layoutBlockStack({
      childrenList: visBlock?.children || [],
      cx: visCx,
      blkTop: vBlkTop,
      blkW: visBlkW,
      normMode: 'pre',
      allNodes,
      state,
      isVisionBlock: true,
    })
    rootNodes.push(...vStack.layoutedChildren)
    spineEdges.push(...vStack.spineEdges)
    residualRails.push(...vStack.residualRails)
    visAttnLn = vStack.attnLayouted
    visFfnLn = vStack.ffnLayouted
    vy = vStack.blkBot + 26

    const vTopNode = vStack.layoutedChildren[0]
    const vAbove = vPostLn ?? projLn ?? fusionLn
    if (vTopNode && vAbove) {
      spineEdges.push({ fromId: vTopNode.id, toId: vAbove.id, fromX: visCx, fromY: vTopNode.topY - 10, toX: vAbove.cx, toY: vAbove.bottomY + 3 })
    }

    let prevVisNode: LayoutedNode | undefined = vStack.layoutedChildren[vStack.layoutedChildren.length - 1]
    for (const vn of [visPreNormNode, visPosNode, visClsNode, patchNode, imgInputNode]) {
      if (!vn) continue
      const ln = makeLayouted(vn, visCx, vy, 270, 46)
      rootNodes.push(ln)
      allNodes.set(ln.id, ln)
      if (prevVisNode) {
        spineEdges.push({ fromId: ln.id, toId: prevVisNode.id, fromX: visCx, fromY: ln.topY, toX: visCx, toY: prevVisNode.bottomY + 3 })
      }
      prevVisNode = ln
      vy += 46 + 26
    }

    visBlockBox = {
      x: visCx - visBlkW / 2,
      y: vBlkTop,
      w: visBlkW,
      h: vStack.blkBot - vBlkTop,
      numLayers: v.num_layers,
      label: `${v.num_layers} × Vision Blocks (Bidir)`,
    }
    visOuterBox = {
      x: visCx - visBlkW / 2 - 20,
      y: vBlkTop - 20,
      w: visBlkW + 40,
      h: (prevVisNode?.bottomY ?? vStack.blkBot) - (vBlkTop - 20) + 18,
      label: 'Vision Encoder Tower',
    }
  }

  const insetX = isCrossAttn ? 1060 : 1040
  const insetW = 700
  const llmAttnSemantic = llmBlock?.children?.find(c => c.kind === 'attention' || c.kind === 'cross_attention')
  const llmFfnSemantic = llmBlock?.children?.find(c => c.kind === 'ffn' || c.kind === 'moe')
  const visAttnSemantic = visBlock?.children?.find(c => c.kind === 'vision_attention')
  const visFfnSemantic = visBlock?.children?.find(c => c.kind === 'vision_ffn')

  if (llmStack.ffnLayouted?.isExpanded && llmFfnSemantic) {
    const isM = llmFfnSemantic.kind === 'moe'
    pushMagnifiedInset({
      insets: magnifiedInsets,
      internalEdges,
      allNodes,
      spec,
      preset: state.preset,
      expandedIds: state.expandedIds,
      insetX,
      insetW,
      initialTopY: Math.max(160, llmStack.ffnLayouted.y - 30),
      sourceNode: llmStack.ffnLayouted,
      sourceSemantic: llmFfnSemantic,
      sourceRightX: blkX + blkW,
      kind: isM ? 'moe' : 'ffn',
      id: 'ffn_magnified_inset',
      title: `▲ ${isM ? 'Text MoE' : 'Text FFN'} (${state.preset === 3 ? 'Deep Operations' : 'Expanded'})`,
    })
  }

  if (llmStack.attnLayouted?.isExpanded && llmAttnSemantic) {
    const isCross = llmAttnSemantic.kind === 'cross_attention'
    pushMagnifiedInset({
      insets: magnifiedInsets,
      internalEdges,
      allNodes,
      spec,
      preset: state.preset,
      expandedIds: state.expandedIds,
      insetX,
      insetW,
      initialTopY: Math.max(380, llmStack.attnLayouted.y - 24),
      sourceNode: llmStack.attnLayouted,
      sourceSemantic: llmAttnSemantic,
      sourceRightX: blkX + blkW,
      kind: isCross ? 'cross_attention' : 'attention',
      id: 'attn_magnified_inset',
      title: `▲ ${isCross ? 'Cross-Attention (Q_text · K_visᵀ)' : deltaAt(spec, state.selectedLayer) ? 'Gated DeltaNet' : 'Text Self-Attention'} (${state.preset === 3 ? 'Deep Operations' : 'Expanded'})`,
    })
  }

  if (projLn?.isExpanded && projNode) {
    pushMagnifiedInset({
      insets: magnifiedInsets,
      internalEdges,
      allNodes,
      spec,
      preset: state.preset,
      expandedIds: state.expandedIds,
      insetX,
      insetW,
      initialTopY: Math.max(660, projLn.y - 24),
      sourceNode: projLn,
      sourceSemantic: projNode,
      sourceRightX: projLn.rightX,
      kind: 'projector',
      id: 'projector_magnified_inset',
      title: `▲ ${projNode.label} (${state.preset === 3 ? 'Deep Operations' : 'Expanded'})`,
    })
  }

  if (visAttnLn?.isExpanded && visAttnSemantic) {
    pushMagnifiedInset({
      insets: magnifiedInsets,
      internalEdges,
      allNodes,
      spec,
      preset: state.preset,
      expandedIds: state.expandedIds,
      insetX,
      insetW,
      initialTopY: Math.max(880, visAttnLn.y - 24),
      sourceNode: visAttnLn,
      sourceSemantic: visAttnSemantic,
      sourceRightX: visAttnLn.rightX,
      kind: 'vision_attention',
      id: 'vision_attn_inset',
      title: `▲ ${visAttnSemantic.label} (${state.preset === 3 ? 'Deep Operations' : 'Expanded'})`,
    })
  }

  if (visFfnLn?.isExpanded && visFfnSemantic) {
    pushMagnifiedInset({
      insets: magnifiedInsets,
      internalEdges,
      allNodes,
      spec,
      preset: state.preset,
      expandedIds: state.expandedIds,
      insetX,
      insetW,
      initialTopY: Math.max(1060, visFfnLn.y - 24),
      sourceNode: visFfnLn,
      sourceSemantic: visFfnSemantic,
      sourceRightX: visFfnLn.rightX,
      kind: 'vision_ffn',
      id: 'vision_ffn_inset',
      title: `▲ ${visFfnSemantic.label} (${state.preset === 3 ? 'Deep Operations' : 'Expanded'})`,
    })
  }

  const maxRootBottom = rootNodes.reduce((m, n) => Math.max(m, n.bottomY), 0)
  const maxInsetBottom = magnifiedInsets.reduce((m, mi) => Math.max(m, mi.y + mi.height), 0)
  const hasMagnified = magnifiedInsets.length > 0
  const isMoeOverview = Boolean(llmStack.ffnLayouted?.kind === 'moe' && !llmStack.ffnLayouted.isExpanded)

  const totalWidth = hasMagnified ? (isCrossAttn ? 1810 : 1790) : isMoeOverview ? 1560 : 1100
  const totalHeight = Math.max(maxRootBottom + 155, maxInsetBottom + 90)

  const normTag =
    spec.norm_mode === 'sandwich'
      ? ' · 4-Norm Sandwich'
      : spec.norm_mode === 'post'
        ? ' · Post-Norm'
        : spec.norm_mode === 'parallel'
          ? ' · Parallel Residual'
          : ''
  const attnMixTag =
    spec.attention?.sliding_window && spec.layer_types
      ? ' · Hybrid Sliding/Full'
      : spec.attention?.sliding_window
        ? ` · W=${fmtCount(spec.attention.sliding_window)}`
        : ''
  const crossLabel = isCrossAttn
    ? ` (${fusion.cross_attention_layers.length} Cross-Attn layers)`
    : `${normTag}${attnMixTag}`

  const callouts: DiagramLayout['callouts'] = []
  if (!hasMagnified && !isMoeOverview) {
    if (spec.vocab_size && headLn) {
      callouts.push({
        x: llmCx + 190,
        y: 132,
        lines: [[['Vocabulary size of ', ''], [vocabStr(spec.vocab_size), 'accent']]],
        targetX: llmCx + 140,
        targetY: headLn.y + 25,
      })
    }
    const a = spec.attention
    const attnCallout: [string, string][][] = [
      [[`${a.num_heads} `, 'accent'], ['Q heads', ''], ...(a.kind === 'GQA' || a.kind === 'MQA' ? [[' / ', ''], [`${a.num_kv_heads} `, 'accent'], ['KV', '']] as [string, string][] : [])],
    ]
    if (a.sliding_window && (!spec.layer_types || spec.layer_types[state.selectedLayer] === 'sliding_attention')) {
      attnCallout.push([['sliding W=', ''], [fmtCount(a.sliding_window), 'accent'], ...(spec.layer_types ? [[' (hybrid)', '']] as [string, string][] : [])])
    }
    const delta = deltaAt(spec, state.selectedLayer)
    if (delta) attnCallout[0] = [[`${delta.keyHeads} K / ${delta.valueHeads} V heads`, 'accent']]
    if (llmStack.attnLayouted) {
      callouts.push({
        x: llmCx + blkW / 2 + 26,
        y: llmStack.attnLayouted.y + 28,
        lines: attnCallout,
        targetX: llmStack.attnLayouted.rightX,
        targetY: llmStack.attnLayouted.y + 44,
      })
    }
  }

  return {
    width: totalWidth,
    height: totalHeight,
    viewBox: `0 0 ${totalWidth} ${totalHeight}`,
    modality: 'vlm',
    rootNodes,
    allNodes,
    residualRails,
    spineEdges,
    internalEdges,
    magnifiedInsets,
    callouts,
    outerContainer: {
      x: llmCx - (blkW + 80) / 2,
      y: (finLn?.topY ?? llmBlkTop) - 24,
      w: blkW + 80,
      h: llmStack.blkBot - ((finLn?.topY ?? llmBlkTop) - 24) + 20,
    },
    repeatedBlockContainer: {
      x: blkX,
      y: llmBlkTop,
      w: blkW,
      h: llmStack.blkBot - llmBlkTop,
      numLayers: spec.num_layers,
      label: `${spec.num_layers} × LLM Decoder blocks${crossLabel}`,
    },
    visionOuterContainer: visOuterBox,
    visionRepeatedBlockContainer: visBlockBox,
  }
}

function solveEncoderDecoderDualColumn(
  root: SemanticNode,
  spec: ArchSpec,
  state: WorkspaceState
): DiagramLayout {
  const ed = spec.encoder_decoder
  const allNodes = new Map<string, LayoutedNode>()
  const rootNodes: LayoutedNode[] = []
  const spineEdges: DataflowEdge[] = []
  const residualRails: DiagramLayout['residualRails'] = []
  const magnifiedInsets: MagnifiedInset[] = []
  const internalEdges: DataflowEdge[] = []
  const children = root.children || []

  const hasVision = Boolean(spec.vision)
  const visCx = 205
  const visBlkW = 280
  const encCx = hasVision ? 575 : 270
  const encBlkW = hasVision ? 340 : 360
  const decCx = hasVision ? 1065 : 755
  const decBlkW = 460
  const decBlkX = decCx - decBlkW / 2

  const headNode = children.find(c => c.kind === 'lm_head')
  const finNormNode = children.find(c => c.id === 'final_norm')
  const decContainer = children.find(c => c.id === 'layers_container')
  const decBlock = decContainer?.children?.[0]
  const decEmbNode = children.find(c => c.id === 'embed_tokens')

  let dy = 210
  const headLn = headNode ? makeLayouted(headNode, decCx, dy, 300, 50) : undefined
  if (headLn) {
    rootNodes.push(headLn)
    allNodes.set(headLn.id, headLn)
    dy += 50 + 30
  }
  const finLn = finNormNode ? makeLayouted(finNormNode, decCx, dy, 260, 46) : undefined
  if (finLn) {
    rootNodes.push(finLn)
    allNodes.set(finLn.id, finLn)
    dy += 46 + 34
  }
  if (finLn && headLn) {
    spineEdges.push({ fromId: finLn.id, toId: headLn.id, fromX: decCx, fromY: finLn.topY, toX: decCx, toY: headLn.bottomY + 3 })
  }

  const decBlkTop = dy
  const decStack = layoutBlockStack({
    childrenList: decBlock?.children || [],
    cx: decCx,
    blkTop: decBlkTop,
    blkW: decBlkW,
    normMode: spec.norm_mode,
    allNodes,
    state,
    isVisionBlock: false,
  })
  rootNodes.push(...decStack.layoutedChildren)
  spineEdges.push(...decStack.spineEdges)
  residualRails.push(...decStack.residualRails)

  const decTopNode = decStack.layoutedChildren[0]
  const decAbove = finLn ?? headLn
  if (decTopNode && decAbove) {
    spineEdges.push({ fromId: decTopNode.id, toId: decAbove.id, fromX: decCx, fromY: decTopNode.topY - 12, toX: decCx, toY: decAbove.bottomY + 3 })
  }
  const decBotNode = decStack.layoutedChildren[decStack.layoutedChildren.length - 1]
  dy = decStack.blkBot + 40
  const decEmbLn = decEmbNode ? makeLayouted(decEmbNode, decCx, dy, 300, 48) : undefined
  if (decEmbLn) {
    rootNodes.push(decEmbLn)
    allNodes.set(decEmbLn.id, decEmbLn)
    if (decBotNode) {
      spineEdges.push({ fromId: decEmbLn.id, toId: decBotNode.id, fromX: decCx, fromY: decEmbLn.topY, toX: decCx, toY: decBotNode.bottomY + 3 })
    }
    dy += 48 + 38
  }
  const decTokLn = makeLayouted(
    { id: 'tokens_io', kind: 'tokenized_text', label: 'Decoder Input Tokens', sublabel: '[B, S_dec] (shifted right)', is_expandable: false, default_detail_level: 1 },
    decCx,
    dy,
    250,
    44
  )
  rootNodes.push(decTokLn)
  allNodes.set(decTokLn.id, decTokLn)
  if (decEmbLn) {
    spineEdges.push({ fromId: decTokLn.id, toId: decEmbLn.id, fromX: decCx, fromY: decTokLn.topY, toX: decCx, toY: decEmbLn.bottomY + 3 })
  }

  const encFinNode = children.find(c => c.id === 'enc_final_norm')
  const encContainer = children.find(c => c.id === 'enc_layers_container')
  const encBlock = encContainer?.children?.[0]
  const encEmbNode = children.find(c => c.id === 'enc_embed_tokens')

  let ey = decBlkTop + 10
  const encFinLn = encFinNode ? makeLayouted(encFinNode, encCx, ey, 250, 44) : undefined
  if (encFinLn) {
    rootNodes.push(encFinLn)
    allNodes.set(encFinLn.id, encFinLn)
    ey += 44 + 30
  }
  const encBlkTop = ey
  const encStack = layoutBlockStack({
    childrenList: encBlock?.children || [],
    cx: encCx,
    blkTop: encBlkTop,
    blkW: encBlkW,
    normMode: spec.norm_mode,
    allNodes,
    state,
    isVisionBlock: false,
  })
  rootNodes.push(...encStack.layoutedChildren)
  spineEdges.push(...encStack.spineEdges)
  residualRails.push(...encStack.residualRails)

  const encTopNode = encStack.layoutedChildren[0]
  if (encTopNode && encFinLn) {
    spineEdges.push({ fromId: encTopNode.id, toId: encFinLn.id, fromX: encCx, fromY: encTopNode.topY - 12, toX: encCx, toY: encFinLn.bottomY + 3 })
  }
  const encBotNode = encStack.layoutedChildren[encStack.layoutedChildren.length - 1]
  ey = encStack.blkBot + 36
  const encEmbLn = encEmbNode ? makeLayouted(encEmbNode, encCx, ey, 280, 48) : undefined
  if (encEmbLn) {
    rootNodes.push(encEmbLn)
    allNodes.set(encEmbLn.id, encEmbLn)
    if (encBotNode) {
      spineEdges.push({ fromId: encEmbLn.id, toId: encBotNode.id, fromX: encCx, fromY: encEmbLn.topY, toX: encCx, toY: encBotNode.bottomY + 3 })
    }
    ey += 48 + 34
  }
  const isChronos = Boolean(spec.encoder_decoder?.chronos)
  const encInLn = makeLayouted(
    {
      id: 'enc_tokens_io',
      kind: 'sample_input',
      label: hasVision ? 'Prompt + Image Tokens' : isChronos ? 'Context Time Series' : 'Source Text Tokens',
      sublabel: hasVision ? '[B, S_enc + N_vis]' : isChronos ? `[B, L=${spec.encoder_decoder?.chronos?.context_length ?? 2048}]` : '[B, S_enc]',
      is_expandable: false,
      default_detail_level: 1,
    },
    encCx,
    ey,
    240,
    44
  )
  rootNodes.push(encInLn)
  allNodes.set(encInLn.id, encInLn)
  if (encEmbLn) {
    spineEdges.push({ fromId: encInLn.id, toId: encEmbLn.id, fromX: encCx, fromY: encInLn.topY, toX: encCx, toY: encEmbLn.bottomY + 3 })
  }

  const encOutAnchor = encFinLn ?? encTopNode
  const decCrossTarget = decStack.crossAttnLayouted ?? decStack.attnLayouted
  if (encOutAnchor && decCrossTarget) {
    spineEdges.push({
      fromId: encOutAnchor.id,
      toId: decCrossTarget.id,
      fromX: encOutAnchor.rightX,
      fromY: encOutAnchor.y + encOutAnchor.height / 2,
      toX: decCrossTarget.leftX - 4,
      toY: decCrossTarget.y + decCrossTarget.height / 2,
      label: 'H_enc → K,V_enc',
      style: 'dashed',
    })
  }

  let visOuterBox: DiagramLayout['visionOuterContainer']
  let visBlockBox: DiagramLayout['visionRepeatedBlockContainer']
  if (hasVision && spec.vision) {
    const projNode = children.find(c => c.kind === 'projector')
    const visPostNormNode = children.find(c => c.kind === 'vision_post_norm')
    const visContainer = children.find(c => c.kind === 'vision_layers_container')
    const visBlock = visContainer?.children?.[0]
    const visPosNode = children.find(c => c.kind === 'vision_pos_embed')
    const patchNode = children.find(c => c.kind === 'patch_embed')
    const imgInputNode = children.find(c => c.kind === 'image_input')

    let vy = encBlkTop
    let projLn: LayoutedNode | undefined
    if (projNode) {
      projLn = makeLayouted(projNode, visCx, vy, 260, 48)
      rootNodes.push(projLn)
      allNodes.set(projLn.id, projLn)
      vy += 48 + 26
    }
    let vPostLn: LayoutedNode | undefined
    if (visPostNormNode) {
      vPostLn = makeLayouted(visPostNormNode, visCx, vy, 230, 42)
      rootNodes.push(vPostLn)
      allNodes.set(vPostLn.id, vPostLn)
      vy += 42 + 24
      if (projLn) spineEdges.push({ fromId: vPostLn.id, toId: projLn.id, fromX: visCx, fromY: vPostLn.topY, toX: visCx, toY: projLn.bottomY + 3 })
    }
    const vBlkTop = vy
    const vStack = layoutBlockStack({
      childrenList: visBlock?.children || [],
      cx: visCx,
      blkTop: vBlkTop,
      blkW: visBlkW,
      normMode: 'pre',
      allNodes,
      state,
      isVisionBlock: true,
    })
    rootNodes.push(...vStack.layoutedChildren)
    spineEdges.push(...vStack.spineEdges)
    residualRails.push(...vStack.residualRails)

    const vTopNode = vStack.layoutedChildren[0]
    const vAbove = vPostLn ?? projLn
    if (vTopNode && vAbove) {
      spineEdges.push({ fromId: vTopNode.id, toId: vAbove.id, fromX: visCx, fromY: vTopNode.topY - 10, toX: visCx, toY: vAbove.bottomY + 3 })
    }
    let prevVisNode: LayoutedNode | undefined = vStack.layoutedChildren[vStack.layoutedChildren.length - 1]
    for (const vn of [visPosNode, patchNode, imgInputNode]) {
      if (!vn) continue
      const ln = makeLayouted(vn, visCx, vStack.blkBot + 24 + (vn === imgInputNode ? 136 : vn === patchNode ? 68 : 0), 250, 44)
      rootNodes.push(ln)
      allNodes.set(ln.id, ln)
      if (prevVisNode) {
        spineEdges.push({ fromId: ln.id, toId: prevVisNode.id, fromX: visCx, fromY: ln.topY, toX: visCx, toY: prevVisNode.bottomY + 3 })
      }
      prevVisNode = ln
    }
    if (projLn && encEmbLn) {
      spineEdges.push({
        fromId: projLn.id,
        toId: encEmbLn.id,
        fromX: projLn.rightX,
        fromY: projLn.y + projLn.height / 2,
        toX: encEmbLn.leftX - 4,
        toY: encEmbLn.y + encEmbLn.height / 2,
        label: 'Z_vis → Encoder',
        style: 'dashed',
      })
    }
    visBlockBox = {
      x: visCx - visBlkW / 2,
      y: vBlkTop,
      w: visBlkW,
      h: vStack.blkBot - vBlkTop,
      numLayers: spec.vision.num_layers,
      label: `${spec.vision.num_layers} × Vision Blocks (${spec.vision.model_type.toUpperCase()})`,
    }
    visOuterBox = {
      x: visCx - (visBlkW + 52) / 2,
      y: (projLn?.topY ?? vBlkTop) - 20,
      w: visBlkW + 52,
      h: vStack.blkBot - ((projLn?.topY ?? vBlkTop) - 20) + 18,
    }
  }

  const insetX = decCx + decBlkW / 2 + 70
  const insetW = 540
  const decCrossSemantic = decBlock?.children?.find(c => c.kind === 'cross_attention')
  const decAttnSemantic = decBlock?.children?.find(c => c.kind === 'attention')
  const decFfnSemantic = decBlock?.children?.find(c => c.kind === 'ffn' || c.kind === 'moe')

  if (decStack.crossAttnLayouted?.isExpanded && decCrossSemantic) {
    pushMagnifiedInset({
      insets: magnifiedInsets,
      internalEdges,
      allNodes,
      spec,
      preset: state.preset,
      expandedIds: state.expandedIds,
      insetX,
      insetW,
      initialTopY: Math.max(280, decStack.crossAttnLayouted.y - 24),
      sourceNode: decStack.crossAttnLayouted,
      sourceSemantic: decCrossSemantic,
      sourceRightX: decBlkX + decBlkW,
      kind: 'cross_attention',
      id: 'cross_attn_magnified_inset',
      title: `▲ Cross-Attention (${state.preset === 3 ? 'Deep Operations' : 'Expanded'})`,
    })
  }
  if (decStack.attnLayouted?.isExpanded && decAttnSemantic) {
    pushMagnifiedInset({
      insets: magnifiedInsets,
      internalEdges,
      allNodes,
      spec,
      preset: state.preset,
      expandedIds: state.expandedIds,
      insetX,
      insetW,
      initialTopY: Math.max(460, decStack.attnLayouted.y - 24),
      sourceNode: decStack.attnLayouted,
      sourceSemantic: decAttnSemantic,
      sourceRightX: decBlkX + decBlkW,
      kind: 'attention',
      id: 'attn_magnified_inset',
      title: `▲ Decoder Self-Attention (${state.preset === 3 ? 'Deep Operations' : 'Expanded'})`,
    })
  }
  if (decStack.ffnLayouted?.isExpanded && decFfnSemantic) {
    pushMagnifiedInset({
      insets: magnifiedInsets,
      internalEdges,
      allNodes,
      spec,
      preset: state.preset,
      expandedIds: state.expandedIds,
      insetX,
      insetW,
      initialTopY: Math.max(380, decStack.ffnLayouted.y - 24),
      sourceNode: decStack.ffnLayouted,
      sourceSemantic: decFfnSemantic,
      sourceRightX: decBlkX + decBlkW,
      kind: 'ffn',
      id: 'ffn_magnified_inset',
      title: `▲ Decoder FFN (${state.preset === 3 ? 'Deep Operations' : 'Expanded'})`,
    })
  }

  const maxRootBottom = rootNodes.reduce((m, n) => Math.max(m, n.bottomY), 0)
  const maxInsetBottom = magnifiedInsets.reduce((m, mi) => Math.max(m, mi.y + mi.height), 0)
  const hasMagnified = magnifiedInsets.length > 0
  const totalWidth = hasMagnified ? decCx + decBlkW / 2 + 650 : decCx + decBlkW / 2 + 250
  const totalHeight = Math.max(maxRootBottom + 150, maxInsetBottom + 90)
  const encLayers = ed?.encoder_layers ?? spec.num_layers
  const decLayers = ed?.decoder_layers ?? spec.num_layers

  const callouts: DiagramLayout['callouts'] = []
  if (!hasMagnified && spec.vocab_size && headLn && spec.modality !== 'encoder_only' && !ed?.chronos) {
    callouts.push({
      x: decCx + 190,
      y: 132,
      lines: [[['Vocabulary of ', ''], [vocabStr(spec.vocab_size), 'accent']]],
      targetX: decCx + 140,
      targetY: headLn.y + 25,
    })
  }

  return {
    width: totalWidth,
    height: totalHeight,
    viewBox: `0 0 ${totalWidth} ${totalHeight}`,
    modality: 'encoder_decoder',
    rootNodes,
    allNodes,
    residualRails,
    spineEdges,
    internalEdges,
    magnifiedInsets,
    callouts,
    outerContainer: {
      x: decCx - (decBlkW + 80) / 2,
      y: (finLn?.topY ?? decBlkTop) - 24,
      w: decBlkW + 80,
      h: decStack.blkBot - ((finLn?.topY ?? decBlkTop) - 24) + 20,
    },
    repeatedBlockContainer: {
      x: decBlkX,
      y: decBlkTop,
      w: decBlkW,
      h: decStack.blkBot - decBlkTop,
      numLayers: decLayers,
      label: `${decLayers} × Decoder blocks · Cross-Attn`,
    },
    encoderOuterContainer: {
      x: encCx - (encBlkW + 64) / 2,
      y: (encFinLn?.topY ?? encBlkTop) - 22,
      w: encBlkW + 64,
      h: encStack.blkBot - ((encFinLn?.topY ?? encBlkTop) - 22) + 18,
    },
    encoderRepeatedBlockContainer: {
      x: encCx - encBlkW / 2,
      y: encBlkTop,
      w: encBlkW,
      h: encStack.blkBot - encBlkTop,
      numLayers: encLayers,
      label: `${encLayers} × Encoder blocks (Bidirectional)`,
    },
    visionOuterContainer: visOuterBox,
    visionRepeatedBlockContainer: visBlockBox,
  }
}

export function solveDualColumnLayout(input: LayoutSolverInput): DiagramLayout {
  const { root, spec, state } = input
  if (state.focusedNodeId) {
    const focusTarget = findNodeById(root, state.focusedNodeId)
    if (focusTarget) return solveFocusLayout(focusTarget, spec, state)
  }
  if (spec.subfamilyGraph) {
    return solveComposableDagLayout(input)
  }
  if (spec.modality === 'vlm' && spec.vision && spec.fusion) {
    return solveVlmDualColumn(root, spec, state)
  }
  if (spec.modality === 'encoder_decoder' && spec.encoder_decoder) {
    return solveEncoderDecoderDualColumn(root, spec, state)
  }
  return solveSpineLayout(input)
}

export const DUAL_COLUMN_SOLVER: LayoutSolver = {
  id: 'dual_column',
  displayName: 'Multi-Tower Dual/Triple Column Solver',
  supportedModalities: ['vlm', 'encoder_decoder'],
  solve: solveDualColumnLayout,
}
