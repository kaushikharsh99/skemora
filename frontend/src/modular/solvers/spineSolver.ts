/**
 * Solver 1: Single-Spine Sequential Block Stack (`spine`).
 *
 * Handles Causal Decoder LLMs (Dense / MoE / MLA), Bidirectional Encoder LLMs (BERT / ModernBERT),
 * and Pure Vision Backbone Encoders (ViT / SigLIP / DINOv2 / Swin) with exact Raschka layout tokens.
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
import { usesRope, type ArchSpec } from '../../engine/spec'
import { computeStructuralDiagramLayout } from '../../engine/structural/structuralSemantic'
import {
  BLK_W,
  OUTER_W,
  TCX,
  ctxStr,
  findDeepNode,
  findNodeById,
  layoutBlockStack,
  makeLayouted,
  pushMagnifiedInset,
  solveFocusLayout,
  vocabStr,
} from './geometry'
import type { LayoutSolver, LayoutSolverInput } from './types'

function solvePureVisionSpine(
  root: SemanticNode,
  spec: ArchSpec,
  state: WorkspaceState
): DiagramLayout {
  const allNodes = new Map<string, LayoutedNode>()
  const v = spec.vision!
  const cx = TCX
  const blkW = BLK_W
  const outerW = OUTER_W
  const blkX = cx - blkW / 2
  const outerX = cx - outerW / 2

  const children = root.children || []
  const headNode = children.find(c => c.kind === 'vision_head')
  const postNormNode = children.find(c => c.kind === 'vision_post_norm')
  const visContainer = children.find(c => c.kind === 'vision_layers_container')
  const visBlock = visContainer?.children?.[0]
  const preNormNode = children.find(c => c.kind === 'vision_pre_norm')
  const posEmbedNode = children.find(c => c.kind === 'vision_pos_embed')
  const clsRegNode = children.find(c => c.kind === 'vision_cls_reg')
  const patchEmbedNode = children.find(c => c.kind === 'patch_embed')
  const imageInputNode = children.find(c => c.kind === 'image_input')

  const rootNodes: LayoutedNode[] = []
  const spineEdges: DataflowEdge[] = []
  let y = 200

  let headLn: LayoutedNode | undefined
  if (headNode) {
    headLn = makeLayouted(headNode, cx, y, 330, 52)
    rootNodes.push(headLn)
    allNodes.set(headLn.id, headLn)
    y += 52 + 34
  }

  let postNormLn: LayoutedNode | undefined
  if (postNormNode) {
    postNormLn = makeLayouted(postNormNode, cx, y, 270, 48)
    rootNodes.push(postNormLn)
    allNodes.set(postNormLn.id, postNormLn)
    y += 48 + 38
  }

  const blkTop = y
  const stackRes = layoutBlockStack({
    childrenList: visBlock?.children || [],
    cx,
    blkTop,
    blkW,
    normMode: 'pre',
    allNodes,
    state,
    isVisionBlock: true,
  })
  rootNodes.push(...stackRes.layoutedChildren)
  spineEdges.push(...stackRes.spineEdges)
  y = stackRes.blkBot + 38

  const blockTopNode = stackRes.layoutedChildren[0]
  if (blockTopNode && postNormLn) {
    spineEdges.push({ fromId: blockTopNode.id, toId: postNormLn.id, fromX: cx, fromY: blockTopNode.topY - 12, toX: cx, toY: postNormLn.bottomY + 3 })
  } else if (blockTopNode && headLn) {
    spineEdges.push({ fromId: blockTopNode.id, toId: headLn.id, fromX: cx, fromY: blockTopNode.topY - 12, toX: cx, toY: headLn.bottomY + 3 })
  }
  if (postNormLn && headLn) {
    spineEdges.push({ fromId: postNormLn.id, toId: headLn.id, fromX: cx, fromY: postNormLn.topY, toX: cx, toY: headLn.bottomY + 3 })
  }

  const lowerSpineNodes: LayoutedNode[] = []
  for (const n of [preNormNode, posEmbedNode, clsRegNode, patchEmbedNode]) {
    if (!n) continue
    const w = n.kind === 'patch_embed' ? 320 : 280
    const ln = makeLayouted(n, cx, y, w, 48)
    rootNodes.push(ln)
    lowerSpineNodes.push(ln)
    allNodes.set(ln.id, ln)
    y += 48 + 30
  }

  const outerTop = (headLn ? headLn.topY : postNormLn ? postNormLn.topY : blkTop) - 34
  const outerBot = y + 12

  const imgY = outerBot + 42
  let imgLn: LayoutedNode | undefined
  if (imageInputNode) {
    imgLn = makeLayouted(imageInputNode, cx, imgY, 270, 50)
    rootNodes.push(imgLn)
    allNodes.set(imgLn.id, imgLn)
  }

  const blockBotNode = stackRes.layoutedChildren[stackRes.layoutedChildren.length - 1]
  if (lowerSpineNodes.length > 0 && blockBotNode) {
    spineEdges.push({
      fromId: lowerSpineNodes[0].id,
      toId: blockBotNode.id,
      fromX: cx,
      fromY: lowerSpineNodes[0].topY,
      toX: cx,
      toY: blockBotNode.bottomY + 3,
    })
  }
  for (let i = 0; i < lowerSpineNodes.length - 1; i++) {
    spineEdges.push({
      fromId: lowerSpineNodes[i + 1].id,
      toId: lowerSpineNodes[i].id,
      fromX: cx,
      fromY: lowerSpineNodes[i + 1].topY,
      toX: cx,
      toY: lowerSpineNodes[i].bottomY + 3,
    })
  }
  if (imgLn && lowerSpineNodes.length > 0) {
    const bottomPatch = lowerSpineNodes[lowerSpineNodes.length - 1]
    spineEdges.push({ fromId: imgLn.id, toId: bottomPatch.id, fromX: cx, fromY: imgLn.topY, toX: cx, toY: bottomPatch.bottomY + 3 })
  }

  const magnifiedInsets: MagnifiedInset[] = []
  const internalEdges: DataflowEdge[] = []
  const insetX = 840
  const insetW = 700
  const visAttnSemantic = visBlock?.children?.find(c => c.kind === 'vision_attention')
  const visFfnSemantic = visBlock?.children?.find(c => c.kind === 'vision_ffn')

  if (stackRes.ffnLayouted?.isExpanded && visFfnSemantic) {
    pushMagnifiedInset({
      insets: magnifiedInsets,
      internalEdges,
      allNodes,
      spec,
      preset: state.preset,
      expandedIds: state.expandedIds,
      insetX,
      insetW,
      initialTopY: 220,
      sourceNode: stackRes.ffnLayouted,
      sourceSemantic: visFfnSemantic,
      sourceRightX: blkX + blkW,
      kind: 'vision_ffn',
      id: 'vision_ffn_inset',
      title: `▲ ${visFfnSemantic.label} (${state.preset === 3 ? 'Deep Operations' : 'Expanded'})`,
    })
  }

  if (stackRes.attnLayouted?.isExpanded && visAttnSemantic) {
    pushMagnifiedInset({
      insets: magnifiedInsets,
      internalEdges,
      allNodes,
      spec,
      preset: state.preset,
      expandedIds: state.expandedIds,
      insetX,
      insetW,
      initialTopY: 500,
      sourceNode: stackRes.attnLayouted,
      sourceSemantic: visAttnSemantic,
      sourceRightX: blkX + blkW,
      kind: 'vision_attention',
      id: 'vision_attn_inset',
      title: `▲ ${visAttnSemantic.label} (${state.preset === 3 ? 'Deep Operations' : 'Expanded'})`,
    })
  }

  const callouts: DiagramLayout['callouts'] = []
  const patchLn = lowerSpineNodes.find(n => n.kind === 'patch_embed')
  if (patchLn) {
    const pStr = v.patch_size ? `${v.patch_size}×${v.patch_width ?? v.patch_size}` : 'conv'
    const tokLine = v.num_vision_tokens != null ? `${v.num_vision_tokens} tokens` : 'dynamic tokens'
    callouts.push({
      x: 18,
      y: patchLn.y + 18,
      lines: [
        [['Patch ', ''], [pStr, 'accent']],
        [[tokLine, 'accent'], [' · D_v=', ''], [String(v.hidden_size), 'accent']],
      ],
      targetX: patchLn.leftX,
      targetY: patchLn.y + 24,
    })
  }
  if (stackRes.attnLayouted) {
    const attnCalloutLines: [string, string][][] = [
      [[`${v.attention.num_heads} `, 'accent'], ['heads · Bidirectional', '']],
      [['All-to-all patch attention', 'accent']],
    ]
    if (v.attention.window_size) {
      attnCalloutLines.push([['Window ', ''], [`${v.attention.window_size}px`, 'accent']])
    }
    callouts.push({
      x: magnifiedInsets.length > 0 ? 18 : cx + 310,
      y: stackRes.attnLayouted.y + 28,
      lines: attnCalloutLines,
      targetX: magnifiedInsets.length > 0 ? blkX : stackRes.attnLayouted.rightX,
      targetY: stackRes.attnLayouted.y + 44,
    })
  }

  const hasMagnified = magnifiedInsets.length > 0
  const maxInsetBot = magnifiedInsets.reduce((m, mi) => Math.max(m, mi.y + mi.height), 0)
  const totalWidth = hasMagnified ? 1600 : 1080
  const totalHeight = Math.max(imgY + 150, maxInsetBot + 90)

  return {
    width: totalWidth,
    height: totalHeight,
    viewBox: `0 0 ${totalWidth} ${totalHeight}`,
    modality: 'vision',
    rootNodes,
    allNodes,
    residualRails: stackRes.residualRails,
    spineEdges,
    internalEdges,
    magnifiedInsets,
    callouts,
    visionOuterContainer: {
      x: outerX,
      y: outerTop,
      w: outerW,
      h: outerBot - outerTop,
      label: 'Vision Transformer Encoder',
    },
    visionRepeatedBlockContainer: {
      x: blkX,
      y: blkTop,
      w: blkW,
      h: stackRes.blkBot - blkTop,
      numLayers: v.num_layers,
      label: `${v.num_layers} × Vision Encoder blocks (Bidirectional)`,
    },
  }
}

export function solveSpineLayout(input: LayoutSolverInput): DiagramLayout {
  const { root, spec, state } = input
  const { preset, expandedIds, focusedNodeId, activeStage } = state

  if (focusedNodeId) {
    const focusTarget = findNodeById(root, focusedNodeId)
    if (focusTarget) return solveFocusLayout(focusTarget, spec, state)
  }

  if (spec.modality === 'structural' && spec.structural) {
    return computeStructuralDiagramLayout(root, spec, state)
  }

  if (spec.modality === 'vision' && spec.vision) {
    return solvePureVisionSpine(root, spec, state)
  }

  const allNodes = new Map<string, LayoutedNode>()
  const layerBlock = findDeepNode(root, n => n.kind === 'layer_block')
  const childrenList: SemanticNode[] = layerBlock?.children || []

  const cx = TCX
  const blkW = BLK_W
  const outerW = OUTER_W
  const blkX = cx - blkW / 2
  const outerX = cx - outerW / 2

  const headNode = root.children?.find(c => c.kind === 'lm_head')
  const headW = 310
  const headH = 52
  const layoutedHead = makeLayouted(
    headNode || { id: 'lm_head', kind: 'lm_head', label: 'Linear output layer', is_expandable: false, default_detail_level: 1 },
    cx,
    261,
    headW,
    headH,
    false
  )
  layoutedHead.is_expandable = false
  allNodes.set(layoutedHead.id, layoutedHead)

  const finNorm = root.children?.find(c => c.kind === 'final_norm')
  const hasFinNorm = Boolean(finNorm) || spec.modality !== 'encoder_only'
  const finY = 261 + headH + 38
  const finW = 260
  const finH = 50
  const layoutedFinNorm = hasFinNorm
    ? makeLayouted(
        finNorm || {
          id: 'final_norm',
          kind: 'final_norm',
          label: spec.norm_type === 'rmsnorm' ? 'Final RMSNorm' : 'Final LayerNorm',
          is_expandable: false,
          default_detail_level: 1,
        },
        cx,
        finY,
        finW,
        finH,
        false
      )
    : undefined
  if (layoutedFinNorm) allNodes.set(layoutedFinNorm.id, layoutedFinNorm)

  const blkTop = hasFinNorm ? finY + finH + 42 : 261 + headH + 42
  const blockStack = layoutBlockStack({
    childrenList,
    cx,
    blkTop,
    blkW,
    normMode: spec.norm_mode,
    allNodes,
    state,
    isVisionBlock: false,
  })
  const blkBot = blockStack.blkBot
  const blkH = blkBot - blkTop

  const internalEdges: DataflowEdge[] = []
  const magnifiedInsets: MagnifiedInset[] = []
  const insetX = 840
  const insetW = 700

  const ffnSemantic = childrenList.find(c => c.kind === 'ffn' || c.kind === 'moe')
  const attnSemantic = childrenList.find(c => c.kind === 'attention')

  if (blockStack.ffnLayouted?.isExpanded && ffnSemantic?.children) {
    const isMoeBlock = ffnSemantic.kind === 'moe'
    pushMagnifiedInset({
      insets: magnifiedInsets,
      internalEdges,
      allNodes,
      spec,
      preset,
      expandedIds,
      insetX,
      insetW,
      initialTopY: 240,
      sourceNode: blockStack.ffnLayouted,
      sourceSemantic: ffnSemantic,
      sourceRightX: blkX + blkW,
      kind: isMoeBlock ? 'moe' : 'ffn',
      id: 'ffn_magnified_inset',
      title: isMoeBlock
        ? `▲ Mixture-of-Experts (${preset === 3 ? 'Deep Operations' : 'Expanded'})`
        : `▲ ${spec.is_gated_mlp === false ? '2-Layer MLP' : spec.activation.toLowerCase().includes('gelu') ? 'GeGLU Feed-Forward' : 'SwiGLU Feed-Forward'} (${preset === 3 ? 'Deep Operations' : 'Expanded'})`,
    })
  }

  if (blockStack.attnLayouted?.isExpanded && attnSemantic?.children) {
    pushMagnifiedInset({
      insets: magnifiedInsets,
      internalEdges,
      allNodes,
      spec,
      preset,
      expandedIds,
      insetX,
      insetW,
      initialTopY: 560,
      sourceNode: blockStack.attnLayouted,
      sourceSemantic: attnSemantic,
      sourceRightX: blkX + blkW,
      kind: 'attention',
      id: 'attn_magnified_inset',
      title: `▲ Self-Attention Mechanism (${preset === 3 ? 'Deep Operations' : 'Expanded'})`,
    })
  }

  const embNode = root.children?.find(c => c.kind === 'embedding')
  const posEmbNode = root.children?.find(c => c.kind === 'pos_embedding')
  const embTop = blkBot + 52
  const embW = posEmbNode ? 250 : 340
  const embH = 52
  const embCx = posEmbNode ? cx - 140 : cx
  const layoutedEmb = makeLayouted(
    embNode || { id: 'embed_tokens', kind: 'embedding', label: 'Token embedding layer', is_expandable: false, default_detail_level: 1 },
    embCx,
    embTop,
    embW,
    embH,
    false
  )
  layoutedEmb.is_expandable = false
  allNodes.set(layoutedEmb.id, layoutedEmb)

  let layoutedPosEmb: LayoutedNode | undefined
  if (posEmbNode) {
    layoutedPosEmb = makeLayouted(posEmbNode, cx + 150, embTop, 250, embH, false)
    allNodes.set(layoutedPosEmb.id, layoutedPosEmb)
  }

  const outerTop = layoutedHead.topY - 34
  const outerBot = embTop + embH + 38
  const outerH = outerBot - outerTop

  const tokY = outerBot + 66
  const tokW = 250
  const tokH = 50
  const layoutedTok = makeLayouted(
    { id: 'tokens_io', kind: 'tokenized_text', label: 'Tokenized text', is_expandable: false, default_detail_level: 1 },
    cx,
    tokY,
    tokW,
    tokH,
    false
  )
  allNodes.set(layoutedTok.id, layoutedTok)

  const spineEdges: DataflowEdge[] = [
    ...(layoutedFinNorm
      ? [{ fromId: layoutedFinNorm.id, toId: layoutedHead.id, fromX: cx, fromY: layoutedFinNorm.topY, toX: cx, toY: layoutedHead.bottomY + 3 }]
      : []),
    ...blockStack.spineEdges,
  ]
  const topBlockNode = blockStack.layoutedChildren[0]
  const botBlockNode = blockStack.layoutedChildren.find(n => n.kind === 'ple_update') ?? blockStack.layoutedChildren[blockStack.layoutedChildren.length - 1]
  if (topBlockNode) {
    const topTarget = layoutedFinNorm ?? layoutedHead
    spineEdges.push({ fromId: topBlockNode.id, toId: topTarget.id, fromX: cx, fromY: topBlockNode.topY - 12, toX: cx, toY: topTarget.bottomY + 3 })
  }
  if (botBlockNode) {
    spineEdges.push({ fromId: layoutedEmb.id, toId: botBlockNode.id, fromX: layoutedEmb.cx, fromY: layoutedEmb.topY, toX: cx, toY: botBlockNode.bottomY + 3 })
    if (layoutedPosEmb) {
      spineEdges.push({ fromId: layoutedPosEmb.id, toId: botBlockNode.id, fromX: layoutedPosEmb.cx, fromY: layoutedPosEmb.topY, toX: cx + 20, toY: botBlockNode.bottomY + 3 })
    }
  }
  spineEdges.push({ fromId: layoutedTok.id, toId: layoutedEmb.id, fromX: cx, fromY: layoutedTok.topY, toX: layoutedEmb.cx, toY: layoutedEmb.bottomY + 4 })
  if (layoutedPosEmb) {
    spineEdges.push({ fromId: layoutedTok.id, toId: layoutedPosEmb.id, fromX: cx + 24, fromY: layoutedTok.topY, toX: layoutedPosEmb.cx, toY: layoutedPosEmb.bottomY + 4 })
  }

  const hasMagnified = magnifiedInsets.length > 0
  const isMoeOverview = Boolean(blockStack.ffnLayouted?.kind === 'moe' && !blockStack.ffnLayouted.isExpanded)
  const totalWidth = hasMagnified ? 1600 : isMoeOverview ? 1540 : 1100
  const maxInsetBottom = magnifiedInsets.reduce((m, mi) => Math.max(m, mi.y + mi.height), 0)
  const towerBottom = tokY + tokH + 145
  const totalHeight = hasMagnified ? Math.max(towerBottom + 120, maxInsetBottom + 90) : towerBottom

  const callouts: DiagramLayout['callouts'] = []
  if (spec.vocab_size && !(spec.modality === 'encoder_only' && spec.encoder_head_type !== 'masked_lm') && !spec.domainClassification?.subfamilyId?.startsWith('time_series.')) {
    callouts.push({
      x: cx + 210,
      y: Math.max(128, layoutedHead.topY - 96),
      lines: [[['Vocabulary size of ', ''], [vocabStr(spec.vocab_size), 'accent']]],
      targetX: cx + 145,
      targetY: layoutedHead.y + 18,
    })
  }

  const a = spec.attention
  const headLines: [string, string][][] = [[[`${a.num_heads} `, 'accent'], ['heads', '']]]
  if (a.kind === 'GQA' || a.kind === 'MQA') {
    headLines.push([[`${a.num_kv_heads} `, 'accent'], ['KV groups', '']])
  }
  if (a.sliding_window && (!spec.layer_types || spec.layer_types[state.selectedLayer] === 'sliding_attention')) {
    headLines.push([['sliding window of ', ''], [fmtCount(a.sliding_window), 'accent'], [' tokens', '']])
  }
  if (a.qk_norm) {
    headLines.push([['QK-Norm on queries & keys', '']])
  }
  if (spec.positional === 'alibi') {
    headLines.push([['ALiBi positional bias', '']])
  }

  if (blockStack.attnLayouted) {
    if (hasMagnified) {
      const calloutH = headLines.length * 20
      callouts.push({
        x: 18,
        y: Math.max(blkTop + 28, blockStack.attnLayouted.y - calloutH - 16),
        lines: headLines,
        targetX: blockStack.attnLayouted.leftX,
        targetY: blockStack.attnLayouted.y + 18,
      })
    } else {
      callouts.push({
        x: cx + 335,
        y: embTop + 44,
        lines: headLines,
        targetX: cx + 152,
        targetY: blockStack.attnLayouted.bottomY - 8,
      })
    }
  }

  if (spec.context_length && blockStack.attnLayouted) {
    callouts.push({
      x: 18,
      y: blkBot + 72,
      lines: [
        [['Supported', '']],
        [['context length', '']],
        [['of ', ''], [ctxStr(spec.context_length), 'accent'], [' tokens', '']],
      ],
      targetX: usesRope(spec, state.selectedLayer) ? 40 : layoutedEmb.leftX,
      targetY: usesRope(spec, state.selectedLayer) ? blockStack.attnLayouted.y + blockStack.attnLayouted.height / 2 + 20 : embTop + 30,
    })
  }

  const rootNodes: LayoutedNode[] = [
    layoutedHead,
    ...(layoutedFinNorm ? [layoutedFinNorm] : []),
    ...blockStack.layoutedChildren,
    layoutedEmb,
  ]
  if (layoutedPosEmb) rootNodes.push(layoutedPosEmb)
  rootNodes.push(layoutedTok)

  void activeStage

  return {
    width: totalWidth,
    height: totalHeight,
    viewBox: `0 0 ${totalWidth} ${totalHeight}`,
    modality: spec.modality,
    rootNodes,
    allNodes,
    residualRails: blockStack.residualRails,
    spineEdges,
    internalEdges,
    magnifiedInsets,
    callouts,
    outerContainer: {
      x: outerX,
      y: outerTop,
      w: outerW,
      h: outerH,
    },
    repeatedBlockContainer: {
      x: blkX,
      y: blkTop,
      w: blkW,
      h: blkH,
      numLayers: spec.num_layers,
      label: `${spec.num_layers} × ${spec.modality === 'encoder_only' ? 'Encoder' : 'Decoder'} blocks${
        spec.norm_mode === 'sandwich'
          ? ' · 4-Norm Sandwich'
          : spec.norm_mode === 'post'
            ? ' · Post-Norm'
            : spec.norm_mode === 'parallel'
              ? ' · Parallel'
              : ''
      }${spec.attention?.sliding_window && spec.layer_types ? ' · Hybrid Sliding/Full' : ''}`,
    },
  }
}

export const SPINE_SOLVER: LayoutSolver = {
  id: 'spine',
  displayName: 'Sequential Spine Block Stack',
  supportedModalities: ['llm', 'encoder_only', 'vision', 'structural'],
  solve: solveSpineLayout,
}
