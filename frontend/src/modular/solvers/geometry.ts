/**
 * Shared 2D Port Measurement, Inset Internals, Residual/Skip Rail Routing,
 * Focus Layout, and Composable DAG Geometry (`src/modular/solvers/geometry.ts`).
 *
 * Preserves 100% Raschka visual token, coordinate, inset, and callout parity.
 */
import type {
  DataflowEdge,
  DetailPreset,
  DiagramLayout,
  DiagramStage,
  LayoutedNode,
  MagnifiedInset,
  SemanticNode,
  WorkspaceState,
} from '../../engine/semantic/types'
import type { ArchSpec } from '../../engine/spec'
import type { LayoutSolverInput, MeasuredBlock, NamedPort, RailRoute } from './types'

export const TCX = 470
export const OUTER_W = 640
export const BLK_W = 510

export function vocabStr(n: number): string {
  if (n < 1000) return n.toLocaleString()
  return `${Math.round(n / 1000)}k`
}

export function ctxStr(n: number): string {
  if (n >= 16384 && n % 1024 === 0) {
    return `${Math.floor(n / 1024)}k`
  }
  return n.toLocaleString()
}

export function fmtShortParams(n: number | null): string | null {
  if (!n || n <= 0) return null
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`
  return String(n)
}

export function isNodeExpanded(
  nodeId: string,
  nodeKind: string,
  preset: DetailPreset,
  expandedIds: Set<string>,
  collapsedIds: Set<string>,
  activeStage?: DiagramStage
): boolean {
  if (collapsedIds.has(nodeId)) return false
  if (expandedIds.has(nodeId)) return true

  if (preset === 1) return false

  if (preset === 2 || preset === 3) {
    if (activeStage === 'vision') {
      return nodeKind === 'vision_attention' || nodeKind === 'vision_ffn'
    }
    if (activeStage === 'projector') {
      return nodeKind === 'projector'
    }
    if (activeStage === 'text') {
      return (
        nodeKind === 'attention' ||
        nodeKind === 'cross_attention' ||
        nodeKind === 'ffn' ||
        nodeKind === 'moe'
      )
    }
    if (
      nodeKind === 'attention' ||
      nodeKind === 'cross_attention' ||
      nodeKind === 'ffn' ||
      nodeKind === 'moe' ||
      nodeKind === 'projector' ||
      nodeKind === 'vision_attention' ||
      nodeKind === 'vision_ffn'
    ) {
      return true
    }
    if (preset === 3) {
      return nodeKind === 'q_proj' || nodeKind === 'gate_proj' || nodeKind === 'moe_expert_group'
    }
  }
  return false
}

export function makeLayouted(
  node: SemanticNode,
  cx: number,
  y: number,
  w: number,
  h: number,
  isExpanded = false,
  children?: LayoutedNode[]
): LayoutedNode {
  const { children: _c, ...props } = node
  return {
    ...props,
    x: cx - w / 2,
    y,
    width: w,
    height: h,
    isExpanded,
    children,
    cx,
    topY: y,
    bottomY: y + h,
    leftX: cx - w / 2,
    rightX: cx + w / 2,
  }
}

export function measureBlockWithPorts(
  node: SemanticNode,
  cx: number,
  y: number,
  w: number,
  h: number,
  isExpanded = false,
  children?: LayoutedNode[]
): MeasuredBlock {
  const layouted = makeLayouted(node, cx, y, w, h, isExpanded, children)
  const midY = y + h / 2
  const ports: Record<string, NamedPort> = {
    in: { name: 'in', side: 'bottom', x: layouted.cx, y: layouted.bottomY },
    out: { name: 'out', side: 'top', x: layouted.cx, y: layouted.topY },
    left: { name: 'left', side: 'left', x: layouted.leftX, y: midY },
    right: { name: 'right', side: 'right', x: layouted.rightX, y: midY },
    cond: { name: 'cond', side: 'left', x: layouted.leftX, y: midY },
    residual_out: { name: 'residual_out', side: 'right', x: layouted.rightX, y: midY },
  }
  return { node: layouted, ports }
}

export function railRouteToEdge(route: RailRoute): DataflowEdge {
  return {
    fromId: route.fromId,
    toId: route.toId,
    fromX: route.fromX,
    fromY: route.fromY,
    toX: route.toX,
    toY: route.toY,
    label: route.label,
    style: route.style,
  }
}

export function railRouteToSkipRail(
  route: RailRoute
): NonNullable<DiagramLayout['skipRails']>[number] {
  return {
    fromX: route.fromX,
    fromY: route.fromY,
    railX: route.railX ?? Math.max(route.fromX, route.toX) + 32,
    toX: route.toX,
    toY: route.toY,
    label: route.label,
  }
}

export function findDeepNode(
  root: SemanticNode,
  predicate: (n: SemanticNode) => boolean
): SemanticNode | undefined {
  if (predicate(root)) return root
  if (root.children) {
    for (const ch of root.children) {
      const hit = findDeepNode(ch, predicate)
      if (hit) return hit
    }
  }
  return undefined
}

export function findNodeById(root: SemanticNode, targetId: string): SemanticNode | null {
  if (root.id === targetId) return root
  for (const ch of root.children ?? []) {
    const found = findNodeById(ch, targetId)
    if (found) return found
  }
  return null
}

/**
 * Layout internal computational graph for Attention (MHA / GQA / MQA / MLA / Vision Bidir / Cross-Attn)
 */
export function layoutAttentionInternals(
  attnNode: SemanticNode,
  spec: ArchSpec,
  cx: number,
  topY: number,
  preset: DetailPreset,
  expandedIds: Set<string>,
  allNodes: Map<string, LayoutedNode>,
  width = 700
): { height: number; width: number; children: LayoutedNode[]; edges: DataflowEdge[] } {
  const children = attnNode.children || []
  const layoutedChildren: LayoutedNode[] = []
  const edges: DataflowEdge[] = []
  const isDeep = preset === 3 || children.some(c => expandedIds.has(c.id))
  const isMLA =
    attnNode.kind === 'attention' &&
    spec.attention?.kind === 'MLA' &&
    children.some(c => c.kind === 'mla_latent')

  function addNode(node: SemanticNode, nCx: number, nY: number, nW: number, nH: number): LayoutedNode {
    const ln = makeLayouted(
      {
        ...node,
        is_expandable: node.is_expandable && preset < 3 && !isMLA,
      },
      nCx,
      nY,
      nW,
      nH,
      expandedIds.has(node.id)
    )
    layoutedChildren.push(ln)
    allNodes.set(ln.id, ln)
    return ln
  }

  if (isMLA) {
    const qaNode = children.find(c => c.id.endsWith('_qa'))
    const qaNormNode = children.find(c => c.id.endsWith('_qa_norm'))
    const qbNode = children.find(c => c.id.endsWith('_qb'))
    const kvaNode = children.find(c => c.id.endsWith('_kva'))
    const kvaNormNode = children.find(c => c.id.endsWith('_kva_norm'))
    const kvbNode = children.find(c => c.id.endsWith('_kvb'))
    const decRopeNode = children.find(c => c.kind === 'decoupled_rope')
    const scoresNode = children.find(c => c.kind === 'attn_scores')
    const softmaxNode = children.find(c => c.kind === 'softmax_op')
    const ctxNode = children.find(c => c.kind === 'attn_context')
    const oNode = children.find(c => c.kind === 'o_proj')

    let curY = topY + 14
    const oLn = oNode ? addNode(oNode, cx, curY, 630, 44) : undefined
    if (oLn) curY += 44 + 18

    const ctxLn = isDeep && ctxNode ? addNode(ctxNode, cx, curY, 540, 38) : undefined
    if (ctxLn) curY += 38 + 18

    const softmaxLn = isDeep && softmaxNode ? addNode(softmaxNode, cx, curY, 480, 38) : undefined
    if (softmaxLn) curY += 38 + 18

    const scoresLn = isDeep && scoresNode ? addNode(scoresNode, cx, curY, 480, 38) : undefined
    if (scoresLn) curY += 38 + 18

    const ropeLn = decRopeNode ? addNode(decRopeNode, cx, curY, 460, 38) : undefined
    if (ropeLn) curY += 38 + 18

    let qbLn: LayoutedNode | undefined
    let kvbLn: LayoutedNode | undefined
    if (qbNode || kvbNode) {
      if (qbNode) qbLn = addNode(qbNode, cx - 160, curY, 305, 44)
      if (kvbNode) kvbLn = addNode(kvbNode, cx + 160, curY, 305, 44)
      curY += 44 + 18
    }

    let qaNormLn: LayoutedNode | undefined
    let kvaNormLn: LayoutedNode | undefined
    if (qaNormNode || kvaNormNode) {
      if (qaNormNode) qaNormLn = addNode(qaNormNode, cx - 160, curY, 305, 38)
      if (kvaNormNode) kvaNormLn = addNode(kvaNormNode, cx + 160, curY, 305, 38)
      curY += 38 + 18
    }

    let qaLn: LayoutedNode | undefined
    let kvaLn: LayoutedNode | undefined
    if (qaNode || kvaNode) {
      if (qaNode) qaLn = addNode(qaNode, cx - 160, curY, 305, 44)
      if (kvaNode) kvaLn = addNode(kvaNode, cx + 160, curY, 305, 44)
      curY += 44 + 14
    }

    const height = curY - topY + 12

    if (qaLn && qaNormLn) edges.push({ fromId: qaLn.id, toId: qaNormLn.id, fromX: qaLn.cx, fromY: qaLn.topY, toX: qaNormLn.cx, toY: qaNormLn.bottomY })
    if (qaNormLn && qbLn) edges.push({ fromId: qaNormLn.id, toId: qbLn.id, fromX: qaNormLn.cx, fromY: qaNormLn.topY, toX: qbLn.cx, toY: qbLn.bottomY })
    else if (qaLn && qbLn) edges.push({ fromId: qaLn.id, toId: qbLn.id, fromX: qaLn.cx, fromY: qaLn.topY, toX: qbLn.cx, toY: qbLn.bottomY })

    if (kvaLn && kvaNormLn) edges.push({ fromId: kvaLn.id, toId: kvaNormLn.id, fromX: kvaLn.cx, fromY: kvaLn.topY, toX: kvaNormLn.cx, toY: kvaNormLn.bottomY })
    if (kvaNormLn && kvbLn) edges.push({ fromId: kvaNormLn.id, toId: kvbLn.id, fromX: kvaNormLn.cx, fromY: kvaNormLn.topY, toX: kvbLn.cx, toY: kvbLn.bottomY })

    if (qbLn && ropeLn) edges.push({ fromId: qbLn.id, toId: ropeLn.id, fromX: qbLn.cx, fromY: qbLn.topY, toX: ropeLn.cx - 80, toY: ropeLn.bottomY })
    if (kvbLn && ropeLn) edges.push({ fromId: kvbLn.id, toId: ropeLn.id, fromX: kvbLn.cx, fromY: kvbLn.topY, toX: ropeLn.cx + 80, toY: ropeLn.bottomY })

    const topSource = ropeLn ?? qbLn ?? kvbLn
    if (scoresLn && softmaxLn && ctxLn && oLn) {
      if (ropeLn) edges.push({ fromId: ropeLn.id, toId: scoresLn.id, fromX: ropeLn.cx, fromY: ropeLn.topY, toX: scoresLn.cx, toY: scoresLn.bottomY })
      edges.push({ fromId: scoresLn.id, toId: softmaxLn.id, fromX: scoresLn.cx, fromY: scoresLn.topY, toX: softmaxLn.cx, toY: softmaxLn.bottomY })
      edges.push({ fromId: softmaxLn.id, toId: ctxLn.id, fromX: softmaxLn.cx, fromY: softmaxLn.topY, toX: ctxLn.cx, toY: ctxLn.bottomY })
      edges.push({ fromId: ctxLn.id, toId: oLn.id, fromX: ctxLn.cx, fromY: ctxLn.topY, toX: oLn.cx, toY: oLn.bottomY })
    } else if (topSource && oLn) {
      edges.push({ fromId: topSource.id, toId: oLn.id, fromX: topSource.cx, fromY: topSource.topY, toX: oLn.cx, toY: oLn.bottomY })
    }

    return { height, width, children: layoutedChildren, edges }
  }

  if (children[0]?.kind === 'attention_internals') {
    let next: LayoutedNode | undefined
    for (const node of [...children].reverse()) {
      const current = addNode(node, cx, topY + 16 + layoutedChildren.length * 68, Math.min(590, width - 32), 48)
      if (next) edges.push({ fromId: current.id, toId: next.id, fromX: cx, fromY: current.topY, toX: cx, toY: next.bottomY })
      next = current
    }
    return { height: children.length * 68 + 16, width, children: layoutedChildren, edges }
  }

  const qkvNode = children.find(c => c.kind === 'qkv_fused' || c.kind === 'vision_qkv_fused')
  const qNode = children.find(c => c.kind === 'q_proj')
  const kNode = children.find(c => c.kind === 'k_proj')
  const vNode = children.find(c => c.kind === 'v_proj')
  const oNode = children.find(c => c.kind === 'o_proj')
  const crossGateNode = children.find(c => c.kind === 'cross_gate')
  const ropeNode = children.find(c => c.kind === 'rope_op' || c.kind === 'mrope_op' || c.kind === 'rope_2d_op')
  const qkNormNode = children.find(c => c.kind === 'qk_norm')
  const scoresNode = children.find(c => c.kind === 'attn_scores')
  const softmaxNode = children.find(c => c.kind === 'softmax_op' || c.kind === 'softmax_bidir_op')
  const ctxNode = children.find(c => c.kind === 'attn_context')

  let curY = topY + 14
  const gateLn = crossGateNode ? addNode(crossGateNode, cx, curY, 420, 38) : undefined
  if (gateLn) curY += 38 + 18

  const oLn = oNode ? addNode(oNode, cx, curY, 630, 46) : undefined
  if (oLn) curY += 46 + (isDeep ? 22 : 36)

  const ctxLn = isDeep && ctxNode ? addNode(ctxNode, cx, curY, 540, 40) : undefined
  if (ctxLn) curY += 40 + 18

  const softmaxLn = isDeep && softmaxNode ? addNode(softmaxNode, cx - 105, curY, 420, 40) : undefined
  if (softmaxLn) curY += 40 + 18

  const scoresLn = isDeep && scoresNode ? addNode(scoresNode, cx - 105, curY, 420, 40) : undefined
  if (scoresLn) curY += 40 + 18

  const ropeLn = ropeNode ? addNode(ropeNode, cx - 105, curY, 415, 40) : undefined
  if (ropeLn) curY += 40 + (isDeep ? 22 : 30)

  const qkNormLn = qkNormNode ? addNode(qkNormNode, cx - 105, curY, 415, 40) : undefined
  if (qkNormLn) curY += 40 + (isDeep ? 22 : 32)

  let qLn: LayoutedNode | undefined
  let kLn: LayoutedNode | undefined
  let vLn: LayoutedNode | undefined
  let qkvLn: LayoutedNode | undefined

  if (qkvNode) {
    qkvLn = addNode(qkvNode, cx, curY, 630, 48)
  } else {
    qLn = qNode ? addNode(qNode, cx - 212, curY, 204, 48) : undefined
    kLn = kNode ? addNode(kNode, cx, curY, 204, 48) : undefined
    vLn = vNode ? addNode(vNode, cx + 212, curY, 204, 48) : undefined
  }

  const bottomEdge = qkvLn?.bottomY ?? qLn?.bottomY ?? curY + 48
  const height = bottomEdge - topY + 16

  const qkTarget = qkNormLn ?? ropeLn ?? scoresLn ?? oLn
  const vTarget = ctxLn ?? oLn

  if (qkvLn) {
    if (qkTarget) {
      edges.push({ fromId: qkvLn.id, toId: qkTarget.id, fromX: qkvLn.cx - 120, fromY: qkvLn.topY, toX: qkTarget.cx - 40, toY: qkTarget.bottomY, label: 'Q, K' })
    }
    if (vTarget) {
      edges.push({ fromId: qkvLn.id, toId: vTarget.id, fromX: qkvLn.cx + 212, fromY: qkvLn.topY, toX: vTarget.cx + 212, toY: vTarget.bottomY, label: 'V' })
    }
  } else {
    if (qLn && qkTarget) {
      edges.push({ fromId: qLn.id, toId: qkTarget.id, fromX: qLn.cx, fromY: qLn.topY, toX: qkTarget.cx - 80, toY: qkTarget.bottomY, label: 'Q' })
    }
    if (kLn && qkTarget) {
      edges.push({ fromId: kLn.id, toId: qkTarget.id, fromX: kLn.cx, fromY: kLn.topY, toX: qkTarget.cx + 80, toY: qkTarget.bottomY, label: 'K' })
    }
    if (vLn && vTarget) {
      edges.push({ fromId: vLn.id, toId: vTarget.id, fromX: vLn.cx, fromY: vLn.topY, toX: vTarget.cx + 212, toY: vTarget.bottomY, label: 'V' })
    }
  }

  if (qkNormLn && ropeLn) {
    edges.push({ fromId: qkNormLn.id, toId: ropeLn.id, fromX: qkNormLn.cx, fromY: qkNormLn.topY, toX: ropeLn.cx, toY: ropeLn.bottomY, label: 'Normalized Q, K' })
  }

  const postPosNode = ropeLn ?? qkNormLn
  if (isDeep && scoresLn && softmaxLn && ctxLn && oLn) {
    if (postPosNode) {
      edges.push({ fromId: postPosNode.id, toId: scoresLn.id, fromX: postPosNode.cx, fromY: postPosNode.topY, toX: scoresLn.cx, toY: scoresLn.bottomY })
    }
    edges.push({ fromId: scoresLn.id, toId: softmaxLn.id, fromX: scoresLn.cx, fromY: scoresLn.topY, toX: softmaxLn.cx, toY: softmaxLn.bottomY })
    edges.push({ fromId: softmaxLn.id, toId: ctxLn.id, fromX: softmaxLn.cx, fromY: softmaxLn.topY, toX: ctxLn.cx, toY: ctxLn.bottomY })
    edges.push({ fromId: ctxLn.id, toId: oLn.id, fromX: ctxLn.cx, fromY: ctxLn.topY, toX: oLn.cx, toY: oLn.bottomY })
  } else if (postPosNode && oLn) {
    edges.push({ fromId: postPosNode.id, toId: oLn.id, fromX: postPosNode.cx, fromY: postPosNode.topY, toX: postPosNode.cx, toY: oLn.bottomY, label: 'Attn Matrix' })
  }

  if (oLn && gateLn) {
    edges.push({ fromId: oLn.id, toId: gateLn.id, fromX: oLn.cx, fromY: oLn.topY, toX: gateLn.cx, toY: gateLn.bottomY })
  }

  return { height, width, children: layoutedChildren, edges }
}

/**
 * Layout internal computational graph for FFN (MoE | Fused Gate-Up | SwiGLU | 2-Layer MLP)
 */
export function layoutFfnInternals(
  ffnNode: SemanticNode,
  _spec: ArchSpec,
  cx: number,
  topY: number,
  preset: DetailPreset,
  expandedIds: Set<string>,
  allNodes: Map<string, LayoutedNode>,
  width = 700
): { height: number; width: number; children: LayoutedNode[]; edges: DataflowEdge[] } {
  const children = ffnNode.children || []
  const layoutedChildren: LayoutedNode[] = []
  const edges: DataflowEdge[] = []
  const isDeep = preset === 3 || children.some(c => expandedIds.has(c.id))
  const isMoeBlock = ffnNode.kind === 'moe'

  function addNode(node: SemanticNode, nCx: number, nY: number, nW: number, nH: number): LayoutedNode {
    const ln = makeLayouted(
      {
        ...node,
        is_expandable: node.is_expandable && preset < 3 && !isMoeBlock,
      },
      nCx,
      nY,
      nW,
      nH,
      expandedIds.has(node.id)
    )
    layoutedChildren.push(ln)
    allNodes.set(ln.id, ln)
    return ln
  }

  if (isMoeBlock) {
    const routerNode = children.find(c => c.kind === 'moe_router')
    const expNode = children.find(c => c.kind === 'moe_expert_group')
    const sharedNode = children.find(c => c.kind === 'moe_shared')
    const gateUpNode = children.find(c => c.id.endsWith('_moe_expert_gate_up'))
    const actNode = children.find(c => c.id.endsWith('_moe_expert_act'))
    const downNode = children.find(c => c.id.endsWith('_moe_expert_down'))
    const combineNode = children.find(c => c.id.endsWith('_moe_combine'))
    const hasDeepOps = Boolean(isDeep && gateUpNode && downNode && combineNode)

    if (hasDeepOps) {
      const hasShared = Boolean(sharedNode)
      const leftCx = hasShared ? cx - 165 : cx
      const rightCx = cx + 165
      const colW = hasShared ? 310 : 630

      let curY = topY + 14
      const combineLn = combineNode ? addNode(combineNode, cx, curY, 630, 44) : undefined
      if (combineLn) curY += 44 + 22

      const downLn = downNode ? addNode(downNode, leftCx, curY, colW, 46) : undefined
      if (downLn) curY += 46 + 18

      const actLn = actNode ? addNode(actNode, leftCx, curY, hasShared ? 290 : 440, 38) : undefined
      if (actLn) curY += 38 + 18

      const gateUpLn = gateUpNode ? addNode(gateUpNode, leftCx, curY, colW, 46) : undefined
      if (gateUpLn) curY += 46 + 22

      const routerLn = routerNode ? addNode(routerNode, leftCx, curY, colW, 44) : undefined
      if (routerLn) curY += 44 + 14

      let sharedLn: LayoutedNode | undefined
      if (sharedNode && downLn && gateUpLn) {
        const sharedY = Math.round((downLn.y + gateUpLn.bottomY) / 2 - 27)
        sharedLn = addNode(sharedNode, rightCx, sharedY, colW, 54)
      }

      if (routerLn && gateUpLn) {
        edges.push({
          fromId: routerLn.id,
          toId: gateUpLn.id,
          fromX: leftCx,
          fromY: routerLn.topY,
          toX: leftCx,
          toY: gateUpLn.bottomY,
          label: 'Top-K Weights',
        })
      }
      if (gateUpLn && actLn) {
        edges.push({ fromId: gateUpLn.id, toId: actLn.id, fromX: leftCx, fromY: gateUpLn.topY, toX: leftCx, toY: actLn.bottomY })
      }
      if (actLn && downLn) {
        edges.push({ fromId: actLn.id, toId: downLn.id, fromX: leftCx, fromY: actLn.topY, toX: leftCx, toY: downLn.bottomY })
      }
      if (downLn && combineLn) {
        edges.push({
          fromId: downLn.id,
          toId: combineLn.id,
          fromX: leftCx,
          fromY: downLn.topY,
          toX: hasShared ? leftCx : cx,
          toY: combineLn.bottomY,
        })
      }
      if (sharedLn && combineLn) {
        edges.push({
          fromId: sharedLn.id,
          toId: combineLn.id,
          fromX: rightCx,
          fromY: sharedLn.topY,
          toX: rightCx,
          toY: combineLn.bottomY,
          label: 'Always Active',
        })
      }

      const height = curY - topY + 12
      return { height, width, children: layoutedChildren, edges }
    }

    if (sharedNode) {
      const leftCx = cx - 165
      const rightCx = cx + 165
      const colW = 310

      let curY = topY + 14
      const expLn = expNode ? addNode(expNode, leftCx, curY, colW, 54) : undefined
      const sharedLn = addNode(sharedNode, rightCx, curY, colW, 54)
      if (expLn || sharedLn) curY += 54 + 26
      const routerLn = routerNode ? addNode(routerNode, leftCx, curY, colW, 46) : undefined
      if (routerLn) curY += 46 + 16
      const height = curY - topY + 12

      if (routerLn && expLn) {
        edges.push({
          fromId: routerLn.id,
          toId: expLn.id,
          fromX: leftCx,
          fromY: routerLn.topY,
          toX: leftCx,
          toY: expLn.bottomY,
          label: 'Routing Probabilities',
        })
      }

      return { height, width, children: layoutedChildren, edges }
    }

    let curY = topY + 14
    const expLn = expNode ? addNode(expNode, cx, curY, 630, 50) : undefined
    if (expLn) curY += 50 + 24
    const routerLn = routerNode ? addNode(routerNode, cx, curY, 630, 44) : undefined
    if (routerLn) curY += 44 + 16
    const height = curY - topY + 14

    if (routerLn && expLn) {
      edges.push({
        fromId: routerLn.id,
        toId: expLn.id,
        fromX: routerLn.cx,
        fromY: routerLn.topY,
        toX: expLn.cx,
        toY: expLn.bottomY,
        label: 'Routing Probabilities',
      })
    }

    return { height, width, children: layoutedChildren, edges }
  }

  const fc1Node = children.find(c => c.kind === 'fc1')
  const fc2Node = children.find(c => c.kind === 'fc2')
  const actNode = children.find(c => c.kind === 'act_op')

  if (fc1Node && fc2Node) {
    let curY = topY + 16
    const fc2Ln = addNode(fc2Node, cx, curY, 630, 48)
    curY += 48 + 24
    const actLn = isDeep && actNode ? addNode(actNode, cx, curY, 440, 40) : undefined
    if (actLn) curY += 40 + 24
    const fc1Ln = addNode(fc1Node, cx, curY, 630, 48)
    const height = fc1Ln.bottomY - topY + 16

    if (actLn) {
      edges.push({ fromId: fc1Ln.id, toId: actLn.id, fromX: fc1Ln.cx, fromY: fc1Ln.topY, toX: actLn.cx, toY: actLn.bottomY })
      edges.push({ fromId: actLn.id, toId: fc2Ln.id, fromX: actLn.cx, fromY: actLn.topY, toX: fc2Ln.cx, toY: fc2Ln.bottomY })
    } else {
      edges.push({ fromId: fc1Ln.id, toId: fc2Ln.id, fromX: fc1Ln.cx, fromY: fc1Ln.topY, toX: fc2Ln.cx, toY: fc2Ln.bottomY })
    }
    return { height, width, children: layoutedChildren, edges }
  }

  const fusedGateUpNode = children.find(c => c.kind === 'gate_up_fused')
  const downNode = children.find(c => c.kind === 'down_proj')
  const hadamardNode = children.find(c => c.kind === 'hadamard_op')

  if (fusedGateUpNode) {
    let curY = topY + 16
    const downLn = downNode ? addNode(downNode, cx, curY, 630, 48) : undefined
    if (downLn) curY += 48 + 22
    const hadLn = isDeep && hadamardNode ? addNode(hadamardNode, cx, curY, 440, 40) : undefined
    if (hadLn) curY += 40 + 22
    const fusedLn = addNode(fusedGateUpNode, cx, curY, 630, 48)
    const height = fusedLn.bottomY - topY + 16

    if (hadLn && downLn) {
      edges.push({ fromId: fusedLn.id, toId: hadLn.id, fromX: fusedLn.cx, fromY: fusedLn.topY, toX: hadLn.cx, toY: hadLn.bottomY })
      edges.push({ fromId: hadLn.id, toId: downLn.id, fromX: hadLn.cx, fromY: hadLn.topY, toX: downLn.cx, toY: downLn.bottomY })
    } else if (downLn) {
      edges.push({ fromId: fusedLn.id, toId: downLn.id, fromX: fusedLn.cx, fromY: fusedLn.topY, toX: downLn.cx, toY: downLn.bottomY })
    }
    return { height, width, children: layoutedChildren, edges }
  }

  const gateNode = children.find(c => c.kind === 'gate_proj')
  const upNode = children.find(c => c.kind === 'up_proj')

  if (!isDeep) {
    let curY = topY + 16
    const downLn = downNode ? addNode(downNode, cx, curY, 630, 48) : undefined
    if (downLn) curY += 48 + 44
    const gateLn = gateNode ? addNode(gateNode, cx - 160, curY, 305, 48) : undefined
    const upLn = upNode ? addNode(upNode, cx + 160, curY, 305, 48) : undefined
    const height = (gateLn?.bottomY || curY + 48) - topY + 16

    if (gateLn && downLn) {
      edges.push({ fromId: gateLn.id, toId: downLn.id, fromX: gateLn.cx, fromY: gateLn.topY, toX: downLn.cx - 100, toY: downLn.bottomY, label: 'Gate' })
    }
    if (upLn && downLn) {
      edges.push({ fromId: upLn.id, toId: downLn.id, fromX: upLn.cx, fromY: upLn.topY, toX: downLn.cx + 100, toY: downLn.bottomY, label: 'Up' })
    }
    return { height, width, children: layoutedChildren, edges }
  }

  let curY = topY + 16
  const downLn = downNode ? addNode(downNode, cx, curY, 630, 46) : undefined
  if (downLn) curY += 46 + 22
  const hadamardLn = hadamardNode ? addNode(hadamardNode, cx, curY, 340, 38) : undefined
  if (hadamardLn) curY += 38 + 20
  const actLn = actNode ? addNode(actNode, cx - 160, curY, 305, 40) : undefined
  const upLn = upNode ? addNode(upNode, cx + 160, curY, 305, 48) : undefined
  curY += 40 + 20
  const gateLn = gateNode ? addNode(gateNode, cx - 160, curY, 305, 48) : undefined
  const height = (gateLn?.bottomY || curY + 48) - topY + 16

  if (gateLn && actLn) edges.push({ fromId: gateLn.id, toId: actLn.id, fromX: gateLn.cx, fromY: gateLn.topY, toX: actLn.cx, toY: actLn.bottomY })
  if (actLn && hadamardLn) edges.push({ fromId: actLn.id, toId: hadamardLn.id, fromX: actLn.cx, fromY: actLn.topY, toX: hadamardLn.cx - 80, toY: hadamardLn.bottomY })
  if (upLn && hadamardLn) edges.push({ fromId: upLn.id, toId: hadamardLn.id, fromX: upLn.cx, fromY: upLn.topY, toX: hadamardLn.cx + 80, toY: hadamardLn.bottomY })
  if (hadamardLn && downLn) edges.push({ fromId: hadamardLn.id, toId: downLn.id, fromX: hadamardLn.cx, fromY: hadamardLn.topY, toX: downLn.cx, toY: downLn.bottomY })

  return { height, width, children: layoutedChildren, edges }
}

/**
 * Layout internal computational graph for Multimodal Projector / Merger
 */
export function layoutProjectorInternals(
  projNode: SemanticNode,
  cx: number,
  topY: number,
  preset: DetailPreset,
  allNodes: Map<string, LayoutedNode>,
  width = 700
): { height: number; width: number; children: LayoutedNode[]; edges: DataflowEdge[] } {
  const rawChildren = projNode.children || []
  const filtered = preset === 3 ? rawChildren : rawChildren.filter(c => c.kind !== 'act_op')
  const ordered = filtered.slice().reverse()
  const layoutedChildren: LayoutedNode[] = []
  const edges: DataflowEdge[] = []

  let curY = topY + 16
  for (const ch of ordered) {
    const ln = makeLayouted(ch, cx, curY, 610, 44, false)
    layoutedChildren.push(ln)
    allNodes.set(ln.id, ln)
    curY += 44 + 20
  }

  for (let i = layoutedChildren.length - 1; i > 0; i--) {
    const from = layoutedChildren[i]
    const to = layoutedChildren[i - 1]
    edges.push({
      fromId: from.id,
      toId: to.id,
      fromX: from.cx,
      fromY: from.topY,
      toX: to.cx,
      toY: to.bottomY,
    })
  }

  const height = Math.max(90, curY - topY)
  return { height, width, children: layoutedChildren, edges }
}

/**
 * Shared helper: lay out a repeated transformer block's inner nodes bottom-to-top,
 * supporting Pre-LN, Post-LN, Sandwich 4-norm, Parallel, LayerScale, and Cross-Attention.
 */
export function layoutBlockStack(opts: {
  childrenList: SemanticNode[]
  cx: number
  blkTop: number
  blkW: number
  normMode: ArchSpec['norm_mode']
  allNodes: Map<string, LayoutedNode>
  state: WorkspaceState
  isVisionBlock?: boolean
}): {
  blkBot: number
  layoutedChildren: LayoutedNode[]
  residualRails: DiagramLayout['residualRails']
  spineEdges: DataflowEdge[]
  attnLayouted?: LayoutedNode
  crossAttnLayouted?: LayoutedNode
  ffnLayouted?: LayoutedNode
} {
  const { childrenList, cx, blkTop, blkW, normMode, allNodes, state, isVisionBlock } = opts
  const { preset, expandedIds, collapsedIds, activeStage } = state
  const railX = cx + blkW / 2 - 42

  const byKind = (k: SemanticNode['kind']) => childrenList.find(c => c.kind === k)
  const norm1 = byKind(isVisionBlock ? 'vision_norm_1' : 'norm_1')
  const attn = childrenList.find(
    c => c.kind === 'attention' || c.kind === 'vision_attention' || c.kind === 'cross_attention'
  )
  const crossAttnCandidate = childrenList.find(c => c.kind === 'cross_attention')
  const separateCrossAttn = crossAttnCandidate && attn && crossAttnCandidate !== attn ? crossAttnCandidate : undefined
  const crossNorm = separateCrossAttn ? childrenList.find(c => c.id.endsWith('_cross_norm')) : undefined
  const resCross = separateCrossAttn ? childrenList.find(c => c.id.endsWith('_res_cross')) : undefined
  const ls1 = childrenList.find(c => c.kind === 'vision_layerscale' && c.id.endsWith('_ls1'))
  const postAttnNorm = byKind('post_attn_norm')
  const res1 = childrenList.find(c => c.kind === 'residual_add_1' && !c.id.endsWith('_res_cross'))
  const norm2 = byKind(isVisionBlock ? 'vision_norm_2' : 'norm_2')
  const ffn = childrenList.find(
    c => c.kind === 'ffn' || c.kind === 'moe' || c.kind === 'vision_ffn'
  )
  const ls2 = childrenList.find(c => c.kind === 'vision_layerscale' && c.id.endsWith('_ls2'))
  const postFfnNorm = byKind('post_ffn_norm')
  const res2 = byKind('residual_add_2')

  const orderedTopToBottom: SemanticNode[] = []
  if (normMode === 'sandwich') {
    if (res2) orderedTopToBottom.push(res2)
    if (postFfnNorm) orderedTopToBottom.push(postFfnNorm)
    if (ffn) orderedTopToBottom.push(ffn)
    if (norm2) orderedTopToBottom.push(norm2)
    if (res1) orderedTopToBottom.push(res1)
    if (postAttnNorm) orderedTopToBottom.push(postAttnNorm)
    if (attn) orderedTopToBottom.push(attn)
    if (norm1) orderedTopToBottom.push(norm1)
  } else if (normMode === 'post') {
    if (res2) orderedTopToBottom.push(res2)
    if (norm2) orderedTopToBottom.push(norm2)
    if (ffn) orderedTopToBottom.push(ffn)
    if (separateCrossAttn) {
      if (resCross) orderedTopToBottom.push(resCross)
      if (crossNorm) orderedTopToBottom.push(crossNorm)
      orderedTopToBottom.push(separateCrossAttn)
    }
    if (res1) orderedTopToBottom.push(res1)
    if (norm1) orderedTopToBottom.push(norm1)
    if (attn) orderedTopToBottom.push(attn)
  } else if (normMode === 'parallel') {
    if (res2) orderedTopToBottom.push(res2)
    if (ffn) orderedTopToBottom.push(ffn)
    if (attn) orderedTopToBottom.push(attn)
    if (norm1) orderedTopToBottom.push(norm1)
  } else {
    if (res2) orderedTopToBottom.push(res2)
    if (ls2) orderedTopToBottom.push(ls2)
    if (ffn) orderedTopToBottom.push(ffn)
    if (norm2) orderedTopToBottom.push(norm2)
    if (separateCrossAttn) {
      if (resCross) orderedTopToBottom.push(resCross)
      orderedTopToBottom.push(separateCrossAttn)
      if (crossNorm) orderedTopToBottom.push(crossNorm)
    }
    if (res1) orderedTopToBottom.push(res1)
    if (ls1) orderedTopToBottom.push(ls1)
    if (attn) orderedTopToBottom.push(attn)
    if (norm1) orderedTopToBottom.push(norm1)
  }

  const table = byKind('ngram_table')
  const update = byKind('ple_update')
  if (table && update) orderedTopToBottom.push(update, table)
  let y = blkTop + 44
  const layoutedChildren: LayoutedNode[] = []
  let attnLayouted: LayoutedNode | undefined
  let crossAttnLayouted: LayoutedNode | undefined
  let ffnLayouted: LayoutedNode | undefined
  let res1Layouted: LayoutedNode | undefined
  let resCrossLayouted: LayoutedNode | undefined
  let res2Layouted: LayoutedNode | undefined

  const maxPillW = Math.min(310, blkW - 80)

  for (const node of orderedTopToBottom) {
    const isRes = node.kind === 'residual_add_1' || node.kind === 'residual_add_2'
    const isSeparateCross = Boolean(separateCrossAttn && node === separateCrossAttn)
    const isAttn = node.kind === 'attention' || node.kind === 'vision_attention' || node.kind === 'cross_attention'
    const isFfn = node.kind === 'ffn' || node.kind === 'moe' || node.kind === 'vision_ffn'
    const isLs = node.kind === 'vision_layerscale'
    const w = isRes ? 30 : isAttn ? maxPillW : isLs ? 190 : Math.min(250, blkW - 100)
    const h = isRes ? 30 : isAttn ? (blkW < 420 ? 86 : 96) : isLs ? 34 : 46

    const expanded = isNodeExpanded(node.id, node.kind, preset, expandedIds, collapsedIds, activeStage)
    const ln = node.kind === 'ngram_table'
      ? makeLayouted(node, cx - 112, y, 184, h, false)
      : makeLayouted(node, cx, y, w, h, expanded, isAttn || isFfn ? [] : undefined)
    layoutedChildren.push(ln)
    allNodes.set(ln.id, ln)

    if (isSeparateCross) crossAttnLayouted = ln
    else if (isAttn) attnLayouted = ln
    if (isFfn) ffnLayouted = ln
    if (node.id.endsWith('_res_cross')) resCrossLayouted = ln
    else if (node.kind === 'residual_add_1') res1Layouted = ln
    if (node.kind === 'residual_add_2') res2Layouted = ln

    y += h + (isRes ? 28 : 26)
  }

  const blkBot = y + 4

  const spineEdges: DataflowEdge[] = []
  for (let i = layoutedChildren.length - 1; i > 0; i--) {
    const from = layoutedChildren[i]
    const to = layoutedChildren[i - 1]
    spineEdges.push({
      fromId: from.id,
      toId: to.id,
      fromX: from.cx,
      fromY: from.topY,
      toX: from.kind === 'ngram_table' ? to.cx - 82 : to.cx,
      toY: to.bottomY + (to.kind.startsWith('residual_add') ? 2 : 3),
    })
  }

  const residualRails: DiagramLayout['residualRails'] = []
  const lastNode = layoutedChildren[layoutedChildren.length - 1]
  if (lastNode && res1Layouted) {
    residualRails.push({
      startCx: cx,
      startY: (update ? allNodes.get(update.id)!.topY - 13 : lastNode.bottomY + 14),
      railX,
      endY: res1Layouted.topY + 15,
      endCx: cx + 17,
    })
  }
  if (res1Layouted && resCrossLayouted) {
    residualRails.push({
      startCx: cx,
      startY: res1Layouted.topY - 12,
      railX,
      endY: resCrossLayouted.topY + 15,
      endCx: cx + 17,
    })
  }
  const midRes = resCrossLayouted ?? res1Layouted
  if (midRes && res2Layouted) {
    residualRails.push({
      startCx: cx,
      startY: midRes.topY - 12,
      railX,
      endY: res2Layouted.topY + 15,
      endCx: cx + 17,
    })
  } else if (lastNode && res2Layouted && !res1Layouted) {
    residualRails.push({
      startCx: cx,
      startY: lastNode.bottomY + 14,
      railX,
      endY: res2Layouted.topY + 15,
      endCx: cx + 17,
    })
  }

  return { blkBot, layoutedChildren, residualRails, spineEdges, attnLayouted, crossAttnLayouted, ffnLayouted }
}

/**
 * Append a right-side MagnifiedInset stacked below any previous inset without overlap.
 */
export function pushMagnifiedInset(opts: {
  insets: MagnifiedInset[]
  internalEdges: DataflowEdge[]
  allNodes: Map<string, LayoutedNode>
  spec: ArchSpec
  preset: DetailPreset
  expandedIds: Set<string>
  insetX: number
  insetW: number
  initialTopY: number
  sourceNode: LayoutedNode
  sourceSemantic: SemanticNode
  sourceRightX: number
  kind: MagnifiedInset['kind']
  id: string
  title: string
}): void {
  const {
    insets,
    internalEdges,
    allNodes,
    spec,
    preset,
    expandedIds,
    insetX,
    insetW,
    initialTopY,
    sourceNode,
    sourceSemantic,
    sourceRightX,
    kind,
    id,
    title,
  } = opts
  const prev = insets[insets.length - 1]
  const insetTopY = prev ? prev.y + prev.height + 32 : initialTopY
  const insetCx = insetX + insetW / 2

  let res: { height: number; width: number; children: LayoutedNode[]; edges: DataflowEdge[] }
  if (kind === 'attention' || kind === 'vision_attention' || kind === 'cross_attention') {
    res = layoutAttentionInternals(sourceSemantic, spec, insetCx, insetTopY + 36, preset, expandedIds, allNodes, insetW)
  } else if (kind === 'projector') {
    res = layoutProjectorInternals(sourceSemantic, insetCx, insetTopY + 36, preset, allNodes, insetW)
  } else {
    res = layoutFfnInternals(sourceSemantic, spec, insetCx, insetTopY + 36, preset, expandedIds, allNodes, insetW)
  }

  const insetH = res.height + 44
  insets.push({
    id,
    kind,
    title,
    sourceNodeId: sourceNode.id,
    sourceX: sourceRightX,
    sourceTopY: sourceNode.topY,
    sourceBottomY: sourceNode.bottomY,
    x: insetX,
    y: insetTopY,
    width: insetW,
    height: insetH,
    children: res.children,
    edges: res.edges,
  })
  internalEdges.push(...res.edges)
}

/**
 * Unified Focus Mode solver supporting both native semantic subtrees and composable sub-graphs.
 */
export function solveFocusLayout(
  focusNode: SemanticNode,
  spec: ArchSpec,
  state: WorkspaceState
): DiagramLayout {
  if (spec.subfamilyGraph) {
    const allNodes = new Map<string, LayoutedNode>()
    const cx = 450
    const children = focusNode.children ?? []
    const layoutedChildren: LayoutedNode[] = []
    let y = 148

    const orderedChildren = [...children].reverse()
    for (const ch of orderedChildren) {
      const ln = makeLayouted(ch, cx, y, 520, 56, false)
      layoutedChildren.push(ln)
      allNodes.set(ln.id, ln)
      y += 56 + 26
    }

    const rootH = Math.max(120, y - 110)
    const rootL = makeLayouted(focusNode, cx, 110, 620, rootH, true, layoutedChildren)
    allNodes.set(rootL.id, rootL)

    const internalEdges: DataflowEdge[] = []
    for (let i = layoutedChildren.length - 1; i >= 1; i--) {
      const prev = layoutedChildren[i]
      const cur = layoutedChildren[i - 1]
      internalEdges.push({
        fromId: prev.id,
        toId: cur.id,
        fromX: prev.cx,
        fromY: prev.topY,
        toX: cur.cx,
        toY: cur.bottomY + 2,
      })
    }

    return {
      width: 920,
      height: Math.max(580, y + 90),
      viewBox: `0 0 920 ${Math.max(580, y + 90)}`,
      modality: spec.modality,
      rootNodes: [rootL],
      allNodes,
      residualRails: [],
      internalEdges,
      callouts: [],
    }
  }

  const allNodes = new Map<string, LayoutedNode>()
  const cx = 450
  const isAttn =
    focusNode.kind === 'attention' ||
    focusNode.kind === 'vision_attention' ||
    focusNode.kind === 'cross_attention'
  const isFfn =
    focusNode.kind === 'ffn' ||
    focusNode.kind === 'moe' ||
    focusNode.kind === 'vision_ffn'
  const isProj = focusNode.kind === 'projector'

  if (isAttn || isFfn || isProj) {
    const res = isAttn
      ? layoutAttentionInternals(focusNode, spec, cx, 140, 3, state.expandedIds, allNodes, 700)
      : isProj
        ? layoutProjectorInternals(focusNode, cx, 140, 3, allNodes, 700)
        : layoutFfnInternals(focusNode, spec, cx, 140, 3, state.expandedIds, allNodes, 700)

    const focusW = 700
    const focusH = res.height
    const rootLayouted = makeLayouted(focusNode, cx, 110, focusW, focusH + 30, true, res.children)
    allNodes.set(rootLayouted.id, rootLayouted)

    const totalWidth = 900
    const totalHeight = Math.max(650, 110 + focusH + 80)
    return {
      width: totalWidth,
      height: totalHeight,
      viewBox: `0 0 ${totalWidth} ${totalHeight}`,
      modality: spec.modality,
      rootNodes: [rootLayouted],
      allNodes,
      residualRails: [],
      internalEdges: res.edges,
      callouts: [],
    }
  }

  let y = 140
  const children = focusNode.children || []
  const layoutedChildren: LayoutedNode[] = []
  for (const ch of children) {
    const lch = makeLayouted(ch, cx, y, 420, 52, false)
    layoutedChildren.push(lch)
    allNodes.set(lch.id, lch)
    y += 52 + 28
  }

  const focusW = 560
  const focusH = Math.max(120, y - 110)
  const rootLayouted = makeLayouted(focusNode, cx, 110, focusW, focusH, true, layoutedChildren)
  allNodes.set(rootLayouted.id, rootLayouted)

  const totalWidth = 900
  const totalHeight = Math.max(650, y + 100)

  return {
    width: totalWidth,
    height: totalHeight,
    viewBox: `0 0 ${totalWidth} ${totalHeight}`,
    modality: spec.modality,
    rootNodes: [rootLayouted],
    allNodes,
    residualRails: [],
    internalEdges: [],
    callouts: [],
  }
}

function sidePillForComposable(node: SemanticNode): { label: string; sublabel?: string; cls: string } | null {
  const ck = String(node.details?.componentKind || '')
  const ok = String(node.details?.opKind || '')
  if (ck === 'dit_block') return { label: 'Flow t + AdaLN', sublabel: 'RoPE / Shift-Scale', cls: 'projectorbox' }
  if (ck === 'attention_block' && ok === 'attention') {
    const lbl = node.label.toLowerCase()
    if (lbl.includes('rope') || lbl.includes('causal') || lbl.includes('llm') || lbl.includes('transformer') || lbl.includes('conformer')) {
      return { label: lbl.includes('m-rope') || lbl.includes('3d') ? '3D M-RoPE' : 'RoPE / Norm', cls: 'pill-rope' }
    }
    return { label: 'QK-Norm + Pos', cls: 'pill-rope' }
  }
  if (ck === 'cross_attention') return { label: 'Condition K, V', cls: 'pill-adapter' }
  if (ck === 'unet_down' || ck === 'unet_up') return { label: 'Timestep + Cond', cls: 'projectorbox' }
  if (ck === 'ssm_scan' || ck === 'linear_rnn') return { label: 'Delta_t / State', cls: 'pill-act' }
  if (ck === 'rvq_codebook') return { label: 'Books 1..Q', cls: 'pill-adapter' }
  if (ck === 'graph_mp') return { label: 'Edge Adj A', cls: 'pill-adapter' }
  if (ck === 'scientific_field') return { label: 'Symmetry / BC', cls: 'pill-adapter' }
  if (ck === 'world_dynamics') return { label: 'Action a_t', cls: 'fusionbox' }
  if (ck === 'action_policy') return { label: 'Obs + Proprio', cls: 'fusionbox' }
  if (ck === 'spatial_3d') return { label: 'XYZ / Camera', cls: 'pill-adapter' }
  if (ck === 'tabular_tree') return { label: 'Split Thresh', cls: 'pill-norm' }
  return null
}

function hasResidualSkip(node: SemanticNode): boolean {
  const ck = String(node.details?.componentKind || '')
  const ok = String(node.details?.opKind || '')
  const rc = typeof node.details?.repeatCount === 'number' ? node.details.repeatCount : 1
  if (rc > 1) return true
  return (
    ck === 'attention_block' ||
    ck === 'cross_attention' ||
    ck === 'dit_block' ||
    ck === 'moe_router' ||
    ck === 'ssm_scan' ||
    ck === 'linear_rnn' ||
    ck === 'graph_mp' ||
    ck === 'world_dynamics' ||
    ok === 'attention' ||
    ok === 'cross_attention' ||
    ok === 'moe'
  )
}

function wrapLines(text: string, maxChars = 28): string[] {
  const words = text.trim().split(/\s+/)
  const lines: string[] = []
  let cur = ''
  for (const w of words) {
    if (!cur) {
      cur = w
    } else if (cur.length + 1 + w.length <= maxChars) {
      cur += ' ' + w
    } else {
      lines.push(cur.replace(/[,:;\s]+$/, ''))
      cur = w
    }
    if (lines.length >= 2) break
  }
  if (cur && lines.length < 2) lines.push(cur.replace(/[,:;\s]+$/, ''))
  return lines.length ? lines : [text.slice(0, maxChars).replace(/[,:;\s]+$/, '')]
}

function compactContainerTitle(title: string, maxChars = 26): string {
  const stripped = title
    .replace(/\s*\([^)]*\)/g, '')
    .replace(/\bSelective State-Space Scan Block\b/i, 'Selective SSM Block')
    .replace(/\bDual-Stream & Single-Stream\b/i, 'Dual/Single-Stream')
    .trim()
  if (stripped.length <= maxChars) return stripped
  const words = stripped.split(/\s+/)
  let acc = ''
  for (const w of words) {
    const next = acc ? `${acc} ${w}` : w
    if (next.length > maxChars) break
    acc = next
  }
  const clean = (acc || stripped.slice(0, maxChars)).replace(/[\s,&+:;-]+$/, '').trim()
  return clean || stripped.slice(0, maxChars).trim()
}

function shouldAutoExpandPreset2(
  node: SemanticNode,
  rowIdx: number,
  totalRows: number,
  alreadyExpandedCount: number
): boolean {
  if (alreadyExpandedCount >= 3) return false
  const isTerminalRow = totalRows > 2 && (rowIdx === 0 || rowIdx === totalRows - 1)
  if (!isTerminalRow) return true
  const rc = typeof node.details?.repeatCount === 'number' ? node.details.repeatCount : 1
  if (rc > 1) return true
  const ck = String(node.details?.componentKind || '')
  return ck === 'dit_block' || ck === 'unet_down' || ck === 'unet_up' || ck === 'moe_router'
}

function insetKindForComposableNode(node: SemanticNode): MagnifiedInset['kind'] {
  if (node.kind === 'cross_attention') return 'cross_attention'
  if (node.kind === 'moe' || node.details?.componentKind === 'moe_router') return 'moe'
  if (node.kind === 'projector') return 'projector'
  if (node.kind === 'attention') return 'attention'
  return 'ffn'
}

function layoutComposableInsetContent(
  node: SemanticNode,
  shown: SemanticNode[],
  insetX: number,
  insetY: number,
  insetW: number,
  allNodes: Map<string, LayoutedNode>
): { subChildren: LayoutedNode[]; subEdges: DataflowEdge[]; insetH: number } {
  const ck = String(node.details?.componentKind || '')
  const subChildren: LayoutedNode[] = []
  const subEdges: DataflowEdge[] = []
  const cx = insetX + insetW / 2
  const innerPadX = 24
  const fullW = insetW - innerPadX * 2
  const halfW = (fullW - 22) / 2
  const thirdW = (fullW - 36) / 3
  const childH = 54

  const firstMod = shown[0]
  const secondMod = shown[1]
  const thirdMod = shown[2]
  const restMods = shown.slice(3)

  if (ck === 'moe_router' && shown.length >= 3) {
    const rowTopY = insetY + 48
    const rowMidY = rowTopY + childH + 28
    const rowBotY = rowMidY + childH + 28

    const topL = makeLayouted(thirdMod, cx, rowTopY, Math.min(340, fullW), childH, false)
    subChildren.push(topL)
    allNodes.set(topL.id, topL)

    const expNode = makeLayouted(secondMod, cx - halfW / 2 - 11, rowMidY, halfW, childH, false)
    subChildren.push(expNode)
    allNodes.set(expNode.id, expNode)

    const branchRightSrc = restMods[0]
    const sharedL = branchRightSrc
      ? makeLayouted(branchRightSrc, cx + halfW / 2 + 11, rowMidY, halfW, childH, false)
      : null
    if (sharedL) {
      subChildren.push(sharedL)
      allNodes.set(sharedL.id, sharedL)
    }

    const botL = makeLayouted(firstMod, cx, rowBotY, Math.min(280, fullW), childH, false)
    subChildren.push(botL)
    allNodes.set(botL.id, botL)

    subEdges.push(
      { fromId: botL.id, toId: expNode.id, fromX: botL.cx - 32, fromY: botL.topY, toX: expNode.cx, toY: expNode.bottomY + 2 },
      { fromId: expNode.id, toId: topL.id, fromX: expNode.cx, fromY: expNode.topY, toX: topL.cx - 24, toY: topL.bottomY + 2 },
    )
    if (sharedL) {
      subEdges.push(
        { fromId: botL.id, toId: sharedL.id, fromX: botL.cx + 32, fromY: botL.topY, toX: sharedL.cx, toY: sharedL.bottomY + 2 },
        { fromId: sharedL.id, toId: topL.id, fromX: sharedL.cx, fromY: sharedL.topY, toX: topL.cx + 24, toY: topL.bottomY + 2 },
      )
    }

    let iy = rowBotY + childH + 18
    if (restMods.length > 1) {
      for (const extra of restMods.slice(1, 5)) {
        const exL = makeLayouted(extra, cx, iy, fullW, 38, false)
        subChildren.push(exL)
        allNodes.set(exL.id, exL)
        iy += 46
      }
    }
    return { subChildren, subEdges, insetH: Math.max(120, iy - insetY + 10) }
  }

  if (
    (ck === 'attention_block' || ck === 'dit_block' || ck === 'cross_attention' || ck === 'ssm_scan' || ck === 'linear_rnn') &&
    shown.length >= 3
  ) {
    const rowTopY = insetY + 48
    const rowMidY = rowTopY + childH + 28
    const hasFour = shown.length >= 4 && !restMods[0]?.id.includes('__tensor_')
    const rowBotY = rowMidY + childH + 28

    if (hasFour) {
      const m4 = restMods[0]
      const topL = makeLayouted(m4, cx, rowTopY, Math.min(360, fullW), childH, false)
      const leftMid = makeLayouted(secondMod, cx - halfW / 2 - 11, rowMidY, halfW, childH, false)
      const rightMid = makeLayouted(thirdMod, cx + halfW / 2 + 11, rowMidY, halfW, childH, false)
      const botL = makeLayouted(firstMod, cx, rowBotY, Math.min(360, fullW), childH, false)
      subChildren.push(topL, leftMid, rightMid, botL)
      subChildren.forEach(s => allNodes.set(s.id, s))
      subEdges.push(
        { fromId: botL.id, toId: leftMid.id, fromX: botL.cx - 36, fromY: botL.topY, toX: leftMid.cx, toY: leftMid.bottomY + 2 },
        { fromId: botL.id, toId: rightMid.id, fromX: botL.cx + 36, fromY: botL.topY, toX: rightMid.cx, toY: rightMid.bottomY + 2 },
        { fromId: leftMid.id, toId: topL.id, fromX: leftMid.cx, fromY: leftMid.topY, toX: topL.cx - 36, toY: topL.bottomY + 2 },
        { fromId: rightMid.id, toId: topL.id, fromX: rightMid.cx, fromY: rightMid.topY, toX: topL.cx + 36, toY: topL.bottomY + 2 },
      )
      let iy = rowBotY + childH + 16
      for (const extra of restMods.slice(1, 5)) {
        const exL = makeLayouted(extra, cx, iy, fullW, 38, false)
        subChildren.push(exL)
        allNodes.set(exL.id, exL)
        iy += 46
      }
      return { subChildren, subEdges, insetH: Math.max(120, iy - insetY + 10) }
    }

    const topL = makeLayouted(thirdMod, cx, rowTopY, Math.min(380, fullW), childH, false)
    const botL1 = makeLayouted(firstMod, cx - halfW / 2 - 11, rowMidY, halfW, childH, false)
    const botL2 = makeLayouted(secondMod, cx + halfW / 2 + 11, rowMidY, halfW, childH, false)
    subChildren.push(topL, botL1, botL2)
    subChildren.forEach(s => allNodes.set(s.id, s))
    subEdges.push(
      { fromId: botL1.id, toId: topL.id, fromX: botL1.cx, fromY: botL1.topY, toX: topL.cx - 34, toY: topL.bottomY + 2 },
      { fromId: botL2.id, toId: topL.id, fromX: botL2.cx, fromY: botL2.topY, toX: topL.cx + 34, toY: topL.bottomY + 2 },
    )
    let iy = rowMidY + childH + 16
    for (const extra of restMods.slice(0, 4)) {
      const exL = makeLayouted(extra, cx, iy, fullW, 38, false)
      subChildren.push(exL)
      allNodes.set(exL.id, exL)
      iy += 46
    }
    return { subChildren, subEdges, insetH: Math.max(120, iy - insetY + 10) }
  }

  const coreMods = shown.filter(s => !s.id.includes('__tensor_'))
  const tensorMods = shown.filter(s => s.id.includes('__tensor_')).slice(0, 4)
  const ordered = coreMods.length > 0 ? [...coreMods].reverse() : [...shown].reverse()
  const isShrinkUp = ck === 'vae_encoder' || ck === 'unet_down'
  const isExpandUp = ck === 'vae_decoder' || ck === 'unet_up' || ck === 'vocoder_synth'

  let iy = insetY + 46
  for (let idx = 0; idx < ordered.length; idx++) {
    const ch = ordered[idx]
    const nCore = Math.max(1, ordered.length - 1)
    const frac = idx / nCore
    const dynW = isShrinkUp
      ? Math.round(fullW * (0.64 + 0.34 * frac))
      : isExpandUp
        ? Math.round(fullW * (0.98 - 0.34 * frac))
        : thirdW > 90 && ordered.length === 1
          ? fullW
          : fullW - 12
    const chL = makeLayouted(ch, cx, iy, Math.min(fullW, Math.max(240, dynW)), childH, false)
    subChildren.push(chL)
    allNodes.set(chL.id, chL)
    if (subChildren.length > 1) {
      const prev = subChildren[subChildren.length - 2]
      subEdges.push({
        fromId: chL.id,
        toId: prev.id,
        fromX: chL.cx,
        fromY: chL.topY,
        toX: prev.cx,
        toY: prev.bottomY + 2,
      })
    }
    iy += childH + 18
  }

  for (let ti = 0; ti < tensorMods.length; ti += 2) {
    const pair = tensorMods.slice(ti, ti + 2)
    if (pair.length === 2) {
      const l1 = makeLayouted(pair[0], cx - halfW / 2 - 11, iy, halfW, 38, false)
      const l2 = makeLayouted(pair[1], cx + halfW / 2 + 11, iy, halfW, 38, false)
      subChildren.push(l1, l2)
      allNodes.set(l1.id, l1)
      allNodes.set(l2.id, l2)
    } else {
      const l1 = makeLayouted(pair[0], cx, iy, fullW, 38, false)
      subChildren.push(l1)
      allNodes.set(l1.id, l1)
    }
    iy += 46
  }

  return { subChildren, subEdges, insetH: Math.max(115, iy - insetY + 10) }
}

/**
 * Shared bottom-to-top composable DAG layout used by both `multiBranchSolver` and `hourglassSolver`.
 */
export function solveComposableDagLayout(
  input: LayoutSolverInput,
  options?: { variant?: 'multi_branch' | 'hourglass' }
): DiagramLayout {
  const { root, spec, state } = input
  if (state.focusedNodeId) {
    const hit = findNodeById(root, state.focusedNodeId)
    if (hit) return solveFocusLayout(hit, spec, state)
  }

  const ir = spec.subfamilyGraph!
  const nodes = root.children ?? []
  const allNodes = new Map<string, LayoutedNode>()
  const rootNodes: LayoutedNode[] = []
  const spineEdges: DataflowEdge[] = []
  const residualRails: DiagramLayout['residualRails'] = []
  const skipRails: NonNullable<DiagramLayout['skipRails']> = []
  const residualAddNodes: NonNullable<DiagramLayout['residualAddNodes']> = []
  const sidePills: NonNullable<DiagramLayout['sidePills']> = []
  const magnifiedInsets: MagnifiedInset[] = []
  const structuralContainers: NonNullable<DiagramLayout['structuralContainers']> = []
  const callouts: DiagramLayout['callouts'] = []

  const hasBranches = nodes.some(n => n.details?.column === 'left' || n.details?.column === 'right')
  const baseCx = hasBranches ? 860 : 740

  type RowGroup = { items: SemanticNode[]; isDual: boolean }
  const rows: RowGroup[] = []
  let i = 0
  while (i < nodes.length) {
    const cur = nodes[i]
    const next = nodes[i + 1]
    if (cur.details?.column === 'left' && next && next.details?.column === 'right') {
      rows.push({ items: [cur, next], isDual: true })
      i += 2
    } else {
      rows.push({ items: [cur], isDual: false })
      i += 1
    }
  }

  const reversedRows = [...rows].reverse()
  const boxH = 94
  const rowGap = 118
  let y = 264
  const detailed = state.preset >= 2
  let autoExpandedCount = 0
  const insetW = 620
  const maxContentRight = hasBranches ? baseCx + 515 : baseCx + 350
  const insetX = maxContentRight + 175
  let nextInsetY = 148

  const rowLayoutItems: { rowIdx: number; items: LayoutedNode[]; isDual: boolean; isRepeat: boolean; repeatCount: number }[] = []

  for (let rIdx = 0; rIdx < reversedRows.length; rIdx++) {
    const row = reversedRows[rIdx]
    const rowLayouted: LayoutedNode[] = []
    let rowRepeatCount = 1

    if (row.isDual && row.items.length === 2) {
      const [leftN, rightN] = row.items
      const w = 410
      const lx = baseCx - 226
      const rx = baseCx + 226
      const lAuto =
        state.preset >= 3
          ? (leftN.children?.length ?? 0) > 0
          : detailed && (leftN.children?.length ?? 0) > 0 && shouldAutoExpandPreset2(leftN, rIdx, reversedRows.length, autoExpandedCount)
      const rAuto =
        state.preset >= 3
          ? (rightN.children?.length ?? 0) > 0
          : detailed && (rightN.children?.length ?? 0) > 0 && shouldAutoExpandPreset2(rightN, rIdx, reversedRows.length, autoExpandedCount + (lAuto ? 1 : 0))
      const lExpanded = !state.collapsedIds.has(leftN.id) && (state.expandedIds.has(leftN.id) || lAuto)
      const rExpanded = !state.collapsedIds.has(rightN.id) && (state.expandedIds.has(rightN.id) || rAuto)
      if (lExpanded) autoExpandedCount++
      if (rExpanded) autoExpandedCount++

      const ln = makeLayouted(leftN, lx, y, w, boxH, lExpanded)
      const rn = makeLayouted(rightN, rx, y, w, boxH, rExpanded)
      rootNodes.push(ln, rn)
      rowLayouted.push(ln, rn)
      allNodes.set(ln.id, ln)
      allNodes.set(rn.id, rn)

      const lRep = typeof leftN.details?.repeatCount === 'number' ? leftN.details.repeatCount : 1
      const rRep = typeof rightN.details?.repeatCount === 'number' ? rightN.details.repeatCount : 1
      rowRepeatCount = Math.max(lRep, rRep)

      for (const [semNode, layNode, expFlag] of [
        [rightN, rn, rExpanded],
        [leftN, ln, lExpanded],
      ] as const) {
        if (expFlag && semNode.children && semNode.children.length > 0) {
          const baseKids = state.preset >= 3 ? semNode.children : semNode.children.filter(s => !s.id.includes('__tensor_'))
          const shown = (baseKids.length > 0 ? baseKids : semNode.children).slice(0, state.preset === 3 ? 10 : 6)
          const insetTop = Math.max(nextInsetY, Math.min(layNode.topY - 24, nextInsetY + 40))
          const { subChildren, subEdges, insetH } = layoutComposableInsetContent(
            semNode,
            shown,
            insetX,
            insetTop,
            insetW,
            allNodes
          )
          magnifiedInsets.push({
            id: `inset_${semNode.id}`,
            kind: insetKindForComposableNode(semNode),
            sourceNodeId: semNode.id,
            title: `${semNode.label}${typeof semNode.details?.repeatCount === 'number' && semNode.details.repeatCount > 1 ? ` (${semNode.details.repeatCount}×)` : ''}`,
            x: insetX,
            y: insetTop,
            width: insetW,
            height: insetH,
            sourceX: layNode.rightX,
            sourceTopY: layNode.topY + 6,
            sourceBottomY: layNode.bottomY - 6,
            children: subChildren,
            edges: subEdges,
          })
          nextInsetY = insetTop + insetH + 28
        }
      }
    } else {
      const node = row.items[0]
      const col = node.details?.column
      const cx = col === 'left' ? baseCx - 165 : col === 'right' ? baseCx + 165 : baseCx
      const w = node.kind === 'structural_repeat' ? 520 : 480
      const autoExp =
        state.preset >= 3
          ? (node.children?.length ?? 0) > 0
          : detailed && (node.children?.length ?? 0) > 0 && shouldAutoExpandPreset2(node, rIdx, reversedRows.length, autoExpandedCount)
      const isExpanded = !state.collapsedIds.has(node.id) && (state.expandedIds.has(node.id) || autoExp)
      if (isExpanded) autoExpandedCount++
      const ln = makeLayouted(node, cx, y, w, boxH, isExpanded)
      rootNodes.push(ln)
      rowLayouted.push(ln)
      allNodes.set(ln.id, ln)

      const rep = typeof node.details?.repeatCount === 'number' ? node.details.repeatCount : 1
      rowRepeatCount = rep

      if (rIdx > 0 && rIdx < reversedRows.length - 1 && hasResidualSkip(node)) {
        const railX = ln.rightX + 34
        const plusCy = ln.topY - 24
        residualAddNodes.push({ cx: ln.cx, cy: plusCy, r: 12 })
        residualRails.push({
          startCx: ln.cx,
          startY: ln.bottomY + 18,
          railX,
          endY: plusCy,
          endCx: ln.cx + 12,
        })
      }

      const condPill = rIdx > 0 && !col ? sidePillForComposable(node) : null
      if (condPill) {
        const pw = 148
        const ph = condPill.sublabel ? 46 : 38
        const px = ln.leftX - 38 - pw
        const py = ln.y + (ln.height - ph) / 2
        sidePills.push({
          x: px,
          y: py,
          w: pw,
          h: ph,
          label: condPill.label,
          sublabel: condPill.sublabel,
          targetX: ln.leftX - 2,
          targetY: ln.y + ln.height / 2,
          cls: condPill.cls,
        })
      }

      if (isExpanded && node.children && node.children.length > 0) {
        const baseKids = state.preset >= 3 ? node.children : node.children.filter(s => !s.id.includes('__tensor_'))
        const shown = (baseKids.length > 0 ? baseKids : node.children).slice(0, state.preset === 3 ? 10 : 6)
        const insetTop = Math.max(nextInsetY, ln.topY - 30)
        const { subChildren, subEdges, insetH } = layoutComposableInsetContent(
          node,
          shown,
          insetX,
          insetTop,
          insetW,
          allNodes
        )
        magnifiedInsets.push({
          id: `inset_${node.id}`,
          kind: insetKindForComposableNode(node),
          sourceNodeId: node.id,
          title: `${node.label}${typeof node.details?.repeatCount === 'number' && node.details.repeatCount > 1 ? ` (${node.details.repeatCount}×)` : ''}`,
          x: insetX,
          y: insetTop,
          width: insetW,
          height: insetH,
          sourceX: ln.rightX,
          sourceTopY: ln.topY + 6,
          sourceBottomY: ln.bottomY - 6,
          children: subChildren,
          edges: subEdges,
        })
        nextInsetY = insetTop + insetH + 28
      }
    }

    rowLayoutItems.push({
      rowIdx: rIdx,
      items: rowLayouted,
      isDual: row.isDual,
      isRepeat: rowRepeatCount > 1,
      repeatCount: rowRepeatCount,
    })
    y += boxH + rowGap
  }

  const contentMinX = Math.min(...rootNodes.map(n => n.leftX))
  const contentMaxX = Math.max(...rootNodes.map(n => n.rightX))
  const contentMinY = Math.min(...rootNodes.map(n => n.topY))
  const contentMaxY = Math.max(...rootNodes.map(n => n.bottomY))
  const outerContainer = {
    x: contentMinX - 88,
    y: contentMinY - 54,
    w: contentMaxX - contentMinX + 176,
    h: contentMaxY - contentMinY + 106,
  }

  type RepeatGroup = { startRow: number; endRow: number; count: number; items: LayoutedNode[]; title: string }
  const repGroups: RepeatGroup[] = []
  let curGroup: RepeatGroup | null = null
  for (const rowMeta of rowLayoutItems) {
    if (rowMeta.isRepeat) {
      const sameRun = curGroup && curGroup.endRow === rowMeta.rowIdx - 1 && curGroup.count === rowMeta.repeatCount
      if (sameRun && curGroup) {
        curGroup.endRow = rowMeta.rowIdx
        curGroup.items.push(...rowMeta.items)
      } else {
        curGroup = {
          startRow: rowMeta.rowIdx,
          endRow: rowMeta.rowIdx,
          count: rowMeta.repeatCount,
          items: [...rowMeta.items],
          title: rowMeta.items[0]?.label || 'Repeated Blocks',
        }
        repGroups.push(curGroup)
      }
    } else {
      curGroup = null
    }
  }

  let repeatedBlockContainer: DiagramLayout['repeatedBlockContainer'] | undefined
  if (repGroups.length === 1) {
    const g = repGroups[0]
    const gxMin = Math.min(...g.items.map(n => n.leftX)) - 30
    const gxMax = Math.max(...g.items.map(n => n.rightX)) + 52
    const gyMin = Math.min(...g.items.map(n => n.topY)) - 66
    const gyMax = Math.max(...g.items.map(n => n.bottomY)) + 26
    repeatedBlockContainer = {
      x: gxMin,
      y: gyMin,
      w: gxMax - gxMin,
      h: gyMax - gyMin,
      numLayers: g.count,
      label: `${g.count} × ${compactContainerTitle(g.title, 25)}`,
    }
  } else if (repGroups.length > 1) {
    for (const g of repGroups) {
      const gxMin = Math.min(...g.items.map(n => n.leftX)) - 30
      const gxMax = Math.max(...g.items.map(n => n.rightX)) + 54
      const gyMin = Math.min(...g.items.map(n => n.topY)) - 76
      const gyMax = Math.max(...g.items.map(n => n.bottomY)) + 26
      structuralContainers.push({
        x: gxMin,
        y: gyMin,
        w: gxMax - gxMin,
        h: gyMax - gyMin,
        label: `${g.count} × ${compactContainerTitle(g.title, 25)}`,
        repeatCount: g.count,
      })
    }
  }

  const blkLeftBound = repeatedBlockContainer
    ? repeatedBlockContainer.x
    : structuralContainers.length > 0
      ? Math.min(...structuralContainers.map(s => s.x))
      : outerContainer.x
  for (const sp of sidePills) {
    sp.x = Math.min(sp.x, blkLeftBound - sp.w - 34)
  }

  const rowIndexById = new Map<string, number>()
  reversedRows.forEach((row, rIdx) => {
    for (const item of row.items) rowIndexById.set(item.id, rIdx)
  })
  const skipRoutes: RailRoute[] = []
  let skipIdx = 0
  for (const e of ir.edges) {
    const src = allNodes.get(e.from)
    const dst = allNodes.get(e.to)
    if (!src || !dst) continue
    const srcRow = rowIndexById.get(src.id) ?? 0
    const dstRow = rowIndexById.get(dst.id) ?? 0
    const isSkipJump = Math.abs(srcRow - dstRow) > 1
    if (isSkipJump) {
      const baseRight = Math.max(
        src.rightX,
        dst.rightX,
        ...(structuralContainers.map(s => s.x + s.w)),
        repeatedBlockContainer ? repeatedBlockContainer.x + repeatedBlockContainer.w : 0
      )
      skipRoutes.push({
        kind: 'skip',
        fromId: src.id,
        toId: dst.id,
        fromX: src.rightX + 2,
        fromY: src.y + src.height / 2,
        railX: baseRight + 32 + skipIdx * 28,
        toX: dst.rightX + 2,
        toY: dst.y + dst.height / 2,
        label: e.label ? (e.label.toLowerCase().startsWith('skip') ? e.label : `skip: ${e.label}`) : 'skip',
      })
      skipIdx++
    } else if (srcRow === dstRow) {
      const goRight = src.cx <= dst.cx
      spineEdges.push({
        fromId: src.id,
        toId: dst.id,
        fromX: goRight ? src.rightX + 2 : src.leftX - 2,
        fromY: src.y + src.height / 2,
        toX: goRight ? dst.leftX - 2 : dst.rightX + 2,
        toY: dst.y + dst.height / 2,
        label: e.label,
        style: e.dashed ? 'dashed' : 'solid',
      })
    } else {
      spineEdges.push({
        fromId: src.id,
        toId: dst.id,
        fromX: src.cx,
        fromY: src.topY,
        toX: dst.cx,
        toY: dst.bottomY + 3,
        label: e.label,
        style: e.dashed ? 'dashed' : 'solid',
      })
    }
  }

  // Hourglass specialization: when an hourglass DAG omits explicit skip jumps between
  // encoder down-stages and decoder up-stages, synthesize paired U-Net skip rails.
  if (options?.variant === 'hourglass' && skipRoutes.length === 0) {
    const downNodes = rootNodes.filter(n => n.details?.componentKind === 'unet_down')
    const upNodes = rootNodes.filter(n => n.details?.componentKind === 'unet_up')
    const pairCount = Math.min(downNodes.length, upNodes.length)
    for (let k = 0; k < pairCount; k++) {
      const src = downNodes[k]
      const dst = upNodes[pairCount - 1 - k]
      const baseRight = Math.max(
        src.rightX,
        dst.rightX,
        ...(structuralContainers.map(s => s.x + s.w)),
        repeatedBlockContainer ? repeatedBlockContainer.x + repeatedBlockContainer.w : 0
      )
      skipRoutes.push({
        kind: 'skip',
        fromId: src.id,
        toId: dst.id,
        fromX: src.rightX + 2,
        fromY: src.y + src.height / 2,
        railX: baseRight + 32 + skipIdx * 28,
        toX: dst.rightX + 2,
        toY: dst.y + dst.height / 2,
        label: `skip: concat (${src.label.split(' ')[0]})`,
      })
      skipIdx++
    }
  }

  for (const sr of skipRoutes) {
    skipRails.push(railRouteToSkipRail(sr))
  }

  const containerLeftsWithBrace: number[] = []
  const containerRights: number[] = []
  const containerTops: number[] = []
  const containerBots: number[] = []
  if (repeatedBlockContainer) {
    containerLeftsWithBrace.push(repeatedBlockContainer.x - (repeatedBlockContainer.numLayers > 1 ? 68 : 0))
    containerRights.push(repeatedBlockContainer.x + repeatedBlockContainer.w)
    containerTops.push(repeatedBlockContainer.y)
    containerBots.push(repeatedBlockContainer.y + repeatedBlockContainer.h)
  }
  for (const sc of structuralContainers) {
    containerLeftsWithBrace.push(sc.x - (sc.repeatCount && sc.repeatCount > 1 ? 66 : 0))
    containerRights.push(sc.x + sc.w)
    containerTops.push(sc.y)
    containerBots.push(sc.y + sc.h)
  }

  const finalMinX = Math.min(contentMinX - 52, ...containerLeftsWithBrace) - 24
  const finalMaxX = Math.max(
    contentMaxX + 52,
    ...containerRights,
    ...residualRails.map(rr => rr.railX + 20),
    ...skipRails.map(sk => sk.railX + 34)
  ) + 24
  const finalMinY = Math.min(contentMinY - 46, ...containerTops.map(t => t - 26))
  const finalMaxY = Math.max(contentMaxY + 42, ...containerBots.map(b => b + 24))
  outerContainer.x = finalMinX
  outerContainer.y = finalMinY
  outerContainer.w = finalMaxX - finalMinX
  outerContainer.h = finalMaxY - finalMinY

  const topRowItems = rowLayoutItems[0]?.items ?? []
  const botRowItems = rowLayoutItems[rowLayoutItems.length - 1]?.items ?? []
  const externalIO: DiagramLayout['externalIO'] =
    topRowItems[0] && botRowItems[0]
      ? {
          outputLabel: ir.outputLabel,
          outputSource: { cx: topRowItems[0].cx, topY: topRowItems[0].topY },
          inputLabel: ir.inputLabel,
          inputTargets: botRowItems.map(n => ({ cx: n.cx, bottomY: n.bottomY })),
        }
      : undefined

  const leftObstacleMinX = Math.min(
    outerContainer.x,
    ...(sidePills.length ? sidePills.map(s => s.x) : [outerContainer.x]),
    repeatedBlockContainer ? repeatedBlockContainer.x - 52 : outerContainer.x
  )
  const calloutX = leftObstacleMinX - 42
  const topAnchor = topRowItems[0]
  const midAnchor = rowLayoutItems[Math.floor(rowLayoutItems.length / 2)]?.items[0]
  const botAnchor = botRowItems[0]

  if (topAnchor) {
    const domWrapped = wrapLines(ir.domainLabel, 26)
    const subShort = ir.subfamilyId.split('.').slice(1).join('.').replace(/_/g, ' ')
    const customMech = spec.customArch?.distinctiveMechanisms?.[0]
    const customWrapped = customMech ? wrapLines(customMech, 28) : []
    const extraLeftLines: Array<[string, string][]> = (ir.customLeftCallouts ?? []).slice(0, 2).map(c => [
      [`${c.title}: `, ''],
      [wrapLines(c.detail, 26)[0], 'accent'],
    ])
    const extraRightLines: Array<[string, string][]> = (ir.customRightCallouts ?? []).slice(0, 2).map(c => [
      [`${c.title}: `, ''],
      [wrapLines(c.detail, 26)[0], 'accent'],
    ])
    if (magnifiedInsets.length === 0) {
      callouts.push({
        x: outerContainer.x + outerContainer.w + 46,
        y: topAnchor.y + 8,
        align: 'start',
        lines: [
          [['Domain: ', ''], [domWrapped[0], 'accent']],
          ...(domWrapped[1] ? [[[domWrapped[1], 'accent']] as [string, string][]] : []),
          [['Subfamily: ', ''], [subShort, 'accent']],
          ...(customWrapped[0] ? [[['Mechanism: ', ''], [customWrapped[0], 'accent']] as [string, string][]] : []),
          ...extraRightLines,
        ],
        targetX: topAnchor.rightX + 4,
        targetY: topAnchor.y + 26,
      })
      if (extraLeftLines.length > 0) {
        callouts.push({
          x: calloutX,
          y: topAnchor.y + 12,
          align: 'end',
          lines: extraLeftLines,
          targetX: topAnchor.leftX - 4,
          targetY: topAnchor.y + 24,
        })
      }
    } else {
      callouts.push({
        x: calloutX,
        y: topAnchor.y + 12,
        align: 'end',
        lines: [
          [['Domain: ', ''], [domWrapped[0], 'accent']],
          [['Subfamily: ', ''], [subShort, 'accent']],
          ...(customWrapped[0] ? [[['Key: ', ''], [customWrapped[0], 'accent']] as [string, string][]] : []),
          ...extraLeftLines,
        ],
        targetX: topAnchor.leftX - 4,
        targetY: topAnchor.y + 24,
      })
      if (extraRightLines.length > 0) {
        callouts.push({
          x: insetX,
          y: nextInsetY + 16,
          align: 'start',
          lines: extraRightLines,
          targetX: topAnchor.rightX + 4,
          targetY: topAnchor.y + 26,
        })
      }
    }
  }
  if (midAnchor && midAnchor.id !== topAnchor?.id && midAnchor.id !== botAnchor?.id) {
    const scaleLine: [string, string][] =
      spec.total_params && spec.total_params > 0
        ? [['Parameters: ', ''], [fmtShortParams(spec.total_params) || String(spec.total_params), 'accent']]
        : [['Stages: ', ''], [`${ir.nodes.length} structural modules`, 'accent']]
    const shapeWrapped = wrapLines(midAnchor.shape_str || ir.subfamilyTitle, 28)
    callouts.push({
      x: calloutX,
      y: midAnchor.y + 14,
      align: 'end',
      lines: [scaleLine, [['Shape: ', ''], [shapeWrapped[0], 'accent']]],
      targetX: midAnchor.leftX - 4,
      targetY: midAnchor.y + 26,
    })
  }
  if (botAnchor && botAnchor.id !== topAnchor?.id) {
    const inWrapped = wrapLines(ir.inputLabel, 26)
    const totalMatchedTensors = rootNodes.reduce((acc, n) => acc + (n.tensors?.length ?? 0), 0)
    const metaLine: [string, string][] =
      totalMatchedTensors > 0
        ? [['SafeTensors: ', ''], [`${totalMatchedTensors} verified tensors`, 'accent']]
        : [['Stages: ', ''], [`${ir.nodes.length} pipeline blocks`, 'accent']]
    callouts.push({
      x: calloutX,
      y: botAnchor.y + 16,
      align: 'end',
      lines: [[['Input: ', ''], [inWrapped[0], 'accent']], metaLine],
      targetX: botAnchor.leftX - 4,
      targetY: botAnchor.y + 30,
    })
  }

  const estCalloutLeft = callouts.reduce((minX, c) => {
    const maxLen = Math.max(1, ...c.lines.map(r => r.map(([t]) => t).join('').length))
    return Math.min(minX, c.align === 'end' ? c.x - maxLen * 10.5 : c.x)
  }, outerContainer.x)
  const shiftX = Math.max(0, Math.round(32 - estCalloutLeft))
  if (shiftX > 0) {
    for (const n of rootNodes) {
      n.x += shiftX
      n.cx += shiftX
      n.leftX += shiftX
      n.rightX += shiftX
    }
    outerContainer.x += shiftX
    if (repeatedBlockContainer) repeatedBlockContainer.x += shiftX
    for (const sc of structuralContainers) sc.x += shiftX
    for (const rr of residualRails) {
      rr.startCx += shiftX
      rr.railX += shiftX
      rr.endCx += shiftX
    }
    for (const sk of skipRails) {
      sk.fromX += shiftX
      sk.railX += shiftX
      sk.toX += shiftX
    }
    for (const ra of residualAddNodes) ra.cx += shiftX
    for (const sp of sidePills) {
      sp.x += shiftX
      sp.targetX += shiftX
    }
    for (const se of spineEdges) {
      se.fromX += shiftX
      se.toX += shiftX
    }
    for (const ins of magnifiedInsets) {
      ins.x += shiftX
      ins.sourceX += shiftX
      for (const ch of ins.children) {
        ch.x += shiftX
        ch.cx += shiftX
        ch.leftX += shiftX
        ch.rightX += shiftX
      }
      for (const ie of ins.edges) {
        ie.fromX += shiftX
        ie.toX += shiftX
      }
    }
    for (const c of callouts) {
      c.x += shiftX
      c.targetX += shiftX
    }
    if (externalIO) {
      externalIO.outputSource.cx += shiftX
      for (const tgt of externalIO.inputTargets) tgt.cx += shiftX
    }
  }

  const estCalloutRight = callouts.reduce((maxR, c) => {
    if (c.align === 'end') return maxR
    const maxLen = Math.max(1, ...c.lines.map(r => r.map(([t]) => t).join('').length))
    return Math.max(maxR, c.x + maxLen * 10.5)
  }, 0)
  const insetRight = magnifiedInsets.length > 0
    ? insetX + shiftX + insetW + 60
    : Math.max(outerContainer.x + outerContainer.w + 100, maxContentRight + shiftX + 140, estCalloutRight + 40)
  const maxCalloutBottom = callouts.reduce((maxY, c) => Math.max(maxY, c.y + c.lines.length * 18 + 24), 0)
  const totalWidth = Math.max(1120, insetRight)
  const totalHeight = Math.max(700, outerContainer.y + outerContainer.h + 110, y + 96, nextInsetY + 60, maxCalloutBottom)

  return {
    width: totalWidth,
    height: totalHeight,
    viewBox: `0 0 ${totalWidth} ${totalHeight}`,
    modality: spec.modality,
    rootNodes,
    allNodes,
    residualRails,
    skipRails: skipRails.length > 0 ? skipRails : undefined,
    residualAddNodes,
    sidePills,
    externalIO,
    spineEdges,
    magnifiedInsets,
    callouts,
    outerContainer,
    repeatedBlockContainer,
    structuralContainers: structuralContainers.length > 0 ? structuralContainers : undefined,
  }
}

export function mountDeclarativeSideBranches(
  layout: DiagramLayout,
  spec: ArchSpec,
  state: WorkspaceState
): DiagramLayout {
  const branches = spec.side_branches
  if (!branches || branches.length === 0 || state.focusedNodeId || layout.rootNodes.length === 0) {
    return layout
  }

  const L = state.selectedLayer || 0
  const allNodes = new Map(layout.allNodes)
  const rootNodes = [...layout.rootNodes]
  const skipRails = [...(layout.skipRails ?? [])]
  const placedBoxes: Array<{ x: number; y: number; w: number; h: number }> = rootNodes.map(n => ({
    x: n.x,
    y: n.y,
    w: n.width,
    h: n.height,
  }))
  for (const ins of layout.magnifiedInsets ?? []) {
    placedBoxes.push({ x: ins.x, y: ins.y, w: ins.width, h: ins.height })
  }

  let nextWidth = layout.width
  let nextHeight = layout.height

  const pickAnchor = (attachTo: string): LayoutedNode => {
    const direct = allNodes.get(attachTo)
    if (direct) return direct
    if (attachTo === 'head') {
      return (
        allNodes.get('lm_head') ??
        allNodes.get('final_norm') ??
        allNodes.get('vision_head') ??
        rootNodes[0]
      )
    }
    if (attachTo === 'stem') {
      return (
        allNodes.get('embed_tokens') ??
        allNodes.get('tokens_io') ??
        allNodes.get('vision_patch_embed') ??
        rootNodes[rootNodes.length - 1]
      )
    }
    if (attachTo === 'backbone') {
      return (
        allNodes.get(`layer_${L}_attention`) ??
        allNodes.get(`layer_${L}_moe`) ??
        allNodes.get(`layer_${L}_ffn`) ??
        rootNodes[Math.floor(rootNodes.length / 2)]
      )
    }
    return rootNodes[0]
  }

  for (const br of branches) {
    const branchId = `branch_${br.id}`
    if (allNodes.has(branchId)) continue

    const anchor = pickAnchor(br.attachTo)
    const w = 276
    const h = 78
    const targetY = Math.max(96, Math.round(anchor.y + anchor.height / 2 - h / 2))

    // Find a right-side X lane that clears every existing node and magnified inset in this Y band
    let minRightInBand = Math.max(anchor.rightX, (layout.outerContainer?.x ?? 0) + (layout.outerContainer?.w ?? 0))
    for (const box of placedBoxes) {
      const yOverlap = !(box.y + box.h + 14 < targetY || box.y - 14 > targetY + h)
      if (yOverlap) {
        minRightInBand = Math.max(minRightInBand, box.x + box.w)
      }
    }
    const boxX = Math.max(anchor.rightX + 58, minRightInBand + 48)
    let boxY = targetY
    while (
      placedBoxes.some(
        b =>
          !(b.x + b.w + 12 < boxX || b.x - 12 > boxX + w || b.y + b.h + 12 < boxY || b.y - 12 > boxY + h),
      )
    ) {
      boxY += h + 18
    }

    const semNode: SemanticNode = {
      id: branchId,
      kind: br.attachTo === 'head' ? 'lm_head' : 'structural_module',
      label: br.label,
      sublabel: br.sublabel,
      badge: br.badge ?? 'BRANCH',
      component: br.attachTo === 'head' ? 'head' : 'text',
      params: null,
      verified_params: null,
      estimated_params: null,
      param_source: 'config_estimate',
      shape_str: `[1, S, ${spec.hidden_size || 768}]`,
      is_expandable: false,
      default_detail_level: 1,
      description: br.narration ?? br.sublabel ?? br.label,
    }

    const layouted = makeLayouted(semNode, boxX + w / 2, boxY, w, h)
    rootNodes.push(layouted)
    allNodes.set(branchId, layouted)
    placedBoxes.push({ x: boxX, y: boxY, w, h })

    const route: RailRoute = {
      kind: 'branch',
      fromId: anchor.id,
      toId: branchId,
      fromX: anchor.rightX,
      fromY: anchor.y + anchor.height / 2,
      railX: Math.round((anchor.rightX + boxX) / 2),
      toX: boxX,
      toY: boxY + h / 2,
      label: br.badge ?? br.id,
      style: 'dashed',
    }
    skipRails.push(railRouteToSkipRail(route))
    nextWidth = Math.max(nextWidth, boxX + w + 48)
    nextHeight = Math.max(nextHeight, boxY + h + 48)
  }

  return {
    ...layout,
    width: nextWidth,
    height: nextHeight,
    viewBox: `0 0 ${nextWidth} ${nextHeight}`,
    rootNodes,
    allNodes,
    skipRails: skipRails.length > 0 ? skipRails : undefined,
  }
}
