import { deltaAt, usesRope } from '../spec'
import { renderTensorScene, type DiagramCamera } from './tensorScene'
import { SVG, escapeHtml, fmtParams } from '../render/svg'
import { accentFor, scopeId, stylesheet, pillTint } from '../render/tokens'
import { textWidth } from '../render/widths'
import type { ArchSpec } from '../spec'
import type { DiagramLayout, LayoutedNode, WorkspaceState } from './types'

function splitComposableHeadline(label: string): [string, string] | [string] {
  const words = label.trim().split(/\s+/)
  if (words.length <= 2) return [label]
  let best = Math.ceil(words.length / 2)
  let bestDiff = Infinity
  for (let i = 1; i < words.length; i++) {
    const lLen = words.slice(0, i).join(' ').length
    const rLen = words.slice(i).join(' ').length
    const diff = Math.abs(lLen - rLen)
    if (diff < bestDiff) {
      bestDiff = diff
      best = i
    }
  }
  return [words.slice(0, best).join(' '), words.slice(best).join(' ')]
}

function attnLines(s: ArchSpec, n: LayoutedNode): [string, string][][] {
  if (n.details?.subfamilyId || n.details?.componentKind) {
    const parts = splitComposableHeadline(n.label)
    if (parts.length === 2) {
      return [[[parts[0] + ' ', 'white']], [[parts[1], 'accent-dark']]]
    }
    return [[[parts[0], 'white']]]
  }
  if (n.kind === 'attention' && deltaAt(s, n.layerIndex ?? 0)) {
    return [[['Gated DeltaNet', 'white']], [['Linear attention', 'accent-dark']]]
  }
  if (n.kind === 'vision_attention' || n.is_causal === false) {
    if (n.kind === 'cross_attention') {
      const sub = s.modality === 'encoder_decoder' ? '(Q_dec · K,V_encᵀ)' : '(Q_text · K,V_visᵀ)'
      return [[['Cross-Attention', 'white']], [[sub, 'accent-dark']]]
    }
    const mode = s.vision?.attention.attention_mode
    if (mode === 'windowed_plus_full') {
      const isFull = s.vision?.attention.fullatt_block_indexes?.includes(n.layerIndex ?? 0)
      return isFull
        ? [[['Bidirectional ', 'white'], ['Full', 'accent-dark']], [['self-attention', 'white']]]
        : [[['Bidirectional ', 'white'], ['Windowed', 'accent-dark']], [['self-attention', 'white']]]
    }
    if (mode === 'block_diagonal') {
      return [[['Bidirectional ', 'white'], ['Block-Diag', 'accent-dark']], [['self-attention', 'white']]]
    }
    return [[['Bidirectional', 'white']], [['Self-Attention', 'accent-dark']]]
  }

  if (s.delta?.indexBudget) return [[['Indexed GQA', 'white']], [[`Budget ${s.delta.indexBudget}`, 'accent-dark']]]
  const k = s.attention.kind
  const layerType = s.layer_types?.[n.layerIndex ?? 0]
  const isSliding = Boolean(
    s.attention?.sliding_window && (!s.layer_types || layerType === 'sliding_attention')
  )
  if (s.modality === 'vlm' && s.fusion?.image_token_bidirectional) {
    if (isSliding) {
      return [[['Prefix-Bidir + ', 'accent-dark'], [`Sliding W=${s.attention.sliding_window}`, 'white']], [[`${k} attention`, 'white']]]
    }
    return [[['Prefix-Bidir + ', 'accent-dark'], [s.layer_types ? 'Full Causal' : 'Causal', 'white']], [[`${k} attention`, 'white']]]
  }
  if (isSliding) {
    return [[['Sliding ', 'accent-dark'], [`W=${s.attention.sliding_window}`, 'white']], [[`${k} causal attention`, 'white']]]
  }
  if (k === 'MLA') {
    return [[['Multi-head ', 'white'], ['Latent', 'accent-dark']], [['Attention', 'white']]]
  }
  if (k === 'GQA') {
    return [[['Masked ', 'white'], ['grouped-query', 'accent-dark']], [['attention', 'white']]]
  }
  if (k === 'MQA') {
    return [[['Masked ', 'white'], ['multi-query', 'accent-dark']], [['attention', 'white']]]
  }
  return [[['Masked multi-head', 'white']], [['attention', 'white']]]
}

function displayName(name: string): string {
  const words = name.trim().split(/[-_ ]+/)
  const out: string[] = []
  for (const w of words) {
    if (/^\d+(\.\d+)?[bm]$/i.test(w)) {
      out.push(`(${w.toUpperCase()})`)
    } else if (/^vit$/i.test(w)) {
      out.push('ViT')
    } else if (/^(gpt|gpt2|oss|glm|lfm|moe|ai|xl|vl|clip)$/i.test(w)) {
      out.push(w.toUpperCase())
    } else if (w === w.toLowerCase()) {
      out.push(w.charAt(0).toUpperCase() + w.slice(1))
    } else {
      out.push(w)
    }
  }
  return out.join(' ')
}

function fitFontSize(text: string, maxWidth: number, idealSize: number, bold = false): number {
  const w = textWidth(text, 1, bold)
  if (w <= 0) return idealSize
  return Math.min(idealSize, maxWidth / w)
}

function wrapLinesToWidth(
  text: string,
  maxWidth: number,
  fontSize: number,
  maxLines = 2,
  bold = false
): string[] {
  const words = text.trim().split(/\s+/)
  if (words.length <= 1) return [text.trim()]
  const lines: string[] = []
  let cur = ''
  for (const w of words) {
    const candidate = cur ? `${cur} ${w}` : w
    if (!cur || textWidth(candidate, fontSize, bold) <= maxWidth) {
      cur = candidate
    } else {
      lines.push(cur)
      cur = w
      if (lines.length === maxLines - 1) {
        continue
      }
    }
  }
  if (cur) {
    if (lines.length < maxLines) {
      lines.push(cur)
    } else {
      lines[lines.length - 1] = `${lines[lines.length - 1]} ${cur}`
    }
  }
  return lines.length ? lines : [text.trim()]
}

export interface RenderOptions {
  interactive?: boolean
  camera?: DiagramCamera
  viewportScale?: number
  selectedNodeId?: string | null
  focusedNodeId?: string | null
}

/**
 * Render dynamic DiagramLayout into publication-grade vector SVG
 */
export function renderSemanticDiagram(
  layout: DiagramLayout,
  spec: ArchSpec,
  state: WorkspaceState,
  options: RenderOptions = {}
): string {
  const accent = accentFor(spec.model_type)
  const isInteractive = options.interactive ?? true
  const selectedId = options.selectedNodeId || state.selectedNodeId
  if (options.camera) {
    return renderTensorScene(layout, options.camera, selectedId, options.viewportScale ?? 1, spec, state)
  }

  const g = new SVG()
  const primaryCx = layout.outerContainer
    ? layout.outerContainer.x + layout.outerContainer.w / 2
    : layout.repeatedBlockContainer
      ? layout.repeatedBlockContainer.x + layout.repeatedBlockContainer.w / 2
      : layout.visionRepeatedBlockContainer
        ? layout.visionRepeatedBlockContainer.x + layout.visionRepeatedBlockContainer.w / 2
        : 470

  // Focus Mode Title or Model Title
  if (state.focusedNodeId) {
    const focusNode = layout.rootNodes[0]
    const title = focusNode?.label ?? displayName(spec.name)
    const titleSize = fitFontSize(title, layout.width - 80, 36, true)
    const focusCx = layout.width / 2
    g.text(focusCx, 60, title, titleSize, 'accent', 'middle', 800)
    g.text(focusCx, 92, `Isolated Component View · ${spec.name}`, 16, '', 'middle', 500)
  } else {
    const title = displayName(spec.name.slice(spec.name.lastIndexOf('/') + 1) || spec.name)
    const titleSize = fitFontSize(title, Math.max(520, primaryCx * 1.6), 44, true)
    g.text(primaryCx, 54, title, titleSize, 'accent', 'middle', 800)
  }

  const drawSecondaryTower = (
    outer: DiagramLayout['visionOuterContainer'] | undefined,
    repeated: { x: number; y: number; w: number; h: number; numLayers: number; label?: string } | undefined,
    fallbackLabel: string,
  ) => {
    if (outer) {
      g.rect(outer.x, outer.y, outer.w, outer.h, 36, 'visionouter')
    }
    if (repeated) {
      g.rect(repeated.x, repeated.y, repeated.w, repeated.h, 28, 'visionblockc')
      const lbl = repeated.label || fallbackLabel
      const maxHdrW = Math.max(110, repeated.w * 0.43 - 18)
      const size = fitFontSize(lbl, maxHdrW, 15, true)
      g.text(repeated.x + 16, repeated.y + 26, lbl, size, 'accent', 'start', 700)
      if (repeated.numLayers > 1) {
        const braceBot = repeated.y + repeated.h - 16
        const braceTop = Math.max(repeated.y + 44, braceBot - 92)
        g.curlyBrace(repeated.x - 16, braceTop, braceBot, 13)
        g.text(repeated.x - 22, (braceTop + braceBot) / 2 + 7, `${repeated.numLayers} ×`, 18, 'accent', 'end', 800)
      }
    }
  }

  // Draw secondary towers (Vision, Encoder in Encoder-Decoder)
  drawSecondaryTower(
    layout.visionOuterContainer,
    layout.visionRepeatedBlockContainer,
    `${layout.visionRepeatedBlockContainer?.numLayers ?? 1} × Vision Blocks (Bidirectional)`,
  )
  drawSecondaryTower(
    layout.encoderOuterContainer,
    layout.encoderRepeatedBlockContainer,
    `${layout.encoderRepeatedBlockContainer?.numLayers ?? 1} × Encoder Blocks (Bidirectional)`,
  )

  // Draw LLM / Decoder Containers (if present)
  if (layout.outerContainer) {
    const oc = layout.outerContainer
    g.rect(oc.x, oc.y, oc.w, oc.h, 40, 'outer')
    if (oc.label && spec.modality === 'structural') {
      const ocSize = fitFontSize(oc.label, oc.w - 40, 15, true)
      g.text(oc.x + 22, oc.y + 26, oc.label, ocSize, 'mono', 'start', 700)
    }
  }
  if (layout.structuralContainers) {
    for (const sc of layout.structuralContainers) {
      g.rect(sc.x, sc.y, sc.w, sc.h, 26, 'blockc')
      const scMaxW = Math.max(110, sc.w * 0.43 - 18)
      const scSize = fitFontSize(sc.label, scMaxW, 14.5, true)
      g.text(sc.x + 18, sc.y + 24, sc.label, scSize, 'accent', 'start', 700)
      if (sc.repeatCount && sc.repeatCount > 1) {
        const braceBot = sc.y + sc.h - 14
        const braceTop = Math.max(sc.y + 42, braceBot - 92)
        g.curlyBrace(sc.x - 16, braceTop, braceBot, 13)
        g.text(sc.x - 22, (braceTop + braceBot) / 2 + 7, `${sc.repeatCount} ×`, 18, 'accent', 'end', 800)
      }
    }
  }
  if (layout.repeatedBlockContainer) {
    const rbc = layout.repeatedBlockContainer
    g.rect(rbc.x, rbc.y, rbc.w, rbc.h, 34, 'blockc')
    // A selected hybrid layer can contain a unique operation such as the Qwen 4 table.
    const lbl = spec.delta ? `Text layer ${state.selectedLayer} · ${rbc.numLayers} layers total` : rbc.label || `${rbc.numLayers} × Decoder blocks`
    const lblMaxW = spec.delta ? rbc.w - 36 : Math.max(120, rbc.w * 0.44 - 16)
    const lblSize = fitFontSize(lbl, lblMaxW, 15.5, true)
    g.text(rbc.x + 18, rbc.y + 28, lbl, lblSize, 'accent', 'start', 700)
    if (rbc.numLayers > 1 && !spec.delta) {
      const braceBot = rbc.y + rbc.h - 18
      const braceTop = Math.max(rbc.y + 48, braceBot - 104)
      g.curlyBrace(rbc.x - 18, braceTop, braceBot, 14)
      g.text(rbc.x - 24, (braceTop + braceBot) / 2 + 8, `${rbc.numLayers} ×`, 21, 'accent', 'end', 800)
    }
  }

  function nodeAttrs(n: LayoutedNode): string {
    if (!isInteractive) return ''
    const isSelected = selectedId === n.id
    return `data-node-id="${escapeHtml(n.id)}" data-expandable="${n.is_expandable}" data-expanded="${n.isExpanded}" role="button" tabindex="0" aria-label="${escapeHtml(n.label)}" aria-pressed="${isSelected}" ${n.is_expandable ? `aria-expanded="${n.isExpanded}"` : ''} class="interactive-node node-kind-${n.kind} ${isSelected ? 'node-selected' : ''}"`
  }

  // Render Residual Rails with smooth rounded corners
  for (const rail of layout.residualRails) {
    const cr = Math.min(12, Math.abs(rail.startY - rail.endY) * 0.25, Math.abs(rail.railX - rail.startCx) * 0.25)
    g.path(
      `M ${rail.startCx} ${rail.startY} L ${rail.railX - cr} ${rail.startY} Q ${rail.railX} ${rail.startY} ${rail.railX} ${rail.startY - cr} L ${rail.railX} ${rail.endY + cr} Q ${rail.railX} ${rail.endY} ${rail.railX - cr} ${rail.endY}`
    )
    g.arrow(rail.railX - cr, rail.endY, rail.endCx, rail.endY)
  }

  // Render Orthogonal Skip Connections & Right-Side Branch Rails cleanly
  if (layout.skipRails && !state.focusedNodeId) {
    for (const sk of layout.skipRails) {
      const goesRight = sk.toX > sk.railX
      const dy = Math.abs(sk.toY - sk.fromY)
      if (goesRight && dy < 6) {
        g.path(`M ${sk.fromX} ${sk.fromY} L ${sk.toX - 10} ${sk.toY}`, 'flow-dashed')
        g.arrow(sk.toX - 10, sk.toY, sk.toX, sk.toY, 'flow-dashed', 10)
      } else if (goesRight) {
        const signY = sk.toY < sk.fromY ? -1 : 1
        const dxIn = Math.abs(sk.railX - sk.fromX)
        const dxOut = Math.abs(sk.toX - sk.railX)
        const cr = Math.min(12, dxIn * 0.35, dxOut * 0.35, dy * 0.25)
        g.path(
          `M ${sk.fromX} ${sk.fromY} L ${sk.railX - cr} ${sk.fromY} Q ${sk.railX} ${sk.fromY} ${sk.railX} ${sk.fromY + signY * cr} L ${sk.railX} ${sk.toY - signY * cr} Q ${sk.railX} ${sk.toY} ${sk.railX + cr} ${sk.toY} L ${sk.toX - 10} ${sk.toY}`,
          'flow-dashed'
        )
        g.arrow(sk.toX - 10, sk.toY, sk.toX, sk.toY, 'flow-dashed', 10)
      } else {
        const signY = sk.toY < sk.fromY ? -1 : 1
        const dx = Math.abs(sk.railX - sk.fromX)
        const cr = Math.min(14, dx * 0.35, dy * 0.25)
        g.path(
          `M ${sk.fromX} ${sk.fromY} L ${sk.railX - cr} ${sk.fromY} Q ${sk.railX} ${sk.fromY} ${sk.railX} ${sk.fromY + signY * cr} L ${sk.railX} ${sk.toY - signY * cr} Q ${sk.railX} ${sk.toY} ${sk.railX - cr} ${sk.toY} L ${sk.toX + 10} ${sk.toY}`,
          'flow-dashed'
        )
        g.arrow(sk.toX + 10, sk.toY, sk.toX, sk.toY, 'flow-dashed', 10)
      }
      if (sk.label && (!goesRight || dy >= 24)) {
        const midY = (sk.fromY + sk.toY) / 2
        const lblW = Math.max(42, textWidth(sk.label, 11, true) + 14)
        g.rect(sk.railX - lblW / 2, midY - 11, lblW, 22, 6, 'pill')
        g.text(sk.railX, midY + 4, sk.label, 11, 'mono', 'middle', 700)
      }
    }
  }

  if (layout.residualAddNodes) {
    for (const plus of layout.residualAddNodes) {
      g.plusNode(plus.cx, plus.cy, plus.r ?? 13)
    }
  }

  // Render Side Conditioning Pills (e.g. RoPE / Flow Schedule t / Graph PE / Speaker Cond)
  if (!state.focusedNodeId && layout.sidePills) {
    for (const sp of layout.sidePills) {
      g.rect(sp.x, sp.y, sp.w, sp.h, 12, sp.cls || 'pill')
      const midY = sp.y + sp.h / 2
      if (sp.sublabel) {
        const lSize = fitFontSize(sp.label, sp.w - 20, 14, true)
        const sSize = fitFontSize(sp.sublabel, sp.w - 20, 10.5, false)
        g.text(sp.x + sp.w / 2, sp.y + sp.h * 0.43, sp.label, lSize, 'accent', 'middle', 700)
        g.text(sp.x + sp.w / 2, sp.y + sp.h * 0.77, sp.sublabel, sSize, 'mono', 'middle', 500)
      } else {
        const lSize = fitFontSize(sp.label, sp.w - 20, 15, true)
        g.text(sp.x + sp.w / 2, midY + lSize * 0.35, sp.label, lSize, '', 'middle', 600)
      }
      g.arrow(sp.x + sp.w, midY, sp.targetX, sp.targetY, 'flow', 10)
    }
  }

  // Render Nodes
  for (const n of layout.rootNodes) {
    const isFocusGroup = Boolean(state.focusedNodeId && n.children?.length)
    g.raw(isFocusGroup ? '<g>' : `<g ${nodeAttrs(n)}>`)
    renderNode(g, n, spec, state, nodeAttrs, isInteractive)
    g.raw('</g>')
  }

  // Render Side Magnified Insets
  if (layout.magnifiedInsets && layout.magnifiedInsets.length > 0) {
    const fusionNode = layout.rootNodes.find(n => n.kind === 'mm_fusion')
    const rightTowerClearY =
      layout.rootNodes.filter(n => n.cx > 600).reduce((m, n) => Math.max(m, n.bottomY), 1080) + 26
    let vlmLeftIdx = 0
    let shiftedRightIdx = 0

    for (const inset of layout.magnifiedInsets) {
      const srcMidY = (inset.sourceTopY + inset.sourceBottomY) / 2
      const insetMidY = inset.y + inset.height / 2
      const isVlmLeftTower = spec.modality === 'vlm' && inset.sourceX < 600

      if (isVlmLeftTower) {
        const idx = vlmLeftIdx++
        const corridorY = rightTowerClearY + idx * 14
        const rightLaneX = inset.x - 16 - idx * 10
        const cr = 10

        const isProjector = inset.id === 'projector_magnified_inset' || (fusionNode ? srcMidY < fusionNode.bottomY : false)
        if (isProjector) {
          const srcNode = layout.rootNodes.find(
            n => Math.abs(n.rightX - inset.sourceX) < 4 && srcMidY >= n.y && srcMidY <= n.bottomY
          )
          const exitX = srcNode ? srcNode.leftX : inset.sourceX
          const leftMarginX = Math.max(18, (layout.visionOuterContainer?.x ?? 85) - 56 - idx * 8)
          const signY = insetMidY < corridorY ? -1 : 1
          g.raw(
            `<path d="M ${exitX} ${srcMidY} L ${leftMarginX + cr} ${srcMidY} Q ${leftMarginX} ${srcMidY} ${leftMarginX} ${srcMidY + cr} L ${leftMarginX} ${corridorY - cr} Q ${leftMarginX} ${corridorY} ${leftMarginX + cr} ${corridorY} L ${rightLaneX - cr} ${corridorY} Q ${rightLaneX} ${corridorY} ${rightLaneX} ${corridorY + signY * cr} L ${rightLaneX} ${insetMidY - signY * cr} Q ${rightLaneX} ${insetMidY} ${rightLaneX + cr} ${insetMidY} L ${inset.x} ${insetMidY}" class="leader" fill="none" stroke-dasharray="6 5" />`
          )
          g.raw(`<circle cx="${exitX}" cy="${srcMidY}" r="3.5" fill="#5e6574" />`)
        } else {
          const gutterX = 445 + idx * 18
          const signY = insetMidY < corridorY ? -1 : 1
          g.raw(
            `<path d="M ${inset.sourceX} ${srcMidY} L ${gutterX - cr} ${srcMidY} Q ${gutterX} ${srcMidY} ${gutterX} ${srcMidY + cr} L ${gutterX} ${corridorY - cr} Q ${gutterX} ${corridorY} ${gutterX + cr} ${corridorY} L ${rightLaneX - cr} ${corridorY} Q ${rightLaneX} ${corridorY} ${rightLaneX} ${corridorY + signY * cr} L ${rightLaneX} ${insetMidY - signY * cr} Q ${rightLaneX} ${insetMidY} ${rightLaneX + cr} ${insetMidY} L ${inset.x} ${insetMidY}" class="leader" fill="none" stroke-dasharray="6 5" />`
          )
          g.raw(`<circle cx="${inset.sourceX}" cy="${srcMidY}" r="3.5" fill="#5e6574" />`)
        }
        g.raw(`<circle cx="${inset.x}" cy="${insetMidY}" r="3.5" fill="${accent}" />`)
      } else {
        const srcNode = layout.rootNodes.find(n => n.id === inset.sourceNodeId)
        const blocker = layout.rootNodes.find(
          other =>
            other.id !== inset.sourceNodeId &&
            other.leftX >= inset.sourceX - 4 &&
            other.rightX <= inset.x + 4 &&
            other.topY < inset.sourceBottomY &&
            other.bottomY > inset.sourceTopY
        )
        if (srcNode && blocker) {
          const corridorY = Math.min(srcNode.topY, blocker.topY) - 18
          const laneX = inset.x - 18
          const cr = 10
          const signY = insetMidY < corridorY ? -1 : 1
          g.raw(
            `<path d="M ${srcNode.cx} ${srcNode.topY} L ${srcNode.cx} ${corridorY + cr} Q ${srcNode.cx} ${corridorY} ${srcNode.cx + cr} ${corridorY} L ${laneX - cr} ${corridorY} Q ${laneX} ${corridorY} ${laneX} ${corridorY + signY * cr} L ${laneX} ${insetMidY - signY * cr} Q ${laneX} ${insetMidY} ${laneX + cr} ${insetMidY} L ${inset.x} ${insetMidY}" class="leader" fill="none" stroke-dasharray="6 5" />`
          )
          g.raw(`<circle cx="${srcNode.cx}" cy="${srcNode.topY}" r="3.5" fill="#5e6574" />`)
          g.raw(`<circle cx="${inset.x}" cy="${insetMidY}" r="3.5" fill="${accent}" />`)
        } else if (Boolean(spec.subfamilyGraph) && Math.abs(insetMidY - srcMidY) > 130) {
          // Route vertically offset stacked composable insets along non-crossing gutter lanes
          const idx = shiftedRightIdx++
          const laneX = inset.x - 26 - idx * 14
          const cr = 10
          const signY = insetMidY >= srcMidY ? 1 : -1
          g.raw(
            `<path d="M ${inset.sourceX} ${srcMidY} L ${laneX - cr} ${srcMidY} Q ${laneX} ${srcMidY} ${laneX} ${srcMidY + signY * cr} L ${laneX} ${insetMidY - signY * cr} Q ${laneX} ${insetMidY} ${laneX + cr} ${insetMidY} L ${inset.x} ${insetMidY}" class="leader" fill="none" stroke-dasharray="6 5" />`
          )
          g.raw(`<circle cx="${inset.sourceX}" cy="${srcMidY}" r="3.5" fill="#5e6574" />`)
          g.raw(`<circle cx="${inset.x}" cy="${insetMidY}" r="3.5" fill="${accent}" />`)
        } else {
          g.raw(
            `<polygon points="${inset.sourceX},${inset.sourceTopY} ${inset.x},${inset.y} ${inset.x},${inset.y + inset.height} ${inset.sourceX},${inset.sourceBottomY}" fill="rgba(15,23,42,0.018)" stroke="none" />`
          )
          g.leader(inset.sourceX, inset.sourceTopY, inset.x, inset.y)
          g.leader(inset.sourceX, inset.sourceBottomY, inset.x, inset.y + inset.height)
        }
      }

      g.rect(inset.x, inset.y, inset.width, inset.height, 22, 'inset-accent')
      const insetTitleSize = fitFontSize(inset.title, inset.width - 36, 16, true)
      g.text(inset.x + inset.width / 2, inset.y + 26, inset.title, insetTitleSize, 'accent', 'middle', 700)

      for (const ch of inset.children) {
        renderChildPill(g, ch, nodeAttrs)
      }

      drawDetailEdges(inset.edges)
    }
  }

  if (state.focusedNodeId) drawDetailEdges(layout.internalEdges ?? [])

  function drawDetailEdges(edges: NonNullable<DiagramLayout['internalEdges']>, isSpine = false) {
    for (const edge of edges) {
      const cls = edge.style === 'dashed' ? 'flow-dashed' : 'flow'
      const headSize = isSpine ? 14 : 8
      if (Math.abs(edge.fromX - edge.toX) < 8) {
        g.arrow(edge.fromX, edge.fromY, edge.toX, edge.toY, cls, headSize)
      } else if (Math.abs(edge.fromY - edge.toY) < 12) {
        g.arrow(edge.fromX, edge.fromY, edge.toX, edge.toY, cls, headSize)
      } else {
        const dx = Math.abs(edge.toX - edge.fromX)
        const dy = Math.abs(edge.toY - edge.fromY)
        const signX = edge.toX > edge.fromX ? 1 : -1
        const signY = edge.toY > edge.fromY ? 1 : -1
        if (dy > headSize + 8) {
          const horizY = edge.toY > edge.fromY
            ? Math.min(edge.toY - headSize - 4, (edge.fromY + edge.toY) / 2)
            : Math.max(edge.toY + headSize + 4, (edge.fromY + edge.toY) / 2)
          const seg1 = Math.abs(horizY - edge.fromY)
          const seg2 = Math.abs(edge.toY - horizY) - headSize
          const r = Math.min(8, dx * 0.4, seg1 * 0.85, Math.max(0, seg2 * 0.85))
          if (r >= 2) {
            const p = `M ${edge.fromX} ${edge.fromY} L ${edge.fromX} ${horizY - signY * r} Q ${edge.fromX} ${horizY} ${edge.fromX + signX * r} ${horizY} L ${edge.toX - signX * r} ${horizY} Q ${edge.toX} ${horizY} ${edge.toX} ${horizY + signY * r} L ${edge.toX} ${edge.toY - signY * headSize}`
            g.path(p, cls)
            g.arrow(edge.toX, edge.toY - signY * headSize, edge.toX, edge.toY, cls, headSize)
          } else {
            const midY = (edge.fromY + edge.toY) / 2
            g.path(`M ${edge.fromX} ${edge.fromY} C ${edge.fromX} ${midY}, ${edge.toX} ${midY}, ${edge.toX} ${edge.toY - signY * headSize}`, cls)
            g.arrow(edge.toX, edge.toY - signY * headSize, edge.toX, edge.toY, cls, headSize)
          }
        } else {
          const midY = (edge.fromY + edge.toY) / 2
          g.path(`M ${edge.fromX} ${edge.fromY} C ${edge.fromX} ${midY}, ${edge.toX} ${midY}, ${edge.toX} ${edge.toY - signY * headSize}`, cls)
          g.arrow(edge.toX, edge.toY - signY * headSize, edge.toX, edge.toY, cls, headSize)
        }
      }

      if (edge.label) {
        const isHoriz = Math.abs(edge.fromY - edge.toY) < 12
        const midX = (edge.fromX + edge.toX) / 2 + (isHoriz ? 0 : edge.fromX !== edge.toX ? 10 : 12)
        const midY = (edge.fromY + edge.toY) / 2 + (isHoriz ? -10 : 4)
        const anchor = isHoriz ? 'middle' : 'start'
        g.raw(
          `<text x="${midX}" y="${midY}" text-anchor="${anchor}" class="mono" font-size="11" font-weight="600" stroke="var(--bg-surface, #ffffff)" stroke-width="5" paint-order="stroke" stroke-linejoin="round">${escapeHtml(edge.label)}</text>`
        )
      }
    }
  }

  // Spine & Cross-Tower Edges
  const nodeMap = layout.allNodes
  const L = state.selectedLayer || 0
  const head = nodeMap.get('lm_head')
  const visHead = nodeMap.get('vision_head')
  const ffn = nodeMap.get(`layer_${L}_ffn`) || nodeMap.get(`layer_${L}_moe`)
  const attn = nodeMap.get(`layer_${L}_attention`) || nodeMap.get(`layer_${L}_cross_attention`)
  const tok = nodeMap.get('tokens_io')
  const img = nodeMap.get('image_input')

  if (!state.focusedNodeId) {
    if (layout.spineEdges && layout.spineEdges.length > 0) {
      drawDetailEdges(layout.spineEdges, true)
    }

    // Top Output Arrow
    if (head) {
      g.arrow(head.cx, head.y, head.cx, Math.max(108, head.y - 96))
      const topOutLabel =
        spec.modality === 'encoder_only'
          ? spec.encoder_head_type === 'masked_lm'
            ? 'Masked token logits'
            : spec.encoder_head_type === 'classifier'
              ? 'Classification scores'
              : 'Contextual embeddings'
          : 'Output logits'
      g.text(head.cx, Math.max(94, head.y - 112), topOutLabel, 22, 'mono', 'middle')
    } else if (visHead) {
      g.arrow(visHead.cx, visHead.y, visHead.cx, Math.max(108, visHead.y - 72))
      const outLbl =
        visHead.badge === 'CLASSIFIER'
          ? 'Class logits'
          : visHead.badge === 'PROJECTION'
            ? 'Visual embedding'
            : 'Vision features'
      g.text(visHead.cx, Math.max(94, visHead.y - 86), outLbl, 20, 'mono', 'middle')
    }

    // Bottom Input Arrows
    if (tok) {
      g.arrow(tok.cx, tok.bottomY + 56, tok.cx, tok.bottomY + 4)
      const tokInputLabel = spec.modality === 'vlm' ? 'Text prompt' : 'Sample input text'
      g.text(tok.cx, tok.bottomY + 86, tokInputLabel, 21, 'mono', 'middle')
    }
    if (img) {
      g.arrow(img.cx, img.bottomY + 52, img.cx, img.bottomY + 4)
      g.text(img.cx, img.bottomY + 82, 'Input image [B, C, H, W]', 17, 'mono', 'middle')
    }

    // Left-side RoPE pill for pure LLM / Encoder-Only
    if ((spec.modality === 'llm' || spec.modality === 'encoder_only') && usesRope(spec, L) && attn) {
      const ropeCx = 145
      const ropeY = attn.y + attn.height / 2 - 26
      g.rect(ropeCx - 105, ropeY, 210, 52, 14, 'pill')
      g.text(ropeCx, ropeY + 34, 'RoPE', 22, '', 'middle')
      g.arrow(ropeCx + 105, ropeY + 26, attn.leftX - 2, ropeY + 26)
    }

    // Right-side MoE Overview Inset (only when active layer IS MoE, collapsed, and not Focus Mode)
    if (ffn && ffn.kind === 'moe' && !ffn.isExpanded) {
      drawMoeInset(g, spec, ffn.rightX, ffn.y + ffn.height / 2)
    }
  }

    // External IO arrows for composable & structural models
    if (layout.externalIO) {
      const io = layout.externalIO
      const outerTop = layout.outerContainer ? layout.outerContainer.y : io.outputSource.topY - 36
      const arrowTipY = Math.max(108, Math.min(outerTop - 24, io.outputSource.topY - 56))
      g.arrow(io.outputSource.cx, io.outputSource.topY, io.outputSource.cx, arrowTipY)
      const outSz = fitFontSize(io.outputLabel, 540, 18, false)
      g.text(io.outputSource.cx, arrowTipY - 14, io.outputLabel, outSz, 'mono', 'middle', 600)

      const outerBot = layout.outerContainer
        ? layout.outerContainer.y + layout.outerContainer.h
        : Math.max(...io.inputTargets.map(t => t.bottomY)) + 36
      for (let ti = 0; ti < io.inputTargets.length; ti++) {
        const tgt = io.inputTargets[ti]
        const arrowStartY = Math.max(tgt.bottomY + 52, outerBot + 28)
        g.arrow(tgt.cx, arrowStartY, tgt.cx, tgt.bottomY + 4)
        if (ti === 0 || io.inputTargets.length === 1) {
          const inCx =
            io.inputTargets.length > 1
              ? (io.inputTargets[0].cx + io.inputTargets[io.inputTargets.length - 1].cx) / 2
              : tgt.cx
          const inSz = fitFontSize(io.inputLabel, 560, 17, false)
          g.text(inCx, arrowStartY + 26, io.inputLabel, inSz, 'mono', 'middle', 600)
        }
      }
    }

    // Callouts & Dotted Leaders (respecting explicit alignment so left-side labels never overlap boxes)
  for (const c of layout.callouts) {
    const fontSize = c.align === 'end' ? 18 : 21
    const lineStep = c.align === 'end' ? 24 : 30
    let maxW = 0
    for (let i = 0; i < c.lines.length; i++) {
      g.richText(c.x, c.y + i * lineStep, c.lines[i], fontSize, c.align ?? 'start')
      const lineStr = c.lines[i].map(([t]) => t).join('')
      maxW = Math.max(maxW, textWidth(lineStr, fontSize, true))
    }
    if (c.align === 'end') {
      const startX = c.x + 12
      const startY = c.y + ((c.lines.length - 1) * lineStep) / 2 - 4
      g.leader(startX, startY, c.targetX, c.targetY)
    } else {
      const isLeftSide = c.targetX > c.x + 80
      const startX = isLeftSide ? Math.min(c.x + maxW + 10, c.targetX - 10) : c.x - 10
      const startY = isLeftSide ? c.y - 8 : c.y + 10
      g.leader(startX, startY, c.targetX, c.targetY)
    }
  }

  const id = scopeId(accent)
  const css = stylesheet(accent) + (isInteractive ? workspaceStyles(id, accent) : '')
  return g.document(layout.width, layout.height, css, id, isInteractive)
}

/**
 * Render individual semantic node according to its kind and expansion state
 */
function renderNode(
  g: SVG,
  n: LayoutedNode,
  spec: ArchSpec,
  state: WorkspaceState,
  nodeAttrs: (n: LayoutedNode) => string,
  isInteractive: boolean
): void {
  // 1. Attention / Vision Attention / Cross-Attention
  if (n.kind === 'attention' || n.kind === 'vision_attention' || n.kind === 'cross_attention') {
    if (state.focusedNodeId && n.children && n.children.length > 0) {
      g.rect(n.x, n.y, n.width, n.height, 20, 'inset-accent')
      g.text(n.cx, n.y + 26, `▲ ${n.label} (Expanded)`, 16, 'accent', 'middle', 700)
      for (const ch of n.children) {
        renderChildPill(g, ch, nodeAttrs)
      }
      return
    }

    const boxCls =
      n.kind === 'vision_attention'
        ? 'visionbox'
        : n.kind === 'cross_attention'
          ? 'crossattnbox'
          : 'attnbox'
    g.rect(n.x, n.y, n.width, n.height, 16, boxCls)
    const al = attnLines(spec, n)
    const compact = n.width < 300 || n.height < 90
    const baseSize = compact ? 16 : (n.isExpanded ? 20 : 22)
    const startY = compact ? (n.isExpanded ? n.y + 44 : n.y + 34) : (n.isExpanded ? n.y + 48 : n.y + 40)
    const lineStep = compact ? 22 : (n.isExpanded ? 25 : 30)
    for (let i = 0; i < al.length; i++) {
      const fullLine = al[i].map(([t]) => t).join('')
      const sz = fitFontSize(fullLine, n.width - 28, baseSize, false)
      g.richText(n.cx, startY + i * lineStep, al[i], sz, 'middle', 400)
    }

    if (n.isExpanded) {
      const tagW = compact ? 68 : 90
      const tagX = n.rightX - tagW - 8
      g.rect(tagX, n.y + 6, tagW, 16, 4, 'pill')
      g.text(tagX + tagW / 2, n.y + 17, compact ? 'DETAIL ▶' : 'DETAIL VIEW ▶', 8.5, 'accent', 'middle', 700)
      if (isInteractive) {
        g.text(tagX - 10, n.y + 19, '−', 15, 'white', 'middle', 700)
      }
    } else if (n.is_expandable && isInteractive) {
      g.text(n.rightX - 18, n.y + 22, '+', 19, 'white', 'middle', 700)
    }
    return
  }

  // 2. FFN / MoE / Vision FFN
  if (n.kind === 'ffn' || n.kind === 'moe' || n.kind === 'vision_ffn') {
    if (state.focusedNodeId && n.children && n.children.length > 0) {
      g.rect(n.x, n.y, n.width, n.height, 20, 'inset-accent')
      const fTitle = n.kind === 'moe' ? 'Mixture-of-Experts' : n.kind === 'vision_ffn' ? n.label : 'Feed-Forward Network'
      g.text(n.cx, n.y + 26, `▲ ${fTitle} (Expanded)`, 16, 'accent', 'middle', 700)
      for (const ch of n.children) {
        renderChildPill(g, ch, nodeAttrs)
      }
      return
    }

    g.rect(n.x, n.y, n.width, n.height, 14, 'moepill')
    const fLabel = n.kind === 'moe' ? 'MoE' : n.kind === 'vision_ffn' ? n.label : 'Feed forward'

    if (n.isExpanded) {
      const tagW = n.width < 260 ? 64 : 92
      const tagX = n.rightX - tagW - 8
      const textLeft = n.leftX + 12
      const textRight = tagX - (isInteractive ? 20 : 8)
      const availW = Math.max(40, textRight - textLeft)
      const fSize = fitFontSize(fLabel, availW, 19, false)
      g.text((textLeft + textRight) / 2, n.y + n.height / 2 + fSize * 0.35, fLabel, fSize, '', 'middle')

      g.rect(tagX, n.y + (n.height - 18) / 2, tagW, 18, 5, 'pill')
      g.text(tagX + tagW / 2, n.y + n.height / 2 + 3, n.width < 260 ? 'DETAIL ▶' : 'DETAIL VIEW ▶', 9, 'accent', 'middle', 700)
      if (isInteractive) {
        g.text(tagX - 10, n.y + n.height / 2 + 5, '−', 16, 'black', 'middle', 700)
      }
    } else {
      const fSize = fitFontSize(fLabel, n.width - 36, 20, false)
      g.text(n.cx, n.y + n.height / 2 + 7, fLabel, fSize, '', 'middle')
      if (n.is_expandable && isInteractive) {
        g.text(n.rightX - 15, n.y + 19, '+', 16, 'accent', 'middle', 700)
      }
    }
    return
  }

  // 3. Residual Node (⊕)
  if (n.kind === 'residual_add_1' || n.kind === 'residual_add_2') {
    g.plusNode(n.cx, n.topY + 15)
    return
  }

  if (state.focusedNodeId && n.children?.length) {
    g.rect(n.x, n.y, n.width, n.height, 20, 'inset-accent')
    for (const child of n.children) {
      renderChildPill(g, child, nodeAttrs)
    }
    return
  }

  // 4. Projector / Fusion / Composable Domain / Standard Pills
  const ck = String(n.details?.componentKind || '')
  const ok = String(n.details?.opKind || '')
  const isComposableNode = n.kind === 'structural_component' || n.kind === 'structural_repeat'
  const isVisionKernel =
    ck === 'vae_encoder' ||
    ck === 'vae_decoder' ||
    ck === 'unet_down' ||
    ck === 'unet_up' ||
    ck === 'spatial_3d' ||
    ok === 'unet' ||
    ok === 'spatial'
  const isCrossAttnKernel = ck === 'cross_attention' || ok === 'cross_attention'
  const isAttnOrDitKernel = ck === 'dit_block' || ck === 'attention_block' || ok === 'attention'

  const pillCls =
    n.kind === 'projector' || ck === 'clip_text_encoder' || ck === 'timestep_schedule' || ck === 'rvq_codebook'
      ? 'projectorbox'
      : isComposableNode && isCrossAttnKernel
        ? 'crossattnbox'
        : isComposableNode && isAttnOrDitKernel
          ? 'attnbox'
          : isComposableNode && isVisionKernel
            ? 'visionblockc'
            : n.kind === 'mm_fusion' || ck === 'vocoder_synth' || ck === 'action_policy' || ck === 'world_dynamics' || ok === 'renderer'
              ? 'fusionbox'
              : ck === 'moe_router' || ok === 'moe'
                ? 'moepill'
                : ok === 'norm'
                  ? 'pill-norm'
                  : ok === 'field' || ck === 'scientific_field' || ck === 'graph_mp' || ok === 'graph'
                    ? 'pill-adapter'
                    : ok === 'ssm' || ok === 'rnn' || ck === 'ssm_scan' || ck === 'linear_rnn'
                      ? 'pill-act'
                      : 'pill'

  const isDarkComposable = pillCls === 'attnbox' || pillCls === 'crossattnbox'
  g.rect(n.x, n.y, n.width, n.height, 14, pillCls)
  const ideal = n.height < 48 ? 14.5 : 16.5
  const boldTitle = Boolean(isDarkComposable || n.kind === 'mm_fusion')
  const pillSub = n.sublabel || n.shape_str
  const showSub = Boolean(pillSub) && n.height >= 58 && n.kind !== 'tokenized_text' && n.kind !== 'image_input'
  const labelTextCls = isDarkComposable ? 'white' : ''
  const subTextCls = isDarkComposable ? 'accent-dark mono' : 'mono'
  const plusCls = isDarkComposable ? 'white' : 'accent'
  const plusSignCls = isDarkComposable ? 'white' : 'black'
  const weightAttr = boldTitle ? 600 : 600

  const measureBold = weightAttr >= 600
  const renderWrappedTitle = (
    textCenterX: number,
    availW: number,
    topY: number,
    bottomY: number,
    baseFontSize: number
  ) => {
    const singleSize = fitFontSize(n.label, availW, baseFontSize, measureBold)
    if (singleSize >= 12.5 || bottomY - topY < 34) {
      const midY = (topY + bottomY) / 2
      g.text(textCenterX, midY + singleSize * 0.35, n.label, singleSize, labelTextCls, 'middle', weightAttr)
      return
    }
    const lineSize = Math.max(11.5, Math.min(14.5, baseFontSize - 1.5))
    const lines = wrapLinesToWidth(n.label, availW, lineSize, 2, measureBold)
    const fittedLineSize = Math.min(
      lineSize,
      ...lines.map(l => fitFontSize(l, availW, lineSize, measureBold))
    )
    const lh = fittedLineSize * 1.24
    const startY = (topY + bottomY) / 2 - ((lines.length - 1) * lh) / 2 + fittedLineSize * 0.34
    lines.forEach((line, idx) => {
      g.text(textCenterX, startY + idx * lh, line, fittedLineSize, labelTextCls, 'middle', weightAttr)
    })
  }

  const renderWrappedSublabel = (
    textCenterX: number,
    availW: number,
    baseY: number,
    baseSubSize: number,
    topBoundY: number,
    titleBotY: number,
    titleBaseSize: number
  ) => {
    if (!pillSub) return
    const singleSubSize = fitFontSize(pillSub, availW, baseSubSize, false)
    if (singleSubSize >= 9.2 || n.height < 64) {
      renderWrappedTitle(textCenterX, availW, topBoundY, titleBotY, titleBaseSize)
      const subSize = Math.max(8, Math.min(baseSubSize, singleSubSize))
      g.text(textCenterX, baseY, pillSub, subSize, subTextCls, 'middle', 500)
      return
    }
    const subLines = wrapLinesToWidth(pillSub, availW, 9.5, 2, false)
    const fittedSubSize = Math.max(
      8,
      Math.min(9.5, ...subLines.map(l => fitFontSize(l, availW, 9.5, false)))
    )
    const adjustedTitleBot = Math.max(topBoundY + 18, n.y + n.height * 0.52)
    renderWrappedTitle(textCenterX, availW, topBoundY, adjustedTitleBot, Math.min(titleBaseSize, 15))
    const subLh = fittedSubSize * 1.2
    const subStartY = n.y + n.height * 0.68 + (subLines.length === 1 ? 6 : 0)
    subLines.forEach((line, idx) => {
      g.text(textCenterX, subStartY + idx * subLh, line, fittedSubSize, subTextCls, 'middle', 500)
    })
  }

  if (n.isExpanded) {
    const tagW = 68
    const tagX = n.rightX - tagW - 10
    const minusX = tagX - 13
    const textLeft = n.leftX + 16
    const textRight = (isInteractive ? minusX - 18 : tagX - 14)
    const availW = Math.max(24, textRight - textLeft)
    const textCx = (textLeft + textRight) / 2
    const titleBot = showSub && pillSub ? n.y + n.height * 0.64 : n.y + n.height - 8
    if (showSub && pillSub) {
      renderWrappedSublabel(textCx, availW, n.y + n.height * 0.82, 11, n.y + 8, titleBot, ideal)
    } else {
      renderWrappedTitle(textCx, availW, n.y + 8, titleBot, ideal)
    }

    g.rect(tagX, n.y + (n.height - 20) / 2, tagW, 20, 5, 'pill')
    g.text(tagX + tagW / 2, n.y + n.height / 2 + 3.5, 'DETAIL ▶', 9, 'accent', 'middle', 700)
    if (isInteractive) {
      g.text(minusX, n.y + n.height / 2 + 5, '−', 16, plusSignCls, 'middle', 700)
    }
  } else if (showSub && pillSub) {
    const textLeft = n.leftX + 16
    const textRight = n.is_expandable && isInteractive ? n.rightX - 34 : n.rightX - 16
    const availW = Math.max(24, textRight - textLeft)
    const textCx = (textLeft + textRight) / 2
    renderWrappedSublabel(
      textCx,
      availW,
      n.y + n.height * 0.82,
      11,
      n.y + 8,
      n.y + n.height * 0.64,
      n.height < 58 ? 14 : 16
    )
    if (n.is_expandable && isInteractive) {
      g.text(n.rightX - 16, n.y + 20, '+', 15, plusCls, 'middle', 700)
    }
  } else {
    const textLeft = n.leftX + 16
    const textRight = n.is_expandable && isInteractive ? n.rightX - 34 : n.rightX - 16
    const availW = Math.max(24, textRight - textLeft)
    const textCx = (textLeft + textRight) / 2
    renderWrappedTitle(textCx, availW, n.y + 6, n.y + n.height - 6, ideal)
    if (n.is_expandable && isInteractive) {
      g.text(n.rightX - 16, n.y + 20, '+', 15, plusCls, 'middle', 700)
    }
  }
}

function childPillClass(kind: LayoutedNode['kind']): string {
  if (
    kind === 'norm_1' ||
    kind === 'norm_2' ||
    kind === 'post_attn_norm' ||
    kind === 'post_ffn_norm' ||
    kind === 'q_norm' ||
    kind === 'k_norm' ||
    kind === 'qk_norm' ||
    kind === 'mla_norm' ||
    kind === 'vision_norm_1' ||
    kind === 'vision_norm_2'
  ) {
    return 'pill-norm'
  }
  if (kind === 'act_op' || kind === 'hadamard_op') return 'pill-act'
  if (kind === 'attn_scores' || kind === 'softmax_op' || kind === 'softmax_bidir_op' || kind === 'attn_context') {
    return 'pill-attn-core'
  }
  if (kind === 'rope_op' || kind === 'mrope_op' || kind === 'rope_2d_op' || kind === 'decoupled_rope') return 'pill-rope'
  if (kind === 'spatial_merge' || kind === 'pixel_unshuffle' || kind === 'avg_pool_2d') return 'pill-adapter'
  if (kind === 'moe_router') return 'pill-router'
  return 'pill'
}

/**
 * Render child pills inside an expanded module with spacious layout and zero overlap
 */
function renderChildPill(
  g: SVG,
  ch: LayoutedNode,
  nodeAttrs: (n: LayoutedNode) => string
): void {
  g.raw(`<g ${nodeAttrs(ch)} id="${escapeHtml(ch.id)}">`)
  g.rect(ch.x, ch.y, ch.width, ch.height, 10, childPillClass(ch.kind))

  const badge = ch.badge
  const badgeW = badge ? Math.max(48, badge.length * 7 + 10) : 0
  const badgeH = 18
  const badgeX = ch.rightX - badgeW - 8
  const badgeY = ch.y + (ch.height - badgeH) / 2

  const textLeft = ch.leftX + 10
  const textRight = badge ? badgeX - 8 : ch.rightX - 10
  const textCenterX = (textLeft + textRight) / 2

  const displayLabel = ch.width < 220 ? ch.label.replace(/\s*\([a-z0-9_]+\)$/i, '') : ch.label
  const hasSub = Boolean(ch.sublabel || ch.shape_str)
  const maxLabelSize = (textRight - textLeft) / Math.max(0.1, textWidth(displayLabel, 1, true))

  if (hasSub) {
    const labelFontSize = ch.width < 220 ? 11.5 : 13.5
    const subFontSize = ch.width < 220 ? 10 : 11
    const labelY = ch.y + (ch.height >= 50 ? 20 : 18)
    const subY = ch.y + (ch.height >= 50 ? 38 : 34)

    const summary = ch.shape_str || ch.sublabel || ''
    const combined = ch.shape_str && ch.sublabel ? `${ch.shape_str} · ${ch.sublabel}` : summary
    const availSubW = Math.max(60, textRight - textLeft - 8)
    const fitCombined = textWidth(combined, subFontSize, false) <= availSubW
    const baseSub = fitCombined
      ? combined
      : textWidth(summary, subFontSize, false) <= availSubW
        ? summary
        : `${summary.slice(0, Math.max(8, Math.floor(availSubW / (subFontSize * 0.54))) - 1)}…`
    const visibleSub = baseSub
    const maxSubSize = availSubW / Math.max(0.1, textWidth(visibleSub, 1, false))
    const finalSubSize = Math.max(9.5, Math.min(subFontSize, maxSubSize))
    g.raw(`<title>${escapeHtml(`${ch.label} — ${combined}`)}</title>`)

    if (ch.width < 220) {
      g.text(textLeft, labelY, displayLabel, Math.max(10.5, Math.min(labelFontSize, maxLabelSize)), '', 'start', 600)
      g.text(textLeft, subY, visibleSub, finalSubSize, 'mono', 'start', 400)
    } else {
      g.text(textCenterX, labelY, displayLabel, Math.max(10.5, Math.min(labelFontSize, maxLabelSize)), '', 'middle', 600)
      g.text(textCenterX, subY, visibleSub, finalSubSize, 'mono', 'middle', 400)
    }
  } else {
    const labelY = ch.y + ch.height / 2 + 5
    const labelFontSize = ch.width < 220 ? 12 : 14
    if (ch.width < 220) {
      g.text(textLeft, labelY, displayLabel, Math.min(labelFontSize, maxLabelSize), '', 'start', 600)
    } else {
      g.text(textCenterX, labelY, displayLabel, Math.min(labelFontSize, maxLabelSize), '', 'middle', 600)
    }
  }

  if (badge) {
    g.rect(badgeX, badgeY, badgeW, badgeH, 4, 'pill')
    g.text(badgeX + badgeW / 2, badgeY + 13, badge, 9, 'accent', 'middle', 700)
  }

  g.raw(`</g>`)
}

/**
 * Draw MoE Inset on the right side of the tower in Preset 1 overview (Raschka layout)
 */
function drawMoeInset(g: SVG, s: ArchSpec, startX: number, startY: number): void {
  const moe = s.moe!
  const ix = Math.max(890, startX + 70)
  const iy = startY - 175
  const iw = 580
  const ih = 390

  g.rect(ix, iy, iw, ih, 24, 'inset-accent')
  g.leader(startX + 10, startY, ix, startY)

  g.text(ix + iw / 2, iy + 36, `MoE: ${moe.num_experts} Experts (Top-${moe.experts_per_tok})`, 21, 'accent', 'middle', 700)

  const sumCx = ix + iw / 2
  const sumY = iy + 78
  g.arrow(sumCx, sumY - 15, sumCx, iy + 46, 'flow', 10)
  g.plusNode(sumCx, sumY, 15)

  const expY = iy + 124
  const expW = 104
  const expH = 40
  const rY = iy + 228
  const rW = 220
  const rH = 42

  const numShow = Math.min(3, moe.num_experts)
  const slots = numShow >= 3 ? [0, 1, -1, moe.num_experts - 1] : Array.from({ length: numShow }, (_, i) => i)
  const slotW = 116
  const totalSlotsW = slots.length * slotW
  const slotStartX = sumCx - totalSlotsW / 2

  for (let idx = 0; idx < slots.length; idx++) {
    const sx = slotStartX + idx * slotW + slotW / 2
    const expIdx = slots[idx]
    if (expIdx === -1) {
      g.text(sx, expY + 24, '· · ·', 20, 'accent', 'middle', 700)
      continue
    }
    const ex = sx - expW / 2
    g.rect(ex, expY, expW, expH, 8, 'moepill')
    g.text(sx, expY + 21, `Expert ${expIdx + 1}`, 13.5, '', 'middle', 600)
    // Numbered expert index tag (1 .. N)
    const tagW = String(expIdx + 1).length > 2 ? 32 : 24
    g.rect(sx - tagW / 2, expY + expH - 4, tagW, 17, 4, idx === 0 ? 'tagdark' : 'tagaccent')
    g.text(sx, expY + expH + 8, `${expIdx + 1}`, 10.5, 'white', 'middle', 700)

    g.arrow(sx, expY, sumCx + (sx < sumCx ? -12 : sx > sumCx ? 12 : 0), sumY + 13, 'flow', 9)
    g.arrow(sumCx + (sx < sumCx ? -44 : sx > sumCx ? 44 : 0), rY, sx, expY + expH + 15, 'flow', 9)
  }

  g.rect(sumCx - rW / 2, rY, rW, rH, 12, 'router')
  g.text(sumCx, rY + 27, 'MoE Gating Router', 16.5, 'white', 'middle', 600)

  let metaY = rY + rH + 34
  if (moe.shared_experts && moe.shared_experts > 0) {
    const sW = 290
    const sH = 36
    g.rect(sumCx - sW / 2, metaY - 22, sW, sH, 10, 'pill')
    g.text(sumCx, metaY, `+ ${moe.shared_experts} Shared Expert (Always Active)`, 14, 'accent', 'middle', 600)
    metaY += 34
  }
  const activeStr = s.active_params ? fmtParams(s.active_params) : null
  const totalStr = s.total_params ? fmtParams(s.total_params) : null
  const savings =
    activeStr && totalStr
      ? `Active: ${activeStr} / ${totalStr} total · ${moe.experts_per_tok} routed${moe.shared_experts ? ` + ${moe.shared_experts} shared` : ''}`
      : `${moe.experts_per_tok} of ${moe.num_experts} experts active per token`
  g.text(sumCx, Math.min(iy + ih - 14, metaY + 10), savings, 13, 'mono', 'middle', 600)
}

function workspaceStyles(id: string, accent: string): string {
  const lineAccentForWs = (a: string) => (a === '#000000' ? 'var(--border-strong, #8c907f)' : a)
  const actFill = pillTint(accent, 0.09, '#e6eefc')
  const actStroke = pillTint(accent, 0.48, '#5a6375')
  const routerFill = pillTint(accent, 0.09, '#f0e6d8')
  return `
    #${id} .surface { fill: transparent; }
    #${id} .outer { fill: var(--bg-surface, #ffffff); stroke: var(--border-strong, #d0d7e2); stroke-width: 1.5; }
    #${id} .blockc { fill: var(--bg-surface-subtle, #efece5); stroke: var(--border-strong, #d0d7e2); stroke-width: 1.5; }
    #${id} .visionouter { fill: var(--bg-app, #f7f5f0); stroke: var(--border-strong, #d0d7e2); stroke-width: 1.5; }
    #${id} .visionblockc { fill: light-dark(#e9ecf2, #1b222e); stroke: light-dark(#b4bcd0, #491a94); stroke-width: 1.5; }
    #${id} .pill, #${id} .plusc { stroke: var(--border-strong, #a89988); stroke-width: 1.5; }
    #${id} .pill-norm { fill: var(--bg-surface-subtle, #efece5); stroke: var(--border-strong, #a89988); stroke-width: 1.5; }
    #${id} .pill-act { fill: light-dark(${actFill}, #1f222a); stroke: ${actStroke}; stroke-width: 1.5; }
    #${id} .pill-attn-core { fill: light-dark(#e6eefc, #131f33); stroke: light-dark(#1d5bd6, #5b9aff); stroke-width: 1.5; }
    #${id} .pill-rope { fill: var(--bg-app, #f7f5f0); stroke: var(--border-strong, #a89988); stroke-width: 1.5; }
    #${id} .pill-adapter { fill: light-dark(#fce7ec, #2a151b); stroke: light-dark(#cf856b, #830c29); stroke-width: 1.5; }
    #${id} .pill-router { fill: light-dark(${routerFill}, #261d17); stroke: light-dark(#b88342, #e0a357); stroke-width: 1.5; }
    #${id} .brace { stroke: var(--text-muted, #434a58); stroke-width: 2; fill: none; stroke-linecap: round; }
    #${id} .attnbox { fill: #143d91; stroke: light-dark(#143d91, #5b9aff); }
    #${id} .visionbox { fill: #491a94; stroke: light-dark(#491a94, #93a4cc); }
    #${id} .crossattnbox { fill: #074c59; stroke: light-dark(#074c59, #78baa9); }
    #${id} .projectorbox { fill: light-dark(#fce7ec, #2a151b); stroke: light-dark(#be123c, #fb7185); stroke-width: 1.5; }
    #${id} .fusionbox { fill: light-dark(#e2f3f6, #0f282f); stroke: light-dark(#0b7285, #38d3e8); stroke-width: 1.5; }
    #${id} .moepill { fill: var(--bg-surface-subtle, #efece5); stroke: var(--border-strong, #a89988); stroke-width: 1.5; }
    #${id} .router { fill: #143d91; stroke: light-dark(#143d91, #5b9aff); }
    #${id} .inset, #${id} .inset-accent { fill: var(--bg-surface, #ffffff); stroke: ${lineAccentForWs(accent)}; stroke-width: 2; stroke-dasharray: 4 5; stroke-linecap: round; }
    #${id} .flow { stroke: var(--text-muted, #434a58); pointer-events: none; }
    #${id} .flow-dashed { stroke: var(--text-subtle, #5e6574); stroke-width: 1.8; stroke-dasharray: 6 5; fill: none; pointer-events: none; }
    #${id} .flowhead { fill: var(--text-muted, #434a58); pointer-events: none; }
    #${id} .leader { stroke: var(--text-subtle, #5e6574); stroke-width: 1.5; pointer-events: none; }
    #${id} .interactive-node { cursor: pointer; }
    #${id} .interactive-node:focus-visible { outline: none; }
    #${id} .interactive-node:is(:hover, :focus-visible, .node-selected) > :is(rect, circle) {
      stroke: light-dark(#14161a, #f5a623); stroke-width: 3.5;
    }
  `
}
