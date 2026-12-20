import * as THREE from 'three'
import type { ArchSpec } from '../../../engine/spec'
import type { ConcreteTopologyNode } from '../../../engine/domains/types'
import { expandComposableNodeSteps } from '../../../modular/primitives/composableExpander'
import '../../../modular/blocks/vae/atlas3d'
import '../../../modular/blocks/moe/atlas3d'
import '../../../modular/blocks/ssm/atlas3d'
import '../../../modular/blocks/projector/atlas3d'
import '../../../modular/blocks/dit/atlas3d'
import '../../../modular/blocks/unet/atlas3d'
import '../../../modular/blocks/audio/atlas3d'
import '../../../modular/blocks/specialized/atlas3d'
import { listBlocks3D } from '../../../modular/blocks/atlas3dRegistry'
import type { FlowStage } from '../../../engine/semantic/flowSimulation'
import {
  accentColorForDomain,
  domainAwareNodeGeometry,
} from './domainFamilies'
import { appendAtlasSideBranches } from './sections'
import {
  AtlasBuilder,
  GAP_Y,
  MASK,
  type AtlasBlock,
  type AtlasLayout,
  type AtlasOptions,
  type AtlasRole,
  type AtlasSection,
  type FlowKind,
  type FlowPair,
} from './core'

function roleForNode(opKind: ConcreteTopologyNode['opKind']): AtlasRole {
  switch (opKind) {
    case 'io':
      return 'io'
    case 'embed':
      return 'act'
    case 'conv':
    case 'renderer':
      return 'vision'
    case 'projector':
    case 'moe':
    case 'sampler':
      return 'adapter'
    case 'memory':
    case 'ssm':
    case 'rnn':
      return 'act'
    case 'pool':
    case 'mlp':
      return 'agg'
    default:
      return 'weight'
  }
}

function flowKindForStep(anim: FlowStage['animationKind'], isCascade: boolean): FlowKind {
  if (isCascade) return 'cascade'
  switch (anim) {
    case 'tokens':
    case 'embed':
      return 'lookup'
    case 'softmax':
      return 'attn'
    case 'residual':
      return 'add'
    case 'norm':
    case 'rope':
      return 'map'
    default:
      return 'matmul'
  }
}

function xForColumn(col: ConcreteTopologyNode['column'], hasBranches: boolean): number {
  if (!hasBranches) return 0
  if (col === 'left') return -24
  if (col === 'right') return 24
  return 0
}

export function buildComposableAtlas(spec: ArchSpec, opts: AtlasOptions): AtlasLayout {
  const ir = opts.blockGraph?.subfamilyGraph ?? spec.subfamilyGraph!
  const graphNodesById = new Map((opts.blockGraph?.nodes ?? []).map(n => [n.id, n]))
  const b = new AtlasBuilder()
  const detailed = opts.preset >= 2
  const hasBranches = ir.nodes.some(n => n.column === 'left' || n.column === 'right')
  const anchors = new Map<string, AtlasBlock>()
  const heroIds: string[] = []
  const seqCols = Math.max(4, Math.min(12, opts.tokens.length || 6))
  const spread = opts.depth === 'expanded' ? 3.8 : opts.depth === 'compact' ? 1.2 : 2.4

  let y = 0
  let i = 0
  let prevSpineBlk: AtlasBlock | null = null

  while (i < ir.nodes.length) {
    const cur = ir.nodes[i]
    const next = ir.nodes[i + 1]
    const pair: ConcreteTopologyNode[] =
      cur.column === 'left' && next && next.column === 'right' ? [cur, next] : [cur]

    let maxRowDrop = 0
    for (let pIdx = 0; pIdx < pair.length; pIdx++) {
      const node = pair[pIdx]
      const nodeIdx = i + pIdx
      const stageId = `flow_${node.id}`
      const graphNode = graphNodesById.get(node.id)
      const dims = domainAwareNodeGeometry(ir.domainFamily, node, spec, seqCols, nodeIdx, ir.nodes.length)
      const xc = xForColumn(graphNode?.column ?? node.column, hasBranches)
      const blkIds: string[] = []

      const isAttnLike = node.opKind === 'attention' || node.opKind === 'cross_attention'
      const mainBlk = b.mk({
        id: node.id,
        name: node.label,
        desc: `${node.summary} Formula: ${node.formula}`,
        role: roleForNode(node.opKind),
        xc,
        top: y,
        w: dims.w,
        h: dims.h,
        d: dims.d,
        cells: dims.cells,
        shape: node.shapeStr,
        dimX: node.dimSummary,
        dimY: dims.dimY ?? ir.domainLabel,
        tokenAxis: 'x',
        mask: node.previewKind === 'causal' ? MASK.causal : node.previewKind === 'cross_attention' ? MASK.cross : MASK.none,
        stream: node.opKind === 'conv' ? 'vision' : 'text',
        meta: node.badge,
        label: node.label,
      })
      anchors.set(node.id, mainBlk)
      blkIds.push(mainBlk.id)
      heroIds.push(mainBlk.id)

      // Companion weight/operator tensor block on the side so animators emit live glowing particle threads
      const opBlk = b.mk({
        id: `${node.id}__op`,
        name: `${node.badge} Operator`,
        desc: `Parameters / transformation operator for ${node.label}`,
        role: node.opKind === 'io' ? 'agg' : 'weight',
        xc: xc + Math.max(dims.w, 20) + 6,
        top: y,
        w: 14,
        h: Math.max(4.8, dims.h * 0.72),
        d: 1.8,
        cells: [seqCols, 64, 1],
        shape: node.shapeStr,
        dimX: 'operator',
        dimY: node.badge,
        tokenAxis: 'x',
        stream: 'text',
        label: node.badge,
        labelSize: 0.7,
      })
      blkIds.push(opBlk.id)

      // Append Vertical Block3D domain motifs via unified BlockPlugin3D registry dispatch
      let motifs = { extraBlockIds: [] as string[], extraFocusIds: [] as string[], extraPairs: [] as FlowPair[] }
      for (const plugin of listBlocks3D()) {
        if (!plugin.matchesComposableNode?.(node, spec) || !plugin.buildComposableMotif3D) continue
        const res = plugin.buildComposableMotif3D({
          b,
          domainFamily: ir.domainFamily,
          subfamilyId: ir.subfamilyId,
          node,
          mainBlk,
          opBlk,
          stageId,
          xc,
          y,
          nodeIndex: nodeIdx,
          totalNodes: ir.nodes.length,
        })
        if (res.extraBlockIds.length > 0) {
          motifs = res
          break
        }
      }
      blkIds.push(...motifs.extraBlockIds)

      // Stack ghost layer blocks along Z when node repeats (Down stages, DiT blocks, Denoising loop, GNN hops)
      const stackPairs: FlowPair[] = [
        { dst: mainBlk.id, a: prevSpineBlk?.id ?? mainBlk.id, b: opBlk.id },
        ...motifs.extraPairs,
      ]
      const stackFocus: string[] = [mainBlk.id, opBlk.id, ...motifs.extraFocusIds]
      if (node.repeatCount > 1) {
        const ghostCount = Math.min(5, node.repeatCount - 1)
        for (let g = 1; g <= ghostCount; g++) {
          const gBlk = b.mk({
            id: `${node.id}__layer_${g}`,
            name: `${node.label} (step ${g + 1})`,
            desc: `Repeated stage ${g + 1}/${node.repeatCount} of ${node.label}`,
            role: 'act',
            xc,
            top: y,
            z: -g * 1.4,
            w: dims.w * 0.94,
            h: dims.h * 0.88,
            d: 1.4,
            cells: dims.cells,
            shape: node.shapeStr,
            tokenAxis: 'x',
            layer: g,
            meta: `${g + 1}/${node.repeatCount}`,
            stream: node.opKind === 'conv' ? 'vision' : 'text',
            ghost: true,
            label: null,
          })
          blkIds.push(gBlk.id)
          stackFocus.push(gBlk.id)
          stackPairs.push({
            dst: gBlk.id,
            a: g === 1 ? mainBlk.id : `${node.id}__layer_${g - 1}`,
            b: opBlk.id,
          })
        }
      }

      b.flow(
        stageId,
        flowKindForStep(isAttnLike ? 'softmax' : 'swiglu', node.repeatCount > 1),
        node.repeatCount > 1 ? stackPairs : [{ dst: mainBlk.id, a: prevSpineBlk?.id ?? mainBlk.id, b: opBlk.id }],
        stackFocus
      )

      let localDrop = dims.h
      const subBlocks: AtlasBlock[] = []
      if (detailed && node.subModules.length > 0) {
        const subLimit = opts.preset === 3 ? node.subModules.length : Math.min(3, node.subModules.length)
        let subY = y - dims.h - 2.2
        let prevSub: AtlasBlock = mainBlk
        for (let mIdx = 0; mIdx < subLimit; mIdx++) {
          const modName = node.subModules[mIdx]
          const modId = `${node.id}__mod_${mIdx}`
          const modBlk = b.mk({
            id: modId,
            name: modName,
            desc: `${node.label} · ${modName}`,
            role: mIdx % 2 === 0 ? 'agg' : roleForNode(node.opKind),
            xc: xc + Math.max(dims.w, 20) + 6,
            top: subY,
            w: 19,
            h: 4.2,
            d: 1.6,
            cells: [seqCols, 48, 1],
            shape: node.shapeStr,
            dimX: modName,
            dimY: node.badge,
            tokenAxis: 'x',
            stream: 'text',
            label: modName,
            labelSize: 0.7,
          })
          b.arrow(
            `arr_${modId}`,
            [prevSub.x + prevSub.dx / 2, prevSub.y],
            [modBlk.x - modBlk.dx / 2, modBlk.y],
            '#636d57',
            [stageId],
            0.8
          )
          subBlocks.push(modBlk)
          blkIds.push(modBlk.id)
          prevSub = modBlk
          subY -= 6.0
        }
        localDrop = Math.max(localDrop, subLimit * 6.0)
      }

      // Wire every expanded sub-step flow ID from componentLibrary directly to these live 3D blocks
      const prevIds = ir.edges.filter(e => e.to === node.id).map(e => e.from)
      const nextIds = ir.edges.filter(e => e.from === node.id).map(e => e.to)
      const expanded = expandComposableNodeSteps(node, ir, spec, { prevIds, nextIds }, nodeIdx, ir.nodes.length)
      expanded.forEach((step, sIdx) => {
        const targetSub = subBlocks[sIdx % Math.max(1, subBlocks.length)]
        const dstBlk = sIdx === 0 || step.layerRange ? mainBlk : (targetSub ?? mainBlk)
        const srcBlk = sIdx === 0 ? (prevSpineBlk ?? opBlk) : mainBlk
        const kind = flowKindForStep(step.animationKind, Boolean(step.layerRange && node.repeatCount > 1))
        if (kind === 'cascade' && stackPairs.length > 1) {
          b.flow(step.id, 'cascade', stackPairs, stackFocus)
        } else {
          b.flow(
            step.id,
            kind,
            [{ dst: dstBlk.id, a: srcBlk.id, b: opBlk.id }],
            targetSub ? [mainBlk.id, targetSub.id, opBlk.id] : [mainBlk.id, opBlk.id]
          )
        }
      })

      const secColor =
        roleForNode(node.opKind) === 'vision'
          ? '#5c6a8e'
          : roleForNode(node.opKind) === 'adapter'
            ? '#a22e66'
            : accentColorForDomain(ir.domainFamily)
      b.section(stageId, node.label, `${node.badge} · ${node.shapeStr}`, blkIds, secColor)
      maxRowDrop = Math.max(maxRowDrop, localDrop)
      prevSpineBlk = mainBlk
    }

    y -= maxRowDrop + GAP_Y * 2.1
    i += pair.length
  }

  for (const e of ir.edges) {
    const src = anchors.get(e.from)
    const dst = anchors.get(e.to)
    if (!src || !dst) continue
    b.arrow(
      `edge_${e.from}_${e.to}`,
      [src.x, src.y - src.dy / 2 - 0.3],
      [dst.x, dst.y + dst.dy / 2 + 0.3],
      e.dashed ? '#848b78' : '#1b2415',
      [`flow_${e.to}`],
      1.1
    )
  }

  appendAtlasSideBranches(b, spec, {
    stem: b.blocks[0],
    backbone: b.blocks[Math.floor(b.blocks.length / 2)],
    head: prevSpineBlk ?? b.blocks[b.blocks.length - 1],
  })

  // Spread stacked ghost blocks along Z
  for (const blk of b.blocks) {
    blk.z *= spread
  }
  for (const [stage, f] of b.flows) {
    for (const id of f.focus) {
      const blk = b.blockById.get(id)
      if (blk && !blk.stages.includes(stage)) blk.stages.push(stage)
    }
  }

  const bounds = new THREE.Box3()
  for (const blk of b.blocks) {
    bounds.expandByPoint(new THREE.Vector3(blk.x - blk.dx / 2, blk.y - blk.dy / 2, blk.z - blk.dz / 2))
    bounds.expandByPoint(new THREE.Vector3(blk.x + blk.dx / 2, blk.y + blk.dy / 2, blk.z + blk.dz / 2))
  }
  for (const t of b.texts) {
    bounds.expandByPoint(new THREE.Vector3(t.x + t.text.length * t.size * 0.42, t.y, t.z))
  }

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
      maxX = Math.max(maxX, blk.x + blk.dx / 2)
    }
    if (!Number.isFinite(top) || !Number.isFinite(maxX)) continue
    sections.push({
      blockIds: def.ids,
      id: def.id,
      title: def.title,
      subtitle: def.subtitle,
      x: maxX + 24,
      top,
      bottom,
      z: 0,
      color: def.color,
    })
  }

  const colLabels = opts.tokens.length > 0 ? opts.tokens.map(t => t.text) : Array.from({ length: seqCols }, (_, idx) => `s${idx}`)
  return {
    columnLabels: colLabels,
    columnTokenIds: opts.tokens.length > 0 ? opts.tokens.map(t => t.tokenId) : Array.from({ length: seqCols }, (_, idx) => idx + 1),
    sections,
    blocks: b.blocks,
    blockById: b.blockById,
    flows: b.flows,
    arrows: b.arrows,
    texts: b.texts,
    streams: b.streams,
    bounds,
    heroIds: heroIds.filter(id => b.blockById.has(id)),
  }
}
