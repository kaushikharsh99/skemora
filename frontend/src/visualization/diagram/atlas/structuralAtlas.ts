/**
 * Builds an interactive 3D Tensor Atlas directly from any `StructuralSpec` (Diffusers pipelines,
 * Audio/TTS, Timm CNNs, local `.safetensors`, or arbitrary SafeTensors module trees).
 */
import * as THREE from 'three'
import type { ArchSpec, StructuralModuleNode } from '../../../engine/spec'
import { expandComposableNodeSteps } from '../../../modular/primitives/composableExpander'
import {
  AtlasBuilder,
  GAP_X,
  GAP_Y,
  featLen,
  fmtNum,
  type AtlasBlock,
  type AtlasLayout,
  type AtlasOptions,
  type AtlasRole,
  type AtlasSection,
} from './core'

function roleForStructuralOp(node: StructuralModuleNode): AtlasRole {
  switch (node.opKind) {
    case 'norm':
      return 'agg'
    case 'embedding':
      return 'act'
    case 'conv2d':
    case 'conv3d':
      return 'vision'
    case 'moe':
      return 'adapter'
    default:
      return 'weight'
  }
}

function fmtP(n: number): string {
  if (!n) return '0'
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`
  return String(n)
}

function dimsFromModule(node: StructuralModuleNode): { cx: number; cy: number; cz: number; w: number; h: number; shapeText: string } {
  const primary = node.tensors.find(t => t.name.endsWith('.weight') && t.shape?.length) ?? node.tensors.find(t => t.shape?.length)
  const s = primary?.shape
  if (s && s.length >= 2) {
    const outD = s[0] || 64
    const inD = s[1] || 64
    const cx = Math.max(1, outD)
    const cy = Math.max(1, inD)
    const cz = s.length >= 3 ? Math.max(1, s[2]) : 1
    const w = Math.min(48, featLen(outD))
    const h = Math.min(24, Math.max(3.6, featLen(inD) * 0.48))
    return { cx, cy, cz, w, h, shapeText: `[${s.join(', ')}]` }
  }
  if (s && s.length === 1) {
    const d = s[0] || 64
    return { cx: d, cy: 1, cz: 1, w: Math.min(42, featLen(d)), h: 2.2, shapeText: `[${d}]` }
  }
  // Aggregate container box proportional to parameter magnitude
  const eff = Math.max(64, Math.min(4096, Math.round(Math.sqrt(Math.max(1, node.params)))))
  return { cx: eff, cy: 64, cz: 1, w: Math.min(44, Math.max(14, featLen(eff))), h: 6.5, shapeText: `${fmtP(node.params)} params` }
}

function collectKeyModules(comp: StructuralModuleNode, maxCount: number): StructuralModuleNode[] {
  if (comp.children.length === 0) return [comp]
  const flattened: StructuralModuleNode[] = []
  const visit = (n: StructuralModuleNode) => {
    if (n.repeatCount && n.repeatCount > 1) {
      flattened.push(n)
      return
    }
    if (n.children.length === 0) {
      flattened.push(n)
      return
    }
    for (const c of n.children) visit(c)
  }
  visit(comp)
  if (flattened.length <= maxCount) return flattened
  const ranked = [...flattened].sort((a, b) => b.params - a.params)
  const keep = new Set(ranked.slice(0, maxCount).map(x => x.id))
  return flattened.filter(m => keep.has(m.id))
}

const COMP_COLORS = ['#3b8c7a', '#3d6338', '#5c6a8e', '#b36b58', '#cf973c']

export function buildStructuralAtlas(spec: ArchSpec, opts: AtlasOptions): AtlasLayout {
  const b = new AtlasBuilder()
  const st = spec.structural!
  const components = st.root.children.length > 0 ? st.root.children : [st.root]
  const detailed = opts.preset >= 2
  const heroIds: string[] = []

  let y = 0
  let prevAnchor: AtlasBlock | null = null
  const spread = opts.depth === 'expanded' ? 4.2 : opts.depth === 'compact' ? 1 : 2.2

  components.forEach((comp, cIdx) => {
    const color = COMP_COLORS[cIdx % COMP_COLORS.length]
    const stageId = `struct_comp_${cIdx}`
    const compBlockIds: string[] = []
    const modules = detailed ? collectKeyModules(comp, opts.preset === 3 ? 10 : 6) : [comp]

    const headerY = y + 2.4
    b.text({
      id: `${stageId}_lbl`,
      text: `${comp.name} (${fmtP(comp.params)})`,
      x: 24,
      y: headerY,
      z: 0.4,
      size: 1.5,
      weight: 700,
      color: '#1b2415',
      stages: [stageId],
    })

    modules.forEach((mod, mIdx) => {
      const dims = dimsFromModule(mod)
      const isRep = Boolean(mod.repeatCount && mod.repeatCount > 1)
      const modStageId = detailed ? `${stageId}_m_${mIdx}` : stageId
      const blk = b.mk({
        id: mod.id,
        name: mod.name,
        desc: `${mod.path || mod.name} · ${mod.opKind.toUpperCase()} · ${dims.shapeText}`,
        role: roleForStructuralOp(mod),
        xc: 0,
        top: y,
        w: dims.w,
        h: dims.h,
        d: isRep ? 3.2 : 2.4,
        cells: [dims.cx, dims.cy, dims.cz],
        shape: `${dims.shapeText}${mod.dtype ? ` · ${mod.dtype}` : ''}`,
        dimX: 'out / features',
        dimY: 'in / stage',
        stream: 'text',
        tokenAxis: 'x',
        meta: isRep ? `${mod.repeatCount} × repeated block` : mod.opKind,
        label: mod.name,
      })
      compBlockIds.push(blk.id)
      if (heroIds.length < 16) heroIds.push(blk.id)

      b.flow(modStageId, 'matmul', [{ dst: blk.id, a: prevAnchor?.id }], [blk.id])
      // Also attach component summary flow so component clicks highlight all blocks inside
      if (modStageId !== stageId) {
        b.flow(stageId, 'focus', [], [blk.id])
      }

      if (isRep && mod.repeatCount && mod.repeatCount > 1) {
        const ghostCount = Math.min(3, mod.repeatCount - 1)
        for (let g = 1; g <= ghostCount; g++) {
          const ghost = b.mk({
            id: `${blk.id}_rep_${g}`,
            name: `${mod.name} (repeat)`,
            desc: `Structural repeat ${g + 1}/${mod.repeatCount}`,
            role: 'act',
            xc: 0,
            top: y,
            z: -g * 1.6,
            w: dims.w * 0.92,
            h: dims.h * 0.85,
            d: 1.6,
            cells: [dims.cx, dims.cy, 1],
            shape: `${mod.repeatCount} × identical signature`,
            stream: 'text',
            ghost: true,
            label: null,
          })
          compBlockIds.push(ghost.id)
        }
      }

      if (prevAnchor) {
        b.arrow(
          `arr_${prevAnchor.id}_${blk.id}`,
          [prevAnchor.x, prevAnchor.y - prevAnchor.dy / 2 - 0.3],
          [blk.x, blk.y + blk.dy / 2 + 0.3],
          color,
          [modStageId, stageId],
          0.95
        )
      }

      prevAnchor = blk
      y -= dims.h + GAP_Y
    })

    if (compBlockIds.length > 0) {
      b.section(
        comp.id,
        comp.name,
        `${fmtNum(comp.tensorCount)} tensor${comp.tensorCount === 1 ? '' : 's'} · ${fmtP(comp.params)}`,
        compBlockIds,
        color
      )
    }

    y -= GAP_X
  })

  // Also wire expanded subfamily stages into structural SafeTensors blocks so Watch Live Explanation
  // highlights matching verified blocks and shoots live animated particle threads across them
  if (spec.subfamilyGraph && b.blocks.length > 0) {
    const ir = spec.subfamilyGraph
    let prevMatch: AtlasBlock = b.blocks[0]
    for (let nIdx = 0; nIdx < ir.nodes.length; nIdx++) {
      const node = ir.nodes[nIdx]
      const pats = node.tensorPatterns
      const matchingBlocks = pats.length
        ? b.blocks.filter(blk => !blk.ghost && pats.some(pat => {
            try { return new RegExp(pat, 'i').test(`${blk.id} ${blk.name} ${blk.desc}`) } catch { return false }
          }))
        : []
      const primary = matchingBlocks[0] ?? prevMatch
      const expanded = expandComposableNodeSteps(node, ir, spec, { prevIds: [], nextIds: [] }, nIdx, ir.nodes.length)
      for (const step of expanded) {
        const sPats = step.richMeta.tensorPatterns ?? pats
        const subHits = sPats.length
          ? b.blocks.filter(blk => !blk.ghost && sPats.some(pat => {
              try { return new RegExp(pat, 'i').test(`${blk.id} ${blk.name} ${blk.desc}`) } catch { return false }
            }))
          : []
        const dst = subHits[0] ?? primary
        const kind = step.layerRange
          ? 'cascade'
          : step.animationKind === 'softmax'
            ? 'attn'
            : step.animationKind === 'residual'
              ? 'add'
              : 'matmul'
        const focus = Array.from(new Set([dst.id, ...subHits.slice(0, 3).map(x => x.id)]))
        b.flow(step.id, kind, [{ dst: dst.id, a: prevMatch.id, b: dst.id }], focus)
      }
      prevMatch = primary
    }
  }

  // Apply depth spread & stage membership cleanly
  for (const [stage, f] of b.flows) {
    for (const id of f.focus) {
      const blk = b.blockById.get(id)
      if (blk && !blk.stages.includes(stage)) blk.stages.push(stage)
    }
  }
  for (const block of b.blocks) {
    block.z *= spread
  }
  for (const arrow of b.arrows) arrow.z *= spread
  for (const text of b.texts) text.z *= spread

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

  return {
    columnLabels: [],
    columnTokenIds: [],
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
