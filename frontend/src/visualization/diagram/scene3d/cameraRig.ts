import * as THREE from 'three'
import type { AtlasBlock, AtlasLayout, HeadIsolationState } from '../scene3dModels'
import { doesBlockMatchIsolation } from '../scene3dModels'
import { findFlowStageIndexForNode, type FlowStage } from '../../../engine/semantic/flowSimulation'
import { GUIDE_W, type CamGoal, type Engine } from './types'

export const CAM_DIR = new THREE.Vector3(-0.48, 0.42, 0.82).normalize()
export const CAM_DIR_HEADS = new THREE.Vector3(-0.64, 0.3, 0.71).normalize()
export const CAM_DIR_WIDE = new THREE.Vector3(-0.24, 0.32, 0.92).normalize()

export function stageViewDir(stageId: string): THREE.Vector3 {
  if (/qkv|attn_scores|attn_context|rope|qk_norm|^attention$|vision_attention|mla_/.test(stageId)) return CAM_DIR_HEADS
  if (/ffn|mlp|moe|lm_head|output_logits|vision_head|embed_tokens|patch_embed|proj_/.test(stageId)) return CAM_DIR_WIDE
  return CAM_DIR
}

export function blockBox(blk: AtlasBlock, out: THREE.Box3): THREE.Box3 {
  out.min.set(blk.x - blk.dx / 2, blk.y - blk.dy / 2, blk.z - blk.dz / 2)
  out.max.set(blk.x + blk.dx / 2, blk.y + blk.dy / 2, blk.z + blk.dz / 2)
  return out
}

export function frameGoal(
  eng: Engine,
  box: THREE.Box3,
  margin = 1.0,
  dirIn: THREE.Vector3 = CAM_DIR,
  minDist = 34,
): CamGoal {
  const center = box.getCenter(new THREE.Vector3())
  const dir = dirIn.clone().normalize()
  const fwd = dir.clone().negate()
  const right = new THREE.Vector3().crossVectors(fwd, new THREE.Vector3(0, 1, 0)).normalize()
  const upv = new THREE.Vector3().crossVectors(right, fwd).normalize()
  let hx = 0
  let hy = 0
  let near = 0
  const c = new THREE.Vector3()
  for (let i = 0; i < 8; i++) {
    c.set(i & 1 ? box.max.x : box.min.x, i & 2 ? box.max.y : box.min.y, i & 4 ? box.max.z : box.min.z).sub(center)
    hx = Math.max(hx, Math.abs(c.dot(right)))
    hy = Math.max(hy, Math.abs(c.dot(upv)))
    near = Math.max(near, c.dot(dir))
  }
  const freeW = Math.max(200, eng.width - eng.panelPx)
  const mobileCompact = eng.width <= 760
  const reservedTop = mobileCompact ? 64 : 0
  const reservedBottom = mobileCompact && eng.guideWanted ? Math.round(eng.height * 0.36) : mobileCompact ? 64 : 0
  const freeH = Math.max(180, eng.height - reservedTop - reservedBottom)
  const aspect = freeW / freeH
  const tanV = Math.tan(THREE.MathUtils.degToRad(eng.camera.fov) / 2)
  const tanH = tanV * aspect
  const portraitBoost = eng.width <= 600 && eng.width < eng.height ? 1.4 : eng.height <= 500 ? 1.15 : 1.0
  // Leave room for the floating caption above the active tensor (and right-side labels on narrow phones).
  const dist = Math.max(minDist, Math.max(hx / tanH, (hy * 1.12) / tanV) * margin * portraitBoost + near)
  return { target: center, dir, dist }
}

export function computePanelPx(eng: Engine): number {
  if (!eng.guideWanted || eng.width <= 760) return 0
  if (eng.height <= 500 && eng.width <= 960) return Math.min(300, Math.round(eng.width * 0.44)) + 12
  return GUIDE_W + 16
}

export function applyViewOffset(eng: Engine): void {
  const { camera, width, height, panelPx } = eng
  camera.aspect = width / Math.max(1, height)
  const mobileSheetH = width <= 760 && eng.guideWanted ? Math.round(height * 0.34) : 0
  if (panelPx > 0) camera.setViewOffset(width, height, -panelPx / 2, 0, width, height)
  else if (mobileSheetH > 0) camera.setViewOffset(width, height, 0, mobileSheetH / 2 - 8, width, height)
  else camera.clearViewOffset()
  camera.updateProjectionMatrix()
}

export function focusStageGoal(
  eng: Engine,
  mode: 'explore' | 'tour',
  activeStage: FlowStage | null,
  selectedNodeId: string | null,
  flowTimeline: FlowStage[],
  isolation: HeadIsolationState,
  force: boolean,
): void {
  const c = eng.content
  if (!c) return
  const isTour = mode === 'tour'
  const targetStage = isTour
    ? activeStage
    : selectedNodeId
      ? flowTimeline[findFlowStageIndexForNode(flowTimeline, selectedNodeId)] ?? null
      : null
  if (!targetStage) return
  if (!force && performance.now() < eng.userOverrideUntil) return
  const flow = c.atlas.flows.get(targetStage.id)
  if (!flow || flow.focus.length === 0) return
  const box = new THREE.Box3()
  const tmp = new THREE.Box3()
  const hero = isTour && (targetStage.id === 'input_tokens' || targetStage.id === 'image_input')
  let ids = hero ? c.atlas.heroIds : flow.focus
  if (flow.kind === 'cascade' && flow.pairs.length > 6) {
    ids = flow.pairs.slice(0, 6).flatMap(p => (p.b ? [p.dst, p.b, p.b.replace(/_attn$/, '_mlp')] : [p.dst]))
  }
  for (const id of ids) {
    const b = c.atlas.blockById.get(id)
    if (!b) continue
    if (isolation.active && b.headPrefix === isolation.scopePrefix && b.headIndex != null && !doesBlockMatchIsolation(b, isolation)) {
      continue
    }
    box.union(blockBox(b, tmp))
  }
  if (isolation.active && isolation.scopePrefix) {
    for (const blk of c.atlas.blocks) {
      if (blk.headPrefix === isolation.scopePrefix && doesBlockMatchIsolation(blk, isolation)) {
        box.union(blockBox(blk, tmp))
      }
    }
  }
  if (box.isEmpty()) return
  eng.goal = frameGoal(
    eng,
    box,
    hero ? 1.0 : isolation.active ? 1.18 : 1.12,
    hero ? CAM_DIR : isolation.active ? CAM_DIR_HEADS : stageViewDir(targetStage.id),
  )
  if (force) eng.userOverrideUntil = 0
}

export function frameSectionGoal(
  eng: Engine,
  atlas: AtlasLayout,
  navEl: HTMLElement | null,
  ids?: string[],
): void {
  const box = new THREE.Box3()
  const tmp = new THREE.Box3()
  for (const id of ids ?? []) {
    const block = atlas.blockById.get(id)
    if (block) box.union(blockBox(block, tmp))
  }
  eng.userOverrideUntil = 0
  if (box.isEmpty()) {
    eng.goal = frameGoal(eng, atlas.bounds, 1.04)
    return
  }
  const inset = navEl && getComputedStyle(navEl).display !== 'flex' ? navEl.clientWidth + 24 : 0
  const goal = frameGoal(eng, box, 1.1 * eng.width / Math.max(eng.width * 0.6, eng.width - inset), CAM_DIR_HEADS)
  const unitsPerPixel = 2 * goal.dist * Math.tan(THREE.MathUtils.degToRad(eng.camera.fov) / 2) / eng.height
  goal.target.addScaledVector(
    new THREE.Vector3().crossVectors(goal.dir, new THREE.Vector3(0, 1, 0)).normalize(),
    inset * unitsPerPixel / 2,
  )
  eng.goal = goal
}
