import { useEffect, useMemo, useRef, useState } from 'react'
import { useTheme } from '../../theme'
import * as THREE from 'three'
import { bakeStudioLight, studioBackdrop, tensorGeometryCache } from './studioLighting'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import type { ArchSpec } from '../../engine/spec'
import type { DetailPreset, DiagramLayout } from '../../engine/semantic/types'
import {
  DEFAULT_FLOW_PROMPT,
  findFlowStageIndexForNode,
  tokenizePrompt,
  type FlowStage,
  type FlowToken,
  type VisionPatchGrid,
} from '../../engine/semantic/flowSimulation'
import {
  ATLAS_COLORS,
  ResourceRegistry,
  STUDIO_BG,
  buildModelAtlas,
  computeHeadWindowStart,
  createArrowMesh,
  createDimCallout,
  createImageTexture,
  createPredictionsTexture,
  createTagPlane,
  createTensorMaterial,
  createTextPlane,
  createTokenRowTexture,
  doesBlockMatchIsolation,
  doesConduitMatchIsolation,
  filterPairsForIsolation,
  formatHeadTooltipMeta,
  formatSoftmaxCellDetail,
  frontPoint,
  resolveActiveHeadScope,
  resolveConcreteKvBlockId,
  resolveFlowAnimator,
  resolveHeadIsolation,
  tokenCount,
  type AnimatorBlockHandle,
  type AtlasArrow,
  type AtlasBlock,
  type AtlasConduit,
  type AtlasHeadScope,
  type AtlasLayout,
  type AtlasOptions,
  type AtlasRole,
  type AtlasStream,
  type AtlasText,
  type HeadIsolationState,
} from './scene3dModels'
import { narrateStage, type StageNarration } from './scene3dNarration'
import { registerAtlasBuilder } from '../../modular/archetypes/llm/shared'

registerAtlasBuilder(buildModelAtlas)

export type { FlowStage, FlowToken, VisionPatchGrid }

export interface TourClockState {
  lastStageKey: string
  stageT0Ms: number
  pausedFrac: number
  wasPlaying: boolean
  lastDurSec?: number
}

/**
 * Advances or freezes the 3D tour playback phase across step transitions and Play/Pause toggles.
 */
export function stepTourClock(
  clock: TourClockState,
  stageKey: string,
  isPlaying: boolean,
  nowMs: number,
  playDurSec: number,
): { s: number; stepChanged: boolean } {
  const durSec = Math.max(0.1, playDurSec)
  const stepChanged = stageKey !== clock.lastStageKey
  if (stepChanged) {
    clock.lastStageKey = stageKey
    clock.stageT0Ms = nowMs
    clock.pausedFrac = isPlaying ? 0 : 0.35
  } else if (clock.wasPlaying !== isPlaying) {
    if (isPlaying) {
      clock.stageT0Ms = nowMs - Math.min(0.95, clock.pausedFrac) * durSec * 1000
    } else {
      clock.pausedFrac = Math.min(0.9999, Math.max(0, (nowMs - clock.stageT0Ms) / 1000 / durSec))
    }
  } else if (isPlaying && clock.lastDurSec && Math.abs(clock.lastDurSec - durSec) > 1e-4) {
    const frac = Math.min(0.9999, Math.max(0, (nowMs - clock.stageT0Ms) / 1000 / clock.lastDurSec))
    clock.stageT0Ms = nowMs - frac * durSec * 1000
  }
  clock.wasPlaying = isPlaying
  clock.lastDurSec = durSec

  const s = isPlaying
    ? Math.min(0.9999, Math.max(0, (nowMs - clock.stageT0Ms) / 1000 / durSec))
    : clock.pausedFrac
  return { s, stepChanged }
}

export interface Scene3DCanvasProps {
  layout: DiagramLayout
  spec: ArchSpec
  preset: DetailPreset
  selectedLayer: number
  selectedVisionLayer?: number
  selectedNodeId: string | null
  onSelectNode: (id: string | null) => void
  flowTimeline: FlowStage[]
  flowTokens: FlowToken[]
  visionGrid?: VisionPatchGrid | null
  activeStageIndex: number
  isPlaying: boolean
  followCamera: boolean
  playbackSpeed: number
  resetTrigger?: number
  focusTrigger?: number
  onRegisterCapturePng?: (fn: (() => Promise<Blob | null>) | null) => void
  onRegisterExportGlb?: (fn: (() => Promise<Blob | null>) | null) => void
  onRegisterRecordWebM?: (fn: ((durationMs?: number) => Promise<Blob | null>) | null) => void
  /** 'explore' = full-model viewer (no playback UI); 'tour' = guided step-by-step walkthrough. */
  mode?: 'explore' | 'tour'
  depth?: AtlasOptions['depth']
  onDepthChange?: (depth: NonNullable<AtlasOptions['depth']>) => void
  /** Optional VLM tower filter in explore mode ('all' | 'vision' | 'projector' | 'text'). */
  stageFilter?: 'all' | 'vision' | 'projector' | 'text'
  /** Shown as a "Watch Live Explanation" button in explore mode when provided. */
  onStartTour?: () => void
  /** When true, skips WebGL rendering while keeping the scene and camera alive (e.g. covered by a modal). */
  paused?: boolean
  /** Optional CompiledModelScene builder hooks ensuring unified 3D Atlas + narration. */
  buildAtlasOverride?: (opts: AtlasOptions) => AtlasLayout
  narrateStageOverride?: (
    stage: FlowStage,
    ctx: { tokens: string[]; grid: VisionPatchGrid | null; layer: number; visionLayer: number; seqLen?: number }
  ) => StageNarration
}

interface HoverInfo {
  name: string
  role: AtlasRole
  shape: string
  desc: string
  cell: string | null
  headMeta?: string | null
  x: number
  y: number
}

interface BlockRuntime {
  blk: AtlasBlock
  mesh: THREE.Mesh
  mat: THREE.ShaderMaterial | null
  basic: THREE.MeshBasicMaterial[]
  label: THREE.Mesh | null
  labelBaseY: number
  labelMat: THREE.MeshBasicMaterial | null
  halo: THREE.Mesh | null
  dims: THREE.Group | null
  hl: number
  dim: number
}

interface Thread {
  line: THREE.Mesh
  dot: THREE.Mesh
  dots: THREE.Mesh[]
  a: THREE.Vector3
  b: THREE.Vector3
  on: boolean
}

interface Content {
  lightMap: THREE.WebGLRenderTarget
  atlas: AtlasLayout
  reg: ResourceRegistry
  root: THREE.Group
  blocks: Map<string, BlockRuntime>
  handles: Map<string, AnimatorBlockHandle>
  pickables: THREE.Object3D[]
  arrows: Array<{ a: AtlasArrow; mat: THREE.MeshBasicMaterial; op: number }>
  conduits: Array<{ c: AtlasConduit; mat: THREE.MeshBasicMaterial; op: number }>
  texts: Array<{ t: AtlasText; mesh: THREE.Mesh; mat: THREE.MeshBasicMaterial }>
  streams: Array<{ s: AtlasStream; mat: THREE.MeshBasicMaterial; op: number }>
  threads: Thread[]
  tileCursor: THREE.Mesh | null
  sections: Array<{ label: THREE.Group; mats: THREE.MeshBasicMaterial[]; lineMat: THREE.LineBasicMaterial; h: number }>
}

interface Engine {
  renderer: THREE.WebGLRenderer
  scene: THREE.Scene
  camera: THREE.PerspectiveCamera
  controls: OrbitControls
  content: Content | null
  width: number
  height: number
  panelPx: number
  guideWanted: boolean
  goal: CamGoal | null
  hover: { id: string; u: number; v: number } | null
  userOverrideUntil: number
}

const GUIDE_W = 360
const CAM_DIR = new THREE.Vector3(-0.48, 0.42, 0.82).normalize()
const CAM_DIR_HEADS = new THREE.Vector3(-0.64, 0.3, 0.71).normalize()
const CAM_DIR_WIDE = new THREE.Vector3(-0.24, 0.32, 0.92).normalize()

interface CamGoal {
  target: THREE.Vector3
  dir: THREE.Vector3
  dist: number
}

function stageViewDir(stageId: string): THREE.Vector3 {
  if (/qkv|attn_scores|attn_context|rope|qk_norm|^attention$|vision_attention|mla_/.test(stageId)) return CAM_DIR_HEADS
  if (/ffn|mlp|moe|lm_head|output_logits|vision_head|embed_tokens|patch_embed|proj_/.test(stageId)) return CAM_DIR_WIDE
  return CAM_DIR
}

function checkWebGLSupport(): boolean {
  if (typeof document === 'undefined') return false
  try {
    const c = document.createElement('canvas')
    return Boolean(c.getContext('webgl2') || c.getContext('webgl'))
  } catch {
    return false
  }
}

function blockBox(blk: AtlasBlock, out: THREE.Box3): THREE.Box3 {
  out.min.set(blk.x - blk.dx / 2, blk.y - blk.dy / 2, blk.z - blk.dz / 2)
  out.max.set(blk.x + blk.dx / 2, blk.y + blk.dy / 2, blk.z + blk.dz / 2)
  return out
}

function frameGoal(eng: Engine, box: THREE.Box3, margin = 1.0, dirIn: THREE.Vector3 = CAM_DIR, minDist = 34): CamGoal {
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

function computePanelPx(eng: Engine): number {
  if (!eng.guideWanted || eng.width <= 760) return 0
  if (eng.height <= 500 && eng.width <= 960) return Math.min(300, Math.round(eng.width * 0.44)) + 12
  return GUIDE_W + 16
}

function applyViewOffset(eng: Engine): void {
  const { camera, width, height, panelPx } = eng
  camera.aspect = width / Math.max(1, height)
  const mobileSheetH = width <= 760 && eng.guideWanted ? Math.round(height * 0.34) : 0
  if (panelPx > 0) camera.setViewOffset(width, height, -panelPx / 2, 0, width, height)
  else if (mobileSheetH > 0) camera.setViewOffset(width, height, 0, mobileSheetH / 2 - 8, width, height)
  else camera.clearViewOffset()
  camera.updateProjectionMatrix()
}

function makeBackgroundTexture(dark: boolean): THREE.Texture | null {
  if (typeof document === 'undefined') return null
  const c = document.createElement('canvas')
  c.width = 1024
  c.height = 768
  const ctx = c.getContext('2d')
  if (!ctx) return null
  const g = ctx.createRadialGradient(512, 350, 60, 512, 350, 680)
  g.addColorStop(0, dark ? '#161a24' : '#faf8f4')
  g.addColorStop(1, dark ? '#0c0d10' : '#ece7dc')
  ctx.fillStyle = g
  ctx.fillRect(0, 0, c.width, c.height)
  ctx.fillStyle = dark ? 'rgba(240,242,245,.07)' : 'rgba(20,22,26,.09)'
  for (let x = 12; x < c.width; x += 24) {
    for (let y = 12; y < c.height; y += 24) {
      ctx.beginPath()
      ctx.arc(x, y, 0.85, 0, Math.PI * 2)
      ctx.fill()
    }
  }
  const tex = new THREE.CanvasTexture(c)
  tex.colorSpace = THREE.SRGBColorSpace
  return tex
}

/* ------------------------------------------------------------------------------------------------
 * Scene content build
 * ---------------------------------------------------------------------------------------------- */

function buildContent(renderer: THREE.WebGLRenderer, atlas: AtlasLayout, preset: DetailPreset, dark: boolean): Content {
  const reg = new ResourceRegistry()
  const root = new THREE.Group()
  const blocks = new Map<string, BlockRuntime>()
  const pickables: THREE.Object3D[] = []
  const detail = preset >= 2 ? 1 : 0.7
  const geometryFor = tensorGeometryCache(reg)
  const tensors: THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial>[] = []
  const unitBox = reg.trackGeo(new THREE.BoxGeometry(1, 1, 1))

  for (const blk of atlas.blocks) {
    let mesh: THREE.Mesh
    let mat: THREE.ShaderMaterial | null = null
    const basic: THREE.MeshBasicMaterial[] = []
    if (blk.render === 'tensor') {
      mat = createTensorMaterial(reg, blk, detail)
      mat.uniforms.uBg.value.set(dark ? '#0c0d10' : STUDIO_BG)
      const tensor = new THREE.Mesh(geometryFor(blk), mat)
      tensors.push(tensor)
      mesh = tensor
    } else {
      const tex =
        blk.render === 'tokens'
          ? createTokenRowTexture(reg, blk.tokens ?? [])
          : blk.render === 'image'
            ? createImageTexture(reg, blk.gridRows ?? 14, blk.gridCols ?? 14)
            : createPredictionsTexture(reg, blk.predictions ?? [], blk.stream === 'vision' ? 'Top classes' : 'Next token')
      const front = reg.trackMat(new THREE.MeshBasicMaterial({ map: tex, toneMapped: false, transparent: true }))
      const side = reg.trackMat(new THREE.MeshBasicMaterial({ color: dark ? '#434a58' : '#dcd7cc', toneMapped: false, transparent: true }))
      basic.push(front, side)
      mesh = new THREE.Mesh(unitBox, [side, side, side, side, front, side])
      mesh.scale.set(blk.dx, blk.dy, blk.dz)
    }
    mesh.position.set(blk.x, blk.y, blk.z)
    mesh.userData.blockId = blk.id
    root.add(mesh)
    pickables.push(mesh)

    let label: THREE.Mesh | null = null
    let labelMat: THREE.MeshBasicMaterial | null = null
    let labelBaseY = 0
    if (blk.label) {
      const tagH = Math.max(0.78, blk.label.size * 1.1)
      label = createTagPlane(reg, blk.label.text, blk.render === 'tensor' ? blk.shape : '', ATLAS_COLORS[blk.role].tag, tagH)
      if (label) {
        // Keep the tag no wider than ~1.6x its tensor so narrow tensors stay readable but uncluttered.
        const geoW = (label.geometry as THREE.PlaneGeometry).parameters.width
        const maxW = Math.max(blk.dx * 1.6, 9)
        if (geoW > maxW) label.scale.setScalar(maxW / geoW)
        labelBaseY = blk.y + blk.dy / 2 + tagH * label.scale.y * 0.75
        label.position.set(blk.x, labelBaseY, blk.z + blk.dz / 2 + 0.05)
        labelMat = label.material as THREE.MeshBasicMaterial
        root.add(label)
      }
    }
    blocks.set(blk.id, { blk, mesh, mat, basic, label, labelBaseY, labelMat, halo: null, dims: null, hl: 0, dim: 0 })
  }

  const handles = new Map<string, AnimatorBlockHandle>()
  for (const [id, rt] of blocks) {
    handles.set(id, {
      blk: rt.blk,
      setFill(fill: number) {
        if (rt.mat) rt.mat.uniforms.uFill.value = fill
      },
      setBand(slot: 'A' | 'B', axis: 0 | 1, pos: number, weight = 1) {
        if (!rt.mat) return
        const vec = (slot === 'A' ? rt.mat.uniforms.uBandA.value : rt.mat.uniforms.uBandB.value) as THREE.Vector4
        vec.set(axis, pos, 0, weight)
      },
      setFocusCell(u: number, vTop: number, weight = 1) {
        if (!rt.mat) return
        ;(rt.mat.uniforms.uFocusCell.value as THREE.Vector3).set(u, vTop, weight)
      },
      frontPoint(u: number, vTop: number, out: THREE.Vector3) {
        return frontPoint(rt.blk, u, vTop, out)
      },
    })
  }

  const arrows: Content['arrows'] = []
  for (const a of atlas.arrows) {
    const m = createArrowMesh(reg, a)
    root.add(m)
    arrows.push({ a, mat: m.material as THREE.MeshBasicMaterial, op: 0.42 })
  }

  const conduits: Content['conduits'] = []
  if (atlas.conduits && atlas.conduits.length > 0) {
    const conduitCylGeo = reg.trackGeo(new THREE.CylinderGeometry(1, 1, 1, 10, 1))
    const conduitEndGeo = reg.trackGeo(new THREE.SphereGeometry(1, 10, 8))
    const conduitUp = new THREE.Vector3(0, 1, 0)
    for (const c of atlas.conduits) {
      const fromBlk = atlas.blockById.get(c.fromBlockId)
      const toBlk = atlas.blockById.get(c.toBlockId)
      if (!fromBlk || !toBlk) continue
      const pA = new THREE.Vector3(fromBlk.x, fromBlk.y, fromBlk.z)
      const pB = new THREE.Vector3(toBlk.x, toBlk.y, toBlk.z)
      const diff = pB.clone().sub(pA)
      const len = diff.length()
      if (len < 0.05) continue
      const mat = reg.trackMat(
        new THREE.MeshBasicMaterial({
          color: c.color,
          transparent: true,
          opacity: 0.34,
          depthWrite: false,
          toneMapped: false,
        }),
      )
      const cyl = new THREE.Mesh(conduitCylGeo, mat)
      cyl.scale.set(c.width * 0.45, len, c.width * 0.45)
      cyl.position.copy(pA).addScaledVector(diff, 0.5)
      cyl.quaternion.setFromUnitVectors(conduitUp, diff.normalize())
      cyl.renderOrder = 4
      root.add(cyl)
      for (const endPos of [pA, pB]) {
        const cap = new THREE.Mesh(conduitEndGeo, mat)
        cap.scale.setScalar(c.width * 0.85)
        cap.position.copy(endPos)
        cap.renderOrder = 4
        root.add(cap)
      }
      conduits.push({ c, mat, op: 0.34 })
    }
  }

  const streams: Content['streams'] = []
  for (const s of atlas.streams) {
    const mat = reg.trackMat(new THREE.MeshBasicMaterial({ color: ATLAS_COLORS.act.base, transparent: true, opacity: 0.22, depthWrite: false, toneMapped: false }))
    const m = new THREE.Mesh(unitBox, mat)
    m.scale.set(s.w, s.top - s.bottom, 0.3)
    m.position.set(s.x, (s.top + s.bottom) / 2, s.z)
    m.renderOrder = 2
    root.add(m)
    streams.push({ s, mat, op: 0.22 })
  }

  const texts: Content['texts'] = []
  for (const t of atlas.texts) {
    const mesh = createTextPlane(reg, t.text, { height: t.size, color: dark ? '#' + new THREE.Color(t.color).lerp(new THREE.Color('#ffffff'), 0.6).getHexString() : t.color, weight: t.weight, align: t.align })
    if (!mesh) continue
    mesh.position.set(t.x, t.y, t.z)
    root.add(mesh)
    texts.push({ t, mesh, mat: mesh.material as THREE.MeshBasicMaterial })
  }

  const threadGeo = reg.trackGeo(new THREE.CylinderGeometry(0.075, 0.075, 1, 8, 1, true))
  const dotGeo = reg.trackGeo(new THREE.SphereGeometry(0.28, 14, 10))
  const threads: Thread[] = []
  for (let i = 0; i < 6; i++) {
    const lm = reg.trackMat(new THREE.MeshBasicMaterial({ color: i % 2 === 0 ? '#0b7285' : '#6d28d9', transparent: true, opacity: 0.78, depthWrite: false, toneMapped: false }))
    const dm = reg.trackMat(new THREE.MeshBasicMaterial({ color: ATLAS_COLORS.agg.base, toneMapped: false }))
    const line = new THREE.Mesh(threadGeo, lm)
    const dot = new THREE.Mesh(dotGeo, dm)
    const dots = [dot]
    for (let k = 0; k < 2; k++) {
      const extra = new THREE.Mesh(dotGeo, dm)
      extra.scale.setScalar(0.7 - k * 0.15)
      extra.visible = false
      extra.renderOrder = 9
      root.add(extra)
      dots.push(extra)
    }
    line.visible = false
    dot.visible = false
    line.renderOrder = 8
    dot.renderOrder = 9
    root.add(line, dot)
    threads.push({ line, dot, dots, a: new THREE.Vector3(), b: new THREE.Vector3(), on: false })
  }

  let tileCursor: THREE.Mesh | null = null
  const tiles = atlas.blockById.get('tokens_row')
  const idsStrip = atlas.blockById.get('token_ids')
  if (tiles && idsStrip) {
    const pts: THREE.Vector3[] = []
    const n = Math.max(1, tiles.cx)
    const spans = tiles.tileSpans ?? Array.from({ length: n }, () => 1)
    const totalCols = Math.max(1, spans.reduce((a, v) => a + v, 0))
    let col = 0
    for (let i = 0; i < n; i++) {
      const span = spans[i] ?? 1
      const x0 = tiles.x - tiles.dx / 2 + ((i + 0.5) / n) * tiles.dx
      const yTop = tiles.y - tiles.dy / 2
      const yBot = idsStrip.y + idsStrip.dy / 2
      if (span > 1) {
        const xa = idsStrip.x - idsStrip.dx / 2 + (col / totalCols) * idsStrip.dx
        const xb = idsStrip.x - idsStrip.dx / 2 + ((col + span) / totalCols) * idsStrip.dx
        pts.push(new THREE.Vector3(x0, yTop, 0.1), new THREE.Vector3(xa, yBot, 0.1))
        pts.push(new THREE.Vector3(x0, yTop, 0.1), new THREE.Vector3(xb, yBot, 0.1))
      } else {
        const x1 = idsStrip.x - idsStrip.dx / 2 + ((col + 0.5) / totalCols) * idsStrip.dx
        pts.push(new THREE.Vector3(x0, yTop, 0.1), new THREE.Vector3(x1, yBot, 0.1))
      }
      col += span
    }
    const lg = reg.trackGeo(new THREE.BufferGeometry().setFromPoints(pts))
    const lm = reg.trackMat(new THREE.LineBasicMaterial({ color: '#5e6574', transparent: true, opacity: 0.7 }))
    root.add(new THREE.LineSegments(lg, lm))
  }
  if (tiles) {
    const cmat = reg.trackMat(new THREE.MeshBasicMaterial({ color: ATLAS_COLORS.agg.base, transparent: true, opacity: 0.0, depthWrite: false, toneMapped: false }))
    tileCursor = new THREE.Mesh(unitBox, cmat)
    tileCursor.scale.set(tiles.dx / Math.max(1, tiles.cx), tiles.dy + 0.5, tiles.dz + 0.4)
    tileCursor.position.set(tiles.x, tiles.y, tiles.z)
    tileCursor.renderOrder = 4
    root.add(tileCursor)
  }

  const sections: Content['sections'] = []
  for (const sec of atlas.sections) {
    const pts = [
      new THREE.Vector3(sec.x, sec.top, sec.z),
      new THREE.Vector3(sec.x, sec.bottom, sec.z),
      new THREE.Vector3(sec.x - 2.4, sec.top, sec.z),
      new THREE.Vector3(sec.x, sec.top, sec.z),
      new THREE.Vector3(sec.x - 2.4, sec.bottom, sec.z),
      new THREE.Vector3(sec.x, sec.bottom, sec.z),
    ]
    const lg = reg.trackGeo(new THREE.BufferGeometry().setFromPoints(pts))
    const lineMat = reg.trackMat(new THREE.LineBasicMaterial({ color: sec.color, transparent: true, opacity: 0.0, depthWrite: false }))
    root.add(new THREE.LineSegments(lg, lineMat))
    const label = new THREE.Group()
    const title = createTextPlane(reg, sec.title, { height: 1, color: dark ? '#f0f2f5' : '#14161a', weight: 750, align: 'left' })
    const sub = createTextPlane(reg, sec.subtitle, { height: 0.76, color: dark ? '#d0d7e2' : '#434a58', weight: 500, align: 'left' })
    const mats: THREE.MeshBasicMaterial[] = []
    if (title) {
      title.position.set(0, 0.45, 0)
      title.renderOrder = 15
      label.add(title)
      mats.push(title.material as THREE.MeshBasicMaterial)
    }
    if (sub) {
      sub.position.set(0, -0.5, 0)
      sub.renderOrder = 15
      label.add(sub)
      mats.push(sub.material as THREE.MeshBasicMaterial)
    }
    for (const mm of mats) mm.depthTest = false
    label.position.set(sec.x + 5, (sec.top + sec.bottom) / 2, sec.z)
    root.add(label)
    sections.push({ label, mats, lineMat, h: sec.top - sec.bottom })
  }

  const backdrop = studioBackdrop(reg, atlas.blocks, dark)
  if (backdrop) root.add(backdrop)
  const lightMap = bakeStudioLight(renderer, tensors)
  return { lightMap, atlas, reg, root, blocks, handles, pickables, arrows, conduits, texts, streams, threads, tileCursor, sections }
}

function ensureHalo(c: Content, rt: BlockRuntime): THREE.Mesh {
  if (rt.halo) return rt.halo
  const geo = c.reg.trackGeo(new THREE.BoxGeometry(1, 1, 1))
  const mat = c.reg.trackMat(
    new THREE.MeshBasicMaterial({ color: ATLAS_COLORS.agg.base, transparent: true, opacity: 0, side: THREE.BackSide, depthWrite: false, toneMapped: false }),
  )
  const m = new THREE.Mesh(geo, mat)
  m.scale.set(rt.blk.dx + 0.9, rt.blk.dy + 0.9, rt.blk.dz + 0.9)
  m.position.copy(rt.mesh.position)
  m.renderOrder = 1
  c.root.add(m)
  rt.halo = m
  return m
}

function ensureDims(c: Content, rt: BlockRuntime): THREE.Group | null {
  if (rt.dims) return rt.dims
  const g = new THREE.Group()
  const color = ATLAS_COLORS[rt.blk.role].tag
  if (rt.blk.dimX) {
    const gx = createDimCallout(c.reg, rt.blk, 'x', rt.blk.dimX, color)
    if (gx) g.add(gx)
  }
  if (rt.blk.dimY) {
    const gy = createDimCallout(c.reg, rt.blk, 'y', rt.blk.dimY, color)
    if (gy) g.add(gy)
  }
  g.visible = false
  c.root.add(g)
  rt.dims = g
  return g
}

/* ------------------------------------------------------------------------------------------------
 * Component
 * ---------------------------------------------------------------------------------------------- */

export function Scene3DCanvas(props: Scene3DCanvasProps) {
  const { theme } = useTheme()
  const {
    spec,
    preset,
    selectedLayer,
    selectedVisionLayer = 0,
    selectedNodeId,
    onSelectNode,
    flowTimeline,
    flowTokens,
    visionGrid,
    activeStageIndex,
    isPlaying,
    followCamera,
    playbackSpeed,
    resetTrigger = 0,
    focusTrigger = 0,
    onRegisterCapturePng,
    onRegisterExportGlb,
    onRegisterRecordWebM,
    mode = 'tour',
    depth = 'standard',
    onDepthChange,
    stageFilter = 'all',
    onStartTour,
    paused = false,
    buildAtlasOverride,
    narrateStageOverride,
  } = props

  const navRef = useRef<HTMLElement | null>(null)
  const containerRef = useRef<HTMLDivElement | null>(null)
  const captionElRef = useRef<HTMLDivElement | null>(null)
  const readoutElRef = useRef<HTMLDivElement | null>(null)
  const engineRef = useRef<Engine | null>(null)
  const [webglUnavailable, setWebglUnavailable] = useState(false)
  const [contextLost, setContextLost] = useState(false)
  const [hover, setHover] = useState<HoverInfo | null>(null)
  const [guideOpen, setGuideOpen] = useState(true)
  const [guideExpanded, setGuideExpanded] = useState(false)
  const [selectedHead, setSelectedHead] = useState<number | null>(null)
  const [kvGroupFilter, setKvGroupFilter] = useState<number | null>(null)
  const [pinnedScopePrefix, setPinnedScopePrefix] = useState<string | null>(null)
  const [headWindow, setHeadWindow] = useState<{ start: number; prefix: string | null }>({ start: 0, prefix: null })

  useEffect(() => {
    setSelectedHead(null)
    setKvGroupFilter(null)
    setPinnedScopePrefix(null)
    setHeadWindow({ start: 0, prefix: null })
  }, [spec, selectedLayer, selectedVisionLayer])

  useEffect(() => {
    if (preset < 3) {
      setSelectedHead(null)
      setKvGroupFilter(null)
      setPinnedScopePrefix(null)
      setHeadWindow({ start: 0, prefix: null })
    }
  }, [preset])

  const stageIdx = Math.max(0, Math.min(flowTimeline.length - 1, activeStageIndex))
  const activeStage = flowTimeline[stageIdx] ?? null

  const tokens = useMemo(() => {
    const src = flowTokens && flowTokens.length > 0 ? flowTokens : tokenizePrompt(DEFAULT_FLOW_PROMPT, spec)
    return src.map(t => ({ text: t.text, tokenId: t.tokenId }))
  }, [flowTokens, spec])
  const tokensKey = tokens.map(t => `${t.text}\u0001${t.tokenId}`).join('\u0002')

  const routing = useMemo(() => flowTimeline.find(s => s.moeRouting)?.moeRouting, [flowTimeline])
  const textPreds = useMemo(() => flowTimeline.find(s => s.id === 'output_logits')?.topPredictions ?? [], [flowTimeline])
  const visionPreds = useMemo(() => flowTimeline.find(s => s.id === 'vision_head')?.topPredictions ?? [], [flowTimeline])

  const atlas = useMemo(
    () =>
      (buildAtlasOverride
        ? buildAtlasOverride({
            tokens,
            grid: visionGrid ?? null,
            preset,
            selectedLayer,
            selectedVisionLayer,
            routing,
            predictions: textPreds,
            visionPredictions: visionPreds,
            depth,
            headWindowStart: headWindow.start,
            headWindowPrefix: headWindow.prefix ?? undefined,
          })
        : buildModelAtlas(spec, {
            tokens,
            grid: visionGrid ?? null,
            preset,
            selectedLayer,
            selectedVisionLayer,
            routing,
            predictions: textPreds,
            visionPredictions: visionPreds,
            depth,
            headWindowStart: headWindow.start,
            headWindowPrefix: headWindow.prefix ?? undefined,
          })),
    // tokensKey captures token content changes
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [buildAtlasOverride, spec, preset, selectedLayer, selectedVisionLayer, tokensKey, visionGrid, routing, textPreds, visionPreds, depth, headWindow.start, headWindow.prefix],
  )

  const currentStageId =
    mode === 'tour'
      ? activeStage?.id ?? null
      : selectedNodeId
        ? flowTimeline[findFlowStageIndexForNode(flowTimeline, selectedNodeId)]?.id ?? null
        : null
  const activeHeadScope: AtlasHeadScope | null = useMemo(
    () => resolveActiveHeadScope(atlas, currentStageId, selectedNodeId, preset, pinnedScopePrefix),
    [atlas, currentStageId, selectedNodeId, preset, pinnedScopePrefix],
  )
  const effectiveSelectedHead =
    activeHeadScope && selectedHead != null && selectedHead < activeHeadScope.totalHeads ? selectedHead : null
  const effectiveKvGroupFilter =
    activeHeadScope && kvGroupFilter != null && kvGroupFilter < activeHeadScope.kvHeads ? kvGroupFilter : null
  const isolation: HeadIsolationState = useMemo(
    () => resolveHeadIsolation(atlas, activeHeadScope, effectiveSelectedHead, effectiveKvGroupFilter),
    [atlas, activeHeadScope, effectiveSelectedHead, effectiveKvGroupFilter],
  )

  // Clear cross-tower head pin/selection whenever walkthrough or selection switches attention towers.
  useEffect(() => {
    if (pinnedScopePrefix && activeHeadScope && activeHeadScope.prefix !== pinnedScopePrefix) {
      setSelectedHead(null)
      setKvGroupFilter(null)
      setPinnedScopePrefix(null)
      setHeadWindow({ start: 0, prefix: null })
    }
  }, [pinnedScopePrefix, activeHeadScope])

  // Clear stale hover tooltips and WebGL cell markers whenever the drawn Z-fan window shifts.
  useEffect(() => {
    setHover(null)
    if (engineRef.current) engineRef.current.hover = null
  }, [headWindow.start, headWindow.prefix])

  const applyHeadSelection = (nextHead: number | null, nextGroup: number | null, explicitPrefix?: string | null) => {
    const scope =
      explicitPrefix && atlas.headScopes?.[explicitPrefix]
        ? atlas.headScopes[explicitPrefix]
        : activeHeadScope
    if (!scope) {
      setSelectedHead(nextHead)
      setKvGroupFilter(nextGroup)
      setPinnedScopePrefix(explicitPrefix ?? null)
      return
    }
    const resolvedGroup =
      nextHead != null && scope.kvHeads < scope.totalHeads
        ? Math.floor(Math.max(0, Math.min(scope.totalHeads - 1, nextHead)) / Math.max(1, scope.groupSize))
        : nextGroup
    const nextStart = computeHeadWindowStart(nextHead, resolvedGroup, scope)
    const nextPin = nextHead != null || resolvedGroup != null ? scope.prefix : null
    if ((nextHead != null || resolvedGroup != null) && engineRef.current) {
      engineRef.current.userOverrideUntil = 0
    }
    setSelectedHead(nextHead)
    setKvGroupFilter(resolvedGroup)
    setPinnedScopePrefix(nextPin)
    setHeadWindow(prev => {
      if (prev.start === nextStart && prev.prefix === nextPin) return prev
      setHover(null)
      if (engineRef.current) engineRef.current.hover = null
      return { start: nextStart, prefix: nextPin }
    })
  }
  const applyHeadSelectionRef = useRef(applyHeadSelection)
  applyHeadSelectionRef.current = applyHeadSelection

  const live = useRef({
    spec,
    preset,
    activeStage,
    stageIdx,
    isPlaying,
    playbackSpeed,
    followCamera,
    selectedNodeId,
    flowTimeline,
    tokens,
    mode,
    stageFilter,
    activeHeadScope,
    isolation,
    paused,
  })
  live.current = {
    spec,
    preset,
    activeStage,
    stageIdx,
    isPlaying,
    playbackSpeed,
    followCamera,
    selectedNodeId,
    flowTimeline,
    tokens,
    mode,
    stageFilter,
    activeHeadScope,
    isolation,
    paused,
  }
  const modeRef = useRef(mode)
  modeRef.current = mode
  const onSelectRef = useRef(onSelectNode)
  onSelectRef.current = onSelectNode
  const captureRef = useRef(onRegisterCapturePng)
  captureRef.current = onRegisterCapturePng
  const exportGlbRef = useRef(onRegisterExportGlb)
  exportGlbRef.current = onRegisterExportGlb
  const recordWebMRef = useRef(onRegisterRecordWebM)
  recordWebMRef.current = onRegisterRecordWebM

  /* -------------------------------- Engine lifecycle (once) -------------------------------- */
  useEffect(() => {
    const container = containerRef.current
    if (!container) return
    if (!checkWebGLSupport()) {
      setWebglUnavailable(true)
      return
    }
    let renderer: THREE.WebGLRenderer
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: 'high-performance' })
    } catch {
      setWebglUnavailable(true)
      return
    }
    const rect = container.getBoundingClientRect()
    const w = Math.max(320, Math.floor(rect.width))
    const h = Math.max(260, Math.floor(rect.height))
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    renderer.setSize(w, h)
    renderer.setClearColor(document.documentElement.dataset.theme === 'dark' ? '#0c0d10' : STUDIO_BG, 1)
    renderer.outputColorSpace = THREE.SRGBColorSpace
    renderer.toneMapping = THREE.NoToneMapping
    renderer.domElement.style.display = 'block'
    renderer.domElement.style.width = '100%'
    renderer.domElement.style.height = '100%'
    renderer.domElement.style.cursor = 'grab'
    container.appendChild(renderer.domElement)

    const scene = new THREE.Scene()
    let bg: THREE.Texture | null = null
    const updateBackground = () => {
      const dark = document.documentElement.dataset.theme === 'dark'
      bg?.dispose()
      bg = makeBackgroundTexture(dark)
      renderer.setClearColor(dark ? '#0c0d10' : STUDIO_BG, 1)
      scene.background = bg
    }
    updateBackground()
    window.addEventListener('themechange', updateBackground)

    const camera = new THREE.PerspectiveCamera(34, w / h, 0.5, 6000)
    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableDamping = true
    controls.dampingFactor = 0.08
    controls.screenSpacePanning = true
    controls.zoomToCursor = true
    controls.minDistance = 4
    controls.maxDistance = 3200

    const eng: Engine = {
      renderer,
      scene,
      camera,
      controls,
      content: null,
      width: w,
      height: h,
      panelPx: 0,
      guideWanted: false,
      goal: null,
      hover: null,
      userOverrideUntil: 0,
    }
    engineRef.current = eng

    const onStart = () => {
      eng.goal = null
      eng.userOverrideUntil = performance.now() + 6000
      renderer.domElement.style.cursor = 'grabbing'
    }
    const onEnd = () => {
      eng.userOverrideUntil = performance.now() + 6000
      renderer.domElement.style.cursor = 'grab'
    }
    controls.addEventListener('start', onStart)
    controls.addEventListener('end', onEnd)

    const onLost = (e: Event) => {
      e.preventDefault()
      setContextLost(true)
    }
    const onRestored = () => setContextLost(false)
    renderer.domElement.addEventListener('webglcontextlost', onLost)
    renderer.domElement.addEventListener('webglcontextrestored', onRestored)

    // ---------------- picking ----------------
    const raycaster = new THREE.Raycaster()
    const ndc = new THREE.Vector2()
    let downX = 0
    let downY = 0
    const pick = (cx: number, cy: number, skipDimmedSiblings = false): { blk: AtlasBlock; u: number; v: number; front: boolean } | null => {
      const c = eng.content
      if (!c) return null
      const b = renderer.domElement.getBoundingClientRect()
      ndc.set(((cx - b.left) / b.width) * 2 - 1, -((cy - b.top) / b.height) * 2 + 1)
      raycaster.setFromCamera(ndc, camera)
      const hits = raycaster.intersectObjects(c.pickables, false)
      const iso = live.current.isolation
      for (const hit of hits) {
        const id = hit.object.userData.blockId as string | undefined
        const rt = id ? c.blocks.get(id) : undefined
        if (!rt) continue
        if (
          skipDimmedSiblings &&
          iso.active &&
          rt.blk.headPrefix === iso.scopePrefix &&
          rt.blk.headIndex != null &&
          !doesBlockMatchIsolation(rt.blk, iso)
        ) {
          continue
        }
        const front = Boolean(hit.face && Math.abs(hit.face.normal.z) > 0.5)
        return { blk: rt.blk, u: hit.uv?.x ?? 0.5, v: 1 - (hit.uv?.y ?? 0.5), front }
      }
      return null
    }
    const onDown = (e: PointerEvent) => {
      downX = e.clientX
      downY = e.clientY
    }
    const onMove = (e: PointerEvent) => {
      if (e.buttons !== 0) {
        setHover(null)
        eng.hover = null
        return
      }
      const res = pick(e.clientX, e.clientY, true)
      const b = renderer.domElement.getBoundingClientRect()
      if (!res) {
        eng.hover = null
        setHover(null)
        renderer.domElement.style.cursor = 'grab'
        return
      }
      renderer.domElement.style.cursor = 'pointer'
      eng.hover = res.front && res.blk.render === 'tensor' ? { id: res.blk.id, u: res.u, v: res.v } : null
      const blk = res.blk
      let cell: string | null = null
      if (res.front && blk.render === 'tensor') {
        const col = Math.min(blk.cx - 1, Math.floor(res.u * blk.cx))
        const row = Math.min(blk.cy - 1, Math.floor(res.v * blk.cy))
        const colLabels = eng.content?.atlas.columnLabels ?? []
        cell = formatSoftmaxCellDetail(blk, row, col, colLabels)
      }
      const iso = live.current.isolation
      const blkScope = blk.headPrefix ? eng.content?.atlas.headScopes?.[blk.headPrefix] : live.current.activeHeadScope
      const isDimmed = Boolean(
        iso.active && blk.headPrefix === iso.scopePrefix && blk.headIndex != null && !doesBlockMatchIsolation(blk, iso),
      )
      const headMeta = formatHeadTooltipMeta(blk, blkScope, isDimmed)
      const px = e.clientX - b.left
      const py = e.clientY - b.top
      const tw = 300
      const th = 160
      setHover({
        name: blk.name,
        role: blk.role,
        shape: blk.shape,
        desc: blk.desc,
        cell,
        headMeta,
        x: Math.max(8, Math.min(b.width - tw - 8, px + 16 + tw > b.width ? px - tw - 14 : px + 16)),
        y: Math.max(8, Math.min(b.height - th - 8, py + 16 + th > b.height ? py - th - 14 : py + 16)),
      })
    }
    const onLeave = () => {
      eng.hover = null
      setHover(null)
    }
    const onClick = (e: MouseEvent) => {
      if (Math.hypot(e.clientX - downX, e.clientY - downY) > 5) return
      const res = pick(e.clientX, e.clientY, true) ?? pick(e.clientX, e.clientY, false)
      if (!res) {
        onSelectRef.current(null)
        applyHeadSelectionRef.current(null, null, null)
        return
      }
      const timeline = live.current.flowTimeline
      const flows = eng.content?.atlas.flows
      const ranked = res.blk.stages
        .map(sid => ({ sid, kind: flows?.get(sid)?.kind ?? 'focus', idx: timeline.findIndex(s => s.id === sid) }))
        .filter(r => r.idx >= 0)
        .sort((a, b) => (a.kind === 'focus' ? 1 : 0) - (b.kind === 'focus' ? 1 : 0) || a.idx - b.idx)
      const st = ranked[0] ? timeline[ranked[0].idx] : null
      const target = st?.targetNodeIds?.[0]
      if (target) onSelectRef.current(target)
      if (live.current.preset >= 3 && res.blk.headIndex != null && res.blk.headPrefix != null) {
        const nextHead = res.blk.headIndex
        const scope = eng.content?.atlas.headScopes?.[res.blk.headPrefix]
        const nextGroup =
          scope && scope.kvHeads < scope.totalHeads ? (res.blk.kvGroup ?? null) : null
        applyHeadSelectionRef.current(nextHead, nextGroup, res.blk.headPrefix)
        // Smoothly click-to-focus the clicked Z-fanned head mesh and its shared KV group.
        const headBox = new THREE.Box3()
        const headTmp = new THREE.Box3()
        const nextIso = resolveHeadIsolation(
          eng.content!.atlas,
          scope ?? null,
          nextHead,
          nextGroup,
        )
        for (const blk of eng.content!.atlas.blocks) {
          if (blk.headPrefix === res.blk.headPrefix && doesBlockMatchIsolation(blk, nextIso)) {
            headBox.union(blockBox(blk, headTmp))
          }
        }
        if (!headBox.isEmpty()) {
          eng.userOverrideUntil = 0
          eng.goal = frameGoal(eng, headBox, 1.2, CAM_DIR_HEADS)
        }
      }
    }
    renderer.domElement.addEventListener('pointerdown', onDown)
    renderer.domElement.addEventListener('pointermove', onMove)
    renderer.domElement.addEventListener('pointerleave', onLeave)
    renderer.domElement.addEventListener('click', onClick)

    const ro = new ResizeObserver(entries => {
      for (const entry of entries) {
        eng.width = Math.max(1, Math.floor(entry.contentRect.width))
        eng.height = Math.max(1, Math.floor(entry.contentRect.height))
        renderer.setSize(eng.width, eng.height)
        eng.panelPx = computePanelPx(eng)
        applyViewOffset(eng)
      }
    })
    ro.observe(container)

    // ---------------- animation loop ----------------
    let raf = 0
    let last = performance.now()
    const tourClock: TourClockState = {
      lastStageKey: '',
      stageT0Ms: last,
      pausedFrac: 0.35,
      wasPlaying: false,
    }
    let lastCascadeIdx = -1
    let lastCascadeChunk = -1
    const tmpA = new THREE.Vector3()
    const tmpB = new THREE.Vector3()
    const tmpC = new THREE.Vector3()
    const up = new THREE.Vector3(0, 1, 0)
    const dir = new THREE.Vector3()
    const tmpBox = new THREE.Box3()
    const winBox = new THREE.Box3()

    const streamMatchesFilter = (blk: AtlasBlock, filter: 'all' | 'vision' | 'projector' | 'text') => {
      if (filter === 'all') return true
      if (filter === 'projector') return blk.stream === 'proj'
      return blk.stream === filter
    }

    const setThread = (th: Thread, a: THREE.Vector3, b: THREE.Vector3, phase: number) => {
      dir.subVectors(b, a)
      const len = dir.length()
      if (len < 0.05) {
        th.line.visible = false
        for (const d of th.dots) d.visible = false
        return
      }
      th.line.visible = true
      th.line.position.copy(a).addScaledVector(dir, 0.5)
      th.line.scale.set(1, len, 1)
      th.line.quaternion.setFromUnitVectors(up, dir.normalize())
      th.dots.forEach((d, k) => {
        d.visible = true
        d.position.copy(a).lerp(b, (phase + k / th.dots.length) % 1)
      })
    }

    const animate = (now: number) => {
      raf = requestAnimationFrame(animate)
      const L = live.current
      if (L.paused) {
        last = now
        return
      }
      const realDt = Math.min(0.25, Math.max(0.001, (now - last) / 1000))
      const dt = Math.min(0.05, realDt)
      last = now
      const c = eng.content
      if (c) {
        const isTour = L.mode === 'tour'
        const exploreStageIdx =
          !isTour && L.selectedNodeId ? findFlowStageIndexForNode(L.flowTimeline, L.selectedNodeId) : -1
        const exploreStage = exploreStageIdx >= 0 ? L.flowTimeline[exploreStageIdx] : null
        const stage = isTour ? L.activeStage : exploreStage
        const stageKey = isTour && stage ? `${stage.id}:${L.stageIdx}` : ''
        const speed = Math.max(0.25, L.playbackSpeed || 1)
        const dwell = Math.max(0.5, stage?.dwell ?? 1)
        const playDur = (2.35 * dwell) / speed
        const flow = stage ? c.atlas.flows.get(stage.id) : undefined
        const animator = flow ? resolveFlowAnimator(flow, L.spec) : null
        const filterActive = !isTour && L.stageFilter !== 'all'
        const spotlight =
          (Boolean(flow) && (isTour ? L.stageIdx > 0 || L.isPlaying || Boolean(L.selectedNodeId) : Boolean(L.selectedNodeId))) ||
          filterActive ||
          L.isolation.active

        let s = 0
        if (isTour) {
          const clockStep = stepTourClock(tourClock, stageKey, L.isPlaying, now, playDur)
          s = clockStep.s
          if (clockStep.stepChanged) {
            lastCascadeIdx = -1
            lastCascadeChunk = -1
          }
        }

        // Sequential flows (layer cascades) advance layer by layer without skipping steps.
        const isSeq = Boolean(isTour && animator?.isSequential && flow && flow.pairs.length > 0)
        const nPairs = flow?.pairs.length ?? 0
        let cIdx = -1
        let cS = s
        if (isSeq && flow) {
          const targetIdx = Math.min(nPairs - 1, Math.floor(s * nPairs))
          if (L.isPlaying && lastCascadeIdx >= 0 && targetIdx > lastCascadeIdx + 1) {
            cIdx = lastCascadeIdx + 1
            cS = 0.85
          } else {
            cIdx = targetIdx
            cS = Math.min(0.9999, s * nPairs - cIdx)
          }
          lastCascadeIdx = cIdx
          // Keep the camera sliding down long cascades (e.g. 34-layer Gemma 3) so every layer is visible.
          if (L.followCamera && nPairs > 6 && now >= eng.userOverrideUntil) {
            const chunk = Math.floor(cIdx / 3)
            if (chunk !== lastCascadeChunk) {
              lastCascadeChunk = chunk
              winBox.makeEmpty()
              const winLo = Math.max(0, chunk * 3 - 1)
              const winHi = Math.min(nPairs - 1, chunk * 3 + 4)
              for (let i = winLo; i <= winHi; i++) {
                const pair = flow.pairs[i]
                const dBlk = c.atlas.blockById.get(pair.dst)
                const aBlk = pair.b ? c.atlas.blockById.get(pair.b) : undefined
                const mBlk = pair.b ? c.atlas.blockById.get(pair.b.replace(/_attn$/, '_mlp')) : undefined
                for (const kb of [dBlk, aBlk, mBlk]) if (kb) winBox.union(blockBox(kb, tmpBox))
              }
              if (!winBox.isEmpty()) eng.goal = frameGoal(eng, winBox, 1.16, CAM_DIR)
            }
          }
        }
        const rawActivePairs = isSeq && flow ? [flow.pairs[cIdx]] : (flow?.pairs ?? [])
        const iso = L.isolation
        const activePairs = iso.active ? filterPairsForIsolation(rawActivePairs, iso, c.atlas.blockById) : rawActivePairs

        const dst = new Set<string>()
        const src = new Set<string>()
        const focus = new Set<string>(flow?.focus ?? [])
        for (const p of activePairs) {
          dst.add(p.dst)
          if (p.a) src.add(p.a)
          if (p.b) src.add(p.b)
        }

        // Dimension brackets follow the isolated head (or front-most blocks by default).
        const dimsBudget = new Set<string>()
        for (const p of activePairs) {
          if (dimsBudget.size >= 3) break
          const d = c.blocks.get(p.dst)
          const allowZ = iso.active ? doesBlockMatchIsolation(d?.blk ?? c.atlas.blocks[0], iso) : Boolean(d && d.blk.z > -0.5)
          if (d && allowZ) {
            dimsBudget.add(p.dst)
            if (p.b) {
              const bb = c.blocks.get(p.b)
              if (bb && bb.blk.role === 'weight' && (iso.active ? doesBlockMatchIsolation(bb.blk, iso) : bb.blk.z > -0.5)) {
                dimsBudget.add(p.b)
              }
            }
          }
        }
        // Reset per-frame uniforms and ease highlight / dim levels.
        const k = 1 - Math.exp(-dt * 7)
        for (const rt of c.blocks.values()) {
          const id = rt.blk.id
          const inIsoScope = Boolean(iso.active && rt.blk.headPrefix === iso.scopePrefix && rt.blk.headIndex != null)
          const matchesIso = !inIsoScope || doesBlockMatchIsolation(rt.blk, iso)
          const isIsolatedHeadSlice = Boolean(inIsoScope && iso.selectedHead != null && rt.blk.headIndex === iso.selectedHead)
          const hlT =
            dst.has(id)
              ? 1
              : src.has(id)
                ? 0.55
                : inIsoScope && matchesIso
                  ? isIsolatedHeadSlice
                    ? 0.55
                    : 0.42
                  : focus.has(id) && matchesIso
                    ? 0.3
                    : 0
          const inFocus = inIsoScope
            ? matchesIso
            : flow
              ? focus.has(id)
              : streamMatchesFilter(rt.blk, L.stageFilter)
          const dimT = spotlight && !inFocus ? (inIsoScope ? 0.72 : rt.blk.condensed ? 0.5 : isTour ? 0.62 : 0.48) : 0
          rt.hl += (hlT - rt.hl) * k
          rt.dim += (dimT - rt.dim) * k
          if (rt.mat) {
            const u = rt.mat.uniforms
            const fade = rt.dim > 0.03
            if (rt.mat.transparent !== fade) {
              rt.mat.transparent = fade
              rt.mat.depthWrite = !fade
            }
            u.uOpacity.value = 1 - rt.dim * 0.95
            u.uHighlight.value = rt.hl
            u.uDim.value = rt.dim * 0.55
            u.uGhost.value = rt.blk.ghost && !(inIsoScope && matchesIso) ? 1 : 0
            u.uFill.value = -1
            ;(u.uBandA.value as THREE.Vector4).set(0, 0, 0, 0)
            ;(u.uBandB.value as THREE.Vector4).set(0, 0, 0, 0)
            ;(u.uFocusCell.value as THREE.Vector3).set(0, 0, 0)
          }
          for (const bm of rt.basic) bm.opacity = 1 - rt.dim * 0.8
          if (rt.labelMat) rt.labelMat.opacity = 1 - rt.dim * 0.85
          if (rt.halo) {
            const hm = rt.halo.material as THREE.MeshBasicMaterial
            const targetHalo = dst.has(id) ? (isTour && !L.isPlaying ? 0.24 : 0.2 + 0.08 * Math.sin(now / 260)) : 0
            hm.opacity = dst.has(id) ? targetHalo : Math.max(0, hm.opacity - dt)
            rt.halo.visible = hm.opacity > 0.01
          } else if (dst.has(id)) {
            ensureHalo(c, rt)
          }
          const showDims =
            (L.preset >= 2 && (dimsBudget.has(id) || eng.hover?.id === id)) ||
            (!isTour && L.preset >= 3 && (iso.active ? inIsoScope && matchesIso : focus.has(id) && rt.blk.z > -0.5))
          if (showDims) ensureDims(c, rt)
          if (rt.dims) rt.dims.visible = showDims
          if (rt.label) {
            rt.label.position.y = rt.labelBaseY + (showDims && rt.blk.dimX ? 1.6 : 0)
          }
        }

        for (const th of c.threads) th.on = false
        let threadIdx = 0
        const addThread = (a: THREE.Vector3, b: THREE.Vector3, phase: number) => {
          const th = c.threads[threadIdx]
          if (!th) return
          threadIdx += 1
          th.on = true
          setThread(th, a, b, phase)
        }

        // Delegate compute animation to the resolved modular flow animator plugin.
        let readout = ''
        const colName = (blk: AtlasBlock, i: number) => {
          if (blk.stream === 'text') {
            const lbl = c.atlas.columnLabels[i]
            if (lbl != null) return `"${lbl.trim() || lbl}"`
          }
          return `#${i}`
        }
        if (isTour && flow && animator) {
          const res = animator.animate({
            flow,
            progress: s,
            subProgress: cS,
            activeIndex: cIdx,
            completedPairs: isSeq && cIdx > 0 ? flow.pairs.slice(0, cIdx) : [],
            activePairs,
            tokenLabel: colName,
            columnTokenIds: c.atlas.columnTokenIds,
            block: id => (id ? c.handles.get(id) : undefined),
            addThread,
            tmpA,
            tmpB,
            tmpC,
          })
          readout = res.readout
          if (iso.active && readout && !/^Head \d+/i.test(readout)) {
            const isoTag = iso.selectedHead != null ? `Head ${iso.selectedHead}` : `KV Group ${iso.activeGroup}`
            readout = `${isoTag} · ${readout}`
          }
        }

        // Hover dependency preview (bbycroft style): show what feeds the hovered cell, resolving Softmax & shared GQA (K_g, V_g).
        if (eng.hover && (!flow || flow.kind === 'focus' || !dst.has(eng.hover.id))) {
          const rt = c.blocks.get(eng.hover.id)
          if (rt?.mat) {
            ;(rt.mat.uniforms.uFocusCell.value as THREE.Vector3).set(eng.hover.u, eng.hover.v, 1)
            frontPoint(rt.blk, eng.hover.u, eng.hover.v, tmpB)
            for (const f of c.atlas.flows.values()) {
              const pair = f.pairs.find(pp => pp.dst === rt.blk.id && pp.a !== rt.blk.id)
              if (!pair || f.kind === 'focus') continue
              const Tn = tokenCount(rt.blk)
              const tIdx = rt.blk.tokenAxis === 'y' ? Math.floor(eng.hover.v * Tn) : Math.floor(eng.hover.u * Tn)
              const featPos = rt.blk.tokenAxis === 'y' ? eng.hover.u : eng.hover.v
              const resolvedAId = pair.a ? (resolveConcreteKvBlockId(c.atlas.blockById.get(pair.a), c.atlas.blockById) ?? pair.a) : undefined
              const resolvedBId = pair.b ? (resolveConcreteKvBlockId(c.atlas.blockById.get(pair.b), c.atlas.blockById) ?? pair.b) : undefined
              let A = resolvedAId ? c.blocks.get(resolvedAId) : undefined
              let B = resolvedBId ? c.blocks.get(resolvedBId) : undefined

              // For Softmax blocks (dst = scores -> softmax), trace upstream Q_h + concrete K_g bands too!
              if (A && A.blk.id.endsWith('_scores') && !B) {
                const scorePair = f.pairs.find(pp => pp.dst === A!.blk.id && pp.b)
                if (scorePair) {
                  const kId = scorePair.b ? (resolveConcreteKvBlockId(c.atlas.blockById.get(scorePair.b), c.atlas.blockById) ?? scorePair.b) : undefined
                  const qBlk = scorePair.a ? c.blocks.get(scorePair.a) : undefined
                  const kBlk = kId ? c.blocks.get(kId) : undefined
                  if (qBlk?.mat && qBlk.blk.tokenAxis) {
                    const nQ = tokenCount(qBlk.blk)
                    const posQ = (Math.min(nQ - 1, tIdx) + 0.5) / nQ
                    ;(qBlk.mat.uniforms.uBandA.value as THREE.Vector4).set(qBlk.blk.tokenAxis === 'x' ? 0 : 1, posQ, 0, 1)
                  }
                  if (kBlk) B = kBlk
                }
              }

              if (A?.mat && A.blk.tokenAxis) {
                const n = tokenCount(A.blk)
                const pos = (Math.min(n - 1, tIdx) + 0.5) / n
                ;(A.mat.uniforms.uBandA.value as THREE.Vector4).set(A.blk.tokenAxis === 'x' ? 0 : 1, pos, 0, 1)
                const pa = A.blk.tokenAxis === 'x' ? frontPoint(A.blk, pos, 0.5, tmpA) : frontPoint(A.blk, 0.5, pos, tmpA)
                addThread(pa, tmpB, (now / 900) % 1)
              }
              if (B?.mat) {
                if (f.kind === 'attn') {
                  if (B.blk.tokenAxis) {
                    const nB = tokenCount(B.blk)
                    const kIdx = Math.min(nB - 1, Math.floor(featPos * nB))
                    const kPos = (kIdx + 0.5) / nB
                    ;(B.mat.uniforms.uBandB.value as THREE.Vector4).set(B.blk.tokenAxis === 'x' ? 0 : 1, kPos, 0, 1)
                    const pb = B.blk.tokenAxis === 'x' ? frontPoint(B.blk, kPos, 0.5, tmpC) : frontPoint(B.blk, 0.5, kPos, tmpC)
                    addThread(pb, tmpB, ((now / 900) + 0.5) % 1)
                  }
                } else if (f.kind === 'context') {
                  const featAxis: 0 | 1 = B.blk.tokenAxis === 'y' ? 0 : 1
                  ;(B.mat.uniforms.uBandB.value as THREE.Vector4).set(featAxis, featPos, 0, 1)
                  const pb = featAxis === 0 ? frontPoint(B.blk, featPos, 0.5, tmpC) : frontPoint(B.blk, 0.5, featPos, tmpC)
                  addThread(pb, tmpB, ((now / 900) + 0.5) % 1)
                } else if (f.kind === 'matmul') {
                  const axis: 0 | 1 = rt.blk.tokenAxis === 'y' ? 0 : 1
                  ;(B.mat.uniforms.uBandB.value as THREE.Vector4).set(axis, featPos, 0, 1)
                  const pb = axis === 0 ? frontPoint(B.blk, featPos, 0.5, tmpC) : frontPoint(B.blk, 0.5, featPos, tmpC)
                  addThread(pb, tmpB, ((now / 900) + 0.5) % 1)
                } else if (f.kind === 'lookup' || f.kind === 'add') {
                  const bAxis: 0 | 1 = B.blk.tokenAxis === 'y' ? 1 : 0
                  const nB = B.blk.tokenAxis ? tokenCount(B.blk) : 1
                  const bPos = (Math.min(nB - 1, tIdx) + 0.5) / nB
                  ;(B.mat.uniforms.uBandB.value as THREE.Vector4).set(bAxis, bPos, 0, 1)
                  const pb = bAxis === 0 ? frontPoint(B.blk, bPos, 0.5, tmpC) : frontPoint(B.blk, 0.5, bPos, tmpC)
                  addThread(pb, tmpB, ((now / 900) + 0.5) % 1)
                }
              }
              break
            }
          }
        }
        for (const th of c.threads) {
          if (!th.on) {
            th.line.visible = false
            for (const d of th.dots) d.visible = false
          }
        }

        const roEl = readoutElRef.current
        if (roEl && roEl.textContent !== readout) {
          roEl.textContent = readout
          roEl.style.display = readout ? 'block' : 'none'
        }
        const activeCaptionStage = isTour ? stage : null
        // Floating caption pinned above the main tensor of the current step (clamped to the free area).
        const capEl = captionElRef.current
        if (capEl) {
          const anchorId = isTour ? (flow?.pairs[0]?.dst ?? flow?.focus[0]) : undefined
          const anchor = anchorId && spotlight ? c.atlas.blockById.get(anchorId) : undefined
          if (anchor && activeCaptionStage) {
            tmpA.set(anchor.x, anchor.y + anchor.dy / 2 + (anchor.dimX ? 2.2 : 1.0), anchor.z + anchor.dz / 2).project(camera)
            const capW = capEl.offsetWidth || 260
            const capH = capEl.offsetHeight || 60
            const minX = eng.panelPx + 12
            let sx = (tmpA.x * 0.5 + 0.5) * eng.width - capW / 2
            let sy = (-tmpA.y * 0.5 + 0.5) * eng.height - capH - 14
            sx = Math.max(minX, Math.min(eng.width - capW - 12, sx))
            sy = Math.max(10, Math.min(eng.height - capH - 10, sy))
            capEl.style.transform = `translate3d(${Math.round(sx)}px, ${Math.round(sy)}px, 0)`
            capEl.style.opacity = tmpA.z < 1 ? '1' : '0'
          } else {
            capEl.style.opacity = '0'
          }
        }

        // Token tile cursor follows the token being processed in input stages.
        if (c.tileCursor) {
          const tiles = c.atlas.blockById.get('tokens_row')
          const cm = c.tileCursor.material as THREE.MeshBasicMaterial
          const active = Boolean(stage && (stage.id === 'tokenizer' || stage.id === 'embed_tokens' || stage.id === 'input_tokens'))
          if (tiles && active) {
            const n = Math.max(1, tiles.cx)
            const spans = tiles.tileSpans ?? Array.from({ length: n }, () => 1)
            const totalCols = Math.max(1, spans.reduce((a, v) => a + v, 0))
            const colNow = Math.floor(s * totalCols)
            let acc = 0
            let t = 0
            for (let i = 0; i < n; i++) {
              acc += spans[i] ?? 1
              if (colNow < acc) {
                t = i
                break
              }
            }
            c.tileCursor.position.x = tiles.x - tiles.dx / 2 + (t + 0.5) * (tiles.dx / n)
            cm.opacity = 0.35
          } else cm.opacity = 0
          c.tileCursor.visible = cm.opacity > 0
        }

        // Arrows, streams and floating texts.
        const pulse = isTour && !L.isPlaying ? 0.5 : 0.5 + 0.5 * Math.sin(now / 220)
        for (const ar of c.arrows) {
          const on = Boolean(stage && ar.a.stages.includes(stage.id))
          const wave = Math.max(0, Math.sin(now / 650 + ar.a.from[1] / 26))
          const target = on ? 0.7 + 0.25 * pulse : spotlight ? 0.12 : isTour ? 0.4 : 0.28 + 0.5 * wave * wave
          ar.op += (target - ar.op) * k
          ar.mat.opacity = ar.op
        }
        for (const sm of c.streams) {
          const on = Boolean(stage && sm.s.stages.includes(stage.id))
          const swave = Math.max(0, Math.sin(now / 650 + sm.s.top / 26))
          const target = on ? 0.45 + 0.2 * pulse : spotlight ? 0.12 : isTour ? 0.24 : 0.2 + 0.25 * swave
          sm.op += (target - sm.op) * k
          sm.mat.opacity = sm.op
        }
        for (const cd of c.conduits) {
          const stageOn = !stage || cd.c.stages.includes(stage.id)
          const matchesIso = !iso.active || doesConduitMatchIsolation(cd.c, iso)
          const target =
            iso.active && matchesIso
              ? stageOn
                ? 0.85
                : 0.5
              : iso.active && !matchesIso
                ? 0.06
                : stageOn && stage
                  ? 0.55 + 0.2 * pulse
                  : spotlight
                    ? 0.14
                    : 0.34
          cd.op += (target - cd.op) * k
          cd.mat.opacity = cd.op
        }
        const pxPerWorld = eng.height / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2))
        for (const tx of c.texts) {
          const dist = camera.position.distanceTo(tx.mesh.position)
          const px = (tx.t.size * pxPerWorld) / Math.max(1, dist)
          const on = !tx.t.stages || !stage || tx.t.stages.includes(stage.id)
          let isoTextFade = 1
          if (iso.active && iso.scopePrefix && L.activeHeadScope && tx.t.id.startsWith(iso.scopePrefix)) {
            const tagMatch = /h(\d+)_tag$/.exec(tx.t.id)
            if (tagMatch) {
              const logicalH = L.activeHeadScope.windowStart + Number(tagMatch[1])
              const matchesTag =
                iso.selectedHead != null
                  ? logicalH === iso.selectedHead
                  : Math.floor(logicalH / Math.max(1, L.activeHeadScope.groupSize)) === iso.activeGroup
              isoTextFade = matchesTag ? 1 : 0.16
            }
          }
          tx.mesh.visible = px > 5
          tx.mat.opacity = Math.min(1, (px - 5) / 6) * (spotlight && !on ? 0.35 : 1) * isoTextFade
        }
        // Overview brackets: screen-constant labels that appear once in-scene text becomes unreadable.
        const placed: Array<[number, number]> = []
        const ordered = [...c.sections].sort((a, b) => b.h - a.h)
        for (const sec of ordered) {
          const dist = camera.position.distanceTo(sec.label.position)
          const headerPx = (1.9 * pxPerWorld) / Math.max(1, camera.position.distanceTo(controls.target))
          const zoomedOut = Math.min(1, Math.max(0, (12 - headerPx) / 3))
          const op = zoomedOut * (spotlight ? 0.55 : 1)
          sec.lineMat.opacity = 0.1 + 0.7 * zoomedOut
          for (const mm of sec.mats) mm.opacity = op
          tmpA.copy(sec.label.position).project(camera)
          const inFront = tmpA.z > -1 && tmpA.z < 1
          const sx = tmpA.x * eng.width * 0.5
          const sy = tmpA.y * eng.height * 0.5
          const clash = placed.some(([px, py]) => Math.abs(px - sx) < 240 && Math.abs(py - sy) < 38)
          // Leave the top-right tour action clear as a section moves behind it.
          const actionW = Math.min(260, Math.max(160, eng.width * 0.34))
          const underAction = !isTour && sy > eng.height / 2 - 84 && sx > eng.width / 2 - actionW
          sec.label.visible = inFront && op > 0.02 && !clash && !underAction
          if (sec.label.visible) placed.push([sx, sy])
          sec.label.quaternion.copy(camera.quaternion)
          sec.label.scale.setScalar((Math.min(21, Math.max(15, eng.width / 44)) * dist) / pxPerWorld)
        }
        for (const rt of c.blocks.values()) {
          if (!rt.label) continue
          const dist = camera.position.distanceTo(rt.label.position)
          const px = ((rt.blk.label?.size ?? 1) * pxPerWorld) / Math.max(1, dist)
          rt.label.visible = px > 6.5
          if (rt.labelMat) rt.labelMat.opacity = Math.min(1, (px - 6.5) / 5) * (1 - rt.dim * 0.85)
        }
      }

      // Camera easing toward the current goal.
      if (eng.goal) {
        // Orbit-style easing: target, viewing direction and distance converge separately (no swooping through geometry).
        const a = 1 - Math.exp(-realDt * 4.2)
        const off = tmpA.copy(camera.position).sub(controls.target)
        const curDist = Math.max(0.01, off.length())
        off.divideScalar(curDist)
        const nd = off.lerp(eng.goal.dir, a).normalize()
        const dist = curDist + (eng.goal.dist - curDist) * a
        controls.target.lerp(eng.goal.target, a)
        camera.position.copy(controls.target).addScaledVector(nd, dist)
        if (controls.target.distanceTo(eng.goal.target) < 0.05 && Math.abs(dist - eng.goal.dist) < 0.05 && nd.distanceTo(eng.goal.dir) < 0.002) eng.goal = null
      }
      controls.update()
      renderer.render(scene, camera)
    }
    raf = requestAnimationFrame(animate)

    captureRef.current?.(() => {
      renderer.render(scene, camera)
      return new Promise<Blob | null>(resolve => renderer.domElement.toBlob(b => resolve(b), 'image/png'))
    })
    exportGlbRef.current?.(async () => {
      const { GLTFExporter } = await import('three/examples/jsm/exporters/GLTFExporter.js')
      const exporter = new GLTFExporter()
      const target = eng.content?.root ?? scene
      return new Promise<Blob | null>((resolve, reject) => {
        exporter.parse(
          target,
          result => {
            if (result instanceof ArrayBuffer) {
              resolve(new Blob([result], { type: 'model/gltf-binary' }))
            } else {
              resolve(new Blob([JSON.stringify(result)], { type: 'model/gltf+json' }))
            }
          },
          err => reject(err),
          { binary: true }
        )
      })
    })
    recordWebMRef.current?.(async (durationMs = 3000) => {
      if (typeof MediaRecorder === 'undefined' || typeof renderer.domElement.captureStream !== 'function') {
        return null
      }
      const stream = renderer.domElement.captureStream(30)
      const mimeType = MediaRecorder.isTypeSupported('video/webm;codecs=vp9')
        ? 'video/webm;codecs=vp9'
        : 'video/webm'
      const recorder = new MediaRecorder(stream, { mimeType })
      const chunks: BlobPart[] = []
      recorder.ondataavailable = e => {
        if (e.data && e.data.size > 0) chunks.push(e.data)
      }
      const done = new Promise<Blob>(resolve => {
        recorder.onstop = () => resolve(new Blob(chunks, { type: mimeType }))
      })
      recorder.start()
      await new Promise(resolve => window.setTimeout(resolve, Math.max(500, Math.min(10000, durationMs))))
      recorder.stop()
      return done
    })

    return () => {
      captureRef.current?.(null)
      exportGlbRef.current?.(null)
      recordWebMRef.current?.(null)
      cancelAnimationFrame(raf)
      ro.disconnect()
      controls.removeEventListener('start', onStart)
      controls.removeEventListener('end', onEnd)
      renderer.domElement.removeEventListener('webglcontextlost', onLost)
      renderer.domElement.removeEventListener('webglcontextrestored', onRestored)
      renderer.domElement.removeEventListener('pointerdown', onDown)
      renderer.domElement.removeEventListener('pointermove', onMove)
      renderer.domElement.removeEventListener('pointerleave', onLeave)
      renderer.domElement.removeEventListener('click', onClick)
      controls.dispose()
      if (eng.content) {
        scene.remove(eng.content.root)
        eng.content.lightMap.dispose()
        eng.content.reg.disposeAll()
        eng.content = null
      }
      bg?.dispose()
      window.removeEventListener('themechange', updateBackground)
      renderer.dispose()
      if (renderer.domElement.parentNode === container) container.removeChild(renderer.domElement)
      engineRef.current = null
    }
  }, [])

  /* -------------------------------- Panel offset -------------------------------- */
  useEffect(() => {
    const eng = engineRef.current
    if (!eng) return
    eng.guideWanted = mode === 'tour' && guideOpen
    eng.panelPx = computePanelPx(eng)
    applyViewOffset(eng)
  }, [guideOpen, webglUnavailable, mode])

  /* -------------------------------- Content (re)build -------------------------------- */
  const prevModelKeyRef = useRef<string | null>(null)
  useEffect(() => {
    const eng = engineRef.current
    if (!eng) return
    const old = eng.content
    if (contextLost) return
    const content = buildContent(eng.renderer, atlas, preset, theme === 'dark')
    eng.scene.add(content.root)
    eng.content = content
    if (old) {
      eng.scene.remove(old.root)
      old.lightMap.dispose()
      old.reg.disposeAll()
    }
    eng.guideWanted = mode === 'tour' && guideOpen
    eng.panelPx = computePanelPx(eng)
    applyViewOffset(eng)
    const modelKey = `${spec.name}:${spec.modality}:${spec.num_layers}`
    const modelChanged = prevModelKeyRef.current !== modelKey
    prevModelKeyRef.current = modelKey
    if (modelChanged || !old) {
      const box = new THREE.Box3()
      const tmp = new THREE.Box3()
      for (const id of atlas.heroIds) {
        const b = atlas.blockById.get(id)
        if (b) box.union(blockBox(b, tmp))
      }
      const explore = (modeRef.current ?? 'tour') === 'explore'
      const goal = explore ? frameGoal(eng, atlas.bounds, 1.04) : frameGoal(eng, box.isEmpty() ? atlas.bounds : box, 1.0)
      eng.camera.position.copy(goal.target).addScaledVector(goal.dir, goal.dist)
      eng.controls.target.copy(goal.target)
      eng.controls.update()
      eng.goal = null
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [atlas, theme, contextLost])

  /* -------------------------------- Camera: follow / focus / reset -------------------------------- */
  const focusStage = (force: boolean) => {
    const eng = engineRef.current
    const c = eng?.content
    if (!eng || !c) return
    const isTour = modeRef.current === 'tour'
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
    // For tall cascades (e.g. 34-layer models), frame the initial 6 layers so they stay legible.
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

  function frameSection(ids?: string[]) {
    const eng = engineRef.current
    if (!eng?.content) return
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
    // Reserve the vertical shortcut menu when framing a wide section.
    const nav = navRef.current
    const inset = nav && getComputedStyle(nav).display !== 'flex' ? nav.clientWidth + 24 : 0
    const goal = frameGoal(eng, box, 1.1 * eng.width / Math.max(eng.width * 0.6, eng.width - inset), CAM_DIR_HEADS)
    const unitsPerPixel = 2 * goal.dist * Math.tan(THREE.MathUtils.degToRad(eng.camera.fov) / 2) / eng.height
    goal.target.addScaledVector(new THREE.Vector3().crossVectors(goal.dir, new THREE.Vector3(0, 1, 0)).normalize(), inset * unitsPerPixel / 2)
    eng.goal = goal
  }

  const prevFilter = useRef(stageFilter)
  useEffect(() => {
    if (mode !== 'explore' || stageFilter === prevFilter.current) return
    prevFilter.current = stageFilter
    const eng = engineRef.current
    const c = eng?.content
    if (!eng || !c) return
    eng.userOverrideUntil = 0
    if (stageFilter === 'all') {
      eng.goal = frameGoal(eng, c.atlas.bounds, 1.04)
      return
    }
    const wantStream = stageFilter === 'projector' ? 'proj' : stageFilter
    const box = new THREE.Box3()
    const tmp = new THREE.Box3()
    for (const blk of c.atlas.blocks) {
      if (blk.stream === wantStream) box.union(blockBox(blk, tmp))
    }
    if (!box.isEmpty()) eng.goal = frameGoal(eng, box, 1.08, CAM_DIR)
  }, [stageFilter, mode])

  const lastFocusKey = useRef('')
  useEffect(() => {
    if (!followCamera) return
    const key = `${activeStage?.id ?? ''}:${stageIdx}:${atlas.blocks.length}:${effectiveSelectedHead ?? 'all'}:${effectiveKvGroupFilter ?? 'all'}`
    if (key === lastFocusKey.current) return
    lastFocusKey.current = key
    focusStage(false)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [followCamera, activeStage, stageIdx, atlas, effectiveSelectedHead, effectiveKvGroupFilter])

  const prevFocusTrigger = useRef(focusTrigger)
  useEffect(() => {
    if (focusTrigger === prevFocusTrigger.current) return
    prevFocusTrigger.current = focusTrigger
    focusStage(true)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [focusTrigger])

  const prevReset = useRef(resetTrigger)
  useEffect(() => {
    if (resetTrigger === prevReset.current) return
    prevReset.current = resetTrigger
    const eng = engineRef.current
    if (!eng?.content) return
    eng.userOverrideUntil = 0
    eng.goal = frameGoal(eng, eng.content.atlas.bounds, 1.04)
  }, [resetTrigger])

  /* -------------------------------- Narration -------------------------------- */
  const narration = useMemo(
    () =>
      activeStage
        ? (narrateStageOverride
            ? narrateStageOverride(activeStage, {
                tokens: tokens.map(t => t.text),
                grid: visionGrid ?? null,
                layer: selectedLayer,
                visionLayer: selectedVisionLayer,
                seqLen: atlas.columnLabels.length,
              })
            : narrateStage(activeStage, {
                spec,
                tokens: tokens.map(t => t.text),
                grid: visionGrid ?? null,
                layer: selectedLayer,
                visionLayer: selectedVisionLayer,
                seqLen: atlas.columnLabels.length,
              }))
        : null,
    [narrateStageOverride, activeStage, spec, tokens, visionGrid, selectedLayer, selectedVisionLayer, atlas],
  )

  if (webglUnavailable) {
    return (
      <div
        className="scene3d-fallback"
        role="status"
        style={{
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          justifyContent: 'center',
          height: '100%',
          minHeight: 320,
          padding: 32,
          background: 'var(--bg-app, #f7f5f0)',
          color: 'var(--text-main, #14161a)',
          borderRadius: 8,
          textAlign: 'center',
        }}
      >
        <h3 style={{ margin: '0 0 8px', fontSize: 16 }}>WebGL2 3D Context Unavailable</h3>
        <p style={{ margin: 0, maxWidth: 460, fontSize: 13, color: 'var(--text-muted, #434a58)' }}>
          This browser or headless environment does not expose a WebGL/WebGL2 context. Switch to 2D mode or use Export 3D SVG to inspect the architecture.
        </p>
      </div>
    )
  }

  const total = Math.max(1, flowTimeline.length)
  return (
    <div className="scene3d-root" style={{ position: 'relative', width: '100%', height: '100%', minHeight: 320, overflow: 'hidden', background: 'var(--bg-app)' }}>
      <div ref={containerRef} className="scene3d-webgl-mount" style={{ width: '100%', height: '100%' }} />

      <div ref={captionElRef} className="scene3d-caption" aria-hidden="true" style={{ opacity: 0 }}>
        {activeStage && (
          <>
            <strong>{activeStage.title}</strong>
            <code>{activeStage.formula}</code>
          </>
        )}
        <div ref={readoutElRef} className="scene3d-readout" style={{ display: 'none' }} />
      </div>

      {mode === 'tour' && activeStage && narration && guideOpen && (
        <aside className={`scene3d-stage-hud scene3d-guide${guideExpanded ? ' is-sheet-expanded' : ''}`} aria-label="Step-by-step explanation">
          <button
            type="button"
            className="sg-sheet-handle"
            aria-label={guideExpanded ? 'Collapse explanation sheet' : 'Expand explanation sheet'}
            aria-expanded={guideExpanded}
            onClick={() => setGuideExpanded(v => !v)}
          >
            <span className="sg-handle-bar" aria-hidden="true" />
          </button>
          <div className="sg-top">
            <span className="sg-chapter">{narration.chapter}</span>
            <span className="sg-count">
              Step {stageIdx + 1} / {total}
            </span>
            <button
              type="button"
              className="sg-hide sg-expand-btn"
              onClick={() => setGuideExpanded(v => !v)}
              aria-label={guideExpanded ? 'Show compact explanation' : 'Expand explanation'}
            >
              {guideExpanded ? 'Less' : 'More'}
            </button>
            <button type="button" className="sg-hide" onClick={() => { setGuideExpanded(false); setGuideOpen(false) }} aria-label="Hide explanation panel">
              Hide
            </button>
          </div>
          <div className="sg-progress" aria-hidden="true">
            {total <= 48 ? (
              flowTimeline.map((s, i) => (
                <span key={`${s.id}-${i}`} className={i < stageIdx ? 'is-done' : i === stageIdx ? 'is-active' : ''} />
              ))
            ) : (
              <span className="is-active" style={{ flex: `0 0 ${((stageIdx + 1) / total) * 100}%` }} />
            )}
          </div>
          <div className="sg-scroll">
            <div className="sg-kicker">{activeStage.title}</div>
            <h3 className="sg-headline">{narration.headline}</h3>
            {narration.body.map((p, i) => (
              <p key={i} className="sg-p">
                {p}
              </p>
            ))}
            {narration.analogy && <div className="sg-analogy">{narration.analogy}</div>}
            {narration.legend.length > 0 && (
              <div className="sg-section">
                <div className="sg-label">In the 3D view</div>
                {narration.legend.map((l, i) => (
                  <div key={i} className="sg-legend-row">
                    <i style={{ background: ATLAS_COLORS[l.role].base }} />
                    <span>{l.text}</span>
                  </div>
                ))}
              </div>
            )}
            <div className="sg-section">
              <div className="sg-label">The math</div>
              <code className="sg-formula">{activeStage.formula}</code>
              <div className="sg-shape">
                output shape <b>{activeStage.tensorShape}</b>
              </div>
            </div>
            {(activeStage.id === 'input_tokens' || activeStage.id === 'tokenizer' || activeStage.id === 'embed_tokens') && (
              <div className="sg-section">
                <div className="sg-label">Tokens</div>
                <div className="sg-tokens">
                  {tokens.map((t, i) => (
                    <span key={i} className="sg-token">
                      <b>{t.text.replace(/\s/g, '\u00b7') || '\u2205'}</b>
                      <small>{t.tokenId}</small>
                    </span>
                  ))}
                </div>
              </div>
            )}
            {activeStage.attentionMatrix && (
              <div className="sg-section">
                <div className="sg-label">Attention pattern (one head, illustrative)</div>
                <AttentionHeatmap matrix={activeStage.attentionMatrix} />
              </div>
            )}
            {activeStage.moeRouting && (
              <div className="sg-section">
                <div className="sg-label">Router choice for the last token (illustrative)</div>
                {activeStage.moeRouting.activeExperts.map((e, i) => (
                  <div key={e} className="sg-bar">
                    <span>Expert {e}</span>
                    <div>
                      <i style={{ width: `${Math.round((activeStage.moeRouting!.gateWeights[i] ?? 0) * 100)}%`, background: ATLAS_COLORS.weight.base }} />
                    </div>
                    <em>{((activeStage.moeRouting!.gateWeights[i] ?? 0) * 100).toFixed(0)}%</em>
                  </div>
                ))}
              </div>
            )}
            {activeStage.topPredictions && activeStage.topPredictions.length > 0 && (
              <div className="sg-section">
                <div className="sg-label">Top predictions (illustrative)</div>
                {activeStage.topPredictions.slice(0, 5).map((p, i) => (
                  <div key={`${p.label}-${i}`} className="sg-bar">
                    <span>{p.label}</span>
                    <div>
                      <i style={{ width: `${Math.round(p.prob * 100)}%`, background: i === 0 ? '#1d5bd6' : '#475569' }} />
                    </div>
                    <em>{(p.prob * 100).toFixed(1)}%</em>
                  </div>
                ))}
              </div>
            )}
          </div>
          <div className="sg-foot">
            <div className="sg-keys">
              {(['weight', 'act', 'agg', 'vision', 'adapter'] as AtlasRole[]).filter(r => atlas.blocks.some(b => b.role === r)).map(r => (
                <span key={r}>
                  <i style={{ background: ATLAS_COLORS[r].base }} />
                  {ATLAS_COLORS[r].label}
                </span>
              ))}
              <span>
                <i className="sg-orange" /> every 256 cells
              </span>
            </div>
            Play or step with the controls above. Hover a tensor to see what feeds a cell; click it to jump to that step. Cell dots are illustrative values.
          </div>
        </aside>
      )}
      {mode === 'tour' && activeStage && !guideOpen && (
        <button type="button" className="scene3d-stage-hud sg-show" onClick={() => setGuideOpen(true)}>
          Explain step {stageIdx + 1}: {activeStage.title}
        </button>
      )}

      {activeHeadScope && (
        <div className={`scene3d-head-filter is-${mode}`} role="region" aria-label="Attention head and GQA group filter">
          <span className="shf-tag">
            {activeHeadScope.stream === 'vision' ? `Vision L${activeHeadScope.layer}` : activeHeadScope.prefix.startsWith('eL') ? `Enc L${activeHeadScope.layer}` : `Layer ${activeHeadScope.layer}`}
            {activeHeadScope.kvHeads < activeHeadScope.totalHeads
              ? ` · GQA ${activeHeadScope.groupSize}:1`
              : activeHeadScope.isMla
                ? ' · MLA'
                : ' · MHA'}
          </span>
          <label className="shf-control">
            <span className="shf-lbl">Head</span>
            <select
              className="shf-select"
              aria-label="Isolate attention head"
              value={effectiveSelectedHead != null ? String(effectiveSelectedHead) : 'all'}
              onChange={e => {
                const raw = e.target.value
                if (raw === 'all') {
                  applyHeadSelection(null, effectiveKvGroupFilter, activeHeadScope.prefix)
                } else {
                  const h = Number(raw)
                  const g =
                    activeHeadScope.kvHeads < activeHeadScope.totalHeads
                      ? Math.floor(h / Math.max(1, activeHeadScope.groupSize))
                      : null
                  applyHeadSelection(h, g, activeHeadScope.prefix)
                }
              }}
            >
              <option value="all">All heads (0-{activeHeadScope.totalHeads - 1})</option>
              {Array.from({ length: activeHeadScope.totalHeads }, (_, h) => {
                const g =
                  activeHeadScope.kvHeads < activeHeadScope.totalHeads
                    ? Math.floor(h / Math.max(1, activeHeadScope.groupSize))
                    : null
                return (
                  <option key={h} value={String(h)}>
                    {g != null ? `Head ${h} (KV Group ${g})` : `Head ${h}`}
                  </option>
                )
              })}
            </select>
          </label>
          {activeHeadScope.kvHeads < activeHeadScope.totalHeads && (
            <label className="shf-control">
              <span className="shf-lbl">KV Group</span>
              <select
                className="shf-select"
                aria-label="Filter GQA KV group"
                value={effectiveKvGroupFilter != null ? String(effectiveKvGroupFilter) : 'all'}
                onChange={e => {
                  const raw = e.target.value
                  if (raw === 'all') {
                    applyHeadSelection(null, null, activeHeadScope.prefix)
                  } else {
                    const g = Number(raw)
                    applyHeadSelection(null, g, activeHeadScope.prefix)
                  }
                }}
              >
                <option value="all">All KV groups ({activeHeadScope.kvHeads})</option>
                {Array.from({ length: activeHeadScope.kvHeads }, (_, g) => {
                  const start = g * activeHeadScope.groupSize
                  const end = Math.min(activeHeadScope.totalHeads - 1, (g + 1) * activeHeadScope.groupSize - 1)
                  return (
                    <option key={g} value={String(g)}>
                      Group {g} (K_{g}, V_{g} · H{start}-{end})
                    </option>
                  )
                })}
              </select>
            </label>
          )}
          {isolation.active && (
            <button
              type="button"
              className="shf-reset"
              onClick={() => applyHeadSelection(null, null, null)}
              title="Show all Z-fanned attention heads"
            >
              All
            </button>
          )}
        </div>
      )}

      {mode === 'explore' && (
        <div className="scene3d-explore-bar">
          {onStartTour && (
            <button type="button" className="scene3d-start-tour" onClick={onStartTour}>
              <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
                <path d="M3 1.8v8.4L10 6z" fill="currentColor" />
              </svg>
              Watch Live Explanation
            </button>
          )}
          <nav ref={navRef} className="atlas-nav" aria-label="3D camera shortcuts">
            <button type="button" onClick={() => frameSection()}>
              <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
                <path d="M2 6V2h4m4 0h4v4m0 4v4h-4m-4 0H2v-4" />
              </svg>
              Fit model
            </button>
            {atlas.sections.map((section, i) => (
              <button key={section.id} type="button" onClick={() => frameSection(section.blockIds)} title={section.subtitle}>
                <span>{String(i + 1).padStart(2, '0')}</span>{section.title}
              </button>
            ))}
          </nav>
          <div className="atlas-depth" role="group" aria-label="Tensor spacing">
            {(['compact', 'standard', 'expanded'] as const).map((choice, i) => (
              <button type="button" key={choice} aria-pressed={depth === choice} onClick={() => onDepthChange?.(choice)}>
                <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true">
                  {[-1, 0, 1].map(k => (
                    <path key={k} d="M2 9l7-3 7 3-7 3z" transform={`translate(0 ${k * (2 + i * 1.5)})`}
                      fill="currentColor" fillOpacity={0.25 + (k + 1) * 0.28} />
                  ))}
                </svg>
                {['Compact', 'Standard', 'Spread'][i]}
              </button>
            ))}
          </div>
          <span className="scene3d-explore-hint">Drag to orbit · Shift + drag to pan · Scroll to zoom</span>
        </div>
      )}

      {!(mode === 'tour' && activeStage && guideOpen) && <div className="scene3d-legend sg-legend" aria-label="Color legend">
        {(['weight', 'act', 'agg', 'vision', 'adapter'] as AtlasRole[]).filter(r => atlas.blocks.some(b => b.role === r)).map(r => (
          <span key={r}>
            <i style={{ background: ATLAS_COLORS[r].base }} />
            {ATLAS_COLORS[r].label}
          </span>
        ))}
        <span className="sg-legend-note">
          <i className="sg-orange" /> every 256 cells
        </span>
        <span className="sg-legend-note">cell dots: illustrative values</span>
      </div>}

      {contextLost && (
        <div
          className="scene3d-context-lost"
          role="alert"
          style={{
            position: 'absolute',
            inset: 0,
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            padding: 24,
            background: 'var(--bg-surface)',
            color: 'var(--text-main, #14161a)',
            textAlign: 'center',
            zIndex: 40,
          }}
        >
          <strong style={{ fontSize: 15, marginBottom: 6 }}>WebGL Context Interrupted</strong>
          <span style={{ fontSize: 12.5, color: 'var(--text-muted, #434a58)', maxWidth: 420 }}>
            The GPU context was temporarily lost. Waiting for automatic restoration, or switch to 2D view.
          </span>
        </div>
      )}

      {hover && (
        <div className="scene3d-tooltip" style={{ left: hover.x, top: hover.y }}>
          <div className="st-head">
            <i style={{ background: ATLAS_COLORS[hover.role].base }} />
            <strong>{hover.name}</strong>
          </div>
          {hover.headMeta && <div className="st-headmeta">{hover.headMeta}</div>}
          <div className="st-shape">{hover.shape}</div>
          {hover.cell && <div className="st-cell">{hover.cell}</div>}
          <div className="st-desc">{hover.desc}</div>
        </div>
      )}

      <style>{`
        .scene3d-root { container-type: inline-size; }
        .scene3d-explore-bar { position: absolute; inset: 16px; z-index: 8; pointer-events: none; }
        .atlas-nav { pointer-events: auto; width: max-content; max-height: 65%; overflow: auto; padding: 5px; background: var(--bg-surface); border: 1px solid var(--border-subtle); border-radius: 13px; box-shadow: var(--shadow-md); }
        .atlas-nav button { display: flex; gap: 10px; align-items: center; background: transparent; color: var(--text-main); font-family: inherit; font-size: 12px; font-weight: 600; width: 100%; padding: 9px 11px; border: none; border-radius: 7px; cursor: pointer; }
        .atlas-nav button:first-child { color: var(--ui-primary-ink); background: var(--ui-primary-soft); margin-bottom: 3px; }
        .atlas-nav button:hover, .atlas-nav button:focus-visible { background: var(--bg-app); color: var(--ui-primary-ink); }
        .atlas-nav button span { color: var(--text-muted); font: 500 11px ui-monospace, monospace; width: 16px; }
        .atlas-depth { display: flex; width: max-content; gap: 3px; pointer-events: auto; position: absolute; left: 0; bottom: 46px; padding: 4px; border-radius: 11px; background: var(--bg-surface); border: 1px solid var(--border-subtle); box-shadow: var(--shadow-sm); }
        .atlas-depth button { display: flex; gap: 5px; align-items: center; padding: 6px 9px; background: transparent; color: var(--text-muted); border: 0; border-radius: 7px; cursor: pointer; font: 600 12px system-ui; }
        .atlas-depth button:hover { background: var(--bg-app); }
        .atlas-depth button[aria-pressed=true] { background: var(--accent-primary); color: var(--on-primary); }
        .sg-sheet-handle, .sg-expand-btn { display: none; }
        .scene3d-start-tour {
          pointer-events: auto; display: inline-flex; align-items: center; gap: 9px; height: 42px; padding: 0 20px; border: 0; border-radius: 999px; cursor: pointer;
          background: var(--ui-primary); color: var(--ui-on-primary); font-size: 13px; font-weight: 500; letter-spacing: 0;
          box-shadow: none; transition: transform 120ms cubic-bezier(0.22, 1, 0.36, 1), background-color 150ms cubic-bezier(0.22, 1, 0.36, 1);
        }
        .scene3d-start-tour:hover { transform: none; background: var(--ui-primary-hover); }
        .scene3d-start-tour:active { transform: scale(.98); }
        .scene3d-explore-hint { position: absolute; left: 0; bottom: 0; font-size: 11px; font-weight: 500; color: var(--text-muted); background: var(--bg-surface); border: 1px solid var(--border-strong); padding: 6px 12px; border-radius: 8px; }
        .scene3d-caption {
          position: absolute; left: 0; top: 0; z-index: 6; pointer-events: none; max-width: 420px;
          display: flex; flex-direction: column; gap: 4px; align-items: flex-start;
          transition: opacity 0.25s ease;
        }
        .scene3d-caption strong {
          background: var(--ui-primary); color: var(--ui-on-primary); font-size: 13px; font-weight: 500; padding: 6px 10px; border-radius: 6px;
          box-shadow: var(--shadow-sm); white-space: nowrap; max-width: 420px; overflow: hidden; text-overflow: ellipsis;
        }
        .scene3d-caption code {
          background: var(--tensor-act-tint); color: var(--tensor-act-ink); border: 1px solid var(--border-strong); font: 500 12px var(--font-mono);
          padding: 4px 8px; border-radius: 6px; max-width: 420px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
        }
        .scene3d-readout {
          background: var(--tensor-agg-tint); color: var(--tensor-agg-ink); border: 1px solid var(--border-strong); font: 500 11.5px var(--font-mono);
          padding: 4px 8px; border-radius: 6px; max-width: 420px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
        }
        .scene3d-guide {
          position: absolute; top: 12px; left: 12px; bottom: 12px; width: ${GUIDE_W}px;
          display: flex; flex-direction: column; z-index: 10;
          background: var(--bg-surface); border: 1px solid var(--border-strong); border-radius: 14px;
          box-shadow: var(--shadow-md);
          color: var(--text-main); font-size: 13px; overflow: hidden;
        }
        .sg-top { display: flex; align-items: center; gap: 8px; padding: 12px 14px 8px; }
        .sg-chapter { font-size: 11px; font-weight: 500; letter-spacing: 0.01em; color: var(--ui-primary-ink); background: var(--ui-primary-soft); padding: 4px 8px; border-radius: 6px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 170px; }
        .sg-count { font: 500 11px var(--font-mono); color: var(--text-subtle); margin-left: auto; white-space: nowrap; }
        .sg-hide { border: 1px solid var(--border-subtle); background: var(--bg-app); border-radius: 6px; font-size: 11px; font-weight: 500; color: var(--text-muted); padding: 4px 8px; cursor: pointer; }
        .sg-hide:hover { background: var(--bg-surface-subtle); }
        .sg-progress { display: flex; gap: 2px; padding: 0 14px 10px; }
        .sg-progress span { flex: 1; height: 4px; border-radius: 2px; background: var(--border-subtle); transition: background 0.25s ease; }
        .sg-progress span.is-done { background: var(--ui-primary-border); }
        .sg-progress span.is-active { background: var(--ui-primary); }
        .sg-scroll { flex: 1; overflow-y: auto; padding: 4px 16px 12px; }
        .sg-kicker { font-size: 12px; font-weight: 500; color: var(--text-subtle); margin-bottom: 2px; }
        .sg-headline { margin: 0 0 8px; font-family: var(--font-display); font-size: 19px; line-height: 1.2; font-weight: 500; color: var(--text-main); letter-spacing: -0.015em; }
        .sg-p { margin: 0 0 8px; line-height: 1.55; color: var(--text-muted); font-size: 13px; }
        .sg-analogy { margin: 4px 0 10px; padding: 8px 10px; border-left: 3px solid var(--tensor-agg); background: var(--tensor-agg-tint); color: var(--tensor-agg-ink); border-radius: 6px; font-size: 12.5px; line-height: 1.45; }
        .sg-section { margin-top: 12px; padding-top: 12px; border-top: 1px solid var(--border-subtle); }
        .sg-label { font-size: 11px; font-weight: 500; letter-spacing: 0.01em; color: var(--text-subtle); margin-bottom: 6px; }
        .sg-legend-row { display: flex; gap: 8px; align-items: flex-start; margin: 6px 0; line-height: 1.4; color: var(--text-muted); font-size: 12.5px; }
        .sg-legend-row i { flex: 0 0 11px; height: 11px; border-radius: 3px; margin-top: 3px; box-shadow: inset 0 0 0 1px rgba(0,0,0,0.12); }
        .sg-formula { display: block; font: 500 12px var(--font-mono); color: var(--tensor-act-ink); background: var(--tensor-act-tint); border: 1px solid var(--border-subtle); padding: 8px 10px; border-radius: 6px; white-space: pre-wrap; word-break: break-word; }
        .sg-shape { margin-top: 6px; font-size: 12px; color: var(--text-subtle); }
        .sg-shape b { font-family: var(--font-mono); font-weight: 500; color: var(--text-main); }
        .sg-tokens { display: flex; flex-wrap: wrap; gap: 6px; }
        .sg-token { display: inline-flex; flex-direction: column; align-items: center; border: 1px solid var(--border-strong); border-radius: 6px; padding: 4px 8px; background: var(--bg-app); }
        .sg-token b { font-size: 13px; font-weight: 500; }
        .sg-token small { font: 500 10px var(--font-mono); color: var(--ui-primary-ink); }
        .sg-bar { display: grid; grid-template-columns: 82px 1fr 46px; gap: 8px; align-items: center; margin: 4px 0; font-size: 12px; }
        .sg-bar span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-weight: 500; }
        .sg-bar div { height: 8px; background: var(--bg-surface-subtle); border-radius: 4px; overflow: hidden; }
        .sg-bar div i { display: block; height: 100%; border-radius: 4px; }
        .sg-bar em { font: normal 500 11px var(--font-mono); color: var(--text-muted); text-align: right; }
        .sg-foot { padding: 8px 14px; border-top: 1px solid var(--border-subtle); font-size: 11.5px; color: var(--text-subtle); background: var(--bg-app); line-height: 1.4; }
        .sg-keys { display: flex; flex-wrap: wrap; gap: 4px 10px; margin-bottom: 6px; font-size: 11px; font-weight: 500; color: var(--text-muted); }
        .sg-keys span { display: inline-flex; align-items: center; gap: 4px; }
        .sg-keys i { width: 9px; height: 9px; border-radius: 2px; display: inline-block; }
        .sg-keys .sg-orange { width: 12px; height: 3px; border-radius: 1px; background: #b45309; }
        .sg-show { position: absolute; top: 12px; left: 12px; z-index: 10; border: 1px solid var(--border-strong); background: var(--bg-surface); border-radius: 8px; padding: 6px 12px; font-size: 12px; font-weight: 500; color: var(--text-main); cursor: pointer; box-shadow: var(--shadow-sm); max-width: 60%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        .sg-legend { position: absolute; right: 12px; bottom: 12px; z-index: 8; display: flex; flex-wrap: wrap; justify-content: flex-end; gap: 6px 12px; max-width: 560px; padding: 8px 12px; border-radius: 8px; background: var(--bg-surface); border: 1px solid var(--border-strong); box-shadow: var(--shadow-sm); font-size: 11px; font-weight: 500; color: var(--text-muted); pointer-events: none; }
        .sg-legend span { display: inline-flex; align-items: center; gap: 6px; }
        .sg-legend i { width: 10px; height: 10px; border-radius: 3px; display: inline-block; }
        .sg-legend .sg-orange { width: 14px; height: 3px; border-radius: 1px; background: #b45309; }
        .sg-legend-note { color: var(--text-subtle); font-weight: 400; }
        .scene3d-tooltip { position: absolute; width: 300px; padding: 12px; border-radius: 10px; background: var(--bg-surface); border: 1px solid var(--border-strong); box-shadow: var(--shadow-md); color: var(--text-main); pointer-events: none; font-size: 12px; z-index: 30; }
        .st-head { display: flex; align-items: center; gap: 8px; margin-bottom: 4px; }
        .st-head i { width: 10px; height: 10px; border-radius: 3px; }
        .st-head strong { font-size: 13px; font-weight: 500; }
        .st-headmeta { font: 500 10.5px var(--font-mono); color: var(--tensor-vision-ink); background: var(--tensor-vision-tint); border: 1px solid var(--border-subtle); border-radius: 4px; padding: 2px 6px; margin-bottom: 4px; display: inline-block; }
        .st-shape { font: 500 11.5px var(--font-mono); color: var(--tensor-act-ink); margin-bottom: 4px; }
        .st-cell { font: 500 11px var(--font-mono); color: var(--tensor-agg-ink); margin-bottom: 4px; }
        .st-desc { color: var(--text-muted); line-height: 1.45; }
        .scene3d-head-filter {
          position: absolute; top: 12px; right: 12px; z-index: 12;
          display: flex; flex-wrap: wrap; align-items: center; gap: 8px; max-width: calc(100% - 28px);
          padding: 6px 10px; border-radius: 10px;
          background: var(--bg-surface);
          border: 1px solid var(--border-strong);
          box-shadow: var(--shadow-sm);
          font-size: 12px; color: var(--text-main);
        }
        .scene3d-head-filter.is-explore {
          top: 64px;
          right: 16px;
        }
        .shf-tag {
          font: 500 11px var(--font-mono);
          color: var(--ui-primary-ink); background: var(--ui-primary-soft);
          border: 1px solid var(--ui-primary-border);
          padding: 2px 8px; border-radius: 6px; white-space: nowrap;
        }
        .shf-control { display: inline-flex; align-items: center; gap: 6px; }
        .shf-lbl { font-size: 11px; font-weight: 500; letter-spacing: 0; color: var(--text-subtle); }
        .shf-select {
          height: 28px; padding: 0 8px; border-radius: 6px; font: 500 12px var(--font-sans);
          border: 1px solid var(--border-strong);
          background: var(--bg-app); color: var(--text-main);
          cursor: pointer;
        }
        .shf-reset {
          height: 28px; padding: 0 10px; border-radius: 6px; border: 1px solid var(--border-strong);
          background: var(--bg-surface-subtle); color: var(--text-main);
          font: 500 11.5px var(--font-sans); cursor: pointer;
        }
        .shf-reset:hover { border-color: var(--ui-primary); color: var(--ui-primary-ink); }
        @container (max-width: 950px) { .scene3d-explore-hint { display: none; } }
        @container (max-width: 820px) {
          .scene3d-explore-bar { inset: 8px; }
          .atlas-nav { display: flex; position: absolute; top: 0; left: 0; right: 0; bottom: auto; width: auto; max-width: 100%; max-height: none; overflow-x: auto; scrollbar-width: none; white-space: nowrap; border-radius: 10px; padding: 3px; gap: 2px; }
          .atlas-nav::-webkit-scrollbar { display: none; }
          .atlas-nav button { width: auto; padding: 6px 9px; font-size: 11.5px; margin-bottom: 0; flex-shrink: 0; }
          .atlas-nav button:first-child { margin-bottom: 0; }
          .atlas-depth { top: 44px; left: 0; bottom: auto; padding: 3px; border-radius: 9px; }
          .atlas-depth button { padding: 5px 8px; font-size: 11px; }
          .atlas-depth svg { width: 14px; height: 14px; }
          .scene3d-explore-hint, .scene3d-explore-bar + .sg-legend { display: none; }
          .scene3d-head-filter.is-explore { top: 84px; right: 8px; left: 8px; width: fit-content; max-width: calc(100% - 16px); padding: 4px 7px; gap: 6px; }
        }
        @container (max-width: 760px) {
          .scene3d-head-filter.is-tour {
            top: 8px; left: 8px; right: 8px; width: fit-content; max-width: calc(100% - 16px);
            padding: 4px 8px; gap: 6px; z-index: 11;
          }
          .scene3d-head-filter.is-tour .shf-lbl { display: none; }
          .scene3d-head-filter.is-tour .shf-select { height: 26px; font-size: 11px; padding: 0 5px; max-width: 132px; }
          .scene3d-guide {
            top: auto; left: 8px; right: 8px; bottom: 8px; width: auto;
            height: min(35%, 240px); min-height: 148px; max-height: 76%;
            border-radius: 16px; z-index: 14;
            transition: height 220ms cubic-bezier(0.22, 1, 0.36, 1);
          }
          .scene3d-guide.is-sheet-expanded {
            height: min(68%, 540px);
          }
          .sg-sheet-handle {
            display: flex; align-items: center; justify-content: center;
            width: 100%; height: 20px; border: 0; background: transparent;
            cursor: pointer; flex-shrink: 0; padding: 0;
          }
          .sg-handle-bar {
            width: 36px; height: 4px; border-radius: 999px;
            background: var(--border-strong);
          }
          .sg-expand-btn { display: inline-flex; }
          .sg-top { padding: 2px 12px 6px; gap: 6px; }
          .sg-progress { padding: 0 12px 6px; }
          .sg-scroll { padding: 2px 12px 12px; }
          .sg-headline { font-size: 16px; margin-bottom: 4px; }
          .sg-p { font-size: 12.5px; line-height: 1.45; margin-bottom: 6px; }
          .sg-foot { display: none; }
          .sg-show {
            top: auto; bottom: 10px; left: 10px; max-width: calc(100% - 20px);
            padding: 8px 14px; border-radius: 999px; z-index: 14;
          }
          .scene3d-caption { max-width: calc(100% - 20px); transform-origin: top left; }
          .scene3d-caption strong { font-size: 11.5px; padding: 4px 8px; max-width: calc(100vw - 40px); }
          .scene3d-caption code, .scene3d-readout { font-size: 10.5px; padding: 3px 6px; max-width: calc(100vw - 40px); }
          .scene3d-tooltip { width: min(260px, calc(100% - 20px)); font-size: 11.5px; padding: 9px; }
        }
        @container (max-width: 420px) {
          .atlas-depth svg { display: none; }
          .atlas-depth button { padding: 5px 8px; }
        }
        @media (max-width: 960px) and (max-height: 500px) and (orientation: landscape) {
          .scene3d-guide { width: min(300px, 44%); top: 6px; left: 6px; bottom: 6px; border-radius: 12px; }
          .sg-foot { display: none; }
          .sg-headline { font-size: 15px; }
          .sg-p { font-size: 12px; line-height: 1.4; }
        }
        @media (max-width: 900px) { .sg-legend { display: none; } }
      `}</style>
    </div>
  )
}

function AttentionHeatmap({ matrix }: { matrix: NonNullable<FlowStage['attentionMatrix']> }) {
  const n = Math.min(10, matrix.size, matrix.weights.length)
  const cell = n > 0 ? Math.floor(200 / n) : 20
  const labelW = 64
  const rows = (matrix.rowLabels ?? []).slice(0, n)
  const cols = (matrix.colLabels ?? []).slice(0, n)
  const max = Math.max(1e-6, ...matrix.weights.slice(0, n).flatMap(r => r.slice(0, n)))
  return (
    <svg width={labelW + n * cell + 2} height={n * cell + 40} role="img" aria-label="Attention weights heatmap" style={{ display: 'block' }}>
      {cols.map((c, j) => (
        <text key={`c${j}`} x={labelW + j * cell + cell / 2} y={12} fontSize={9.5} textAnchor="middle" fill="var(--text-subtle, #5e6574)">
          {c.trim().slice(0, 5)}
        </text>
      ))}
      {Array.from({ length: n }, (_, i) => (
        <g key={i}>
          <text x={labelW - 5} y={20 + i * cell + cell / 2 + 3} fontSize={10} textAnchor="end" fill="var(--text-muted, #434a58)" fontWeight={600}>
            {(rows[i] ?? `t${i}`).trim().slice(0, 8)}
          </text>
          {Array.from({ length: n }, (_, j) => {
            const w = matrix.weights[i]?.[j] ?? 0
            const masked =
              matrix.mask === 'causal'
                ? j > i
                : matrix.mask === 'sliding_window'
                  ? j > i || i - j >= 3
                  : matrix.mask === 'windowed'
                    ? Math.floor(i / 3) !== Math.floor(j / 3)
                    : matrix.mask === 'prefix_bidirectional'
                      ? i >= 2 && j > i
                      : false
            const t = Math.sqrt(w / max)
            return (
              <rect
                key={j}
                x={labelW + j * cell}
                y={20 + i * cell}
                width={cell - 1.5}
                height={cell - 1.5}
                rx={2}
                fill={masked ? 'var(--bg-surface-subtle, #efece5)' : `rgba(207, 151, 60, ${0.18 + 0.82 * t})`}
                stroke={masked ? 'var(--border-subtle, #dcd7cc)' : 'none'}
              >
                <title>{`${(rows[i] ?? `t${i}`).trim()} -> ${(cols[j] ?? `t${j}`).trim()}: ${masked ? 'masked' : w.toFixed(3)}`}</title>
              </rect>
            )
          })}
        </g>
      ))}
    </svg>
  )
}

export default Scene3DCanvas
