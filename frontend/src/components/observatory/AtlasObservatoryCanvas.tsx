import { useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js'
import { parseConfig, type ArchSpec } from '../../engine/spec'
import {
  buildFlowTimeline,
  buildVisionPatches,
  DEFAULT_FLOW_PROMPT,
  tokenizePrompt,
  type FlowStage,
} from '../../engine/semantic/flowSimulation'
import { buildModelAtlas } from '../../visualization/diagram/atlas/buildAtlas'
import { MASK, type AtlasArrow, type AtlasBlock, type AtlasConduit, type AtlasLayout, type AtlasStream, type AtlasText } from '../../visualization/diagram/atlas/core'
import { resolveFlowAnimator, type AnimatorBlockHandle } from '../../visualization/diagram/atlas/animators'
import { registerAtlasBuilder } from '../../modular/archetypes/llm/shared'
import { OBSERVATORY_STAGE_PALETTE, TENSOR_ROLES } from '../../styles/tokens'
import { createLaserSliceMaterial, createStudioDomeMaterial } from './observatoryShaders'
import {
  bakeShowcaseLight,
  createShowcaseArrowMesh,
  createShowcaseBackdrop,
  createShowcaseDimCallout,
  createShowcaseImageTexture,
  createShowcasePredictionsCanvasTexture,
  createShowcaseTagPlane,
  createShowcaseTensorMaterial,
  createShowcaseTextPlane,
  createShowcaseTokenRowTexture,
  getShowcaseRolePalette,
  paintPredictionsCanvas,
  SHOWCASE_DARK_BG,
  SHOWCASE_LIGHT_BG,
  showcaseFrontPoint,
  showcaseGeometryCache,
  ShowcaseResources,
} from './showcaseShader'
import { computeAct4RowPercents, computeSoftmaxLogits, MATRIX_TOKENS, type ObservatoryControlState } from './observatoryData'
import qwen3Cfg from '../../visualization/diagram/atlas/__fixtures__/Qwen_Qwen3-0.6B.json'
import deepseekCfg from '../../visualization/diagram/atlas/__fixtures__/deepseek-ai_DeepSeek-V2-Lite.json'
import vitCfg from '../../visualization/diagram/atlas/__fixtures__/google_vit-base-patch16-224.json'
import qwen25vlCfg from '../../visualization/diagram/atlas/__fixtures__/Qwen_Qwen2.5-VL-7B-Instruct.json'

registerAtlasBuilder(buildModelAtlas)

export interface AtlasObservatoryCanvasProps {
  /** Ref holding live scroll progress ∈ [0, 1]. ALL animations are pure functions of scroll progress! */
  progressRef: React.MutableRefObject<number>
  state: ObservatoryControlState
}

type ShowcaseModelKey = 'qwen3' | 'deepseek' | 'vit' | 'qwen25vl'

const MODEL_FIXTURES: Record<ShowcaseModelKey, { id: string; cfg: Record<string, unknown> }> = {
  qwen3: { id: 'Qwen/Qwen3-0.6B', cfg: qwen3Cfg as Record<string, unknown> },
  deepseek: { id: 'deepseek-ai/DeepSeek-V2-Lite', cfg: deepseekCfg as Record<string, unknown> },
  vit: { id: 'google/vit-base-patch16-224', cfg: vitCfg as Record<string, unknown> },
  qwen25vl: { id: 'Qwen/Qwen2.5-VL-7B-Instruct', cfg: qwen25vlCfg as Record<string, unknown> },
}

// Slightly dramatic 3/4 optical bench camera angles (larger model presence!)
const SKY_COUNT = 36
const CAM_HERO = new THREE.Vector3(-0.42, 0.20, 0.88).normalize()
const CAM_HEADS = new THREE.Vector3(-0.62, 0.26, 0.74).normalize()
const CAM_FACE = new THREE.Vector3(-0.16, 0.14, 0.98).normalize()
const CAM_WIDE = new THREE.Vector3(-0.34, 0.22, 0.91).normalize()
const CAM_LOW = new THREE.Vector3(-0.28, 0.10, 0.95).normalize()

interface BlockRuntime {
  blk: AtlasBlock
  mesh: THREE.Mesh
  basePos: THREE.Vector3
  mat: THREE.ShaderMaterial | null
  basic: THREE.MeshBasicMaterial[]
  label: THREE.Mesh | null
  labelBaseY: number
  labelBaseZ: number
  labelMat: THREE.MeshBasicMaterial | null
  halo: THREE.Mesh | null
  dims: THREE.Group | null
  hl: number
  dim: number
  isMaskMatrix: boolean
  origMask: number
  origMaskParam: number
  layerIdx: number | null
}

interface Thread {
  line: THREE.Mesh
  dots: THREE.Mesh[]
  on: boolean
}

interface BuiltShowcase {
  modelKey: ShowcaseModelKey
  spec: ArchSpec
  timeline: FlowStage[]
  atlas: AtlasLayout
  lightMap: THREE.WebGLRenderTarget
  reg: ShowcaseResources
  root: THREE.Group
  blocks: Map<string, BlockRuntime>
  handles: Map<string, AnimatorBlockHandle>
  arrows: Array<{ a: AtlasArrow; mat: THREE.MeshBasicMaterial; op: number }>
  conduits: Array<{ c: AtlasConduit; mat: THREE.MeshBasicMaterial; op: number }>
  streams: Array<{ s: AtlasStream; mat: THREE.MeshBasicMaterial; op: number }>
  texts: Array<{ t: AtlasText; mesh: THREE.Mesh; mat: THREE.MeshBasicMaterial }>
  sections: Array<{ label: THREE.Group; mats: THREE.MeshBasicMaterial[]; lineMat: THREE.LineBasicMaterial; h: number }>
  threads: Thread[]
  tileCursor: THREE.Mesh | null
  predCanvas: { canvas: HTMLCanvasElement; texture: THREE.CanvasTexture } | null
  lastPredTemp: number
  // Bespoke Scroll-Locked Storytelling Props
  sliceGroup: THREE.Group
  headerWafer: THREE.Mesh
  headerWaferMat: THREE.MeshPhysicalMaterial
  laserPlane: THREE.Mesh
  laserMat: THREE.ShaderMaterial
  brkLines: THREE.LineSegments
  brkMat: THREE.LineDashedMaterial
  sliceBadge: THREE.Mesh | null
  constellationGroup: THREE.Group
  constellationMats: THREE.Material[]
  normEqGroup: THREE.Group
  normBars: THREE.Mesh[]
  normBarMats: THREE.MeshStandardMaterial[]
  ropeGroup: THREE.Group
  ropeRings: THREE.Mesh[]
  attnArcGroup: THREE.Group
  attnArcs: Array<{ line: THREE.Line; mat: THREE.LineBasicMaterial; keyIdx: number }>
  moeBeamGroup: THREE.Group
  moeBeams: Array<{ line: THREE.Line; mat: THREE.LineBasicMaterial; expIdx: number }>
  skylineGroup: THREE.Group
  skylineMesh: THREE.InstancedMesh
  skylineMat: THREE.MeshStandardMaterial
  skylineLabel: THREE.Mesh | null
  size: THREE.Vector3
  center: THREE.Vector3
  boxAttn: THREE.Box3
  boxEmbed: THREE.Box3
  boxNorm: THREE.Box3
  boxFfn: THREE.Box3
  boxOut: THREE.Box3
  boxHero: THREE.Box3
}

interface CamGoal {
  target: THREE.Vector3
  dir: THREE.Vector3
  dist: number
}

const modelCache = new Map<ShowcaseModelKey, { spec: ArchSpec; timeline: FlowStage[]; atlas: AtlasLayout }>()

function getModelData(key: ShowcaseModelKey) {
  const hit = modelCache.get(key)
  if (hit) return hit
  const entry = MODEL_FIXTURES[key]
  const spec = parseConfig(entry.cfg, entry.id)
  const timeline = buildFlowTimeline(spec, null, null, {
    prompt: DEFAULT_FLOW_PROMPT,
    preset: 3,
    selectedLayer: 0,
    selectedVisionLayer: 0,
  })
  const tokens = tokenizePrompt(DEFAULT_FLOW_PROMPT, spec).map(t => ({ text: t.text, tokenId: t.tokenId }))
  const grid = spec.vision ? buildVisionPatches(spec, undefined) : null
  const routing = timeline.find(s => s.moeRouting)?.moeRouting
  const predictions = computeSoftmaxLogits(1.0).map(item => ({
    token: item.token,
    label: item.token,
    prob: item.prob,
    tokenId: 0,
  }))
  const visionPredictions = timeline.find(s => s.id === 'vision_head')?.topPredictions ?? []
  const atlas = buildModelAtlas(spec, {
    tokens,
    grid,
    preset: 3,
    selectedLayer: 0,
    selectedVisionLayer: 0,
    routing,
    predictions,
    visionPredictions,
    depth: 'standard',
  })
  const data = { spec, timeline, atlas }
  modelCache.set(key, data)
  return data
}

function blockBox(blk: AtlasBlock, out: THREE.Box3): THREE.Box3 {
  out.min.set(blk.x - blk.dx / 2, blk.y - blk.dy / 2, blk.z - blk.dz / 2)
  out.max.set(blk.x + blk.dx / 2, blk.y + blk.dy / 2, blk.z + blk.dz / 2)
  return out
}

function unionStageIds(atlas: AtlasLayout, ids: string[], fallback: THREE.Box3): THREE.Box3 {
  const out = new THREE.Box3()
  const tmp = new THREE.Box3()
  for (const id of ids) {
    const b = atlas.blockById.get(id)
    if (b) out.union(blockBox(b, tmp))
  }
  return out.isEmpty() ? fallback.clone() : out
}

function unionMatching(atlas: AtlasLayout, match: (b: AtlasBlock) => boolean, fallback: THREE.Box3): THREE.Box3 {
  const out = new THREE.Box3()
  const tmp = new THREE.Box3()
  for (const b of atlas.blocks) {
    if (match(b)) out.union(blockBox(b, tmp))
  }
  return out.isEmpty() ? fallback.clone() : out
}

function parseLayerIndex(id: string): number | null {
  const m = /^[a-z]*[CL](\d+)_/.exec(id)
  return m ? Number(m[1]) : null
}

function smoothstep(e0: number, e1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - e0) / Math.max(1e-4, e1 - e0)))
  return t * t * (3 - 2 * t)
}

function bell(x: number, s: number, pIn: number, pOut: number, e: number): number {
  return smoothstep(s, pIn, x) * (1 - smoothstep(pOut, e, x))
}

function clamp01(x: number): number {
  return Math.max(0, Math.min(1, x))
}

function activeActIndex(p: number): number {
  if (p < 0.10) return 0
  if (p < 0.22) return 1
  if (p < 0.35) return 2
  if (p < 0.46) return 3
  if (p < 0.64) return 4
  if (p < 0.76) return 5
  if (p < 0.87) return 6
  if (p < 0.94) return 7
  return 8
}

function resolveModelKey(p: number, st: ObservatoryControlState): ShowcaseModelKey {
  if (p >= 0.74 && p < 0.88) {
    if (st.familyMorph === 'moe') return 'deepseek'
    if (st.familyMorph === 'vision') return 'vit'
    if (st.familyMorph === 'vlm') return 'qwen25vl'
    return 'qwen3'
  }
  if (p >= 0.62 && p < 0.76 && st.ffnMode === 'moe') {
    return 'deepseek'
  }
  return 'qwen3'
}

function resolveStageList(actIdx: number, atlas: AtlasLayout): string[] {
  const existing = (ids: string[]) => ids.filter(id => atlas.flows.has(id))
  switch (actIdx) {
    case 0:
      return existing(['embed_tokens', 'qkv_proj', 'attn_scores_softmax', 'ffn_gate_up', 'output_logits'])
    case 2:
      return existing(['input_tokens', 'tokenizer', 'embed_tokens', 'patch_embed'])
    case 3:
      return existing(['norm_1', 'residual_1'])
    case 4:
      return existing(['qkv_proj', 'qk_norm', 'rope', 'attn_scores_softmax', 'attn_context', 'o_proj', 'mla_q_proj', 'mla_kv_proj'])
    case 5:
      return existing(['norm_2', 'moe_router', 'moe_experts', 'ffn_gate_up', 'ffn_activation', 'ffn_down', 'ffn_fc1', 'ffn_fc2'])
    case 6: {
      const cascade = Array.from(atlas.flows.entries())
        .filter(([, f]) => f.kind === 'cascade')
        .map(([k]) => k)
      return cascade.length > 0 ? cascade : existing(['vision_global_encoder', 'projector_merger', 'mm_fusion'])
    }
    case 7:
      return existing(['final_norm', 'lm_head', 'output_logits', 'vision_head'])
    default:
      return []
  }
}

function buildShowcase(
  renderer: THREE.WebGLRenderer,
  modelKey: ShowcaseModelKey,
  isDark: boolean,
  temperature: number,
): BuiltShowcase {
  const { spec, timeline, atlas } = getModelData(modelKey)
  const reg = new ShowcaseResources()
  const root = new THREE.Group()
  const blocks = new Map<string, BlockRuntime>()
  const geometryFor = showcaseGeometryCache(reg)
  const tensors: THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial>[] = []
  const unitBox = reg.trackGeo(new THREE.BoxGeometry(1, 1, 1))
  let predCanvas: { canvas: HTMLCanvasElement; texture: THREE.CanvasTexture } | null = null

  const livePreds = computeSoftmaxLogits(temperature).map(item => ({
    label: item.token,
    prob: item.prob,
  }))

  for (const blk of atlas.blocks) {
    let mesh: THREE.Mesh
    let mat: THREE.ShaderMaterial | null = null
    const basic: THREE.MeshBasicMaterial[] = []
    if (blk.render === 'tensor') {
      mat = createShowcaseTensorMaterial(reg, blk, isDark)
      const tensor = new THREE.Mesh(geometryFor(blk), mat)
      tensors.push(tensor)
      mesh = tensor
    } else {
      let tex: THREE.Texture | null = null
      if (blk.render === 'tokens') {
        tex = createShowcaseTokenRowTexture(reg, blk.tokens ?? [])
      } else if (blk.render === 'image') {
        tex = createShowcaseImageTexture(reg, blk.gridRows ?? 14, blk.gridCols ?? 14)
      } else {
        const pc = createShowcasePredictionsCanvasTexture(
          reg,
          blk.stream === 'vision' ? (blk.predictions ?? []).map(p => ({ label: p.label, prob: p.prob })) : livePreds,
          blk.stream === 'vision' ? 'Top classes' : `Next token (T=${temperature.toFixed(2)})`,
        )
        if (pc) {
          tex = pc.texture
          if (blk.stream !== 'vision') predCanvas = pc
        }
      }
      const front = reg.trackMat(new THREE.MeshBasicMaterial({ map: tex, toneMapped: false, transparent: true }))
      const side = reg.trackMat(new THREE.MeshBasicMaterial({ color: isDark ? '#434a58' : '#dcd7cc', toneMapped: false, transparent: true }))
      basic.push(front, side)
      mesh = new THREE.Mesh(unitBox, [side, side, side, side, front, side])
      mesh.scale.set(blk.dx, blk.dy, blk.dz)
    }
    mesh.position.set(blk.x, blk.y, blk.z)
    root.add(mesh)

    let label: THREE.Mesh | null = null
    let labelMat: THREE.MeshBasicMaterial | null = null
    let labelBaseY = 0
    let labelBaseZ = blk.z + blk.dz / 2 + 0.05
    if (blk.label) {
      const tagH = Math.max(0.78, blk.label.size * 1.1)
      const tagColor = getShowcaseRolePalette(blk.role, isDark).tag
      label = createShowcaseTagPlane(reg, blk.label.text, blk.render === 'tensor' ? blk.shape : '', tagColor, tagH)
      if (label) {
        const geoW = (label.geometry as THREE.PlaneGeometry).parameters.width
        const maxW = Math.max(blk.dx * 1.6, 9)
        if (geoW > maxW) label.scale.setScalar(maxW / geoW)
        labelBaseY = blk.y + blk.dy / 2 + tagH * label.scale.y * 0.75
        label.position.set(blk.x, labelBaseY, labelBaseZ)
        labelMat = label.material as THREE.MeshBasicMaterial
        root.add(label)
      }
    }

    const isMaskMatrix = Boolean((blk.mask ?? 0) > 0 || /_scores$|_softmax$/.test(blk.id))
    blocks.set(blk.id, {
      blk,
      mesh,
      basePos: new THREE.Vector3(blk.x, blk.y, blk.z),
      mat,
      basic,
      label,
      labelBaseY,
      labelBaseZ,
      labelMat,
      halo: null,
      dims: null,
      hl: 0,
      dim: 0,
      isMaskMatrix,
      origMask: blk.mask ?? 0,
      origMaskParam: blk.maskParam ?? 0,
      layerIdx: parseLayerIndex(blk.id),
    })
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
        return showcaseFrontPoint(rt.blk, u, vTop, out)
      },
    })
  }

  const arrows: BuiltShowcase['arrows'] = []
  for (const a of atlas.arrows) {
    const m = createShowcaseArrowMesh(reg, a)
    root.add(m)
    arrows.push({ a, mat: m.material as THREE.MeshBasicMaterial, op: 0.44 })
  }

  const conduits: BuiltShowcase['conduits'] = []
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
          opacity: 0.42,
          depthWrite: false,
          toneMapped: false,
        }),
      )
      const cyl = new THREE.Mesh(conduitCylGeo, mat)
      cyl.scale.set(c.width * 0.5, len, c.width * 0.5)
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
      conduits.push({ c, mat, op: 0.42 })
    }
  }

  const streams: BuiltShowcase['streams'] = []
  for (const s of atlas.streams) {
    const mat = reg.trackMat(
      new THREE.MeshBasicMaterial({
        color: isDark ? TENSOR_ROLES.act.color.dark : TENSOR_ROLES.act.color.light,
        transparent: true,
        opacity: 0.25,
        depthWrite: false,
        toneMapped: false,
      }),
    )
    const m = new THREE.Mesh(unitBox, mat)
    m.scale.set(s.w, s.top - s.bottom, 0.34)
    m.position.set(s.x, (s.top + s.bottom) / 2, s.z)
    m.renderOrder = 2
    root.add(m)
    streams.push({ s, mat, op: 0.25 })
  }

  const texts: BuiltShowcase['texts'] = []
  for (const t of atlas.texts) {
    const colHex = isDark ? '#' + new THREE.Color(t.color).lerp(new THREE.Color('#ffffff'), 0.62).getHexString() : t.color
    const mesh = createShowcaseTextPlane(reg, t.text, { height: t.size, color: colHex, weight: t.weight, align: t.align })
    if (!mesh) continue
    mesh.position.set(t.x, t.y, t.z)
    root.add(mesh)
    texts.push({ t, mesh, mat: mesh.material as THREE.MeshBasicMaterial })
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
    const lm = reg.trackMat(new THREE.LineBasicMaterial({ color: isDark ? '#94a3b8' : '#5e6574', transparent: true, opacity: 0.72 }))
    root.add(new THREE.LineSegments(lg, lm))
  }
  if (tiles) {
    const cmat = reg.trackMat(
      new THREE.MeshBasicMaterial({
        color: isDark ? TENSOR_ROLES.agg.color.dark : TENSOR_ROLES.agg.color.light,
        transparent: true,
        opacity: 0.0,
        depthWrite: false,
        toneMapped: false,
      }),
    )
    tileCursor = new THREE.Mesh(unitBox, cmat)
    tileCursor.scale.set(tiles.dx / Math.max(1, tiles.cx), tiles.dy + 0.65, tiles.dz + 0.5)
    tileCursor.position.set(tiles.x, tiles.y, tiles.z)
    tileCursor.renderOrder = 4
    root.add(tileCursor)
  }

  const sections: BuiltShowcase['sections'] = []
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
    const title = createShowcaseTextPlane(reg, sec.title, { height: 1.05, color: isDark ? '#f0f2f5' : '#14161a', weight: 750, align: 'left' })
    const sub = createShowcaseTextPlane(reg, sec.subtitle, { height: 0.76, color: isDark ? '#d0d7e2' : '#434a58', weight: 500, align: 'left' })
    const mats: THREE.MeshBasicMaterial[] = []
    if (title) {
      title.position.set(0, 0.48, 0)
      title.renderOrder = 15
      label.add(title)
      mats.push(title.material as THREE.MeshBasicMaterial)
    }
    if (sub) {
      sub.position.set(0, -0.52, 0)
      sub.renderOrder = 15
      label.add(sub)
      mats.push(sub.material as THREE.MeshBasicMaterial)
    }
    for (const mm of mats) mm.depthTest = false
    label.position.set(sec.x + 5, (sec.top + sec.bottom) / 2, sec.z)
    root.add(label)
    sections.push({ label, mats, lineMat, h: sec.top - sec.bottom })
  }

  const threadGeo = reg.trackGeo(new THREE.CylinderGeometry(0.11, 0.11, 1, 8, 1, true))
  const dotGeo = reg.trackGeo(new THREE.SphereGeometry(0.38, 12, 10))
  const threads: Thread[] = []
  for (let i = 0; i < 8; i++) {
    const lm = reg.trackMat(
      new THREE.MeshBasicMaterial({
        color: i % 2 === 0 ? (isDark ? TENSOR_ROLES.act.color.dark : '#0b7285') : isDark ? TENSOR_ROLES.agg.color.dark : '#b45309',
        transparent: true,
        opacity: 0.88,
        depthWrite: false,
        toneMapped: false,
      }),
    )
    const dm = reg.trackMat(new THREE.MeshBasicMaterial({ color: isDark ? '#f5a623' : '#b45309', toneMapped: false }))
    const line = new THREE.Mesh(threadGeo, lm)
    line.visible = false
    line.renderOrder = 8
    root.add(line)
    const dots: THREE.Mesh[] = []
    for (let k = 0; k < 3; k++) {
      const d = new THREE.Mesh(dotGeo, dm)
      d.scale.setScalar(1.0 - k * 0.2)
      d.visible = false
      d.renderOrder = 9
      root.add(d)
      dots.push(d)
    }
    threads.push({ line, dots, on: false })
  }

  const backdrop = createShowcaseBackdrop(reg, atlas.blocks, isDark)
  if (backdrop) root.add(backdrop)
  const lightMap = bakeShowcaseLight(renderer, tensors)

  const size = atlas.bounds.getSize(new THREE.Vector3())
  const center = atlas.bounds.getCenter(new THREE.Vector3())

  // Grounded optical bench millimeter grid right under the architecture
  const floorSpan = Math.max(size.x, size.y, 60) * 1.45
  const floorDiv = 18
  const step = floorSpan / floorDiv
  const floorPts: number[] = []
  const fy = atlas.bounds.min.y - 7
  for (let i = -floorDiv / 2; i <= floorDiv / 2; i++) {
    const p = i * step
    floorPts.push(center.x + p, fy, center.z - floorSpan / 2, center.x + p, fy, center.z + floorSpan / 2)
    floorPts.push(center.x - floorSpan / 2, fy, center.z + p, center.x + floorSpan / 2, fy, center.z + p)
  }
  const fGeo = reg.trackGeo(new THREE.BufferGeometry())
  fGeo.setAttribute('position', new THREE.Float32BufferAttribute(floorPts, 3))
  const fMat = reg.trackMat(
    new THREE.LineBasicMaterial({
      color: isDark ? OBSERVATORY_STAGE_PALETTE.dark.floorLine : OBSERVATORY_STAGE_PALETTE.light.floorLine,
      transparent: true,
      opacity: isDark ? 0.50 : 0.56,
      depthWrite: false,
    }),
  )
  root.add(new THREE.LineSegments(fGeo, fMat))

  // Semantic bounding boxes directly from AtlasLayout
  const boxHero = unionStageIds(atlas, atlas.heroIds, atlas.bounds)
  const boxEmbed = unionMatching(
    atlas,
    b => b.id === 'tokens_row' || b.id === 'token_ids' || b.id === 'w_embed' || b.id === 'resid0' || b.id === 'image' || b.id === 'w_patch',
    boxHero,
  )
  const boxNorm = unionMatching(atlas, b => /L0_norm1|L0_ln1|tL0_norm_1|vL0_norm1/.test(b.id), boxHero)
  const boxAttn = unionMatching(
    atlas,
    b =>
      (b.id.startsWith('tL0_') || b.id.startsWith('vL0_') || b.id.startsWith('L0_')) &&
      /(qkv|q_|k_|v_|_q$|_k$|_v$|scores|softmax|ctx|attn|rope|qk_norm|o_proj|proj_o|kv_a|kv_b)/.test(b.id),
    boxHero,
  )
  const boxFfn = unionMatching(
    atlas,
    b =>
      (b.id.startsWith('tL0_') || b.id.startsWith('vL0_') || b.id.startsWith('L0_')) &&
      /(norm2|gate|up|silu|gelu|mlp|ffn|down|fc1|fc2|moe|router|expert|shared)/.test(b.id),
    boxHero,
  )
  const boxOut = unionMatching(
    atlas,
    b => /(ln_f|w_lm|logits|probs|predictions|v_ln_f|v_head|cls_logits|v_preds)/.test(b.id),
    atlas.bounds,
  )

  // ---------- BESPOKE PROP 1: Scroll-Locked SafeTensors Laser Slice + Floating Badge ----------
  const sliceGroup = new THREE.Group()
  const sliceW = Math.min(size.x * 1.16, 78)
  const sliceD = Math.max(size.z * 1.25, 16)
  const headerGeo = reg.trackGeo(new THREE.BoxGeometry(sliceW, 1.0, sliceD))
  const headerWaferMat = reg.trackMat(
    new THREE.MeshPhysicalMaterial({
      color: isDark ? TENSOR_ROLES.act.color.dark : TENSOR_ROLES.act.color.light,
      emissive: isDark ? '#0e4f5c' : '#0b7285',
      emissiveIntensity: 0.65,
      transparent: true,
      opacity: 0,
      roughness: 0.22,
      metalness: 0.12,
      depthWrite: false,
    }),
  )
  const headerWafer = new THREE.Mesh(headerGeo, headerWaferMat)
  headerWafer.position.set(center.x, atlas.bounds.max.y + 4, center.z)
  headerWafer.visible = false
  sliceGroup.add(headerWafer)

  const laserMat = reg.trackMat(createLaserSliceMaterial(TENSOR_ROLES.agg.color.dark))
  const laserGeo = reg.trackGeo(new THREE.PlaneGeometry(sliceW * 1.22, sliceD * 1.4))
  const laserPlane = new THREE.Mesh(laserGeo, laserMat)
  laserPlane.rotation.x = -Math.PI / 2
  laserPlane.position.set(center.x, atlas.bounds.max.y - 2, center.z)
  laserPlane.visible = false
  sliceGroup.add(laserPlane)

  const brkPts: number[] = []
  const hx = sliceW * 0.5
  const hz = sliceD * 0.5
  for (const sx of [-hx, hx]) {
    for (const sz of [-hz, hz]) {
      brkPts.push(sx, 0, sz, sx, 1, sz)
    }
  }
  const brkGeo = reg.trackGeo(new THREE.BufferGeometry())
  brkGeo.setAttribute('position', new THREE.Float32BufferAttribute(brkPts, 3))
  const brkMat = reg.trackMat(
    new THREE.LineDashedMaterial({
      color: isDark ? TENSOR_ROLES.act.color.dark : TENSOR_ROLES.act.color.light,
      dashSize: 1.6,
      gapSize: 1.1,
      transparent: true,
      opacity: 0,
      depthWrite: false,
    }),
  )
  const brkLines = new THREE.LineSegments(brkGeo, brkMat)
  brkLines.computeLineDistances()
  brkLines.visible = false
  sliceGroup.add(brkLines)

  const sliceBadge = createShowcaseTextPlane(reg, '0..8 B uint64 → 18.4 KB JSON · 0.00013% read', {
    height: 2.3,
    color: isDark ? '#f0f2f5' : '#14161a',
    bg: isDark ? 'rgba(19, 22, 28, 0.94)' : 'rgba(255, 255, 255, 0.96)',
    border: isDark ? TENSOR_ROLES.act.color.dark : TENSOR_ROLES.act.color.light,
    weight: 650,
    mono: true,
    align: 'center',
  })
  if (sliceBadge) {
    sliceBadge.position.set(center.x, atlas.bounds.max.y + 11, center.z + sliceD * 0.65)
    sliceBadge.visible = false
    sliceGroup.add(sliceBadge)
  }
  root.add(sliceGroup)

  // ---------- BESPOKE PROP 2: Act 2 3D Semantic Vector Constellation ----------
  const constellationGroup = new THREE.Group()
  const constellationMats: THREE.Material[] = []
  const embedC = boxEmbed.getCenter(new THREE.Vector3())
  const weBlk = atlas.blockById.get('w_embed')
  const constAnchor = new THREE.Vector3((weBlk ? weBlk.x - weBlk.dx * 0.06 : embedC.x - 10), embedC.y + 0.5, embedC.z + 12)
  constellationGroup.position.copy(constAnchor)
  constellationGroup.scale.setScalar(2.15)

  const vecNodes: Array<{ label: string; pos: THREE.Vector3; col: string }> = [
    { label: 'France', pos: new THREE.Vector3(0, 0, 0), col: TENSOR_ROLES.adapter.color[isDark ? 'dark' : 'light'] },
    { label: 'Paris', pos: new THREE.Vector3(4.5, 2.2, 1.4), col: TENSOR_ROLES.agg.color[isDark ? 'dark' : 'light'] },
    { label: 'Europe', pos: new THREE.Vector3(-4.2, 3.0, -1.2), col: TENSOR_ROLES.act.color[isDark ? 'dark' : 'light'] },
    { label: 'Lyon', pos: new THREE.Vector3(2.8, -2.4, 2.0), col: TENSOR_ROLES.weight.color[isDark ? 'dark' : 'light'] },
    { label: 'capital', pos: new THREE.Vector3(5.6, -0.6, -1.8), col: TENSOR_ROLES.act.color[isDark ? 'dark' : 'light'] },
  ]
  const axisGeo = reg.trackGeo(new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(-7, 0, 0), new THREE.Vector3(8, 0, 0),
    new THREE.Vector3(0, -5, 0), new THREE.Vector3(0, 5, 0),
    new THREE.Vector3(0, 0, -5), new THREE.Vector3(0, 0, 5),
  ]))
  const axisMat = reg.trackMat(new THREE.LineBasicMaterial({ color: isDark ? '#4a5568' : '#7a8190', transparent: true, opacity: 0, depthWrite: false }))
  constellationGroup.add(new THREE.LineSegments(axisGeo, axisMat))
  constellationMats.push(axisMat)

  const orbGeo = reg.trackGeo(new THREE.SphereGeometry(0.65, 16, 12))
  vecNodes.forEach((n, i) => {
    const om = reg.trackMat(new THREE.MeshBasicMaterial({ color: n.col, transparent: true, opacity: 0, toneMapped: false }))
    const orb = new THREE.Mesh(orbGeo, om)
    orb.position.copy(n.pos)
    constellationGroup.add(orb)
    constellationMats.push(om)

    const lbl = createShowcaseTextPlane(reg, n.label, {
      height: 1.05,
      color: isDark ? '#f0f2f5' : '#14161a',
      bg: isDark ? 'rgba(19, 22, 28, 0.88)' : 'rgba(255, 255, 255, 0.92)',
      border: n.col,
      weight: 650,
      mono: true,
      align: 'center',
    })
    if (lbl) {
      lbl.position.set(n.pos.x, n.pos.y + 1.4, n.pos.z)
      constellationGroup.add(lbl)
      constellationMats.push(lbl.material as THREE.Material)
    }
    if (i > 0) {
      const rayGeo = reg.trackGeo(new THREE.BufferGeometry().setFromPoints([vecNodes[0].pos, n.pos]))
      const rayMat = reg.trackMat(new THREE.LineBasicMaterial({ color: n.col, transparent: true, opacity: 0, depthWrite: false }))
      constellationGroup.add(new THREE.Line(rayGeo, rayMat))
      constellationMats.push(rayMat)
    }
  })
  constellationGroup.visible = false
  root.add(constellationGroup)

  // ---------- BESPOKE PROP 3: Act 3 3D RMSNorm Equalizer Bars ----------
  const normEqGroup = new THREE.Group()
  const normC = boxNorm.getCenter(new THREE.Vector3())
  normEqGroup.position.set(normC.x + 8.5, normC.y - 2, normC.z + 5.5)
  const normBars: THREE.Mesh[] = []
  const normBarMats: THREE.MeshStandardMaterial[] = []
  const barGeo = reg.trackGeo(new RoundedBoxGeometry(1.15, 1, 1.15, 1, 0.14))
  for (let i = 0; i < 5; i++) {
    const bm = reg.trackMat(
      new THREE.MeshStandardMaterial({
        color: isDark ? TENSOR_ROLES.agg.color.dark : TENSOR_ROLES.agg.color.light,
        emissive: isDark ? '#5a3204' : '#7a3806',
        emissiveIntensity: 0.35,
        roughness: 0.32,
        metalness: 0.18,
        transparent: true,
        opacity: 0,
      }),
    )
    const mesh = new THREE.Mesh(barGeo, bm)
    mesh.position.set((i - 2) * 1.65, 0, 0)
    normEqGroup.add(mesh)
    normBars.push(mesh)
    normBarMats.push(bm)
  }
  normEqGroup.visible = false
  root.add(normEqGroup)

  // ---------- BESPOKE PROP 4: Act 4 Scroll-Locked Amber RoPE Rings + 3D Attention Bezier Arcs ----------
  const ropeGroup = new THREE.Group()
  const attnC = boxAttn.getCenter(new THREE.Vector3())
  const attnSz = boxAttn.getSize(new THREE.Vector3())
  const ropeRadius = Math.max(7, Math.min(20, Math.max(attnSz.x, attnSz.y) * 0.36))
  ropeGroup.position.set(attnC.x, attnC.y, attnC.z + 3)
  const ropeRings: THREE.Mesh[] = []
  for (let r = 0; r < 3; r++) {
    const rg = reg.trackGeo(new THREE.TorusGeometry(ropeRadius + r * 2.8, 0.16, 10, 84))
    const rm = reg.trackMat(
      new THREE.MeshBasicMaterial({
        color: isDark ? TENSOR_ROLES.agg.color.dark : TENSOR_ROLES.agg.color.light,
        transparent: true,
        opacity: 0,
        depthWrite: false,
        toneMapped: false,
      }),
    )
    const mesh = new THREE.Mesh(rg, rm)
    mesh.rotation.set(0.42 + r * 0.25, r * 0.45, 0)
    mesh.visible = false
    ropeGroup.add(mesh)
    ropeRings.push(mesh)
  }
  root.add(ropeGroup)

  const attnArcGroup = new THREE.Group()
  attnArcGroup.position.set(attnC.x, attnC.y + 4, attnC.z + 8)
  const attnArcs: BuiltShowcase['attnArcs'] = []
  for (let k = 0; k < 6; k++) {
    const geo = reg.trackGeo(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(1, 0, 0)]))
    const mat = reg.trackMat(
      new THREE.LineBasicMaterial({
        color: isDark ? TENSOR_ROLES.adapter.color.dark : TENSOR_ROLES.adapter.color.light,
        transparent: true,
        opacity: 0,
        depthWrite: false,
      }),
    )
    const line = new THREE.Line(geo, mat)
    line.visible = false
    attnArcGroup.add(line)
    attnArcs.push({ line, mat, keyIdx: k })
  }
  root.add(attnArcGroup)

  // ---------- BESPOKE PROP 5: Act 5 MoE Signal Coral Router Beams ----------
  const moeBeamGroup = new THREE.Group()
  const ffnC = boxFfn.getCenter(new THREE.Vector3())
  const moeBeams: BuiltShowcase['moeBeams'] = []
  for (let e = 0; e < 6; e++) {
    const geo = reg.trackGeo(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(1, 0, 0)]))
    const mat = reg.trackMat(
      new THREE.LineBasicMaterial({
        color: isDark ? TENSOR_ROLES.adapter.color.dark : TENSOR_ROLES.adapter.color.light,
        transparent: true,
        opacity: 0,
        depthWrite: false,
      }),
    )
    const line = new THREE.Line(geo, mat)
    line.position.set(ffnC.x, ffnC.y, ffnC.z + 5)
    line.visible = false
    moeBeamGroup.add(line)
    moeBeams.push({ line, mat, expIdx: e })
  }
  root.add(moeBeamGroup)

  // ---------- BESPOKE PROP 6: Act 7 3D Instanced Probability & Zipf Frequency Skyline ----------
  const skylineGroup = new THREE.Group()
  const outC = boxOut.getCenter(new THREE.Vector3())
  skylineGroup.position.set(outC.x, boxOut.min.y - 4.5, outC.z + 10)
  const skyGeo = reg.trackGeo(new RoundedBoxGeometry(1.15, 1, 1.15, 1, 0.14))
  const skyMat = reg.trackMat(
    new THREE.MeshStandardMaterial({
      color: '#ffffff',
      roughness: 0.24,
      metalness: 0.22,
      transparent: true,
      opacity: 0,
    }),
  )
  const skylineMesh = new THREE.InstancedMesh(skyGeo, skyMat, SKY_COUNT)
  skylineGroup.add(skylineMesh)
  const skylineLabel = createShowcaseTextPlane(reg, 'Vocab Rank → Logit & Softmax Probability', {
    height: 1.9,
    color: isDark ? '#f0f2f5' : '#14161a',
    bg: isDark ? 'rgba(19, 22, 28, 0.92)' : 'rgba(255, 255, 255, 0.94)',
    border: isDark ? '#2e3442' : '#dcd7cc',
    weight: 650,
    mono: true,
    align: 'center',
  })
  if (skylineLabel) {
    skylineLabel.position.set(0, -2.5, 2.2)
    skylineGroup.add(skylineLabel)
  }
  skylineGroup.position.set(outC.x - 8, boxOut.min.y - 6.0, outC.z + 14)
  skylineGroup.visible = false
  root.add(skylineGroup)

  return {
    modelKey,
    spec,
    timeline,
    atlas,
    lightMap,
    reg,
    root,
    blocks,
    handles,
    arrows,
    conduits,
    streams,
    texts,
    sections,
    threads,
    tileCursor,
    predCanvas,
    lastPredTemp: temperature,
    sliceGroup,
    headerWafer,
    headerWaferMat,
    laserPlane,
    laserMat,
    brkLines,
    brkMat,
    sliceBadge,
    constellationGroup,
    constellationMats,
    normEqGroup,
    normBars,
    normBarMats,
    ropeGroup,
    ropeRings,
    attnArcGroup,
    attnArcs,
    moeBeamGroup,
    moeBeams,
    skylineGroup,
    skylineMesh,
    skylineMat: skyMat,
    skylineLabel,
    size,
    center,
    boxAttn,
    boxEmbed,
    boxNorm,
    boxFfn,
    boxOut,
    boxHero,
  }
}

function ensureHalo(c: BuiltShowcase, rt: BlockRuntime, isDark: boolean): THREE.Mesh {
  if (rt.halo) return rt.halo
  const geo = c.reg.trackGeo(new THREE.BoxGeometry(1, 1, 1))
  const mat = c.reg.trackMat(
    new THREE.MeshBasicMaterial({
      color: isDark ? TENSOR_ROLES.agg.color.dark : TENSOR_ROLES.agg.color.light,
      transparent: true,
      opacity: 0,
      side: THREE.BackSide,
      depthWrite: false,
      toneMapped: false,
    }),
  )
  const m = new THREE.Mesh(geo, mat)
  m.scale.set(rt.blk.dx + 1.0, rt.blk.dy + 1.0, rt.blk.dz + 1.0)
  m.position.copy(rt.mesh.position)
  m.renderOrder = 1
  c.root.add(m)
  rt.halo = m
  return m
}

function ensureDims(c: BuiltShowcase, rt: BlockRuntime, isDark: boolean): THREE.Group | null {
  if (rt.dims) return rt.dims
  const g = new THREE.Group()
  const color = getShowcaseRolePalette(rt.blk.role, isDark).tag
  if (rt.blk.dimX) {
    const gx = createShowcaseDimCallout(c.reg, rt.blk, 'x', rt.blk.dimX, color)
    if (gx) g.add(gx)
  }
  if (rt.blk.dimY) {
    const gy = createShowcaseDimCallout(c.reg, rt.blk, 'y', rt.blk.dimY, color)
    if (gy) g.add(gy)
  }
  g.visible = false
  c.root.add(g)
  rt.dims = g
  return g
}

function frameGoal(
  width: number,
  height: number,
  panelPx: number,
  fovDeg: number,
  box: THREE.Box3,
  margin: number,
  dirIn: THREE.Vector3,
  minDist = 30,
): CamGoal {
  const center = box.getCenter(new THREE.Vector3())
  const dir = dirIn.clone().normalize()
  const fwd = dir.clone().negate()
  const right = new THREE.Vector3().crossVectors(fwd, new THREE.Vector3(0, 1, 0)).normalize()
  const upv = new THREE.Vector3().crossVectors(right, fwd).normalize()
  let hx = 0
  let hy = 0
  let near = 0
  const pt = new THREE.Vector3()
  for (let i = 0; i < 8; i++) {
    pt.set(i & 1 ? box.max.x : box.min.x, i & 2 ? box.max.y : box.min.y, i & 4 ? box.max.z : box.min.z).sub(center)
    hx = Math.max(hx, Math.abs(pt.dot(right)))
    hy = Math.max(hy, Math.abs(pt.dot(upv)))
    near = Math.max(near, pt.dot(dir))
  }
  const freeW = Math.max(220, width - panelPx)
  const freeH = Math.max(220, height)
  const aspect = freeW / freeH
  const tanV = Math.tan(THREE.MathUtils.degToRad(fovDeg) / 2)
  const tanH = tanV * aspect
  const portraitBoost = width <= 720 ? 1.25 : 1.0
  const dist = Math.max(minDist, Math.max(hx / tanH, (hy * 1.04) / tanV) * margin * portraitBoost + near)
  return { target: center, dir, dist }
}

/**
 * Decoupled, 100% SCROLL-LOCKED 3D Showcase Canvas.
 * ZERO clock-time / idle animation loops: every single beam, Z-explosion, RoPE twist,
 * laser slice, RMSNorm equalizer bar, attention arc, layer cascade, and Softmax skyline
 * freezes dead-still the moment scrolling stops!
 */
export default function AtlasObservatoryCanvas({
  progressRef,
  state,
}: AtlasObservatoryCanvasProps) {
  const mountRef = useRef<HTMLDivElement>(null)
  const stateRef = useRef<ObservatoryControlState>(state)
  const [webglUnavailable, setWebglUnavailable] = useState(false)

  useEffect(() => {
    stateRef.current = state
  }, [state])

  useEffect(() => {
    const host = mountRef.current
    if (!host) return

    let renderer: THREE.WebGLRenderer
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: false,
        powerPreference: 'high-performance',
      })
    } catch {
      setWebglUnavailable(true)
      return
    }

    const getSize = () => ({
      w: Math.max(1, host.clientWidth || window.innerWidth),
      h: Math.max(1, host.clientHeight || window.innerHeight),
    })
    const initSz = getSize()
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    renderer.setSize(initSz.w, initSz.h)
    renderer.outputColorSpace = THREE.SRGBColorSpace
    renderer.toneMapping = THREE.NoToneMapping
    host.appendChild(renderer.domElement)

    const domeScene = new THREE.Scene()
    const domeCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1)
    const domeMat = createStudioDomeMaterial(stateRef.current.theme === 'dark')
    const domeGeo = new THREE.PlaneGeometry(2, 2)
    domeScene.add(new THREE.Mesh(domeGeo, domeMat))

    const scene = new THREE.Scene()
    const camera = new THREE.PerspectiveCamera(34, initSz.w / initSz.h, 0.5, 6000)

    // Warm key + cool fill lights for 3D bespoke props (RMSNorm bars & Softmax skyline)
    const ambLight = new THREE.AmbientLight('#ffffff', 0.65)
    const keyLight = new THREE.DirectionalLight('#ffe4bc', 1.45)
    keyLight.position.set(40, 80, 60)
    const fillLight = new THREE.DirectionalLight('#9ec0f2', 0.6)
    fillLight.position.set(-50, 20, 40)
    scene.add(ambLight, keyLight, fillLight)

    let content: BuiltShowcase | null = null
    let currentModelKey: ShowcaseModelKey | null = null
    let lastTheme: 'light' | 'dark' | null = null

    const loadModel = (key: ShowcaseModelKey, isDark: boolean, temperature: number) => {
      if (content) {
        scene.remove(content.root)
        content.lightMap.dispose()
        content.reg.disposeAll()
        content = null
      }
      content = buildShowcase(renderer, key, isDark, temperature)
      scene.add(content.root)
      currentModelKey = key
      lastTheme = isDark ? 'dark' : 'light'
      const pal = isDark ? OBSERVATORY_STAGE_PALETTE.dark : OBSERVATORY_STAGE_PALETTE.light
      domeMat.uniforms.uCenterColor.value.set(pal.domeCenter)
      domeMat.uniforms.uEdgeColor.value.set(pal.domeEdge)
      domeMat.uniforms.uRimColor.value.set(isDark ? '#F2A93B' : '#E7C99E')
      domeMat.uniforms.uIsDark.value = isDark ? 1.0 : 0.0
      renderer.setClearColor(isDark ? SHOWCASE_DARK_BG : SHOWCASE_LIGHT_BG, 1)
    }

    loadModel('qwen3', stateRef.current.theme === 'dark', stateRef.current.temperature)

    let pointerX = 0
    let pointerY = 0
    const onPointerMove = (e: PointerEvent) => {
      pointerX = (e.clientX / Math.max(1, window.innerWidth)) * 2 - 1
      pointerY = (e.clientY / Math.max(1, window.innerHeight)) * 2 - 1
    }
    window.addEventListener('pointermove', onPointerMove, { passive: true })

    let width = initSz.w
    let height = initSz.h
    let isVisible = true
    let isTabActive = !document.hidden
    const onVisChange = () => {
      isTabActive = !document.hidden
    }
    document.addEventListener('visibilitychange', onVisChange)

    const ro = new ResizeObserver(() => {
      const sz = getSize()
      width = sz.w
      height = sz.h
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
      renderer.setSize(width, height)
      camera.aspect = width / height
      camera.updateProjectionMatrix()
    })
    ro.observe(host)

    const io = new IntersectionObserver(entries => {
      isVisible = entries[0]?.isIntersecting ?? true
    })
    io.observe(host)

    // Scroll-locked state (smoothed toward progressRef.current, ZERO clock drift!)
    let renderedP = progressRef.current
    const camTarget = new THREE.Vector3()
    const camDir = CAM_HERO.clone()
    let camDist = 90
    let hasInitCam = false
    let currentPanelPx = 0
    let lastRenderKey = ''

    const dummy = new THREE.Object3D()
    const tempCol = new THREE.Color()
    const tmpA = new THREE.Vector3()
    const tmpB = new THREE.Vector3()
    const tmpC = new THREE.Vector3()
    const up = new THREE.Vector3(0, 1, 0)
    const dirVec = new THREE.Vector3()
    let lastNow = performance.now()
    let raf = 0

    const renderFrame = (now: number) => {
      raf = requestAnimationFrame(renderFrame)
      if (!isVisible || !isTabActive) {
        lastNow = now
        return
      }

      const st = stateRef.current
      const isDark = st.theme === 'dark'
      const dt = Math.min(0.05, Math.max(0.001, (now - lastNow) * 0.001))
      lastNow = now

      // Smoothly damp ONLY toward scroll progress — stops dead when scrolling stops!
      const targetP = clamp01(progressRef.current)
      if (st.reducedMotion || Math.abs(targetP - renderedP) < 0.00015) {
        renderedP = targetP
      } else {
        renderedP += (targetP - renderedP) * (1 - Math.exp(-dt * 12))
      }
      const p = renderedP
      const actIdx = activeActIndex(p)

      const wantedKey = resolveModelKey(p, st)
      if (currentModelKey !== wantedKey || lastTheme !== st.theme) {
        loadModel(wantedKey, isDark, st.temperature)
      }
      const c = content
      if (!c) return

      // Live-update 3D Next-token canvas card when Temperature slider changes!
      if (c.predCanvas && Math.abs(c.lastPredTemp - st.temperature) > 0.005) {
        const livePreds = computeSoftmaxLogits(st.temperature).map(item => ({
          label: item.token,
          prob: item.prob,
        }))
        paintPredictionsCanvas(
          c.predCanvas.canvas,
          livePreds,
          `Next token (T=${st.temperature.toFixed(2)})`,
          'real Softmax(z / T) · live synced',
        )
        c.predCanvas.texture.needsUpdate = true
        c.lastPredTemp = st.temperature
      }

      // Exact normalized local scroll progress within each Act ∈ [0, 1]
      const heroLocal = clamp01(p / 0.10)
      const vaultLocal = clamp01((p - 0.10) / 0.12)
      const embedLocal = clamp01((p - 0.22) / 0.13)
      const normLocal = clamp01((p - 0.35) / 0.11)
      const attnLocal = clamp01((p - 0.46) / 0.18)
      const ffnLocal = clamp01((p - 0.64) / 0.12)
      const depthLocal = clamp01((p - 0.76) / 0.11)
      const logitsLocal = clamp01((p - 0.87) / 0.07)

      // Tighter left panel reservation so the REAL model commands maximum hero canvas space!
      const targetPanelPx =
        width <= 760
          ? 0
          : actIdx === 8
            ? 0
            : actIdx === 4
              ? Math.min(480, Math.round(width * 0.35))
              : actIdx === 0
                ? Math.min(440, Math.round(width * 0.31))
                : Math.min(430, Math.round(width * 0.30))

      currentPanelPx += (targetPanelPx - currentPanelPx) * (st.reducedMotion ? 1 : 0.16)
      camera.aspect = width / Math.max(1, height)
      if (currentPanelPx > 1) {
        camera.setViewOffset(width, height, -currentPanelPx / 2, 0, width, height)
      } else {
        camera.clearViewOffset()
      }
      camera.updateProjectionMatrix()

      // Dynamic scroll-locked cinematic camera goals (LARGER hero framing — 0.89 margin!)
      let goal: CamGoal
      if (actIdx === 0) {
        goal = frameGoal(width, height, currentPanelPx, camera.fov, c.atlas.bounds, 0.89, CAM_HERO, 48)
      } else if (actIdx === 1) {
        goal = frameGoal(width, height, currentPanelPx, camera.fov, c.atlas.bounds, 0.98, CAM_WIDE, 54)
      } else if (actIdx === 2) {
        goal = frameGoal(width, height, currentPanelPx, camera.fov, c.boxEmbed, 1.72, CAM_FACE, 38)
      } else if (actIdx === 3) {
        goal = frameGoal(width, height, currentPanelPx, camera.fov, c.boxNorm, 2.38, CAM_HEADS, 38)
      } else if (actIdx === 4) {
        const attnDir = attnLocal > 0.5 ? CAM_FACE : CAM_HEADS
        goal = frameGoal(width, height, currentPanelPx, camera.fov, c.boxAttn, 1.28, attnDir, 36)
      } else if (actIdx === 5) {
        goal = frameGoal(width, height, currentPanelPx, camera.fov, c.boxFfn, 1.34, CAM_WIDE, 38)
      } else if (actIdx === 6) {
        goal = frameGoal(width, height, currentPanelPx, camera.fov, c.atlas.bounds, 0.92, CAM_HERO, 52)
      } else if (actIdx === 7) {
        goal = frameGoal(width, height, currentPanelPx, camera.fov, c.boxOut, 1.62, CAM_LOW, 40)
      } else {
        goal = frameGoal(width, height, 0, camera.fov, c.atlas.bounds, 1.18, CAM_HERO, 68)
      }

      // Subtle living pointer parallax (never autonomous time drift)
      const px = st.reducedMotion ? 0 : pointerX * 0.04
      const py = st.reducedMotion ? 0 : -pointerY * 0.025
      const targetDir = goal.dir.clone()
      targetDir.x += px
      targetDir.y += py
      targetDir.normalize()

      if (!hasInitCam) {
        camTarget.copy(goal.target)
        camDir.copy(targetDir)
        camDist = goal.dist
        hasInitCam = true
      } else {
        const kCam = st.reducedMotion ? 1 : 1 - Math.exp(-dt * 8.0)
        camTarget.lerp(goal.target, kCam)
        camDir.lerp(targetDir, kCam).normalize()
        camDist += (goal.dist - camDist) * kCam
      }
      camera.position.copy(camTarget).addScaledVector(camDir, camDist)
      camera.lookAt(camTarget)

      // Determine active stage & progress strictly from SCROLL (ZERO clock time!)
      const stagePool = resolveStageList(actIdx, c.atlas)
      let actLocal = 0
      if (actIdx === 0) actLocal = heroLocal
      else if (actIdx === 2) actLocal = embedLocal
      else if (actIdx === 3) actLocal = normLocal
      else if (actIdx === 4) actLocal = attnLocal
      else if (actIdx === 5) actLocal = ffnLocal
      else if (actIdx === 6) actLocal = depthLocal
      else if (actIdx === 7) actLocal = logitsLocal

      const scaledPool = actLocal * Math.max(1, stagePool.length)
      const poolIdx = Math.min(Math.max(0, stagePool.length - 1), Math.floor(scaledPool))
      const stageId = stagePool.length > 0 ? stagePool[poolIdx] : null
      const s = stagePool.length > 0 ? clamp01(scaledPool - Math.floor(scaledPool)) : 0
      const flow = stageId ? c.atlas.flows.get(stageId) : undefined
      const animator = flow ? resolveFlowAnimator(flow, c.spec) : null

      const isSpotlight = Boolean(flow && actIdx !== 0 && actIdx !== 1 && actIdx !== 8)
      const isSeq = Boolean(animator?.isSequential && flow && flow.pairs.length > 0)
      const nPairs = flow?.pairs.length ?? 0
      const cIdx = isSeq ? Math.min(nPairs - 1, Math.floor(actLocal * nPairs)) : -1
      const cS = isSeq ? clamp01(actLocal * nPairs - cIdx) : s
      const activePairs = isSeq && flow ? [flow.pairs[cIdx]] : flow?.pairs ?? []

      const dstSet = new Set<string>()
      const srcSet = new Set<string>()
      const focusSet = new Set<string>(flow?.focus ?? [])
      for (const pair of activePairs) {
        dstSet.add(pair.dst)
        if (pair.a) srcSet.add(pair.a)
        if (pair.b) srcSet.add(pair.b)
      }

      const dimsBudget = new Set<string>()
      for (const pair of activePairs) {
        if (dimsBudget.size >= 3) break
        const dRt = c.blocks.get(pair.dst)
        if (dRt && dRt.blk.z > -4) dimsBudget.add(pair.dst)
        if (pair.b) {
          const bRt = c.blocks.get(pair.b)
          if (bRt && bRt.blk.role === 'weight' && bRt.blk.z > -4) dimsBudget.add(pair.b)
        }
      }

      const k = 1 - Math.exp(-dt * 12)
      const wLaunch = smoothstep(0.92, 0.99, p)
      const wVault = bell(p, 0.08, 0.12, 0.19, 0.24)
      const localDropActive = st.localPreview !== null && p < 0.16
      const sliceStrength = localDropActive ? 1 : wVault

      // Scroll-locked Z-explosion on attention head slices (Hero nudge + Act 4A fan!)
      const explodeZ =
        actIdx === 0
          ? heroLocal * 0.45
          : bell(p, 0.45, 0.50, 0.58, 0.65) * 1.45

      const activeCascadeLayer = Math.min(27, Math.floor(depthLocal * 27.99))

      for (const rt of c.blocks.values()) {
        const id = rt.blk.id
        // Explode head slices cleanly in Z strictly driven by scroll progress
        const zOff = rt.blk.headIndex != null ? rt.blk.headIndex * explodeZ : 0
        rt.mesh.position.set(rt.basePos.x, rt.basePos.y, rt.basePos.z + zOff)
        if (rt.label) rt.label.position.z = rt.labelBaseZ + zOff

        const hlT =
          actIdx === 6 && rt.layerIdx !== null
            ? rt.layerIdx === activeCascadeLayer
              ? 1
              : rt.layerIdx < activeCascadeLayer
                ? 0.42
                : 0
            : dstSet.has(id)
              ? 1
              : srcSet.has(id)
                ? 0.58
                : focusSet.has(id)
                  ? 0.34
                  : 0
        const inFocus = !isSpotlight || focusSet.has(id) || dstSet.has(id) || srcSet.has(id) || (actIdx === 6 && rt.layerIdx !== null && rt.layerIdx <= activeCascadeLayer)
        const dimT = isSpotlight && !inFocus ? 0.54 : wLaunch * 0.65
        rt.hl += (hlT - rt.hl) * k
        rt.dim += (dimT - rt.dim) * k

        if (rt.mat) {
          const u = rt.mat.uniforms
          const fade = rt.dim > 0.03
          if (rt.mat.transparent !== fade) {
            rt.mat.transparent = fade
            rt.mat.depthWrite = !fade
          }
          u.uOpacity.value = 1 - rt.dim * 0.88
          u.uHighlight.value = rt.hl
          u.uDim.value = rt.dim * 0.58
          u.uGhost.value = rt.blk.ghost ? 1 : 0
          u.uFill.value = -1
          ;(u.uBandA.value as THREE.Vector4).set(0, 0, 0, 0)
          ;(u.uBandB.value as THREE.Vector4).set(0, 0, 0, 0)
          ;(u.uFocusCell.value as THREE.Vector3).set(0, 0, 0)

          // Pure scroll-locked optical sweep wave across active tensors!
          u.uEnergyPulse.value = actIdx !== 8 && dstSet.has(id) ? 1.0 : 0.0
          u.uEnergyPos.value = actLocal

          if (rt.isMaskMatrix) {
            if (st.maskMode === 'bidirectional') {
              u.uMask.value = MASK.none
            } else if (st.maskMode === 'sliding') {
              u.uMask.value = MASK.sliding
              u.uMaskParam.value = 3
            } else {
              u.uMask.value = rt.origMask > 0 ? rt.origMask : MASK.causal
              u.uMaskParam.value = rt.origMaskParam
            }
          }
        }
        for (const bm of rt.basic) bm.opacity = 1 - rt.dim * 0.72
        if (rt.labelMat) rt.labelMat.opacity = 1 - rt.dim * 0.82

        if (rt.halo) {
          const hm = rt.halo.material as THREE.MeshBasicMaterial
          const isLit = actIdx !== 8 && (dstSet.has(id) || (actIdx === 6 && rt.layerIdx === activeCascadeLayer))
          hm.opacity = isLit ? 0.22 : 0
          rt.halo.position.copy(rt.mesh.position)
          rt.halo.visible = hm.opacity > 0.01
        } else if (actIdx !== 8 && dstSet.has(id)) {
          ensureHalo(c, rt, isDark)
        }

        const showDims = actIdx !== 8 && actIdx !== 0 && dimsBudget.has(id)
        if (showDims) ensureDims(c, rt, isDark)
        if (rt.dims) {
          rt.dims.visible = showDims
          rt.dims.position.z = zOff
        }
        if (rt.label) {
          rt.label.position.y = rt.labelBaseY + (showDims && rt.blk.dimX ? 1.6 : 0)
        }
      }

      // Invoke REAL flow animator strictly with scroll progress `s` (ZERO clock!)
      for (const th of c.threads) th.on = false
      let threadIdx = 0
      const addThread = (a: THREE.Vector3, b: THREE.Vector3, phase: number) => {
        const th = c.threads[threadIdx]
        if (!th) return
        threadIdx += 1
        th.on = true
        dirVec.subVectors(b, a)
        const len = dirVec.length()
        if (len < 0.05) {
          th.line.visible = false
          for (const d of th.dots) d.visible = false
          return
        }
        th.line.visible = true
        th.line.position.copy(a).addScaledVector(dirVec, 0.5)
        th.line.scale.set(1, len, 1)
        th.line.quaternion.setFromUnitVectors(up, dirVec.normalize())
        th.dots.forEach((d, di) => {
          d.visible = true
          d.position.copy(a).lerp(b, (((phase + di / th.dots.length) % 1) + 1) % 1)
        })
      }

      if (flow && animator && actIdx !== 1 && actIdx !== 8) {
        animator.animate({
          flow,
          progress: actIdx === 6 ? depthLocal : s,
          subProgress: cS,
          activeIndex: cIdx,
          completedPairs: isSeq && cIdx > 0 ? flow.pairs.slice(0, cIdx) : [],
          activePairs,
          tokenLabel: (blk, i) => {
            if (blk.stream === 'text') {
              const lbl = c.atlas.columnLabels[i]
              if (lbl != null) return `"${lbl.trim() || lbl}"`
            }
            return `#${i}`
          },
          columnTokenIds: c.atlas.columnTokenIds,
          block: id => (id ? c.handles.get(id) : undefined),
          addThread,
          tmpA,
          tmpB,
          tmpC,
        })
      }

      // Highlight hovered or scroll-locked Act 2 token column on real X0 tensor!
      if (actIdx === 2) {
        const tiles = c.atlas.blockById.get('tokens_row')
        const res0 = c.handles.get('resid0')
        if (tiles && res0) {
          const n = Math.max(1, tiles.cx)
          const tIdx = st.hoveredTokenIdx !== null ? st.hoveredTokenIdx : Math.min(n - 1, Math.floor(embedLocal * n))
          const pos = (Math.min(n - 1, tIdx) + 0.5) / n
          res0.setBand('A', 0, pos, 1)
          if (c.tileCursor) {
            c.tileCursor.position.x = tiles.x - tiles.dx / 2 + pos * tiles.dx
            ;(c.tileCursor.material as THREE.MeshBasicMaterial).opacity = 0.36
            c.tileCursor.visible = true
          }
        }
      } else if (c.tileCursor) {
        c.tileCursor.visible = false
      }

      // Scroll-locked MoE token highlight on DeepSeek-V2-Lite
      if (actIdx === 5 && st.ffnMode === 'moe') {
        const mappedTok = st.moeTokenIdx === 0 ? 3 : st.moeTokenIdx === 1 ? 1 : 4
        const n = Math.max(1, c.atlas.columnLabels.length)
        const pos = (Math.min(n - 1, mappedTok) + 0.5) / n
        for (const [bid, handle] of c.handles) {
          if (/^tL0_.*(router|moe|res)/.test(bid) && handle.blk.tokenAxis) {
            handle.setBand('A', handle.blk.tokenAxis === 'y' ? 1 : 0, pos, 1)
          }
        }
      }

      for (const th of c.threads) {
        if (!th.on) {
          th.line.visible = false
          for (const d of th.dots) d.visible = false
        }
      }

      // Pure scroll-locked arrows, streams & conduits
      for (const ar of c.arrows) {
        const on = Boolean(stageId && ar.a.stages.includes(stageId))
        ar.mat.opacity = on ? 0.85 : isSpotlight ? 0.16 : 0.42
      }
      for (const sm of c.streams) {
        const on = Boolean(stageId && sm.s.stages.includes(stageId))
        sm.mat.opacity = on ? 0.62 : isSpotlight ? 0.14 : 0.25
      }
      for (const cd of c.conduits) {
        const on = Boolean(stageId && cd.c.stages.includes(stageId))
        cd.mat.opacity = on ? 0.86 : isSpotlight ? 0.16 : 0.42
      }

      // Screen-space readable world labels & section brackets
      const pxPerWorld = height / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2))
      for (const tx of c.texts) {
        const dist = camera.position.distanceTo(tx.mesh.position)
        const px = (tx.t.size * pxPerWorld) / Math.max(1, dist)
        const on = !tx.t.stages || !stageId || tx.t.stages.includes(stageId)
        tx.mesh.visible = px > 5 && actIdx !== 8
        tx.mat.opacity = Math.min(1, (px - 5) / 6) * (isSpotlight && !on ? 0.30 : 1)
      }

      const placed: Array<[number, number]> = []
      const ordered = [...c.sections].sort((a, b) => b.h - a.h)
      for (const sec of ordered) {
        const dist = camera.position.distanceTo(sec.label.position)
        const headerPx = (1.9 * pxPerWorld) / Math.max(1, camera.position.distanceTo(camTarget))
        const zoomedOut = Math.min(1, Math.max(0, (13 - headerPx) / 3.5))
        const op = actIdx === 8 ? 0 : zoomedOut * (isSpotlight ? 0.52 : 0.96)
        sec.lineMat.opacity = actIdx === 8 ? 0 : 0.12 + 0.68 * zoomedOut
        for (const mm of sec.mats) mm.opacity = op
        tmpA.copy(sec.label.position).project(camera)
        const inFront = tmpA.z > -1 && tmpA.z < 1
        const sx = tmpA.x * width * 0.5
        const sy = tmpA.y * height * 0.5
        const clash = placed.some(([ox, oy]) => Math.abs(ox - sx) < 230 && Math.abs(oy - sy) < 38)
        sec.label.visible = inFront && op > 0.03 && !clash && width > 640
        if (sec.label.visible) placed.push([sx, sy])
        sec.label.quaternion.copy(camera.quaternion)
        sec.label.scale.setScalar((Math.min(20, Math.max(14, width / 56)) * dist) / pxPerWorld)
      }

      for (const rt of c.blocks.values()) {
        if (!rt.label) continue
        const dist = camera.position.distanceTo(rt.label.position)
        const px = ((rt.blk.label?.size ?? 1) * pxPerWorld) / Math.max(1, dist)
        rt.label.visible = px > 6.5 && actIdx !== 8
        if (rt.labelMat) rt.labelMat.opacity = Math.min(1, (px - 6.5) / 5) * (1 - rt.dim * 0.85)
      }

      // ---------- UPDATE BESPOKE SCROLL-LOCKED PROPS ----------
      // 1. SafeTensors laser slice (slices downward STRICTLY with vaultLocal!)
      c.headerWafer.visible = sliceStrength > 0.01
      c.headerWaferMat.opacity = sliceStrength * 0.46
      c.headerWafer.position.y = c.atlas.bounds.max.y + 3 + (localDropActive ? 5 : vaultLocal * 7)
      c.laserPlane.visible = sliceStrength > 0.01
      c.laserMat.uniforms.uOpacity.value = sliceStrength * 0.90
      c.laserMat.uniforms.uColor.value.set(localDropActive ? TENSOR_ROLES.act.color.dark : TENSOR_ROLES.agg.color.dark)
      c.laserMat.uniforms.uTime.value = vaultLocal * 2.5
      c.laserPlane.position.y = c.atlas.bounds.max.y - 1.5 - (localDropActive ? 4 : vaultLocal * c.size.y * 0.42)
      c.brkLines.visible = sliceStrength > 0.01
      c.brkMat.opacity = sliceStrength * 0.78
      c.brkLines.position.set(c.center.x, c.atlas.bounds.max.y + 0.5, c.center.z)
      c.brkLines.scale.y = Math.max(1, c.headerWafer.position.y - (c.atlas.bounds.max.y + 0.5))
      if (c.sliceBadge) {
        c.sliceBadge.visible = sliceStrength > 0.25 && !localDropActive
        c.sliceBadge.position.y = c.headerWafer.position.y + 3.8
        c.sliceBadge.quaternion.copy(camera.quaternion)
      }

      // 2. Act 2 3D Semantic Vector Constellation (fades in strictly on Act 2!)
      const wConst = bell(p, 0.22, 0.25, 0.32, 0.36)
      c.constellationGroup.visible = wConst > 0.01
      c.constellationGroup.rotation.y = (embedLocal - 0.5) * 0.65
      c.constellationMats.forEach(m => {
        if ('opacity' in m) (m as THREE.Material & { opacity: number }).opacity = wConst * 0.92
      })

      // 3. Act 3 3D RMSNorm Equalizer Bars (spiky -> level RMS=1.0 strictly by normLocal!)
      const wNorm = bell(p, 0.34, 0.37, 0.44, 0.47)
      c.normEqGroup.visible = wNorm > 0.01
      const spikyHeights = [8.2, 1.4, 9.8, 2.2, 7.6]
      c.normBars.forEach((bar, i) => {
        const h = spikyHeights[i] + (4.2 - spikyHeights[i]) * smoothstep(0.15, 0.85, normLocal)
        bar.scale.set(1, h, 1)
        bar.position.y = h * 0.5
        c.normBarMats[i].opacity = wNorm * 0.92
        tempCol.set(normLocal > 0.6 ? TENSOR_ROLES.act.color[isDark ? 'dark' : 'light'] : TENSOR_ROLES.agg.color[isDark ? 'dark' : 'light'])
        c.normBarMats[i].color.copy(tempCol)
      })

      // 4. Act 4 Scroll-Locked Amber RoPE Astrolabe Rings + 3D Attention Bezier Arcs!
      const wRope = bell(p, 0.46, 0.50, 0.61, 0.65)
      c.ropeRings.forEach((ring, ri) => {
        const rm = ring.material as THREE.MeshBasicMaterial
        rm.opacity = wRope * 0.56
        ring.visible = rm.opacity > 0.01
        ring.rotation.z = attnLocal * (Math.PI * 1.6) * (0.65 + ri * 0.38)
      })

      const wArcs = bell(p, 0.53, 0.57, 0.63, 0.66)
      const row = computeAct4RowPercents(st.activeQueryIdx, st.maskMode)
      c.attnArcs.forEach(({ line, mat, keyIdx }) => {
        const wt = row.weights[keyIdx]
        const allowed = wt !== null
        mat.opacity = wArcs * (allowed ? 0.35 + (wt ?? 0) * 0.65 : 0.08)
        line.visible = mat.opacity > 0.01
        mat.color.set(
          allowed
            ? keyIdx === 3 || keyIdx === 1
              ? TENSOR_ROLES.adapter.color[isDark ? 'dark' : 'light']
              : TENSOR_ROLES.act.color[isDark ? 'dark' : 'light']
            : isDark
              ? '#465066'
              : '#b8b1a2',
        )
        const ax = (idx: number) => (idx - 2.5) * 4.2
        const x1 = ax(st.activeQueryIdx)
        const x2 = ax(keyIdx)
        const h = (3.5 + Math.abs(x1 - x2) * 0.72) * (allowed ? 1 : 0.35)
        const curve = new THREE.QuadraticBezierCurve3(
          new THREE.Vector3(x1, 0, 0),
          new THREE.Vector3((x1 + x2) / 2, h, 3.2),
          new THREE.Vector3(x2, 0, 0),
        )
        line.geometry.setFromPoints(curve.getPoints(20))
      })

      // 5. Act 5 DeepSeek MoE Router Beams (scroll-scrubbed reveal!)
      const wMoe = actIdx === 5 && st.ffnMode === 'moe' ? 1 : 0
      c.moeBeams.forEach(({ line, mat, expIdx }) => {
        const show = wMoe > 0
        line.visible = show
        if (!show) return
        mat.opacity = (0.4 + 0.55 * ffnLocal) * (expIdx < 3 ? 1 : 0.6)
        const sx = (st.moeTokenIdx - 1) * 3.0
        const tx = (expIdx - 2.5) * 5.2
        const curve = new THREE.QuadraticBezierCurve3(
          new THREE.Vector3(sx, 7, 2),
          new THREE.Vector3((sx + tx) * 0.5, 2, 5.5),
          new THREE.Vector3(tx, -5, -1.5),
        )
        line.geometry.setFromPoints(curve.getPoints(18))
      })

      // 6. Act 7 3D Instanced Probability & Zipf Frequency Skyline (live Temperature T!)
      const wSky = bell(p, 0.85, 0.88, 0.94, 0.97)
      c.skylineGroup.visible = wSky > 0.01
      c.skylineMat.opacity = wSky * 0.95
      const softmaxMorph = smoothstep(0.32, 0.78, logitsLocal)
      const topProbs = computeSoftmaxLogits(st.temperature)
      for (let i = 0; i < SKY_COUNT; i++) {
        const rx = (i - SKY_COUNT / 2) * 1.45
        const rawH = 1.6 + Math.exp(-Math.pow((i - 6) * 0.16, 2)) * 8.4 + Math.abs(Math.sin(i * 1.9)) * 2.5
        const targetProb =
          i === 18
            ? topProbs[0].prob * 32
            : i === 19
              ? topProbs[1].prob * 32
              : i === 20
                ? topProbs[2].prob * 32
                : i === 17
                  ? topProbs[3].prob * 32
                  : i === 21
                    ? topProbs[4].prob * 32
                    : 0.7 + 1.2 * Math.exp(-Math.abs(i - 18) * 0.15)
        const h = Math.max(0.4, (rawH + (targetProb - rawH) * softmaxMorph) * smoothstep(0.0, 0.28, logitsLocal))
        dummy.position.set(rx, h * 0.5, i === 18 ? 1.5 : 0)
        dummy.scale.set(i === 18 ? 1.45 : 0.92, h, i === 18 ? 1.45 : 0.92)
        dummy.updateMatrix()
        c.skylineMesh.setMatrixAt(i, dummy.matrix)
        tempCol.set(
          i === 18
            ? TENSOR_ROLES.adapter.color[isDark ? 'dark' : 'light']
            : i === 19
              ? TENSOR_ROLES.act.color[isDark ? 'dark' : 'light']
              : i === 20
                ? TENSOR_ROLES.agg.color[isDark ? 'dark' : 'light']
                : TENSOR_ROLES.weight.color[isDark ? 'dark' : 'light'],
        )
        c.skylineMesh.setColorAt(i, tempCol)
      }
      c.skylineMesh.instanceMatrix.needsUpdate = true
      if (c.skylineMesh.instanceColor) c.skylineMesh.instanceColor.needsUpdate = true
      if (c.skylineLabel) c.skylineLabel.quaternion.copy(camera.quaternion)

      // Hard-snap near-zero damping tails so the scene settles to an exact pixel-locked freeze!
      if (Math.abs(targetPanelPx - currentPanelPx) < 0.25) currentPanelPx = targetPanelPx
      if (Math.abs(goal.dist - camDist) < 0.05) camDist = goal.dist
      if (camTarget.distanceToSquared(goal.target) < 0.002) camTarget.copy(goal.target)
      if (camDir.distanceToSquared(targetDir) < 0.00002) camDir.copy(targetDir)

      const renderKey = [
        renderedP.toFixed(4),
        camDist.toFixed(2),
        currentPanelPx.toFixed(1),
        camDir.x.toFixed(4),
        camDir.y.toFixed(4),
        st.theme,
        st.maskMode,
        st.activeQueryIdx,
        st.ffnMode,
        st.moeTokenIdx,
        st.familyMorph,
        st.hoveredTokenIdx ?? -1,
        st.temperature.toFixed(2),
        width,
        height,
        st.localPreview?.fileName ?? '',
      ].join('|')
      if (hasInitCam && renderKey === lastRenderKey) {
        return
      }
      lastRenderKey = renderKey

      // Render studio dome + bespoke decoupled 3D showcase
      renderer.autoClear = false
      renderer.clear()
      renderer.render(domeScene, domeCam)
      renderer.render(scene, camera)
    }

    raf = requestAnimationFrame(renderFrame)

    return () => {
      cancelAnimationFrame(raf)
      window.removeEventListener('pointermove', onPointerMove)
      document.removeEventListener('visibilitychange', onVisChange)
      ro.disconnect()
      io.disconnect()
      if (content) {
        scene.remove(content.root)
        content.lightMap.dispose()
        content.reg.disposeAll()
      }
      domeGeo.dispose()
      domeMat.dispose()
      renderer.dispose()
      if (renderer.domElement.parentNode === host) host.removeChild(renderer.domElement)
    }
  }, [progressRef])

  if (webglUnavailable) {
    return (
      <div className="obs-webgl-fallback" role="img" aria-label={`Skemora ${MATRIX_TOKENS.length}-token Tensor Atlas fallback`}>
        <svg viewBox="0 0 360 440" className="obs-fallback-svg">
          <rect x="60" y="34" width="240" height="26" rx="5" fill="var(--tensor-io)" opacity="0.7" />
          <rect x="42" y="78" width="276" height="44" rx="6" fill="var(--tensor-weight)" opacity="0.88" />
          <rect x="74" y="138" width="212" height="18" rx="4" fill="var(--tensor-agg)" opacity="0.88" />
          <rect x="48" y="172" width="264" height="58" rx="6" fill="var(--tensor-weight)" opacity="0.75" />
          <rect x="62" y="246" width="236" height="44" rx="6" fill="var(--tensor-adapter)" opacity="0.82" />
          <rect x="42" y="308" width="276" height="42" rx="6" fill="var(--tensor-act)" opacity="0.72" />
          <rect x="42" y="366" width="276" height="40" rx="6" fill="var(--tensor-weight)" opacity="0.9" />
        </svg>
      </div>
    )
  }

  return <div ref={mountRef} className="obs-webgl-mount" />
}
