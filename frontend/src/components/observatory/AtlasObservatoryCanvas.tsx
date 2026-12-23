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
import { buildOpticalDatumGrid } from './opticalPrimitives'
import { chapterEnvelope, ContinuousCameraDirector, damp, dampVec3, type CameraKeyframe } from './CameraDirector'
import { computeBlockXRayWeights } from './solidModelSystem'
import {
  buildCodeCrossRig,
  buildEmbeddingDrawerRig,
  buildSolidAttentionChamberRig,
  buildSolidLogitSkylineRig,
  buildSolidMLPRig,
  buildSolidRMSNormRig,
  type CodeCrossRig,
  type EmbeddingDrawerRig,
  type SolidAttentionRig,
  type SolidLogitSkylineRig,
  type SolidMLPRig,
  type SolidRMSNormRig,
} from './solidChapterRigs'
import {
  buildMatrixWafer3DRig,
  type MatrixWafer3DRig,
} from './observatoryReal3D'
import {
  buildCh1CodeRig,
  buildCh2MatrixRig,
  buildCh3LookupRig,
  buildCh4NormRig,
  buildCh6PrismRig,
  buildCh7SkylineRig,
  buildKvCacheRig,
  buildScaleGhostRig,
  buildSignalPulseRig,
  type Ch1CodeRig,
  type Ch2MatrixRig,
  type Ch3LookupRig,
  type Ch4NormRig,
  type Ch6PrismRig,
  type Ch7SkylineRig,
  type KvCacheRig,
  type ScaleGhostRig,
  type SignalPulseRig,
} from './observatoryProps'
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
import { computeSoftmaxLogits, MATRIX_TOKENS, type HoverBlockInfo, type ObservatoryControlState } from './observatoryData'
import qwen3Cfg from '../../visualization/diagram/atlas/__fixtures__/Qwen_Qwen3-0.6B.json'
import deepseekCfg from '../../visualization/diagram/atlas/__fixtures__/deepseek-ai_DeepSeek-V2-Lite.json'
import vitCfg from '../../visualization/diagram/atlas/__fixtures__/google_vit-base-patch16-224.json'
import qwen25vlCfg from '../../visualization/diagram/atlas/__fixtures__/Qwen_Qwen2.5-VL-7B-Instruct.json'

registerAtlasBuilder(buildModelAtlas)

export interface AtlasObservatoryCanvasProps {
  /** Ref holding live scroll progress ∈ [0, 1]. ALL animations are pure functions of scroll progress! */
  progressRef: React.MutableRefObject<number>
  state: ObservatoryControlState
  onHoverBlock?: (info: HoverBlockInfo | null) => void
  onClickBlock?: (info: HoverBlockInfo & { openBits?: boolean }) => void
  onActiveDotChange?: (dotIdx: number, sumLanded: boolean) => void
}

type ShowcaseModelKey = 'qwen3' | 'deepseek' | 'vit' | 'qwen25vl'

const MODEL_FIXTURES: Record<ShowcaseModelKey, { id: string; cfg: Record<string, unknown> }> = {
  qwen3: { id: 'Qwen/Qwen3-0.6B', cfg: qwen3Cfg as Record<string, unknown> },
  deepseek: { id: 'deepseek-ai/DeepSeek-V2-Lite', cfg: deepseekCfg as Record<string, unknown> },
  vit: { id: 'google/vit-base-patch16-224', cfg: vitCfg as Record<string, unknown> },
  qwen25vl: { id: 'Qwen/Qwen2.5-VL-7B-Instruct', cfg: qwen25vlCfg as Record<string, unknown> },
}

// Slightly dramatic 3/4 optical bench camera angles (larger model presence!)
const CAM_HERO = new THREE.Vector3(-0.42, 0.20, 0.88).normalize()
const CAM_FACE = new THREE.Vector3(-0.14, 0.12, 0.98).normalize()
const CAM_MATRIX = new THREE.Vector3(-0.04, 0.02, 0.999).normalize()
const CAM_WIDE = new THREE.Vector3(-0.34, 0.22, 0.91).normalize()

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
  tileLinesMat: THREE.LineBasicMaterial | null
  predCanvas: { canvas: HTMLCanvasElement; texture: THREE.CanvasTexture } | null
  lastPredTemp: number
  // Bespoke Chapter 3D Rigs (100% procedural, Dark+Light parity)
  signalRig: SignalPulseRig
  ch1Rig: Ch1CodeRig
  ch2Rig: Ch2MatrixRig
  ch2Box: THREE.Box3
  ch3Rig: Ch3LookupRig | null
  ch4Rig: Ch4NormRig
  ch4Box: THREE.Box3
  ch5Tags: Array<{ mesh: THREE.Mesh; mat: THREE.MeshBasicMaterial }>
  ch5ArcGroup: THREE.Group
  ch5ArcMeshes: THREE.Mesh[]
  ch5ArcMats: THREE.MeshBasicMaterial[]
  ch5ArcCurves: THREE.QuadraticBezierCurve3[]
  ch5Packets: THREE.Mesh[]
  ch5PacketMats: THREE.MeshBasicMaterial[]
  lastArcKey: string
  kvRig: KvCacheRig
  ch6Rig: Ch6PrismRig
  scaleGhostRig: ScaleGhostRig
  ablationCube: THREE.Mesh
  ablationCubeMat: THREE.MeshBasicMaterial
  ch7Rig: Ch7SkylineRig
  // Solid Model-Matched Chapter Rigs (Universal Lock -> Zoom -> Fade -> Detail)
  codeDissolveRig: CodeCrossRig
  codeBox: THREE.Box3
  mlpCascadeRig: SolidMLPRig
  cascadeRing: THREE.Mesh
  cascadeRingMat: THREE.MeshBasicMaterial
  layerYByIdx: Map<number, number>
  layerYMin: number
  layerYMax: number
  sliceGroup: THREE.Group
  headerWafer: THREE.Mesh
  headerWaferMat: THREE.MeshPhysicalMaterial
  laserPlane: THREE.Mesh
  laserMat: THREE.ShaderMaterial
  brkLines: THREE.LineSegments
  brkMat: THREE.LineDashedMaterial
  sliceBadge: THREE.Mesh | null
  constellationGroup: THREE.Group
  constellationMats: Array<{ mat: THREE.Material & { opacity: number }; maxOpacity: number }>
  constellationLabels: THREE.Mesh[]
  constellationBox: THREE.Box3
  normEqGroup: THREE.Group
  normBars: THREE.Mesh[]
  normBarMats: THREE.MeshStandardMaterial[]
  ropeGroup: THREE.Group
  ropeRings: THREE.Mesh[]
  ropeBeads: THREE.Mesh[]
  ropeTicksMat: THREE.LineBasicMaterial
  ropeRadii: number[]
  attnArcGroup: THREE.Group
  attnArcSpan: number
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
  boxQkv: THREE.Box3
  boxMatrix: THREE.Box3
  boxRope: THREE.Box3
  boxScores: THREE.Box3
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

function clamp01(x: number): number {
  return Math.max(0, Math.min(1, x))
}

function activeActIndex(p: number): number {
  if (p < 0.09) return 0
  if (p < 0.19) return 1
  if (p < 0.33) return 2
  if (p < 0.44) return 3
  if (p < 0.54) return 4
  if (p < 0.70) return 5
  if (p < 0.82) return 6
  if (p < 0.91) return 7
  return 8
}

function resolveModelKey(p: number, st: ObservatoryControlState): ShowcaseModelKey {
  if (p >= 0.75 && p < 0.83) {
    if (st.familyMorph === 'moe') return 'deepseek'
    if (st.familyMorph === 'vision') return 'vit'
    if (st.familyMorph === 'vlm') return 'qwen25vl'
    return 'qwen3'
  }
  if (p >= 0.69 && p < 0.76 && st.ffnMode === 'moe') {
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
      return existing(['qkv_proj'])
    case 3:
      return existing(['input_tokens', 'tokenizer', 'embed_tokens', 'patch_embed'])
    case 4:
      return existing(['norm_1', 'residual_1'])
    case 5:
      return existing(['qkv_proj', 'qk_norm', 'rope', 'attn_scores_softmax', 'attn_context', 'o_proj', 'mla_q_proj', 'mla_kv_proj'])
    case 6: {
      const cascade = Array.from(atlas.flows.entries())
        .filter(([, f]) => f.kind === 'cascade')
        .map(([k]) => k)
      return existing(['norm_2', 'moe_router', 'moe_experts', 'ffn_gate_up', 'ffn_activation', 'ffn_down', 'ffn_fc1', 'ffn_fc2']).concat(cascade)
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
  weightDial: number,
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
    mesh.userData.hoverMeta = {
      name: blk.label?.text || blk.id,
      shape: blk.shape || '',
      dtype: blk.render === 'tokens' ? 'INT' : 'BF16',
      layerIdx: parseLayerIndex(blk.id),
    }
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
  let tileLinesMat: THREE.LineBasicMaterial | null = null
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
    tileLinesMat = reg.trackMat(new THREE.LineBasicMaterial({ color: isDark ? '#94a3b8' : '#5e6574', transparent: true, opacity: 0.72 }))
    root.add(new THREE.LineSegments(lg, tileLinesMat))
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
      /(qkv|_wq|_wk|_wv|q_|k_|v_|_q$|_k$|_v$|scores|softmax|ctx|attn|rope|qk_norm|o_proj|proj_o|kv_a|kv_b)/.test(b.id),
    boxHero,
  )
  const boxQkv = unionMatching(
    atlas,
    b =>
      (b.id.startsWith('tL0_') || b.id.startsWith('vL0_') || b.id.startsWith('L0_')) &&
      /(_wq$|_wk$|_wv$|_q$|_k$|_v$|_qkv$)/.test(b.id),
    boxAttn,
  )
  const matrixBlk =
    atlas.blocks.find(b => /^(tL0_|vL0_|L0_)h0_wq$/.test(b.id)) ??
    atlas.blocks.find(b => /^(tL0_|vL0_|L0_)(w_?up|w_?gate|fc1)/.test(b.id)) ??
    atlas.blocks.find(b => b.role === 'weight' && b.render === 'tensor') ??
    null
  const boxMatrix = matrixBlk
    ? new THREE.Box3(
        new THREE.Vector3(matrixBlk.x - matrixBlk.dx * 0.56, matrixBlk.y - matrixBlk.dy * 0.56 - 6.5, matrixBlk.z - matrixBlk.dz * 0.5),
        new THREE.Vector3(matrixBlk.x + matrixBlk.dx * 0.56, matrixBlk.y + matrixBlk.dy * 0.56 + 6.5, matrixBlk.z + matrixBlk.dz * 0.5 + 2.0),
      )
    : boxAttn.clone()
  const boxRope = unionMatching(
    atlas,
    b =>
      (b.id.startsWith('tL0_') || b.id.startsWith('vL0_') || b.id.startsWith('L0_')) &&
      /(_q$|_k$|_qkv$)/.test(b.id),
    boxAttn,
  )
  const boxScores = unionMatching(
    atlas,
    b =>
      (b.id.startsWith('tL0_') || b.id.startsWith('vL0_') || b.id.startsWith('L0_')) &&
      /(scores|softmax)$/.test(b.id),
    boxAttn,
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

  // ---------- BESPOKE PROP 2: Act 2 Elevated 3D Semantic Vector Constellation ----------
  const constellationGroup = new THREE.Group()
  const constellationMats: Array<{ mat: THREE.Material & { opacity: number }; maxOpacity: number }> = []
  const constellationLabels: THREE.Mesh[] = []
  const embedC = boxEmbed.getCenter(new THREE.Vector3())
  const weBlk = atlas.blockById.get('w_embed')
  const constScale = weBlk ? Math.max(2.15, Math.min(3.0, weBlk.dx * 0.043)) : 2.5
  const weTopY = weBlk ? weBlk.y + weBlk.dy * 0.5 : boxEmbed.max.y
  const outerRingR = 6.9
  const constAnchor = new THREE.Vector3(
    weBlk ? weBlk.x - weBlk.dx * 0.08 : embedC.x - 8,
    weTopY + outerRingR * constScale + 8.6,
    (weBlk ? weBlk.z : embedC.z) + 1.5,
  )
  constellationGroup.position.copy(constAnchor)
  constellationGroup.scale.setScalar(constScale)

  const gridInk = isDark ? '#5A677D' : '#858D9D'
  const ringInk = isDark ? '#435066' : '#A9A396'
  const franceCol = TENSOR_ROLES.adapter.color[isDark ? 'dark' : 'light']
  const parisCol = TENSOR_ROLES.agg.color[isDark ? 'dark' : 'light']
  const actCol = TENSOR_ROLES.act.color[isDark ? 'dark' : 'light']
  const weightCol = TENSOR_ROLES.weight.color[isDark ? 'dark' : 'light']

  // Subtle recessed optical coordinate polar disc + cosine similarity rings
  const discGeo = reg.trackGeo(new THREE.CircleGeometry(6.9, 64))
  const discMat = reg.trackMat(
    new THREE.MeshBasicMaterial({
      color: isDark ? '#141923' : '#FAF8F3',
      transparent: true,
      opacity: 0,
      side: THREE.DoubleSide,
      depthWrite: false,
    }),
  )
  const disc = new THREE.Mesh(discGeo, discMat)
  disc.position.z = -1.4
  disc.renderOrder = 3
  constellationGroup.add(disc)
  constellationMats.push({ mat: discMat, maxOpacity: isDark ? 0.42 : 0.50 })

  for (const r of [3.2, 5.2, 6.9]) {
    const rGeo = reg.trackGeo(new THREE.RingGeometry(r - 0.045, r + 0.045, 72))
    const rMat = reg.trackMat(
      new THREE.MeshBasicMaterial({
        color: r === 6.9 ? gridInk : ringInk,
        transparent: true,
        opacity: 0,
        side: THREE.DoubleSide,
        depthWrite: false,
      }),
    )
    const rMesh = new THREE.Mesh(rGeo, rMat)
    rMesh.position.z = -1.35
    rMesh.renderOrder = 4
    constellationGroup.add(rMesh)
    constellationMats.push({ mat: rMat, maxOpacity: r === 6.9 ? 0.65 : 0.40 })
  }

  // Crisp graduated crosshair axes
  const axisVerts: number[] = [
    -7.4, 0, -1.3, 7.4, 0, -1.3,
    0, -4.6, -1.3, 0, 4.6, -1.3,
  ]
  for (let tx = -6; tx <= 6; tx += 2) {
    if (tx === 0) continue
    axisVerts.push(tx, -0.18, -1.3, tx, 0.18, -1.3)
  }
  for (let ty = -4; ty <= 4; ty += 2) {
    if (ty === 0) continue
    axisVerts.push(-0.18, ty, -1.3, 0.18, ty, -1.3)
  }
  const axisGeo = reg.trackGeo(new THREE.BufferGeometry())
  axisGeo.setAttribute('position', new THREE.Float32BufferAttribute(axisVerts, 3))
  const axisMat = reg.trackMat(new THREE.LineBasicMaterial({ color: gridInk, transparent: true, opacity: 0, depthWrite: false }))
  const axisLines = new THREE.LineSegments(axisGeo, axisMat)
  axisLines.renderOrder = 4
  constellationGroup.add(axisLines)
  constellationMats.push({ mat: axisMat, maxOpacity: 0.52 })

  // Clean dashed leader tether linking origin "France" straight down into W_E matrix top edge
  const tetherDropLocal = -((constAnchor.y - weTopY) / constScale)
  const tetherGeo = reg.trackGeo(
    new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, -0.75, 0),
      new THREE.Vector3(0, tetherDropLocal, -1.5 / constScale),
    ]),
  )
  const tetherMat = reg.trackMat(
    new THREE.LineDashedMaterial({
      color: franceCol,
      dashSize: 0.45,
      gapSize: 0.30,
      transparent: true,
      opacity: 0,
      depthWrite: false,
    }),
  )
  const tether = new THREE.Line(tetherGeo, tetherMat)
  tether.computeLineDistances()
  tether.renderOrder = 5
  constellationGroup.add(tether)
  constellationMats.push({ mat: tetherMat, maxOpacity: 0.72 })

  const pinGeo = reg.trackGeo(new THREE.RingGeometry(0.32, 0.52, 24))
  const pinMat = reg.trackMat(
    new THREE.MeshBasicMaterial({ color: franceCol, transparent: true, opacity: 0, side: THREE.DoubleSide, depthWrite: false }),
  )
  const pin = new THREE.Mesh(pinGeo, pinMat)
  pin.rotation.x = -Math.PI / 2
  pin.position.set(0, tetherDropLocal + 0.04, -1.5 / constScale)
  pin.renderOrder = 5
  constellationGroup.add(pin)
  constellationMats.push({ mat: pinMat, maxOpacity: 0.80 })

  // Well-separated 3D vector nodes with explicit non-overlapping label offsets
  const vecNodes: Array<{ label: string; pos: THREE.Vector3; lblOff: THREE.Vector3; col: string; radius: number }> = [
    { label: 'France', pos: new THREE.Vector3(0, 0, 0), lblOff: new THREE.Vector3(0, -1.35, 0.25), col: franceCol, radius: 0.62 },
    { label: 'Paris', pos: new THREE.Vector3(3.8, 2.55, 0.75), lblOff: new THREE.Vector3(0, 1.25, 0.2), col: parisCol, radius: 0.54 },
    { label: 'Europe', pos: new THREE.Vector3(-4.65, 2.35, -0.45), lblOff: new THREE.Vector3(0, 1.25, 0.2), col: actCol, radius: 0.48 },
    { label: 'capital', pos: new THREE.Vector3(5.6, -0.35, -0.55), lblOff: new THREE.Vector3(0, -1.2, 0.2), col: actCol, radius: 0.46 },
    { label: 'Lyon', pos: new THREE.Vector3(1.85, -2.55, 0.9), lblOff: new THREE.Vector3(0, -1.2, 0.2), col: weightCol, radius: 0.46 },
  ]

  const rayCylGeo = reg.trackGeo(new THREE.CylinderGeometry(1, 1, 1, 10, 1))
  const rayUp = new THREE.Vector3(0, 1, 0)
  const haloGeo = reg.trackGeo(new THREE.RingGeometry(0.76, 0.92, 32))

  vecNodes.forEach((n, i) => {
    const om = reg.trackMat(
      new THREE.MeshStandardMaterial({
        color: n.col,
        emissive: n.col,
        emissiveIntensity: isDark ? 0.42 : 0.16,
        roughness: 0.24,
        metalness: 0.18,
        transparent: true,
        opacity: 0,
      }),
    )
    const orb = new THREE.Mesh(reg.trackGeo(new THREE.SphereGeometry(n.radius, 24, 18)), om)
    orb.position.copy(n.pos)
    orb.renderOrder = 8
    constellationGroup.add(orb)
    constellationMats.push({ mat: om, maxOpacity: 0.96 })

    if (i <= 1) {
      const hm = reg.trackMat(
        new THREE.MeshBasicMaterial({
          color: n.col,
          transparent: true,
          opacity: 0,
          side: THREE.DoubleSide,
          depthWrite: false,
          toneMapped: false,
        }),
      )
      const ring = new THREE.Mesh(haloGeo, hm)
      ring.scale.setScalar(i === 0 ? 1.15 : 1.0)
      ring.position.copy(n.pos)
      ring.renderOrder = 7
      constellationGroup.add(ring)
      constellationMats.push({ mat: hm, maxOpacity: 0.68 })
      constellationLabels.push(ring)
    }

    if (i > 0) {
      const diff = n.pos.clone().sub(vecNodes[0].pos)
      const len = diff.length()
      const rayRadius = i === 1 ? 0.105 : 0.068
      const rm = reg.trackMat(
        new THREE.MeshBasicMaterial({
          color: n.col,
          transparent: true,
          opacity: 0,
          depthWrite: false,
          toneMapped: false,
        }),
      )
      const cyl = new THREE.Mesh(rayCylGeo, rm)
      cyl.scale.set(rayRadius, len, rayRadius)
      cyl.position.copy(vecNodes[0].pos).addScaledVector(diff, 0.5)
      cyl.quaternion.setFromUnitVectors(rayUp, diff.normalize())
      cyl.renderOrder = 6
      constellationGroup.add(cyl)
      constellationMats.push({ mat: rm, maxOpacity: i === 1 ? 0.88 : 0.68 })
    }

    const lbl = createShowcaseTextPlane(reg, n.label, {
      height: i === 0 ? 1.06 : 0.96,
      color: isDark ? '#F0F2F5' : '#14161A',
      bg: isDark ? 'rgba(15, 18, 24, 0.94)' : 'rgba(255, 255, 255, 0.96)',
      border: n.col,
      weight: 650,
      mono: true,
      align: 'center',
    })
    if (lbl) {
      lbl.position.copy(n.pos).add(n.lblOff)
      lbl.renderOrder = 14
      ;(lbl.material as THREE.MeshBasicMaterial).depthTest = false
      constellationGroup.add(lbl)
      constellationMats.push({ mat: lbl.material as THREE.MeshBasicMaterial, maxOpacity: 0.98 })
      constellationLabels.push(lbl)
    }
  })

  const constCap = createShowcaseTextPlane(reg, 'illustrative slice · cos(France, Paris) ≈ 0.84', {
    height: 0.78,
    color: isDark ? '#B0BCCC' : '#434A58',
    bg: isDark ? 'rgba(15, 18, 24, 0.90)' : 'rgba(255, 255, 255, 0.94)',
    border: isDark ? '#2E3442' : '#DCD7CC',
    weight: 550,
    mono: true,
    align: 'center',
  })
  if (constCap) {
    constCap.position.set(0, 7.95, 0)
    constCap.renderOrder = 14
    ;(constCap.material as THREE.MeshBasicMaterial).depthTest = false
    constellationGroup.add(constCap)
    constellationMats.push({ mat: constCap.material as THREE.MeshBasicMaterial, maxOpacity: 0.94 })
    constellationLabels.push(constCap)
  }

  const constellationBox = new THREE.Box3(
    new THREE.Vector3(constAnchor.x - 8.2 * constScale, weTopY - 2, constAnchor.z - 4 * constScale),
    new THREE.Vector3(constAnchor.x + 8.6 * constScale, constAnchor.y + 8.9 * constScale, constAnchor.z + 4 * constScale),
  )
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

  // ---------- BESPOKE PROP 4: Act 4 Precision Optical RoPE Gimbal around Q/K + Anchored Attention Arcs ----------
  const ropeGroup = new THREE.Group()
  const ropeC = boxRope.getCenter(new THREE.Vector3())
  const ropeSz = boxRope.getSize(new THREE.Vector3())
  const scoresC = boxScores.getCenter(new THREE.Vector3())
  const scoresSz = boxScores.getSize(new THREE.Vector3())
  const ropeRadius = Math.max(5.8, Math.min(10.5, Math.max(ropeSz.x, ropeSz.y) * 0.56))
  ropeGroup.position.set(ropeC.x, ropeC.y, ropeC.z + ropeSz.z * 0.16)
  const ropeColor = TENSOR_ROLES.agg.color[isDark ? 'dark' : 'light']
  const ropeRings: THREE.Mesh[] = []
  const ropeBeads: THREE.Mesh[] = []
  const ropeRadii: number[] = []
  const beadGeo = reg.trackGeo(new THREE.SphereGeometry(0.32, 16, 12))
  for (let r = 0; r < 2; r++) {
    const rad = ropeRadius + r * 1.45
    ropeRadii.push(rad)
    const rg = reg.trackGeo(new THREE.TorusGeometry(rad, r === 0 ? 0.12 : 0.085, 12, 96))
    const rm = reg.trackMat(
      new THREE.MeshStandardMaterial({
        color: ropeColor,
        emissive: ropeColor,
        emissiveIntensity: isDark ? 0.45 : 0.2,
        roughness: 0.28,
        metalness: 0.65,
        transparent: true,
        opacity: 0,
        depthWrite: false,
      }),
    )
    const mesh = new THREE.Mesh(rg, rm)
    mesh.rotation.set(r === 0 ? 0.22 : -0.32, r === 0 ? 0.35 : -0.45, 0)
    mesh.visible = false
    mesh.renderOrder = 6
    const bm = reg.trackMat(
      new THREE.MeshBasicMaterial({
        color: isDark ? '#FFE2A8' : '#7A3806',
        transparent: true,
        opacity: 0,
        depthWrite: false,
        toneMapped: false,
      }),
    )
    const bead = new THREE.Mesh(beadGeo, bm)
    bead.position.set(rad, 0, 0)
    mesh.add(bead)
    ropeGroup.add(mesh)
    ropeRings.push(mesh)
    ropeBeads.push(bead)
  }

  // Graduated phase ticks around outer ring so RoPE reads as a precision rotary dial
  const outerR = ropeRadius + 1.45
  const tickPts: number[] = []
  for (let i = 0; i < 24; i++) {
    const a = (i / 24) * Math.PI * 2
    const len = i % 6 === 0 ? 0.65 : 0.34
    tickPts.push(
      Math.cos(a) * (outerR + 0.16), Math.sin(a) * (outerR + 0.16), 0,
      Math.cos(a) * (outerR + 0.16 + len), Math.sin(a) * (outerR + 0.16 + len), 0,
    )
  }
  const tickGeo = reg.trackGeo(new THREE.BufferGeometry())
  tickGeo.setAttribute('position', new THREE.Float32BufferAttribute(tickPts, 3))
  const ropeTicksMat = reg.trackMat(
    new THREE.LineBasicMaterial({ color: ropeColor, transparent: true, opacity: 0, depthWrite: false }),
  )
  const ropeTicks = new THREE.LineSegments(tickGeo, ropeTicksMat)
  ropeTicks.rotation.copy(ropeRings[1].rotation)
  ropeTicks.renderOrder = 6
  ropeGroup.add(ropeTicks)
  root.add(ropeGroup)

  const attnArcGroup = new THREE.Group()
  // Anchor arcs neatly along the bottom front edge of Q·K^T / Softmax instead of cutting through blocks
  attnArcGroup.position.set(scoresC.x, boxScores.min.y - 0.85, boxScores.max.z + 0.8)
  const attnArcSpan = Math.max(8, Math.min(20, scoresSz.x * 0.72))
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
    line.renderOrder = 7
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

  // ---------- BESPOKE PROP 6: Living Instanced Signal Pulses + Upgraded Ch 01–07 3D Rigs ----------
  const outC = boxOut.getCenter(new THREE.Vector3())
  const normRigC = boxNorm.getCenter(new THREE.Vector3())
  const ffnRigC = boxFfn.getCenter(new THREE.Vector3())
  const weForRig = atlas.blockById.get('w_embed')
  const signalPts = [
    new THREE.Vector3(weForRig ? weForRig.x : center.x, atlas.bounds.max.y, center.z + 2),
    new THREE.Vector3(normRigC.x + 2, normRigC.y, normRigC.z + 2.5),
    new THREE.Vector3(boxAttn.getCenter(new THREE.Vector3()).x + 4, boxAttn.getCenter(new THREE.Vector3()).y, center.z + 3),
    new THREE.Vector3(ffnRigC.x + 3, ffnRigC.y, center.z + 2.5),
    new THREE.Vector3(outC.x + 3, outC.y, center.z + 2),
  ]
  const signalRig = buildSignalPulseRig(reg, signalPts, isDark)
  root.add(signalRig.mesh)

  // Ch 01: Translucent Glass Code Plane + Amber Scan Line + Cobalt Particle Stream
  const ch1Rig = buildCh1CodeRig(
    reg,
    new THREE.Vector3(center.x - size.x * 0.26, center.y + size.y * 0.14, atlas.bounds.max.z + 18),
    isDark,
  )
  root.add(ch1Rig.group)

  // Ch 02: True 3D Perspective-Angled Beveled W_Q Wafer + Floating INPUT Tiles + Sum Node
  const ch2Anchor = new THREE.Vector3(center.x, center.y + size.y * 0.12, atlas.bounds.max.z + 12)
  const ch2Rig = buildCh2MatrixRig(reg, ch2Anchor, weightDial, isDark)
  root.add(ch2Rig.group)
  const ch2Box = new THREE.Box3(
    new THREE.Vector3(ch2Anchor.x - 19, ch2Anchor.y - 9.5, ch2Anchor.z - 4),
    new THREE.Vector3(ch2Anchor.x + 25.5, ch2Anchor.y + 13.5, ch2Anchor.z + 4),
  )

  // Ch 03: Large Token Tiles + Vertical Cyan Lookup Beams + Piano-Key Rows on W_E
  const ch3Rig = weForRig ? buildCh3LookupRig(reg, weForRig, isDark) : null
  if (ch3Rig) root.add(ch3Rig.group)

  // Ch 04: Spiky->Balanced Bars + Amber RMSNorm Aperture Ring + Right-Flank Cyan Bypass Conduit
  const ch4Anchor = new THREE.Vector3(normRigC.x + 2, normRigC.y - 1.5, normRigC.z + 6.4)
  const ch4Rig = buildCh4NormRig(reg, ch4Anchor, isDark)
  root.add(ch4Rig.group)
  const ch4Box = new THREE.Box3(
    new THREE.Vector3(ch4Anchor.x - 11, ch4Anchor.y - 12, ch4Anchor.z - 4),
    new THREE.Vector3(ch4Anchor.x + 14.5, ch4Anchor.y + 11.5, ch4Anchor.z + 5),
  )

  // Ch 05: Minimal Billboarded W_Q / W_K / W_V / RoPE Tags + Thick Curved 3D Spotlight Arcs
  const ch5Tags: BuiltShowcase['ch5Tags'] = []
  const tagSpecs: Array<{ match: RegExp; text: string; col: string; dx: number; dy: number }> = [
    { match: /^(tL0_|L0_)h0_wq$/, text: 'W_Q · Query', col: TENSOR_ROLES.weight.color[isDark ? 'dark' : 'light'], dx: -4, dy: 0 },
    { match: /^(tL0_|L0_)h0_wk$/, text: 'W_K · Key', col: TENSOR_ROLES.weight.color[isDark ? 'dark' : 'light'], dx: -4, dy: 0 },
    { match: /^(tL0_|L0_)h0_wv$/, text: 'W_V · Value', col: TENSOR_ROLES.weight.color[isDark ? 'dark' : 'light'], dx: -4, dy: 0 },
    { match: /^(tL0_|L0_)h0_q$/, text: 'RoPE θ', col: TENSOR_ROLES.agg.color[isDark ? 'dark' : 'light'], dx: 4.5, dy: 2.8 },
  ]
  for (const ts of tagSpecs) {
    const blk = atlas.blocks.find(b => ts.match.test(b.id))
    if (!blk) continue
    const mesh = createShowcaseTextPlane(reg, ts.text, {
      height: 1.55,
      color: isDark ? '#F0F2F5' : '#14161A',
      bg: isDark ? 'rgba(13, 18, 26, 0.94)' : 'rgba(255, 255, 255, 0.96)',
      border: ts.col,
      weight: 680,
      mono: true,
      align: 'center',
    })
    if (!mesh) continue
    mesh.position.set(blk.x + ts.dx, blk.y + ts.dy, blk.z + blk.dz * 0.5 + 2.8)
    mesh.renderOrder = 16
    const mat = mesh.material as THREE.MeshBasicMaterial
    mat.depthTest = false
    mat.opacity = 0
    mesh.visible = false
    root.add(mesh)
    ch5Tags.push({ mesh, mat })
  }

  const ch5ArcGroup = new THREE.Group()
  ch5ArcGroup.position.set(boxScores.getCenter(new THREE.Vector3()).x, boxScores.max.y + 1.6, boxScores.max.z + 4.8)
  const ch5ArcMeshes: THREE.Mesh[] = []
  const ch5ArcMats: THREE.MeshBasicMaterial[] = []
  const ch5ArcCurves: THREE.QuadraticBezierCurve3[] = []
  const ch5Packets: THREE.Mesh[] = []
  const ch5PacketMats: THREE.MeshBasicMaterial[] = []
  const pktGeoArc = reg.trackGeo(new THREE.SphereGeometry(0.32, 12, 10))
  for (let k = 0; k < 6; k++) {
    const c = new THREE.QuadraticBezierCurve3(new THREE.Vector3(), new THREE.Vector3(0, 3, 2), new THREE.Vector3(1, 0, 0))
    ch5ArcCurves.push(c)
    const am = reg.trackMat(
      new THREE.MeshBasicMaterial({ color: TENSOR_ROLES.act.color[isDark ? 'dark' : 'light'], transparent: true, opacity: 0, depthWrite: false, toneMapped: false }),
    )
    const m = new THREE.Mesh(reg.trackGeo(new THREE.TubeGeometry(c, 22, 0.14, 8, false)), am)
    m.visible = false
    m.renderOrder = 11
    ch5ArcGroup.add(m)
    ch5ArcMeshes.push(m)
    ch5ArcMats.push(am)

    const pm = reg.trackMat(
      new THREE.MeshBasicMaterial({ color: isDark ? '#FFE2A8' : '#0B7285', transparent: true, opacity: 0, depthWrite: false, toneMapped: false }),
    )
    const pkt = new THREE.Mesh(pktGeoArc, pm)
    pkt.visible = false
    pkt.renderOrder = 12
    ch5ArcGroup.add(pkt)
    ch5Packets.push(pkt)
    ch5PacketMats.push(pm)
  }
  root.add(ch5ArcGroup)

  // Ch 05 KV Cache growth bar next to W_K / W_V
  const kvRig = buildKvCacheRig(
    reg,
    new THREE.Vector3(boxQkv.max.x + 5.0, boxQkv.min.y, boxQkv.max.z + 1.2),
    isDark,
  )
  root.add(kvRig.group)

  // Ch 06: 3× Expanding Cyan Prism + Shimmering Amber SiLU Gate Plane
  const ch6Rig = buildCh6PrismRig(reg, new THREE.Vector3(ffnRigC.x, ffnRigC.y, ffnRigC.z + 2.5), isDark)
  root.add(ch6Rig.group)

  // Ch 06: Proportional Scale Ghost Silhouettes (Qwen3-30B-A3B & DeepSeek-V3)
  const scaleGhostRig = buildScaleGhostRig(reg, atlas.bounds, isDark)
  root.add(scaleGhostRig.group)

  // Ch 06: Single-weight ablation red flash cube
  const ablationCubeMat = reg.trackMat(
    new THREE.MeshBasicMaterial({ color: '#FB7185', transparent: true, opacity: 0, depthWrite: false, toneMapped: false }),
  )
  const ablationCube = new THREE.Mesh(reg.trackGeo(new THREE.BoxGeometry(3.2, 3.2, 3.2)), ablationCubeMat)
  ablationCube.position.set(matrixBlk ? matrixBlk.x : ffnRigC.x, matrixBlk ? matrixBlk.y : ffnRigC.y, (matrixBlk ? matrixBlk.z : ffnRigC.z) + 3.0)
  ablationCube.visible = false
  root.add(ablationCube)

  // Ch 07: Monumental Right-Stage 3D Probability Skyline (replaced by isolatedScene LogitSkylineRig)
  const ch7Anchor = new THREE.Vector3(outC.x - 1, boxOut.min.y - 1.5, outC.z + 22)
  const ch7Rig = buildCh7SkylineRig(reg, ch7Anchor, temperature, isDark)
  ch7Rig.group.visible = false
  root.add(ch7Rig.group)

  // REAL Three.js & GLSL Chapter Rigs mounted in tower space (Ch 01, 03, 06)
  // Place Ch 01 slab cleanly in front-left of the spire so zoomed camera frames 100% unclipped legible code + spire right!
  const codeAnchor = new THREE.Vector3(center.x - size.x * 0.16, center.y + size.y * 0.14, atlas.bounds.max.z + 40)
  const codeDissolveRig = buildCodeCrossRig(reg, codeAnchor, isDark)
  root.add(codeDissolveRig.group)
  const codeBox = new THREE.Box3(
    new THREE.Vector3(codeAnchor.x - 42, codeAnchor.y - 28, codeAnchor.z - 6),
    new THREE.Vector3(codeAnchor.x + 68, codeAnchor.y + 30, codeAnchor.z + 8),
  )
  const mlpCascadeRig = buildSolidMLPRig(reg, boxFfn, isDark)
  root.add(mlpCascadeRig.group)

  // Compute exact world-Y centroid per layerIdx so halo ring hugs the blazing Amber layer pixel-for-pixel!
  const layerBuckets = new Map<number, { sum: number; count: number }>()
  let layerYMin = Infinity
  let layerYMax = -Infinity
  for (const rt of blocks.values()) {
    if (rt.layerIdx !== null) {
      layerYMin = Math.min(layerYMin, rt.basePos.y)
      layerYMax = Math.max(layerYMax, rt.basePos.y)
      const prev = layerBuckets.get(rt.layerIdx) ?? { sum: 0, count: 0 }
      prev.sum += rt.basePos.y
      prev.count += 1
      layerBuckets.set(rt.layerIdx, prev)
    }
  }
  const layerYByIdx = new Map<number, number>()
  for (const [li, acc] of layerBuckets) {
    layerYByIdx.set(li, acc.sum / Math.max(1, acc.count))
  }
  if (!Number.isFinite(layerYMin) || !Number.isFinite(layerYMax)) {
    layerYMin = atlas.bounds.min.y + 12
    layerYMax = atlas.bounds.max.y - 12
  }
  const cascadeRingMat = reg.trackMat(
    new THREE.MeshBasicMaterial({
      color: isDark ? 0x38d3e8 : 0x0b7285,
      transparent: true,
      opacity: 0,
      blending: isDark ? THREE.AdditiveBlending : THREE.NormalBlending,
      side: THREE.DoubleSide,
      depthWrite: false,
      toneMapped: false,
    }),
  )
  const cascadeRing = new THREE.Mesh(
    reg.trackGeo(new THREE.BoxGeometry(5.6, 0.72, 0.72)),
    cascadeRingMat,
  )
  cascadeRing.position.set(atlas.bounds.max.x + 2.8, layerYMax, center.z)
  cascadeRing.renderOrder = 16
  cascadeRing.visible = false
  root.add(cascadeRing)

  // Keep legacy placeholders hidden (replaced by ch7Rig)
  const skylineGroup = new THREE.Group()
  const skylineMesh = new THREE.InstancedMesh(reg.trackGeo(new THREE.BoxGeometry(1, 1, 1)), reg.trackMat(new THREE.MeshStandardMaterial({ transparent: true, opacity: 0 })), 1)
  const skyMat = skylineMesh.material as THREE.MeshStandardMaterial
  const skylineLabel: THREE.Mesh | null = null
  skylineGroup.visible = false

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
    tileLinesMat,
    predCanvas,
    lastPredTemp: temperature,
    signalRig,
    ch1Rig,
    ch2Rig,
    ch2Box,
    ch3Rig,
    ch4Rig,
    ch4Box,
    ch5Tags,
    ch5ArcGroup,
    ch5ArcMeshes,
    ch5ArcMats,
    ch5ArcCurves,
    ch5Packets,
    ch5PacketMats,
    lastArcKey: '',
    kvRig,
    ch6Rig,
    scaleGhostRig,
    ablationCube,
    ablationCubeMat,
    ch7Rig,
    codeDissolveRig,
    codeBox,
    mlpCascadeRig,
    cascadeRing,
    cascadeRingMat,
    layerYByIdx,
    layerYMin,
    layerYMax,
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
    constellationLabels,
    constellationBox,
    normEqGroup,
    normBars,
    normBarMats,
    ropeGroup,
    ropeRings,
    ropeBeads,
    ropeTicksMat,
    ropeRadii,
    attnArcGroup,
    attnArcSpan,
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
    boxQkv,
    boxMatrix,
    boxRope,
    boxScores,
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
  onHoverBlock,
  onClickBlock,
  onActiveDotChange,
}: AtlasObservatoryCanvasProps) {
  const mountRef = useRef<HTMLDivElement>(null)
  const stateRef = useRef<ObservatoryControlState>(state)
  const hoverCbRef = useRef(onHoverBlock)
  const clickCbRef = useRef(onClickBlock)
  const dotCbRef = useRef(onActiveDotChange)
  const [webglUnavailable, setWebglUnavailable] = useState(false)

  useEffect(() => {
    stateRef.current = state
  }, [state])
  useEffect(() => {
    hoverCbRef.current = onHoverBlock
    clickCbRef.current = onClickBlock
    dotCbRef.current = onActiveDotChange
  }, [onHoverBlock, onClickBlock, onActiveDotChange])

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

    // Dedicated HARD-ISOLATED Three.js Scene for Ch 02 (Matrix Wafer + 16 3D Bits), Ch 04 (RMSNorm Torus), & Ch 07 (Skyline)!
    // Mathematically guarantees ZERO poking tower slabs / window-blind bars behind those chapters!
    const isolatedScene = new THREE.Scene()
    const isoCam = new THREE.PerspectiveCamera(34, initSz.w / initSz.h, 0.2, 120)
    const isoAmb = new THREE.AmbientLight('#ffffff', 0.85)
    const isoKey = new THREE.DirectionalLight('#ffe4bc', 1.65)
    isoKey.position.set(6, 12, 10)
    const isoFill = new THREE.DirectionalLight('#9ec0f2', 0.72)
    isoFill.position.set(-8, 4, 8)
    isolatedScene.add(isoAmb, isoKey, isoFill)
    let isoDatum: { lines: THREE.LineSegments; mat: THREE.LineBasicMaterial } | null = null
    let matrixWaferRig: MatrixWafer3DRig | null = null
    let embedDrawerRig: EmbeddingDrawerRig | null = null
    let rmsNormRig: SolidRMSNormRig | null = null
    let attnChamberRig: SolidAttentionRig | null = null
    let logitSkylineRig: SolidLogitSkylineRig | null = null

    const rebuildIsolatedRigs = (isDark: boolean, dial: number) => {
      if (isoDatum) {
        isolatedScene.remove(isoDatum.lines)
        isoDatum.lines.geometry.dispose()
        isoDatum.mat.dispose()
      }
      if (matrixWaferRig) { isolatedScene.remove(matrixWaferRig.group); matrixWaferRig.dispose() }
      if (embedDrawerRig) { isolatedScene.remove(embedDrawerRig.group); embedDrawerRig.dispose() }
      if (rmsNormRig) { isolatedScene.remove(rmsNormRig.group); rmsNormRig.dispose() }
      if (attnChamberRig) { isolatedScene.remove(attnChamberRig.group); attnChamberRig.dispose() }
      if (logitSkylineRig) { isolatedScene.remove(logitSkylineRig.group); logitSkylineRig.dispose() }
      isoDatum = buildOpticalDatumGrid(new THREE.Vector3(0, -3.2, 0), 32, 18, isDark)
      isolatedScene.add(isoDatum.lines)
      matrixWaferRig = buildMatrixWafer3DRig(dial, isDark)
      isolatedScene.add(matrixWaferRig.group)
      embedDrawerRig = buildEmbeddingDrawerRig(isDark)
      isolatedScene.add(embedDrawerRig.group)
      rmsNormRig = buildSolidRMSNormRig(isDark)
      isolatedScene.add(rmsNormRig.group)
      attnChamberRig = buildSolidAttentionChamberRig(isDark)
      isolatedScene.add(attnChamberRig.group)
      logitSkylineRig = buildSolidLogitSkylineRig(isDark)
      isolatedScene.add(logitSkylineRig.group)
    }

    const loadModel = (key: ShowcaseModelKey, isDark: boolean, temperature: number, weightDial: number) => {
      if (content) {
        content.codeDissolveRig.dispose()
        content.mlpCascadeRig.dispose()
        scene.remove(content.root)
        content.lightMap.dispose()
        content.reg.disposeAll()
        content = null
      }
      content = buildShowcase(renderer, key, isDark, temperature, weightDial)
      scene.add(content.root)
      if (lastTheme !== (isDark ? 'dark' : 'light')) {
        rebuildIsolatedRigs(isDark, weightDial)
      }
      currentModelKey = key
      lastTheme = isDark ? 'dark' : 'light'
      const pal = isDark ? OBSERVATORY_STAGE_PALETTE.dark : OBSERVATORY_STAGE_PALETTE.light
      domeMat.uniforms.uCenterColor.value.set(pal.domeCenter)
      domeMat.uniforms.uEdgeColor.value.set(pal.domeEdge)
      domeMat.uniforms.uRimColor.value.set(isDark ? '#F2A93B' : '#E7C99E')
      domeMat.uniforms.uIsDark.value = isDark ? 1.0 : 0.0
      renderer.setClearColor(isDark ? SHOWCASE_DARK_BG : SHOWCASE_LIGHT_BG, 1)
    }

    loadModel('qwen3', stateRef.current.theme === 'dark', stateRef.current.temperature, stateRef.current.weightDial)

    let pointerX = 0
    let pointerY = 0
    let pointerClientX = 0
    let pointerClientY = 0
    let pointerInside = false
    let pointerOverUi = false
    const raycaster = new THREE.Raycaster()
    const ndc = new THREE.Vector2()
    let lastHoverName = ''
    let lastHoverCheck = 0
    let lastScrollMs = -9999
    let lastLoopPulse = stateRef.current.loopPulse
    let loopFlashStart = -9999
    let lastBpTrigger = stateRef.current.backpropTrigger
    let bpStartMs = performance.now()
    let lastDotIdx = -99
    let lastSumLanded = false

    const onScrollClear = () => {
      lastScrollMs = performance.now()
      if (lastHoverName) {
        lastHoverName = ''
        hoverCbRef.current?.(null)
      }
    }
    window.addEventListener('scroll', onScrollClear, { passive: true })

    const onPointerMove = (e: PointerEvent) => {
      pointerX = (e.clientX / Math.max(1, window.innerWidth)) * 2 - 1
      pointerY = (e.clientY / Math.max(1, window.innerHeight)) * 2 - 1
      pointerClientX = e.clientX
      pointerClientY = e.clientY
      pointerInside = true
      const tgt = e.target as HTMLElement | null
      pointerOverUi = Boolean(tgt && tgt.closest('button, a, input, textarea, select, form, header, .obs-card, .obs-hero-col, .obs-pinned-card-wrap, .obs-launchpad, [role="dialog"]'))
      if (pointerOverUi && lastHoverName) {
        lastHoverName = ''
        hoverCbRef.current?.(null)
      }
    }
    const onPointerLeave = () => {
      pointerInside = false
      if (lastHoverName) {
        lastHoverName = ''
        hoverCbRef.current?.(null)
      }
    }
    const onCanvasClick = (e: MouseEvent) => {
      const target = e.target as HTMLElement | null
      if (target && target.closest('button, a, input, textarea, select, form, [role="dialog"]')) return
      const curAct = activeActIndex(progressRef.current)
      if (!content || curAct >= 8) return
      ndc.set((e.clientX / Math.max(1, window.innerWidth)) * 2 - 1, -((e.clientY - 56) / Math.max(1, window.innerHeight - 56)) * 2 + 1)
      if (curAct === 2 && matrixWaferRig && matrixWaferRig.waferGroup.visible) {
        raycaster.setFromCamera(ndc, isoCam)
        const hits2 = raycaster.intersectObjects(matrixWaferRig.waferGroup.children, true)
        const meta2 = hits2.find(h => h.object.userData?.hoverMeta)?.object.userData.hoverMeta
        if (meta2) {
          clickCbRef.current?.({
            name: meta2.name,
            shape: meta2.shape,
            dtype: meta2.dtype,
            layerIdx: 0,
            x: e.clientX,
            y: e.clientY,
            openBits: Boolean(meta2.openBits),
          })
        }
        return
      }
      raycaster.setFromCamera(ndc, camera)
      const targets: THREE.Object3D[] = []
      for (const rt of content.blocks.values()) {
        if (rt.mesh.visible && rt.dim < 0.85) targets.push(rt.mesh)
      }
      const hits = raycaster.intersectObjects(targets, false)
      const hitMeta = hits.find(h => h.object.userData?.hoverMeta)?.object.userData.hoverMeta
      if (hitMeta) {
        clickCbRef.current?.({
          name: hitMeta.name,
          shape: hitMeta.shape,
          dtype: hitMeta.dtype,
          layerIdx: hitMeta.layerIdx ?? null,
          x: e.clientX,
          y: e.clientY,
          openBits: Boolean(hitMeta.openBits),
        })
      }
    }
    window.addEventListener('pointermove', onPointerMove, { passive: true })
    window.addEventListener('pointerleave', onPointerLeave)
    window.addEventListener('click', onCanvasClick)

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

    // Continuous centripetal Catmull-Rom camera directors (zero discrete snaps!)
    let renderedP = progressRef.current
    const towerDirector = new ContinuousCameraDirector([
      { t: 0, position: new THREE.Vector3(0, 0, 120), lookAt: new THREE.Vector3(0, 0, 0), fov: 34 },
      { t: 1, position: new THREE.Vector3(0, 0, 120), lookAt: new THREE.Vector3(0, 0, 0), fov: 34 },
    ])
    const isoDirector = new ContinuousCameraDirector([
      { t: 0.17, position: new THREE.Vector3(0.9, 0.7, 17), lookAt: new THREE.Vector3(0.9, 0.4, 0), fov: 34 },
      { t: 0.91, position: new THREE.Vector3(0.2, 2.8, 16), lookAt: new THREE.Vector3(0.2, 1.5, -0.2), fov: 34 },
    ])
    let lastTowerRailKey = ''
    let lastIsoRailKey = ''
    const camTarget = new THREE.Vector3()
    let currentPanelPx = 0
    let lastRenderKey = ''
    let curIsoPos = new THREE.Vector3(0.9, 0.7, 17)
    let curIsoLook = new THREE.Vector3(0.9, 0.4, 0)
    let isoBitsBlend = 0
    let towerHasInit = false

    const dummy = new THREE.Object3D()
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
        loadModel(wantedKey, isDark, st.temperature, st.weightDial)
      }
      const c = content
      if (!c) return

      // Track loop pulse & backprop trigger edges
      if (st.loopPulse !== lastLoopPulse) {
        lastLoopPulse = st.loopPulse
        loopFlashStart = now
      }
      if (st.backpropTrigger !== lastBpTrigger) {
        lastBpTrigger = st.backpropTrigger
        bpStartMs = now
      }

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

      // Exact normalized local scroll progress within each chapter ∈ [0, 1]
      const heroLocal = clamp01(p / 0.09)
      const numbersLocal = clamp01((p - 0.09) / 0.10)
      const matrixLocal = clamp01((p - 0.19) / 0.14)
      const embedLocal = clamp01((p - 0.33) / 0.11)
      const normLocal = clamp01((p - 0.44) / 0.10)
      const attnLocal = clamp01((p - 0.54) / 0.16)
      const ffnDepthLocal = clamp01((p - 0.70) / 0.12)
      const depthLocal = clamp01((p - 0.75) / 0.07)
      const logitsLocal = clamp01((p - 0.82) / 0.09)

      // Calm living optical clock (paused when reducedMotion or hidden)
      const tAnim = st.reducedMotion ? 0 : now * 0.001
      const heroIdle = (tAnim * 0.24) % 1

      const isMobile = width <= 720
      // Strict Left Reading-Lane Protection: push focal 3D geometry cleanly into right 44%-95% stage!
      const targetPanelPx =
        isMobile
          ? 0
          : p >= 0.902
            ? 0
            : Math.min(590, Math.round(width * 0.41))

      currentPanelPx = st.reducedMotion ? targetPanelPx : damp(currentPanelPx, targetPanelPx, 8.5, dt)
      camera.aspect = width / Math.max(1, height)
      const mobileOffsetY = isMobile && p >= 0.06 && p < 0.90 ? Math.round(height * 0.22) : 0
      if (currentPanelPx > 1 || mobileOffsetY > 0) {
        camera.setViewOffset(width, height, -currentPanelPx / 2, mobileOffsetY, width, height)
      } else {
        camera.clearViewOffset()
      }
      camera.updateProjectionMatrix()

      // UNIVERSAL 3-PHASE "LOCK -> ZOOM -> FADE -> DETAIL" ENVELOPES (Ch. 02 -> Ch. 07)
      const envCh1 = chapterEnvelope(p, 0.068, 0.100, 0.172, 0.198)
      const xr2 = computeBlockXRayWeights(matrixLocal, true)
      const xr3 = computeBlockXRayWeights(embedLocal, true)
      const xr4 = computeBlockXRayWeights(normLocal, true)
      const xr5 = computeBlockXRayWeights(attnLocal, true)
      const xr7 = computeBlockXRayWeights(logitsLocal, false)
      const wLaunch = smoothstep(0.878, 0.900, p)

      const envCh2 = actIdx === 2 ? xr2.detailOpacity : 0
      const envCh3 = actIdx === 3 ? xr3.detailOpacity : 0
      const envCh4 = actIdx === 4 ? xr4.detailOpacity : 0
      const envCh5 = actIdx === 5 ? xr5.detailOpacity : 0
      const envCh6 = chapterEnvelope(p, 0.700, 0.716, 0.806, 0.822)
      const envCh7 = actIdx === 7 ? xr7.detailOpacity * (1 - wLaunch) : 0

      // Tower opacity stays 1.0 on Approach & Exit; fades smoothly down during macro detail!
      let towerEnv = 1.0
      let anchorOp = 1.0
      if (actIdx === 2) {
        towerEnv = xr2.towerOpacity
        anchorOp = xr2.anchorBlockOpacity
      } else if (actIdx === 3) {
        towerEnv = xr3.towerOpacity
        anchorOp = xr3.anchorBlockOpacity
      } else if (actIdx === 4) {
        towerEnv = xr4.towerOpacity
        anchorOp = xr4.anchorBlockOpacity
      } else if (actIdx === 5) {
        towerEnv = xr5.towerOpacity
        anchorOp = xr5.anchorBlockOpacity
      } else if (actIdx === 6) {
        towerEnv = 1.0
        anchorOp = 1.0
      } else if (actIdx === 7) {
        towerEnv = xr7.towerOpacity * (1 - wLaunch)
        anchorOp = xr7.anchorBlockOpacity * (1 - wLaunch)
      } else if (actIdx >= 8) {
        towerEnv = 0
        anchorOp = 0
      }
      const hasActiveIso = envCh2 > 0.01 || envCh3 > 0.01 || envCh4 > 0.01 || envCh5 > 0.01 || envCh7 > 0.01

      // Continuous Catmull-Rom tower camera rail — locks directly onto each REAL tower block on approach!
      const towerRailKey = `${c.modelKey}|${width}|${height}|${Math.round(currentPanelPx)}|${st.compareScale ? 1 : 0}`
      if (towerRailKey !== lastTowerRailKey) {
        lastTowerRailKey = towerRailKey
        const gToKf = (t: number, g: CamGoal, fov = 34): CameraKeyframe => ({
          t,
          position: g.target.clone().addScaledVector(g.dir, g.dist),
          lookAt: g.target.clone(),
          fov,
        })
        const gHero = frameGoal(width, height, currentPanelPx, 34, c.atlas.bounds, 0.91, CAM_HERO, 48)
        const ch1Dir = new THREE.Vector3(-0.18, 0.06, 0.98).normalize()
        const gCh1 = frameGoal(width, height, currentPanelPx, 34, c.codeBox, 1.12, ch1Dir, 42)
        // Ch 02 approach -> zoom right onto real Layer 0 W_Q block
        const gDiveWq = frameGoal(width, height, currentPanelPx, 34, c.boxMatrix, 1.08, CAM_MATRIX, 30)
        // Ch 03 approach -> zoom right onto real top W_E embedding block
        const gEmbed = frameGoal(width, height, currentPanelPx, 34, c.boxEmbed, 1.15, CAM_FACE, 34)
        // Ch 04 approach -> zoom right onto real Layer 0 Amber RMSNorm 1 slab
        const gNorm = frameGoal(width, height, currentPanelPx, 34, c.boxNorm, 1.18, CAM_FACE, 28)
        // Ch 05 approach -> zoom right onto real Layer 0 Attention block
        const gAttn = frameGoal(width, height, currentPanelPx, 34, c.boxAttn, 1.18, CAM_WIDE, 32)
        // Ch 06A close-up on Layer 0 MLP
        const gFfn = frameGoal(width, height, currentPanelPx, 34, c.boxFfn, 1.24, CAM_WIDE, 36)
        // Ch 06B 28-layer cascade pullback (or Compare Scale ghost cages!)
        const cascadeBounds = st.compareScale
          ? (() => {
              const b = c.atlas.bounds.clone()
              b.max.x += 108
              b.max.y = c.atlas.bounds.min.y + Math.max(60, c.size.y) * 2.48
              return b
            })()
          : c.atlas.bounds
        const gCascade = frameGoal(width, height, currentPanelPx, 34, cascadeBounds, st.compareScale ? 1.06 : 0.92, CAM_HERO, st.compareScale ? 85 : 52)
        // Ch 07 approach -> fly straight DOWN to the real Output head block at bottom of Layer 27!
        const gOutDive = frameGoal(width, height, currentPanelPx, 34, c.boxOut, 1.12, new THREE.Vector3(-0.12, 0.14, 0.98).normalize(), 30)

        towerDirector.setKeyframes([
          gToKf(0.000, gHero, 34),
          gToKf(0.130, gCh1, 32),
          gToKf(0.215, gDiveWq, 30),
          gToKf(0.352, gEmbed, 32),
          gToKf(0.462, gNorm, 30),
          gToKf(0.568, gAttn, 32),
          gToKf(0.720, gFfn, 34),
          gToKf(0.785, gCascade, 34),
          gToKf(0.840, gOutDive, 30),
          gToKf(0.920, gOutDive, 30),
        ])
      }

      const pointerNDC = { x: st.reducedMotion ? 0 : pointerX, y: st.reducedMotion ? 0 : -pointerY }
      towerDirector.update(camera, p, pointerNDC, dt, st.reducedMotion, 3.2)
      camTarget.copy(c.center)
      towerHasInit = true
      void towerHasInit

      // Exact visible half-angles inside unobstructed right stage (accounts for setViewOffset!)
      const isoFreeHalfW = Math.max(140, (width - currentPanelPx) * 0.5)
      const isoTanV = Math.tan(THREE.MathUtils.degToRad(34) * 0.5)
      const isoTanHFree = isoTanV * (isoFreeHalfW / Math.max(1, height * 0.5))
      const isoPortBoost = isMobile ? 1.32 : 1.0
      const fitIsoZ = (halfW: number, halfH: number, margin: number) =>
        Math.max(halfW / isoTanHFree, (halfH / isoTanV) * isoPortBoost) * margin

      const isoRailKey = `${width}|${height}|${Math.round(currentPanelPx)}|${isMobile ? 1 : 0}`
      if (isoRailKey !== lastIsoRailKey) {
        lastIsoRailKey = isoRailKey
        const zMat = fitIsoZ(4.38, 2.45, 1.16)
        const zEmbed = fitIsoZ(3.65, 3.25, 1.15)
        // Ch 04: generous frame keeping left RMSNorm 1 label & right bypass rail both inside viewport!
        const zNorm = fitIsoZ(3.55, 2.75, 1.20)
        // Ch 05: squarely facing the XY-plane 5x5 grid + W_Q/W_K/W_V + top arcs!
        const zAttn = fitIsoZ(isMobile ? 4.25 : 3.92, isMobile ? 2.75 : 2.55, isMobile ? 1.22 : 1.16)
        const zLogit = fitIsoZ(4.35, 2.65, 1.18)

        isoDirector.setKeyframes([
          { t: 0.190, position: new THREE.Vector3(0.92, 0.72, zMat * 1.06), lookAt: new THREE.Vector3(0.92, 0.42, 0), fov: 34 },
          { t: 0.270, position: new THREE.Vector3(0.92, 0.62, zMat), lookAt: new THREE.Vector3(0.92, 0.42, 0), fov: 34 },
          { t: 0.340, position: new THREE.Vector3(0.0, 0.22, zEmbed * 1.04), lookAt: new THREE.Vector3(0.0, 0.16, 0), fov: 34 },
          { t: 0.395, position: new THREE.Vector3(0.0, 0.16, zEmbed), lookAt: new THREE.Vector3(0.0, 0.14, 0), fov: 34 },
          { t: 0.450, position: new THREE.Vector3(-0.36, 0.08, zNorm * 1.04), lookAt: new THREE.Vector3(-0.36, -0.14, 0), fov: 34 },
          { t: 0.500, position: new THREE.Vector3(-0.36, 0.04, zNorm), lookAt: new THREE.Vector3(-0.36, -0.14, 0), fov: 34 },
          { t: 0.560, position: new THREE.Vector3(0.18, 0.26, zAttn * 1.04), lookAt: new THREE.Vector3(0.10, 0.14, 0), fov: 34 },
          { t: 0.640, position: new THREE.Vector3(0.22, 0.22, zAttn), lookAt: new THREE.Vector3(0.14, 0.12, 0), fov: 34 },
          { t: 0.710, position: new THREE.Vector3(0.22, 0.20, zAttn * 1.04), lookAt: new THREE.Vector3(0.14, 0.12, 0), fov: 34 },
          { t: 0.820, position: new THREE.Vector3(0.25, 2.75, zLogit * 1.06), lookAt: new THREE.Vector3(0.25, 1.38, -0.15), fov: 34 },
          { t: 0.865, position: new THREE.Vector3(0.25, 2.40, zLogit), lookAt: new THREE.Vector3(0.25, 1.38, -0.15), fov: 34 },
          { t: 0.905, position: new THREE.Vector3(0.25, 2.25, zLogit * 1.04), lookAt: new THREE.Vector3(0.25, 1.35, -0.15), fov: 34 },
        ])
      }

      // Smoothly blend Ch 02 BF16 16-bit view when user switches tabs/clicks wafer (zero jump!)
      const bitsTarget = actIdx === 2 && st.ch2Tab === 'bits' ? 1 : 0
      isoBitsBlend = st.reducedMotion ? bitsTarget : damp(isoBitsBlend, bitsTarget, 9.0, dt)
      isoDirector.update(isoCam, p, pointerNDC, dt, st.reducedMotion, 0.24)
      if (isoBitsBlend > 0.01) {
        const zBits = isMobile ? fitIsoZ(2.35, 1.35, 1.24) : fitIsoZ(4.18, 0.95, 1.15)
        curIsoPos.set(0.0 + pointerNDC.x * 0.16, 0.0 + pointerNDC.y * 0.08, zBits)
        curIsoLook.set(0, 0, 0)
        isoCam.position.lerp(curIsoPos, isoBitsBlend)
        dampVec3(curIsoLook, new THREE.Vector3(0, 0, 0), 10, dt)
        isoCam.lookAt(new THREE.Vector3(0, 0, 0).lerp(curIsoLook, 1 - isoBitsBlend))
      }

      // Determine active stage & progress strictly from SCROLL (calm idle pulse on Hero only!)
      const stagePool = resolveStageList(actIdx, c.atlas)
      let actLocal = 0
      if (actIdx === 0) actLocal = heroIdle
      else if (actIdx === 1) actLocal = numbersLocal
      else if (actIdx === 2) actLocal = matrixLocal
      else if (actIdx === 3) actLocal = embedLocal
      else if (actIdx === 4) actLocal = normLocal
      else if (actIdx === 5) actLocal = attnLocal
      else if (actIdx === 6) actLocal = ffnDepthLocal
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
      if (envCh2 < 0.25 && envCh4 < 0.25 && envCh5 < 0.25 && envCh7 < 0.25) {
        for (const pair of activePairs) {
          if (dimsBudget.size >= 3) break
          const dRt = c.blocks.get(pair.dst)
          if (dRt && dRt.blk.z > -4) dimsBudget.add(pair.dst)
          if (pair.b) {
            const bRt = c.blocks.get(pair.b)
            if (bRt && bRt.blk.role === 'weight' && bRt.blk.z > -4) dimsBudget.add(pair.b)
          }
        }
      }

      const k = 1 - Math.exp(-dt * 12)
      const localDropActive = st.localPreview !== null && p < 0.16

      // Scroll-locked Z-explosion on Hero
      const explodeZ = heroLocal * 0.45

      // Smooth tower visibility via continuous towerEnv OR active anchorBlock!
      c.root.visible = Math.max(towerEnv, anchorOp) > 0.01

      const activeCascadeFloat = depthLocal * 27.0
      const activeCascadeLayer = Math.min(27, Math.floor(depthLocal * 27.99))
      const isCascadeView = envCh6 > 0.3 && ffnDepthLocal >= 0.45 && !st.compareScale
      const loopFlashAge = (now - loopFlashStart) * 0.001
      const loopFlashOn = loopFlashAge >= 0 && loopFlashAge < 0.42
      const loopFlashLayer = loopFlashOn ? Math.floor((loopFlashAge / 0.42) * 28) : -1

      // Whisper-thin vertical elevation tick sliding down the right caliper in sync with internal layer wave!
      c.cascadeRing.visible = isCascadeView && towerEnv > 0.05
      if (c.cascadeRing.visible) {
        const l0 = Math.floor(activeCascadeFloat)
        const l1 = Math.min(27, l0 + 1)
        const frac = activeCascadeFloat - l0
        const y0 = c.layerYByIdx.get(l0) ?? THREE.MathUtils.lerp(c.layerYMax, c.layerYMin, l0 / 27)
        const y1 = c.layerYByIdx.get(l1) ?? THREE.MathUtils.lerp(c.layerYMax, c.layerYMin, l1 / 27)
        c.cascadeRing.position.y = THREE.MathUtils.lerp(y0, y1, frac)
        c.cascadeRingMat.color.setHex(
          depthLocal > 0.5 ? (isDark ? 0xf5a623 : 0xb45309) : (isDark ? 0x38d3e8 : 0x0b7285),
        )
        c.cascadeRingMat.opacity = envCh6 * towerEnv * 0.92
      }

      const bpCycle = (((now - bpStartMs) * 0.00025) % 1 + 1) % 1
      const ch1LearnedWaveLayer = (1 - bpCycle) * 27.0
      const ch1FoldWaveLayer = THREE.MathUtils.clamp((numbersLocal - 0.52) / 0.45, 0, 1) * 27.0

      for (const rt of c.blocks.values()) {
        const id = rt.blk.id
        const hideForCh =
          (envCh3 > 0.4 && (id === 'tokens_row' || id === 'token_ids')) ||
          (p > 0.80 && rt.blk.render === 'predictions')
        rt.mesh.visible = !hideForCh
        if (hideForCh) {
          if (rt.label) rt.label.visible = false
          continue
        }
        const zOff = rt.blk.headIndex != null ? rt.blk.headIndex * explodeZ : 0
        // Internal architectural highlight wave inside the actual Cobalt/Cyan floors (zero detached floating hoop!)
        let cascadeBoost = 0
        let ch1Boost = 0
        if (isCascadeView && rt.layerIdx !== null) {
          const dist = Math.abs(rt.layerIdx - activeCascadeFloat)
          cascadeBoost = Math.exp(-dist * dist * 0.42)
          rt.mesh.scale.set(1.0 + cascadeBoost * 0.035, 1.0, 1.0)
        } else if (envCh1 > 0.3 && rt.layerIdx !== null) {
          const targetL = st.ch1Tab === 'learned' ? ch1LearnedWaveLayer : (numbersLocal > 0.52 ? ch1FoldWaveLayer : -99)
          if (targetL >= -1) {
            const d1 = Math.abs(rt.layerIdx - targetL)
            ch1Boost = Math.exp(-d1 * d1 * 0.32)
          }
          rt.mesh.scale.set(1, 1, 1)
        } else if (rt.blk.render === 'tensor') {
          rt.mesh.scale.set(1, 1, 1)
        }
        rt.mesh.position.set(rt.basePos.x, rt.basePos.y, rt.basePos.z + zOff)
        if (rt.label) rt.label.position.z = rt.labelBaseZ + zOff

        const isAblateHead = actIdx === 6 && envCh6 > 0.4 && st.ablation === 'mute_head' && /^tL0_h0_/.test(id)
        const isAblateMlp = actIdx === 6 && envCh6 > 0.4 && st.ablation === 'zero_mlp' && rt.layerIdx !== null && rt.layerIdx >= 16 && rt.layerIdx <= 20
        const isLoopHit = envCh7 > 0.2 && loopFlashOn && rt.layerIdx === loopFlashLayer
        const isAnchor =
          (actIdx === 2 && /^(tL0_|vL0_|L0_)h0_wq$/.test(id)) ||
          (actIdx === 3 && id === 'w_embed') ||
          (actIdx === 4 && /L0_norm1|L0_ln1|tL0_norm_1|vL0_norm1/.test(id)) ||
          (actIdx === 5 && /^(tL0_|vL0_|L0_).*(qkv|_wq|_wk|_wv|scores|softmax|ctx|attn)/.test(id)) ||
          (actIdx === 7 && /(ln_f|w_lm|logits|probs|predictions|v_ln_f|v_head|cls_logits|v_preds)/.test(id))
        const isCh6Mlp = actIdx === 6 && ffnDepthLocal < 0.45 && /^(tL0_|vL0_|L0_).*(norm2|gate|up|silu|gelu|mlp|ffn|down|fc1|fc2|moe|router|expert|shared)/.test(id)
        const blockEnv = isAnchor ? Math.max(towerEnv, anchorOp) : towerEnv

        const hlT = isLoopHit
          ? 1
          : isAnchor
            ? 1.0
            : isCascadeView && rt.layerIdx !== null
              ? Math.min(1, cascadeBoost * 1.95)
              : envCh1 > 0.3 && ch1Boost > 0.05
                ? Math.min(1, ch1Boost * 1.4)
                : isCh6Mlp
                  ? 0.94
                  : dstSet.has(id)
                    ? 1
                    : srcSet.has(id)
                      ? 0.58
                      : focusSet.has(id)
                        ? 0.34
                        : 0
        const dimT = isLoopHit || isAnchor
          ? 0.0
          : isAblateHead
            ? 0.92
            : isAblateMlp
              ? 0.88
              : actIdx === 6 && ffnDepthLocal < 0.45 && !st.compareScale
                ? (isCh6Mlp ? 0.0 : 0.82)
                : isCascadeView
                  ? Math.max(0.0, 0.38 - cascadeBoost * 0.38)
                  : actIdx === 0 || envCh1 > 0.2 || (actIdx >= 2 && actIdx <= 7 && blockEnv > 0.35)
                    ? 0.0
                    : isSpotlight && !dstSet.has(id) && !srcSet.has(id) && !focusSet.has(id)
                      ? 0.84
                      : wLaunch * 0.96
        rt.hl += (hlT - rt.hl) * k
        rt.dim += (dimT - rt.dim) * k

        if (rt.mat) {
          const u = rt.mat.uniforms
          const fade = blockEnv < 0.99 || rt.dim > 0.28 || (rt.blk.headIndex != null && wLaunch > 0.05)
          if (rt.mat.transparent !== fade) {
            rt.mat.transparent = fade
            rt.mat.depthWrite = !fade
          }
          u.uOpacity.value = Math.max(0.0, (1 - rt.dim * 0.88) * blockEnv)
          u.uHighlight.value = isAblateMlp ? 0.0 : rt.hl
          u.uDim.value = rt.dim * 0.58
          u.uGhost.value = rt.blk.ghost || isAblateMlp ? 1 : 0
          u.uFill.value = -1
          ;(u.uBandA.value as THREE.Vector4).set(0, 0, 0, 0)
          ;(u.uBandB.value as THREE.Vector4).set(0, 0, 0, 0)
          ;(u.uFocusCell.value as THREE.Vector3).set(0, 0, 0)

          u.uEnergyPulse.value = blockEnv > 0.1 && (dstSet.has(id) || isLoopHit || (isCascadeView && cascadeBoost > 0.2)) ? 1.0 : 0.0
          u.uEnergyPos.value = isLoopHit ? (loopFlashAge / 0.42) : isCascadeView ? cascadeBoost : actLocal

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
        for (const bm of rt.basic) bm.opacity = (1 - rt.dim * 0.72) * blockEnv
        if (rt.labelMat) rt.labelMat.opacity = (1 - rt.dim * 0.82) * blockEnv

        if (rt.halo) {
          const hm = rt.halo.material as THREE.MeshBasicMaterial
          const isLit = towerEnv > 0.1 && (dstSet.has(id) || (isCascadeView && rt.layerIdx === activeCascadeLayer))
          hm.opacity = isLit ? 0.24 * towerEnv : 0
          rt.halo.position.copy(rt.mesh.position)
          rt.halo.visible = hm.opacity > 0.01
        } else if (towerEnv > 0.1 && dstSet.has(id)) {
          ensureHalo(c, rt, isDark)
        }

        const showDims = towerEnv > 0.2 && actIdx !== 0 && dimsBudget.has(id)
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

      // Suppress ALL stray thread beams outside Hero (0) and FFN/Cascade (6)!
      const allowThreads = (actIdx === 0 || envCh6 > 0.25) && towerEnv > 0.25
      if (flow && animator && allowThreads) {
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

      // Hide tiny background token cursor & leader lines on Ch 03 (replaced cleanly by ch3Rig!)
      if (c.tileCursor) c.tileCursor.visible = false
      if (c.tileLinesMat) {
        c.tileLinesMat.opacity = actIdx === 0 || (actIdx === 6 && ffnDepthLocal >= 0.50) ? 0.65 : 0
      }

      // Scroll-locked MoE token highlight on DeepSeek-V2-Lite (Ch 6)
      if (actIdx === 6 && st.ffnMode === 'moe') {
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

      // Kill ALL stray arrows, streams & conduits on isolated chapters & Ch 03!
      const killLines = envCh3 > 0.3 || towerEnv < 0.25
      for (const ar of c.arrows) {
        const on = Boolean(stageId && ar.a.stages.includes(stageId))
        ar.mat.opacity = killLines ? 0 : (on ? 0.82 : isSpotlight ? 0.12 : 0.42) * towerEnv
      }
      for (const sm of c.streams) {
        const on = Boolean(stageId && sm.s.stages.includes(stageId))
        sm.mat.opacity = killLines ? 0 : (on ? 0.56 : isSpotlight ? 0.10 : 0.25) * towerEnv
      }
      for (const cd of c.conduits) {
        const on = Boolean(stageId && cd.c.stages.includes(stageId))
        cd.mat.opacity = killLines ? 0 : (on ? 0.80 : isSpotlight ? 0.12 : 0.42) * towerEnv
      }

      // Viewport-safe screen-space culling for world annotations, macro brackets, and block tags!
      // Eliminates clipped labels along the right edge whenever zoomed into sub-blocks!
      const pxPerWorld = height / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2))
      const leftSafePx = -width * 0.5 + (width <= 760 ? 18 : Math.max(24, currentPanelPx + 24))
      const rightSafePx = width * 0.5 - 32
      const inSafeScreenX = (sx: number, halfW: number) => sx - halfW >= leftSafePx && sx + halfW <= rightSafePx

      for (const tx of c.texts) {
        const dist = camera.position.distanceTo(tx.mesh.position)
        const px = (tx.t.size * pxPerWorld) / Math.max(1, dist)
        const on = !tx.t.stages || !stageId || tx.t.stages.includes(stageId)
        tmpA.copy(tx.mesh.position).project(camera)
        const sx = tmpA.x * width * 0.5
        const inFront = tmpA.z > -1 && tmpA.z < 1
        const estHalfW = Math.min(130, tx.t.text.length * px * 0.28)
        const showWorldText = inFront && inSafeScreenX(sx, estHalfW) && px > 6 && actIdx !== 2 && actIdx !== 5 && actIdx !== 7 && actIdx !== 8 && !(actIdx === 6 && ffnDepthLocal < 0.45)
        tx.mesh.visible = showWorldText
        tx.mat.opacity = Math.min(1, (px - 6) / 6) * (isSpotlight && !on ? 0.30 : 1)
      }

      // Macro tower brackets ("Token embedding", "Layer 0 · MLP", "Output head") ONLY on Hero & 28-layer pullback (hidden during Compare Scale)!
      const macroAllowed = actIdx === 0 || (actIdx === 6 && ffnDepthLocal >= 0.50 && !st.compareScale)
      const placed: Array<[number, number]> = []
      const ordered = [...c.sections].sort((a, b) => b.h - a.h)
      for (const sec of ordered) {
        const dist = camera.position.distanceTo(sec.label.position)
        const headerPx = (1.9 * pxPerWorld) / Math.max(1, camera.position.distanceTo(camTarget))
        const zoomedOut = macroAllowed ? Math.min(1, Math.max(0, (13 - headerPx) / 3.5)) : 0
        tmpA.copy(sec.label.position).project(camera)
        const inFront = tmpA.z > -1 && tmpA.z < 1
        const sx = tmpA.x * width * 0.5
        const sy = tmpA.y * height * 0.5
        const estHalfW = 128
        const safeEdge = inFront && inSafeScreenX(sx, estHalfW)
        const op = !macroAllowed || !safeEdge ? 0 : zoomedOut * (isSpotlight ? 0.48 : 0.96)
        sec.lineMat.opacity = !macroAllowed ? 0 : 0.10 + 0.62 * zoomedOut
        for (const mm of sec.mats) mm.opacity = op
        const clash = placed.some(([ox, oy]) => Math.abs(ox - sx) < 230 && Math.abs(oy - sy) < 38)
        sec.label.visible = safeEdge && op > 0.03 && !clash && width > 820
        if (sec.label.visible) placed.push([sx, sy])
        sec.label.quaternion.copy(camera.quaternion)
        sec.label.scale.setScalar((Math.min(20, Math.max(14, width / 56)) * dist) / pxPerWorld)
      }

      for (const rt of c.blocks.values()) {
        if (!rt.label) continue
        const dist = camera.position.distanceTo(rt.label.position)
        const px = ((rt.blk.label?.size ?? 1) * pxPerWorld) / Math.max(1, dist)
        tmpA.copy(rt.label.position).project(camera)
        const inFront = tmpA.z > -1 && tmpA.z < 1
        const sx = tmpA.x * width * 0.5
        const sy = tmpA.y * height * 0.5
        const estHalfW = Math.min(96, (rt.blk.label?.text.length ?? 4) * px * 0.34)
        const inVert = sy > -height * 0.44 && sy < height * 0.44
        rt.label.visible =
          inFront &&
          inVert &&
          inSafeScreenX(sx, estHalfW) &&
          px > 6.5 &&
          actIdx !== 2 &&
          actIdx !== 3 &&
          actIdx !== 4 &&
          actIdx !== 5 &&
          actIdx !== 7 &&
          actIdx !== 8 &&
          !(actIdx === 6 && ffnDepthLocal < 0.45)
        if (rt.labelMat) rt.labelMat.opacity = Math.min(1, (px - 6.5) / 5) * (1 - rt.dim * 0.85)
      }

      // ---------- UPDATE REAL THREE.JS & GLSL CHAPTER RIGS (Ch 00–08) ----------
      const wSig = actIdx === 0 ? 1 : 0
      c.signalRig.mesh.visible = wSig > 0.01
      if (c.signalRig.mesh.visible) {
        c.signalRig.mat.opacity = 0.88 * (isDark ? 1 : 0.82)
        for (let i = 0; i < c.signalRig.count; i++) {
          const u = ((i / c.signalRig.count) + tAnim * 0.085) % 1
          c.signalRig.curve.getPointAt(u, tmpA)
          dummy.position.copy(tmpA)
          dummy.scale.setScalar(i % 3 === 0 ? 1.25 : 0.9)
          dummy.updateMatrix()
          c.signalRig.mesh.setMatrixAt(i, dummy.matrix)
        }
        c.signalRig.mesh.instanceMatrix.needsUpdate = true
      }

      // Hide legacy placeholder rigs so ONLY our real GLSL/OpticalPacketSystem rigs render!
      c.ch1Rig.group.visible = false
      c.ch2Rig.group.visible = false
      if (c.ch3Rig) c.ch3Rig.group.visible = false
      c.ch4Rig.group.visible = false
      c.ch5ArcGroup.visible = false
      c.ropeGroup.visible = false
      c.ch6Rig.group.visible = false
      c.normEqGroup.visible = false
      c.skylineGroup.visible = false
      c.ch7Rig.group.visible = false
      c.moeBeams.forEach(mb => { mb.line.visible = false })

      // 01. Ch 01 Solid Code Card + Bold Animated Corner-to-Corner Cross ('X')
      c.codeDissolveRig.update(numbersLocal, envCh1 * Math.max(towerEnv, 0.9), st.ch1Tab === 'learned', bpCycle, isDark)
      // Old tower-space Ch 03 constellation retired in favor of isolated EmbeddingDrawerRig
      c.constellationGroup.visible = false

      // Ch 05 tags & KV cache handled in isolatedScene AttentionChamberRig (hide old tower tags)
      for (const tg of c.ch5Tags) tg.mesh.visible = false
      c.kvRig.group.visible = false

      // 06. Ch 06 MLPAndCascadeRig (3× Fanning Prism + SiLU Gate OR 8 MoE Expert Slabs + Coral Router)
      const wMlp = envCh6 * (ffnDepthLocal < 0.45 && !st.compareScale ? 1 : 0)
      c.mlpCascadeRig.update(tAnim, wMlp * towerEnv, st.ffnMode === 'moe', st.moeTokenIdx, isDark)
      const wScale = envCh6 * (st.compareScale ? 1 : 0)
      c.scaleGhostRig.group.visible = wScale > 0.01
      if (c.scaleGhostRig.group.visible) {
        c.scaleGhostRig.mats.forEach(entry => { entry.mat.opacity = wScale * entry.max })
        c.scaleGhostRig.labels.forEach(lbl => lbl.quaternion.copy(camera.quaternion))
      }
      const wAblate = envCh6 * (st.ablation === 'one_weight' ? 1 : 0)
      c.ablationCube.visible = wAblate > 0.01
      c.ablationCubeMat.opacity = wAblate * (0.55 + 0.40 * Math.sin(tAnim * 6.0))

      // 1. SafeTensors laser slice (Hero local file drop only — Ch 08 stage fades cleanly to 0!)
      c.headerWafer.visible = localDropActive
      c.headerWaferMat.opacity = localDropActive ? 0.46 : 0
      c.headerWafer.position.y = c.atlas.bounds.max.y + 8
      c.laserPlane.visible = localDropActive
      c.laserMat.uniforms.uOpacity.value = localDropActive ? 0.90 : 0
      c.laserMat.uniforms.uColor.value.set(TENSOR_ROLES.act.color.dark)
      c.laserMat.uniforms.uTime.value = tAnim * 1.4
      c.laserPlane.position.y = c.atlas.bounds.max.y - 4.5
      c.brkLines.visible = localDropActive
      c.brkMat.opacity = localDropActive ? 0.78 : 0
      if (c.sliceBadge) c.sliceBadge.visible = false

      // ISOLATED THREE.JS SCENE (Ch 02 Matrix Wafer + Bits, Ch 04 RMSNorm, Ch 05 Attention Chamber, Ch 07 Skyline)
      isoCam.aspect = width / Math.max(1, height)
      const isoMobileY = isMobile ? Math.round(height * 0.22) : 0
      if (currentPanelPx > 1 || isoMobileY > 0) {
        isoCam.setViewOffset(width, height, -currentPanelPx / 2, isoMobileY, width, height)
      } else {
        isoCam.clearViewOffset()
      }
      isoCam.updateProjectionMatrix()

      if (isoDatum) isoDatum.lines.visible = hasActiveIso && envCh3 < 0.3 && envCh5 < 0.3 && envCh7 < 0.3
      if (matrixWaferRig) {
        matrixWaferRig.update(tAnim, envCh2, st.weightDial, st.ch2Tab === 'bits', pointerX, pointerY, isDark, isMobile)
        if (envCh2 > 0.01) matrixWaferRig.group.scale.multiplyScalar(xr2.detailScale)
        if (envCh2 > 0.5 && (matrixWaferRig.activeDotIndex !== lastDotIdx || matrixWaferRig.sumLanded !== lastSumLanded)) {
          lastDotIdx = matrixWaferRig.activeDotIndex
          lastSumLanded = matrixWaferRig.sumLanded
          dotCbRef.current?.(lastDotIdx, lastSumLanded)
        }
      }
      if (embedDrawerRig) {
        embedDrawerRig.update(tAnim, envCh3, xr3.detailScale, st.customTokens, st.hoveredTokenIdx ?? 3, isDark)
      }
      if (rmsNormRig) {
        rmsNormRig.update(tAnim, envCh4, xr4.detailScale, isDark)
      }
      if (attnChamberRig) {
        attnChamberRig.update(tAnim, envCh5, xr5.detailScale, st.activeQueryIdx, st.maskMode, st.attnHead, isDark)
      }
      if (logitSkylineRig) {
        const ch7Extrude = smoothstep(0.24, 0.48, logitsLocal)
        logitSkylineRig.update(tAnim, envCh7, xr7.detailScale, ch7Extrude, st.temperature, st.loopPulse, isoCam, isDark)
      }

      // Ephemeral 3D block hover-to-inspect raycast (desktop only, scroll velocity === 0, skipped over UI cards!)
      if (width > 720 && pointerInside && !pointerOverUi && towerEnv > 0.5 && actIdx < 8 && now - lastScrollMs > 180 && now - lastHoverCheck > 80) {
        lastHoverCheck = now
        ndc.set((pointerClientX / Math.max(1, window.innerWidth)) * 2 - 1, -((pointerClientY - 56) / Math.max(1, window.innerHeight - 56)) * 2 + 1)
        raycaster.setFromCamera(ndc, camera)
        const targets: THREE.Object3D[] = []
        for (const rt of c.blocks.values()) {
          if (rt.mesh.visible && rt.dim < 0.82) targets.push(rt.mesh)
        }
        const hits = raycaster.intersectObjects(targets, false)
        const meta = hits.find(h => h.object.userData?.hoverMeta)?.object.userData.hoverMeta
        if (meta && pointerClientX > currentPanelPx) {
          lastHoverName = meta.name
          hoverCbRef.current?.({
            name: meta.name,
            shape: meta.shape,
            dtype: meta.dtype,
            layerIdx: meta.layerIdx ?? null,
            x: pointerClientX,
            y: pointerClientY,
          })
        } else if (lastHoverName) {
          lastHoverName = ''
          hoverCbRef.current?.(null)
        }
      }

      const renderKey = [
        renderedP.toFixed(4),
        currentPanelPx.toFixed(1),
        isoCam.position.x.toFixed(2),
        isoCam.position.y.toFixed(2),
        isoCam.position.z.toFixed(2),
        camera.position.x.toFixed(2),
        camera.position.y.toFixed(2),
        camera.position.z.toFixed(2),
        st.theme,
        st.ch1Tab,
        st.ch2Tab,
        st.backpropTrigger,
        st.maskMode,
        st.attnHead,
        st.kvContextK,
        st.activeQueryIdx,
        st.ffnMode,
        st.ablation ?? '',
        st.compareScale ? '1' : '0',
        st.moeTokenIdx,
        st.familyMorph,
        st.hoveredTokenIdx ?? -1,
        st.customTokens.map(t => t.text).join(','),
        st.weightDial.toFixed(2),
        st.temperature.toFixed(2),
        st.loopPulse,
        !st.reducedMotion && p < 0.90 ? Math.floor(now / 33).toString() : '0',
        width,
        height,
        st.localPreview?.fileName ?? '',
      ].join('|')
      if (renderKey === lastRenderKey) {
        return
      }
      lastRenderKey = renderKey

      // Seamless dual-pass overlapping render: tower fades smoothly while isolated rigs glide & morph on top!
      renderer.autoClear = false
      renderer.clear()
      renderer.render(domeScene, domeCam)
      if (Math.max(towerEnv, anchorOp) > 0.01) {
        renderer.render(scene, camera)
      }
      if (hasActiveIso) {
        if (Math.max(towerEnv, anchorOp) > 0.01) renderer.clearDepth()
        renderer.render(isolatedScene, isoCam)
      }
    }

    raf = requestAnimationFrame(renderFrame)

    return () => {
      cancelAnimationFrame(raf)
      window.removeEventListener('pointermove', onPointerMove)
      window.removeEventListener('pointerleave', onPointerLeave)
      window.removeEventListener('click', onCanvasClick)
      window.removeEventListener('scroll', onScrollClear)
      document.removeEventListener('visibilitychange', onVisChange)
      ro.disconnect()
      io.disconnect()
      matrixWaferRig?.dispose()
      embedDrawerRig?.dispose()
      rmsNormRig?.dispose()
      attnChamberRig?.dispose()
      logitSkylineRig?.dispose()
      if (isoDatum) {
        isoDatum.lines.geometry.dispose()
        isoDatum.mat.dispose()
      }
      if (content) {
        content.codeDissolveRig.dispose()
        content.mlpCascadeRig.dispose()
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
