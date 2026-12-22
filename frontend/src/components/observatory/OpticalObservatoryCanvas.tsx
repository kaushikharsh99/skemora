import { useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js'
import { OBSERVATORY_STAGE_PALETTE, TENSOR_ROLES, type TensorSemanticRole } from '../../styles/tokens'
import {
  computeAct4RowPercents,
  type ObservatoryControlState,
} from './observatoryData'
import {
  createLaserSliceMaterial,
  createStudioDomeMaterial,
  createWaferMaterial,
} from './observatoryShaders'

export interface OpticalObservatoryCanvasProps {
  /** Ref holding live scroll progress ∈ [0, 1] (read per frame for 60fps zero-re-render scrubbing). */
  progressRef: React.MutableRefObject<number>
  state: ObservatoryControlState
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / Math.max(0.0001, edge1 - edge0)))
  return t * t * (3 - 2 * t)
}

function bell(x: number, start: number, peakIn: number, peakOut: number, end: number): number {
  return smoothstep(start, peakIn, x) * (1 - smoothstep(peakOut, end, x))
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t
}

interface ManagedWafer {
  mesh: THREE.Mesh
  mat: THREE.ShaderMaterial
  role: TensorSemanticRole
  baseOpacity: number
}

/**
 * 5-Plane Real WebGL2 Optical Observatory Stage.
 * Single continuous Three.js scene driven by `progressRef` (0 -> 1)
 * with custom GLSL shaders, RoundedBoxGeometry wafers, InstancedMesh packets,
 * instanced 28-layer stack, instanced logit skyline, and clean disposal.
 */
export default function OpticalObservatoryCanvas({
  progressRef,
  state,
}: OpticalObservatoryCanvasProps) {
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
    const initialSize = getSize()
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    renderer.setSize(initialSize.w, initialSize.h)
    renderer.outputColorSpace = THREE.SRGBColorSpace
    renderer.toneMapping = THREE.ACESFilmicToneMapping
    renderer.toneMappingExposure = 1.05
    host.appendChild(renderer.domElement)

    const scene = new THREE.Scene()
    const camera = new THREE.PerspectiveCamera(34, initialSize.w / initialSize.h, 0.1, 140)

    const disposables: Array<{ dispose: () => void }> = []
    const track = <T extends { dispose: () => void }>(item: T): T => {
      disposables.push(item)
      return item
    }

    // Track wafers for theme switching & act focus/context boosting
    const wafers: ManagedWafer[] = []
    const makeWafer = (
      w: number,
      h: number,
      d: number,
      role: TensorSemanticRole,
      opts?: { cols?: number; rows?: number; headDivs?: number; notched?: boolean; dots?: number; radius?: number; opacity?: number; depthWrite?: boolean },
    ): ManagedWafer => {
      const geo = track(new RoundedBoxGeometry(w, h, d, 2, opts?.radius ?? Math.min(0.08, Math.min(w, h, d) * 0.18)))
      const mat = track(
        createWaferMaterial({
          role,
          isDark: stateRef.current.theme === 'dark',
          cols: opts?.cols ?? 16,
          rows: opts?.rows ?? 6,
          headDivisions: opts?.headDivs ?? 0,
          notched: opts?.notched ?? false,
          dotDensity: opts?.dots ?? 0.35,
          opacity: opts?.opacity ?? 0.92,
          boost: 0.45,
          depthWrite: opts?.depthWrite ?? true,
        }),
      )
      const mesh = new THREE.Mesh(geo, mat)
      const item: ManagedWafer = { mesh, mat, role, baseOpacity: opts?.opacity ?? 0.92 }
      wafers.push(item)
      return item
    }

    // ------------------------------------------------------------------
    // PLANE 0: Calibrated Studio Dome + anti-banding dithering
    // ------------------------------------------------------------------
    const domeScene = new THREE.Scene()
    const domeCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1)
    const domeMat = track(createStudioDomeMaterial(stateRef.current.theme === 'dark'))
    const domeGeo = track(new THREE.PlaneGeometry(2, 2))
    const domeMesh = new THREE.Mesh(domeGeo, domeMat)
    domeScene.add(domeMesh)

    // ------------------------------------------------------------------
    // PLANE 1: Etched Optical Bench Floor, Contact Occlusion, Calipers
    // ------------------------------------------------------------------
    const floorGroup = new THREE.Group()
    floorGroup.position.set(0, -4.95, 0)
    scene.add(floorGroup)

    const gridPts: number[] = []
    const majorPts: number[] = []
    const gridHalf = 14
    for (let i = -gridHalf; i <= gridHalf; i++) {
      const arr = i % 4 === 0 ? majorPts : gridPts
      arr.push(i, 0, -gridHalf, i, 0, gridHalf)
      arr.push(-gridHalf, 0, i, gridHalf, 0, i)
    }
    const minorGeo = track(new THREE.BufferGeometry())
    minorGeo.setAttribute('position', new THREE.Float32BufferAttribute(gridPts, 3))
    const floorMinorMat = track(
      new THREE.LineBasicMaterial({ color: OBSERVATORY_STAGE_PALETTE.dark.floorLine, transparent: true, opacity: 0.38 }),
    )
    floorGroup.add(new THREE.LineSegments(minorGeo, floorMinorMat))

    const majorGeo = track(new THREE.BufferGeometry())
    majorGeo.setAttribute('position', new THREE.Float32BufferAttribute(majorPts, 3))
    const floorMajorMat = track(
      new THREE.LineBasicMaterial({ color: OBSERVATORY_STAGE_PALETTE.dark.floorMajor, transparent: true, opacity: 0.55 }),
    )
    floorGroup.add(new THREE.LineSegments(majorGeo, floorMajorMat))

    // Soft contact occlusion disc under spire
    const occGeo = track(new THREE.CircleGeometry(4.4, 48))
    const occMat = track(
      new THREE.MeshBasicMaterial({ color: '#000000', transparent: true, opacity: 0.28, depthWrite: false }),
    )
    const occMesh = new THREE.Mesh(occGeo, occMat)
    occMesh.rotation.x = -Math.PI / 2
    occMesh.position.y = 0.01
    floorGroup.add(occMesh)

    // Elevation caliper spine (L00 -> L27 ticks)
    const caliperPts: number[] = [3.65, -4.2, 0, 3.65, 4.2, 0]
    for (let t = 0; t <= 27; t++) {
      const ty = -4.2 + (t / 27) * 8.4
      const tick = t % 7 === 0 || t === 27 ? 0.34 : 0.14
      caliperPts.push(3.65, ty, 0, 3.65 + tick, ty, 0)
    }
    const caliperGeo = track(new THREE.BufferGeometry())
    caliperGeo.setAttribute('position', new THREE.Float32BufferAttribute(caliperPts, 3))
    const caliperMat = track(
      new THREE.LineBasicMaterial({ color: OBSERVATORY_STAGE_PALETTE.dark.caliperInk, transparent: true, opacity: 0.32 }),
    )
    scene.add(new THREE.LineSegments(caliperGeo, caliperMat))

    // ------------------------------------------------------------------
    // PLANE 2: Monumental Atmospheric Parallax Architecture Silhouettes
    // ------------------------------------------------------------------
    const bgSilhouettes = new THREE.Group()
    scene.add(bgSilhouettes)
    const silMat = track(
      new THREE.LineBasicMaterial({ color: OBSERVATORY_STAGE_PALETTE.dark.silhouette, transparent: true, opacity: 0.2 }),
    )

    // ViT patch matrix silhouette (left rear)
    const vitSil = new THREE.Group()
    vitSil.position.set(-10.5, 4.2, -22)
    vitSil.rotation.set(0.18, 0.42, -0.06)
    const vitBox = track(new THREE.EdgesGeometry(new THREE.BoxGeometry(5.5, 5.5, 0.4)))
    vitSil.add(new THREE.LineSegments(vitBox, silMat))
    const vitGridPts: number[] = []
    for (let k = -2; k <= 2; k++) {
      vitGridPts.push(k, -2.75, 0.21, k, 2.75, 0.21)
      vitGridPts.push(-2.75, k, 0.21, 2.75, k, 0.21)
    }
    const vitGridGeo = track(new THREE.BufferGeometry())
    vitGridGeo.setAttribute('position', new THREE.Float32BufferAttribute(vitGridPts, 3))
    vitSil.add(new THREE.LineSegments(vitGridGeo, silMat))
    bgSilhouettes.add(vitSil)

    // Sparse MoE expert fan silhouette (upper right rear)
    const moeSil = new THREE.Group()
    moeSil.position.set(11.8, 3.0, -28)
    moeSil.rotation.set(0.08, -0.45, 0.04)
    const moeFrameGeo = track(new THREE.EdgesGeometry(new THREE.BoxGeometry(1.1, 4.2, 1.8)))
    for (let e = 0; e < 6; e++) {
      const em = new THREE.LineSegments(moeFrameGeo, silMat)
      em.position.set((e - 2.5) * 1.45, Math.sin(e * 0.7) * 0.28, -Math.abs(e - 2.5) * 0.35)
      moeSil.add(em)
    }
    bgSilhouettes.add(moeSil)

    // Diffusion U-Net arch silhouette (lower rear)
    const unetSil = new THREE.Group()
    unetSil.position.set(6.5, -4.6, -33)
    unetSil.rotation.set(-0.08, -0.25, 0)
    const unetSizes = [4.6, 3.4, 2.4, 1.8, 2.4, 3.4, 4.6]
    unetSizes.forEach((sz, idx) => {
      const ug = track(new THREE.EdgesGeometry(new THREE.BoxGeometry(1.15, sz, 1.15)))
      const ul = new THREE.LineSegments(ug, silMat)
      ul.position.set((idx - 3) * 1.65, -Math.abs(idx - 3) * 0.22, 0)
      unetSil.add(ul)
    })
    bgSilhouettes.add(unetSil)

    // ------------------------------------------------------------------
    // PLANE 3: Proportional Qwen3-0.6B Optical Spire + Interactive Props
    // ------------------------------------------------------------------
    const spire = new THREE.Group()
    scene.add(spire)

    // 5 Token input tiles (crown)
    const tokenTiles: ManagedWafer[] = []
    const tokenBeams: THREE.Mesh[] = []
    const beamGeo = track(new THREE.CylinderGeometry(0.025, 0.025, 0.62, 8))
    const beamMat = track(
      new THREE.MeshBasicMaterial({ color: TENSOR_ROLES.act.color.dark, transparent: true, opacity: 0, depthWrite: false }),
    )
    for (let i = 0; i < 5; i++) {
      const tile = makeWafer(0.72, 0.28, 0.56, 'io', { cols: 2, rows: 1, dots: 0 })
      tile.mesh.position.set(-1.7 + i * 0.85, 4.18, 0.15)
      spire.add(tile.mesh)
      tokenTiles.push(tile)

      const beam = new THREE.Mesh(beamGeo, beamMat)
      beam.position.set(-1.7 + i * 0.85, 3.72, 0.15)
      spire.add(beam)
      tokenBeams.push(beam)
    }

    // Notched Cobalt Blue W_E slab (151,936 x 1,024 compressed log-scale)
    const wEmbed = makeWafer(4.6, 0.72, 0.34, 'weight', {
      cols: 20,
      rows: 6,
      notched: true,
      dots: 0.48,
    })
    wEmbed.mesh.position.set(0, 3.05, 0)
    spire.add(wEmbed.mesh)

    // 5 Optical Cyan X_0 activation pillars on Residual Highway
    const xPillars: ManagedWafer[] = []
    for (let i = 0; i < 5; i++) {
      const p = makeWafer(0.38, 0.92, 0.28, 'act', { cols: 3, rows: 6, dots: 0.55 })
      p.mesh.position.set(-1.5 + i * 0.75, 2.35, 0.52)
      spire.add(p.mesh)
      xPillars.push(p)
    }

    // Residual highway backbone bar (right side)
    const residualRail = makeWafer(0.34, 6.2, 0.32, 'act', { cols: 2, rows: 24, dots: 0.25, opacity: 0.86 })
    residualRail.mesh.position.set(2.65, -0.35, 0)
    spire.add(residualRail.mesh)

    // Act 1: Monolithic SafeTensors shell + laser plane + lifted cyan JSON header wafer
    const monolithGroup = new THREE.Group()
    spire.add(monolithGroup)
    const monolith = makeWafer(4.9, 6.8, 1.5, 'io', { cols: 8, rows: 12, dots: 0.15, opacity: 0.0, depthWrite: false })
    monolith.mesh.position.set(0.2, 0.0, -0.1)
    monolith.mesh.visible = false
    monolithGroup.add(monolith.mesh)

    const headerWafer = makeWafer(5.05, 0.16, 1.65, 'act', { cols: 16, rows: 4, dots: 0.6, opacity: 0.0, depthWrite: false })
    headerWafer.mesh.position.set(0.2, 3.6, -0.1)
    headerWafer.mesh.visible = false
    monolithGroup.add(headerWafer.mesh)

    const laserMat = track(createLaserSliceMaterial(TENSOR_ROLES.agg.color.dark))
    const laserGeo = track(new THREE.PlaneGeometry(6.2, 2.6))
    const laserPlane = new THREE.Mesh(laserGeo, laserMat)
    laserPlane.rotation.x = -Math.PI / 2
    laserPlane.position.set(0.2, 3.45, -0.1)
    monolithGroup.add(laserPlane)

    // Corner bracket dashed lines connecting header wafer to monolith top
    const brkPts: number[] = []
    for (const sx of [-2.3, 2.7]) {
      for (const sz of [-0.9, 0.7]) {
        brkPts.push(sx, 0, sz, sx, 1, sz)
      }
    }
    const brkGeo = track(new THREE.BufferGeometry())
    brkGeo.setAttribute('position', new THREE.Float32BufferAttribute(brkPts, 3))
    const brkMat = track(
      new THREE.LineDashedMaterial({ color: TENSOR_ROLES.act.color.dark, dashSize: 0.14, gapSize: 0.1, transparent: true, opacity: 0 }),
    )
    const brkLines = new THREE.LineSegments(brkGeo, brkMat)
    brkLines.computeLineDistances()
    monolithGroup.add(brkLines)

    // Act 3: RMSNorm 1 Amber aperture ring + Residual Skip Arc + Merge "+"
    const normRingGeo = track(new THREE.TorusGeometry(0.95, 0.08, 18, 64))
    const normRingMat = track(
      new THREE.MeshBasicMaterial({ color: TENSOR_ROLES.agg.color.dark, transparent: true, opacity: 0.85 }),
    )
    const normRing = new THREE.Mesh(normRingGeo, normRingMat)
    normRing.position.set(0.45, 1.55, 0.25)
    normRing.rotation.x = Math.PI / 2
    spire.add(normRing)

    const normSlab1 = makeWafer(2.8, 0.22, 0.56, 'agg', { cols: 12, rows: 1, dots: 0.35 })
    normSlab1.mesh.position.set(0.15, 1.55, 0)
    spire.add(normSlab1.mesh)

    const skipCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(2.65, 2.35, 0.2),
      new THREE.Vector3(3.45, 1.55, 0.65),
      new THREE.Vector3(3.45, 0.55, 0.65),
      new THREE.Vector3(2.65, -0.05, 0.2),
    ])
    const skipGeo = track(new THREE.TubeGeometry(skipCurve, 32, 0.055, 10, false))
    const skipMat = track(
      new THREE.MeshBasicMaterial({ color: TENSOR_ROLES.act.color.dark, transparent: true, opacity: 0.8 }),
    )
    spire.add(new THREE.Mesh(skipGeo, skipMat))

    // Act 4A: True-Proportion GQA Chamber (W_Q = 2x wider than W_K / W_V!)
    const gqaGroup = new THREE.Group()
    gqaGroup.position.set(-0.2, 0.65, 0)
    spire.add(gqaGroup)

    const wQ = makeWafer(4.4, 0.72, 0.24, 'weight', { cols: 16, rows: 4, headDivs: 16, dots: 0.45 })
    wQ.mesh.position.set(0, 0.36, 0.55)
    gqaGroup.add(wQ.mesh)

    const wK = makeWafer(2.2, 0.72, 0.24, 'weight', { cols: 8, rows: 4, headDivs: 8, dots: 0.4 })
    wK.mesh.position.set(-1.1, 0.36, -0.15)
    gqaGroup.add(wK.mesh)

    const wV = makeWafer(2.2, 0.72, 0.24, 'weight', { cols: 8, rows: 4, headDivs: 8, dots: 0.4 })
    wV.mesh.position.set(1.1, 0.36, -0.15)
    gqaGroup.add(wV.mesh)

    // Act 4B: Concentric Amber RoPE Astrolabe Rings
    const ropeGroup = new THREE.Group()
    ropeGroup.position.set(-0.2, 0.7, 0.2)
    spire.add(ropeGroup)
    const ropeRings: THREE.Mesh[] = []
    for (let r = 0; r < 3; r++) {
      const rg = track(new THREE.TorusGeometry(1.1 + r * 0.42, 0.025, 10, 64))
      const rm = track(
        new THREE.MeshBasicMaterial({ color: TENSOR_ROLES.agg.color.dark, transparent: true, opacity: 0.0 }),
      )
      const mesh = new THREE.Mesh(rg, rm)
      mesh.rotation.set(0.38 + r * 0.28, r * 0.5, 0)
      ropeGroup.add(mesh)
      ropeRings.push(mesh)
    }

    // Act 4C: Overhead 3D Attention Spline Arcs + Frosted Causal Mask Wall
    const attnArcGroup = new THREE.Group()
    attnArcGroup.position.set(-0.2, 1.48, 0.95)
    spire.add(attnArcGroup)
    const arcLines: Array<{ line: THREE.Line; mat: THREE.LineBasicMaterial; keyIdx: number }> = []
    const arcX = (i: number) => -1.85 + i * 0.74
    for (let k = 0; k < 6; k++) {
      const pts: THREE.Vector3[] = []
      const x1 = arcX(4) // default query "is"
      const x2 = arcX(k)
      const h = 0.45 + Math.abs(x1 - x2) * 0.42
      const curve = new THREE.QuadraticBezierCurve3(
        new THREE.Vector3(x1, 0, 0),
        new THREE.Vector3((x1 + x2) / 2, h, 0.3),
        new THREE.Vector3(x2, 0, 0),
      )
      pts.push(...curve.getPoints(24))
      const ag = track(new THREE.BufferGeometry().setFromPoints(pts))
      const am = track(
        new THREE.LineBasicMaterial({ color: TENSOR_ROLES.act.color.dark, transparent: true, opacity: 0.0 }),
      )
      const line = new THREE.Line(ag, am)
      attnArcGroup.add(line)
      arcLines.push({ line, mat: am, keyIdx: k })
    }

    // Diagonal frosted glass Causal Mask Wall
    const maskWallGeo = track(new RoundedBoxGeometry(2.6, 2.2, 0.14, 2, 0.04))
    const maskWallMat = track(
      createWaferMaterial({ role: 'agg', isDark: stateRef.current.theme === 'dark', cols: 6, rows: 6, opacity: 0.0, boost: 0.65, depthWrite: false }),
    )
    const maskWall = new THREE.Mesh(maskWallGeo, maskWallMat)
    maskWall.position.set(1.15, 1.4, 1.15)
    maskWall.rotation.z = -Math.PI / 4
    maskWall.visible = false
    spire.add(maskWall)

    // W_O output projection & Norm 2
    const wO = makeWafer(3.6, 0.42, 0.28, 'weight', { cols: 14, rows: 2, dots: 0.3 })
    wO.mesh.position.set(0, -0.35, 0)
    spire.add(wO.mesh)

    const normSlab2 = makeWafer(2.8, 0.22, 0.56, 'agg', { cols: 12, rows: 1, dots: 0.35 })
    normSlab2.mesh.position.set(0.15, -0.82, 0)
    spire.add(normSlab2.mesh)

    // Act 5: 3x-Wide SwiGLU Workbench (gate/up = 5.4 wide!) + 8-Bay Sparse MoE Expert Gallery
    const ffnGroup = new THREE.Group()
    ffnGroup.position.set(-0.35, -1.65, 0)
    spire.add(ffnGroup)

    const ffnGate = makeWafer(5.2, 0.56, 0.24, 'adapter', { cols: 18, rows: 3, dots: 0.48 })
    ffnGate.mesh.position.set(0, 0.24, 0.35)
    ffnGroup.add(ffnGate.mesh)

    const ffnUp = makeWafer(5.2, 0.56, 0.24, 'weight', { cols: 18, rows: 3, dots: 0.45 })
    ffnUp.mesh.position.set(0, 0.24, -0.25)
    ffnGroup.add(ffnUp.mesh)

    const ffnDown = makeWafer(3.8, 0.42, 0.3, 'weight', { cols: 14, rows: 2, dots: 0.35 })
    ffnDown.mesh.position.set(0, -0.45, 0.05)
    ffnGroup.add(ffnDown.mesh)

    // 8-Bay Sparse MoE Expert Gallery (slides open when ffnMode === 'moe')
    const moeGroup = new THREE.Group()
    moeGroup.position.set(-0.35, -1.55, -0.85)
    spire.add(moeGroup)
    const moeExperts: ManagedWafer[] = []
    for (let e = 0; e < 8; e++) {
      const exp = makeWafer(0.54, 1.05, 0.32, e === 1 || e === 5 ? 'adapter' : 'vision', { cols: 3, rows: 5, dots: 0.4, opacity: 0, depthWrite: false })
      exp.mesh.position.set(-2.45 + e * 0.7, 0, 0)
      exp.mesh.visible = false
      moeGroup.add(exp.mesh)
      moeExperts.push(exp)
    }

    // Act 6: Instanced 28-Layer Stack (1 GPU InstancedMesh draw call!)
    const layerInstGeo = track(new RoundedBoxGeometry(3.8, 0.14, 0.9, 1, 0.03))
    const layerInstMat = track(
      new THREE.MeshStandardMaterial({
        color: TENSOR_ROLES.weight.color.dark,
        metalness: 0.25,
        roughness: 0.42,
        transparent: true,
        opacity: 0.0,
      }),
    )
    const layerStack = new THREE.InstancedMesh(layerInstGeo, layerInstMat, 28)
    layerStack.position.set(0, 0, -0.35)
    spire.add(layerStack)

    // Act 6: Family Morph Props (ViT 14x14 Spectral Violet Patch Grid + VLM Signal Coral Bridge)
    const vitMorphGeo = track(new RoundedBoxGeometry(0.28, 0.28, 0.1, 1, 0.02))
    const vitMorphMat = track(
      new THREE.MeshStandardMaterial({
        color: TENSOR_ROLES.vision.color.dark,
        roughness: 0.35,
        metalness: 0.2,
        transparent: true,
        opacity: 0,
      }),
    )
    const vitMorphGrid = new THREE.InstancedMesh(vitMorphGeo, vitMorphMat, 64) // 8x8 representative crisp patch field
    vitMorphGrid.position.set(-2.9, 1.2, 0.4)
    spire.add(vitMorphGrid)

    const vlmBridge = makeWafer(1.4, 0.28, 0.48, 'adapter', { cols: 6, rows: 2, dots: 0.7, opacity: 0, depthWrite: false })
    vlmBridge.mesh.position.set(-1.35, 1.1, 0.4)
    vlmBridge.mesh.visible = false
    spire.add(vlmBridge.mesh)

    // Act 6: Compare Scale Ghost Wireframes (Qwen3-30B-A3B & DeepSeek-V3)
    const scaleGhosts = new THREE.Group()
    spire.add(scaleGhosts)
    const ghostMat = track(
      new THREE.LineBasicMaterial({ color: TENSOR_ROLES.agg.color.dark, transparent: true, opacity: 0 }),
    )
    const ghost30B = new THREE.LineSegments(track(new THREE.EdgesGeometry(new THREE.BoxGeometry(6.2, 10.6, 2.2))), ghostMat)
    ghost30B.position.set(0.6, 0.8, -1.8)
    const ghostDSV3 = new THREE.LineSegments(track(new THREE.EdgesGeometry(new THREE.BoxGeometry(8.8, 13.8, 3.2))), ghostMat)
    ghostDSV3.position.set(1.2, 2.4, -3.4)
    scaleGhosts.add(ghost30B, ghostDSV3)

    // Act 7: Flipped LM Head Pedestal + Instanced 3D Logit Skyline
    const lmHead = makeWafer(4.6, 0.62, 0.34, 'weight', { cols: 20, rows: 5, notched: true, dots: 0.45 })
    lmHead.mesh.position.set(0, -3.35, 0)
    spire.add(lmHead.mesh)

    const logitBarGeo = track(new RoundedBoxGeometry(0.18, 1, 0.18, 1, 0.02))
    const logitBarMat = track(
      new THREE.MeshStandardMaterial({
        color: '#ffffff',
        roughness: 0.3,
        metalness: 0.25,
        transparent: true,
        opacity: 0,
      }),
    )
    const LOGIT_COUNT = 48
    const logitSkyline = new THREE.InstancedMesh(logitBarGeo, logitBarMat, LOGIT_COUNT)
    logitSkyline.position.set(0, -4.45, 0.45)
    spire.add(logitSkyline)

    // Continuous Cubic-Bezier Signal Packets (1 GPU InstancedMesh draw call!)
    const conduitPath = new THREE.CatmullRomCurve3([
      new THREE.Vector3(0, 4.18, 0.58),
      new THREE.Vector3(0, 3.05, 0.62),
      new THREE.Vector3(2.65, 2.35, 0.58),
      new THREE.Vector3(2.65, 1.55, 0.62),
      new THREE.Vector3(0.4, 0.9, 0.85),
      new THREE.Vector3(0, -0.35, 0.58),
      new THREE.Vector3(-0.35, -1.65, 0.62),
      new THREE.Vector3(2.65, -2.5, 0.58),
      new THREE.Vector3(0, -3.35, 0.62),
    ])
    const conduitLineGeo = track(new THREE.BufferGeometry().setFromPoints(conduitPath.getPoints(80)))
    const conduitLineMat = track(
      new THREE.LineBasicMaterial({ color: TENSOR_ROLES.act.color.dark, transparent: true, opacity: 0.35 }),
    )
    spire.add(new THREE.Line(conduitLineGeo, conduitLineMat))

    const PACKET_COUNT = 26
    const packetGeo = track(new THREE.SphereGeometry(0.068, 10, 10))
    const packetMat = track(new THREE.MeshBasicMaterial({ color: TENSOR_ROLES.act.color.dark }))
    const packets = new THREE.InstancedMesh(packetGeo, packetMat, PACKET_COUNT)
    spire.add(packets)

    // Studio Hardware Lighting (warm tungsten key + cool optical fill)
    const ambLight = new THREE.AmbientLight('#FFFFFF', 0.55)
    const keyLight = new THREE.DirectionalLight(OBSERVATORY_STAGE_PALETTE.dark.keyLight, 1.8)
    keyLight.position.set(8, 12, 10)
    const fillLight = new THREE.DirectionalLight(OBSERVATORY_STAGE_PALETTE.dark.fillLight, 0.85)
    fillLight.position.set(-9, 3, 6)
    scene.add(ambLight, keyLight, fillLight)

    // Reusable temp objects (zero per-frame GC allocation!)
    const dummy = new THREE.Object3D()
    const tempCol = new THREE.Color()
    const camPos = new THREE.Vector3()
    const camTarget = new THREE.Vector3()
    const desiredPos = new THREE.Vector3()
    const desiredTarget = new THREE.Vector3()
    const tmpPt = new THREE.Vector3()

    let pointerX = 0
    let pointerY = 0
    const onPointerMove = (e: PointerEvent) => {
      pointerX = (e.clientX / Math.max(1, window.innerWidth)) * 2 - 1
      pointerY = (e.clientY / Math.max(1, window.innerHeight)) * 2 - 1
    }
    window.addEventListener('pointermove', onPointerMove, { passive: true })

    // Pause loop when hidden or offscreen
    let isVisible = true
    let isTabActive = !document.hidden
    const onVisChange = () => {
      isTabActive = !document.hidden
    }
    document.addEventListener('visibilitychange', onVisChange)
    const ro = new ResizeObserver(() => {
      const sz = getSize()
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
      renderer.setSize(sz.w, sz.h)
      camera.aspect = sz.w / sz.h
      camera.updateProjectionMatrix()
    })
    ro.observe(host)

    const io = new IntersectionObserver(entries => {
      isVisible = entries[0]?.isIntersecting ?? true
    })
    io.observe(host)

    // Camera choreography waypoints across Acts 0..8
    const syncThemeColors = (isDark: boolean) => {
      const pal = isDark ? OBSERVATORY_STAGE_PALETTE.dark : OBSERVATORY_STAGE_PALETTE.light
      domeMat.uniforms.uCenterColor.value.set(pal.domeCenter)
      domeMat.uniforms.uEdgeColor.value.set(pal.domeEdge)
      domeMat.uniforms.uRimColor.value.set(isDark ? '#F2A93B' : '#E7C99E')
      domeMat.uniforms.uIsDark.value = isDark ? 1.0 : 0.0
      floorMinorMat.color.set(pal.floorLine)
      floorMajorMat.color.set(pal.floorMajor)
      caliperMat.color.set(pal.caliperInk)
      silMat.color.set(pal.silhouette)
      occMat.opacity = isDark ? 0.34 : 0.08
      keyLight.color.set(pal.keyLight)
      fillLight.color.set(pal.fillLight)
      ambLight.intensity = isDark ? 0.52 : 0.85
      for (const wf of wafers) {
        const rs = TENSOR_ROLES[wf.role]
        wf.mat.uniforms.uRoleColor.value.set(isDark ? rs.color.dark : rs.color.light)
        wf.mat.uniforms.uDeepColor.value.set(isDark ? rs.deep.dark : rs.deep.light)
        wf.mat.uniforms.uRimAmber.value.set(pal.rimLight)
        wf.mat.uniforms.uSurfaceTone.value.set(isDark ? '#161A23' : '#F4F1EB')
        wf.mat.uniforms.uIsDark.value = isDark ? 1.0 : 0.0
      }
      maskWallMat.uniforms.uRoleColor.value.set(isDark ? TENSOR_ROLES.agg.color.dark : TENSOR_ROLES.agg.color.light)
      maskWallMat.uniforms.uIsDark.value = isDark ? 1.0 : 0.0
      normRingMat.color.set(isDark ? TENSOR_ROLES.agg.color.dark : TENSOR_ROLES.agg.color.light)
      skipMat.color.set(isDark ? TENSOR_ROLES.act.color.dark : TENSOR_ROLES.act.color.light)
      conduitLineMat.color.set(isDark ? TENSOR_ROLES.act.color.dark : TENSOR_ROLES.act.color.light)
      packetMat.color.set(isDark ? TENSOR_ROLES.act.color.dark : TENSOR_ROLES.act.color.light)
      layerInstMat.color.set(isDark ? TENSOR_ROLES.weight.color.dark : TENSOR_ROLES.weight.color.light)
      vitMorphMat.color.set(isDark ? TENSOR_ROLES.vision.color.dark : TENSOR_ROLES.vision.color.light)
      ghostMat.color.set(isDark ? TENSOR_ROLES.agg.color.dark : TENSOR_ROLES.agg.color.light)
    }

    let lastTheme: 'light' | 'dark' | null = null
    let raf = 0
    let startTime = performance.now()
    let hasInitCam = false

    const renderFrame = (now: number) => {
      raf = requestAnimationFrame(renderFrame)
      if (!isVisible || !isTabActive) return

      const st = stateRef.current
      const isDark = st.theme === 'dark'
      if (lastTheme !== st.theme) {
        syncThemeColors(isDark)
        lastTheme = st.theme
      }

      const elapsed = st.reducedMotion ? 0 : Math.max(0, (now - startTime) * 0.001)
      const p = Math.max(0, Math.min(1, progressRef.current))
      const isNarrow = camera.aspect < 0.85

      // Act influence envelopes
      const wVault = bell(p, 0.08, 0.13, 0.20, 0.25)
      const envEmbed = bell(p, 0.20, 0.25, 0.33, 0.38)
      const wNorm = bell(p, 0.33, 0.37, 0.44, 0.48)
      const wAttnA = bell(p, 0.44, 0.48, 0.52, 0.56)
      const wAttnB = bell(p, 0.49, 0.53, 0.57, 0.61)
      const wAttnC = bell(p, 0.54, 0.58, 0.63, 0.67)
      const wFfn = bell(p, 0.62, 0.66, 0.74, 0.78)
      const wDepth = bell(p, 0.74, 0.79, 0.86, 0.90)
      const wLogits = bell(p, 0.85, 0.89, 0.94, 0.97)
      const wLaunch = smoothstep(0.92, 0.99, p)
      const localDropActive = st.localPreview !== null && p < 0.16

      // Camera target choreography (desktop keeps spire right-of-center x ≈ 64%)
      const xBias = isNarrow ? 0 : -2.2
      if (p < 0.11) {
        const t = smoothstep(0, 0.11, p)
        desiredPos.set(lerp(5.2, 6.2, t), lerp(1.3, 2.2, t), lerp(19.2, 16.5, t))
        desiredTarget.set(xBias, lerp(0.1, 0.35, t), 0)
      } else if (p < 0.22) {
        const t = smoothstep(0.11, 0.22, p)
        desiredPos.set(lerp(6.2, 4.8, t), lerp(2.2, 3.8, t), lerp(16.5, 14.4, t))
        desiredTarget.set(xBias, lerp(0.35, 1.35, t), 0)
      } else if (p < 0.35) {
        const t = smoothstep(0.22, 0.35, p)
        desiredPos.set(lerp(4.8, 2.2, t), lerp(3.8, 3.55, t), lerp(14.4, 11.8, t))
        desiredTarget.set(xBias * 0.75, lerp(1.35, 2.95, t), 0)
      } else if (p < 0.46) {
        const t = smoothstep(0.35, 0.46, p)
        desiredPos.set(lerp(2.2, 5.4, t), lerp(3.55, 2.1, t), lerp(11.8, 10.6, t))
        desiredTarget.set(xBias * 0.65, lerp(2.95, 1.35, t), 0)
      } else if (p < 0.64) {
        // 3 continuous camera beats inside Attention climax
        if (p < 0.52) {
          const t = smoothstep(0.46, 0.52, p)
          desiredPos.set(lerp(5.4, 5.8, t), lerp(2.1, 1.35, t), lerp(10.6, 9.6, t))
          desiredTarget.set(xBias * 0.6, lerp(1.35, 0.85, t), 0.1)
        } else if (p < 0.58) {
          const t = smoothstep(0.52, 0.58, p)
          desiredPos.set(lerp(5.8, -2.6, t), lerp(1.35, 2.8, t), lerp(9.6, 10.6, t))
          desiredTarget.set(xBias * 0.65, lerp(0.85, 1.0, t), 0.3)
        } else {
          const t = smoothstep(0.58, 0.64, p)
          desiredPos.set(lerp(-2.6, 0.6, t), lerp(2.8, 4.9, t), lerp(10.6, 11.2, t))
          desiredTarget.set(xBias * 0.55, lerp(1.0, 1.3, t), 0.5)
        }
      } else if (p < 0.76) {
        const t = smoothstep(0.64, 0.76, p)
        desiredPos.set(lerp(0.6, -4.4, t), lerp(4.9, -0.35, t), lerp(11.2, 12.8, t))
        desiredTarget.set(xBias * 0.7, lerp(1.3, -1.45, t), -0.1)
      } else if (p < 0.87) {
        const t = smoothstep(0.76, 0.87, p)
        desiredPos.set(lerp(-4.4, 7.6, t), lerp(-0.35, 1.6, t), lerp(12.8, 22.8, t))
        desiredTarget.set(xBias * 0.9, lerp(-1.45, 0.15, t), -0.6)
      } else if (p < 0.94) {
        const t = smoothstep(0.87, 0.94, p)
        desiredPos.set(lerp(7.6, 3.6, t), lerp(1.6, -2.2, t), lerp(22.8, 12.6, t))
        desiredTarget.set(xBias * 0.65, lerp(0.15, -3.55, t), 0.25)
      } else {
        const t = smoothstep(0.94, 1.0, p)
        desiredPos.set(lerp(3.6, 6.2, t), lerp(-2.2, 3.0, t), lerp(12.6, 26.0, t))
        desiredTarget.set(0, lerp(-3.55, -0.2, t), 0)
      }

      if (isNarrow) {
        desiredPos.z *= 1.56
        desiredTarget.y -= 0.45
      }

      // Gentle ±4° pointer parallax
      const px = st.reducedMotion ? 0 : pointerX * 0.9
      const py = st.reducedMotion ? 0 : -pointerY * 0.55
      desiredPos.x += px
      desiredPos.y += py

      if (!hasInitCam) {
        camPos.copy(desiredPos)
        camTarget.copy(desiredTarget)
        hasInitCam = true
      } else {
        const damp = st.reducedMotion ? 1 : 0.1
        camPos.lerp(desiredPos, damp)
        camTarget.lerp(desiredTarget, damp)
      }
      camera.position.copy(camPos)
      camera.lookAt(camTarget)

      // Plane 2 Parallax Silhouettes
      bgSilhouettes.position.set(-pointerX * 0.6, p * 3.8 + pointerY * 0.4, 0)
      vitSil.rotation.y = 0.42 + elapsed * 0.04
      moeSil.rotation.y = -0.45 - elapsed * 0.03
      silMat.opacity = (isDark ? 0.20 : 0.15) * (1 - wLaunch * 0.55)

      // Act 1 SafeTensors monolith + tungsten/cyan laser slice (also triggers on hero local drop!)
      const sliceStrength = localDropActive ? 1 : wVault
      const monoOp = sliceStrength * (localDropActive ? 0.58 : 0.72)
      const hdrOp = sliceStrength * 0.96
      const laserOp = sliceStrength * 0.82
      monolith.mesh.visible = monoOp > 0.008
      monolith.mat.uniforms.uOpacity.value = monoOp
      headerWafer.mesh.visible = hdrOp > 0.008
      headerWafer.mat.uniforms.uOpacity.value = hdrOp
      headerWafer.mat.uniforms.uBoost.value = sliceStrength
      headerWafer.mesh.position.y = lerp(3.45, localDropActive ? 4.4 : 4.25, sliceStrength)
      laserPlane.visible = laserOp > 0.008
      laserMat.uniforms.uOpacity.value = laserOp
      laserMat.uniforms.uColor.value.set(
        localDropActive ? TENSOR_ROLES.act.color.dark : TENSOR_ROLES.agg.color.dark,
      )
      laserMat.uniforms.uTime.value = elapsed
      laserPlane.position.y = 3.45 + Math.sin(elapsed * 1.4) * 0.08
      brkLines.visible = sliceStrength * 0.78 > 0.008
      brkMat.opacity = sliceStrength * 0.78
      brkLines.scale.y = headerWafer.mesh.position.y - 3.35
      brkLines.position.y = 3.35

      // Act 2 Token tiles & cyan beams
      tokenTiles.forEach((tile, i) => {
        const hovered = st.hoveredTokenIdx === i
        const op = lerp(0.92, 0.18, wLaunch)
        tile.mesh.position.y = 4.18 + Math.sin(elapsed * 1.3 + i * 0.8) * 0.03 * (1 - envEmbed) + (hovered ? 0.18 : 0)
        tile.mat.uniforms.uBoost.value = hovered ? 1.0 : lerp(0.35, 0.95, envEmbed)
        tile.mat.uniforms.uOpacity.value = op
        tile.mesh.visible = op > 0.008
      })
      const bmOp = lerp(0.22, 0.88, envEmbed) * (1 - wLaunch * 0.8)
      beamMat.opacity = bmOp
      tokenBeams.forEach(b => {
        b.visible = bmOp > 0.008
      })

      // Update wafer shader time & act focus/context emphasis
      const spireFade = lerp(1.0, 0.34, wLaunch)
      wEmbed.mat.uniforms.uBoost.value = lerp(0.35, 1.0, Math.max(envEmbed, wLogits * 0.8))
      wEmbed.mat.uniforms.uOpacity.value = wEmbed.baseOpacity * spireFade * (1 - wVault * 0.45)
      xPillars.forEach((xp, i) => {
        const hi = st.hoveredTokenIdx === i ? 1.0 : Math.max(envEmbed, wNorm * 0.85)
        xp.mat.uniforms.uBoost.value = lerp(0.3, 0.95, hi)
        xp.mat.uniforms.uOpacity.value = xp.baseOpacity * spireFade * (1 - wVault * 0.5)
      })

      normSlab1.mat.uniforms.uBoost.value = lerp(0.3, 1.0, wNorm)
      normRingMat.opacity = lerp(0.22, 0.95, wNorm) * spireFade
      normRing.rotation.z = elapsed * 0.5
      skipMat.opacity = lerp(0.28, 0.95, wNorm) * spireFade

      // Act 4A GQA + 4B RoPE Astrolabe + 4C Overhead Arcs & Causal Mask Wall
      const gqaBoost = Math.max(wAttnA, wAttnB * 0.8, wAttnC * 0.65)
      wQ.mat.uniforms.uBoost.value = lerp(0.35, 1.0, gqaBoost)
      wK.mat.uniforms.uBoost.value = lerp(0.35, 1.0, gqaBoost)
      wV.mat.uniforms.uBoost.value = lerp(0.35, 1.0, gqaBoost)
      ropeRings.forEach((ring, ri) => {
        const rOp = wAttnB * 0.85 * spireFade
        ;(ring.material as THREE.MeshBasicMaterial).opacity = rOp
        ring.visible = rOp > 0.008
        ring.rotation.z = elapsed * (0.45 + ri * 0.2)
      })

      const row = computeAct4RowPercents(st.activeQueryIdx, st.maskMode)
      arcLines.forEach(({ line, mat, keyIdx }) => {
        const w = row.weights[keyIdx]
        const active = w !== null
        const arcOp = wAttnC * (active ? 0.34 + (w ?? 0) * 0.66 : 0.06) * spireFade
        mat.opacity = arcOp
        line.visible = arcOp > 0.008
        mat.color.set(
          isDark
            ? active
              ? keyIdx === 3 || keyIdx === 1
                ? TENSOR_ROLES.adapter.color.dark
                : TENSOR_ROLES.act.color.dark
              : '#465066'
            : active
              ? keyIdx === 3 || keyIdx === 1
                ? TENSOR_ROLES.adapter.color.light
                : TENSOR_ROLES.weight.color.light
              : '#B8B1A2',
        )
        // Redraw curve subtly from active query
        const x1 = arcX(st.activeQueryIdx)
        const x2 = arcX(keyIdx)
        const h = 0.45 + Math.abs(x1 - x2) * 0.42
        const curve = new THREE.QuadraticBezierCurve3(
          new THREE.Vector3(x1, 0, 0),
          new THREE.Vector3((x1 + x2) / 2, h, 0.35),
          new THREE.Vector3(x2, 0, 0),
        )
        line.geometry.setFromPoints(curve.getPoints(20))
      })

      // Causal Mask Wall shatters/slides depending on mask mode
      const wallTargetOp =
        wAttnC * (st.maskMode === 'bidirectional' ? 0.0 : st.maskMode === 'sliding' ? 0.45 : 0.78) * spireFade
      maskWallMat.uniforms.uOpacity.value = wallTargetOp
      maskWall.visible = wallTargetOp > 0.008
      maskWall.position.x = st.maskMode === 'sliding' ? 0.4 : 1.15

      // Act 5 Dense SwiGLU vs Sparse MoE Expert Gallery
      const moeActive = st.ffnMode === 'moe' ? 1 : 0
      ffnGate.mat.uniforms.uBoost.value = lerp(0.3, 1.0, wFfn * (1 - moeActive * 0.4))
      ffnUp.mat.uniforms.uBoost.value = lerp(0.3, 0.95, wFfn * (1 - moeActive * 0.4))
      ffnDown.mat.uniforms.uBoost.value = lerp(0.3, 0.9, wFfn)
      const activePair =
        st.moeTokenIdx === 0 ? [1, 5] : st.moeTokenIdx === 1 ? [0, 4] : [2, 6]
      moeExperts.forEach((exp, ei) => {
        const isLit = activePair.includes(ei)
        const eOp = wFfn * moeActive * (isLit ? 0.96 : 0.32) * spireFade
        exp.mat.uniforms.uOpacity.value = eOp
        exp.mesh.visible = eOp > 0.008
        exp.mat.uniforms.uBoost.value = isLit ? 1.0 : 0.15
        exp.mesh.position.z = isLit ? 0.25 : -0.15
      })

      // Act 6: 28-Layer Instanced Stack + Cascade Wave
      const stackOp = wDepth * (st.familyMorph === 'vision' ? 0.4 : 0.86) * spireFade
      layerInstMat.opacity = stackOp
      layerStack.visible = stackOp > 0.008
      const totalL = 28
      for (let l = 0; l < totalL; l++) {
        const ly = 4.2 - (l / (totalL - 1)) * 8.4
        const wave = 0.5 + 0.5 * Math.sin(elapsed * 4.5 - l * 0.38)
        const sx = st.familyMorph === 'moe' ? 1.25 : st.familyMorph === 'vision' ? 0.72 : 1.0
        dummy.position.set(st.familyMorph === 'vlm' ? 1.1 : 0, ly, -0.45)
        dummy.scale.set(sx + wave * 0.04, 1, 1)
        dummy.updateMatrix()
        layerStack.setMatrixAt(l, dummy.matrix)
        tempCol.set(
          l % 4 === 0 && wave > 0.65
            ? TENSOR_ROLES.act.color.dark
            : isDark
              ? TENSOR_ROLES.weight.color.dark
              : TENSOR_ROLES.weight.color.light,
        )
        layerStack.setColorAt(l, tempCol)
      }
      layerStack.instanceMatrix.needsUpdate = true
      if (layerStack.instanceColor) layerStack.instanceColor.needsUpdate = true

      // Act 6 Family Morph: ViT patch grid & VLM projector bridge
      const showVit = wDepth * (st.familyMorph === 'vision' || st.familyMorph === 'vlm' ? 1 : 0)
      vitMorphMat.opacity = showVit * 0.9 * spireFade
      vitMorphGrid.visible = vitMorphMat.opacity > 0.008
      for (let g = 0; g < 64; g++) {
        const gx = (g % 8 - 3.5) * 0.34
        const gy = (Math.floor(g / 8) - 3.5) * 0.34
        dummy.position.set(gx, gy, Math.sin(elapsed * 2 + g * 0.2) * 0.04)
        dummy.scale.set(1, 1, 1)
        dummy.updateMatrix()
        vitMorphGrid.setMatrixAt(g, dummy.matrix)
      }
      vitMorphGrid.instanceMatrix.needsUpdate = true
      const vlmOp = wDepth * (st.familyMorph === 'vlm' ? 0.95 : 0) * spireFade
      vlmBridge.mat.uniforms.uOpacity.value = vlmOp
      vlmBridge.mesh.visible = vlmOp > 0.008
      const ghOp = wDepth * (st.compareScale ? 0.42 : 0)
      ghostMat.opacity = ghOp
      scaleGhosts.visible = ghOp > 0.008

      // Act 7: Instanced 3D Logit Skyline ("Paris" = 71.4% winner rockets upward!)
      const lgOp = wLogits * 0.94 * spireFade
      logitBarMat.opacity = lgOp
      logitSkyline.visible = lgOp > 0.008
      const barBaseH = [3.65, 0.72, 0.42, 0.38, 0.32]
      for (let i = 0; i < LOGIT_COUNT; i++) {
        const rowX = (i - LOGIT_COUNT / 2) * 0.165
        const targetH = i === 24 ? barBaseH[0] : i === 25 ? barBaseH[1] : i === 26 ? barBaseH[2] : i === 23 ? barBaseH[3] : i === 27 ? barBaseH[4] : 0.08 + Math.abs(Math.sin(i * 1.7 + elapsed)) * 0.16
        const h = Math.max(0.05, targetH * wLogits)
        dummy.position.set(rowX, h / 2, i === 24 ? 0.18 : 0)
        dummy.scale.set(i === 24 ? 1.55 : 0.85, h, i === 24 ? 1.55 : 0.85)
        dummy.updateMatrix()
        logitSkyline.setMatrixAt(i, dummy.matrix)
        tempCol.set(
          i === 24
            ? isDark
              ? TENSOR_ROLES.adapter.color.dark
              : TENSOR_ROLES.adapter.color.light
            : i === 25
              ? isDark
                ? TENSOR_ROLES.act.color.dark
                : TENSOR_ROLES.act.color.light
              : isDark
                ? TENSOR_ROLES.weight.color.dark
                : TENSOR_ROLES.weight.color.light,
        )
        logitSkyline.setColorAt(i, tempCol)
      }
      logitSkyline.instanceMatrix.needsUpdate = true
      if (logitSkyline.instanceColor) logitSkyline.instanceColor.needsUpdate = true

      // Update shared uniform clock (do not clobber wafers faded explicitly per act)
      for (const wf of wafers) {
        wf.mat.uniforms.uTime.value = elapsed
        if (
          wf !== monolith &&
          wf !== headerWafer &&
          wf !== vlmBridge &&
          wf !== wEmbed &&
          !xPillars.includes(wf) &&
          !tokenTiles.includes(wf) &&
          !moeExperts.includes(wf)
        ) {
          wf.mat.uniforms.uOpacity.value = wf.baseOpacity * spireFade * (1 - wVault * 0.55)
        }
      }
      maskWallMat.uniforms.uTime.value = elapsed

      // Continuous glowing signal packets along conduit spline (always wrap strictly into [0, 1))
      for (let i = 0; i < PACKET_COUNT; i++) {
        const rawU = (i / PACKET_COUNT) + elapsed * (st.reducedMotion ? 0 : 0.12)
        const u = Math.min(0.9999, ((rawU % 1) + 1) % 1)
        conduitPath.getPointAt(u, tmpPt)
        dummy.position.copy(tmpPt)
        const s = (0.75 + 0.35 * Math.sin(elapsed * 4 + i)) * spireFade
        dummy.scale.setScalar(s)
        dummy.updateMatrix()
        packets.setMatrixAt(i, dummy.matrix)
      }
      packets.instanceMatrix.needsUpdate = true
      conduitLineMat.opacity = 0.34 * spireFade

      // Gentle alive rotation on spire
      spire.rotation.y = Math.sin(elapsed * 0.25) * 0.04

      // Render Plane 0 studio dome then full 3D observatory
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
      for (const d of disposables) d.dispose()
      renderer.dispose()
      if (renderer.domElement.parentNode === host) {
        host.removeChild(renderer.domElement)
      }
    }
  }, [progressRef])

  if (webglUnavailable) {
    return (
      <div className="obs-webgl-fallback" role="img" aria-label="Optical Observatory tensor spire schematic">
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
