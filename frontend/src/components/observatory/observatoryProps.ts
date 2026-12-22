import * as THREE from 'three'
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js'
import { TENSOR_ROLES } from '../../styles/tokens'
import {
  computeMatrixDemo,
  computeSoftmaxLogits,
  DEMO_ACTIVE_ROW,
  DEMO_DIAL_COL,
  DEMO_INPUT_VEC,
  PROMPT_TOKENS,
  SCALE_COMPARISONS,
  type CustomToken,
} from './observatoryData'
import { createShowcaseTextPlane, ShowcaseResources } from './showcaseShader'

const SANS = 'Inter, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif'
const MONO = '"IBM Plex Mono", ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace'

function fmtSigned(v: number): string {
  return `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(2)}`
}

function makeTex(reg: ShowcaseResources, w: number, h: number, draw: (ctx: CanvasRenderingContext2D, w: number, h: number) => void): THREE.CanvasTexture | null {
  if (typeof document === 'undefined') return null
  const c = document.createElement('canvas')
  c.width = w
  c.height = h
  const ctx = c.getContext('2d')
  if (!ctx) return null
  draw(ctx, w, h)
  const tex = new THREE.CanvasTexture(c)
  tex.colorSpace = THREE.SRGBColorSpace
  tex.anisotropy = 8
  tex.generateMipmaps = true
  tex.minFilter = THREE.LinearMipmapLinearFilter
  tex.magFilter = THREE.LinearFilter
  return reg.trackTex(tex)
}

/* -------------------------------------------------------------------------
 * 1. Living Optical Signal Pulses (1 InstancedMesh draw call across spire!)
 * ------------------------------------------------------------------------- */
export interface SignalPulseRig {
  mesh: THREE.InstancedMesh
  mat: THREE.MeshBasicMaterial
  curve: THREE.CatmullRomCurve3
  count: number
}

export function buildSignalPulseRig(reg: ShowcaseResources, pts: THREE.Vector3[], isDark: boolean): SignalPulseRig {
  const count = 32
  const curve = new THREE.CatmullRomCurve3(pts, false, 'catmullrom', 0.35)
  const geo = reg.trackGeo(new THREE.SphereGeometry(0.42, 10, 8))
  const mat = reg.trackMat(
    new THREE.MeshBasicMaterial({
      color: '#ffffff',
      transparent: true,
      opacity: isDark ? 0.88 : 0.72,
      depthWrite: false,
      toneMapped: false,
    }),
  )
  const mesh = new THREE.InstancedMesh(geo, mat, count)
  mesh.renderOrder = 10
  const col = new THREE.Color()
  for (let i = 0; i < count; i++) {
    col.set(i % 3 === 0 ? TENSOR_ROLES.agg.color[isDark ? 'dark' : 'light'] : TENSOR_ROLES.act.color[isDark ? 'dark' : 'light'])
    mesh.setColorAt(i, col)
  }
  if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true
  return { mesh, mat, curve, count }
}

/* -------------------------------------------------------------------------
 * 2. Ch 01 — Translucent Code Glass Plane + Amber Scan Bar + Cobalt Particles
 * ------------------------------------------------------------------------- */
export interface Ch1CodeRig {
  group: THREE.Group
  cardMat: THREE.MeshBasicMaterial
  scanBar: THREE.Mesh
  scanMat: THREE.MeshBasicMaterial
  particles: THREE.InstancedMesh
  partMat: THREE.MeshBasicMaterial
  partCount: number
  backpropWave: THREE.Mesh
  backpropMat: THREE.MeshBasicMaterial
  morphCanvas: HTMLCanvasElement
  morphTex: THREE.CanvasTexture
  morphMat: THREE.MeshBasicMaterial
  morphMesh: THREE.Mesh
  lastMorphStep: number
  h: number
}

function paintMorphCard(canvas: HTMLCanvasElement, stepIdx: number, isDark: boolean) {
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  const words = ['banana', 'city', 'London', 'Paris']
  const w = canvas.width
  const h = canvas.height
  ctx.clearRect(0, 0, w, h)
  ctx.fillStyle = isDark ? 'rgba(19, 22, 28, 0.94)' : 'rgba(255, 255, 255, 0.96)'
  ctx.beginPath()
  ctx.roundRect(6, 6, w - 12, h - 12, 22)
  ctx.fill()
  ctx.strokeStyle = stepIdx >= 3 ? (isDark ? '#38D3E8' : '#0B7285') : (isDark ? '#FB7185' : '#BE123C')
  ctx.lineWidth = 5
  ctx.stroke()

  ctx.font = `600 22px ${MONO}`
  ctx.fillStyle = isDark ? '#F5A623' : '#B45309'
  ctx.textAlign = 'left'
  ctx.fillText('TRAINING · ILLUSTRATION', 34, 48)

  const cur = words[Math.min(3, Math.max(0, stepIdx))]
  ctx.font = `700 64px ${SANS}`
  ctx.fillStyle = isDark ? '#F0F2F5' : '#14161A'
  ctx.textAlign = 'center'
  ctx.fillText(`"${cur}"`, w / 2, h / 2 + 12)

  ctx.font = `500 22px ${MONO}`
  ctx.fillStyle = isDark ? '#A4AEBE' : '#5E6574'
  const trail = words.map((wd, i) => (i === stepIdx ? `[${wd}]` : wd)).join(' → ')
  ctx.fillText(trail, w / 2, h - 34)
}

export function buildCh1CodeRig(reg: ShowcaseResources, anchor: THREE.Vector3, isDark: boolean): Ch1CodeRig {
  const group = new THREE.Group()
  group.position.copy(anchor)
  const w = 44
  const h = 23.5
  const tex = makeTex(reg, 880, 470, (ctx, cw, ch) => {
    ctx.fillStyle = isDark ? 'rgba(16, 20, 28, 0.90)' : 'rgba(255, 255, 255, 0.94)'
    ctx.beginPath()
    ctx.roundRect(6, 6, cw - 12, ch - 12, 22)
    ctx.fill()
    ctx.strokeStyle = isDark ? 'rgba(242, 169, 59, 0.65)' : 'rgba(180, 83, 9, 0.55)'
    ctx.lineWidth = 4
    ctx.stroke()
    ctx.font = `600 22px ${MONO}`
    ctx.fillStyle = isDark ? '#F5A623' : '#B45309'
    ctx.fillText('IF / ELSE RULES?  ZERO.', 38, 56)
    const rows: Array<Array<[string, string]>> = [
      [['if ', '#F5A623'], ['prompt == ', isDark ? '#D0D7E2' : '#434A58'], ['"capital of France"', isDark ? '#38D3E8' : '#0B7285'], [':', isDark ? '#D0D7E2' : '#434A58']],
      [['    return ', '#F5A623'], ['"Paris"', isDark ? '#38D3E8' : '#0B7285']],
      [['elif ', '#F5A623'], ['prompt == ', isDark ? '#D0D7E2' : '#434A58'], ['"capital of Japan"', isDark ? '#38D3E8' : '#0B7285'], [':', isDark ? '#D0D7E2' : '#434A58']],
      [['else: ', '#F5A623'], ['# endless rules needed', isDark ? '#7E8A9E' : '#64748B']],
    ]
    ctx.font = `500 32px ${MONO}`
    rows.forEach((segs, ri) => {
      let x = 40
      const y = 138 + ri * 62
      for (const [t, c] of segs) {
        ctx.fillStyle = t === 'if ' || t === '    return ' || t === 'elif ' || t === 'else: ' ? (isDark ? '#F5A623' : '#B45309') : c
        ctx.fillText(t, x, y)
        x += ctx.measureText(t).width
      }
    })
    ctx.font = `600 22px ${SANS}`
    ctx.fillStyle = isDark ? '#5B9AFF' : '#1D5BD6'
    ctx.fillText('Dissolves into 596.05M learned weights →', 40, ch - 38)
  })
  const cardMat = reg.trackMat(
    new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: 0, depthWrite: false, depthTest: false, toneMapped: false }),
  )
  const card = new THREE.Mesh(reg.trackGeo(new THREE.PlaneGeometry(w, h)), cardMat)
  card.rotation.y = 0.22
  card.renderOrder = 16
  group.add(card)

  const scanMat = reg.trackMat(
    new THREE.MeshBasicMaterial({
      color: TENSOR_ROLES.agg.color[isDark ? 'dark' : 'light'],
      transparent: true,
      opacity: 0,
      depthWrite: false,
      depthTest: false,
      toneMapped: false,
    }),
  )
  const scanBar = new THREE.Mesh(reg.trackGeo(new THREE.PlaneGeometry(w + 2.2, 0.72)), scanMat)
  scanBar.position.set(0, 0, 0.4)
  scanBar.rotation.y = 0.22
  scanBar.renderOrder = 17
  group.add(scanBar)

  const partCount = 36
  const partMat = reg.trackMat(
    new THREE.MeshBasicMaterial({
      color: TENSOR_ROLES.weight.color[isDark ? 'dark' : 'light'],
      transparent: true,
      opacity: 0,
      depthWrite: false,
      toneMapped: false,
    }),
  )
  const particles = new THREE.InstancedMesh(reg.trackGeo(new THREE.BoxGeometry(1.15, 1.15, 1.15)), partMat, partCount)
  particles.renderOrder = 15
  group.add(particles)

  // Red/Amber backward error wave bar sweeping UP the tower during "How It Learned"
  const backpropMat = reg.trackMat(
    new THREE.MeshBasicMaterial({
      color: isDark ? '#FB7185' : '#BE123C',
      transparent: true,
      opacity: 0,
      side: THREE.DoubleSide,
      depthWrite: false,
      depthTest: false,
      toneMapped: false,
    }),
  )
  const backpropWave = new THREE.Mesh(reg.trackGeo(new THREE.PlaneGeometry(82, 2.2)), backpropMat)
  backpropWave.position.set(22, -40, -6)
  backpropWave.renderOrder = 14
  group.add(backpropWave)

  // Floating illustration preview card morphing banana -> city -> London -> Paris
  const morphCanvas = document.createElement('canvas')
  morphCanvas.width = 640
  morphCanvas.height = 240
  paintMorphCard(morphCanvas, 0, isDark)
  const morphTex = reg.trackTex(new THREE.CanvasTexture(morphCanvas))
  morphTex.colorSpace = THREE.SRGBColorSpace
  morphTex.anisotropy = 8
  const morphMat = reg.trackMat(
    new THREE.MeshBasicMaterial({ map: morphTex, transparent: true, opacity: 0, depthWrite: false, depthTest: false, toneMapped: false }),
  )
  const morphMesh = new THREE.Mesh(reg.trackGeo(new THREE.PlaneGeometry(38, 14.2)), morphMat)
  morphMesh.position.set(0, 0, 2.2)
  morphMesh.rotation.y = 0.14
  morphMesh.renderOrder = 18
  group.add(morphMesh)

  group.visible = false
  return {
    group,
    cardMat,
    scanBar,
    scanMat,
    particles,
    partMat,
    partCount,
    backpropWave,
    backpropMat,
    morphCanvas,
    morphTex,
    morphMat,
    morphMesh,
    lastMorphStep: 0,
    h,
  }
}

export function updateCh1MorphCard(rig: Ch1CodeRig, stepIdx: number, isDark: boolean) {
  if (rig.lastMorphStep === stepIdx) return
  paintMorphCard(rig.morphCanvas, stepIdx, isDark)
  rig.morphTex.needsUpdate = true
  rig.lastMorphStep = stepIdx
}

/* -------------------------------------------------------------------------
 * 3. Ch 02 — True 3D Beveled W_Q Wafer + Floating INPUT Tiles + Dot Beams
 * ------------------------------------------------------------------------- */
export interface Ch2MatrixRig {
  group: THREE.Group
  waferMat: THREE.MeshStandardMaterial
  faceMat: THREE.MeshBasicMaterial
  faceCanvas: HTMLCanvasElement
  faceTex: THREE.CanvasTexture
  inputMats: THREE.MeshBasicMaterial[]
  inputTileMats: THREE.MeshStandardMaterial[]
  outMat: THREE.MeshBasicMaterial
  outBoxMat: THREE.MeshStandardMaterial
  outCanvas: HTMLCanvasElement
  outTex: THREE.CanvasTexture
  vBeams: THREE.Mesh[]
  vBeamMats: THREE.MeshBasicMaterial[]
  hBeamMat: THREE.MeshBasicMaterial
  packets: THREE.Mesh[]
  packetMats: THREE.MeshBasicMaterial[]
  lastDial: number
}

function paintCh2WaferFace(canvas: HTMLCanvasElement, dial: number, isDark: boolean) {
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  const w = canvas.width
  const h = canvas.height
  const demo = computeMatrixDemo(dial)
  ctx.clearRect(0, 0, w, h)
  ctx.fillStyle = isDark ? '#0D1320' : '#F4F6FB'
  ctx.fillRect(0, 0, w, h)

  // Subtle etched wafer outer frame
  ctx.strokeStyle = isDark ? 'rgba(91, 154, 255, 0.65)' : 'rgba(29, 91, 214, 0.55)'
  ctx.lineWidth = 4
  ctx.strokeRect(8, 8, w - 16, h - 16)

  const cols = 6
  const rows = 4
  const padX = 56
  const padTop = 54
  const padBot = 62
  const gap = 12
  const cw = (w - padX * 2 - gap * (cols - 1)) / cols
  const ch = (h - padTop - padBot - gap * (rows - 1)) / rows

  ctx.font = `600 20px ${MONO}`
  ctx.fillStyle = isDark ? '#5B9AFF' : '#1D5BD6'
  ctx.textBaseline = 'middle'
  ctx.textAlign = 'left'
  ctx.fillText('W_Q [2048, 1024]  ·  zoomed 4×6 slice', padX, 28)

  demo.rows.forEach((row, ri) => {
    const ry = padTop + ri * (ch + gap)
    const isActRow = ri === DEMO_ACTIVE_ROW
    ctx.font = `600 20px ${MONO}`
    ctx.textAlign = 'right'
    ctx.fillStyle = isActRow ? (isDark ? '#F5A623' : '#B45309') : (isDark ? '#708096' : '#64748B')
    ctx.fillText(`r${ri}`, padX - 14, ry + ch / 2)

    row.forEach((val, ci) => {
      const cx = padX + ci * (cw + gap)
      const isDial = isActRow && ci === DEMO_DIAL_COL
      const mag = Math.min(1, Math.abs(val))
      const isPos = val >= 0
      let fill: string
      if (isDial) {
        fill = isDark ? `rgba(245, 166, 35, ${0.28 + mag * 0.30})` : `rgba(180, 83, 9, ${0.14 + mag * 0.18})`
      } else if (isPos) {
        fill = isDark ? `rgba(56, 211, 232, ${0.10 + mag * 0.24})` : `rgba(29, 91, 214, ${0.07 + mag * 0.15})`
      } else {
        fill = isDark ? `rgba(251, 113, 133, ${0.10 + mag * 0.24})` : `rgba(190, 18, 60, ${0.07 + mag * 0.14})`
      }
      ctx.fillStyle = fill
      ctx.beginPath()
      ctx.roundRect(cx, ry, cw, ch, 12)
      ctx.fill()
      ctx.strokeStyle = isDial
        ? (isDark ? '#F5A623' : '#B45309')
        : isActRow
          ? (isDark ? '#5B9AFF' : '#1D5BD6')
          : (isDark ? 'rgba(255,255,255,0.12)' : 'rgba(20,22,26,0.14)')
      ctx.lineWidth = isDial ? 6 : isActRow ? 3.5 : 2
      ctx.stroke()

      ctx.font = `${isDial || isActRow ? 700 : 600} 34px ${MONO}`
      ctx.fillStyle = isDark ? '#F0F2F5' : '#14161A'
      ctx.textAlign = 'center'
      ctx.fillText(fmtSigned(val), cx + cw / 2, ry + ch / 2 + 2)
    })
  })

  ctx.font = `600 20px ${MONO}`
  ctx.textAlign = 'center'
  ctx.fillStyle = isDark ? '#F5A623' : '#B45309'
  ctx.fillText(
    `row1 live:  x[2](${fmtSigned(demo.dialInput)}) × w[1,2](${fmtSigned(demo.dialVal)}) = ${fmtSigned(demo.dialProduct)}`,
    w / 2,
    h - 30,
  )
}

function paintCh2OutNode(canvas: HTMLCanvasElement, output: number, isDark: boolean) {
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  ctx.clearRect(0, 0, canvas.width, canvas.height)
  ctx.fillStyle = isDark ? '#0B232B' : '#E2F3F6'
  ctx.fillRect(0, 0, canvas.width, canvas.height)
  ctx.strokeStyle = isDark ? '#38D3E8' : '#0B7285'
  ctx.lineWidth = 8
  ctx.strokeRect(4, 4, canvas.width - 8, canvas.height - 8)
  ctx.font = `600 30px ${MONO}`
  ctx.fillStyle = isDark ? '#38D3E8' : '#0B7285'
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.fillText('row1 sum', canvas.width / 2, 56)
  ctx.font = `700 62px ${MONO}`
  ctx.fillStyle = isDark ? '#F0F2F5' : '#14161A'
  ctx.fillText(fmtSigned(output), canvas.width / 2, 134)
}

export function buildCh2MatrixRig(reg: ShowcaseResources, anchor: THREE.Vector3, dial: number, isDark: boolean): Ch2MatrixRig {
  const group = new THREE.Group()
  group.position.copy(anchor)
  group.rotation.set(0.04, -0.09, 0) // crisp subtle 5° 3D physical wafer perspective

  const w = 34
  const h = 15.2
  const d = 2.0

  // Beveled 3D Cobalt Blue wafer slab
  const waferMat = reg.trackMat(
    new THREE.MeshStandardMaterial({
      color: isDark ? '#203E75' : '#4E7CD6',
      emissive: isDark ? '#0E2457' : '#1D5BD6',
      emissiveIntensity: isDark ? 0.35 : 0.12,
      roughness: 0.28,
      metalness: 0.25,
      transparent: true,
      opacity: 0,
    }),
  )
  const wafer = new THREE.Mesh(reg.trackGeo(new RoundedBoxGeometry(w, h, d, 2, 0.72)), waferMat)
  wafer.renderOrder = 8
  wafer.userData.hoverMeta = { name: 'W_Q · q_proj', shape: '[2048, 1024]', dtype: 'BF16', layerIdx: 0 }
  group.add(wafer)

  // High-DPI face texture mounted directly flush on the 3D wafer front face
  const faceCanvas = document.createElement('canvas')
  faceCanvas.width = 1024
  faceCanvas.height = 460
  paintCh2WaferFace(faceCanvas, dial, isDark)
  const faceTex = reg.trackTex(new THREE.CanvasTexture(faceCanvas))
  faceTex.colorSpace = THREE.SRGBColorSpace
  faceTex.anisotropy = 8
  const faceMat = reg.trackMat(
    new THREE.MeshBasicMaterial({ map: faceTex, transparent: true, opacity: 0, toneMapped: false }),
  )
  const face = new THREE.Mesh(reg.trackGeo(new THREE.PlaneGeometry(w - 1.4, h - 1.3)), faceMat)
  face.position.set(0, 0, d * 0.5 + 0.04)
  face.renderOrder = 9
  face.userData.hoverMeta = { name: 'W_Q · Click for 16-bit view', shape: '[2048, 1024]', dtype: 'BF16', layerIdx: 0, openBits: true }
  group.add(face)

  // 6 Floating 3D Beveled Cyan INPUT tiles above top bevel + vertical dot-product beams into row 1
  const inputMats: THREE.MeshBasicMaterial[] = []
  const inputTileMats: THREE.MeshStandardMaterial[] = []
  const vBeams: THREE.Mesh[] = []
  const vBeamMats: THREE.MeshBasicMaterial[] = []
  const packets: THREE.Mesh[] = []
  const packetMats: THREE.MeshBasicMaterial[] = []
  const row1Y = 1.65 // aligned with row 1 center on wafer texture
  const inputY = h * 0.5 + 3.2
  const spanX = w - 6.8
  const stepX = spanX / 5
  const tileGeo = reg.trackGeo(new RoundedBoxGeometry(4.1, 2.0, 1.0, 1, 0.25))
  const pktGeo = reg.trackGeo(new THREE.SphereGeometry(0.32, 12, 10))

  DEMO_INPUT_VEC.forEach((xv, ci) => {
    const tx = -spanX * 0.5 + ci * stepX
    const isDialCol = ci === DEMO_DIAL_COL
    const tMat = reg.trackMat(
      new THREE.MeshStandardMaterial({
        color: isDialCol ? TENSOR_ROLES.agg.color[isDark ? 'dark' : 'light'] : TENSOR_ROLES.act.color[isDark ? 'dark' : 'light'],
        emissive: isDialCol ? '#5A3204' : '#0A4450',
        emissiveIntensity: 0.35,
        roughness: 0.28,
        metalness: 0.18,
        transparent: true,
        opacity: 0,
      }),
    )
    const tile = new THREE.Mesh(tileGeo, tMat)
    tile.position.set(tx, inputY, 0.8)
    tile.renderOrder = 10
    group.add(tile)
    inputTileMats.push(tMat)

    const labelTex = makeTex(reg, 200, 96, (ctx, lw, lh) => {
      ctx.fillStyle = isDark ? (isDialCol ? '#2A1D08' : '#0A252E') : (isDialCol ? '#FDF0DE' : '#E2F3F6')
      ctx.fillRect(0, 0, lw, lh)
      ctx.font = `700 44px ${MONO}`
      ctx.fillStyle = isDark ? '#F0F2F5' : '#14161A'
      ctx.textAlign = 'center'
      ctx.textBaseline = 'middle'
      ctx.fillText(fmtSigned(xv), lw / 2, lh / 2 + 2)
    })
    const lm = reg.trackMat(new THREE.MeshBasicMaterial({ map: labelTex, transparent: true, opacity: 0, toneMapped: false }))
    const lf = new THREE.Mesh(reg.trackGeo(new THREE.PlaneGeometry(3.8, 1.75)), lm)
    lf.position.set(tx, inputY, 1.33)
    lf.renderOrder = 11
    group.add(lf)
    inputMats.push(lm)

    // Clean vertical optical beam from INPUT tile terminating flush at the wafer top bevel (zero text occlusion!)
    const waferTopY = h * 0.5
    const beamLen = Math.max(0.4, inputY - 1.0 - waferTopY)
    const bm = reg.trackMat(
      new THREE.MeshBasicMaterial({
        color: isDialCol ? TENSOR_ROLES.agg.color[isDark ? 'dark' : 'light'] : TENSOR_ROLES.act.color[isDark ? 'dark' : 'light'],
        transparent: true,
        opacity: 0,
        depthWrite: false,
        toneMapped: false,
      }),
    )
    const beam = new THREE.Mesh(reg.trackGeo(new THREE.CylinderGeometry(1, 1, beamLen, 8, 1)), bm)
    beam.position.set(tx, waferTopY + beamLen * 0.5, 0.8)
    beam.scale.set(isDialCol ? 0.19 : 0.10, 1, isDialCol ? 0.19 : 0.10)
    beam.renderOrder = 10
    group.add(beam)
    vBeams.push(beam)
    vBeamMats.push(bm)

    const pm = reg.trackMat(
      new THREE.MeshBasicMaterial({
        color: isDialCol ? '#FFE0A3' : '#8CF0FF',
        transparent: true,
        opacity: 0,
        depthWrite: false,
        toneMapped: false,
      }),
    )
    const pkt = new THREE.Mesh(pktGeo, pm)
    pkt.position.set(tx, inputY - 1.0, 0.95)
    pkt.renderOrder = 12
    group.add(pkt)
    packets.push(pkt)
    packetMats.push(pm)
  })

  // Right-side glowing 3D Cyan sum output node + short clean bevel-to-node bridge (zero text occlusion!)
  const outX = w * 0.5 + 5.8
  const outBoxMat = reg.trackMat(
    new THREE.MeshStandardMaterial({
      color: TENSOR_ROLES.act.color[isDark ? 'dark' : 'light'],
      emissive: '#0C5262',
      emissiveIntensity: 0.45,
      roughness: 0.25,
      metalness: 0.2,
      transparent: true,
      opacity: 0,
    }),
  )
  const outBox = new THREE.Mesh(reg.trackGeo(new RoundedBoxGeometry(6.8, 3.8, 1.6, 2, 0.42)), outBoxMat)
  outBox.position.set(outX, row1Y, 0.7)
  outBox.renderOrder = 10
  group.add(outBox)

  const demo = computeMatrixDemo(dial)
  const outCanvas = document.createElement('canvas')
  outCanvas.width = 360
  outCanvas.height = 196
  paintCh2OutNode(outCanvas, demo.output, isDark)
  const outTex = reg.trackTex(new THREE.CanvasTexture(outCanvas))
  outTex.colorSpace = THREE.SRGBColorSpace
  outTex.anisotropy = 8
  const outMat = reg.trackMat(new THREE.MeshBasicMaterial({ map: outTex, transparent: true, opacity: 0, toneMapped: false }))
  const outFace = new THREE.Mesh(reg.trackGeo(new THREE.PlaneGeometry(6.3, 3.35)), outMat)
  outFace.position.set(outX, row1Y, 1.54)
  outFace.renderOrder = 11
  group.add(outFace)

  const hBeamMat = reg.trackMat(
    new THREE.MeshBasicMaterial({
      color: TENSOR_ROLES.act.color[isDark ? 'dark' : 'light'],
      transparent: true,
      opacity: 0,
      depthWrite: false,
      toneMapped: false,
    }),
  )
  const bridgeLen = outX - 3.4 - w * 0.5 + 0.6
  const hBeam = new THREE.Mesh(reg.trackGeo(new THREE.CylinderGeometry(0.18, 0.18, bridgeLen, 8, 1)), hBeamMat)
  hBeam.rotation.z = Math.PI / 2
  hBeam.position.set(w * 0.5 + bridgeLen * 0.5 - 0.3, row1Y, 0.75)
  hBeam.renderOrder = 9
  group.add(hBeam)

  group.visible = false
  return {
    group,
    waferMat,
    faceMat,
    faceCanvas,
    faceTex,
    inputMats,
    inputTileMats,
    outMat,
    outBoxMat,
    outCanvas,
    outTex,
    vBeams,
    vBeamMats,
    hBeamMat,
    packets,
    packetMats,
    lastDial: dial,
  }
}

export function updateCh2MatrixDial(rig: Ch2MatrixRig, dial: number, isDark: boolean) {
  if (Math.abs(rig.lastDial - dial) < 0.005) return
  paintCh2WaferFace(rig.faceCanvas, dial, isDark)
  rig.faceTex.needsUpdate = true
  const demo = computeMatrixDemo(dial)
  paintCh2OutNode(rig.outCanvas, demo.output, isDark)
  rig.outTex.needsUpdate = true
  const dialBeam = rig.vBeams[DEMO_DIAL_COL]
  if (dialBeam) {
    const thick = 0.09 + Math.abs(dial) * 0.16
    dialBeam.scale.set(thick, 1, thick)
  }
  rig.lastDial = dial
}

/* -------------------------------------------------------------------------
 * 4. Ch 03 — Dynamic Custom Token Lookup Beams + Piano-Key Rows on W_E (Amber active, ZERO red crosshair!)
 * ------------------------------------------------------------------------- */
export interface Ch3LookupRig {
  group: THREE.Group
  mats: Array<{ mat: THREE.Material & { opacity: number }; max: number }>
  tileMats: THREE.MeshBasicMaterial[]
  keyMats: THREE.MeshBasicMaterial[]
  beamMats: THREE.MeshBasicMaterial[]
  tokenXs: number[]
  weBlk: { x: number; y: number; z: number; dx: number; dy: number; dz: number }
  tokenKey: string
  entries: THREE.Object3D[]
}

function populateCh3Rig(
  reg: ShowcaseResources,
  rig: Ch3LookupRig,
  tokens: readonly CustomToken[],
  isDark: boolean,
) {
  for (const obj of rig.entries) rig.group.remove(obj)
  rig.entries = []
  rig.mats = []
  rig.tileMats = []
  rig.keyMats = []
  rig.beamMats = []
  rig.tokenXs = []

  const list = tokens.length > 0 ? tokens.slice(0, 10) : [...PROMPT_TOKENS]
  const n = list.length
  const weBlk = rig.weBlk
  const topY = weBlk.y + weBlk.dy * 0.5
  const tileY = topY + 5.6
  const span = weBlk.dx * (n > 6 ? 0.88 : 0.74)
  const zFront = weBlk.z + weBlk.dz * 0.5 + 0.45
  const activeCol = TENSOR_ROLES.agg.color[isDark ? 'dark' : 'light'] // Tungsten Amber (never harsh red crosshair!)
  const normalCol = TENSOR_ROLES.act.color[isDark ? 'dark' : 'light']

  list.forEach((tok, i) => {
    const tx = n === 1 ? weBlk.x : weBlk.x - span * 0.5 + (i / (n - 1)) * span
    rig.tokenXs.push(tx)
    const rowY = weBlk.y + weBlk.dy * (0.38 - (i / Math.max(1, n - 1)) * 0.76)
    const isSel = i === Math.min(3, n - 1)
    const col = isSel ? activeCol : normalCol

    const lbl = createShowcaseTextPlane(reg, n > 6 ? tok.text : `${tok.text}  #${tok.id}`, {
      height: n > 7 ? 1.85 : 2.25,
      color: isDark ? '#F0F2F5' : '#14161A',
      bg: isDark ? 'rgba(13, 20, 28, 0.94)' : 'rgba(255, 255, 255, 0.96)',
      border: col,
      weight: 680,
      mono: true,
      align: 'center',
    })
    if (lbl) {
      lbl.position.set(tx, tileY, zFront + 0.6)
      lbl.renderOrder = 14
      const lm = lbl.material as THREE.MeshBasicMaterial
      lm.opacity = 0
      rig.group.add(lbl)
      rig.entries.push(lbl)
      rig.tileMats.push(lm)
      rig.mats.push({ mat: lm, max: 0.98 })
    }

    // Soft glowing piano-key row strip on W_E front face (Amber active, Cyan others)
    const km = reg.trackMat(
      new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0, depthWrite: false, toneMapped: false }),
    )
    const key = new THREE.Mesh(reg.trackGeo(new THREE.BoxGeometry(weBlk.dx * 0.90, 0.42, 0.46)), km)
    key.position.set(weBlk.x, rowY, zFront - 0.18)
    key.renderOrder = 8
    rig.group.add(key)
    rig.entries.push(key)
    rig.keyMats.push(km)
    rig.mats.push({ mat: km, max: 0.78 })

    // Clean vertical lookup beam dropping from token tile into its W_E row
    const bLen = Math.max(0.5, tileY - 1.2 - rowY)
    const bm = reg.trackMat(
      new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0, depthWrite: false, toneMapped: false }),
    )
    const beam = new THREE.Mesh(reg.trackGeo(new THREE.CylinderGeometry(0.13, 0.13, bLen, 8, 1)), bm)
    beam.position.set(tx, rowY + bLen * 0.5, zFront + 0.08)
    beam.renderOrder = 9
    rig.group.add(beam)
    rig.entries.push(beam)
    rig.beamMats.push(bm)
    rig.mats.push({ mat: bm, max: 0.72 })
  })
  rig.tokenKey = list.map(t => `${t.text}:${t.id}`).join('|')
}

export function buildCh3LookupRig(reg: ShowcaseResources, weBlk: { x: number; y: number; z: number; dx: number; dy: number; dz: number }, isDark: boolean): Ch3LookupRig {
  const rig: Ch3LookupRig = {
    group: new THREE.Group(),
    mats: [],
    tileMats: [],
    keyMats: [],
    beamMats: [],
    tokenXs: [],
    weBlk,
    tokenKey: '',
    entries: [],
  }
  populateCh3Rig(reg, rig, PROMPT_TOKENS, isDark)
  rig.group.visible = false
  return rig
}

export function syncCh3LookupTokens(
  reg: ShowcaseResources,
  rig: Ch3LookupRig,
  tokens: readonly CustomToken[],
  isDark: boolean,
) {
  const key = tokens.map(t => `${t.text}:${t.id}`).join('|')
  if (key === rig.tokenKey) return
  populateCh3Rig(reg, rig, tokens, isDark)
}

/* -------------------------------------------------------------------------
 * 5. Ch 04 — Amber RMSNorm Aperture Ring + Right-Flank Cyan Bypass Conduit
 * ------------------------------------------------------------------------- */
export interface Ch4NormRig {
  group: THREE.Group
  mats: Array<{ mat: THREE.Material & { opacity: number }; max: number }>
  inBars: THREE.Mesh[]
  outBars: THREE.Mesh[]
  pulseMesh: THREE.Mesh
  bypassCurve: THREE.CatmullRomCurve3
}

export function buildCh4NormRig(reg: ShowcaseResources, anchor: THREE.Vector3, isDark: boolean): Ch4NormRig {
  const group = new THREE.Group()
  group.position.copy(anchor)
  const mats: Ch4NormRig['mats'] = []
  const amber = TENSOR_ROLES.agg.color[isDark ? 'dark' : 'light']
  const cyan = TENSOR_ROLES.act.color[isDark ? 'dark' : 'light']

  // Horizontal glowing Amber RMSNorm aperture ring
  const ringMat = reg.trackMat(
    new THREE.MeshStandardMaterial({
      color: amber,
      emissive: amber,
      emissiveIntensity: 0.7,
      roughness: 0.25,
      metalness: 0.4,
      transparent: true,
      opacity: 0,
    }),
  )
  const ring = new THREE.Mesh(reg.trackGeo(new THREE.TorusGeometry(6.8, 0.42, 16, 64)), ringMat)
  ring.rotation.x = Math.PI / 2
  ring.renderOrder = 10
  group.add(ring)
  mats.push({ mat: ringMat, max: 0.94 })

  // 7 spiky incoming bars above ring -> 7 balanced uniform bars below ring
  const inBars: THREE.Mesh[] = []
  const outBars: THREE.Mesh[] = []
  const spiky = [5.8, 1.4, 6.4, 1.8, 5.2, 1.2, 4.6]
  const barGeo = reg.trackGeo(new RoundedBoxGeometry(1.05, 1, 1.05, 1, 0.16))
  for (let i = 0; i < 7; i++) {
    const x = (i - 3) * 1.48
    const im = reg.trackMat(new THREE.MeshStandardMaterial({ color: amber, emissive: amber, emissiveIntensity: 0.35, transparent: true, opacity: 0 }))
    const ib = new THREE.Mesh(barGeo, im)
    ib.scale.set(1, spiky[i], 1)
    ib.position.set(x, 1.2 + spiky[i] * 0.5, 0)
    group.add(ib)
    inBars.push(ib)
    mats.push({ mat: im, max: 0.92 })

    const om = reg.trackMat(new THREE.MeshStandardMaterial({ color: cyan, emissive: cyan, emissiveIntensity: 0.35, transparent: true, opacity: 0 }))
    const ob = new THREE.Mesh(barGeo, om)
    ob.scale.set(1, 3.1, 1)
    ob.position.set(x, -1.2 - 3.1 * 0.5, 0)
    group.add(ob)
    outBars.push(ob)
    mats.push({ mat: om, max: 0.92 })
  }

  // Translucent Cyan curved Residual Bypass Conduit sweeping around RIGHT flank into '+' merge ring!
  const bypassCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 9.2, -0.5),
    new THREE.Vector3(9.4, 7.6, -0.2),
    new THREE.Vector3(10.8, 0.0, 0.2),
    new THREE.Vector3(9.2, -7.2, 0.2),
    new THREE.Vector3(0, -8.8, 0.2),
  ])
  const tubeMat = reg.trackMat(
    new THREE.MeshStandardMaterial({
      color: cyan,
      emissive: cyan,
      emissiveIntensity: 0.45,
      roughness: 0.2,
      metalness: 0.1,
      transparent: true,
      opacity: 0,
      depthWrite: false,
    }),
  )
  const tube = new THREE.Mesh(reg.trackGeo(new THREE.TubeGeometry(bypassCurve, 44, 0.42, 12, false)), tubeMat)
  tube.renderOrder = 9
  group.add(tube)
  mats.push({ mat: tubeMat, max: 0.65 })

  const pulseMat = reg.trackMat(
    new THREE.MeshBasicMaterial({ color: isDark ? '#A5F3FC' : '#0B7285', transparent: true, opacity: 0, depthWrite: false, toneMapped: false }),
  )
  const pulseMesh = new THREE.Mesh(reg.trackGeo(new THREE.SphereGeometry(0.62, 14, 10)), pulseMat)
  pulseMesh.renderOrder = 11
  group.add(pulseMesh)
  mats.push({ mat: pulseMat, max: 0.96 })

  const plusLbl = createShowcaseTextPlane(reg, '+', {
    height: 2.6,
    color: isDark ? '#F0F2F5' : '#14161A',
    bg: isDark ? 'rgba(10, 38, 46, 0.94)' : 'rgba(226, 243, 246, 0.96)',
    border: cyan,
    weight: 700,
    mono: true,
    align: 'center',
  })
  if (plusLbl) {
    plusLbl.position.set(0, -8.8, 0.6)
    plusLbl.renderOrder = 13
    const pm = plusLbl.material as THREE.MeshBasicMaterial
    pm.opacity = 0
    group.add(plusLbl)
    mats.push({ mat: pm, max: 0.98 })
  }

  group.visible = false
  return { group, mats, inBars, outBars, pulseMesh, bypassCurve }
}

/* -------------------------------------------------------------------------
 * 6. Ch 06 — 3× Expanding Cyan Prism + Shimmering Amber SiLU Gate Plane
 * ------------------------------------------------------------------------- */
export interface Ch6PrismRig {
  group: THREE.Group
  mats: Array<{ mat: THREE.Material & { opacity: number }; max: number }>
  gatePlane: THREE.Mesh
}

export function buildCh6PrismRig(reg: ShowcaseResources, anchor: THREE.Vector3, isDark: boolean): Ch6PrismRig {
  const group = new THREE.Group()
  group.position.copy(anchor)
  const mats: Ch6PrismRig['mats'] = []
  const cyan = TENSOR_ROLES.act.color[isDark ? 'dark' : 'light']
  const amber = TENSOR_ROLES.agg.color[isDark ? 'dark' : 'light']

  // Translucent 3× widening fan trapezoid (residual -> 3× MLP -> residual)
  const fanShape = new THREE.Shape()
  fanShape.moveTo(-4, 7)
  fanShape.lineTo(4, 7)
  fanShape.lineTo(13, 0)
  fanShape.lineTo(4, -7)
  fanShape.lineTo(-4, -7)
  fanShape.lineTo(-13, 0)
  fanShape.closePath()
  const fanMat = reg.trackMat(
    new THREE.MeshBasicMaterial({
      color: cyan,
      transparent: true,
      opacity: 0,
      side: THREE.DoubleSide,
      depthWrite: false,
      toneMapped: false,
    }),
  )
  const fan = new THREE.Mesh(reg.trackGeo(new THREE.ShapeGeometry(fanShape)), fanMat)
  fan.position.z = 2.6
  fan.renderOrder = 7
  group.add(fan)
  mats.push({ mat: fanMat, max: isDark ? 0.14 : 0.10 })

  const gateMat = reg.trackMat(
    new THREE.MeshBasicMaterial({
      color: amber,
      transparent: true,
      opacity: 0,
      side: THREE.DoubleSide,
      depthWrite: false,
      toneMapped: false,
    }),
  )
  const gatePlane = new THREE.Mesh(reg.trackGeo(new THREE.PlaneGeometry(27.5, 0.75)), gateMat)
  gatePlane.position.set(0, 0, 3.0)
  gatePlane.renderOrder = 9
  group.add(gatePlane)
  mats.push({ mat: gateMat, max: 0.72 })

  const gateLbl = createShowcaseTextPlane(reg, '3× widen · SiLU gate · narrow back', {
    height: 1.55,
    color: isDark ? '#F0F2F5' : '#14161A',
    bg: isDark ? 'rgba(19, 22, 28, 0.92)' : 'rgba(255, 255, 255, 0.94)',
    border: amber,
    weight: 650,
    mono: true,
    align: 'center',
  })
  if (gateLbl) {
    gateLbl.position.set(0, 0.0, 3.6)
    gateLbl.renderOrder = 14
    const gm = gateLbl.material as THREE.MeshBasicMaterial
    gm.opacity = 0
    group.add(gateLbl)
    mats.push({ mat: gm, max: 0.95 })
  }

  group.visible = false
  return { group, mats, gatePlane }
}

/* -------------------------------------------------------------------------
 * 7. Ch 07 — Monumental 3D Probability Skyline + 64 Horizon Field Bars
 * ------------------------------------------------------------------------- */
export interface Ch7SkylineRig {
  group: THREE.Group
  box: THREE.Box3
  heroCols: THREE.Mesh[]
  heroMats: THREE.MeshStandardMaterial[]
  heroBadges: Array<{ mesh: THREE.Mesh; mat: THREE.MeshBasicMaterial; canvas: HTMLCanvasElement; tex: THREE.CanvasTexture }>
  fieldMesh: THREE.InstancedMesh
  fieldMat: THREE.MeshStandardMaterial
  floorMat: THREE.MeshBasicMaterial
  lastTemp: number
}

function paintSkyBadge(canvas: HTMLCanvasElement, token: string, pct: number, isTop: boolean, isDark: boolean) {
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  ctx.clearRect(0, 0, canvas.width, canvas.height)
  ctx.fillStyle = isDark ? (isTop ? 'rgba(42, 16, 26, 0.95)' : 'rgba(19, 22, 28, 0.92)') : (isTop ? 'rgba(252, 231, 236, 0.96)' : 'rgba(255, 255, 255, 0.95)')
  ctx.beginPath()
  ctx.roundRect(4, 4, canvas.width - 8, canvas.height - 8, 22)
  ctx.fill()
  ctx.strokeStyle = isTop ? (isDark ? '#FB7185' : '#BE123C') : (isDark ? '#5B9AFF' : '#1D5BD6')
  ctx.lineWidth = 6
  ctx.stroke()
  ctx.font = `700 44px ${SANS}`
  ctx.fillStyle = isDark ? '#F0F2F5' : '#14161A'
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.fillText(`${token} · ${pct.toFixed(1)}%`, canvas.width / 2, canvas.height / 2 + 2)
}

export function buildCh7SkylineRig(reg: ShowcaseResources, anchor: THREE.Vector3, temp: number, isDark: boolean): Ch7SkylineRig {
  const group = new THREE.Group()
  group.position.copy(anchor)

  const floorMat = reg.trackMat(
    new THREE.MeshBasicMaterial({
      color: isDark ? '#181D29' : '#E6E1D5',
      transparent: true,
      opacity: 0,
      side: THREE.DoubleSide,
      depthWrite: false,
    }),
  )
  const floor = new THREE.Mesh(reg.trackGeo(new THREE.PlaneGeometry(62, 26)), floorMat)
  floor.rotation.x = -Math.PI / 2
  floor.position.set(0, -0.05, -2)
  group.add(floor)

  const preds = computeSoftmaxLogits(temp)
  const heroCols: THREE.Mesh[] = []
  const heroMats: THREE.MeshStandardMaterial[] = []
  const heroBadges: Ch7SkylineRig['heroBadges'] = []
  const colGeo = reg.trackGeo(new RoundedBoxGeometry(1, 1, 1, 2, 0.14))

  preds.forEach((p, i) => {
    const isTop = i === 0
    const roleCol = TENSOR_ROLES[p.role].color[isDark ? 'dark' : 'light']
    const hm = reg.trackMat(
      new THREE.MeshStandardMaterial({
        color: roleCol,
        emissive: isTop ? (isDark ? '#A83214' : '#BE123C') : roleCol,
        emissiveIntensity: isTop ? (isDark ? 0.52 : 0.18) : (isDark ? 0.25 : 0.08),
        roughness: 0.20,
        metalness: 0.22,
        transparent: true,
        opacity: 0,
      }),
    )
    const mesh = new THREE.Mesh(colGeo, hm)
    mesh.renderOrder = 10
    group.add(mesh)
    heroCols.push(mesh)
    heroMats.push(hm)

    const canvas = document.createElement('canvas')
    canvas.width = 420
    canvas.height = 104
    paintSkyBadge(canvas, p.token, p.pct, isTop, isDark)
    const tex = reg.trackTex(new THREE.CanvasTexture(canvas))
    tex.colorSpace = THREE.SRGBColorSpace
    tex.anisotropy = 8
    const bm = reg.trackMat(new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: 0, depthWrite: false, depthTest: false, toneMapped: false }))
    const badge = new THREE.Mesh(reg.trackGeo(new THREE.PlaneGeometry(isTop ? 9.6 : 6.2, isTop ? 2.4 : 1.55)), bm)
    badge.renderOrder = 15
    group.add(badge)
    heroBadges.push({ mesh: badge, mat: bm, canvas, tex })
  })

  // Sweeping background field of 64 low bars representing 151,936 candidates
  const fieldCount = 64
  const fieldMat = reg.trackMat(
    new THREE.MeshStandardMaterial({
      color: TENSOR_ROLES.weight.color[isDark ? 'dark' : 'light'],
      roughness: 0.45,
      metalness: 0.2,
      transparent: true,
      opacity: 0,
    }),
  )
  const fieldMesh = new THREE.InstancedMesh(colGeo, fieldMat, fieldCount)
  const dummy = new THREE.Object3D()
  for (let i = 0; i < fieldCount; i++) {
    const col = (i % 16) - 7.5
    const row = Math.floor(i / 16)
    const h = 0.55 + Math.abs(Math.sin(i * 1.73)) * 1.8 * Math.exp(-row * 0.22)
    dummy.position.set(col * 3.1, h * 0.5, -4.5 - row * 2.8)
    dummy.scale.set(1.5, h, 1.5)
    dummy.updateMatrix()
    fieldMesh.setMatrixAt(i, dummy.matrix)
  }
  fieldMesh.instanceMatrix.needsUpdate = true
  group.add(fieldMesh)

  const box = new THREE.Box3(
    new THREE.Vector3(anchor.x - 26, anchor.y - 1.5, anchor.z - 12),
    new THREE.Vector3(anchor.x + 26, anchor.y + 27, anchor.z + 8),
  )

  group.visible = false
  return { group, box, heroCols, heroMats, heroBadges, fieldMesh, fieldMat, floorMat, lastTemp: -1 }
}

export function updateCh7Skyline(rig: Ch7SkylineRig, temp: number, wSky: number, camera: THREE.Camera, isDark: boolean) {
  rig.group.visible = wSky > 0.01
  if (!rig.group.visible) return
  const preds = computeSoftmaxLogits(temp)
  const xs = [-13.5, -4.5, 3.5, 11.5, 19.5]
  const needRepaint = Math.abs(rig.lastTemp - temp) > 0.005
  preds.forEach((p, i) => {
    const isTop = i === 0
    const h = Math.max(1.2, p.prob * 25.0)
    const w = isTop ? 5.2 : 3.6
    const badgeLift = isTop ? 2.2 : i % 2 === 0 && h < 3.4 ? 2.8 : 1.65
    rig.heroCols[i].scale.set(w, h, w)
    rig.heroCols[i].position.set(xs[i], h * 0.5, isTop ? 1.8 : 0.4)
    rig.heroMats[i].opacity = wSky * 0.96
    rig.heroBadges[i].mesh.position.set(xs[i], h + badgeLift, isTop ? 1.8 : 0.4)
    rig.heroBadges[i].mesh.quaternion.copy(camera.quaternion)
    rig.heroBadges[i].mat.opacity = wSky * 0.98
    if (needRepaint) {
      paintSkyBadge(rig.heroBadges[i].canvas, p.token, p.pct, isTop, isDark)
      rig.heroBadges[i].tex.needsUpdate = true
    }
  })
  rig.fieldMat.opacity = wSky * (isDark ? 0.34 : 0.28)
  rig.floorMat.opacity = wSky * (isDark ? 0.45 : 0.52)
  rig.lastTemp = temp
}

/* -------------------------------------------------------------------------
 * 8. Ch 06 — Proportional Scale Ghost Silhouettes (Qwen3-30B-A3B & DeepSeek-V3 671B)
 * ------------------------------------------------------------------------- */
export interface ScaleGhostRig {
  group: THREE.Group
  mats: Array<{ mat: THREE.Material & { opacity: number }; max: number }>
  labels: THREE.Mesh[]
}

export function buildScaleGhostRig(reg: ShowcaseResources, bounds: THREE.Box3, isDark: boolean): ScaleGhostRig {
  const group = new THREE.Group()
  const mats: ScaleGhostRig['mats'] = []
  const labels: THREE.Mesh[] = []
  const sz = bounds.getSize(new THREE.Vector3())
  const baseW = Math.max(24, sz.x * 0.82)
  const baseH = Math.max(60, sz.y)
  const baseD = Math.max(12, sz.z * 0.75)

  const ghosts = [
    { item: SCALE_COMPARISONS[1], xOff: bounds.max.x + 42, wMul: 1.32, col: TENSOR_ROLES.act.color[isDark ? 'dark' : 'light'] },
    { item: SCALE_COMPARISONS[2], xOff: bounds.max.x + 108, wMul: 1.66, col: TENSOR_ROLES.adapter.color[isDark ? 'dark' : 'light'] },
  ]

  ghosts.forEach(g => {
    const gw = baseW * g.wMul
    const gh = baseH * g.item.heightRatio
    const edges = reg.trackGeo(new THREE.EdgesGeometry(new THREE.BoxGeometry(gw, gh, baseD)))
    const lm = reg.trackMat(
      new THREE.LineBasicMaterial({ color: g.col, transparent: true, opacity: 0, depthWrite: false }),
    )
    const wire = new THREE.LineSegments(edges, lm)
    wire.position.set(g.xOff, bounds.min.y + gh * 0.5, bounds.min.z)
    group.add(wire)
    mats.push({ mat: lm, max: 0.65 })

    const lbl = createShowcaseTextPlane(reg, `${g.item.name} · ${g.item.params}`, {
      height: 8.4,
      color: isDark ? '#F0F2F5' : '#14161A',
      bg: isDark ? 'rgba(13, 18, 26, 0.94)' : 'rgba(255, 255, 255, 0.96)',
      border: g.col,
      weight: 700,
      mono: true,
      align: 'center',
    })
    if (lbl) {
      lbl.position.set(g.xOff, bounds.min.y + gh + 8.5, bounds.min.z + 2)
      lbl.renderOrder = 14
      const bm = lbl.material as THREE.MeshBasicMaterial
      bm.opacity = 0
      bm.depthTest = false
      group.add(lbl)
      labels.push(lbl)
      mats.push({ mat: bm, max: 0.94 })
    }
  })

  group.visible = false
  return { group, mats, labels }
}

/* -------------------------------------------------------------------------
 * 9. Ch 05 — Growing Cyan KV Cache Stack Bar next to W_K / W_V
 * ------------------------------------------------------------------------- */
export interface KvCacheRig {
  group: THREE.Group
  fillMesh: THREE.Mesh
  fillMat: THREE.MeshStandardMaterial
  frameMat: THREE.LineBasicMaterial
  maxH: number
}

export function buildKvCacheRig(reg: ShowcaseResources, anchor: THREE.Vector3, isDark: boolean): KvCacheRig {
  const group = new THREE.Group()
  group.position.copy(anchor)
  const maxH = 14
  const cyan = TENSOR_ROLES.act.color[isDark ? 'dark' : 'light']

  const edges = reg.trackGeo(new THREE.EdgesGeometry(new THREE.BoxGeometry(3.2, maxH, 2.2)))
  const frameMat = reg.trackMat(
    new THREE.LineBasicMaterial({ color: cyan, transparent: true, opacity: 0, depthWrite: false }),
  )
  const frame = new THREE.LineSegments(edges, frameMat)
  frame.position.y = maxH * 0.5
  group.add(frame)

  const fillMat = reg.trackMat(
    new THREE.MeshStandardMaterial({
      color: cyan,
      emissive: cyan,
      emissiveIntensity: 0.45,
      transparent: true,
      opacity: 0,
      roughness: 0.25,
    }),
  )
  const fillMesh = new THREE.Mesh(reg.trackGeo(new THREE.BoxGeometry(2.6, 1, 1.8)), fillMat)
  fillMesh.position.y = 0.5
  group.add(fillMesh)
  group.visible = false
  return { group, fillMesh, fillMat, frameMat, maxH }
}
