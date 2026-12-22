import * as THREE from 'three'
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js'
import { TENSOR_ROLES } from '../../styles/tokens'
import {
  computeAct4RowPercents,
  computeMatrixDemo,
  computeSoftmaxLogits,
  DEMO_ACTIVE_ROW,
  DEMO_DIAL_COL,
  DEMO_INPUT_VEC,
  encodeBF16,
  PROMPT_TOKENS,
  type AttentionHeadId,
  type CustomToken,
  type MaskMode,
} from './observatoryData'
import { createChamferedWaferMaterial } from './chamferedWaferSystem'
import { createOpticalGlassMaterial, OpticalPacketSystem, type StreamDef } from './opticalPrimitives'
import { createShowcaseTextPlane, ShowcaseResources } from './showcaseShader'

const SANS = 'Inter, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif'
const MONO = '"IBM Plex Mono", ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace'

function fmtSigned(v: number): string {
  return `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(2)}`
}

function makeCanvasTex(
  reg: ShowcaseResources,
  w: number,
  h: number,
  draw: (ctx: CanvasRenderingContext2D, w: number, h: number) => void,
): THREE.CanvasTexture | null {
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

/* =========================================================================
 * 1. CHAPTER 01 — Scroll-Scrubbed Architectural Code Card Folding Into Spire
 *    NO infinite disappear loop, NO chunky square confetti flakes!
 * ========================================================================= */
export interface CodeDissolveRig {
  group: THREE.Group
  cardPivot: THREE.Group
  cardMat: THREE.MeshBasicMaterial
  strikeMat: THREE.MeshBasicMaterial
  strikeBar: THREE.Mesh
  morphMesh: THREE.Mesh
  morphCanvas: HTMLCanvasElement
  morphTex: THREE.CanvasTexture
  morphMat: THREE.MeshBasicMaterial
  lastMorphStep: number
  slabW: number
  slabH: number
  update: (localP: number, op: number, isLearned: boolean, bpCycle: number, isDark: boolean) => void
  dispose: () => void
}

function paintMorphBanner(canvas: HTMLCanvasElement, stepIdx: number, isDark: boolean) {
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  const words = ['banana', 'city', 'London', 'Paris']
  const w = canvas.width
  const h = canvas.height
  ctx.clearRect(0, 0, w, h)
  ctx.fillStyle = isDark ? 'rgba(13, 17, 25, 0.95)' : 'rgba(255, 255, 255, 0.97)'
  ctx.beginPath()
  ctx.roundRect(6, 6, w - 12, h - 12, 16)
  ctx.fill()
  ctx.strokeStyle = stepIdx >= 3 ? (isDark ? '#38D3E8' : '#0B7285') : (isDark ? '#F5A623' : '#B45309')
  ctx.lineWidth = 5
  ctx.stroke()
  ctx.font = `600 28px ${MONO}`
  ctx.fillStyle = isDark ? '#F5A623' : '#B45309'
  ctx.textAlign = 'left'
  ctx.fillText('TRAINING · ILLUSTRATION', 40, 56)
  ctx.font = `700 84px ${SANS}`
  ctx.fillStyle = isDark ? '#F0F2F5' : '#14161A'
  ctx.textAlign = 'center'
  ctx.fillText(`"${words[Math.min(3, Math.max(0, stepIdx))]}"`, w / 2, h / 2 + 18)
  ctx.font = `500 26px ${MONO}`
  ctx.fillStyle = isDark ? '#A4AEBE' : '#5E6574'
  ctx.fillText(words.map((wd, i) => (i === stepIdx ? `[${wd}]` : wd)).join(' → '), w / 2, h - 42)
}

export function buildCodeDissolveRig(reg: ShowcaseResources, anchor: THREE.Vector3, _spireHeight: number, isDark: boolean): CodeDissolveRig {
  const group = new THREE.Group()
  group.position.copy(anchor)
  const slabW = 68
  const slabH = 45.3

  const codeTex = makeCanvasTex(reg, 1536, 1024, (ctx, cw, ch) => {
    ctx.fillStyle = isDark ? 'rgba(13, 18, 28, 0.96)' : 'rgba(255, 255, 255, 0.98)'
    ctx.beginPath()
    ctx.roundRect(14, 14, cw - 28, ch - 28, 20)
    ctx.fill()
    ctx.strokeStyle = isDark ? 'rgba(91, 154, 255, 0.65)' : 'rgba(29, 91, 214, 0.55)'
    ctx.lineWidth = 6
    ctx.stroke()

    ctx.fillStyle = isDark ? 'rgba(245, 166, 35, 0.12)' : 'rgba(180, 83, 9, 0.07)'
    ctx.fillRect(18, 18, cw - 36, 102)
    ctx.strokeStyle = isDark ? 'rgba(245, 166, 35, 0.35)' : 'rgba(180, 83, 9, 0.28)'
    ctx.lineWidth = 3
    ctx.beginPath(); ctx.moveTo(18, 120); ctx.lineTo(cw - 18, 120); ctx.stroke()

    ctx.font = `700 38px ${MONO}`
    ctx.fillStyle = isDark ? '#F5A623' : '#B45309'
    ctx.fillText('0 RULES FOUND · HAND-WRITTEN CODE ABSENT', 64, 82)

    const kw = isDark ? '#F5A623' : '#B45309'
    const txt = isDark ? '#E8ECF2' : '#1E2430'
    const str = isDark ? '#38D3E8' : '#0B7285'
    const cmt = isDark ? '#8B97AB' : '#64748B'

    const lines: Array<Array<[string, string]>> = [
      [['if ', kw], ['prompt == ', txt], ['"capital of France"', str], [':', txt]],
      [['    return ', kw], ['"Paris"', str]],
      [['elif ', kw], ['prompt == ', txt], ['"capital of Japan"', str], [':', txt]],
      [['    return ', kw], ['"Tokyo"', str]],
      [['elif ', kw], ['prompt == ', txt], ['"capital of Brazil"', str], [':', txt]],
      [['    return ', kw], ['"Brasília"', str]],
      [['# ', cmt], ['...would need infinite rules', cmt]],
    ]
    ctx.font = `600 48px ${MONO}`
    lines.forEach((segs, ri) => {
      let x = 64
      const y = 216 + ri * 98
      for (const [piece, col] of segs) {
        ctx.fillStyle = col
        ctx.fillText(piece, x, y)
        x += ctx.measureText(piece).width
      }
    })
    ctx.font = `700 38px ${SANS}`
    ctx.fillStyle = isDark ? '#5B9AFF' : '#1D5BD6'
    ctx.fillText('Replaced by 596,049,920 learned decimal dials  →', 64, ch - 68)
  })

  const cardPivot = new THREE.Group()
  cardPivot.rotation.set(0.02, 0.22, 0)
  group.add(cardPivot)

  const cardMat = reg.trackMat(
    new THREE.MeshBasicMaterial({
      map: codeTex,
      transparent: true,
      opacity: 0,
      side: THREE.DoubleSide,
      depthWrite: false,
      toneMapped: false,
    }),
  )
  const cardMesh = new THREE.Mesh(reg.trackGeo(new THREE.PlaneGeometry(slabW, slabH)), cardMat)
  cardMesh.renderOrder = 16
  cardPivot.add(cardMesh)

  // Delicate Amber horizontal strike-through rule on scroll-scrubbed fold (0.42 -> 0.72)
  const strikeMat = reg.trackMat(
    new THREE.MeshBasicMaterial({
      color: isDark ? 0xf5a623 : 0xb45309,
      transparent: true,
      opacity: 0,
      depthWrite: false,
      toneMapped: false,
    }),
  )
  const strikeBar = new THREE.Mesh(reg.trackGeo(new THREE.BoxGeometry(slabW * 0.90, 0.78, 0.35)), strikeMat)
  strikeBar.position.set(0, 0.5, 0.55)
  strikeBar.renderOrder = 17
  cardPivot.add(strikeBar)

  // Subtle architectural back-bevel wafer behind the code card so it has crisp physical thickness
  const backMat = reg.trackMat(
    createChamferedWaferMaterial({
      bodyColor: isDark ? 0x0f1624 : 0xeef1f7,
      rimColor: isDark ? 0x5b9aff : 0x1d5bd6,
      gridColor: isDark ? 0x2a3b5e : 0xbac7df,
      gridDensity: [14, 9],
      opacity: 0.32,
      depthWrite: false,
    }),
  )
  const backSlab = new THREE.Mesh(reg.trackGeo(new RoundedBoxGeometry(slabW + 1.2, slabH + 1.2, 0.9, 1, 0.25)), backMat)
  backSlab.position.z = -0.6
  backSlab.renderOrder = 14
  cardPivot.add(backSlab)

  const morphCanvas = document.createElement('canvas')
  morphCanvas.width = 760
  morphCanvas.height = 300
  paintMorphBanner(morphCanvas, 0, isDark)
  const morphTex = reg.trackTex(new THREE.CanvasTexture(morphCanvas))
  morphTex.colorSpace = THREE.SRGBColorSpace
  const morphMat = reg.trackMat(
    new THREE.MeshBasicMaterial({ map: morphTex, transparent: true, opacity: 0, side: THREE.DoubleSide, depthWrite: false, depthTest: false, toneMapped: false }),
  )
  const morphMesh = new THREE.Mesh(reg.trackGeo(new THREE.PlaneGeometry(58, 22.9)), morphMat)
  morphMesh.rotation.set(0.02, 0.22, 0)
  morphMesh.position.set(0, 0, 4)
  morphMesh.renderOrder = 17
  group.add(morphMesh)

  group.visible = false
  return {
    group,
    cardPivot,
    cardMat,
    strikeMat,
    strikeBar,
    morphMesh,
    morphCanvas,
    morphTex,
    morphMat,
    lastMorphStep: 0,
    slabW,
    slabH,
    update(localP, op, isLearned, bpCycle, isDarkNow) {
      group.visible = op > 0.01
      if (!group.visible) return

      if (!isLearned) {
        morphMesh.visible = false
        cardPivot.visible = true
        // Strictly scroll-scrubbed: stays 100% SOLID & readable across 0.0..0.52,
        // then cleanly strikes through & folds edge-on into the Cobalt spire across 0.56..0.92!
        const strikeT = THREE.MathUtils.smoothstep(localP, 0.52, 0.68)
        const foldT = THREE.MathUtils.smoothstep(localP, 0.66, 0.94)
        cardPivot.scale.set(THREE.MathUtils.lerp(1.0, 0.02, foldT), 1.0, 1.0)
        cardPivot.position.set(THREE.MathUtils.lerp(0, 38, foldT), 0, THREE.MathUtils.lerp(0, -18, foldT))
        cardPivot.rotation.set(0.02, THREE.MathUtils.lerp(0.22, 1.38, foldT), 0)
        const alpha = op * (1 - foldT)
        cardMat.opacity = alpha
        backMat.uniforms.uOpacity.value = alpha * 0.34
        strikeBar.visible = strikeT > 0.01 && foldT < 0.98
        strikeBar.scale.set(Math.max(0.01, strikeT), 1, 1)
        strikeMat.opacity = alpha * 0.92
      } else {
        cardPivot.visible = false
        morphMesh.visible = true
        morphMat.opacity = op * 0.97
        const stepIdx = Math.min(3, Math.floor(bpCycle * 4))
        if (this.lastMorphStep !== stepIdx) {
          paintMorphBanner(morphCanvas, stepIdx, isDarkNow)
          morphTex.needsUpdate = true
          this.lastMorphStep = stepIdx
        }
      }
    },
    dispose() {},
  }
}

/* =========================================================================
 * 2. CHAPTER 02 — Chamfered W_Q Wafer + Live Dot-Product Cycle + activeDotIndex Sync
 * ========================================================================= */
export interface MatrixWafer3DRig {
  group: THREE.Group
  waferGroup: THREE.Group
  bitsGroup: THREE.Group
  faceCanvas: HTMLCanvasElement
  faceTex: THREE.CanvasTexture
  faceMat: THREE.MeshBasicMaterial
  glassMat: THREE.ShaderMaterial
  outCanvas: HTMLCanvasElement
  outTex: THREE.CanvasTexture
  outFaceMat: THREE.MeshBasicMaterial
  outCube: THREE.Mesh
  outFace: THREE.Mesh
  outGlassMat: THREE.ShaderMaterial
  chipGlass: THREE.ShaderMaterial
  dialChipGlass: THREE.ShaderMaterial
  chipLabelMats: THREE.MeshBasicMaterial[]
  cellFlares: THREE.Mesh[]
  cellFlareMats: THREE.MeshBasicMaterial[]
  cometOrbs: THREE.Mesh[]
  cometOrbMats: THREE.MeshBasicMaterial[]
  sumWave: THREE.Mesh
  sumWaveMat: THREE.MeshBasicMaterial
  packets: OpticalPacketSystem
  bitTiles: Array<{ mesh: THREE.Mesh; glassMat: THREE.ShaderMaterial; canvas: HTMLCanvasElement; tex: THREE.CanvasTexture; mat: THREE.MeshBasicMaterial }>
  lastDial: number
  lastBitsKey: string
  activeDotIndex: number
  sumLanded: boolean
  update: (t: number, op: number, dial: number, showBits: boolean, px: number, py: number, isDark: boolean, isMobile?: boolean) => void
  dispose: () => void
}

function paintMatrixFace2K(canvas: HTMLCanvasElement, dial: number, isDark: boolean) {
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  const w = canvas.width
  const h = canvas.height
  const demo = computeMatrixDemo(dial)
  ctx.clearRect(0, 0, w, h)
  ctx.fillStyle = isDark ? '#0B111C' : '#F6F7FB'
  ctx.fillRect(0, 0, w, h)
  ctx.strokeStyle = isDark ? 'rgba(91, 154, 255, 0.58)' : 'rgba(29, 91, 214, 0.45)'
  ctx.lineWidth = 8
  ctx.strokeRect(12, 12, w - 24, h - 24)

  const cols = 6, rows = 4, padX = 112, padTop = 128, padBot = 148, gap = 26
  const cw = (w - padX * 2 - gap * (cols - 1)) / cols
  const ch = (h - padTop - padBot - gap * (rows - 1)) / rows

  ctx.font = `600 42px ${MONO}`
  ctx.fillStyle = isDark ? '#5B9AFF' : '#1D5BD6'
  ctx.textBaseline = 'middle'
  ctx.textAlign = 'left'
  ctx.fillText('W_Q [2048, 1024]  ·  zoomed 4×6 slice  (click wafer for 16 bits)', padX, 66)

  demo.rows.forEach((row, ri) => {
    const ry = padTop + ri * (ch + gap)
    const isActRow = ri === DEMO_ACTIVE_ROW
    ctx.font = `700 44px ${MONO}`
    ctx.textAlign = 'right'
    ctx.fillStyle = isActRow ? (isDark ? '#F5A623' : '#B45309') : (isDark ? '#6D7C93' : '#64748B')
    ctx.fillText(`r${ri}`, padX - 28, ry + ch / 2)

    row.forEach((val, ci) => {
      const cx = padX + ci * (cw + gap)
      const isDial = isActRow && ci === DEMO_DIAL_COL
      const mag = Math.min(1, Math.abs(val))
      const isPos = val >= 0
      ctx.fillStyle = isDial
        ? (isDark ? `rgba(245, 166, 35, ${0.30 + mag * 0.28})` : `rgba(180, 83, 9, ${0.15 + mag * 0.16})`)
        : isPos
          ? (isDark ? `rgba(56, 211, 232, ${0.10 + mag * 0.24})` : `rgba(29, 91, 214, ${0.07 + mag * 0.15})`)
          : (isDark ? `rgba(251, 113, 133, ${0.10 + mag * 0.24})` : `rgba(190, 18, 60, ${0.07 + mag * 0.14})`)
      ctx.beginPath()
      ctx.roundRect(cx, ry, cw, ch, 18)
      ctx.fill()
      ctx.strokeStyle = isDial
        ? (isDark ? '#F5A623' : '#B45309')
        : isActRow
          ? (isDark ? '#5B9AFF' : '#1D5BD6')
          : (isDark ? 'rgba(255,255,255,0.12)' : 'rgba(20,22,26,0.14)')
      ctx.lineWidth = isDial ? 12 : isActRow ? 7 : 4
      ctx.stroke()

      ctx.font = `${isDial || isActRow ? 700 : 600} 72px ${MONO}`
      ctx.fillStyle = isDark ? '#F0F2F5' : '#14161A'
      ctx.textAlign = 'center'
      ctx.fillText(fmtSigned(val), cx + cw / 2, ry + ch / 2 + 4)
    })
  })

  ctx.font = `600 42px ${MONO}`
  ctx.textAlign = 'center'
  ctx.fillStyle = isDark ? '#F5A623' : '#B45309'
  ctx.fillText(
    `row1 dot:  x[2](${fmtSigned(demo.dialInput)}) × w[1,2](${fmtSigned(demo.dialVal)}) = ${fmtSigned(demo.dialProduct)}   →   sum = ${fmtSigned(demo.output)}`,
    w / 2,
    h - 70,
  )
}

function paintOutNode(canvas: HTMLCanvasElement, output: number, isDark: boolean) {
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  ctx.clearRect(0, 0, canvas.width, canvas.height)
  ctx.fillStyle = isDark ? '#0B232B' : '#E2F3F6'
  ctx.fillRect(0, 0, canvas.width, canvas.height)
  ctx.font = `600 34px ${MONO}`
  ctx.fillStyle = isDark ? '#38D3E8' : '#0B7285'
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.fillText('row1 sum', canvas.width / 2, 62)
  ctx.font = `700 72px ${MONO}`
  ctx.fillStyle = isDark ? '#F0F2F5' : '#14161A'
  ctx.fillText(fmtSigned(output), canvas.width / 2, 148)
}

function paintBitTile(canvas: HTMLCanvasElement, bit: number, role: 'sign' | 'exp' | 'frac', idxLabel: string, isDark: boolean) {
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  const w = canvas.width, h = canvas.height
  ctx.clearRect(0, 0, w, h)
  const bg = role === 'sign'
    ? (isDark ? '#381523' : '#FCE7EC')
    : role === 'exp'
      ? (isDark ? '#33220B' : '#FEF3C7')
      : (isDark ? '#12223D' : '#DBEAFE')
  const bd = role === 'sign'
    ? (isDark ? '#FB7185' : '#BE123C')
    : role === 'exp'
      ? (isDark ? '#F5A623' : '#B45309')
      : (isDark ? '#5B9AFF' : '#1D5BD6')
  ctx.fillStyle = bg
  ctx.beginPath()
  ctx.roundRect(4, 4, w - 8, h - 8, 12)
  ctx.fill()
  ctx.strokeStyle = bd
  ctx.lineWidth = 6
  ctx.stroke()
  ctx.font = `700 68px ${MONO}`
  ctx.fillStyle = isDark ? '#F0F2F5' : '#14161A'
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.fillText(String(bit), w / 2, h / 2 - 12)
  ctx.font = `600 18px ${MONO}`
  ctx.fillStyle = bd
  ctx.fillText(idxLabel, w / 2, h - 24)
}

export function buildMatrixWafer3DRig(dial: number, isDark: boolean): MatrixWafer3DRig {
  const group = new THREE.Group()
  const waferGroup = new THREE.Group()
  const bitsGroup = new THREE.Group()
  group.add(waferGroup, bitsGroup)

  const w = 6.6, h = 3.6, d = 0.28
  const glassMat = createOpticalGlassMaterial(0x5b9aff, isDark ? 0x0e182a : 0x3b68bd, isDark ? 0.90 : 0.35, 2.2)
  const waferMesh = new THREE.Mesh(new RoundedBoxGeometry(w, h, d, 2, 0.06), glassMat)
  waferMesh.userData.hoverMeta = { name: 'W_Q · Click for 16 BF16 bits', shape: '[2048, 1024]', dtype: 'BF16', layerIdx: 0, openBits: true }
  waferGroup.add(waferMesh)

  const faceCanvas = document.createElement('canvas')
  faceCanvas.width = 2048
  faceCanvas.height = 1120
  paintMatrixFace2K(faceCanvas, dial, isDark)
  const faceTex = new THREE.CanvasTexture(faceCanvas)
  faceTex.colorSpace = THREE.SRGBColorSpace
  faceTex.anisotropy = 8
  const faceMat = new THREE.MeshBasicMaterial({ map: faceTex, transparent: true, opacity: 0.98, side: THREE.DoubleSide, toneMapped: false })
  const faceMesh = new THREE.Mesh(new THREE.PlaneGeometry(w - 0.18, h - 0.18), faceMat)
  faceMesh.position.z = d * 0.5 + 0.015
  faceMesh.userData.hoverMeta = waferMesh.userData.hoverMeta
  waferGroup.add(faceMesh)

  const chipGeo = new RoundedBoxGeometry(0.84, 0.42, 0.18, 2, 0.04)
  const chipGlass = createOpticalGlassMaterial(0x38d3e8, isDark ? 0x0b2a34 : 0xdbf3f6, 0.92)
  const dialChipGlass = createOpticalGlassMaterial(0xf5a623, isDark ? 0x3a2408 : 0xfef3c7, 0.95)
  const chipLabelMats: THREE.MeshBasicMaterial[] = []
  const spanX = w - 1.55
  const inputY = h * 0.5 + 0.92
  const r1Y = 0.25
  const r1BusY = r1Y - 0.34

  DEMO_INPUT_VEC.forEach((xv, ci) => {
    const tx = -spanX * 0.5 + (ci / 5) * spanX
    const isDial = ci === DEMO_DIAL_COL
    const chip = new THREE.Mesh(chipGeo, isDial ? dialChipGlass : chipGlass)
    chip.position.set(tx, inputY, 0.12)
    waferGroup.add(chip)

    const c = document.createElement('canvas')
    c.width = 220; c.height = 110
    const ctx = c.getContext('2d')!
    ctx.fillStyle = isDark ? (isDial ? '#2D1D07' : '#09232C') : (isDial ? '#FEF3C7' : '#E2F3F6')
    ctx.fillRect(0, 0, 220, 110)
    ctx.font = `700 46px ${MONO}`
    ctx.fillStyle = isDark ? '#F0F2F5' : '#14161A'
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle'
    ctx.fillText(fmtSigned(xv), 110, 56)
    const txTex = new THREE.CanvasTexture(c)
    txTex.colorSpace = THREE.SRGBColorSpace
    const lMat = new THREE.MeshBasicMaterial({ map: txTex, toneMapped: false, transparent: true, opacity: 1 })
    chipLabelMats.push(lMat)
    const lf = new THREE.Mesh(new THREE.PlaneGeometry(0.76, 0.36), lMat)
    lf.position.set(tx, inputY, 0.22)
    waferGroup.add(lf)
  })

  const cellFlares: THREE.Mesh[] = []
  const cellFlareMats: THREE.MeshBasicMaterial[] = []
  const cometOrbs: THREE.Mesh[] = []
  const cometOrbMats: THREE.MeshBasicMaterial[] = []
  const flareGeo = new THREE.PlaneGeometry(0.95, 0.62)
  const orbGeo = new THREE.BoxGeometry(0.13, 0.13, 0.10)
  DEMO_INPUT_VEC.forEach((_, ci) => {
    const tx = -spanX * 0.5 + (ci / 5) * spanX
    const fm = new THREE.MeshBasicMaterial({
      color: isDark ? 0xfff0b8 : 0xf59e0b,
      transparent: true,
      opacity: 0,
      blending: isDark ? THREE.AdditiveBlending : THREE.NormalBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
      toneMapped: false,
    })
    const fl = new THREE.Mesh(flareGeo, fm)
    fl.position.set(tx, r1Y + 0.04, d * 0.5 + 0.03)
    fl.renderOrder = 15
    waferGroup.add(fl)
    cellFlares.push(fl)
    cellFlareMats.push(fm)

    const om = new THREE.MeshBasicMaterial({
      color: isDark ? 0x38d3e8 : 0x0b7285,
      transparent: true,
      opacity: 0,
      blending: isDark ? THREE.AdditiveBlending : THREE.NormalBlending,
      depthWrite: false,
      toneMapped: false,
    })
    const orb = new THREE.Mesh(orbGeo, om)
    orb.position.set(tx, inputY, 0.32)
    orb.renderOrder = 16
    waferGroup.add(orb)
    cometOrbs.push(orb)
    cometOrbMats.push(om)
  })

  const sumWaveMat = new THREE.MeshBasicMaterial({
    color: isDark ? 0xffe89e : 0x0b7285,
    transparent: true,
    opacity: 0,
    blending: isDark ? THREE.AdditiveBlending : THREE.NormalBlending,
    depthWrite: false,
    toneMapped: false,
  })
  const sumWave = new THREE.Mesh(new THREE.BoxGeometry(0.55, 0.18, 0.14), sumWaveMat)
  sumWave.renderOrder = 17
  waferGroup.add(sumWave)

  const outX = w * 0.5 + 1.18
  const outGlassMat = createOpticalGlassMaterial(0x38d3e8, isDark ? 0x0b2a34 : 0xdbf3f6, 0.94)
  const outCube = new THREE.Mesh(new RoundedBoxGeometry(1.36, 0.84, 0.42, 2, 0.06), outGlassMat)
  outCube.position.set(outX, r1Y, 0.12)
  waferGroup.add(outCube)

  const outCanvas = document.createElement('canvas')
  outCanvas.width = 360; outCanvas.height = 200
  paintOutNode(outCanvas, computeMatrixDemo(dial).output, isDark)
  const outTex = new THREE.CanvasTexture(outCanvas)
  outTex.colorSpace = THREE.SRGBColorSpace
  const outFaceMat = new THREE.MeshBasicMaterial({ map: outTex, toneMapped: false, transparent: true, opacity: 1 })
  const outFace = new THREE.Mesh(new THREE.PlaneGeometry(1.24, 0.72), outFaceMat)
  outFace.position.set(outX, r1Y, 0.34)
  waferGroup.add(outFace)

  const packets = new OpticalPacketSystem(128, isDark)
  waferGroup.add(packets.group)

  let cachedProds: number[] = DEMO_INPUT_VEC.map((xv, ci) => xv * computeMatrixDemo(dial).activeRow[ci])
  const rebuildStreams = (dVal: number) => {
    const demo = computeMatrixDemo(dVal)
    cachedProds = DEMO_INPUT_VEC.map((xv, ci) => xv * demo.activeRow[ci])
    const streams: StreamDef[] = []
    DEMO_INPUT_VEC.forEach((xv, ci) => {
      const tx = -spanX * 0.5 + (ci / 5) * spanX
      const prod = xv * demo.activeRow[ci]
      const col = new THREE.Color(prod >= 0 ? (isDark ? 0x38d3e8 : 0x0b7285) : (isDark ? 0xfb7185 : 0xbe123c))
      const dropX = tx + 0.44
      streams.push({
        curve: new THREE.CatmullRomCurve3([
          new THREE.Vector3(tx, inputY - 0.22, 0.22),
          new THREE.Vector3(dropX, h * 0.5 + 0.08, 0.28),
          new THREE.Vector3(dropX, r1BusY, 0.28),
        ]),
        color: col,
        speed: 0.52 + ci * 0.04,
        packetCount: 3,
        radius: 0.028 + Math.min(0.024, Math.abs(prod) * 0.045),
        weight: Math.min(1, 0.35 + Math.abs(prod) * 1.4),
      })
    })
    streams.push({
      curve: new THREE.CatmullRomCurve3([
        new THREE.Vector3(-spanX * 0.5 + 0.44, r1BusY, 0.30),
        new THREE.Vector3(0.4, r1BusY, 0.32),
        new THREE.Vector3(w * 0.5 + 0.08, r1BusY, 0.30),
        new THREE.Vector3(outX - 0.68, r1Y, 0.22),
      ]),
      color: new THREE.Color(isDark ? 0x38d3e8 : 0x0b7285),
      speed: 0.65,
      packetCount: 6,
      radius: 0.046,
      weight: 1,
    })
    packets.setStreams(streams, true, isDark ? 0.18 : 0.15)
  }
  rebuildStreams(dial)

  const bitTiles: MatrixWafer3DRig['bitTiles'] = []
  const bGeo = new RoundedBoxGeometry(0.42, 0.64, 0.16, 2, 0.04)
  for (let i = 0; i < 16; i++) {
    const role: 'sign' | 'exp' | 'frac' = i === 0 ? 'sign' : i <= 8 ? 'exp' : 'frac'
    const c = document.createElement('canvas')
    c.width = 120; c.height = 180
    const tex = new THREE.CanvasTexture(c)
    tex.colorSpace = THREE.SRGBColorSpace
    const bMat = new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: 0, toneMapped: false })
    const gMat = createOpticalGlassMaterial(role === 'sign' ? 0xfb7185 : role === 'exp' ? 0xf5a623 : 0x5b9aff, isDark ? 0x11151e : 0xffffff, 0.90)
    const tile = new THREE.Mesh(bGeo, gMat)
    const gapExtra = i === 0 ? -0.34 : i <= 8 ? -0.10 : 0.16
    tile.position.set((i - 7.5) * 0.48 + gapExtra, 0, 0)
    const face = new THREE.Mesh(new THREE.PlaneGeometry(0.38, 0.58), bMat)
    face.position.z = 0.09
    tile.add(face)
    bitsGroup.add(tile)
    bitTiles.push({ mesh: tile, glassMat: gMat, canvas: c, tex, mat: bMat })
  }
  bitsGroup.visible = false
  group.visible = false

  return {
    group,
    waferGroup,
    bitsGroup,
    faceCanvas,
    faceTex,
    faceMat,
    glassMat,
    outCanvas,
    outTex,
    outFaceMat,
    outCube,
    outFace,
    outGlassMat,
    chipGlass,
    dialChipGlass,
    chipLabelMats,
    cellFlares,
    cellFlareMats,
    cometOrbs,
    cometOrbMats,
    sumWave,
    sumWaveMat,
    packets,
    bitTiles,
    lastDial: dial,
    lastBitsKey: '',
    activeDotIndex: 2,
    sumLanded: false,
    update(t, op, dVal, showBits, px, py, isDarkNow, isMobile = false) {
      group.visible = op > 0.01
      if (!group.visible) return
      const morphScale = THREE.MathUtils.lerp(0.58, 1.0, THREE.MathUtils.smoothstep(op, 0, 1))
      group.scale.setScalar(morphScale)
      group.rotation.set(0.08 + py * 0.04, -0.14 + px * 0.05, 0)

      if (Math.abs(this.lastDial - dVal) > 0.005) {
        paintMatrixFace2K(faceCanvas, dVal, isDarkNow)
        faceTex.needsUpdate = true
        paintOutNode(outCanvas, computeMatrixDemo(dVal).output, isDarkNow)
        outTex.needsUpdate = true
        rebuildStreams(dVal)
        this.lastDial = dVal
      }

      glassMat.uniforms.uOpacity.value = (isDarkNow ? 0.90 : 0.35) * op
      faceMat.opacity = 0.98 * op
      chipGlass.uniforms.uOpacity.value = 0.92 * op
      dialChipGlass.uniforms.uOpacity.value = 0.95 * op
      chipLabelMats.forEach(m => { m.opacity = op })
      outFaceMat.opacity = op

      waferGroup.visible = !showBits
      bitsGroup.visible = showBits
      if (!showBits) {
        packets.update(t, op)
        const cyc = ((t % 3.2) + 3.2) % 3.2
        this.activeDotIndex = cyc < 1.8 ? Math.min(5, Math.floor(cyc / 0.28)) : -1
        this.sumLanded = cyc >= 2.55
        DEMO_INPUT_VEC.forEach((_, ci) => {
          const tx = -spanX * 0.5 + (ci / 5) * spanX
          const tStart = ci * 0.25
          const localA = (cyc - tStart) / 0.42
          const isPos = cachedProds[ci] >= 0
          const orbCol = isPos ? (isDarkNow ? 0x38d3e8 : 0x0b7285) : (isDarkNow ? 0xfb7185 : 0xbe123c)
          if (localA >= 0 && localA <= 1) {
            const ease = localA * localA * (3 - 2 * localA)
            cometOrbs[ci].visible = true
            cometOrbs[ci].position.set(tx, THREE.MathUtils.lerp(inputY - 0.2, r1Y + 0.08, ease), 0.32)
            cometOrbs[ci].scale.setScalar(0.85 + Math.min(0.65, Math.abs(cachedProds[ci]) * 1.4))
            cometOrbMats[ci].color.setHex(orbCol)
            cometOrbMats[ci].opacity = op * Math.sin(localA * Math.PI)
          } else {
            cometOrbs[ci].visible = false
          }
          const strikeAge = cyc - (tStart + 0.36)
          const flare = strikeAge >= 0 && strikeAge < 0.48 ? Math.sin((strikeAge / 0.48) * Math.PI) : 0
          cellFlares[ci].visible = flare > 0.02
          cellFlareMats[ci].opacity = op * flare * 0.68
          cellFlareMats[ci].color.setHex(ci === DEMO_DIAL_COL ? (isDarkNow ? 0xf5a623 : 0xd97706) : orbCol)
        })

        if (cyc >= 1.8 && cyc <= 2.6) {
          const uSum = (cyc - 1.8) / 0.8
          sumWave.visible = true
          const xStart = -spanX * 0.5
          const xEnd = outX - 0.55
          sumWave.position.set(THREE.MathUtils.lerp(xStart, xEnd, uSum), uSum < 0.82 ? r1BusY : THREE.MathUtils.lerp(r1BusY, r1Y, (uSum - 0.82) / 0.18), 0.38)
          sumWaveMat.opacity = op * Math.sin(uSum * Math.PI) * 0.92
        } else {
          sumWave.visible = false
        }

        let impact = 0
        if (cyc >= 2.6 && cyc <= 3.2) impact = Math.sin(((cyc - 2.6) / 0.6) * Math.PI)
        const cubeScale = 1 + impact * 0.12
        outCube.scale.setScalar(cubeScale)
        outFace.scale.setScalar(cubeScale)
        outGlassMat.uniforms.uOpacity.value = 0.94 * op
        outGlassMat.uniforms.uPulse.value = 0.22 + impact * 0.95
      } else {
        const bf = encodeBF16(dVal)
        const allBits = [bf.sign, ...bf.exp, ...bf.frac]
        const key = `${allBits.join('')}|${isDarkNow}`
        if (this.lastBitsKey !== key) {
          allBits.forEach((bit, i) => {
            const role: 'sign' | 'exp' | 'frac' = i === 0 ? 'sign' : i <= 8 ? 'exp' : 'frac'
            paintBitTile(bitTiles[i].canvas, bit, role, i === 0 ? 'S' : i <= 8 ? `E${8 - i}` : `F${15 - i}`, isDarkNow)
            bitTiles[i].tex.needsUpdate = true
          })
          this.lastBitsKey = key
        }
        bitTiles.forEach((bt, i) => {
          bt.mat.opacity = op
          bt.glassMat.uniforms.uOpacity.value = 0.90 * op
          if (isMobile) {
            if (i <= 8) {
              const gap = i === 0 ? -0.16 : 0.08
              bt.mesh.position.set((i - 4.0) * 0.48 + gap, 0.48 + Math.sin(t * 1.8 + i * 0.35) * 0.04, 0)
            } else {
              bt.mesh.position.set((i - 12.0) * 0.48, -0.48 + Math.sin(t * 1.8 + i * 0.35) * 0.04, 0)
            }
          } else {
            const gapExtra = i === 0 ? -0.34 : i <= 8 ? -0.10 : 0.16
            bt.mesh.position.set((i - 7.5) * 0.48 + gapExtra, Math.sin(t * 1.8 + i * 0.35) * 0.06, 0)
          }
        })
      }
    },
    dispose() {
      packets.dispose()
      faceTex.dispose()
      outTex.dispose()
      bitTiles.forEach(b => b.tex.dispose())
    },
  }
}

/* =========================================================================
 * 3. CHAPTER 03 — Chamfered Token Lookup Beams + Etched-Grid [1,024] Activation Strips
 * ========================================================================= */
export interface EmbeddingLookupRig {
  group: THREE.Group
  packets: OpticalPacketSystem
  tokenKey: string
  dynamicObjs: THREE.Object3D[]
  fadeMats: Array<{ mat: { opacity: number }; max: number }>
  fadeUniforms: Array<{ mat: THREE.ShaderMaterial; max: number }>
  pillarMeshes: Array<{ mesh: THREE.Mesh; baseTop: number; baseH: number; phase: number }>
  sync: (tokens: readonly CustomToken[], activeIdx: number, isDark: boolean) => void
  update: (t: number, op: number, tokens: readonly CustomToken[], activeIdx: number, isDark: boolean) => void
  dispose: () => void
}

export function buildEmbeddingLookupRig(
  reg: ShowcaseResources,
  weBlk: { x: number; y: number; z: number; dx: number; dy: number; dz: number },
  isDark: boolean,
): EmbeddingLookupRig {
  const group = new THREE.Group()
  const packets = new OpticalPacketSystem(240, isDark)
  group.add(packets.group)

  const rig: EmbeddingLookupRig = {
    group,
    packets,
    tokenKey: '',
    dynamicObjs: [],
    fadeMats: [],
    fadeUniforms: [],
    pillarMeshes: [],
    sync(tokens, activeIdx, isDarkNow) {
      const list = tokens.length > 0 ? tokens.slice(0, 10) : [...PROMPT_TOKENS]
      const key = `${list.map(t => `${t.text}:${t.id}`).join('|')}|${activeIdx}|${isDarkNow}`
      if (key === this.tokenKey) return
      this.tokenKey = key

      for (const o of this.dynamicObjs) group.remove(o)
      this.dynamicObjs = []
      this.fadeMats = []
      this.fadeUniforms = []
      this.pillarMeshes = []

      const n = list.length
      const topY = weBlk.y + weBlk.dy * 0.5
      const botY = weBlk.y - weBlk.dy * 0.5
      const tileY = topY + 6.4
      const span = weBlk.dx * (n > 6 ? 0.88 : 0.78)
      const zFront = weBlk.z + weBlk.dz * 0.5 + 0.85
      const amber = new THREE.Color(isDarkNow ? 0xf5a623 : 0xb45309)
      const cyan = new THREE.Color(isDarkNow ? 0x38d3e8 : 0x0b7285)
      const streams: StreamDef[] = []

      list.forEach((tok, i) => {
        const tx = n === 1 ? weBlk.x : weBlk.x - span * 0.5 + (i / (n - 1)) * span
        const rowY = weBlk.y + weBlk.dy * (0.38 - (i / Math.max(1, n - 1)) * 0.76)
        const isSel = i === Math.min(Math.max(0, activeIdx), n - 1)
        const colHex = isSel ? TENSOR_ROLES.agg.color[isDarkNow ? 'dark' : 'light'] : TENSOR_ROLES.act.color[isDarkNow ? 'dark' : 'light']

        const lbl = createShowcaseTextPlane(reg, n > 6 ? tok.text : `${tok.text}  #${tok.id}`, {
          height: n > 7 ? 2.1 : 2.75,
          color: isDarkNow ? '#F0F2F5' : '#14161A',
          bg: isDarkNow ? 'rgba(22, 27, 36, 0.96)' : 'rgba(255, 255, 255, 0.97)',
          border: colHex,
          weight: 700,
          mono: true,
          align: 'center',
        })
        if (lbl) {
          lbl.position.set(tx, tileY, zFront + 0.8)
          lbl.renderOrder = 16
          const lm = lbl.material as THREE.MeshBasicMaterial
          lm.transparent = true
          this.fadeMats.push({ mat: lm, max: 1 })
          group.add(lbl)
          this.dynamicObjs.push(lbl)
        }

        if (isSel) {
          streams.push({
            curve: new THREE.CatmullRomCurve3([
              new THREE.Vector3(tx, tileY + 1.5, zFront + 0.6),
              new THREE.Vector3(weBlk.x * 0.6 + tx * 0.4, tileY + 8.5, zFront + 0.2),
              new THREE.Vector3(weBlk.x, tileY + 13.8, zFront),
            ]),
            color: amber,
            speed: 0.42,
            packetCount: 4,
            radius: 0.28,
            weight: 0.7,
          })
        }

        const keyOp = isSel ? 0.95 : 0.48
        const keyMat = reg.trackMat(new THREE.MeshBasicMaterial({
          color: colHex,
          transparent: true,
          opacity: keyOp,
          depthWrite: false,
          toneMapped: false,
        }))
        this.fadeMats.push({ mat: keyMat, max: keyOp })
        const keyStrip = new THREE.Mesh(reg.trackGeo(new THREE.BoxGeometry(weBlk.dx * 0.94, isSel ? 0.72 : 0.46, 0.6)), keyMat)
        keyStrip.position.set(weBlk.x, rowY, zFront - 0.35)
        keyStrip.renderOrder = 10
        group.add(keyStrip)
        this.dynamicObjs.push(keyStrip)

        // Chamfered etched-grid [1,024] activation strips matching Qwen3-0.6B wafer DNA!
        const pH = isSel ? 12.2 : 9.6
        const pOp = isSel ? 0.96 : 0.92
        const pilMat = createChamferedWaferMaterial({
          bodyColor: isSel ? (isDarkNow ? 0x6b3e09 : 0xf59e0b) : (isDarkNow ? 0x0f5060 : 0x0e7490),
          rimColor: isSel ? (isDarkNow ? 0xf5a623 : 0xb45309) : (isDarkNow ? 0x38d3e8 : 0x06b6d4),
          gridColor: isSel ? (isDarkNow ? 0xfad282 : 0xfef3c7) : (isDarkNow ? 0x7ce7f5 : 0xcffafe),
          gridDensity: [2, 8],
          opacity: pOp,
          depthWrite: false,
        })
        this.fadeUniforms.push({ mat: pilMat, max: pOp })
        const pillar = new THREE.Mesh(reg.trackGeo(new RoundedBoxGeometry(2.3, 1.0, 1.4, 1, 0.14)), pilMat)
        pillar.scale.set(1, pH, 1)
        pillar.position.set(tx, botY - pH * 0.5 - 0.5, zFront - 0.1)
        pillar.renderOrder = 11
        group.add(pillar)
        this.dynamicObjs.push(pillar)
        this.pillarMeshes.push({ mesh: pillar, baseTop: botY - 0.5, baseH: pH, phase: i * 0.8 })

        streams.push({
          curve: new THREE.CatmullRomCurve3([
            new THREE.Vector3(tx, tileY - 1.4, zFront + 0.4),
            new THREE.Vector3(tx, (tileY + rowY) * 0.5, zFront + 0.25),
            new THREE.Vector3(tx, rowY, zFront + 0.1),
            new THREE.Vector3(tx, botY - pH - 0.4, zFront + 0.35),
          ]),
          color: isSel ? amber : cyan,
          speed: isSel ? 0.72 : 0.46 + i * 0.04,
          packetCount: isSel ? 6 : 4,
          radius: isSel ? 0.48 : 0.32,
          weight: isSel ? 1.0 : 0.62,
        })
      })

      packets.setStreams(streams, true, isDarkNow ? 0.36 : 0.30)
    },
    update(t, op, tokens, activeIdx, isDarkNow) {
      group.visible = op > 0.01
      if (!group.visible) return
      this.sync(tokens, activeIdx, isDarkNow)
      this.fadeMats.forEach(e => { e.mat.opacity = e.max * op })
      this.fadeUniforms.forEach(e => {
        e.mat.uniforms.uOpacity.value = e.max * op
        e.mat.uniforms.uHighlight.value = 0.22 + 0.2 * Math.sin(t * 2.2)
      })
      const ext = THREE.MathUtils.smoothstep(op, 0.05, 0.85)
      this.pillarMeshes.forEach(pm => {
        const ripple = 1 + 0.06 * Math.sin(t * 2.6 + pm.phase)
        const h = Math.max(0.2, pm.baseH * ext * ripple)
        pm.mesh.scale.set(1, h, 1)
        pm.mesh.position.y = pm.baseTop - h * 0.5
      })
      packets.update(t, op)
    },
    dispose() {
      packets.dispose()
    },
  }

  rig.sync(PROMPT_TOKENS, 3, isDark)
  group.visible = false
  return rig
}

/* =========================================================================
 * 4. CHAPTER 04 — Model-Native Layer 0 Chamfered Amber RMSNorm 1 Wafer +
 *    Chamfered Rectangular Cells + Machined 45° Residual Rail into '+' Junction Wafer
 *    ZERO cartoon orange torus! ZERO rounded cylinder rods! ZERO bent pipe!
 * ========================================================================= */
export interface RMSNorm3DRig {
  group: THREE.Group
  waferMat: THREE.ShaderMaterial
  inMesh: THREE.InstancedMesh
  outMesh: THREE.InstancedMesh
  inMat: THREE.MeshStandardMaterial
  outMat: THREE.MeshStandardMaterial
  railMat: THREE.ShaderMaterial
  plusMat: THREE.ShaderMaterial
  plusCrossMat: THREE.MeshBasicMaterial
  labelMat: THREE.MeshBasicMaterial
  outStemMat: THREE.ShaderMaterial
  packets: OpticalPacketSystem
  update: (t: number, op: number, isDark: boolean) => void
  dispose: () => void
}

function makeHairlineLabelTex(text: string, sub: string, colorCss: string, isDark: boolean): THREE.CanvasTexture {
  const c = document.createElement('canvas')
  c.width = 640; c.height = 104
  const ctx = c.getContext('2d')!
  ctx.clearRect(0, 0, 640, 104)
  ctx.strokeStyle = colorCss
  ctx.lineWidth = 3
  ctx.beginPath(); ctx.moveTo(220, 12); ctx.lineTo(420, 12); ctx.stroke()
  ctx.font = `700 32px ${MONO}`
  ctx.fillStyle = isDark ? '#F0F2F5' : '#14161A'
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle'
  ctx.fillText(text, 320, 44)
  ctx.font = `500 24px ${MONO}`
  ctx.fillStyle = colorCss
  ctx.fillText(sub, 320, 82)
  const tex = new THREE.CanvasTexture(c)
  tex.colorSpace = THREE.SRGBColorSpace
  return tex
}

export function buildRMSNorm3DRig(isDark: boolean): RMSNorm3DRig {
  const group = new THREE.Group()
  const waferY = 0.24
  const mergePos = new THREE.Vector3(-0.1, -2.02, 0)

  const amberRim = isDark ? 0xf5a623 : 0xb45309
  const amberBody = isDark ? 0x623b08 : 0xe49d35
  const cyanRim = isDark ? 0x38d3e8 : 0x0b7285
  const cyanBody = isDark ? 0x0e4d5e : 0x0e7490

  // 1) REAL Layer 0 horizontal chamfered Incandescent Amber RMSNorm 1 wafer!
  const waferMat = createChamferedWaferMaterial({
    bodyColor: amberBody,
    rimColor: amberRim,
    gridColor: isDark ? 0xfcd58b : 0xfef3c7,
    gridDensity: [16, 4],
    opacity: 0.96,
  })
  const normWafer = new THREE.Mesh(new RoundedBoxGeometry(3.9, 0.30, 1.55, 2, 0.04), waferMat)
  normWafer.position.set(-0.1, waferY, 0)
  group.add(normWafer)

  // Architectural hairline label cleanly centered BELOW outStem (zero overlap with bars on desktop or mobile!)
  const labelMat = new THREE.MeshBasicMaterial({
    map: makeHairlineLabelTex('RMSNorm 1', 'input_layernorm · [1,024]', isDark ? '#F5A623' : '#B45309', isDark),
    transparent: true,
    opacity: 0.96,
    side: THREE.DoubleSide,
    depthWrite: false,
    toneMapped: false,
  })
  const labelMesh = new THREE.Mesh(new THREE.PlaneGeometry(2.75, 0.45), labelMat)
  labelMesh.position.set(mergePos.x, -3.02, 0.24)
  labelMesh.renderOrder = 16
  group.add(labelMesh)

  // 2) 5 vertical chamfered activation columns x 3 depth/magnitude slices = 15 chamfered rectangular cells!
  //    (NOT rounded rods!)
  const cellGeo = new RoundedBoxGeometry(0.46, 1.0, 0.44, 1, 0.03)
  const inMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.25, metalness: 0.14, transparent: true, opacity: 0.94 })
  const outMat = new THREE.MeshStandardMaterial({
    color: cyanRim,
    emissive: isDark ? 0x0b4c5c : 0x085a68,
    emissiveIntensity: 0.38,
    roughness: 0.24,
    metalness: 0.12,
    transparent: true,
    opacity: 0.94,
  })
  const inMesh = new THREE.InstancedMesh(cellGeo, inMat, 15)
  const outMesh = new THREE.InstancedMesh(cellGeo, outMat, 15)
  group.add(inMesh, outMesh)

  // 3) Machined RECTANGULAR chamfered Cyan glass Residual Rail with 45° chamfered elbows!
  const railMat = createChamferedWaferMaterial({
    bodyColor: isDark ? 0x103542 : 0xc5e4eb,
    rimColor: cyanRim,
    gridColor: isDark ? 0x5ee0f0 : 0x0b7285,
    gridDensity: [2, 10],
    opacity: 0.78,
    depthWrite: false,
  })
  const railX = 2.48
  const railPts = [
    new THREE.Vector3(-0.1, 2.15, 0),
    new THREE.Vector3(2.12, 2.15, 0),
    new THREE.Vector3(railX, 1.79, 0),
    new THREE.Vector3(railX, -1.66, 0),
    new THREE.Vector3(2.12, -2.02, 0),
    mergePos.clone(),
  ]
  for (let i = 0; i < railPts.length - 1; i++) {
    const a = railPts[i]
    const b = railPts[i + 1]
    const d = b.clone().sub(a)
    const len = d.length()
    const seg = new THREE.Mesh(new RoundedBoxGeometry(0.18, len + 0.08, 0.28, 1, 0.025), railMat)
    seg.position.copy(a).addScaledVector(d, 0.5)
    seg.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.normalize())
    group.add(seg)
  }

  // Vertical Cyan feeder beams from leveled output bars straight into '+' junction wafer
  const feederMat = new THREE.MeshBasicMaterial({ color: cyanRim, transparent: true, opacity: 0.45, depthWrite: false })
  for (let c = 0; c < 5; c++) {
    const x = -0.1 + (c - 2) * 0.68
    const pts = [new THREE.Vector3(x, -0.95, 0), new THREE.Vector3(x * 0.55 - 0.05, -1.48, 0), mergePos.clone()]
    group.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), feederMat))
  }

  // 4) Chamfered SQUARE architectural '+' junction wafer (matching tower residual add node!)
  const plusMat = createChamferedWaferMaterial({
    bodyColor: cyanBody,
    rimColor: cyanRim,
    gridColor: isDark ? 0xa3f3ff : 0xe0f7fa,
    gridDensity: [4, 4],
    opacity: 0.96,
  })
  const plusWafer = new THREE.Mesh(new RoundedBoxGeometry(0.72, 0.72, 0.40, 2, 0.05), plusMat)
  plusWafer.position.copy(mergePos)
  group.add(plusWafer)

  const plusCrossMat = new THREE.MeshBasicMaterial({ color: isDark ? 0xf0f2f5 : 0xffffff, transparent: true, opacity: 1 })
  const plusH = new THREE.Mesh(new THREE.BoxGeometry(0.34, 0.065, 0.06), plusCrossMat)
  plusH.position.set(mergePos.x, mergePos.y, 0.22)
  const plusV = new THREE.Mesh(new THREE.BoxGeometry(0.065, 0.34, 0.06), plusCrossMat)
  plusV.position.set(mergePos.x, mergePos.y, 0.22)
  group.add(plusH, plusV)

  // Stabilized leveled output wafer stem below '+'
  const outStemMat = createChamferedWaferMaterial({
    bodyColor: cyanBody,
    rimColor: cyanRim,
    gridColor: isDark ? 0x7ce7f5 : 0xcffafe,
    gridDensity: [6, 2],
    opacity: 0.92,
  })
  const outStem = new THREE.Mesh(new RoundedBoxGeometry(2.6, 0.22, 0.52, 1, 0.03), outStemMat)
  outStem.position.set(mergePos.x, -2.56, 0)
  group.add(outStem)

  const packets = new OpticalPacketSystem(120, isDark)
  const railCurve = new THREE.CatmullRomCurve3(railPts, false, 'centripetal', 0.15)
  const streams: StreamDef[] = [
    {
      curve: railCurve,
      color: new THREE.Color(cyanRim),
      speed: 0.42,
      packetCount: 7,
      radius: 0.062,
      weight: 1,
    },
    ...[-1.35, -0.68, 0, 0.68, 1.35].map((ox, i) => ({
      curve: new THREE.CatmullRomCurve3([
        new THREE.Vector3(-0.1 + ox, 2.02, 0.26),
        new THREE.Vector3(-0.1 + ox, waferY, 0.30),
        new THREE.Vector3(-0.1 + ox, -1.05, 0.26),
        mergePos.clone().add(new THREE.Vector3(0, 0.28, 0.1)),
      ]),
      color: new THREE.Color(i % 2 === 0 ? amberRim : cyanRim),
      speed: 0.52 + i * 0.04,
      packetCount: 3,
      radius: 0.044,
      weight: 0.8,
    })),
  ]
  packets.setStreams(streams, false)
  group.add(packets.group)

  const spikePattern = [0.95, 0.28, 1.0, 0.34, 0.86, 0.42, 0.92, 0.24, 0.76, 0.52, 0.88, 0.30, 0.66, 0.96, 0.38]
  const dummy = new THREE.Object3D()
  const cAmber = new THREE.Color(amberRim)
  const cCyan = new THREE.Color(cyanRim)
  group.visible = false

  return {
    group,
    waferMat,
    inMesh,
    outMesh,
    inMat,
    outMat,
    railMat,
    plusMat,
    plusCrossMat,
    labelMat,
    outStemMat,
    packets,
    update(t, op, isDarkNow) {
      group.visible = op > 0.01
      if (!group.visible) return
      const s = THREE.MathUtils.lerp(0.86, 1.0, THREE.MathUtils.smoothstep(op, 0, 1))
      group.scale.setScalar(s)

      waferMat.uniforms.uOpacity.value = 0.96 * op
      waferMat.uniforms.uScanWave.value = (t * 0.38) % 1
      waferMat.uniforms.uHighlight.value = 0.22 + 0.18 * Math.sin(t * 2.2)
      railMat.uniforms.uOpacity.value = 0.78 * op
      plusMat.uniforms.uOpacity.value = 0.96 * op
      plusMat.uniforms.uHighlight.value = 0.28 + 0.28 * Math.abs(Math.sin(t * 2.6))
      outStemMat.uniforms.uOpacity.value = 0.92 * op
      plusCrossMat.opacity = op
      labelMat.opacity = 0.96 * op
      feederMat.opacity = (isDarkNow ? 0.52 : 0.36) * op
      inMat.opacity = 0.94 * op
      outMat.opacity = 0.94 * op

      for (let i = 0; i < 15; i++) {
        const col = i % 5
        const row = Math.floor(i / 5)
        const x = -0.1 + (col - 2) * 0.68
        const z = (row - 1) * 0.48
        const hIn = 0.38 + 1.18 * spikePattern[i] + 0.20 * Math.sin(t * 2.6 + col * 1.1 + row)
        dummy.position.set(x, waferY + 0.18 + hIn * 0.5, z)
        dummy.scale.set(1, hIn, 1)
        dummy.rotation.set(0, 0, 0)
        dummy.updateMatrix()
        inMesh.setMatrixAt(i, dummy.matrix)
        inMesh.setColorAt(i, hIn > 1.05 ? cAmber : cCyan)

        const hOut = 0.76 + 0.04 * Math.sin(t * 1.5 + col)
        dummy.position.set(x, waferY - 0.18 - hOut * 0.5, z)
        dummy.scale.set(1, hOut, 1)
        dummy.updateMatrix()
        outMesh.setMatrixAt(i, dummy.matrix)
      }
      inMesh.instanceMatrix.needsUpdate = true
      if (inMesh.instanceColor) inMesh.instanceColor.needsUpdate = true
      outMesh.instanceMatrix.needsUpdate = true
      packets.update(t, op)
    },
    dispose() {
      packets.dispose()
      inMesh.geometry.dispose()
      labelMat.map?.dispose()
    },
  }
}

/* =========================================================================
 * 5. CHAPTER 05 — Model-Native Exploded Layer 0 Attention Wafers!
 *    Solid chamfered Cobalt W_Q/W_K/W_V slabs (2:1 ratio) + ONE ultra-thin RoPE hairline ring +
 *    Chamfered 5×5 Score Wafer + Clear Spotlight Arcs + Flush Hatched Causal Mask Wafer
 *    ZERO flat hollow outline boxes! ZERO thick yellow rings overlapping token labels!
 * ========================================================================= */
export interface AttentionChamberRig {
  group: THREE.Group
  qkvMats: THREE.ShaderMaterial[]
  qkvLabelMats: THREE.MeshBasicMaterial[]
  ropeRing: THREE.Mesh
  ropeMat: THREE.ShaderMaterial
  projPackets: OpticalPacketSystem
  tokenLabelMats: THREE.MeshBasicMaterial[]
  tokenAnchorMats: THREE.MeshBasicMaterial[]
  plinthMat: THREE.ShaderMaterial
  tiles5x5: Array<{ mesh: THREE.Mesh; mat: THREE.ShaderMaterial; r: number; c: number }>
  maskWallMat: THREE.ShaderMaterial
  maskWall: THREE.Mesh
  packets: OpticalPacketSystem
  lastArcKey: string
  curMaskOp: number
  update: (t: number, op: number, queryIdx: number, maskMode: MaskMode, headId: AttentionHeadId, isDark: boolean, camera: THREE.Camera) => void
  dispose: () => void
}

function makeSideLabelTex(title: string, dim: string, accentCss: string, isDark: boolean): THREE.CanvasTexture {
  const c = document.createElement('canvas')
  c.width = 440; c.height = 104
  const ctx = c.getContext('2d')!
  ctx.clearRect(0, 0, 440, 104)
  ctx.font = `700 32px ${MONO}`
  ctx.fillStyle = isDark ? '#F0F2F5' : '#14161A'
  ctx.textAlign = 'left'; ctx.textBaseline = 'middle'
  ctx.fillText(title, 10, 34)
  ctx.font = `500 24px ${MONO}`
  ctx.fillStyle = accentCss
  ctx.fillText(dim, 10, 74)
  const tex = new THREE.CanvasTexture(c)
  tex.colorSpace = THREE.SRGBColorSpace
  return tex
}

function makeTokBadgeTex(text: string, isDark: boolean, isActive: boolean): THREE.CanvasTexture {
  const c = document.createElement('canvas')
  c.width = 256; c.height = 88
  const ctx = c.getContext('2d')!
  ctx.clearRect(0, 0, 256, 88)
  ctx.fillStyle = isDark ? (isActive ? 'rgba(58,36,8,0.96)' : 'rgba(13,18,26,0.95)') : (isActive ? 'rgba(254,243,199,0.98)' : 'rgba(255,255,255,0.97)')
  ctx.beginPath()
  ctx.roundRect(6, 6, 244, 76, 10)
  ctx.fill()
  ctx.strokeStyle = isActive ? (isDark ? '#F5A623' : '#B45309') : (isDark ? '#38D3E8' : '#0B7285')
  ctx.lineWidth = 6
  ctx.stroke()
  ctx.font = `700 38px ${MONO}`
  ctx.fillStyle = isDark ? '#F0F2F5' : '#14161A'
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle'
  ctx.fillText(text, 128, 45)
  const tex = new THREE.CanvasTexture(c)
  tex.colorSpace = THREE.SRGBColorSpace
  return tex
}

export function buildAttentionChamberRig(isDark: boolean): AttentionChamberRig {
  const group = new THREE.Group()

  const blueBody = isDark ? 0x1d438a : 0x2557c4
  const blueRim = isDark ? 0x5b9aff : 0x1d5bd6
  const blueGrid = isDark ? 0x89b7ff : 0x93c5fd
  const blueCss = isDark ? '#5B9AFF' : '#1D5BD6'
  const amberHex = isDark ? 0xf5a623 : 0xd97706
  const cyanHex = isDark ? 0x38d3e8 : 0x0b7285

  // 1) REAL exploded Layer 0 chamfered Cobalt Blue W_Q / W_K / W_V wafers (true 2:1 height ratio, generous label clearance!)
  const qkvMats: THREE.ShaderMaterial[] = []
  const qkvLabelMats: THREE.MeshBasicMaterial[] = []
  const slabDefs = [
    { name: 'W_Q · Query', dim: '[2048, 1024]', y: 1.32, h: 1.06, grid: [16, 8] as [number, number] },
    { name: 'W_K · Key', dim: '[1024, 1024]', y: -0.06, h: 0.56, grid: [16, 4] as [number, number] },
    { name: 'W_V · Value', dim: '[1024, 1024]', y: -1.24, h: 0.56, grid: [16, 4] as [number, number] },
  ]
  const qkvX = -2.46
  const qkvZ = -0.35
  slabDefs.forEach(def => {
    const mat = createChamferedWaferMaterial({
      bodyColor: blueBody,
      rimColor: blueRim,
      gridColor: blueGrid,
      gridDensity: def.grid,
      opacity: 0.96,
      gridStrength: 0.42,
    })
    const slab = new THREE.Mesh(new RoundedBoxGeometry(1.92, def.h, 0.28, 2, 0.04), mat)
    slab.position.set(qkvX, def.y, qkvZ)
    group.add(slab)
    qkvMats.push(mat)

    // Minimal crisp architectural hairline label cleanly in open air ABOVE each slab (zero wafer clipping!)
    const lm = new THREE.MeshBasicMaterial({
      map: makeSideLabelTex(def.name, def.dim, blueCss, isDark),
      transparent: true,
      opacity: 0.96,
      side: THREE.DoubleSide,
      depthWrite: false,
      toneMapped: false,
    })
    const lbl = new THREE.Mesh(new THREE.PlaneGeometry(1.66, 0.38), lm)
    lbl.position.set(qkvX - 0.14, def.y + def.h * 0.5 + 0.25, qkvZ + 0.26)
    lbl.renderOrder = 16
    group.add(lbl)
    qkvLabelMats.push(lm)
  })

  // 2) ONE ultra-thin jewel-like brushed Amber RoPE calibration ring — clearly between Q/K and 5x5 wafer!
  const ropeMat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    uniforms: {
      uColor: { value: new THREE.Color(amberHex) },
      uOpacity: { value: 0.92 },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uColor;
      uniform float uOpacity;
      varying vec2 vUv;
      void main() {
        float tick = 0.55 + 0.45 * smoothstep(0.65, 0.92, abs(sin(vUv.x * 3.14159265 * 24.0)));
        gl_FragColor = vec4(uColor * (0.95 + tick * 0.45), uOpacity * (0.58 + 0.42 * tick));
      }
    `,
  })
  const ropePos = new THREE.Vector3(-0.76, 0.58, -0.08)
  const ropeRing = new THREE.Mesh(new THREE.TorusGeometry(0.46, 0.022, 12, 84), ropeMat)
  ropeRing.position.copy(ropePos)
  ropeRing.rotation.set(0.28, 0.42, 0)
  group.add(ropeRing)

  const projPackets = new OpticalPacketSystem(64, isDark)
  const projStreams: StreamDef[] = [
    {
      curve: new THREE.CatmullRomCurve3([
        new THREE.Vector3(qkvX + 0.98, 1.32, qkvZ + 0.06),
        new THREE.Vector3(ropePos.x, 0.80, ropePos.z),
        new THREE.Vector3(0.22, 0.65, 0.25),
      ]),
      color: new THREE.Color(amberHex),
      speed: 0.58,
      packetCount: 3,
      radius: 0.036,
      weight: 0.85,
    },
    {
      curve: new THREE.CatmullRomCurve3([
        new THREE.Vector3(qkvX + 0.98, -0.06, qkvZ + 0.06),
        new THREE.Vector3(ropePos.x, 0.30, ropePos.z),
        new THREE.Vector3(0.22, 0.16, 0.25),
      ]),
      color: new THREE.Color(cyanHex),
      speed: 0.54,
      packetCount: 3,
      radius: 0.034,
      weight: 0.82,
    },
    {
      curve: new THREE.CatmullRomCurve3([
        new THREE.Vector3(qkvX + 0.98, -1.24, qkvZ + 0.06),
        new THREE.Vector3(0.05, -1.10, 0.12),
        new THREE.Vector3(1.55, -0.88, 0.42),
      ]),
      color: new THREE.Color(cyanHex),
      speed: 0.48,
      packetCount: 3,
      radius: 0.032,
      weight: 0.72,
    },
  ]
  projPackets.setStreams(projStreams, true, isDark ? 0.28 : 0.22)
  group.add(projPackets.group)

  // 3) Model-Native 5×5 Chamfered Attention Score Wafer (positive X tilt faces viewer cleanly!)
  const stageCenter = new THREE.Vector3(1.72, -0.52, 0.22)
  const platGroup = new THREE.Group()
  platGroup.position.copy(stageCenter)
  platGroup.rotation.x = 0.62
  group.add(platGroup)

  const gridSize = 3.05
  const cellStep = gridSize / 5
  const plinthMat = createChamferedWaferMaterial({
    bodyColor: isDark ? 0x121824 : 0xe8e4da,
    rimColor: isDark ? 0x3b4963 : 0x9aa2b2,
    gridColor: isDark ? 0x263248 : 0xcfc9bc,
    gridDensity: [5, 5],
    opacity: 0.94,
    gridStrength: 0.48,
  })
  const basePlate = new THREE.Mesh(new RoundedBoxGeometry(gridSize + 0.24, 0.14, gridSize + 0.24, 1, 0.03), plinthMat)
  basePlate.position.y = -0.07
  platGroup.add(basePlate)

  const tileGeo = new RoundedBoxGeometry(cellStep * 0.84, 1.0, cellStep * 0.84, 1, 0.03)
  const tiles5x5: AttentionChamberRig['tiles5x5'] = []
  for (let r = 0; r < 5; r++) {
    for (let c = 0; c < 5; c++) {
      const m = createChamferedWaferMaterial({
        bodyColor: isDark ? 0x162538 : 0xdde5f0,
        rimColor: cyanHex,
        gridColor: isDark ? 0x3e6285 : 0xffffff,
        gridDensity: [2, 2],
        opacity: 0.92,
        gridStrength: 0.28,
      })
      const tile = new THREE.Mesh(tileGeo, m)
      tile.position.set((c - 2) * cellStep, 0.08, (r - 2) * cellStep)
      tile.scale.set(1, 0.12, 1)
      platGroup.add(tile)
      tiles5x5.push({ mesh: tile, mat: m, r, c })
    }
  }

  // Flush precision chamfered smoked-glass Causal Mask wafer with crisp 45° etched amber hatching
  const maskWallMat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    uniforms: {
      uMaskMode: { value: 0.0 },
      uOpacity: { value: 0.86 },
      uHatchCol: { value: new THREE.Color(amberHex) },
      uBgCol: { value: new THREE.Color(isDark ? 0x161c28 : 0xe5dfd2) },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }
    `,
    fragmentShader: /* glsl */ `
      uniform float uMaskMode;
      uniform float uOpacity;
      uniform vec3 uHatchCol;
      uniform vec3 uBgCol;
      varying vec2 vUv;
      void main() {
        float col = vUv.x * 5.0;
        float row = (1.0 - vUv.y) * 5.0;
        float masked = 0.0;
        if (uMaskMode < 0.5) {
          masked = step(floor(row) + 0.5, floor(col));
        } else if (uMaskMode > 1.5) {
          masked = max(step(floor(row) + 0.5, floor(col)), step(2.5, floor(row) - floor(col)));
        }
        float hatch = smoothstep(0.44, 0.56, abs(fract((vUv.x + vUv.y) * 14.0) - 0.5) * 2.0);
        float borderX = smoothstep(0.0, 0.04, fract(col)) * smoothstep(0.0, 0.04, 1.0 - fract(col));
        float borderY = smoothstep(0.0, 0.04, fract(row)) * smoothstep(0.0, 0.04, 1.0 - fract(row));
        float rim = 1.0 - borderX * borderY;
        vec3 rgb = mix(uBgCol, uHatchCol, hatch * 0.52 + rim * 0.45);
        float alpha = masked * (0.58 + hatch * 0.28 + rim * 0.24) * uOpacity;
        gl_FragColor = vec4(rgb, clamp(alpha, 0.0, 0.92));
      }
    `,
  })
  const maskWall = new THREE.Mesh(new THREE.PlaneGeometry(gridSize, gridSize), maskWallMat)
  maskWall.rotation.x = -Math.PI * 0.5
  maskWall.position.y = 0.24
  maskWall.renderOrder = 16
  platGroup.add(maskWall)

  // 5 Crisp Token Chips cleanly above the platform (generous spacing, ZERO ring/wafer overlap!)
  const railY = 1.18
  const railZ = 0.16
  const railSpan = 2.68
  const tokenLabelMats: THREE.MeshBasicMaterial[] = []
  const tokenAnchorMats: THREE.MeshBasicMaterial[] = []
  const anchorGeo = new THREE.BoxGeometry(0.14, 0.14, 0.14)
  PROMPT_TOKENS.forEach((tok, i) => {
    const tx = stageCenter.x - railSpan * 0.5 + (i / 4) * railSpan
    const isDef = i === 4
    const am = new THREE.MeshBasicMaterial({ color: isDef ? amberHex : cyanHex, transparent: true, opacity: 0.95, toneMapped: false })
    const node = new THREE.Mesh(anchorGeo, am)
    node.position.set(tx, railY, railZ)
    node.renderOrder = 16
    group.add(node)
    tokenAnchorMats.push(am)

    const lm = new THREE.MeshBasicMaterial({
      map: makeTokBadgeTex(tok.text, isDark, isDef),
      transparent: true,
      opacity: 0.98,
      depthWrite: false,
      side: THREE.DoubleSide,
      toneMapped: false,
    })
    const lbl = new THREE.Mesh(new THREE.PlaneGeometry(0.62, 0.215), lm)
    lbl.position.set(tx, railY - 0.22, railZ + 0.16)
    lbl.renderOrder = 18
    group.add(lbl)
    tokenLabelMats.push(lm)
  })

  const packets = new OpticalPacketSystem(160, isDark)
  group.add(packets.group)
  group.visible = false

  return {
    group,
    qkvMats,
    qkvLabelMats,
    ropeRing,
    ropeMat,
    projPackets,
    tokenLabelMats,
    tokenAnchorMats,
    plinthMat,
    tiles5x5,
    maskWallMat,
    maskWall,
    packets,
    lastArcKey: '',
    curMaskOp: 0.58,
    update(t, op, queryIdx, maskMode, headId, isDarkNow, camera) {
      group.visible = op > 0.01
      if (!group.visible) return
      const s = THREE.MathUtils.lerp(0.86, 1.0, THREE.MathUtils.smoothstep(op, 0, 1))
      group.scale.setScalar(s)

      ropeRing.rotation.z = t * 0.36
      ropeMat.uniforms.uOpacity.value = 0.90 * op
      qkvMats.forEach(m => { m.uniforms.uOpacity.value = 0.96 * op })
      qkvLabelMats.forEach(m => { m.opacity = 0.96 * op })
      plinthMat.uniforms.uOpacity.value = 0.94 * op
      tokenAnchorMats.forEach(m => { m.opacity = 0.95 * op })
      tokenLabelMats.forEach(m => { m.opacity = 0.98 * op })
      void camera

      const targetMaskOp = maskMode === 'bidirectional' ? 0.0 : 0.58
      this.curMaskOp += (targetMaskOp - this.curMaskOp) * 0.14
      maskWallMat.uniforms.uMaskMode.value = maskMode === 'causal' ? 0 : maskMode === 'bidirectional' ? 1 : 2
      maskWallMat.uniforms.uOpacity.value = this.curMaskOp * op
      maskWall.visible = this.curMaskOp * op > 0.02
      maskWall.position.y = 0.24 + (1 - this.curMaskOp / 0.58) * 0.32

      const qClamped = Math.min(4, Math.max(0, queryIdx))
      tiles5x5.forEach(tl => {
        const rowP = computeAct4RowPercents(tl.r, maskMode, headId)
        const wt = rowP.weights[tl.c]
        const isAct = tl.r === qClamped
        const hTile = wt === null ? 0.04 : 0.08 + wt * 0.56
        tl.mesh.scale.set(1, hTile, 1)
        tl.mesh.position.y = hTile * 0.5
        if (wt === null) {
          tl.mat.uniforms.uOpacity.value = 0.24 * op
          tl.mat.uniforms.uBodyColor.value.setHex(isDarkNow ? 0x151923 : 0xdad5ca)
          tl.mat.uniforms.uRimColor.value.setHex(isDarkNow ? 0x3b4455 : 0x9ca3af)
          tl.mat.uniforms.uHighlight.value = 0
        } else {
          tl.mat.uniforms.uOpacity.value = (isAct ? 0.96 : 0.72 + wt * 0.24) * op
          const hot = isAct && wt > 0.22
          const mid = wt > 0.25
          tl.mat.uniforms.uBodyColor.value.setHex(
            hot ? (isDarkNow ? 0x5c3608 : 0xf59e0b) : mid ? (isDarkNow ? 0x581c30 : 0xbe123c) : (isDarkNow ? 0x143347 : 0x0e7490),
          )
          tl.mat.uniforms.uRimColor.value.setHex(
            hot ? (isDarkNow ? 0xf5a623 : 0xb45309) : mid ? (isDarkNow ? 0xfb7185 : 0x9f1239) : (isDarkNow ? 0x38d3e8 : 0x06b6d4),
          )
          tl.mat.uniforms.uHighlight.value = isAct ? 0.30 + wt * 0.48 : wt * 0.16
        }
      })

      const key = `${qClamped}|${maskMode}|${headId}|${isDarkNow}`
      if (this.lastArcKey !== key) {
        this.lastArcKey = key
        const row = computeAct4RowPercents(qClamped, maskMode, headId)
        const streams: StreamDef[] = []
        const xQ = stageCenter.x - railSpan * 0.5 + (qClamped / 4) * railSpan
        for (let k = 0; k < 5; k++) {
          const wt = row.weights[k]
          if (wt === null) continue
          const xK = stageCenter.x - railSpan * 0.5 + (k / 4) * railSpan
          const hArc = 0.52 + Math.abs(qClamped - k) * 0.32
          const curve = new THREE.CatmullRomCurve3([
            new THREE.Vector3(xQ, railY + 0.08, railZ),
            new THREE.Vector3((xQ + xK) * 0.5, railY + hArc, railZ + 0.32),
            new THREE.Vector3(xK, railY + 0.08, railZ),
          ])
          const col = wt > 0.25
            ? new THREE.Color(0xf5a623).lerp(new THREE.Color(0x38d3e8), 0.35)
            : new THREE.Color(isDarkNow ? 0x38d3e8 : 0x0b7285)
          streams.push({
            curve,
            color: col,
            speed: 0.48 + wt * 0.40,
            packetCount: Math.max(3, Math.round(3 + wt * 5)),
            radius: 0.036 + wt * 0.056,
            weight: Math.max(0.28, wt),
          })
        }
        packets.setStreams(streams, true, isDarkNow ? 0.46 : 0.38)
        tokenAnchorMats.forEach((m, i) => {
          m.color.setHex(i === qClamped ? (isDarkNow ? 0xf5a623 : 0xb45309) : (isDarkNow ? 0x38d3e8 : 0x0b7285))
        })
      }

      projPackets.update(t, op)
      packets.update(t, op)
    },
    dispose() {
      projPackets.dispose()
      packets.dispose()
      qkvLabelMats.forEach(m => m.map?.dispose())
      tokenLabelMats.forEach(m => m.map?.dispose())
    },
  }
}

/* =========================================================================
 * 6. CHAPTER 06 — 3× Widening Prism Stream + Amber SiLU Gate + Sparse MoE Bays
 * ========================================================================= */
export interface MLPAndCascadeRig {
  group: THREE.Group
  denseGroup: THREE.Group
  moeGroup: THREE.Group
  siluMat: THREE.ShaderMaterial
  densePackets: OpticalPacketSystem
  moePackets: OpticalPacketSystem
  expertMats: THREE.ShaderMaterial[]
  update: (t: number, op: number, isMoe: boolean, moeTokIdx: number, isDark: boolean) => void
  dispose: () => void
}

export function buildMLPAndCascadeRig(reg: ShowcaseResources, ffnBox: THREE.Box3, isDark: boolean): MLPAndCascadeRig {
  const group = new THREE.Group()
  const c = ffnBox.getCenter(new THREE.Vector3())
  const sz = ffnBox.getSize(new THREE.Vector3())
  group.position.set(c.x, c.y, ffnBox.max.z + 3.2)

  const denseGroup = new THREE.Group()
  const moeGroup = new THREE.Group()
  group.add(denseGroup, moeGroup)

  const halfW = Math.max(16, sz.x * 0.55)
  const halfH = Math.max(10, sz.y * 0.48)

  const siluMat = reg.trackMat(
    new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      uniforms: {
        uTime: { value: 0 },
        uOpacity: { value: 0 },
        uAmber: { value: new THREE.Color(isDark ? 0xf5a623 : 0xb45309) },
        uHot: { value: new THREE.Color(0xfff4cc) },
      },
      vertexShader: /* glsl */ `
        varying vec2 vUv;
        void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }
      `,
      fragmentShader: /* glsl */ `
        uniform float uTime;
        uniform float uOpacity;
        uniform vec3 uAmber;
        uniform vec3 uHot;
        varying vec2 vUv;
        void main() {
          float barIdx = floor(vUv.x * 24.0);
          float isLit = step(0.45, fract(sin(barIdx * 12.9898 + floor(uTime * 1.4)) * 43758.5));
          float barMask = smoothstep(0.15, 0.25, fract(vUv.x * 24.0)) * smoothstep(0.85, 0.75, fract(vUv.x * 24.0));
          float vert = smoothstep(0.0, 0.2, vUv.y) * smoothstep(1.0, 0.8, vUv.y);
          vec3 col = mix(uAmber * 0.48, uHot, isLit);
          gl_FragColor = vec4(col, (0.34 + isLit * 0.66) * barMask * vert * uOpacity);
        }
      `,
    }),
  )
  const siluPlane = new THREE.Mesh(reg.trackGeo(new THREE.PlaneGeometry(halfW * 2.15, 4.4)), siluMat)
  siluPlane.renderOrder = 15
  denseGroup.add(siluPlane)

  const densePackets = new OpticalPacketSystem(180, isDark)
  const fStreams: StreamDef[] = []
  for (let i = 0; i < 8; i++) {
    const f = (i - 3.5) / 3.5
    const narrowX = f * (halfW * 0.33)
    const wideX = f * halfW
    fStreams.push({
      curve: new THREE.CatmullRomCurve3([
        new THREE.Vector3(narrowX, halfH, 0.6),
        new THREE.Vector3(wideX, 2.2, 1.4),
        new THREE.Vector3(wideX, -2.2, 1.4),
        new THREE.Vector3(narrowX, -halfH, 0.6),
      ]),
      color: new THREE.Color(i % 2 === 0 ? (isDark ? 0x38d3e8 : 0x0b7285) : (isDark ? 0xf5a623 : 0xb45309)),
      speed: 0.56 + (i % 3) * 0.08,
      packetCount: 5,
      radius: 0.52,
      weight: 0.92,
    })
  }
  densePackets.setStreams(fStreams, true, isDark ? 0.42 : 0.32)
  denseGroup.add(densePackets.group)

  const expertMats: THREE.ShaderMaterial[] = []
  const expGeo = reg.trackGeo(new RoundedBoxGeometry(4.4, 9.6, 2.2, 1, 0.20))
  for (let e = 0; e < 8; e++) {
    const mat = createChamferedWaferMaterial({
      bodyColor: isDark ? 0x1e2638 : 0xded9cf,
      rimColor: isDark ? 0x5b9aff : 0x64748b,
      gridColor: isDark ? 0x3b4d6e : 0xb5bec9,
      gridDensity: [4, 8],
      opacity: 0.42,
      depthWrite: false,
    })
    const slab = new THREE.Mesh(expGeo, mat)
    slab.position.set((e - 3.5) * 5.6, -2.5, 0)
    moeGroup.add(slab)
    expertMats.push(mat)
  }
  const routerGate = new THREE.Mesh(
    reg.trackGeo(new RoundedBoxGeometry(8.4, 2.2, 2.2, 1, 0.20)),
    createChamferedWaferMaterial({
      bodyColor: isDark ? 0x5c1a30 : 0xbe123c,
      rimColor: isDark ? 0xfb7185 : 0x9f1239,
      gridColor: isDark ? 0xfda4af : 0xfce7ec,
      gridDensity: [6, 2],
      opacity: 0.96,
    }),
  )
  routerGate.position.set(0, 7.6, 0.4)
  moeGroup.add(routerGate)
  moeGroup.position.set(0, -1.2, 11.5)

  const moePackets = new OpticalPacketSystem(96, isDark)
  moeGroup.add(moePackets.group)
  let lastMoeKey = -1

  group.visible = false
  return {
    group,
    denseGroup,
    moeGroup,
    siluMat,
    densePackets,
    moePackets,
    expertMats,
    update(t, op, isMoe, moeTokIdx, isDarkNow) {
      group.visible = op > 0.01
      if (!group.visible) return
      denseGroup.visible = !isMoe
      moeGroup.visible = isMoe
      if (!isMoe) {
        siluMat.uniforms.uTime.value = t
        siluMat.uniforms.uOpacity.value = op * 0.94
        densePackets.update(t, op)
      } else {
        const pairA = (moeTokIdx * 2 + 1) % 8
        const pairB = (moeTokIdx * 2 + 4) % 8
        expertMats.forEach((m, i) => {
          const active = i === pairA || i === pairB
          m.uniforms.uOpacity.value = (active ? 0.96 : 0.34) * op
          m.uniforms.uBodyColor.value.setHex(active ? (isDarkNow ? 0x5c1a30 : 0xbe123c) : (isDarkNow ? 0x1b2333 : 0xdad5ca))
          m.uniforms.uRimColor.value.setHex(active ? (isDarkNow ? 0xfb7185 : 0x9f1239) : (isDarkNow ? 0x475569 : 0x94a3b8))
          m.uniforms.uHighlight.value = active ? 0.38 + 0.25 * Math.sin(t * 3.0) : 0
        })
        if (lastMoeKey !== moeTokIdx) {
          lastMoeKey = moeTokIdx
          const mStreams: StreamDef[] = [pairA, pairB].map(ei => ({
            curve: new THREE.CatmullRomCurve3([
              new THREE.Vector3(0, 6.6, 0.8),
              new THREE.Vector3((ei - 3.5) * 2.8, 4.0, 1.4),
              new THREE.Vector3((ei - 3.5) * 5.6, 2.2, 0.4),
            ]),
            color: new THREE.Color(isDarkNow ? 0xfb7185 : 0xbe123c),
            speed: 0.68,
            packetCount: 5,
            radius: 0.56,
            weight: 1,
          }))
          moePackets.setStreams(mStreams, true, 0.55)
        }
        moePackets.update(t, op)
      }
    },
    dispose() {
      densePackets.dispose()
      moePackets.dispose()
    },
  }
}

/* =========================================================================
 * 7. CHAPTER 07 — Model-Native Tilted Output Head Plinth +
 *    Sharp Chamfered Rectangular Tensor Monoliths + 900 Crisp Micro-Bars
 *    ZERO jelly cylinders! ZERO circular glow pads! ZERO blurry space stars!
 * ========================================================================= */
export interface LogitSkylineRig {
  group: THREE.Group
  plinthPivot: THREE.Group
  plinthMat: THREE.ShaderMaterial
  cols: THREE.Mesh[]
  colMats: THREE.ShaderMaterial[]
  badges: Array<{ mesh: THREE.Mesh; mat: THREE.MeshBasicMaterial; canvas: HTMLCanvasElement; tex: THREE.CanvasTexture }>
  microBars: THREE.InstancedMesh
  microMat: THREE.MeshBasicMaterial
  waferOrb: THREE.Mesh
  waferOrbMat: THREE.MeshBasicMaterial
  lastTemp: number
  curHeights: number[]
  lastPulse: number
  orbStart: number
  update: (t: number, op: number, extrude: number, temp: number, loopPulse: number, camera: THREE.Camera, isDark: boolean) => void
  dispose: () => void
}

function paintHairlineBadge(canvas: HTMLCanvasElement, token: string, pct: number, isTop: boolean, isDark: boolean) {
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  ctx.clearRect(0, 0, canvas.width, canvas.height)
  const accent = isTop ? (isDark ? '#FB7185' : '#BE123C') : (isDark ? '#5B9AFF' : '#1D5BD6')
  ctx.fillStyle = isDark ? 'rgba(13, 17, 25, 0.90)' : 'rgba(255, 255, 255, 0.94)'
  ctx.fillRect(10, 8, canvas.width - 20, canvas.height - 24)
  ctx.fillStyle = accent
  ctx.fillRect(10, canvas.height - 16, canvas.width - 20, 4)
  // Tiny downward center tick
  ctx.fillRect(canvas.width / 2 - 2, canvas.height - 12, 4, 10)
  ctx.font = `700 42px ${MONO}`
  ctx.fillStyle = isDark ? '#F0F2F5' : '#14161A'
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.fillText(`${token} · ${pct.toFixed(1)}%`, canvas.width / 2, (canvas.height - 16) / 2 + 6)
}

export function buildLogitSkylineRig(isDark: boolean): LogitSkylineRig {
  const group = new THREE.Group()
  const plinthPivot = new THREE.Group()
  group.add(plinthPivot)

  // Tilted real Output Head architectural optical plinth!
  const plinthMat = createChamferedWaferMaterial({
    bodyColor: isDark ? 0x101726 : 0xe6e1d5,
    rimColor: isDark ? 0x5b9aff : 0x1d5bd6,
    gridColor: isDark ? 0x263654 : 0xc3c9d6,
    gridDensity: [24, 12],
    opacity: 0.96,
    gridStrength: 0.44,
  })
  const plinth = new THREE.Mesh(new RoundedBoxGeometry(8.8, 0.22, 5.2, 1, 0.04), plinthMat)
  plinth.position.set(0.35, -0.11, -1.6)
  plinthPivot.add(plinth)

  // 5 Sharp Chamfered Rectangular Tensor Monoliths (ZERO rounded jelly cylinders!)
  const colGeo = new RoundedBoxGeometry(1, 1, 1, 1, 0.038)
  const preds = computeSoftmaxLogits(1.0)
  const cols: THREE.Mesh[] = []
  const colMats: THREE.ShaderMaterial[] = []
  const badges: LogitSkylineRig['badges'] = []

  preds.forEach((p, i) => {
    const isTop = i === 0
    const bodyHex = isTop
      ? (isDark ? 0x611c33 : 0xbe123c)
      : (p.role === 'act'
          ? (isDark ? 0x0f5060 : 0x0e7490)
          : p.role === 'agg'
            ? (isDark ? 0x5c3608 : 0xb45309)
            : p.role === 'weight'
              ? (isDark ? 0x1d438a : 0x1d5bd6)
              : (isDark ? 0x3b4961 : 0x5b6c84))
    const rimHex = isTop
      ? (isDark ? 0xfb7185 : 0x9f1239)
      : (p.role === 'act'
          ? (isDark ? 0x38d3e8 : 0x06b6d4)
          : p.role === 'agg'
            ? (isDark ? 0xf5a623 : 0xd97706)
            : p.role === 'weight'
              ? (isDark ? 0x5b9aff : 0x3b82f6)
              : (isDark ? 0x7c8ea8 : 0x475569))
    const mat = createChamferedWaferMaterial({
      bodyColor: bodyHex,
      rimColor: rimHex,
      gridColor: isDark ? 0xdbeafe : 0xffffff,
      gridDensity: isTop ? [4, 10] : [4, 4],
      opacity: 0.96,
      gridStrength: 0.30,
    })
    mat.uniforms.uTickLines.value = 1.0
    const mesh = new THREE.Mesh(colGeo, mat)
    plinthPivot.add(mesh)
    cols.push(mesh)
    colMats.push(mat)

    const canvas = document.createElement('canvas')
    canvas.width = 460; canvas.height = 104
    paintHairlineBadge(canvas, p.token, p.pct, isTop, isDark)
    const tex = new THREE.CanvasTexture(canvas)
    tex.colorSpace = THREE.SRGBColorSpace
    const bMat = new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: 0, side: THREE.DoubleSide, depthWrite: false, depthTest: false, toneMapped: false })
    const bMesh = new THREE.Mesh(new THREE.PlaneGeometry(isTop ? 1.92 : 1.24, isTop ? 0.43 : 0.28), bMat)
    bMesh.renderOrder = 18
    plinthPivot.add(bMesh)
    badges.push({ mesh: bMesh, mat: bMat, canvas, tex })
  })

  // 900 Ultra-Slim Crisp Rectangular Chamfered Micro-Bars across rear of plinth (ZERO blurry space stars!)
  const hCount = 900
  const microMat = new THREE.MeshBasicMaterial({
    color: isDark ? 0x344a72 : 0x9aa4b4,
    transparent: true,
    opacity: 0.42,
    depthWrite: false,
  })
  const microBars = new THREE.InstancedMesh(new THREE.BoxGeometry(0.055, 1, 0.055), microMat, hCount)
  const dummy = new THREE.Object3D()
  for (let i = 0; i < hCount; i++) {
    const col = i % 60
    const row = Math.floor(i / 60)
    const x = 0.35 + (col - 29.5) * 0.138
    const z = -1.2 - row * 0.18
    const h = (0.04 + Math.abs(Math.sin(i * 1.91 + row * 0.7)) * 0.34) * Math.exp(-row * 0.085)
    dummy.position.set(x, h * 0.5, z)
    dummy.scale.set(1, h, 1)
    dummy.updateMatrix()
    microBars.setMatrixAt(i, dummy.matrix)
  }
  microBars.instanceMatrix.needsUpdate = true
  plinthPivot.add(microBars)

  // Crisp rectangular winning token wafer launched upward on "Run Next-Word Loop ▶"
  const waferOrbMat = new THREE.MeshBasicMaterial({ color: isDark ? 0xfb7185 : 0xbe123c, transparent: true, opacity: 0, toneMapped: false })
  const waferOrb = new THREE.Mesh(new THREE.BoxGeometry(0.68, 0.18, 0.32), waferOrbMat)
  waferOrb.visible = false
  plinthPivot.add(waferOrb)

  group.visible = false
  return {
    group,
    plinthPivot,
    plinthMat,
    cols,
    colMats,
    badges,
    microBars,
    microMat,
    waferOrb,
    waferOrbMat,
    lastTemp: -1,
    curHeights: [3.2, 0.6, 0.4, 0.35, 0.3],
    lastPulse: 0,
    orbStart: -10,
    update(t, op, extrude, temp, loopPulse, camera, isDarkNow) {
      group.visible = op > 0.01
      if (!group.visible) return
      const livePreds = computeSoftmaxLogits(temp)
      const xs = [-2.55, -0.9, 0.5, 1.9, 3.3]
      const repaint = Math.abs(this.lastTemp - temp) > 0.005
      const ext = THREE.MathUtils.clamp(extrude, 0.02, 1.0)

      // Smoothly tilt Output Head slab from upright into horizontal optical plinth!
      const tilt = THREE.MathUtils.lerp(0.62, 0.0, THREE.MathUtils.smoothstep(ext, 0.0, 0.85))
      plinthPivot.rotation.x = tilt
      plinthMat.uniforms.uOpacity.value = op * 0.96

      livePreds.forEach((p, i) => {
        const isTop = i === 0
        const targetH = Math.max(0.22, p.prob * 4.45)
        this.curHeights[i] += (targetH - this.curHeights[i]) * 0.16
        const h = Math.max(0.06, this.curHeights[i] * ext)
        const w = isTop ? 0.96 : 0.66
        const d = isTop ? 0.72 : 0.56
        cols[i].scale.set(w, h, d)
        cols[i].position.set(xs[i], h * 0.5, isTop ? 0.25 : 0.0)
        colMats[i].uniforms.uOpacity.value = op * 0.96
        colMats[i].uniforms.uHighlight.value = isTop ? 0.24 + 0.18 * Math.sin(t * 2.2) : 0.04
        const badgeLift = isTop ? 0.36 : (i % 2 === 0 && h < 0.7 ? 0.48 : 0.28)
        badges[i].mesh.position.set(xs[i], h + badgeLift, isTop ? 0.25 : 0.0)
        badges[i].mesh.quaternion.copy(camera.quaternion)
        badges[i].mat.opacity = op * 0.98 * THREE.MathUtils.smoothstep(ext, 0.24, 0.75)
        if (repaint) {
          paintHairlineBadge(badges[i].canvas, p.token, p.pct, isTop, isDarkNow)
          badges[i].tex.needsUpdate = true
        }
      })
      microMat.opacity = op * (isDarkNow ? 0.44 : 0.30)

      if (loopPulse !== this.lastPulse) {
        this.lastPulse = loopPulse
        this.orbStart = t
      }
      const orbAge = t - this.orbStart
      if (orbAge >= 0 && orbAge < 0.62) {
        waferOrb.visible = true
        const frac = orbAge / 0.62
        waferOrb.position.set(xs[0], this.curHeights[0] * ext + frac * 4.0, 0.25)
        waferOrbMat.opacity = op * (1 - frac)
      } else {
        waferOrb.visible = false
      }
      this.lastTemp = temp
    },
    dispose() {
      badges.forEach(b => b.tex.dispose())
    },
  }
}
