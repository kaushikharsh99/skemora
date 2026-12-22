import * as THREE from 'three'
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js'
import { TENSOR_ROLES } from '../../styles/tokens'
import {
  ATTENTION_HEAD_PROFILES,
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
 * 1. CHAPTER 01 — Large Crisp 3D Frosted-Glass Code-Dissolve Slab + Amber Laser Bar + 260 Shards
 * ========================================================================= */
export interface CodeDissolveRig {
  group: THREE.Group
  shaderMat: THREE.ShaderMaterial
  laserBar: THREE.Mesh
  laserBarMat: THREE.MeshBasicMaterial
  laserHalo: THREE.Mesh
  laserHaloMat: THREE.MeshBasicMaterial
  particles: THREE.InstancedMesh
  partMat: THREE.MeshBasicMaterial
  backpropWave: THREE.Mesh
  backpropMat: THREE.MeshBasicMaterial
  morphMesh: THREE.Mesh
  morphCanvas: HTMLCanvasElement
  morphTex: THREE.CanvasTexture
  morphMat: THREE.MeshBasicMaterial
  lastMorphStep: number
  slabH: number
  slabW: number
  update: (t: number, op: number, isLearned: boolean, bpCycle: number, isDark: boolean) => void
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
  ctx.roundRect(6, 6, w - 12, h - 12, 24)
  ctx.fill()
  ctx.strokeStyle = stepIdx >= 3 ? (isDark ? '#38D3E8' : '#0B7285') : (isDark ? '#FB7185' : '#BE123C')
  ctx.lineWidth = 6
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

export function buildCodeDissolveRig(reg: ShowcaseResources, anchor: THREE.Vector3, spireHeight: number, isDark: boolean): CodeDissolveRig {
  const group = new THREE.Group()
  group.position.copy(anchor)
  const slabW = 70
  const slabH = 46.7

  const codeTex = makeCanvasTex(reg, 1536, 1024, (ctx, cw, ch) => {
    ctx.fillStyle = isDark ? 'rgba(12, 16, 24, 0.94)' : 'rgba(255, 255, 255, 0.97)'
    ctx.beginPath()
    ctx.roundRect(14, 14, cw - 28, ch - 28, 36)
    ctx.fill()
    ctx.strokeStyle = isDark ? 'rgba(245, 166, 35, 0.85)' : 'rgba(180, 83, 9, 0.78)'
    ctx.lineWidth = 8
    ctx.stroke()

    ctx.fillStyle = isDark ? 'rgba(245, 166, 35, 0.14)' : 'rgba(180, 83, 9, 0.08)'
    ctx.fillRect(20, 20, cw - 40, 104)

    ctx.font = `700 40px ${MONO}`
    ctx.fillStyle = isDark ? '#F5A623' : '#B45309'
    ctx.fillText('ZERO IF / ELSE RULES INSIDE', 68, 86)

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
      let x = 68
      const y = 216 + ri * 98
      for (const [piece, col] of segs) {
        ctx.fillStyle = col
        ctx.fillText(piece, x, y)
        x += ctx.measureText(piece).width
      }
    })
    ctx.font = `700 40px ${SANS}`
    ctx.fillStyle = isDark ? '#5B9AFF' : '#1D5BD6'
    ctx.fillText('Dissolves into 596.05M learned weights  →', 68, ch - 68)
  })

  const shaderMat = reg.trackMat(
    new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      uniforms: {
        uCodeTex: { value: codeTex },
        uScanY: { value: 0.6 },
        uChapterOpacity: { value: 0 },
      },
      vertexShader: /* glsl */ `
        varying vec2 vUv;
        void main() {
          vUv = uv;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: /* glsl */ `
        uniform sampler2D uCodeTex;
        uniform float uScanY;
        uniform float uChapterOpacity;
        varying vec2 vUv;
        float hash(vec2 p) {
          return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
        }
        void main() {
          vec4 tex = texture2D(uCodeTex, vUv);
          float band = exp(-pow((vUv.y - uScanY) * 24.0, 2.0));
          float n = (hash(floor(vUv * vec2(84.0, 56.0))) - 0.5) * 0.09;
          float dissolve = smoothstep(uScanY - 0.09 + n, uScanY + 0.02 + n, vUv.y);
          vec3 col = mix(tex.rgb, vec3(0.96, 0.68, 0.16), clamp(band * 1.45, 0.0, 1.0));
          float alpha = (tex.a * dissolve + band * 0.88) * uChapterOpacity;
          gl_FragColor = vec4(col, clamp(alpha, 0.0, 1.0));
        }
      `,
    }),
  )
  const cardPivot = new THREE.Group()
  cardPivot.rotation.set(0.02, 0.24, 0)
  group.add(cardPivot)

  const cardMesh = new THREE.Mesh(reg.trackGeo(new THREE.PlaneGeometry(slabW, slabH)), shaderMat)
  cardMesh.renderOrder = 16
  cardPivot.add(cardMesh)

  // Real 3D volumetric Tungsten Amber laser cylinder bar sweeping across code slab!
  const laserBarMat = reg.trackMat(
    new THREE.MeshBasicMaterial({
      color: isDark ? 0xffe49e : 0xd97706,
      transparent: true,
      opacity: 0,
      blending: isDark ? THREE.AdditiveBlending : THREE.NormalBlending,
      depthWrite: false,
      toneMapped: false,
    }),
  )
  const laserBar = new THREE.Mesh(reg.trackGeo(new THREE.CylinderGeometry(0.55, 0.55, slabW * 1.03, 14)), laserBarMat)
  laserBar.rotation.z = Math.PI * 0.5
  laserBar.position.set(0, 0, 0.8)
  laserBar.renderOrder = 17
  cardPivot.add(laserBar)

  const laserHaloMat = reg.trackMat(
    new THREE.MeshBasicMaterial({
      color: isDark ? 0xf5a623 : 0xb45309,
      transparent: true,
      opacity: 0,
      blending: isDark ? THREE.AdditiveBlending : THREE.NormalBlending,
      depthWrite: false,
      toneMapped: false,
    }),
  )
  const laserHalo = new THREE.Mesh(reg.trackGeo(new THREE.CylinderGeometry(1.85, 1.85, slabW * 1.05, 14)), laserHaloMat)
  laserHalo.rotation.z = Math.PI * 0.5
  laserHalo.position.set(0, 0, 0.8)
  laserHalo.renderOrder = 16
  cardPivot.add(laserHalo)

  // 260 GPU-instanced Cobalt + Cyan micro-shards curving along cubic Bezier ribbons into the spire!
  const partCount = 260
  const partMat = reg.trackMat(
    new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0,
      blending: isDark ? THREE.AdditiveBlending : THREE.NormalBlending,
      depthWrite: false,
      toneMapped: false,
    }),
  )
  const particles = new THREE.InstancedMesh(reg.trackGeo(new THREE.BoxGeometry(1.3, 1.3, 1.3)), partMat, partCount)
  particles.instanceMatrix.setUsage(THREE.DynamicDrawUsage)
  particles.frustumCulled = false
  particles.renderOrder = 15
  const cWeight = new THREE.Color(TENSOR_ROLES.weight.color[isDark ? 'dark' : 'light'])
  const cAct = new THREE.Color(TENSOR_ROLES.act.color[isDark ? 'dark' : 'light'])
  for (let i = 0; i < partCount; i++) {
    particles.setColorAt(i, i % 3 === 0 ? cAct : cWeight)
  }
  if (particles.instanceColor) particles.instanceColor.needsUpdate = true
  group.add(particles)

  // Backward Error Wave climbing UP the spire on "How It Learned"
  const backpropMat = reg.trackMat(
    new THREE.MeshBasicMaterial({
      color: isDark ? '#FB7185' : '#BE123C',
      transparent: true,
      opacity: 0,
      side: THREE.DoubleSide,
      blending: isDark ? THREE.AdditiveBlending : THREE.NormalBlending,
      depthWrite: false,
      toneMapped: false,
    }),
  )
  const backpropWave = new THREE.Mesh(reg.trackGeo(new THREE.PlaneGeometry(132, 6.4)), backpropMat)
  backpropWave.position.set(48, 0, -6)
  backpropWave.renderOrder = 14
  group.add(backpropWave)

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

  const dummy = new THREE.Object3D()
  const p0 = new THREE.Vector3()
  const p1 = new THREE.Vector3()
  const p2 = new THREE.Vector3()
  const p3 = new THREE.Vector3()
  const tmp = new THREE.Vector3()
  const curve = new THREE.CubicBezierCurve3(p0, p1, p2, p3)
  const seeds = Array.from({ length: partCount }, (_, i) => ({
    u: (i * 0.6180339) % 1,
    phase: i / partCount,
    dy: ((i * 7) % 23 - 11) * 4.2,
    dz: ((i * 11) % 9 - 4) * 2.4,
    spd: 0.42 + (i % 6) * 0.07,
  }))

  group.visible = false
  return {
    group,
    shaderMat,
    laserBar,
    laserBarMat,
    laserHalo,
    laserHaloMat,
    particles,
    partMat,
    backpropWave,
    backpropMat,
    morphMesh,
    morphCanvas,
    morphTex,
    morphMat,
    lastMorphStep: 0,
    slabW,
    slabH,
    update(t, op, isLearned, bpCycle, isDarkNow) {
      group.visible = op > 0.01
      if (!group.visible) return
      const scanY = 1.12 - ((t / 4.2) % 1) * 1.24
      const yWorld = (scanY - 0.5) * slabH
      const showLaser = !isLearned && scanY >= 0.0 && scanY <= 1.0
      shaderMat.uniforms.uScanY.value = scanY
      shaderMat.uniforms.uChapterOpacity.value = isLearned ? 0 : op
      cardMesh.visible = !isLearned

      laserBar.visible = showLaser
      laserHalo.visible = showLaser
      if (showLaser) {
        const edge = Math.min(scanY / 0.1, (1 - scanY) / 0.1, 1)
        laserBar.position.y = yWorld
        laserHalo.position.y = yWorld
        laserBarMat.opacity = op * 0.96 * edge
        laserHaloMat.opacity = op * (isDarkNow ? 0.34 : 0.22) * edge
      }

      particles.visible = !isLearned
      partMat.opacity = isLearned ? 0 : op * 0.95
      if (!isLearned) {
        for (let i = 0; i < partCount; i++) {
          const sd = seeds[i]
          const u = (sd.phase + t * sd.spd) % 1
          p0.set((sd.u - 0.5) * slabW * 0.90, yWorld, 1.0)
          p1.set(slabW * 0.38, yWorld + sd.dy * 0.25, 14 + sd.dz * 0.4)
          p2.set(slabW * 0.72, sd.dy * 0.72, -6 + sd.dz * 0.5)
          p3.set(48 + sd.u * 28, sd.dy, -14)
          curve.getPoint(u, tmp)
          dummy.position.copy(tmp)
          dummy.rotation.set(t + i, t * 0.8 + i, i * 0.3)
          const sc = Math.sin(u * Math.PI) * 1.5
          dummy.scale.setScalar(Math.max(0.01, sc))
          dummy.updateMatrix()
          particles.setMatrixAt(i, dummy.matrix)
        }
        particles.instanceMatrix.needsUpdate = true
      }

      backpropWave.visible = isLearned
      morphMesh.visible = isLearned
      if (isLearned) {
        backpropMat.opacity = op * 0.86 * Math.sin(bpCycle * Math.PI)
        backpropWave.position.y = -spireHeight * 0.46 + bpCycle * spireHeight * 0.92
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
 * 2. CHAPTER 02 — True 3D Beveled Matrix Wafer + Choreographed 3.2s Multiply→Sum Cycle + 16 3D BF16 Tiles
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
      ctx.roundRect(cx, ry, cw, ch, 26)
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
  ctx.roundRect(4, 4, w - 8, h - 8, 16)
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
  const waferMesh = new THREE.Mesh(new RoundedBoxGeometry(w, h, d, 2, 0.08), glassMat)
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

  // 6 floating 3D Cyan beveled INPUT chips above top bevel
  const chipGeo = new RoundedBoxGeometry(0.84, 0.42, 0.18, 2, 0.05)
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

  // Phase-A cell flare highlight quads & falling comet orbs for sequential multiply-and-add physics!
  const cellFlares: THREE.Mesh[] = []
  const cellFlareMats: THREE.MeshBasicMaterial[] = []
  const cometOrbs: THREE.Mesh[] = []
  const cometOrbMats: THREE.MeshBasicMaterial[] = []
  const flareGeo = new THREE.PlaneGeometry(0.95, 0.62)
  const orbGeo = new THREE.SphereGeometry(0.11, 14, 10)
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

  // Phase-B sweeping golden-cyan horizontal summation wave!
  const sumWaveMat = new THREE.MeshBasicMaterial({
    color: isDark ? 0xffe89e : 0x0b7285,
    transparent: true,
    opacity: 0,
    blending: isDark ? THREE.AdditiveBlending : THREE.NormalBlending,
    depthWrite: false,
    toneMapped: false,
  })
  const sumWave = new THREE.Mesh(new THREE.SphereGeometry(0.16, 16, 12), sumWaveMat)
  sumWave.scale.set(2.4, 0.85, 0.7)
  sumWave.renderOrder = 17
  waferGroup.add(sumWave)

  // Glowing 3D row1 sum glass cube to the right of r1
  const outX = w * 0.5 + 1.18
  const outGlassMat = createOpticalGlassMaterial(0x38d3e8, isDark ? 0x0b2a34 : 0xdbf3f6, 0.94)
  const outCube = new THREE.Mesh(new RoundedBoxGeometry(1.36, 0.84, 0.42, 2, 0.08), outGlassMat)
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
        radius: 0.030 + Math.min(0.026, Math.abs(prod) * 0.05),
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
      radius: 0.048,
      weight: 1,
    })
    packets.setStreams(streams, true, isDark ? 0.18 : 0.15)
  }
  rebuildStreams(dial)

  // 16 Physical 3D BF16 Glass Bit-Tiles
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
    update(t, op, dVal, showBits, px, py, isDarkNow, isMobile = false) {
      group.visible = op > 0.01
      if (!group.visible) return
      // Continuous subtle zoom-morph during entry/exit hand-off!
      const morphScale = THREE.MathUtils.lerp(0.62, 1.0, THREE.MathUtils.smoothstep(op, 0, 1))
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
        // 3.2-second choreographed multiply -> sum -> impact cycle!
        const cyc = ((t % 3.2) + 3.2) % 3.2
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
          cellFlareMats[ci].opacity = op * flare * 0.52
          cellFlareMats[ci].color.setHex(ci === DEMO_DIAL_COL ? (isDarkNow ? 0xf5a623 : 0xd97706) : orbCol)
        })

        // Phase B (1.8s - 2.6s): Horizontal summation wave sweeping left -> right into row1 sum!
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

        // Phase C (2.6s - 3.2s): Output cube impact bounce + Fresnel flash!
        let impact = 0
        if (cyc >= 2.6 && cyc <= 3.2) {
          impact = Math.sin(((cyc - 2.6) / 0.6) * Math.PI)
        }
        const cubeScale = 1 + impact * 0.13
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
 * 3. CHAPTER 03 — 3D Token Tiles + Amber Projection Tether + OpticalPacketSystem Beams + Extruding Pillars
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

        // Delicate glowing Tungsten Amber vertical projection tether from selected token up to Meaning Neighborhood!
        if (isSel) {
          streams.push({
            curve: new THREE.CatmullRomCurve3([
              new THREE.Vector3(tx, tileY + 1.5, zFront + 0.6),
              new THREE.Vector3(weBlk.x * 0.6 + tx * 0.4, tileY + 9.0, zFront + 0.2),
              new THREE.Vector3(weBlk.x, tileY + 14.5, zFront),
            ]),
            color: amber,
            speed: 0.42,
            packetCount: 4,
            radius: 0.30,
            weight: 0.72,
          })
        }

        // Lit blazing piano-key row strip spanning W_E face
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

        // Prominent glowing [1,024] Cyan/Amber activation pillars visibly extruding BELOW W_E!
        const pH = isSel ? 12.2 : 9.6
        const pOp = isSel ? 0.96 : 0.90
        const pilMat = createOpticalGlassMaterial(
          isSel ? (isDarkNow ? 0xf5a623 : 0xb45309) : (isDarkNow ? 0x38d3e8 : 0x0b7285),
          isSel ? (isDarkNow ? 0x5c3808 : 0xd97706) : (isDarkNow ? 0x0f5e70 : 0x0b7285),
          pOp,
          1.8,
        )
        this.fadeUniforms.push({ mat: pilMat, max: pOp })
        const pillar = new THREE.Mesh(reg.trackGeo(new RoundedBoxGeometry(2.05, 1.0, 1.6, 1, 0.2)), pilMat)
        pillar.scale.set(1, pH, 1)
        pillar.position.set(tx, botY - pH * 0.5 - 0.5, zFront - 0.1)
        pillar.renderOrder = 11
        group.add(pillar)
        this.dynamicObjs.push(pillar)
        this.pillarMeshes.push({ mesh: pillar, baseTop: botY - 0.5, baseH: pH, phase: i * 0.8 })

        // Vertical lookup beam straight down into W_E row + continuing down extruded pillar!
        streams.push({
          curve: new THREE.CatmullRomCurve3([
            new THREE.Vector3(tx, tileY - 1.4, zFront + 0.4),
            new THREE.Vector3(tx, (tileY + rowY) * 0.5, zFront + 0.25),
            new THREE.Vector3(tx, rowY, zFront + 0.1),
            new THREE.Vector3(tx, botY - pH - 0.4, zFront + 0.35),
          ]),
          color: isSel ? amber : cyan,
          speed: isSel ? 0.72 : 0.46 + i * 0.04,
          packetCount: isSel ? 7 : 5,
          radius: isSel ? 0.52 : 0.34,
          weight: isSel ? 1.0 : 0.62,
        })
      })

      packets.setStreams(streams, true, isDarkNow ? 0.38 : 0.32)
    },
    update(t, op, tokens, activeIdx, isDarkNow) {
      group.visible = op > 0.01
      if (!group.visible) return
      this.sync(tokens, activeIdx, isDarkNow)
      this.fadeMats.forEach(e => { e.mat.opacity = e.max * op })
      this.fadeUniforms.forEach(e => {
        e.mat.uniforms.uOpacity.value = e.max * op
        e.mat.uniforms.uPulse.value = 0.22 + 0.22 * Math.sin(t * 2.4)
      })
      const ext = THREE.MathUtils.smoothstep(op, 0.05, 0.85)
      this.pillarMeshes.forEach(pm => {
        const ripple = 1 + 0.08 * Math.sin(t * 2.8 + pm.phase)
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
 * 4. CHAPTER 04 — Real 3D Amber RMSNorm Torus + Spiky→Smooth Bars + Connected Bypass Conduit into '+'
 * ========================================================================= */
export interface RMSNorm3DRig {
  group: THREE.Group
  inMesh: THREE.InstancedMesh
  outMesh: THREE.InstancedMesh
  inMat: THREE.MeshStandardMaterial
  outMat: THREE.MeshStandardMaterial
  packets: OpticalPacketSystem
  torusMat: THREE.ShaderMaterial
  innerMat: THREE.ShaderMaterial
  discMat: THREE.MeshBasicMaterial
  bypassTubeMat: THREE.ShaderMaterial
  splitMat: THREE.ShaderMaterial
  plusMat: THREE.ShaderMaterial
  plusCrossMat: THREE.MeshBasicMaterial
  threadMat: THREE.MeshBasicMaterial
  update: (t: number, op: number, isDark: boolean) => void
  dispose: () => void
}

export function buildRMSNorm3DRig(isDark: boolean): RMSNorm3DRig {
  const group = new THREE.Group()
  const mergePos = new THREE.Vector3(0, -2.05, 0)
  const torusY = 0.22

  // Sleek horizontal 3D Incandescent Amber optical torus aperture
  const torusMat = createOpticalGlassMaterial(0xf5a623, isDark ? 0x3b2205 : 0xd97706, 0.94, 1.8)
  const torus = new THREE.Mesh(new THREE.TorusGeometry(1.62, 0.088, 24, 96), torusMat)
  torus.position.y = torusY
  torus.rotation.x = Math.PI * 0.44
  group.add(torus)

  const innerMat = createOpticalGlassMaterial(0xf5a623, isDark ? 0xf5a623 : 0xb45309, 0.72)
  const innerRing = new THREE.Mesh(new THREE.TorusGeometry(1.32, 0.024, 12, 84), innerMat)
  innerRing.position.y = torusY
  innerRing.rotation.x = Math.PI * 0.44
  group.add(innerRing)

  const discMat = new THREE.MeshBasicMaterial({
    color: isDark ? 0xf5a623 : 0xd97706,
    transparent: true,
    opacity: 0.14,
    side: THREE.DoubleSide,
    depthWrite: false,
  })
  const disc = new THREE.Mesh(new THREE.CircleGeometry(1.58, 64), discMat)
  disc.position.y = torusY
  disc.rotation.x = Math.PI * 0.44
  group.add(disc)

  // 12 Upper Spiky Animated Glass Pillars + 12 Lower Balanced Uniform Pillars
  const barGeo = new RoundedBoxGeometry(0.16, 1, 0.16, 1, 0.035)
  const inMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.2, metalness: 0.15, transparent: true, opacity: 0.94 })
  const outMat = new THREE.MeshStandardMaterial({
    color: isDark ? 0x38d3e8 : 0x0b7285,
    emissive: isDark ? 0x0d505e : 0x0b7285,
    emissiveIntensity: 0.42,
    roughness: 0.22,
    metalness: 0.12,
    transparent: true,
    opacity: 0.92,
  })
  const inMesh = new THREE.InstancedMesh(barGeo, inMat, 12)
  const outMesh = new THREE.InstancedMesh(barGeo, outMat, 12)
  group.add(inMesh, outMesh)

  // Exact endpoint-anchored Residual Bypass Conduit terminating DEAD CENTER inside '+' merge node!
  const bypassStart = new THREE.Vector3(0.45, 2.15, 0)
  const bypassCurve = new THREE.CatmullRomCurve3([
    bypassStart.clone(),
    new THREE.Vector3(2.35, 1.85, 0.15),
    new THREE.Vector3(2.65, 0.00, 0.20),
    new THREE.Vector3(2.35, -1.65, 0.15),
    mergePos.clone(),
  ])
  const bypassTubeMat = createOpticalGlassMaterial(0x38d3e8, isDark ? 0x0a303b : 0x0b7285, 0.50, 2.0)
  const bypassTube = new THREE.Mesh(new THREE.TubeGeometry(bypassCurve, 64, 0.095, 16, false), bypassTubeMat)
  group.add(bypassTube)

  // Clean glowing split-tap sphere node at top of bypass rail
  const splitMat = createOpticalGlassMaterial(0x38d3e8, isDark ? 0x165363 : 0x0b7285, 0.96)
  const splitCap = new THREE.Mesh(new THREE.SphereGeometry(0.14, 16, 12), splitMat)
  splitCap.position.copy(bypassStart)
  group.add(splitCap)

  // 12 slender glowing optical threads curving from bottom of lower balanced bars directly into mergePos!
  const threadMat = new THREE.MeshBasicMaterial({
    color: isDark ? 0x38d3e8 : 0x0b7285,
    transparent: true,
    opacity: 0.34,
    depthWrite: false,
  })
  for (let i = 0; i < 12; i++) {
    const ang = (i / 12) * Math.PI * 2
    const x = Math.cos(ang) * 0.84
    const z = Math.sin(ang) * 0.46
    const tCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(x, torusY - 1.12, z),
      new THREE.Vector3(x * 0.5, -1.58, z * 0.45),
      mergePos.clone(),
    ])
    group.add(new THREE.Mesh(new THREE.TubeGeometry(tCurve, 14, 0.016, 6, false), threadMat))
  }

  // Stabilized Cyan outgoing stem descending briefly beneath '+' merge node
  const outStemCurve = new THREE.CatmullRomCurve3([
    mergePos.clone(),
    new THREE.Vector3(0, -2.52, 0),
  ])
  group.add(new THREE.Mesh(new THREE.TubeGeometry(outStemCurve, 8, 0.075, 12, false), bypassTubeMat))

  // Glowing 3D '+' merge sphere ring DEAD CENTER at mergePos!
  const plusMat = createOpticalGlassMaterial(0x38d3e8, isDark ? 0x0c3d4a : 0xdbf3f6, 0.96)
  const plusRing = new THREE.Mesh(new THREE.TorusGeometry(0.32, 0.042, 14, 48), plusMat)
  plusRing.position.copy(mergePos)
  group.add(plusRing)
  const plusCrossMat = new THREE.MeshBasicMaterial({ color: isDark ? 0xf0f2f5 : 0x14161a, transparent: true, opacity: 1 })
  const plusCrossH = new THREE.Mesh(new THREE.BoxGeometry(0.30, 0.056, 0.06), plusCrossMat)
  plusCrossH.position.copy(mergePos)
  const plusCrossV = new THREE.Mesh(new THREE.BoxGeometry(0.056, 0.30, 0.06), plusCrossMat)
  plusCrossV.position.copy(mergePos)
  group.add(plusCrossH, plusCrossV)

  const packets = new OpticalPacketSystem(160, isDark)
  const downStreams: StreamDef[] = [
    {
      curve: bypassCurve,
      color: new THREE.Color(isDark ? 0x38d3e8 : 0x0b7285),
      speed: 0.44,
      packetCount: 7,
      radius: 0.072,
      weight: 1,
    },
    {
      curve: outStemCurve,
      color: new THREE.Color(isDark ? 0x38d3e8 : 0x0b7285),
      speed: 1.0,
      packetCount: 2,
      radius: 0.062,
      weight: 1,
    },
    ...[-0.78, -0.39, 0, 0.39, 0.78].map((x, idx) => ({
      curve: new THREE.CatmullRomCurve3([
        new THREE.Vector3(x, 2.05, 0.1),
        new THREE.Vector3(x * 0.85, torusY, 0.08),
        new THREE.Vector3(x * 0.72, -1.05, 0.08),
        mergePos.clone(),
      ]),
      color: new THREE.Color(idx % 2 === 0 ? (isDark ? 0xf5a623 : 0xb45309) : (isDark ? 0x38d3e8 : 0x0b7285)),
      speed: 0.52 + idx * 0.04,
      packetCount: 4,
      radius: 0.048,
      weight: 0.82,
    })),
  ]
  packets.setStreams(downStreams, false)
  group.add(packets.group)

  const spikePattern = [0.92, 0.25, 1.0, 0.35, 0.82, 0.18, 0.96, 0.32, 0.72, 0.42, 0.88, 0.28]
  const dummy = new THREE.Object3D()
  const cAmber = new THREE.Color(isDark ? 0xf5a623 : 0xb45309)
  const cCyan = new THREE.Color(isDark ? 0x38d3e8 : 0x0b7285)
  group.visible = false

  return {
    group,
    inMesh,
    outMesh,
    inMat,
    outMat,
    packets,
    torusMat,
    innerMat,
    discMat,
    bypassTubeMat,
    splitMat,
    plusMat,
    plusCrossMat,
    threadMat,
    update(t, op, isDarkNow) {
      group.visible = op > 0.01
      if (!group.visible) return
      const s = THREE.MathUtils.lerp(0.84, 1.0, THREE.MathUtils.smoothstep(op, 0, 1))
      group.scale.setScalar(s)
      torus.rotation.z = t * 0.28
      torusMat.uniforms.uOpacity.value = 0.94 * op
      innerMat.uniforms.uOpacity.value = 0.72 * op
      discMat.opacity = 0.14 * op
      bypassTubeMat.uniforms.uOpacity.value = 0.50 * op
      splitMat.uniforms.uOpacity.value = 0.96 * op
      plusMat.uniforms.uOpacity.value = 0.96 * op
      plusMat.uniforms.uPulse.value = 0.25 + 0.35 * Math.abs(Math.sin(t * 2.6))
      plusCrossMat.opacity = op
      threadMat.opacity = (isDarkNow ? 0.38 : 0.28) * op
      inMat.opacity = 0.94 * op
      outMat.opacity = 0.92 * op

      for (let i = 0; i < 12; i++) {
        const ang = (i / 12) * Math.PI * 2
        const x = Math.cos(ang) * 0.84
        const z = Math.sin(ang) * 0.46
        const hIn = 0.34 + 1.32 * spikePattern[i] + 0.22 * Math.sin(t * 2.8 + i * 0.9)
        dummy.position.set(x, torusY + 0.18 + hIn * 0.5, z)
        dummy.scale.set(1, hIn, 1)
        dummy.rotation.set(0, 0, 0)
        dummy.updateMatrix()
        inMesh.setMatrixAt(i, dummy.matrix)
        inMesh.setColorAt(i, hIn > 1.15 ? cAmber : cCyan)

        const hOut = 0.82 + 0.05 * Math.sin(t * 1.6 + i)
        dummy.position.set(x, torusY - 0.18 - hOut * 0.5, z)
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
    },
  }
}

/* =========================================================================
 * 5. CHAPTER 05 — Self-Contained 3D Attention Chamber (Zero Invisible Blocks! DoubleSide Everywhere!)
 *    QKV Slabs (W_Q 2× taller) + 2 Spinning Amber RoPE Rings + 5 Token Nodes +
 *    Bold Additive 3D Spotlight Arcs + Raised 5×5 Glass Tile Platform + Frosted Hatched Causal Wall
 * ========================================================================= */
export interface AttentionChamberRig {
  group: THREE.Group
  qkvGroup: THREE.Group
  ropeOuter: THREE.Mesh
  ropeInner: THREE.Mesh
  ropeOuterMat: THREE.ShaderMaterial
  ropeInnerMat: THREE.ShaderMaterial
  qkvMats: THREE.ShaderMaterial[]
  qkvLabelMats: THREE.MeshBasicMaterial[]
  projPackets: OpticalPacketSystem
  tokenLabelMats: THREE.MeshBasicMaterial[]
  tokenAnchorMeshes: THREE.Mesh[]
  tokenAnchorMats: THREE.MeshBasicMaterial[]
  tiles5x5: Array<{ mesh: THREE.Mesh; mat: THREE.ShaderMaterial; r: number; c: number }>
  maskWallMat: THREE.ShaderMaterial
  maskWall: THREE.Mesh
  platFrameMat: THREE.LineBasicMaterial
  packets: OpticalPacketSystem
  lastArcKey: string
  curMaskMode: number
  curMaskOp: number
  update: (t: number, op: number, queryIdx: number, maskMode: MaskMode, headId: AttentionHeadId, isDark: boolean, camera: THREE.Camera) => void
  dispose: () => void
}

function makeSlabFaceTex(title: string, dim: string, accentHex: string, isDark: boolean): THREE.CanvasTexture {
  const c = document.createElement('canvas')
  c.width = 512; c.height = 256
  const ctx = c.getContext('2d')!
  ctx.clearRect(0, 0, 512, 256)
  ctx.fillStyle = isDark ? '#112142' : '#DCE7FB'
  ctx.fillRect(0, 0, 512, 256)
  ctx.strokeStyle = accentHex
  ctx.lineWidth = 10
  ctx.strokeRect(8, 8, 496, 240)
  // Etched tensor rows/cols
  ctx.strokeStyle = isDark ? 'rgba(91,154,255,0.22)' : 'rgba(29,91,214,0.18)'
  ctx.lineWidth = 2
  for (let i = 1; i < 6; i++) {
    ctx.beginPath(); ctx.moveTo((i / 6) * 512, 10); ctx.lineTo((i / 6) * 512, 246); ctx.stroke()
  }
  for (let j = 1; j < 4; j++) {
    ctx.beginPath(); ctx.moveTo(10, (j / 4) * 256); ctx.lineTo(502, (j / 4) * 256); ctx.stroke()
  }
  ctx.font = `700 64px ${MONO}`
  ctx.fillStyle = isDark ? '#F0F2F5' : '#14161A'
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle'
  ctx.fillText(title, 256, 108)
  ctx.font = `600 32px ${MONO}`
  ctx.fillStyle = accentHex
  ctx.fillText(dim, 256, 174)
  const tex = new THREE.CanvasTexture(c)
  tex.colorSpace = THREE.SRGBColorSpace
  tex.anisotropy = 8
  return tex
}

function makeTokBadgeTex(text: string, isDark: boolean, isActive: boolean): THREE.CanvasTexture {
  const c = document.createElement('canvas')
  c.width = 256; c.height = 96
  const ctx = c.getContext('2d')!
  ctx.clearRect(0, 0, 256, 96)
  ctx.fillStyle = isDark ? (isActive ? 'rgba(58,36,8,0.96)' : 'rgba(13,18,26,0.95)') : (isActive ? 'rgba(254,243,199,0.98)' : 'rgba(255,255,255,0.97)')
  ctx.beginPath()
  ctx.roundRect(6, 6, 244, 84, 22)
  ctx.fill()
  ctx.strokeStyle = isActive ? (isDark ? '#F5A623' : '#B45309') : (isDark ? '#38D3E8' : '#0B7285')
  ctx.lineWidth = 7
  ctx.stroke()
  ctx.font = `700 42px ${MONO}`
  ctx.fillStyle = isDark ? '#F0F2F5' : '#14161A'
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle'
  ctx.fillText(text, 128, 50)
  const tex = new THREE.CanvasTexture(c)
  tex.colorSpace = THREE.SRGBColorSpace
  return tex
}

export function buildAttentionChamberRig(isDark: boolean): AttentionChamberRig {
  const group = new THREE.Group()
  const qkvGroup = new THREE.Group()
  group.add(qkvGroup)

  const blueHex = isDark ? 0x5b9aff : 0x1d5bd6
  const blueCss = isDark ? '#5B9AFF' : '#1D5BD6'
  const amberHex = isDark ? 0xf5a623 : 0xb45309
  const cyanHex = isDark ? 0x38d3e8 : 0x0b7285

  // 1) Left-back zone: Proportional W_Q (2× taller!), W_K, W_V slabs
  const qkvMats: THREE.ShaderMaterial[] = []
  const qkvLabelMats: THREE.MeshBasicMaterial[] = []
  const slabDefs = [
    { name: 'W_Q · Query', dim: '[2048, 1024]', y: 1.05, h: 1.24 },
    { name: 'W_K · Key', dim: '[1024, 1024]', y: -0.05, h: 0.66 },
    { name: 'W_V · Value', dim: '[1024, 1024]', y: -0.95, h: 0.66 },
  ]
  const qkvX = -2.45
  const qkvZ = -0.55
  slabDefs.forEach(def => {
    const gm = createOpticalGlassMaterial(blueHex, isDark ? 0x11203d : 0x2f5bb8, isDark ? 0.90 : 0.45, 2.0)
    gm.side = THREE.DoubleSide
    const slab = new THREE.Mesh(new RoundedBoxGeometry(1.85, def.h, 0.24, 2, 0.05), gm)
    slab.position.set(qkvX, def.y, qkvZ)
    qkvGroup.add(slab)
    qkvMats.push(gm)

    const lm = new THREE.MeshBasicMaterial({
      map: makeSlabFaceTex(def.name, def.dim, blueCss, isDark),
      transparent: true,
      opacity: 0.96,
      side: THREE.DoubleSide,
      toneMapped: false,
    })
    const face = new THREE.Mesh(new THREE.PlaneGeometry(1.76, def.h - 0.06), lm)
    face.position.set(qkvX, def.y, qkvZ + 0.13)
    qkvGroup.add(face)
    qkvLabelMats.push(lm)
  })

  // 2) Two bold spinning Tungsten Amber RoPE astrolabe torus rings (with etched degree ticks!)
  const makeRopeMat = () => new THREE.ShaderMaterial({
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
        gl_FragColor = vec4(uColor * (0.9 + tick * 0.5), uOpacity * (0.62 + 0.38 * tick));
      }
    `,
  })
  const ropeOuterMat = makeRopeMat()
  const ropeInnerMat = makeRopeMat()
  const ropePos = new THREE.Vector3(-0.72, 0.50, -0.15)
  const ropeOuter = new THREE.Mesh(new THREE.TorusGeometry(0.84, 0.046, 16, 84), ropeOuterMat)
  const ropeInner = new THREE.Mesh(new THREE.TorusGeometry(0.62, 0.032, 14, 72), ropeInnerMat)
  ropeOuter.position.copy(ropePos)
  ropeInner.position.copy(ropePos)
  ropeOuter.rotation.set(0.28, 0.44, 0)
  ropeInner.rotation.set(-0.24, -0.36, 0)
  group.add(ropeOuter, ropeInner)

  // Glowing Cyan streams from W_Q/W_K through RoPE rings + W_V straight to the Hero Attention stage!
  const projPackets = new OpticalPacketSystem(72, isDark)
  const projStreams: StreamDef[] = [
    {
      curve: new THREE.CatmullRomCurve3([
        new THREE.Vector3(qkvX + 0.95, 1.05, qkvZ + 0.08),
        new THREE.Vector3(ropePos.x, 0.72, ropePos.z),
        new THREE.Vector3(0.35, 0.65, 0.25),
      ]),
      color: new THREE.Color(amberHex),
      speed: 0.62,
      packetCount: 4,
      radius: 0.052,
      weight: 0.9,
    },
    {
      curve: new THREE.CatmullRomCurve3([
        new THREE.Vector3(qkvX + 0.95, -0.05, qkvZ + 0.08),
        new THREE.Vector3(ropePos.x, 0.25, ropePos.z),
        new THREE.Vector3(0.35, 0.15, 0.25),
      ]),
      color: new THREE.Color(cyanHex),
      speed: 0.56,
      packetCount: 4,
      radius: 0.048,
      weight: 0.85,
    },
    {
      curve: new THREE.CatmullRomCurve3([
        new THREE.Vector3(qkvX + 0.95, -0.95, qkvZ + 0.08),
        new THREE.Vector3(0.0, -0.88, 0.10),
        new THREE.Vector3(1.55, -0.85, 0.45),
      ]),
      color: new THREE.Color(cyanHex),
      speed: 0.48,
      packetCount: 4,
      radius: 0.044,
      weight: 0.75,
    },
  ]
  projPackets.setStreams(projStreams, true, isDark ? 0.30 : 0.25)
  group.add(projPackets.group)

  // 3) Hero 3D Attention Stage (right-center): 5 token nodes + additive parabolic arcs + raised 5×5 platform + hatched mask prism!
  const stageCenter = new THREE.Vector3(1.52, -0.36, 0.30)
  const platGroup = new THREE.Group()
  platGroup.position.copy(stageCenter)
  platGroup.rotation.x = -0.78
  group.add(platGroup)

  const gridSize = 3.15
  const cellStep = gridSize / 5
  const tileGeo = new RoundedBoxGeometry(cellStep * 0.84, 1.0, cellStep * 0.84, 1, 0.04)
  // Frame outline around 5×5 platform
  const halfG = gridSize * 0.54
  const framePts = [
    new THREE.Vector3(-halfG, -0.02, -halfG), new THREE.Vector3(halfG, -0.02, -halfG),
    new THREE.Vector3(halfG, -0.02, -halfG), new THREE.Vector3(halfG, -0.02, halfG),
    new THREE.Vector3(halfG, -0.02, halfG), new THREE.Vector3(-halfG, -0.02, halfG),
    new THREE.Vector3(-halfG, -0.02, halfG), new THREE.Vector3(-halfG, -0.02, -halfG),
  ]
  const platFrameMat = new THREE.LineBasicMaterial({ color: isDark ? 0x3b4860 : 0x9ca3af, transparent: true, opacity: 0.75 })
  platGroup.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(framePts), platFrameMat))

  const tiles5x5: AttentionChamberRig['tiles5x5'] = []
  for (let r = 0; r < 5; r++) {
    for (let c = 0; c < 5; c++) {
      const m = createOpticalGlassMaterial(cyanHex, isDark ? 0x162238 : 0xdde5f0, 0.82, 1.9)
      m.side = THREE.DoubleSide
      const tile = new THREE.Mesh(tileGeo, m)
      tile.position.set((c - 2) * cellStep, 0.08, (r - 2) * cellStep)
      tile.scale.set(1, 0.12, 1)
      platGroup.add(tile)
      tiles5x5.push({ mesh: tile, mat: m, r, c })
    }
  }

  // Unmistakable 3D frosted-glass diagonally hatched Causal Mask prism directly over masked tiles!
  const maskWallMat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    uniforms: {
      uMaskMode: { value: 0.0 }, // 0=causal, 1=bidir, 2=sliding
      uOpacity: { value: 0.85 },
      uHatchCol: { value: new THREE.Color(amberHex) },
      uBgCol: { value: new THREE.Color(isDark ? 0x1b2230 : 0xe5dfd2) },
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
        float hatch = smoothstep(0.42, 0.58, abs(fract((vUv.x + vUv.y) * 15.0) - 0.5) * 2.0);
        float borderX = smoothstep(0.0, 0.04, fract(col)) * smoothstep(0.0, 0.04, 1.0 - fract(col));
        float borderY = smoothstep(0.0, 0.04, fract(row)) * smoothstep(0.0, 0.04, 1.0 - fract(row));
        float rim = 1.0 - borderX * borderY;
        vec3 rgb = mix(uBgCol, uHatchCol, hatch * 0.62 + rim * 0.48);
        float alpha = masked * (0.58 + hatch * 0.30 + rim * 0.25) * uOpacity;
        gl_FragColor = vec4(rgb, clamp(alpha, 0.0, 0.94));
      }
    `,
  })
  const maskWall = new THREE.Mesh(new THREE.PlaneGeometry(gridSize, gridSize), maskWallMat)
  maskWall.rotation.x = -Math.PI * 0.5
  maskWall.position.y = 0.44
  maskWall.renderOrder = 16
  platGroup.add(maskWall)

  // 5 Crisp Glowing 3D Token Nodes along elevated rail right above platform!
  const railY = 0.78
  const railZ = 0.16
  const railSpan = 2.85
  const tokenLabelMats: THREE.MeshBasicMaterial[] = []
  const tokenAnchorMeshes: THREE.Mesh[] = []
  const tokenAnchorMats: THREE.MeshBasicMaterial[] = []
  const anchorGeo = new THREE.SphereGeometry(0.11, 14, 12)
  PROMPT_TOKENS.forEach((tok, i) => {
    const tx = stageCenter.x - railSpan * 0.5 + (i / 4) * railSpan
    const isDef = i === 4
    const am = new THREE.MeshBasicMaterial({ color: isDef ? amberHex : cyanHex, transparent: true, opacity: 0.95, toneMapped: false })
    const node = new THREE.Mesh(anchorGeo, am)
    node.position.set(tx, railY, railZ)
    node.renderOrder = 16
    group.add(node)
    tokenAnchorMeshes.push(node)
    tokenAnchorMats.push(am)

    const lm = new THREE.MeshBasicMaterial({
      map: makeTokBadgeTex(tok.text, isDark, isDef),
      transparent: true,
      opacity: 0.98,
      depthWrite: false,
      side: THREE.DoubleSide,
      toneMapped: false,
    })
    const lbl = new THREE.Mesh(new THREE.PlaneGeometry(0.68, 0.255), lm)
    lbl.position.set(tx, railY - 0.28, railZ + 0.16)
    lbl.renderOrder = 18
    group.add(lbl)
    tokenLabelMats.push(lm)
  })

  const packets = new OpticalPacketSystem(180, isDark)
  group.add(packets.group)
  group.visible = false

  return {
    group,
    qkvGroup,
    ropeOuter,
    ropeInner,
    ropeOuterMat,
    ropeInnerMat,
    qkvMats,
    qkvLabelMats,
    projPackets,
    tokenLabelMats,
    tokenAnchorMeshes,
    tokenAnchorMats,
    tiles5x5,
    maskWallMat,
    maskWall,
    platFrameMat,
    packets,
    lastArcKey: '',
    curMaskMode: 0,
    curMaskOp: 0.85,
    update(t, op, queryIdx, maskMode, headId, isDarkNow, camera) {
      group.visible = op > 0.01
      if (!group.visible) return
      const s = THREE.MathUtils.lerp(0.86, 1.0, THREE.MathUtils.smoothstep(op, 0, 1))
      group.scale.setScalar(s)

      ropeOuter.rotation.z = t * 0.45
      ropeInner.rotation.z = -t * 0.72
      ropeOuterMat.uniforms.uOpacity.value = 0.92 * op
      ropeInnerMat.uniforms.uOpacity.value = 0.86 * op

      qkvMats.forEach(m => { m.uniforms.uOpacity.value = (isDarkNow ? 0.90 : 0.45) * op })
      qkvLabelMats.forEach(m => { m.opacity = 0.96 * op })
      platFrameMat.opacity = 0.75 * op
      tokenAnchorMats.forEach(m => { m.opacity = 0.95 * op })
      tokenLabelMats.forEach((m, i) => {
        m.opacity = 0.98 * op
        const parentNode = tokenAnchorMeshes[i]
        // keep billboard clean against subtle camera arc
        if (parentNode) void camera
      })

      const targetMaskOp = maskMode === 'bidirectional' ? 0.0 : 0.86
      this.curMaskOp += (targetMaskOp - this.curMaskOp) * 0.14
      maskWallMat.uniforms.uMaskMode.value = maskMode === 'causal' ? 0 : maskMode === 'bidirectional' ? 1 : 2
      maskWallMat.uniforms.uOpacity.value = this.curMaskOp * op
      maskWall.visible = this.curMaskOp * op > 0.02
      maskWall.position.y = 0.44 + (1 - this.curMaskOp / 0.86) * 0.45

      const matProfile = ATTENTION_HEAD_PROFILES[headId].matrix
      const qClamped = Math.min(4, Math.max(0, queryIdx))
      tiles5x5.forEach(tl => {
        const rowP = computeAct4RowPercents(tl.r, maskMode, headId)
        const wt = rowP.weights[tl.c]
        const isAct = tl.r === qClamped
        const hTile = wt === null ? 0.05 : 0.09 + wt * 0.72
        tl.mesh.scale.set(1, hTile, 1)
        tl.mesh.position.y = hTile * 0.5
        if (wt === null) {
          tl.mat.uniforms.uOpacity.value = 0.16 * op
          tl.mat.uniforms.uRimColor.value.setHex(isDarkNow ? 0x3f4758 : 0x9ca3af)
          tl.mat.uniforms.uBaseColor.value.setHex(isDarkNow ? 0x131720 : 0xdad5ca)
          tl.mat.uniforms.uPulse.value = 0
        } else {
          const isHot = wt > 0.25 || isAct
          tl.mat.uniforms.uOpacity.value = (isAct ? 0.96 : 0.58 + wt * 0.35) * op
          tl.mat.uniforms.uRimColor.value.setHex(
            isAct && wt > 0.22
              ? (isDarkNow ? 0xf5a623 : 0xb45309)
              : isHot
                ? (isDarkNow ? 0xfb7185 : 0xbe123c)
                : (isDarkNow ? 0x38d3e8 : 0x0b7285),
          )
          tl.mat.uniforms.uBaseColor.value.setHex(
            isAct && wt > 0.22
              ? (isDarkNow ? 0x422a08 : 0xfef3c7)
              : (isDarkNow ? 0x122633 : 0xd2eaf0),
          )
          tl.mat.uniforms.uPulse.value = isAct ? 0.35 + wt * 0.5 : wt * 0.2
        }
        void matProfile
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
          const hArc = 0.58 + Math.abs(qClamped - k) * 0.34
          const curve = new THREE.CatmullRomCurve3([
            new THREE.Vector3(xQ, railY + 0.08, railZ),
            new THREE.Vector3((xQ + xK) * 0.5, railY + hArc, railZ + 0.35),
            new THREE.Vector3(xK, railY + 0.08, railZ),
          ])
          const col = wt > 0.25
            ? new THREE.Color(0xf5a623).lerp(new THREE.Color(0x38d3e8), 0.35)
            : new THREE.Color(isDarkNow ? 0x38d3e8 : 0x0b7285)
          streams.push({
            curve,
            color: col,
            speed: 0.48 + wt * 0.44,
            packetCount: Math.max(3, Math.round(3 + wt * 6)),
            radius: 0.044 + wt * 0.068,
            weight: Math.max(0.28, wt),
          })
        }
        packets.setStreams(streams, true, isDarkNow ? 0.52 : 0.42)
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
 * 6. CHAPTER 06 — 3× Widening Prism Stream + Glowing Amber SiLU Gate Plane + 8 MoE Expert Slabs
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
  const expGeo = reg.trackGeo(new RoundedBoxGeometry(4.4, 9.6, 2.2, 2, 0.28))
  for (let e = 0; e < 8; e++) {
    const mat = createOpticalGlassMaterial(0xfb7185, isDark ? 0x161c28 : 0xe5e0d6, 0.28)
    mat.side = THREE.DoubleSide
    const slab = new THREE.Mesh(expGeo, mat)
    slab.position.set((e - 3.5) * 5.6, -2.5, 0)
    moeGroup.add(slab)
    expertMats.push(mat)
  }
  const routerGate = new THREE.Mesh(
    reg.trackGeo(new RoundedBoxGeometry(8.4, 2.2, 2.2, 2, 0.28)),
    createOpticalGlassMaterial(0xfb7185, isDark ? 0x3a1424 : 0xfce7ec, 0.96),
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
          m.uniforms.uOpacity.value = (active ? 0.94 : 0.16) * op
          m.uniforms.uRimColor.value.set(active ? (isDarkNow ? 0xfb7185 : 0xbe123c) : (isDarkNow ? 0x5b9aff : 0x94a3b8))
          m.uniforms.uPulse.value = active ? 0.55 + 0.35 * Math.sin(t * 3.0) : 0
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
 * 7. CHAPTER 07 — Monumental 5-Column Chamfered Fresnel Glass Skyline + Ground Pools + 1,200-Bar Horizon
 * ========================================================================= */
export interface LogitSkylineRig {
  group: THREE.Group
  cols: THREE.Mesh[]
  colMats: THREE.ShaderMaterial[]
  glowPools: THREE.Mesh[]
  glowPoolMats: THREE.MeshBasicMaterial[]
  badges: Array<{ mesh: THREE.Mesh; mat: THREE.MeshBasicMaterial; canvas: HTMLCanvasElement; tex: THREE.CanvasTexture }>
  horizon: THREE.InstancedMesh
  horizonMat: THREE.MeshBasicMaterial
  orb: THREE.Mesh
  orbMat: THREE.MeshBasicMaterial
  floorMat: THREE.MeshBasicMaterial
  lastTemp: number
  curHeights: number[]
  lastPulse: number
  orbStart: number
  update: (t: number, op: number, extrude: number, temp: number, loopPulse: number, camera: THREE.Camera, isDark: boolean) => void
  dispose: () => void
}

function paintSkylineBadge(canvas: HTMLCanvasElement, token: string, pct: number, isTop: boolean, isDark: boolean) {
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  ctx.clearRect(0, 0, canvas.width, canvas.height)
  ctx.fillStyle = isDark ? (isTop ? 'rgba(46, 16, 28, 0.96)' : 'rgba(17, 21, 29, 0.94)') : (isTop ? 'rgba(252, 231, 236, 0.97)' : 'rgba(255, 255, 255, 0.96)')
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

export function buildLogitSkylineRig(isDark: boolean): LogitSkylineRig {
  const group = new THREE.Group()

  const floorMat = new THREE.MeshBasicMaterial({ color: isDark ? 0x161c28 : 0xe6e1d5, transparent: true, opacity: 0.48, side: THREE.DoubleSide, depthWrite: false })
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(14, 9), floorMat)
  floor.rotation.x = -Math.PI / 2
  floor.position.set(0, -0.02, -2.5)
  group.add(floor)

  const colGeo = new RoundedBoxGeometry(1, 1, 1, 2, 0.12)
  const poolGeo = new THREE.CircleGeometry(0.95, 32)
  const preds = computeSoftmaxLogits(1.0)
  const cols: THREE.Mesh[] = []
  const colMats: THREE.ShaderMaterial[] = []
  const glowPools: THREE.Mesh[] = []
  const glowPoolMats: THREE.MeshBasicMaterial[] = []
  const badges: LogitSkylineRig['badges'] = []

  preds.forEach((p, i) => {
    const isTop = i === 0
    const accHex = isTop
      ? (isDark ? 0xfb7185 : 0xbe123c)
      : (isDark
          ? (p.role === 'act' ? 0x38d3e8 : p.role === 'agg' ? 0xf5a623 : p.role === 'weight' ? 0x5b9aff : 0x94a3b8)
          : (p.role === 'act' ? 0x0b7285 : p.role === 'agg' ? 0xb45309 : p.role === 'weight' ? 0x1d5bd6 : 0x475569))
    const baseHex = isDark
      ? accHex
      : (isTop ? 0x9f1239 : (p.role === 'act' ? 0x085a68 : p.role === 'agg' ? 0x92400e : p.role === 'weight' ? 0x1e40af : 0x334155))
    const mat = createOpticalGlassMaterial(accHex, baseHex, isDark ? 0.88 : 0.94, isDark ? 2.1 : 2.8)
    mat.side = THREE.DoubleSide
    const mesh = new THREE.Mesh(colGeo, mat)
    group.add(mesh)
    cols.push(mesh)
    colMats.push(mat)

    // Ground reflection glow pool right underneath each Fresnel glass column!
    const pm = new THREE.MeshBasicMaterial({
      color: accHex,
      transparent: true,
      opacity: 0.22,
      blending: isDark ? THREE.AdditiveBlending : THREE.NormalBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    })
    const pool = new THREE.Mesh(poolGeo, pm)
    pool.rotation.x = -Math.PI * 0.5
    pool.position.y = 0.01
    group.add(pool)
    glowPools.push(pool)
    glowPoolMats.push(pm)

    const canvas = document.createElement('canvas')
    canvas.width = 440; canvas.height = 104
    paintSkylineBadge(canvas, p.token, p.pct, isTop, isDark)
    const tex = new THREE.CanvasTexture(canvas)
    tex.colorSpace = THREE.SRGBColorSpace
    const bMat = new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: 0, side: THREE.DoubleSide, depthWrite: false, depthTest: false, toneMapped: false })
    const bMesh = new THREE.Mesh(new THREE.PlaneGeometry(isTop ? 1.85 : 1.18, isTop ? 0.44 : 0.28), bMat)
    bMesh.renderOrder = 18
    group.add(bMesh)
    badges.push({ mesh: bMesh, mat: bMat, canvas, tex })
  })

  const hCount = 1200
  const horizonMat = new THREE.MeshBasicMaterial({
    color: isDark ? 0x45669c : 0x9aa4b4,
    transparent: true,
    opacity: 0.34,
    depthWrite: false,
  })
  const horizon = new THREE.InstancedMesh(new THREE.BoxGeometry(0.06, 1, 0.06), horizonMat, hCount)
  const dummy = new THREE.Object3D()
  for (let i = 0; i < hCount; i++) {
    const col = i % 60
    const row = Math.floor(i / 60)
    const x = (col - 29.5) * 0.26
    const z = -1.6 - row * 0.36
    const h = (0.05 + Math.abs(Math.sin(i * 1.91 + row * 0.7)) * 0.38) * Math.exp(-row * 0.085)
    dummy.position.set(x, h * 0.5, z)
    dummy.scale.set(1, h, 1)
    dummy.updateMatrix()
    horizon.setMatrixAt(i, dummy.matrix)
  }
  horizon.instanceMatrix.needsUpdate = true
  group.add(horizon)

  const orbMat = new THREE.MeshBasicMaterial({ color: isDark ? 0xfb7185 : 0xbe123c, transparent: true, opacity: 0, toneMapped: false })
  const orb = new THREE.Mesh(new THREE.SphereGeometry(0.20, 16, 12), orbMat)
  orb.visible = false
  group.add(orb)

  group.visible = false
  return {
    group,
    cols,
    colMats,
    glowPools,
    glowPoolMats,
    badges,
    horizon,
    horizonMat,
    orb,
    orbMat,
    floorMat,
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

      livePreds.forEach((p, i) => {
        const isTop = i === 0
        const targetH = Math.max(0.22, p.prob * 4.55)
        this.curHeights[i] += (targetH - this.curHeights[i]) * 0.16
        const h = Math.max(0.06, this.curHeights[i] * ext)
        const w = isTop ? 0.92 : 0.62
        cols[i].scale.set(w, h, w)
        cols[i].position.set(xs[i], h * 0.5, isTop ? 0.35 : 0)
        colMats[i].uniforms.uOpacity.value = op * (isDarkNow ? 0.90 : 0.94)
        colMats[i].uniforms.uPulse.value = isTop ? 0.28 + 0.24 * Math.sin(t * 2.4) : 0
        glowPools[i].position.set(xs[i], 0.01, isTop ? 0.35 : 0)
        glowPools[i].scale.setScalar((isTop ? 1.15 : 0.72) * (0.6 + 0.4 * ext))
        glowPoolMats[i].opacity = op * (isDarkNow ? (isTop ? 0.28 : 0.14) : (isTop ? 0.16 : 0.09))
        const badgeLift = isTop ? 0.42 : (i % 2 === 0 && h < 0.7 ? 0.54 : 0.32)
        badges[i].mesh.position.set(xs[i], h + badgeLift, isTop ? 0.35 : 0)
        badges[i].mesh.quaternion.copy(camera.quaternion)
        badges[i].mat.opacity = op * 0.98 * THREE.MathUtils.smoothstep(ext, 0.22, 0.75)
        if (repaint) {
          paintSkylineBadge(badges[i].canvas, p.token, p.pct, isTop, isDarkNow)
          badges[i].tex.needsUpdate = true
        }
      })
      horizonMat.opacity = op * (isDarkNow ? 0.36 : 0.24)
      floorMat.opacity = op * (isDarkNow ? 0.46 : 0.52)

      if (loopPulse !== this.lastPulse) {
        this.lastPulse = loopPulse
        this.orbStart = t
      }
      const orbAge = t - this.orbStart
      if (orbAge >= 0 && orbAge < 0.62) {
        orb.visible = true
        const frac = orbAge / 0.62
        orb.position.set(xs[0], this.curHeights[0] * ext + frac * 4.2, 0.35)
        orbMat.opacity = op * (1 - frac)
      } else {
        orb.visible = false
      }
      this.lastTemp = temp
    },
    dispose() {
      badges.forEach(b => b.tex.dispose())
    },
  }
}
