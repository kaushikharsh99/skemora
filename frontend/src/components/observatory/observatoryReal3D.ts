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
 * 1. CHAPTER 01 — Real 3D GLSL Code-Dissolve Slab + 180 Cobalt Particles
 * ========================================================================= */
export interface CodeDissolveRig {
  group: THREE.Group
  shaderMat: THREE.ShaderMaterial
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
  ctx.fillStyle = isDark ? 'rgba(15, 19, 27, 0.94)' : 'rgba(255, 255, 255, 0.96)'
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
  const slabW = 58
  const slabH = 38

  const codeTex = makeCanvasTex(reg, 1024, 680, (ctx, cw, ch) => {
    ctx.fillStyle = isDark ? 'rgba(13, 17, 24, 0.90)' : 'rgba(255, 255, 255, 0.94)'
    ctx.beginPath()
    ctx.roundRect(10, 10, cw - 20, ch - 20, 28)
    ctx.fill()
    ctx.strokeStyle = isDark ? 'rgba(245, 166, 35, 0.72)' : 'rgba(180, 83, 9, 0.65)'
    ctx.lineWidth = 6
    ctx.stroke()

    ctx.font = `700 30px ${MONO}`
    ctx.fillStyle = isDark ? '#F5A623' : '#B45309'
    ctx.fillText('ZERO IF / ELSE RULES INSIDE', 52, 84)

    const lines: Array<Array<[string, string]>> = [
      [['if ', '#F5A623'], ['q == ', isDark ? '#D0D7E2' : '#434A58'], ['"capital of France"', isDark ? '#38D3E8' : '#0B7285'], [':', '#D0D7E2']],
      [['    return ', '#F5A623'], ['"Paris"', isDark ? '#38D3E8' : '#0B7285']],
      [['elif ', '#F5A623'], ['q == ', isDark ? '#D0D7E2' : '#434A58'], ['"capital of Japan"', isDark ? '#38D3E8' : '#0B7285'], [':', '#D0D7E2']],
      [['    return ', '#F5A623'], ['"Tokyo"', isDark ? '#38D3E8' : '#0B7285']],
      [['else: ', '#F5A623'], ['# impossible to hand-write', isDark ? '#8B97AB' : '#64748B']],
    ]
    ctx.font = `600 42px ${MONO}`
    lines.forEach((segs, ri) => {
      let x = 52
      const y = 188 + ri * 84
      for (const [txt, col] of segs) {
        const finalCol = col === '#F5A623' ? (isDark ? '#F5A623' : '#B45309') : col === '#D0D7E2' ? (isDark ? '#D0D7E2' : '#434A58') : col
        ctx.fillStyle = finalCol
        ctx.fillText(txt, x, y)
        x += ctx.measureText(txt).width
      }
    })
    ctx.font = `600 28px ${SANS}`
    ctx.fillStyle = isDark ? '#5B9AFF' : '#1D5BD6'
    ctx.fillText('Dissolves into 596.05M learned weights  →', 52, ch - 52)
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
          float band = exp(-pow((vUv.y - uScanY) * 26.0, 2.0));
          float n = (hash(floor(vUv * vec2(72.0, 48.0))) - 0.5) * 0.08;
          float dissolve = smoothstep(uScanY - 0.09 + n, uScanY + 0.02 + n, vUv.y);
          vec3 col = mix(tex.rgb, vec3(0.96, 0.65, 0.14), clamp(band * 1.35, 0.0, 1.0));
          float alpha = (tex.a * dissolve + band * 0.85) * uChapterOpacity;
          gl_FragColor = vec4(col, clamp(alpha, 0.0, 1.0));
        }
      `,
    }),
  )
  const cardMesh = new THREE.Mesh(reg.trackGeo(new THREE.PlaneGeometry(slabW, slabH)), shaderMat)
  cardMesh.rotation.set(0.02, 0.24, 0)
  cardMesh.renderOrder = 16
  group.add(cardMesh)

  // 180 GPU-instanced Cobalt Blue numerical particle cubes flowing along cubic Beziers from scanline -> spire!
  const partCount = 180
  const partMat = reg.trackMat(
    new THREE.MeshBasicMaterial({
      color: TENSOR_ROLES.weight.color[isDark ? 'dark' : 'light'],
      transparent: true,
      opacity: 0,
      blending: isDark ? THREE.AdditiveBlending : THREE.NormalBlending,
      depthWrite: false,
      toneMapped: false,
    }),
  )
  const particles = new THREE.InstancedMesh(reg.trackGeo(new THREE.BoxGeometry(1.15, 1.15, 1.15)), partMat, partCount)
  particles.instanceMatrix.setUsage(THREE.DynamicDrawUsage)
  particles.frustumCulled = false
  particles.renderOrder = 15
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
  const backpropWave = new THREE.Mesh(reg.trackGeo(new THREE.PlaneGeometry(116, 4.8)), backpropMat)
  backpropWave.position.set(42, 0, -4)
  backpropWave.renderOrder = 14
  group.add(backpropWave)

  const morphCanvas = document.createElement('canvas')
  morphCanvas.width = 760
  morphCanvas.height = 300
  paintMorphBanner(morphCanvas, 0, isDark)
  const morphTex = reg.trackTex(new THREE.CanvasTexture(morphCanvas))
  morphTex.colorSpace = THREE.SRGBColorSpace
  const morphMat = reg.trackMat(
    new THREE.MeshBasicMaterial({ map: morphTex, transparent: true, opacity: 0, depthWrite: false, depthTest: false, toneMapped: false }),
  )
  const morphMesh = new THREE.Mesh(reg.trackGeo(new THREE.PlaneGeometry(54, 21.3)), morphMat)
  morphMesh.rotation.set(0.02, 0.22, 0)
  morphMesh.position.set(0, 0, 3)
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
    phase: (i / partCount),
    dy: ((i * 7) % 21 - 10) * 3.8,
    dz: ((i * 11) % 9 - 4) * 2.2,
    spd: 0.45 + (i % 5) * 0.08,
  }))

  group.visible = false
  return {
    group,
    shaderMat,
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
      const scanY = 1.12 - ((t / 4.5) % 1) * 1.24
      shaderMat.uniforms.uScanY.value = scanY
      shaderMat.uniforms.uChapterOpacity.value = isLearned ? 0 : op
      cardMesh.visible = !isLearned

      particles.visible = !isLearned
      partMat.opacity = isLearned ? 0 : op * 0.92
      if (!isLearned) {
        const yWorld = (scanY - 0.5) * slabH
        for (let i = 0; i < partCount; i++) {
          const sd = seeds[i]
          const u = (sd.phase + t * sd.spd) % 1
          p0.set((sd.u - 0.5) * slabW * 0.92, yWorld, 0.8)
          p1.set(slabW * 0.35, yWorld + sd.dy * 0.25, 10 + sd.dz * 0.4)
          p2.set(slabW * 0.65, sd.dy * 0.7, -4 + sd.dz * 0.5)
          p3.set(44 + sd.u * 26, sd.dy, -10)
          curve.getPoint(u, tmp)
          dummy.position.copy(tmp)
          dummy.rotation.set(t + i, t * 0.7 + i, 0)
          const sc = Math.sin(u * Math.PI) * 1.35
          dummy.scale.setScalar(Math.max(0.01, sc))
          dummy.updateMatrix()
          particles.setMatrixAt(i, dummy.matrix)
        }
        particles.instanceMatrix.needsUpdate = true
      }

      // Backward error wave climbing UP the spire on "How It Learned"
      backpropWave.visible = isLearned
      morphMesh.visible = isLearned
      if (isLearned) {
        backpropMat.opacity = op * 0.82 * Math.sin(bpCycle * Math.PI)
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
 * 2. CHAPTER 02 — True 3D Beveled Matrix Wafer + OpticalPacketSystem + 16 3D BF16 Bit Tiles
 *    Rendered in isolated space while towerGroup.visible === false!
 * ========================================================================= */
export interface MatrixWafer3DRig {
  group: THREE.Group
  waferGroup: THREE.Group
  bitsGroup: THREE.Group
  faceCanvas: HTMLCanvasElement
  faceTex: THREE.CanvasTexture
  outCanvas: HTMLCanvasElement
  outTex: THREE.CanvasTexture
  outGlassMat: THREE.ShaderMaterial
  packets: OpticalPacketSystem
  bitTiles: Array<{ mesh: THREE.Mesh; canvas: HTMLCanvasElement; tex: THREE.CanvasTexture; mat: THREE.MeshBasicMaterial }>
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
  ctx.strokeStyle = isDark ? 'rgba(91, 154, 255, 0.55)' : 'rgba(29, 91, 214, 0.45)'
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
  const faceMat = new THREE.MeshBasicMaterial({ map: faceTex, transparent: true, opacity: 0.98, toneMapped: false })
  const faceMesh = new THREE.Mesh(new THREE.PlaneGeometry(w - 0.18, h - 0.18), faceMat)
  faceMesh.position.z = d * 0.5 + 0.015
  faceMesh.userData.hoverMeta = waferMesh.userData.hoverMeta
  waferGroup.add(faceMesh)

  // 6 floating 3D Cyan beveled INPUT chips above top bevel
  const chipGeo = new RoundedBoxGeometry(0.84, 0.42, 0.18, 2, 0.05)
  const chipGlass = createOpticalGlassMaterial(0x38d3e8, isDark ? 0x0b2a34 : 0xdbf3f6, 0.92)
  const dialChipGlass = createOpticalGlassMaterial(0xf5a623, isDark ? 0x3a2408 : 0xfef3c7, 0.95)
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
    const lf = new THREE.Mesh(new THREE.PlaneGeometry(0.76, 0.36), new THREE.MeshBasicMaterial({ map: txTex, toneMapped: false, transparent: true }))
    lf.position.set(tx, inputY, 0.22)
    waferGroup.add(lf)
  })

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
  const outFace = new THREE.Mesh(new THREE.PlaneGeometry(1.24, 0.72), new THREE.MeshBasicMaterial({ map: outTex, toneMapped: false, transparent: true }))
  outFace.position.set(outX, r1Y, 0.34)
  waferGroup.add(outFace)

  // OpticalPacketSystem: 6 vertical streams + 1 horizontal collection stream!
  const packets = new OpticalPacketSystem(128, isDark)
  waferGroup.add(packets.group)

  const rebuildStreams = (dVal: number) => {
    const demo = computeMatrixDemo(dVal)
    const streams: StreamDef[] = []
    DEMO_INPUT_VEC.forEach((xv, ci) => {
      const tx = -spanX * 0.5 + (ci / 5) * spanX
      const prod = xv * demo.activeRow[ci]
      const col = new THREE.Color(prod >= 0 ? (isDark ? 0x38d3e8 : 0x0b7285) : (isDark ? 0xfb7185 : 0xbe123c))
      // Route vertical drops slightly along cell side-gap so every decimal digit stays razor-sharp!
      const dropX = tx + 0.44
      streams.push({
        curve: new THREE.CatmullRomCurve3([
          new THREE.Vector3(tx, inputY - 0.22, 0.22),
          new THREE.Vector3(dropX, h * 0.5 + 0.08, 0.28),
          new THREE.Vector3(dropX, r1BusY, 0.28),
        ]),
        color: col,
        speed: 0.55 + ci * 0.04,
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
      speed: 0.62,
      packetCount: 6,
      radius: 0.046,
      weight: 1,
    })
    packets.setStreams(streams, true, isDark ? 0.18 : 0.15)
  }
  rebuildStreams(dial)

  // 16 Physical 3D BF16 Glass Bit-Tiles (1 Sign + 8 Exp + 7 Frac)
  const bitTiles: MatrixWafer3DRig['bitTiles'] = []
  const bGeo = new RoundedBoxGeometry(0.42, 0.64, 0.16, 2, 0.04)
  for (let i = 0; i < 16; i++) {
    const role: 'sign' | 'exp' | 'frac' = i === 0 ? 'sign' : i <= 8 ? 'exp' : 'frac'
    const c = document.createElement('canvas')
    c.width = 120; c.height = 180
    const tex = new THREE.CanvasTexture(c)
    tex.colorSpace = THREE.SRGBColorSpace
    const bMat = new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: 0, toneMapped: false })
    const tile = new THREE.Mesh(bGeo, createOpticalGlassMaterial(role === 'sign' ? 0xfb7185 : role === 'exp' ? 0xf5a623 : 0x5b9aff, isDark ? 0x11151e : 0xffffff, 0.90))
    const gapExtra = i === 0 ? -0.34 : i <= 8 ? -0.10 : 0.16
    tile.position.set((i - 7.5) * 0.48 + gapExtra, 0, 0)
    const face = new THREE.Mesh(new THREE.PlaneGeometry(0.38, 0.58), bMat)
    face.position.z = 0.09
    tile.add(face)
    bitsGroup.add(tile)
    bitTiles.push({ mesh: tile, canvas: c, tex, mat: bMat })
  }
  bitsGroup.visible = false
  group.visible = false

  return {
    group,
    waferGroup,
    bitsGroup,
    faceCanvas,
    faceTex,
    outCanvas,
    outTex,
    outGlassMat,
    packets,
    bitTiles,
    lastDial: dial,
    lastBitsKey: '',
    update(t, op, dVal, showBits, px, py, isDarkNow, isMobile = false) {
      group.visible = op > 0.01
      if (!group.visible) return
      group.rotation.set(0.08 + py * 0.04, -0.14 + px * 0.05, 0)

      if (Math.abs(this.lastDial - dVal) > 0.005) {
        paintMatrixFace2K(faceCanvas, dVal, isDarkNow)
        faceTex.needsUpdate = true
        paintOutNode(outCanvas, computeMatrixDemo(dVal).output, isDarkNow)
        outTex.needsUpdate = true
        rebuildStreams(dVal)
        this.lastDial = dVal
      }

      waferGroup.visible = !showBits
      bitsGroup.visible = showBits
      if (!showBits) {
        packets.update(t, op)
        outGlassMat.uniforms.uPulse.value = 0.3 + 0.5 * Math.abs(Math.sin(t * 2.4))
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
          if (isMobile) {
            // 2 readable rows on portrait phones: Row 1 = S + E7..E0 (9), Row 2 = F6..F0 (7)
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
 * 3. CHAPTER 03 — 3D Token Tiles + OpticalPacketSystem Lookup Beams + W_E Piano Rows + Bottom Pillars
 * ========================================================================= */
export interface EmbeddingLookupRig {
  group: THREE.Group
  packets: OpticalPacketSystem
  tokenKey: string
  activeIdx: number
  dynamicObjs: THREE.Object3D[]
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
  const packets = new OpticalPacketSystem(220, isDark)
  group.add(packets.group)

  const rig: EmbeddingLookupRig = {
    group,
    packets,
    tokenKey: '',
    activeIdx: -1,
    dynamicObjs: [],
    sync(tokens, activeIdx, isDarkNow) {
      const list = tokens.length > 0 ? tokens.slice(0, 10) : [...PROMPT_TOKENS]
      const key = `${list.map(t => `${t.text}:${t.id}`).join('|')}|${activeIdx}|${isDarkNow}`
      if (key === this.tokenKey) return
      this.tokenKey = key

      for (const o of this.dynamicObjs) group.remove(o)
      this.dynamicObjs = []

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

        // Crisp 3D beveled Titanium Silver token tile with bold text + token ID
        const lbl = createShowcaseTextPlane(reg, n > 6 ? tok.text : `${tok.text}  #${tok.id}`, {
          height: n > 7 ? 2.1 : 2.65,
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
          group.add(lbl)
          this.dynamicObjs.push(lbl)
        }

        // Lit piano-key row strip spanning W_E face
        const keyMat = reg.trackMat(new THREE.MeshBasicMaterial({
          color: colHex,
          transparent: true,
          opacity: isSel ? 0.94 : 0.42,
          depthWrite: false,
          toneMapped: false,
        }))
        const keyStrip = new THREE.Mesh(reg.trackGeo(new THREE.BoxGeometry(weBlk.dx * 0.92, isSel ? 0.65 : 0.42, 0.55)), keyMat)
        keyStrip.position.set(weBlk.x, rowY, zFront - 0.35)
        keyStrip.renderOrder = 10
        group.add(keyStrip)
        this.dynamicObjs.push(keyStrip)

        // Slim glowing [1,024] Cyan/Amber activation pillar extruded BELOW W_E
        const pH = isSel ? 7.8 : 5.8
        const pilMat = createOpticalGlassMaterial(
          isSel ? (isDarkNow ? 0xf5a623 : 0xb45309) : (isDarkNow ? 0x38d3e8 : 0x0b7285),
          isSel ? (isDarkNow ? 0x5c3808 : 0xd97706) : (isDarkNow ? 0x0f5666 : 0x0b7285),
          isSel ? 0.96 : 0.92,
          1.9,
        )
        const pillar = new THREE.Mesh(reg.trackGeo(new RoundedBoxGeometry(1.75, pH, 1.4, 1, 0.2)), pilMat)
        pillar.position.set(tx, botY - pH * 0.5 - 0.8, zFront - 0.1)
        pillar.renderOrder = 11
        group.add(pillar)
        this.dynamicObjs.push(pillar)

        // Animated OpticalPacketSystem vertical lookup beam straight down into W_E row!
        streams.push({
          curve: new THREE.CatmullRomCurve3([
            new THREE.Vector3(tx, tileY - 1.4, zFront + 0.4),
            new THREE.Vector3(tx, (tileY + rowY) * 0.5, zFront + 0.25),
            new THREE.Vector3(tx, rowY, zFront + 0.1),
          ]),
          color: isSel ? amber : cyan,
          speed: isSel ? 0.78 : 0.48 + i * 0.04,
          packetCount: isSel ? 6 : 4,
          radius: isSel ? 0.48 : 0.30,
          weight: isSel ? 1.0 : 0.58,
        })
      })

      packets.setStreams(streams, true, isDarkNow ? 0.42 : 0.36)
    },
    update(t, op, tokens, activeIdx, isDarkNow) {
      group.visible = op > 0.01
      if (!group.visible) return
      this.sync(tokens, activeIdx, isDarkNow)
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
 * 4. CHAPTER 04 — Real 3D Amber RMSNorm Optical Torus + 12 Spiky->Smooth Glass Pillars + Curved Bypass Tube
 *    Rendered in isolated space while towerGroup.visible === false!
 * ========================================================================= */
export interface RMSNorm3DRig {
  group: THREE.Group
  inMesh: THREE.InstancedMesh
  outMesh: THREE.InstancedMesh
  packets: OpticalPacketSystem
  torusMat: THREE.ShaderMaterial
  bypassTubeMat: THREE.ShaderMaterial
  update: (t: number, op: number, isDark: boolean) => void
  dispose: () => void
}

export function buildRMSNorm3DRig(isDark: boolean): RMSNorm3DRig {
  const group = new THREE.Group()

  // Sleek horizontal 3D Incandescent Amber optical torus aperture
  const torusMat = createOpticalGlassMaterial(0xf5a623, isDark ? 0x3b2205 : 0xd97706, 0.94, 1.8)
  const torus = new THREE.Mesh(new THREE.TorusGeometry(1.85, 0.095, 24, 96), torusMat)
  torus.rotation.x = Math.PI * 0.44
  group.add(torus)

  const innerRing = new THREE.Mesh(
    new THREE.TorusGeometry(1.52, 0.025, 12, 84),
    createOpticalGlassMaterial(0xf5a623, isDark ? 0xf5a623 : 0xb45309, 0.72),
  )
  innerRing.rotation.x = Math.PI * 0.44
  group.add(innerRing)

  const disc = new THREE.Mesh(
    new THREE.CircleGeometry(1.82, 64),
    new THREE.MeshBasicMaterial({ color: isDark ? 0xf5a623 : 0xd97706, transparent: true, opacity: 0.14, side: THREE.DoubleSide, depthWrite: false }),
  )
  disc.rotation.x = Math.PI * 0.44
  group.add(disc)

  // 12 Upper Spiky Animated Glass Pillars + 12 Lower Balanced Uniform Pillars
  const barGeo = new RoundedBoxGeometry(0.18, 1, 0.18, 1, 0.04)
  const inMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.2, metalness: 0.15, transparent: true, opacity: 0.92 })
  const outMat = new THREE.MeshStandardMaterial({ color: isDark ? 0x38d3e8 : 0x0b7285, emissive: isDark ? 0x0d505e : 0x0b7285, emissiveIntensity: 0.4, roughness: 0.22, metalness: 0.12, transparent: true, opacity: 0.90 })
  const inMesh = new THREE.InstancedMesh(barGeo, inMat, 12)
  const outMesh = new THREE.InstancedMesh(barGeo, outMat, 12)
  group.add(inMesh, outMesh)

  // Curved translucent glass Residual Bypass Conduit sweeping around RIGHT flank into '+' merge ring
  const bypassCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 2.35, 0),
    new THREE.Vector3(2.9, 1.85, 0),
    new THREE.Vector3(2.9, -1.85, 0),
    new THREE.Vector3(0, -2.4, 0),
  ])
  const bypassTubeMat = createOpticalGlassMaterial(0x38d3e8, isDark ? 0x0a303b : 0x0b7285, 0.46, 2.0)
  const bypassTube = new THREE.Mesh(new THREE.TubeGeometry(bypassCurve, 56, 0.11, 16, false), bypassTubeMat)
  group.add(bypassTube)

  // Clean spherical split-tap cap at top of residual bypass so tube never looks sliced open
  const splitCap = new THREE.Mesh(
    new THREE.SphereGeometry(0.16, 16, 12),
    createOpticalGlassMaterial(0x38d3e8, isDark ? 0x165363 : 0x0b7285, 0.95),
  )
  splitCap.position.set(0, 2.35, 0)
  group.add(splitCap)

  // Glowing 3D '+' merge node
  const plusRing = new THREE.Mesh(new THREE.TorusGeometry(0.36, 0.045, 14, 48), createOpticalGlassMaterial(0x38d3e8, isDark ? 0x0c3d4a : 0xdbf3f6, 0.95))
  plusRing.position.set(0, -2.4, 0)
  group.add(plusRing)
  const plusCrossH = new THREE.Mesh(new THREE.BoxGeometry(0.34, 0.06, 0.06), new THREE.MeshBasicMaterial({ color: isDark ? 0xf0f2f5 : 0x14161a }))
  plusCrossH.position.set(0, -2.4, 0)
  const plusCrossV = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.34, 0.06), new THREE.MeshBasicMaterial({ color: isDark ? 0xf0f2f5 : 0x14161a }))
  plusCrossV.position.set(0, -2.4, 0)
  group.add(plusCrossH, plusCrossV)

  const packets = new OpticalPacketSystem(140, isDark)
  const downStreams: StreamDef[] = [
    {
      curve: bypassCurve,
      color: new THREE.Color(isDark ? 0x38d3e8 : 0x0b7285),
      speed: 0.42,
      packetCount: 7,
      radius: 0.085,
      weight: 1,
    },
    ...[-0.9, -0.45, 0, 0.45, 0.9].map((x, idx) => ({
      curve: new THREE.CatmullRomCurve3([
        new THREE.Vector3(x, 2.05, 0.1),
        new THREE.Vector3(x * 0.85, 0, 0.08),
        new THREE.Vector3(x, -1.65, 0.08),
      ]),
      color: new THREE.Color(idx % 2 === 0 ? (isDark ? 0xf5a623 : 0xb45309) : (isDark ? 0x38d3e8 : 0x0b7285)),
      speed: 0.55 + idx * 0.05,
      packetCount: 4,
      radius: 0.052,
      weight: 0.8,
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
    packets,
    torusMat,
    bypassTubeMat,
    update(t, op) {
      group.visible = op > 0.01
      if (!group.visible) return
      torus.rotation.z = t * 0.25
      for (let i = 0; i < 12; i++) {
        const ang = (i / 12) * Math.PI * 2
        const x = Math.cos(ang) * 0.95
        const z = Math.sin(ang) * 0.55
        const hIn = 0.42 + 1.55 * spikePattern[i] + 0.24 * Math.sin(t * 2.6 + i * 0.9)
        dummy.position.set(x, 0.22 + hIn * 0.5, z)
        dummy.scale.set(1, hIn, 1)
        dummy.rotation.set(0, 0, 0)
        dummy.updateMatrix()
        inMesh.setMatrixAt(i, dummy.matrix)
        inMesh.setColorAt(i, hIn > 1.35 ? cAmber : cCyan)

        const hOut = 0.86 + 0.06 * Math.sin(t * 1.4 + i)
        dummy.position.set(x, -0.22 - hOut * 0.5, z)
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
 * 5. CHAPTER 05 — Spinning RoPE Astrolabe Rings + 3D Parabolic Spotlight Arcs + Hatched 3D Causal Mask Wall
 * ========================================================================= */
export interface AttentionChamberRig {
  group: THREE.Group
  ropeOuter: THREE.Mesh
  ropeInner: THREE.Mesh
  maskWallMat: THREE.ShaderMaterial
  maskWall: THREE.Mesh
  packets: OpticalPacketSystem
  lastArcKey: string
  update: (t: number, op: number, queryIdx: number, maskMode: MaskMode, headId: AttentionHeadId, isDark: boolean) => void
  dispose: () => void
}

export function buildAttentionChamberRig(
  reg: ShowcaseResources,
  boxQkv: THREE.Box3,
  boxScores: THREE.Box3,
  isDark: boolean,
): AttentionChamberRig {
  const group = new THREE.Group()
  const qC = boxQkv.getCenter(new THREE.Vector3())
  const qSz = boxQkv.getSize(new THREE.Vector3())
  const sC = boxScores.getCenter(new THREE.Vector3())
  const sSz = boxScores.getSize(new THREE.Vector3())

  // Spinning concentric Amber RoPE astrolabe rings encircling outgoing Q/K streams
  const rBase = Math.max(7.0, Math.min(11.5, Math.max(qSz.y * 0.62, 7.2)))
  const ropeOuter = new THREE.Mesh(
    reg.trackGeo(new THREE.TorusGeometry(rBase + 1.5, 0.24, 16, 96)),
    createOpticalGlassMaterial(0xf5a623, isDark ? 0xf5a623 : 0xb45309, 0.88, 1.5),
  )
  const ropeInner = new THREE.Mesh(
    reg.trackGeo(new THREE.TorusGeometry(rBase, 0.16, 14, 84)),
    createOpticalGlassMaterial(0xf5a623, isDark ? 0xf5a623 : 0xb45309, 0.72, 1.8),
  )
  const ropePos = new THREE.Vector3(boxQkv.max.x + 2.8, qC.y + 1.5, qC.z + 2.4)
  ropeOuter.position.copy(ropePos)
  ropeInner.position.copy(ropePos)
  ropeOuter.rotation.set(0.24, 0.38, 0)
  ropeInner.rotation.set(-0.28, -0.34, 0)
  group.add(ropeOuter, ropeInner)

  // Physical 3D frosted-glass hatched Causal Mask Wall over attention grid
  const wallW = Math.max(12, sSz.x * 1.15)
  const wallH = Math.max(10, sSz.y * 1.15)
  const maskWallMat = reg.trackMat(
    new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      uniforms: {
        uMaskMode: { value: 0.0 }, // 0=causal, 1=bidirectional, 2=sliding
        uOpacity: { value: 0.0 },
        uHatchCol: { value: new THREE.Color(isDark ? 0xf5a623 : 0xb45309) },
        uBgCol: { value: new THREE.Color(isDark ? 0x161b26 : 0xe5e0d6) },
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
          float col = vUv.x * 6.0;
          float row = (1.0 - vUv.y) * 6.0;
          float masked = 0.0;
          if (uMaskMode < 0.5) {
            masked = step(row + 0.1, col);
          } else if (uMaskMode > 1.5) {
            masked = max(step(row + 0.1, col), step(2.9, row - col));
          }
          float hatch = smoothstep(0.45, 0.55, abs(fract((vUv.x + vUv.y) * 14.0) - 0.5) * 2.0);
          float edge = smoothstep(0.0, 0.05, vUv.x) * smoothstep(0.0, 0.05, 1.0 - vUv.x);
          vec3 rgb = mix(uBgCol, uHatchCol, hatch * 0.55);
          float alpha = masked * (0.48 + hatch * 0.34) * uOpacity * (0.6 + 0.4 * edge);
          gl_FragColor = vec4(rgb, alpha);
        }
      `,
    }),
  )
  const maskWall = new THREE.Mesh(reg.trackGeo(new THREE.PlaneGeometry(wallW, wallH)), maskWallMat)
  maskWall.position.set(sC.x, sC.y, boxScores.max.z + 2.4)
  maskWall.renderOrder = 15
  group.add(maskWall)

  // 5 Crisp Horizontal 3D Token Anchors across top of Attention Grid
  const arcBaseY = boxScores.max.y + 1.8
  const arcBaseZ = boxScores.max.z + 2.8
  const arcSpan = Math.max(15, wallW * 1.15)
  PROMPT_TOKENS.forEach((tok, i) => {
    const x = sC.x - arcSpan * 0.5 + (i / 4) * arcSpan
    const lbl = createShowcaseTextPlane(reg, tok.text, {
      height: 1.7,
      color: isDark ? '#F0F2F5' : '#14161A',
      bg: isDark ? 'rgba(13, 18, 26, 0.94)' : 'rgba(255, 255, 255, 0.96)',
      border: isDark ? '#38D3E8' : '#0B7285',
      weight: 700,
      mono: true,
      align: 'center',
    })
    if (lbl) {
      lbl.position.set(x, arcBaseY - 0.6, arcBaseZ)
      lbl.renderOrder = 16
      group.add(lbl)
    }
  })

  const packets = new OpticalPacketSystem(180, isDark)
  group.add(packets.group)
  group.visible = false

  return {
    group,
    ropeOuter,
    ropeInner,
    maskWallMat,
    maskWall,
    packets,
    lastArcKey: '',
    update(t, op, queryIdx, maskMode, headId, isDarkNow) {
      group.visible = op > 0.01
      if (!group.visible) return
      ropeOuter.rotation.z = t * 0.42
      ropeInner.rotation.z = -t * 0.65

      const modeNum = maskMode === 'causal' ? 0 : maskMode === 'bidirectional' ? 1 : 2
      maskWallMat.uniforms.uMaskMode.value = modeNum
      maskWallMat.uniforms.uOpacity.value = maskMode === 'bidirectional' ? 0 : op * 0.86

      const key = `${queryIdx}|${maskMode}|${headId}|${isDarkNow}`
      if (this.lastArcKey !== key) {
        this.lastArcKey = key
        const row = computeAct4RowPercents(queryIdx, maskMode, headId)
        const streams: StreamDef[] = []
        const qClamped = Math.min(4, Math.max(0, queryIdx))
        const xQ = sC.x - arcSpan * 0.5 + (qClamped / 4) * arcSpan
        for (let k = 0; k < 5; k++) {
          const wt = row.weights[k]
          if (wt === null) continue
          const xK = sC.x - arcSpan * 0.5 + (k / 4) * arcSpan
          const hArc = 4.2 + Math.abs(qClamped - k) * 2.6
          const curve = new THREE.CatmullRomCurve3([
            new THREE.Vector3(xQ, arcBaseY + 0.5, arcBaseZ),
            new THREE.Vector3((xQ + xK) * 0.5, arcBaseY + hArc, arcBaseZ + 2.8),
            new THREE.Vector3(xK, arcBaseY + 0.5, arcBaseZ),
          ])
          const col = wt > 0.25
            ? new THREE.Color(0xf5a623).lerp(new THREE.Color(0x38d3e8), 0.35)
            : new THREE.Color(isDarkNow ? 0x38d3e8 : 0x0b7285)
          streams.push({
            curve,
            color: col,
            speed: 0.46 + wt * 0.42,
            packetCount: Math.max(3, Math.round(3 + wt * 7)),
            radius: 0.24 + wt * 0.44,
            weight: wt,
          })
        }
        packets.setStreams(streams, true, isDarkNow ? 0.50 : 0.44)
      }
      packets.update(t, op)
    },
    dispose() {
      packets.dispose()
    },
  }
}

/* =========================================================================
 * 6. CHAPTER 06 — 3× Widening Prism Stream + Glowing Amber SiLU Filter Plane + 8 MoE Expert Slabs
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

  // Glowing Amber SiLU vertical channel filter plane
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
          vec3 col = mix(uAmber * 0.45, uHot, isLit);
          gl_FragColor = vec4(col, (0.28 + isLit * 0.72) * barMask * vert * uOpacity);
        }
      `,
    }),
  )
  const siluPlane = new THREE.Mesh(reg.trackGeo(new THREE.PlaneGeometry(halfW * 2.1, 3.6)), siluMat)
  siluPlane.renderOrder = 15
  denseGroup.add(siluPlane)

  // 8 Fanning OpticalPacketSystem bezier beams (narrow 1.0 -> 3.0 -> 1.0)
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
      speed: 0.48 + (i % 3) * 0.08,
      packetCount: 4,
      radius: 0.44,
      weight: 0.85,
    })
  }
  densePackets.setStreams(fStreams, true, isDark ? 0.36 : 0.28)
  denseGroup.add(densePackets.group)

  // Sparse MoE: 8 distinct expert slabs + Signal Coral Router streams into 2 active bays
  const expertMats: THREE.ShaderMaterial[] = []
  const expGeo = reg.trackGeo(new RoundedBoxGeometry(3.8, 7.2, 1.8, 2, 0.24))
  for (let e = 0; e < 8; e++) {
    const mat = createOpticalGlassMaterial(0xfb7185, isDark ? 0x161c28 : 0xe5e0d6, 0.22)
    const slab = new THREE.Mesh(expGeo, mat)
    slab.position.set((e - 3.5) * 4.9, -2.0, 0.5)
    moeGroup.add(slab)
    expertMats.push(mat)
  }
  const routerGate = new THREE.Mesh(
    reg.trackGeo(new RoundedBoxGeometry(6.8, 1.8, 1.8, 2, 0.24)),
    createOpticalGlassMaterial(0xfb7185, isDark ? 0x3a1424 : 0xfce7ec, 0.94),
  )
  routerGate.position.set(0, halfH * 0.72, 1.2)
  moeGroup.add(routerGate)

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
        siluMat.uniforms.uOpacity.value = op * 0.92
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
              new THREE.Vector3(0, halfH * 0.65, 1.6),
              new THREE.Vector3((ei - 3.5) * 2.4, 3.0, 2.4),
              new THREE.Vector3((ei - 3.5) * 4.9, 1.2, 1.2),
            ]),
            color: new THREE.Color(isDarkNow ? 0xfb7185 : 0xbe123c),
            speed: 0.68,
            packetCount: 5,
            radius: 0.52,
            weight: 1,
          }))
          moePackets.setStreams(mStreams, true, 0.52)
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
 * 7. CHAPTER 07 — Monumental 5-Column Optical Glass Skyline + 1,200-Bar Vocabulary Horizon
 *    Rendered in isolated space while towerGroup.visible === false!
 * ========================================================================= */
export interface LogitSkylineRig {
  group: THREE.Group
  cols: THREE.Mesh[]
  colMats: THREE.ShaderMaterial[]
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
  update: (t: number, op: number, temp: number, loopPulse: number, camera: THREE.Camera, isDark: boolean) => void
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

  // Illuminated datum floor
  const floorMat = new THREE.MeshBasicMaterial({ color: isDark ? 0x161c28 : 0xe6e1d5, transparent: true, opacity: 0.48, side: THREE.DoubleSide, depthWrite: false })
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(14, 9), floorMat)
  floor.rotation.x = -Math.PI / 2
  floor.position.set(0, -0.02, -2.5)
  group.add(floor)

  const colGeo = new RoundedBoxGeometry(1, 1, 1, 2, 0.12)
  const preds = computeSoftmaxLogits(1.0)
  const cols: THREE.Mesh[] = []
  const colMats: THREE.ShaderMaterial[] = []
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
    const mesh = new THREE.Mesh(colGeo, mat)
    group.add(mesh)
    cols.push(mesh)
    colMats.push(mat)

    const canvas = document.createElement('canvas')
    canvas.width = 440; canvas.height = 104
    paintSkylineBadge(canvas, p.token, p.pct, isTop, isDark)
    const tex = new THREE.CanvasTexture(canvas)
    tex.colorSpace = THREE.SRGBColorSpace
    const bMat = new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: 0, depthWrite: false, depthTest: false, toneMapped: false })
    const bMesh = new THREE.Mesh(new THREE.PlaneGeometry(isTop ? 1.85 : 1.18, isTop ? 0.44 : 0.28), bMat)
    bMesh.renderOrder = 18
    group.add(bMesh)
    badges.push({ mesh: bMesh, mat: bMat, canvas, tex })
  })

  // 1,200 subtle low hairline vocabulary horizon bars receding into depth fog!
  const hCount = 1200
  const horizonMat = new THREE.MeshBasicMaterial({
    color: isDark ? 0x3a5482 : 0x9aa4b4,
    transparent: true,
    opacity: 0.28,
    depthWrite: false,
  })
  const horizon = new THREE.InstancedMesh(new THREE.BoxGeometry(0.06, 1, 0.06), horizonMat, hCount)
  const dummy = new THREE.Object3D()
  for (let i = 0; i < hCount; i++) {
    const col = i % 60
    const row = Math.floor(i / 60)
    const x = (col - 29.5) * 0.26
    const z = -1.6 - row * 0.36
    const h = (0.04 + Math.abs(Math.sin(i * 1.91 + row * 0.7)) * 0.34) * Math.exp(-row * 0.09)
    dummy.position.set(x, h * 0.5, z)
    dummy.scale.set(1, h, 1)
    dummy.updateMatrix()
    horizon.setMatrixAt(i, dummy.matrix)
  }
  horizon.instanceMatrix.needsUpdate = true
  group.add(horizon)

  // Glowing Coral/Amber winning orb launched on "Run Next-Word Loop ▶"
  const orbMat = new THREE.MeshBasicMaterial({ color: isDark ? 0xfb7185 : 0xbe123c, transparent: true, opacity: 0, toneMapped: false })
  const orb = new THREE.Mesh(new THREE.SphereGeometry(0.18, 16, 12), orbMat)
  orb.visible = false
  group.add(orb)

  group.visible = false
  return {
    group,
    cols,
    colMats,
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
    update(t, op, temp, loopPulse, camera, isDarkNow) {
      group.visible = op > 0.01
      if (!group.visible) return
      const livePreds = computeSoftmaxLogits(temp)
      const xs = [-2.6, -0.95, 0.45, 1.85, 3.25]
      const repaint = Math.abs(this.lastTemp - temp) > 0.005

      livePreds.forEach((p, i) => {
        const isTop = i === 0
        const targetH = Math.max(0.22, p.prob * 4.55)
        this.curHeights[i] += (targetH - this.curHeights[i]) * 0.16
        const h = this.curHeights[i]
        const w = isTop ? 0.92 : 0.62
        cols[i].scale.set(w, h, w)
        cols[i].position.set(xs[i], h * 0.5, isTop ? 0.35 : 0)
        colMats[i].uniforms.uOpacity.value = op * 0.92
        colMats[i].uniforms.uPulse.value = isTop ? 0.25 + 0.2 * Math.sin(t * 2.2) : 0
        const badgeLift = isTop ? 0.40 : (i % 2 === 0 && h < 0.7 ? 0.52 : 0.30)
        badges[i].mesh.position.set(xs[i], h + badgeLift, isTop ? 0.35 : 0)
        badges[i].mesh.quaternion.copy(camera.quaternion)
        badges[i].mat.opacity = op * 0.98
        if (repaint) {
          paintSkylineBadge(badges[i].canvas, p.token, p.pct, isTop, isDarkNow)
          badges[i].tex.needsUpdate = true
        }
      })
      horizonMat.opacity = op * (isDarkNow ? 0.32 : 0.24)
      floorMat.opacity = op * (isDarkNow ? 0.46 : 0.52)

      if (loopPulse !== this.lastPulse) {
        this.lastPulse = loopPulse
        this.orbStart = t
      }
      const orbAge = t - this.orbStart
      if (orbAge >= 0 && orbAge < 0.55) {
        orb.visible = true
        const frac = orbAge / 0.55
        orb.position.set(xs[0], this.curHeights[0] + frac * 3.8, 0.35)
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
