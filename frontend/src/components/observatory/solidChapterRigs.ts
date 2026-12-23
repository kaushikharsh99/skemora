import * as THREE from 'three'
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js'
import {
  computeAct4RowPercents,
  computeSoftmaxLogits,
  PROMPT_TOKENS,
  tokenFingerprint,
  type AttentionHeadId,
  type CustomToken,
  type MaskMode,
} from './observatoryData'
import { OpticalPacketSystem, type StreamDef } from './opticalPrimitives'
import { ShowcaseResources } from './showcaseShader'
import { createSolidModelBlock, SOLID_MODEL_COLORS, type SolidModelBlock } from './solidModelSystem'

const SANS = 'Inter, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif'
const MONO = '"IBM Plex Mono", ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace'

function makeTex(
  w: number,
  h: number,
  draw: (ctx: CanvasRenderingContext2D, w: number, h: number) => void,
): THREE.CanvasTexture {
  const c = document.createElement('canvas')
  c.width = w
  c.height = h
  const ctx = c.getContext('2d')!
  draw(ctx, w, h)
  const tex = new THREE.CanvasTexture(c)
  tex.colorSpace = THREE.SRGBColorSpace
  tex.anisotropy = 8
  return tex
}

function fmtSigned(v: number): string {
  return `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(2)}`
}

/* =========================================================================
 * 1. CHAPTER 01 — Solid Architectural if/else Card + Bold Animated Cross (X)
 *    ZERO yellow "Tokyo" strikethrough! ZERO disappear loop! ZERO confetti!
 * ========================================================================= */
export interface CodeCrossRig {
  group: THREE.Group
  cardPivot: THREE.Group
  cardMat: THREE.MeshBasicMaterial
  backBlock: SolidModelBlock
  stroke1: SolidModelBlock
  stroke2: SolidModelBlock
  stampMat: THREE.MeshBasicMaterial
  morphCanvas: HTMLCanvasElement
  morphTex: THREE.CanvasTexture
  morphMat: THREE.MeshBasicMaterial
  morphMesh: THREE.Mesh
  lastMorphStep: number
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
  ctx.fillStyle = isDark ? 'rgba(19, 22, 28, 0.96)' : 'rgba(255, 255, 255, 0.98)'
  ctx.beginPath()
  ctx.roundRect(6, 6, w - 12, h - 12, 16)
  ctx.fill()
  ctx.strokeStyle = stepIdx >= 3 ? (isDark ? '#58CFE3' : '#0E7C90') : (isDark ? '#D48A24' : '#C47612')
  ctx.lineWidth = 5
  ctx.stroke()
  ctx.font = `600 28px ${MONO}`
  ctx.fillStyle = isDark ? '#F7BC5C' : '#C47612'
  ctx.textAlign = 'left'
  ctx.fillText('TRAINING · ILLUSTRATION', 40, 56)
  ctx.font = `700 84px ${SANS}`
  ctx.fillStyle = isDark ? '#F4EFE6' : '#14161A'
  ctx.textAlign = 'center'
  ctx.fillText(`"${words[Math.min(3, Math.max(0, stepIdx))]}"`, w / 2, h / 2 + 18)
  ctx.font = `500 26px ${MONO}`
  ctx.fillStyle = isDark ? '#A4AEBE' : '#5E6574'
  ctx.fillText(words.map((wd, i) => (i === stepIdx ? `[${wd}]` : wd)).join(' → '), w / 2, h - 42)
}

export function buildCodeCrossRig(reg: ShowcaseResources, anchor: THREE.Vector3, isDark: boolean): CodeCrossRig {
  const pal = isDark ? SOLID_MODEL_COLORS.dark : SOLID_MODEL_COLORS.light
  const group = new THREE.Group()
  group.position.copy(anchor)

  const slabW = 68
  const slabH = 45.3

  const codeTex = reg.trackTex(
    makeTex(1536, 1024, (ctx, cw, ch) => {
      ctx.fillStyle = isDark ? '#12161F' : '#FFFFFF'
      ctx.beginPath()
      ctx.roundRect(14, 14, cw - 28, ch - 28, 18)
      ctx.fill()
      ctx.strokeStyle = isDark ? '#3B73CC' : '#255CC2'
      ctx.lineWidth = 7
      ctx.stroke()

      ctx.fillStyle = isDark ? '#1B212E' : '#F2EFE8'
      ctx.fillRect(18, 18, cw - 36, 100)
      ctx.strokeStyle = isDark ? '#2E3545' : '#D5CFC3'
      ctx.lineWidth = 3
      ctx.beginPath()
      ctx.moveTo(18, 118)
      ctx.lineTo(cw - 18, 118)
      ctx.stroke()

      ctx.font = `700 36px ${MONO}`
      ctx.fillStyle = isDark ? '#F7BC5C' : '#C47612'
      ctx.fillText('SOURCE CHECK · HAND-WRITTEN RULES', 64, 80)

      const kw = isDark ? '#F7BC5C' : '#C47612'
      const txt = isDark ? '#E8ECF2' : '#1E2430'
      const str = isDark ? '#58CFE3' : '#0E7C90'
      const cmt = isDark ? '#7D899E' : '#64748B'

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
        const y = 222 + ri * 98
        for (const [piece, col] of segs) {
          ctx.fillStyle = col
          ctx.fillText(piece, x, y)
          x += ctx.measureText(piece).width
        }
      })
    }),
  )

  const cardPivot = new THREE.Group()
  cardPivot.rotation.set(0.02, 0.20, 0)
  group.add(cardPivot)

  const backGeo = reg.trackGeo(new RoundedBoxGeometry(slabW + 1.4, slabH + 1.4, 1.1, 1, 0.35))
  const backBlock = createSolidModelBlock(backGeo, pal.plinthBase, pal.weightEdge, 0.94)
  backBlock.group.position.z = -0.7
  cardPivot.add(backBlock.group)

  const cardMat = reg.trackMat(
    new THREE.MeshBasicMaterial({
      map: codeTex,
      transparent: true,
      opacity: 1,
      side: THREE.DoubleSide,
      depthWrite: false,
      toneMapped: false,
    }),
  )
  const cardMesh = new THREE.Mesh(reg.trackGeo(new THREE.PlaneGeometry(slabW, slabH)), cardMat)
  cardMesh.renderOrder = 16
  cardPivot.add(cardMesh)

  // BOLD corner-to-corner solid Crimson cross ('X') — ZERO yellow Tokyo line!
  const tlX = -slabW * 0.44
  const tlY = slabH * 0.40
  const brX = slabW * 0.44
  const brY = -slabH * 0.40
  const diagLen = Math.hypot(brX - tlX, brY - tlY)
  const ang1 = Math.atan2(brY - tlY, brX - tlX)
  const ang2 = Math.atan2(brY - tlY, tlX - brX)

  const barGeo = reg.trackGeo(new RoundedBoxGeometry(diagLen, 2.55, 0.65, 1, 0.22))
  const stroke1 = createSolidModelBlock(barGeo, pal.crossRed, isDark ? 0xff94a0 : 0x8a1c28, 0, {
    depthWrite: false,
    edgeOpacity: 0.85,
  })
  stroke1.group.rotation.z = ang1
  stroke1.mesh.renderOrder = 18
  stroke1.edges.renderOrder = 19
  cardPivot.add(stroke1.group)

  const stroke2 = createSolidModelBlock(barGeo, pal.crossRed, isDark ? 0xff94a0 : 0x8a1c28, 0, {
    depthWrite: false,
    edgeOpacity: 0.85,
  })
  stroke2.group.rotation.z = ang2
  stroke2.mesh.renderOrder = 18
  stroke2.edges.renderOrder = 19
  cardPivot.add(stroke2.group)

  // Crisp bottom verdict stamp appearing as the second stroke completes
  const stampTex = reg.trackTex(
    makeTex(1400, 128, (ctx, sw, sh) => {
      ctx.fillStyle = isDark ? '#E04F5F' : '#C82D3E'
      ctx.beginPath()
      ctx.roundRect(10, 10, sw - 20, sh - 20, 18)
      ctx.fill()
      ctx.font = `700 44px ${MONO}`
      ctx.fillStyle = '#FFFFFF'
      ctx.textAlign = 'center'
      ctx.textBaseline = 'middle'
      ctx.fillText('ZERO IF/ELSE RULES INSIDE — ONLY 596M WEIGHTS', sw / 2, sh / 2 + 2)
    }),
  )
  const stampMat = reg.trackMat(
    new THREE.MeshBasicMaterial({
      map: stampTex,
      transparent: true,
      opacity: 0,
      side: THREE.DoubleSide,
      depthWrite: false,
      depthTest: false,
      toneMapped: false,
    }),
  )
  const stampMesh = new THREE.Mesh(reg.trackGeo(new THREE.PlaneGeometry(slabW * 0.88, 5.4)), stampMat)
  stampMesh.position.set(0, -slabH * 0.5 + 4.8, 1.55)
  stampMesh.renderOrder = 20
  cardPivot.add(stampMesh)

  const morphCanvas = document.createElement('canvas')
  morphCanvas.width = 760
  morphCanvas.height = 300
  paintMorphBanner(morphCanvas, 0, isDark)
  const morphTex = reg.trackTex(new THREE.CanvasTexture(morphCanvas))
  morphTex.colorSpace = THREE.SRGBColorSpace
  const morphMat = reg.trackMat(
    new THREE.MeshBasicMaterial({
      map: morphTex,
      transparent: true,
      opacity: 0,
      side: THREE.DoubleSide,
      depthWrite: false,
      depthTest: false,
      toneMapped: false,
    }),
  )
  const morphMesh = new THREE.Mesh(reg.trackGeo(new THREE.PlaneGeometry(58, 22.9)), morphMat)
  morphMesh.rotation.set(0.02, 0.20, 0)
  morphMesh.position.set(0, 0, 4)
  morphMesh.renderOrder = 17
  group.add(morphMesh)

  group.visible = false
  return {
    group,
    cardPivot,
    cardMat,
    backBlock,
    stroke1,
    stroke2,
    stampMat,
    morphCanvas,
    morphTex,
    morphMat,
    morphMesh,
    lastMorphStep: 0,
    update(localP, op, isLearned, bpCycle, isDarkNow) {
      group.visible = op > 0.01
      if (!group.visible) return

      if (!isLearned) {
        morphMesh.visible = false
        cardPivot.visible = true

        // Draw Stroke 1 (top-left -> bottom-right) & Stroke 2 (top-right -> bottom-left)
        // cleanly by scroll progress — stays rock-solid when stationary!
        const s1 = THREE.MathUtils.smoothstep(localP, 0.22, 0.38)
        const s2 = THREE.MathUtils.smoothstep(localP, 0.34, 0.50)
        const stampIn = THREE.MathUtils.smoothstep(localP, 0.42, 0.56)
        const exitFade = 1 - THREE.MathUtils.smoothstep(localP, 0.84, 0.98)
        const alpha = op * exitFade

        cardPivot.scale.setScalar(1)
        cardPivot.position.set(0, 0, 0)
        cardPivot.rotation.set(0.02, 0.20, 0)

        const codeDim = THREE.MathUtils.lerp(1.0, 0.42, Math.max(s1 * 0.4, s2))
        cardMat.opacity = alpha * codeDim
        backBlock.setOpacity(alpha * 0.92)

        stroke1.group.visible = s1 > 0.01 && alpha > 0.01
        stroke1.group.scale.set(Math.max(0.001, s1), 1, 1)
        stroke1.group.position.set(
          tlX + (brX - tlX) * (s1 * 0.5),
          tlY + (brY - tlY) * (s1 * 0.5),
          0.85,
        )
        stroke1.setOpacity(alpha * 0.98)

        stroke2.group.visible = s2 > 0.01 && alpha > 0.01
        stroke2.group.scale.set(Math.max(0.001, s2), 1, 1)
        stroke2.group.position.set(
          brX + (tlX - brX) * (s2 * 0.5),
          tlY + (brY - tlY) * (s2 * 0.5),
          1.2,
        )
        stroke2.setOpacity(alpha * 0.98)

        stampMat.opacity = alpha * stampIn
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
    dispose() {
      backBlock.mat.dispose()
      backBlock.edgeMat.dispose()
      stroke1.mat.dispose()
      stroke1.edgeMat.dispose()
      stroke2.mat.dispose()
      stroke2.edgeMat.dispose()
    },
  }
}

/* =========================================================================
 * 2. CHAPTER 03 — CRYSTAL-CLEAR 3-STEP EMBEDDING DRAWER + MEANING MAP
 *    1) 5 Token IDs (top)
 *    2) Dictionary Table W_E physically pulling out ONE row like a drawer (middle)
 *    3) Clearly labeled "Meaning Map · 1,024D → 2D" (France/Paris/Europe vs toaster) (bottom)
 * ========================================================================= */
export interface EmbeddingDrawerRig {
  group: THREE.Group
  tokenBlocks: SolidModelBlock[]
  tokenMats: THREE.MeshBasicMaterial[]
  tableBlock: SolidModelBlock
  tableFaceMat: THREE.MeshBasicMaterial
  tableFaceTex: THREE.CanvasTexture
  tableCanvas: HTMLCanvasElement
  drawerBlock: SolidModelBlock
  drawerFaceMat: THREE.MeshBasicMaterial
  drawerTex: THREE.CanvasTexture
  drawerCanvas: HTMLCanvasElement
  mapBlock: SolidModelBlock
  mapFaceMat: THREE.MeshBasicMaterial
  mapTex: THREE.CanvasTexture
  mapCanvas: HTMLCanvasElement
  pointerMat: THREE.LineBasicMaterial
  pointerLine: THREE.Line
  dropArrowMat: THREE.LineBasicMaterial
  dropArrowLine: THREE.Line
  captionMat: THREE.MeshBasicMaterial
  drawerZ: number
  lastKey: string
  update: (t: number, op: number, scale: number, tokens: readonly CustomToken[], activeIdx: number, isDark: boolean) => void
  dispose: () => void
}

function paintTokenChipTex(canvas: HTMLCanvasElement, tok: CustomToken, isActive: boolean, isDark: boolean) {
  const ctx = canvas.getContext('2d')!
  const w = canvas.width
  const h = canvas.height
  ctx.clearRect(0, 0, w, h)
  ctx.fillStyle = isDark ? (isActive ? '#2C200C' : '#12161F') : (isActive ? '#FEF3C7' : '#FFFFFF')
  ctx.fillRect(0, 0, w, h)
  ctx.strokeStyle = isActive ? (isDark ? '#F7BC5C' : '#C47612') : (isDark ? '#3A4356' : '#C5BFB3')
  ctx.lineWidth = isActive ? 10 : 5
  ctx.strokeRect(5, 5, w - 10, h - 10)
  ctx.font = `700 44px ${MONO}`
  ctx.fillStyle = isDark ? '#F4EFE6' : '#14161A'
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.fillText(tok.text, w / 2, 48)
  ctx.font = `600 26px ${MONO}`
  ctx.fillStyle = isActive ? (isDark ? '#F7BC5C' : '#C47612') : (isDark ? '#58CFE3' : '#0E7C90')
  ctx.fillText(`#${tok.id}`, w / 2, 92)
}

function paintDictionaryTable(canvas: HTMLCanvasElement, activeTok: CustomToken, activeRowSlot: number, isDark: boolean) {
  const ctx = canvas.getContext('2d')!
  const w = canvas.width
  const h = canvas.height
  ctx.clearRect(0, 0, w, h)

  // Solid cobalt architectural table background (zero gradients!)
  ctx.fillStyle = isDark ? '#1A2D4F' : '#EDF2FB'
  ctx.fillRect(0, 0, w, h)

  // Header strip
  ctx.fillStyle = isDark ? '#13203A' : '#DDE7F7'
  ctx.fillRect(0, 0, w, 62)
  ctx.font = `700 28px ${MONO}`
  ctx.fillStyle = isDark ? '#6EA4F5' : '#173F8F'
  ctx.textAlign = 'left'
  ctx.textBaseline = 'middle'
  ctx.fillText('W_E DICTIONARY TABLE  ·  151,936 rows × 1,024 columns', 28, 32)

  // 5 clear horizontal row bands
  const rowTop = 80
  const rowGap = 14
  const rowH = (h - rowTop - 20 - rowGap * 4) / 5
  const rowLabels = [
    { id: 'row 0', note: '"!"' },
    { id: 'row 374', note: '"is"' },
    { id: 'row 6,722', note: '"capital"' },
    { id: `row ${activeTok.id.toLocaleString('en-US')}`, note: `"${activeTok.text}"` },
    { id: 'row 151,935', note: '"<|end|>"' },
  ]

  rowLabels.forEach((rl, i) => {
    const ry = rowTop + i * (rowH + rowGap)
    const isAct = i === activeRowSlot
    ctx.fillStyle = isAct
      ? (isDark ? '#3B280D' : '#FDECC8')
      : (isDark ? '#243C68' : '#D2DDF2')
    ctx.fillRect(24, ry, w - 48, rowH)

    ctx.strokeStyle = isAct
      ? (isDark ? '#F7BC5C' : '#C47612')
      : (isDark ? '#3F63A1' : '#96B0DC')
    ctx.lineWidth = isAct ? 5 : 2
    ctx.strokeRect(24, ry, w - 48, rowH)

    // Left row index tick
    ctx.font = `${isAct ? 700 : 500} 25px ${MONO}`
    ctx.fillStyle = isAct
      ? (isDark ? '#F7BC5C' : '#925205')
      : (isDark ? '#B9CBEB' : '#365080')
    ctx.textAlign = 'left'
    ctx.fillText(`${rl.id}  (${rl.note})`, 46, ry + rowH / 2)

    // Subtle column cells across right half (shows 1,024-wide horizontal row structure)
    if (!isAct) {
      for (let c = 0; c < 18; c++) {
        const cx = 420 + c * 59
        ctx.fillStyle = isDark ? (c % 3 === 0 ? '#3B73CC' : '#2E589E') : (c % 3 === 0 ? '#7AA0DE' : '#A9C2EB')
        ctx.fillRect(cx, ry + 12, 46, rowH - 24)
      }
    } else {
      ctx.font = `700 24px ${MONO}`
      ctx.fillStyle = isDark ? '#F7BC5C' : '#925205'
      ctx.textAlign = 'right'
      ctx.fillText('ACTIVE ROW PULLED OUT  ▼', w - 46, ry + rowH / 2)
    }
  })
}

function paintDrawerFace(canvas: HTMLCanvasElement, tok: CustomToken, isDark: boolean) {
  const ctx = canvas.getContext('2d')!
  const w = canvas.width
  const h = canvas.height
  ctx.clearRect(0, 0, w, h)
  ctx.fillStyle = isDark ? '#1A1E28' : '#FFFFFF'
  ctx.fillRect(0, 0, w, h)
  ctx.strokeStyle = isDark ? '#F7BC5C' : '#C47612'
  ctx.lineWidth = 8
  ctx.strokeRect(4, 4, w - 8, h - 8)

  const fp = tokenFingerprint(0, tok.id).slice(0, 5)
  const nums = fp.map(fmtSigned).join(', ')
  ctx.font = `700 28px ${MONO}`
  ctx.fillStyle = isDark ? '#F7BC5C' : '#C47612'
  ctx.textAlign = 'left'
  ctx.textBaseline = 'middle'
  ctx.fillText(`row ${tok.id.toLocaleString('en-US')} ("${tok.text}") →`, 26, h / 2 - 16)

  ctx.font = `700 25px ${MONO}`
  ctx.fillStyle = isDark ? '#F4EFE6' : '#14161A'
  ctx.fillText(`[ ${nums}, … 1,024 numbers ]`, 490, h / 2 - 16)

  // Solid mini bar ticks beneath the numbers
  const bars = tokenFingerprint(2, tok.id).slice(0, 22)
  bars.forEach((bv, bi) => {
    const bx = 490 + bi * 45
    const bh = Math.max(5, Math.round(Math.abs(bv) * 26))
    ctx.fillStyle = bv >= 0 ? (isDark ? '#2899AD' : '#0E7C90') : (isDark ? '#3B73CC' : '#255CC2')
    ctx.fillRect(bx, h - 18 - bh, 30, bh)
  })
  ctx.font = `500 20px ${MONO}`
  ctx.fillStyle = isDark ? '#A4AEBE' : '#5E6574'
  ctx.fillText('Pulled out like a drawer — one row per token', 26, h - 26)
}

function paintMeaningMap(canvas: HTMLCanvasElement, activeTok: CustomToken, isDark: boolean) {
  const ctx = canvas.getContext('2d')!
  const w = canvas.width
  const h = canvas.height
  ctx.clearRect(0, 0, w, h)
  ctx.fillStyle = isDark ? '#12161F' : '#FFFFFF'
  ctx.fillRect(0, 0, w, h)
  ctx.strokeStyle = isDark ? '#333C4F' : '#C5BFB3'
  ctx.lineWidth = 5
  ctx.strokeRect(3, 3, w - 6, h - 6)

  // Subtle solid coordinate grid lines
  ctx.strokeStyle = isDark ? '#1E2432' : '#EAE6DD'
  ctx.lineWidth = 2
  for (let gx = 120; gx < w; gx += 120) {
    ctx.beginPath(); ctx.moveTo(gx, 62); ctx.lineTo(gx, h - 22); ctx.stroke()
  }
  for (let gy = 100; gy < h - 20; gy += 75) {
    ctx.beginPath(); ctx.moveTo(30, gy); ctx.lineTo(w - 30, gy); ctx.stroke()
  }

  // Title bar
  ctx.font = `700 27px ${MONO}`
  ctx.fillStyle = isDark ? '#58CFE3' : '#0E7C90'
  ctx.textAlign = 'left'
  ctx.textBaseline = 'middle'
  ctx.fillText('MEANING MAP  ·  1,024D projected to 2D  (illustrative)', 32, 34)

  // Close cluster dotted halo on left
  ctx.strokeStyle = isDark ? '#D48A24' : '#C47612'
  ctx.lineWidth = 4
  ctx.setLineDash([12, 9])
  ctx.beginPath()
  ctx.ellipse(420, 232, 268, 128, -0.06, 0, Math.PI * 2)
  ctx.stroke()
  ctx.setLineDash([])

  const pts = [
    { name: 'France', x: 365, y: 204, col: isDark ? '#D48A24' : '#C47612', r: 20, sub: activeTok.text.toLowerCase() === 'france' ? '(selected)' : 'ref' },
    { name: 'Paris', x: 505, y: 148, col: isDark ? '#2899AD' : '#0E7C90', r: 16, sub: '0.89' },
    { name: 'Europe', x: 215, y: 288, col: isDark ? '#2899AD' : '#0E7C90', r: 14, sub: '0.84' },
    { name: 'Lyon', x: 545, y: 294, col: isDark ? '#3B73CC' : '#255CC2', r: 14, sub: '0.81' },
  ]
  // Solid links to France
  ctx.strokeStyle = isDark ? '#58CFE3' : '#0E7C90'
  ctx.lineWidth = 4
  for (let i = 1; i < pts.length; i++) {
    ctx.beginPath(); ctx.moveTo(pts[0].x, pts[0].y); ctx.lineTo(pts[i].x, pts[i].y); ctx.stroke()
  }

  pts.forEach(pt => {
    ctx.fillStyle = pt.col
    ctx.beginPath(); ctx.arc(pt.x, pt.y, pt.r, 0, Math.PI * 2); ctx.fill()
    ctx.font = `700 26px ${MONO}`
    ctx.fillStyle = isDark ? '#F4EFE6' : '#14161A'
    ctx.textAlign = 'left'
    ctx.fillText(pt.name, pt.x + pt.r + 12, pt.y - 6)
    ctx.font = `500 19px ${MONO}`
    ctx.fillStyle = isDark ? '#A4AEBE' : '#5E6574'
    ctx.fillText(pt.sub, pt.x + pt.r + 12, pt.y + 19)
  })

  // Cluster caption
  ctx.font = `600 24px ${SANS}`
  ctx.fillStyle = isDark ? '#F7BC5C' : '#925205'
  ctx.textAlign = 'center'
  ctx.fillText('Similar numbers → Close in meaning', 420, h - 38)

  // Far opposite dot: toaster (0.04)
  const tx = 1235
  const ty = 265
  ctx.strokeStyle = isDark ? '#5A657B' : '#9CA3AF'
  ctx.lineWidth = 4
  ctx.beginPath(); ctx.arc(tx, ty, 17, 0, Math.PI * 2); ctx.stroke()
  ctx.font = `700 28px ${MONO}`
  ctx.fillStyle = isDark ? '#A4AEBE' : '#4B5563'
  ctx.textAlign = 'left'
  ctx.fillText('toaster', tx + 28, ty - 4)
  ctx.font = `500 20px ${MONO}`
  ctx.fillStyle = isDark ? '#7D899E' : '#6B7280'
  ctx.fillText('sim 0.04', tx + 28, ty + 22)

  // Dashed long distance indicator line
  ctx.strokeStyle = isDark ? '#3A4356' : '#C5BFB3'
  ctx.lineWidth = 3
  ctx.setLineDash([8, 10])
  ctx.beginPath(); ctx.moveTo(690, 240); ctx.lineTo(tx - 26, ty); ctx.stroke()
  ctx.setLineDash([])

  ctx.font = `600 24px ${SANS}`
  ctx.fillStyle = isDark ? '#A4AEBE' : '#5E6574'
  ctx.textAlign = 'center'
  ctx.fillText('Unrelated word → Far away', 1245, h - 38)
}

export function buildEmbeddingDrawerRig(isDark: boolean): EmbeddingDrawerRig {
  const pal = isDark ? SOLID_MODEL_COLORS.dark : SOLID_MODEL_COLORS.light
  const group = new THREE.Group()

  // STEP 1 — 5 Top Token ID Tiles
  const tokenBlocks: SolidModelBlock[] = []
  const tokenMats: THREE.MeshBasicMaterial[] = []
  const tokGeo = new RoundedBoxGeometry(1.10, 0.56, 0.16, 1, 0.03)
  const topY = 2.40
  const spanX = 5.4
  for (let i = 0; i < 5; i++) {
    const x = -spanX * 0.5 + (i / 4) * spanX
    const blk = createSolidModelBlock(tokGeo, pal.panelBg, pal.panelEdge, 1)
    blk.group.position.set(x, topY, 0.1)
    group.add(blk.group)
    tokenBlocks.push(blk)

    const c = document.createElement('canvas')
    c.width = 256; c.height = 128
    const tex = new THREE.CanvasTexture(c)
    tex.colorSpace = THREE.SRGBColorSpace
    const lm = new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: 1, toneMapped: false })
    const face = new THREE.Mesh(new THREE.PlaneGeometry(1.06, 0.52), lm)
    face.position.set(x, topY, 0.19)
    face.userData.chipCanvas = c
    face.userData.chipTex = tex
    group.add(face)
    tokenMats.push(lm)
  }

  // STEP 2 — Dictionary Table W_E (middle) + Pulled-Out Horizontal Drawer!
  const tableGeo = new RoundedBoxGeometry(6.2, 2.04, 0.24, 1, 0.04)
  const tableBlock = createSolidModelBlock(tableGeo, pal.weight, pal.weightEdge, 1)
  tableBlock.group.position.set(0, 0.62, -0.05)
  group.add(tableBlock.group)

  const tableCanvas = document.createElement('canvas')
  tableCanvas.width = 1536; tableCanvas.height = 512
  paintDictionaryTable(tableCanvas, PROMPT_TOKENS[3], 3, isDark)
  const tableFaceTex = new THREE.CanvasTexture(tableCanvas)
  tableFaceTex.colorSpace = THREE.SRGBColorSpace
  const tableFaceMat = new THREE.MeshBasicMaterial({ map: tableFaceTex, transparent: true, opacity: 1, toneMapped: false })
  const tableFace = new THREE.Mesh(new THREE.PlaneGeometry(6.04, 1.92), tableFaceMat)
  tableFace.position.set(0, 0.62, 0.08)
  group.add(tableFace)

  // Pulled-out glowing drawer row (physically slides forward along +Z!)
  const drawerCanvas = document.createElement('canvas')
  drawerCanvas.width = 1536; drawerCanvas.height = 140
  paintDrawerFace(drawerCanvas, PROMPT_TOKENS[3], isDark)
  const drawerTex = new THREE.CanvasTexture(drawerCanvas)
  drawerTex.colorSpace = THREE.SRGBColorSpace
  const drawerBlock = createSolidModelBlock(
    new RoundedBoxGeometry(6.35, 0.54, 0.30, 1, 0.03),
    pal.plinthBase,
    pal.normEdge,
    1,
  )
  const drawerFaceMat = new THREE.MeshBasicMaterial({ map: drawerTex, transparent: true, opacity: 1, toneMapped: false })
  const drawerFace = new THREE.Mesh(new THREE.PlaneGeometry(6.22, 0.48), drawerFaceMat)
  drawerFace.position.z = 0.165
  drawerBlock.group.add(drawerFace)
  drawerBlock.group.position.set(0, 0.12, 0.25)
  group.add(drawerBlock.group)

  // Micro-caption right below table
  const capTex = makeTex(1400, 72, (ctx, cw, ch) => {
    ctx.font = `600 32px ${MONO}`
    ctx.fillStyle = isDark ? '#B9C4D6' : '#434A58'
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    ctx.fillText('1. Each word ID pulls its own row of 1,024 numbers from the table', cw / 2, ch / 2)
  })
  const captionMat = new THREE.MeshBasicMaterial({ map: capTex, transparent: true, opacity: 0.96, depthWrite: false, toneMapped: false })
  const captionMesh = new THREE.Mesh(new THREE.PlaneGeometry(5.6, 0.29), captionMat)
  captionMesh.position.set(0, -0.66, 0.2)
  group.add(captionMesh)

  // Pointer arrow from active top token down to active row on W_E left edge
  const pointerMat = new THREE.LineBasicMaterial({ color: pal.normAmber, transparent: true, opacity: 0.95 })
  const pointerLine = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(1.35, topY - 0.30, 0.22),
      new THREE.Vector3(1.35, 1.72, 0.22),
      new THREE.Vector3(-3.32, 1.72, 0.22),
      new THREE.Vector3(-3.32, 0.12, 0.55),
      new THREE.Vector3(-3.16, 0.12, 0.65),
    ]),
    pointerMat,
  )
  group.add(pointerLine)

  // Curved drop arrow from drawer down to Meaning Map
  const dropArrowMat = new THREE.LineBasicMaterial({ color: pal.activation, transparent: true, opacity: 0.95 })
  const dropArrowLine = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, -0.18, 0.65),
      new THREE.Vector3(0, -0.96, 0.32),
    ]),
    dropArrowMat,
  )
  group.add(dropArrowLine)

  // STEP 3 — Clearly Labeled Meaning Map (bottom)
  const mapBlock = createSolidModelBlock(
    new RoundedBoxGeometry(6.4, 1.88, 0.18, 1, 0.04),
    pal.panelBg,
    pal.panelEdge,
    1,
  )
  mapBlock.group.position.set(0, -1.92, 0)
  group.add(mapBlock.group)

  const mapCanvas = document.createElement('canvas')
  mapCanvas.width = 1536; mapCanvas.height = 450
  paintMeaningMap(mapCanvas, PROMPT_TOKENS[3], isDark)
  const mapTex = new THREE.CanvasTexture(mapCanvas)
  mapTex.colorSpace = THREE.SRGBColorSpace
  const mapFaceMat = new THREE.MeshBasicMaterial({ map: mapTex, transparent: true, opacity: 1, toneMapped: false })
  const mapFace = new THREE.Mesh(new THREE.PlaneGeometry(6.24, 1.76), mapFaceMat)
  mapFace.position.set(0, -1.92, 0.105)
  group.add(mapFace)

  group.visible = false
  return {
    group,
    tokenBlocks,
    tokenMats,
    tableBlock,
    tableFaceMat,
    tableFaceTex,
    tableCanvas,
    drawerBlock,
    drawerFaceMat,
    drawerTex,
    drawerCanvas,
    mapBlock,
    mapFaceMat,
    mapTex,
    mapCanvas,
    pointerMat,
    pointerLine,
    dropArrowMat,
    dropArrowLine,
    captionMat,
    drawerZ: 0.25,
    lastKey: '',
    update(t, op, scale, tokens, activeIdx, isDarkNow) {
      group.visible = op > 0.01
      if (!group.visible) return
      const pNow = isDarkNow ? SOLID_MODEL_COLORS.dark : SOLID_MODEL_COLORS.light
      group.scale.setScalar(scale)

      const list = (tokens.length > 0 ? tokens : PROMPT_TOKENS).slice(0, 5)
      const selIdx = Math.min(Math.max(0, activeIdx), list.length - 1)
      const activeTok = list[selIdx]
      const key = `${list.map(k => `${k.text}:${k.id}`).join('|')}|${selIdx}|${isDarkNow}`

      if (key !== this.lastKey) {
        this.lastKey = key
        this.drawerZ = 0.22 // Smooth slide-out animation when token changes!
        tokenBlocks.forEach((tb, i) => {
          const tok = list[i]
          const visible = Boolean(tok)
          tb.group.visible = visible
          const face = group.children.find(ch => (ch as THREE.Mesh).material === tokenMats[i]) as THREE.Mesh | undefined
          if (face) face.visible = visible
          if (visible && tok) {
            const isAct = i === selIdx
            tb.setColors(pNow.panelBg, isAct ? pNow.normEdge : pNow.panelEdge)
            if (face) {
              paintTokenChipTex(face.userData.chipCanvas as HTMLCanvasElement, tok, isAct, isDarkNow)
              ;(face.userData.chipTex as THREE.CanvasTexture).needsUpdate = true
            }
          }
        })
        paintDictionaryTable(tableCanvas, activeTok, 3, isDarkNow)
        tableFaceTex.needsUpdate = true
        paintDrawerFace(drawerCanvas, activeTok, isDarkNow)
        drawerTex.needsUpdate = true
        paintMeaningMap(mapCanvas, activeTok, isDarkNow)
        mapTex.needsUpdate = true

        const ax = -spanX * 0.5 + (selIdx / 4) * spanX
        const pts = [
          new THREE.Vector3(ax, topY - 0.30, 0.22),
          new THREE.Vector3(ax, 1.78, 0.22),
          new THREE.Vector3(-3.36, 1.78, 0.22),
          new THREE.Vector3(-3.36, 0.14, 0.58),
          new THREE.Vector3(-3.16, 0.14, 0.68),
        ]
        pointerLine.geometry.dispose()
        pointerLine.geometry = new THREE.BufferGeometry().setFromPoints(pts)
      }

      // Physical drawer pull-out slide along +Z
      const targetZ = 0.80 + Math.sin(t * 1.4) * 0.03
      this.drawerZ += (targetZ - this.drawerZ) * 0.14
      drawerBlock.group.position.z = this.drawerZ

      tokenBlocks.forEach(tb => tb.setOpacity(op))
      tokenMats.forEach(m => { m.opacity = op })
      tableBlock.setOpacity(op)
      tableFaceMat.opacity = op
      drawerBlock.setOpacity(op)
      drawerFaceMat.opacity = op
      mapBlock.setOpacity(op)
      mapFaceMat.opacity = op
      pointerMat.opacity = op * 0.96
      dropArrowMat.opacity = op * 0.92
      captionMat.opacity = op * 0.96
    },
    dispose() {
      tableFaceTex.dispose()
      drawerTex.dispose()
      mapTex.dispose()
      tokenMats.forEach(m => m.map?.dispose())
      captionMat.map?.dispose()
    },
  }
}

/* =========================================================================
 * 3. CHAPTER 04 — 100% SOLID RMSNorm 1 (ZERO Gradients! Label Left of Plate!)
 * ========================================================================= */
export interface SolidRMSNormRig {
  group: THREE.Group
  waferBlock: SolidModelBlock
  inBars: SolidModelBlock[]
  outBars: SolidModelBlock[]
  railBlocks: SolidModelBlock[]
  plusBlock: SolidModelBlock
  plusCrossMat: THREE.MeshBasicMaterial
  stemBlock: SolidModelBlock
  labelMat: THREE.MeshBasicMaterial
  leaderMat: THREE.LineBasicMaterial
  packets: OpticalPacketSystem
  update: (t: number, op: number, scale: number, isDark: boolean) => void
  dispose: () => void
}

export function buildSolidRMSNormRig(isDark: boolean): SolidRMSNormRig {
  const pal = isDark ? SOLID_MODEL_COLORS.dark : SOLID_MODEL_COLORS.light
  const group = new THREE.Group()
  const waferY = 0.22
  const mergePos = new THREE.Vector3(0.0, -2.02, 0)

  // Solid Tungsten Amber RMSNorm 1 wafer plate (matches real tower slabs!)
  const waferBlock = createSolidModelBlock(
    new RoundedBoxGeometry(3.60, 0.28, 1.15, 1, 0.04),
    pal.normAmber,
    pal.normEdge,
    1,
  )
  waferBlock.group.position.set(0.0, waferY, 0)
  group.add(waferBlock.group)

  // Crisp label cleanly to the LEFT of the plate (ZERO overlap with ANY vertical bar!)
  const lblTex = makeTex(480, 112, (ctx, w, h) => {
    ctx.clearRect(0, 0, w, h)
    ctx.font = `700 38px ${MONO}`
    ctx.fillStyle = isDark ? '#F4EFE6' : '#14161A'
    ctx.textAlign = 'right'
    ctx.textBaseline = 'middle'
    ctx.fillText('RMSNorm 1', w - 16, 36)
    ctx.font = `500 26px ${MONO}`
    ctx.fillStyle = isDark ? '#F7BC5C' : '#C47612'
    ctx.fillText('input_layernorm', w - 16, 78)
  })
  const labelMat = new THREE.MeshBasicMaterial({
    map: lblTex,
    transparent: true,
    opacity: 1,
    side: THREE.DoubleSide,
    depthWrite: false,
    toneMapped: false,
  })
  const labelMesh = new THREE.Mesh(new THREE.PlaneGeometry(2.0, 0.46), labelMat)
  labelMesh.position.set(-3.04, waferY, 0.15)
  group.add(labelMesh)

  const leaderMat = new THREE.LineBasicMaterial({ color: pal.normEdge, transparent: true, opacity: 0.9 })
  group.add(
    new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(-2.06, waferY, 0.15),
        new THREE.Vector3(-1.82, waferY, 0.15),
      ]),
      leaderMat,
    ),
  )

  // 5 Clean SOLID upper incoming bars (Amber spikes vs Cobalt normal channels — ZERO gradients!)
  const barGeo = new RoundedBoxGeometry(0.46, 1.0, 0.46, 1, 0.03)
  const inBars: SolidModelBlock[] = []
  const outBars: SolidModelBlock[] = []
  for (let c = 0; c < 5; c++) {
    const x = (c - 2) * 0.68
    const bIn = createSolidModelBlock(barGeo, c % 2 === 0 ? pal.normAmber : pal.weight, c % 2 === 0 ? pal.normEdge : pal.weightEdge, 1)
    bIn.group.position.set(x, waferY + 0.85, 0)
    group.add(bIn.group)
    inBars.push(bIn)

    const bOut = createSolidModelBlock(barGeo, pal.activation, pal.actEdge, 1)
    bOut.group.position.set(x, waferY - 0.60, 0)
    group.add(bOut.group)
    outBars.push(bOut)
  }

  // Solid Optical Teal-Cyan machined 45° Residual Bypass Rail
  const railX = 2.38
  const railPts = [
    new THREE.Vector3(0.0, 2.15, 0),
    new THREE.Vector3(2.04, 2.15, 0),
    new THREE.Vector3(railX, 1.81, 0),
    new THREE.Vector3(railX, -1.68, 0),
    new THREE.Vector3(2.04, -2.02, 0),
    mergePos.clone(),
  ]
  const railBlocks: SolidModelBlock[] = []
  for (let i = 0; i < railPts.length - 1; i++) {
    const a = railPts[i]
    const b = railPts[i + 1]
    const d = b.clone().sub(a)
    const len = d.length()
    const seg = createSolidModelBlock(
      new RoundedBoxGeometry(0.18, len + 0.08, 0.24, 1, 0.025),
      pal.activation,
      pal.actEdge,
      0.92,
    )
    seg.group.position.copy(a).addScaledVector(d, 0.5)
    seg.group.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.normalize())
    group.add(seg.group)
    railBlocks.push(seg)
  }

  // Vertical feeder lines straight into '+' block
  const feederMat = new THREE.LineBasicMaterial({ color: pal.actEdge, transparent: true, opacity: 0.65 })
  for (let c = 0; c < 5; c++) {
    const x = (c - 2) * 0.68
    group.add(
      new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(x, -0.92, 0),
          new THREE.Vector3(x * 0.45, -1.48, 0),
          mergePos.clone(),
        ]),
        feederMat,
      ),
    )
  }

  // Solid '+' merge junction block + output stem
  const plusBlock = createSolidModelBlock(
    new RoundedBoxGeometry(0.72, 0.72, 0.36, 1, 0.04),
    pal.activation,
    pal.actEdge,
    1,
  )
  plusBlock.group.position.copy(mergePos)
  group.add(plusBlock.group)

  const plusCrossMat = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 1 })
  const pH = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.065, 0.05), plusCrossMat)
  pH.position.set(mergePos.x, mergePos.y, 0.20)
  const pV = new THREE.Mesh(new THREE.BoxGeometry(0.065, 0.32, 0.05), plusCrossMat)
  pV.position.set(mergePos.x, mergePos.y, 0.20)
  group.add(pH, pV)

  const stemBlock = createSolidModelBlock(
    new RoundedBoxGeometry(2.5, 0.22, 0.48, 1, 0.03),
    pal.activation,
    pal.actEdge,
    1,
  )
  stemBlock.group.position.set(0, -2.56, 0)
  group.add(stemBlock.group)

  const packets = new OpticalPacketSystem(48, isDark)
  packets.setStreams(
    [
      {
        curve: new THREE.CatmullRomCurve3(railPts, false, 'centripetal', 0.12),
        color: new THREE.Color(pal.actEdge),
        speed: 0.44,
        packetCount: 5,
        radius: 0.058,
        weight: 1,
      },
    ],
    false,
  )
  group.add(packets.group)

  const baseHeights = [1.55, 0.62, 1.72, 0.74, 1.38]
  group.visible = false
  return {
    group,
    waferBlock,
    inBars,
    outBars,
    railBlocks,
    plusBlock,
    plusCrossMat,
    stemBlock,
    labelMat,
    leaderMat,
    packets,
    update(t, op, scale, isDarkNow) {
      group.visible = op > 0.01
      if (!group.visible) return
      const pNow = isDarkNow ? SOLID_MODEL_COLORS.dark : SOLID_MODEL_COLORS.light
      group.scale.setScalar(scale)

      waferBlock.setOpacity(op)
      plusBlock.setOpacity(op)
      stemBlock.setOpacity(op)
      plusCrossMat.opacity = op
      labelMat.opacity = op
      leaderMat.opacity = op * 0.9
      feederMat.opacity = op * 0.65
      railBlocks.forEach(rb => rb.setOpacity(op * 0.94))

      inBars.forEach((b, c) => {
        const h = baseHeights[c] + 0.18 * Math.sin(t * 2.3 + c * 1.2)
        b.group.scale.set(1, h, 1)
        b.group.position.y = waferY + 0.15 + h * 0.5
        const isSpike = h > 1.05
        b.setColors(isSpike ? pNow.normAmber : pNow.weight, isSpike ? pNow.normEdge : pNow.weightEdge)
        b.setOpacity(op)
      })
      outBars.forEach((b, c) => {
        const h = 0.78 + 0.03 * Math.sin(t * 1.4 + c)
        b.group.scale.set(1, h, 1)
        b.group.position.y = waferY - 0.15 - h * 0.5
        b.setOpacity(op)
      })
      packets.update(t, op)
    },
    dispose() {
      packets.dispose()
      labelMat.map?.dispose()
    },
  }
}

/* =========================================================================
 * 4. CHAPTER 05 — SQUARE CAMERA-FACING SOLID 5×5 ATTENTION CHAMBER!
 *    attentionGridGroup built in XY plane (+Z relief!) and tilted ONLY (-0.26, -0.14, 0)
 *    so ALL 25 solid tiles, arcs, RoPE ring, and Causal Mask are 100% readable!
 * ========================================================================= */
export interface SolidAttentionRig {
  group: THREE.Group
  gridGroup: THREE.Group
  qkvBlocks: SolidModelBlock[]
  qkvLabelMats: THREE.MeshBasicMaterial[]
  ropeRing: THREE.Mesh
  ropeMat: THREE.MeshBasicMaterial
  projPackets: OpticalPacketSystem
  tokenLabelMats: THREE.MeshBasicMaterial[]
  tokenAnchorMats: THREE.MeshBasicMaterial[]
  basePlate: SolidModelBlock
  tiles: Array<{ blk: SolidModelBlock; r: number; c: number }>
  maskWallMat: THREE.ShaderMaterial
  maskWall: THREE.Mesh
  gridAxisMats: THREE.MeshBasicMaterial[]
  packets: OpticalPacketSystem
  curMaskOp: number
  lastArcKey: string
  update: (t: number, op: number, scale: number, queryIdx: number, maskMode: MaskMode, headId: AttentionHeadId, isDark: boolean) => void
  dispose: () => void
}

function makeSimpleLabel(text: string, sub: string, subColor: string, isDark: boolean, w = 440, h = 104): THREE.CanvasTexture {
  return makeTex(w, h, (ctx, cw, ch) => {
    ctx.clearRect(0, 0, cw, ch)
    ctx.font = `700 32px ${MONO}`
    ctx.fillStyle = isDark ? '#F4EFE6' : '#14161A'
    ctx.textAlign = 'left'
    ctx.textBaseline = 'middle'
    ctx.fillText(text, 8, 34)
    if (sub) {
      ctx.font = `500 24px ${MONO}`
      ctx.fillStyle = subColor
      ctx.fillText(sub, 8, 74)
    }
  })
}

function makeTokBadge(text: string, isDark: boolean, isActive: boolean): THREE.CanvasTexture {
  return makeTex(256, 88, (ctx, w, h) => {
    ctx.fillStyle = isDark ? (isActive ? '#3A280C' : '#12161F') : (isActive ? '#FEF3C7' : '#FFFFFF')
    ctx.fillRect(0, 0, w, h)
    ctx.strokeStyle = isActive ? (isDark ? '#F7BC5C' : '#C47612') : (isDark ? '#58CFE3' : '#0E7C90')
    ctx.lineWidth = 8
    ctx.strokeRect(4, 4, w - 8, h - 8)
    ctx.font = `700 38px ${MONO}`
    ctx.fillStyle = isDark ? '#F4EFE6' : '#14161A'
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    ctx.fillText(text, w / 2, h / 2 + 2)
  })
}

export function buildSolidAttentionChamberRig(isDark: boolean): SolidAttentionRig {
  const pal = isDark ? SOLID_MODEL_COLORS.dark : SOLID_MODEL_COLORS.light
  const group = new THREE.Group()

  // Left Column: 3 SOLID Cobalt Blue W_Q / W_K / W_V wafers (true 2:1 ratio, generous air above each label!)
  const qkvX = -2.42
  const qkvZ = -0.25
  const qkvDefs = [
    { name: 'W_Q · Query', dim: '[2048, 1024]', y: 1.32, h: 1.06 },
    { name: 'W_K · Key', dim: '[1024, 1024]', y: -0.06, h: 0.56 },
    { name: 'W_V · Value', dim: '[1024, 1024]', y: -1.24, h: 0.56 },
  ]
  const qkvBlocks: SolidModelBlock[] = []
  const qkvLabelMats: THREE.MeshBasicMaterial[] = []
  const subCss = isDark ? '#6EA4F5' : '#173F8F'

  qkvDefs.forEach(def => {
    const blk = createSolidModelBlock(
      new RoundedBoxGeometry(1.88, def.h, 0.24, 1, 0.03),
      pal.weight,
      pal.weightEdge,
      1,
    )
    blk.group.position.set(qkvX, def.y, qkvZ)
    group.add(blk.group)
    qkvBlocks.push(blk)

    const lm = new THREE.MeshBasicMaterial({
      map: makeSimpleLabel(def.name, def.dim, subCss, isDark),
      transparent: true,
      opacity: 1,
      side: THREE.DoubleSide,
      depthWrite: false,
      toneMapped: false,
    })
    const lbl = new THREE.Mesh(new THREE.PlaneGeometry(1.66, 0.38), lm)
    lbl.position.set(qkvX - 0.12, def.y + def.h * 0.5 + 0.25, qkvZ + 0.20)
    lbl.renderOrder = 16
    group.add(lbl)
    qkvLabelMats.push(lm)
  })

  // ONE ultra-thin crisp solid Amber RoPE ring cleanly on the Q/K conduit!
  const ropeMat = new THREE.MeshBasicMaterial({ color: pal.normEdge, transparent: true, opacity: 0.95 })
  const ropeRing = new THREE.Mesh(new THREE.TorusGeometry(0.42, 0.022, 12, 72), ropeMat)
  const ropePos = new THREE.Vector3(-0.84, 0.62, -0.05)
  ropeRing.position.copy(ropePos)
  ropeRing.rotation.set(0.22, 0.38, 0)
  group.add(ropeRing)

  const projPackets = new OpticalPacketSystem(48, isDark)
  projPackets.setStreams(
    [
      {
        curve: new THREE.CatmullRomCurve3([
          new THREE.Vector3(qkvX + 0.96, 1.32, qkvZ + 0.04),
          new THREE.Vector3(ropePos.x, 0.84, ropePos.z),
          new THREE.Vector3(0.05, 0.65, 0.15),
        ]),
        color: new THREE.Color(pal.normEdge),
        speed: 0.52,
        packetCount: 3,
        radius: 0.036,
        weight: 0.9,
      },
      {
        curve: new THREE.CatmullRomCurve3([
          new THREE.Vector3(qkvX + 0.96, -0.06, qkvZ + 0.04),
          new THREE.Vector3(ropePos.x, 0.36, ropePos.z),
          new THREE.Vector3(0.05, 0.16, 0.15),
        ]),
        color: new THREE.Color(pal.actEdge),
        speed: 0.48,
        packetCount: 3,
        radius: 0.034,
        weight: 0.85,
      },
      {
        curve: new THREE.CatmullRomCurve3([
          new THREE.Vector3(qkvX + 0.96, -1.24, qkvZ + 0.04),
          new THREE.Vector3(-0.2, -1.10, 0.05),
          new THREE.Vector3(0.32, -0.98, 0.16),
        ]),
        color: new THREE.Color(pal.actEdge),
        speed: 0.44,
        packetCount: 2,
        radius: 0.032,
        weight: 0.78,
      },
    ],
    true,
    0.30,
  )
  group.add(projPackets.group)

  // Right Column: XY-Plane 5×5 Solid Attention Grid tilted squarely toward viewer (-0.26, -0.14, 0)!
  const gridCenter = new THREE.Vector3(1.88, -0.34, 0.16)
  const gridGroup = new THREE.Group()
  gridGroup.position.copy(gridCenter)
  gridGroup.rotation.set(-0.26, -0.14, 0)
  group.add(gridGroup)

  const gridSize = 3.05
  const cellStep = gridSize / 5
  const basePlate = createSolidModelBlock(
    new RoundedBoxGeometry(gridSize + 0.30, gridSize + 0.30, 0.16, 1, 0.03),
    pal.plinthBase,
    pal.plinthEdge,
    1,
  )
  basePlate.group.position.z = -0.09
  gridGroup.add(basePlate.group)

  // 25 solid raised beveled tiles facing +Z directly toward the camera!
  const tileGeo = new RoundedBoxGeometry(cellStep * 0.84, cellStep * 0.84, 1.0, 1, 0.03)
  const tiles: SolidAttentionRig['tiles'] = []
  for (let r = 0; r < 5; r++) {
    for (let c = 0; c < 5; c++) {
      const blk = createSolidModelBlock(tileGeo, pal.mutedTile, pal.mutedEdge, 1, { edgeOpacity: 0.82 })
      blk.group.position.set((c - 2) * cellStep, (2 - r) * cellStep, 0.08)
      blk.group.scale.set(1, 1, 0.14)
      gridGroup.add(blk.group)
      tiles.push({ blk, r, c })
    }
  }

  // Row/Col micro-axis labels framing the square 5×5 matrix cleanly
  const gridAxisMats: THREE.MeshBasicMaterial[] = []
  PROMPT_TOKENS.forEach((tok, i) => {
    const rTex = makeTex(190, 56, (ctx, w, h) => {
      ctx.font = `600 30px ${MONO}`
      ctx.fillStyle = isDark ? '#B9C4D6' : '#434A58'
      ctx.textAlign = 'right'; ctx.textBaseline = 'middle'
      ctx.fillText(tok.text, w - 10, h / 2)
    })
    const rm = new THREE.MeshBasicMaterial({ map: rTex, transparent: true, opacity: 1, depthWrite: false, toneMapped: false })
    const rMesh = new THREE.Mesh(new THREE.PlaneGeometry(0.68, 0.20), rm)
    rMesh.position.set(-gridSize * 0.5 - 0.54, (2 - i) * cellStep, 0.06)
    gridGroup.add(rMesh)
    gridAxisMats.push(rm)
  })

  // Solid Dark-Graphite Hatched Causal Mask Plate with crisp 45° lines + "MASKED" tag!
  const maskWallMat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    uniforms: {
      uMaskMode: { value: 0.0 },
      uOpacity: { value: 0.90 },
      uHatchCol: { value: new THREE.Color(pal.normAmber) },
      uBgCol: { value: new THREE.Color(pal.maskBg) },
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
        float hatch = smoothstep(0.45, 0.55, abs(fract((vUv.x + vUv.y) * 14.0) - 0.5) * 2.0);
        float bx = smoothstep(0.0, 0.04, fract(col)) * smoothstep(0.0, 0.04, 1.0 - fract(col));
        float by = smoothstep(0.0, 0.04, fract(row)) * smoothstep(0.0, 0.04, 1.0 - fract(row));
        float rim = 1.0 - bx * by;
        vec3 rgb = mix(uBgCol, uHatchCol, hatch * 0.34 + rim * 0.32);
        gl_FragColor = vec4(rgb, masked * uOpacity);
      }
    `,
  })
  const maskWall = new THREE.Mesh(new THREE.PlaneGeometry(gridSize, gridSize), maskWallMat)
  maskWall.position.z = 0.24
  maskWall.renderOrder = 14
  gridGroup.add(maskWall)

  // 5 Top Token Chips + 3D Curved Spotlight Arcs directly above the grid!
  const railY = 1.62
  const railZ = 0.16
  const railSpan = gridSize * 0.82
  const tokenLabelMats: THREE.MeshBasicMaterial[] = []
  const tokenAnchorMats: THREE.MeshBasicMaterial[] = []
  const aGeo = new THREE.BoxGeometry(0.14, 0.14, 0.14)
  PROMPT_TOKENS.forEach((tok, i) => {
    const tx = gridCenter.x - railSpan * 0.5 + (i / 4) * railSpan
    const isDef = i === 4
    const am = new THREE.MeshBasicMaterial({ color: isDef ? pal.normEdge : pal.actEdge, transparent: true, opacity: 1 })
    const node = new THREE.Mesh(aGeo, am)
    node.position.set(tx, railY, railZ)
    group.add(node)
    tokenAnchorMats.push(am)

    const lm = new THREE.MeshBasicMaterial({
      map: makeTokBadge(tok.text, isDark, isDef),
      transparent: true,
      opacity: 1,
      side: THREE.DoubleSide,
      depthWrite: false,
      toneMapped: false,
    })
    const lbl = new THREE.Mesh(new THREE.PlaneGeometry(0.58, 0.20), lm)
    lbl.position.set(tx, railY - 0.19, railZ + 0.14)
    lbl.renderOrder = 16
    group.add(lbl)
    tokenLabelMats.push(lm)
  })

  const packets = new OpticalPacketSystem(96, isDark)
  group.add(packets.group)
  group.visible = false

  return {
    group,
    gridGroup,
    qkvBlocks,
    qkvLabelMats,
    ropeRing,
    ropeMat,
    projPackets,
    tokenLabelMats,
    tokenAnchorMats,
    basePlate,
    tiles,
    maskWallMat,
    maskWall,
    gridAxisMats,
    packets,
    curMaskOp: 0.90,
    lastArcKey: '',
    update(t, op, scale, queryIdx, maskMode, headId, isDarkNow) {
      group.visible = op > 0.01
      if (!group.visible) return
      const pNow = isDarkNow ? SOLID_MODEL_COLORS.dark : SOLID_MODEL_COLORS.light
      group.scale.setScalar(scale)

      ropeRing.rotation.z = t * 0.34
      ropeMat.opacity = op * 0.95
      qkvBlocks.forEach(b => b.setOpacity(op))
      qkvLabelMats.forEach(m => { m.opacity = op })
      basePlate.setOpacity(op)
      gridAxisMats.forEach(m => { m.opacity = op })
      tokenAnchorMats.forEach(m => { m.opacity = op })
      tokenLabelMats.forEach(m => { m.opacity = op })

      const targetMaskOp = maskMode === 'bidirectional' ? 0 : 0.88
      this.curMaskOp += (targetMaskOp - this.curMaskOp) * 0.15
      maskWallMat.uniforms.uMaskMode.value = maskMode === 'causal' ? 0 : maskMode === 'bidirectional' ? 1 : 2
      maskWallMat.uniforms.uOpacity.value = this.curMaskOp * op
      maskWall.visible = this.curMaskOp * op > 0.02
      maskWall.position.z = 0.24 + (1 - this.curMaskOp / 0.88) * 0.35

      const qClamped = Math.min(4, Math.max(0, queryIdx))
      tiles.forEach(tl => {
        const rowP = computeAct4RowPercents(tl.r, maskMode, headId)
        const wt = rowP.weights[tl.c]
        const isAct = tl.r === qClamped
        const d = wt === null ? 0.06 : 0.10 + wt * 0.42
        tl.blk.group.scale.set(1, 1, d)
        tl.blk.group.position.z = d * 0.5
        if (wt === null) {
          tl.blk.setColors(pNow.mutedTile, pNow.mutedEdge)
          tl.blk.setOpacity(op * 0.52)
        } else {
          const hot = isAct && wt > 0.20
          tl.blk.setColors(
            hot ? pNow.normAmber : wt > 0.24 ? pNow.weight : pNow.activation,
            hot ? pNow.normEdge : wt > 0.24 ? pNow.weightEdge : pNow.actEdge,
          )
          tl.blk.setOpacity(op * (isAct ? 1.0 : 0.88))
        }
      })

      const key = `${qClamped}|${maskMode}|${headId}|${isDarkNow}`
      if (this.lastArcKey !== key) {
        this.lastArcKey = key
        const row = computeAct4RowPercents(qClamped, maskMode, headId)
        const streams: StreamDef[] = []
        const xQ = gridCenter.x - railSpan * 0.5 + (qClamped / 4) * railSpan
        for (let k = 0; k < 5; k++) {
          const wt = row.weights[k]
          if (wt === null) continue
          const xK = gridCenter.x - railSpan * 0.5 + (k / 4) * railSpan
          const hArc = 0.44 + Math.abs(qClamped - k) * 0.24
          const curve = new THREE.CatmullRomCurve3([
            new THREE.Vector3(xQ, railY + 0.08, railZ),
            new THREE.Vector3((xQ + xK) * 0.5, railY + hArc, railZ + 0.26),
            new THREE.Vector3(xK, railY + 0.08, railZ),
          ])
          streams.push({
            curve,
            color: new THREE.Color(wt > 0.22 ? pNow.normEdge : pNow.actEdge),
            speed: 0.46 + wt * 0.34,
            packetCount: Math.max(2, Math.round(2 + wt * 4)),
            radius: 0.032 + wt * 0.044,
            weight: Math.max(0.32, wt),
          })
        }
        packets.setStreams(streams, true, 0.42)
        tokenAnchorMats.forEach((m, i) => {
          m.color.setHex(i === qClamped ? pNow.normEdge : pNow.actEdge)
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
      gridAxisMats.forEach(m => m.map?.dispose())
    },
  }
}

/* =========================================================================
 * 5. CHAPTER 07 — SOLID Tungsten Amber "Paris" + Teal-Cyan / Cobalt Monoliths
 *    on Solid Matte Graphite Plinth (ZERO red wireframe! ZERO blue board!)
 * ========================================================================= */
export interface SolidLogitSkylineRig {
  group: THREE.Group
  plinthBlock: SolidModelBlock
  cols: SolidModelBlock[]
  badges: Array<{ mesh: THREE.Mesh; mat: THREE.MeshBasicMaterial; canvas: HTMLCanvasElement; tex: THREE.CanvasTexture }>
  microBars: THREE.InstancedMesh
  microMat: THREE.MeshBasicMaterial
  waferOrb: THREE.Mesh
  waferOrbMat: THREE.MeshBasicMaterial
  lastTemp: number
  curHeights: number[]
  lastPulse: number
  orbStart: number
  update: (t: number, op: number, scale: number, extrude: number, temp: number, loopPulse: number, camera: THREE.Camera, isDark: boolean) => void
  dispose: () => void
}

function paintSolidBadge(canvas: HTMLCanvasElement, token: string, pct: number, accentCss: string, isDark: boolean) {
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  ctx.clearRect(0, 0, canvas.width, canvas.height)
  ctx.fillStyle = isDark ? '#12161F' : '#FFFFFF'
  ctx.fillRect(10, 8, canvas.width - 20, canvas.height - 24)
  ctx.fillStyle = accentCss
  ctx.fillRect(10, canvas.height - 16, canvas.width - 20, 5)
  ctx.fillRect(canvas.width / 2 - 2, canvas.height - 11, 4, 10)
  ctx.font = `700 42px ${MONO}`
  ctx.fillStyle = isDark ? '#F4EFE6' : '#14161A'
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.fillText(`${token} · ${pct.toFixed(1)}%`, canvas.width / 2, (canvas.height - 16) / 2 + 6)
}

export function buildSolidLogitSkylineRig(isDark: boolean): SolidLogitSkylineRig {
  const pal = isDark ? SOLID_MODEL_COLORS.dark : SOLID_MODEL_COLORS.light
  const group = new THREE.Group()

  // Solid Matte Dark-Graphite base plinth (NOT bright blue wireframe!)
  const plinthBlock = createSolidModelBlock(
    new RoundedBoxGeometry(8.6, 0.28, 4.4, 1, 0.04),
    pal.plinthBase,
    pal.plinthEdge,
    1,
  )
  plinthBlock.group.position.set(0.35, -0.14, -1.2)
  group.add(plinthBlock.group)

  // 5 Solid Model-Matched Architectural Monoliths!
  // Paris = Solid Tungsten Amber | a & known = Solid Teal-Cyan | located & the = Solid Cobalt Blue
  const colGeo = new RoundedBoxGeometry(1, 1, 1, 1, 0.03)
  const preds = computeSoftmaxLogits(1.0)
  const cols: SolidModelBlock[] = []
  const badges: SolidLogitSkylineRig['badges'] = []

  const getColColors = (i: number) => {
    if (i === 0) return { fill: pal.normAmber, edge: pal.normEdge, css: isDark ? '#F7BC5C' : '#C47612' }
    if (i <= 2) return { fill: pal.activation, edge: pal.actEdge, css: isDark ? '#58CFE3' : '#0E7C90' }
    return { fill: pal.weight, edge: pal.weightEdge, css: isDark ? '#6EA4F5' : '#255CC2' }
  }

  preds.forEach((p, i) => {
    const isTop = i === 0
    const cc = getColColors(i)
    const blk = createSolidModelBlock(colGeo, cc.fill, cc.edge, 1, { edgeOpacity: 0.85 })
    group.add(blk.group)
    cols.push(blk)

    const canvas = document.createElement('canvas')
    canvas.width = 460; canvas.height = 104
    paintSolidBadge(canvas, p.token, p.pct, cc.css, isDark)
    const tex = new THREE.CanvasTexture(canvas)
    tex.colorSpace = THREE.SRGBColorSpace
    const bMat = new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: 0, side: THREE.DoubleSide, depthWrite: false, depthTest: false, toneMapped: false })
    const bMesh = new THREE.Mesh(new THREE.PlaneGeometry(isTop ? 1.94 : 1.24, isTop ? 0.44 : 0.28), bMat)
    bMesh.renderOrder = 18
    group.add(bMesh)
    badges.push({ mesh: bMesh, mat: bMat, canvas, tex })
  })

  // 600 low solid matte-slate receding vocabulary horizon bars (ZERO blue neon dots!)
  const hCount = 600
  const microMat = new THREE.MeshBasicMaterial({
    color: pal.mutedTile,
    transparent: true,
    opacity: 0.72,
  })
  const microBars = new THREE.InstancedMesh(new THREE.BoxGeometry(0.08, 1, 0.08), microMat, hCount)
  const dummy = new THREE.Object3D()
  for (let i = 0; i < hCount; i++) {
    const col = i % 50
    const row = Math.floor(i / 50)
    const x = 0.35 + (col - 24.5) * 0.16
    const z = -1.0 - row * 0.19
    const h = (0.04 + Math.abs(Math.sin(i * 1.91 + row * 0.7)) * 0.28) * Math.exp(-row * 0.11)
    dummy.position.set(x, h * 0.5, z)
    dummy.scale.set(1, h, 1)
    dummy.updateMatrix()
    microBars.setMatrixAt(i, dummy.matrix)
  }
  microBars.instanceMatrix.needsUpdate = true
  group.add(microBars)

  // Solid Tungsten Amber rectangular wafer orb for "Run Next-Word Loop ▶"
  const waferOrbMat = new THREE.MeshBasicMaterial({ color: pal.normAmber, transparent: true, opacity: 0 })
  const waferOrb = new THREE.Mesh(new THREE.BoxGeometry(0.72, 0.18, 0.34), waferOrbMat)
  waferOrb.visible = false
  group.add(waferOrb)

  group.visible = false
  return {
    group,
    plinthBlock,
    cols,
    badges,
    microBars,
    microMat,
    waferOrb,
    waferOrbMat,
    lastTemp: -1,
    curHeights: [3.2, 0.6, 0.4, 0.35, 0.3],
    lastPulse: 0,
    orbStart: -10,
    update(t, op, scale, extrude, temp, loopPulse, camera, isDarkNow) {
      group.visible = op > 0.01
      if (!group.visible) return
      group.scale.setScalar(scale)

      const livePreds = computeSoftmaxLogits(temp)
      const xs = [-2.55, -0.9, 0.5, 1.9, 3.3]
      const repaint = Math.abs(this.lastTemp - temp) > 0.005
      const ext = THREE.MathUtils.clamp(extrude, 0.02, 1.0)

      plinthBlock.setOpacity(op)
      microMat.opacity = op * 0.72

      livePreds.forEach((p, i) => {
        const isTop = i === 0
        const targetH = Math.max(0.24, p.prob * 4.45)
        this.curHeights[i] += (targetH - this.curHeights[i]) * 0.16
        const h = Math.max(0.06, this.curHeights[i] * ext)
        const w = isTop ? 0.96 : 0.66
        const d = isTop ? 0.70 : 0.54
        cols[i].group.scale.set(w, h, d)
        cols[i].group.position.set(xs[i], h * 0.5, isTop ? 0.20 : 0.0)
        cols[i].setOpacity(op)

        const badgeLift = isTop ? 0.38 : (i % 2 === 0 && h < 0.7 ? 0.48 : 0.28)
        badges[i].mesh.position.set(xs[i], h + badgeLift, isTop ? 0.20 : 0.0)
        badges[i].mesh.quaternion.copy(camera.quaternion)
        badges[i].mat.opacity = op * THREE.MathUtils.smoothstep(ext, 0.20, 0.72)
        if (repaint) {
          const css = i === 0 ? (isDarkNow ? '#F7BC5C' : '#C47612') : i <= 2 ? (isDarkNow ? '#58CFE3' : '#0E7C90') : (isDarkNow ? '#6EA4F5' : '#255CC2')
          paintSolidBadge(badges[i].canvas, p.token, p.pct, css, isDarkNow)
          badges[i].tex.needsUpdate = true
        }
      })

      if (loopPulse !== this.lastPulse) {
        this.lastPulse = loopPulse
        this.orbStart = t
      }
      const orbAge = t - this.orbStart
      if (orbAge >= 0 && orbAge < 0.62) {
        waferOrb.visible = true
        const frac = orbAge / 0.62
        waferOrb.position.set(xs[0], this.curHeights[0] * ext + frac * 4.0, 0.20)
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

/* =========================================================================
 * 6. CHAPTER 06A — Solid MLP 3× Prism + Solid Amber SiLU Bars + MoE Bays
 * ========================================================================= */
export interface SolidMLPRig {
  group: THREE.Group
  denseGroup: THREE.Group
  moeGroup: THREE.Group
  siluBars: SolidModelBlock[]
  densePackets: OpticalPacketSystem
  moePackets: OpticalPacketSystem
  expertBlocks: SolidModelBlock[]
  routerBlock: SolidModelBlock
  update: (t: number, op: number, isMoe: boolean, moeTokIdx: number, isDark: boolean) => void
  dispose: () => void
}

export function buildSolidMLPRig(reg: ShowcaseResources, ffnBox: THREE.Box3, isDark: boolean): SolidMLPRig {
  const pal = isDark ? SOLID_MODEL_COLORS.dark : SOLID_MODEL_COLORS.light
  const group = new THREE.Group()
  const c = ffnBox.getCenter(new THREE.Vector3())
  const sz = ffnBox.getSize(new THREE.Vector3())
  group.position.set(c.x, c.y, ffnBox.max.z + 3.2)

  const denseGroup = new THREE.Group()
  const moeGroup = new THREE.Group()
  group.add(denseGroup, moeGroup)

  const halfW = Math.max(16, sz.x * 0.55)
  const halfH = Math.max(10, sz.y * 0.48)

  // Solid Tungsten Amber SiLU gate slots (ZERO gradient wash!)
  const siluBars: SolidModelBlock[] = []
  const bGeo = reg.trackGeo(new RoundedBoxGeometry(2.1, 2.2, 0.9, 1, 0.12))
  for (let i = 0; i < 12; i++) {
    const sb = createSolidModelBlock(bGeo, pal.normAmber, pal.normEdge, 0.95)
    sb.group.position.set((i - 5.5) * 3.1, 0, 0.4)
    denseGroup.add(sb.group)
    siluBars.push(sb)
  }

  const densePackets = new OpticalPacketSystem(96, isDark)
  const fStreams: StreamDef[] = []
  for (let i = 0; i < 8; i++) {
    const f = (i - 3.5) / 3.5
    fStreams.push({
      curve: new THREE.CatmullRomCurve3([
        new THREE.Vector3(f * (halfW * 0.33), halfH, 0.6),
        new THREE.Vector3(f * halfW, 2.2, 1.4),
        new THREE.Vector3(f * halfW, -2.2, 1.4),
        new THREE.Vector3(f * (halfW * 0.33), -halfH, 0.6),
      ]),
      color: new THREE.Color(i % 2 === 0 ? pal.actEdge : pal.normEdge),
      speed: 0.54 + (i % 3) * 0.06,
      packetCount: 4,
      radius: 0.48,
      weight: 0.9,
    })
  }
  densePackets.setStreams(fStreams, true, 0.38)
  denseGroup.add(densePackets.group)

  const expertBlocks: SolidModelBlock[] = []
  const expGeo = reg.trackGeo(new RoundedBoxGeometry(4.4, 9.6, 2.2, 1, 0.18))
  for (let e = 0; e < 8; e++) {
    const blk = createSolidModelBlock(expGeo, pal.mutedTile, pal.mutedEdge, 0.5)
    blk.group.position.set((e - 3.5) * 5.6, -2.5, 0)
    moeGroup.add(blk.group)
    expertBlocks.push(blk)
  }
  const routerBlock = createSolidModelBlock(
    reg.trackGeo(new RoundedBoxGeometry(8.4, 2.2, 2.2, 1, 0.18)),
    pal.normAmber,
    pal.normEdge,
    0.98,
  )
  routerBlock.group.position.set(0, 7.6, 0.4)
  moeGroup.add(routerBlock.group)
  moeGroup.position.set(0, -1.2, 11.5)

  const moePackets = new OpticalPacketSystem(64, isDark)
  moeGroup.add(moePackets.group)
  let lastMoeKey = -1

  group.visible = false
  return {
    group,
    denseGroup,
    moeGroup,
    siluBars,
    densePackets,
    moePackets,
    expertBlocks,
    routerBlock,
    update(t, op, isMoe, moeTokIdx, isDarkNow) {
      group.visible = op > 0.01
      if (!group.visible) return
      const pNow = isDarkNow ? SOLID_MODEL_COLORS.dark : SOLID_MODEL_COLORS.light
      denseGroup.visible = !isMoe
      moeGroup.visible = isMoe
      if (!isMoe) {
        siluBars.forEach((sb, i) => {
          const on = Math.sin(t * 2.0 + i * 0.9) > -0.15
          sb.setColors(on ? pNow.normAmber : pNow.mutedTile, on ? pNow.normEdge : pNow.mutedEdge)
          sb.setOpacity(op * (on ? 0.96 : 0.42))
        })
        densePackets.update(t, op)
      } else {
        const pairA = (moeTokIdx * 2 + 1) % 8
        const pairB = (moeTokIdx * 2 + 4) % 8
        routerBlock.setOpacity(op)
        expertBlocks.forEach((blk, i) => {
          const active = i === pairA || i === pairB
          blk.setColors(active ? pNow.normAmber : pNow.mutedTile, active ? pNow.normEdge : pNow.mutedEdge)
          blk.setOpacity(op * (active ? 0.96 : 0.42))
        })
        if (lastMoeKey !== moeTokIdx) {
          lastMoeKey = moeTokIdx
          moePackets.setStreams(
            [pairA, pairB].map(ei => ({
              curve: new THREE.CatmullRomCurve3([
                new THREE.Vector3(0, 6.6, 0.8),
                new THREE.Vector3((ei - 3.5) * 2.8, 4.0, 1.4),
                new THREE.Vector3((ei - 3.5) * 5.6, 2.2, 0.4),
              ]),
              color: new THREE.Color(pNow.normEdge),
              speed: 0.65,
              packetCount: 4,
              radius: 0.52,
              weight: 1,
            })),
            true,
            0.5,
          )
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
