import * as THREE from 'three'
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js'
import { loadFullWall, num, type FilmData } from './filmData'
import {
  ATTN, CELL, CELL_POS, FLOORS, SUM_POS, clamp01, floorY, mix, shotAt, stateAt, type FilmState,
} from './filmScript'
import { DARK, LIGHT, type FilmPalette } from './filmPalette'
import { SLAB_FRAG, SLAB_VERT, WALL_FRAG, WALL_VERT } from './filmShaders'

const FOV = 32
const GLYPHS = '0123456789.,+\u2212'
const SANS = 'Inter, system-ui, sans-serif'
const MONO = '"IBM Plex Mono", ui-monospace, Menlo, monospace'
/** Columns around the followed weight whose numbers are legible in slide 19. */
const LEGIBLE = 6

const raw = (hex: string) => {
  const v = parseInt(hex.slice(1), 16)
  return new THREE.Vector3((v >> 16) / 255, ((v >> 8) & 255) / 255, (v & 255) / 255)
}

/** A name placed over the 3D by the page, so type stays sharp at any zoom. */
export interface StageMark { id: string; x: number; y: number; show: number }

interface Label { mesh: THREE.Mesh; mat: THREE.MeshBasicMaterial }
interface Slab { mesh: THREE.Mesh; u: Record<string, THREE.IUniform> }

export class FilmStage {
  private renderer: THREE.WebGLRenderer
  private scene = new THREE.Scene()
  private root = new THREE.Group()
  private camera = new THREE.PerspectiveCamera(FOV, 1, 0.1, 4000)
  private trash: Array<{ dispose(): void }> = []
  private size = { w: 1, h: 1 }
  private disposed = false
  private lastT = 0

  private floors: Slab[][] = []
  private ends: Slab[] = []
  private river!: Slab
  private walls: Array<{ mesh: THREE.Mesh; u: Record<string, THREE.IUniform>; home: THREE.Vector3; delay: number }> = []
  private spark!: THREE.Sprite
  private exact!: Label
  private bits: Array<Label & { x: number }> = []
  private bitNames: Label[] = []
  private strips!: { x: THREE.InstancedMesh; w: THREE.InstancedMesh; p: THREE.InstancedMesh }
  private rigTexts: Array<Label & { col: number; kind: 'x' | 'w' | 'p' | 'times' | 'equals' }> = []
  private sum!: Label
  private orb!: THREE.Sprite
  private outputs!: { mesh: THREE.Mesh; u: Record<string, THREE.IUniform> }
  private products: number[]
  private point = new THREE.Vector3()
  private full: Uint8Array | null = null
  private paint: FilmPalette
  marks: StageMark[] = []

  constructor(private host: HTMLElement, private data: FilmData, light = false) {
    this.paint = light ? LIGHT : DARK
    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' })
    host.appendChild(this.renderer.domElement)
    this.scene.add(this.root)
    this.products = data.film.one.x.map((x, i) => x * data.film.one.w[i])
    this.build()
    this.resize()
    loadFullWall().then(bytes => {
      if (this.disposed) return
      this.full = bytes
      this.showFullWall()
      this.render(this.lastT)
    }).catch(() => { /* the averaged picture stays in place */ })
  }

  /** Repaint for the light or dark theme. The WebGL context and the moment of the film are kept. */
  setLight(light: boolean) {
    if (light === this.paint.light) return
    this.paint = light ? LIGHT : DARK
    for (const item of this.trash) item.dispose()
    this.trash = []
    this.root.clear()
    this.floors = []
    this.rigTexts = []
    this.build()
    this.render(this.lastT)
  }

  private build() {
    this.renderer.setClearColor(this.paint.bg, 1)
    this.buildTower()
    this.buildWalls()
    this.buildCell()
    this.buildRow()
    this.showFullWall()
  }

  private showFullWall() {
    if (!this.full) return
    const u = this.walls[0].u
    u.uFine.value = this.bytesTexture(this.full, 1024, 2048)
    u.uHasFine.value = 1
  }

  /* ---------- Small helpers ---------- */

  private keep<T extends { dispose(): void }>(item: T): T {
    this.trash.push(item)
    return item
  }

  private bytesTexture(bytes: Uint8Array, w: number, h: number, linear = false): THREE.DataTexture {
    const tex = this.keep(new THREE.DataTexture(bytes, w, h, THREE.RedFormat, THREE.UnsignedByteType))
    tex.minFilter = tex.magFilter = linear ? THREE.LinearFilter : THREE.NearestFilter
    tex.unpackAlignment = 1
    tex.needsUpdate = true
    return tex
  }

  private slab(w: number, h: number, d: number, color: string, lines: [number, number], opacity = 1): Slab {
    const u: Record<string, THREE.IUniform> = {
      uSize: { value: new THREE.Vector3(w, h, d) },
      uColor: { value: raw(color) },
      uFlash: { value: raw(this.paint.cyan) },
      uBg: { value: raw(this.paint.bg) },
      uPaper: { value: this.paint.light ? 1 : 0 },
      uLines: { value: new THREE.Vector2(...lines) },
      uLight: { value: 1 }, uGlow: { value: 0 }, uOpacity: { value: opacity },
    }
    const mat = this.keep(new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3, vertexShader: SLAB_VERT, fragmentShader: SLAB_FRAG, uniforms: u, transparent: true,
    }))
    const geo = this.keep(new RoundedBoxGeometry(w, h, d, 2, Math.min(w, h, d) * 0.16))
    const mesh = new THREE.Mesh(geo, mat)
    this.root.add(mesh)
    return { mesh, u }
  }

  private label(text: string, width: number, height: number, opts: { color?: string; font?: string; px?: number; bg?: string; ink?: string } = {}): Label {
    const px = opts.px ?? 128
    const canvas = document.createElement('canvas')
    canvas.height = px
    canvas.width = Math.min(2048, Math.round((px * width) / height))
    const ctx = canvas.getContext('2d')!
    if (opts.bg) {
      ctx.fillStyle = opts.bg
      ctx.beginPath()
      ctx.roundRect(0, 0, canvas.width, canvas.height, px * 0.12)
      ctx.fill()
    }
    ctx.fillStyle = opts.ink ?? opts.color ?? this.paint.ink
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    let fontPx = px * 0.74
    ctx.font = `500 ${fontPx}px ${opts.font ?? SANS}`
    const wide = ctx.measureText(text).width
    if (wide > canvas.width * 0.92) {
      fontPx *= (canvas.width * 0.92) / wide
      ctx.font = `500 ${fontPx}px ${opts.font ?? SANS}`
    }
    ctx.fillText(text, canvas.width / 2, canvas.height * 0.53)
    const tex = this.keep(new THREE.CanvasTexture(canvas))
    tex.colorSpace = THREE.SRGBColorSpace
    tex.anisotropy = 4
    const mat = this.keep(new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthTest: false, depthWrite: false, toneMapped: false }))
    const mesh = new THREE.Mesh(this.keep(new THREE.PlaneGeometry(width, height)), mat)
    mesh.renderOrder = 30
    this.root.add(mesh)
    return { mesh, mat }
  }

  private glow(color: string): THREE.Sprite {
    const canvas = document.createElement('canvas')
    canvas.width = canvas.height = 128
    const ctx = canvas.getContext('2d')!
    const g = ctx.createRadialGradient(64, 64, 0, 64, 64, 64)
    // A white core glows on black. On paper the light needs a solid centre instead.
    g.addColorStop(0, this.paint.light ? color : '#FFFFFF')
    g.addColorStop(this.paint.light ? 0.16 : 0.1, color)
    g.addColorStop(this.paint.light ? 0.19 : 0.24, `${color}66`)
    g.addColorStop(1, `${color}00`)
    ctx.fillStyle = g
    ctx.fillRect(0, 0, 128, 128)
    const tex = this.keep(new THREE.CanvasTexture(canvas))
    tex.colorSpace = THREE.SRGBColorSpace
    const mat = this.keep(new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false, depthWrite: false, toneMapped: false }))
    const sprite = new THREE.Sprite(mat)
    sprite.renderOrder = 40
    this.root.add(sprite)
    return sprite
  }

  /* ---------- Building ---------- */

  private buildTower() {
    const { blue: BLUE, deepBlue: DEEP_BLUE, cyan: CYAN, amberFill } = this.paint
    const table = this.slab(143.5, 22, 26, BLUE, [18, 3])
    table.mesh.position.set(-82, floorY(0) + 24, 0)
    const last = this.slab(143.5, 22, 26, BLUE, [18, 3])
    last.mesh.position.set(-82, floorY(FLOORS - 1) - 24, 0)
    this.ends = [table, last]
    for (let i = 0; i < FLOORS; i++) {
      const attn = this.slab(46, 5.4, 26, BLUE, [8, 1])
      const mlp = this.slab(79.6, 5.4, 26, DEEP_BLUE, [12, 1])
      attn.mesh.position.set(ATTN.x, floorY(i), 0)
      mlp.mesh.position.set(-102, floorY(i), 0)
      this.floors.push([attn, mlp])
    }
    this.river = this.slab(9, 316, 9, CYAN, [1, 40], 0.5)
    this.river.mesh.position.set(0, 0, 0)
    ;(this.river.mesh.material as THREE.ShaderMaterial).depthWrite = false
    this.spark = this.glow(amberFill)
  }

  private wall(over: Uint8Array, cols: number, rows: number, w: number, h: number) {
    const { paint } = this
    const u: Record<string, THREE.IUniform> = {
      uOver: { value: this.bytesTexture(over, cols / 8, rows / 8, true) },
      uFine: { value: null }, uChars: { value: null }, uGlyphs: { value: null },
      uCells: { value: new THREE.Vector2(cols, rows) },
      uTarget: { value: new THREE.Vector2(-1, -1) }, uTile: { value: new THREE.Vector2(-999, -999) },
      uHasFine: { value: 0 }, uOpacity: { value: 1 }, uDim: { value: 1 }, uFlip: { value: 0 }, uSolo: { value: 0 },
      uExact: { value: 0 }, uRowFocus: { value: 0 }, uFire: { value: 0 }, uGlyphCount: { value: GLYPHS.length },
      uBg: { value: raw(paint.bg) }, uLow: { value: raw(paint.wallLow) }, uHigh: { value: raw(paint.wallHigh) },
      uNegative: { value: raw(paint.wallNegative) }, uWave: { value: raw(paint.cyan) }, uCard: { value: raw(paint.card) },
      uInk: { value: raw(paint.ink) }, uMuted: { value: raw(paint.muted) }, uPaper: { value: paint.light ? 1 : 0 },
    }
    const mat = this.keep(new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3, vertexShader: WALL_VERT, fragmentShader: WALL_FRAG, uniforms: u, transparent: true, side: THREE.DoubleSide,
    }))
    const mesh = new THREE.Mesh(this.keep(new THREE.PlaneGeometry(w, h)), mat)
    mesh.renderOrder = 5
    this.root.add(mesh)
    return { mesh, u }
  }

  private buildWalls() {
    const { overview, film } = this.data
    const defs = [
      { bytes: overview.q, cols: 1024, rows: 2048, w: 46, h: 92, x: 0, y: 0, delay: 0 },
      { bytes: overview.k, cols: 1024, rows: 1024, w: 46, h: 46, x: -54, y: 26, delay: 0.1 },
      { bytes: overview.v, cols: 1024, rows: 1024, w: 46, h: 46, x: -54, y: -26, delay: 0.2 },
      { bytes: overview.o, cols: 2048, rows: 1024, w: 92, h: 46, x: 77, y: 0, delay: 0.3 },
    ]
    this.walls = defs.map(d => ({
      ...this.wall(d.bytes, d.cols, d.rows, d.w, d.h),
      home: new THREE.Vector3(d.x, d.y, 0),
      delay: d.delay,
    }))
    const q = this.walls[0].u
    q.uTarget.value.set(film.one.col, film.one.row)
    q.uTile.value.set(film.wall.tile.col, film.wall.tile.row)
    q.uFine.value = this.bytesTexture(new Uint8Array(1), 1, 1)
    q.uGlyphs.value = this.glyphAtlas()
    q.uChars.value = this.charTexture()

    // The 2,048 results that leave the Query wall, one per row.
    const peak = Math.max(...this.data.outputs.map(Math.abs))
    const strength = new Uint8Array(this.data.outputs.map(v => Math.round((Math.abs(v) / peak) ** 0.6 * 255)))
    const u: Record<string, THREE.IUniform> = {
      uValues: { value: this.bytesTexture(strength, 1, 2048, true) },
      uFire: { value: 0 }, uOpacity: { value: 0 },
      uLow: { value: raw(this.paint.outputLow) }, uHigh: { value: raw(this.paint.amberFill) },
    }
    const mat = this.keep(new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3, transparent: true, uniforms: u, vertexShader: WALL_VERT,
      fragmentShader: /* glsl */ `
        precision highp float;
        in vec2 vUv; out vec4 outColor;
        uniform sampler2D uValues; uniform float uFire, uOpacity; uniform vec3 uLow, uHigh;
        void main() {
          float row = (1.0 - vUv.y) * 2048.0;
          float on = smoothstep(0.0, 60.0, uFire * 2548.0 - 160.0 - row);
          float v = texture(uValues, vec2(0.5, 1.0 - vUv.y)).r;
          outColor = vec4(mix(uLow, uHigh, v), uOpacity * on);
        }`,
    }))
    const mesh = new THREE.Mesh(this.keep(new THREE.PlaneGeometry(4, 92)), mat)
    mesh.position.set(ATTN.x + 30, ATTN.y, ATTN.z)
    mesh.renderOrder = 6
    this.root.add(mesh)
    this.outputs = { mesh, u }
  }

  private glyphAtlas(): THREE.CanvasTexture {
    const gw = 96, gh = 192
    const canvas = document.createElement('canvas')
    canvas.width = gw * GLYPHS.length
    canvas.height = gh
    const ctx = canvas.getContext('2d')!
    ctx.fillStyle = '#000'
    ctx.fillRect(0, 0, canvas.width, gh)
    ctx.fillStyle = '#fff'
    ctx.font = `500 ${gh * 0.8}px ${MONO}`
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    for (let i = 0; i < GLYPHS.length; i++) ctx.fillText(GLYPHS[i], (i + 0.5) * gw, gh * 0.54, gw)
    const tex = this.keep(new THREE.CanvasTexture(canvas))
    tex.flipY = false
    tex.anisotropy = 4
    return tex
  }

  /** 16 characters per cell: 6 for the value, 10 for "row,column". */
  private charTexture(): THREE.DataTexture {
    const { row, col, size } = this.data.film.wall.tile
    const bytes = new Uint8Array(size * 16 * size).fill(255)
    const put = (at: number, text: string) => {
      for (let i = 0; i < text.length; i++) bytes[at + i] = GLYPHS.indexOf(text[i])
    }
    for (let r = 0; r < size; r++) {
      for (let c = 0; c < size; c++) {
        const v = this.data.tile[r * size + c]
        const at = (r * size + c) * 16
        put(at, (v < 0 ? '' : '+') + num(v))
        const place = `${row + r},${col + c}`
        put(at + 6 + Math.floor((10 - place.length) / 2), place)
      }
    }
    return this.bytesTexture(bytes, size * 16, size)
  }

  private buildCell() {
    const { bg: BG, ink: INK, blue: BLUE, muted: SILVER } = this.paint
    const { one } = this.data.film
    this.exact = this.label(num(one.value, 9), 0.88 * CELL, 0.2 * CELL, { font: MONO, px: 256 })
    this.exact.mesh.position.set(CELL_POS.x, CELL_POS.y + 0.01 * CELL, CELL_POS.z)
    const step = 0.168
    const gapAfter = (i: number) => (i > 0 ? 0.06 : 0) + (i > 8 ? 0.06 : 0)
    const width = 16 * step + 0.12
    this.bits = [...one.bits].map((bit, i) => ({
      ...this.label(bit, 0.15 * CELL, 0.25 * CELL, {
        font: MONO, px: 192, bg: i === 0 ? INK : i < 9 ? BLUE : SILVER, ink: BG,
      }),
      x: (i + 0.5) * step + gapAfter(i) - width / 2,
    }))
    const mid = (a: number, b: number) => (this.bits[a].x + this.bits[b].x) / 2
    this.bitNames = ([['sign', mid(0, 0), 0.3, INK], ['size', mid(1, 8), 0.5, BLUE], ['detail', mid(9, 15), 0.5, SILVER]] as const).map(
      ([text, x, w, color]) => {
        const l = this.label(text, w * CELL, 0.13 * CELL, { color, px: 128 })
        l.mesh.position.set(CELL_POS.x + x * CELL, CELL_POS.y - 1.25 * CELL, CELL_POS.z)
        return l
      },
    )
  }

  private buildRow() {
    const { paint } = this
    const { one } = this.data.film
    const geo = this.keep(new THREE.PlaneGeometry(1, 1))
    const strip = (paint: (i: number, c: THREE.Color) => void) => {
      const mat = this.keep(new THREE.MeshBasicMaterial({ transparent: true, depthTest: false, depthWrite: false, toneMapped: false }))
      const mesh = new THREE.InstancedMesh(geo, mat, 1024)
      const c = new THREE.Color()
      for (let i = 0; i < 1024; i++) {
        paint(i, c)
        mesh.setColorAt(i, c)
      }
      mesh.frustumCulled = false
      mesh.renderOrder = 20
      this.root.add(mesh)
      return this.keep(mesh)
    }
    const bg = new THREE.Color(paint.cell)
    const tint = (hex: string) => new THREE.Color(hex)
    const amber = tint(paint.amberFill), blue = tint(paint.light ? paint.wallHigh : paint.blue), cyan = tint(paint.cyan), deep = tint(paint.deepCyan)
    const cells = {
      x: (i: number, c: THREE.Color) => c.copy(bg).lerp(amber, clamp01(Math.abs(one.x[i]) / 1.6) * 0.75 + 0.12),
      w: (i: number, c: THREE.Color) => c.copy(bg).lerp(blue, clamp01(Math.abs(one.w[i]) / 0.12) * 0.7 + 0.12),
      p: (i: number, c: THREE.Color) => c.copy(this.products[i] >= 0 ? cyan : deep),
    }
    this.strips = { x: strip(cells.x), w: strip(cells.w), p: strip(cells.p) }
    // Each figure takes whichever of the two inks stands out more on its own cell.
    const shine = (c: THREE.Color) => 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b + 0.05
    const [a, b] = [shine(tint(paint.ink)), shine(tint(paint.bg))]
    const ink = (kind: 'x' | 'w' | 'p', i: number) => {
      const cell = shine(cells[kind](i, new THREE.Color()))
      return Math.max(a / cell, cell / a) >= Math.max(b / cell, cell / b) ? paint.ink : paint.bg
    }
    for (let col = one.col - LEGIBLE; col <= one.col + LEGIBLE; col++) {
      const texts = { x: num(one.x[col], 2), w: num(one.w[col]), p: num(this.products[col]), times: '\u00d7', equals: '=' } as const
      for (const kind of ['x', 'w', 'p', 'times', 'equals'] as const) {
        const small = kind === 'times' || kind === 'equals'
        this.rigTexts.push({
          ...this.label(texts[kind], (small ? 0.4 : 0.8) * CELL, (small ? 0.4 : 0.3) * CELL, {
            font: small ? SANS : MONO, px: 128, color: kind === 'times' || kind === 'equals' ? paint.muted : ink(kind, col),
          }),
          col, kind,
        })
      }
    }
    this.sum = this.label(num(one.sum), 17, 5.6, { font: MONO, px: 256, color: paint.amber })
    this.orb = this.glow(paint.cyan)
  }

  /* ---------- One frame ---------- */

  resize() {
    const w = Math.max(1, this.host.clientWidth), h = Math.max(1, this.host.clientHeight)
    this.size = { w, h }
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    this.renderer.setSize(w, h)
    this.camera.aspect = w / h
    this.render(this.lastT)
  }

  render(t: number) {
    this.lastT = t
    const s = stateAt(t)
    const shot = shotAt(t)
    const height = Math.max(shot.h, shot.w / (this.size.w / this.size.h))
    const dist = height / (2 * Math.tan(THREE.MathUtils.degToRad(FOV / 2)))
    const az = THREE.MathUtils.degToRad(shot.az), el = THREE.MathUtils.degToRad(shot.el)
    // The subject always sits at the origin, so coordinates stay exact at any zoom.
    this.root.position.set(-shot.x, -shot.y, -shot.z)
    this.camera.position.set(Math.sin(az) * Math.cos(el) * dist, Math.sin(el) * dist, Math.cos(az) * Math.cos(el) * dist)
    this.camera.lookAt(0, 0, 0)
    this.camera.near = dist * 0.02
    this.camera.far = dist + 1600
    this.camera.updateProjectionMatrix()
    this.placeTower(s, t, height)
    this.placeWalls(s)
    this.placeCell(s)
    this.placeRow(s)
    this.renderer.render(this.scene, this.camera)
    this.placeMarks(s, t, height)
  }

  private placeMarks(s: FilmState, t: number, height: number) {
    // Tower names: on the opening, the pull back and the last tower view, not while following the spark.
    const whole = clamp01((height - 300) / 60) * (1 - clamp01(s.floorOut * 3))
    const names = clamp01((s.bloom - 0.85) / 0.15) * clamp01((height - 112) / 12) * (t < 32 ? 1 : 0)
    const put = (id: string, x: number, y: number, z: number, show: number): StageMark => {
      const v = this.point.set(x, y, z).applyMatrix4(this.root.matrixWorld).project(this.camera)
      return { id, x: (v.x * 0.5 + 0.5) * this.size.w, y: (0.5 - v.y * 0.5) * this.size.h, show }
    }
    this.marks = [
      put('table', 10, floorY(0) + 24, 0, whole),
      put('floors', 10, floorY(13.5), 0, whole),
      put('scores', 10, floorY(FLOORS - 1) - 24, 0, whole),
      ...['query', 'key', 'value', 'combine'].map((id, i) => {
        const { mesh } = this.walls[i]
        const { width, height: tall } = (mesh.geometry as THREE.PlaneGeometry).parameters
        const below = id === 'value'
        return put(id, mesh.position.x - width / 2, mesh.position.y + (below ? -tall / 2 : tall / 2), mesh.position.z, names)
      }),
    ]
  }

  private placeTower(s: FilmState, t: number, height: number) {
    const falling = t > 60.2
    this.floors.forEach((parts, i) => {
      const out = i === 0 ? s.floorOut : 0
      // Slide 24 lights the floors one after another; before that they share one brightness.
      const lit = clamp01(s.cascade * (FLOORS + 6) - i)
      const rest = t < 57.2 ? s.others : mix(0.2, 0.72, lit)
      const passed = falling && s.floor > i ? 1 : falling ? 0.45 : rest
      const light = i === 0 && !falling ? Math.max(rest, out) : passed
      const near = falling ? Math.max(0, 1 - Math.abs(s.floor - 0.5 - i) * 0.9) : 0
      const arrival = t >= 57.2 && !falling ? Math.max(0, 1 - Math.abs(s.cascade * (FLOORS + 6) - i - 0.5) / 2) : 0
      parts.forEach((slab, k) => {
        slab.mesh.position.z = out * ATTN.z
        slab.u.uLight.value = light * s.power * (k === 1 && i === 0 ? 1 - 0.75 * s.bloom : 1)
        slab.u.uGlow.value = near * 0.5 + arrival * 0.3
        const opacity = i === 0 && k === 0 ? 1 - clamp01(s.bloom * 2.2) : i === 0 && k === 1 ? 1 - s.bloom : 1
        slab.u.uOpacity.value = opacity
        slab.mesh.visible = opacity > 0.01
      })
    })
    this.ends.forEach(e => { e.u.uLight.value = (falling ? 0.7 : s.others) * s.power })
    this.river.u.uLight.value = Math.max(0.1, falling ? 1 : s.others) * s.power
    this.river.u.uOpacity.value = 0.55

    const y = falling ? floorY(s.floor - 0.5) : floorY(0)
    this.spark.position.set(0, y, 8 + s.floorOut * ATTN.z)
    const size = Math.min(34, height * 0.11) * (1 + s.pulse * 0.9)
    this.spark.scale.set(size, size, 1)
    this.spark.material.opacity = s.spark
    this.spark.visible = s.spark > 0.01
  }

  private placeWalls(s: FilmState) {
    this.walls.forEach((w, i) => {
      const k = clamp01((s.bloom - w.delay) / 0.7)
      const e = k * k * (3 - 2 * k)
      const u = w.u
      w.mesh.visible = e > 0.001
      w.mesh.position.set(ATTN.x + w.home.x * e, ATTN.y + w.home.y * e, ATTN.z * s.floorOut + (1 - e) * (3 - i))
      w.mesh.rotation.x = -(1 - e) * Math.PI * 0.5
      w.mesh.scale.setScalar(mix(0.3, 1, e))
      u.uOpacity.value = clamp01(e * 4)
      u.uDim.value = i === 0 ? 1 : 1 - 0.8 * s.rowFocus
      if (i === 0) {
        u.uFlip.value = s.flip
        u.uSolo.value = s.solo
        u.uExact.value = s.exact
        u.uRowFocus.value = s.rowFocus
        u.uFire.value = s.fire
      }
    })
    this.outputs.mesh.visible = s.outputs > 0.01
    this.outputs.u.uFire.value = s.fire
    this.outputs.u.uOpacity.value = s.outputs
  }

  private placeCell(s: FilmState) {
    this.exact.mesh.visible = s.exact > 0.01
    this.exact.mat.opacity = s.exact
    this.bits.forEach((b, i) => {
      const k = clamp01(s.bits * 1.5 - (i / 15) * 0.5)
      b.mesh.visible = s.bits > 0.001
      b.mat.opacity = clamp01(k * 3)
      b.mesh.position.set(CELL_POS.x + b.x * CELL * k, CELL_POS.y - 0.95 * CELL * k, CELL_POS.z)
      b.mesh.scale.setScalar(mix(0.4, 1, k))
    })
    this.bitNames.forEach(l => {
      l.mat.opacity = clamp01((s.bits - 0.85) / 0.15)
      l.mesh.visible = l.mat.opacity > 0.01
    })
  }

  private placeRow(s: FilmState) {
    const on = s.rig > 0.005
    const { x, w, p } = this.strips
    for (const m of [x, w, p]) m.visible = on
    const col0 = this.data.film.one.col
    const g = s.grow
    const z = ATTN.z + mix(0.2 * CELL, 8, g)
    // Close up, cells are square. Far away they stretch into columns so 1,024 of them stay visible.
    const cellH = mix(0.9 * CELL, 1.5, g)
    const yX = CELL_POS.y + mix(1.5 * CELL, 2.2, g)
    const yP = CELL_POS.y - mix(1.5 * CELL, 7.4, g)
    const reach = s.ripple <= 0 ? -1 : 0.4 + (Math.exp(s.ripple * Math.log(1000)) - 1)
    const popAt = (i: number) => clamp01((reach - Math.abs(i - col0)) / Math.max(1.2, reach * 0.12))
    if (on) {
      const m = new THREE.Matrix4()
      const q = new THREE.Quaternion()
      const pos = new THREE.Vector3(), scale = new THREE.Vector3()
      const slide = (1 - s.arrive) * -70
      for (let i = 0; i < 1024; i++) {
        const cx = ATTN.x - 23 + (i + 0.5) * CELL
        scale.set(CELL * mix(0.94, 1, g), cellH, 1)
        x.setMatrixAt(i, m.compose(pos.set(cx + slide, yX, z), q, scale))
        w.setMatrixAt(i, m.compose(pos.set(cx, CELL_POS.y, z), q, scale))
        const v = this.products[i]
        const pop = popAt(i)
        const go = clamp01(s.pour * 1.32 - (i / 1024) * 0.8) / 0.52
        const fall = clamp01(go)
        const ease = fall * fall
        const barH = mix(0.9 * CELL, Math.max(0.05, Math.sqrt(Math.abs(v)) * 6), g) * pop * (1 - ease * 0.8)
        const by = yP + Math.sign(v) * Math.sqrt(Math.abs(v)) * 3 * g
        const bend = Math.sin(fall * Math.PI) * -1.5
        scale.set(CELL * mix(0.94, 1.1, g) * (1 + ease * 2), fall >= 1 ? 0 : barH, 1)
        p.setMatrixAt(i, m.compose(pos.set(mix(cx, SUM_POS.x, ease), mix(by, SUM_POS.y, ease) + bend * ease, z), q, scale))
      }
      for (const mesh of [x, w, p]) mesh.instanceMatrix.needsUpdate = true
      const left = 1 - 0.75 * clamp01(s.pour * 2)
      ;(x.material as THREE.MeshBasicMaterial).opacity = s.rig * left
      ;(w.material as THREE.MeshBasicMaterial).opacity = s.rig * left
      ;(p.material as THREE.MeshBasicMaterial).opacity = s.rig
    }
    const legible = on ? clamp01(1 - g * 6) * s.rig : 0
    for (const l of this.rigTexts) {
      const pop = popAt(l.col)
      const alpha = l.kind === 'x' || l.kind === 'w' ? 1 : l.kind === 'times' ? clamp01(s.arrive * 4 - 3) : pop
      l.mat.opacity = legible * alpha
      l.mesh.visible = l.mat.opacity > 0.01
      const y = { x: yX, w: CELL_POS.y, p: yP, times: (yX + CELL_POS.y) / 2, equals: (yP + CELL_POS.y) / 2 }[l.kind]
      l.mesh.position.set(ATTN.x - 23 + (l.col + 0.5) * CELL, y, z)
    }
    // The total: a point of light that fills up, turns into the number, then goes home to its own row.
    const glowing = s.pour > 0.12 ? clamp01((s.pour - 0.12) * 3) * (s.sumHome > 0 ? 0 : 1 - s.sum) : 0
    this.orb.visible = glowing > 0.01
    this.orb.material.opacity = glowing
    this.orb.position.set(SUM_POS.x, SUM_POS.y, SUM_POS.z)
    const r = 4 + 7 * s.pour
    this.orb.scale.set(r, r, 1)
    this.sum.mesh.visible = s.sum > 0.01
    this.sum.mat.opacity = s.sum
    this.sum.mesh.position.set(
      mix(SUM_POS.x, ATTN.x + 38, s.sumHome), mix(SUM_POS.y, CELL_POS.y, s.sumHome), mix(SUM_POS.z, ATTN.z + 1, s.sumHome),
    )
    this.sum.mesh.scale.setScalar(mix(1, 0.62, s.sumHome))
  }

  dispose() {
    this.disposed = true
    for (const item of this.trash) item.dispose()
    this.renderer.dispose()
    this.renderer.domElement.remove()
  }
}
