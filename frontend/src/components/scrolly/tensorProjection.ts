/**
 * Pure-code 3D orthographic/isometric tensor block projection engine.
 * Zero raster images, zero Three.js dependency (keeps vendor-three strictly lazy).
 * Mirrors Skemora's WebGL2 Tensor Atlas geometry: chamfered matte faces,
 * semantic ATLAS_COLORS role fills, amber-gold cell-grid subdivisions,
 * painter's depth sorting, and smooth state interpolation across scroll chapters.
 */

export type TensorRoleId = 'weight' | 'act' | 'agg' | 'vision' | 'adapter' | 'io'

export interface Vec3 {
  x: number
  y: number
  z: number
}

export interface CameraState {
  yaw: number      // degrees around Y axis
  pitch: number    // degrees around X axis
  zoom: number     // scale multiplier
  panX: number     // screen X offset in SVG units
  panY: number     // screen Y offset in SVG units
}

export interface TensorBlockState {
  id: string
  role: TensorRoleId
  /** Center position in world units */
  x: number
  y: number
  z: number
  /** Full extents */
  dx: number
  dy: number
  dz: number
  /** Cell grid subdivisions on (front cols, front rows, depth slices) */
  gx: number
  gy: number
  gz: number
  opacity: number
  /** 0..1 highlight emphasis (crisp amber/sienna outline + subtle lift) */
  highlight: number
  /** Optional matrix dots on front face */
  dots?: boolean
  /** Optional short label rendered directly on face or pill */
  label?: string
  /** Optional special face rendering */
  kind?: 'box' | 'wafer' | 'mask6x6' | 'tile' | 'logitbar'
  /** Bar fill ratio 0..1 when kind === 'logitbar' */
  fillRatio?: number
}

export interface ProjectedPoint {
  x: number
  y: number
  z: number
}

export interface ProjectedFace {
  points: string
  fill: string
  stroke: string
  strokeWidth: number
  depth: number
  gridLines: string[]
  dots: Array<{ cx: number; cy: number; r: number }>
  faceKey: 'top' | 'bottom' | 'front' | 'back' | 'left' | 'right'
  normalZ: number
  center: ProjectedPoint
}

export interface RenderedBlock {
  id: string
  role: TensorRoleId
  depth: number
  opacity: number
  highlight: number
  faces: ProjectedFace[]
  center: ProjectedPoint
  corners: ProjectedPoint[]
  label?: string
  kind?: TensorBlockState['kind']
  fillRatio?: number
}

/** Semantic face shading triplets [topLight, frontMid, sideDark] synced 1:1 with atlas/core.ts */
export const ROLE_SHADING: Record<TensorRoleId, { top: string; front: string; side: string; edge: string; grid: string; dot: string; highlight: string }> = {
  weight: {
    top: '#4e6c9c',
    front: '#1d5bd6',
    side: '#143d91',
    edge: '#19273f',
    grid: '#d99a3f',
    dot: 'rgba(242, 233, 219, 0.30)',
    highlight: '#f5a623',
  },
  act: {
    top: '#419991',
    front: '#0b7285',
    side: '#074c59',
    edge: '#123835',
    grid: '#e0b05e',
    dot: 'rgba(242, 233, 219, 0.32)',
    highlight: '#f5a623',
  },
  agg: {
    top: '#e3a64f',
    front: '#b45309',
    side: '#7a3806',
    edge: '#6b400c',
    grid: '#fdf0de',
    dot: 'rgba(28, 21, 16, 0.22)',
    highlight: '#ffffff',
  },
  vision: {
    top: '#896699',
    front: '#6d28d9',
    side: '#491a94',
    edge: '#33203d',
    grid: '#d9a464',
    dot: 'rgba(242, 233, 219, 0.30)',
    highlight: '#f5a623',
  },
  adapter: {
    top: '#d45c35',
    front: '#be123c',
    side: '#830c29',
    edge: '#591b08',
    grid: '#f0b86e',
    dot: 'rgba(250, 246, 238, 0.30)',
    highlight: '#fdf0de',
  },
  io: {
    top: '#aba092',
    front: '#475569',
    side: '#2c3644',
    edge: '#474038',
    grid: '#dfba7f',
    dot: 'rgba(250, 246, 238, 0.28)',
    highlight: '#f5a623',
  },
}

export const ROLE_SHADING_DARK: typeof ROLE_SHADING = {
  weight: {
    top: '#5f80b5',
    front: '#405f91',
    side: '#233657',
    edge: '#18253d',
    grid: '#e5a44c',
    dot: 'rgba(242, 233, 219, 0.34)',
    highlight: '#f5b882',
  },
  act: {
    top: '#4da89f',
    front: '#348c83',
    side: '#1c544e',
    edge: '#123834',
    grid: '#ebb864',
    dot: 'rgba(242, 233, 219, 0.34)',
    highlight: '#f5b882',
  },
  agg: {
    top: '#edb25c',
    front: '#d99336',
    side: '#945d16',
    edge: '#663f0c',
    grid: '#faf0db',
    dot: 'rgba(24, 17, 12, 0.26)',
    highlight: '#ffffff',
  },
  vision: {
    top: '#9c75ad',
    front: '#7e5990',
    side: '#4e335c',
    edge: '#34213e',
    grid: '#e6ae6c',
    dot: 'rgba(242, 233, 219, 0.32)',
    highlight: '#f5b882',
  },
  adapter: {
    top: '#e06c44',
    front: '#c44d26',
    side: '#802d12',
    edge: '#571c09',
    grid: '#f5c27a',
    dot: 'rgba(250, 246, 238, 0.34)',
    highlight: '#fdf0de',
  },
  io: {
    top: '#b5aa9c',
    front: '#94887a',
    side: '#2c3644',
    edge: '#3d362f',
    grid: '#e8c488',
    dot: 'rgba(250, 246, 238, 0.30)',
    highlight: '#f5b882',
  },
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t
}

export function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v
}

export function easeInOutCubic(t: number): number {
  const x = clamp01(t)
  return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2
}

export function interpolateCamera(a: CameraState, b: CameraState, t: number): CameraState {
  const e = easeInOutCubic(t)
  return {
    yaw: lerp(a.yaw, b.yaw, e),
    pitch: lerp(a.pitch, b.pitch, e),
    zoom: lerp(a.zoom, b.zoom, e),
    panX: lerp(a.panX, b.panX, e),
    panY: lerp(a.panY, b.panY, e),
  }
}

export function projectPoint(p: Vec3, cam: CameraState, cx: number, cy: number): ProjectedPoint {
  const yr = (cam.yaw * Math.PI) / 180
  const pr = (cam.pitch * Math.PI) / 180
  const cosY = Math.cos(yr)
  const sinY = Math.sin(yr)
  const cosP = Math.cos(pr)
  const sinP = Math.sin(pr)

  // Rotate around Y (yaw)
  const x1 = p.x * cosY + p.z * sinY
  const z1 = -p.x * sinY + p.z * cosY
  // Rotate around X (pitch)
  const y2 = p.y * cosP - z1 * sinP
  const z2 = p.y * sinP + z1 * cosP

  // Subtle perspective foreshortening for architectural depth without distortion
  const dist = 680
  const persp = dist / Math.max(220, dist - z2 * 0.65)
  const s = cam.zoom * persp

  return {
    x: cx + cam.panX + x1 * s,
    y: cy + cam.panY + y2 * s,
    z: z2,
  }
}

function fmt(n: number): string {
  return n.toFixed(1)
}

function polyStr(pts: ProjectedPoint[]): string {
  return pts.map(p => `${fmt(p.x)},${fmt(p.y)}`).join(' ')
}

function interp2d(
  a: ProjectedPoint,
  b: ProjectedPoint,
  c: ProjectedPoint,
  d: ProjectedPoint,
  u: number,
  v: number,
): ProjectedPoint {
  const abx = lerp(a.x, b.x, u)
  const aby = lerp(a.y, b.y, u)
  const dcx = lerp(d.x, c.x, u)
  const dcy = lerp(d.y, c.y, u)
  return {
    x: lerp(abx, dcx, v),
    y: lerp(aby, dcy, v),
    z: lerp(lerp(a.z, b.z, u), lerp(d.z, c.z, u), v),
  }
}

function buildFaceGrid(
  p0: ProjectedPoint,
  p1: ProjectedPoint,
  p2: ProjectedPoint,
  p3: ProjectedPoint,
  cols: number,
  rows: number,
  withDots: boolean,
): { lines: string[]; dots: Array<{ cx: number; cy: number; r: number }> } {
  const lines: string[] = []
  const cCount = Math.max(1, Math.min(10, Math.round(cols)))
  const rCount = Math.max(1, Math.min(8, Math.round(rows)))

  for (let i = 1; i < cCount; i++) {
    const u = i / cCount
    const s = interp2d(p0, p1, p2, p3, u, 0)
    const e = interp2d(p0, p1, p2, p3, u, 1)
    lines.push(`M${fmt(s.x)},${fmt(s.y)}L${fmt(e.x)},${fmt(e.y)}`)
  }
  for (let j = 1; j < rCount; j++) {
    const v = j / rCount
    const s = interp2d(p0, p1, p2, p3, 0, v)
    const e = interp2d(p0, p1, p2, p3, 1, v)
    lines.push(`M${fmt(s.x)},${fmt(s.y)}L${fmt(e.x)},${fmt(e.y)}`)
  }

  const dots: Array<{ cx: number; cy: number; r: number }> = []
  if (withDots && cCount * rCount <= 48) {
    for (let i = 0; i < cCount; i++) {
      for (let j = 0; j < rCount; j++) {
        const pt = interp2d(p0, p1, p2, p3, (i + 0.5) / cCount, (j + 0.5) / rCount)
        dots.push({ cx: pt.x, cy: pt.y, r: 1.05 })
      }
    }
  }
  return { lines, dots }
}

/** Projects a 3D cuboid into depth-sorted visible SVG faces with crisp grid lines */
export function renderCuboid(
  block: TensorBlockState,
  cam: CameraState,
  cx: number,
  cy: number,
  isDark: boolean,
): RenderedBlock {
  const hx = block.dx / 2
  const hy = block.dy / 2
  const hz = block.dz / 2
  const { x, y, z } = block

  // 8 world corners (y grows downward in screen-aligned coordinates)
  const rawCorners: Vec3[] = [
    { x: x - hx, y: y - hy, z: z + hz }, // 0: top-left-front
    { x: x + hx, y: y - hy, z: z + hz }, // 1: top-right-front
    { x: x + hx, y: y + hy, z: z + hz }, // 2: bot-right-front
    { x: x - hx, y: y + hy, z: z + hz }, // 3: bot-left-front
    { x: x - hx, y: y - hy, z: z - hz }, // 4: top-left-back
    { x: x + hx, y: y - hy, z: z - hz }, // 5: top-right-back
    { x: x + hx, y: y + hy, z: z - hz }, // 6: bot-right-back
    { x: x - hx, y: y + hy, z: z - hz }, // 7: bot-left-back
  ]
  const c = rawCorners.map(v => projectPoint(v, cam, cx, cy))
  const pal = isDark ? ROLE_SHADING_DARK[block.role] : ROLE_SHADING[block.role]

  const faceDefs: Array<{
    key: ProjectedFace['faceKey']
    idx: [number, number, number, number]
    fill: string
    cols: number
    rows: number
    dots: boolean
  }> = [
    { key: 'front', idx: [0, 1, 2, 3], fill: pal.front, cols: block.gx, rows: block.gy, dots: Boolean(block.dots) },
    { key: 'back', idx: [5, 4, 7, 6], fill: pal.side, cols: block.gx, rows: block.gy, dots: false },
    { key: 'top', idx: [4, 5, 1, 0], fill: pal.top, cols: block.gx, rows: block.gz, dots: Boolean(block.dots && block.kind === 'wafer') },
    { key: 'bottom', idx: [3, 2, 6, 7], fill: pal.side, cols: block.gx, rows: block.gz, dots: false },
    { key: 'right', idx: [1, 5, 6, 2], fill: pal.side, cols: block.gz, rows: block.gy, dots: false },
    { key: 'left', idx: [4, 0, 3, 7], fill: pal.side, cols: block.gz, rows: block.gy, dots: false },
  ]

  const faces: ProjectedFace[] = []
  for (const def of faceDefs) {
    const p0 = c[def.idx[0]]
    const p1 = c[def.idx[1]]
    const p2 = c[def.idx[2]]
    const p3 = c[def.idx[3]]
    // Screen-space signed area (cross product) for back-face culling
    const ax = p1.x - p0.x
    const ay = p1.y - p0.y
    const bx = p2.x - p0.x
    const by = p2.y - p0.y
    const cross = ax * by - ay * bx
    if (cross <= 0.1) continue

    const depth = (p0.z + p1.z + p2.z + p3.z) / 4
    const grid = buildFaceGrid(p0, p1, p2, p3, def.cols, def.rows, def.dots)
    faces.push({
      points: polyStr([p0, p1, p2, p3]),
      fill: def.fill,
      stroke: block.highlight > 0.45 ? pal.highlight : pal.edge,
      strokeWidth: block.highlight > 0.45 ? 1.45 : 0.85,
      depth,
      gridLines: grid.lines,
      dots: grid.dots,
      faceKey: def.key,
      normalZ: cross,
      center: {
        x: (p0.x + p1.x + p2.x + p3.x) / 4,
        y: (p0.y + p1.y + p2.y + p3.y) / 4,
        z: depth,
      },
    })
  }

  faces.sort((a, b) => a.depth - b.depth)
  const center = projectPoint({ x, y, z }, cam, cx, cy)

  return {
    id: block.id,
    role: block.role,
    depth: center.z,
    opacity: clamp01(block.opacity),
    highlight: clamp01(block.highlight),
    faces,
    center,
    corners: c,
    label: block.label,
    kind: block.kind,
    fillRatio: block.fillRatio,
  }
}

export function interpolateBlock(a: TensorBlockState, b: TensorBlockState, t: number): TensorBlockState {
  const e = easeInOutCubic(t)
  return {
    ...b,
    x: lerp(a.x, b.x, e),
    y: lerp(a.y, b.y, e),
    z: lerp(a.z, b.z, e),
    dx: lerp(a.dx, b.dx, e),
    dy: lerp(a.dy, b.dy, e),
    dz: lerp(a.dz, b.dz, e),
    opacity: lerp(a.opacity, b.opacity, e),
    highlight: lerp(a.highlight, b.highlight, e),
    fillRatio: b.fillRatio !== undefined && a.fillRatio !== undefined ? lerp(a.fillRatio, b.fillRatio, e) : b.fillRatio,
  }
}
