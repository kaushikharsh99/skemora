import * as THREE from 'three'

/**
 * Exact SOLID Palette — ZERO multi-stop color gradients, ZERO translucent red wireframe cages!
 * Matches Skemora's real 3D model aesthetic in Darkroom Graphite & Warm Rag Paper.
 */
export const SOLID_MODEL_COLORS = {
  dark: {
    weight: 0x3b73cc, // Solid Cobalt Blue (W_E, W_Q, W_K, W_V, MLP, runner-up bars)
    weightEdge: 0x6ea4f5, // Crisp lighter solid cobalt bevel hairline
    activation: 0x2899ad, // Solid Optical Teal-Cyan (normalized bars, streams, residual rail)
    actEdge: 0x58cfe3, // Crisp solid cyan bevel hairline
    normAmber: 0xd48a24, // Solid Tungsten Amber (RMSNorm plate, spiky alerts, Paris winner!)
    normEdge: 0xf7bc5c, // Crisp solid amber bevel hairline
    plinthBase: 0x171b24, // Solid Matte Graphite base plinth (NOT bright blue wireframe!)
    plinthEdge: 0x2e3545, // Crisp graphite hairline border
    mutedTile: 0x232936, // Solid Slate for low-weight / background tiles
    mutedEdge: 0x3a4356,
    maskBg: 0x161a22, // Solid dark-graphite hatched Causal Mask plate
    crossRed: 0xe04f5f, // Solid Crisp Crimson strictly for the Ch.01 'X' cross
    panelBg: 0x12161f,
    panelEdge: 0x333c4f,
  },
  light: {
    weight: 0x255cc2,
    weightEdge: 0x173f8f,
    activation: 0x0e7c90,
    actEdge: 0x085563,
    normAmber: 0xc47612,
    normEdge: 0x8f5206,
    plinthBase: 0xe8e4db,
    plinthEdge: 0xc7c1b5,
    mutedTile: 0xd5d0c5,
    mutedEdge: 0xb0aa9e,
    maskBg: 0xddd8ce,
    crossRed: 0xc82d3e,
    panelBg: 0xf8f6f1,
    panelEdge: 0xc5bfb3,
  },
} as const

export interface SolidModelBlock {
  group: THREE.Group
  mesh: THREE.Mesh
  mat: THREE.MeshStandardMaterial
  edges: THREE.LineSegments
  edgeMat: THREE.LineBasicMaterial
  setOpacity: (op: number) => void
  setColors: (fillHex: number, edgeHex: number) => void
}

/**
 * Builds a clean SOLID matte-architectural 3D mesh + crisp 1px edge lines
 * (zero gradients, zero neon glow wash, zero wireframe cages).
 */
export function createSolidModelBlock(
  geo: THREE.BufferGeometry,
  fillHex: number,
  edgeHex: number,
  opacity = 1.0,
  opts?: { edgeOpacity?: number; depthWrite?: boolean; thresholdAngle?: number },
): SolidModelBlock {
  const group = new THREE.Group()
  const mat = new THREE.MeshStandardMaterial({
    color: fillHex,
    roughness: 0.62,
    metalness: 0.08,
    flatShading: false,
    transparent: true,
    opacity,
    depthWrite: opts?.depthWrite ?? opacity > 0.55,
  })
  const mesh = new THREE.Mesh(geo, mat)
  group.add(mesh)

  const edgeOp = opts?.edgeOpacity ?? 0.78
  const edgeMat = new THREE.LineBasicMaterial({
    color: edgeHex,
    transparent: true,
    opacity: edgeOp * opacity,
  })
  const edges = new THREE.LineSegments(new THREE.EdgesGeometry(geo, opts?.thresholdAngle ?? 22), edgeMat)
  group.add(edges)

  return {
    group,
    mesh,
    mat,
    edges,
    edgeMat,
    setOpacity(op: number) {
      const c = THREE.MathUtils.clamp(op, 0, 1)
      mat.opacity = c
      mat.depthWrite = opts?.depthWrite ?? c > 0.55
      edgeMat.opacity = edgeOp * c
    },
    setColors(fill: number, edge: number) {
      mat.color.setHex(fill)
      edgeMat.color.setHex(edge)
    },
  }
}

export interface BlockXRayWeights {
  towerOpacity: number
  anchorBlockOpacity: number
  detailOpacity: number
  detailScale: number
}

/**
 * Universal 3-Phase Block Inspection Envelope for chapters (Ch. 02 -> Ch. 07):
 * - Phase 1 (0.00 -> 0.22): Real 3D tower visible; camera zooms straight to target block.
 * - Phase 2 (0.22 -> 0.36): Surrounding tower fades cleanly down while detail reveals in place.
 * - Phase 3 (0.36 -> 0.84): Full detail inspection -> (0.84 -> 0.98) reverse back to tower!
 */
export function computeBlockXRayWeights(localT: number, fadeBackOnExit = true): BlockXRayWeights {
  const lt = THREE.MathUtils.clamp(localT, 0, 1)
  const towerFadeOut = THREE.MathUtils.smoothstep(lt, 0.18, 0.36)
  const towerFadeBackIn = fadeBackOnExit ? THREE.MathUtils.smoothstep(lt, 0.84, 0.98) : 0
  const towerOpacity = THREE.MathUtils.clamp(1 - towerFadeOut + towerFadeBackIn, 0, 1)

  const anchorBlockOpacity = THREE.MathUtils.clamp(
    1 - THREE.MathUtils.smoothstep(lt, 0.26, 0.40) + towerFadeBackIn,
    0,
    1,
  )

  const detailIn = THREE.MathUtils.smoothstep(lt, 0.24, 0.38)
  const detailOut = fadeBackOnExit ? 1 - THREE.MathUtils.smoothstep(lt, 0.82, 0.94) : 1
  const detailOpacity = THREE.MathUtils.clamp(detailIn * detailOut, 0, 1)
  const detailScale = THREE.MathUtils.lerp(0.90, 1.00, detailIn)

  return { towerOpacity, anchorBlockOpacity, detailOpacity, detailScale }
}
