import * as THREE from 'three'
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js'
import type { AtlasBlock, AtlasArrow, AtlasRole } from '../../visualization/diagram/atlas/core'
import { OBSERVATORY_STAGE_PALETTE, TENSOR_ROLES } from '../../styles/tokens'
import { computeMatrixDemo, DEMO_ACTIVE_ROW, DEMO_DIAL_COL, DEMO_INPUT_VEC } from './observatoryData'

/**
 * Self-contained bespoke Homepage Showcase renderer DNA.
 * Copied and upgraded from Skemora's Tensor Atlas shader & studio lighting pipeline
 * so the homepage can freely explode heads, pulse waves, rotate RoPE rings,
 * slice headers, and scrub every animation strictly by scroll progress —
 * with ZERO edits to the core Studio 3D engine.
 */

export const SHOWCASE_LIGHT_BG = OBSERVATORY_STAGE_PALETTE.light.clearColor
export const SHOWCASE_DARK_BG = OBSERVATORY_STAGE_PALETTE.dark.clearColor

export interface ShowcaseRolePalette {
  base: string
  dark: string
  pos: string
  neg: string
  tag: string
}

export function getShowcaseRolePalette(role: AtlasRole, isDark: boolean): ShowcaseRolePalette {
  const r = TENSOR_ROLES[role]
  return {
    base: isDark ? r.color.dark : r.color.light,
    dark: isDark ? r.deep.dark : r.deep.light,
    pos: isDark ? r.color.dark : r.tint.light,
    neg: isDark ? r.neg.dark : r.neg.light,
    tag: r.tag.light,
  }
}

export class ShowcaseResources {
  private geometries = new Set<THREE.BufferGeometry>()
  private materials = new Set<THREE.Material>()
  private textures = new Set<THREE.Texture>()

  trackGeo<T extends THREE.BufferGeometry>(geo: T): T {
    this.geometries.add(geo)
    return geo
  }
  trackMat<T extends THREE.Material>(mat: T): T {
    this.materials.add(mat)
    return mat
  }
  trackTex<T extends THREE.Texture>(tex: T): T {
    this.textures.add(tex)
    return tex
  }
  disposeAll(): void {
    for (const g of this.geometries) g.dispose()
    for (const m of this.materials) m.dispose()
    for (const t of this.textures) t.dispose()
    this.geometries.clear()
    this.materials.clear()
    this.textures.clear()
  }
}

export function showcaseGeometryCache(reg: ShowcaseResources) {
  const cache = new Map<string, THREE.BufferGeometry>()
  return ({ dx, dy, dz }: AtlasBlock) => {
    const key = [dx, dy, dz].join('/')
    let geometry = cache.get(key)
    if (!geometry) {
      const radius = Math.min(0.85, 0.22 * Math.min(dx, dy, dz))
      geometry = reg.trackGeo(new RoundedBoxGeometry(dx, dy, dz, 1, radius))
      cache.set(key, geometry)
    }
    return geometry
  }
}

const KEY_DIR = new THREE.Vector3(0.55, 1.1, 1).normalize()

export function bakeShowcaseLight(
  renderer: THREE.WebGLRenderer,
  tensors: THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial>[],
) {
  const scene = new THREE.Scene()
  const depth = new THREE.MeshDepthMaterial({ side: THREE.BackSide })
  const bounds = new THREE.Box3()
  const box = new THREE.Box3()
  for (const tensor of tensors) {
    const caster = new THREE.Mesh(tensor.geometry, depth)
    caster.position.copy(tensor.position)
    scene.add(caster)
    bounds.union(box.setFromObject(caster))
  }
  const center = bounds.getCenter(new THREE.Vector3())
  const radius = Math.max(1, bounds.getSize(new THREE.Vector3()).length() / 2)
  const camera = new THREE.OrthographicCamera(-radius, radius, radius, -radius, 0.1, 2 * radius + 2)
  camera.position.copy(center).addScaledVector(KEY_DIR, radius + 1)
  camera.lookAt(center)
  camera.updateMatrixWorld()
  const lightSpace = new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse)
  const size = Math.min(renderer.capabilities.maxTextureSize, 1024)
  const target = new THREE.WebGLRenderTarget(size, size, {
    depthTexture: new THREE.DepthTexture(size, size),
    minFilter: THREE.NearestFilter,
    magFilter: THREE.NearestFilter,
  })
  const previous = renderer.getRenderTarget()
  try {
    renderer.setRenderTarget(target)
    renderer.render(scene, camera)
  } catch (error) {
    target.dispose()
    throw error
  } finally {
    renderer.setRenderTarget(previous)
    depth.dispose()
  }
  for (const tensor of tensors) {
    Object.assign(tensor.material.uniforms, {
      uLightSpace: { value: lightSpace },
      uKey: { value: KEY_DIR },
      uDepth: { value: target.depthTexture },
    })
  }
  return target
}

export function createShowcaseBackdrop(reg: ShowcaseResources, blocks: AtlasBlock[], dark: boolean) {
  const canvas = document.createElement('canvas')
  const ctx = canvas.getContext('2d')
  if (!ctx) return null
  const bounds = new THREE.Box3()
  const point = new THREE.Vector3()
  for (const b of blocks) {
    bounds.expandByPoint(point.set(b.x - b.dx / 2, b.y - b.dy / 2, b.z - b.dz / 2))
    bounds.expandByPoint(point.set(b.x + b.dx / 2, b.y + b.dy / 2, b.z + b.dz / 2))
  }
  if (bounds.isEmpty()) return null
  const center = bounds.getCenter(new THREE.Vector3())
  const size = bounds.getSize(new THREE.Vector3())
  const width = size.x + 80
  const height = size.y + 80
  const scale = Math.min(3, 1536 / Math.max(width, height))
  canvas.width = Math.ceil(width * scale)
  canvas.height = Math.ceil(height * scale)
  ctx.scale(scale, scale)
  ctx.fillStyle = dark ? '#050608' : '#14161a'
  ctx.filter = `blur(${7 * scale}px)`
  ctx.beginPath()
  for (const b of blocks) {
    if (b.render !== 'tensor' || b.ghost) continue
    ctx.rect(b.x - b.dx / 2 - center.x + width / 2, center.y - b.y - b.dy / 2 + height / 2, b.dx, b.dy)
  }
  ctx.fill()
  const map = reg.trackTex(new THREE.CanvasTexture(canvas))
  map.colorSpace = THREE.SRGBColorSpace
  const material = reg.trackMat(
    new THREE.MeshBasicMaterial({
      map,
      transparent: true,
      opacity: dark ? 0.38 : 0.145,
      depthWrite: false,
      toneMapped: false,
    }),
  )
  const plane = new THREE.Mesh(reg.trackGeo(new THREE.PlaneGeometry(width, height)), material)
  plane.position.set(center.x - 2, center.y - 12, bounds.min.z - 3)
  plane.renderOrder = -1
  return plane
}

const VERT = /* glsl */ `
out vec2 vUv;
out vec3 vNormal;
out vec3 vWorld;
void main() {
  vUv = uv;
  vNormal = normal;
  vWorld = (modelMatrix * vec4(position, 1.0)).xyz;
  gl_Position = projectionMatrix * viewMatrix * vec4(vWorld, 1.0);
}
`

const FRAG = /* glsl */ `
precision highp float;
in vec2 vUv;
in vec3 vNormal;
in vec3 vWorld;
out vec4 fragColor;

uniform mat4 uLightSpace;
uniform vec3 uKey;
uniform highp sampler2D uDepth;
uniform vec3 uColor;
uniform vec3 uDark;
uniform vec3 uPos;
uniform vec3 uNeg;
uniform vec3 uBg;
uniform vec3 uCells;
uniform float uSeed;
uniform float uHighlight;
uniform float uDim;
uniform float uFill;
uniform float uFillAxis;
uniform float uMask;
uniform float uMaskParam;
uniform vec4 uBandA;
uniform vec4 uBandB;
uniform vec3 uFocusCell;
uniform float uGhost;
uniform float uOpacity;
uniform vec3 uRuleColor;
uniform vec3 uMaskA;
uniform vec3 uMaskB;
uniform float uEnergyPulse;
uniform float uEnergyPos;

float visibility(vec3 world) {
  vec3 p = (uLightSpace * vec4(world, 1.0)).xyz * 0.5 + 0.5;
  vec2 texel = 1.0 / vec2(textureSize(uDepth, 0));
  float sum = 0.0;
  for (int i = -1; i <= 1; ++i) {
    for (int j = -1; j <= 1; ++j) {
      float z = texture(uDepth, p.xy + vec2(i,j) * texel).r;
      sum += smoothstep(-0.0009, 0.0003, z - p.z + 0.0009);
    }
  }
  return sum / 9.0;
}

vec3 studioLight(vec3 pigment, vec3 n) {
  vec3 view = normalize(cameraPosition - vWorld);
  float facing = max(dot(n, uKey), 0.0);
  float direct = visibility(vWorld) * facing;
  float sky = 0.5 + 0.5 * n.y;
  vec3 diffuse = pigment * (0.14 + 0.24 * sky + 1.08 * direct);
  float gloss = pow(max(dot(n, normalize(view + uKey)), 0.0), 40.0);
  vec3 reflected = reflect(-view, n);
  float strip = smoothstep(0.84, 0.99, reflected.y);
  float fresnel = pow(1.0 - clamp(dot(n, view), 0.0, 1.0), 3.6);
  return diffuse + vec3(0.98, 0.94, 0.86) * (0.34 * gloss * direct + 0.44 * strip + 0.14 * fresnel + 0.20 * pow(max(n.y, 0.0), 6.0));
}

float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

float lineAt(float coord, float cellsPerPx, float period) {
  float d = abs(fract(coord / period + 0.5) - 0.5) * period / max(cellsPerPx, 1e-5);
  return 1.0 - smoothstep(0.35, 1.15, d);
}

float bandMask(vec4 band, vec2 uv, vec2 cells, vec2 fw) {
  if (band.w <= 0.001) return 0.0;
  bool col = band.x < 0.5;
  float coord = col ? uv.x : 1.0 - uv.y;
  float n = col ? cells.x : cells.y;
  float cpp = col ? fw.x : fw.y;
  float target = floor(clamp(band.y, 0.0, 0.9999) * n) + 0.5;
  float d = abs(coord * n - target);
  float halfW = max(0.5, 1.6 * cpp);
  return (1.0 - smoothstep(halfW, halfW + cpp, d)) * band.w;
}

void main() {
  if (uOpacity < 0.008) discard;
  vec3 an = abs(vNormal);
  bool front = an.z >= max(an.x, an.y);
  bool topFace = !front && an.y >= an.x;
  vec2 cells = topFace ? uCells.xz : (front ? uCells.xy : uCells.zy);
  cells = max(cells, vec2(1.0));
  vec2 cc = vUv * cells;
  vec2 fw = max(fwidth(cc), vec2(1e-5));
  float pxMin = 1.0 / max(fw.x, fw.y);

  vec3 n = normalize(vNormal);
  vec3 pigment = mix(uDark, uColor, 0.48 + 0.42 * vUv.y + 0.1 * (1.0 - vUv.x));
  vec3 col = studioLight(pigment, n);

  ivec2 ci = ivec2(floor(cc));
  if (((ci.x + ci.y) & 1) == 0) col *= mix(1.0, 0.95, smoothstep(3.0, 9.0, pxMin));

  float val = hash12(vec2(ci) + vec2(uSeed * 17.0, uSeed * 5.3)) * 2.0 - 1.0;
  val = sign(val) * pow(abs(val), 1.4);

  float cellVis = smoothstep(2.5, 7.0, pxMin);
  col *= 1.0 + val * 0.14 * cellVis;

  vec2 fc = fract(cc);
  float bev = smoothstep(6.0, 14.0, pxMin);
  float edgeL = 1.0 - smoothstep(0.0, 0.12, fc.x);
  float edgeT = 1.0 - smoothstep(0.0, 0.12, 1.0 - fc.y);
  float edgeR = 1.0 - smoothstep(0.0, 0.12, 1.0 - fc.x);
  float edgeB = 1.0 - smoothstep(0.0, 0.12, fc.y);
  col *= 1.0 + bev * (0.10 * max(edgeL, edgeT) - 0.13 * max(edgeR, edgeB));

  vec2 f = fract(cc) - 0.5;
  float r = length(f);
  float aa = 0.8 / max(pxMin, 1.0);
  float dotMask = 1.0 - smoothstep(0.31 - aa, 0.31 + aa, r);
  float dotVis = smoothstep(9.0, 20.0, pxMin);
  vec3 zeroC = mix(col, vec3(0.60, 0.63, 0.68), 0.45);
  vec3 valC = val >= 0.0 ? mix(zeroC, uPos, abs(val)) : mix(zeroC, uNeg, abs(val));
  col = mix(col, valC, dotMask * dotVis);

  bool isMaskedCell = false;
  if (uMask > 0.5 && front) {
    float qi = floor((1.0 - vUv.y) * cells.y);
    float kj = floor(vUv.x * cells.x);
    float maxQ = cells.y - 1.0;
    float maxK = cells.x - 1.0;
    bool masked = false;
    if (uMask < 1.5) masked = kj > qi;
    else if (uMask < 2.5) masked = kj > qi || (qi - kj) >= uMaskParam;
    else if (uMask < 3.5) masked = floor(qi / max(uMaskParam, 1.0)) != floor(kj / max(uMaskParam, 1.0));
    else if (uMask < 4.5) masked = !(qi < uMaskParam && kj < uMaskParam) && kj > qi;
    isMaskedCell = masked;

    float bgLum = dot(uBg, vec3(0.299, 0.587, 0.114));
    bool darkBg = bgLum < 0.35;

    // Detect stepped boundary between allowed & masked cells (crisp optical shutter rule)
    float edgeMask = 0.0;
    if (uMask < 2.5) {
      vec2 fcCell = fract(vec2(vUv.x, 1.0 - vUv.y) * cells);
      float fwC = max(max(fw.x, fw.y), 1e-4);
      float stroke = 0.08 + fwC * 1.1;
      bool mR = kj + 1.0 <= maxK && ((uMask < 1.5) ? (kj + 1.0 > qi) : (kj + 1.0 > qi || (qi - (kj + 1.0)) >= uMaskParam));
      bool mL = kj - 1.0 >= 0.0 && ((uMask < 1.5) ? (kj - 1.0 > qi) : (kj - 1.0 > qi || (qi - (kj - 1.0)) >= uMaskParam));
      bool mU = qi - 1.0 >= 0.0 && ((uMask < 1.5) ? (kj > qi - 1.0) : (kj > qi - 1.0 || ((qi - 1.0) - kj) >= uMaskParam));
      bool mD = qi + 1.0 <= maxQ && ((uMask < 1.5) ? (kj > qi + 1.0) : (kj > qi + 1.0 || ((qi + 1.0) - kj) >= uMaskParam));
      if (!masked) {
        if (mR) edgeMask = max(edgeMask, 1.0 - smoothstep(0.0, stroke, 1.0 - fcCell.x));
        if (mL) edgeMask = max(edgeMask, 1.0 - smoothstep(0.0, stroke, fcCell.x));
        if (mU) edgeMask = max(edgeMask, 1.0 - smoothstep(0.0, stroke, fcCell.y));
        if (mD) edgeMask = max(edgeMask, 1.0 - smoothstep(0.0, stroke, 1.0 - fcCell.y));
      } else {
        if (!mL && kj > 0.0) edgeMask = max(edgeMask, 1.0 - smoothstep(0.0, stroke, fcCell.x));
        if (!mD && qi < maxQ) edgeMask = max(edgeMask, 1.0 - smoothstep(0.0, stroke, 1.0 - fcCell.y));
        if (!mR && kj < maxK) edgeMask = max(edgeMask, 1.0 - smoothstep(0.0, stroke, 1.0 - fcCell.x));
        if (!mU && qi > 0.0) edgeMask = max(edgeMask, 1.0 - smoothstep(0.0, stroke, fcCell.y));
      }
    }

    if (masked) {
      // Preserve 3D bevel lighting & Fresnel rim inside masked shutter cells instead of flat dead black chunks
      vec3 recessed = mix(col * (darkBg ? 0.34 : 0.78), uMaskA, darkBg ? 0.52 : 0.62);
      float diagCoord = (vUv.x + vUv.y) * max(cells.x, 4.0) * 2.2;
      float fwD = max(fwidth(diagCoord), 1e-4);
      float dDist = abs(fract(diagCoord) - 0.5);
      float hatchAA = 1.0 - smoothstep(0.07, 0.07 + fwD * 1.4, dDist);
      vec3 hatchCol = mix(recessed, uMaskB, darkBg ? 0.72 : 0.58);
      col = mix(recessed, hatchCol, hatchAA * (darkBg ? 0.65 : 0.55));
    } else {
      // Subtle lift on allowed lower-triangle cells so causal structure reads effortlessly
      col = mix(col, uColor, darkBg ? 0.14 : 0.08);
    }
    col = mix(col, uRuleColor, edgeMask * (darkBg ? 0.90 : 0.78));
  }

  if (uFill > -0.5 && (front || topFace) && !isMaskedCell) {
    bool alongX = uFillAxis < 0.5;
    if (alongX || front) {
      float s = alongX ? vUv.x : 1.0 - vUv.y;
      float nf = alongX ? cells.x : cells.y;
      float idx = floor(s * nf);
      float cur = floor(clamp(uFill, 0.0, 0.9999) * nf);
      if (idx > cur) col = mix(col, uBg * 0.96, 0.58);
      else if (idx == cur) col = mix(col, vec3(1.0, 0.95, 0.76), 0.24);
      else if (idx >= cur - 2.0) col = mix(col, vec3(1.0, 0.90, 0.56), 0.12 * (3.0 - (cur - idx)) / 3.0);
    }
  }

  // Subtle scroll-locked optical sweep wave across active, unmasked tensor faces
  if (uEnergyPulse > 0.01 && front && !isMaskedCell) {
    float bgLumS = dot(uBg, vec3(0.299, 0.587, 0.114));
    float sweepGain = bgLumS < 0.35 ? 0.16 : 0.07;
    float wave = exp(-pow((vUv.x - uEnergyPos) * 7.5, 2.0));
    col += vec3(0.95, 0.72, 0.28) * wave * uEnergyPulse * sweepGain;
  }

  if (front) {
    float bA = bandMask(uBandA, vUv, cells, fw);
    float bB = bandMask(uBandB, vUv, cells, fw);
    col = mix(col, vec3(1.0, 0.84, 0.30), max(bA, bB) * (isMaskedCell ? 0.12 : 0.34));
  }

  float vis1 = smoothstep(5.0, 11.0, pxMin);
  float g1 = max(lineAt(cc.x, fw.x, 1.0), lineAt(cc.y, fw.y, 1.0)) * vis1;
  float g16x = lineAt(cc.x, fw.x, 16.0) * step(16.5, cells.x) * smoothstep(2.5, 9.0, 16.0 / fw.x);
  float g16y = lineAt(cc.y, fw.y, 16.0) * step(16.5, cells.y) * smoothstep(2.5, 9.0, 16.0 / fw.y);
  float g256x = lineAt(cc.x, fw.x, 256.0) * step(256.5, cells.x) * smoothstep(2.0, 6.0, 256.0 / fw.x);
  float g256y = lineAt(cc.y, fw.y, 256.0) * step(256.5, cells.y) * smoothstep(2.0, 6.0, 256.0 / fw.y);
  col = mix(col, vec3(1.0), g1 * 0.24);
  col = mix(col, vec3(1.0), max(g16x, g16y) * 0.36);
  col = mix(col, uRuleColor, max(g256x, g256y) * mix(0.20, 0.88, smoothstep(10.0, 32.0, 256.0 * pxMin)));

  if (uFocusCell.z > 0.0 && front) {
    vec2 tc = floor(clamp(vec2(uFocusCell.x, uFocusCell.y), 0.0, 0.9999) * cells) + 0.5;
    vec2 p = vec2(vUv.x, 1.0 - vUv.y) * cells;
    vec2 d = abs(p - tc);
    vec2 hw = max(vec2(0.5), 2.2 * fw);
    float m = (1.0 - smoothstep(hw.x, hw.x + fw.x, d.x)) * (1.0 - smoothstep(hw.y, hw.y + fw.y, d.y));
    float ring = m * (1.0 - (1.0 - smoothstep(hw.x * 0.55, hw.x * 0.55 + fw.x, d.x)) * (1.0 - smoothstep(hw.y * 0.55, hw.y * 0.55 + fw.y, d.y)));
    col = mix(col, vec3(1.0, 0.95, 0.70), m * uFocusCell.z);
    col = mix(col, uRuleColor, ring * uFocusCell.z);
  }

  vec2 e = min(vUv, 1.0 - vUv) / max(fwidth(vUv), vec2(1e-5));
  float outline = 1.0 - smoothstep(0.4, 1.8, min(e.x, e.y));
  col = mix(col, uRuleColor, outline * uHighlight);
  col = mix(col, col * 1.08 + vec3(0.03, 0.025, 0.0), uHighlight * 0.28);

  if (uGhost > 0.5) col = mix(col, uBg, 0.62);
  col = mix(col, uBg, clamp(uDim, 0.0, 0.85));

  fragColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2)), uOpacity);
}
`

export function createShowcaseTensorMaterial(reg: ShowcaseResources, blk: AtlasBlock, isDark: boolean): THREE.ShaderMaterial {
  const pal = getShowcaseRolePalette(blk.role, isDark)
  const mat = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    vertexShader: VERT,
    fragmentShader: FRAG,
    transparent: false,
    uniforms: {
      uColor: { value: new THREE.Color(pal.base) },
      uDark: { value: new THREE.Color(pal.dark) },
      uPos: { value: new THREE.Color(pal.pos) },
      uNeg: { value: new THREE.Color(pal.neg) },
      uBg: { value: new THREE.Color(isDark ? SHOWCASE_DARK_BG : SHOWCASE_LIGHT_BG) },
      uCells: { value: new THREE.Vector3(blk.cx, blk.cy, blk.cz) },
      uSeed: { value: blk.seed },
      uHighlight: { value: 0 },
      uDim: { value: 0 },
      uFill: { value: -1 },
      uFillAxis: { value: blk.tokenAxis === 'y' ? 1 : 0 },
      uMask: { value: blk.mask ?? 0 },
      uMaskParam: { value: blk.maskParam ?? 0 },
      uBandA: { value: new THREE.Vector4(0, 0, 0, 0) },
      uBandB: { value: new THREE.Vector4(0, 0, 0, 0) },
      uFocusCell: { value: new THREE.Vector3(0, 0, 0) },
      uGhost: { value: blk.ghost ? 1 : 0 },
      uOpacity: { value: 1 },
      uRuleColor: { value: new THREE.Color(isDark ? '#f5a623' : '#b45309') },
      uMaskA: { value: new THREE.Color(isDark ? '#1b1f28' : '#efece5') },
      uMaskB: { value: new THREE.Color(isDark ? '#2e3442' : '#d2d0bd') },
      uEnergyPulse: { value: 0 },
      uEnergyPos: { value: 0 },
    },
  })
  return reg.trackMat(mat)
}

const SANS = 'Inter, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif'
const MONO = '"IBM Plex Mono", ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace'

function makeCanvas(w: number, h: number): HTMLCanvasElement | null {
  if (typeof document === 'undefined') return null
  const c = document.createElement('canvas')
  c.width = Math.max(2, Math.ceil(w))
  c.height = Math.max(2, Math.ceil(h))
  return c
}

function finishTexture(reg: ShowcaseResources, canvas: HTMLCanvasElement): THREE.CanvasTexture {
  const tex = new THREE.CanvasTexture(canvas)
  tex.colorSpace = THREE.SRGBColorSpace
  tex.anisotropy = 8
  tex.generateMipmaps = true
  tex.minFilter = THREE.LinearMipmapLinearFilter
  tex.magFilter = THREE.LinearFilter
  return reg.trackTex(tex)
}

export function createShowcaseTextPlane(
  reg: ShowcaseResources,
  text: string,
  o: { height: number; color?: string; bg?: string | null; border?: string | null; weight?: number; mono?: boolean; align?: 'left' | 'center' | 'right' },
): THREE.Mesh | null {
  const fontPx = 72
  const probe = makeCanvas(8, 8)?.getContext('2d')
  if (!probe) return null
  const font = `${o.weight ?? 600} ${fontPx}px ${o.mono ? MONO : SANS}`
  probe.font = font
  const tw = Math.ceil(probe.measureText(text).width)
  const padX = o.bg ? fontPx * 0.42 : fontPx * 0.08
  const canvas = makeCanvas(tw + padX * 2, Math.round(fontPx * (o.bg ? 1.5 : 1.28)))
  const ctx = canvas?.getContext('2d')
  if (!canvas || !ctx) return null
  if (o.bg) {
    ctx.fillStyle = o.bg
    ctx.beginPath()
    ctx.roundRect(2, 2, canvas.width - 4, canvas.height - 4, fontPx * 0.26)
    ctx.fill()
    if (o.border) {
      ctx.strokeStyle = o.border
      ctx.lineWidth = 4
      ctx.stroke()
    }
  }
  ctx.font = font
  ctx.fillStyle = o.color ?? '#14161a'
  ctx.textBaseline = 'middle'
  ctx.textAlign = 'left'
  ctx.fillText(text, padX, canvas.height / 2 + fontPx * 0.04)
  const tex = finishTexture(reg, canvas)
  const w = o.height * (canvas.width / canvas.height)
  const geo = reg.trackGeo(new THREE.PlaneGeometry(w, o.height))
  if (o.align === 'left' || o.align === undefined) geo.translate(w / 2, 0, 0)
  else if (o.align === 'right') geo.translate(-w / 2, 0, 0)
  const mat = reg.trackMat(new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false, toneMapped: false }))
  const mesh = new THREE.Mesh(geo, mat)
  mesh.renderOrder = 5
  return mesh
}

export function createShowcaseTagPlane(reg: ShowcaseResources, name: string, shape: string, bg: string, height: number): THREE.Mesh | null {
  const fontPx = 72
  const probe = makeCanvas(8, 8)?.getContext('2d')
  if (!probe) return null
  const nameFont = `700 ${fontPx}px ${SANS}`
  const shapeFont = `650 ${Math.round(fontPx * 0.78)}px ${MONO}`
  probe.font = nameFont
  const nw = Math.ceil(probe.measureText(name).width)
  probe.font = shapeFont
  const sw = shape ? Math.ceil(probe.measureText(shape).width) : 0
  const pad = fontPx * 0.42
  const gap = shape ? fontPx * 0.35 : 0
  const pillW = nw + pad * 2
  const cw = pillW + gap + (shape ? sw + pad * 1.4 : 0)
  const ch = Math.round(fontPx * 1.5)
  const canvas = makeCanvas(cw, ch)
  const ctx = canvas?.getContext('2d')
  if (!canvas || !ctx) return null
  ctx.fillStyle = bg
  ctx.beginPath()
  ctx.roundRect(2, 2, pillW - 4, ch - 4, fontPx * 0.26)
  ctx.fill()
  ctx.font = nameFont
  ctx.fillStyle = '#ffffff'
  ctx.textBaseline = 'middle'
  ctx.fillText(name, pad, ch / 2 + fontPx * 0.04)
  if (shape) {
    ctx.fillStyle = 'rgba(255,255,255,0.95)'
    ctx.beginPath()
    ctx.roundRect(pillW + gap - 2, 6, sw + pad * 1.4, ch - 12, fontPx * 0.22)
    ctx.fill()
    ctx.strokeStyle = bg
    ctx.lineWidth = 4
    ctx.stroke()
    ctx.font = shapeFont
    ctx.fillStyle = '#14161a'
    ctx.fillText(shape, pillW + gap + pad * 0.7 - 2, ch / 2 + fontPx * 0.04)
  }
  const tex = finishTexture(reg, canvas)
  const w = height * (canvas.width / canvas.height)
  const geo = reg.trackGeo(new THREE.PlaneGeometry(w, height))
  const mat = reg.trackMat(new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false, toneMapped: false }))
  const mesh = new THREE.Mesh(geo, mat)
  mesh.renderOrder = 5
  return mesh
}

export function createShowcaseArrowMesh(reg: ShowcaseResources, a: AtlasArrow): THREE.Mesh {
  const dx = a.to[0] - a.from[0]
  const dy = a.to[1] - a.from[1]
  const len = Math.max(0.6, Math.hypot(dx, dy))
  const w = a.width
  const headLen = Math.min(len * 0.55, w * 1.5)
  const shaft = len - headLen
  const shape = new THREE.Shape()
  shape.moveTo(0, -w * 0.28)
  shape.lineTo(shaft, -w * 0.28)
  shape.lineTo(shaft, -w * 0.75)
  shape.lineTo(len, 0)
  shape.lineTo(shaft, w * 0.75)
  shape.lineTo(shaft, w * 0.28)
  shape.lineTo(0, w * 0.28)
  shape.closePath()
  const geo = reg.trackGeo(new THREE.ShapeGeometry(shape))
  const mat = reg.trackMat(
    new THREE.MeshBasicMaterial({ color: a.color, transparent: true, opacity: 0.44, depthWrite: false, side: THREE.DoubleSide, toneMapped: false }),
  )
  const mesh = new THREE.Mesh(geo, mat)
  mesh.position.set(a.from[0], a.from[1], a.z)
  mesh.rotation.z = Math.atan2(dy, dx)
  mesh.renderOrder = 3
  return mesh
}

export function createShowcaseTokenRowTexture(reg: ShowcaseResources, tokens: Array<{ text: string; tokenId: number }>): THREE.Texture | null {
  const cellW = 220
  const n = Math.max(1, tokens.length)
  const canvas = makeCanvas(cellW * n, 264)
  const ctx = canvas?.getContext('2d')
  if (!canvas || !ctx) return null
  ctx.fillStyle = '#ffffff'
  ctx.fillRect(0, 0, canvas.width, canvas.height)
  tokens.forEach((t, i) => {
    const x = i * cellW
    ctx.fillStyle = i % 2 === 0 ? '#ffffff' : '#f1efe6'
    ctx.fillRect(x, 0, cellW, canvas.height)
    ctx.strokeStyle = '#475569'
    ctx.lineWidth = 3
    ctx.strokeRect(x + 1.5, 1.5, cellW - 3, canvas.height - 3)
    const label = t.text.replace(/\s/g, '\u00b7') || '\u2205'
    let size = 96
    ctx.font = `700 ${size}px ${SANS}`
    while (ctx.measureText(label).width > cellW - 24 && size > 30) {
      size -= 6
      ctx.font = `700 ${size}px ${SANS}`
    }
    ctx.fillStyle = '#14161a'
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    ctx.fillText(label, x + cellW / 2, 100)
    ctx.font = `600 44px ${MONO}`
    ctx.fillStyle = '#0b7285'
    ctx.fillText(String(t.tokenId), x + cellW / 2, 205)
  })
  return finishTexture(reg, canvas)
}

export function paintPredictionsCanvas(
  canvas: HTMLCanvasElement,
  preds: Array<{ label: string; prob: number }>,
  title: string,
  subtitle?: string,
) {
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  ctx.clearRect(0, 0, canvas.width, canvas.height)
  ctx.fillStyle = '#ffffff'
  ctx.beginPath()
  ctx.roundRect(3, 3, canvas.width - 6, canvas.height - 6, 28)
  ctx.fill()
  ctx.strokeStyle = '#434a58'
  ctx.lineWidth = 5
  ctx.stroke()
  ctx.fillStyle = '#14161a'
  ctx.font = `750 56px ${SANS}`
  ctx.textBaseline = 'middle'
  ctx.fillText(title, 40, 72)
  const maxP = Math.max(0.01, ...preds.map(p => p.prob))
  preds.slice(0, 5).forEach((p, i) => {
    const y = 150 + i * 104
    ctx.fillStyle = i === 0 ? '#fce7ec' : '#e6eefc'
    ctx.fillRect(320, y + 12, Math.max(12, 600 * (p.prob / maxP)), 66)
    ctx.fillStyle = i === 0 ? '#9f1239' : '#143d91'
    ctx.font = `700 52px ${SANS}`
    ctx.fillText(p.label.length > 10 ? `${p.label.slice(0, 9)}..` : p.label, 40, y + 46)
    ctx.font = `650 44px ${MONO}`
    ctx.fillStyle = '#14161a'
    ctx.fillText(`${(p.prob * 100).toFixed(1)}%`, 336, y + 46)
  })
  ctx.font = `500 30px ${MONO}`
  ctx.fillStyle = '#5e6574'
  ctx.fillText(subtitle ?? 'illustrative values', 40, canvas.height - 26)
}

export function createShowcasePredictionsCanvasTexture(
  reg: ShowcaseResources,
  preds: Array<{ label: string; prob: number }>,
  title: string,
): { canvas: HTMLCanvasElement; texture: THREE.CanvasTexture } | null {
  const rows = Math.max(1, Math.min(5, preds.length || 5))
  const canvas = makeCanvas(1000, 150 + rows * 104)
  if (!canvas) return null
  paintPredictionsCanvas(canvas, preds.slice(0, 5), title)
  return { canvas, texture: finishTexture(reg, canvas) }
}

export function createShowcaseImageTexture(reg: ShowcaseResources, rows: number, cols: number): THREE.Texture | null {
  const S = 768
  const canvas = makeCanvas(S, S)
  const ctx = canvas?.getContext('2d')
  if (!canvas || !ctx) return null
  const sky = ctx.createLinearGradient(0, 0, 0, S)
  sky.addColorStop(0, '#dbe2ee')
  sky.addColorStop(0.55, '#f2f0ea')
  sky.addColorStop(1, '#e6e0d4')
  ctx.fillStyle = sky
  ctx.fillRect(0, 0, S, S)
  ctx.fillStyle = '#b45309'
  ctx.beginPath()
  ctx.arc(S * 0.72, S * 0.24, S * 0.09, 0, Math.PI * 2)
  ctx.fill()
  const hill = (color: string, pts: Array<[number, number]>) => {
    ctx.fillStyle = color
    ctx.beginPath()
    ctx.moveTo(0, S)
    for (const [x, y] of pts) ctx.lineTo(x * S, y * S)
    ctx.lineTo(S, S)
    ctx.closePath()
    ctx.fill()
  }
  hill('#475569', [[0, 0.62], [0.22, 0.4], [0.38, 0.55], [0.55, 0.33], [0.78, 0.58], [1, 0.48]])
  hill('#1d5bd6', [[0, 0.78], [0.3, 0.68], [0.6, 0.76], [1, 0.66]])
  hill('#14161a', [[0, 0.9], [0.4, 0.84], [0.75, 0.9], [1, 0.86]])
  const r = Math.max(1, rows)
  const c = Math.max(1, cols)
  const step = Math.max(1, Math.ceil(Math.max(r, c) / 32))
  ctx.strokeStyle = 'rgba(20, 22, 26, 0.46)'
  ctx.lineWidth = 2
  ctx.beginPath()
  for (let i = 0; i <= r; i += step) {
    ctx.moveTo(0, (i / r) * S)
    ctx.lineTo(S, (i / r) * S)
  }
  for (let j = 0; j <= c; j += step) {
    ctx.moveTo((j / c) * S, 0)
    ctx.lineTo((j / c) * S, S)
  }
  ctx.stroke()
  ctx.strokeStyle = '#6d28d9'
  ctx.lineWidth = 8
  ctx.strokeRect(4, 4, S - 8, S - 8)
  return finishTexture(reg, canvas)
}

export function createShowcaseDimCallout(
  reg: ShowcaseResources,
  blk: AtlasBlock,
  axis: 'x' | 'y',
  text: string,
  color: string,
): THREE.Group | null {
  const g = new THREE.Group()
  const z = blk.z + blk.dz / 2 + 0.06
  const label = createShowcaseTextPlane(reg, text, {
    height: 0.95,
    color,
    bg: 'rgba(255,255,255,0.94)',
    weight: 700,
    mono: true,
    align: 'center',
  })
  if (!label) return null
  const pts: THREE.Vector3[] = []
  const tick = 0.45
  if (axis === 'x') {
    const y = blk.y + blk.dy / 2 + 0.95
    pts.push(
      new THREE.Vector3(blk.x - blk.dx / 2, y, z),
      new THREE.Vector3(blk.x + blk.dx / 2, y, z),
      new THREE.Vector3(blk.x - blk.dx / 2, y - tick, z),
      new THREE.Vector3(blk.x - blk.dx / 2, y + tick, z),
      new THREE.Vector3(blk.x + blk.dx / 2, y - tick, z),
      new THREE.Vector3(blk.x + blk.dx / 2, y + tick, z),
    )
    label.position.set(blk.x, y, z + 0.02)
  } else {
    const x = blk.x - blk.dx / 2 - 0.95
    pts.push(
      new THREE.Vector3(x, blk.y - blk.dy / 2, z),
      new THREE.Vector3(x, blk.y + blk.dy / 2, z),
      new THREE.Vector3(x - tick, blk.y - blk.dy / 2, z),
      new THREE.Vector3(x + tick, blk.y - blk.dy / 2, z),
      new THREE.Vector3(x - tick, blk.y + blk.dy / 2, z),
      new THREE.Vector3(x + tick, blk.y + blk.dy / 2, z),
    )
    label.position.set(x, blk.y, z + 0.02)
    label.rotation.z = Math.PI / 2
  }
  const geo = reg.trackGeo(new THREE.BufferGeometry().setFromPoints(pts))
  const mat = reg.trackMat(new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.95, depthWrite: false }))
  const lines = new THREE.LineSegments(geo, mat)
  lines.renderOrder = 6
  label.renderOrder = 7
  g.add(lines, label)
  return g
}

export function showcaseFrontPoint(blk: AtlasBlock, u: number, vTop: number, out: THREE.Vector3): THREE.Vector3 {
  return out.set(blk.x - blk.dx / 2 + u * blk.dx, blk.y + blk.dy / 2 - vTop * blk.dy, blk.z + blk.dz / 2 + 0.06)
}

/**
 * Chapter 1 holographic pseudo-code plate that dissolves cleanly into the 3D Cobalt spire.
 */
export function createCodeDissolveCanvasTexture(
  reg: ShowcaseResources,
  isDark: boolean,
): THREE.CanvasTexture | null {
  const w = 960
  const h = 440
  const canvas = makeCanvas(w, h)
  const ctx = canvas?.getContext('2d')
  if (!canvas || !ctx) return null

  ctx.clearRect(0, 0, w, h)
  ctx.fillStyle = isDark ? 'rgba(19, 22, 28, 0.90)' : 'rgba(255, 255, 255, 0.93)'
  ctx.beginPath()
  ctx.roundRect(8, 8, w - 16, h - 16, 22)
  ctx.fill()
  ctx.strokeStyle = isDark ? 'rgba(242, 169, 59, 0.55)' : 'rgba(180, 83, 9, 0.45)'
  ctx.lineWidth = 3
  ctx.stroke()

  // Subtle corner + registration marks
  ctx.font = `600 18px ${MONO}`
  ctx.fillStyle = isDark ? '#F2A93B' : '#B45309'
  ctx.fillText('RULE-BASED CODE?  NO.', 42, 54)

  const lines: Array<Array<{ text: string; col: string }>> = [
    [
      { text: 'if ', col: isDark ? '#F5A623' : '#B45309' },
      { text: 'prompt == ', col: isDark ? '#D0D7E2' : '#434A58' },
      { text: '"capital of France"', col: isDark ? '#38D3E8' : '#0B7285' },
      { text: ':', col: isDark ? '#D0D7E2' : '#434A58' },
    ],
    [
      { text: '    return ', col: isDark ? '#F5A623' : '#B45309' },
      { text: '"Paris"', col: isDark ? '#38D3E8' : '#0B7285' },
    ],
    [
      { text: 'elif ', col: isDark ? '#F5A623' : '#B45309' },
      { text: 'prompt == ', col: isDark ? '#D0D7E2' : '#434A58' },
      { text: '"capital of Japan"', col: isDark ? '#38D3E8' : '#0B7285' },
      { text: ':', col: isDark ? '#D0D7E2' : '#434A58' },
    ],
    [
      { text: '    return ', col: isDark ? '#F5A623' : '#B45309' },
      { text: '"Tokyo"', col: isDark ? '#38D3E8' : '#0B7285' },
    ],
    [
      { text: 'else: ', col: isDark ? '#F5A623' : '#B45309' },
      { text: '# impossible for every sentence', col: isDark ? '#7E8A9E' : '#64748B' },
    ],
  ]

  ctx.font = `500 32px ${MONO}`
  lines.forEach((segs, li) => {
    let x = 44
    const y = 128 + li * 54
    for (const seg of segs) {
      ctx.fillStyle = seg.col
      ctx.fillText(seg.text, x, y)
      x += ctx.measureText(seg.text).width
    }
  })

  // Strike line dissolving concept
  ctx.strokeStyle = isDark ? 'rgba(251, 113, 133, 0.72)' : 'rgba(190, 18, 60, 0.62)'
  ctx.lineWidth = 4
  ctx.beginPath()
  ctx.moveTo(42, 386)
  ctx.lineTo(w - 42, 386)
  ctx.stroke()

  ctx.font = `600 22px ${SANS}`
  ctx.fillStyle = isDark ? '#5B9AFF' : '#1D5BD6'
  ctx.fillText('Replaced by 596,049,920 learned decimal weights →', 44, 415)

  return finishTexture(reg, canvas)
}

/**
 * Chapter 2 crisp high-DPI floating-point matrix glass lens painted directly onto W_Q front face.
 */
export function paintMatrixLensCanvas(
  canvas: HTMLCanvasElement,
  weightDial: number,
  isDark: boolean,
): void {
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  const w = canvas.width
  const h = canvas.height
  const demo = computeMatrixDemo(weightDial)
  const fmt = (v: number) => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(2)}`

  ctx.clearRect(0, 0, w, h)

  // Precision dark mineral glass / warm ceramic backing
  ctx.fillStyle = isDark ? 'rgba(12, 16, 24, 0.94)' : 'rgba(252, 250, 246, 0.96)'
  ctx.beginPath()
  ctx.roundRect(6, 6, w - 12, h - 12, 20)
  ctx.fill()
  ctx.strokeStyle = isDark ? 'rgba(91, 154, 255, 0.85)' : 'rgba(29, 91, 214, 0.78)'
  ctx.lineWidth = 4
  ctx.stroke()

  // Incoming Cyan vector strip header
  const padL = 98
  const padR = 178
  const cols = DEMO_INPUT_VEC.length
  const rows = demo.rows.length
  const gap = 10
  const gridW = w - padL - padR
  const cellW = (gridW - gap * (cols - 1)) / cols
  const cellH = 68

  ctx.font = `600 18px ${MONO}`
  ctx.fillStyle = isDark ? '#38D3E8' : '#0B7285'
  ctx.textBaseline = 'middle'
  ctx.textAlign = 'left'
  ctx.fillText('INPUT x', 18, 56)

  DEMO_INPUT_VEC.forEach((xv, ci) => {
    const cx = padL + ci * (cellW + gap)
    ctx.fillStyle = isDark ? 'rgba(56, 211, 232, 0.16)' : 'rgba(11, 114, 133, 0.12)'
    ctx.beginPath()
    ctx.roundRect(cx, 28, cellW, 56, 10)
    ctx.fill()
    ctx.strokeStyle = ci === DEMO_DIAL_COL
      ? (isDark ? '#F5A623' : '#B45309')
      : (isDark ? 'rgba(56, 211, 232, 0.55)' : 'rgba(11, 114, 133, 0.45)')
    ctx.lineWidth = ci === DEMO_DIAL_COL ? 3 : 2
    ctx.stroke()

    ctx.font = `650 24px ${MONO}`
    ctx.fillStyle = isDark ? '#F0F2F5' : '#14161A'
    ctx.textAlign = 'center'
    ctx.fillText(fmt(xv), cx + cellW / 2, 57)
  })

  // Multiply symbol divider
  ctx.font = `600 18px ${MONO}`
  ctx.fillStyle = isDark ? '#B0BCCC' : '#5E6574'
  ctx.textAlign = 'left'
  ctx.fillText('× W_Q', 18, 110)
  ctx.strokeStyle = isDark ? 'rgba(255,255,255,0.12)' : 'rgba(20,22,26,0.12)'
  ctx.lineWidth = 2
  ctx.beginPath()
  ctx.moveTo(padL, 108)
  ctx.lineTo(w - 24, 108)
  ctx.stroke()

  // 6×4 Cobalt Blue glass weight cells
  const gridTop = 128
  demo.rows.forEach((row, ri) => {
    const ry = gridTop + ri * (cellH + gap)
    const isActRow = ri === DEMO_ACTIVE_ROW
    ctx.font = `600 18px ${MONO}`
    ctx.textAlign = 'right'
    ctx.fillStyle = isActRow ? (isDark ? '#F5A623' : '#B45309') : (isDark ? '#7A879B' : '#7A8190')
    ctx.fillText(`r${ri}`, padL - 16, ry + cellH / 2)

    row.forEach((val, ci) => {
      const cx = padL + ci * (cellW + gap)
      const isDial = isActRow && ci === DEMO_DIAL_COL
      const mag = Math.min(1, Math.abs(val))
      let fill: string
      if (isDial) {
        fill = isDark ? 'rgba(245, 166, 35, 0.34)' : 'rgba(180, 83, 9, 0.18)'
      } else if (isActRow) {
        fill = isDark
          ? `rgba(91, 154, 255, ${0.22 + mag * 0.24})`
          : `rgba(29, 91, 214, ${0.12 + mag * 0.16})`
      } else {
        fill = isDark
          ? `rgba(46, 92, 168, ${0.16 + mag * 0.18})`
          : `rgba(29, 91, 214, ${0.05 + mag * 0.08})`
      }
      ctx.fillStyle = fill
      ctx.beginPath()
      ctx.roundRect(cx, ry, cellW, cellH, 10)
      ctx.fill()
      ctx.strokeStyle = isDial
        ? (isDark ? '#F5A623' : '#B45309')
        : isActRow
          ? (isDark ? 'rgba(91, 154, 255, 0.85)' : 'rgba(29, 91, 214, 0.72)')
          : (isDark ? 'rgba(255,255,255,0.10)' : 'rgba(20,22,26,0.12)')
      ctx.lineWidth = isDial ? 4 : isActRow ? 2.5 : 1.5
      ctx.stroke()

      ctx.font = `${isDial ? 700 : 600} 26px ${MONO}`
      ctx.fillStyle = isDark ? '#F0F2F5' : '#14161A'
      ctx.textAlign = 'center'
      ctx.fillText(fmt(val), cx + cellW / 2, ry + cellH / 2 + 1)
    })

    // Row output pill on right edge (active row glows Cyan!)
    const outX = padL + cols * (cellW + gap) + 12
    const outW = w - outX - 24
    const rowSum = row.reduce((s, wv, ci) => s + wv * DEMO_INPUT_VEC[ci], 0)
    ctx.fillStyle = isActRow
      ? (isDark ? 'rgba(56, 211, 232, 0.24)' : 'rgba(11, 114, 133, 0.16)')
      : (isDark ? 'rgba(255,255,255,0.04)' : 'rgba(20,22,26,0.04)')
    ctx.beginPath()
    ctx.roundRect(outX, ry, outW, cellH, 10)
    ctx.fill()
    ctx.strokeStyle = isActRow
      ? (isDark ? '#38D3E8' : '#0B7285')
      : (isDark ? 'rgba(255,255,255,0.08)' : 'rgba(20,22,26,0.10)')
    ctx.lineWidth = isActRow ? 3 : 1.5
    ctx.stroke()

    ctx.font = `700 ${isActRow ? 27 : 22}px ${MONO}`
    ctx.fillStyle = isActRow ? (isDark ? '#F0F2F5' : '#14161A') : (isDark ? '#8B98AC' : '#64748B')
    ctx.textAlign = 'center'
    ctx.fillText(`→ ${fmt(rowSum)}`, outX + outW / 2, ry + cellH / 2 + 1)
  })

  // Live pairwise footer strip
  const footY = gridTop + rows * (cellH + gap) + 22
  ctx.fillStyle = isDark ? 'rgba(27, 31, 40, 0.90)' : 'rgba(239, 236, 229, 0.92)'
  ctx.beginPath()
  ctx.roundRect(22, footY, w - 44, 62, 12)
  ctx.fill()
  ctx.font = `600 20px ${MONO}`
  ctx.textAlign = 'left'
  ctx.fillStyle = isDark ? '#F5A623' : '#B45309'
  ctx.fillText(
    `LIVE DIAL  x[2](${fmt(demo.dialInput)}) × w[1,2](${fmt(demo.dialVal)}) = ${fmt(demo.dialProduct)}`,
    40,
    footY + 32,
  )
  ctx.textAlign = 'right'
  ctx.fillStyle = isDark ? '#38D3E8' : '#0B7285'
  ctx.fillText(`row1 sum = ${fmt(demo.output)}`, w - 40, footY + 32)

  ctx.font = `500 16px ${MONO}`
  ctx.textAlign = 'center'
  ctx.fillStyle = isDark ? '#8B98AC' : '#5E6574'
  ctx.fillText('illustrative 6×4 window · zoomed from W_Q [2048, 1024]', w / 2, h - 25)
}

export function createMatrixLensCanvasTexture(
  reg: ShowcaseResources,
  weightDial: number,
  isDark: boolean,
): { canvas: HTMLCanvasElement; texture: THREE.CanvasTexture } | null {
  const canvas = makeCanvas(1024, 548)
  if (!canvas) return null
  paintMatrixLensCanvas(canvas, weightDial, isDark)
  return { canvas, texture: finishTexture(reg, canvas) }
}
