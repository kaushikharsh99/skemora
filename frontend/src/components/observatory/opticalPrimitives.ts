import * as THREE from 'three'

/**
 * 1. GPU-Instanced Glowing Signal Packet Stream along any 3D CatmullRom curve.
 * Single draw call for dozens of smooth optical pulses traveling from tensor A -> tensor B.
 */
export interface StreamDef {
  curve: THREE.CatmullRomCurve3
  color: THREE.Color
  speed: number       // normalized progress/sec (e.g. 0.35 - 0.85)
  packetCount: number // e.g. 4 - 12 pulses per conduit
  radius: number      // world radius matching scene scale
  weight?: number     // scales brightness/size (e.g. attention probability 0..1)
}

export class OpticalPacketSystem {
  public group = new THREE.Group()
  private mesh: THREE.InstancedMesh
  private tubes: THREE.Mesh[] = []
  private streams: StreamDef[] = []
  private dummy = new THREE.Object3D()
  private tmpPos = new THREE.Vector3()
  private tmpTan = new THREE.Vector3()
  private up = new THREE.Vector3(0, 1, 0)
  private isDark: boolean
  private maxPackets: number

  constructor(maxPackets = 512, isDark = true) {
    this.maxPackets = maxPackets
    this.isDark = isDark
    // Elongated capsule-like optical pulse stretched along its travel tangent
    const geo = new THREE.SphereGeometry(1, 10, 10)
    geo.scale(0.65, 2.35, 0.65)
    const mat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.95,
      blending: isDark ? THREE.AdditiveBlending : THREE.NormalBlending,
      depthWrite: false,
      toneMapped: false,
    })
    this.mesh = new THREE.InstancedMesh(geo, mat, maxPackets)
    this.mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage)
    this.mesh.frustumCulled = false
    this.mesh.renderOrder = 14
    this.mesh.count = 0
    this.group.add(this.mesh)
  }

  public setStreams(streams: StreamDef[], drawConduitTubes = true, tubeOpacity = 0.24) {
    this.clearTubes()
    this.streams = streams
    if (drawConduitTubes) {
      for (const s of streams) {
        const w = s.weight ?? 1
        const r = Math.max(0.04, s.radius * 0.42 * (0.45 + 0.8 * w))
        const tubeGeo = new THREE.TubeGeometry(s.curve, 32, r, 8, false)
        const tubeMat = new THREE.MeshBasicMaterial({
          color: s.color,
          transparent: true,
          opacity: tubeOpacity * (0.35 + 0.85 * w),
          blending: this.isDark ? THREE.AdditiveBlending : THREE.NormalBlending,
          depthWrite: false,
          toneMapped: false,
        })
        const tube = new THREE.Mesh(tubeGeo, tubeMat)
        tube.userData.baseOpacity = tubeOpacity * (0.35 + 0.85 * w)
        tube.renderOrder = 12
        this.tubes.push(tube)
        this.group.add(tube)
      }
    }
  }

  public update(elapsedSec: number, globalOpacity = 1) {
    const visible = globalOpacity > 0.01
    this.group.visible = visible
    if (!visible) return
    ;(this.mesh.material as THREE.MeshBasicMaterial).opacity = 0.95 * globalOpacity
    for (const t of this.tubes) {
      const m = t.material as THREE.MeshBasicMaterial
      m.opacity = (t.userData.baseOpacity as number) * globalOpacity
    }
    let idx = 0
    const max = this.maxPackets
    for (const s of this.streams) {
      const w = s.weight ?? 1
      for (let i = 0; i < s.packetCount && idx < max; i++) {
        const t = (((elapsedSec * s.speed + i / s.packetCount) % 1) + 1) % 1
        s.curve.getPointAt(t, this.tmpPos)
        s.curve.getTangentAt(t, this.tmpTan).normalize()
        this.dummy.position.copy(this.tmpPos)
        this.dummy.quaternion.setFromUnitVectors(this.up, this.tmpTan)
        // Smooth fade-in at start (0..0.1) and fade-out at end (0.9..1.0)
        const edgeFade = Math.min(t / 0.1, (1 - t) / 0.1, 1)
        const scale = s.radius * (0.62 + 0.65 * w) * edgeFade
        this.dummy.scale.setScalar(Math.max(0.0001, scale))
        this.dummy.updateMatrix()
        this.mesh.setMatrixAt(idx, this.dummy.matrix)
        this.mesh.setColorAt(idx, s.color)
        idx++
      }
    }
    this.mesh.count = idx
    this.mesh.instanceMatrix.needsUpdate = true
    if (this.mesh.instanceColor) this.mesh.instanceColor.needsUpdate = true
  }

  private clearTubes() {
    for (const t of this.tubes) {
      t.geometry.dispose()
      ;(t.material as THREE.Material).dispose()
      this.group.remove(t)
    }
    this.tubes = []
  }

  public dispose() {
    this.clearTubes()
    this.mesh.geometry.dispose()
    ;(this.mesh.material as THREE.Material).dispose()
  }
}

/**
 * 2. Reusable Fresnel Smoked-Glass Material for 3D Optical Wafers, Torus Rings & Probability Columns.
 */
export function createOpticalGlassMaterial(accentHex: number, baseHex = 0x11151e, opacity = 0.86, rimPower = 2.4) {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    uniforms: {
      uBaseColor: { value: new THREE.Color(baseHex) },
      uRimColor: { value: new THREE.Color(accentHex) },
      uOpacity: { value: opacity },
      uRimPower: { value: rimPower },
      uPulse: { value: 0.0 },
    },
    vertexShader: /* glsl */ `
      varying vec3 vNormalW;
      varying vec3 vViewDir;
      varying vec2 vUv;
      void main() {
        vUv = uv;
        vec4 worldPos = modelMatrix * vec4(position, 1.0);
        vNormalW = normalize(mat3(modelMatrix) * normal);
        vViewDir = normalize(cameraPosition - worldPos.xyz);
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uBaseColor;
      uniform vec3 uRimColor;
      uniform float uOpacity;
      uniform float uRimPower;
      uniform float uPulse;
      varying vec3 vNormalW;
      varying vec3 vViewDir;
      varying vec2 vUv;
      void main() {
        float fresnel = pow(1.0 - clamp(abs(dot(vNormalW, vViewDir)), 0.0, 1.0), uRimPower);
        vec3 col = mix(uBaseColor, uRimColor, clamp(fresnel * 1.15 + uPulse * 0.48, 0.0, 1.0));
        float alpha = clamp(uOpacity * (0.48 + 0.52 * fresnel + uPulse * 0.25), 0.0, 1.0);
        gl_FragColor = vec4(col, alpha);
      }
    `,
  })
}

/**
 * 3. Subtle Etched Optical Datum Grid (clean backdrop when towerGroup.visible === false on Ch 02, 04, 07).
 */
export function buildOpticalDatumGrid(center: THREE.Vector3, span = 120, divs = 20, isDark = true): {
  lines: THREE.LineSegments
  mat: THREE.LineBasicMaterial
} {
  const step = span / divs
  const pts: number[] = []
  for (let i = -divs / 2; i <= divs / 2; i++) {
    const p = i * step
    pts.push(center.x + p, center.y, center.z - span / 2, center.x + p, center.y, center.z + span / 2)
    pts.push(center.x - span / 2, center.y, center.z + p, center.x + span / 2, center.y, center.z + p)
  }
  const geo = new THREE.BufferGeometry()
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3))
  const mat = new THREE.LineBasicMaterial({
    color: isDark ? 0x263042 : 0xcfc9bc,
    transparent: true,
    opacity: isDark ? 0.36 : 0.48,
    depthWrite: false,
  })
  const lines = new THREE.LineSegments(geo, mat)
  lines.visible = false
  return { lines, mat }
}
