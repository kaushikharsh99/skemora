import * as THREE from 'three'

export interface CameraKeyframe {
  /** Normalized scroll progress along the 3D presentation zone (0.0 = Hero, 1.0 = end of page) */
  t: number
  position: THREE.Vector3
  lookAt: THREE.Vector3
  fov: number
}

/**
 * Critically damped exponential smoothing (framerate-independent, zero snaps, silky glide).
 * Use lambda = 6.5..8.5 so rapid wheel flicks never teleport.
 */
export function damp(current: number, target: number, lambda: number, dt: number): number {
  return THREE.MathUtils.lerp(current, target, 1 - Math.exp(-lambda * Math.min(dt, 0.05)))
}

export function dampVec3(current: THREE.Vector3, target: THREE.Vector3, lambda: number, dt: number): void {
  const f = 1 - Math.exp(-lambda * Math.min(dt, 0.05))
  current.lerp(target, f)
}

/**
 * Smooth overlapping visibility envelope for every chapter rig.
 * Guarantees rigs cross-fade & morph smoothly across hand-off zones instead of popping in 1 frame.
 */
export function chapterEnvelope(
  progress: number,
  enterStart: number,
  enterFull: number,
  exitStart: number,
  exitEnd: number,
): number {
  const fadeIn = THREE.MathUtils.smoothstep(progress, enterStart, enterFull)
  const fadeOut = 1 - THREE.MathUtils.smoothstep(progress, exitStart, exitEnd)
  return THREE.MathUtils.clamp(fadeIn * fadeOut, 0, 1)
}

/**
 * Continuous centripetal Catmull-Rom camera rail with critically damped position, target & FOV.
 * Prevents overshoot loops between tight keyframes and guarantees zero hard camera cuts.
 */
export class ContinuousCameraDirector {
  private posCurve: THREE.CatmullRomCurve3
  private lookCurve: THREE.CatmullRomCurve3
  private keyframes: CameraKeyframe[]
  private curPos = new THREE.Vector3()
  private curLook = new THREE.Vector3()
  private curFov = 36
  private targetPos = new THREE.Vector3()
  private targetLook = new THREE.Vector3()
  private initialized = false

  constructor(keyframes: CameraKeyframe[]) {
    this.keyframes = keyframes
    this.posCurve = new THREE.CatmullRomCurve3(
      keyframes.map(k => k.position.clone()),
      false,
      'centripetal',
      0.5,
    )
    this.lookCurve = new THREE.CatmullRomCurve3(
      keyframes.map(k => k.lookAt.clone()),
      false,
      'centripetal',
      0.5,
    )
  }

  public setKeyframes(keyframes: CameraKeyframe[]) {
    this.keyframes = keyframes
    this.posCurve = new THREE.CatmullRomCurve3(
      keyframes.map(k => k.position.clone()),
      false,
      'centripetal',
      0.5,
    )
    this.lookCurve = new THREE.CatmullRomCurve3(
      keyframes.map(k => k.lookAt.clone()),
      false,
      'centripetal',
      0.5,
    )
  }

  private sampleSplineParam(scrollT: number): { u: number; fov: number } {
    const kf = this.keyframes
    const n = kf.length - 1
    if (n <= 0) return { u: 0, fov: kf[0]?.fov ?? 34 }
    const t = THREE.MathUtils.clamp(scrollT, kf[0].t, kf[n].t)
    for (let i = 0; i < n; i++) {
      if (t >= kf[i].t && t <= kf[i + 1].t) {
        const local = (t - kf[i].t) / Math.max(1e-5, kf[i + 1].t - kf[i].t)
        const eased = local * local * (3 - 2 * local)
        const u = (i + eased) / n
        const fov = THREE.MathUtils.lerp(kf[i].fov, kf[i + 1].fov, eased)
        return { u, fov }
      }
    }
    return { u: 1, fov: kf[n].fov }
  }

  public update(
    camera: THREE.PerspectiveCamera,
    scrollT: number,
    pointerNDC: { x: number; y: number },
    dt: number,
    reducedMotion = false,
    parallaxScale = 0.22,
  ) {
    const { u, fov } = this.sampleSplineParam(scrollT)
    this.posCurve.getPoint(u, this.targetPos)
    this.lookCurve.getPoint(u, this.targetLook)

    const pScale = reducedMotion ? 0 : parallaxScale
    this.targetPos.x += pointerNDC.x * pScale
    this.targetPos.y += pointerNDC.y * pScale * 0.65

    if (!this.initialized || reducedMotion) {
      this.curPos.copy(this.targetPos)
      this.curLook.copy(this.targetLook)
      this.curFov = fov
      this.initialized = true
    } else {
      dampVec3(this.curPos, this.targetPos, 7.5, dt)
      dampVec3(this.curLook, this.targetLook, 8.0, dt)
      this.curFov = damp(this.curFov, fov, 7.5, dt)
    }

    camera.position.copy(this.curPos)
    camera.lookAt(this.curLook)
    if (Math.abs(camera.fov - this.curFov) > 0.01) {
      camera.fov = this.curFov
      camera.updateProjectionMatrix()
    }
  }
}
