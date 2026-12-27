import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import {
  STUDIO_BG,
  doesBlockMatchIsolation,
  formatHeadTooltipMeta,
  formatSoftmaxCellDetail,
  resolveHeadIsolation,
  type AtlasBlock,
} from '../scene3dModels'
import { applyViewOffset, blockBox, CAM_DIR_HEADS, computePanelPx, frameGoal } from './cameraRig'
import { createFrameState, updateSceneFrame } from './frameUpdater'
import { checkWebGLSupport, makeBackgroundTexture } from './sceneBuilder'
import type { Engine, HoverInfo, LiveSceneState } from './types'

export interface MountSceneEngineOptions {
  container: HTMLElement
  getLive: () => LiveSceneState
  getCaptionEl: () => HTMLDivElement | null
  getReadoutEl: () => HTMLDivElement | null
  onWebglUnavailable: () => void
  onContextLost: (lost: boolean) => void
  onHoverChange: (info: HoverInfo | null) => void
  onSelectNode: (id: string | null) => void
  onApplyHeadSelection: (head: number | null, group: number | null, prefix?: string | null) => void
  onRegisterCapturePng: (fn: (() => Promise<Blob | null>) | null) => void
  onRegisterExportGlb: (fn: (() => Promise<Blob | null>) | null) => void
  onRegisterRecordWebM: (fn: ((durationMs?: number) => Promise<Blob | null>) | null) => void
}

export function mountSceneEngine(opts: MountSceneEngineOptions): { engine: Engine; dispose: () => void } | null {
  const { container } = opts
  if (!checkWebGLSupport()) {
    opts.onWebglUnavailable()
    return null
  }
  let renderer: THREE.WebGLRenderer
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: 'high-performance' })
  } catch {
    opts.onWebglUnavailable()
    return null
  }

  const rect = container.getBoundingClientRect()
  const w = Math.max(320, Math.floor(rect.width))
  const h = Math.max(260, Math.floor(rect.height))
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
  renderer.setSize(w, h)
  renderer.setClearColor(document.documentElement.dataset.theme === 'dark' ? '#0c0d10' : STUDIO_BG, 1)
  renderer.outputColorSpace = THREE.SRGBColorSpace
  renderer.toneMapping = THREE.NoToneMapping
  renderer.localClippingEnabled = true
  renderer.domElement.style.display = 'block'
  renderer.domElement.style.width = '100%'
  renderer.domElement.style.height = '100%'
  renderer.domElement.style.touchAction = 'none'
  renderer.domElement.style.cursor = 'grab'
  container.appendChild(renderer.domElement)

  const scene = new THREE.Scene()
  let bg: THREE.Texture | null = null
  const updateBackground = () => {
    const dark = document.documentElement.dataset.theme === 'dark'
    bg?.dispose()
    bg = makeBackgroundTexture(dark)
    renderer.setClearColor(dark ? '#0c0d10' : STUDIO_BG, 1)
    scene.background = bg
  }
  updateBackground()
  window.addEventListener('themechange', updateBackground)

  const camera = new THREE.PerspectiveCamera(34, w / h, 0.5, 6000)
  const controls = new OrbitControls(camera, renderer.domElement)
  controls.enableDamping = true
  controls.dampingFactor = 0.08
  controls.screenSpacePanning = true
  controls.zoomToCursor = true
  controls.minDistance = 4
  controls.maxDistance = 3200
  controls.touches = { ONE: THREE.TOUCH.ROTATE, TWO: THREE.TOUCH.DOLLY_PAN }

  const eng: Engine = {
    renderer,
    scene,
    camera,
    controls,
    content: null,
    width: w,
    height: h,
    panelPx: 0,
    guideWanted: false,
    goal: null,
    hover: null,
    userOverrideUntil: 0,
  }

  const onStart = () => {
    eng.goal = null
    eng.userOverrideUntil = performance.now() + 6000
    renderer.domElement.style.cursor = 'grabbing'
  }
  const onEnd = () => {
    eng.userOverrideUntil = performance.now() + 6000
    renderer.domElement.style.cursor = 'grab'
  }
  controls.addEventListener('start', onStart)
  controls.addEventListener('end', onEnd)

  const onLost = (e: Event) => {
    e.preventDefault()
    opts.onContextLost(true)
  }
  const onRestored = () => opts.onContextLost(false)
  renderer.domElement.addEventListener('webglcontextlost', onLost)
  renderer.domElement.addEventListener('webglcontextrestored', onRestored)

  const raycaster = new THREE.Raycaster()
  const ndc = new THREE.Vector2()
  let downX = 0
  let downY = 0
  const pick = (cx: number, cy: number, skipDimmedSiblings = false): { blk: AtlasBlock; u: number; v: number; front: boolean } | null => {
    const c = eng.content
    if (!c) return null
    const b = renderer.domElement.getBoundingClientRect()
    ndc.set(((cx - b.left) / b.width) * 2 - 1, -((cy - b.top) / b.height) * 2 + 1)
    raycaster.setFromCamera(ndc, camera)
    const hits = raycaster.intersectObjects(c.pickables, false)
    const iso = opts.getLive().isolation
    for (const hit of hits) {
      const id = hit.object.userData.blockId as string | undefined
      const rt = id ? c.blocks.get(id) : undefined
      if (!rt) continue
      if (
        skipDimmedSiblings &&
        iso.active &&
        rt.blk.headPrefix === iso.scopePrefix &&
        rt.blk.headIndex != null &&
        !doesBlockMatchIsolation(rt.blk, iso)
      ) {
        continue
      }
      const front = Boolean(hit.face && Math.abs(hit.face.normal.z) > 0.5)
      return { blk: rt.blk, u: hit.uv?.x ?? 0.5, v: 1 - (hit.uv?.y ?? 0.5), front }
    }
    return null
  }

  const onDown = (e: PointerEvent) => {
    downX = e.clientX
    downY = e.clientY
  }
  const onMove = (e: PointerEvent) => {
    if (e.buttons !== 0) {
      opts.onHoverChange(null)
      eng.hover = null
      return
    }
    const res = pick(e.clientX, e.clientY, true)
    const b = renderer.domElement.getBoundingClientRect()
    if (!res) {
      eng.hover = null
      opts.onHoverChange(null)
      renderer.domElement.style.cursor = 'grab'
      return
    }
    renderer.domElement.style.cursor = 'pointer'
    eng.hover = res.front && res.blk.render === 'tensor' ? { id: res.blk.id, u: res.u, v: res.v } : null
    const blk = res.blk
    let cell: string | null = null
    if (res.front && blk.render === 'tensor') {
      const col = Math.min(blk.cx - 1, Math.floor(res.u * blk.cx))
      const row = Math.min(blk.cy - 1, Math.floor(res.v * blk.cy))
      cell = formatSoftmaxCellDetail(blk, row, col, eng.content?.atlas.columnLabels ?? [])
    }
    const live = opts.getLive()
    const iso = live.isolation
    const blkScope = blk.headPrefix ? eng.content?.atlas.headScopes?.[blk.headPrefix] : live.activeHeadScope
    const isDimmed = Boolean(
      iso.active && blk.headPrefix === iso.scopePrefix && blk.headIndex != null && !doesBlockMatchIsolation(blk, iso),
    )
    const headMeta = formatHeadTooltipMeta(blk, blkScope, isDimmed)
    const px = e.clientX - b.left
    const py = e.clientY - b.top
    const tw = 300
    const th = 160
    opts.onHoverChange({
      name: blk.name,
      role: blk.role,
      shape: blk.shape,
      desc: blk.desc,
      cell,
      headMeta,
      x: Math.max(8, Math.min(b.width - tw - 8, px + 16 + tw > b.width ? px - tw - 14 : px + 16)),
      y: Math.max(8, Math.min(b.height - th - 8, py + 16 + th > b.height ? py - th - 14 : py + 16)),
    })
  }
  const onLeave = () => {
    eng.hover = null
    opts.onHoverChange(null)
  }
  const onClick = (e: MouseEvent) => {
    if (Math.hypot(e.clientX - downX, e.clientY - downY) > 5) return
    const res = pick(e.clientX, e.clientY, true) ?? pick(e.clientX, e.clientY, false)
    if (!res) {
      opts.onSelectNode(null)
      opts.onApplyHeadSelection(null, null, null)
      return
    }
    const live = opts.getLive()
    const timeline = live.flowTimeline
    const flows = eng.content?.atlas.flows
    const ranked = res.blk.stages
      .map(sid => ({ sid, kind: flows?.get(sid)?.kind ?? 'focus', idx: timeline.findIndex(s => s.id === sid) }))
      .filter(r => r.idx >= 0)
      .sort((a, b) => (a.kind === 'focus' ? 1 : 0) - (b.kind === 'focus' ? 1 : 0) || a.idx - b.idx)
    const st = ranked[0] ? timeline[ranked[0].idx] : null
    const target = st?.targetNodeIds?.[0]
    if (target) opts.onSelectNode(target)
    if (live.preset >= 3 && res.blk.headIndex != null && res.blk.headPrefix != null && eng.content) {
      const nextHead = res.blk.headIndex
      const scope = eng.content.atlas.headScopes?.[res.blk.headPrefix]
      const nextGroup = scope && scope.kvHeads < scope.totalHeads ? (res.blk.kvGroup ?? null) : null
      opts.onApplyHeadSelection(nextHead, nextGroup, res.blk.headPrefix)
      const headBox = new THREE.Box3()
      const headTmp = new THREE.Box3()
      const nextIso = resolveHeadIsolation(eng.content.atlas, scope ?? null, nextHead, nextGroup)
      for (const blk of eng.content.atlas.blocks) {
        if (blk.headPrefix === res.blk.headPrefix && doesBlockMatchIsolation(blk, nextIso)) {
          headBox.union(blockBox(blk, headTmp))
        }
      }
      if (!headBox.isEmpty()) {
        eng.userOverrideUntil = 0
        eng.goal = frameGoal(eng, headBox, 1.2, CAM_DIR_HEADS)
      }
    }
  }
  renderer.domElement.addEventListener('pointerdown', onDown)
  renderer.domElement.addEventListener('pointermove', onMove)
  renderer.domElement.addEventListener('pointerleave', onLeave)
  renderer.domElement.addEventListener('click', onClick)

  const ro = new ResizeObserver(entries => {
    for (const entry of entries) {
      eng.width = Math.max(1, Math.floor(entry.contentRect.width))
      eng.height = Math.max(1, Math.floor(entry.contentRect.height))
      renderer.setSize(eng.width, eng.height)
      eng.panelPx = computePanelPx(eng)
      applyViewOffset(eng)
    }
  })
  ro.observe(container)

  let raf = 0
  let last = performance.now()
  const fs = createFrameState(last)
  const animate = (now: number) => {
    raf = requestAnimationFrame(animate)
    const live = opts.getLive()
    if (live.paused) {
      last = now
      return
    }
    const realDt = Math.min(0.25, Math.max(0.001, (now - last) / 1000))
    const dt = Math.min(0.05, realDt)
    last = now
    if (eng.content) {
      updateSceneFrame(eng, eng.content, live, fs, now, dt, opts.getCaptionEl(), opts.getReadoutEl())
    }
    if (eng.goal) {
      const a = 1 - Math.exp(-realDt * 4.2)
      const off = fs.tmpA.copy(camera.position).sub(controls.target)
      const curDist = Math.max(0.01, off.length())
      off.divideScalar(curDist)
      const nd = off.lerp(eng.goal.dir, a).normalize()
      const dist = curDist + (eng.goal.dist - curDist) * a
      controls.target.lerp(eng.goal.target, a)
      camera.position.copy(controls.target).addScaledVector(nd, dist)
      if (controls.target.distanceTo(eng.goal.target) < 0.05 && Math.abs(dist - eng.goal.dist) < 0.05 && nd.distanceTo(eng.goal.dir) < 0.002) {
        eng.goal = null
      }
    }
    controls.update()
    renderer.render(scene, camera)
  }
  raf = requestAnimationFrame(animate)

  opts.onRegisterCapturePng(() => {
    renderer.render(scene, camera)
    return new Promise<Blob | null>(resolve => renderer.domElement.toBlob(b => resolve(b), 'image/png'))
  })
  opts.onRegisterExportGlb(async () => {
    const { GLTFExporter } = await import('three/examples/jsm/exporters/GLTFExporter.js')
    const exporter = new GLTFExporter()
    const target = eng.content?.root ?? scene
    return new Promise<Blob | null>((resolve, reject) => {
      exporter.parse(
        target,
        result => {
          if (result instanceof ArrayBuffer) resolve(new Blob([result], { type: 'model/gltf-binary' }))
          else resolve(new Blob([JSON.stringify(result)], { type: 'model/gltf+json' }))
        },
        err => reject(err),
        { binary: true },
      )
    })
  })
  opts.onRegisterRecordWebM(async (durationMs = 3000) => {
    if (typeof MediaRecorder === 'undefined' || typeof renderer.domElement.captureStream !== 'function') return null
    const stream = renderer.domElement.captureStream(30)
    const mimeType = MediaRecorder.isTypeSupported('video/webm;codecs=vp9') ? 'video/webm;codecs=vp9' : 'video/webm'
    const recorder = new MediaRecorder(stream, { mimeType })
    const chunks: BlobPart[] = []
    recorder.ondataavailable = e => {
      if (e.data && e.data.size > 0) chunks.push(e.data)
    }
    const done = new Promise<Blob>(resolve => {
      recorder.onstop = () => resolve(new Blob(chunks, { type: mimeType }))
    })
    recorder.start()
    await new Promise(resolve => window.setTimeout(resolve, Math.max(500, Math.min(10000, durationMs))))
    recorder.stop()
    return done
  })

  const dispose = () => {
    opts.onRegisterCapturePng(null)
    opts.onRegisterExportGlb(null)
    opts.onRegisterRecordWebM(null)
    cancelAnimationFrame(raf)
    ro.disconnect()
    controls.removeEventListener('start', onStart)
    controls.removeEventListener('end', onEnd)
    renderer.domElement.removeEventListener('webglcontextlost', onLost)
    renderer.domElement.removeEventListener('webglcontextrestored', onRestored)
    renderer.domElement.removeEventListener('pointerdown', onDown)
    renderer.domElement.removeEventListener('pointermove', onMove)
    renderer.domElement.removeEventListener('pointerleave', onLeave)
    renderer.domElement.removeEventListener('click', onClick)
    controls.dispose()
    if (eng.content) {
      scene.remove(eng.content.root)
      eng.content.lightMap.dispose()
      eng.content.reg.disposeAll()
      eng.content = null
    }
    bg?.dispose()
    window.removeEventListener('themechange', updateBackground)
    renderer.dispose()
    if (renderer.domElement.parentNode === container) container.removeChild(renderer.domElement)
  }

  return { engine: eng, dispose }
}
