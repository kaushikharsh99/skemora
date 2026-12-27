import * as THREE from 'three'
import { bakeStudioLight, studioBackdrop, tensorGeometryCache } from '../studioLighting'
import type { DetailPreset } from '../../../engine/semantic/types'
import {
  ATLAS_COLORS,
  ResourceRegistry,
  STUDIO_BG,
  createArrowMesh,
  createDimCallout,
  createImageTexture,
  createPredictionsTexture,
  createTagPlane,
  createTensorMaterial,
  createTextPlane,
  createTokenRowTexture,
  frontPoint,
  type AnimatorBlockHandle,
  type AtlasLayout,
} from '../scene3dModels'
import type { BlockRuntime, Content, Thread } from './types'

export function checkWebGLSupport(): boolean {
  if (typeof document === 'undefined') return false
  try {
    const c = document.createElement('canvas')
    return Boolean(c.getContext('webgl2') || c.getContext('webgl'))
  } catch {
    return false
  }
}

export function makeBackgroundTexture(dark: boolean): THREE.Texture | null {
  if (typeof document === 'undefined') return null
  const c = document.createElement('canvas')
  c.width = 1024
  c.height = 768
  const ctx = c.getContext('2d')
  if (!ctx) return null
  const g = ctx.createRadialGradient(512, 350, 60, 512, 350, 680)
  g.addColorStop(0, dark ? '#161a24' : '#faf8f4')
  g.addColorStop(1, dark ? '#0c0d10' : '#ece7dc')
  ctx.fillStyle = g
  ctx.fillRect(0, 0, c.width, c.height)
  ctx.fillStyle = dark ? 'rgba(240,242,245,.07)' : 'rgba(20,22,26,.09)'
  for (let x = 12; x < c.width; x += 24) {
    for (let y = 12; y < c.height; y += 24) {
      ctx.beginPath()
      ctx.arc(x, y, 0.85, 0, Math.PI * 2)
      ctx.fill()
    }
  }
  const tex = new THREE.CanvasTexture(c)
  tex.colorSpace = THREE.SRGBColorSpace
  return tex
}

export function buildContent(
  renderer: THREE.WebGLRenderer,
  atlas: AtlasLayout,
  preset: DetailPreset,
  dark: boolean,
): Content {
  const reg = new ResourceRegistry()
  const root = new THREE.Group()
  const blocks = new Map<string, BlockRuntime>()
  const pickables: THREE.Object3D[] = []
  const detail = preset >= 2 ? 1 : 0.7
  const geometryFor = tensorGeometryCache(reg)
  const tensors: THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial>[] = []
  const unitBox = reg.trackGeo(new THREE.BoxGeometry(1, 1, 1))

  for (const blk of atlas.blocks) {
    let mesh: THREE.Mesh
    let mat: THREE.ShaderMaterial | null = null
    const basic: THREE.MeshBasicMaterial[] = []
    if (blk.render === 'tensor') {
      mat = createTensorMaterial(reg, blk, detail)
      mat.uniforms.uBg.value.set(dark ? '#0c0d10' : STUDIO_BG)
      const tensor = new THREE.Mesh(geometryFor(blk), mat)
      tensors.push(tensor)
      mesh = tensor
    } else {
      const tex =
        blk.render === 'tokens'
          ? createTokenRowTexture(reg, blk.tokens ?? [])
          : blk.render === 'image'
            ? createImageTexture(reg, blk.gridRows ?? 14, blk.gridCols ?? 14)
            : createPredictionsTexture(reg, blk.predictions ?? [], blk.stream === 'vision' ? 'Top classes' : 'Next token')
      const front = reg.trackMat(new THREE.MeshBasicMaterial({ map: tex, toneMapped: false, transparent: true }))
      const side = reg.trackMat(new THREE.MeshBasicMaterial({ color: dark ? '#434a58' : '#dcd7cc', toneMapped: false, transparent: true }))
      basic.push(front, side)
      mesh = new THREE.Mesh(unitBox, [side, side, side, side, front, side])
      mesh.scale.set(blk.dx, blk.dy, blk.dz)
    }
    mesh.position.set(blk.x, blk.y, blk.z)
    mesh.userData.blockId = blk.id
    root.add(mesh)
    pickables.push(mesh)

    let label: THREE.Mesh | null = null
    let labelMat: THREE.MeshBasicMaterial | null = null
    let labelBaseY = 0
    if (blk.label) {
      const tagH = Math.max(0.78, blk.label.size * 1.1)
      label = createTagPlane(reg, blk.label.text, blk.render === 'tensor' ? blk.shape : '', ATLAS_COLORS[blk.role].tag, tagH)
      if (label) {
        const geoW = (label.geometry as THREE.PlaneGeometry).parameters.width
        const maxW = Math.max(blk.dx * 1.6, 9)
        if (geoW > maxW) label.scale.setScalar(maxW / geoW)
        labelBaseY = blk.y + blk.dy / 2 + tagH * label.scale.y * 0.75
        label.position.set(blk.x, labelBaseY, blk.z + blk.dz / 2 + 0.05)
        labelMat = label.material as THREE.MeshBasicMaterial
        root.add(label)
      }
    }
    blocks.set(blk.id, {
      blk,
      mesh,
      mat,
      basic,
      label,
      labelBaseY,
      basePos: new THREE.Vector3(blk.x, blk.y, blk.z),
      labelMat,
      halo: null,
      dims: null,
      hl: 0,
      dim: 0,
    })
  }

  const handles = new Map<string, AnimatorBlockHandle>()
  for (const [id, rt] of blocks) {
    handles.set(id, {
      blk: rt.blk,
      setFill(fill: number) {
        if (rt.mat) rt.mat.uniforms.uFill.value = fill
      },
      setBand(slot: 'A' | 'B', axis: 0 | 1, pos: number, weight = 1) {
        if (!rt.mat) return
        const vec = (slot === 'A' ? rt.mat.uniforms.uBandA.value : rt.mat.uniforms.uBandB.value) as THREE.Vector4
        vec.set(axis, pos, 0, weight)
      },
      setFocusCell(u: number, vTop: number, weight = 1) {
        if (!rt.mat) return
        ;(rt.mat.uniforms.uFocusCell.value as THREE.Vector3).set(u, vTop, weight)
      },
      frontPoint(u: number, vTop: number, out: THREE.Vector3) {
        return frontPoint(rt.blk, u, vTop, out)
      },
    })
  }

  const arrows: Content['arrows'] = []
  for (const a of atlas.arrows) {
    const m = createArrowMesh(reg, a)
    root.add(m)
    arrows.push({ a, mat: m.material as THREE.MeshBasicMaterial, op: 0.42 })
  }

  const conduits: Content['conduits'] = []
  if (atlas.conduits && atlas.conduits.length > 0) {
    const conduitCylGeo = reg.trackGeo(new THREE.CylinderGeometry(1, 1, 1, 10, 1))
    const conduitEndGeo = reg.trackGeo(new THREE.SphereGeometry(1, 10, 8))
    const conduitUp = new THREE.Vector3(0, 1, 0)
    for (const c of atlas.conduits) {
      const fromBlk = atlas.blockById.get(c.fromBlockId)
      const toBlk = atlas.blockById.get(c.toBlockId)
      if (!fromBlk || !toBlk) continue
      const pA = new THREE.Vector3(fromBlk.x, fromBlk.y, fromBlk.z)
      const pB = new THREE.Vector3(toBlk.x, toBlk.y, toBlk.z)
      const diff = pB.clone().sub(pA)
      const len = diff.length()
      if (len < 0.05) continue
      const mat = reg.trackMat(
        new THREE.MeshBasicMaterial({
          color: c.color,
          transparent: true,
          opacity: 0.34,
          depthWrite: false,
          toneMapped: false,
        }),
      )
      const cyl = new THREE.Mesh(conduitCylGeo, mat)
      cyl.scale.set(c.width * 0.45, len, c.width * 0.45)
      cyl.position.copy(pA).addScaledVector(diff, 0.5)
      cyl.quaternion.setFromUnitVectors(conduitUp, diff.normalize())
      cyl.renderOrder = 4
      root.add(cyl)
      for (const endPos of [pA, pB]) {
        const cap = new THREE.Mesh(conduitEndGeo, mat)
        cap.scale.setScalar(c.width * 0.85)
        cap.position.copy(endPos)
        cap.renderOrder = 4
        root.add(cap)
      }
      conduits.push({ c, mat, op: 0.34 })
    }
  }

  const streams: Content['streams'] = []
  for (const s of atlas.streams) {
    const mat = reg.trackMat(new THREE.MeshBasicMaterial({ color: ATLAS_COLORS.act.base, transparent: true, opacity: 0.22, depthWrite: false, toneMapped: false }))
    const m = new THREE.Mesh(unitBox, mat)
    m.scale.set(s.w, s.top - s.bottom, 0.3)
    m.position.set(s.x, (s.top + s.bottom) / 2, s.z)
    m.renderOrder = 2
    root.add(m)
    streams.push({ s, mat, op: 0.22 })
  }

  const texts: Content['texts'] = []
  for (const t of atlas.texts) {
    const mesh = createTextPlane(reg, t.text, {
      height: t.size,
      color: dark ? '#' + new THREE.Color(t.color).lerp(new THREE.Color('#ffffff'), 0.6).getHexString() : t.color,
      weight: t.weight,
      align: t.align,
    })
    if (!mesh) continue
    mesh.position.set(t.x, t.y, t.z)
    root.add(mesh)
    texts.push({ t, mesh, mat: mesh.material as THREE.MeshBasicMaterial })
  }

  const threadGeo = reg.trackGeo(new THREE.CylinderGeometry(0.075, 0.075, 1, 8, 1, true))
  const dotGeo = reg.trackGeo(new THREE.SphereGeometry(0.28, 14, 10))
  const threads: Thread[] = []
  for (let i = 0; i < 6; i++) {
    const lm = reg.trackMat(new THREE.MeshBasicMaterial({ color: i % 2 === 0 ? '#0b7285' : '#6d28d9', transparent: true, opacity: 0.78, depthWrite: false, toneMapped: false }))
    const dm = reg.trackMat(new THREE.MeshBasicMaterial({ color: ATLAS_COLORS.agg.base, toneMapped: false }))
    const line = new THREE.Mesh(threadGeo, lm)
    const dot = new THREE.Mesh(dotGeo, dm)
    const dots = [dot]
    for (let k = 0; k < 2; k++) {
      const extra = new THREE.Mesh(dotGeo, dm)
      extra.scale.setScalar(0.7 - k * 0.15)
      extra.visible = false
      extra.renderOrder = 9
      root.add(extra)
      dots.push(extra)
    }
    line.visible = false
    dot.visible = false
    line.renderOrder = 8
    dot.renderOrder = 9
    root.add(line, dot)
    threads.push({ line, dot, dots, a: new THREE.Vector3(), b: new THREE.Vector3(), on: false })
  }

  let tileCursor: THREE.Mesh | null = null
  const tiles = atlas.blockById.get('tokens_row')
  const idsStrip = atlas.blockById.get('token_ids')
  if (tiles && idsStrip) {
    const pts: THREE.Vector3[] = []
    const n = Math.max(1, tiles.cx)
    const spans = tiles.tileSpans ?? Array.from({ length: n }, () => 1)
    const totalCols = Math.max(1, spans.reduce((a, v) => a + v, 0))
    let col = 0
    for (let i = 0; i < n; i++) {
      const span = spans[i] ?? 1
      const x0 = tiles.x - tiles.dx / 2 + ((i + 0.5) / n) * tiles.dx
      const yTop = tiles.y - tiles.dy / 2
      const yBot = idsStrip.y + idsStrip.dy / 2
      if (span > 1) {
        const xa = idsStrip.x - idsStrip.dx / 2 + (col / totalCols) * idsStrip.dx
        const xb = idsStrip.x - idsStrip.dx / 2 + ((col + span) / totalCols) * idsStrip.dx
        pts.push(new THREE.Vector3(x0, yTop, 0.1), new THREE.Vector3(xa, yBot, 0.1))
        pts.push(new THREE.Vector3(x0, yTop, 0.1), new THREE.Vector3(xb, yBot, 0.1))
      } else {
        const x1 = idsStrip.x - idsStrip.dx / 2 + ((col + 0.5) / totalCols) * idsStrip.dx
        pts.push(new THREE.Vector3(x0, yTop, 0.1), new THREE.Vector3(x1, yBot, 0.1))
      }
      col += span
    }
    const lg = reg.trackGeo(new THREE.BufferGeometry().setFromPoints(pts))
    const lm = reg.trackMat(new THREE.LineBasicMaterial({ color: '#5e6574', transparent: true, opacity: 0.7 }))
    root.add(new THREE.LineSegments(lg, lm))
  }
  if (tiles) {
    const cmat = reg.trackMat(new THREE.MeshBasicMaterial({ color: ATLAS_COLORS.agg.base, transparent: true, opacity: 0.0, depthWrite: false, toneMapped: false }))
    tileCursor = new THREE.Mesh(unitBox, cmat)
    tileCursor.scale.set(tiles.dx / Math.max(1, tiles.cx), tiles.dy + 0.5, tiles.dz + 0.4)
    tileCursor.position.set(tiles.x, tiles.y, tiles.z)
    tileCursor.renderOrder = 4
    root.add(tileCursor)
  }

  const sections: Content['sections'] = []
  for (const sec of atlas.sections) {
    const pts = [
      new THREE.Vector3(sec.x, sec.top, sec.z),
      new THREE.Vector3(sec.x, sec.bottom, sec.z),
      new THREE.Vector3(sec.x - 2.4, sec.top, sec.z),
      new THREE.Vector3(sec.x, sec.top, sec.z),
      new THREE.Vector3(sec.x - 2.4, sec.bottom, sec.z),
      new THREE.Vector3(sec.x, sec.bottom, sec.z),
    ]
    const lg = reg.trackGeo(new THREE.BufferGeometry().setFromPoints(pts))
    const lineMat = reg.trackMat(new THREE.LineBasicMaterial({ color: sec.color, transparent: true, opacity: 0.0, depthWrite: false }))
    root.add(new THREE.LineSegments(lg, lineMat))
    const label = new THREE.Group()
    const title = createTextPlane(reg, sec.title, { height: 1, color: dark ? '#f0f2f5' : '#14161a', weight: 750, align: 'left' })
    const sub = createTextPlane(reg, sec.subtitle, { height: 0.76, color: dark ? '#d0d7e2' : '#434a58', weight: 500, align: 'left' })
    const mats: THREE.MeshBasicMaterial[] = []
    if (title) {
      title.position.set(0, 0.45, 0)
      title.renderOrder = 15
      label.add(title)
      mats.push(title.material as THREE.MeshBasicMaterial)
    }
    if (sub) {
      sub.position.set(0, -0.5, 0)
      sub.renderOrder = 15
      label.add(sub)
      mats.push(sub.material as THREE.MeshBasicMaterial)
    }
    for (const mm of mats) mm.depthTest = false
    label.position.set(sec.x + 5, (sec.top + sec.bottom) / 2, sec.z)
    root.add(label)
    sections.push({ label, mats, lineMat, h: sec.top - sec.bottom })
  }

  const backdrop = studioBackdrop(reg, atlas.blocks, dark)
  if (backdrop) root.add(backdrop)
  const lightMap = bakeStudioLight(renderer, tensors)
  return { lightMap, atlas, reg, root, blocks, handles, pickables, arrows, conduits, texts, streams, threads, tileCursor, sections }
}

export function ensureHalo(c: Content, rt: BlockRuntime): THREE.Mesh {
  if (rt.halo) return rt.halo
  const geo = c.reg.trackGeo(new THREE.BoxGeometry(1, 1, 1))
  const mat = c.reg.trackMat(
    new THREE.MeshBasicMaterial({ color: ATLAS_COLORS.agg.base, transparent: true, opacity: 0, side: THREE.BackSide, depthWrite: false, toneMapped: false }),
  )
  const m = new THREE.Mesh(geo, mat)
  m.scale.set(rt.blk.dx + 0.9, rt.blk.dy + 0.9, rt.blk.dz + 0.9)
  m.position.copy(rt.mesh.position)
  m.renderOrder = 1
  c.root.add(m)
  rt.halo = m
  return m
}

export function ensureDims(c: Content, rt: BlockRuntime): THREE.Group | null {
  if (rt.dims) return rt.dims
  const g = new THREE.Group()
  const color = ATLAS_COLORS[rt.blk.role].tag
  if (rt.blk.dimX) {
    const gx = createDimCallout(c.reg, rt.blk, 'x', rt.blk.dimX, color)
    if (gx) g.add(gx)
  }
  if (rt.blk.dimY) {
    const gy = createDimCallout(c.reg, rt.blk, 'y', rt.blk.dimY, color)
    if (gy) g.add(gy)
  }
  g.visible = false
  c.root.add(g)
  rt.dims = g
  return g
}
